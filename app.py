import html
import pickle
import re
from datetime import date

import numpy as np
import pandas as pd
import plotly.express as px
import requests
import sklearn
import streamlit as st
import streamlit.components.v1 as components
from sklearn.cluster import DBSCAN
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="NASA Image & GIBS Earth Explorer", layout="wide")

st.markdown(
    """
    <style>
    [data-testid="stHeaderActionElements"] { display: none !important; }
    .nasa-card-img-wrap {
        width: 100%;
        height: 190px;
        overflow: hidden;
        border-radius: 8px;
        background: #0f172a;
        border: 1px solid #1e293b;
        margin-bottom: 10px;
    }
    .nasa-card-img-wrap img {
        width: 100%;
        height: 100%;
        object-fit: cover;
        display: block;
    }
    .nasa-card-title {
        font-size: 0.98rem;
        font-weight: 600;
        color: #f8fafc;
        line-height: 1.35;
        min-height: 2.7em;
        margin-bottom: 6px;
    }
    .nasa-badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        background: rgba(56, 189, 248, 0.14);
        color: #7dd3fc;
        border: 1px solid rgba(56, 189, 248, 0.35);
        margin-right: 6px;
    }
    .nasa-meta {
        font-size: 0.82rem;
        color: #94a3b8;
        margin-bottom: 6px;
    }
    .nasa-tags {
        font-size: 0.78rem;
        color: #cbd5e1;
        min-height: 2.4em;
        margin-bottom: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

DATA_PATH = "cleaned_nasa_images.csv"
MODEL_PATH = "image_cluster_model.pkl"
NASA_IMAGES_API = "https://images-api.nasa.gov/search"
FALLBACK_SVG = (
    "data:image/svg+xml;utf8,"
    "<svg xmlns='http://www.w3.org/2000/svg' width='400' height='220'>"
    "<rect width='400' height='220' fill='%230f172a'/>"
    "<text x='50%25' y='50%25' fill='%2394a3b8' font-family='sans-serif' font-size='15' "
    "text-anchor='middle' dominant-baseline='middle'>NASA Image Preview Unavailable</text></svg>"
)

GIBS_LAYERS = {
    "Terra MODIS True Color": ("MODIS_Terra_CorrectedReflectance_TrueColor", "jpg", 9),
    "Aqua MODIS True Color": ("MODIS_Aqua_CorrectedReflectance_TrueColor", "jpg", 9),
    "Terra Thermal Anomalies / Fires": ("MODIS_Terra_Thermal_Anomalies_All", "png", 9),
    "GHRSST Sea Surface Temperature": ("GHRSST_L4_MUR_Sea_Surface_Temperature", "png", 7),
    "Terra Snow Cover (NDSI)": ("MODIS_Terra_NDSI_Snow_Cover", "png", 8),
}


def clean_title(text: str) -> str:
    cleaned = re.sub(r"\*+", "", str(text or "Untitled")).strip()
    return cleaned if len(cleaned) <= 72 else cleaned[:69] + "..."


def build_fallback_clusterer(df: pd.DataFrame, prev_bundle: dict | None = None) -> dict:
    num_cols = ["year", "keyword_count", "title_length", "description_length"]
    cat_cols = ["center", "query_topic"]
    X = df[num_cols + cat_cols].copy()
    preprocessor = ColumnTransformer(
        [
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]), num_cols),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            ),
        ]
    )
    pipeline = Pipeline([("preprocessor", preprocessor), ("clusterer", DBSCAN(eps=1.2, min_samples=8))])
    labels = pipeline.fit_predict(X)
    X_proc = pipeline.named_steps["preprocessor"].transform(X)
    mask = labels != -1
    sil = float(silhouette_score(X_proc[mask], labels[mask])) if len(set(labels[mask])) > 1 else -1.0
    return {
        "pipeline": pipeline,
        "model_name": "DBSCAN (eps=1.2)",
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "metrics": {"silhouette_score": sil},
        "comparison_table": (prev_bundle or {}).get("comparison_table", []),
        "sklearn_version": sklearn.__version__,
    }


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_bundle(df: pd.DataFrame) -> dict:
    prev_bundle = None
    try:
        with open(MODEL_PATH, "rb") as f:
            prev_bundle = pickle.load(f)
        if prev_bundle.get("sklearn_version") == sklearn.__version__:
            return prev_bundle
    except Exception:
        pass
    return build_fallback_clusterer(df, prev_bundle=prev_bundle)


def parse_nasa_items(collection: dict) -> tuple[list[dict], str | None, int]:
    parsed = []
    for item in collection.get("items", []):
        data = (item.get("data") or [{}])[0]
        links = item.get("links") or []
        thumb = next((l.get("href") for l in links if l.get("rel") == "preview"), "")
        kws = data.get("keywords") or []
        parsed.append(
            {
                "id": data.get("nasa_id", ""),
                "title": re.sub(r"\*+", "", str(data.get("title", "Untitled"))).strip(),
                "date": str(data.get("date_created", ""))[:10],
                "center": data.get("center", "Unknown"),
                "description": data.get("description", "No description available."),
                "keywords": kws if isinstance(kws, list) else [],
                "thumb": thumb,
                "href": item.get("href", ""),
            }
        )
    next_link = next((l.get("href") for l in (collection.get("links") or []) if l.get("rel") == "next"), None)
    total = int((collection.get("metadata") or {}).get("total_hits", len(parsed)))
    return parsed, next_link, total


def resolve_large_image(item: dict) -> str:
    manifest_url = item.get("href", "")
    if manifest_url:
        try:
            assets = requests.get(manifest_url, timeout=8).json()
            for suffix in ("~large.jpg", "~medium.jpg", "~orig.jpg", ".jpg", ".png"):
                match = next((u for u in assets if str(u).lower().endswith(suffix)), None)
                if match:
                    return match
        except Exception:
            pass
    return item.get("thumb", "")


def search_nasa_images(query: str, year_start: int, year_end: int, center: str) -> tuple[list[dict], str | None, int]:
    params = {
        "q": query.strip() or "Apollo",
        "media_type": "image",
        "year_start": int(year_start),
        "year_end": int(year_end),
    }
    if center and center != "All":
        params["center"] = center
    resp = requests.get(NASA_IMAGES_API, params=params, timeout=15)
    resp.raise_for_status()
    return parse_nasa_items(resp.json().get("collection", {}))


def fetch_next_page(next_url: str) -> tuple[list[dict], str | None, int]:
    resp = requests.get(next_url, timeout=15)
    resp.raise_for_status()
    return parse_nasa_items(resp.json().get("collection", {}))


df = load_data()
bundle = load_bundle(df)
cluster_pipe = bundle["pipeline"]
metrics = bundle.get("metrics", {})

if "search_query" not in st.session_state:
    st.session_state["search_query"] = "Apollo"
if "search_items" not in st.session_state:
    st.session_state["search_items"] = None
if "next_url" not in st.session_state:
    st.session_state["next_url"] = None
if "total_hits" not in st.session_state:
    st.session_state["total_hits"] = 0
if "selected_item" not in st.session_state:
    st.session_state["selected_item"] = None
if "visible_count" not in st.session_state:
    st.session_state["visible_count"] = 12

st.title("NASA Image Library & GIBS Earth Explorer")
st.caption(
    "Search NASA's public image archive by keyword, year, and center, inspect daily Earth satellite imagery via NASA GIBS, "
    "and explore unsupervised archive clusters."
)

with st.sidebar:
    st.header("Search & Filter Controls")
    query_in = st.text_input("Search NASA Images", value=st.session_state["search_query"], placeholder="Try Apollo, Mars, Webb, Saturn")
    yr_range = st.slider("Year Range", min_value=1960, max_value=2026, value=(1969, 2026))
    centers = ["All"] + sorted(df["center"].dropna().unique().tolist())
    center_in = st.selectbox("NASA Center", options=centers)
    run_search = st.button("Search NASA Archive", type="primary", use_container_width=True)

    st.write("Quick Topics")
    q_cols = st.columns(3)
    for idx, topic in enumerate(["Apollo", "Mars", "Webb"]):
        if q_cols[idx].button(topic, use_container_width=True):
            query_in = topic
            run_search = True

    st.divider()
    st.subheader("Selected Clustering Model")
    st.write(f"Model: {bundle.get('model_name', 'DBSCAN')}")
    if "silhouette_score" in metrics:
        st.write(f"Silhouette Score: {metrics['silhouette_score']:.4f}")
    st.write(f"Cached Archive Records: {len(df):,}")

if run_search or st.session_state["search_items"] is None:
    st.session_state["search_query"] = query_in
    st.session_state["selected_item"] = None
    st.session_state["visible_count"] = 12
    try:
        items, nxt, total = search_nasa_images(query_in, yr_range[0], yr_range[1], center_in)
        st.session_state["search_items"] = items
        st.session_state["next_url"] = nxt
        st.session_state["total_hits"] = total
    except Exception:
        mask = (
            df["title"].astype(str).str.contains(query_in, case=False, na=False)
            | df["query_topic"].astype(str).str.contains(query_in, case=False, na=False)
        )
        fallback_rows = df[mask].head(18)
        st.session_state["search_items"] = [
            {
                "id": r["nasa_id"],
                "title": re.sub(r"\*+", "", str(r["title"])).strip(),
                "date": str(r["date_created"])[:10],
                "center": r["center"],
                "description": str(r["description"]),
                "keywords": [k.strip() for k in str(r["keywords"]).split(",") if k.strip()],
                "thumb": r["thumb"],
                "href": "",
            }
            for _, r in fallback_rows.iterrows()
        ]
        st.session_state["next_url"] = None
        st.session_state["total_hits"] = int(mask.sum())

tab_search, tab_earth, tab_clusters = st.tabs(["Image Search", "Earth Satellite Map (GIBS)", "Archive Clusters"])

with tab_search:
    if st.session_state["selected_item"] is not None:
        item = st.session_state["selected_item"]
        if st.button("Back to Results"):
            st.session_state["selected_item"] = None
            st.rerun()
        with st.container(border=True):
            c_img, c_meta = st.columns([1.25, 1.0])
            with c_img:
                large_url = resolve_large_image(item)
                if large_url:
                    st.image(large_url, use_container_width=True)
                else:
                    st.info("Image preview unavailable.")
            with c_meta:
                st.subheader(item["title"])
                st.markdown(
                    f"<span class='nasa-badge'>{html.escape(str(item['center']))}</span>"
                    f"<span class='nasa-meta'>{html.escape(str(item['date']))} | ID: {html.escape(str(item['id']))}</span>",
                    unsafe_allow_html=True,
                )
                st.write(item["description"])
                if item["keywords"]:
                    st.write("Keywords (click to run a new search):")
                    kw_list = item["keywords"][:8]
                    kw_cols = st.columns(min(4, len(kw_list)))
                    for idx, kw in enumerate(kw_list):
                        if kw_cols[idx % len(kw_cols)].button(kw[:24], key=f"kw_{idx}_{item['id']}", use_container_width=True):
                            st.session_state["search_query"] = kw
                            st.session_state["selected_item"] = None
                            st.session_state["visible_count"] = 12
                            items, nxt, total = search_nasa_images(kw, yr_range[0], yr_range[1], center_in)
                            st.session_state["search_items"] = items
                            st.session_state["next_url"] = nxt
                            st.session_state["total_hits"] = total
                            st.rerun()
    else:
        items = st.session_state["search_items"] or []
        visible = st.session_state["visible_count"]
        st.caption(
            f"Showing {min(visible, len(items))} of {st.session_state['total_hits']:,} NASA image matches for '{st.session_state['search_query']}'."
        )
        if not items:
            with st.container(border=True):
                st.subheader("No results found")
                st.write("No NASA images matched that query and filter range. Try searching 'Apollo', 'Mars', or 'Webb', or widen the year slider.")
        else:
            shown_items = items[:visible]
            for row_start in range(0, len(shown_items), 3):
                cols = st.columns(3)
                for offset, item in enumerate(shown_items[row_start : row_start + 3]):
                    with cols[offset]:
                        with st.container(border=True):
                            img_src = html.escape(item["thumb"] or FALLBACK_SVG)
                            title_txt = html.escape(clean_title(item["title"]))
                            center_txt = html.escape(str(item["center"]))
                            date_txt = html.escape(str(item["date"]))
                            tags_txt = html.escape(", ".join(item["keywords"][:3]) if item["keywords"] else "NASA Archive")
                            st.markdown(
                                f"""
                                <div class="nasa-card-img-wrap">
                                  <img src="{img_src}" alt="{title_txt}" onerror="this.onerror=null;this.src='{FALLBACK_SVG}';" />
                                </div>
                                <div class="nasa-card-title">{title_txt}</div>
                                <div class="nasa-meta"><span class="nasa-badge">{center_txt}</span>{date_txt}</div>
                                <div class="nasa-tags">Tags: {tags_txt}</div>
                                """,
                                unsafe_allow_html=True,
                            )
                            if st.button("View Details", key=f"detail_{row_start}_{offset}_{item['id']}", use_container_width=True):
                                st.session_state["selected_item"] = item
                                st.rerun()

            if len(items) > visible:
                if st.button("Show More Loaded Results", use_container_width=True):
                    st.session_state["visible_count"] += 12
                    st.rerun()
            elif st.session_state["next_url"]:
                if st.button("Load More From NASA API", use_container_width=True):
                    more_items, nxt, _ = fetch_next_page(st.session_state["next_url"])
                    st.session_state["search_items"] = items + more_items
                    st.session_state["next_url"] = nxt
                    st.session_state["visible_count"] += 12
                    st.rerun()

with tab_earth:
    st.subheader("Daily Earth Satellite Map (NASA GIBS)")
    st.caption("Pick any date (from February 2000 onward) to view global MODIS satellite imagery from orbit.")
    e_col1, e_col2 = st.columns([1.0, 1.3])
    with e_col1:
        gibs_date = st.date_input(
            "Satellite Observation Date",
            value=date(2026, 10, 1),
            min_value=date(2000, 2, 24),
            max_value=date(2026, 12, 12),
        )
    with e_col2:
        layer_label = st.selectbox("Satellite Layer", options=list(GIBS_LAYERS.keys()))

    layer_id, ext, max_zoom = GIBS_LAYERS[layer_label]
    tile_url = (
        f"https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/{layer_id}"
        f"/default/{gibs_date.isoformat()}/GoogleMapsCompatible_Level9/{{z}}/{{y}}/{{x}}.{ext}"
    )
    leaflet_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
      <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
      <style>
        body {{ margin: 0; background: #0b1120; }}
        #map {{ height: 540px; width: 100%; border-radius: 10px; border: 1px solid #1e293b; }}
      </style>
    </head>
    <body>
      <div id="map"></div>
      <script>
        const map = L.map('map').setView([20, 0], 2);
        L.tileLayer('{tile_url}', {{
          maxZoom: {max_zoom},
          attribution: 'Imagery courtesy of NASA GIBS'
        }}).addTo(map);
      </script>
    </body>
    </html>
    """
    components.html(leaflet_html, height=560)

with tab_clusters:
    st.subheader("Unsupervised NASA Image Archive Clusters")
    fig_c = px.scatter(
        df,
        x="year",
        y="keyword_count",
        color=df["cluster"].astype(str),
        hover_data=["title", "center", "query_topic"],
        labels={"year": "Creation Year", "keyword_count": "Keyword Count", "color": "Cluster"},
    )
    fig_c.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17,24,39,0.55)",
        height=420,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=20, r=20, t=40, b=20),
    )
    st.plotly_chart(fig_c, use_container_width=True)

    st.dataframe(
        df.groupby("cluster")
        .agg(
            records=("nasa_id", "count"),
            avg_year=("year", "mean"),
            avg_keywords=("keyword_count", "mean"),
            top_center=("center", lambda s: s.mode().iloc[0] if len(s) else "Unknown"),
            top_topic=("query_topic", lambda s: s.mode().iloc[0] if len(s) else "Unknown"),
        )
        .reset_index()
        .round(1),
        use_container_width=True,
    )
    with st.container(border=True):
        st.write("Assign New NASA Image Metadata to an Unsupervised Cluster")
        c1, c2, c3 = st.columns(3)
        with c1:
            yr_in = st.number_input("Creation Year", min_value=1958, max_value=2026, value=2022)
            kw_in = st.number_input("Keyword Count", min_value=0, max_value=50, value=6)
        with c2:
            tlen_in = st.number_input("Title Length (chars)", min_value=5, max_value=300, value=48)
            dlen_in = st.number_input("Description Length (chars)", min_value=10, max_value=3000, value=320)
        with c3:
            ctr_in = st.selectbox("Originating Center", options=sorted(df["center"].dropna().unique().tolist()))
            top_in = st.selectbox("Mission Topic", options=sorted(df["query_topic"].dropna().unique().tolist()))
        if st.button("Assign Archive Cluster", type="primary"):
            sample = pd.DataFrame(
                [
                    {
                        "year": float(yr_in),
                        "keyword_count": float(kw_in),
                        "title_length": float(tlen_in),
                        "description_length": float(dlen_in),
                        "center": ctr_in,
                        "query_topic": top_in,
                    }
                ]
            )
            if hasattr(cluster_pipe, "predict"):
                assigned = int(cluster_pipe.predict(sample)[0])
            else:
                prep = cluster_pipe.named_steps["preprocessor"]
                X_ref = prep.transform(df[bundle["num_cols"] + bundle["cat_cols"]])
                X_new = prep.transform(sample)
                valid_clusters = [c for c in sorted(df["cluster"].unique()) if c != -1]
                centroids = np.vstack([X_ref[df["cluster"].values == c].mean(axis=0) for c in valid_clusters])
                dists = np.linalg.norm(centroids - X_new[0], axis=1)
                assigned = int(valid_clusters[int(np.argmin(dists))])
            st.success(f"Assigned to Unsupervised Archive Cluster {assigned}")
