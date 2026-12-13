# NASA Image Library & GIBS Earth Explorer

## About Dataset

This project combines unsupervised archive clustering with an interactive explorer built on two official key-free NASA APIs: the NASA Image and Video Library API (`https://images-api.nasa.gov/search`) and NASA Global Imagery Browse Services (`GIBS` WMTS satellite map tiles via Leaflet).

The offline training dataset (`data/nasa_images_raw.csv`) contains 997 NASA media records spanning ten mission topics (`apollo`, `mars`, `hubble`, `iss`, `artemis`, `shuttle`, `webb`, `earth`, `saturn`, `rover`) across NASA centers (`JPL`, `HQ`, `KSC`, `MSFC`, `GSFC`, `JSC`, and others). Because archive records do not carry a supervised prediction label, `EDA.ipynb` applies **unsupervised clustering only** (`KMeans` and `DBSCAN`) inside a `ColumnTransformer` preprocessing pipeline using `StandardScaler` on numeric metadata (`year`, `keyword_count`, `title_length`, `description_length`) and `OneHotEncoder` on `center` and `query_topic`, selecting the best clustering pipeline by silhouette score and exporting `cleaned_nasa_images.csv` and `image_cluster_model.pkl`.

In `app.py`, users can search NASA's live image archive with year-range and NASA center filters, load additional pages using the API's `next` link rather than guessing page numbers, click any card to inspect the full image and description with clickable keyword tags, and switch to an interactive Leaflet Earth satellite map driven by NASA GIBS daily tiles.

## Dataset Features

- **nasa_id:** Unique NASA media asset identifier.
- **query_topic:** Mission or domain search topic (`apollo`, `mars`, `webb`, etc.).
- **center:** Originating NASA field center (categorical, e.g. `JPL`, `KSC`, `JSC`, `GSFC`).
- **date_created:** Media creation timestamp (`YYYY-MM-DD`).
- **year:** Extracted creation year used for numeric scaling and filtering.
- **title / description:** Asset title and full mission caption (`title_length`, `description_length`).
- **keywords / keyword_count:** Comma-separated subject tags and tag count.
- **thumb:** Preview thumbnail URL from `images-assets.nasa.gov`.

## Potential Applications

- Searching and browsing historical and modern NASA mission imagery with zero-broken-state handling.
- Inspecting daily global Earth satellite observations from NASA GIBS for any date (fires, true color, sea surface temperature, snow cover).
- Grouping archival NASA media metadata into interpretable thematic clusters without manual labeling.

## Learning Objectives

- Build responsive search interfaces with API `next`-link pagination, loading/empty states, and clickable keyword tag navigation.
- Integrate Leaflet WMTS satellite tile layers (`NASA GIBS`) with interactive date selection.
- Compare `KMeans` and `DBSCAN` unsupervised clustering inside a `StandardScaler` + `OneHotEncoder` preprocessing pipeline using silhouette scores.

## Dataset Characteristics

- **Source:** Official NASA Image and Video Library API (`https://images-api.nasa.gov/search`) and NASA GIBS (`https://gibs.earthdata.nasa.gov/wmts/`).
- **Records:** 997 curated archival NASA image records in `data/nasa_images_raw.csv`.
- **Format:** Tabular CSV (`cleaned_nasa_images.csv`) plus live REST API queries and WMTS map tiles.
- **Domain:** Aerospace media archives and Earth observation telemetry.

This project pairs reproducible unsupervised clustering in `EDA.ipynb` with a live multi-tab explorer in `app.py`.

## Live App

Explore the deployed interactive dashboard on Streamlit Community Cloud: https://ngfwwdbgranks7pjdsf2q2.streamlit.app/
