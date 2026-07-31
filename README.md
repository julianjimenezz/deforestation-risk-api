# Deforestation Risk API

[![CI](https://github.com/julianjimenezz/deforestation-risk-api/actions/workflows/ci.yml/badge.svg?branch=portfolio)](https://github.com/julianjimenezz/deforestation-risk-api/actions/workflows/ci.yml)

A production-oriented geospatial service that turns a deforestation risk model
into queryable infrastructure. Instead of shipping several-hundred-MB GeoTIFFs
and requiring QGIS on the other end, clients query a coordinate over HTTP and
get an answer in milliseconds.

Built on Colombian Amazon forest-change data (SMByC-IDEAM), Copernicus-derived
covariates, and a 30 x 30 m grid in EPSG:9377.

---

## What it does

```bash
GET /risk?lon=-69.611&lat=0.792&run=pitu_rf_2023

{
  "run": "pitu_rf_2023",
  "lon": -69.611,
  "lat": 0.792,
  "class": 1,
  "label": "muy bajo",
  "is_forest": true
}
```

The service reads the classified risk rasters directly. `rasterio` keeps each
file memory-mapped and reads only the bytes covering the requested pixel, so
response time is independent of file size — the same property that lets these
datasets move to object storage unchanged.

## Quickstart

```bash
pip install -r requirements.txt
uvicorn api:app --reload
```

Then open <http://localhost:8000/docs> for the generated OpenAPI UI.

## Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/runs` | Available model runs, with CRS, resolution, size and bounds |
| `GET` | `/risk` | Risk class at a WGS84 coordinate |
| `GET` | `/health` | Service health and number of loaded runs |

Runs are **discovered from the filesystem**, not hardcoded — a new model output
dropped into `data/gold/` is served immediately. Coordinates are accepted in
WGS84 and reprojected internally, so clients never need to know the projection
the model works in.

---

## The model behind it

A pixel-level binary classifier predicting whether a 30 x 30 m cell will be
deforested. Trained on VAPUES (Colombian Amazon), applied to other project
areas without retraining.

**Target:** cumulative deforestation 2012–2022 (SMByC-IDEAM surface-change rasters).

**Predictors:** distance to rivers, roads, coca cultivation and populated
places, plus terrain slope.

Two interchangeable estimators share the same features and the same spatial
holdout: logistic regression (default) and random forest.

### Architecture

The processing pipeline follows a medallion layout:

| Layer | Contents | Produced by |
|---|---|---|
| `bronze` | Raw inputs as received (zip, shp, geojson, tif) | — |
| `silver` | One raster per variable, aligned to a common grid | `src/geo_project/pipeline/` |
| `gold` | Training table, probability maps, risk classes, reports | `src/geo_project/model/` |
| `models` | Serialised estimators and metadata | `train.py`, `train_rf.py` |

The master grid is **computed, not inherited**: `utils/grid.py` reprojects the
study polygon to EPSG:9377, takes its bounding box, applies a buffer and snaps
to the target resolution. Every pipeline calls the same function, so all silver
layers stack cell-for-cell with no resampling.

### Calibration

The model trains on a balanced 50/50 sample, which would put its baseline at
~0.5 rather than the real prevalence. `train.py` measures actual prevalence
inside the training polygon (1.47%) and stores a King-Zeng offset that
`predict.py` adds to the logit, making the output readable as an absolute
probability. Coefficients are untouched, so risk ordering is unchanged
(ROC-AUC ≈ 0.84).

Validation uses a **spatial block holdout** — 30% of 10 km blocks, not random
pixels — to avoid inflating metrics through spatial autocorrelation.

### Relative risk

Absolute probabilities are hard to read. Dividing by measured prevalence gives
a scale where **1x is the average risk of the reference territory**:

| Area | Forest 2023 | ≥ 1x | % |
|---|---|---|---|
| Makaro | 188,401 ha | 25,390 ha | 13.48% |
| Pitu | 336,188 ha | 7,422 ha | 2.21% |
| AZIRPA | 246,283 ha | 572 ha | 0.23% |

Because the baseline is shared, project areas are directly comparable — which
percentile-based cutoffs would not allow.

---

## Roadmap

This branch tracks the engineering work of turning the model into a service.

- [x] FastAPI service with filesystem-driven run discovery
- [x] Vectorise risk classes into PostGIS with a GiST index
- [x] Bounding-box endpoint shaped like OGC API – Features
- [x] `Dockerfile` and `docker-compose` for local development
- [x] `pytest` suite and GitHub Actions CI
- [ ] Cloud-Optimized GeoTIFFs on S3, read via `/vsis3/`
- [ ] Load testing, with p95 latency documented
- [ ] Continuous deployment to a hosted environment

## Stack

Python · FastAPI · rasterio · GeoPandas · GDAL · pyproj · scikit-learn ·
NumPy · PostGIS *(in progress)*

## Data

`data/` and `models/` are excluded from version control (~5.7 GB). The pipeline
regenerates them from the sources documented in `config/settings.yaml`.
