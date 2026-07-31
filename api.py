"""
Deforestation Risk API.

Serves the model outputs in `data/gold/` over HTTP: instead of opening a
several-hundred-MB GeoTIFF in QGIS, any client can query the risk class of a
coordinate and get an answer in milliseconds.

    uvicorn api:app --reload
    -> http://localhost:8000/docs
"""

from pathlib import Path

import rasterio
from fastapi import FastAPI, HTTPException, Query
from pyproj import Transformer

GOLD = Path(__file__).parent / "data" / "gold"

# Legend written by clasificar_riesgo.py.
# 0 is nodata: either outside the study polygon or not forest in the base year.
CLASS_NAMES = {
    0: "sin categoria",
    1: "muy bajo",
    2: "bajo",
    3: "moderado",
    4: "alto",
    5: "muy alto",
    6: "critico",
}

app = FastAPI(
    title="Deforestation Risk API",
    description=(
        "Point queries against deforestation risk classes produced by a "
        "logistic regression / random forest model trained on VAPUES "
        "(Colombian Amazon, 2012-2022 forest change). Risk is relative to the "
        "reference territory: 1x = average risk, 3x = three times the average."
    ),
    version="0.1.0",
)


def _discover_runs() -> dict[str, Path]:
    """Find available model runs from the filenames in `data/gold/`.

    No hardcoded list: a new run shows up in the API as soon as its raster
    lands in the folder. The id is taken straight from the filename.

        clases_riesgo_pitu_rf_bosque_2023.tif  ->  "pitu_rf_2023"
    """
    runs: dict[str, Path] = {}
    for path in sorted(GOLD.glob("clases_riesgo_*_bosque_*.tif")):
        area, year = path.stem.replace("clases_riesgo_", "").split("_bosque_")
        runs[f"{area}_{year}"] = path
    return runs


RUNS = _discover_runs()

# One open dataset per run. rasterio keeps the file memory-mapped and reads
# only the bytes of the requested pixel, so response time is independent of
# file size -- which is also what lets these move to S3 unchanged later.
_DATASETS = {name: rasterio.open(path) for name, path in RUNS.items()}
_TRANSFORMERS = {
    name: Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
    for name, src in _DATASETS.items()
}


@app.get("/runs", summary="List available model runs")
def list_runs():
    """Return every run served by this instance, with its grid definition."""
    return {
        "count": len(_DATASETS),
        "runs": [
            {
                "id": name,
                "file": RUNS[name].name,
                "crs": str(src.crs),
                "resolution_m": abs(src.transform.a),
                "size_px": [src.width, src.height],
                "bounds": list(src.bounds),
            }
            for name, src in _DATASETS.items()
        ],
    }


@app.get("/risk", summary="Risk class at a coordinate")
def risk_at_point(
    lon: float = Query(..., description="Longitude in decimal degrees (EPSG:4326)"),
    lat: float = Query(..., description="Latitude in decimal degrees (EPSG:4326)"),
    run: str = Query(..., description="Run id from /runs, e.g. pitu_rf_2023"),
):
    """Return the risk class of the 30 x 30 m pixel containing the point.

    The coordinate is reprojected from WGS84 to the run's CRS before sampling,
    so clients never need to know the projection the model works in.
    """
    if run not in _DATASETS:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown run '{run}'. Available: {sorted(_DATASETS)}",
        )

    src = _DATASETS[run]
    x, y = _TRANSFORMERS[run].transform(lon, lat)

    left, bottom, right, top = src.bounds
    if not (left <= x <= right and bottom <= y <= top):
        raise HTTPException(
            status_code=422, detail="Coordinate falls outside this run's extent"
        )

    risk_class = int(next(src.sample([(x, y)]))[0])
    return {
        "run": run,
        "lon": lon,
        "lat": lat,
        "class": risk_class,
        "label": CLASS_NAMES.get(risk_class, "desconocida"),
        "is_forest": risk_class != 0,
    }


@app.get("/health", summary="Service health")
def health():
    return {"status": "ok", "runs_loaded": len(_DATASETS)}
