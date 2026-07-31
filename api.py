"""
Deforestation Risk API.

Serves the model outputs in `data/gold/` over HTTP: instead of opening a
several-hundred-MB GeoTIFF in QGIS, any client can query the risk class of a
coordinate and get an answer in milliseconds.

Two backends, on purpose:

  * point queries read the classified raster directly through rasterio
  * area queries read polygons from PostGIS, where a GiST index makes bbox
    lookups fast and the data can be served as OGC API - Features

The database is optional. Without DATABASE_URL the raster endpoints work
exactly the same and the PostGIS ones report 503.

    uvicorn api:app --reload
    -> http://localhost:8000/docs
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import rasterio
from fastapi import FastAPI, HTTPException, Query
from pyproj import Transformer
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

# Overridable so the test suite can point at a fixture directory: CI has no
# data/ (it is gitignored, 5.7 GB) and builds its own small rasters instead.
GOLD = Path(os.getenv("GOLD_DIR", Path(__file__).parent / "data" / "gold"))
TABLE = "risk_polygons"
GRID_SRID = 9377  # MAGNA-SIRGAS / Origen-Nacional, the CRS the model works in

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
        "Queries against deforestation risk classes produced by a logistic "
        "regression / random forest model trained on VAPUES (Colombian "
        "Amazon, 2012-2022 forest change). Risk is relative to the reference "
        "territory: 1x = average risk, 3x = three times the average."
    ),
    version="0.2.0",
)


# --------------------------------------------------------------------------
# Raster backend
# --------------------------------------------------------------------------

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


# --------------------------------------------------------------------------
# Database backend (optional)
# --------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _engine() -> Engine | None:
    """Build the SQLAlchemy engine once, or None if no DATABASE_URL is set.

    Lazy on purpose: the service must start and serve raster queries even when
    there is no database around, which is what makes local development and the
    container healthcheck independent of Postgres being up.
    """
    url = os.getenv("DATABASE_URL")
    return create_engine(url, pool_pre_ping=True) if url else None


def _require_db() -> Engine:
    engine = _engine()
    if engine is None:
        raise HTTPException(
            status_code=503,
            detail="No database configured. Set DATABASE_URL to enable this endpoint.",
        )
    return engine


def _parse_bbox(bbox: str) -> tuple[float, float, float, float]:
    parts = bbox.split(",")
    if len(parts) != 4:
        raise HTTPException(
            status_code=400, detail="bbox must be 'minLon,minLat,maxLon,maxLat'"
        )
    try:
        minx, miny, maxx, maxy = (float(p) for p in parts)
    except ValueError:
        # `from None`: the parse error is noise, the client just sent bad input.
        raise HTTPException(
            status_code=400, detail="bbox values must be numbers"
        ) from None
    if minx >= maxx or miny >= maxy:
        raise HTTPException(status_code=400, detail="bbox min must be below max")
    return minx, miny, maxx, maxy


# --------------------------------------------------------------------------
# Endpoints
# --------------------------------------------------------------------------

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


@app.get("/collections/risk/items", summary="Risk polygons in a bounding box")
def risk_items(
    run: str = Query(..., description="Run id, e.g. pitu_rf_2023"),
    bbox: str = Query(..., description="minLon,minLat,maxLon,maxLat in WGS84"),
    limit: int = Query(500, ge=1, le=10000),
):
    """Risk polygons intersecting a bounding box, as a GeoJSON FeatureCollection.

    Follows the shape of OGC API - Features: a `bbox` in CRS84, a `limit`, and
    geometries returned in WGS84 regardless of the storage CRS.

    The `&&` operator is what makes this fast -- it compares bounding boxes
    through the GiST index instead of testing every geometry in the table.
    """
    # Validate the request before checking the backend: a malformed bbox is
    # the client's problem (400) and must not be reported as an outage (503).
    minx, miny, maxx, maxy = _parse_bbox(bbox)
    engine = _require_db()

    sql = text(
        f"""
        SELECT id, run, risk_class, label,
               ST_AsGeoJSON(ST_Transform(geom, 4326)) AS geometry
        FROM {TABLE}
        WHERE run = :run
          AND geom && ST_Transform(
                ST_MakeEnvelope(:minx, :miny, :maxx, :maxy, 4326), :srid)
        LIMIT :limit
        """  # TABLE is a module constant; every value is a bound parameter.
    )

    try:
        with engine.connect() as conn:
            rows = conn.execute(
                sql,
                {
                    "run": run,
                    "minx": minx,
                    "miny": miny,
                    "maxx": maxx,
                    "maxy": maxy,
                    "srid": GRID_SRID,
                    "limit": limit,
                },
            ).mappings().all()
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=503, detail=f"Database unavailable: {exc}"
        ) from exc

    return {
        "type": "FeatureCollection",
        "numberReturned": len(rows),
        "features": [
            {
                "type": "Feature",
                "id": row["id"],
                "geometry": json.loads(row["geometry"]),
                "properties": {
                    "run": row["run"],
                    "class": row["risk_class"],
                    "label": row["label"],
                },
            }
            for row in rows
        ],
    }


@app.get("/runs/{run}/summary", summary="Area by risk class")
def run_summary(run: str):
    """Hectares and polygon count per risk class, computed in the database.

    ST_Area runs on the projected geometry, so the result is in square metres
    without any client-side reprojection.
    """
    engine = _require_db()

    sql = text(
        f"""
        SELECT risk_class, label,
               COUNT(*)                AS polygons,
               SUM(ST_Area(geom)) / 10000.0 AS hectares
        FROM {TABLE}
        WHERE run = :run
        GROUP BY risk_class, label
        ORDER BY risk_class
        """  # TABLE is a module constant; every value is a bound parameter.
    )

    try:
        with engine.connect() as conn:
            rows = conn.execute(sql, {"run": run}).mappings().all()
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=503, detail=f"Database unavailable: {exc}"
        ) from exc

    if not rows:
        raise HTTPException(
            status_code=404, detail=f"No polygons loaded for run '{run}'"
        )

    classes = [
        {
            "class": row["risk_class"],
            "label": row["label"],
            "polygons": row["polygons"],
            "hectares": round(float(row["hectares"]), 2),
        }
        for row in rows
    ]
    return {
        "run": run,
        "total_hectares": round(sum(c["hectares"] for c in classes), 2),
        "classes": classes,
    }


@app.get("/health", summary="Service health")
def health():
    """Liveness plus which backends are actually available."""
    database = "not configured"
    engine = _engine()
    if engine is not None:
        try:
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            database = "ok"
        except SQLAlchemyError:
            database = "unreachable"

    return {
        "status": "ok",
        "runs_loaded": len(_DATASETS),
        "database": database,
    }
