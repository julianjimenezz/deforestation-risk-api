"""
Load classified risk rasters into PostGIS as vector polygons.

The risk classes are categorical (6 classes + nodata), so they belong in the
database as polygons, not pixels: contiguous cells of the same class collapse
into one geometry, and a spatial index answers "which class covers this point"
in milliseconds regardless of how large the original raster was.

Continuous products (probability, relative risk) stay as Cloud-Optimized
GeoTIFFs -- rasters do not belong in a relational database.

    python load_to_postgis.py --list
    python load_to_postgis.py --run pitu_rf_2023
    python load_to_postgis.py --all --sieve 4
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import geopandas as gpd
import rasterio
from rasterio.features import shapes, sieve
from shapely.geometry import shape
from sqlalchemy import create_engine, text

GOLD = Path(__file__).parent / "data" / "gold"
TABLE = "risk_polygons"

CLASS_NAMES = {
    1: "muy bajo",
    2: "bajo",
    3: "moderado",
    4: "alto",
    5: "muy alto",
    6: "critico",
}

DEFAULT_URL = "postgresql+psycopg://risk:devonly@localhost:5432/risk"

# EPSG:9377 is newer than the spatial_ref_sys table shipped with PostGIS 3.4.
# Storing geometries works without it, but ST_Transform -- and therefore the
# bbox endpoint -- fails with "Cannot find SRID (9377)". db/init also seeds it;
# this covers managed databases (Neon, RDS) where the init scripts never run.
ENSURE_SRID = """
INSERT INTO spatial_ref_sys (srid, auth_name, auth_srid, proj4text, srtext)
SELECT 9377, 'EPSG', 9377,
    '+proj=tmerc +lat_0=4 +lon_0=-73 +k=0.9992 +x_0=5000000 +y_0=2000000 '
    '+ellps=GRS80 +units=m +no_defs',
    'PROJCS["MAGNA-SIRGAS 2018 / Origen-Nacional",GEOGCS["MAGNA-SIRGAS 2018",'
    'DATUM["Marco_Geocentrico_Nacional_de_Referencia_2018",SPHEROID["GRS 1980",'
    '6378137,298.257222101,AUTHORITY["EPSG","7019"]],AUTHORITY["EPSG","1329"]],'
    'PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],UNIT["degree",'
    '0.0174532925199433,AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","20046"]],'
    'PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",4],'
    'PARAMETER["central_meridian",-73],PARAMETER["scale_factor",0.9992],'
    'PARAMETER["false_easting",5000000],PARAMETER["false_northing",2000000],'
    'UNIT["metre",1,AUTHORITY["EPSG","9001"]],AUTHORITY["EPSG","9377"]]'
WHERE NOT EXISTS (SELECT 1 FROM spatial_ref_sys WHERE srid = 9377)
"""


def discover_runs() -> dict[str, Path]:
    """Map run id -> raster path, from the filenames in data/gold/."""
    runs: dict[str, Path] = {}
    for path in sorted(GOLD.glob("clases_riesgo_*_bosque_*.tif")):
        area, year = path.stem.replace("clases_riesgo_", "").split("_bosque_")
        runs[f"{area}_{year}"] = path
    return runs


def vectorize(path: Path, min_pixels: int = 0) -> gpd.GeoDataFrame:
    """Turn a classified raster into polygons, one per contiguous class region.

    `min_pixels` applies rasterio's sieve filter first, which absorbs regions
    smaller than that into their largest neighbour. Speckle is an artefact of
    per-pixel classification, and removing it can cut the polygon count by an
    order of magnitude without changing the map's meaning.
    """
    with rasterio.open(path) as src:
        band = src.read(1)
        crs = src.crs
        transform = src.transform

        if min_pixels > 0:
            band = sieve(band, size=min_pixels)

        # 0 is nodata: outside the study polygon, or not forest in the base year.
        records = [
            {"risk_class": int(value), "geometry": shape(geom)}
            for geom, value in shapes(band, mask=band != 0, transform=transform)
        ]

    gdf = gpd.GeoDataFrame(records, crs=crs)
    gdf["label"] = gdf["risk_class"].map(CLASS_NAMES)
    return gdf


def load(run: str, path: Path, engine, min_pixels: int = 0) -> int:
    """Vectorise one run and replace its rows in the table."""
    print(f"  vectorising {path.name} ...", flush=True)
    gdf = vectorize(path, min_pixels=min_pixels)

    area, year = run.rsplit("_", 1)
    gdf["run"] = run
    gdf["area"] = area
    gdf["year"] = int(year)

    # GeoPandas names its geometry column "geometry"; the table declares "geom",
    # which is what the API queries. Without this rename to_postgis looks for a
    # "geometry" column that the schema never created.
    gdf = gdf.rename_geometry("geom")

    with engine.begin() as conn:
        conn.execute(
            # TABLE is a module constant and run is bound, not interpolated.
            text(f"DELETE FROM {TABLE} WHERE run = :run"),
            {"run": run},
        )

    gdf.to_postgis(TABLE, engine, if_exists="append", index=False)
    print(f"  loaded {len(gdf):,} polygons for '{run}'")
    return len(gdf)


def ensure_schema(engine) -> None:
    """Create the table and its indexes if they are not there yet.

    The GiST index on geom is what makes bbox queries fast; without it every
    lookup is a sequential scan over the whole table.
    """
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS postgis"))
        conn.execute(text(ENSURE_SRID))
        conn.execute(
            text(
                f"""
                CREATE TABLE IF NOT EXISTS {TABLE} (
                    id          bigserial PRIMARY KEY,
                    run         text NOT NULL,
                    area        text NOT NULL,
                    year        integer NOT NULL,
                    risk_class  smallint NOT NULL,
                    label       text,
                    geom        geometry(Polygon, 9377) NOT NULL
                )
                """
            )
        )
        conn.execute(
            text(
                f"CREATE INDEX IF NOT EXISTS {TABLE}_geom_idx "
                f"ON {TABLE} USING GIST (geom)"
            )
        )
        conn.execute(
            text(f"CREATE INDEX IF NOT EXISTS {TABLE}_run_idx ON {TABLE} (run)")
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", help="Run id to load, e.g. pitu_rf_2023")
    parser.add_argument("--all", action="store_true", help="Load every run found")
    parser.add_argument("--list", action="store_true", help="List runs and exit")
    parser.add_argument(
        "--sieve",
        type=int,
        default=0,
        metavar="N",
        help="Drop regions smaller than N pixels before vectorising (0 = keep all)",
    )
    parser.add_argument(
        "--database-url",
        default=os.getenv("DATABASE_URL", DEFAULT_URL),
        help="SQLAlchemy URL (defaults to $DATABASE_URL)",
    )
    args = parser.parse_args()

    runs = discover_runs()
    if not runs:
        raise SystemExit(f"No classified rasters found in {GOLD}")

    if args.list:
        print(f"{len(runs)} run(s) available:")
        for name, path in runs.items():
            print(f"  {name:<20} {path.name}")
        return

    if args.all:
        selected = runs
    elif args.run:
        if args.run not in runs:
            raise SystemExit(f"Unknown run '{args.run}'. Available: {sorted(runs)}")
        selected = {args.run: runs[args.run]}
    else:
        raise SystemExit("Pass --run <id>, --all, or --list")

    engine = create_engine(args.database_url)
    ensure_schema(engine)

    total = 0
    for name, path in selected.items():
        total += load(name, path, engine, min_pixels=args.sieve)

    print(f"\nDone. {total:,} polygons in '{TABLE}'.")


if __name__ == "__main__":
    main()
