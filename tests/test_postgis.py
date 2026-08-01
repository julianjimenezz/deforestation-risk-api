"""Integration tests for the database-backed endpoints.

These need a live PostGIS, so they are skipped unless TEST_DATABASE_URL is set.
That keeps `pytest` on a laptop with no database green while still gating the
SQL path in CI, where a Postgres service container is available.

Every assertion here corresponds to a bug that reached a running system because
this path had no coverage: the loader wrote to a column the schema never
created, and EPSG:9377 was missing from spatial_ref_sys, which broke
ST_Transform while leaving inserts and ST_Area working.
"""

from __future__ import annotations

import importlib
import os

import pytest
from sqlalchemy import create_engine, text

from .conftest import CENTER_LAT, CENTER_LON, RUN_ID

DB_URL = os.getenv("TEST_DATABASE_URL")

pytestmark = pytest.mark.skipif(
    not DB_URL, reason="TEST_DATABASE_URL is not set; skipping PostGIS integration"
)

# The fixture raster is 300 x 300 m. A hundredth of a degree is roughly a
# kilometre here, so this box contains it comfortably.
BBOX = f"{CENTER_LON - 0.01},{CENTER_LAT - 0.01},{CENTER_LON + 0.01},{CENTER_LAT + 0.01}"


@pytest.fixture(scope="module")
def engine():
    return create_engine(DB_URL)


@pytest.fixture(scope="module")
def loaded(gold_dir, engine):
    """Vectorise the fixture raster into PostGIS through the real loader.

    Exercising `load_to_postgis` itself, rather than inserting rows by hand, is
    the point: the column-name mismatch lived in the loader, so a fixture that
    bypassed it would have reproduced nothing.
    """
    import load_to_postgis as loader

    loader.ensure_schema(engine)
    raster = next(gold_dir.glob("clases_riesgo_*_bosque_*.tif"))
    count = loader.load(RUN_ID, raster, engine)

    yield count

    with engine.begin() as conn:
        conn.execute(text("DELETE FROM risk_polygons WHERE run = :run"), {"run": RUN_ID})


@pytest.fixture(scope="module")
def db_client(gold_dir, loaded):
    """TestClient with a database configured, unlike the default `client`."""
    os.environ["GOLD_DIR"] = str(gold_dir)
    os.environ["DATABASE_URL"] = DB_URL

    import api

    importlib.reload(api)
    api._engine.cache_clear()

    from fastapi.testclient import TestClient

    with TestClient(api.app) as test_client:
        yield test_client

    # Restore the no-database world so test ordering cannot leak a live engine
    # into the suite that asserts the 503 fallbacks.
    os.environ.pop("DATABASE_URL", None)
    importlib.reload(api)
    api._engine.cache_clear()


class TestSchema:
    def test_seeds_the_grid_srid(self, loaded, engine):
        """ST_Transform needs EPSG:9377 in spatial_ref_sys; PostGIS 3.4 lacks it."""
        with engine.connect() as conn:
            found = conn.execute(
                text("SELECT count(*) FROM spatial_ref_sys WHERE srid = 9377")
            ).scalar()
        assert found == 1

    def test_loader_writes_the_column_the_api_queries(self, loaded, engine):
        """The table declares `geom`; GeoPandas defaults to `geometry`."""
        with engine.connect() as conn:
            columns = {
                row[0]
                for row in conn.execute(
                    text(
                        "SELECT column_name FROM information_schema.columns "
                        "WHERE table_name = 'risk_polygons'"
                    )
                )
            }
        assert "geom" in columns
        assert "geometry" not in columns

    def test_polygons_were_loaded(self, loaded):
        assert loaded > 0


class TestBoundingBox:
    def test_returns_a_feature_collection(self, db_client):
        body = db_client.get(
            "/collections/risk/items", params={"run": RUN_ID, "bbox": BBOX}
        ).json()
        assert body["type"] == "FeatureCollection"
        assert body["numberReturned"] > 0
        assert body["features"][0]["geometry"]["type"] == "Polygon"

    def test_reprojects_geometries_to_wgs84(self, db_client):
        """Storage is in metres; the response must come back in degrees."""
        body = db_client.get(
            "/collections/risk/items", params={"run": RUN_ID, "bbox": BBOX}
        ).json()
        lon, lat = body["features"][0]["geometry"]["coordinates"][0][0]
        assert lon == pytest.approx(CENTER_LON, abs=0.01)
        assert lat == pytest.approx(CENTER_LAT, abs=0.01)

    def test_honours_the_limit(self, db_client):
        body = db_client.get(
            "/collections/risk/items",
            params={"run": RUN_ID, "bbox": BBOX, "limit": 1},
        ).json()
        assert body["numberReturned"] == 1

    def test_still_rejects_a_malformed_bbox(self, db_client):
        """400, not 503: a bad request stays the client's problem with a DB up."""
        response = db_client.get(
            "/collections/risk/items", params={"run": RUN_ID, "bbox": "1,2,3"}
        )
        assert response.status_code == 400


class TestSummary:
    def test_reports_hectares_by_class(self, db_client):
        body = db_client.get(f"/runs/{RUN_ID}/summary").json()
        assert body["run"] == RUN_ID
        assert body["total_hectares"] > 0
        assert {c["class"] for c in body["classes"]} == {1, 3}

    def test_total_matches_the_fixture_area(self, db_client):
        """10 x 10 pixels of 30 m = 90,000 m2 = 9 ha, all of it classified."""
        body = db_client.get(f"/runs/{RUN_ID}/summary").json()
        assert body["total_hectares"] == pytest.approx(9.0, abs=0.01)


class TestHealth:
    def test_reports_the_database_as_reachable(self, db_client):
        assert db_client.get("/health").json()["database"] == "ok"
