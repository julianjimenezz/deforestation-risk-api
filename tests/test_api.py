"""Endpoint tests.

No database is configured here on purpose: the suite also pins the contract
that the raster endpoints keep working when Postgres is absent, which is what
lets the container start before the database is ready.
"""

from __future__ import annotations

import pytest

from .conftest import CENTER_LAT, CENTER_LON, PIXEL_M, RUN_ID, SIZE_PX


class TestRuns:
    def test_lists_the_fixture_run(self, client):
        body = client.get("/runs").json()
        assert body["count"] == 1
        assert body["runs"][0]["id"] == RUN_ID

    def test_reports_grid_definition(self, client):
        run = client.get("/runs").json()["runs"][0]
        assert run["crs"] == "EPSG:9377"
        assert run["resolution_m"] == PIXEL_M
        assert run["size_px"] == [SIZE_PX, SIZE_PX]


class TestRiskAtPoint:
    def test_returns_the_class_under_the_coordinate(self, client):
        body = client.get(
            "/risk", params={"lon": CENTER_LON, "lat": CENTER_LAT, "run": RUN_ID}
        ).json()
        assert body["class"] == 3
        assert body["label"] == "moderado"
        assert body["is_forest"] is True

    def test_reprojects_from_wgs84(self, client):
        """A point 90 m north lands in the upper half, which is class 1.

        This only holds if the API reprojects to the grid CRS before sampling.
        """
        body = client.get(
            "/risk",
            params={"lon": CENTER_LON, "lat": CENTER_LAT + 0.001, "run": RUN_ID},
        ).json()
        assert body["class"] == 1
        assert body["label"] == "muy bajo"

    def test_rejects_coordinate_outside_the_extent(self, client):
        response = client.get(
            "/risk", params={"lon": 4.9, "lat": 52.3, "run": RUN_ID}
        )
        assert response.status_code == 422

    def test_unknown_run_lists_the_valid_ones(self, client):
        response = client.get(
            "/risk", params={"lon": CENTER_LON, "lat": CENTER_LAT, "run": "nope"}
        )
        assert response.status_code == 404
        assert RUN_ID in response.json()["detail"]

    @pytest.mark.parametrize("missing", ["lon", "lat", "run"])
    def test_requires_every_parameter(self, client, missing):
        params = {"lon": CENTER_LON, "lat": CENTER_LAT, "run": RUN_ID}
        del params[missing]
        assert client.get("/risk", params=params).status_code == 422


class TestDatabaseEndpoints:
    """Without DATABASE_URL these degrade to 503 instead of crashing."""

    def test_items_reports_unavailable(self, client):
        response = client.get(
            "/collections/risk/items",
            params={"run": RUN_ID, "bbox": "-70,0,-69,1"},
        )
        assert response.status_code == 503

    def test_summary_reports_unavailable(self, client):
        assert client.get(f"/runs/{RUN_ID}/summary").status_code == 503

    @pytest.mark.parametrize(
        "bbox",
        ["-70,0,-69", "a,b,c,d", "-69,1,-70,0"],
        ids=["too-few-values", "not-numbers", "min-above-max"],
    )
    def test_malformed_bbox_is_rejected_before_the_database(self, client, bbox):
        """Validation must come first, or a bad bbox would look like an outage."""
        response = client.get(
            "/collections/risk/items", params={"run": RUN_ID, "bbox": bbox}
        )
        assert response.status_code == 400


class TestHealth:
    def test_reports_loaded_runs_and_database_state(self, client):
        body = client.get("/health").json()
        assert body["status"] == "ok"
        assert body["runs_loaded"] == 1
        assert body["database"] == "not configured"
