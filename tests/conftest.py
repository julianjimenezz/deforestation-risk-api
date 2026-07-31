"""Shared fixtures.

The real gold layer is 5.7 GB and gitignored, so CI never sees it. Instead the
suite writes a tiny classified raster with the same shape as the real ones --
same CRS, same 30 m pixel, same filename convention -- and points the API at
it through GOLD_DIR. Tests then assert on values they control.
"""

from __future__ import annotations

import importlib
import os

import numpy as np
import pytest
import rasterio
from fastapi.testclient import TestClient
from pyproj import Transformer
from rasterio.transform import from_origin

# A coordinate inside the real study region, so the fixture sits on plausible
# projected values rather than an arbitrary corner of the CRS.
CENTER_LON, CENTER_LAT = -69.611, 0.792
RUN_ID = "testarea_2023"
PIXEL_M = 30
SIZE_PX = 10


@pytest.fixture(scope="session")
def gold_dir(tmp_path_factory):
    """A 10x10 classified raster standing in for data/gold/."""
    directory = tmp_path_factory.mktemp("gold")

    to_grid = Transformer.from_crs("EPSG:4326", "EPSG:9377", always_xy=True)
    cx, cy = to_grid.transform(CENTER_LON, CENTER_LAT)

    half = (SIZE_PX / 2) * PIXEL_M
    transform = from_origin(cx - half, cy + half, PIXEL_M, PIXEL_M)

    # Top half "muy bajo", bottom half "moderado". The centre coordinate lands
    # in row 5, so a query there must come back as class 3.
    band = np.zeros((SIZE_PX, SIZE_PX), dtype="uint8")
    band[:5, :] = 1
    band[5:, :] = 3

    path = directory / f"clases_riesgo_{RUN_ID.split('_')[0]}_bosque_2023.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=SIZE_PX,
        width=SIZE_PX,
        count=1,
        dtype="uint8",
        crs="EPSG:9377",
        transform=transform,
        nodata=0,
    ) as dst:
        dst.write(band, 1)

    return directory


@pytest.fixture(scope="session")
def client(gold_dir):
    """TestClient bound to the fixture rasters, with no database configured."""
    os.environ["GOLD_DIR"] = str(gold_dir)
    os.environ.pop("DATABASE_URL", None)

    # Reload so module-level dataset discovery picks up GOLD_DIR.
    import api

    importlib.reload(api)
    api._engine.cache_clear()

    with TestClient(api.app) as test_client:
        yield test_client
