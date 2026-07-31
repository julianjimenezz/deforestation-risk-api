"""Escritura de rasters silver sobre la grilla maestra.

Cada pipeline escribe en su propia subcarpeta dentro de ``data/silver`` para que
los productos no se mezclen:

    data/silver/
        deforestacion/  deforestacion_acumulada_2012_2022.tif
        rios/           rios_buffer_15km.tif
        vias/           vias_buffer_5km.tif
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window

from utils.grid import Extent, ruta_proyecto

log = logging.getLogger("raster")


def reproyectar_a_grilla(
    uri: str,
    extent: Extent,
    resampling: Resampling = Resampling.bilinear,
    src_crs: str | None = None,
    block_rows: int = 2048,
) -> np.ndarray:
    """Reproyecta un raster de origen a la grilla maestra, por bloques.

    Devuelve un array float32 (H, W) alineado al extent. Los pixeles fuera de la
    cobertura del origen quedan como NaN, para distinguir 'sin dato' de un valor
    real. Pensado para covariables continuas (pendiente, distancia, clima...):
    el remuestreo por defecto es bilinear.
    """
    salida = np.full((extent.height, extent.width), np.nan, dtype="float32")
    with rasterio.open(uri) as src:
        crs = src.crs or src_crs
        if src.crs is None:
            log.warning("%s no declara CRS, se asume %s", uri, src_crs)

        vrt_opts = dict(
            src_crs=crs,
            crs=extent.crs,
            transform=extent.transform,
            width=extent.width,
            height=extent.height,
            resampling=resampling,
            nodata=np.nan,
        )
        if src.nodata is not None:
            vrt_opts["src_nodata"] = src.nodata

        with WarpedVRT(src, **vrt_opts) as vrt:
            for fila in range(0, extent.height, block_rows):
                n = min(block_rows, extent.height - fila)
                salida[fila:fila + n] = vrt.read(
                    1, window=Window(0, fila, extent.width, n)
                )
    return salida


def ruta_salida(cfg: dict[str, Any], seccion: dict[str, Any], **formato) -> Path:
    """Arma ``silver.dir / <subdir> / <salida>`` y crea la carpeta si falta."""
    carpeta = ruta_proyecto(cfg["silver"]["dir"]) / seccion["subdir"]
    carpeta.mkdir(parents=True, exist_ok=True)
    return carpeta / seccion["salida"].format(**formato)


def escribir_raster(
    array: np.ndarray,
    extent: Extent,
    salida: Path,
    cfg: dict[str, Any],
    descripcion_banda: str,
    tags: dict[str, Any] | None = None,
) -> Path:
    """Guarda un array sobre la grilla maestra como GeoTIFF comprimido."""
    silver = cfg["silver"]
    perfil = dict(
        driver="GTiff",
        height=extent.height,
        width=extent.width,
        count=1,
        dtype=array.dtype.name,
        crs=extent.crs,
        transform=extent.transform,
        compress=silver.get("compresion", "DEFLATE"),
        tiled=True,
        blockxsize=512,
        blockysize=512,
        BIGTIFF="IF_SAFER",
    )
    if silver.get("nodata") is not None:
        perfil["nodata"] = silver["nodata"]

    with rasterio.open(salida, "w", **perfil) as dst:
        dst.write(array, 1)
        dst.set_band_description(1, descripcion_banda)
        if tags:
            dst.update_tags(**{k: str(v) for k, v in tags.items()})

    log.info("Raster silver escrito: %s (%.1f MB)", salida, salida.stat().st_size / 1e6)
    return salida
