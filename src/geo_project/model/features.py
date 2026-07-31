"""Definicion unica de las covariables del modelo.

El entrenamiento LEE los rasters silver ya generados; la inferencia los
RECONSTRUYE sobre el poligono destino. Para que ambas rutas produzcan la misma
variable, las dos pasan por aqui:

    ruta_feature(cfg, clave)          -> Path del raster silver de esa feature
    construir_feature(cfg, clave, ext)-> np.ndarray de la feature sobre 'ext'
    ruta_target(cfg)                  -> Path del raster de deforestacion (y)

``construir_feature`` reutiliza exactamente las mismas funciones nucleo que los
pipelines (cargar_capa, rasterizar_distancia, reproyectar_a_grilla), asi que un
raster reconstruido para otra area es identico en definicion al de silver.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
from rasterio.enums import Resampling

from utils import (
    Extent,
    cargar_capa,
    rasterizar_buffer,
    rasterizar_distancia,
    reproyectar_a_grilla,
    ruta_proyecto,
    ruta_salida,
)

log = logging.getLogger("features")


def ruta_feature(cfg: dict[str, Any], clave: str) -> Path:
    """Path del raster silver de la feature ``clave`` (silver.dir/subdir/salida)."""
    return ruta_salida(cfg, cfg[clave])


def ruta_target(cfg: dict[str, Any]) -> Path:
    """Path del raster de deforestacion (variable respuesta)."""
    return ruta_salida(
        cfg, cfg["deforestacion"],
        inicio=cfg["periodo"]["inicio"], fin=cfg["periodo"]["fin"],
    )


def _construir_vectorial(cfg: dict[str, Any], clave: str, extent: Extent) -> np.ndarray:
    """Feature de una capa vectorial (rios, vias, coca, mineria)."""
    seccion = cfg[clave]
    tipo = seccion.get("tipo_salida", "binario")
    margen = float(seccion.get("margen_distancia_m", 10000)) if tipo == "distancia" \
        else float(seccion.get("buffer_m", 0))

    try:
        gdf = cargar_capa(seccion, extent, margen, clave)
    except ValueError as exc:
        valor_sin_geometrias = seccion.get("valor_si_sin_geometrias")
        if valor_sin_geometrias is None or not str(exc).startswith("Ninguna geometria"):
            raise
        log.warning(
            "Feature '%s': sin geometrias en el area de inferencia; "
            "se rellena con valor constante %s.",
            clave, valor_sin_geometrias,
        )
        return np.full((extent.height, extent.width), float(valor_sin_geometrias), dtype="float32")

    if clave == "coca":
        # Mismo prefiltro de presencia que el pipeline (evita depender del script).
        from geo_project.pipeline.coca import _filtro_presencia
        gdf = _filtro_presencia(cfg)(gdf)

    if tipo == "distancia":
        return rasterizar_distancia(gdf, extent, margen)
    return rasterizar_buffer(gdf, extent, margen, seccion.get("all_touched", False))


def _construir_pendiente(cfg: dict[str, Any], extent: Extent) -> np.ndarray:
    """Feature de pendiente (raster continuo reproyectado)."""
    seccion = cfg["pendiente"]
    src = ruta_proyecto(seccion["path"])
    pend = reproyectar_a_grilla(
        str(src), extent,
        resampling=Resampling.bilinear,
        src_crs=cfg["proyecto"].get("crs_origen_por_defecto"),
        block_rows=int(cfg.get("procesamiento", {}).get("block_rows", 2048)),
    )
    if seccion.get("tipo_salida", "binario") == "continuo":
        return np.nan_to_num(pend, nan=0.0).astype("float32")
    umbral = float(seccion["umbral_grados"])
    return (pend > umbral).astype("uint8")


def construir_feature(cfg: dict[str, Any], clave: str, extent: Extent) -> np.ndarray:
    """Reconstruye la feature ``clave`` sobre ``extent`` (para inferencia)."""
    log.info("Construyendo feature '%s' sobre la grilla destino...", clave)
    if clave == "pendiente":
        return _construir_pendiente(cfg, extent)
    return _construir_vectorial(cfg, clave, extent)
