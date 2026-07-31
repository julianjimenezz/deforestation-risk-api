"""Utilidades transversales del proyecto MODELO_LOGISTICO.

Herramientas reutilizables por cualquier pipeline: la grilla maestra, la
escritura de rasters silver y el rasterizado de buffers vectoriales.
"""

from utils.grid import (
    DEFAULT_SETTINGS,
    PROJECT_ROOT,
    Extent,
    cargar_settings,
    configurar_log,
    construir_extent,
    nombre_inferencia,
    ruta_proyecto,
)
from utils.raster import escribir_raster, reproyectar_a_grilla, ruta_salida
from utils.vector import (
    cargar_capa,
    pipeline_buffer,
    rasterizar_buffer,
    rasterizar_distancia,
)

__all__ = [
    "DEFAULT_SETTINGS",
    "PROJECT_ROOT",
    "Extent",
    "cargar_settings",
    "configurar_log",
    "construir_extent",
    "nombre_inferencia",
    "ruta_proyecto",
    "escribir_raster",
    "reproyectar_a_grilla",
    "ruta_salida",
    "cargar_capa",
    "pipeline_buffer",
    "rasterizar_buffer",
    "rasterizar_distancia",
]
