"""Grilla maestra del proyecto: configuracion + extent comun a todos los pipelines.

Todo raster silver del proyecto se construye sobre la MISMA grilla (mismo CRS,
mismo origen, mismo tamano de pixel), de modo que las capas se puedan apilar
celda a celda sin remuestreos adicionales. Ese contrato vive aqui: cualquier
pipeline que necesite la grilla llama a ``construir_extent(cfg)`` en vez de
recalcularla por su cuenta.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import geopandas as gpd
import yaml
from rasterio.transform import from_origin

# MODELO_LOGISTICO/utils/grid.py -> MODELO_LOGISTICO/
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SETTINGS = PROJECT_ROOT / "config" / "settings.yaml"

log = logging.getLogger("grid")


# ---------------------------------------------------------------------------
# Configuracion
# ---------------------------------------------------------------------------
def cargar_settings(path: Path = DEFAULT_SETTINGS) -> dict[str, Any]:
    """Lee el YAML de configuracion."""
    if not path.is_file():
        raise FileNotFoundError(f"No existe el archivo de configuracion: {path}")
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    log.info("Configuracion cargada desde %s", path)
    return cfg


def ruta_proyecto(valor: str) -> Path:
    """Resuelve una ruta del settings contra la raiz del proyecto."""
    p = Path(valor)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def nombre_inferencia(cfg: dict[str, Any], override: str | None = None,
                      sufijo: str | None = None) -> str:
    """Etiqueta que identifica la corrida de inferencia en los nombres de salida.

    Permite que dos areas distintas convivan en gold sin pisarse. Prioridad:
    ``--nombre`` > ``inferencia.nombre`` > nombre del archivo de ``area_path``.
    Nunca devuelve vacio, asi que las plantillas con ``{nombre}`` siempre resuelven.

    ``sufijo`` distingue corridas de la misma area con modelos distintos
    (p.ej. 'rf'), para que un modelo alternativo no sobrescriba al principal.
    """
    inf = cfg.get("inferencia", {})
    nombre = override or inf.get("nombre") or Path(inf.get("area_path", "inferencia")).stem
    # Se limpia lo que no sirve en un nombre de archivo (espacios, separadores...).
    limpio = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(nombre)).strip("_.")
    if not limpio:
        raise ValueError(f"'inferencia.nombre' no deja ningun caracter usable: {nombre!r}")
    return f"{limpio}_{sufijo}" if sufijo else limpio


# ---------------------------------------------------------------------------
# Extent de procesamiento
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Extent:
    """Grilla de destino: recuadro + resolucion + CRS."""

    left: float
    bottom: float
    right: float
    top: float
    res: float
    crs: str

    @property
    def width(self) -> int:
        return int(round((self.right - self.left) / self.res))

    @property
    def height(self) -> int:
        return int(round((self.top - self.bottom) / self.res))

    @property
    def transform(self):
        return from_origin(self.left, self.top, self.res, self.res)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return (self.left, self.bottom, self.right, self.top)

    def expandido(self, metros: float) -> tuple[float, float, float, float]:
        """Bounds ensanchados N metros (para consultas espaciales con margen)."""
        return (
            self.left - metros,
            self.bottom - metros,
            self.right + metros,
            self.top + metros,
        )

    def resumen(self) -> str:
        return (
            f"{self.width} x {self.height} px @ {self.res} m ({self.crs}) | "
            f"bounds=({self.left:.1f}, {self.bottom:.1f}, {self.right:.1f}, {self.top:.1f}) | "
            f"{(self.right - self.left) / 1000:.1f} x {(self.top - self.bottom) / 1000:.1f} km"
        )


def construir_extent(cfg: dict[str, Any]) -> Extent:
    """Lee el .shp del area, lo lleva al CRS estandar y arma el recuadro + buffer.

    Es la unica fuente de verdad de la grilla: todos los pipelines la comparten.
    """
    area_cfg = cfg["area"]
    crs_destino = cfg["proyecto"]["crs"]

    shp = ruta_proyecto(area_cfg["path"])
    if not shp.exists():
        raise FileNotFoundError(
            f"No se encontro el area de estudio en: {shp}\n"
            f"Ajusta 'area.path' en {DEFAULT_SETTINGS}."
        )

    gdf = gpd.read_file(shp, layer=area_cfg.get("layer"))
    if gdf.empty:
        raise ValueError(f"El area de estudio no tiene geometrias: {shp}")
    if gdf.crs is None:
        raise ValueError(
            f"El archivo {shp.name} no declara CRS. Asignalo antes de procesar "
            f"(por ejemplo con un .prj) o reproyectalo a {crs_destino}."
        )

    log.info("Area de estudio: %s (%d geometria(s), CRS origen %s)", shp.name, len(gdf), gdf.crs)
    gdf = gdf.to_crs(crs_destino)

    minx, miny, maxx, maxy = map(float, gdf.total_bounds)
    log.info("Extent exacto del shp  : (%.1f, %.1f, %.1f, %.1f)", minx, miny, maxx, maxy)

    buffer_m = float(area_cfg.get("buffer_m", 0))
    res = float(area_cfg["resolucion_m"])
    minx, miny = minx - buffer_m, miny - buffer_m
    maxx, maxy = maxx + buffer_m, maxy + buffer_m

    if area_cfg.get("snap_grid", True):
        # Se expande hacia afuera para no perder ni un metro del buffer pedido.
        minx = math.floor(minx / res) * res
        miny = math.floor(miny / res) * res
        maxx = math.ceil(maxx / res) * res
        maxy = math.ceil(maxy / res) * res

    extent = Extent(minx, miny, maxx, maxy, res, crs_destino)
    log.info("Extent + %.0f m de buffer: %s", buffer_m, extent.resumen())
    return extent


def configurar_log() -> None:
    """Formato de log comun a los pipelines."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
