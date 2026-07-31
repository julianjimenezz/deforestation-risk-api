"""Proximidad a cultivos de coca (bronze -> silver).

El insumo ``data/bronze/cultivo_coca/coca.geojson`` NO son poligonos de lotes de
coca: es una grilla que cubre todo el territorio, donde cada celda trae el area
sembrada (ha) por año en columnas ``areacoca_2001`` ... ``areacoca2023``. La
mayoria de celdas estan en cero.

Por eso NO se bufferizan todas las celdas (eso cubriria el territorio entero).
Se conservan solo las celdas con presencia de coca (area > umbral) en el periodo
configurado, se bufferizan N metros (5 km por defecto) y se rasterizan:

    1 -> el pixel esta a <= buffer de una celda con coca en el periodo
    0 -> el pixel esta fuera

Comparte la grilla maestra con las demas capas silver.

Uso:
    python src/geo_project/pipeline/coca.py
    python src/geo_project/pipeline/coca.py --buffer 3000
    python src/geo_project/pipeline/coca.py --dry-run
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path
from typing import Any

import geopandas as gpd

# Permite ejecutarlo como script suelto ademas de como modulo del paquete.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from utils import (  # noqa: E402
    DEFAULT_SETTINGS,
    cargar_settings,
    configurar_log,
    pipeline_buffer,
)

log = logging.getLogger("coca")
CLAVE = "coca"


def _columnas_por_anio(columnas: list[str]) -> dict[int, str]:
    """Mapea año -> nombre de columna de area, tolerando nombres inconsistentes.

    'areacoca_2004' / 'coca2022_' / 'areacoca2023' -> {2004: ..., 2022: ..., 2023: ...}
    """
    mapa: dict[int, str] = {}
    for col in columnas:
        if "coca" not in col.lower():
            continue
        m = re.search(r"(19|20)\d{2}", col)
        if m:
            mapa[int(m.group(0))] = col
    return mapa


def _filtro_presencia(cfg: dict[str, Any]):
    """Construye el prefiltro: celdas con area de coca > umbral en el periodo."""
    seccion = cfg[CLAVE]
    # Periodo propio; si no se define, se usa el mismo del modelo (periodo:).
    periodo = seccion.get("periodo") or [cfg["periodo"]["inicio"], cfg["periodo"]["fin"]]
    ini, fin = int(periodo[0]), int(periodo[1])
    umbral = float(seccion.get("umbral_ha", 0))

    def prefiltro(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        cols_anio = _columnas_por_anio(list(gdf.columns))
        usar = [c for a, c in cols_anio.items() if ini <= a <= fin]
        if not usar:
            raise ValueError(
                f"No hay columnas de area de coca para el periodo {ini}-{fin}. "
                f"Años disponibles: {sorted(cols_anio)}"
            )
        log.info("Presencia de coca en %d-%d sobre %d columnas: %s", ini, fin, len(usar), usar)

        area = gdf[usar].apply(lambda s: s.astype(float)).sum(axis=1)
        seleccion = gdf[area > umbral]
        log.info(
            "Celdas con coca (area > %.2f ha): %d de %d (%.1f%%)",
            umbral, len(seleccion), len(gdf), 100 * len(seleccion) / max(len(gdf), 1),
        )
        return seleccion

    return prefiltro


def ejecutar(
    config_path: Path = DEFAULT_SETTINGS,
    buffer_m: float | None = None,
    dry_run: bool = False,
) -> Path | None:
    cfg = cargar_settings(config_path)
    return pipeline_buffer(
        cfg, CLAVE, buffer_m, dry_run,
        prefiltro=_filtro_presencia(cfg),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Genera el raster binario de buffer a cultivos de coca (silver)."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_SETTINGS,
                        help="Ruta al settings.yaml.")
    parser.add_argument("--buffer", type=float, default=None,
                        help="Buffer en metros (sobrescribe coca.buffer_m).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Solo muestra el extent y las celdas de coca detectadas.")
    args = parser.parse_args()

    configurar_log()
    ejecutar(args.config, args.buffer, args.dry_run)


if __name__ == "__main__":
    main()
