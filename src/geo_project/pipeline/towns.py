"""Proximidad a centros poblados (bronze -> silver).

Toma la capa de puntos de nombres geograficos del IGAC
(``data/bronze/centros_poblados/centros_poblados.parquet``) y produce, sobre la
grilla maestra, una de dos capas segun ``centros_poblados.tipo_salida``:

    distancia -> distancia (m) al centro poblado mas cercano
    binario   -> buffer 0/1 de buffer_m metros

La capa NO es solo de lugares poblados: es un gazetteer que tambien nombra
departamentos, republicas, parques y regiones. El filtro por ``CODIGO_NOM`` del
settings se queda solo con los codigos que corresponden a un sitio habitado; sin
el, un punto "Republica de Brasil" contaria como centro poblado.

El insumo es geoparquet, asi que lo lee ``geopandas.read_parquet`` (GDAL no
siempre trae el driver Parquet). Eso lo resuelve ``utils.vector.cargar_capa``.

Uso:
    python src/geo_project/pipeline/towns.py
    python src/geo_project/pipeline/towns.py --buffer 3000
    python src/geo_project/pipeline/towns.py --dry-run
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Permite ejecutarlo como script suelto ademas de como modulo del paquete.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from utils import (  # noqa: E402
    DEFAULT_SETTINGS,
    cargar_settings,
    configurar_log,
    pipeline_buffer,
)

log = logging.getLogger("centros_poblados")
CLAVE = "centros_poblados"


def ejecutar(
    config_path: Path = DEFAULT_SETTINGS,
    buffer_m: float | None = None,
    dry_run: bool = False,
) -> Path | None:
    cfg = cargar_settings(config_path)
    return pipeline_buffer(cfg, CLAVE, buffer_m, dry_run)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Genera el raster de proximidad a centros poblados (silver)."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_SETTINGS,
                        help="Ruta al settings.yaml.")
    parser.add_argument("--buffer", type=float, default=None,
                        help="Buffer en metros (sobrescribe centros_poblados.buffer_m).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Solo muestra el extent y los puntos detectados.")
    args = parser.parse_args()

    configurar_log()
    ejecutar(args.config, args.buffer, args.dry_run)


if __name__ == "__main__":
    main()
