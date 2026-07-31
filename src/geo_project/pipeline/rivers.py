"""Proximidad a rios (bronze -> silver).

Toma la red hidrica de ``data/bronze/rios``, la bufferiza N metros (15 km por
defecto) y la rasteriza sobre la grilla maestra del proyecto:

    1 -> el pixel esta dentro del buffer de algun rio
    0 -> el pixel esta fuera

Comparte extent, CRS y resolucion con los demas rasters silver, de modo que
todas las capas se apilan celda a celda sin remuestreos.

Uso:
    python src/geo_project/pipeline/rivers.py
    python src/geo_project/pipeline/rivers.py --buffer 5000
    python src/geo_project/pipeline/rivers.py --dry-run
"""

from __future__ import annotations

import argparse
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

CLAVE = "rios"


def ejecutar(
    config_path: Path = DEFAULT_SETTINGS,
    buffer_m: float | None = None,
    dry_run: bool = False,
) -> Path | None:
    cfg = cargar_settings(config_path)
    return pipeline_buffer(cfg, CLAVE, buffer_m, dry_run)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Genera el raster binario de buffer a rios (silver)."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_SETTINGS,
                        help="Ruta al settings.yaml.")
    parser.add_argument("--buffer", type=float, default=None,
                        help="Buffer en metros (sobrescribe rios.buffer_m).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Solo muestra el extent y los rios detectados.")
    args = parser.parse_args()

    configurar_log()
    ejecutar(args.config, args.buffer, args.dry_run)


if __name__ == "__main__":
    main()
