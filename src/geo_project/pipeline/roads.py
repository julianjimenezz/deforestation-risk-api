"""Proximidad a vias (bronze -> silver).

Toma la red vial de ``data/bronze/vias``, la bufferiza N metros (5 km por
defecto) y la rasteriza sobre la grilla maestra del proyecto:

    1 -> el pixel esta dentro del buffer de alguna via
    0 -> el pixel esta fuera

Misma logica que rivers.py; lo unico que cambia es la seccion del settings.

Uso:
    python src/geo_project/pipeline/roads.py
    python src/geo_project/pipeline/roads.py --buffer 2000
    python src/geo_project/pipeline/roads.py --dry-run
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

CLAVE = "vias"


def ejecutar(
    config_path: Path = DEFAULT_SETTINGS,
    buffer_m: float | None = None,
    dry_run: bool = False,
) -> Path | None:
    cfg = cargar_settings(config_path)
    return pipeline_buffer(cfg, CLAVE, buffer_m, dry_run)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Genera el raster binario de buffer a vias (silver)."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_SETTINGS,
                        help="Ruta al settings.yaml.")
    parser.add_argument("--buffer", type=float, default=None,
                        help="Buffer en metros (sobrescribe vias.buffer_m).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Solo muestra el extent y las vias detectadas.")
    args = parser.parse_args()

    configurar_log()
    ejecutar(args.config, args.buffer, args.dry_run)


if __name__ == "__main__":
    main()
