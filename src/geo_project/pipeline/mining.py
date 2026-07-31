"""Proximidad a mineria ilegal (bronze -> silver).

Toma los puntos de mineria ilegal de ``data/bronze/mineria``, los bufferiza N
metros (15 km por defecto) y los rasteriza sobre la grilla maestra del proyecto:

    1 -> el pixel esta a <= buffer de un punto de mineria
    0 -> el pixel esta fuera

Misma logica que rivers.py / roads.py; aqui las geometrias son puntos, cuyo
buffer son circulos. Lo unico que cambia es la seccion del settings.

Uso:
    python src/geo_project/pipeline/mining.py
    python src/geo_project/pipeline/mining.py --buffer 10000
    python src/geo_project/pipeline/mining.py --dry-run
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

CLAVE = "mineria"


def ejecutar(
    config_path: Path = DEFAULT_SETTINGS,
    buffer_m: float | None = None,
    dry_run: bool = False,
) -> Path | None:
    cfg = cargar_settings(config_path)
    return pipeline_buffer(cfg, CLAVE, buffer_m, dry_run)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Genera el raster binario de buffer a mineria ilegal (silver)."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_SETTINGS,
                        help="Ruta al settings.yaml.")
    parser.add_argument("--buffer", type=float, default=None,
                        help="Buffer en metros (sobrescribe mineria.buffer_m).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Solo muestra el extent y los puntos detectados.")
    args = parser.parse_args()

    configurar_log()
    ejecutar(args.config, args.buffer, args.dry_run)


if __name__ == "__main__":
    main()
