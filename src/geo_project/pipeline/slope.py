"""Pendiente alta (bronze -> silver).

Toma el raster de pendiente de ``data/bronze/pendiente`` (grados, 90 m, EPSG:4326),
lo reproyecta y remuestrea a la grilla maestra del proyecto y lo binariza por umbral:

    1 -> pendiente > umbral (15 grados por defecto)
    0 -> pendiente <= umbral

Se reproyecta la pendiente CONTINUA con bilinear y solo despues se aplica el
umbral. Umbralizar a 90 m y luego remuestrear el binario dejaria bordes en
bloques; hacerlo en este orden da un limite mas fiel a los 30 m.

Comparte extent, CRS y resolucion con las demas capas silver.

Uso:
    python src/geo_project/pipeline/slope.py
    python src/geo_project/pipeline/slope.py --umbral 20
    python src/geo_project/pipeline/slope.py --dry-run
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
from rasterio.enums import Resampling

# Permite ejecutarlo como script suelto ademas de como modulo del paquete.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from utils import (  # noqa: E402
    DEFAULT_SETTINGS,
    cargar_settings,
    configurar_log,
    construir_extent,
    escribir_raster,
    reproyectar_a_grilla,
    ruta_proyecto,
    ruta_salida,
)

log = logging.getLogger("slope")
CLAVE = "pendiente"


def ejecutar(
    config_path: Path = DEFAULT_SETTINGS,
    umbral: float | None = None,
    dry_run: bool = False,
) -> Path | None:
    cfg = cargar_settings(config_path)
    seccion = cfg[CLAVE]
    tipo = seccion.get("tipo_salida", "binario")

    umbral = float(umbral if umbral is not None else seccion["umbral_grados"])

    src = ruta_proyecto(seccion["path"])
    if not src.exists():
        raise FileNotFoundError(
            f"No se encontro el raster de pendiente en: {src}\n"
            f"Ajusta '{CLAVE}.path' en {DEFAULT_SETTINGS}."
        )

    extent = construir_extent(cfg)

    if dry_run:
        log.info("--dry-run (%s): no se reproyecta ni se escribe nada. Insumo: %s", tipo, src)
        return None

    proc = cfg.get("procesamiento", {})
    log.info("Reproyectando %s a la grilla maestra (bilinear)...", src.name)
    pend = reproyectar_a_grilla(
        str(src),
        extent,
        resampling=Resampling.bilinear,
        src_crs=cfg["proyecto"].get("crs_origen_por_defecto"),
        block_rows=int(proc.get("block_rows", 2048)),
    )

    sin_dato = int(np.count_nonzero(np.isnan(pend)))
    if sin_dato:
        log.warning(
            "%s px sin cobertura de pendiente (%.2f%%)",
            f"{sin_dato:,}", 100 * sin_dato / pend.size,
        )

    if tipo == "continuo":
        # Pendiente en grados; las zonas sin dato se rellenan con 0 grados (plano).
        arr = np.nan_to_num(pend, nan=0.0).astype("float32")
        banda = "pendiente_grados"
        descripcion = "Pendiente en grados (continua)"
        log.info("Pendiente continua -> min %.1f | media %.1f | max %.1f grados",
                 float(arr.min()), float(arr.mean()), float(arr.max()))
    else:
        # NaN > umbral es False -> las zonas sin dato quedan en 0.
        arr = (pend > umbral).astype("uint8")
        banda = "pendiente_alta"
        descripcion = f"Pendiente alta (1 = > {umbral:g} grados, 0 = <= {umbral:g})"
        alta = int(np.count_nonzero(arr))
        log.info(
            "Pendiente > %.1f grados: %s px (%.1f ha, %.2f%% del recuadro)",
            umbral, f"{alta:,}",
            alta * (extent.res ** 2) / 10_000,
            100 * alta / arr.size if arr.size else 0.0,
        )

    salida = ruta_salida(cfg, seccion, umbral=f"{umbral:g}")
    return escribir_raster(
        arr,
        extent,
        salida,
        cfg,
        descripcion_banda=banda,
        tags={
            "descripcion": descripcion,
            "tipo_salida": tipo,
            "umbral_grados": umbral,
            "unidad_origen": "grados",
            "fuente": seccion["path"],
            "resampling": "bilinear",
            "area_estudio": cfg["area"]["path"],
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Genera el raster binario de pendiente alta (silver)."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_SETTINGS,
                        help="Ruta al settings.yaml.")
    parser.add_argument("--umbral", type=float, default=None,
                        help="Umbral en grados (sobrescribe pendiente.umbral_grados).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Solo muestra el extent y el insumo detectado.")
    args = parser.parse_args()

    configurar_log()
    ejecutar(args.config, args.umbral, args.dry_run)


if __name__ == "__main__":
    main()
