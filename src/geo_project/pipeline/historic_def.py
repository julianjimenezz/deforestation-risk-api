"""Deforestacion historica acumulada (bronze -> silver).

Toma los rasters anuales de "cambio en la superficie cubierta por bosque
natural" (SMByC-IDEAM) que viven comprimidos en ``data/bronze/cambio_superficie``
y construye un unico raster binario en EPSG:9377 donde:

    1 -> el pixel fue deforestado al menos una vez en el periodo
    0 -> el pixel nunca fue marcado como deforestado

El extent de salida es el bounding box del area de estudio (.shp) expandido
``buffer_m`` metros (5 km por defecto) y ajustado a la grilla de resolucion.

Leyenda de los insumos (Contenido_Cambio.txt):
    1 Bosque estable | 2 Deforestacion | 3 Sin informacion
    4 Regeneracion   | 5 No bosque estable

Uso:
    python src/geo_project/pipeline/historic_def.py
    python src/geo_project/pipeline/historic_def.py --inicio 2015 --fin 2020
    python src/geo_project/pipeline/historic_def.py --dry-run
"""

from __future__ import annotations

import argparse
import logging
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window

# Permite ejecutarlo como script suelto ademas de como modulo del paquete.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from utils import (  # noqa: E402
    DEFAULT_SETTINGS,
    Extent,
    cargar_settings,
    configurar_log,
    construir_extent,
    escribir_raster,
    ruta_proyecto,
    ruta_salida,
)

log = logging.getLogger("historic_def")


# ---------------------------------------------------------------------------
# Descubrimiento de insumos bronze
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FuenteAnual:
    anio: int
    zip_path: Path
    miembro: str

    @property
    def uri(self) -> str:
        """Ruta GDAL virtual: lee el raster sin descomprimir el zip."""
        return f"/vsizip/{self.zip_path.as_posix()}/{self.miembro}"


def descubrir_fuentes(cfg: dict[str, Any], inicio: int, fin: int) -> list[FuenteAnual]:
    """Ubica los zips cuyo año esta dentro del periodo y el raster que contienen."""
    bronze = cfg["bronze"]
    carpeta = ruta_proyecto(bronze["cambio_superficie_dir"])
    if not carpeta.is_dir():
        raise FileNotFoundError(f"No existe la carpeta de insumos: {carpeta}")

    idx = int(bronze.get("indice_anio_en_nombre", 1))
    exts = tuple(e.lower() for e in bronze["extensiones_raster"])

    fuentes: list[FuenteAnual] = []
    for zip_path in sorted(carpeta.glob(bronze.get("patron_zip", "*.zip"))):
        partes = zip_path.stem.split("_")
        if len(partes) <= idx or not partes[idx].isdigit():
            log.warning("Se ignora %s: no se pudo leer el año en la posicion %d", zip_path.name, idx)
            continue

        anio = int(partes[idx])
        if not (inicio <= anio <= fin):
            continue

        with zipfile.ZipFile(zip_path) as zf:
            miembros = [
                n for n in zf.namelist()
                if n.lower().endswith(exts) and not n.endswith("/")
            ]
        if not miembros:
            log.warning("Se ignora %s: no contiene ningun raster %s", zip_path.name, list(exts))
            continue
        if len(miembros) > 1:
            log.warning("%s trae %d rasters, se usa el primero: %s", zip_path.name, len(miembros), miembros[0])

        fuentes.append(FuenteAnual(anio, zip_path, miembros[0]))

    if not fuentes:
        raise FileNotFoundError(
            f"No hay insumos para el periodo {inicio}-{fin} en {carpeta}"
        )

    encontrados = {f.anio for f in fuentes}
    faltantes = sorted(set(range(inicio, fin + 1)) - encontrados)
    if faltantes:
        log.warning("Sin insumo para los años: %s", faltantes)

    log.info("Insumos a procesar (%d): %s", len(fuentes), sorted(encontrados))
    return sorted(fuentes, key=lambda f: f.anio)


# ---------------------------------------------------------------------------
# Acumulacion
# ---------------------------------------------------------------------------
def acumular_deforestacion(
    fuentes: list[FuenteAnual],
    extent: Extent,
    cfg: dict[str, Any],
) -> np.ndarray:
    """Reproyecta cada raster anual al extent y acumula el valor de deforestacion.

    Un pixel deforestado en cualquier año queda en 1 y ya no vuelve a 0
    (la deforestacion se apila; repetirse en la misma celda no cambia nada).
    """
    valor_def = int(cfg["bronze"]["valor_deforestacion"])
    crs_fallback = cfg["proyecto"].get("crs_origen_por_defecto")
    proc = cfg.get("procesamiento", {})
    resampling = Resampling[proc.get("remuestreo", "nearest")]
    block_rows = int(proc.get("block_rows", 2048))

    acumulado = np.zeros((extent.height, extent.width), dtype=np.uint8)

    for fuente in fuentes:
        with rasterio.open(fuente.uri) as src:
            src_crs = src.crs or crs_fallback
            if src.crs is None:
                log.warning(
                    "%s no declara CRS, se asume %s", fuente.zip_path.name, crs_fallback
                )

            vrt_opts = dict(
                src_crs=src_crs,
                crs=extent.crs,
                transform=extent.transform,
                width=extent.width,
                height=extent.height,
                resampling=resampling,
                nodata=0,
            )
            if src.nodata is not None:
                vrt_opts["src_nodata"] = src.nodata

            nuevos = 0
            with WarpedVRT(src, **vrt_opts) as vrt:
                for fila in range(0, extent.height, block_rows):
                    n = min(block_rows, extent.height - fila)
                    bloque = vrt.read(1, window=Window(0, fila, extent.width, n))

                    mask = bloque == valor_def
                    destino = acumulado[fila:fila + n]
                    nuevos += int(np.count_nonzero(mask & (destino == 0)))
                    np.maximum(destino, mask.astype(np.uint8), out=destino)

        area_ha = nuevos * (extent.res ** 2) / 10_000
        log.info(
            "  %d -> %s | %s px nuevos (%.1f ha)",
            fuente.anio, fuente.miembro, f"{nuevos:,}", area_ha,
        )

    total = int(np.count_nonzero(acumulado))
    log.info(
        "Acumulado: %s px deforestados (%.1f ha, %.2f%% del recuadro)",
        f"{total:,}",
        total * (extent.res ** 2) / 10_000,
        100 * total / acumulado.size if acumulado.size else 0.0,
    )
    return acumulado


# ---------------------------------------------------------------------------
# Escritura silver
# ---------------------------------------------------------------------------
def escribir_salida(
    acumulado: np.ndarray,
    extent: Extent,
    cfg: dict[str, Any],
    fuentes: list[FuenteAnual],
    inicio: int,
    fin: int,
) -> Path:
    """Guarda el raster binario acumulado en data/silver/<subdir>/."""
    salida = ruta_salida(cfg, cfg["deforestacion"], inicio=inicio, fin=fin)
    return escribir_raster(
        acumulado,
        extent,
        salida,
        cfg,
        descripcion_banda="deforestacion_acumulada",
        tags={
            "descripcion": "Deforestacion acumulada (1=deforestado, 0=no deforestado)",
            "periodo": f"{inicio}-{fin}",
            "anios_procesados": ",".join(str(f.anio) for f in fuentes),
            "fuente": "SMByC-IDEAM cambio superficie bosque natural",
            "valor_origen_deforestacion": cfg["bronze"]["valor_deforestacion"],
            "area_estudio": cfg["area"]["path"],
            "buffer_m": cfg["area"].get("buffer_m", 0),
        },
    )


# ---------------------------------------------------------------------------
# Orquestacion
# ---------------------------------------------------------------------------
def ejecutar(config_path: Path, inicio: int | None = None, fin: int | None = None,
             dry_run: bool = False) -> Path | None:
    cfg = cargar_settings(config_path)

    inicio = inicio if inicio is not None else int(cfg["periodo"]["inicio"])
    fin = fin if fin is not None else int(cfg["periodo"]["fin"])
    if inicio > fin:
        raise ValueError(f"Periodo invalido: inicio ({inicio}) > fin ({fin})")
    log.info("Periodo solicitado: %d-%d", inicio, fin)

    extent = construir_extent(cfg)
    fuentes = descubrir_fuentes(cfg, inicio, fin)

    if dry_run:
        log.info("--dry-run: no se procesa nada mas.")
        for f in fuentes:
            log.info("  %d -> %s", f.anio, f.uri)
        return None

    acumulado = acumular_deforestacion(fuentes, extent, cfg)
    return escribir_salida(acumulado, extent, cfg, fuentes, inicio, fin)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Genera el raster de deforestacion historica acumulada (silver)."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_SETTINGS,
                        help="Ruta al settings.yaml.")
    parser.add_argument("--inicio", type=int, default=None,
                        help="Año inicial (sobrescribe periodo.inicio).")
    parser.add_argument("--fin", type=int, default=None,
                        help="Año final (sobrescribe periodo.fin).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Solo muestra el extent y los insumos detectados.")
    args = parser.parse_args()

    configurar_log()
    ejecutar(args.config, args.inicio, args.fin, args.dry_run)


if __name__ == "__main__":
    main()
