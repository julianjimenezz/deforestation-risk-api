"""Construccion del dataset de entrenamiento (silver -> gold).

- Apila las features continuas en un raster multibanda (gold/stack_features.tif).
- Muestrea pixeles DENTRO del poligono de entrenamiento (no todo el recuadro):
  todos los deforestados + una muestra de no-deforestados.
- Guarda la tabla (X, y) + coordenadas en gold/tabla_entrenamiento.parquet.

Uso:
    python src/geo_project/model/build_dataset.py
    python src/geo_project/model/build_dataset.py --sin-stack
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize

if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(_root))            # utils/ (raiz)
    sys.path.insert(0, str(_root / "src"))    # geo_project/ (paquete)

from geo_project.model.features import ruta_feature, ruta_target
from utils import (  # noqa: E402
    DEFAULT_SETTINGS,
    cargar_settings,
    configurar_log,
    construir_extent,
    ruta_proyecto,
)

log = logging.getLogger("build_dataset")


def mascara_poligono(cfg: dict[str, Any], extent, path_key: str) -> np.ndarray:
    """Rasteriza el poligono de entrenamiento: 1 dentro, 0 fuera."""
    shp = ruta_proyecto(cfg["modelo"][path_key])
    gdf = gpd.read_file(shp).to_crs(extent.crs)
    mask = rasterize(
        ((g, 1) for g in gdf.geometry),
        out_shape=(extent.height, extent.width),
        transform=extent.transform,
        fill=0, default_value=1, all_touched=False, dtype="uint8",
    )
    log.info("Mascara de entrenamiento: %s px dentro del poligono (%s)",
             f"{int(mask.sum()):,}", shp.name)
    return mask


def _verificar_grilla(path: Path, extent) -> None:
    with rasterio.open(path) as d:
        if (d.height, d.width) != (extent.height, extent.width):
            raise ValueError(
                f"{path.name} es {d.width}x{d.height}, no coincide con la grilla "
                f"{extent.width}x{extent.height}. Regenera las features para el area actual."
            )


def ejecutar(config_path: Path = DEFAULT_SETTINGS, escribir_stack: bool = False) -> Path:
    cfg = cargar_settings(config_path)
    modelo = cfg["modelo"]
    features = list(modelo["features"])
    extent = construir_extent(cfg)

    # --- target + mascara del poligono ---
    target_path = ruta_target(cfg)
    if not target_path.exists():
        raise FileNotFoundError(f"Falta el raster de deforestacion: {target_path}")
    _verificar_grilla(target_path, extent)
    with rasterio.open(target_path) as d:
        y_full = d.read(1)
    mask = mascara_poligono(cfg, extent, "area_entrenamiento_path")
    valido = mask == 1

    # --- indices de la muestra ---
    plano = (y_full.reshape(-1) > 0) & valido.reshape(-1)
    neg = (y_full.reshape(-1) == 0) & valido.reshape(-1)
    idx_pos = np.flatnonzero(plano)
    idx_neg = np.flatnonzero(neg)
    log.info("Dentro del poligono: %s deforestados | %s no-deforestados",
             f"{idx_pos.size:,}", f"{idx_neg.size:,}")

    mu = modelo["muestreo"]
    rng = np.random.default_rng(int(mu["semilla"]))
    n_def = mu.get("n_deforestado")
    if n_def and idx_pos.size > int(n_def):
        idx_pos = rng.choice(idx_pos, int(n_def), replace=False)
        log.info("Muestra de deforestados: %s", f"{idx_pos.size:,}")
    n_neg = int(round(float(mu.get("neg_por_pos", 1.0)) * idx_pos.size))
    if idx_neg.size > n_neg:
        idx_neg = rng.choice(idx_neg, n_neg, replace=False)
    log.info("Muestra final: %s deforestados + %s no-deforestados",
             f"{idx_pos.size:,}", f"{idx_neg.size:,}")
    idx = np.concatenate([idx_pos, idx_neg])

    # --- coordenadas de la muestra (para validacion espacial en train) ---
    filas, cols = np.divmod(idx, extent.width)
    xs, ys = rasterio.transform.xy(extent.transform, filas, cols)
    datos: dict[str, Any] = {
        "x": np.asarray(xs, dtype="float64"),
        "y": np.asarray(ys, dtype="float64"),
        "fila": filas.astype("int32"),
        "col": cols.astype("int32"),
        "deforestacion": y_full.reshape(-1)[idx].astype("uint8"),
    }

    # --- stack multibanda + extraccion de la muestra, feature por feature ---
    stack_path = None
    dst = None
    if escribir_stack:
        stack_path = ruta_proyecto(cfg["gold"]["dir"]) / cfg["gold"]["stack"]
        stack_path.parent.mkdir(parents=True, exist_ok=True)
        perfil = dict(
            driver="GTiff", height=extent.height, width=extent.width,
            count=len(features), dtype="float32", crs=extent.crs,
            transform=extent.transform, compress=cfg["silver"].get("compresion", "DEFLATE"),
            tiled=True, blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER",
        )
        dst = rasterio.open(stack_path, "w", **perfil)

    try:
        for i, feat in enumerate(features, start=1):
            fpath = ruta_feature(cfg, feat)
            if not fpath.exists():
                raise FileNotFoundError(
                    f"Falta la feature '{feat}': {fpath}. Corre su pipeline primero."
                )
            _verificar_grilla(fpath, extent)
            with rasterio.open(fpath) as d:
                banda = d.read(1).astype("float32")
            datos[feat] = banda.reshape(-1)[idx]
            if dst is not None:
                dst.write(banda, i)
                dst.set_band_description(i, feat)
            log.info("  feature %d/%d '%s' extraida", i, len(features), feat)
    finally:
        if dst is not None:
            dst.close()
            log.info("Stack multibanda escrito: %s (%.1f MB)",
                     stack_path, stack_path.stat().st_size / 1e6)

    # --- tabla ---
    df = pd.DataFrame(datos)
    antes = len(df)
    df = df.dropna(subset=features)
    if len(df) < antes:
        log.warning("Se descartaron %d filas con NaN en alguna feature", antes - len(df))

    tabla = ruta_proyecto(cfg["gold"]["dir"]) / cfg["gold"]["tabla_entrenamiento"]
    tabla.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(tabla, index=False)

    pos = int(df["deforestacion"].sum())
    log.info("Tabla: %s filas | %s deforestadas (%.1f%%) | %d features -> %s",
             f"{len(df):,}", f"{pos:,}", 100 * pos / len(df), len(features), tabla)
    return tabla


def main() -> None:
    parser = argparse.ArgumentParser(description="Construye el dataset de entrenamiento (gold).")
    parser.add_argument("--config", type=Path, default=DEFAULT_SETTINGS)
    parser.add_argument("--con-stack", action="store_true",
                        help="Ademas de la tabla, escribe el raster multibanda "
                             "(gold/stack_features.tif). OJO: ~10 GB.")
    args = parser.parse_args()

    configurar_log()
    ejecutar(args.config, escribir_stack=args.con_stack)


if __name__ == "__main__":
    main()
