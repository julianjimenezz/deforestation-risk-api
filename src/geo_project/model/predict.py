"""Inferencia: mapa de probabilidad de deforestacion (modelo -> gold).

Reconstruye las features sobre el poligono ``inferencia.area_path`` (que puede
ser distinto del de entrenamiento), aplica el modelo guardado y escribe
gold/probabilidad_deforestacion.tif con la probabilidad [0, 1] dentro del poligono.

La resolucion, el CRS y los parametros de cada feature se heredan de la config
(deben coincidir con el entrenamiento); predict avisa si detecta que cambiaron.

``inferencia.overrides`` permite declarar excepciones por area para el caso en
que una capa quede lejos del poligono y el margen de busqueda por defecto no la
alcance. Ver el comentario de esa clave en el settings.

Si el modelo trae calibracion (train.py la calcula), el mapa sale como
probabilidad ABSOLUTA (linea base = prevalencia real del area de entrenamiento).
Con --sin-calibrar sale como riesgo relativo crudo (linea base 0.5).

Uso:
    python src/geo_project/model/predict.py
    python src/geo_project/model/predict.py --sin-calibrar
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import geopandas as gpd
import joblib
import numpy as np
import rasterio
from rasterio.features import rasterize
from scipy.special import expit

if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(_root))            # utils/ (raiz)
    sys.path.insert(0, str(_root / "src"))    # geo_project/ (paquete)

from geo_project.model.features import construir_feature
from utils import (  # noqa: E402
    DEFAULT_SETTINGS,
    cargar_settings,
    configurar_log,
    construir_extent,
    nombre_inferencia,
    ruta_proyecto,
)

log = logging.getLogger("predict")


# 'margen_distancia_m' solo fija la ventana de busqueda de geometrias, no la
# definicion de la variable: ampliarlo acerca la distancia medida a la real.
# Overrides de cualquier otra clave si alteran lo que la feature significa.
CLAVES_SOLO_VENTANA = {"margen_distancia_m"}


def _overrides_area(cfg: dict[str, Any], etiqueta: str) -> dict[str, dict[str, Any]]:
    """Excepciones declaradas para esta corrida en ``inferencia.overrides``."""
    todos = cfg.get("inferencia", {}).get("overrides") or {}
    propios = todos.get(etiqueta) or {}
    ajenos = [k for k in todos if k != etiqueta]
    if ajenos:
        log.info("Hay overrides definidos para otras areas (%s); no se aplican.",
                 ", ".join(sorted(ajenos)))
    return propios


def _cfg_para_inferencia(cfg: dict[str, Any], etiqueta: str) -> tuple[dict[str, Any], dict]:
    """Copia de la config con el area de inferencia y sus excepciones aplicadas."""
    inf = cfg["inferencia"]
    cfg2 = copy.deepcopy(cfg)
    cfg2["area"] = {**cfg["area"], "path": inf["area_path"], "layer": inf.get("layer")}

    overrides = _overrides_area(cfg, etiqueta)
    for feat, params in overrides.items():
        if feat not in cfg2:
            log.warning("Override para '%s', pero el settings no tiene esa seccion. Se ignora.", feat)
            continue
        for k, v in params.items():
            log.info("Override '%s' para '%s.%s': %s -> %s",
                     etiqueta, feat, k, cfg2[feat].get(k), v)
            cfg2[feat][k] = v
    return cfg2, overrides


def _avisar_drift(cfg: dict[str, Any], metadata: dict[str, Any],
                  overrides: dict[str, dict[str, Any]]) -> None:
    """Compara los parametros de cada feature con los del modelo.

    Un override declarado a proposito no es drift: si solo mueve la ventana de
    busqueda se informa y ya. Cualquier otro cambio -- declarado o no -- sigue
    siendo un WARNING, porque altera lo que la variable significa.
    """
    for f, params in metadata.get("features_params", {}).items():
        actual = cfg.get(f, {})
        declarados = overrides.get(f, {})
        for k, v in params.items():
            if v is None or actual.get(k) == v:
                continue
            if k in declarados and k in CLAVES_SOLO_VENTANA:
                log.info("Feature '%s': '%s' ampliado a %s por override (modelo=%s). "
                         "Solo cambia la ventana de busqueda, no la definicion.",
                         f, k, actual.get(k), v)
            elif k in declarados:
                log.warning("Feature '%s': override de '%s' (modelo=%s, override=%s). "
                            "Esta clave SI cambia la definicion de la variable: "
                            "la inferencia deja de ser comparable con el entrenamiento.",
                            f, k, v, actual.get(k))
            else:
                log.warning("Feature '%s': '%s' cambio (modelo=%s, settings=%s). "
                            "La inferencia puede no ser comparable.", f, k, v, actual.get(k))


def _avisar_extrapolacion(cubo: np.ndarray, features: list[str],
                          metadata: dict[str, Any], umbral_z: float = 5.0) -> None:
    """Avisa si una feature del area de inferencia cae fuera del rango de entrenamiento.

    La regresion logistica extrapola sin quejarse: una feature constante muy lejos
    de lo visto en entrenamiento (p.ej. el centinela ``valor_si_sin_geometrias``)
    domina el logit y satura el mapa en 0 o 1. Se compara contra el scaler del
    modelo, que es el rango que el modelo realmente conoce.
    """
    scaler = metadata.get("scaler")
    if not scaler:
        return
    mean, scale = scaler["mean"], scaler["scale"]
    for i, feat in enumerate(features):
        if not scale[i]:
            continue
        z = (float(np.nanmean(cubo[i])) - mean[i]) / scale[i]
        if abs(z) > umbral_z:
            log.warning(
                "Feature '%s': su media en el area de inferencia (%.1f) esta a %.1f "
                "desviaciones de la media de entrenamiento (%.1f). El modelo esta "
                "EXTRAPOLANDO y el mapa puede salir saturado. Revisa que la capa "
                "cubra el area (margen_distancia_m) o saca la feature del modelo.",
                feat, float(np.nanmean(cubo[i])), z, mean[i],
            )


def _logit(pipe, X: np.ndarray) -> np.ndarray:
    """Logit de la clase positiva, sirva el modelo decision_function o no.

    La regresion logistica lo da directo; un Random Forest solo da probabilidad,
    asi que se convierte. Se recorta antes del log para que un 0 o 1 exacto (que
    el bosque puede devolver si todos sus arboles coinciden) no se vaya a
    infinito y arrastre el offset de calibracion.
    """
    if hasattr(pipe, "decision_function"):
        return pipe.decision_function(X)
    p = np.clip(pipe.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def ejecutar(config_path: Path = DEFAULT_SETTINGS, calibrar: bool = True,
             nombre: str | None = None, algoritmo: str = "logistico") -> Path:
    cfg = cargar_settings(config_path)
    modelo = cfg["modelo"]
    # El RF hereda de 'modelo' todo menos sus propios artefactos, y marca sus
    # salidas con el sufijo '_rf' para no pisar las del logistico.
    es_rf = algoritmo == "rf"
    artefactos = {**modelo, **cfg.get("modelo_rf", {})} if es_rf else modelo
    # Dos nombres distintos a proposito: los overrides son del AREA (no dependen
    # del algoritmo), mientras que las salidas llevan ademas el sufijo del modelo.
    area_nombre = nombre_inferencia(cfg, nombre)
    etiqueta = nombre_inferencia(cfg, nombre, sufijo="rf" if es_rf else None)
    log.info("Modelo: %s | corrida: '%s' (las salidas gold se nombran con ella)",
             algoritmo, etiqueta)

    mpath = ruta_proyecto(modelo["dir"]) / artefactos["archivo"]
    meta_path = ruta_proyecto(modelo["dir"]) / artefactos["metadata"]
    if not mpath.exists():
        raise FileNotFoundError(
            f"Falta el modelo entrenado: {mpath}. "
            f"Corre {'train_rf.py' if es_rf else 'train.py'}."
        )
    pipe = joblib.load(mpath)
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    features = metadata["features"]           # orden congelado del entrenamiento

    cfg_inf, overrides = _cfg_para_inferencia(cfg, area_nombre)
    _avisar_drift(cfg_inf, metadata, overrides)
    extent = construir_extent(cfg_inf)
    gold = ruta_proyecto(cfg["gold"]["dir"])
    gold.mkdir(parents=True, exist_ok=True)

    # --- reconstruir features del area de inferencia EN MEMORIA ---
    # (una a la vez hacia un cubo preasignado; sin stack intermedio en disco).
    cubo = np.empty((len(features), extent.height, extent.width), dtype="float32")
    for i, feat in enumerate(features):
        cubo[i] = construir_feature(cfg_inf, feat, extent).astype("float32")
        log.info("  feature %d/%d '%s' lista", i + 1, len(features), feat)
    _avisar_extrapolacion(cubo, features, metadata)

    # --- calibracion: de riesgo relativo (base 0.5) a probabilidad absoluta ---
    cal = metadata.get("calibracion") if calibrar else None
    offset = float(cal["offset_logit"]) if cal else 0.0
    if cal:
        log.info("Calibrado a prevalencia real %.4f%% (offset al logit %+.3f)",
                 100 * cal["prevalencia_real"], offset)
    elif calibrar:
        log.warning("El modelo no trae calibracion; el mapa queda como riesgo relativo "
                    "(linea base 0.5, valores inflados). Re-entrena con train.py.")
    else:
        log.info("--sin-calibrar: el mapa queda como riesgo relativo (linea base 0.5).")

    # --- mascara del poligono de inferencia ---
    gdf = gpd.read_file(cfg_inf["area"]["path"], layer=cfg_inf["area"].get("layer")).to_crs(extent.crs)
    mask = rasterize(((g, 1) for g in gdf.geometry), out_shape=(extent.height, extent.width),
                     transform=extent.transform, fill=0, default_value=1, dtype="uint8")

    # --- prediccion por bloques de filas ---
    prob_path = gold / cfg["gold"]["probabilidad"].format(nombre=etiqueta)
    perfil_out = dict(
        driver="GTiff", height=extent.height, width=extent.width, count=1,
        dtype="float32", crs=extent.crs, transform=extent.transform, nodata=-1.0,
        compress="DEFLATE", tiled=True, blockxsize=512, blockysize=512, BIGTIFF="IF_SAFER",
    )
    block = int(cfg.get("procesamiento", {}).get("block_rows", 2048))
    dentro_tot = 0

    # Producto acompanante: la misma prediccion dividida por la prevalencia real,
    # que se lee como "cuantas veces el riesgo promedio del territorio" (1 = promedio).
    # Solo tiene sentido si hay calibracion: sin ella no existe una linea base real.
    base = cal["prevalencia_real"] if cal else None
    riesgo_path = gold / cfg["gold"].get(
        "riesgo_relativo", "riesgo_relativo_{nombre}.tif").format(nombre=etiqueta) if base else None

    with ExitStack() as pila:
        dst = pila.enter_context(rasterio.open(prob_path, "w", **perfil_out))
        dst_r = pila.enter_context(rasterio.open(riesgo_path, "w", **perfil_out)) if riesgo_path else None

        for fila in range(0, extent.height, block):
            n = min(block, extent.height - fila)
            X = cubo[:, fila:fila + n, :].reshape(len(features), -1).T   # (n*W, features)
            # logit + offset: con offset=0 es identico a predict_proba.
            z = _logit(pipe, X) + offset
            prob = expit(z).astype("float32").reshape(n, extent.width)
            mblock = mask[fila:fila + n] == 1
            ventana = rasterio.windows.Window(0, fila, extent.width, n)

            if dst_r is not None:
                riesgo = (prob / base).astype("float32")
                riesgo[~mblock] = -1.0
                dst_r.write(riesgo, 1, window=ventana)

            prob[~mblock] = -1.0                                         # fuera del poligono = nodata
            dst.write(prob, 1, window=ventana)
            dentro_tot += int(mblock.sum())

        tags_comunes = dict(
            area_inferencia=cfg_inf["area"]["path"], nombre_corrida=etiqueta,
            overrides=json.dumps(overrides) if overrides else "ninguno",
            algoritmo=metadata.get("algoritmo", "regresion_logistica"),
            modelo=str(mpath), features=",".join(features),
            calibracion=(f"King-Zeng, prevalencia real {cal['prevalencia_real']:.6f}"
                         if cal else "ninguna (riesgo relativo, linea base 0.5)"),
        )
        dst.set_band_description(1, "prob_deforestacion")
        dst.update_tags(descripcion="Probabilidad de deforestacion [0,1] (regresion logistica)",
                        **tags_comunes)
        if dst_r is not None:
            dst_r.set_band_description(1, "riesgo_relativo")
            dst_r.update_tags(
                descripcion=(f"Riesgo relativo (probabilidad / prevalencia real {base:.6f}). "
                             f"1 = riesgo promedio del territorio, 3 = el triple."),
                linea_base=f"{base:.6f}", **tags_comunes)

    log.info("Mapa de probabilidad escrito: %s (%s px dentro del poligono)",
             prob_path, f"{dentro_tot:,}")
    if riesgo_path:
        log.info("Mapa de riesgo relativo escrito: %s (1 = riesgo promedio)", riesgo_path)
    return prob_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Genera el mapa de probabilidad de deforestacion (gold).")
    parser.add_argument("--config", type=Path, default=DEFAULT_SETTINGS)
    parser.add_argument("--sin-calibrar", action="store_true",
                        help="No aplicar la correccion de prevalencia: el mapa sale como "
                             "riesgo relativo crudo (linea base 0.5, valores inflados).")
    parser.add_argument("--nombre", default=None,
                        help="Etiqueta para nombrar las salidas gold de esta corrida "
                             "(sobrescribe inferencia.nombre).")
    parser.add_argument("--modelo", choices=["logistico", "rf"], default="logistico",
                        help="Modelo a aplicar. 'rf' usa models/modelo_rf.joblib y "
                             "escribe las salidas con sufijo '_rf'.")
    args = parser.parse_args()

    configurar_log()
    ejecutar(args.config, calibrar=not args.sin_calibrar, nombre=args.nombre,
             algoritmo=args.modelo)


if __name__ == "__main__":
    main()
