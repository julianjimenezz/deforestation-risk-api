"""Entrenamiento del modelo de regresion logistica (gold -> models).

- Lee gold/tabla_entrenamiento.parquet.
- Estandariza las features (StandardScaler) y ajusta una regresion logistica.
- Evalua con holdout por BLOQUES ESPACIALES (no aleatorio) para no inflar las
  metricas por autocorrelacion espacial.
- Calcula la prevalencia REAL de deforestacion en el poligono de entrenamiento y
  deriva el intercepto corregido de King-Zeng, para que la inferencia pueda dar
  probabilidades absolutas y no solo riesgo relativo.
- Guarda el modelo (models/modelo_logistico.joblib) y metadata.json con las
  features, sus parametros, el scaler, los coeficientes, la calibracion y las
  metricas.

Uso:
    python src/geo_project/model/train.py
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import rasterio
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(_root))            # utils/ (raiz)
    sys.path.insert(0, str(_root / "src"))    # geo_project/ (paquete)

from geo_project.model.build_dataset import mascara_poligono  # noqa: E402
from geo_project.model.features import ruta_target  # noqa: E402
from utils import (  # noqa: E402
    DEFAULT_SETTINGS,
    cargar_settings,
    configurar_log,
    construir_extent,
    ruta_proyecto,
)

log = logging.getLogger("train")


def _split_espacial(df: pd.DataFrame, bloque_m: float, test_frac: float, semilla: int):
    """Reparte bloques espaciales de tamano bloque_m a train/test."""
    bx = np.floor(df["x"].to_numpy() / bloque_m).astype("int64")
    by = np.floor(df["y"].to_numpy() / bloque_m).astype("int64")
    bloque = bx * 100003 + by  # id unico por bloque
    ids = np.unique(bloque)
    rng = np.random.default_rng(semilla)
    rng.shuffle(ids)
    n_test = max(1, int(round(len(ids) * test_frac)))
    ids_test = set(ids[:n_test].tolist())
    es_test = np.array([b in ids_test for b in bloque])
    log.info("Bloques espaciales: %d (%d test / %d train)", len(ids), n_test, len(ids) - n_test)
    return ~es_test, es_test


def _prevalencia_real(cfg: dict[str, Any]) -> float | None:
    """Fraccion de pixeles deforestados dentro del poligono de entrenamiento.

    Es la prevalencia poblacional (tau) que el muestreo balanceado destruye. Se
    lee del raster target completo, no de la tabla, porque la tabla ya viene
    remuestreada 1:1. Devuelve None si no se puede calcular (sin bloquear el
    entrenamiento: la calibracion es opcional).
    """
    target = ruta_target(cfg)
    if not target.exists():
        log.warning("No existe %s; se omite la calibracion de prevalencia.", target)
        return None

    extent = construir_extent(cfg)
    with rasterio.open(target) as d:
        if (d.height, d.width) != (extent.height, extent.width):
            log.warning("El target es %dx%d y la grilla actual %dx%d; se omite la calibracion.",
                        d.width, d.height, extent.width, extent.height)
            return None
        y_full = d.read(1)

    dentro = mascara_poligono(cfg, extent, "area_entrenamiento_path") == 1
    n = int(dentro.sum())
    if n == 0:
        log.warning("El poligono de entrenamiento no cubre ningun pixel; se omite la calibracion.")
        return None

    pos = int(np.count_nonzero((y_full > 0) & dentro))
    tau = pos / n
    log.info("Prevalencia real en el poligono: %s / %s px = %.4f%%",
             f"{pos:,}", f"{n:,}", 100 * tau)
    return tau


def _calibracion(tau: float | None, y_train: np.ndarray, class_weight: Any) -> dict[str, Any] | None:
    """Correccion de King-Zeng del intercepto (muestreo balanceado -> prevalencia real).

    El modelo se ajusta sobre una muestra ~50/50, asi que su linea base es 0.5 y
    no la prevalencia real: el mapa ordena bien el riesgo pero infla los valores
    absolutos. Restarle este offset al logit devuelve probabilidades legibles
    como tales, sin tocar los coeficientes (el ordenamiento no cambia).
    """
    if tau is None or not 0.0 < tau < 1.0:
        return None

    # class_weight='balanced' iguala el peso total de ambas clases, asi que la
    # prevalencia efectiva del ajuste es 0.5 exacta, no la del conteo crudo.
    ybar = 0.5 if class_weight == "balanced" else float(y_train.mean())
    if not 0.0 < ybar < 1.0:
        return None

    offset = -math.log(((1 - tau) / tau) * (ybar / (1 - ybar)))
    log.info("Calibracion King-Zeng: prevalencia real %.4f%% vs muestra %.1f%% "
             "-> offset al logit %+.3f", 100 * tau, 100 * ybar, offset)
    return {
        "prevalencia_real": tau,
        "prevalencia_muestra_efectiva": ybar,
        "offset_logit": offset,
    }


def _snapshot_features(cfg: dict[str, Any], features: list[str]) -> dict[str, Any]:
    """Congela los parametros de cada feature para validar en inferencia."""
    snap = {}
    for f in features:
        s = cfg[f]
        snap[f] = {
            "tipo_salida": s.get("tipo_salida"),
            "buffer_m": s.get("buffer_m"),
            "margen_distancia_m": s.get("margen_distancia_m"),
            "filtro_campo": s.get("filtro_campo"),
            "filtro_valores": s.get("filtro_valores"),
            "periodo": s.get("periodo"),
            "umbral_ha": s.get("umbral_ha"),
            "umbral_grados": s.get("umbral_grados"),
        }
    return snap


def ejecutar(config_path: Path = DEFAULT_SETTINGS) -> Path:
    cfg = cargar_settings(config_path)
    modelo = cfg["modelo"]
    features = list(modelo["features"])

    tabla = ruta_proyecto(cfg["gold"]["dir"]) / cfg["gold"]["tabla_entrenamiento"]
    if not tabla.exists():
        raise FileNotFoundError(f"Falta la tabla de entrenamiento: {tabla}. Corre build_dataset.py.")
    df = pd.read_parquet(tabla)
    log.info("Tabla cargada: %s filas, %d features", f"{len(df):,}", len(features))

    X = df[features].to_numpy(dtype="float64")
    y = df["deforestacion"].to_numpy(dtype="int8")

    val = modelo["validacion"]
    tr, te = _split_espacial(df, float(val["bloque_km"]) * 1000,
                             float(val["test_fraccion"]), int(val["semilla"]))

    hp = modelo["hiperparametros"]
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(
            class_weight=hp.get("class_weight", "balanced"),
            max_iter=int(hp.get("max_iter", 1000)),
        )),
    ])
    log.info("Ajustando regresion logistica sobre %s filas de train...", f"{tr.sum():,}")
    pipe.fit(X[tr], y[tr])

    # --- evaluacion en bloques de test ---
    metricas: dict[str, Any] = {"n_train": int(tr.sum()), "n_test": int(te.sum())}
    if te.sum() > 0 and len(np.unique(y[te])) == 2:
        p_te = pipe.predict_proba(X[te])[:, 1]
        metricas["roc_auc"] = float(roc_auc_score(y[te], p_te))
        metricas["pr_auc"] = float(average_precision_score(y[te], p_te))
        cm = confusion_matrix(y[te], (p_te >= 0.5).astype(int))
        metricas["matriz_confusion_0.5"] = cm.tolist()
        metricas["prevalencia_test"] = float(y[te].mean())
        log.info("TEST (bloques espaciales): ROC-AUC=%.3f | PR-AUC=%.3f | prevalencia=%.3f",
                 metricas["roc_auc"], metricas["pr_auc"], metricas["prevalencia_test"])
        log.info("Matriz de confusion @0.5 [ [TN FP] [FN TP] ]: %s", cm.tolist())
    else:
        log.warning("El holdout no tiene ambas clases; se omiten metricas.")

    # --- calibracion a prevalencia real (opcional; no altera el ordenamiento) ---
    calibracion = _calibracion(_prevalencia_real(cfg), y[tr], hp.get("class_weight", "balanced"))

    # --- coeficientes (sobre features estandarizadas => comparables) ---
    lr = pipe.named_steps["lr"]
    coefs = dict(zip(features, lr.coef_[0].tolist()))
    log.info("Coeficientes (features estandarizadas, ordenados por magnitud):")
    for f, c in sorted(coefs.items(), key=lambda kv: -abs(kv[1])):
        signo = "mas def. al ALEJARSE" if c > 0 else "mas def. al ACERCARSE"
        log.info("    %-10s %+.3f  (%s)", f, c, signo)

    # --- guardar modelo + metadata ---
    mdir = ruta_proyecto(modelo["dir"])
    mdir.mkdir(parents=True, exist_ok=True)
    modelo_path = mdir / modelo["archivo"]
    joblib.dump(pipe, modelo_path)

    scaler = pipe.named_steps["scaler"]
    metadata = {
        "creado": datetime.now().isoformat(timespec="seconds"),
        "target": "deforestacion",
        "periodo": [cfg["periodo"]["inicio"], cfg["periodo"]["fin"]],
        "features": features,
        "features_params": _snapshot_features(cfg, features),
        "area_entrenamiento": modelo["area_entrenamiento_path"],
        "crs": cfg["proyecto"]["crs"],
        "resolucion_m": cfg["area"]["resolucion_m"],
        "scaler": {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()},
        "coeficientes": coefs,
        "intercepto": float(lr.intercept_[0]),
        "hiperparametros": hp,
        "metricas": metricas,
    }
    if calibracion is not None:
        calibracion["intercepto_calibrado"] = float(lr.intercept_[0]) + calibracion["offset_logit"]
        metadata["calibracion"] = calibracion
    meta_path = mdir / modelo["metadata"]
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    # copia del reporte de metricas en gold
    reporte = ruta_proyecto(cfg["gold"]["dir"]) / cfg["gold"]["reporte"]
    reporte.parent.mkdir(parents=True, exist_ok=True)
    reporte.write_text(json.dumps({"metricas": metricas, "coeficientes": coefs},
                                  indent=2, ensure_ascii=False), encoding="utf-8")

    log.info("Modelo guardado: %s", modelo_path)
    log.info("Metadata: %s", meta_path)
    return modelo_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrena la regresion logistica (models).")
    parser.add_argument("--config", type=Path, default=DEFAULT_SETTINGS)
    args = parser.parse_args()

    configurar_log()
    ejecutar(args.config)


if __name__ == "__main__":
    main()
