"""Entrenamiento del modelo alternativo Random Forest (gold -> models).

NO reemplaza a train.py. Usa la misma tabla, las mismas features y el mismo
holdout espacial por bloques, pero guarda sus propios artefactos
(models/modelo_rf.joblib, models/metadata_rf.json) para poder comparar los dos
modelos sobre exactamente el mismo terreno.

Se reutiliza todo lo que ya define el problema -- el split espacial, la
prevalencia real y la correccion de King-Zeng -- importandolo de train.py, de
modo que la unica diferencia entre ambos modelos sea el algoritmo.

Sobre la calibracion: el offset de King-Zeng se aplica en el espacio del logit,
asi que sirve para cualquier clasificador probabilistico, no solo para la
regresion logistica. La condicion es que el modelo NO devuelva probabilidades 0
o 1 exactas: ahi el logit es infinito y el offset no puede corregir nada. Por eso
``min_samples_leaf`` viene alto en el settings -- con hojas grandes cada arbol
vota una proporcion intermedia y el bosque no satura.

Uso:
    python src/geo_project/model/train_rf.py
    python src/geo_project/model/train_rf.py --arboles 400
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    roc_auc_score,
)

if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(_root))            # utils/ (raiz)
    sys.path.insert(0, str(_root / "src"))    # geo_project/ (paquete)

from geo_project.model.train import (  # noqa: E402
    _calibracion,
    _prevalencia_real,
    _snapshot_features,
    _split_espacial,
)
from utils import (  # noqa: E402
    DEFAULT_SETTINGS,
    cargar_settings,
    configurar_log,
    ruta_proyecto,
)

log = logging.getLogger("train_rf")


def _metricas(y_true: np.ndarray, prob: np.ndarray) -> dict[str, Any]:
    """Mismas metricas que train.py, para que la comparacion sea directa."""
    cm = confusion_matrix(y_true, (prob >= 0.5).astype(int))
    return {
        "roc_auc": float(roc_auc_score(y_true, prob)),
        "pr_auc": float(average_precision_score(y_true, prob)),
        "matriz_confusion_0.5": cm.tolist(),
        "prevalencia_test": float(y_true.mean()),
    }


def _comparar_con_logistico(cfg: dict[str, Any], metricas: dict[str, Any]) -> None:
    """Imprime lado a lado contra el modelo logistico, si ya esta entrenado."""
    ruta = ruta_proyecto(cfg["modelo"]["dir"]) / cfg["modelo"]["metadata"]
    if not ruta.exists():
        log.info("No hay metadata del modelo logistico; se omite la comparacion.")
        return
    otro = json.loads(ruta.read_text(encoding="utf-8")).get("metricas", {})
    log.info("Comparacion sobre el MISMO holdout espacial:")
    log.info("    %-10s %12s %12s", "", "logistico", "random forest")
    for k in ("roc_auc", "pr_auc"):
        a, b = otro.get(k), metricas.get(k)
        if a is None or b is None:
            continue
        log.info("    %-10s %12.4f %12.4f   (%+.4f)", k, a, b, b - a)


def ejecutar(config_path: Path = DEFAULT_SETTINGS, arboles: int | None = None) -> Path:
    cfg = cargar_settings(config_path)
    modelo = cfg["modelo"]                      # features, validacion, area: se heredan
    rf_cfg = cfg.get("modelo_rf", {})
    features = list(modelo["features"])

    tabla = ruta_proyecto(cfg["gold"]["dir"]) / cfg["gold"]["tabla_entrenamiento"]
    if not tabla.exists():
        raise FileNotFoundError(f"Falta la tabla de entrenamiento: {tabla}. Corre build_dataset.py.")
    df = pd.read_parquet(tabla)
    faltan = [f for f in features if f not in df.columns]
    if faltan:
        raise ValueError(
            f"La tabla no tiene las features {faltan}. Vuelve a correr build_dataset.py "
            f"con la lista actual de 'modelo.features'."
        )
    log.info("Tabla cargada: %s filas, %d features", f"{len(df):,}", len(features))

    X = df[features].to_numpy(dtype="float32")   # el RF no necesita estandarizar
    y = df["deforestacion"].to_numpy(dtype="int8")

    val = modelo["validacion"]
    tr, te = _split_espacial(df, float(val["bloque_km"]) * 1000,
                             float(val["test_fraccion"]), int(val["semilla"]))

    hp = dict(rf_cfg.get("hiperparametros", {}))
    if arboles is not None:
        hp["n_estimators"] = int(arboles)
    log.info("Ajustando Random Forest sobre %s filas | %s", f"{tr.sum():,}", hp)
    rf = RandomForestClassifier(**hp)
    rf.fit(X[tr], y[tr])

    # --- evaluacion en los mismos bloques de test ---
    metricas: dict[str, Any] = {"n_train": int(tr.sum()), "n_test": int(te.sum())}
    if te.sum() > 0 and len(np.unique(y[te])) == 2:
        p_te = rf.predict_proba(X[te])[:, 1]
        metricas.update(_metricas(y[te], p_te))
        log.info("TEST (bloques espaciales): ROC-AUC=%.4f | PR-AUC=%.4f | prevalencia=%.3f",
                 metricas["roc_auc"], metricas["pr_auc"], metricas["prevalencia_test"])
        log.info("Matriz de confusion @0.5 [ [TN FP] [FN TP] ]: %s",
                 metricas["matriz_confusion_0.5"])
        # Si el bosque satura, la correccion de prevalencia no puede corregirlo.
        saturadas = float(np.mean((p_te <= 1e-6) | (p_te >= 1 - 1e-6)))
        metricas["fraccion_saturada"] = saturadas
        if saturadas > 0.01:
            log.warning("El %.2f%% de las predicciones son 0 o 1 exactos: en esos pixeles "
                        "la calibracion no puede actuar. Sube 'min_samples_leaf'.", 100 * saturadas)
        else:
            log.info("Predicciones saturadas (0 o 1 exactos): %.4f%% -- la calibracion es aplicable.",
                     100 * saturadas)
    else:
        log.warning("El holdout no tiene ambas clases; se omiten metricas.")

    calibracion = _calibracion(_prevalencia_real(cfg), y[tr], hp.get("class_weight", "balanced"))

    importancias = dict(zip(features, (float(v) for v in rf.feature_importances_)))
    log.info("Importancia de las features (reduccion de impureza):")
    for f, v in sorted(importancias.items(), key=lambda kv: -kv[1]):
        log.info("    %-18s %.4f", f, v)

    # --- guardar ---
    mdir = ruta_proyecto(modelo["dir"])
    mdir.mkdir(parents=True, exist_ok=True)
    modelo_path = mdir / rf_cfg.get("archivo", "modelo_rf.joblib")
    joblib.dump(rf, modelo_path)

    metadata = {
        "creado": datetime.now().isoformat(timespec="seconds"),
        "algoritmo": "random_forest",
        "target": "deforestacion",
        "periodo": [cfg["periodo"]["inicio"], cfg["periodo"]["fin"]],
        "features": features,
        "features_params": _snapshot_features(cfg, features),
        "area_entrenamiento": modelo["area_entrenamiento_path"],
        "crs": cfg["proyecto"]["crs"],
        "resolucion_m": cfg["area"]["resolucion_m"],
        # El RF no estandariza, pero se guardan media y sd de entrenamiento para
        # que predict.py pueda seguir avisando de extrapolacion igual que siempre.
        "scaler": {"mean": X[tr].mean(axis=0).tolist(), "scale": X[tr].std(axis=0).tolist()},
        "importancias": importancias,
        "hiperparametros": hp,
        "metricas": metricas,
    }
    if calibracion is not None:
        metadata["calibracion"] = calibracion

    meta_path = mdir / rf_cfg.get("metadata", "metadata_rf.json")
    meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    reporte = ruta_proyecto(cfg["gold"]["dir"]) / rf_cfg.get("reporte", "reporte_metricas_rf.json")
    reporte.parent.mkdir(parents=True, exist_ok=True)
    reporte.write_text(json.dumps({"metricas": metricas, "importancias": importancias},
                                  indent=2, ensure_ascii=False), encoding="utf-8")

    _comparar_con_logistico(cfg, metricas)
    log.info("Modelo guardado: %s", modelo_path)
    log.info("Metadata: %s", meta_path)
    return modelo_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Entrena el modelo alternativo Random Forest (no toca el logistico).")
    parser.add_argument("--config", type=Path, default=DEFAULT_SETTINGS)
    parser.add_argument("--arboles", type=int, default=None,
                        help="Numero de arboles (sobrescribe modelo_rf.hiperparametros.n_estimators).")
    args = parser.parse_args()

    configurar_log()
    ejecutar(args.config, args.arboles)


if __name__ == "__main__":
    main()
