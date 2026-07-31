"""Subpaquete del modelo de regresion logistica de deforestacion.

    build_dataset.py  silver -> gold/stack + tabla de entrenamiento (muestra X, y)
    train.py          tabla  -> models/ (modelo + metadata + metricas)
    predict.py        inferencia.area_path -> gold/probabilidad_deforestacion.tif

features.py centraliza como se construye/lee cada covariable, de modo que el
entrenamiento y la inferencia usen definiciones identicas.
"""
