"""
API de riesgo de deforestacion.

Expone los productos de data/gold/ como un servicio HTTP: en vez de abrir el
.tif en QGIS, cualquiera consulta el riesgo de un punto por internet.

    uvicorn api:app --reload
    -> http://localhost:8000/docs
"""

from pathlib import Path

import rasterio
from fastapi import FastAPI, HTTPException, Query
from pyproj import Transformer

GOLD = Path(__file__).parent / "data" / "gold"

# Leyenda de clases_riesgo.py (0 = nodata: no bosque o fuera del poligono).
NOMBRES = {
    0: "sin categoria",
    1: "muy bajo",
    2: "bajo",
    3: "moderado",
    4: "alto",
    5: "muy alto",
    6: "critico",
}

app = FastAPI(
    title="Deforestation Risk API",
    description=(
        "Consulta el riesgo de deforestacion por punto, sobre las clases "
        "derivadas de un modelo entrenado en VAPUES (Colombia). "
        "1x = riesgo promedio del territorio de referencia."
    ),
    version="0.1.0",
)


def _corridas() -> dict[str, Path]:
    """Descubre las corridas disponibles a partir de los .tif de gold.

    clases_riesgo_pitu_rf_bosque_2023.tif  ->  "pitu_rf_2023"
    """
    encontradas = {}
    for ruta in sorted(GOLD.glob("clases_riesgo_*_bosque_*.tif")):
        partes = ruta.stem.replace("clases_riesgo_", "").split("_bosque_")
        encontradas[f"{partes[0]}_{partes[1]}"] = ruta
    return encontradas


CORRIDAS = _corridas()

# Un dataset abierto por corrida: rasterio mantiene el archivo mapeado y solo
# lee los bytes del pixel pedido, asi que no se carga nada completo en memoria.
_ABIERTOS = {nombre: rasterio.open(ruta) for nombre, ruta in CORRIDAS.items()}
_TRANSFORMERS = {
    nombre: Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
    for nombre, src in _ABIERTOS.items()
}


@app.get("/areas", summary="Corridas disponibles")
def areas():
    """Lista las areas procesadas y su grilla."""
    salida = []
    for nombre, src in _ABIERTOS.items():
        izq, abajo, der, arriba = src.bounds
        salida.append(
            {
                "id": nombre,
                "archivo": CORRIDAS[nombre].name,
                "crs": str(src.crs),
                "resolucion_m": abs(src.transform.a),
                "dimensiones_px": [src.width, src.height],
                "bounds": [izq, abajo, der, arriba],
            }
        )
    return {"total": len(salida), "corridas": salida}


@app.get("/riesgo", summary="Clase de riesgo en un punto")
def riesgo(
    lon: float = Query(..., description="Longitud en grados (EPSG:4326)"),
    lat: float = Query(..., description="Latitud en grados (EPSG:4326)"),
    area: str = Query(..., description="id de /areas, p.ej. pitu_rf_2023"),
):
    """Devuelve la clase de riesgo del pixel de 30 x 30 m que contiene el punto."""
    if area not in _ABIERTOS:
        raise HTTPException(
            status_code=404,
            detail=f"Corrida '{area}' no existe. Disponibles: {sorted(_ABIERTOS)}",
        )

    src = _ABIERTOS[area]
    x, y = _TRANSFORMERS[area].transform(lon, lat)

    izq, abajo, der, arriba = src.bounds
    if not (izq <= x <= der and abajo <= y <= arriba):
        raise HTTPException(
            status_code=422, detail="El punto cae fuera del area de esta corrida"
        )

    clase = int(next(src.sample([(x, y)]))[0])
    return {
        "area": area,
        "lon": lon,
        "lat": lat,
        "clase": clase,
        "nombre": NOMBRES.get(clase, "desconocida"),
        "en_bosque": clase != 0,
    }


@app.get("/health", summary="Estado del servicio")
def health():
    return {"status": "ok", "corridas_cargadas": len(_ABIERTOS)}
