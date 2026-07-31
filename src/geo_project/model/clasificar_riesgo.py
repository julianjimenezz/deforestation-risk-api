"""Clases de riesgo cruzadas con el bosque de un año (gold + bronze -> gold).

Toma el mapa continuo ``gold/riesgo_relativo.tif`` (1 = riesgo promedio del
territorio), lo corta en 6 clases ordinales y se queda SOLO con los pixeles que
eran bosque en el año elegido. Lo que no es bosque no se clasifica: ya no hay
nada que perder alli.

    1 muy bajo   (< 0.5x)     4 alto      (2 - 3x)
    2 bajo       (0.5 - 1x)   5 muy alto  (3 - 5x)
    3 moderado   (1 - 2x)     6 critico   (> 5x)
    0 sin categoria           (no bosque, o fuera del poligono de inferencia)

Junto al raster escribe un Excel con las hectareas de cada clase (hoja 'clases')
y de donde salio el dato (hoja 'procedencia'). Se desactiva poniendo
``clases_riesgo.reporte`` en null.

El año se elige con --anio y sale de los mismos zips de bronze que usa
historic_def.py. La leyenda SMByC de esos rasters es:

    1 Bosque estable | 2 Deforestacion | 3 Sin informacion
    4 Regeneracion   | 5 No bosque estable

Por defecto solo el codigo 1 cuenta como bosque (``clases_riesgo.valores_bosque``
en el settings). Si quieres contar tambien la regeneracion, pon [1, 4].

La grilla la manda el raster de riesgo, no el settings: asi el cruce siempre
queda alineado con el mapa que realmente tienes, aunque despues cambies
``inferencia.area_path``.

El cruce se hace sobre la corrida de inferencia que indique ``inferencia.nombre``
(o ``--nombre``), que es el mismo con el que ``predict.py`` nombro el riesgo.

Uso:
    python src/geo_project/model/clasificar_riesgo.py --anio 2023
    python src/geo_project/model/clasificar_riesgo.py --anio 2020 --valores-bosque 1 4
    python src/geo_project/model/clasificar_riesgo.py --anio 2023 --nombre otra_area
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window

if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(_root))            # utils/ (raiz)
    sys.path.insert(0, str(_root / "src"))    # geo_project/ (paquete)

from geo_project.pipeline.historic_def import descubrir_fuentes  # noqa: E402
from utils import (  # noqa: E402
    DEFAULT_SETTINGS,
    cargar_settings,
    configurar_log,
    nombre_inferencia,
    ruta_proyecto,
)

log = logging.getLogger("clasificar_riesgo")

# Se usan si el settings no trae la seccion clases_riesgo.
CORTES_POR_DEFECTO = [0.5, 1.0, 2.0, 3.0, 5.0]
NOMBRES_POR_DEFECTO = ["muy bajo", "bajo", "moderado", "alto", "muy alto", "critico"]


def _verificar_escritura(destinos: list[Path]) -> None:
    """Falla de una vez si alguna salida esta bloqueada, antes de calcular nada.

    En Windows, una capa cargada en QGIS deja el archivo tomado y la escritura
    revienta al final, despues de haber hecho todo el trabajo. Comprobarlo antes
    cuesta milisegundos y ahorra la corrida completa.

    Se prueba renombrando, no abriendo: QGIS deja abrir el archivo en r+b, lo que
    impide es BORRARLO, y GDAL borra antes de reescribir. Un rename fallido es la
    señal fiable. Si funciona se deshace en el acto.
    """
    tomados = []
    for p in destinos:
        if not p.exists():
            continue
        tmp = p.with_name(p.name + ".lockcheck")
        try:
            p.rename(tmp)
        except OSError:
            tomados.append(p.name)
        else:
            tmp.rename(p)
    if tomados:
        raise PermissionError(
            "No se puede sobrescribir: " + ", ".join(tomados) + "\n"
            "Estan abiertos por otro programa (tipicamente cargados en QGIS). "
            "Quita esas capas del proyecto y vuelve a correr."
        )


def _escribir_reporte(destino: Path, filas: list[dict[str, Any]],
                      contexto: list[tuple[str, Any]]) -> None:
    """Excel con las hectareas por clase + una hoja con la procedencia del dato.

    Se escribe con pandas/openpyxl. Si openpyxl no esta instalado se cae a CSV en
    vez de reventar: el raster ya quedo escrito y el reporte es un extra.
    """
    import pandas as pd

    tabla = pd.DataFrame(filas)
    ficha = pd.DataFrame(contexto, columns=["campo", "valor"])
    try:
        with pd.ExcelWriter(destino, engine="openpyxl") as xls:
            tabla.to_excel(xls, sheet_name="clases", index=False)
            ficha.to_excel(xls, sheet_name="procedencia", index=False)
            for hoja, df in (("clases", tabla), ("procedencia", ficha)):
                ws = xls.sheets[hoja]
                for i, col in enumerate(df.columns, start=1):
                    ancho = max(len(str(col)), *(len(str(v)) for v in df[col])) + 2
                    ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = min(ancho, 60)
    except ImportError:
        destino = destino.with_suffix(".csv")
        tabla.to_csv(destino, index=False, encoding="utf-8-sig")
        log.warning("openpyxl no esta instalado; el reporte se escribio como CSV.")
    log.info("Reporte: %s", destino)


def _etiquetas(cortes: list[float], nombres: list[str]) -> list[str]:
    """'muy bajo (< 0.5x)', 'moderado (1 - 2x)', ... para logs y tags."""
    etq = [f"{nombres[0]} (< {cortes[0]:g}x)"]
    etq += [f"{n} ({a:g} - {b:g}x)" for n, a, b in zip(nombres[1:-1], cortes[:-1], cortes[1:])]
    etq.append(f"{nombres[-1]} (> {cortes[-1]:g}x)")
    return etq


def ejecutar(config_path: Path = DEFAULT_SETTINGS, anio: int | None = None,
             valores_bosque: list[int] | None = None, nombre: str | None = None,
             algoritmo: str = "logistico") -> Path:
    cfg = cargar_settings(config_path)
    seccion = cfg.get("clases_riesgo", {})
    # Mismo nombre que uso predict.py: asi se encuentra el riesgo de esa corrida.
    etiqueta = nombre_inferencia(cfg, nombre, sufijo="rf" if algoritmo == "rf" else None)

    cortes = [float(c) for c in seccion.get("cortes", CORTES_POR_DEFECTO)]
    nombres = list(seccion.get("nombres", NOMBRES_POR_DEFECTO))
    if len(nombres) != len(cortes) + 1:
        raise ValueError(
            f"clases_riesgo: {len(cortes)} cortes necesitan {len(cortes) + 1} nombres, "
            f"pero hay {len(nombres)}."
        )
    if sorted(cortes) != cortes:
        raise ValueError(f"clases_riesgo.cortes debe ir en orden ascendente: {cortes}")

    anio = int(anio if anio is not None else seccion.get("anio_bosque", cfg["periodo"]["fin"]))
    bosque_ok = [int(v) for v in (valores_bosque or seccion.get("valores_bosque", [1]))]
    etiquetas = _etiquetas(cortes, nombres)

    gold = ruta_proyecto(cfg["gold"]["dir"])
    riesgo_path = gold / cfg["gold"].get(
        "riesgo_relativo", "riesgo_relativo_{nombre}.tif").format(nombre=etiqueta)
    if not riesgo_path.exists():
        disponibles = sorted(p.name for p in gold.glob("riesgo_relativo*.tif"))
        raise FileNotFoundError(
            f"Falta el mapa de riesgo de la corrida '{etiqueta}': {riesgo_path}\n"
            + (f"En gold hay: {disponibles}. Usa --nombre para elegir una de esas corridas."
               if disponibles else
               "No hay ningun riesgo_relativo en gold. Corre predict.py "
               "(necesita un modelo con calibracion).")
        )

    # Las salidas se comprueban ANTES de calcular: si una esta abierta en QGIS,
    # es mejor enterarse ahora que despues de cruzar millones de pixeles.
    plantilla_reporte = seccion.get("reporte")
    _verificar_escritura([
        gold / seccion.get("salida", "clases_riesgo_{nombre}_bosque_{anio}.tif")
        .format(nombre=etiqueta, anio=anio),
        *([gold / plantilla_reporte.format(nombre=etiqueta, anio=anio)] if plantilla_reporte else []),
    ])

    # --- el raster de riesgo define la grilla del cruce ---
    with rasterio.open(riesgo_path) as src:
        perfil = src.profile
        nodata_riesgo = src.nodata if src.nodata is not None else -1.0
        tags_riesgo = src.tags()      # procedencia: area, algoritmo, features, overrides
    alto, ancho = perfil["height"], perfil["width"]
    res = abs(perfil["transform"].a)
    ha_px = res * res / 10_000
    log.info("Grilla del cruce (la manda %s): %d x %d px @ %g m | %s",
             riesgo_path.name, ancho, alto, res, perfil["crs"])

    # --- insumo de bosque del año pedido (mismo bronze que historic_def) ---
    fuente = descubrir_fuentes(cfg, anio, anio)[0]
    log.info("Bosque %d: %s", anio, fuente.miembro)
    log.info("Cuentan como bosque los codigos %s", bosque_ok)

    salida = gold / seccion.get(
        "salida", "clases_riesgo_{nombre}_bosque_{anio}.tif").format(nombre=etiqueta, anio=anio)
    perfil_out = {**perfil, "dtype": "uint8", "nodata": 0, "compress": "DEFLATE"}

    block = int(cfg.get("procesamiento", {}).get("block_rows", 2048))
    conteo = np.zeros(len(nombres) + 1, dtype="int64")   # indice 0 = sin categoria
    n_bosque = n_riesgo_valido = n_descartado = 0

    with rasterio.open(fuente.uri) as src_b:
        vrt_opts = dict(
            src_crs=src_b.crs or cfg["proyecto"].get("crs_origen_por_defecto"),
            crs=perfil["crs"], transform=perfil["transform"],
            width=ancho, height=alto,
            resampling=Resampling[cfg.get("procesamiento", {}).get("remuestreo", "nearest")],
            nodata=0,
        )
        if src_b.nodata is not None:
            vrt_opts["src_nodata"] = src_b.nodata

        with WarpedVRT(src_b, **vrt_opts) as vrt, \
                rasterio.open(riesgo_path) as src_r, \
                rasterio.open(salida, "w", **perfil_out) as dst:

            for fila in range(0, alto, block):
                n = min(block, alto - fila)
                ventana = Window(0, fila, ancho, n)

                riesgo = src_r.read(1, window=ventana)
                cambio = vrt.read(1, window=ventana)

                hay_riesgo = riesgo != nodata_riesgo
                hay_bosque = np.isin(cambio, bosque_ok)

                # digitize devuelve 0..len(cortes); +1 lo lleva a las clases 1..N.
                clases = (np.digitize(riesgo, cortes, right=False) + 1).astype("uint8")
                clases[~(hay_riesgo & hay_bosque)] = 0      # no bosque = sin categoria

                dst.write(clases, 1, window=ventana)
                conteo += np.bincount(clases.reshape(-1), minlength=len(conteo))
                # Solo dentro del poligono: el recuadro trae bosque que no se predijo.
                n_bosque += int((hay_bosque & hay_riesgo).sum())
                n_riesgo_valido += int(hay_riesgo.sum())
                n_descartado += int((hay_riesgo & ~hay_bosque).sum())

            dst.set_band_description(1, f"clase_riesgo_bosque_{anio}")
            dst.update_tags(
                descripcion=("Clase de riesgo de deforestacion sobre bosque "
                             f"{anio} (0 = sin categoria / no bosque)"),
                anio_bosque=anio, nombre_corrida=etiqueta,
                fuente_bosque=fuente.zip_path.name,
                valores_bosque=",".join(str(v) for v in bosque_ok),
                riesgo_origen=riesgo_path.name,
                cortes_riesgo_relativo=",".join(f"{c:g}" for c in cortes),
                **{f"clase_{i}": e for i, e in enumerate(etiquetas, start=1)},
            )

    # --- resumen ---
    log.info("Poligono de inferencia: %s px | bosque %d: %s px (%.1f%%)",
             f"{n_riesgo_valido:,}", anio, f"{n_bosque:,}",
             100 * n_bosque / n_riesgo_valido if n_riesgo_valido else 0.0)
    log.info("Descartado por no ser bosque: %s px (%s ha)",
             f"{n_descartado:,}", f"{n_descartado * ha_px:,.0f}")

    clasificado = int(conteo[1:].sum())
    log.info("Clases sobre bosque %d (%s px, %s ha):",
             anio, f"{clasificado:,}", f"{clasificado * ha_px:,.0f}")

    filas: list[dict[str, Any]] = []
    for i, etq in enumerate(etiquetas, start=1):
        c = int(conteo[i])
        pct = 100 * c / clasificado if clasificado else 0.0
        log.info("  %d  %-24s %10s px  %12s ha  %6.2f%%",
                 i, etq, f"{c:,}", f"{c * ha_px:,.0f}", pct)
        lo = 0.0 if i == 1 else cortes[i - 2]
        hi = cortes[i - 1] if i <= len(cortes) else None
        filas.append({
            "clase": i,
            "nombre": nombres[i - 1],
            "riesgo_min_x": lo,
            "riesgo_max_x": hi,          # vacio en la ultima: no tiene tope
            "rango": etq[etq.find("(") + 1:etq.rfind(")")],
            "pixeles": c,
            "hectareas": round(c * ha_px, 2),
            "pct_del_bosque": round(pct, 3),
        })

    # Filas de control: cierran el balance de area del poligono.
    filas.append({"clase": None, "nombre": "TOTAL bosque clasificado", "pixeles": clasificado,
                  "hectareas": round(clasificado * ha_px, 2), "pct_del_bosque": 100.0})
    filas.append({"clase": 0, "nombre": "sin categoria (no bosque)", "pixeles": n_descartado,
                  "hectareas": round(n_descartado * ha_px, 2), "pct_del_bosque": None})
    filas.append({"clase": None, "nombre": "TOTAL poligono", "pixeles": n_riesgo_valido,
                  "hectareas": round(n_riesgo_valido * ha_px, 2), "pct_del_bosque": None})

    if plantilla_reporte:
        _escribir_reporte(
            gold / plantilla_reporte.format(nombre=etiqueta, anio=anio),
            filas,
            [
                ("corrida", etiqueta),
                ("algoritmo", tags_riesgo.get("algoritmo", "no registrado")),
                ("area_inferencia", tags_riesgo.get("area_inferencia", "?")),
                ("features", tags_riesgo.get("features", "?")),
                ("overrides", tags_riesgo.get("overrides", "ninguno")),
                ("riesgo_origen", riesgo_path.name),
                ("anio_bosque", anio),
                ("fuente_bosque", fuente.zip_path.name),
                ("codigos_bosque", ",".join(str(v) for v in bosque_ok)),
                ("cortes_riesgo_relativo", ",".join(f"{c:g}" for c in cortes)),
                ("resolucion_m", res),
                ("ha_por_pixel", ha_px),
                ("raster_clases", salida.name),
            ],
        )

    log.info("Escrito: %s", salida)
    return salida


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cruza las clases de riesgo con el bosque de un año (gold).")
    parser.add_argument("--config", type=Path, default=DEFAULT_SETTINGS)
    parser.add_argument("--anio", type=int, default=None,
                        help="Año del mapa de bosque (por defecto clases_riesgo.anio_bosque).")
    parser.add_argument("--valores-bosque", type=int, nargs="+", default=None,
                        help="Codigos de la leyenda que cuentan como bosque "
                             "(1=estable, 4=regeneracion). Por defecto: 1.")
    parser.add_argument("--nombre", default=None,
                        help="Corrida de inferencia a cruzar (sobrescribe inferencia.nombre). "
                             "Debe ser el mismo con el que corriste predict.py.")
    parser.add_argument("--modelo", choices=["logistico", "rf"], default="logistico",
                        help="Debe coincidir con el que se uso en predict.py.")
    args = parser.parse_args()

    configurar_log()
    ejecutar(args.config, args.anio, args.valores_bosque, args.nombre, args.modelo)


if __name__ == "__main__":
    main()
