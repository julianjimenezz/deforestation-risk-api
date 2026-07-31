"""Rasterizado de proximidad sobre capas vectoriales (lineas, puntos, poligonos).

Logica compartida por los pipelines de proximidad (rios, vias, coca, mineria):
recorta la capa al extent y produce, segun ``tipo_salida`` del settings, una de
dos capas sobre la grilla maestra:

    binario   -> buffer de N metros quemado como 1/0
    distancia -> distancia euclidiana (m) al elemento mas cercano (continua)

Un pipeline nuevo se reduce a una seccion en el settings.yaml y una llamada a
``pipeline_buffer(cfg, "mi_capa")``.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Callable

import geopandas as gpd
import numpy as np
from rasterio.features import rasterize
from scipy.ndimage import distance_transform_edt

from utils.grid import DEFAULT_SETTINGS, Extent, construir_extent, ruta_proyecto
from utils.raster import escribir_raster, ruta_salida

log = logging.getLogger("vector")


# ---------------------------------------------------------------------------
# Carga
# ---------------------------------------------------------------------------
# GDAL no siempre trae el driver Parquet, asi que geoparquet se lee por geopandas
# (read_parquet) en vez de por OGR (read_file).
EXT_PARQUET = {".parquet", ".pq"}


def _crs_de_capa(path: Path, layer: str | None):
    """CRS de la capa sin cargar las geometrias (para acotar el bbox)."""
    if path.suffix.lower() in EXT_PARQUET:
        import json

        import pyarrow.parquet as pq

        geo = (pq.read_schema(path).metadata or {}).get(b"geo")
        if not geo:
            return None
        meta = json.loads(geo)
        crs = meta.get("columns", {}).get(meta.get("primary_column"), {}).get("crs")
        return gpd.GeoSeries([], crs=crs).crs if crs else None
    try:
        from pyogrio import read_info

        info = read_info(path, layer=layer) if layer else read_info(path)
        return gpd.GeoSeries([], crs=info["crs"]).crs if info.get("crs") else None
    except Exception:  # pragma: no cover - fallback si no hay pyogrio
        return gpd.read_file(path, layer=layer, rows=1).crs


def _leer_vector(path: Path, layer: str | None, bbox) -> gpd.GeoDataFrame:
    """Lee la capa acotada a ``bbox``, sea un formato OGR o un geoparquet."""
    if path.suffix.lower() in EXT_PARQUET:
        return gpd.read_parquet(path, bbox=bbox)
    return gpd.read_file(path, layer=layer, bbox=bbox)


def _descartar_no_finitas(gdf: gpd.GeoDataFrame, clave: str) -> gpd.GeoDataFrame:
    """Quita geometrias vacias o con coordenadas no finitas.

    Algunas capas traen registros con coordenadas centinela (p.ej. -1.8e308) que
    revientan el rasterizado y la transformada de distancia sin decir por que.
    """
    vacias = gdf.geometry.isna() | gdf.geometry.is_empty
    b = gdf.loc[~vacias].geometry.bounds
    malas = b.index[~np.isfinite(b.to_numpy()).all(axis=1)]
    if not len(malas) and not vacias.any():
        return gdf
    log.warning("Capa '%s': se descartan %d geometrias vacias y %d con coordenadas "
                "no finitas.", clave, int(vacias.sum()), len(malas))
    return gdf.drop(index=malas).loc[~vacias.reindex(gdf.index, fill_value=False)]


def cargar_capa(
    seccion: dict[str, Any],
    extent: Extent,
    margen_m: float,
    clave: str = "capa",
) -> gpd.GeoDataFrame:
    """Lee solo las geometrias que pueden influir en el extent (extent + margen).

    Sirve para lineas o poligonos; recorta al bbox del extent ensanchado, reproyecta
    al CRS de la grilla y aplica el filtro categorico opcional del settings.
    """
    shp = ruta_proyecto(seccion["path"])
    if not shp.exists():
        raise FileNotFoundError(
            f"No se encontro la capa en: {shp}\n"
            f"Ajusta '{clave}.path' en {DEFAULT_SETTINGS}."
        )
    layer = seccion.get("layer")

    # Una geometria hasta 'margen_m' por fuera del extent todavia pinta pixeles adentro.
    consulta = extent.expandido(margen_m)
    crs_capa = _crs_de_capa(shp, layer)
    crs_extent = gpd.GeoSeries([], crs=extent.crs).crs
    if crs_capa is not None and not crs_capa.equals(crs_extent):
        from pyproj import Transformer

        tr = Transformer.from_crs(extent.crs, crs_capa, always_xy=True)
        consulta = tr.transform_bounds(*consulta)
        log.info("Bbox de consulta reproyectado de %s a %s", extent.crs, crs_capa)

    gdf = _leer_vector(shp, layer, consulta)
    log.info("Geometrias en el extent + %.0f m: %d (%s)", margen_m, len(gdf), shp.name)
    if gdf.empty:
        raise ValueError(
            f"Ninguna geometria de {shp.name} cae dentro del extent + {margen_m:.0f} m. "
            f"Revisa que '{clave}.path' y 'area.path' se solapen."
        )

    if gdf.crs is None:
        raise ValueError(f"La capa {shp.name} no declara CRS.")
    gdf = _descartar_no_finitas(gdf, clave).to_crs(extent.crs)
    if gdf.empty:
        raise ValueError(f"Ninguna geometria de {shp.name} quedo utilizable tras la limpieza.")

    return _aplicar_filtro(gdf, seccion, clave)


def _aplicar_filtro(
    gdf: gpd.GeoDataFrame, seccion: dict[str, Any], clave: str
) -> gpd.GeoDataFrame:
    """Filtra por ``filtro_campo`` / ``filtro_valores`` si el settings los define."""
    campo = seccion.get("filtro_campo")
    valores = seccion.get("filtro_valores")
    if not campo:
        return gdf

    if campo not in gdf.columns:
        log.warning(
            "'%s.filtro_campo' = '%s' pero la capa no tiene esa columna. Columnas: %s",
            clave, campo, list(gdf.columns),
        )
        return gdf

    log.info("Valores de '%s': %s", campo, gdf[campo].value_counts().head(10).to_dict())
    if not valores:
        return gdf

    antes = len(gdf)
    gdf = gdf[gdf[campo].isin(valores)]
    log.info("Filtro %s in %s: %d -> %d geometrias", campo, valores, antes, len(gdf))
    if gdf.empty:
        raise ValueError(f"El filtro {campo} in {valores} no dejo ninguna geometria.")
    return gdf


# ---------------------------------------------------------------------------
# Buffer + rasterizado
# ---------------------------------------------------------------------------
def rasterizar_buffer(
    gdf: gpd.GeoDataFrame,
    extent: Extent,
    buffer_m: float,
    all_touched: bool = False,
) -> np.ndarray:
    """Bufferiza las geometrias y las quema como 1 sobre la grilla maestra.

    No hace falta disolver los buffers: ``rasterize`` quema 1 por cada poligono y
    los solapes reescriben 1 sobre 1, asi que el resultado es identico al de
    unirlos primero, sin pagar la union topologica.
    """
    log.info("Bufferizando %d geometrias a %.0f m...", len(gdf), buffer_m)
    buffers = gdf.geometry.buffer(buffer_m)
    buffers = buffers[~buffers.is_empty & buffers.notna()]

    log.info("Rasterizando sobre %d x %d px...", extent.width, extent.height)
    arr = rasterize(
        ((geom, 1) for geom in buffers),
        out_shape=(extent.height, extent.width),
        transform=extent.transform,
        fill=0,
        default_value=1,
        all_touched=all_touched,
        dtype="uint8",
    )

    dentro = int(np.count_nonzero(arr))
    log.info(
        "Dentro del buffer: %s px (%.1f ha, %.2f%% del recuadro)",
        f"{dentro:,}",
        dentro * (extent.res ** 2) / 10_000,
        100 * dentro / arr.size if arr.size else 0.0,
    )
    return arr


def rasterizar_distancia(
    gdf: gpd.GeoDataFrame,
    extent: Extent,
    margen_m: float,
) -> np.ndarray:
    """Distancia euclidiana (m) de cada pixel al elemento mas cercano.

    Rasteriza las geometrias (no bufferizadas) como presencia y aplica una
    transformada de distancia. Para que los pixeles cercanos al borde midan bien
    contra elementos justo por fuera del recuadro, se calcula sobre una grilla
    expandida ``margen_m`` y luego se recorta al extent.
    """
    off = math.ceil(margen_m / extent.res)          # celdas de margen por lado
    m = off * extent.res
    exp_h, exp_w = extent.height + 2 * off, extent.width + 2 * off
    from rasterio.transform import from_origin

    exp_transform = from_origin(extent.left - m, extent.top + m, extent.res, extent.res)

    log.info("Rasterizando presencia sobre %d x %d px (grilla + %.0f m de margen)...",
             exp_w, exp_h, m)
    presencia = rasterize(
        ((geom, 1) for geom in gdf.geometry),
        out_shape=(exp_h, exp_w),
        transform=exp_transform,
        fill=0,
        default_value=1,
        all_touched=True,
        dtype="uint8",
    )
    if not presencia.any():
        raise ValueError("Ninguna geometria quedo dentro de la grilla; no se puede medir distancia.")

    log.info("Transformada de distancia (%d x %d)...", exp_w, exp_h)
    dist = distance_transform_edt(presencia == 0, sampling=extent.res)
    arr = dist[off:off + extent.height, off:off + extent.width].astype("float32")

    log.info(
        "Distancia (m) -> min %.0f | media %.0f | max %.0f",
        float(arr.min()), float(arr.mean()), float(arr.max()),
    )
    return arr


# ---------------------------------------------------------------------------
# Pipeline completo
# ---------------------------------------------------------------------------
def pipeline_buffer(
    cfg: dict[str, Any],
    clave: str,
    buffer_m: float | None = None,
    dry_run: bool = False,
    prefiltro: Callable[[gpd.GeoDataFrame], gpd.GeoDataFrame] | None = None,
) -> Path | None:
    """Ejecuta el pipeline de proximidad para la seccion ``clave`` del settings.

    Segun ``tipo_salida`` de la seccion produce un raster binario (buffer) o
    continuo (distancia). ``prefiltro`` es un gancho opcional (gdf -> gdf) que se
    aplica tras cargar y antes de rasterizar (p.ej. quedarse solo con las celdas
    de coca con presencia en un periodo).
    """
    seccion = cfg[clave]
    tipo = seccion.get("tipo_salida", "binario")
    buffer_m = float(buffer_m if buffer_m is not None else seccion.get("buffer_m", 0))

    if tipo == "distancia":
        margen = float(seccion.get("margen_distancia_m", 10000))
        log.info("Modo distancia | margen de busqueda %.0f m", margen)
    else:
        margen = buffer_m
        log.info("Modo binario | buffer %.0f m (%.1f km)", buffer_m, buffer_m / 1000)

    extent = construir_extent(cfg)
    gdf = cargar_capa(seccion, extent, margen, clave)

    if prefiltro is not None:
        antes = len(gdf)
        gdf = prefiltro(gdf)
        log.info("Prefiltro: %d -> %d geometrias", antes, len(gdf))
        if gdf.empty:
            raise ValueError("El prefiltro no dejo ninguna geometria.")

    if dry_run:
        log.info("--dry-run: no se rasteriza ni se escribe nada.")
        return None

    if tipo == "distancia":
        arr = rasterizar_distancia(gdf, extent, margen)
        banda = f"distancia_{clave}"
        descripcion = f"Distancia (m) al elemento de {clave} mas cercano"
        tags_extra = {"margen_distancia_m": margen}
    else:
        arr = rasterizar_buffer(gdf, extent, buffer_m, seccion.get("all_touched", False))
        banda = f"buffer_{clave}"
        descripcion = f"Buffer de {buffer_m:.0f} m (1=dentro, 0=fuera)"
        tags_extra = {"buffer_m": buffer_m}

    salida = ruta_salida(cfg, seccion, buffer_km=f"{buffer_m / 1000:g}")
    return escribir_raster(
        arr,
        extent,
        salida,
        cfg,
        descripcion_banda=banda,
        tags={
            "descripcion": descripcion,
            "tipo_salida": tipo,
            "fuente": seccion["path"],
            "geometrias_usadas": len(gdf),
            "filtro_campo": seccion.get("filtro_campo") or "ninguno",
            "filtro_valores": seccion.get("filtro_valores") or "ninguno",
            "area_estudio": cfg["area"]["path"],
            **tags_extra,
        },
    )
