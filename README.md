# MODELO_LOGISTICO

Modelo de regresión logística para **predecir deforestación** (sí / no) a partir
de covariables geográficas, en una grilla de 30 × 30 m sobre EPSG:9377.

Toda la configuración vive en [`config/settings.yaml`](config/settings.yaml).
Cada paso es un script que se corre por separado; **editar el settings no ejecuta
nada por sí solo** — hay que lanzar los scripts en orden (ver más abajo).

---

## 1. Idea general

El proyecto sigue una arquitectura **medallion** (bronze → silver → gold):

| Capa | Qué contiene | Se genera con |
|------|--------------|---------------|
| **bronze** | Insumos crudos tal como llegan (zips, shp, geojson, tif) | — (se copian a mano) |
| **silver** | Un raster por variable, ya alineado a la grilla 30×30 en 9377 | los pipelines de `pipeline/` |
| **gold** | Productos del modelo: tabla de entrenamiento, mapa de probabilidad | los scripts de `model/` |
| **models** | El modelo entrenado + su metadata | `train.py` |

La **variable respuesta** (`y`) es la deforestación acumulada del periodo.
Los **predictores** (`X`) son 5 rasters continuos:

| Feature | Qué mide | Insumo bronze |
|---------|----------|---------------|
| `rios` | distancia (m) al río más cercano | `rios/rios.shp` |
| `vias` | distancia (m) a la vía más cercana | `vias/vias.shp` |
| `coca` | distancia (m) a cultivo de coca (con presencia en el periodo) | `cultivo_coca/coca.geojson` |
| `centros_poblados` | distancia (m) al sitio habitado más cercano | `centros_poblados/*.parquet` |
| `pendiente` | pendiente en grados | `pendiente/slope_*.tif` |

`mineria` (distancia a minería ilegal) tiene pipeline y capa silver, pero **no
está en el modelo**: ver §8.

Hay **dos modelos** sobre exactamente las mismas features y el mismo holdout:
la regresión logística (`train.py`, por defecto) y un Random Forest opcional
(`train_rf.py`, con `--modelo rf`). Ver §9.

Todas las capas silver comparten **exactamente** la misma grilla (mismo CRS,
origen, tamaño y resolución), así que se apilan celda a celda sin remuestreo.

---

## 2. La grilla maestra (clave para entender todo)

La grilla NO sale de un raster; se **calcula** a partir del polígono del área de
estudio en [`utils/grid.py`](utils/grid.py) → `construir_extent()`:

```
polígono (area.path)  →  reproyecta a 9377  →  bounding box  →  + buffer_m  →  snap a la resolución
```

Todos los pipelines llaman a esa misma función, por eso todos producen la misma
grilla. Si cambias el área o la resolución en el settings, **todas** las capas se
mueven juntas — pero solo cuando las vuelves a correr (ver §5).

---

## 3. Estructura del repositorio

```
MODELO_LOGISTICO/
├── config/
│   └── settings.yaml         ← TODA la configuración (rutas, buffers, periodo, modelo…)
├── utils/                    ← herramientas compartidas por todos los pipelines
│   ├── grid.py               settings + Extent + construir_extent (grilla maestra)
│   ├── raster.py             escritura silver + reproyectar_a_grilla
│   └── vector.py             buffers / distancias sobre capas vectoriales
├── src/geo_project/
│   ├── pipeline/             bronze → silver (una variable por script)
│   │   ├── historic_def.py   deforestación acumulada  (el TARGET, y)
│   │   ├── rivers.py         distancia a ríos
│   │   ├── roads.py          distancia a vías
│   │   ├── coca.py           distancia a coca
│   │   ├── mining.py         distancia a minería
│   │   ├── towns.py          distancia a centros poblados
│   │   └── slope.py          pendiente
│   └── model/                silver → gold → models
│       ├── features.py       definición única de cada feature (train lee / predict reconstruye)
│       ├── build_dataset.py  muestrea píxeles → tabla de entrenamiento
│       ├── train.py          ajusta la regresión logística + calibra a prevalencia real
│       ├── train_rf.py       modelo alternativo Random Forest (opcional, no toca el anterior)
│       ├── predict.py        genera el mapa de probabilidad y el de riesgo relativo
│       └── clasificar_riesgo.py  corta el riesgo en clases y lo cruza con bosque
└── data/
    ├── bronze/               insumos crudos
    ├── silver/               un raster por variable (deforestacion, rios, vias, coca, mineria, pendiente)
    ├── gold/                 tabla_entrenamiento.parquet, probabilidad_deforestacion.tif, reporte_metricas.json
    └── (models/ en la raíz)  modelo_logistico.joblib, metadata.json
```

---

## 4. Entorno

Se corre con el env de conda **`geo_env`** (Python 3.13, rasterio/geopandas/
scikit-learn ya instalados).

```powershell
conda activate geo_env
cd C:\Users\julia\Documents\LATIN_CHECKOUT\MODELO_LOGISTICO
```

> Si al abrir PowerShell no aparece `conda`, primero:
> `& "C:\Users\julia\anaconda3\shell\condabin\conda-hook.ps1"`

Dependencias principales: `rasterio`, `geopandas`, `pyproj`, `scipy`,
`scikit-learn`, `pandas`, `pyarrow`, `pyyaml`, `joblib`.

---

## 5. Cómo se corre TODO (importante)

> **No hay un único botón.** Cada script es independiente y se corre en orden.
> Editar `settings.yaml` NO ejecuta nada; solo cambia la configuración que los
> scripts leerán la próxima vez que los lances.

### Cadena de entrenamiento (depende del área)

```powershell
# 1) TARGET: deforestación acumulada del periodo
python src/geo_project/pipeline/historic_def.py

# 2) FEATURES: las covariables (independientes entre sí, cualquier orden)
python src/geo_project/pipeline/rivers.py
python src/geo_project/pipeline/roads.py
python src/geo_project/pipeline/coca.py
python src/geo_project/pipeline/towns.py
python src/geo_project/pipeline/slope.py
python src/geo_project/pipeline/mining.py   # opcional: no está en modelo.features

# 3) DATASET: muestrea píxeles dentro del polígono → tabla (X, y)
python src/geo_project/model/build_dataset.py

# 4) ENTRENAR: ajusta el modelo → models/
python src/geo_project/model/train.py
```

Dependencias: los pasos 1–2 generan silver a partir del área; el 3 lee silver;
el 4 lee la tabla del 3. Si saltas un paso, el siguiente usa lo que haya (o
falla con un mensaje si la grilla no coincide).

### Inferencia (independiente del entrenamiento)

```powershell
# usa inferencia.area_path, reconstruye sus features y aplica el modelo guardado
python src/geo_project/model/predict.py

# variante: sin la correccion de prevalencia (riesgo relativo, linea base 0.5)
python src/geo_project/model/predict.py --sin-calibrar
```

> ⚠️ Si el `.tif` de salida está cargado en QGIS, la escritura falla con
> `Permission denied`. Quita la capa del proyecto antes de correr `predict.py`.

`predict.py` escribe dos rásteres con la misma información:
`probabilidad_deforestacion.tif` (probabilidad absoluta) y `riesgo_relativo.tif`
(la anterior dividida por la prevalencia real: **1 = riesgo promedio del
territorio**, 3 = el triple). El segundo solo sale si el modelo trae calibración.

### Clases de riesgo sobre bosque

```powershell
# corta el riesgo en 6 clases y se queda solo con lo que era bosque en 2023
python src/geo_project/model/clasificar_riesgo.py --anio 2023

# contando tambien la regeneracion (codigo 4) como bosque
python src/geo_project/model/clasificar_riesgo.py --anio 2023 --valores-bosque 1 4
```

Sale `gold/clases_riesgo_{nombre}_bosque_{anio}.tif`, un `uint8` con `nodata = 0`:

| valor | clase | riesgo relativo |
|-------|-------|-----------------|
| 0 | sin categoría (no bosque o fuera del polígono) | — |
| 1 | muy bajo | < 0.5× |
| 2 | bajo | 0.5 – 1× |
| 3 | moderado | 1 – 2× |
| 4 | alto | 2 – 3× |
| 5 | muy alto | 3 – 5× |
| 6 | crítico | > 5× |

Los cortes, los nombres y qué códigos cuentan como bosque se ajustan en
`clases_riesgo` del settings. La grilla la manda `riesgo_relativo.tif`, no el
settings: el cruce siempre queda alineado con el mapa que realmente tienes.

`predict.py` **no** necesita re-entrenar ni regenerar silver: construye las
features del área de inferencia en memoria y aplica `models/modelo_logistico.joblib`.

### Antes de correr el pesado: `--dry-run`

Casi todos los pipelines aceptan `--dry-run`, que muestra la grilla y los insumos
detectados **sin escribir nada**. Útil para ver el tamaño del raster antes de
comprometer tiempo:

```powershell
python src/geo_project/pipeline/rivers.py --dry-run
```

---

## 6. Cambiar de área

### Para ENTRENAR en otra zona

Hay que tocar **DOS** claves en el settings (deben apuntar al mismo polígono):

```yaml
area:
  path: '...\nueva_area.shp'              # define la GRILLA de las features
modelo:
  area_entrenamiento_path: '...\nueva_area.shp'   # polígono donde se MUESTREA
```

> ⚠️ Si cambias solo una, la grilla y el polígono de muestreo no coinciden y la
> tabla sale vacía. **Cambia las dos.**

Luego re-corre **toda** la cadena de entrenamiento (§5, pasos 1–4), porque los
rasters silver quedaron atados al área anterior.

### Para INFERIR en otra zona

Solo se corre `predict.py`, y se tocan dos claves:

```yaml
inferencia:
  area_path: '...\zona_a_predecir.shp'
  nombre: "zona_x"        # etiqueta con la que se nombran las salidas gold
```

```powershell
python src/geo_project/model/predict.py
python src/geo_project/model/predict.py --nombre zona_x   # sin editar el settings
```

`nombre` reemplaza `{nombre}` en `gold.probabilidad`, `gold.riesgo_relativo` y
`clases_riesgo.salida`, así que **dos áreas distintas conviven en gold sin
pisarse**. Si lo dejas en `null` se usa el nombre del archivo de `area_path`.
`clasificar_riesgo.py` resuelve el mismo nombre para encontrar su insumo; si no
existe, te lista las corridas que sí están.

La resolución, el CRS, los buffers y umbrales **se heredan** de la config de
entrenamiento (no se repiten aquí) para que las features se calculen igual que
en el modelo. Cambiar de área de inferencia es seguro; cambiar esos parámetros
NO (invalidaría el modelo — `predict.py` avisa si detecta el cambio).

---

## 7. Parámetros que puedes ajustar (settings.yaml)

| Sección | Clave | Qué controla |
|---------|-------|--------------|
| `proyecto` | `crs` | CRS de todas las salidas (EPSG:9377) |
| `area` | `path`, `buffer_m`, `resolucion_m` | polígono, colchón y tamaño de píxel de la grilla |
| `periodo` | `inicio`, `fin` | años de deforestación a acumular (target) |
| `rios/vias/coca/mineria` | `tipo_salida` | `distancia` (continuo) o `binario` (buffer 0/1) |
| `rios/vias/coca/mineria` | `buffer_m`, `margen_distancia_m` | distancia del buffer / margen de búsqueda |
| `coca` | `periodo`, `umbral_ha` | qué celdas cuentan como "con coca" |
| `pendiente` | `tipo_salida`, `umbral_grados` | `continuo` (grados) o `binario` (> umbral) |
| `modelo` | `features` | lista y ORDEN de los predictores |
| `modelo.muestreo` | `n_deforestado`, `neg_por_pos` | tamaño y balance de la muestra |
| `modelo.validacion` | `bloque_km`, `test_fraccion` | holdout por bloques espaciales |
| `inferencia` | `area_path`, `nombre` | polígono sobre el que predecir y etiqueta de sus salidas |
| `inferencia` | `overrides` | excepciones por área (p. ej. ampliar `margen_distancia_m`) |
| `clases_riesgo` | `cortes`, `nombres`, `anio_bosque`, `valores_bosque` | clases de riesgo y qué cuenta como bosque |
| `clases_riesgo` | `reporte` | Excel de hectáreas por clase (`null` lo desactiva) |
| `modelo_rf` | `hiperparametros` | Random Forest alternativo (`--modelo rf`) |

---

## 8. Notas y advertencias

- **La probabilidad sale calibrada.** El modelo se entrena con una muestra
  balanceada 50/50, así que su línea base cruda sería ~0.5 y no la prevalencia
  real. `train.py` mide la prevalencia real dentro del polígono de entrenamiento
  (1.47% en VAPUES) y guarda el offset de King-Zeng en `metadata.calibracion`;
  `predict.py` se lo suma al logit, de modo que el mapa se lee como probabilidad
  absoluta. Los coeficientes no cambian, así que **el ordenamiento del riesgo es
  el mismo** (ROC-AUC ≈ 0.84). Con `predict.py --sin-calibrar` obtienes el
  riesgo relativo crudo de línea base 0.5.

- **`mineria` está fuera del modelo a propósito.** En VAPUES la regresión le
  aprendió un coeficiente *positivo* (más deforestación al ALEJARSE de las
  minas): una correlación espuria del área de entrenamiento, no una relación
  causal. Al inferir en zonas sin minas cerca, `margen_distancia_m` no encuentra
  geometrías y la feature se rellena con `valor_si_sin_geometrias` (1.000.000 m),
  5.7× el máximo visto en entrenamiento; eso aporta +9 al logit y **satura el
  mapa entero en 1.0**. Para volver a incluirla hay que subir
  `mineria.margen_distancia_m` por encima de la distancia real a la mina más
  cercana y verificar que el área de inferencia caiga dentro del rango de
  entrenamiento.

- **Guardián de extrapolación.** `predict.py` compara la media de cada feature
  contra el scaler del modelo y avisa (WARNING) si está a más de 5 desviaciones,
  que es la firma de este tipo de fallo silencioso.

- **Validación = holdout espacial**, no k-fold. Se aparta el 30% de los bloques de
  10 km (no píxeles al azar) para no inflar la métrica por autocorrelación espacial.

- **Espacio en disco.** Las features continuas pesan ~500–800 MB cada una
  (~3.3 GB en silver). El stack multibanda opcional (`build_dataset.py --con-stack`)
  ronda los **10 GB** — por eso está desactivado por defecto.

- Los pipelines leen los rasters de cambio de superficie **sin descomprimir** los
  zip (vía `/vsizip/`), y reproyectan con `nearest` (categóricos) o `bilinear`
  (continuos) según corresponda.

---

## 9. Workflow completo, de principio a fin

Ejemplo real: entrenar en **VAPUES** y predecir en **AZIRPA**, con los dos modelos.

```powershell
conda activate geo_env
cd C:\Users\julia\Documents\LATIN_CHECKOUT\MODELO_LOGISTICO
```

### Paso 1 — Entrenar (solo cuando cambia el área de entrenamiento o las features)

Settings:

```yaml
area:
  path: 'C:\...\CDA_ref\area_referencia_VAPUES.shp'      # define la GRILLA
modelo:
  area_entrenamiento_path: 'C:\...\CDA_ref\area_referencia_VAPUES.shp'   # dónde se MUESTREA
  features: ["rios", "vias", "coca", "centros_poblados", "pendiente"]
```

```powershell
# 1.1  TARGET + FEATURES -> silver  (lo más lento: ~1-2 min por capa)
python src/geo_project/pipeline/historic_def.py
python src/geo_project/pipeline/rivers.py
python src/geo_project/pipeline/roads.py
python src/geo_project/pipeline/coca.py
python src/geo_project/pipeline/towns.py
python src/geo_project/pipeline/slope.py

# 1.2  TABLA (X, y)  -> gold/tabla_entrenamiento.parquet
python src/geo_project/model/build_dataset.py

# 1.3  MODELO -> models/
python src/geo_project/model/train.py                    # logístico  (por defecto)
python src/geo_project/model/train_rf.py                 # random forest (opcional)
```

> Si solo cambiaste `modelo.features` y las capas silver ya existen, **sáltate
> 1.1** y arranca en `build_dataset.py`.

`train_rf.py` imprime al final la comparación de los dos modelos sobre el mismo
holdout espacial, así sabes cuál usar.

### Paso 2 — Inferir en el área que te interesa

Settings:

```yaml
inferencia:
  area_path: 'C:\...\PROYECTO_AZIRPA\POLIGONO_PROYECTO\ozirpa_final.shp'
  nombre: "azirpa"          # ← ESTA etiqueta nombra TODAS las salidas
  overrides:
    azirpa:                 # excepciones solo de esta área
      vias:
        margen_distancia_m: 120000
```

```powershell
python src/geo_project/model/predict.py                  # logístico
python src/geo_project/model/predict.py --modelo rf      # random forest
```

Cada corrida escribe dos rásteres, y la del RF lleva sufijo `_rf` para no pisar
los del logístico:

```
gold/probabilidad_deforestacion_azirpa.tif      probabilidad absoluta [0,1]
gold/riesgo_relativo_azirpa.tif                 1 = riesgo promedio del territorio

gold/probabilidad_deforestacion_azirpa_rf.tif   ← con --modelo rf
gold/riesgo_relativo_azirpa_rf.tif
```

### Paso 3 — Clases de riesgo sobre el bosque de un año

```powershell
python src/geo_project/model/clasificar_riesgo.py --anio 2023
python src/geo_project/model/clasificar_riesgo.py --anio 2023 --modelo rf
```

Cada corrida deja **dos** archivos: el ráster de clases y un Excel con las
hectáreas de cada clase.

```
gold/clases_riesgo_azirpa_rf_bosque_2023.tif      uint8, nodata 0
gold/reporte_clases_azirpa_rf_bosque_2023.xlsx    hectáreas por clase
```

El Excel trae dos hojas:

**`clases`** — una fila por clase, más tres de control que cierran el balance
de área (bosque clasificado + no bosque = polígono):

| clase | nombre | riesgo_min_x | riesgo_max_x | rango | pixeles | hectareas | pct_del_bosque |
|-------|--------|--------------|--------------|-------|---------|-----------|----------------|
| 1 | muy bajo | 0 | 0.5 | < 0.5x | 3 524 762 | 317 228.58 | 94.360 |
| … | | | | | | | |
| 6 | critico | 5 | *(sin tope)* | > 5x | 2 371 | 213.39 | 0.063 |
| | TOTAL bosque clasificado | | | | 3 735 424 | 336 188.16 | 100.000 |
| 0 | sin categoria (no bosque) | | | | 90 105 | 8 109.45 | |
| | TOTAL poligono | | | | 3 825 529 | 344 297.61 | |

**`procedencia`** — de dónde salió el dato: corrida, algoritmo, área de
inferencia, features, overrides, ráster de riesgo origen, año y fuente del
bosque, códigos que contaron como bosque, cortes, resolución y ha por píxel.

Se desactiva poniendo `clases_riesgo.reporte` en `null`.

---

### Cómo se arma el nombre de cada salida

Esta es la parte que más confunde. **`{nombre}` no es un solo argumento**: es la
etiqueta del área **más** el sufijo del modelo.

```
clases_riesgo_azirpa_rf_bosque_2023.tif
              └──┬──┘└┬┘       └─┬─┘
                 │    │           │
    --nombre azirpa   │      --anio 2023
                      │
                 --modelo rf   (añade "_rf")
```

### Si NO pasas `--nombre`, ¿cuál toma?

La etiqueta del área se resuelve con esta cadena de respaldo, en orden:

| prioridad | fuente | cuándo se usa |
|-----------|--------|---------------|
| 1º | `--nombre` en el comando | si lo pasas |
| 2º | `inferencia.nombre` del settings | si no pasaste `--nombre` |
| 3º | nombre del archivo de `inferencia.area_path` | solo si `nombre: null` |

Es decir: **sin `--nombre`, manda el settings.** Con `inferencia.nombre: "makaro"`:

```powershell
python src/geo_project/model/clasificar_riesgo.py --anio 2023
# lee     riesgo_relativo_makaro.tif
# escribe clases_riesgo_makaro_bosque_2023.tif
```

> ⚠️ **La cadena nunca queda vacía, así que nunca falla por falta de nombre — y
> por eso mismo nunca te avisa de que estás en el área equivocada.** Si el
> settings dice `makaro` y tú estabas pensando en AZIRPA, te clasifica Makaro sin
> un solo error. La única defensa es la primera línea del log:
>
> ```
> Grilla del cruce (la manda riesgo_relativo_makaro.tif): 3700 x 2211 px @ 30 m
> ```
>
> Si ahí no ves el nombre que esperabas, cancela antes de que escriba.

Lo mismo aplica a `predict.py`: sin `--nombre` usa `inferencia.nombre` para
bautizar sus salidas.

Tabla completa, con `inferencia.nombre: "makaro"` en el settings:

| comando | lee | escribe (`.tif` + `.xlsx`) |
|---------|-----|---------|
| `clasificar_riesgo.py --anio 2023` | `riesgo_relativo_makaro.tif` | `..._makaro_bosque_2023` |
| `... --modelo rf` | `riesgo_relativo_makaro_rf.tif` | `..._makaro_rf_bosque_2023` |
| `... --nombre azirpa` | `riesgo_relativo_azirpa.tif` | `..._azirpa_bosque_2023` |
| `... --nombre azirpa --modelo rf` | `riesgo_relativo_azirpa_rf.tif` | `..._azirpa_rf_bosque_2023` |

`--nombre` sobrescribe el settings **solo para esa corrida**; no modifica el archivo.

### Cambiar solo de área de inferencia

No hay que reentrenar nada. Editas `inferencia.area_path` y `inferencia.nombre`,
y repites los pasos 2 y 3. O sin tocar el settings:

```powershell
python src/geo_project/model/predict.py --nombre otra_zona
python src/geo_project/model/clasificar_riesgo.py --anio 2023 --nombre otra_zona
```

### Verificar qué usó cada archivo

Todo producto guarda su procedencia en los tags del GeoTIFF:

```powershell
gdalinfo data\gold\clases_riesgo_azirpa_rf_bosque_2023.tif
```

- en las **clases**: `riesgo_origen`, `anio_bosque`, `fuente_bosque`, `cortes_riesgo_relativo`
- en el **riesgo**: `area_inferencia`, `nombre_corrida`, `algoritmo`, `features`, `overrides`

Y `clasificar_riesgo.py` imprime en su primera línea qué ráster va a usar, **antes**
de escribir nada:

```
Grilla del cruce (la manda riesgo_relativo_azirpa_rf.tif): 5095 x 2379 px @ 30 m
```

> ⚠️ `clasificar_riesgo.py` toma la grilla del ráster de riesgo, no del settings.
> Si cambias `inferencia.area_path` y **no** vuelves a correr `predict.py`,
> cruzará el mapa del área anterior sin quejarse. El tag `area_inferencia` es la
> forma de confirmarlo.

### Errores frecuentes

| síntoma | causa | solución |
|---------|-------|----------|
| `No se puede sobrescribir: <archivo>` | la capa está cargada en QGIS | quítala del proyecto y repite |
| `Permission denied` al escribir un `.tif` | ídem, en `predict.py` (aún no valida antes) | quítala del proyecto y repite |
| `Ninguna geometria de X cae dentro del extent + N m` | la capa está más lejos que el margen | sube `margen_distancia_m` en `inferencia.overrides` |
| `Falta el mapa de riesgo de la corrida 'X'` | el nombre no coincide con ninguna corrida | el mensaje te lista las disponibles; usa `--nombre` |
| falla al leer las features de la tabla | cambiaste `modelo.features` y no rehiciste la tabla | vuelve a correr `build_dataset.py` |
| el mapa sale saturado en 1.0 | una feature está extrapolando | mira el WARNING de extrapolación de `predict.py` |

---

## 10. Qué es el "riesgo relativo"

El modelo devuelve una probabilidad: *este píxel de 30 × 30 m tiene 0.0294 de
probabilidad de ser deforestado en un periodo de ~11 años* (el del target,
2012–2022). Es honesto pero ilegible: ¿0.0294 es mucho o poco?

La referencia es la **prevalencia real medida en el área de entrenamiento**: en
VAPUES se deforestó el **1.47 %** del territorio en ese periodo (1 207 882 de
82 194 546 px). Ese es el riesgo promedio.

```
riesgo relativo  =  probabilidad ÷ 0.0147
```

Ese 0.0294 se convierte en **2×**: el doble del riesgo promedio.

| valor | significado |
|-------|-------------|
| 1 | riesgo igual al promedio del territorio |
| 0.5 | la mitad |
| 2 | el doble |
| 10 | diez veces — zona crítica |

**Es el mismo mapa.** Dividir por una constante no reordena nada: `probabilidad_*`
y `riesgo_relativo_*` tienen idéntico ranking, solo cambia la escala. Por eso
`predict.py` los escribe juntos.

### El "1" es el promedio de VAPUES, no el de tu área

Es la clave para interpretar los resultados. Cuando AZIRPA da mediana 0.056×, no
significa "bajo respecto a AZIRPA": significa que su píxel típico tiene **18 veces
menos** riesgo que el píxel típico del territorio de referencia.

Y es justo lo que permite comparar proyectos con la misma vara:

| área | bosque 2023 | ≥ 1× | % |
|------|-------------|------|---|
| Makaro | 188 401 ha | 25 390 ha | **13.48 %** |
| Pitu | 336 188 ha | 7 422 ha | **2.21 %** |
| AZIRPA | 246 283 ha | 572 ha | **0.23 %** |

Con cortes por percentil interno cada área tendría su propio "10 % alto" y esta
tabla no diría nada.

### Dos límites

- **Horizonte ~11 años.** Es la ventana del target (2012–2022), no riesgo anual
  ni riesgo "ahora".
- **La línea base es prestada.** El 1.47 % se midió en VAPUES; aplicarla a otra
  zona asume que se comporta parecido. El *ordenamiento* dentro del área lo pone
  el modelo y es sólido; el *nivel absoluto* arrastra ese supuesto.

La línea base queda registrada en el tag `linea_base` del ráster y en la hoja
`procedencia` de cada reporte, para saber después contra qué se comparó.
```
