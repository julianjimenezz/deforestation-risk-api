# rasterio and geopandas ship manylinux wheels with GDAL/GEOS/PROJ bundled, so
# the full GDAL stack is not needed here. The bundled GDAL still links against
# libexpat, which slim does not carry -- without it `import rasterio` fails at
# runtime with "libexpat.so.1: cannot open shared object file".
FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libexpat1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first: this layer is cached and only rebuilds when
# requirements.txt changes, not on every code edit.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api.py load_to_postgis.py ./

# The classified rasters ride inside the image (505 KB). Locally compose mounts
# data/gold over this path, so the mount wins and the container reads live
# files; deployed, there is no host to mount from and these are what /runs and
# /risk serve. The continuous products stay out -- the API never opens them.
COPY data/gold/clases_riesgo_*_bosque_*.tif ./data/gold/

# Non-root user: a container that does not need root should not run as root.
RUN useradd --create-home --uid 1000 app && chown -R app:app /app
USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
