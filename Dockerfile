# rasterio and geopandas ship manylinux wheels with GDAL/GEOS/PROJ bundled,
# so the slim image is enough -- no apt-get install of the GDAL stack.
FROM python:3.12-slim

WORKDIR /app

# Dependencies first: this layer is cached and only rebuilds when
# requirements.txt changes, not on every code edit.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api.py load_to_postgis.py ./

# Non-root user: a container that does not need root should not run as root.
RUN useradd --create-home --uid 1000 app && chown -R app:app /app
USER app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
