-- Runs once, the first time the database volume is initialised.
-- load_to_postgis.py also calls CREATE EXTENSION defensively, so a database
-- created outside Docker (Neon, RDS) ends up in the same state.

CREATE EXTENSION IF NOT EXISTS postgis;

-- EPSG:9377 (MAGNA-SIRGAS 2018 / Origen-Nacional) is the grid's CRS, but it is
-- newer than the spatial_ref_sys table shipped with PostGIS 3.4, so it is not
-- there. Inserting rows is enough for storage -- the SRID constraint reads
-- geometry_columns -- but ST_Transform needs the PROJ definition, so the bbox
-- endpoint fails with "Cannot find SRID (9377)" without this.
INSERT INTO spatial_ref_sys (srid, auth_name, auth_srid, proj4text, srtext)
SELECT
    9377,
    'EPSG',
    9377,
    '+proj=tmerc +lat_0=4 +lon_0=-73 +k=0.9992 +x_0=5000000 +y_0=2000000 +ellps=GRS80 +units=m +no_defs',
    'PROJCS["MAGNA-SIRGAS 2018 / Origen-Nacional",GEOGCS["MAGNA-SIRGAS 2018",DATUM["Marco_Geocentrico_Nacional_de_Referencia_2018",SPHEROID["GRS 1980",6378137,298.257222101,AUTHORITY["EPSG","7019"]],AUTHORITY["EPSG","1329"]],PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","20046"]],PROJECTION["Transverse_Mercator"],PARAMETER["latitude_of_origin",4],PARAMETER["central_meridian",-73],PARAMETER["scale_factor",0.9992],PARAMETER["false_easting",5000000],PARAMETER["false_northing",2000000],UNIT["metre",1,AUTHORITY["EPSG","9001"]],AUTHORITY["EPSG","9377"]]'
WHERE NOT EXISTS (SELECT 1 FROM spatial_ref_sys WHERE srid = 9377);
