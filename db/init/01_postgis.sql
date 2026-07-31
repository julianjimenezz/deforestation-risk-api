-- Runs once, the first time the database volume is initialised.
-- load_to_postgis.py also calls CREATE EXTENSION defensively, so a database
-- created outside Docker (Neon, RDS) ends up in the same state.

CREATE EXTENSION IF NOT EXISTS postgis;
