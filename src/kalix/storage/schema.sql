-- Schema version 1. Applied by kalix.storage.store.TimeSeriesStore.

CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL);

CREATE TABLE IF NOT EXISTS stations (
    provider VARCHAR NOT NULL,
    station_id VARCHAR NOT NULL,
    name VARCHAR NOT NULL,
    latitude DOUBLE,
    longitude DOUBLE,
    elevation_m DOUBLE,
    raw_metadata JSON,
    updated_at TIMESTAMP NOT NULL,
    PRIMARY KEY (provider, station_id)
);

CREATE TABLE IF NOT EXISTS station_periods (
    provider VARCHAR NOT NULL,
    station_id VARCHAR NOT NULL,
    valid_from TIMESTAMP,
    valid_to TIMESTAMP,
    elevation_m DOUBLE,
    latitude DOUBLE,
    longitude DOUBLE
);

CREATE TABLE IF NOT EXISTS series (
    series_id VARCHAR PRIMARY KEY,
    provider VARCHAR NOT NULL,
    station_id VARCHAR NOT NULL,
    parameter VARCHAR NOT NULL,
    alias VARCHAR NOT NULL,
    label VARCHAR NOT NULL,
    unit VARCHAR NOT NULL,
    resolution VARCHAR NOT NULL,
    time_convention VARCHAR NOT NULL,
    source_parameter VARCHAR NOT NULL
);

CREATE SEQUENCE IF NOT EXISTS ingest_seq START 1;

CREATE TABLE IF NOT EXISTS ingests (
    ingest_id BIGINT PRIMARY KEY,
    series_id VARCHAR NOT NULL,
    provider VARCHAR NOT NULL,
    url VARCHAR NOT NULL,
    period VARCHAR NOT NULL,
    priority INTEGER NOT NULL,
    fetched_at TIMESTAMP NOT NULL,
    sha256 VARCHAR NOT NULL,
    raw_path VARCHAR,
    status VARCHAR NOT NULL,          -- ok | failed
    inserted INTEGER NOT NULL DEFAULT 0,
    updated INTEGER NOT NULL DEFAULT 0,
    unchanged INTEGER NOT NULL DEFAULT 0,
    error VARCHAR
);

CREATE TABLE IF NOT EXISTS observations (
    series_id VARCHAR NOT NULL,
    label_date DATE NOT NULL,
    value DOUBLE,                     -- NULL: source row without measurement
    quality_raw VARCHAR,              -- provider's original code
    quality_class VARCHAR NOT NULL,
    period_start_utc TIMESTAMP,
    period_end_utc TIMESTAMP,
    priority INTEGER NOT NULL,
    ingest_id BIGINT NOT NULL,
    PRIMARY KEY (series_id, label_date)
);

CREATE TABLE IF NOT EXISTS observation_revisions (
    series_id VARCHAR NOT NULL,
    label_date DATE NOT NULL,
    value DOUBLE,
    quality_raw VARCHAR,
    quality_class VARCHAR NOT NULL,
    period_start_utc TIMESTAMP,
    period_end_utc TIMESTAMP,
    priority INTEGER NOT NULL,
    ingest_id BIGINT NOT NULL,        -- ingest that delivered the superseded row
    replaced_by_ingest_id BIGINT NOT NULL,
    replaced_at TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS sync_state (
    series_id VARCHAR PRIMARY KEY,
    watermark DATE,                   -- latest date with a measurement
    last_full_sync TIMESTAMP,
    last_checked TIMESTAMP,
    last_error VARCHAR
);
