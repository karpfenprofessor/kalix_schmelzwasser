"""Parse SMHI Open Data CSV downloads (metobs and hydroobs daily series).

Format: semicolon-separated, UTF-8 with BOM. A preamble of small tables
(station, parameter, station positions) separated by blank lines precedes the
observation header. Footnotes appear in columns right of the quality column,
also on rows whose data columns are otherwise empty.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from datetime import datetime, timedelta

import pandas as pd

from kalix.core.models import Station, StationPeriod
from kalix.providers.base import ProviderError

DAILY_LABEL = "Representativt dygn"
QUALITY = "Kvalitet"
UTC_FROM = "Från Datum Tid (UTC)"
UTC_TO = "Till Datum Tid (UTC)"
_EPOCH = datetime(1970, 1, 1)


class SmhiFormatError(ProviderError):
    """The payload does not have the expected SMHI CSV structure."""


@dataclass
class SmhiCsv:
    preamble: list[dict[str, str]]  # one dict per preamble table row
    observations: pd.DataFrame  # label_date, value, quality_raw, period_start_utc, period_end_utc
    notes: list[str]

    def table(self, key: str) -> list[dict[str, str]]:
        """Preamble rows whose table contains column ``key``."""
        return [row for row in self.preamble if key in row]


def _blank(row: list[str]) -> bool:
    return not any(field.strip() for field in row)


def _float(text: str | None) -> float | None:
    try:
        return float(text) if text not in (None, "") else None
    except ValueError:
        return None


def _timestamp(text: str | None):
    if not text:
        return None
    try:
        return pd.Timestamp(text).to_pydatetime()
    except ValueError:
        return None


def _parse_preamble(rows: list[list[str]]) -> list[dict[str, str]]:
    tables, current = [], []
    for row in [*rows, []]:
        if _blank(row):
            if current:
                tables.append(current)
            current = []
        else:
            current.append([field.strip() for field in row])
    records = []
    for header, *values in tables:
        for value_row in values:
            records.append(
                {key: value for key, value in zip(header, value_row, strict=False) if key}
            )
    return records


def _find_header(rows: list[list[str]]) -> int:
    """Index of the observation header row (metobs: daily label; hydroobs: 'Datum (...)')."""
    for index, row in enumerate(rows):
        fields = [field.strip() for field in row]
        if QUALITY in fields and (
            DAILY_LABEL in fields or (fields and fields[0].startswith("Datum ("))
        ):
            return index
    raise SmhiFormatError("No daily observation header found in SMHI payload.")


def parse_smhi_csv(content: bytes, source_column: str) -> SmhiCsv:
    """Parse one SMHI CSV payload strictly; ``source_column`` is the expected measurement."""
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise SmhiFormatError("SMHI payload is not UTF-8 text.") from error
    rows = list(csv.reader(io.StringIO(text), delimiter=";"))

    header_index = _find_header(rows)
    header = [field.strip() for field in rows[header_index]]
    if source_column not in header:
        raise SmhiFormatError(
            f"Expected measurement column {source_column!r}, "
            f"found {header[: header.index(QUALITY)]}."
        )

    date_index = header.index(DAILY_LABEL) if DAILY_LABEL in header else 0
    value_index = header.index(source_column)
    quality_index = header.index(QUALITY)
    utc_indices = (
        (header.index(UTC_FROM), header.index(UTC_TO))
        if UTC_FROM in header and UTC_TO in header
        else None
    )
    data_width = quality_index + 1

    records, notes = [], []
    for line_number, row in enumerate(rows[header_index + 1 :], start=header_index + 2):
        notes.extend(field.strip() for field in row[data_width:] if field.strip())
        data = [field.strip() for field in row[:data_width]]
        if _blank(data):
            continue
        if len(data) < data_width:
            raise SmhiFormatError(f"Incomplete observation row at line {line_number}.")
        if not data[date_index]:
            raise SmhiFormatError(f"Observation without date at line {line_number}.")
        records.append(
            {
                "label_date": data[date_index],
                "value": data[value_index],
                "quality_raw": data[quality_index] or None,
                "period_start_utc": data[utc_indices[0]] if utc_indices else None,
                "period_end_utc": data[utc_indices[1]] if utc_indices else None,
                "line": line_number,
            }
        )

    frame = pd.DataFrame(
        records,
        columns=[
            "label_date",
            "value",
            "quality_raw",
            "period_start_utc",
            "period_end_utc",
            "line",
        ],
    )
    try:
        frame["label_date"] = pd.to_datetime(frame["label_date"], format="%Y-%m-%d")
    except ValueError as error:
        raise SmhiFormatError(f"Invalid observation date: {error}") from error
    raw_values = frame["value"].astype(object)
    values = pd.to_numeric(raw_values.where(raw_values.ne(""), None), errors="coerce")
    invalid = values.isna() & raw_values.ne("")
    if invalid.any():
        first = frame.loc[invalid].iloc[0]
        raise SmhiFormatError(f"Invalid number {first['value']!r} at line {first['line']}.")
    frame["value"] = values.astype("float64")
    for column in ("period_start_utc", "period_end_utc"):
        raw = frame[column].astype(object)
        raw = raw.where(raw.notna() & raw.ne(""), None)
        try:
            frame[column] = pd.to_datetime(raw, format="%Y-%m-%d %H:%M:%S")
        except ValueError as error:
            raise SmhiFormatError(f"Invalid UTC timestamp: {error}") from error
    duplicated = frame["label_date"].duplicated()
    if duplicated.any():
        first = frame.loc[duplicated].iloc[0]
        raise SmhiFormatError(
            f"Duplicate date {first['label_date'].date()} at line {first['line']}."
        )
    return SmhiCsv(
        preamble=_parse_preamble(rows[:header_index]),
        observations=frame.drop(columns="line"),
        notes=notes,
    )


def station_from_preamble(parsed: SmhiCsv, provider: str) -> Station | None:
    """Build station metadata from the CSV preamble (name, id, positions)."""
    station_rows = parsed.table("Stationsnamn")
    if not station_rows:
        return None
    row = station_rows[0]
    station_id = row.get("Stationsnummer") or row.get("StationsId") or ""
    periods = tuple(
        StationPeriod(
            valid_from=_timestamp(period.get("Tidsperiod (fr.o.m)")),
            valid_to=_timestamp(period.get("Tidsperiod (t.o.m)")),
            elevation_m=_float(period.get("Höjd (meter över havet)")),
            latitude=_float(period.get("Latitud (decimalgrader)")),
            longitude=_float(period.get("Longitud (decimalgrader)")),
        )
        for period in parsed.table("Tidsperiod (fr.o.m)")
    )
    latest = periods[-1] if periods else None
    return Station(
        provider=provider,
        station_id=station_id,
        name=row.get("Stationsnamn", station_id),
        latitude=latest.latitude if latest else _float(row.get("Stationens latitud")),
        longitude=latest.longitude if latest else _float(row.get("Stationens longitud")),
        elevation_m=latest.elevation_m if latest else None,
        measuring_height_m=_float(row.get("Mäthöjd (meter över marken)")),
        periods=periods,
        raw={"preamble": parsed.preamble},
    )


def _epoch_ms(value) -> datetime | None:
    """SMHI station JSON times are epoch milliseconds (UTC); returned naive."""
    if value is None:
        return None
    try:
        # Plain arithmetic: datetime.fromtimestamp fails on negative values on Windows.
        return _EPOCH + timedelta(milliseconds=float(value))
    except (TypeError, ValueError, OverflowError):
        return None


def station_details_from_api(payload: dict, provider: str, api: str) -> Station:
    """Map SMHI's station description JSON to a Station with detail fields only.

    ``name`` and position are left to the data-file parser; this result is meant
    for ``TimeSeriesStore.update_station_details``. Hydro-only catchment fields are
    None for metobs stations.
    """
    if not isinstance(payload, dict) or not payload.get("key"):
        raise ProviderError("Unexpected SMHI station description format.")
    station_id = str(payload["key"])
    catchment = payload if api == "hydroobs" else {}
    return Station(
        provider=provider,
        station_id=station_id,
        name="",
        owner=payload.get("owner"),
        network=payload.get("measuringStations"),
        active=payload.get("active"),
        first_observation=_epoch_ms(payload.get("from")),
        last_observation=_epoch_ms(payload.get("to")),
        catchment_name=catchment.get("catchmentName"),
        catchment_number=catchment.get("catchmentNumber"),
        catchment_area_km2=catchment.get("catchmentSize"),
        region=catchment.get("region"),
    )
