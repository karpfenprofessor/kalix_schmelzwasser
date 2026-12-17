import json
from datetime import UTC, datetime

import pandas as pd
import pytest
from conftest import fixture_bytes, hydro_csv, metobs_csv

from kalix.core.models import SeriesSpec, validate_observations
from kalix.providers import ProviderError, RawPayload
from kalix.providers.smhi import SmhiProvider
from kalix.providers.smhi.parser import (
    SmhiFormatError,
    parse_smhi_csv,
    station_details_from_api,
    station_from_preamble,
)

TARFALA = SeriesSpec("smhi", "178970", "air_temperature_daily_mean", "tarfala_temperature_c")
NIKKA_T = SeriesSpec("smhi", "179960", "air_temperature_daily_mean", "nikka_t")
NIKKA_P = SeriesSpec("smhi", "179960", "precipitation_daily_sum", "nikka_p")
KAALAS = SeriesSpec("smhi", "1456", "discharge_daily_mean", "q")


def parse(spec: SeriesSpec, content: bytes):
    payload = RawPayload("u", content, "text/csv", "p", 0, datetime.now(UTC))
    batch = SmhiProvider().parse(payload, spec)
    return batch, validate_observations(batch.observations)


def test_metobs_archive_keeps_values_quality_windows_and_station_metadata():
    batch, obs = parse(TARFALA, fixture_bytes("metobs_tarfala_temperature_archive.csv"))
    assert len(obs) == 13
    first = obs.iloc[0]
    assert first["label_date"] == pd.Timestamp("1995-11-22")
    assert first["value"] == -3.6
    assert first["quality_raw"] == "Y" and first["quality_class"] == "suspect"
    assert first["period_start_utc"] == pd.Timestamp("1995-11-22 00:00:01")
    assert first["period_end_utc"] == pd.Timestamp("1995-11-23 00:00:00")
    assert batch.station.name == "Tarfala A"
    assert batch.station.elevation_m == pytest.approx(1143.653)
    assert any("Kvalitetskontrollerade" in note for note in batch.notes)


def test_station_position_history_is_preserved():
    batch, obs = parse(NIKKA_T, fixture_bytes("metobs_nikkaluokta_temperature_latest_months.csv"))
    assert [p.elevation_m for p in batch.station.periods] == [470.0, 466.765]
    assert batch.station.elevation_m == 466.765
    assert obs["label_date"].is_monotonic_increasing


def test_precipitation_window_ends_06_utc_and_zero_is_kept():
    _, obs = parse(NIKKA_P, fixture_bytes("metobs_nikkaluokta_precipitation_latest_months.csv"))
    assert (obs["period_end_utc"].dt.hour == 6).all()
    assert (obs["value"] == 0.0).any()
    assert set(obs["quality_class"]) == {"verified"}


def test_footnote_only_rows_are_skipped():
    _, obs = parse(TARFALA, fixture_bytes("metobs_tarfala_temperature_latest_day.csv"))
    assert len(obs) == 1


def test_hydro_has_no_utc_window_and_maps_uncontrolled_codes():
    batch, obs = parse(KAALAS, fixture_bytes("hydroobs_kaalasjarvi_discharge_archive.csv"))
    assert obs["period_start_utc"].isna().all()
    assert obs.iloc[0]["label_date"] == pd.Timestamp("1946-11-03")
    assert obs.iloc[-1]["quality_raw"] == "O"
    assert obs.iloc[-1]["quality_class"] == "unverified"
    assert batch.station.station_id == "1456"
    assert batch.station.latitude == pytest.approx(67.7445)


def test_empty_measurement_becomes_missing_not_zero():
    content = metobs_csv(
        "178970",
        "Tarfala A",
        "Lufttemperatur",
        [("2020-01-01", "", "Y"), ("2020-01-02", "1.5", "")],
    )
    _, obs = parse(TARFALA, content)
    assert pd.isna(obs.iloc[0]["value"])
    assert obs.iloc[1]["quality_raw"] is None
    assert obs.iloc[1]["quality_class"] == "unknown"


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([("2020-01-01", "1", "G"), ("2020-01-01", "2", "G")], "Duplicate date"),
        ([("2020-01-01", "abc", "G")], "Invalid number"),
        ([("2020-13-01", "1", "G")], "Invalid observation date"),
    ],
)
def test_invalid_rows_are_rejected(rows, message):
    with pytest.raises(SmhiFormatError, match=message):
        parse_smhi_csv(hydro_csv("1456", rows), "Vattenföring (Dygn)")


def test_unexpected_parameter_or_missing_header_is_rejected():
    content = fixture_bytes("hydroobs_kaalasjarvi_discharge_archive.csv")
    with pytest.raises(SmhiFormatError, match="Expected measurement column"):
        parse_smhi_csv(content, "Lufttemperatur")
    with pytest.raises(SmhiFormatError, match="No daily observation header"):
        parse_smhi_csv(b"<html>not csv</html>", "Lufttemperatur")


def test_payload_for_other_station_is_rejected():
    other = SeriesSpec("smhi", "999", "air_temperature_daily_mean", "x")
    with pytest.raises(ProviderError, match="expected 999"):
        parse(other, fixture_bytes("metobs_tarfala_temperature_archive.csv"))


def test_station_description_maps_metobs_and_hydro_json():
    tarfala = station_details_from_api(
        json.loads(fixture_bytes("station_metobs_tarfala_temperature.json")),
        "smhi",
        "metobs",
    )
    assert (tarfala.station_id, tarfala.owner, tarfala.network, tarfala.active) == (
        "178970",
        "SMHI",
        "CORE",
        True,
    )
    assert tarfala.first_observation == datetime(1995, 11, 1)
    assert tarfala.catchment_name is None and tarfala.region is None

    kaalas = station_details_from_api(
        json.loads(fixture_bytes("station_hydroobs_kaalasjarvi.json")),
        "smhi",
        "hydroobs",
    )
    assert kaalas.catchment_name == "KALIXÄLVEN"
    assert kaalas.catchment_number == 4000
    assert kaalas.catchment_area_km2 == pytest.approx(1472.5)
    assert kaalas.region == 4
    assert kaalas.first_observation < datetime(1950, 1, 1)


def test_station_description_rejects_unexpected_payload():
    with pytest.raises(ProviderError, match="Unexpected SMHI station description"):
        station_details_from_api({"error": "nope"}, "smhi", "metobs")


def test_preamble_yields_measuring_height():
    parsed = parse_smhi_csv(
        metobs_csv("178970", "Tarfala A", "Lufttemperatur", [("2026-01-01", "1.0", "G")]),
        "Lufttemperatur",
    )
    station = station_from_preamble(parsed, "smhi")
    assert station.measuring_height_m == pytest.approx(2.0)
    assert station.owner is None  # owner comes from the description endpoint only
