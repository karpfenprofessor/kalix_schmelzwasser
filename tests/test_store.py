from datetime import UTC, datetime

import pandas as pd
import pytest

from kalix.core.models import SeriesMeta, SeriesSpec, Station
from kalix.storage import IngestInfo, TimeSeriesStore

SPEC = SeriesSpec("test", "1", "air_temperature_daily_mean", "temp_c", "Temp")
OTHER = SeriesSpec("test", "2", "precipitation_daily_sum", "precip_mm", "Precip")
META = SeriesMeta(unit="°C", time_convention="test", source_parameter="t/1")


def observations(start: str, values, quality="G", quality_class="verified") -> pd.DataFrame:
    dates = pd.date_range(start, periods=len(values), freq="D")
    return pd.DataFrame(
        {
            "label_date": dates,
            "value": values,
            "quality_raw": quality,
            "quality_class": quality_class,
            "period_start_utc": dates + pd.Timedelta(seconds=1),
            "period_end_utc": dates + pd.Timedelta(days=1),
        }
    )


def info(priority: int = 10, sha: str = "abc", url: str = "u") -> IngestInfo:
    return IngestInfo("test", url, "p", priority, datetime(2026, 1, 1, tzinfo=UTC), sha, None)


@pytest.fixture
def store(tmp_path):
    store = TimeSeriesStore(tmp_path / "db.duckdb")
    store.register_series(SPEC, META)
    store.register_series(OTHER, META)
    yield store
    store.close()


def test_insert_and_read_wide_frame_on_complete_calendar(store):
    result = store.apply_batch(SPEC.series_id, info(), observations("2020-01-01", [1.0, None, 3.0]))
    assert (result.inserted, result.updated, result.unchanged) == (3, 0, 0)
    store.apply_batch(OTHER.series_id, info(), observations("2020-01-05", [0.0]))
    frame = store.read_frame([SPEC, OTHER])
    assert list(frame.index) == list(pd.date_range("2020-01-01", "2020-01-05"))
    assert frame["temp_c"].isna().tolist() == [False, True, False, True, True]
    assert frame["temp_c_missing"].tolist() == [False, True, False, True, True]
    assert frame["temp_c_quality"].iloc[0] == "G"
    assert frame["precip_mm"].iloc[-1] == 0.0  # genuine zero stays zero
    assert store.sync_state(SPEC.series_id)["watermark"].isoformat()[:10] == "2020-01-03"


def test_reapplying_identical_data_changes_nothing(store):
    batch = observations("2020-01-01", [1.0, 2.0])
    store.apply_batch(SPEC.series_id, info(), batch)
    again = store.apply_batch(SPEC.series_id, info(), batch)
    assert (again.inserted, again.updated, again.unchanged) == (0, 0, 2)
    assert store.revisions(SPEC.series_id).empty


def test_changed_value_creates_revision(store):
    store.apply_batch(
        SPEC.series_id, info(), observations("2020-01-01", [1.0, 2.0], "Y", "suspect")
    )
    result = store.apply_batch(SPEC.series_id, info(), observations("2020-01-02", [2.5, 4.0]))
    assert (result.inserted, result.updated, result.unchanged) == (1, 1, 0)
    revisions = store.revisions(SPEC.series_id)
    assert len(revisions) == 1
    assert revisions.iloc[0]["value"] == 2.0 and revisions.iloc[0]["quality_raw"] == "Y"
    stored = store.read_long([SPEC.series_id]).set_index("label_date")
    assert stored.loc["2020-01-02", "value"] == 2.5


def test_lower_priority_never_overrides_higher(store):
    store.apply_batch(SPEC.series_id, info(priority=20), observations("2020-01-01", [1.0]))
    result = store.apply_batch(SPEC.series_id, info(priority=10), observations("2020-01-01", [9.0]))
    assert result.updated == 0
    assert store.read_long([SPEC.series_id])["value"].tolist() == [1.0]


def test_higher_priority_confirmation_raises_rank_without_revision(store):
    store.apply_batch(SPEC.series_id, info(priority=10), observations("2020-01-01", [1.0]))
    store.apply_batch(SPEC.series_id, info(priority=20), observations("2020-01-01", [1.0]))
    assert store.read_long([SPEC.series_id])["priority"].tolist() == [20]
    assert store.revisions(SPEC.series_id).empty
    later = store.apply_batch(SPEC.series_id, info(priority=10), observations("2020-01-01", [5.0]))
    assert later.updated == 0


def test_failure_inside_transaction_rolls_back(store, monkeypatch):
    store.apply_batch(SPEC.series_id, info(), observations("2020-01-01", [1.0]))

    def broken(self, station):
        raise RuntimeError("disk full")

    monkeypatch.setattr(TimeSeriesStore, "_upsert_station", broken)
    with pytest.raises(RuntimeError):
        store.apply_batch(
            SPEC.series_id,
            info(sha="new"),
            observations("2020-01-01", [5.0, 6.0]),
            station=Station("test", "1", "X"),
        )
    assert store.read_long([SPEC.series_id])["value"].tolist() == [1.0]
    assert store.last_ok_sha(SPEC.series_id, "u") == "abc"
    assert len(store.ingest_history()) == 1


def test_unregistered_series_and_invalid_rows_are_rejected(store):
    with pytest.raises(ValueError, match="not registered"):
        store.apply_batch("x:y:z", info(), observations("2020-01-01", [1.0]))
    with pytest.raises(ValueError, match="quality_class"):
        store.apply_batch(SPEC.series_id, info(), observations("2020-01-01", [1.0], "G", "bogus"))


def test_failures_are_logged_without_touching_data(store):
    store.record_failure(SPEC.series_id, info(sha="bad"), "parse error")
    history = store.ingest_history()
    assert history.iloc[0]["status"] == "failed"
    assert store.sync_state(SPEC.series_id)["last_error"] == "parse error"
    assert store.last_ok_sha(SPEC.series_id, "u") is None


def test_station_metadata_and_persistence(tmp_path):
    path = tmp_path / "db.duckdb"
    with TimeSeriesStore(path) as store:
        store.register_series(SPEC, META)
        store.apply_batch(
            SPEC.series_id, info(), observations("2020-01-01", [1.0]), Station("test", "1", "Alpha")
        )
    with TimeSeriesStore(path) as store:
        table = store.series_table()
        assert table.iloc[0]["station_name"] == "Alpha"
        assert int(table.iloc[0]["values"]) == 1


def test_read_frame_with_explicit_bounds_and_no_data(store):
    frame = store.read_frame([SPEC], "2021-01-01", "2021-01-03")
    assert len(frame) == 3 and frame["temp_c_missing"].all()
    assert store.read_frame([SPEC]).empty
