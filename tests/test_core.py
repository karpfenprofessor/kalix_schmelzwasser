from pathlib import Path

import pytest

from kalix.core.config import find_root, load_config, parse_catalog
from kalix.core.models import QualityClass, SeriesSpec, validate_observations

CATALOG = """
[settings]
archive_refresh_days = 7

[[series]]
provider = "smhi"
station = "1"
parameter = "air_temperature_daily_mean"
alias = "a_temp"

[[series]]
provider = "smhi"
station = "1"
parameter = "precipitation_daily_sum"
alias = "a_precip"
label = "A precip"

[snow]
precipitation = "a_precip"
[[snow.zones]]
name = "a"
temperature = "a_temp"
weight = 1.0
"""


def test_series_spec_identity_and_validation():
    spec = SeriesSpec("smhi", "178970", "air_temperature_daily_mean", "tarfala_temperature_c")
    assert spec.series_id == "smhi:178970:air_temperature_daily_mean"
    assert spec.info.unit == "°C"
    with pytest.raises(ValueError, match="Unknown parameter"):
        SeriesSpec("smhi", "1", "snow_depth", "x")
    with pytest.raises(ValueError, match="identifier"):
        SeriesSpec("smhi", "1", "air_temperature_daily_mean", "not valid")


def test_catalog_parsing_and_selection():
    catalog = parse_catalog(CATALOG)
    assert catalog.archive_refresh_days == 7
    assert [spec.alias for spec in catalog.select(None)] == ["a_temp", "a_precip"]
    assert catalog.select(["a_precip"])[0].label == "A precip"
    assert catalog.select(["smhi:1:air_temperature_daily_mean"])[0].alias == "a_temp"
    assert catalog.snow.zones[0].weight == 1.0
    with pytest.raises(ValueError, match="Unknown series"):
        catalog.select(["nope"])


def test_catalog_rejects_duplicates_and_unknown_snow_series():
    duplicate = CATALOG.replace('alias = "a_precip"', 'alias = "a_temp"')
    with pytest.raises(ValueError, match="alias used twice"):
        parse_catalog(duplicate)
    with pytest.raises(ValueError, match="unknown series"):
        parse_catalog(CATALOG.replace('precipitation = "a_precip"', 'precipitation = "b"'))


def test_project_catalog_is_valid():
    config = load_config(Path(__file__).resolve().parents[1])
    assert len(config.catalog.series) == 4
    assert config.catalog.snow is not None


def test_root_discovery(project, monkeypatch, tmp_path):
    nested = project / "a" / "b"
    nested.mkdir(parents=True)
    assert find_root(nested) == project
    monkeypatch.setenv("KALIX_ROOT", str(project))
    assert find_root() == project
    monkeypatch.setenv("KALIX_ROOT", str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError):
        find_root()


def test_validate_observations_rejects_bad_rows():
    import pandas as pd

    base = {
        "label_date": pd.to_datetime(["2020-01-01", "2020-01-02"]),
        "value": [1.0, None],
        "quality_raw": ["G", None],
        "quality_class": [QualityClass.VERIFIED.value, QualityClass.UNKNOWN.value],
        "period_start_utc": [None, None],
        "period_end_utc": [None, None],
    }
    frame = validate_observations(pd.DataFrame(base))
    assert frame["value"].isna().tolist() == [False, True]
    with pytest.raises(ValueError, match="Duplicate"):
        validate_observations(
            pd.DataFrame({**base, "label_date": pd.to_datetime(["2020-01-01"] * 2)})
        )
    with pytest.raises(ValueError, match="non-finite"):
        validate_observations(pd.DataFrame({**base, "value": [float("inf"), 1.0]}))
    with pytest.raises(ValueError, match="quality_class"):
        validate_observations(pd.DataFrame({**base, "quality_class": ["great", "unknown"]}))
