"""Gap preparation: donor height-offset model, interpolation, holdout, config."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kalix.analysis.preparation import (
    INTERPOLATED,
    MISSING,
    OBSERVED,
    REGRESSION,
    PreparationSettings,
    fit_offset_model,
    gap_outcomes,
    holdout,
    offset_curve,
    prepare_temperature,
)
from kalix.core.config import parse_catalog

SETTINGS = PreparationSettings()
DAYS = np.arange(1, 366)


def donor_and_target(
    years: int = 4,
    noise: float = 0.3,
    seed: int = 0,
    offset=lambda doy: -2.0 + 0 * doy,
    gamma: float = 0.0,
):
    """Seasonal donor; target = donor + offset(day of year) + gamma * donor + noise."""
    days = pd.date_range("2000-01-01", periods=366 + 365 * (years - 1), freq="D", name="date")
    rng = np.random.default_rng(seed)
    donor = 10 - 15 * np.cos(2 * np.pi * (days.day_of_year - 15) / 365.25)
    donor = pd.Series(donor + rng.normal(0, 0.5, len(days)), index=days)
    shift = offset(days.day_of_year.to_numpy(dtype="float64")) + gamma * donor
    target = pd.Series(donor + shift + rng.normal(0, noise, len(days)), index=days)
    return target, donor


def pairs_of(target: pd.Series, donor: pd.Series) -> pd.DataFrame:
    return pd.concat([target.rename("target"), donor.rename("donor")], axis=1).dropna()


def test_constant_offset_is_recovered():
    target, donor = donor_and_target(noise=0.05)
    fit = fit_offset_model(pairs_of(target, donor), SETTINGS)
    assert fit.fitted and fit.r2 > 0.99
    assert offset_curve(fit, DAYS) == pytest.approx(-2.0, abs=0.1)
    assert abs(fit.coefficients[-1]) < 0.02  # gamma


def test_seasonal_offset_is_recovered():
    def seasonal(doy):
        return -1.0 + 1.5 * np.sin(2 * np.pi * doy / 365.25)

    target, donor = donor_and_target(noise=0.05, offset=seasonal)
    fit = fit_offset_model(pairs_of(target, donor), SETTINGS)
    expected = seasonal(DAYS.astype("float64"))
    assert np.abs(offset_curve(fit, DAYS) - expected).max() < 0.15


def test_dependence_on_donor_temperature_is_recovered():
    target, donor = donor_and_target(noise=0.05, gamma=-0.1)  # target = 0.9 * donor - 2
    fit = fit_offset_model(pairs_of(target, donor), SETTINGS)
    assert fit.coefficients[-1] == pytest.approx(-0.1, abs=0.02)


def test_fit_needs_enough_common_days():
    target, donor = donor_and_target(years=1)
    fit = fit_offset_model(pairs_of(target, donor).iloc[:30], SETTINGS)
    assert not fit.fitted
    assert "mindestens 60" in fit.reason
    assert fit.as_dict()["intercept"] is None and fit.as_dict()["fitted"] is False


def test_short_gap_without_donor_is_interpolated_and_long_gap_stays_missing():
    target, _ = donor_and_target(years=1)
    target = target.copy()
    target.iloc[100:102] = np.nan
    target.iloc[200:205] = np.nan
    donor = pd.Series(dtype="float64", index=pd.DatetimeIndex([], name="date"))
    frame = prepare_temperature(target, donor, SETTINGS).frame

    before, after = target.iloc[99], target.iloc[102]
    short = frame.iloc[100:102]
    assert set(short["source"]) == {INTERPOLATED}
    assert short["value"].tolist() == pytest.approx(
        [before + (after - before) / 3, before + 2 * (after - before) / 3]
    )
    long = frame.iloc[200:205]
    assert set(long["source"]) == {MISSING}
    assert long["value"].isna().all()


def test_donor_fills_a_long_gap_of_any_length_and_records_uncertainty():
    target, donor = donor_and_target(years=4, noise=0.1)
    original = target.copy()
    target.iloc[500:560] = np.nan  # two months, well beyond max_interp_days
    frame = prepare_temperature(target, donor, SETTINGS).frame

    filled = frame.iloc[500:560]
    assert set(filled["source"]) == {REGRESSION}
    assert (filled["value"] - original.iloc[500:560]).abs().max() < 1.0
    assert filled["uncertainty"].notna().all() and (filled["uncertainty"] > 0).all()


def test_days_before_and_after_the_target_span_are_filled_from_the_donor():
    target, donor = donor_and_target(years=4, noise=0.1)
    original = target.copy()
    target = target.iloc[100:-50]
    frame = prepare_temperature(target, donor, SETTINGS).frame

    assert frame.index[0] == donor.index[0] and frame.index[-1] == donor.index[-1]
    assert set(frame["source"].iloc[:100]) == {REGRESSION}
    assert set(frame["source"].iloc[-50:]) == {REGRESSION}
    assert (frame["value"] - original).abs().max() < 1.0


def test_donor_model_reads_observed_values_only_and_bridges_the_rest_by_interpolation():
    target, donor = donor_and_target(years=4, noise=0.1)
    target = target.copy()
    donor = donor.copy()
    target.iloc[500:512] = np.nan
    donor.iloc[505:507] = np.nan  # both stations miss days 505 and 506
    frame = prepare_temperature(target, donor, SETTINGS).frame

    assert set(frame["source"].iloc[500:505]) == {REGRESSION}
    assert set(frame["source"].iloc[505:507]) == {INTERPOLATED}  # not modelled from a filled day
    assert set(frame["source"].iloc[507:512]) == {REGRESSION}
    before, after = frame["value"].iloc[504], frame["value"].iloc[507]  # donor-filled anchors
    assert frame["value"].iloc[505:507].tolist() == pytest.approx(
        [before + (after - before) / 3, before + 2 * (after - before) / 3]
    )
    assert frame["uncertainty"].iloc[505:507].isna().all()


def test_runs_where_both_stations_are_missing_beyond_the_limit_stay_missing():
    target, donor = donor_and_target(years=4)
    target = target.copy()
    donor = donor.copy()
    target.iloc[500:510] = np.nan
    donor.iloc[500:510] = np.nan
    frame = prepare_temperature(target, donor, SETTINGS).frame

    assert set(frame["source"].iloc[500:510]) == {MISSING}
    assert frame["value"].iloc[500:510].isna().all()
    longer = PreparationSettings(max_interp_days=10)
    assert set(prepare_temperature(target, donor, longer).frame["source"].iloc[500:510]) == {
        INTERPOLATED
    }


def test_without_a_fitted_model_the_donor_is_not_used():
    target, donor = donor_and_target(years=4)
    target = target.iloc[:40].copy()  # fewer than min_overlap_days common days
    target.iloc[10:20] = np.nan
    result = prepare_temperature(target, donor, SETTINGS)

    assert not result.fit.fitted
    assert REGRESSION not in set(result.frame["source"])
    assert set(result.frame["source"].iloc[10:20]) == {MISSING}


def test_observed_values_are_kept():
    target, donor = donor_and_target(years=4)
    target = target.iloc[30:].copy()
    target.iloc[100:103] = np.nan
    frame = prepare_temperature(target, donor, SETTINGS).frame

    observed = frame.loc[frame["source"] == OBSERVED, "value"]
    assert (observed == target.reindex(observed.index)).all()
    assert frame["uncertainty"].notna().sum() == (frame["source"] == REGRESSION).sum()


def test_gap_outcomes_describe_how_each_gap_was_filled():
    # Gaps (non-observed runs): days 2–3 filled, 5–6 open, 8 filled, 10–12 partly filled.
    source = pd.Series(
        [
            OBSERVED,
            OBSERVED,
            REGRESSION,
            INTERPOLATED,
            OBSERVED,
            MISSING,
            MISSING,
            OBSERVED,
            REGRESSION,
            OBSERVED,
            MISSING,
            REGRESSION,
            MISSING,
            OBSERVED,
        ],
        index=pd.date_range("2024-01-01", periods=14, name="date"),
    )
    outcomes = gap_outcomes(source)
    assert outcomes["outcome"].tolist() == [
        "vollständig gefüllt",
        "offen",
        "vollständig gefüllt",
        "teilweise gefüllt",
    ]
    assert outcomes["days"].tolist() == [2, 2, 1, 3]


def test_holdout_error_reflects_fit_quality():
    target, donor = donor_and_target(years=4, noise=0.3)
    result = holdout(pairs_of(target, donor), SETTINGS)
    assert result.pairs > 0
    assert abs(result.bias) < 0.2
    assert 0.15 < result.rmse < 0.5


def test_holdout_is_empty_without_enough_data():
    target, donor = donor_and_target(years=1)
    assert holdout(pairs_of(target, donor).iloc[:30], SETTINGS).rmse is None


def test_settings_are_validated():
    with pytest.raises(ValueError, match="max_interp_days"):
        PreparationSettings(max_interp_days=-1)
    with pytest.raises(ValueError, match="min_overlap_days"):
        PreparationSettings(min_overlap_days=2)


CATALOG = """
[[series]]
provider = "smhi"
station = "1"
parameter = "air_temperature_daily_mean"
alias = "a_temperature_c"

[[series]]
provider = "smhi"
station = "2"
parameter = "air_temperature_daily_mean"
alias = "b_temperature_c"

[preparation]
max_interp_days = 2

[preparation.donors]
a_temperature_c = "b_temperature_c"
"""


def test_catalog_parses_preparation_with_defaults():
    preparation = parse_catalog(CATALOG).preparation
    assert preparation.donor_for("a_temperature_c") == "b_temperature_c"
    assert preparation.donor_for("b_temperature_c") is None
    assert preparation.max_interp_days == 2
    assert preparation.min_overlap_days == 60


def test_catalog_rejects_unknown_or_self_donors():
    with pytest.raises(ValueError, match="unknown series"):
        parse_catalog(CATALOG.replace('a_temperature_c = "b', 'a_temperature_c = "z'))
    with pytest.raises(ValueError, match="own donor"):
        parse_catalog(CATALOG.replace('a_temperature_c = "b', 'a_temperature_c = "a'))
