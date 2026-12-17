"""Gap preparation: monthly donor regression, short interpolation, holdout, config."""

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
    fit_months,
    gap_outcomes,
    holdout,
    prepare_temperature,
)
from kalix.core.config import parse_catalog

SETTINGS = PreparationSettings()


def donor_and_target(years: int = 4, noise: float = 0.3, seed: int = 0):
    """Seasonal donor; target is a linear function of it plus noise (Tarfala-like offset)."""
    days = pd.date_range("2000-01-01", periods=366 + 365 * (years - 1), freq="D", name="date")
    rng = np.random.default_rng(seed)
    donor = 10 - 15 * np.cos(2 * np.pi * (days.day_of_year - 15) / 365.25)
    donor = pd.Series(donor + rng.normal(0, 0.5, len(days)), index=days)
    target = pd.Series(0.9 * donor - 2 + rng.normal(0, noise, len(days)), index=days)
    return target, donor


def pairs_of(target: pd.Series, donor: pd.Series) -> pd.DataFrame:
    return pd.concat([target.rename("target"), donor.rename("donor")], axis=1).dropna()


def test_monthly_fit_recovers_the_linear_relation():
    target, donor = donor_and_target(noise=0.05)
    fits = fit_months(pairs_of(target, donor), SETTINGS)
    assert all(fit.accepted for fit in fits)
    assert all(abs(fit.slope - 0.9) < 0.05 for fit in fits)
    assert all(abs(fit.intercept + 2) < 0.4 for fit in fits)  # July intercept is noisier
    assert all(fit.r2 > 0.98 for fit in fits)


def test_fit_is_rejected_with_too_few_overlapping_days():
    target, donor = donor_and_target(years=1)  # about 30 days per calendar month
    fits = fit_months(pairs_of(target, donor), SETTINGS)
    assert not any(fit.accepted for fit in fits)
    assert "mindestens 60" in fits[0].reason


def test_fit_is_rejected_when_r2_is_low():
    target, donor = donor_and_target()
    unrelated = pd.Series(np.random.default_rng(1).normal(0, 3, len(target)), index=target.index)
    fits = fit_months(pairs_of(unrelated, donor), SETTINGS)
    assert not any(fit.accepted for fit in fits)
    assert "R²" in fits[0].reason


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


def test_regression_fills_long_gap_and_records_uncertainty():
    target, donor = donor_and_target(years=4, noise=0.1)
    original = target.copy()
    target.iloc[500:520] = np.nan
    frame = prepare_temperature(target, donor, SETTINGS).frame

    filled = frame.iloc[500:520]
    assert set(filled["source"]) == {REGRESSION}
    assert (filled["value"] - original.iloc[500:520]).abs().max() < 1.0
    assert filled["uncertainty"].notna().all() and (filled["uncertainty"] > 0).all()


def test_observed_values_and_span_are_kept():
    target, donor = donor_and_target(years=4)
    target = target.iloc[30:].copy()
    target.iloc[100:103] = np.nan
    frame = prepare_temperature(target, donor, SETTINGS).frame

    assert frame.index[0] == target.index[0] and frame.index[-1] == target.index[-1]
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


def test_settings_are_validated():
    with pytest.raises(ValueError, match="min_r2"):
        PreparationSettings(min_r2=1.5)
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
    assert preparation.min_overlap_days == 60 and preparation.min_r2 == 0.8


def test_catalog_rejects_unknown_or_self_donors():
    with pytest.raises(ValueError, match="unknown series"):
        parse_catalog(CATALOG.replace('a_temperature_c = "b', 'a_temperature_c = "z'))
    with pytest.raises(ValueError, match="own donor"):
        parse_catalog(CATALOG.replace('a_temperature_c = "b', 'a_temperature_c = "a'))
