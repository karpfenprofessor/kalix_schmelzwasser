"""Prepare daily temperature series for the snow model. Pure pandas, no I/O.

Observations are never changed. Missing days inside a series' observed span are
filled in this order:

1. regression on the donor station, one linear fit per calendar month, when the
   donor has a value that day and the month's fit is accepted;
2. linear interpolation between observed neighbours, only inside gaps of at most
   ``max_interp_days`` days.

Days outside the observed span and days neither rule can fill stay missing.
Precipitation is never prepared.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from kalix.analysis.coverage import gap_intervals

OBSERVED = "observed"
INTERPOLATED = "interpolated"
REGRESSION = "regression"
MISSING = "missing"
MONTH_NAMES = ("Jan", "Feb", "Mär", "Apr", "Mai", "Jun", "Jul", "Aug", "Sep", "Okt", "Nov", "Dez")


@dataclass(frozen=True)
class PreparationSettings:
    max_interp_days: int = 3
    min_overlap_days: int = 60
    min_r2: float = 0.8

    def __post_init__(self) -> None:
        if self.max_interp_days < 0:
            raise ValueError("max_interp_days must be nonnegative.")
        if self.min_overlap_days < 3:
            raise ValueError("min_overlap_days must be at least 3.")
        if not 0 <= self.min_r2 <= 1:
            raise ValueError("min_r2 must be within [0, 1].")


@dataclass(frozen=True)
class MonthFit:
    """Linear fit ``target = slope * donor + intercept`` for one calendar month."""

    month: int
    pairs: int
    slope: float | None
    intercept: float | None
    r2: float | None
    residual_sd: float | None
    accepted: bool
    reason: str | None = None


@dataclass(frozen=True)
class Holdout:
    """Error of the regression on years it was not fitted on (leave-one-year-out)."""

    pairs: int
    bias: float | None
    rmse: float | None


@dataclass(frozen=True)
class Preparation:
    frame: pd.DataFrame  # daily over the observed span: value, source, uncertainty
    fits: list[MonthFit]
    holdout: Holdout


def _pairs(target: pd.Series, donor: pd.Series) -> pd.DataFrame:
    """Days where both series have values: columns ``target`` and ``donor``."""
    return pd.concat(
        [target.rename("target"), donor.rename("donor")], axis=1, join="inner"
    ).dropna()


def _rejected(month: int, pairs: int, reason: str) -> MonthFit:
    return MonthFit(month, pairs, None, None, None, None, False, reason)


def _no_overlap_fits() -> list[MonthFit]:
    return [_rejected(month, 0, "keine gemeinsamen Tage") for month in range(1, 13)]


def fit_months(pairs: pd.DataFrame, settings: PreparationSettings) -> list[MonthFit]:
    """One fit per calendar month over all years of ``pairs``."""
    if pairs.empty:
        return _no_overlap_fits()
    fits = []
    for month in range(1, 13):
        sub = pairs[pairs.index.month == month]
        count = len(sub)
        if count < settings.min_overlap_days:
            fits.append(
                _rejected(
                    month,
                    count,
                    f"{count} gemeinsame Tage, mindestens {settings.min_overlap_days} nötig",
                )
            )
            continue
        x = sub["donor"].to_numpy(dtype="float64")
        y = sub["target"].to_numpy(dtype="float64")
        if x.std() == 0 or y.std() == 0:
            fits.append(_rejected(month, count, "ohne Varianz"))
            continue
        slope, intercept = np.polyfit(x, y, 1)
        residuals = y - (slope * x + intercept)
        ss_res = float(np.sum(residuals**2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot
        accepted = r2 >= settings.min_r2
        fits.append(
            MonthFit(
                month=month,
                pairs=count,
                slope=float(slope),
                intercept=float(intercept),
                r2=float(r2),
                residual_sd=float(np.sqrt(ss_res / (count - 2))),
                accepted=accepted,
                reason=None if accepted else f"R² {r2:.2f} unter {settings.min_r2:g}",
            )
        )
    return fits


def _estimate(fits: Iterable[MonthFit], donor: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Regression estimate and its residual SD for each day with a donor value."""
    estimate = pd.Series(np.nan, index=donor.index)
    uncertainty = pd.Series(np.nan, index=donor.index)
    for fit in fits:
        if not fit.accepted:
            continue
        mask = donor.index.month == fit.month
        estimate[mask] = fit.slope * donor[mask] + fit.intercept
        uncertainty[mask] = fit.residual_sd
    return estimate, uncertainty


def holdout(pairs: pd.DataFrame, settings: PreparationSettings) -> Holdout:
    """Leave-one-year-out error of the monthly regression on days both stations report."""
    if pairs.empty:
        return Holdout(0, None, None)
    errors = []
    for year in sorted(set(pairs.index.year)):
        train = pairs[pairs.index.year != year]
        test = pairs[pairs.index.year == year]
        estimate, _ = _estimate(fit_months(train, settings), test["donor"])
        usable = estimate.notna()
        errors.append(estimate[usable] - test["target"][usable])
    residuals = pd.concat(errors) if errors else pd.Series(dtype="float64")
    if residuals.empty:
        return Holdout(0, None, None)
    return Holdout(
        pairs=len(residuals),
        bias=float(residuals.mean()),
        rmse=float(np.sqrt((residuals**2).mean())),
    )


def prepare_temperature(
    target: pd.Series, donor: pd.Series, settings: PreparationSettings
) -> Preparation:
    """Fill the gaps of ``target`` inside its observed span using ``donor``.

    ``target`` and ``donor`` are daily series indexed by date; NaN means no value.
    The returned frame covers every day of the observed span, with ``source`` one of
    observed, interpolated, regression or missing, and ``uncertainty`` (residual SD in
    °C, regression days only).
    """
    observed = target.dropna().sort_index()
    if observed.empty:
        raise ValueError("The target series has no values.")
    donor = donor.dropna().sort_index()
    calendar = pd.date_range(observed.index[0], observed.index[-1], freq="D", name="date")
    values = observed.reindex(calendar)
    pairs = _pairs(observed, donor)
    fits = fit_months(pairs, settings)
    estimate, uncertainty = _estimate(fits, donor.reindex(calendar))

    gap_days = pd.Series(0, index=calendar)
    for gap in gap_intervals(values, "target"):
        gap_days.loc[gap.start : gap.end] = gap.days
    interpolated = values.interpolate(method="time", limit_area="inside")

    missing = values.isna()
    regression_mask = missing & estimate.notna()
    interpolation_mask = (
        missing & ~regression_mask & (gap_days <= settings.max_interp_days) & interpolated.notna()
    )
    value = values.where(~regression_mask, estimate).where(~interpolation_mask, interpolated)
    source = np.select(
        [regression_mask, interpolation_mask, ~missing],
        [REGRESSION, INTERPOLATED, OBSERVED],
        default=MISSING,
    )
    frame = pd.DataFrame(
        {
            "value": value,
            "source": source,
            "uncertainty": uncertainty.where(regression_mask),
        },
        index=calendar,
    )
    return Preparation(frame=frame, fits=fits, holdout=holdout(pairs, settings))


def source_counts(source: pd.Series) -> dict[str, int]:
    counts = source.value_counts()
    return {
        label: int(counts.get(label, 0)) for label in (OBSERVED, INTERPOLATED, REGRESSION, MISSING)
    }


def gap_outcomes(source: pd.Series) -> pd.DataFrame:
    """One row per gap of the raw observations inside the span, with how it was filled."""
    marks = pd.Series(np.where(source == OBSERVED, 1.0, np.nan), index=source.index)
    rows = []
    for gap in gap_intervals(marks, "gap"):
        part = source.loc[gap.start : gap.end]
        counts = source_counts(part)
        if counts[MISSING] == 0:
            outcome = "vollständig gefüllt"
        elif counts[REGRESSION] + counts[INTERPOLATED] == 0:
            outcome = "offen"
        else:
            outcome = "teilweise gefüllt"
        rows.append(
            {
                "start": gap.start,
                "end": gap.end,
                "days": gap.days,
                "regression": counts[REGRESSION],
                "interpolated": counts[INTERPOLATED],
                "unfilled": counts[MISSING],
                "outcome": outcome,
            }
        )
    return pd.DataFrame(
        rows,
        columns=["start", "end", "days", "regression", "interpolated", "unfilled", "outcome"],
    )
