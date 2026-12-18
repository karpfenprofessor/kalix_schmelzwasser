"""Prepare daily temperature series for the snow model. Pure pandas, no I/O.

Observations are never changed. Missing days are filled in two passes:

1. donor model: on every day the target is missing and the donor station has an
   *observed* value, ``target = donor + offset(day of year) + gamma * donor``. The
   offset (height difference) is learned from all days both stations report, as a
   smooth seasonal curve (two harmonics), and may depend linearly on the donor
   temperature (``gamma``);
2. linear interpolation over the days both stations are missing, anchored on the
   observed and donor-filled days, only for runs of at most ``max_interp_days`` days.

The filled range is the union of both stations' observed spans. Days neither pass can
fill stay missing. Precipitation is never prepared.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from kalix.analysis.coverage import gap_intervals

OBSERVED = "observed"
INTERPOLATED = "interpolated"
REGRESSION = "regression"
MISSING = "missing"
HARMONICS = 2
COEFFICIENT_NAMES = ("intercept", "sin1", "cos1", "sin2", "cos2", "gamma")


@dataclass(frozen=True)
class PreparationSettings:
    max_interp_days: int = 3
    min_overlap_days: int = 60

    def __post_init__(self) -> None:
        if self.max_interp_days < 0:
            raise ValueError("max_interp_days must be nonnegative.")
        if self.min_overlap_days < 3:
            raise ValueError("min_overlap_days must be at least 3.")


@dataclass(frozen=True)
class OffsetFit:
    """``target - donor = intercept + harmonics(day of year) + gamma * donor``.

    ``coefficients`` follows ``COEFFICIENT_NAMES``; it is None when the model could not
    be fitted (``reason`` says why).
    """

    pairs: int
    coefficients: tuple[float, ...] | None
    residual_sd: float | None
    r2: float | None
    reason: str | None = None

    @property
    def fitted(self) -> bool:
        return self.coefficients is not None

    def as_dict(self) -> dict:
        """Flat record for storage: one column per coefficient."""
        values = self.coefficients or (None,) * len(COEFFICIENT_NAMES)
        return {
            "pairs": self.pairs,
            **dict(zip(COEFFICIENT_NAMES, values, strict=True)),
            "residual_sd": self.residual_sd,
            "r2": self.r2,
            "fitted": self.fitted,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class Holdout:
    """Error of the model on years it was not fitted on (leave-one-year-out)."""

    pairs: int
    bias: float | None
    rmse: float | None


@dataclass(frozen=True)
class Preparation:
    frame: pd.DataFrame  # daily over the union span: value, source, uncertainty
    fit: OffsetFit
    holdout: Holdout


def _pairs(target: pd.Series, donor: pd.Series) -> pd.DataFrame:
    """Days where both series have values: columns ``target`` and ``donor``."""
    return pd.concat(
        [target.rename("target"), donor.rename("donor")], axis=1, join="inner"
    ).dropna()


def _design(index: pd.DatetimeIndex, donor: np.ndarray) -> np.ndarray:
    """Design matrix [1, sin/cos harmonics of the day of year, donor temperature]."""
    phase = 2 * np.pi * index.day_of_year.to_numpy(dtype="float64") / 365.25
    columns = [np.ones(len(index))]
    for k in range(1, HARMONICS + 1):
        columns += [np.sin(k * phase), np.cos(k * phase)]
    columns.append(donor)
    return np.column_stack(columns)


def offset_curve(fit: OffsetFit, days: np.ndarray, donor_temperature: float = 0.0) -> np.ndarray:
    """Modelled offset ``target - donor`` for days of the year at a given donor temperature."""
    if fit.coefficients is None:
        raise ValueError("The model was not fitted.")
    index = pd.DatetimeIndex(pd.Timestamp("2001-01-01") + pd.to_timedelta(days - 1, unit="D"))
    design = _design(index, np.full(len(index), donor_temperature))
    return design @ np.asarray(fit.coefficients)


def fit_offset_model(pairs: pd.DataFrame, settings: PreparationSettings) -> OffsetFit:
    """Least-squares fit over all days both stations report."""
    count = len(pairs)
    if count < settings.min_overlap_days:
        return OffsetFit(
            count,
            None,
            None,
            None,
            f"{count} gemeinsame Tage, mindestens {settings.min_overlap_days} nötig",
        )
    donor = pairs["donor"].to_numpy(dtype="float64")
    y = pairs["target"].to_numpy(dtype="float64") - donor
    design = _design(pairs.index, donor)
    coefficients, *_ = np.linalg.lstsq(design, y, rcond=None)
    residuals = y - design @ coefficients
    ss_res = float(np.sum(residuals**2))
    target = pairs["target"].to_numpy(dtype="float64")
    ss_tot = float(np.sum((target - target.mean()) ** 2))
    return OffsetFit(
        pairs=count,
        coefficients=tuple(float(c) for c in coefficients),
        residual_sd=float(np.sqrt(ss_res / max(count - len(coefficients), 1))),
        r2=None if ss_tot == 0 else 1.0 - ss_res / ss_tot,
    )


def estimate(fit: OffsetFit, donor: pd.Series) -> pd.Series:
    """Model value of the target for each day the donor has a value; NaN elsewhere."""
    result = pd.Series(np.nan, index=donor.index, dtype="float64")
    if fit.coefficients is None:
        return result
    known = donor.dropna()
    if known.empty:
        return result
    values = known.to_numpy(dtype="float64")
    offset = _design(known.index, values) @ np.asarray(fit.coefficients)
    result.loc[known.index] = values + offset
    return result


def holdout(pairs: pd.DataFrame, settings: PreparationSettings) -> Holdout:
    """Leave-one-year-out error of the offset model on days both stations report."""
    errors = []
    for year in sorted(set(pairs.index.year)):
        train = pairs[pairs.index.year != year]
        test = pairs[pairs.index.year == year]
        fit = fit_offset_model(train, settings)
        if not fit.fitted:
            continue
        errors.append(estimate(fit, test["donor"]) - test["target"])
    residuals = pd.concat(errors) if errors else pd.Series(dtype="float64")
    if residuals.empty:
        return Holdout(0, None, None)
    return Holdout(
        pairs=len(residuals),
        bias=float(residuals.mean()),
        rmse=float(np.sqrt((residuals**2).mean())),
    )


def _run_lengths(missing: pd.Series) -> pd.Series:
    """For every missing day, the length of the missing run it belongs to (0 elsewhere)."""
    run_id = missing.ne(missing.shift()).cumsum()
    lengths = missing.groupby(run_id).transform("sum")
    return lengths.where(missing, 0)


def prepare_temperature(
    target: pd.Series, donor: pd.Series, settings: PreparationSettings
) -> Preparation:
    """Fill the gaps of ``target`` using ``donor``.

    ``target`` and ``donor`` are daily series indexed by date; NaN means no value. The
    returned frame covers the union of both observed spans, with ``source`` one of
    observed, regression, interpolated or missing, and ``uncertainty`` (residual SD in
    °C, regression days only). The donor model only ever reads observed donor values.
    """
    observed = target.dropna().sort_index()
    if observed.empty:
        raise ValueError("The target series has no values.")
    donor = donor.dropna().sort_index()
    first = observed.index[0] if donor.empty else min(observed.index[0], donor.index[0])
    last = observed.index[-1] if donor.empty else max(observed.index[-1], donor.index[-1])
    calendar = pd.date_range(first, last, freq="D", name="date")
    values = observed.reindex(calendar)

    pairs = _pairs(observed, donor)
    fit = fit_offset_model(pairs, settings)
    modelled = estimate(fit, donor.reindex(calendar))

    missing = values.isna()
    regression_mask = missing & modelled.notna()
    filled = values.where(~regression_mask, modelled)

    run_length = _run_lengths(filled.isna())
    interpolated = filled.interpolate(method="time", limit_area="inside")
    interpolation_mask = (
        filled.isna() & (run_length <= settings.max_interp_days) & interpolated.notna()
    )
    value = filled.where(~interpolation_mask, interpolated)
    source = np.select(
        [regression_mask, interpolation_mask, ~missing],
        [REGRESSION, INTERPOLATED, OBSERVED],
        default=MISSING,
    )
    uncertainty = pd.Series(
        fit.residual_sd if fit.residual_sd is not None else np.nan, index=calendar
    )
    frame = pd.DataFrame(
        {"value": value, "source": source, "uncertainty": uncertainty.where(regression_mask)},
        index=calendar,
    )
    return Preparation(frame=frame, fit=fit, holdout=holdout(pairs, settings))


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
