"""Aggregate daily series to longer periods without passing off partial windows as complete."""

from __future__ import annotations

import pandas as pd

# resolution code -> (resample rule, period frequency)
FREQUENCIES = {"W": ("W-SUN", "W-SUN"), "M": ("MS", "M"), "Y": ("YS", "Y")}


def resample(series: pd.Series, freq: str, how: str, *, min_fraction: float = 1.0) -> pd.Series:
    """Aggregate a daily series to ``freq`` ("D", "W", "M", "Y") using ``how`` ("mean"/"sum").

    A period gets a value only if at least ``min_fraction`` of its calendar days
    have values; otherwise NaN. Periods extending beyond the index count the
    absent days as missing, so edge periods are never reported as complete.
    """
    if how not in ("mean", "sum"):
        raise ValueError("how must be 'mean' or 'sum'.")
    if not 0 < min_fraction <= 1:
        raise ValueError("min_fraction must be within (0, 1].")
    if freq == "D":
        return series.copy()
    try:
        rule, period_freq = FREQUENCIES[freq]
    except KeyError:
        raise ValueError(f"Unsupported frequency {freq!r}; use D, W, M or Y.") from None
    grouped = series.resample(rule)
    values = grouped.mean() if how == "mean" else grouped.sum(min_count=1)
    counts = grouped.count()
    periods = values.index.to_period(period_freq)
    calendar_days = pd.Series([_days(period) for period in periods], index=values.index)
    return values.where(counts >= min_fraction * calendar_days)


def _days(period: pd.Period) -> int:
    return (period.end_time.normalize() - period.start_time.normalize()).days + 1
