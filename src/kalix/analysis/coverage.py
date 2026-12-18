"""Coverage statistics: gap intervals and calendar completeness. Pure pandas, no I/O."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Gap:
    column: str
    start: pd.Timestamp
    end: pd.Timestamp

    @property
    def days(self) -> int:
        return (self.end - self.start).days + 1

    def describe(self) -> str:
        if self.days == 1:
            return f"{self.start:%Y-%m-%d}"
        return f"{self.start:%Y-%m-%d} – {self.end:%Y-%m-%d} ({self.days} days)"


def gap_intervals(series: pd.Series, name: str | None = None) -> list[Gap]:
    """Runs of consecutive missing values on a daily calendar index."""
    missing = series.isna()
    if not missing.any():
        return []
    run_id = missing.ne(missing.shift()).cumsum()
    gaps = []
    for _, run in series[missing].groupby(run_id[missing]):
        gaps.append(Gap(name or str(series.name), run.index[0], run.index[-1]))
    return gaps


def observed_span(series: pd.Series) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    first, last = series.first_valid_index(), series.last_valid_index()
    return None if first is None else (first, last)


def completeness(frame: pd.DataFrame, columns: list[str], freq: str = "YS") -> pd.DataFrame:
    """Share of calendar days with a value per period (``YS`` yearly, ``MS`` monthly).

    Denominators are calendar days of the period that fall inside the frame's index.
    """
    observed = frame[columns].notna()
    counts = observed.resample(freq).sum()
    days = observed.resample(freq).size()
    return counts.div(days, axis=0)


def gap_window(
    gap: Gap,
    *,
    bounds: tuple[pd.Timestamp, pd.Timestamp],
    min_days: int = 31,
    pad: int = 7,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Display window of one gap: ``pad`` days each side, at least ``min_days``, within bounds."""
    start, end = gap.start - pd.Timedelta(days=pad), gap.end + pd.Timedelta(days=pad)
    missing = min_days - ((end - start).days + 1)
    if missing > 0:
        start -= pd.Timedelta(days=missing // 2)
        end += pd.Timedelta(days=missing - missing // 2)
    if start < bounds[0]:
        end, start = end + (bounds[0] - start), bounds[0]
    if end > bounds[1]:
        start, end = start - (end - bounds[1]), bounds[1]
    return max(start, bounds[0]), end


def gap_windows(
    series_by_alias: dict[str, pd.Series],
    year: int,
    *,
    min_days: int = 31,
    pad: int = 7,
    bounds: tuple[pd.Timestamp, pd.Timestamp] | None = None,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Display windows around the gaps of ``year`` in any of the given daily series.

    Only gaps inside a series' observed span count. Each gap gets ``pad`` days on both
    sides and is widened symmetrically to at least ``min_days``; overlapping windows
    are merged. ``bounds`` (default: union of the series' indexes) clamps the windows
    while keeping their length where possible.
    """
    first_day, last_day = pd.Timestamp(year, 1, 1), pd.Timestamp(year, 12, 31)
    gaps: list[Gap] = []
    for alias, series in series_by_alias.items():
        span = observed_span(series)
        if span is None:
            continue
        for gap in gap_intervals(series.loc[span[0] : span[1]], alias):
            if gap.end >= first_day and gap.start <= last_day:
                gaps.append(gap)
    if not gaps:
        return []
    if bounds is None:
        indexes = [series.index for series in series_by_alias.values() if len(series)]
        bounds = (min(i.min() for i in indexes), max(i.max() for i in indexes))

    windows: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for gap in sorted(gaps, key=lambda g: g.start):
        start, end = gap_window(gap, min_days=min_days, pad=pad, bounds=bounds)
        if windows and start <= windows[-1][1]:
            windows[-1] = (windows[-1][0], max(windows[-1][1], end))
        else:
            windows.append((start, end))
    return windows


def summarize(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Per column: observed span, values, missing days inside the span, number of gaps."""
    rows = []
    for column in columns:
        series = frame[column]
        span = observed_span(series)
        if span is None:
            rows.append({"column": column, "first": None, "last": None, "values": 0})
            continue
        inside = series.loc[span[0] : span[1]]
        gaps = gap_intervals(inside, column)
        rows.append(
            {
                "column": column,
                "first": span[0],
                "last": span[1],
                "values": int(inside.notna().sum()),
                "missing_days": int(inside.isna().sum()),
                "gaps": len(gaps),
                "longest_gap_days": max((gap.days for gap in gaps), default=0),
            }
        )
    return pd.DataFrame(rows)
