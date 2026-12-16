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
