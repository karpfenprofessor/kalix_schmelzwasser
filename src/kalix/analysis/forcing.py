"""Assemble snow-model forcing from a wide store frame and report gaps understandably."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from kalix.analysis.coverage import Gap, gap_intervals

PRECIPITATION = "precipitation_mm"


class ForcingGapError(ValueError):
    """Forcing has missing days in the requested period (the model never fills them)."""

    def __init__(self, gaps: list[Gap], start, end) -> None:
        self.gaps = gaps
        shown = "; ".join(f"{gap.column}: {gap.describe()}" for gap in gaps[:8])
        more = f" (+{len(gaps) - 8} more)" if len(gaps) > 8 else ""
        super().__init__(
            f"Missing forcing between {pd.Timestamp(start):%Y-%m-%d} and "
            f"{pd.Timestamp(end):%Y-%m-%d}: {shown}{more}. Choose another period."
        )


def build_forcing(
    frame: pd.DataFrame,
    *,
    precipitation: str,
    temperatures: Sequence[str],
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
) -> pd.DataFrame:
    """Return ``precipitation_mm`` plus the temperature columns for every day in [start, end].

    Raises ForcingGapError listing every gap if any value is missing.
    """
    calendar = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="D", name="date")
    columns = [precipitation, *temperatures]
    unknown = [column for column in columns if column not in frame.columns]
    if unknown:
        raise ValueError(f"Unknown forcing columns: {', '.join(unknown)}.")
    window = frame.reindex(calendar)[columns].astype("float64")
    gaps = [gap for column in columns for gap in gap_intervals(window[column], column)]
    if gaps:
        raise ForcingGapError(gaps, start, end)
    result = window[list(temperatures)].copy()
    result.insert(0, PRECIPITATION, window[precipitation])
    return result


def latest_complete_start(frame: pd.DataFrame, columns: Sequence[str], end) -> pd.Timestamp | None:
    """Earliest date such that all ``columns`` are complete from there through ``end``."""
    window = frame.loc[:end, list(columns)]
    if window.empty:
        return None
    complete = window.notna().all(axis=1)
    if not complete.iloc[-1]:
        return None
    incomplete = complete[~complete]
    return complete.index[0] if incomplete.empty else incomplete.index[-1] + pd.Timedelta(days=1)
