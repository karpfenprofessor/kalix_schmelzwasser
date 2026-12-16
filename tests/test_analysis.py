import pandas as pd
import pytest

from kalix.analysis.coverage import completeness, gap_intervals, summarize
from kalix.analysis.forcing import ForcingGapError, build_forcing, latest_complete_start
from kalix.analysis.resample import resample


def daily(values, start="2024-01-01", name="x"):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="D"), name=name)


def test_gap_intervals_find_runs():
    gaps = gap_intervals(daily([1, None, None, 4, None, 6]))
    assert [(g.start.day, g.end.day, g.days) for g in gaps] == [(2, 3, 2), (5, 5, 1)]
    assert gaps[0].describe() == "2024-01-02 – 2024-01-03 (2 days)"
    assert gap_intervals(daily([1, 2])) == []


def test_summary_counts_missing_inside_observed_span_only():
    frame = pd.DataFrame({"x": daily([None, 1, None, 3, None])})
    row = summarize(frame, ["x"]).iloc[0]
    assert row["first"] == pd.Timestamp("2024-01-02") and row["last"] == pd.Timestamp("2024-01-04")
    assert (row["values"], row["missing_days"], row["gaps"]) == (2, 1, 1)


def test_completeness_per_month():
    frame = pd.DataFrame({"x": daily([1.0] * 31 + [None] * 29)})
    shares = completeness(frame, ["x"], "MS")["x"].tolist()
    assert shares == [1.0, 0.0]


def test_monthly_sum_only_for_complete_months():
    series = daily([1.0] * 60, start="2024-01-01")  # Jan complete, Feb complete (29 d), Mar 0 d
    series.iloc[40] = None  # one day missing in February
    monthly = resample(series, "M", "sum")
    assert monthly.loc["2024-01-01"] == 31.0
    assert pd.isna(monthly.loc["2024-02-01"])


def test_partial_edge_periods_are_not_complete():
    series = daily([2.0] * 10, start="2024-01-10")
    assert resample(series, "M", "mean").isna().all()
    assert resample(series, "M", "mean", min_fraction=0.3).iloc[0] == 2.0


def test_weekly_and_yearly_resampling():
    series = daily([1.0] * 14, start="2024-01-01")  # Monday to Sunday twice
    assert resample(series, "W", "sum").tolist() == [7.0, 7.0]
    assert resample(series, "Y", "mean").isna().all()
    with pytest.raises(ValueError):
        resample(series, "Q", "mean")
    with pytest.raises(ValueError):
        resample(series, "M", "median")


def test_build_forcing_and_gap_report():
    frame = pd.DataFrame({"p": daily([1.0, 2.0, 3.0, 4.0]), "t": daily([0.0, None, 2.0, 3.0])})
    forcing = build_forcing(
        frame, precipitation="p", temperatures=["t"], start="2024-01-03", end="2024-01-04"
    )
    assert list(forcing.columns) == ["precipitation_mm", "t"]
    with pytest.raises(ForcingGapError, match="t: 2024-01-02") as error:
        build_forcing(
            frame, precipitation="p", temperatures=["t"], start="2024-01-01", end="2024-01-04"
        )
    assert error.value.gaps[0].days == 1
    with pytest.raises(ForcingGapError, match="p: 2024-01-05"):
        build_forcing(
            frame, precipitation="p", temperatures=["t"], start="2024-01-03", end="2024-01-05"
        )
    assert latest_complete_start(frame, ["p", "t"], "2024-01-04") == pd.Timestamp("2024-01-03")
