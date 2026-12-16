import numpy as np
import pandas as pd
import pytest

from kalix.analysis.snow import SnowParameters, SnowZone, simulate_snow
from kalix.analysis.snow_scenarios import ScenarioConfig, run_scenarios, scenario_column


def forcing(temps_a, temps_b=None, precip=None, start="2024-01-01"):
    n = len(temps_a)
    index = pd.date_range(start, periods=n, freq="D")
    return pd.DataFrame(
        {
            "precipitation_mm": precip if precip is not None else [10.0] * n,
            "t_a": temps_a,
            "t_b": temps_b if temps_b is not None else temps_a,
        },
        index=index,
    )


ZONES = [SnowZone("a", "t_a", 0.5), SnowZone("b", "t_b", 0.5)]


def test_phase_partition_between_thresholds():
    result = simulate_snow(forcing([-1.0, 0.0, 1.0, -5.0]), [SnowZone("a", "t_a", 1.0)])
    assert result["a_snowfall_mm"].tolist() == [10.0, 5.0, 0.0, 10.0]
    assert result["a_rain_mm"].tolist() == [0.0, 5.0, 10.0, 0.0]


def test_mass_balance_and_melt_limited_by_available_snow():
    rng = np.random.default_rng(1)
    temps = rng.uniform(-10, 10, 400)
    precip = rng.uniform(0, 15, 400)
    result = simulate_snow(
        forcing(temps, precip=precip),
        [SnowZone("a", "t_a", 1.0, initial_swe_mm=50)],
        parameters=SnowParameters(degree_day_factor=4),
    )
    swe = result["a_swe_mm"].to_numpy()
    previous = np.concatenate([[50.0], swe[:-1]])
    np.testing.assert_allclose(previous + result["a_snowfall_mm"] - result["a_melt_mm"], swe)
    assert (result["a_melt_mm"] <= previous + result["a_snowfall_mm"] + 1e-12).all()
    assert (swe >= 0).all()
    np.testing.assert_allclose(result["a_snowfall_mm"] + result["a_rain_mm"], precip)


def test_melt_uses_degree_day_factor_above_threshold():
    result = simulate_snow(
        forcing([-5.0, 2.0, 2.0], precip=[100.0, 0.0, 0.0]),
        [SnowZone("a", "t_a", 1.0)],
        parameters=SnowParameters(degree_day_factor=3),
    )
    assert result["a_melt_mm"].tolist() == [0.0, 6.0, 6.0]
    assert result["a_swe_mm"].tolist() == [100.0, 94.0, 88.0]


def test_combined_is_weighted_sum_of_zones():
    zones = [SnowZone("a", "t_a", 0.25), SnowZone("b", "t_b", 0.75)]
    result = simulate_snow(forcing([-5.0] * 3, [5.0] * 3), zones)
    expected = 0.25 * result["a_swe_mm"] + 0.75 * result["b_swe_mm"]
    np.testing.assert_allclose(result["combined_swe_mm"], expected)


def test_any_number_of_zones():
    frame = forcing([-5.0] * 3)
    frame["t_c"] = [5.0] * 3
    zones = [SnowZone("a", "t_a", 0.2), SnowZone("b", "t_b", 0.3), SnowZone("c", "t_c", 0.5)]
    result = simulate_snow(frame, zones)
    assert {"c_swe_mm", "combined_melt_mm"} <= set(result.columns)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda f: f.assign(t_a=[np.nan, 0, 0]), "missing or non-finite"),
        (lambda f: f.assign(precipitation_mm=[-1.0, 0, 0]), "nonnegative"),
        (lambda f: f.drop(f.index[1]), "complete daily"),
        (lambda f: f.drop(columns="t_b"), "Missing forcing columns"),
    ],
)
def test_invalid_forcing_is_rejected(mutate, message):
    with pytest.raises(ValueError, match=message):
        simulate_snow(mutate(forcing([0.0, 0.0, 0.0])), ZONES)


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError, match="sum to 1"):
        simulate_snow(forcing([0.0]), [SnowZone("a", "t_a", 0.5)])
    with pytest.raises(ValueError, match="below"):
        SnowParameters(snow_temperature_c=2, rain_temperature_c=1)
    with pytest.raises(ValueError, match="nonnegative"):
        SnowParameters(degree_day_factor=-1)
    with pytest.raises(ValueError, match="weight"):
        SnowZone("a", "t_a", 1.5)


def season_forcing():
    """Snow-free summer, cold winter with snow, warm spring: storage returns to zero."""
    index = pd.date_range("2023-06-01", "2024-08-31", freq="D")
    doy = index.day_of_year.to_numpy()
    temps = 5 - 15 * np.cos(2 * np.pi * (doy - 15) / 365)  # warm ~July, cold ~January
    return pd.DataFrame({"precipitation_mm": 2.0, "t_a": temps, "t_b": temps - 6}, index=index)


def test_scenarios_grid_band_and_convergence():
    config = ScenarioConfig("2023-06-01", "2023-09-01", "2024-08-31")
    result = run_scenarios(season_forcing(), ZONES, config)
    assert len(result.scenario_columns) == 9
    assert scenario_column(3, (0.5, 0.5)) in result.frame
    frame = result.frame
    assert (frame["scenario_swe_min_mm"] <= frame["combined_swe_mm"] + 1e-9).all()
    assert (frame["combined_swe_mm"] <= frame["scenario_swe_max_mm"] + 1e-9).all()
    np.testing.assert_allclose(frame["combined_swe_mm"], frame[scenario_column(3, (0.5, 0.5))])
    assert frame.index[0] == pd.Timestamp("2023-09-01")
    assert all(info["converged_before_display"] for info in result.convergence.values())
    assert result.warnings == []
    assert result.metadata["config"]["degree_day_factors"] == (2.0, 3.0, 5.0)


def test_warmup_starting_in_winter_reports_non_convergence():
    config = ScenarioConfig("2024-01-01", "2024-01-15", "2024-03-01", degree_day_factors=(3.0,))
    result = run_scenarios(season_forcing(), ZONES, config)
    assert result.convergence["3"]["converged_before_display"] is False
    assert "not converged" in result.warnings[0]


def test_scenarios_require_full_coverage_and_matching_weights():
    frame = season_forcing().drop(pd.Timestamp("2023-12-24"))
    with pytest.raises(ValueError, match="every day"):
        run_scenarios(frame, ZONES, ScenarioConfig("2023-06-01", "2023-09-01", "2024-08-31"))
    with pytest.raises(ValueError, match="weights"):
        run_scenarios(
            season_forcing(),
            ZONES,
            ScenarioConfig(
                "2023-06-01",
                "2023-09-01",
                "2024-08-31",
                weight_sets=((1.0,),),
                central_weights=(1.0,),
            ),
        )
    with pytest.raises(ValueError, match="warmup_start"):
        ScenarioConfig("2024-01-01", "2023-09-01", "2024-08-31")
