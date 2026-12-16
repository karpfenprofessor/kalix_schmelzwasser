"""Scenario grid for the snow model: melt factors × zone weightings, with warm-up check.

The spread across scenarios shows sensitivity to selected assumptions; it is
neither a confidence interval nor guaranteed bounds on catchment SWE.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from math import isclose

import numpy as np
import pandas as pd

from kalix.analysis.snow import SnowParameters, SnowZone, simulate_snow, simulate_zone


@dataclass(frozen=True)
class ScenarioConfig:
    warmup_start: str
    display_start: str
    display_end: str
    degree_day_factors: tuple[float, ...] = (2.0, 3.0, 5.0)
    # One tuple per weighting, one weight per zone (in zone order), each summing to 1.
    weight_sets: tuple[tuple[float, ...], ...] = ((0.75, 0.25), (0.5, 0.5), (0.25, 0.75))
    central_factor: float = 3.0
    central_weights: tuple[float, ...] = (0.5, 0.5)
    convergence_test_swe_mm: float = 1000.0
    convergence_tolerance_mm: float = 1e-6

    def __post_init__(self) -> None:
        start, display, end = (
            pd.Timestamp(self.warmup_start),
            pd.Timestamp(self.display_start),
            pd.Timestamp(self.display_end),
        )
        if not start < display <= end:
            raise ValueError("Require warmup_start < display_start <= display_end.")
        if not self.degree_day_factors:
            raise ValueError("At least one degree-day factor is required.")
        for weights in (*self.weight_sets, self.central_weights):
            if not isclose(sum(weights), 1.0, abs_tol=1e-9) or min(weights) < 0:
                raise ValueError(f"Weights must be nonnegative and sum to 1: {weights}.")


@dataclass
class ScenarioResult:
    frame: pd.DataFrame  # display period: central fluxes, scenario SWE columns, min/max
    convergence: dict[str, dict]  # per factor
    warnings: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    @property
    def scenario_columns(self) -> list[str]:
        return [c for c in self.frame.columns if c.startswith("scenario_swe_f")]


def scenario_column(factor: float, weights: Sequence[float]) -> str:
    return f"scenario_swe_f{factor:g}_w{'-'.join(f'{w:g}' for w in weights)}_mm"


def _first_converged(agrees: np.ndarray, index: pd.DatetimeIndex) -> pd.Timestamp | None:
    """First date from which the two runs agree on every following day."""
    if not agrees[-1]:
        return None
    disagreeing = np.flatnonzero(~agrees)
    position = 0 if len(disagreeing) == 0 else disagreeing[-1] + 1
    return index[position]


def run_scenarios(
    forcing: pd.DataFrame,
    zones: Sequence[SnowZone],
    config: ScenarioConfig,
    *,
    precipitation_column: str = "precipitation_mm",
    base_parameters: SnowParameters | None = None,
) -> ScenarioResult:
    """Run the central case and the factor × weighting grid over warm-up + display period."""
    base = base_parameters or SnowParameters()
    for weights in (*config.weight_sets, config.central_weights):
        if len(weights) != len(zones):
            raise ValueError(f"Each weight set needs {len(zones)} weights, got {weights}.")
    window = forcing.loc[config.warmup_start : config.display_end]
    expected = pd.date_range(config.warmup_start, config.display_end, freq="D")
    if len(window) != len(expected) or not (window.index == expected).all():
        raise ValueError(
            f"Forcing must cover every day from {config.warmup_start} to {config.display_end}."
        )

    display_start = pd.Timestamp(config.display_start)
    precipitation = window[precipitation_column].to_numpy(dtype="float64")
    scenarios: dict[str, np.ndarray] = {}
    convergence: dict[str, dict] = {}
    warnings: list[str] = []

    for factor in config.degree_day_factors:
        parameters = replace(base, degree_day_factor=factor)
        zone_swe = []
        agree_all = np.ones(len(window), dtype=bool)
        for zone in zones:
            temperature = window[zone.temperature_column].to_numpy(dtype="float64")
            reference = simulate_zone(temperature, precipitation, parameters, 0.0)["swe"]
            snowy = simulate_zone(
                temperature, precipitation, parameters, config.convergence_test_swe_mm
            )["swe"]
            agree_all &= np.abs(reference - snowy) <= config.convergence_tolerance_mm
            zone_swe.append(reference)
        first = _first_converged(agree_all, window.index)
        converged = first is not None and first <= display_start
        convergence[f"{factor:g}"] = {
            "first_convergence_date": None if first is None else first.strftime("%Y-%m-%d"),
            "converged_before_display": converged,
        }
        if not converged:
            warnings.append(
                f"Melt factor {factor:g}: initial snow states have not converged by "
                f"{config.display_start}; extend the warm-up into a snow-free period."
            )
        for weights in config.weight_sets:
            scenarios[scenario_column(factor, weights)] = sum(
                weight * swe for weight, swe in zip(weights, zone_swe, strict=True)
            )

    central_zones = [
        replace(zone, weight=weight, initial_swe_mm=0.0)
        for zone, weight in zip(zones, config.central_weights, strict=True)
    ]
    central = simulate_snow(
        window,
        central_zones,
        precipitation_column=precipitation_column,
        parameters=replace(base, degree_day_factor=config.central_factor),
    )
    frame = central.loc[config.display_start : config.display_end].copy()
    scenario_frame = pd.DataFrame(scenarios, index=window.index).loc[
        config.display_start : config.display_end
    ]
    frame = pd.concat([frame, scenario_frame], axis=1)
    frame["scenario_swe_min_mm"] = scenario_frame.min(axis=1)
    frame["scenario_swe_max_mm"] = scenario_frame.max(axis=1)
    metadata = {
        "config": asdict(config),
        "base_parameters": asdict(base),
        "zones": [
            {"name": zone.name, "temperature_column": zone.temperature_column} for zone in zones
        ],
        "convergence": convergence,
        "warnings": warnings,
        "interpretation": (
            "Uncalibrated snow-storage proxy. The scenario range reflects selected "
            "assumptions, not a confidence interval or catchment-average SWE."
        ),
    }
    frame.attrs = {}
    return ScenarioResult(
        frame=frame, convergence=convergence, warnings=warnings, metadata=metadata
    )
