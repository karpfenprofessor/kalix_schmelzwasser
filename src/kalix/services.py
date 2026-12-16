"""Use-case functions shared by the app and CLI: read views and run the snow model.

They combine store reads with pure analysis functions so UI callbacks stay thin.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from kalix.analysis.coverage import completeness, summarize
from kalix.analysis.forcing import ForcingGapError, build_forcing, latest_complete_start
from kalix.analysis.resample import resample
from kalix.analysis.snow import SnowParameters, SnowZone
from kalix.analysis.snow_scenarios import ScenarioConfig, ScenarioResult, run_scenarios
from kalix.context import AppContext
from kalix.core.models import SeriesSpec


def view_frame(
    context: AppContext,
    specs: list[SeriesSpec],
    start: str | None,
    end: str | None,
    resolution: str = "D",
) -> pd.DataFrame:
    """Values (and, for daily data, quality codes) of ``specs`` at ``resolution``."""
    frame = context.store.read_frame(specs, start, end)
    if resolution == "D" or frame.empty:
        return frame
    columns = {
        spec.alias: resample(frame[spec.alias], resolution, spec.info.aggregation) for spec in specs
    }
    return pd.DataFrame(columns)


def coverage_tables(context: AppContext) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(summary per series, yearly completeness inside each series' observed span)."""
    specs = list(context.catalog.series)
    frame = context.store.read_frame(specs)
    if frame.empty:
        return pd.DataFrame(), pd.DataFrame()
    aliases = [spec.alias for spec in specs]
    summary = summarize(frame, aliases)
    yearly = completeness(frame, aliases, "YS")
    for spec in specs:  # blank out years before the first / after the last value
        span = frame[spec.alias].first_valid_index(), frame[spec.alias].last_valid_index()
        if span[0] is None:
            yearly[spec.alias] = float("nan")
            continue
        outside = (yearly.index.year < span[0].year) | (yearly.index.year > span[1].year)
        yearly.loc[outside, spec.alias] = float("nan")
    return summary, yearly


@dataclass
class SnowRequest:
    warmup_start: str
    display_start: str
    display_end: str
    zone_weights: dict[str, float]
    central_factor: float = 3.0
    scenario_factors: tuple[float, ...] = (2.0, 3.0, 5.0)
    scenario_weight_sets: tuple[tuple[float, ...], ...] = (
        (0.75, 0.25),
        (0.5, 0.5),
        (0.25, 0.75),
    )
    snow_temperature_c: float = -1.0
    rain_temperature_c: float = 1.0
    melt_temperature_c: float = 0.0


@dataclass
class SnowOutcome:
    result: ScenarioResult | None
    discharge: pd.Series | None
    zone_labels: dict[str, str] = field(default_factory=dict)
    error: str | None = None
    notices: list[str] = field(default_factory=list)


def default_snow_period(context: AppContext) -> tuple[str, str, str]:
    """Latest complete hydrological year (Sep–Aug) with data, and a warm-up from 1 May."""
    snow = context.catalog.snow
    end_limit = pd.Timestamp.today().normalize()
    if snow:
        table = context.store.series_table().set_index("alias")
        aliases = [snow.precipitation, *(zone.temperature for zone in snow.zones)]
        watermarks = [table.at[a, "watermark"] for a in aliases if a in table.index]
        if watermarks and all(pd.notna(w) for w in watermarks):
            end_limit = min(pd.Timestamp(w) for w in watermarks)
    year = (
        end_limit.year if end_limit >= pd.Timestamp(end_limit.year, 8, 31) else end_limit.year - 1
    )
    return (f"{year - 1}-05-01", f"{year - 1}-09-01", f"{year}-08-31")


def run_snow_model(context: AppContext, request: SnowRequest) -> SnowOutcome:
    snow = context.catalog.snow
    if snow is None:
        return SnowOutcome(None, None, error="No [snow] section in config/catalog.toml.")
    zone_configs = list(snow.zones)
    labels = {
        zone.name: context.catalog.by_alias(zone.temperature).display_label for zone in zone_configs
    }
    notices: list[str] = []

    weights = [max(float(request.zone_weights.get(zone.name, 0.0)), 0.0) for zone in zone_configs]
    if sum(weights) <= 0:
        return SnowOutcome(None, None, labels, error="Zone weights must not all be zero.")
    if abs(sum(weights) - 1.0) > 1e-9:
        notices.append(f"Zone weights normalized from sum {sum(weights):g} to 1.")
        weights = [weight / sum(weights) for weight in weights]

    specs = [context.catalog.by_alias(snow.precipitation)]
    specs += [context.catalog.by_alias(zone.temperature) for zone in zone_configs]
    if snow.discharge:
        specs.append(context.catalog.by_alias(snow.discharge))
    frame = context.store.read_frame(specs, request.warmup_start, request.display_end)
    temperatures = [zone.temperature for zone in zone_configs]
    try:
        forcing = build_forcing(
            frame,
            precipitation=snow.precipitation,
            temperatures=temperatures,
            start=request.warmup_start,
            end=request.display_end,
        )
        config = ScenarioConfig(
            warmup_start=request.warmup_start,
            display_start=request.display_start,
            display_end=request.display_end,
            degree_day_factors=tuple(request.scenario_factors),
            weight_sets=tuple(tuple(ws) for ws in request.scenario_weight_sets),
            central_factor=request.central_factor,
            central_weights=tuple(weights),
        )
        parameters = SnowParameters(
            degree_day_factor=request.central_factor,
            snow_temperature_c=request.snow_temperature_c,
            rain_temperature_c=request.rain_temperature_c,
            melt_temperature_c=request.melt_temperature_c,
        )
        zones = [
            SnowZone(zone.name, zone.temperature, weight)
            for zone, weight in zip(zone_configs, weights, strict=True)
        ]
        result = run_scenarios(forcing, zones, config, base_parameters=parameters)
    except ForcingGapError as error:
        start = latest_complete_start(
            frame, [snow.precipitation, *temperatures], request.display_end
        )
        hint = f" Complete forcing is available from {start:%Y-%m-%d}." if start is not None else ""
        return SnowOutcome(None, None, labels, error=str(error) + hint)
    except ValueError as error:
        return SnowOutcome(None, None, labels, error=str(error))

    discharge = None
    if snow.discharge:
        discharge = frame[snow.discharge].loc[request.display_start : request.display_end]
        result.frame[snow.discharge] = discharge
        result.metadata["discharge_column"] = snow.discharge
    result.metadata["series"] = {spec.alias: spec.series_id for spec in specs}
    return SnowOutcome(result, discharge, labels, notices=notices + result.warnings)
