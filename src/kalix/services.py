"""Use-case functions shared by the app and CLI: read views and run the snow model.

They combine store reads with pure analysis functions so UI callbacks stay thin.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import pandas as pd

from kalix.analysis.coverage import completeness, summarize
from kalix.analysis.forcing import ForcingGapError, build_forcing, latest_complete_start
from kalix.analysis.preparation import (
    INTERPOLATED,
    MISSING,
    OBSERVED,
    REGRESSION,
    PreparationSettings,
    gap_outcomes,
    prepare_temperature,
    source_counts,
)
from kalix.analysis.resample import resample
from kalix.analysis.snow import SnowParameters, SnowZone
from kalix.analysis.snow_scenarios import ScenarioConfig, ScenarioResult, run_scenarios
from kalix.context import AppContext
from kalix.core.models import SeriesSpec
from kalix.sync.service import SeriesReport


@dataclass(frozen=True)
class PreparationReport:
    alias: str
    donor_alias: str
    observed_days: int
    interpolated_days: int
    regression_days: int
    missing_days: int
    holdout_rmse: float | None
    holdout_bias: float | None
    holdout_pairs: int
    fits: pd.DataFrame

    def summary(self) -> str:
        error = (
            f", Holdout-RMSE {self.holdout_rmse:.2f} °C"
            if self.holdout_rmse is not None
            else ", kein Holdout-Vergleich möglich"
        )
        return (
            f"{self.alias} (Donor {self.donor_alias}): {self.observed_days} beobachtet, "
            f"{self.interpolated_days} interpoliert, {self.regression_days} regressiert, "
            f"{self.missing_days} offen{error}"
        )


def preparation_settings(context: AppContext) -> PreparationSettings | None:
    config = context.catalog.preparation
    if config is None:
        return None
    return PreparationSettings(
        max_interp_days=config.max_interp_days,
        min_overlap_days=config.min_overlap_days,
        min_r2=config.min_r2,
    )


def _daily_values(context: AppContext, spec: SeriesSpec) -> pd.Series:
    long = context.store.read_long([spec.series_id])
    index = pd.DatetimeIndex(long["label_date"], name="date")
    return pd.Series(long["value"].to_numpy(dtype="float64"), index=index)


def prepare_all(context: AppContext) -> list[PreparationReport]:
    """Recompute every configured preparation from the stored observations."""
    config, settings = context.catalog.preparation, preparation_settings(context)
    if config is None or settings is None:
        return []
    reports = []
    for target_alias, donor_alias in config.donors:
        target = context.catalog.by_alias(target_alias)
        donor = context.catalog.by_alias(donor_alias)
        result = prepare_temperature(
            _daily_values(context, target), _daily_values(context, donor), settings
        )
        counts = source_counts(result.frame["source"])
        holdout = result.holdout
        summary = {
            "observed_days": counts[OBSERVED],
            "interpolated_days": counts[INTERPOLATED],
            "regression_days": counts[REGRESSION],
            "missing_days": counts[MISSING],
            "holdout_pairs": holdout.pairs,
            "holdout_bias": holdout.bias,
            "holdout_rmse": holdout.rmse,
        }
        fits = pd.DataFrame([asdict(fit) for fit in result.fits])
        context.store.write_preparation(
            target.series_id,
            donor.series_id,
            result.frame.rename_axis("label_date").reset_index(),
            fits,
            summary,
        )
        reports.append(
            PreparationReport(
                alias=target.alias,
                donor_alias=donor.alias,
                observed_days=counts[OBSERVED],
                interpolated_days=counts[INTERPOLATED],
                regression_days=counts[REGRESSION],
                missing_days=counts[MISSING],
                holdout_rmse=holdout.rmse,
                holdout_bias=holdout.bias,
                holdout_pairs=holdout.pairs,
                fits=fits,
            )
        )
    return reports


def sync_and_prepare(
    context: AppContext, specs: list[SeriesSpec], *, force_full: bool = False
) -> tuple[list[SeriesReport], list[PreparationReport]]:
    """Sync the given series, then rebuild the preparation from the stored data."""
    reports = context.sync.sync(specs, force_full=force_full)
    return reports, prepare_all(context)


def preparation_source(context: AppContext, alias: str) -> pd.Series:
    """Daily source label (observed / interpolated / regression / missing) over the span."""
    spec = context.catalog.by_alias(alias)
    prepared = context.store.read_prepared([spec.series_id])
    if prepared.empty:
        return pd.Series(dtype=object, index=pd.DatetimeIndex([], name="date"))
    index = pd.DatetimeIndex(prepared["label_date"], name="date")
    calendar = pd.date_range(index.min(), index.max(), freq="D", name="date")
    source = pd.Series(prepared["source"].to_numpy(), index=index)
    return source.reindex(calendar).fillna(MISSING)


def preparation_gaps(context: AppContext, alias: str) -> pd.DataFrame:
    return gap_outcomes(preparation_source(context, alias))


def forcing_frame(
    context: AppContext,
    specs: list[SeriesSpec],
    start: str,
    end: str,
    *,
    use_prepared: bool,
) -> pd.DataFrame:
    """Store frame for the given window; prepared temperatures replace raw ones if asked.

    Prepared temperature columns carry a ``<alias>_source`` label per day.
    """
    frame = context.store.read_frame(specs, start, end)
    config = context.catalog.preparation
    if not use_prepared or config is None:
        return frame
    targets = [spec for spec in specs if spec.alias in config.aliases]
    if not targets:
        return frame
    prepared = context.store.read_prepared([spec.series_id for spec in targets], start, end)
    for spec in targets:
        part = prepared.loc[prepared["series_id"] == spec.series_id].set_index("label_date")
        part = part.reindex(frame.index)
        frame[spec.alias] = part["value"].astype("float64")
        frame[f"{spec.alias}_source"] = part["source"].where(part["value"].notna(), MISSING)
    return frame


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
    use_prepared: bool = True  # temperatures from the preparation; False = raw observations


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


def _forcing_provenance(
    context: AppContext, frame: pd.DataFrame, zone_configs, request: SnowRequest
) -> dict:
    """Which source each temperature day came from over the warm-up and display window."""
    window = frame.loc[request.warmup_start : request.display_end]
    sources: dict[str, dict[str, int]] = {}
    notices: list[str] = []
    for zone in zone_configs:
        column = f"{zone.temperature}_source"
        if column not in window:
            continue
        counts = source_counts(window[column])
        sources[zone.temperature] = counts
        filled = counts[INTERPOLATED] + counts[REGRESSION]
        if filled:
            label = context.catalog.by_alias(zone.temperature).display_label
            notices.append(
                f"{label}: {counts[INTERPOLATED]} Tage interpoliert, "
                f"{counts[REGRESSION]} Tage regressiert (Warm-up bis Ende)."
            )
    return {
        "temperature_source": "prepared" if sources else "observed",
        "sources": sources,
        "notices": notices,
    }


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
    frame = forcing_frame(
        context,
        specs,
        request.warmup_start,
        request.display_end,
        use_prepared=request.use_prepared,
    )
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

    provenance = _forcing_provenance(context, frame, zone_configs, request)
    notices += provenance.pop("notices")
    result.metadata["forcing"] = provenance
    discharge = None
    if snow.discharge:
        discharge = frame[snow.discharge].loc[request.display_start : request.display_end]
        result.frame[snow.discharge] = discharge
        result.metadata["discharge_column"] = snow.discharge
    result.metadata["series"] = {spec.alias: spec.series_id for spec in specs}
    return SnowOutcome(result, discharge, labels, notices=notices + result.warnings)
