"""Degree-day snow storage model in mm water equivalent, for any number of zones.

Each zone is driven by its own daily temperature series; all zones receive the
same precipitation. Zone outputs are combined with weights afterwards. The model
omits liquid-water retention, refreezing, sublimation, glaciers, and routing;
parameters are illustrative, not calibrated.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from math import isclose, isfinite

import numpy as np
import pandas as pd

FLUXES = ("snowfall", "rain", "melt", "swe")


@dataclass(frozen=True)
class SnowParameters:
    """Phase thresholds (°C) and degree-day melt factor (mm / °C / day)."""

    degree_day_factor: float = 3.0
    snow_temperature_c: float = -1.0  # all precipitation is snow at or below
    rain_temperature_c: float = 1.0  # all precipitation is rain at or above
    melt_temperature_c: float = 0.0  # melt starts above

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if isinstance(value, bool) or not isinstance(value, int | float) or not isfinite(value):
                raise ValueError(f"{name} must be a finite number.")
        if self.degree_day_factor < 0:
            raise ValueError("degree_day_factor must be nonnegative.")
        if self.snow_temperature_c >= self.rain_temperature_c:
            raise ValueError("snow_temperature_c must be below rain_temperature_c.")


@dataclass(frozen=True)
class SnowZone:
    """A snow store driven by ``temperature_column`` with combination ``weight``."""

    name: str
    temperature_column: str
    weight: float
    initial_swe_mm: float = 0.0

    def __post_init__(self) -> None:
        if not self.name.isidentifier():
            raise ValueError(f"Zone name must be an identifier: {self.name!r}.")
        if not (isfinite(self.weight) and 0 <= self.weight <= 1):
            raise ValueError(f"Zone weight must be within [0, 1]: {self.weight}.")
        if not (isfinite(self.initial_swe_mm) and self.initial_swe_mm >= 0):
            raise ValueError("initial_swe_mm must be finite and nonnegative.")


def _check_daily_index(index: pd.Index) -> None:
    if not isinstance(index, pd.DatetimeIndex) or len(index) == 0 or index.hasnans:
        raise ValueError("Forcing requires a nonempty DatetimeIndex without NaT.")
    expected = pd.date_range(index[0], periods=len(index), freq="D")
    if not index.equals(index.normalize()) or not (index == expected).all():
        raise ValueError("Forcing dates must be unique, increasing, complete daily dates.")


def simulate_zone(
    temperature: np.ndarray,
    precipitation: np.ndarray,
    parameters: SnowParameters,
    initial_swe_mm: float = 0.0,
) -> dict[str, np.ndarray]:
    """Run one snow store. Arrays must be finite; returns daily snowfall/rain/melt/swe."""
    span = parameters.rain_temperature_c - parameters.snow_temperature_c
    snow_fraction = np.clip((parameters.rain_temperature_c - temperature) / span, 0.0, 1.0)
    snowfall = precipitation * snow_fraction
    rain = precipitation - snowfall
    potential = parameters.degree_day_factor * np.maximum(
        temperature - parameters.melt_temperature_c, 0.0
    )
    melt = np.empty_like(precipitation)
    swe = np.empty_like(precipitation)
    storage = float(initial_swe_mm)
    for day in range(len(precipitation)):
        available = storage + snowfall[day]
        melt[day] = min(available, potential[day])
        storage = available - melt[day]
        swe[day] = storage
    return {"snowfall": snowfall, "rain": rain, "melt": melt, "swe": swe}


def simulate_snow(
    forcing: pd.DataFrame,
    zones: Sequence[SnowZone],
    *,
    precipitation_column: str = "precipitation_mm",
    parameters: SnowParameters | None = None,
) -> pd.DataFrame:
    """Simulate all zones and their weighted combination.

    Returns ``{zone}_{flux}_mm`` and ``combined_{flux}_mm`` columns for fluxes
    snowfall, rain, melt (daily amounts) and swe (end-of-day storage). Missing
    or non-finite forcing and negative precipitation raise ValueError: skipping
    a day would silently corrupt all later storage.
    """
    parameters = parameters or SnowParameters()
    if not zones:
        raise ValueError("At least one snow zone is required.")
    names = [zone.name for zone in zones]
    if len(set(names)) != len(names) or "combined" in names:
        raise ValueError("Zone names must be unique and not 'combined'.")
    if not isclose(sum(zone.weight for zone in zones), 1.0, abs_tol=1e-9):
        raise ValueError("Zone weights must sum to 1.")
    _check_daily_index(forcing.index)
    columns = [precipitation_column, *(zone.temperature_column for zone in zones)]
    missing = [column for column in columns if column not in forcing.columns]
    if missing:
        raise ValueError(f"Missing forcing columns: {', '.join(missing)}.")
    try:
        data = forcing.loc[:, columns].to_numpy(dtype="float64", na_value=np.nan)
    except (TypeError, ValueError) as error:
        raise ValueError("Forcing must be numeric.") from error
    if not np.isfinite(data).all():
        raise ValueError("Forcing contains missing or non-finite values.")
    precipitation = data[:, 0]
    if (precipitation < 0).any():
        raise ValueError("Precipitation must be nonnegative.")

    output: dict[str, np.ndarray] = {}
    for position, zone in enumerate(zones, start=1):
        result = simulate_zone(data[:, position], precipitation, parameters, zone.initial_swe_mm)
        for flux in FLUXES:
            output[f"{zone.name}_{flux}_mm"] = result[flux]
    for flux in FLUXES:
        output[f"combined_{flux}_mm"] = sum(
            zone.weight * output[f"{zone.name}_{flux}_mm"] for zone in zones
        )
    frame = pd.DataFrame(output, index=forcing.index.copy())
    frame.attrs["snow_model"] = {
        "parameters": asdict(parameters),
        "zones": [asdict(zone) for zone in zones],
        "units": "mm water equivalent; fluxes are daily amounts, swe is end-of-day storage",
    }
    return frame
