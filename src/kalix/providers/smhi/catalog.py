"""Mapping of canonical parameters to SMHI Open Data APIs, parameter ids, and periods."""

from __future__ import annotations

from dataclasses import dataclass

from kalix.core.models import QualityClass

METOBS_BASE = "https://opendata-download-metobs.smhi.se/api/version/1.0"
HYDROOBS_BASE = "https://opendata-download-hydroobs.smhi.se/api/version/1.0"

# Higher priority wins when deliveries overlap: the controlled archive outranks
# preliminary recent data, so fetching recent data afterwards never overwrites it.
PERIOD_PRIORITY = {"latest-day": 0, "latest-months": 10, "corrected-archive": 20}


@dataclass(frozen=True)
class SmhiParameter:
    api: str  # "metobs" or "hydroobs"
    parameter_id: int
    source_column: str  # measurement column name in the CSV header
    time_convention: str
    full_periods: tuple[str, ...]
    incremental_periods: tuple[str, ...]

    @property
    def base_url(self) -> str:
        return METOBS_BASE if self.api == "metobs" else HYDROOBS_BASE


_METOBS_PERIODS = {
    "full_periods": ("corrected-archive", "latest-months"),
    "incremental_periods": ("latest-months",),
}
# hydroobs offers no "latest-months"; its archive already runs up to yesterday.
_HYDROOBS_PERIODS = {
    "full_periods": ("corrected-archive",),
    "incremental_periods": ("corrected-archive",),
}

PARAMETERS: dict[str, SmhiParameter] = {
    "air_temperature_daily_mean": SmhiParameter(
        api="metobs",
        parameter_id=2,
        source_column="Lufttemperatur",
        time_convention="Mean over the 24 h ending 00:00 UTC; label = representative day.",
        **_METOBS_PERIODS,
    ),
    "precipitation_daily_sum": SmhiParameter(
        api="metobs",
        parameter_id=5,
        source_column="Nederbördsmängd",
        time_convention="Sum over the 24 h ending 06:00 UTC; label = representative day.",
        **_METOBS_PERIODS,
    ),
    "discharge_daily_mean": SmhiParameter(
        api="hydroobs",
        parameter_id=1,
        source_column="Vattenföring (Dygn)",
        time_convention="Daily mean; label = date in Swedish local time (no UTC window given).",
        **_HYDROOBS_PERIODS,
    ),
}

# SMHI quality codes. metobs: G = controlled and approved, Y = suspect or
# aggregated (coarsely checked). hydroobs: G = controlled, Y = coarsely checked,
# O = uncontrolled. Original codes are always stored; this is only a summary.
QUALITY_CLASSES = {
    "metobs": {"G": QualityClass.VERIFIED, "Y": QualityClass.SUSPECT},
    "hydroobs": {
        "G": QualityClass.VERIFIED,
        "Y": QualityClass.UNVERIFIED,
        "O": QualityClass.UNVERIFIED,
    },
}


def smhi_parameter(parameter: str) -> SmhiParameter:
    try:
        return PARAMETERS[parameter]
    except KeyError:
        raise ValueError(f"SMHI provider does not support parameter {parameter!r}.") from None


def quality_class(api: str, code: str | None) -> QualityClass:
    if not code:
        return QualityClass.UNKNOWN
    return QUALITY_CLASSES[api].get(code, QualityClass.UNKNOWN)


def data_url(parameter: SmhiParameter, station_id: str, period: str) -> str:
    return (
        f"{parameter.base_url}/parameter/{parameter.parameter_id}/station/{station_id}"
        f"/period/{period}/data.csv"
    )


def station_description_url(parameter: SmhiParameter, station_id: str) -> str:
    return f"{parameter.base_url}/parameter/{parameter.parameter_id}/station/{station_id}.json"


def station_list_url(parameter: SmhiParameter) -> str:
    return f"{parameter.base_url}/parameter/{parameter.parameter_id}.json"
