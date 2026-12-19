"""Provider interface: fetch raw payloads, then parse them into the shared observation schema.

Fetching and parsing are separate so that raw payloads can be archived before
parsing and re-parsed later without network access.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Protocol, runtime_checkable

import pandas as pd

from kalix.core.models import Catchment, SeriesMeta, SeriesSpec, Station


class FetchMode(StrEnum):
    FULL = "full"  # complete history, including quality-controlled archives
    INCREMENTAL = "incremental"  # only recent data


class ProviderError(RuntimeError):
    """A provider request or payload failed (network, HTTP status, or format)."""


class SeriesNotFoundError(ProviderError):
    """The provider has no data for the requested station/parameter/period."""


@dataclass(frozen=True)
class RawPayload:
    """Bytes exactly as received, plus where they came from.

    ``priority`` ranks overlapping deliveries: a later payload only replaces a
    stored observation when its priority is at least as high (e.g. a corrected
    archive outranks preliminary recent data).
    """

    url: str
    content: bytes
    content_type: str
    period: str
    priority: int
    fetched_at: datetime
    suffix: str = ".csv"


@dataclass
class ParsedBatch:
    observations: pd.DataFrame  # OBSERVATION_COLUMNS
    station: Station | None = None
    notes: list[str] = field(default_factory=list)


@dataclass
class CatchmentResult:
    """A station's catchment geometry plus the raw geometry response for archiving."""

    catchment: Catchment
    raw: bytes
    notes: list[str] = field(default_factory=list)


@runtime_checkable
class DataProvider(Protocol):
    """Required methods below. Providers may also offer ``fetch_station(spec) -> Station``
    (station description: owner, network, catchment); sync calls it when present and
    treats a failure as a note, not as a failed series. They may also offer
    ``fetch_catchment(station_id, catchment_number, area_km2) -> CatchmentResult | None``
    (upstream catchment outline, display only); ``None`` means no matching catchment.
    """

    name: str

    def describe_series(self, spec: SeriesSpec) -> SeriesMeta:
        """Static description of the series (unit, time convention); no network access."""
        ...

    def list_stations(self, parameter: str) -> list[Station]:
        """All stations offering a canonical parameter."""
        ...

    def fetch(self, spec: SeriesSpec, mode: FetchMode) -> list[RawPayload]:
        """Download the payloads needed for ``mode``, lowest priority first."""
        ...

    def parse(self, payload: RawPayload, spec: SeriesSpec) -> ParsedBatch:
        """Convert one payload into observations without network access."""
        ...


ProviderFactory = Callable[[], DataProvider]
_REGISTRY: dict[str, ProviderFactory] = {}


def register_provider(name: str, factory: ProviderFactory) -> None:
    _REGISTRY[name] = factory


def available_providers() -> list[str]:
    return sorted(_REGISTRY)


def create_provider(name: str) -> DataProvider:
    try:
        factory = _REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"Unknown provider {name!r}; available: {', '.join(available_providers())}."
        ) from None
    return factory()
