"""SMHI Open Data provider (metobs weather observations and hydroobs discharge)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime

from kalix.core.models import SeriesMeta, SeriesSpec, Station, parameter_info
from kalix.providers.base import (
    FetchMode,
    ParsedBatch,
    ProviderError,
    RawPayload,
)
from kalix.providers.smhi.catalog import (
    PARAMETERS,
    PERIOD_PRIORITY,
    data_url,
    quality_class,
    smhi_parameter,
    station_description_url,
    station_list_url,
)
from kalix.providers.smhi.client import SmhiClient
from kalix.providers.smhi.parser import (
    parse_smhi_csv,
    station_details_from_api,
    station_from_preamble,
)


class SmhiProvider:
    name = "smhi"

    def __init__(
        self,
        client: SmhiClient | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._client = client
        self._clock = clock

    @property
    def client(self) -> SmhiClient:
        if self._client is None:
            self._client = SmhiClient()
        return self._client

    def describe_series(self, spec: SeriesSpec) -> SeriesMeta:
        parameter = smhi_parameter(spec.parameter)
        return SeriesMeta(
            unit=parameter_info(spec.parameter).unit,
            time_convention=parameter.time_convention,
            source_parameter=f"{parameter.api}/{parameter.parameter_id}",
            description=parameter.source_column,
        )

    def list_stations(self, parameter: str) -> list[Station]:
        smhi = smhi_parameter(parameter)
        response = self.client.get(station_list_url(smhi))
        try:
            entries = response.json()["station"]
        except (ValueError, KeyError) as error:
            raise ProviderError("Unexpected SMHI station list format.") from error
        stations = []
        for entry in entries:
            station_id = str(entry.get("key") or entry.get("id"))
            stations.append(
                Station(
                    provider=self.name,
                    station_id=station_id,
                    name=entry.get("name") or entry.get("title", station_id),
                    latitude=entry.get("latitude"),
                    longitude=entry.get("longitude"),
                    elevation_m=entry.get("height"),
                    raw={"active": entry.get("active")},
                )
            )
        return stations

    def fetch_station(self, spec: SeriesSpec) -> Station:
        """Station description (owner, network, activity, catchment) for ``spec``'s station.

        Raises SeriesNotFoundError when SMHI has no description for the station.
        """
        parameter = smhi_parameter(spec.parameter)
        url = station_description_url(parameter, spec.station_id)
        response = self.client.get(url)
        try:
            payload = response.json()
        except ValueError as error:
            raise ProviderError(f"Invalid JSON from {url}") from error
        return station_details_from_api(payload, self.name, parameter.api)

    def fetch(self, spec: SeriesSpec, mode: FetchMode) -> list[RawPayload]:
        parameter = smhi_parameter(spec.parameter)
        periods = (
            parameter.full_periods if mode is FetchMode.FULL else parameter.incremental_periods
        )
        payloads = []
        for period in sorted(periods, key=PERIOD_PRIORITY.__getitem__):
            url = data_url(parameter, spec.station_id, period)
            response = self.client.get(url)
            payloads.append(
                RawPayload(
                    url=url,
                    content=response.content,
                    content_type=response.headers.get("content-type", "text/csv"),
                    period=period,
                    priority=PERIOD_PRIORITY[period],
                    fetched_at=self._clock(),
                )
            )
        return payloads

    def parse(self, payload: RawPayload, spec: SeriesSpec) -> ParsedBatch:
        parameter = smhi_parameter(spec.parameter)
        parsed = parse_smhi_csv(payload.content, parameter.source_column)
        observations = parsed.observations.copy()
        observations["quality_class"] = [
            quality_class(parameter.api, code).value for code in observations["quality_raw"]
        ]
        station = station_from_preamble(parsed, self.name)
        if station and station.station_id and station.station_id != spec.station_id:
            raise ProviderError(
                f"Payload is for station {station.station_id}, expected {spec.station_id}."
            )
        return ParsedBatch(observations=observations, station=station, notes=parsed.notes)


SUPPORTED_PARAMETERS = tuple(PARAMETERS)
