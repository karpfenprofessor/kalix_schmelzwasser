import httpx
import pytest
from conftest import fixture_bytes

from kalix.core.models import SeriesSpec
from kalix.providers import FetchMode, ProviderError, SeriesNotFoundError, create_provider
from kalix.providers.smhi.catalog import data_url, smhi_parameter
from kalix.providers.smhi.client import SmhiClient

TARFALA = SeriesSpec("smhi", "178970", "air_temperature_daily_mean", "t")
KAALAS = SeriesSpec("smhi", "1456", "discharge_daily_mean", "q")


def test_urls_follow_smhi_open_data_layout():
    assert data_url(smhi_parameter("precipitation_daily_sum"), "179960", "latest-months") == (
        "https://opendata-download-metobs.smhi.se/api/version/1.0/parameter/5/station/179960"
        "/period/latest-months/data.csv"
    )
    assert data_url(smhi_parameter("discharge_daily_mean"), "1456", "corrected-archive").startswith(
        "https://opendata-download-hydroobs.smhi.se/api/version/1.0/parameter/1/station/1456/"
    )


def test_registry_creates_smhi_provider():
    assert create_provider("smhi").name == "smhi"
    with pytest.raises(ValueError, match="Unknown provider"):
        create_provider("nope")


def test_full_fetch_orders_payloads_by_priority(smhi, routes):
    routes["178970/period/corrected-archive/data.csv"] = b"archive"
    routes["178970/period/latest-months/data.csv"] = b"recent"
    payloads = smhi.fetch(TARFALA, FetchMode.FULL)
    assert [p.period for p in payloads] == ["latest-months", "corrected-archive"]
    assert [p.priority for p in payloads] == [10, 20]
    assert payloads[1].content == b"archive"


def test_incremental_fetch_uses_recent_period_and_hydro_archive(smhi, routes):
    routes["latest-months/data.csv"] = b"recent"
    routes["1456/period/corrected-archive/data.csv"] = b"hydro"
    assert [p.period for p in smhi.fetch(TARFALA, FetchMode.INCREMENTAL)] == ["latest-months"]
    assert [p.period for p in smhi.fetch(KAALAS, FetchMode.INCREMENTAL)] == ["corrected-archive"]


def test_describe_series_is_static(smhi, routes):
    meta = smhi.describe_series(KAALAS)
    assert meta.unit == "m³/s" and meta.source_parameter == "hydroobs/1"
    assert routes.calls == []


def _client(handler):
    return SmhiClient(httpx.Client(transport=httpx.MockTransport(handler)), sleep=lambda _: None)


def test_client_raises_not_found_for_404():
    client = _client(lambda request: httpx.Response(404))
    with pytest.raises(SeriesNotFoundError):
        client.get("https://example.org/x")


def test_client_retries_transient_errors_then_succeeds():
    attempts = []

    def handler(request):
        attempts.append(1)
        if len(attempts) == 1:
            raise httpx.ConnectTimeout("slow")
        if len(attempts) == 2:
            return httpx.Response(503)
        return httpx.Response(200, content=b"ok")

    assert _client(handler).get("https://example.org/x").content == b"ok"
    assert len(attempts) == 3


def test_client_gives_up_after_retries_and_rejects_empty_body():
    with pytest.raises(ProviderError, match="after retries"):
        _client(lambda request: httpx.Response(500)).get("https://example.org/x")
    with pytest.raises(ProviderError, match="Empty response"):
        _client(lambda request: httpx.Response(200, content=b"  ")).get("https://example.org/x")
    with pytest.raises(ProviderError, match="HTTP 403"):
        _client(lambda request: httpx.Response(403)).get("https://example.org/x")


def test_list_stations_parses_station_index(smhi, routes):
    routes["parameter/2.json"] = (
        b'{"station": [{"key": "178970", "name": "Tarfala A", "latitude": 67.9, '
        b'"longitude": 18.6, "height": 1143.6, "active": true}]}'
    )
    stations = smhi.list_stations("air_temperature_daily_mean")
    assert stations[0].station_id == "178970" and stations[0].name == "Tarfala A"


def test_fetch_station_returns_description(smhi, routes):
    routes["2/station/178970.json"] = fixture_bytes("station_metobs_tarfala_temperature.json")
    station = smhi.fetch_station(TARFALA)
    assert station.owner == "SMHI" and station.network == "CORE"
    assert "parameter/2/station/178970.json" in routes.calls[-1]


def test_fetch_station_missing_raises_not_found(smhi, routes):
    with pytest.raises(SeriesNotFoundError):
        smhi.fetch_station(KAALAS)
