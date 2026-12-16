"""Live checks against SMHI Open Data. Run explicitly with: pytest -m network"""

import pytest

from kalix.core.models import SeriesSpec, validate_observations
from kalix.providers import FetchMode
from kalix.providers.smhi import SmhiProvider

pytestmark = pytest.mark.network

SERIES = [
    SeriesSpec("smhi", "178970", "air_temperature_daily_mean", "t"),
    SeriesSpec("smhi", "179960", "precipitation_daily_sum", "p"),
    SeriesSpec("smhi", "1456", "discharge_daily_mean", "q"),
]


@pytest.mark.parametrize("spec", SERIES, ids=lambda spec: spec.parameter)
def test_live_incremental_payload_parses(spec):
    provider = SmhiProvider()
    payloads = provider.fetch(spec, FetchMode.INCREMENTAL)
    assert payloads
    observations = validate_observations(provider.parse(payloads[-1], spec).observations)
    assert len(observations) > 0
