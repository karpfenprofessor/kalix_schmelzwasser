"""HTTP access to SMHI Open Data with timeouts and retries for transient failures."""

from __future__ import annotations

import time
from collections.abc import Callable

import httpx

from kalix import __version__
from kalix.providers.base import ProviderError, SeriesNotFoundError

USER_AGENT = f"kalix-smelt-predictor/{__version__} (local research application)"
RETRY_STATUS = {429, 500, 502, 503, 504}


class SmhiClient:
    def __init__(
        self,
        http: httpx.Client | None = None,
        *,
        timeout: float = 60.0,
        retries: int = 3,
        backoff_seconds: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._http = http or httpx.Client(
            timeout=timeout, headers={"User-Agent": USER_AGENT}, follow_redirects=True
        )
        self._retries = retries
        self._backoff = backoff_seconds
        self._sleep = sleep

    def get(self, url: str, params: dict[str, str] | None = None) -> httpx.Response:
        """GET ``url``; 404 raises SeriesNotFoundError, other failures ProviderError."""
        return self._request("GET", url, params=params)

    def post(self, url: str, data: dict[str, str]) -> httpx.Response:
        """POST form ``data`` (for filters too long for a URL); errors as for ``get``."""
        return self._request("POST", url, data=data)

    def _request(self, method: str, url: str, **kwargs) -> httpx.Response:
        last_error: Exception | None = None
        for attempt in range(self._retries + 1):
            if attempt:
                self._sleep(self._backoff * 2 ** (attempt - 1))
            try:
                response = self._http.request(method, url, **kwargs)
            except httpx.TransportError as error:  # timeouts, connection errors
                last_error = error
                continue
            if response.status_code == 404:
                raise SeriesNotFoundError(f"SMHI has no data at {url} (HTTP 404).")
            if response.status_code in RETRY_STATUS:
                last_error = ProviderError(f"HTTP {response.status_code} from {url}")
                continue
            if response.is_error:
                raise ProviderError(f"HTTP {response.status_code} from {url}")
            if not response.content.strip():
                raise ProviderError(f"Empty response from {url}")
            return response
        raise ProviderError(f"SMHI request failed after retries: {url} ({last_error})")

    def close(self) -> None:
        self._http.close()
