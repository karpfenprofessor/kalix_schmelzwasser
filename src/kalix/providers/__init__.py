"""Data providers. Importing this package registers the built-in providers."""

from kalix.providers.base import (
    DataProvider,
    FetchMode,
    ParsedBatch,
    ProviderError,
    RawPayload,
    SeriesNotFoundError,
    available_providers,
    create_provider,
    register_provider,
)
from kalix.providers.smhi import SmhiProvider

register_provider(SmhiProvider.name, SmhiProvider)

__all__ = [
    "DataProvider",
    "FetchMode",
    "ParsedBatch",
    "ProviderError",
    "RawPayload",
    "SeriesNotFoundError",
    "SmhiProvider",
    "available_providers",
    "create_provider",
    "register_provider",
]
