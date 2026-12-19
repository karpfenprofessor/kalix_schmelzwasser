"""Copernicus GLO-30 DEM (30 m, global) as Cloud-Optimized GeoTIFF tiles on AWS Open Data.

Tiles are 1°×1° and named after their south-west corner. Only the window covering the
requested bounding box is read (HTTP range requests), then written as one small GeoTIFF so
that the exact input of the elevation statistics can be archived and re-used offline.
No store or UI code here; ``opener`` is injectable for tests.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass

import numpy as np
import rasterio
from rasterio.errors import RasterioError
from rasterio.io import MemoryFile
from rasterio.merge import merge
from rasterio.transform import Affine

from kalix.providers.base import ProviderError

DEM_BASE = "https://copernicus-dem-30m.s3.amazonaws.com"
SOURCE = (
    "Copernicus GLO-30 DEM (© DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018)"
)
NODATA = -9999.0
MAX_TILES = 12  # guards against a wrong bounding box downloading half a continent

Bounds = tuple[float, float, float, float]  # west, south, east, north (degrees)


@dataclass(frozen=True)
class DemWindow:
    """Elevations (m a.s.l., NaN = void) on a regular lon/lat grid, plus the archived bytes."""

    elevation: np.ndarray  # 2D float32
    transform: Affine
    raw: bytes  # single-band GeoTIFF with exactly this content
    source: str = SOURCE


def tile_name(south: int, west: int) -> str:
    ns = f"N{abs(south):02d}" if south >= 0 else f"S{abs(south):02d}"
    ew = f"E{abs(west):03d}" if west >= 0 else f"W{abs(west):03d}"
    return f"Copernicus_DSM_COG_10_{ns}_00_{ew}_00_DEM"


def tile_url(south: int, west: int) -> str:
    name = tile_name(south, west)
    return f"{DEM_BASE}/{name}/{name}.tif"


def tiles_for_bounds(bounds: Bounds) -> list[tuple[int, int]]:
    """(south, west) integer corners of every 1° tile that intersects ``bounds``."""
    west, south, east, north = bounds
    if not (west < east and south < north):
        raise ValueError(f"Invalid bounds {bounds}.")
    return [
        (lat, lon)
        for lat in range(math.floor(south), math.ceil(north))
        for lon in range(math.floor(west), math.ceil(east))
    ]


def _encode(elevation: np.ndarray, transform: Affine) -> bytes:
    with MemoryFile() as memory:
        with memory.open(
            driver="GTiff",
            height=elevation.shape[0],
            width=elevation.shape[1],
            count=1,
            dtype="float32",
            crs="EPSG:4326",
            transform=transform,
            nodata=NODATA,
            compress="deflate",
        ) as target:
            target.write(np.where(np.isnan(elevation), NODATA, elevation).astype("float32"), 1)
        return memory.read()


def decode_window(raw: bytes) -> tuple[np.ndarray, Affine]:
    """Inverse of the archived GeoTIFF: elevations with NaN for void cells and the transform."""
    with MemoryFile(raw) as memory, memory.open() as source:
        data = source.read(1).astype("float32")
        nodata = source.nodata
        transform = source.transform
    if nodata is not None:
        data[data == np.float32(nodata)] = np.nan
    return data, transform


def fetch_dem_window(bounds: Bounds, opener: Callable = rasterio.open) -> DemWindow:
    """Read the DEM inside ``bounds`` (west, south, east, north) from the GLO-30 tiles."""
    tiles = tiles_for_bounds(bounds)
    if len(tiles) > MAX_TILES:
        raise ProviderError(
            f"Bounding box {bounds} needs {len(tiles)} DEM tiles (limit {MAX_TILES})."
        )
    try:
        with ExitStack() as stack:
            datasets = []
            for south, west in tiles:
                url = tile_url(south, west)
                try:
                    datasets.append(stack.enter_context(opener(url)))
                except RasterioError as error:
                    raise ProviderError(f"DEM tile {url} is not readable: {error}") from error
            mosaic, transform = merge(datasets, bounds=bounds, nodata=NODATA, dtype="float32")
    except RasterioError as error:
        raise ProviderError(f"Reading the DEM failed: {error}") from error
    elevation = mosaic[0].astype("float32")
    elevation[elevation == np.float32(NODATA)] = np.nan
    if elevation.size == 0 or np.isnan(elevation).all():
        raise ProviderError(f"The DEM has no data inside {bounds}.")
    return DemWindow(elevation, transform, _encode(elevation, transform))
