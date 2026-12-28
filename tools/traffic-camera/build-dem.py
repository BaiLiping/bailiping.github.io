"""Resample USGS 3DEP 1 arc-second GeoTIFFs into Web Mercator Terrarium XYZ tiles."""

import argparse
import math
from pathlib import Path
import warnings

import numpy as np
import rasterio
from rasterio.errors import NotGeoreferencedWarning
from scipy.ndimage import map_coordinates

# West, south, east, north in degrees. Keep in sync with scene-style.mjs.
COVERAGE = (-122.78, 37.12, -119.14, 39.865)
TILE = 256


def load_sources(directory):
    grid = np.empty((14400, 21600), dtype=np.float32)
    for i, north in enumerate((41, 40, 39, 38)):
        for j, west in enumerate((124, 123, 122, 121, 120, 119)):
            name = f"n{north}w{west}"
            source = directory / f"USGS_1_{name}.tif"
            if not source.exists():
                source = directory / f"{name}.tif"
            with rasterio.open(source) as dataset:
                # The USGS tiles have two or six overlap pixels on each side.
                pad = (dataset.width - 3600) // 2
                if (dataset.width != dataset.height or pad not in (2, 6)
                        or not np.allclose(dataset.res, [1/3600, 1/3600])
                        or not np.allclose(dataset.xy(pad, pad), [-west+1/7200, north-1/7200],
                                           atol=1e-6, rtol=0)):
                    raise ValueError(f"Unexpected grid in {source}")
                grid[i*3600:(i+1)*3600, j*3600:(j+1)*3600] = dataset.read(1)[pad:-pad, pad:-pad]
    # The Bay Area tile contains surveyed land down to -103 m near San Rafael.
    if not np.isfinite(grid).all() or grid.min() < -120 or grid.max() > 5000:
        raise ValueError("Check source coverage and units. Expected terrain heights in meters.")
    return grid


def xyz(lon, lat, zoom):
    scale = 2 ** zoom
    return (math.floor((lon+180) / 360 * scale),
            math.floor((1-math.asinh(math.tan(math.radians(lat)))/math.pi) * scale/2))


def encode(grid, zoom, x, y):
    # Average multiple bilinear samples across each pixel at lower zooms.
    sub = min(6, 2 ** (12-zoom))
    pos = (np.arange(TILE*sub) + .5) / (TILE*sub)
    longitude = (x + pos) * 360 / (2 ** zoom) - 180
    latitude = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2*(y+pos)/(2 ** zoom)))))
    cols = (124 + longitude)*3600 - .5
    rows = (41 - latitude)*3600 - .5
    # Coarse edge tiles include margins outside the source mosaic.
    samples = map_coordinates(grid, np.meshgrid(rows, cols, indexing="ij"), order=1, mode="nearest")
    meters = samples.reshape(TILE, sub, TILE, sub).mean(axis=(1,3))
    # Terrarium = R * 256 + G + B / 256 - 32768. Retain whole meters.
    level = (np.rint(meters) + 32768).astype(np.uint16)
    return np.stack((level >> 8, level & 255, np.zeros_like(level))).astype(np.uint8)


def build(directory, output):
    grid = load_sources(directory)
    west, south, east, north = COVERAGE
    for zoom in range(6, 12):
        x0, y0 = xyz(west, north, zoom)
        x1, y1 = xyz(east, south, zoom)
        for x in range(x0, x1+1):
            folder = output / str(zoom) / str(x)
            folder.mkdir(parents=True, exist_ok=True)
            for y in range(y0, y1+1):
                pixels = encode(grid, zoom, x, y)
                with rasterio.open(folder / f"{y}.png", "w", driver="PNG", width=TILE,
                                   height=TILE, count=3, dtype="uint8", zlevel=7) as tile:
                    tile.write(pixels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "dem")
    args = parser.parse_args()
    # Geographic registration is implicit in the XYZ filenames.
    warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)
    build(args.sources, args.output)
