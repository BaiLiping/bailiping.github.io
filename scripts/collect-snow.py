"""Check NASA GIBS for newly available daily VIIRS and MODIS snow observations."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import sys
import time
from urllib.request import Request, urlopen

from PIL import Image, ImageChops

OUTPUT = Path(__file__).resolve().parents[1] / 'tools/traffic-camera/api/snow'
GIBS = 'https://gibs.earthdata.nasa.gov'
SNOW = 'VIIRS_NOAA21_NDSI_Snow_Cover'
LAYERS = (SNOW, 'VIIRS_NOAA20_NDSI_Snow_Cover', 'MODIS_Aqua_NDSI_Snow_Cover')
# Whole Web Mercator XYZ tiles at the native GIBS Level8 zoom.
ZOOM, TILE = 8, 256
LEFT, TOP, COLS, ROWS = 40, 96, 4, 4
SIZE = (TILE * COLS, TILE * ROWS)
WATER, UNKNOWN = 237, 255
USER_AGENT = 'TrafficCamera/1.0 (+https://bailiping.com/tools/traffic-camera/)'


class AwaitingData(ValueError):
    """GIBS lists this date, but has not populated its regional tiles yet."""


def fetch(url):
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={'User-Agent': USER_AGENT}), timeout=25) as response:
                return response.read()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def snow_url(day, x, y, layer=SNOW):
    return (f'{GIBS}/wmts/epsg3857/best/{layer}/default/{day}/'
            f'GoogleMapsCompatible_Level{ZOOM}/{ZOOM}/{y}/{x}.png')


def decode_tile(data):
    # Missing readings and bare ground are both transparent in GIBS. Only
    # a real ground reading may replace an older snow observation.
    with Image.open(BytesIO(data)) as tile:
        if tile.format != 'PNG' or tile.mode != 'P' or tile.size != (TILE, TILE):
            raise ValueError('Unexpected NASA snow tile format')
        palette = tile.getpalette()
        alpha = tile.info.get('transparency')
        # A not-yet-published tile can return HTTP 200 and a transparent black
        # palette. Its all-zero pixels must never be treated as bare ground.
        if alpha == 0 and tile.getextrema() == (0, 0) and not any(palette or []):
            raise AwaitingData('Empty GIBS tile')
        if not isinstance(alpha, bytes) or len(alpha) < 101 or len(palette or []) != 768:
            raise ValueError('Missing snow observations or palette')
        colors = [tuple(palette[i:i+3]) for i in range(0, len(palette), 3)]
        if (colors[0] != (0, 255, 0) or colors[1] != (240, 240, 128)
                or colors[100] != (255, 0, 0) or alpha[0] != 0
                or any(a != 255 for a in alpha[1:101])):
            raise ValueError('Unrecognized GIBS NDSI scale')
        water = {(0, 0, 255), (35, 35, 117)}
        lookup = bytes(i if i <= 100 else WATER if rgb in water else UNKNOWN
                       for i, rgb in enumerate(colors))
        return Image.frombytes('L', tile.size, tile.tobytes().translate(lookup))


def observation(day, get=fetch, layer=SNOW):
    grid = Image.new('L', SIZE, UNKNOWN)
    coords = [(x,y) for x in range(COLS) for y in range(ROWS)]

    def tile(xy):
        x,y = xy
        return decode_tile(get(snow_url(day, LEFT+x, TOP+y, layer)))

    # Check the tile containing Tahoe before requesting the other 15.
    probe = (2,1)
    grid.paste(tile(probe), (TILE*probe[0],TILE*probe[1]))
    coords.remove(probe)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for (x,y), data in zip(coords, pool.map(tile, coords)):
            grid.paste(data, (TILE*x,TILE*y))
    counts = grid.histogram()
    if counts[UNKNOWN] == grid.width * grid.height:
        raise ValueError('No coverage')
    out = BytesIO()
    grid.save(out, format='PNG')
    return out.getvalue(), sum(counts[:101])


def daily_observation(day, read=observation):
    """Only add same-date land readings where the preferred satellite saw nothing."""
    combined = None
    sources = []
    waiting = 0
    for layer in LAYERS:
        try:
            data, _ = read(day, layer=layer)
            with Image.open(BytesIO(data)) as img:
                grid = img.copy()
        except AwaitingData:
            waiting += 1
            continue
        except (OSError, ValueError) as exc:
            print(f'::warning::{day} {layer} unavailable ({exc})', file=sys.stderr)
            continue
        if combined is None:
            combined = grid
        else:
            # A zero is observed bare ground. Do not overwrite that or water.
            missing = combined.point(lambda x: 255 if x == UNKNOWN else 0)
            clear = grid.point(lambda x: 255 if x <= 100 else 0)
            mask = ImageChops.multiply(missing, clear)
            if not mask.getbbox():
                continue
            combined.paste(grid, mask=mask)
        sources.append(layer)
        if not combined.histogram()[UNKNOWN]:
            break
    if waiting == len(LAYERS):
        raise AwaitingData('Waiting for regional observations')
    if combined is None:
        raise ValueError('No complete satellite grid for this date')
    out = BytesIO()
    combined.save(out, format='PNG')
    return out.getvalue(), sum(combined.histogram()[:101]), sources


def collect(output=OUTPUT, today=None, read=daily_observation, refresh_week=False):
    today = today or datetime.now(timezone.utc).date()
    index = output / 'latest.json'
    previous = json.loads(index.read_text()) if index.exists() else {}
    records = {entry['date']: entry for entry in previous.get('days', [])}
    files = {}
    warnings = []
    for offset in range(8):
        if offset == 7 and records.get(today.isoformat(), {}).get('observedLandPixels', 0) > 0:
            break
        day = (today - timedelta(days=offset)).isoformat()
        # Revisit both sides of UTC midnight as late passes arrive. Backfill
        # missing days, or recheck the full rolling window on a manual run.
        saved = records.get(day)
        if (not refresh_week and offset > 1 and saved and saved['observedLandPixels'] > 0
                and (output / saved['snow']).is_file()):
            continue
        try:
            mask, observed, sources = read(day)
        except AwaitingData:
            print(f'{day} · waiting for NASA coverage', flush=True)
            continue
        except (ValueError, OSError) as exc:
            warnings.append(f'{day} unavailable ({exc})')
            continue
        if saved and (output / saved['snow']).is_file() and observed < saved['observedLandPixels']:
            print(f'{day} · fewer readings, keeping better coverage')
            continue
        name = f'{day}-{sha256(mask).hexdigest()[:12]}.png'
        files[name] = mask
        records[day] = {'date': day, 'observedLandPixels': observed, 'snow': name, 'layers': sources}
        print(f'{day} · {observed:,} observed land pixels', flush=True)
    for notice in warnings:
        print(f'::warning::{notice}',file=sys.stderr)
    if not files:
        if previous and not warnings and all((output / r['snow']).is_file() for r in records.values()):
            print('No new observations yet. Keeping the published snow data.')
            return previous
        raise RuntimeError('No complete NASA images. Kept the published snow API.')
    ordered = [records[k] for k in sorted(records, reverse=True)]
    latest = next((r for r in ordered if r['observedLandPixels'] > 0),None)
    if latest is None:
        raise RuntimeError('No unobscured land observations. Kept the previous API.')
    # Keep one extra week for comparison, plus the last usable day if necessary.
    days = ordered[:14]
    if latest not in days:
        days.append(latest)
    for day in days:
        day.setdefault('layers', [SNOW])
    layers = [layer for layer in LAYERS if any(layer in day['layers'] for day in days)]
    manifest = {
        'version': 2, 'checked': today.isoformat(), 'latest': latest['date'],
        'provider': 'NASA GIBS · VIIRS and MODIS', 'layers': layers,
        'projection': 'EPSG:3857', 'zoom': ZOOM, 'tileSize': TILE,
        'originTile': [LEFT,TOP], 'size': list(SIZE),
        'codes': {'0': 'no snow detected', '1-100': 'snow detected (scaled NDSI)',
                  '237': 'water', '255': 'no observation'},
        'days': days,
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, blob in files.items():
        (output/name).write_bytes(blob)
    keep = {entry['snow'] for entry in days}
    if any(not (output/name).is_file() for name in keep):
        raise RuntimeError('Incomplete data files. Stopping before manifest replacement.')
    temp = index.with_suffix('.tmp')
    temp.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    temp.replace(index)
    for old in output.iterdir():
        if old.name not in keep and re.fullmatch(r'\d{4}-\d{2}-\d{2}-[0-9a-f]{12}\.png',old.name):
            old.unlink()
    print(f"Latest land observation {latest['date']} · {len(days)} dates available.")
    return manifest


def verify_live(output=OUTPUT, get=fetch):
    base = 'https://bailiping.com/tools/traffic-camera/api/snow/'
    index = (output / 'latest.json').read_bytes()
    if get(f'{base}latest.json?check={time.time_ns()}') != index:
        return False
    for day in json.loads(index)['days']:
        name = day['snow']
        if get(base + name) != (output/name).read_bytes():
            return False
    return True


if __name__ == '__main__':
    if sys.argv[1:] == ['--verify-live']:
        sys.exit(0 if verify_live() else 1)
    collect(refresh_week='--refresh-week' in sys.argv[1:])
