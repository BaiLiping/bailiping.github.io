"""Publish the last week's daily NOAA-21 VIIRS coverage for Traffic Camera."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import sys
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from PIL import Image

OUTPUT = Path(__file__).resolve().parents[1] / 'tools/traffic-camera/api/snow'
GIBS = 'https://gibs.earthdata.nasa.gov'
SNOW = 'VIIRS_NOAA21_NDSI_Snow_Cover'
COLOR = 'VIIRS_NOAA21_CorrectedReflectance_TrueColor'
# Whole Web Mercator XYZ tiles at the native GIBS Level8 zoom.
ZOOM, TILE = 8, 256
LEFT, TOP, COLS, ROWS = 41, 97, 3, 2
SIZE = (TILE * COLS, TILE * ROWS)
COLOR_SIZE = (SIZE[0] * 2, SIZE[1] * 2)
CLOUD, WATER, UNKNOWN = 250, 237, 255
USER_AGENT = 'TrafficCamera/1.0 (+https://bailiping.com/tools/traffic-camera/)'


def fetch(url):
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={'User-Agent': USER_AGENT}), timeout=25) as response:
                return response.read()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def snow_url(day, x, y):
    return (f'{GIBS}/wmts/epsg3857/best/{SNOW}/default/{day}/'
            f'GoogleMapsCompatible_Level{ZOOM}/{ZOOM}/{y}/{x}.png')


def color_url(day):
    # Request exactly the same footprint, at the true-color layer's Level9 resolution.
    half = 2 ** (ZOOM - 1)
    step = 20037508.34278925 / half
    bbox = [LEFT - half, half - TOP - ROWS, LEFT + COLS - half, half - TOP]
    params = dict(SERVICE='WMS', VERSION='1.3.0', REQUEST='GetMap', LAYERS=COLOR,
                  TIME=day, STYLES='', CRS='EPSG:3857', FORMAT='image/jpeg',
                  WIDTH=COLOR_SIZE[0], HEIGHT=COLOR_SIZE[1],
                  BBOX=','.join(str(v * step) for v in bbox))
    return f'{GIBS}/wms/epsg3857/best/wms.cgi?' + urlencode(params)


def decode_tile(data):
    # GIBS uses transparent palette entries for clouds, water AND bare ground.
    # Preserve the palette before any RGBA compositing loses that distinction.
    with Image.open(BytesIO(data)) as tile:
        if tile.format != 'PNG' or tile.mode != 'P' or tile.size != (TILE, TILE):
            raise ValueError('Unexpected NASA snow tile format')
        palette = tile.getpalette()
        alpha = tile.info.get('transparency')
        if not isinstance(alpha, bytes) or len(alpha) < 101 or len(palette or []) != 768:
            raise ValueError('Missing snow observations or palette')
        colors = [tuple(palette[i:i+3]) for i in range(0, len(palette), 3)]
        if (colors[0] != (0, 255, 0) or colors[1] != (240, 240, 128)
                or colors[100] != (255, 0, 0) or alpha[0] != 0
                or any(a != 255 for a in alpha[1:101])):
            raise ValueError('Unrecognized GIBS NDSI scale')
        flags = {(0, 191, 255): CLOUD, (0, 0, 255): WATER, (35, 35, 117): WATER}
        lookup = bytes(i if i <= 100 else flags.get(rgb, UNKNOWN)
                       for i, rgb in enumerate(colors))
        if len(lookup) != 256 or CLOUD not in lookup:
            raise ValueError('Unrecognized GIBS cloud flag')
        return Image.frombytes('L', tile.size, tile.tobytes().translate(lookup))


def validate_color(data):
    with Image.open(BytesIO(data)) as layer:
        if layer.format != 'JPEG' or layer.size != COLOR_SIZE:
            raise ValueError('Unexpected true-color image')
        layer.load()
        if all(lo == hi for lo, hi in layer.getextrema()):
            raise ValueError('Blank true-color image')


def observation(day, get=fetch):
    grid = Image.new('L', SIZE, UNKNOWN)
    coords = [(x,y) for x in range(COLS) for y in range(ROWS)]

    def tile(xy):
        x,y = xy
        return decode_tile(get(snow_url(day, LEFT+x, TOP+y)))

    with ThreadPoolExecutor(max_workers=3) as pool:
        for (x,y), data in zip(coords, pool.map(tile, coords)):
            grid.paste(data, (TILE*x,TILE*y))
    counts = grid.histogram()
    if counts[UNKNOWN] == grid.width * grid.height:
        raise ValueError('No coverage')
    out = BytesIO()
    grid.save(out, format='PNG')
    color = get(color_url(day))
    validate_color(color)
    return out.getvalue(), color, sum(counts[:101])


def collect(output=OUTPUT, today=None, read=observation):
    today = today or datetime.now(timezone.utc).date()
    index = output / 'latest.json'
    previous = json.loads(index.read_text()) if index.exists() else {}
    records = {entry['date']: entry for entry in previous.get('days', [])}
    files = {}
    warnings = []
    for offset in range(1,8):
        day = (today - timedelta(days=offset)).isoformat()
        try:
            mask, color, observed = read(day)
        except (ValueError, OSError) as exc:
            warnings.append(f'{day} unavailable ({exc})')
            continue
        entry = {'date': day, 'observedLandPixels': observed}
        for key, blob, suffix in [('snow',mask,'png'), ('trueColor',color,'jpg')]:
            name = f'{day}-{sha256(blob).hexdigest()[:12]}.{suffix}'
            files[name] = blob
            entry[key] = name
        records[day] = entry
        print(f'{day} · {observed:,} observed land pixels', flush=True)
    for notice in warnings:
        print(f'::warning::{notice}',file=sys.stderr)
    if not files:
        raise RuntimeError('No complete NASA images. Kept the published snow API.')
    ordered = [records[k] for k in sorted(records, reverse=True)]
    latest = next((r for r in ordered if r['observedLandPixels'] > 0),None)
    if latest is None:
        raise RuntimeError('No unobscured land observations. Kept the previous API.')
    # Keep one extra week for comparison, plus the last usable day if necessary.
    days = ordered[:14]
    if latest not in days:
        days.append(latest)
    manifest = {
        'version': 1, 'checked': today.isoformat(), 'latest': latest['date'],
        'provider': 'NASA GIBS · NOAA-21 VIIRS', 'layers': [SNOW, COLOR],
        'projection': 'EPSG:3857', 'zoom': ZOOM, 'tileSize': TILE,
        'originTile': [LEFT,TOP], 'size': list(SIZE),
        'codes': {'0': 'no snow detected', '1-100': 'snow detected (scaled NDSI)',
                  '237': 'water', '250': 'cloud', '255': 'no observation'},
        'days': days,
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, blob in files.items():
        (output/name).write_bytes(blob)
    keep = {entry[key] for entry in days for key in ('snow','trueColor')}
    if any(not (output/name).is_file() for name in keep):
        raise RuntimeError('Incomplete data files. Stopping before manifest replacement.')
    temp = index.with_suffix('.tmp')
    temp.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    temp.replace(index)
    for old in output.iterdir():
        if old.name not in keep and re.fullmatch(r'\d{4}-\d{2}-\d{2}-[0-9a-f]{12}\.(png|jpg)',old.name):
            old.unlink()
    print(f"Latest land observation {latest['date']} · {len(days)} dates available.")
    return manifest


def verify_live(output=OUTPUT, get=fetch):
    base = 'https://bailiping.com/tools/traffic-camera/api/snow/'
    index = (output / 'latest.json').read_bytes()
    if get(f'{base}latest.json?check={time.time_ns()}') != index:
        return False
    for day in json.loads(index)['days']:
        for name in (day['snow'], day['trueColor']):
            if get(base + name) != (output/name).read_bytes():
                return False
    return True


if __name__ == '__main__':
    if sys.argv[1:] == ['--verify-live']:
        sys.exit(0 if verify_live() else 1)
    collect()
