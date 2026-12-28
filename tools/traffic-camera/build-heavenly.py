"""Generate Heavenly ski profiles from an Overpass extract and USGS 3DEP.

See README.md for the source query, attribution and review process. This
snapshot contains paths and terrain estimates only. Never infer opening status.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from pyproj import Geod
import rasterio
from scipy.ndimage import map_coordinates

HERE = Path(__file__).parent
EARTH = Geod(ellps='WGS84')
# Reviewed against Heavenly's 2026–27 winter map. Keep unsignposted shortcuts,
# tubing, ambiguous park links and unmapped sections out of the trail picker.
SKIP = {
    313466254, 313466505, 313466559, 313466579, 313466654, 313466743,
    1382406256, 1382406259, 1386306542, 1386306545, 1386306554,
    1389656302, 1389656308, 1389656310, 1389656313, 1389656314,
    1390253280, 1575986156, 1575986157,
}
NAMES = {
    313466490: '49er', 313466516: 'Boundary Chutes',
    313466520: 'Stein’s Way', 313466524: 'Cloud Nine',
    313466560: 'Sky Express Line', 313466571: 'Groove Trail',
    313466572: 'Groove Terrain Park', 313466676: 'Lakeview Terrain Park',
    1389656300: 'Ski Way Glades', 1389656301: 'Ski Way Glades',
    1389656305: "Bob’s Boulevard",
}
# Use the resort's rating for clear matches. For a continuous path with
# different ratings along it, retain the more demanding rating.
GRADES = {1382406255: 'intermediate', 1386306540: 'expert', 1386306541: 'expert',
          313466631: 'expert'}
LIFTS = {'chair_lift','gondola','cable_car','rope_tow'}
CARPETS = {258139827: 'Boulder Carpet', 1575986158: 'The Meadow Carpet'}


def sample(points, terrain, transform):
    # Distance along the horizontal alignment. Heights represent the ground,
    # including under lifts. Keep both endpoints and space samples evenly.
    lng,lat = np.array(points).T
    lengths = EARTH.inv(lng[:-1],lat[:-1],lng[1:],lat[1:])[2]
    d = np.r_[0,np.cumsum(lengths)]
    at = np.linspace(0,d[-1],max(3,round(d[-1]/12)+1))
    x,y = np.interp(at,d,lng),np.interp(at,d,lat)
    col,row = (~transform)*(x,y)
    z = map_coordinates(terrain,[row-.5,col-.5],order=1,mode='constant',cval=-1)
    if not (np.all(np.isfinite(z)) and np.min(z)>1800 and np.max(z)<3200):
        raise ValueError('Check track bounds and terrain source')
    samples = [[round(float(a),6),round(float(b),6),int(h)]
               for a,b,h in zip(y,x,np.round(z/3.048)*10)]
    return round(d[-1]/1609.344,4), samples


def build(extract, dem, output):
    raw = json.loads(extract.read_text())
    ways = {e['id']:e for e in raw['elements'] if e['type']=='way'}
    boundary = next(e for e in raw['elements'] if e['id']==12152028)
    if boundary['tags']['name']!='Heavenly Mountain Resort':
        raise ValueError('Expected the Heavenly winter sports area')
    with rasterio.open(dem) as src:
        terrain = src.read(1)
        transform = src.transform
    paths = []
    for key,way in sorted(ways.items()):
        tags = way['tags']
        name = NAMES.get(key) or CARPETS.get(key) or tags.get('name')
        if not name or key in SKIP:
            continue
        if tags.get('aerialway') in LIFTS or key in CARPETS:
            grade = 'lift'
        elif tags.get('piste:type')=='snow_park':
            grade = 'park'
        elif tags.get('piste:type')=='downhill':
            grade = GRADES.get(key,tags.get('piste:difficulty'))
            if grade not in ('easy','intermediate','advanced','expert'):
                raise ValueError(f'Check rating on OSM way {key}')
        else:
            continue
        if key == 313466496:
            continue  # lower portion of Tamarack Return, joined below
        ids = [key]
        geometry = way['geometry']
        if key == 1134266922:
            lower = ways[313466496]
            if way['nodes'][-1] != lower['nodes'][0]:
                raise ValueError('Tamarack Return segments no longer touch')
            geometry = geometry+lower['geometry'][1:]
            ids.append(lower['id'])
        miles,samples = sample([(p['lon'],p['lat']) for p in geometry],terrain,transform)
        paths.append(dict(ways=ids, name=name.replace("'",'’'), grade=grade, miles=miles, samples=samples))
    # Parallel mapped lines get distinct choices and independent profiles.
    counts = Counter((p['grade'],p['name']) for p in paths)
    seen = Counter()
    for path in paths:
        k = (path['grade'],path['name'])
        if counts[k]>1:
            seen[k] += 1
            path['name'] += ' · '+str(seen[k])
    paths.sort(key=lambda t:t['name'].casefold())
    print(len(paths),Counter(p['grade'] for p in paths))
    output.write_text('// © OpenStreetMap contributors (ODbL) and USGS 3DEP. See README.md.\n'
                      'export const tracks = [\n'+''.join('  '+json.dumps(p,ensure_ascii=False,
                      separators=(',',':'))+',\n' for p in paths)+'];\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('extract',type=Path)
    parser.add_argument('dem',type=Path)
    parser.add_argument('--output',type=Path,default=HERE/'heavenly-data.mjs')
    args = parser.parse_args()
    build(args.extract,args.dem,args.output)
