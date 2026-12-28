"""Build the static highway profiles and shared mobile coverage estimates.

Use a separate cache for each release. The browser never has to submit a
location, request a route or fetch carrier records. See README.md for sources.
"""
import argparse
import json
from pathlib import Path
import runpy
import time

import h3
import numpy as np
from pyproj import Transformer
import requests
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
import shapely

HERE = Path(__file__).parent
AGENT = {'User-Agent': 'TrafficCamera/1.0 (+https://bailiping.com/tools/traffic-camera/)'}
FCC = ('https://services8.arcgis.com/peDZJliSvYims39Q/arcgis/rest/services/'
       'FCC_Mobile_Broadband_Data_Collection_(Latest)/FeatureServer/2/query')
SITES = ('https://services.arcgis.com/0ZRg6WRC7mxSLyKX/arcgis/rest/services/'
         'Cellular_Towers/FeatureServer/0/query')
FIELDS = [brand+'_'+radio+'_environment' for brand in ['ATT','TMobile','Verizon']
          for radio in ['4GLTE','5GNR_7_1','5GNR_35_3']]
TO_METERS = Transformer.from_crs(4326,32610,always_xy=True).transform
TO_DEGREES = Transformer.from_crs(32610,4326,always_xy=True).transform
MILE = 1609.344
# Start on the terminal loop at the endpoint of the two inbound RNO profiles.
START = (-119.775783,39.50553)
DESTINATIONS = {'sj':('San Jose',(-121.8885,37.33795)), 'sf':('San Francisco',(-122.418,37.7792))}
PASSES = {
    '88': ('CA-88 · Carson Pass',[(-120.65039,38.40774),(-121.05158,38.235701)]),
    '50': ('US-50 · Echo Summit',[(-119.896716,39.104309),(-120.029328,38.813262)]),
    '80': ('I-80 · Donner Summit',[(-120.224982,39.324087)]),
}
# Keep the US-395 routes on the highway through Minden and Topaz. Pin CA-4
# through Stockton, and CA-120 on New Priest Grade instead of the local shortcut.
TOPAZ = [(-119.773835,38.958108),(-119.54833,38.68843)]
EBBETTS = [(-119.811909,38.544309),(-121.12738,37.94242),(-121.25351,37.95993)]
SEASONAL = {
    '4': ('CA-4 · Ebbetts Pass',EBBETTS),
    '89': ('CA-4 + CA-89 · Ebbetts & Monitor',TOPAZ+[(-119.62146,38.6754064)]+EBBETTS),
    '108': ('CA-108 · Sonora Pass',TOPAZ+[(-119.6371813,38.3279273)]),
    '120': ('CA-120 · Tioga Pass',TOPAZ+[(-119.2578,37.9108),(-120.282966,37.824318)]),
}
SOUTH = [(-121.41308,37.76474),(-121.8886,37.43411)]
SACRAMENTO = [(-121.490253,38.4386)]
DONNER_I5 = [(-121.493587,38.637525)]+SACRAMENTO
HAMILTON = [(-121.253516,37.466135),(-121.614853,37.348952),(-121.797358,37.376378)]
VIA = {'sj88':SOUTH,'sj50':SACRAMENTO+SOUTH,'sj80a':DONNER_I5+SOUTH,
       'sj80':[(-122.105971,38.09624),SOUTH[-1]],**{'sj'+k:SOUTH for k in SEASONAL}}
# The original Donner route uses I-680 through Benicia. Offer Altamont and
# Mount Hamilton independently of the Sierra crossing, keeping existing IDs.
PASSES_SJ = {**PASSES,**SEASONAL}
DIABLO = {k+'h':v for k,v in PASSES_SJ.items()}
for code in PASSES_SJ:
    via = {'80':DONNER_I5,'50':SACRAMENTO}.get(code,[])
    if code in ('108','120'):
        via = [(-121.22532,37.78362)]  # Stay on CA-120 through Manteca.
    VIA['sj'+code+'h'] = via+HAMILTON

# CR J2 is one alternative for Tioga only. Use the through lane at the east
# entrance and travel through Tracy, Corral Hollow and Tesla Road to Livermore.
J2 = {'120j2': (SEASONAL['120'][0], TOPAZ+[(-119.258005,37.909974),SEASONAL['120'][1][-1]])}
VIA['sj120j2'] = [SOUTH[0],(-121.4529837,37.7196624),(-121.6050111,37.650724),
                  (-121.7189577,37.6650802),SOUTH[1]]


def request(url, **params):
    response = requests.get(url, params=params, headers=AGENT, timeout=65)
    response.raise_for_status()
    data = response.json()
    if data.get('error') or data.get('exceededTransferLimit') or data.get('remark'):
        raise ValueError(f'Incomplete response from {url}')
    return data


def cached(path, url, **params):
    if not path.exists():
        time.sleep(2)
        data = request(url, **params)
        path.write_text(json.dumps(data))
    return json.loads(path.read_text())


def project(coordinates):
    return np.column_stack(TO_METERS(*np.asarray(coordinates).T))


def fetch_cells(path, required):
    cells = json.loads(path.read_text()) if path.exists() else {}
    todo = sorted(required - cells.keys())
    for i in range(0,len(todo),65):
        batch = todo[i:i+65]
        where = 'h3_id IN (' + ','.join("'"+k+"'" for k in batch) + ')'
        data = request(FCC, f='json', where=where, returnGeometry='false',
                       outFields=','.join(['h3_id',*FIELDS]))
        if not data['features']:
            raise ValueError('Empty coverage response. Check the source before publishing.')
        # Only a successful query can mark a missing cell. Never infer a gap
        # from a missing response, a nearby tower or a signal-strength cutoff.
        found = {}
        for feature in data['features']:
            row = feature['attributes']
            key = row['h3_id']
            values = [row[f] for f in FIELDS]
            if key not in batch or key in found or not set(values) <= {None,0,1}:
                raise ValueError('Unexpected FCC data')
            found[key] = values
        cells.update({key:found.get(key) for key in batch})
        time.sleep(.3)
    path.write_text(json.dumps(cells))
    return cells


def classify(values):
    if values and 1 in values:
        return 'covered'
    # Require an explicit outdoor-only record for EACH provider. Missing
    # technologies are allowed, missing providers are inconclusive.
    if values and all(0 in values[i:i+3] for i in (0,3,6)):
        return 'gap'
    return 'unknown'


def routes(cache):
    for code,(crossing,nodes) in {**PASSES_SJ,'80a':PASSES['80'],**DIABLO,**J2}.items():
        for city,(end,finish) in DESTINATIONS.items():
            if code not in PASSES and city != 'sj':
                continue
            key = city+code
            via = [START,*nodes,*VIA.get(key,[]),finish]
            coords = ';'.join(','.join(map(str,p)) for p in via)
            data = cached(cache/('rno-'+key+'.json'), 'https://router.project-osrm.org/route/v1/driving/'+coords,
                          overview='full', geometries='geojson', steps='true')
            if data['code'] != 'Ok' or any(p['distance'] > 150 for p in data['waypoints']):
                raise ValueError(f'Check road snapping for {key}')
            route = data['routes'][0]
            if np.linalg.norm(np.subtract(route['geometry']['coordinates'][0],START)) > .0003:
                raise ValueError(f'Route {key} must start at the RNO terminal loop')
            line = shapely.LineString(project(route['geometry']['coordinates']))
            distances = np.linspace(0,line.length,round(line.length/100)+1)
            centers = shapely.get_coordinates(shapely.line_interpolate_point(
                line,(distances[:-1]+distances[1:])/2))
            x,y = TO_DEGREES(*centers.T)
            ids = [h3.latlng_to_cell(lat,lng,8) for lng,lat in zip(x,y)]
            yield key,(crossing,end,route,line,distances,centers,ids)


def build(cache, sources, output):
    cache.mkdir(parents=True,exist_ok=True)
    records = dict(routes(cache))
    cells = fetch_cells(cache/'cells.json',{k for record in records.values() for k in record[-1]})
    box = '(37.25,-122.5,39.6,-118.8)'
    query = ('[out:json][timeout:35];(node["place"~"^(city|town|village|hamlet)$"]'+box+
             ';node["mountain_pass"="yes"]["name"]'+box+';node["natural"="saddle"]["name"]'+box+';);out body;')
    places = cached(cache/'places-east.json','https://overpass-api.de/api/interpreter',data=query)
    nodes = [p for p in places['elements'] if p['tags'].get('name')]
    tree = cKDTree(project([[p['lon'],p['lat']] for p in nodes]))
    raw = cached(cache/'hifld-east.json',SITES,where='1=1',geometry='-122.7,37.1,-118.8,39.6',
                 geometryType='esriGeometryEnvelope',inSR=4326,outSR=4326,
                 outFields='Callsign,LicStatus',f='geojson')
    sites = {}
    for item in raw['features']:
        if item['properties']['LicStatus']=='A':
            point = tuple(round(v,5) for v in item['geometry']['coordinates'])
            sites.setdefault(point,set()).add(item['properties']['Callsign'].strip())
    site_points = shapely.points(project(list(sites)))
    site_keys = {p:[] for p in sites}
    grid = runpy.run_path(str(HERE/'build-dem.py'))['load_sources'](sources)
    profiles = {}
    gaps = {}
    for key,(crossing,end,route,line,distances,centers,ids) in records.items():
        xy = shapely.get_coordinates(shapely.line_interpolate_point(line,distances))
        lng,lat = TO_DEGREES(*xy.T)
        meters = map_coordinates(grid,[(41-lat)*3600-.5,(124+lng)*3600-.5],order=1)
        samples = [[round(float(a),5),round(float(b),5),int(h)]
                   for a,b,h in zip(lat,lng,np.round(meters/3.048)*10)]
        states = np.array([classify(cells[k]) for k in ids])
        bounds = np.r_[0,np.flatnonzero(states[:-1]!=states[1:])+1,len(states)].tolist()
        steps = [s for leg in route['legs'] for s in leg['steps'] if s['distance']>0]
        ends = np.cumsum([s['distance'] for s in steps])
        sections = []
        for lo,hi in zip(bounds,bounds[1:]):
            middle = (lo+hi)//2
            step = steps[np.searchsorted(ends,ends[-1]*middle/len(ids))]
            road = step.get('ref','').split(';')[0].replace(' ','-') or step['name'] or 'Connector'
            if road == 'CR-J2':
                road = 'CR J2 · '+step['name']
            distance,index = tree.query(centers[middle])
            place = ' · '+nodes[index]['tags']['name'] if distance<6500 else ''
            sections.append([lo,hi,states[middle],road+place])
            if states[middle] == 'gap':
                # Retain actual H3 footprints, without publishing carrier records.
                # Use one polygon even where several routes share the highway.
                for cell in set(ids[lo:hi]):
                    gaps.setdefault(cell, {}).setdefault(key, len(sections)-1)
        title = end+' · '+crossing.split(' · ')[0]
        if key.endswith('h'):
            title += ' · Mt Hamilton'
        if key == 'sj80a':
            title += ' · Altamont'
        if key == 'sj120j2':
            title += ' · CR J2'
        profiles[key] = dict(id=key,title=title,crossing=crossing,
                             start='Reno airport',end=end,miles=round(line.length/MILE,2),
                             samples=samples,sections=sections)
        for point,distance in zip(sites,shapely.distance(line,site_points)):
            if distance <= 5*MILE:
                site_keys[point].append(key)
    selected = [[x,y,', '.join(sorted(sites[x,y])),keys] for (x,y),keys in sorted(site_keys.items()) if keys]
    footprints = []
    for cell, sections in sorted(gaps.items()):
        ring = [[round(lng,6),round(lat,6)] for lat,lng in h3.cell_to_boundary(cell)]
        footprints.append([ring,sections])
    def dump(data):
        return json.dumps(data,ensure_ascii=False,separators=(',',':'))
    header = '// Reno airport to the Bay Area. OSM/OSRM, USGS 3DEP, FCC via Esri, FCC/HIFLD. See README.md.\n'
    def entries(crossings):
        return ''.join('  '+k+': '+dump(v)+',\n' for k,v in profiles.items() if k[2:] in crossings)
    output.with_name('seasonal-drives.mjs').write_text(
        header+'export const seasonalDrives = {\n'+entries(SEASONAL)+'};\n')
    output.with_name('hamilton-drives.mjs').write_text(
        header+'export const hamiltonDrives = {\n'+entries(DIABLO)+'};\n')
    output.write_text(header+"import { seasonalDrives } from './seasonal-drives.mjs?v=12';\n"
                      "import { hamiltonDrives } from './hamilton-drives.mjs?v=14';\n"
                      'export const drives = {\n'+entries(PASSES)+'  ...seasonalDrives,\n'+
                      entries({'80a'})+'  ...hamiltonDrives,\n'+entries(J2)+
                      '};\nexport const cellSites = '+dump(selected)+';\n')
    output.with_name('gap-cells.mjs').write_text(
        '// Shared in-vehicle gaps on the drives. H3 boundary and section index by route.\n'
        'export const gapCells = [\n'+''.join('  '+dump(f)+',\n' for f in footprints)+'];\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache',type=Path)
    parser.add_argument('sources',type=Path)
    parser.add_argument('--output',type=Path,default=HERE/'drives.mjs')
    args = parser.parse_args()
    build(args.cache,args.sources,args.output)
