"""Generate Palisades Tahoe and Kirkwood profiles. See README.md for inputs."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import rasterio
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize, unary_union

from ski_profiles import sample

HERE = Path(__file__).parent
# Resort, winter sports boundaries, USGS tile and default lift profile.
RESORTS = {
    'palisades': ('Palisades Tahoe', [13336421,6704136], 'n40w121', 847810336),
    'kirkwood': ('Kirkwood', [319472357], 'n39w121', 10281878),
}
# Reconcile signed names and ratings with the resorts' winter maps and
# trail directories. Retain the higher rating for ambiguous mixed sections.
NAMES = {
    10478713:'KT-22 Express', 10481191:'Summit Express', 10481195:'Alpine Bowl Chair',
    248622077:'Chute 75', 248622084:'Moseley’s', 248622377:'Slot',
    452731624:'Reily’s Run', 452735620:'Charity', 909851398:'Charity',
    887934094:'Light Towers', 10282120:'Sunrise', 130101297:'Ski School Carpet',
    258132361:'Public Carpet', 1566295170:'Boylemaker', 1566295176:'Gold Rush',
}
RATINGS = {
    'expert': {248622077,248622078,248622082,248622084,248622377,249112994,
               249144526,249144528,553033659,993519220,993519221},
    'intermediate': {249143242,452731674,553033644},
}
# Exclude unconfirmed service lines, parks and lifts absent from the current maps.
SKIP = {32437282,452731605,906204540,906424389,906424390,906424391,906424394,
        258143191,258145803,258146201,258146202,551282914,551292289,1211471870,
        249138285,1566295169}


def coordinates(way):
    return [(v['lon'],v['lat']) for v in way['geometry']]


def join_sections(group):
    # Join only consecutive ways of the same name and grade at a unique
    # junction. Disconnected branches keep separate IDs and elevation charts.
    starts,ends = defaultdict(list),defaultdict(list)
    for way in group:
        starts[way['nodes'][0]].append(way)
        ends[way['nodes'][-1]].append(way)
    visited = set()
    for way in sorted(group,key=lambda w:bool(ends[w['nodes'][0]])):
        if way['id'] in visited:
            continue
        ids,points = [],[]
        while way['id'] not in visited:
            ids.append(way['id'])
            visited.add(way['id'])
            points.extend(coordinates(way)[1 if points else 0:])
            end = way['nodes'][-1]
            if len(starts[end])!=1 or len(ends[end])!=1:
                break
            way = starts[end][0]
        yield ids,points


def tracks_for(extract, dem, boundaries):
    items = json.loads(extract.read_text())['elements']
    areas = []
    for key in boundaries:
        item = next(i for i in items if i['id']==key and i['tags'].get('landuse')=='winter_sports')
        if item['type']=='relation':
            areas.extend(polygonize(LineString(coordinates(m)) for m in item['members'] if m['role']=='outer'))
        else:
            areas.append(Polygon(coordinates(item)))
    boundary = unary_union(areas).buffer(.0005)
    groups = defaultdict(list)
    for w in items:
        key,t = w['id'],w['tags']
        name = NAMES.get(key) or t.get('piste:name') or t.get('name')
        if not name or key in SKIP or w['type']!='way' or w['nodes'][0]==w['nodes'][-1]:
            continue
        if t.get('aerialway') in ('chair_lift','gondola','cable_car','magic_carpet'):
            grade = 'lift'
        elif t.get('piste:type')=='downhill':
            level = t['piste:difficulty']
            grade = {'novice':'easy','extreme':'expert'}.get(level,level)
            for rating,ways in RATINGS.items():
                if key in ways:
                    grade = rating
        else:
            continue
        # The Base to Base Gondola is the intentional link between areas.
        if key!=847810336 and not boundary.covers(LineString(coordinates(w))):
            raise ValueError(f'Check resort boundary for {name} ({key})')
        if name.islower():
            name=name.title()
        groups[(name.replace("'",'’'),grade)].append(w)
    with rasterio.open(dem) as src:
        terrain,transform = src.read(1),src.transform
    paths=[]
    for (name,grade),ways in groups.items():
        for ids,points in join_sections(ways):
            length,samples = sample(points,terrain,transform)
            if (grade=='lift' and samples[-1][2]<samples[0][2]) or (grade!='lift' and samples[0][2]<samples[-1][2]):
                samples.reverse()
            paths.append(dict(ways=ids,name=name,grade=grade,miles=length,samples=samples))
    duplicates = Counter(p['name'] for p in paths if p['grade']!='lift')
    seen = Counter()
    for path in paths:
        name = path['name']
        if path['grade']=='lift' or duplicates[name]<2:
            continue
        area = 'Alpine' if path['samples'][0][0]<39.174 else 'Palisades'
        seen[name,area]+=1
        path['name']+=' · '+area+(' '+str(seen[name,area]) if seen[name,area]>1 else '')
    return sorted(paths,key=lambda t:t['name'].casefold())


def build(cache,sources,output):
    header = '// © OpenStreetMap contributors (ODbL) and USGS 3DEP. See README.md.\n'
    def dump(data):
        return json.dumps(data,ensure_ascii=False,separators=(',',':'))
    defaults={}
    for key,(title,boundaries,tile,default) in RESORTS.items():
        source=sources/(tile+'.tif')
        if not source.exists():
            source=sources/('USGS_1_'+tile+'.tif')
        tracks=tracks_for(cache/(key+'.json'),source,boundaries)
        chosen=next(t for t in tracks if t['ways'][0]==default)
        defaults[key]=dict(**chosen,title=title+' · '+chosen['name'],start='Base',end='Top')
        if key=='palisades':
            defaults[key].update(start='Olympic Valley',end='Alpine Meadows')
        lines=['  '+('skiProfiles.'+key if t is chosen else dump(t))+',\n' for t in tracks]
        (output/(key+'-data.mjs')).write_text(header+"import { skiProfiles } from './ski-profiles.mjs';\n"
                                             'export const tracks = [\n'+''.join(lines)+'];\n')
        print(key,Counter(t['grade'] for t in tracks))
    (output/'ski-profiles.mjs').write_text(header+'export const skiProfiles = '+dump(defaults)+';\n')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache',type=Path)
    parser.add_argument('sources',type=Path)
    parser.add_argument('--output',type=Path,default=HERE)
    args=parser.parse_args()
    build(args.cache,args.sources,args.output)
