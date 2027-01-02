import { cameras, scenicCameras } from './cameras.mjs?v=31';
import { highwayCameras, driveOrder } from './drive-cameras.mjs?v=28';
import { resorts, resortCameras, resortOf } from './resorts.mjs';

export const filters = ['all', 'valley', 'south', 'scenic', 'rno', 'truckee', 'tahoe', 'ca', 'ca-video', 'sf-video', ...Object.keys(resorts), ...Object.keys(driveOrder)];

function links(camera) {
  const { id, query, embed, stream, preview } = camera;
  if (query) {
    return {
      provider: 'Nevada 511',
      url: 'https://www.nvroads.com/cctv?search=' + encodeURIComponent(query),
      photo: camera.videoOnly ? undefined : 'https://www.nvroads.com/map/Cctv/' + id,
    };
  }
  if (camera.resortIndex) {
    const resort=resorts[resortOf(camera)];
    return {
      provider: camera.provider || resort.name,
      url: camera.url || resort.cams+'#webcam_brownrice_'+camera.resortIndex,
      photo: preview,
    };
  }
  if (camera.firecam) {
    const slug = encodeURIComponent(camera.firecam);
    return {
      provider:'ALERTWildfire',
      url:'https://www.alertwildfire.org/?currentFirecam='+slug+'&viewMode=Grid&pinned='+slug,
    };
  }
  if ((preview || camera.videoOnly) && camera.provider) {
    return {provider: camera.provider, url: camera.url, photo: preview};
  }
  if (embed) {
    return {
      provider: 'Tahoe Weather Cam',
      url: 'https://tahoeweathercam.com/' + id + '.html',
      photo: preview,
    };
  }
  const district = camera.district || new URL(stream).pathname.split('/')[1].toLowerCase();
  const base = 'https://cwwp2.dot.ca.gov';
  const photo = base + '/data/' + district + '/cctv/image/' + id + '/' + id + '.jpg';
  return {
    provider: 'Caltrans',
    url: base + '/vm/loc/' + district + '/' + id + '.htm',
    photo: camera.videoOnly ? undefined : photo,
  };
}

function normalize(text) {
  return text.toLowerCase().replace(/highway|hwy/g, '').replace(/[^a-z0-9]/g, '');
}

const inventory = [...cameras, ...highwayCameras, ...resortCameras, ...scenicCameras].map(c => {
  const source = links(c);
  const airport = c.groups.includes('rno') || c.groups.includes('truckee');
  const extra = c.id === '7780' ? 'Reno Tahoe International Airport RNO terminal' :
    c.id === '7852' ? 'Tahoe mountains mountain view northwest Carson Range camera' :
    c.id === 'carsoncitycam' ? 'Heavenly Sunset Slide Mountain' :
    c.id === 'mindenairport' ? 'KMEV MEV runways' :
    c.firecam ? 'wildfire fire lookout seismic seismological laboratory UNR NSL ALERTWest '+c.firecam :
    c.id === '116wb580corralhollowrd' ? 'CR J2 CRJ2 Tesla Road' :
    c.groups.includes('palisades') ? 'Palisades Tahoe' :
    c.id === '7826' ? 'Daggett Pass Kingsbury summit' : '';
  const terms = [c.road, c.name, c.area, c.query, source.provider, extra,
    c.groups.includes('sf-video') ? 'SF Bay video' : '',
    c.groups.includes('south') ? 'SouthCenterville' : '',
    c.id==='baybridge' || c.id.startsWith('tvd') && c.road==='I-80' ? 'Bay Bridge SFOBB' : '',
    c.groups.includes('scenic') ? 'scenic views webcams nature landscape' : '',
    c.groups.includes('scenic') && c.groups.includes('tahoe') ? 'Lake Tahoe' : '',
    c.groups.includes('ca') ? c.road.replace(/^SR-/, 'CA') : '',
    c.groups.includes('ca') ? 'California CA' : 'Nevada NV', airport ? 'RNO' : ''].join(' ');
  return {
    ...c, ...source, groups: [...c.groups],
    google: 'https://www.google.com/maps/search/?api=1&query=' + encodeURIComponent(c.lat + ',' + c.lng),
    // Match word starts. For example, “Forni” must not match every California pin.
    search: [...new Set([normalize(c.road), normalize(c.name), ...terms.toLowerCase().split(/[^a-z0-9]+/)])],
  };
});

// Keep old links recognizable, but never offer an image-only DOT site as a
// traffic camera. Scenic, observatory and resort viewers have their own sources.
function listed(c) {
  return Boolean(c.stream || c.embed) || !['Caltrans','Nevada 511'].includes(c.provider);
}

export const catalog = inventory.filter(listed);
// Keep the opening road cameras first. Put the scenic cameras together near
// the top of All cameras, without changing any region or drive's own order.
const scenic = catalog.filter(c=>c.groups.includes('scenic'));
const scenicOrder = c => c.firecam ? 2 : c.resortIndex ? 1 : 0;
scenic.sort((a,b) => scenicOrder(a)-scenicOrder(b));
const allViews = catalog.filter(c=>!c.groups.includes('scenic'));
allViews.splice(2, 0, ...scenic);
const byId = new Map(inventory.map(c => [c.id,c]));
const corridors = new Map();
for (const [key, ids] of Object.entries(driveOrder)) {
  const rows = ids.map(id => byId.get(id));
  for (const row of rows) row.groups.push(key);
  corridors.set(key,rows.filter(listed));
}

export function unlistedCamera(id) {
  const c = byId.get(id);
  return c && !listed(c) ? c : undefined;
}

// Follow US-395 and I-580 north, or I-80 east and then I-580 south to Plumb Lane.
function truckeeOrder(a, b) {
  if (a.road !== b.road) return a.road === 'I-80' ? -1 : 1;
  return a.road === 'I-80' ? a.lng - b.lng : b.lat - a.lat;
}

export function results(filter, text = '', toReno = false) {
  const query = text.replace(/\balert\s+wildfire\b/gi, 'alertwildfire').replace(/\bsouth\s+(?:of\s+)?centerville\b/gi, 'southcenterville');
  const terms = query.trim().split(/\s+/).map(normalize).map(term=>term.replace(/^i(?=\d+$)/,'')).filter(Boolean);
  const rows = filter==='all' ? allViews : filter==='scenic' ? scenic : corridors.get(filter) || catalog;
  const matches = rows.filter(c =>
    (filter === 'all' || c.groups.includes(filter) ||
      (filter === 'ca-video' && c.groups.includes('ca') && (c.stream || c.embed))) &&
    terms.every(term => c.search.some(word => word.startsWith(term)))
  );
  if (filter === 'rno') matches.sort((a,b) => a.lat - b.lat);
  if (filter === 'south') matches.sort((a,b) => b.lat - a.lat);
  if (filter === 'truckee') matches.sort(truckeeOrder);
  if (toReno && corridors.has(filter)) matches.reverse();
  return matches;
}

export function milesBetween(a,b) {
  const scale = Math.cos(a.lat * Math.PI / 180);
  return 69 * Math.hypot(b.lat-a.lat,scale*(b.lng-a.lng));
}

// A nearby view is an explicit choice, never substituted for the selected site.
export function nearby(camera, skipped = new Set(), candidates = catalog, radius = 18) {
  let nearest, best = Infinity;
  for (const other of candidates) {
    if (other.id === camera.id || skipped.has(other.id) || !(other.stream || other.embed)) continue;
    const miles = milesBetween(camera,other);
    const score = miles + (other.road === camera.road ? 0 : 1.5);
    if (miles <= radius && score < best) {
      nearest = other;
      best = score;
    }
  }
  return nearest;
}

// Keep a route or region when it contains the alternative. The other camera
// must have its own ID, pin, and clearly identified distance.
export function nearbyVideo(camera, scope, skipped) {
  const other = nearby(camera, skipped);
  if (!other) return;
  const miles = milesBetween(camera, other);
  const distance = miles < .1 ? 'under 0.1 mi' : '≈ ' + miles.toFixed(1) + ' mi';
  const group = scope !== 'all' && results(scope).includes(other) ? scope : 'camera';
  return {
    camera: other,
    href: '#' + group + '/' + other.id,
    text: 'Watch nearby video · ' + other.road + ' · ' + other.name + ' · ' + distance,
  };
}

// Only non-default views need a fragment. Also accept older #all/id bookmarks.
export function cameraHash(filter, camera, toReno = false) {
  const first = results(filter, '', toReno)[0];
  if (!camera || first === camera) return filter === 'all' ? '' : '#' + filter;
  return '#' + (filter === 'all' ? 'camera' : filter) + '/' + camera.id;
}

export function groupPoints(rows, active, project, spacing) {
  // Seed with the selection so its pin always stays at the actual camera location.
  const groups = [];
  for (const c of active ? [active, ...rows.filter(row => row !== active)] : rows) {
    const {x, y} = project(c);
    const group = groups.find(g => Math.hypot(g.x-x, g.y-y) < spacing);
    if (group) group.rows.push(c);
    else groups.push({ x, y, rows: [c] });
  }
  return groups;
}
