import { cameras } from './cameras.mjs';

export const filters = ['all', 'valley', 'rno', 'truckee', 'tahoe', 'ca'];

function links(camera) {
  const { id, query, embed, stream, preview } = camera;
  if (query) {
    return {
      provider: 'Nevada 511',
      url: 'https://www.nvroads.com/cctv?search=' + encodeURIComponent(query),
      photo: 'https://www.nvroads.com/map/Cctv/' + id,
    };
  }
  if (embed) {
    return {
      provider: 'Tahoe Weather Cam',
      url: 'https://tahoeweathercam.com/' + id + '.html',
      photo: preview,
    };
  }
  const district = new URL(stream).pathname.split('/')[1].toLowerCase();
  const base = 'https://cwwp2.dot.ca.gov';
  return {
    provider: 'Caltrans',
    url: base + '/vm/loc/' + district + '/' + id + '.htm',
    photo: base + '/data/' + district + '/cctv/image/' + id + '/' + id + '.jpg',
  };
}

function normalize(text) {
  return text.toLowerCase().replace(/highway|hwy/g, '').replace(/[^a-z0-9]/g, '');
}

export const catalog = cameras.map(c => {
  const source = links(c);
  const airport = c.groups.includes('rno') || c.groups.includes('truckee');
  const extra = c.id === '7780' ? 'Reno Tahoe International Airport RNO terminal' :
    c.id === '7826' ? 'Daggett Pass Kingsbury summit' : '';
  const terms = [c.road, c.name, c.area, c.query, source.provider, extra,
    c.groups.includes('ca') ? 'California CA' : 'Nevada NV', airport ? 'RNO' : ''].join(' ');
  return {
    ...c, ...source,
    google: 'https://www.google.com/maps/search/?api=1&query=' + encodeURIComponent(c.lat + ',' + c.lng),
    search: normalize(terms),
  };
});

// Follow US-395 and I-580 north, or I-80 east and then I-580 south to Plumb Lane.
function truckeeOrder(a, b) {
  if (a.road !== b.road) return a.road === 'I-80' ? -1 : 1;
  return a.road === 'I-80' ? a.lng - b.lng : b.lat - a.lat;
}

export function results(filter, text = '') {
  const terms = text.trim().split(/\s+/).map(normalize).filter(Boolean);
  const matches = catalog.filter(c =>
    (filter === 'all' || c.groups.includes(filter)) &&
    terms.every(term => c.search.includes(term))
  );
  if (filter === 'rno') matches.sort((a,b) => a.lat - b.lat);
  if (filter === 'truckee') matches.sort(truckeeOrder);
  return matches;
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
