import { resortOf } from './resorts.mjs';

export const stops = [
  [0, '#67bcad'], [2000, '#96cd88'], [4000, '#e3e7ae'], [6000, '#f9c071'],
  [8000, '#dc8362'], [10000, '#ba7495'], [12000, '#7869a2'],
];

export function colorAt(feet) {
  let index = 1;
  while (index < stops.length - 1 && feet > stops[index][0]) index++;
  const [lo, a] = stops[index - 1], [hi, b] = stops[index];
  const f = Math.max(0, Math.min(1, (feet-lo)/(hi-lo)));
  return [1,3,5].map(i => Math.round(parseInt(a.slice(i,i+2),16)*(1-f) + parseInt(b.slice(i,i+2),16)*f));
}

export function selectProfile(c, filter) {
  const isDrive = key => key === 'sj120j2' || /^s[jf]\d+[ha]?$/.test(key);
  if (isDrive(filter)) return filter;
  const highway = c.groups.find(isDrive);
  if (highway && (c.road === 'SR-4' || c.groups.every(key => key === 'ca' || key.startsWith('s')))) return highway;
  if (filter === 'rno' || filter === 'truckee') return filter;
  if (c.resortIndex) return resortOf(c);
  if (c.groups.includes('scenic') && c.groups.includes('tahoe')) return 'tahoe';
  if (c.road === 'SR-207') return 'kingsbury';
  if (c.road === 'SR-431') return 'rose';
  if (c.road === 'SR-267') return 'brockway';
  if (c.road === 'SR-88') return 'carson';
  if (c.road === 'SR-89' || c.road === 'SR-28') return 'tahoe';
  if (c.road === 'I-80') return c.lng < -120.225 ? 'donner' : 'truckee';
  if (c.road === 'US-50') return c.groups.includes('ca') ? 'echo' : 'spooner';
  if (c.road === 'I-580' && c.lat > 39.504) return 'truckee';
  return c.road === 'SR-206' ? 'kingsbury' : 'rno';
}
