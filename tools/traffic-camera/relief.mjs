// Grayscale USGS 3DEP grid in Web Mercator, 50 ft per level.
// Level 255 marks Lake Tahoe so the water stays blue.
export const extent = [[38, -122], [40, -118]];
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
  if (filter === 'rno' || filter === 'truckee') return filter;
  if (c.resortIndex) return 'heavenly';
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

export async function makeRelief(map) {
  const L = window.L;
  const image = new Image();
  image.src = new URL('./elevation.png', import.meta.url);
  await image.decode();
  const canvas = document.createElement('canvas');
  const w = canvas.width = image.naturalWidth, h = canvas.height = image.naturalHeight;
  const context = canvas.getContext('2d');
  context.drawImage(image, 0, 0);
  const buffer = context.getImageData(0,0,w,h);
  const pixels = buffer.data;
  const levels = new Uint8Array(w*h);
  const palette = Array.from({length: 255}, (_, i) => colorAt(i*50));
  palette.push([110, 185, 225]);
  for (let i=0; i<levels.length; i++) {
    const j = i*4, index = levels[i] = pixels[j];
    pixels[j] = palette[index][0];
    pixels[j+1] = palette[index][1];
    pixels[j+2] = palette[index][2];
  }
  context.putImageData(buffer, 0, 0);

  const bounds = L.latLngBounds(extent);
  const nw = map.project(bounds.getNorthWest(), 0);
  const span = map.project(bounds.getSouthEast(), 0).subtract(nw);
  const layer = L.gridLayer({bounds, noWrap: true, opacity: .53, maxNativeZoom: 12, zIndex: 2});
  // Draw only the portion of the single local raster under each tile.
  layer.createTile = ({x,y,z}) => {
    const tile = document.createElement('canvas');
    const size = tile.width = tile.height = 256;
    const step = size / (2 ** z);
    tile.getContext('2d').drawImage(canvas, (x*step-nw.x)*w/span.x, (y*step-nw.y)*h/span.y,
      step*w/span.x, step*h/span.y, 0,0,size,size);
    return tile;
  };
  return {
    layer,
    at(latlng) {
      if (!bounds.contains(latlng)) return null;
      const p = map.project(latlng, 0).subtract(nw);
      const x = Math.min(w-1, Math.max(0,Math.floor(w*p.x/span.x)));
      const y = Math.min(h-1, Math.max(0,Math.floor(h*p.y/span.y)));
      const level = levels[y*w+x];
      return level === 255 ? 6230 : level*50;
    },
  };
}
