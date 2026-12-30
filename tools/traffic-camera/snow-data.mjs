// Preserve the distinction between a clear zero and an unavailable reading.
export const WATER = 237, UNKNOWN = 255;
const sensors = {
  VIIRS_NOAA21_NDSI_Snow_Cover:'NOAA-21',
  VIIRS_NOAA20_NDSI_Snow_Cover:'NOAA-20',
  MODIS_Aqua_NDSI_Snow_Cover:'Aqua',
};
const layers = Object.keys(sensors);
const validLayers = list => Array.isArray(list) && list.length > 0 &&
  list.every((layer,i)=>Object.hasOwn(sensors,layer) && (!i || layers.indexOf(layer)>layers.indexOf(list[i-1])));
export const observationLayers = day => day.layers || [layers[0]];
export function sourceLabels(days) {
  const used = layers.filter(layer=>days.some(day=>observationLayers(day).includes(layer)));
  const types = [...new Set(used.map(layer=>layer.split('_')[0]))];
  return {sensors:used.map(layer=>sensors[layer]).join(' · '), instruments:types.join(' / ')};
}
const DAY = 86400000;
export const isSnow = value => value >= 1 && value <= 100;

export function verifyIndex(index) {
  const validDay = date => /^\d{4}-\d{2}-\d{2}$/.test(date) &&
    Number.isFinite(Date.parse(date)) && new Date(date).toISOString().startsWith(date);
  if (index?.version !== 2 || index.projection !== 'EPSG:3857' ||
      !validLayers(index.layers) ||
      index.tileSize !== 256 || index.zoom !== 8 || index.originTile?.join() !== '40,96' ||
      index.size?.join() !== '1024,1024' || !Array.isArray(index.days) ||
      !index.days.some(d => d.date === index.latest && d.observedLandPixels > 0) ||
      !validDay(index.checked)) throw new Error('Unrecognized snow coverage');
  for (const [i,item] of index.days.entries()) {
    if (!validDay(item.date) || item.date > index.checked || (i && item.date >= index.days[i-1].date) ||
        !validLayers(observationLayers(item)) || observationLayers(item).some(layer=>!index.layers.includes(layer)) ||
        !item.snow.startsWith(item.date) || !/^\d{4}-\d\d-\d\d-[0-9a-f]{12}\.png$/.test(item.snow))
      throw new Error('Invalid snow observation');
  }
  return index;
}

export function recentDays(index) {
  const end = Date.parse(index.latest);
  return index.days.filter(d => d.date <= index.latest && end - Date.parse(d.date) < 7*DAY);
}

// A recent check can still have old observations when conditions obscure the ground.
export const isStale = (index, now = Date.now()) => now - Date.parse(index.latest) >= 3*DAY;

// Coordinates of the four OUTER corners, in MapLibre image-source order.
export function corners(index) {
  const [col, row] = index.originTile;
  const [width,height] = index.size;
  const n = 2 ** index.zoom;
  const lng = x => 360*x/n-180;
  const lat = y => Math.atan(Math.sinh(Math.PI*(1-2*y/n)))*180/Math.PI;
  const left=lng(col), right=lng(col+width/index.tileSize);
  const top=lat(row), bottom=lat(row+height/index.tileSize);
  return [[left,top],[right,top],[right,bottom],[left,bottom]];
}

export function cellAt(index, {lat,lng}) {
  const n = 2 ** index.zoom;
  const [col,row] = index.originTile;
  const [width,height] = index.size;
  const x = Math.floor(index.tileSize*((lng+180)*n/360-col));
  const y = Math.floor(index.tileSize*((1-Math.asinh(Math.tan(lat*Math.PI/180))/Math.PI)*n/2-row));
  if (x<0 || y<0 || x>=width || y>=height) return -1;
  return y*width+x;
}

export function latestClear(grids) {
  // Days are ordered newest first. A clear zero (snow melted) is definitive.
  const values = grids[0].slice();
  const ages = new Uint8Array(values.length);
  for (let day=1; day<grids.length; day++) {
    const grid = grids[day];
    if (grid.length !== values.length) throw new Error('Snow grids do not align');
    for (let i=0; i<values.length; i++) {
      if (values[i] === UNKNOWN && grid[i] <= 100) {
        values[i] = grid[i];
        ages[i] = day;
      }
    }
  }
  return {values, ages};
}

export function snowEnabled(url) {
  return url.searchParams.get('snow') !== 'off';
}

// Plain camera and route links use seven days. Explicit daily links stay daily.
export function snowSelection(requested, index) {
  const pinned = index.days.some(day => day.date === requested);
  return {
    mode: pinned || requested === 'latest' ? 'day' : 'week',
    date: pinned ? requested : index.latest,
    expired: Boolean(requested && !pinned && !['week', 'latest', 'off'].includes(requested)),
  };
}

export function snowLocation(href, mode, date) {
  const next = new URL(href);
  if (mode === 'week') next.searchParams.delete('snow');
  else next.searchParams.set('snow', mode === 'day' ? date || 'latest' : mode);
  next.searchParams.delete('snowView');
  return next.href;
}

export function worldview(day, sources = [layers[0]]) {
  return 'https://worldview.earthdata.nasa.gov/?v=-122.78,37.12,-119.14,39.865&l=' +
    sources.join(',') + '&lg=false&t=' + day + '-T14%3A00%3A00Z';
}
