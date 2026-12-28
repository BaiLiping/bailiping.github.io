// The NOAA-21 daily snow layers are numeric classifications. Never use the
// brightness of the visible satellite image to decide whether there is snow.
export const CLOUD = 250, WATER = 237, UNKNOWN = 255;
const DAY = 86400000;
export const isSnow = value => value >= 1 && value <= 100;

export function verifyIndex(index) {
  const validDay = date => /^\d{4}-\d{2}-\d{2}$/.test(date) &&
    Number.isFinite(Date.parse(date)) && new Date(date).toISOString().startsWith(date);
  if (index?.version !== 1 || index.projection !== 'EPSG:3857' ||
      index.layers?.[0] !== 'VIIRS_NOAA21_NDSI_Snow_Cover' ||
      index.layers?.[1] !== 'VIIRS_NOAA21_CorrectedReflectance_TrueColor' ||
      index.tileSize !== 256 || index.zoom !== 8 || index.originTile?.join() !== '41,97' ||
      index.size?.join() !== '768,512' || !Array.isArray(index.days) ||
      !index.days.some(d => d.date === index.latest && d.observedLandPixels > 0) ||
      !validDay(index.checked)) throw new Error('Unrecognized snow coverage');
  for (const [i,item] of index.days.entries()) {
    if (!validDay(item.date) || item.date >= index.checked || (i && item.date >= index.days[i-1].date) ||
        !item.snow.startsWith(item.date) || !item.trueColor.startsWith(item.date) ||
        !/^\d{4}-\d\d-\d\d-[0-9a-f]{12}\.png$/.test(item.snow) ||
        !/^\d{4}-\d\d-\d\d-[0-9a-f]{12}\.jpg$/.test(item.trueColor))
      throw new Error('Invalid snow observation');
  }
  return index;
}

export function recentDays(index) {
  const end = Date.parse(index.latest);
  return index.days.filter(d => d.date <= index.latest && end - Date.parse(d.date) < 7*DAY);
}

export const isStale = (index, now = Date.now()) => now - Date.parse(index.latest) >= 9*DAY;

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
      if ((values[i] === CLOUD || values[i] === UNKNOWN) && grid[i] <= 100) {
        values[i] = grid[i];
        ages[i] = day;
      }
    }
  }
  return {values, ages};
}

// The clean page URL and existing camera bookmarks open with the weekly layer.
export function snowEnabled(url) {
  return url.searchParams.get('snow') !== 'off';
}

export function snowLocation(href, mode, date) {
  const next = new URL(href);
  if (mode === 'week') next.searchParams.delete('snow');
  else next.searchParams.set('snow', mode === 'off' ? 'off' : date);
  if (mode === 'color') next.searchParams.set('snowView','color');
  else next.searchParams.delete('snowView');
  return next.href;
}

export function worldview(day, trueColor = false) {
  const product = trueColor ? 'CorrectedReflectance_TrueColor' : 'NDSI_Snow_Cover';
  const layers = 'VIIRS_NOAA21_' + product + (trueColor ? '' : ',VIIRS_NOAA21_CorrectedReflectance_TrueColor');
  return 'https://worldview.earthdata.nasa.gov/?v=-121.43,38.17,-119.14,39.865&l=' +
    layers + '&lg=false&t=' + day + '-T14%3A00%3A00Z';
}
