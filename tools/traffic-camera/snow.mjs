import { WATER, cellAt, corners, isSnow, isStale, latestClear,
  observationLayers, recentDays, snowEnabled, snowLocation, snowSelection,
  sourceLabels, verifyIndex, worldview } from './snow-data.mjs?v=25';

const api = new URL('./api/snow/', import.meta.url);
const $ = selector => document.querySelector(selector);
const short = date => new Date(date).toLocaleDateString('en-US',
  {month:'short', day:'numeric', timeZone:'UTC'});
const full = date => short(date) + ', ' + date.slice(0,4);

// Decode the single-channel observation grid with no palette or smoothing.
async function grid(file, width, height) {
  const img = new Image();
  img.src = new URL(file,api);
  await img.decode();
  if (img.naturalWidth !== width || img.naturalHeight !== height) throw new Error('Invalid image size');
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext('2d');
  context.drawImage(img,0,0);
  const pixels = context.getImageData(0,0,width,height).data;
  const data = new Uint8Array(width*height);
  for (let i=0; i<data.length; ++i) data[i] = pixels[4*i];
  return data;
}

function overlay(values, width, height) {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext('2d');
  const pixels = context.createImageData(width,height);
  for (let i=0; i<values.length; ++i) {
    if (isSnow(values[i])) pixels.data.set([243,250,255,225],i*4);
  }
  context.putImageData(pixels,0,0);
  return canvas;
}

export function setupSnow(map, getCamera) {
  const toggle = $('#snow-toggle'), panel = $('#snow-panel');
  const mode = $('#snow-mode'), dates = $('#snow-date');
  const source = $('#snow-source');
  const message = $('#snow-message'), reading = $('#snow-reading');
  const url = new URL(location.href);
  const requested = url.searchParams.get('snow');
  let index, composite, waterOpacity, rendererReady = false, frame, sequence = 0;
  let lastCheck = 0, warning = '';
  const cache = new Map();

  function remove() {
    $('#snow-stamp').hidden = true;
    if (map.getLayer('snow-cover')) map.removeLayer('snow-cover');
    if (map.getSource('snow-raster')) map.removeSource('snow-raster');
    if (waterOpacity != null) {
      map.setPaintProperty('lakes','fill-opacity',waterOpacity);
      waterOpacity = null;
    }
  }

  function report() {
    const camera = getCamera();
    if (!frame || !camera) { reading.textContent = ''; return; }
    const position = cellAt(index,camera);
    const value = frame.values[position];
    if (!isSnow(value) && value !== 0 && value !== WATER) {
      reading.textContent = 'Near camera · No observation';
      return;
    }
    const state = isSnow(value) ? 'Snow detected' : value === 0 ? 'No snow detected' : 'Water';
    const day = frame.days[frame.ages?.[position] || 0].date;
    reading.textContent = 'Near camera · ' + state + ' · ' + short(day);
  }

  function saveLocation() {
    // Keep an explicitly dated bookmark pinned, even when it matches today's default.
    const pinned = dates.value !== index?.latest || dates.value === requested;
    const next = snowLocation(location.href, panel.hidden ? 'off' : mode.value, pinned ? dates.value : null);
    if (next !== location.href) history.replaceState(null,'',next);
  }

  function getGrid(day) {
    if (!cache.has(day.date)) {
      cache.set(day.date, grid(day.snow,...index.size).catch(error => {
        cache.delete(day.date);
        throw error;
      }));
    }
    return cache.get(day.date);
  }

  async function render() {
    const task = ++sequence;
    const week = mode.value === 'week';
    const record = index.days.find(day => day.date === dates.value);
    const days = week ? recentDays(index) : [record];
    const [width,height] = index.size;
    dates.hidden = week;
    $('#snow-range').hidden = !week;
    const labels = sourceLabels(days);
    $('#snow-sensors').textContent = labels.sensors;
    source.href = worldview(days[0].date,observationLayers(days[0]));
    source.title = 'Open ' + full(days[0].date) + ' in NASA Worldview';
    saveLocation();
    if (rendererReady) remove();
    frame = null;
    report();
    message.textContent = 'Loading observations…';
    try {
      if (!rendererReady) return;
      if (week && !composite) {
        const grids = await Promise.all(days.map(getGrid));
        if (sequence !== task) return;
        composite = latestClear(grids);
      }
      const data = week ? composite : {values:await getGrid(record)};
      if (sequence !== task) return;
      frame = {...data,days};
      const canvas = overlay(data.values,width,height);
      map.addSource('snow-raster',{type:'canvas',canvas,animate:false,coordinates:corners(index)});
      map.addLayer({id:'snow-cover',type:'raster',source:'snow-raster',paint:{
        'raster-fade-duration':0,
      }},'light');
      // Lake surfaces retain their map color even when the satellite footprint
      // includes land along the shoreline.
      waterOpacity = map.getPaintProperty('lakes','fill-opacity');
      map.setPaintProperty('lakes','fill-opacity',1);
      const stamp = $('#snow-stamp');
      stamp.textContent = 'NASA ' + labels.instruments + ' · ' + (week ? $('#snow-range').textContent : full(record.date));
      stamp.hidden = false;
      report();
      message.textContent = week ? 'Latest clear observation per location.' :
        'Daily cover. For missing readings, try 7-day snow.';
    } catch (error) {
      if (sequence !== task) return;
      remove();
      frame = null;
      report();
      message.textContent = 'Image unavailable. Try another date.';
    }
  }

  async function readIndex() {
    const response = await fetch(new URL('latest.json',api),{cache:'no-cache'});
    if (!response.ok) throw new Error('Missing snow index');
    return verifyIndex(await response.json());
  }

  function useIndex(result,choice) {
    index = result;
    lastCheck = Date.now();
    composite = null;
    cache.clear();
    dates.replaceChildren(...index.days.map(day => new Option(full(day.date),day.date)));
    const selection = snowSelection(choice,index);
    dates.value = selection.date;
    mode.value = selection.mode;
    const days = recentDays(index);
    $('#snow-range').textContent = days.length === 1 ? full(days[0].date) :
      short(days.at(-1).date)+' – '+full(days[0].date);
    warning = (selection.expired ? 'Requested date unavailable. Showing 7-day snow. ' : '') +
      (isStale(index) ? 'Snow data may be outdated. Last observation '+full(index.latest)+'.' : '');
    $('#snow-warning').textContent = warning;
    $('#snow-options').hidden = false;
  }

  // Check only the small index between publications. Preserve explicit dates
  // and keep the rendered layer if the index cannot be reached.
  const interval = 10*60000;
  async function refresh() {
    if (!index || document.hidden || panel.hidden || Date.now()-lastCheck < interval-30000) return;
    const task = sequence;
    lastCheck = Date.now();
    try {
      const next = await readIndex();
      if (sequence !== task || next.checked < index.checked) return;
      $('#snow-warning').textContent = warning;
      if (JSON.stringify(next) === JSON.stringify(index)) return;
      useIndex(next,new URL(location.href).searchParams.get('snow'));
      render();
    } catch {
      if (sequence === task) $('#snow-warning').textContent = 'Refresh failed. Showing the previous observations.';
    }
  }
  const timer = setInterval(refresh,interval);
  document.addEventListener('visibilitychange',refresh);

  async function enable() {
    const task = ++sequence;
    panel.hidden = false;
    toggle.setAttribute('aria-pressed','true');
    message.textContent = 'Loading observations…';
    try {
      if (!index) {
        const result = await readIndex();
        if (task !== sequence) return;
        useIndex(result,requested);
      }
      render();
      refresh();
    } catch {
      if (task === sequence) message.textContent = 'Snow data unavailable. Turn Snow off and on to retry.';
    }
  }

  toggle.onclick = () => {
    if (panel.hidden) return enable();
    ++sequence;
    panel.hidden = true;
    toggle.setAttribute('aria-pressed','false');
    frame = null;
    if (rendererReady) remove();
    saveLocation();
  };
  mode.onchange = dates.onchange = render;
  if (snowEnabled(url)) enable();
  return {
    ready() {
      rendererReady = true;
      if (!panel.hidden && index) render();
    },
    update: report,
    destroy() {
      ++sequence;
      clearInterval(timer);
      document.removeEventListener('visibilitychange',refresh);
      rendererReady=false;
      toggle.onclick=null;
      panel.hidden=true;
    },
  };
}
