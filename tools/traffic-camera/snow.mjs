import { CLOUD, WATER, UNKNOWN, cellAt, corners, isSnow, isStale, latestClear,
  recentDays, verifyIndex, worldview } from './snow-data.mjs';

const api = new URL('./api/snow/', import.meta.url);
const $ = selector => document.querySelector(selector);
const short = date => new Date(date).toLocaleDateString('en-US',
  {month:'short', day:'numeric', timeZone:'UTC'});
const full = date => short(date) + ', ' + date.slice(0,4);

// Decode the single-channel observation grid with no palette or smoothing.
async function image(file, width, height) {
  const img = new Image();
  img.src = new URL(file,api);
  await img.decode();
  if (img.naturalWidth !== width || img.naturalHeight !== height) throw new Error('Invalid image size');
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  canvas.getContext('2d').drawImage(img,0,0);
  return canvas;
}

async function grid(file, width, height) {
  const canvas = await image(file,width,height);
  const pixels = canvas.getContext('2d').getImageData(0,0,width,height).data;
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
    const value = values[i];
    if (isSnow(value)) pixels.data.set([243,250,255,225],i*4);
    else if (value === CLOUD || value === UNKNOWN) pixels.data.set([123,110,162,154],i*4);
  }
  context.putImageData(pixels,0,0);
  return canvas;
}

export function setupSnow(map, getCamera) {
  const toggle = $('#snow-toggle'), panel = $('#snow-panel');
  const mode = $('#snow-mode'), dates = $('#snow-date');
  const source = $('#snow-source'), legend = $('#snow-key');
  const message = $('#snow-message'), reading = $('#snow-reading');
  const url = new URL(location.href);
  const requested = url.searchParams.get('snow');
  let index, composite, waterOpacity, rendererReady = false, frame, sequence = 0;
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
    const state = isSnow(value) ? 'Snow detected' : value === 0 ? 'No snow detected' :
      value === WATER ? 'Water' : value === CLOUD ? 'Cloud cover' : 'No observation';
    const day = frame.days[frame.ages?.[position] || 0].date;
    reading.textContent = 'Near camera · ' + state + ' · ' + short(day);
  }

  function saveLocation() {
    const next = new URL(location.href);
    if (panel.hidden) next.searchParams.delete('snow');
    else next.searchParams.set('snow', mode.value === 'week' ? 'latest' : dates.value);
    if (panel.hidden || mode.value !== 'color') next.searchParams.delete('snowView');
    else next.searchParams.set('snowView','color');
    if (next.href !== location.href) history.replaceState(null,'',next);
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
    const week = mode.value === 'week', color = mode.value === 'color';
    const record = index.days.find(day => day.date === dates.value);
    const days = week ? recentDays(index) : [record];
    const [width,height] = index.size;
    dates.hidden = week;
    $('#snow-range').hidden = !week;
    source.href = worldview(days[0].date,color);
    source.title = 'Open ' + full(days[0].date) + ' in NASA Worldview';
    saveLocation();
    if (rendererReady) remove();
    frame = null;
    report();
    legend.hidden = true;
    message.textContent = 'Loading observations…';
    try {
      if (!rendererReady) return;
      let canvas;
      if (color) {
        canvas = await image(record.trueColor,width*2,height*2);
      } else {
        if (week && !composite) composite = latestClear(await Promise.all(days.map(getGrid)));
        const data = week ? composite : {values:await getGrid(record)};
        if (sequence !== task) return;
        frame = {...data,days};
        canvas = overlay(data.values,width,height);
      }
      if (sequence !== task) return;
      map.addSource('snow-raster',{type:'canvas',canvas,animate:false,coordinates:corners(index)});
      map.addLayer({id:'snow-cover',type:'raster',source:'snow-raster',paint:{
        'raster-opacity':color ? .94 : 1, 'raster-fade-duration':0,
      }},'light');
      // Lake surfaces retain their map color even when the satellite footprint
      // includes land along the shoreline.
      waterOpacity = map.getPaintProperty('lakes','fill-opacity');
      map.setPaintProperty('lakes','fill-opacity',1);
      const stamp = $('#snow-stamp');
      stamp.textContent = 'NASA VIIRS · ' + (week ? $('#snow-range').textContent : full(record.date));
      stamp.hidden = false;
      legend.hidden = color;
      report();
      message.textContent = color ? 'True color includes clouds.' :
        (week ? 'Latest clear observation per location.' : 'Daily ground cover.');
    } catch (error) {
      if (sequence !== task) return;
      remove();
      frame = null;
      report();
      message.textContent = 'Image unavailable. Try another date.';
    }
  }

  async function enable() {
    const task = ++sequence;
    panel.hidden = false;
    toggle.setAttribute('aria-pressed','true');
    message.textContent = 'Loading observations…';
    try {
      if (!index) {
        const response = await fetch(new URL('latest.json',api),{cache:'no-cache'});
        if (!response.ok) throw new Error('Missing snow index');
        const result = verifyIndex(await response.json());
        if (task !== sequence) return;
        index = result;
        dates.replaceChildren(...index.days.map(day => new Option(full(day.date),day.date)));
        const hasDay = index.days.some(d=>d.date===requested);
        dates.value = hasDay ? requested : index.latest;
        mode.value = hasDay ? (url.searchParams.get('snowView')==='color' ? 'color' : 'day') : 'week';
        const days = recentDays(index);
        $('#snow-range').textContent = days.length === 1 ? full(days[0].date) :
          short(days.at(-1).date)+' – '+full(days[0].date);
        const expired = requested && requested !== 'latest' && !hasDay;
        $('#snow-warning').textContent = (expired ? 'Requested date unavailable. Showing latest. ' : '') +
          (isStale(index) ? 'Update overdue. Last observation '+full(index.latest)+'.' : '');
        $('#snow-options').hidden = false;
      }
      render();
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
  if (requested) enable();
  return {
    ready() {
      rendererReady = true;
      if (!panel.hidden && index) render();
    },
    update: report,
    destroy() { ++sequence; rendererReady=false; toggle.onclick=null; panel.hidden=true; },
  };
}
