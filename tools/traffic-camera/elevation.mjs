import { colorAt, makeRelief, selectProfile, stops } from './relief.mjs';
import { profiles } from './profiles.mjs';

const $ = selector => document.querySelector(selector);
const scaleTop = stops.at(-1)[0];
const pct = n => (100*n) + '%';
const rgb = h => 'rgb(' + colorAt(h).join(',') + ')';

export function elevation(controller) {
  const map = controller.map;
  const shade = $('#shade');
  const units = $('#units');
  const key = $('#corridor');
  const slider = $('#trace');
  const panel = $('#profile');
  const toggle = $('#profile-toggle');
  let notifyProfile = () => {};
  let terrain, camera, metric = false, profile, point, route, low, high;

  const value = feet => Math.round(feet * (metric ? .3048 : 1)).toLocaleString('en-US');
  const label = feet => value(feet) + (metric ? ' m' : ' ft');
  const distance = miles => (miles * (metric ? 1.609344 : 1)).toFixed(1) + (metric ? ' km' : ' mi');

  function probe(feet, origin = 'Camera') {
    $('#probe').textContent = feet == null ? 'Outside area' : origin + ' · ' + value(feet);
    const pointer = $('#pointer');
    pointer.hidden = feet == null;
    if (feet != null) pointer.style.left = pct(Math.min(1, Math.max(0,feet/scaleTop)));
  }

  function showHeight() {
    $('#camera-height').textContent = camera ? '≈ ' + label(camera.feet) : '';
    probe(camera?.feet);
  }

  function setUnits() {
    units.textContent = metric ? 'm' : 'ft';
    units.setAttribute('aria-label', metric ? 'Switch to feet' : 'Switch to meters');
    const ticks = stops.map(([h]) => {
      const tick = document.createElement('span');
      tick.style.left = pct(h/scaleTop);
      tick.textContent = value(h) + (h === scaleTop ? '+' : '');
      return tick;
    });
    $('#ticks').replaceChildren(...ticks);
    showHeight();
    if (!panel.hidden) drawProfile(false);
  }

  function shadeMap() {
    if (!terrain) return;
    if (shade.checked) terrain.layer.addTo(map);
    else terrain.layer.remove();
    $('#map').classList.toggle('shaded', shade.checked);
    $('#scale').classList.toggle('off', !shade.checked);
  }

  $('#ramp').style.background = 'linear-gradient(to right,' + stops.map(([h,color]) =>
    color+' '+pct(h/scaleTop)).join(',') + ')';
  shade.addEventListener('change', shadeMap);
  units.onclick = () => { metric = !metric; setUnits(); };
  setUnits();

  if (map) {
    makeRelief(map).then(data => {
      terrain = data;
      shadeMap();
      const sample = e => probe(terrain.at(e.latlng), 'Map');
      map.on('mousemove click', sample);
      map.on('mouseout', showHeight);
    }).catch(() => {
      shade.checked = false;
      shade.disabled = true;
      $('#scale').classList.add('off');
      $('#scale').dataset.note = 'Terrain unavailable';
    });
  } else {
    shade.disabled = toggle.disabled = true;
    shade.checked = false;
  }

  for (const [id, data] of Object.entries(profiles)) key.add(new Option(data.title, id));

  function readProfile() {
    const index = Number(slider.value);
    const [lat, lng, feet] = profile.samples[index];
    const fraction = index / (profile.samples.length - 1);
    const readout = distance(profile.miles * fraction) + ' · ' + label(feet);
    $('#height').textContent = readout;
    slider.setAttribute('aria-valuetext', readout);
    $('#ruler').style.left = $('#sample').style.left = pct(fraction);
    $('#sample').style.top = pct((high-feet)/(high-low));
    point.setLatLng([lat,lng]);
    probe(feet, 'Profile');
    notifyProfile();
  }

  function drawProfile(reset) {
    profile = profiles[key.value];
    const heights = profile.samples.map(p => p[2]);
    low = Math.min(...heights) - 100;
    high = Math.max(...heights) + 100;
    slider.max = heights.length - 1;
    if (reset) {
      slider.value = heights.indexOf(Math.max(...heights));
      const path = profile.samples.map(([y,x]) => [y,x]);
      route?.remove();
      point?.remove();
      route = window.L.polyline(path, {color: '#173f54', weight: 4, interactive: false}).addTo(map);
      point = window.L.circleMarker(path[0], {radius: 7, fillColor: '#de4b0d', fillOpacity: 1,
        color: 'white', weight: 3, pane: 'tooltipPane', interactive: false}).addTo(map);
      controller.profile(path);
    }
    const line = heights.map((h,i) => (i ? 'L' : 'M') +
      (800*i/(heights.length-1)).toFixed(2) + ',' + (90*(high-h)/(high-low)).toFixed(2)).join('');
    $('#line').setAttribute('d',line);
    $('#profile-area').setAttribute('d',line+' L800,90 H0 Z');
    const boundaries = [low, ...stops.map(([h]) => h).filter(h => h > low && h < high), high];
    $('#height-fill').replaceChildren(...boundaries.map(h => {
      const stop = document.createElementNS('http://www.w3.org/2000/svg','stop');
      stop.setAttribute('offset',pct((h-low)/(high-low)));
      stop.setAttribute('stop-color',rgb(h));
      return stop;
    }));
    $('#from').textContent = profile.start + ' · ' + label(heights[0]);
    $('#to').textContent = profile.end + ' · ' + label(heights.at(-1));
    readProfile();
  }

  slider.oninput = readProfile;
  slider.onpointermove = event => {
    if (event.pointerType !== 'mouse') return;
    const rect = slider.getBoundingClientRect();
    slider.value = Math.round((event.clientX - rect.left)/rect.width * Number(slider.max));
    readProfile();
  };
  key.onchange = () => drawProfile(true);
  toggle.onclick = () => {
    panel.hidden = !panel.hidden;
    $('#routing-credit').hidden = panel.hidden;
    toggle.setAttribute('aria-expanded', String(!panel.hidden));
    if (panel.hidden) {
      route.remove();
      point.remove();
      controller.profile(null);
      notifyProfile();
      showHeight();
    } else drawProfile(true);
  };

  return {
    get path() { return panel.hidden ? null : profile?.samples; },
    get position() { return this.path?.[Number(slider.value)]; },
    onProfile(fn) { notifyProfile = fn; },
    probe(latlng) {
      if (!latlng) showHeight();
      else if (terrain) probe(terrain.at(latlng), 'Map');
    },
    select(c, filter, reset) {
      camera = c;
      showHeight();
      if (!c) {
        if (!panel.hidden) toggle.click();
        return;
      }
      const id = selectProfile(c,filter);
      if (panel.hidden) key.value = id;
      else if (reset || key.value !== id) {
        key.value = id;
        drawProfile(true);
      }
    },
  };
}
