import { colorAt, selectProfile, stops } from './relief.mjs?v=31';
import { resorts } from './resorts.mjs';
import { skiProfiles } from './ski-profiles.mjs';
import { profiles as local } from './profiles.mjs?v=28';
import { drives } from './drives.mjs?v=15';

const profiles = {...local, ...skiProfiles, ...drives};

const $ = selector => document.querySelector(selector);
const scaleTop = stops.at(-1)[0];
const pct = n => (100*n) + '%';
const rgb = h => 'rgb(' + colorAt(h).join(',') + ')';

export function elevation() {
  const shade = $('#shade');
  const units = $('#units');
  const key = $('#corridor');
  const slider = $('#trace');
  const panel = $('#profile');
  const toggle = $('#profile-toggle');
  let notifyProfile = () => {};
  let camera, metric = false, profile, low, high, skiTrack = null, activeDrive, resort;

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

  $('#ramp').style.background = 'linear-gradient(to right,' + stops.map(([h,color]) =>
    color+' '+pct(h/scaleTop)).join(',') + ')';
  shade.addEventListener('change', () => $('#scale').classList.toggle('off', !shade.checked));
  units.onclick = () => { metric = !metric; setUnits(); };
  setUnits();

  for (const [id, data] of Object.entries(profiles)) key.add(new Option(data.title, id));

  function readProfile() {
    const index = Number(slider.value);
    const feet = profile.samples[index][2];
    const fraction = index / (profile.samples.length - 1);
    const readout = distance(profile.miles * fraction) + ' · ' + label(feet);
    $('#height').textContent = readout;
    slider.setAttribute('aria-valuetext', readout);
    $('#ruler').style.left = $('#sample').style.left = pct(fraction);
    $('#sample').style.top = pct((high-feet)/(high-low));
    probe(feet, 'Profile');
    notifyProfile();
  }

  function drawProfile(reset) {
    profile = skiTrack || activeDrive || profiles[key.value];
    $('#routing-credit').hidden = panel.hidden || Boolean(skiTrack) || Boolean(resorts[key.value]);
    const heights = profile.samples.map(p => p[2]);
    low = Math.min(...heights) - 100;
    high = Math.max(...heights) + 100;
    slider.max = heights.length - 1;
    if (reset) {
      slider.value = heights.indexOf(Math.max(...heights));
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
      notifyProfile();
      showHeight();
    } else drawProfile(true);
  };

  return {
    get path() { return panel.hidden ? null : profile?.samples; },
    get position() { return this.path?.[Number(slider.value)]; },
    onProfile(fn) { notifyProfile = fn; },
    probeMap(feet) { probe(feet, 'Map'); },
    showHeight,
    setTrack(track) {
      if (skiTrack === track) return;
      skiTrack = track;
      key.querySelector('option[value="ski"]')?.remove();
      if (track) key.add(new Option(track.name,'ski'));
      key.value = track ? 'ski' : resort;
      if (!panel.hidden) drawProfile(true);
    },
    select(c, filter, reset, drive) {
      resort = resorts[filter] ? filter : null;
      activeDrive = drive;
      if (skiTrack) {
        skiTrack = null;
        key.querySelector('option[value="ski"]')?.remove();
      }
      camera = c;
      showHeight();
      key.disabled = Boolean(resort) || Object.hasOwn(drives,filter);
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
