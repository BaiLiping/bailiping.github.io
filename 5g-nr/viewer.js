'use strict';

const $ = id => document.getElementById(id);
const slider = $('poll');
const signals = ['nr', 'lte'];
const metrics = [
  {id: 'power', field: 'rsrp_dbm', unit: 'dBm', ticks: [-110, -108, -106, -104, -102, -100]},
  {id: 'quality', field: 'rsrq_db', unit: 'dB', ticks: [-20, -18, -16, -14]}
];
let samples, visible, selected = 2;
const value = n => n == null ? '—' : String(n).replace('-', '−');
const serving = s => s.radio === 'LTE+NR' ? 'LTE + 5G' : 'LTE only';
const enabled = id => $(id).getAttribute('aria-pressed') === 'true';

// This file contains only elapsed times, radio labels and numeric fields.
// A blank in the phone report must stay blank, even when 5G is connected.
function parse(text) {
  const [header, ...lines] = text.trim().split(/\r?\n/);
  const fields = header.split(',');
  return lines.map(line => {
    const row = line.split(',');
    const s = {t: Number(row[0]), radio: row[1]};
    for (const id of signals) {
      s[id] = {};
      for (const {field} of metrics) {
        const name = (id === 'nr' ? 'nr_ss_' : 'lte_') + field;
        const raw = row[fields.indexOf(name)];
        s[id][field] = raw ? Number(raw) : null;
      }
    }
    return s;
  });
}

function svg(tag, attrs, content) {
  const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k,v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (content !== undefined) el.textContent = content;
  return el;
}

function scale(chart) {
  const end = enabled('start') ? 5 : samples.at(-1).t;
  const pixels = (chart.clientWidth - 66) / end;
  return {x: t => 45 + t * pixels, time: px => (px - 45) / pixels};
}

function draw({id, field, ticks}) {
  const chart = $(id);
  const {x} = scale(chart);
  const w = chart.clientWidth, bottom = chart.clientHeight - 28;
  const y = n => bottom - (n - ticks[0]) / (ticks.at(-1) - ticks[0]) * (bottom - 14);
  const grid = svg('g', {});
  for (const n of ticks) {
    grid.append(svg('line', {class:'grid', x1:45, x2:w-21, y1:y(n), y2:y(n)}),
      svg('text', {x:37, y:y(n)+4, 'text-anchor':'end'}, value(n)));
  }
  const step = enabled('start') ? 1 : w < 500 ? 15 : 10;
  for (let t = 0; t <= (enabled('start') ? 5 : 60); t += step) {
    grid.append(svg('line', {class:'grid', x1:x(t), x2:x(t), y1:14, y2:bottom}),
      svg('text', {x:x(t), y:bottom+20, 'text-anchor':'middle'}, t));
  }
  chart.replaceChildren(grid, svg('line', {class:'cursor', y1:6, y2:bottom+4}));
  // Join only equal consecutive readings. A step between polls has unknown timing.
  const radius = Math.min(4.5, (w - 66) / visible.length * .32);
  for (const radio of signals.filter(enabled)) {
    const group = svg('g', {class:radio});
    let last = null, path = '';
    for (const [i,s] of visible.entries()) {
      const reading = s[radio][field];
      if (reading === null) { last = null; continue; }
      const cx = x(s.t), cy = y(reading);
      if (last === reading) path += ' L' + cx + ' ' + cy;
      else path += ' M' + cx + ' ' + cy;
      const shape = radio === 'nr'
        ? svg('circle', {cx, cy, r:radius})
        : svg('rect', {x:cx-radius*.85, y:cy-radius*.85, width:radius*1.7, height:radius*1.7,
            transform:'rotate(45 '+cx+' '+cy+')'});
      shape.classList.add('marker');
      shape.dataset.poll = i;
      group.append(shape);
      last = reading;
    }
    group.prepend(svg('path', {class:'guide', d:path}));
    chart.append(group);
  }
  chart.append(svg('g', {class:'highlight'}));
}

function select(i) {
  selected = Math.min(visible.length - 1, Math.max(i,0));
  const s = visible[selected];
  slider.value = selected;
  $('prev').disabled = selected === 0;
  $('next').disabled = selected === samples.length - 1;
  $('time').value = s.t.toFixed(3) + ' s';
  $('counter').textContent = 'Poll ' + (selected+1) + ' of ' + samples.length;
  $('serving').textContent = serving(s);
  const label = [$('time').value, serving(s)];
  for (const {id,field,unit} of metrics) {
    const chart = $(id);
    const cx = scale(chart).x(s.t);
    const cursor = chart.querySelector('.cursor');
    cursor.setAttribute('x1',cx);
    cursor.setAttribute('x2',cx);
    const layer = chart.querySelector('.highlight');
    const caption = $(id+'-values');
    layer.replaceChildren();
    caption.replaceChildren();
    for (const radio of signals.filter(enabled)) {
      const name = radio === 'nr' ? '5G NR' : 'LTE';
      const n = s[radio][field];
      const readout = document.createElement('span');
      readout.className = radio;
      readout.textContent = name + '  ' + (n === null ? '—' : value(n) + ' ' + unit);
      caption.append(readout);
      label.push(name + ' ' + id + ' ' + (n === null ? 'unavailable' : n + ' ' + unit));
      if (n !== null) {
        const point = chart.querySelector('.' + radio + ' [data-poll="' + selected + '"]');
        const cy = point.getBBox().y + point.getBBox().height / 2;
        layer.append(svg('circle', {class:radio+' active',cx,cy,r:6}));
      }
    }
  }
  slider.setAttribute('aria-valuetext', label.join(', '));
  document.querySelector('#samples tbody tr[aria-current]')?.removeAttribute('aria-current');
  document.querySelector('#samples tbody').rows[selected].setAttribute('aria-current','true');
}

function refresh() {
  if (!$('power').clientWidth) return;
  visible = enabled('start') ? samples.filter(s => s.t <= 5) : samples;
  slider.max = visible.length - 1;
  metrics.forEach(draw);
  select(selected);
}

function showTable() {
  const body = document.querySelector('#samples tbody');
  for (const s of samples) {
    const row = body.insertRow();
    const readings = signals.flatMap(id => metrics.map(m => value(s[id][m.field])));
    for (const entry of [s.t.toFixed(3), serving(s), ...readings]) row.insertCell().textContent = entry;
  }
}

async function start() {
  $('status').textContent = 'Loading measurements…';
  const res = await fetch('measurements.csv');
  if (!res.ok) throw new Error('Missing recording');
  samples = parse(await res.text());
  showTable();
  $('viewer').hidden = false;
  refresh();
  $('status').hidden = true;
  $('prev').onclick = () => select(selected-1);
  $('next').onclick = () => {
    if (selected === visible.length - 1 && enabled('start')) $('all').click();
    select(selected+1);
  };
  slider.oninput = () => select(Number(slider.value));
  for (const id of ['start','all']) {
    $(id).onclick = () => {
      for (const key of ['start','all']) $(key).setAttribute('aria-pressed', String(key === id));
      refresh();
    };
  }
  for (const id of signals) {
    $(id).onclick = () => {
      $(id).setAttribute('aria-pressed',String(!enabled(id)));
      if (!signals.some(enabled)) $(signals.find(key => key !== id)).setAttribute('aria-pressed','true');
      refresh();
    };
  }
  for (const {id} of metrics) {
    const chart = $(id);
    function inspect(event) {
      const t = scale(chart).time(event.clientX-chart.getBoundingClientRect().left);
      const nearest = visible.reduce((a,b) => Math.abs(a.t-t)<=Math.abs(b.t-t) ? a : b);
      const index = visible.indexOf(nearest);
      if (index !== selected) select(index);
    }
    chart.addEventListener('pointermove', e => { if (e.pointerType === 'mouse') inspect(e); });
    chart.addEventListener('click', inspect);
  }
  new ResizeObserver(refresh).observe($('power'));
}

// The phone recording and the synchronization blocks came from different receivers.
function showSource() {
  const phone = location.hash === '#phone';
  $('board-view').hidden = phone;
  $('phone-view').hidden = !phone;
  $('board-link').removeAttribute('aria-current');
  $('phone-link').removeAttribute('aria-current');
  $(phone ? 'phone-link' : 'board-link').setAttribute('aria-current', 'page');
  document.querySelector('h1').textContent = phone ? '5G NR Signal Viewer' : '5G NR CSI Viewer';
  $('subtitle').textContent = phone ? 'Xiaomi 15 · USB recording · 61 polls over 60.09 s' :
    'ESP32-C5 · 2680.85 MHz synchronization block · 15 kHz subcarrier spacing';
  if (phone && samples) refresh();
}
showSource();
window.addEventListener('hashchange', showSource);

start().catch(() => {
  $('viewer').hidden = true;
  $('status').hidden = false;
  $('status').textContent = 'Could not load the recording. Reload the page or download the CSV below.';
});
