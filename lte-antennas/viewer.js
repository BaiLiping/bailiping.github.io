'use strict';

const $ = id => document.getElementById(id);
const endpoint = 'http://127.0.0.1:8768/api/';
let view = 'saved';
const palette = ['#0067ed', '#dd6000', '#008b7b', '#984bdd'];
const marks = [
  '<circle cx="6" cy="6" r="5.2"/>',
  '<rect x="1" y="1" width="10" height="10" rx=".7"/>',
  '<path d="M6 0 12 6 6 12 0 6Z"/>',
  '<path d="M6 0 12 11 0 11Z"/>'
];
const labels = ['Phase (rad)', 'Linear magnitude', 'In-phase component', 'Quadrature component'];
const units = ['rad', '', '', ''];
const pathControls = palette.map((color, index) => {
  const b = document.createElement('button');
  b.innerHTML = '<span class="rx-name"><svg aria-hidden="true" viewBox="0 0 12 12"><g stroke="none" fill="' +
    color + '">' + marks[index] + '</g></svg>RX' + index +
    '<svg aria-hidden="true"><use href="#eye"/></svg></span>' +
    '<span class="value"><strong>—</strong><small></small></span>';
  b.disabled = true;
  b.setAttribute('aria-pressed', 'true');
  $('paths').append(b);
  b.onclick = () => {
    shown[index] = !shown[index];
    if (!shown.some(Boolean)) shown.fill(true);
    render();
  };
  return b;
});
const metricButtons = [...$('metrics').children];
const shown = [true, true, true, true];
let metric = 0, tone = 0, frame = null, paused = false, watching = false;
let timer, controller, generation = 0, xPositions = [];
const text = (id, value) => {
  if ($(id).textContent !== value) $(id).textContent = value;
};
const format = (v, places=3) => {
  if (v == null || !Number.isFinite(v)) return '—';
  if (v !== 0 && (Math.abs(v) < 10**-places || Math.abs(v) >= 10000)) return v.toExponential(2);
  return v.toFixed(places).replace('-', '−');
};
const phase = ([i, q]) => (i || q) ? Math.atan2(q, i) : null;
const delta = (a, b) => a === null || b === null ? null : Math.atan2(Math.sin(a-b), Math.cos(a-b));
const component = ([i, q]) => [phase([i,q]), Math.hypot(i,q), i, q][metric];

function draw() {
  const svg = $('plot');
  const w = svg.clientWidth, h = svg.clientHeight;
  if (!frame || !w || !h) return;
  const left = w < 550 ? 50 : 72, right = w - (w < 550 ? 22 : 36);
  const top = 36, bottom = h - 34;
  const traces = frame.rx.map(row => row.map(component));
  const values = traces.flat().filter(Number.isFinite);
  const scale = Math.max(...values.map(Math.abs)) || 1;
  const high = metric === 0 ? Math.PI : scale * 1.06;
  const low = metric === 1 ? 0 : -high;
  const keys = frame.tones, span = keys.at(-1) - keys[0];
  const x = k => span ? left + (right-left)*(k-keys[0])/span : (left+right)/2;
  const y = v => top + (bottom-top)*(high-v)/(high-low);
  xPositions = keys.map(x);
  const xt = xPositions[tone];
  const label = Math.max(left+12, Math.min(xt, w-49));
  const out = [];
  for (let j=0; j<=4; j++) {
    const v = high - j * (high - low) / 4;
    const lab = metric === 0 ? ['π', 'π/2', '0', '−π/2', '−π'][j] : format(v,2);
    out.push(`<path d="M${left} ${y(v)}H${right}" stroke="#c6d6e8" stroke-dasharray="6 4"/>
      <text x="${left-9}" y="${y(v)+4}" text-anchor="end">${lab}</text>`);
  }
  out.push(`<path d="M${left} ${top}V${bottom}H${right}" fill="none" stroke="#516783"/>`);
  const n = Math.min(keys.length-1, Math.max(1, Math.floor((right-left)/72)));
  let prevX = -Infinity;
  for (let j=0; j<=n; j++) {
    const k = keys[n ? Math.round((keys.length-1)*j/n) : 0];
    if (x(k)-prevX < 44) continue;
    out.push(`<text x="${x(k)}" y="${bottom+23}" text-anchor="middle">${k}</text>`);
    prevX = x(k);
  }
  out.push(`<path d="M${xt} 28V${bottom}" stroke="#081e40" stroke-dasharray="5 4"/>
    <rect x="${label-42}" y="0" width="84" height="26" fill="#052753" rx="4"/>
    <text x="${label}" y="18" fill="#fff" text-anchor="middle">k = ${keys[tone]}</text>`);
  for (const [channel, series] of traces.entries()) {
    if (!shown[channel]) continue;
    let path = '', dots = '';
    for (const [i,v] of series.entries()) {
      if (v === null) continue;
      const link = i > 0 && series[i-1] !== null && (metric !== 0 || Math.abs(v-series[i-1]) <= Math.PI);
      path += (link ? 'L' : 'M') + xPositions[i].toFixed(2) + ' ' + y(v).toFixed(2);
      const size = i === tone ? 1.08 : (series.length > 45 ? .34 : .62);
      dots += `<g transform="translate(${xPositions[i]} ${y(v)}) scale(${size}) translate(-6 -6)" fill="${i===tone ? palette[channel] : 'white'}" stroke-width="${1.4/size}">${marks[channel]}</g>`;
    }
    out.push(`<g stroke="${palette[channel]}"><path d="${path}" fill="none" stroke-width="1.7"/>${dots}</g>`);
  }
  svg.innerHTML = out.join('');
}

function render() {
  const active = frame !== null;
  $('reading').hidden = !active;
  $('empty').hidden = active;
  text('ready', active ? '4 of 4 paths' : '0 of 4 paths');
  text('symbol', active ? frame.mhz + ' MHz · TX' + frame.port + ' · Subframe ' + frame.subframe +
    ' · Symbol ' + frame.symbol : 'LTE downlink pilots');
  metricButtons.forEach((b,i) => b.setAttribute('aria-pressed', String(i === metric)));
  pathControls.forEach((b,i) => {
    b.disabled = !active;
    b.setAttribute('aria-pressed', String(shown[i]));
    b.querySelector('use').setAttribute('href', shown[i] ? '#eye' : '#off');
    b.querySelector('strong').textContent = active ? format(component(frame.rx[i][tone])) : '—';
    b.querySelector('small').textContent = active ? units[metric] : '';
  });
  if (!active) {
    $('plot').replaceChildren();
    $('values').replaceChildren();
    for (const id of ['sample','description','caption','position']) text(id,'');
    $('scrub').max = 0;
    return;
  }
  const toneId = frame.tones[tone];
  const offset = toneId * 15;
  text('caption', labels[metric] + ' by subcarrier');
  text('sample', (frame.kind === 'csi' ? 'Channel estimates' : 'Pilot I/Q') +
    ' · ' + frame.tones.length + ' tones · ' + offset + ' kHz from center · Sequence ' + frame.seq);
  text('position', 'k = ' + toneId);
  text('description', 'Subcarrier ' + toneId + ', ' + pathControls.map(b => b.innerText).join(', '));
  $('scrub').max = frame.tones.length-1;
  $('scrub').value = tone;
  $('scrub').setAttribute('aria-valuetext','Subcarrier ' + toneId);
  $('prev').disabled = tone === 0;
  $('next').disabled = tone === frame.tones.length-1;
  text('hold', paused ? 'Resume' : 'Pause');
  const ref = phase(frame.rx[0][tone]);
  $('values').innerHTML = frame.rx.map((row,i) => {
    const pair = row[tone], p = phase(pair);
    return '<tr><th>RX'+i+'</th>' + [...pair,Math.hypot(...pair),p,delta(p,ref)]
      .map(v => '<td>'+format(v,5)+'</td>').join('') + '</tr>';
  }).join('');
  draw();
}

function status(label, type) {
  text('source', label);
  $('source').dataset.state = type;
}

function empty(label, message, reason) {
  frame = null;
  paused = false;
  status(label, watching ? 'waiting' : 'off');
  text('message', message);
  text('reason', reason);
  render();
}

const signals = createSignalView();
function update(data) {
  const links = {'adb-only':'Connected by ADB', connected:'Connected by USB', 'no-adb':'ADB unavailable',
    authorize:'USB authorization required', offline:'USB disconnected', 'other-device':'Different device'};
  text('link', links[data.usb] ?? 'USB unchecked');
  if (view === 'phone') {
    if (data.status === 'signal') {
      const fresh = signals.receive(data);
      status(fresh ? 'Live LTE' : 'Cached LTE', fresh ? 'live' : 'waiting');
      return;
    }
    const reason = {
      'no-adb':'Install Android Platform Tools on the laptop.',
      authorize:'Unlock the phone and authorize USB debugging on this computer.',
      offline:'Connect the Xiaomi 15 by USB. The reader will retry automatically.',
      'other-device':'The attached phone is not recognized as a Xiaomi 15.'
    };
    status(data.status === 'disconnected' ? 'Waiting for USB' : 'No LTE reading', 'waiting');
    signals.clear(reason[data.usb] ?? 'Android has no valid LTE reading right now. The reader will retry automatically.');
    return;
  }
  if (data.status === 'disconnected') {
    const why = {'no-adb':'Install Android Platform Tools on this computer.',
      authorize:'Unlock the phone and authorize this computer for USB debugging.',
      'other-device':'The attached USB device is not recognized as a Xiaomi 15.'};
    return empty('Waiting for USB','Connect the Xiaomi 15',why[data.usb] ??
      'Connect the phone with USB debugging enabled. The reader will check again automatically.');
  }
  if (data.status !== 'streaming') {
    // A reader without an input pipe only checks USB. It cannot receive a symbol.
    if (data.status === 'no-source') {
      return empty('No pilot stream', 'USB connected · No pilot source',
        'Live I/Q or CSI for RX0–RX3 needs a separate modem exporter. Choose Phone signal for current LTE readings or Saved RX0–RX3 for the earlier four-path reports.');
    }
    const states = {
      ended: ['Pilot input closed', 'Restart the reader with a live pilot source to resume.'],
      stale: ['Pilot stream interrupted', 'No complete four-path symbol has arrived in the last two seconds. Previous readings have been cleared.'],
      waiting: ['Waiting for Xiaomi pilots', 'The input is open. Waiting for one LTE symbol with matching tones on RX0–RX3.']
    };
    const [heading, reason] = states[data.status] ?? ['Pilot source unavailable', 'No valid source is connected.'];
    return empty('No pilot stream', heading, reason +
      (data.rejected ? ' Rejected symbols · ' + data.rejected : ''));
  }
  const f = data.frame;
  if (!Array.isArray(f?.tones) || !f.tones.length || f.tones.length > 200 ||
      !f.tones.every(Number.isSafeInteger) || !Array.isArray(f.rx) || f.rx.length !== 4 ||
      !f.rx.every(row => Array.isArray(row) && row.length === f.tones.length &&
        row.every(p => Array.isArray(p) && p.length === 2 && p.every(Number.isFinite)))) {
    throw Error('Invalid pilot message');
  }
  if (paused) return;
  if (frame && frame.seq === f.seq) return;
  if (!frame || frame.tones.length !== f.tones.length) tone = Math.floor(f.tones.length/2);
  frame = f;
  status('Live pilots', 'live');
  render();
}

async function poll(token) {
  if (!watching || token !== generation || document.hidden) return;
  const req = new AbortController();
  controller = req;
  const deadline = setTimeout(() => req.abort(), 3100);
  try {
    const response = await fetch(endpoint + (view === 'phone' ? 'signal' : 'pilots'), {headers: {'X-Pilot-View':'1'}, cache:'no-store',
      credentials:'omit', referrerPolicy:'no-referrer', redirect:'error',
      targetAddressSpace:'loopback', signal:req.signal});
    if (!response.ok) throw Error('Reader unavailable');
    const data = await response.json();
    if (token === generation) update(data);
  } catch {
    if (token === generation) {
      text('link','USB unchecked');
      const note = 'Run the latest local reader with --public-page and allow local network access. The viewer will retry automatically.';
      if (view === 'phone') {
        status('Reader offline','waiting');
        signals.clear(note);
      } else empty('Reader offline','Waiting for the local reader',note);
    }
  } finally {
    clearTimeout(deadline);
    if (watching && token === generation) timer = setTimeout(() => poll(token), frame ? 120 : 1100);
  }
}

function connect(on) {
  watching = on;
  generation++;
  clearTimeout(timer);
  controller?.abort();
  $('connect').querySelector('span').textContent = on ? 'Disconnect' : 'Connect live';
  if (view !== 'pilots') {
    if (frame) { frame = null; paused = false; render(); }
    const archive = view === 'saved';
    text('link',archive ? 'Band 38' : 'USB unchecked');
    text('ready',archive ? '4 receive paths' : 'Phone summary');
    if (archive) { status('Saved example','off'); return; }
    const running = on && !document.hidden;
    status(running ? 'Checking USB' : on ? 'Suspended' : 'Disconnected',running ? 'waiting' : 'off');
    signals.clear(running ? 'Reading the LTE signal from your phone…' : 'Choose Connect live to read this phone’s current LTE signal.');
    if (running) poll(generation);
    return;
  }
  text('link','USB unchecked');
  if (on && !document.hidden) {
    empty('Checking USB','Checking the Xiaomi connection','Looking for the local pilot reader.');
    poll(generation);
  } else {
    empty(on ? 'Suspended' : 'Disconnected','Connect the local reader','Choose Connect live to check your phone using the local reader.');
  }
}
function select(i) {
  if (!frame) return;
  tone = Math.max(0, Math.min(i, frame.tones.length - 1));
  render();
}
function showView(name, live) {
  view = name;
  for (const button of $('views').children) {
    button.setAttribute('aria-pressed',String(button.dataset.view === name));
  }
  $('signals').hidden = name === 'pilots';
  $('pilots').hidden = $('pilotHelp').hidden = name !== 'pilots';
  if (name !== 'pilots') signals.enter(name === 'saved');
  else signals.clear('');
  connect(live && name !== 'saved');
}
for (const button of $('views').children) {
  button.onclick = () => {
    if (view !== button.dataset.view) showView(button.dataset.view,true);
  };
}
$('connect').onclick = () => view === 'saved' ? showView('phone',true) : connect(!watching);
$('how').onclick = () => {
  $('setup').open = true;
  $('setup').querySelector('summary').focus();
  $('setup').scrollIntoView({block:'nearest'});
};
metricButtons.forEach((b,i) => b.onclick = () => { metric = i; render(); });
$('prev').onclick = () => select(tone-1);
$('next').onclick = () => select(tone+1);
$('scrub').oninput = e => select(Number(e.target.value));
$('hold').onclick = () => {
  paused = !paused;
  status(paused ? 'Paused' : 'Live pilots', paused ? 'waiting' : 'live');
  render();
};
function point(e) {
  if (!frame) return;
  const x = e.clientX - $('plot').getBoundingClientRect().left;
  const match = xPositions.reduce((closest,p,i) => Math.abs(x-p)<Math.abs(x-xPositions[closest]) ? i : closest,0);
  if (tone !== match) select(match);
}
$('plot').onpointerdown = point;
$('plot').onpointermove = e => { if (e.pointerType === 'mouse' || e.buttons) point(e); };
new ResizeObserver(draw).observe($('plot'));
document.addEventListener('visibilitychange', () => { if (watching) connect(true); });
window.addEventListener('pagehide', () => connect(false));
function openView() {
  const local = location.origin === 'http://127.0.0.1:8768';
  const live = location.hash === '#live' || (local && location.hash !== '#saved');
  showView(location.hash === '#pilots' ? 'pilots' : live ? 'phone' : 'saved', true);
}
window.addEventListener('hashchange', openView);
openView();
