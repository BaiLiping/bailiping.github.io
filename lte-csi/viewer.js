'use strict';

const chart = document.querySelector('#chart');
const selector = document.querySelector('#symbol');
const portButtons = [...document.querySelectorAll('.legend button')];
const details = document.querySelector('#measurements');
const narrow = matchMedia('(max-width: 670px)');
const palette = ['#007a74', '#3455b2'];
let captures, current, ports;

// Each stored triple is a subcarrier number and the real and imaginary parts
// of one measured reference tone's channel estimate. Normalize per port and symbol.
function readPort([id, samples]) {
  const power = samples.reduce((sum, [, re, im]) => sum + re * re + im * im, 0) / samples.length;
  const points = samples.map(([k, re, im]) => ({
    k, re, im, offset: k * 0.015,
    magnitude: 10 * Math.log10((re * re + im * im) / power),
    phase: Math.atan2(im, re)
  }));
  return {id, points};
}

function trace(port, i, phase) {
  return {
    type: 'scatter', mode: 'markers', name: 'Port ' + port.id,
    visible: portButtons[i].getAttribute('aria-pressed') === 'true',
    x: port.points.map(p => p.offset),
    y: port.points.map(p => phase ? p.phase : p.magnitude),
    yaxis: phase ? 'y2' : 'y',
    customdata: port.points.map(p => [p.k, p.re, p.im, p.magnitude, p.phase]),
    marker: {
      size: narrow.matches ? 4.7 : 6, opacity: .88,
      color: palette[i], symbol: i ? 'diamond' : 'circle'
    },
    hovertemplate: '<b>%{fullData.name} · k = %{customdata[0]:.0f}</b>' +
      '<br>Offset %{x:.3f} MHz<br>Magnitude %{customdata[3]:.2f} dB' +
      '<br>Phase %{customdata[4]:.3f} rad<br>Real %{customdata[1]:.3f} · Imag %{customdata[2]:.3f}<extra></extra>'
  };
}

function draw() {
  const small = narrow.matches;
  const axis = {gridcolor: '#dfe8ed', zerolinecolor: '#a0b6c4', automargin: true};
  const width = current.mhz === 2655 ? 4.65 : 7;
  const data = ports.flatMap((p, i) => [trace(p, i, false), trace(p, i, true)]);
  const layout = {
    autosize: true, showlegend: false, hovermode: 'closest',
    margin: {l: small ? 48 : 70, r: small ? 9 : 22, t: 28, b: 48},
    font: {family: 'system-ui, sans-serif', size: small ? 11 : 13, color: '#122b42'},
    hoverlabel: {bgcolor: '#132c40', font: {color: 'white', size: 12}},
    xaxis: {...axis, range: [-width, width], anchor: 'y2', dtick: 2,
      title: {text: 'Frequency offset from carrier (MHz)', standoff: 8},
      showspikes: true, spikemode: 'across', spikethickness: 1, spikecolor: '#8197a4'},
    yaxis: {...axis, domain: [.565, 1], title: {text: 'Relative magnitude (dB)', standoff: 6}},
    yaxis2: {...axis, domain: [0, .435], range: [-3.4, 3.4],
      title: {text: 'Wrapped phase (rad)', standoff: 6},
      tickvals: [-Math.PI, -Math.PI / 2, 0, Math.PI / 2, Math.PI],
      ticktext: ['−π', '−π/2', '0', 'π/2', 'π']}
  };
  return Plotly.react(chart, data, layout, {
    responsive: true, displaylogo: false, scrollZoom: false,
    displayModeBar: small ? false : 'hover', modeBarButtonsToRemove: ['lasso2d','select2d'],
    toImageButtonOptions: {format: 'png', scale: 2, filename: 'LTE-CSI'}
  });
}

function updateTable() {
  const body = document.querySelector('tbody');
  body.replaceChildren();
  if (!details.open) return;
  ports.forEach(({id, points}, i) => {
    if (portButtons[i].getAttribute('aria-pressed') !== 'true') return;
    for (const p of points) {
      const row = body.insertRow();
      for (const value of [id, p.k, p.offset.toFixed(3), p.magnitude.toFixed(2),
                          p.phase.toFixed(3), p.re.toFixed(4), p.im.toFixed(4)]) {
        row.insertCell().textContent = value;
      }
    }
  });
  document.querySelector('.numbers').scrollTop = 0;
}

const carrier = document.querySelector('#carrier');
const framePort = document.querySelector('#frame-port');
const timeline = document.querySelector('#timeline');
const chosen = new Map();

// Normal cyclic prefix at 30.72 MHz: 2,048 samples per useful symbol,
// plus 160 for the first prefix of each slot and 144 for the other six.
function boundary(symbol) {
  const local = symbol % 7;
  return (Math.floor(symbol / 7) * 15360 + local * 2192 + (local ? 16 : 0)) / 30720;
}

function viewKey(mhz, sf) {
  return mhz + '/' + sf;
}

// A column always comes from one burst. Keep the last burst inspected for
// each subframe when the user visits a different position in the frame.
function frameEntries(mhz, sf, port) {
  const burst = chosen.get(viewKey(mhz, sf));
  return captures.filter(s => s.mhz === mhz && s.subframe === sf &&
    s.burst === burst && Object.hasOwn(s.ports, port));
}

function goToFrame(mhz, sf, port, time) {
  const entries = frameEntries(mhz, sf, port);
  const distance = s => Math.abs((boundary(s.symbol) + boundary(s.symbol + 1)) / 2 - time);
  const target = entries.reduce((a, b) => distance(a) <= distance(b) ? a : b);
  selectSymbol(captures.indexOf(target), port);
}

function initFrame() {
  for (const mhz of new Set(captures.map(s => s.mhz))) {
    carrier.add(new Option(mhz + ' MHz', mhz));
    for (let sf = 0; sf < 10; sf++) {
      // Prefer a burst with every measured pilot position available in this subframe.
      const options = captures.filter(s => s.mhz === mhz && s.subframe === sf);
      const count = s => options.filter(t => t.burst === s.burst).length;
      const best = options.reduce((a, b) => count(a) >= count(b) ? a : b);
      chosen.set(viewKey(mhz, sf), best.burst);
    }
  }
  for (let sf = 0; sf < 10; sf++) {
    const button = document.createElement('button');
    button.type = 'button';
    const canvas = document.createElement('canvas');
    canvas.width = 700;
    canvas.setAttribute('aria-hidden', 'true');
    button.append(canvas);
    button.addEventListener('click', event => {
      const box = button.getBoundingClientRect();
      const t = event.detail ? (event.clientX - box.left) / box.width : boundary(current.symbol);
      goToFrame(current.mhz, sf, framePort.value, t);
    });
    timeline.append(button);
  }
  carrier.addEventListener('change', () => {
    const mhz = Number(carrier.value);
    const port = mhz === 2655 ? String(Number(framePort.value) % 2) : framePort.value;
    goToFrame(mhz, current.subframe, port, boundary(current.symbol));
  });
  framePort.addEventListener('change', () => {
    goToFrame(current.mhz, current.subframe, framePort.value, boundary(current.symbol));
  });
}

function updateFrame(port) {
  chosen.set(viewKey(current.mhz, current.subframe), current.burst);
  const count = current.mhz === 2655 ? 2 : 4;
  if (framePort.options.length !== count) {
    framePort.replaceChildren(...Array.from({length: count}, (_, i) => new Option('Port ' + i, i)));
  }
  carrier.value = current.mhz;
  framePort.value = port;
  const span = current.mhz === 2655 ? '4.5' : '6.75';
  document.querySelector('#frequency').textContent = 'Offset ±' + span + ' MHz';
  for (const [sf, button] of Array.from(timeline.children).entries()) {
    const entries = frameEntries(current.mhz, sf, port);
    const active = sf === current.subframe;
    const label = 'Subframe ' + sf + ' · Burst ' + String(entries[0].burst).padStart(3, '0') +
      ' · Port ' + port + ' · Symbols ' + entries.map(s => s.symbol).join(', ');
    button.setAttribute('aria-label', label);
    button.setAttribute('aria-pressed', String(active));
    button.title = label;
    const canvas = button.firstChild;
    const n = entries[0].ports[port].length;
    canvas.height = n;
    const ctx = canvas.getContext('2d');
    for (const entry of entries) {
      const {points} = readPort([port, entry.ports[port]]);
      const left = Math.round(canvas.width * boundary(entry.symbol));
      const width = Math.round(canvas.width * boundary(entry.symbol + 1)) - left;
      points.forEach(({magnitude}, i) => {
        const dB = Math.min(6, Math.max(-12, magnitude));
        ctx.fillStyle = 'hsl(' + (220 - (dB + 12) * 11) + ' 77% 43%)';
        ctx.fillRect(left, n - i - 1, width, 1);
      });
      if (entry === current) {
        button.style.setProperty('--position', (left + width / 2) * 100 / canvas.width + '%');
      }
    }
  }
}

function selectSymbol(index, requestedPort) {
  const pos = (index + captures.length) % captures.length;
  selector.selectedIndex = pos;
  current = captures[pos];
  ports = Object.entries(current.ports).map(readPort);
  const selectedPort = requestedPort ?? framePort.value;
  updateFrame(Object.hasOwn(current.ports, selectedPort) ? selectedPort : ports[0].id);
  portButtons.forEach((button, i) => {
    button.querySelector('span').textContent = 'Port ' + ports[i].id;
    button.setAttribute('aria-pressed', 'true');
  });
  const time = i => (current.subframe + boundary(i)).toFixed(3);
  document.querySelector('#metadata').textContent =
    'Subframe ' + current.subframe + ' · ' + time(current.symbol) + '–' +
    time(current.symbol + 1) + ' ms · ' + ports[0].points.length + ' pilots per port';
  chart.setAttribute('aria-label', 'Magnitude and phase for ' + selector.selectedOptions[0].text +
    '. The pilot values table contains the measurements.');
  updateTable();
  return draw();
}

async function start() {
  const response = await fetch('pilots.json?v=frame-1');
  if (!response.ok) throw new Error('Pilot data unavailable');
  captures = await response.json();
  initFrame();
  let group;
  captures.forEach(({mhz, burst, subframe, symbol}, index) => {
    const label = mhz + ' MHz · Subframe ' + subframe;
    if (group?.label !== label) {
      group = document.createElement('optgroup');
      group.label = label;
      selector.append(group);
    }
    group.append(new Option(mhz + ' MHz · Burst ' + String(burst).padStart(3, '0') + ' · Symbol ' + symbol, index));
  });
  selector.addEventListener('change', () => selectSymbol(selector.selectedIndex));
  document.querySelector('#prev').addEventListener('click', () => selectSymbol(selector.selectedIndex - 1));
  document.querySelector('#next').addEventListener('click', () => selectSymbol(selector.selectedIndex + 1));
  document.querySelector('#reset').addEventListener('click', draw);
  portButtons.forEach((button, i) => button.addEventListener('click', () => {
    button.setAttribute('aria-pressed', String(button.getAttribute('aria-pressed') !== 'true'));
    if (portButtons.every(b => b.getAttribute('aria-pressed') === 'false')) {
      portButtons[1 - i].setAttribute('aria-pressed', 'true');
    }
    const visible = ports.filter((_, j) => portButtons[j].getAttribute('aria-pressed') === 'true');
    if (visible.length === 1) updateFrame(visible[0].id);
    updateTable();
    draw();
  }));
  details.addEventListener('toggle', updateTable);
  document.querySelector('#viewer').hidden = false;
  await selectSymbol(captures.findIndex(s => s.mhz === 2667.4 && s.burst === 10 && s.symbol === 8));
  document.querySelector('#status').hidden = true;
  narrow.addEventListener('change', draw);
}
start().catch(() => {
  document.querySelector('#viewer').hidden = true;
  document.querySelector('#status').textContent = 'The LTE measurements could not load. Reload the page to try again.';
});
