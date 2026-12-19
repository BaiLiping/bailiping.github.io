'use strict';

const chart = document.querySelector('#chart');
const selector = document.querySelector('#symbol');
const portButtons = [...document.querySelectorAll('.legend button')];
const details = document.querySelector('details');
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

function selectSymbol(index) {
  const pos = (index + captures.length) % captures.length;
  selector.selectedIndex = pos;
  current = captures[pos];
  ports = Object.entries(current.ports).map(readPort);
  portButtons.forEach((button, i) => {
    button.querySelector('span').textContent = 'Port ' + ports[i].id;
    button.setAttribute('aria-pressed', 'true');
  });
  document.querySelector('#metadata').textContent =
    'Subframe ' + current.subframe + ' · ' + ports[0].points.length + ' pilots per port';
  chart.setAttribute('aria-label', 'Magnitude and phase for ' + selector.selectedOptions[0].text +
    '. The pilot values table contains the measurements.');
  updateTable();
  return draw();
}

async function start() {
  const response = await fetch('pilots.json');
  if (!response.ok) throw new Error('Pilot data unavailable');
  captures = await response.json();
  captures.forEach(({mhz, burst, symbol}, index) => {
    selector.add(new Option(mhz + ' MHz · Burst ' + String(burst).padStart(3, '0') + ' · Symbol ' + symbol, index));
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
