'use strict';

(() => {
  const plot = document.querySelector('#response');
  const buttons = [...document.querySelectorAll('#bursts button')];
  const symbols = [...document.querySelectorAll('#symbols button')];
  const details = document.querySelector('#pilots');
  const small = matchMedia('(max-width: 670px)');
  const colors = {A:'#007a74', B:'#3455b2'};
  let measurements, symbol = 1;

  function trace(burst, points, phase) {
    return {
      type: 'scatter', mode: 'markers', name: 'Burst ' + burst,
      x: points.map(p => p.offset),
      y: points.map(p => phase ? p.phase : p.db),
      yaxis: phase ? 'y2' : 'y',
      customdata: points.map(p => [p.k, p.re, p.im, p.db, p.phase]),
      marker: {size: small.matches ? 5.5 : 7, opacity: .9, color: colors[burst],
        symbol: burst === 'A' ? 'circle' : 'diamond'},
      hovertemplate: '<b>%{fullData.name} · k = %{customdata[0]:.0f}</b>' +
        '<br>Offset %{x:.3f} MHz<br>Magnitude %{customdata[3]:.2f} dB' +
        '<br>Phase %{customdata[4]:.3f} rad<br>Real %{customdata[1]:.3f} · Imag %{customdata[2]:.3f}<extra></extra>'
    };
  }

  function table(points) {
    const body = document.querySelector('#pilot-body');
    body.replaceChildren();
    if (!details.open) return;
    for (const p of points) {
      const row = body.insertRow();
      for (const v of [p.burst, p.k, p.offset.toFixed(3), p.db.toFixed(2), p.phase.toFixed(3),
                       p.re.toFixed(4), p.im.toFixed(4)]) row.insertCell().textContent = v;
    }
    details.querySelector('.scroll').scrollTop = 0;
  }

  function displayed() {
    return measurements.filter(p => p.symbol === symbol &&
      buttons.some(b => b.value === p.burst && b.getAttribute('aria-pressed') === 'true'));
  }

  function draw() {
    if (!measurements || document.querySelector('#board-view').hidden || !plot.clientWidth) return;
    const points = displayed();
    table(points);
    const traces = [];
    for (const {value} of buttons) {
      const subset = points.filter(p => p.burst === value);
      if (subset.length) traces.push(trace(value, subset, false), trace(value, subset, true));
    }
    const label = symbol === 3 ? '60 pilots · Burst A ended before this symbol was complete.' :
      symbol === 2 ? '24 pilots per burst · Pilots occupy the two outer bands.' :
      '60 pilots per burst · Symbol 1';
    document.querySelector('#symbol-info').textContent = label;
    plot.setAttribute('aria-label', 'Magnitude and phase for symbol ' + symbol +
      ' on ' + points.length + ' pilots. See Inspect pilot values for individual measurements.');
    const axis = {gridcolor:'#dfe8ed', zerolinecolor:'#a0b6c4', automargin:true};
    const layout = {
      autosize:true, showlegend:false, hovermode:'closest',
      margin:{l:small.matches ? 48 : 70, r:small.matches ? 12 : 22, t:24, b:48},
      font:{family:'system-ui, sans-serif', size:small.matches ? 11 : 13, color:'#122b42'},
      hoverlabel:{bgcolor:'#132c40', font:{color:'white', size:12}},
      xaxis:{...axis, range:[-1.86,1.86], anchor:'y2', dtick:small.matches ? 1 : .5,
        title:{text:'Offset from synchronization center (MHz)', standoff:8},
        showspikes:true, spikemode:'across', spikethickness:1, spikecolor:'#8197a4'},
      yaxis:{...axis, domain:[.565,1], title:{text:'Relative magnitude (dB)',standoff:6}},
      yaxis2:{...axis, domain:[0,.435], range:[-3.4,3.4], title:{text:'Wrapped phase (rad)',standoff:6},
        tickvals:[-Math.PI,-Math.PI/2,0,Math.PI/2,Math.PI], ticktext:['−π','−π/2','0','π/2','π']}
    };
    return Plotly.react(plot, traces, layout, {
      responsive:false, displaylogo:false, scrollZoom:false, displayModeBar:small.matches ? false : 'hover',
      modeBarButtonsToRemove:['lasso2d','select2d'],
      toImageButtonOptions:{format:'png',scale:2,filename:'5g-nr-channel'}
    });
  }

  function choose(n) {
    symbol = n;
    symbols.forEach(b => b.setAttribute('aria-pressed',String(Number(b.value) === n)));
    for (const b of buttons) {
      b.disabled = !measurements.some(p => p.symbol === n && p.burst === b.value);
      b.setAttribute('aria-pressed',String(!b.disabled));
    }
    return draw();
  }

  async function start() {
    const res = await fetch('channel.csv');
    if (!res.ok) throw new Error('Pilot data unavailable');
    measurements = (await res.text()).trim().split(/\r?\n/).slice(1).map(line => {
      const [burst, sym, k, khz, re, im, db, phase] = line.split(',');
      return {burst, symbol:Number(sym), k:Number(k), offset:Number(khz)/1000,
        re:Number(re), im:Number(im), db:Number(db), phase:Number(phase)};
    });
    for (const b of symbols) b.addEventListener('click', () => choose(Number(b.value)));
    for (const b of buttons) b.addEventListener('click', () => {
      const other = buttons.find(btn => btn !== b);
      if (other.disabled) return;
      const hide = b.getAttribute('aria-pressed') === 'true';
      b.setAttribute('aria-pressed',String(!hide));
      if (hide) other.setAttribute('aria-pressed','true');
      draw();
    });
    document.querySelector('#reset').addEventListener('click',draw);
    details.addEventListener('toggle', () => table(displayed()));
    document.querySelector('#channel-viewer').hidden = false;
    await choose(1);
    document.querySelector('#channel-status').hidden = true;
    new ResizeObserver(() => {
      if (plot.clientWidth && plot.data) Plotly.Plots.resize(plot);
    }).observe(plot);
    small.addEventListener('change',draw);
    window.addEventListener('hashchange',draw);
  }
  start().catch(() => {
    document.querySelector('#channel-viewer').hidden = true;
    document.querySelector('#channel-status').textContent = 'Could not load the plots. Reload the page or download the CSV below.';
  });
})();
