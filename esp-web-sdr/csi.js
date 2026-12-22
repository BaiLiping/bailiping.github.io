'use strict';

// One channel estimate at a time. Points are [subcarrier index, real, imaginary].
const channelView = (() => {
  const panel = $('csiPanel'),
    canvas = $('csiChart'),
    symbol = $('csiSymbol');
  const hold = $('csiHold'),
    readout = $('csiReadout'),
    waiting = $('csiWait');
  let kind = '',
    frequency = 0,
    held = false,
    current = null,
    points = [],
    selected = 0;
  let tried = 0,
    matched = 0,
    received = '';
  const wifi = () => kind === 'wifi';
  const unit = () => (wifi() ? 1 : 4);
  const colors = ['#6de0d1', '#f5bd70'];

  function reset() {
    current = null;
    points = [];
    selected = 0;
    held = false;
    tried = matched = 0;
    received = '';
    hold.disabled = true;
    hold.textContent = 'Hold CSI';
    hold.setAttribute('aria-pressed', 'false');
    $('csiLatest').textContent = 'Waiting for an estimate';
    $('csiDetails').textContent = '';
    readout.textContent = '';
    canvas.getContext('2d').clearRect(0, 0, canvas.width, canvas.height);
    canvas.removeAttribute('aria-valuetext');
    readout.hidden = canvas.hidden = true;
    waiting.hidden = false;
    waiting.textContent = wifi()
      ? 'Listening for two matching Wi-Fi training symbols. On a quiet channel, this can take a while.'
      : 'The pilot response appears after the first valid 5G broadcast.';
  }

  function show(mode, mhz) {
    if (kind === mode && frequency === mhz) return;
    kind = mode;
    frequency = mhz;
    reset();
    panel.hidden = !mode;
    if (!mode) return;
    symbol.hidden = wifi();
    symbol.value = '0';
    $('csiTitle').textContent = wifi() ? 'Wi-Fi CSI' : '5G NR channel';
    $('csiSource').textContent = wifi() ? `L-LTF · 52 subcarriers · ${mhz} MHz` : 'PBCH DM-RS · 144 pilots';
    $('csiNote').textContent = wifi()
      ? 'Best preamble per burst, from any transmitter. I/Q and magnitude use the RMS across tones. Phase includes receiver timing. No recording.'
      : 'Broadcast pilots only. I/Q and magnitude use the selected symbol’s RMS. Phase includes receiver timing.';
  }

  function status() {
    $('csiLatest').textContent = (held ? 'Held' : 'Last estimate') + ' · ' + received;
  }
  function accept(value, detail) {
    if (!kind || held) return;
    if (wifi()) {
      ++tried;
      if (value) ++matched;
      $('csiDetails').textContent =
        `${matched} ${matched === 1 ? 'match' : 'matches'} / ${tried} ${tried === 1 ? 'burst' : 'bursts'}`;
    }
    if (!value) return;
    current = value;
    received = new Date().toLocaleTimeString([], { hour12: false }) + ' · ' + detail;
    status();
    hold.disabled = false;
    waiting.hidden = true;
    readout.hidden = canvas.hidden = false;
    prepare();
  }

  function prepare() {
    if (!current) return;
    const raw = wifi() ? current : current[Number(symbol.value)];
    const rms = Math.sqrt(raw.reduce((sum, [, i, q]) => sum + i * i + q * q, 0) / raw.length);
    if (!Number.isFinite(rms) || rms <= 0) return reset();
    const previous = points[selected]?.k;
    points = raw.map(([k, re, im]) => {
      const i = re / rms,
        q = im / rms;
      return {
        k,
        i,
        q,
        db: 20 * Math.log10(Math.max(Math.hypot(i, q), 1e-8)),
        phase: (Math.atan2(q, i) * 180) / Math.PI,
      };
    });
    const ix = points.findIndex((p) => p.k === previous);
    selected = ix >= 0 ? ix : Math.floor(points.length / 2);
    canvas.setAttribute('aria-valuemin', '1');
    canvas.setAttribute('aria-valuemax', String(points.length));
    draw();
  }

  function draw() {
    if (!points.length || panel.hidden || canvas.hidden) return;
    const g = canvas.getContext('2d'),
      w = canvas.clientWidth,
      h = canvas.clientHeight;
    if (w < 80 || h < 80) return;
    const d = Math.min(devicePixelRatio || 1, 2);
    if (canvas.width !== Math.round(w * d)) canvas.width = Math.round(w * d);
    if (canvas.height !== Math.round(h * d)) canvas.height = Math.round(h * d);
    g.setTransform(d, 0, 0, d, 0, 0);
    g.fillStyle = '#131d22';
    g.fillRect(0, 0, w, h);
    g.font = '13px Carlito, sans-serif';
    const left = 49,
      right = w - 19,
      lo = wifi() ? -26 : 0,
      hi = wifi() ? 26 : 239;
    const x = (k) => left + ((k - lo) * (right - left)) / (hi - lo);
    const ticks = wifi() ? [-26, -13, 0, 13, 26] : [0, 60, 120, 180, 239];
    function segment(x0, y0, x1, y1, color, width = 1) {
      g.lineWidth = width;
      g.strokeStyle = color;
      g.beginPath();
      g.moveTo(x0, y0);
      g.lineTo(x1, y1);
      g.stroke();
    }
    for (const k of ticks) {
      segment(x(k), 24, x(k), 96, '#27353b');
      segment(x(k), 128, x(k), 200, '#27353b');
      g.fillStyle = '#adc0ca';
      g.textAlign = 'center';
      g.fillText(String(k), x(k), 216);
    }
    g.fillStyle = '#adc0ca';
    g.fillText(wifi() ? 'Subcarrier index' : 'SSB subcarrier index', (left + right) / 2, 232);
    const p = points[selected];
    const ampTop = Math.max(6, Math.ceil(Math.max(...points.map((t) => t.db)) / 3) * 3);
    const ampBottom = Math.max(-60, Math.min(-12, Math.floor(Math.min(...points.map((t) => t.db)) / 6) * 6));
    for (let row = 0; row < 2; ++row) {
      const top = row ? 128 : 24,
        color = colors[row];
      const lower = row ? -180 : ampBottom,
        upper = row ? 180 : ampTop;
      const y = (v) => top + (72 * (upper - Math.min(upper, Math.max(lower, v)))) / (upper - lower);
      const value = (t) => (row ? t.phase : t.db);
      g.fillStyle = color;
      g.textAlign = 'left';
      g.fillText(row ? 'Phase (°)' : 'Relative magnitude (dB)', left, top - 9);
      g.textAlign = 'right';
      g.fillText(row ? p.phase.toFixed(1) + '°' : p.db.toFixed(2) + ' dB', right, top - 9);
      for (const v of [upper, 0, lower]) {
        segment(left, y(v), right, y(v), v ? '#28393f' : '#3c525b');
        g.fillStyle = '#a9bbc4';
        g.fillText(String(v), left - 9, y(v) + 4);
      }
      segment(x(p.k), top, x(p.k), top + 72, '#bcd6dc');
      let last;
      for (const t of points) {
        const a = x(t.k),
          b = y(value(t));
        // Never bridge DC, unmeasured PBCH gaps or a wrapped phase jump.
        if (last && t.k - last.k === unit() && (!row || Math.abs(t.phase - last.phase) < 180))
          segment(x(last.k), y(value(last)), a, b, color, 1.4);
        g.fillStyle = t === p ? '#ffffff' : color;
        g.beginPath();
        g.arc(a, b, t === p ? 4 : w < 500 ? 1.5 : 2.4, 0, Math.PI * 2);
        g.fill();
        last = t;
      }
    }
    const offset = wifi() ? p.k * 312.5 : (p.k - 120) * 15;
    const values = [
      `k = ${p.k}`,
      `${offset > 0 ? '+' : ''}${offset} kHz`,
      `I ${p.i.toFixed(3)}`,
      `Q ${p.q.toFixed(3)}`,
    ];
    readout.replaceChildren(
      ...values.map((v) => Object.assign(document.createElement('span'), { textContent: v })),
    );
    canvas.setAttribute('aria-valuenow', String(selected + 1));
    canvas.setAttribute(
      'aria-valuetext',
      values.join(', ') + `, ${p.db.toFixed(2)} dB, ${p.phase.toFixed(1)} degrees`,
    );
  }

  function select(index) {
    if (!points.length) return;
    selected = Math.max(0, Math.min(index, points.length - 1));
    draw();
  }
  function inspect(e) {
    if (!points.length) return;
    const rect = canvas.getBoundingClientRect();
    const f = (e.clientX - rect.left - 49) / (rect.width - 68);
    const k = wifi() ? 52 * f - 26 : 239 * f;
    select(points.reduce((best, p, i) => (Math.abs(p.k - k) < Math.abs(points[best].k - k) ? i : best), 0));
  }
  canvas.addEventListener('pointermove', inspect);
  canvas.addEventListener('pointerdown', inspect);
  canvas.addEventListener('keydown', (e) => {
    const index = { ArrowLeft: selected - 1, ArrowRight: selected + 1, Home: 0, End: points.length - 1 }[
      e.key
    ];
    if (index !== undefined) {
      e.preventDefault();
      select(index);
    }
  });
  new ResizeObserver(draw).observe(canvas);
  symbol.onchange = prepare;
  hold.onclick = () => {
    held = !held;
    hold.setAttribute('aria-pressed', String(held));
    hold.textContent = held ? 'Resume CSI' : 'Hold CSI';
    status();
  };
  return { show, reset, accept };
})();
