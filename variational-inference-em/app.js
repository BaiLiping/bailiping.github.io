(() => {
  'use strict';
  const K = window.K;
  const REDUCED = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const $ = (s, el = document) => el.querySelector(s), $$ = (s, el = document) => Array.from(el.querySelectorAll(s));
  const lerp = (a, b, u) => a + (b - a) * u, clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const f = (v, d = 2) => { const s = Math.abs(v).toFixed(d); return (v < 0 && Number(s) !== 0 ? '−' : '') + s; };
  const sg = (v, d = 3) => (v >= 0 && Number(Math.abs(v).toFixed(d)) !== 0 ? '+' : '') + f(v, d);
  const ease = u => u < .5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2;
  const TAU = 2 * Math.PI;
  if (!CanvasRenderingContext2D.prototype.roundRect) CanvasRenderingContext2D.prototype.roundRect = function (x, y, w, h) { this.rect(x, y, w, h); };

  /* ---------- colours from the page tokens ---------- */
  let C = {};
  function hexRgb(h) { h = h.replace('#', ''); if (h.length === 3) h = h.split('').map(c => c + c).join(''); const n = parseInt(h, 16); return [n >> 16 & 255, n >> 8 & 255, n & 255]; }
  const rgba = (h, a) => { const [r, g, b] = hexRgb(h); return `rgba(${r},${g},${b},${a})`; };
  const mix = (cols, w) => { let r = 0, g = 0, b = 0; cols.forEach((c, i) => { r += c[0] * w[i]; g += c[1] * w[i]; b += c[2] * w[i]; }); return `rgb(${Math.round(r)},${Math.round(g)},${Math.round(b)})`; };
  function readColors() {
    const cs = getComputedStyle(document.documentElement), v = n => cs.getPropertyValue(n).trim();
    C = { paper: v('--paper'), panel: v('--panel'), ink: v('--ink'), muted: v('--muted'), rule: v('--rule'), dot: v('--dot'), exact: v('--exact'), approx: v('--approx'), alt: v('--alt'), c1: v('--c1'), c3: v('--c3') };
    C.comp = [C.c1, C.alt, C.c3]; C.compRgb = C.comp.map(hexRgb); C.dotRgb = hexRgb(C.dot); C.altRgb = hexRgb(C.alt); C.c1Rgb = hexRgb(C.c1);
  }
  const FONT = getComputedStyle(document.body).fontFamily;

  /* ---------- canvas helpers ---------- */
  function ctx(cv) {
    const r = cv.getBoundingClientRect(), dpr = Math.min(2, window.devicePixelRatio || 1), W = Math.max(60, r.width), H = Math.max(60, r.height);
    if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
    const g = cv.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H); g.lineJoin = 'round'; g.lineCap = 'round'; g.font = '12px ' + FONT;
    return { g, W, H };
  }
  function frame(box, xr, yr) {
    const sx = (box.r - box.l) / (xr[1] - xr[0]), sy = (box.b - box.t) / (yr[1] - yr[0]);
    return { box, xr, yr, X: x => box.l + (x - xr[0]) * sx, Y: y => box.b - (y - yr[0]) * sy, ix: px => xr[0] + (px - box.l) / sx, iy: py => yr[0] + (box.b - py) / sy };
  }
  function ticks(lo, hi, n) {
    const span = hi - lo; let step = Math.pow(10, Math.floor(Math.log10(span / n))); const e = span / n / step;
    step *= e >= 7.5 ? 10 : e >= 3.5 ? 5 : e >= 1.5 ? 2 : 1; const out = [];
    for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + 1e-9; v += step) out.push(Math.abs(v) < 1e-12 ? 0 : v);
    return { out, d: Math.max(0, -Math.floor(Math.log10(step) + 1e-9)) };
  }
  function txt(g, s, x, y, o = {}) {
    g.font = `${o.w || 400} ${o.size || 12}px ${FONT}`; g.textAlign = o.a || 'left'; g.textBaseline = o.b || 'alphabetic';
    if (o.halo) { g.lineWidth = 3.5; g.strokeStyle = C.panel; g.strokeText(s, x, y); }
    g.fillStyle = o.c || C.muted; g.fillText(s, x, y);
  }
  function path(g, pts, o = {}) {
    if (!pts.length) return; g.beginPath(); pts.forEach((p, i) => i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1])); if (o.close) g.closePath();
    if (o.fill) { g.fillStyle = o.fill; g.fill(); }
    if (o.c) { g.strokeStyle = o.c; g.lineWidth = o.w || 2; g.setLineDash(o.dash || []); g.stroke(); g.setLineDash([]); }
  }
  const seg = (g, x0, y0, x1, y1, c, w = 1, dash) => path(g, [[x0, y0], [x1, y1]], { c, w, dash });
  function fn(F, fun, x0, x1, n) { const pts = []; for (let i = 0; i <= n; i++) { const x = x0 + (x1 - x0) * i / n; pts.push([F.X(x), F.Y(fun(x))]); } return pts; }
  function area(g, pts, yBase, fill) { if (!pts.length) return; path(g, pts.concat([[pts[pts.length - 1][0], yBase], [pts[0][0], yBase]]), { fill, close: true }); }
  function dot(g, x, y, r, c, ring = true) { g.beginPath(); g.arc(x, y, r, 0, TAU); g.fillStyle = c; g.fill(); if (ring) { g.lineWidth = 1.5; g.strokeStyle = C.panel; g.stroke(); } }
  function hatch(g, x, y, w, h, c) {
    if (h < 1 || w < 1) return; g.save(); g.beginPath(); g.rect(x, y, w, h); g.clip(); g.strokeStyle = c; g.lineWidth = 1.1; g.beginPath();
    for (let d = -h; d < w; d += 6) { g.moveTo(x + d, y + h); g.lineTo(x + d + h, y); } g.stroke(); g.restore();
  }
  function gridY(g, F, n = 4, o = {}) {
    const t = ticks(F.yr[0], F.yr[1], n);
    t.out.forEach(v => { const y = F.Y(v); seg(g, F.box.l, y, F.box.r, y, C.rule, 1); txt(g, f(v, o.d != null ? o.d : t.d), F.box.l - 6, y, { a: 'right', b: 'middle', size: 11 }); });
  }
  function gridX(g, F, n = 6, o = {}) {
    const t = o.vals ? { out: o.vals, d: o.d || 0 } : ticks(F.xr[0], F.xr[1], n), y = o.y != null ? o.y : F.box.b;
    t.out.forEach(v => { const x = F.X(v); seg(g, x, y, x, y + 4, C.muted, 1); txt(g, o.fmt ? o.fmt(v) : f(v, t.d), x, y + 15, { a: 'center', size: 11 }); });
    seg(g, F.box.l, y, F.box.r, y, C.muted, 1);
  }
  function relax(items, gap, lo, hi) {
    items.sort((a, b) => a.y - b.y); if (!items.length) return items;
    items[0].y = Math.max(lo, items[0].y);
    for (let i = 1; i < items.length; i++) if (items[i].y < items[i - 1].y + gap) items[i].y = items[i - 1].y + gap;
    if (items[items.length - 1].y > hi) { items[items.length - 1].y = hi; for (let i = items.length - 2; i >= 0; i--) if (items[i].y > items[i + 1].y - gap) items[i].y = items[i + 1].y - gap; }
    return items;
  }
  function sideLabels(g, items, x, lo, hi) {            // items: {y, at, text, c, w}
    items = items.filter(it => !it.hide); items.forEach(it => { if (it.at == null) it.at = it.y; });
    relax(items, 16, lo, hi).forEach(it => { if (Math.abs(it.y - it.at) > 13) seg(g, x - 11, it.at, x - 3, it.y, it.c || C.muted, 1.2); txt(g, it.text, x, it.y, { b: 'middle', c: C.ink, w: it.w || 400, size: 12, halo: true }); });
  }
  function ellipse(F, mx, my, sxx, sxy, syy, rad = 2, n = 80) {
    const a = Math.sqrt(sxx), b = sxy / a, c = Math.sqrt(Math.max(1e-12, syy - b * b)), pts = [];
    for (let i = 0; i <= n; i++) { const t = TAU * i / n; pts.push([F.X(mx + rad * a * Math.cos(t)), F.Y(my + rad * (b * Math.cos(t) + c * Math.sin(t)))]); }
    return pts;
  }
  function swarm(xs, X, r) { const cols = new Map(); return xs.map(x => { const key = Math.round(X(x) / (2 * r)), n = cols.get(key) || 0; cols.set(key, n + 1); return [key * 2 * r, n]; }); }
  function tip(g, F, px, lines) {
    g.font = `12px ${FONT}`; const w = Math.max(...lines.map(l => g.measureText(l.t).width)) + (lines.some(l => l.c) ? 30 : 16), h = lines.length * 17 + 10;
    let x = px + 12; if (x + w > F.box.r) x = px - 12 - w; x = Math.max(2, x); const y = F.box.t + 6;
    g.fillStyle = C.panel; g.strokeStyle = C.muted; g.lineWidth = 1; g.beginPath(); g.roundRect(x, y, w, h, 6); g.fill(); g.stroke();
    lines.forEach((l, i) => { const ty = y + 18 + i * 17; if (l.c) { g.fillStyle = l.c; g.fillRect(x + 8, ty - 8, 10, 3); } txt(g, l.t, x + (lines.some(q => q.c) ? 24 : 8), ty, { c: C.ink, size: 12 }); });
  }
  const clipBox = (g, F) => { g.save(); g.beginPath(); g.rect(F.box.l, F.box.t, F.box.r - F.box.l, F.box.b - F.box.t); g.clip(); };

  /* ---------- scene controller ---------- */
  const scenes = [];
  class Scene {
    constructor(id, gap) {
      this.el = document.getElementById(id); this.gap = gap; this.token = 0; this.run = 0; this.playing = false; this.busy = false; this.done = false; this.started = false; this.hover = null; this.F = {};
      this.playBtn = $('[data-act=play]', this.el);
      this.playBtn.addEventListener('click', () => { this.started = true; this.playing ? this.pause() : (this.done ? (this.reset(), this.play()) : this.play()); });
      const st = $('[data-act=step]', this.el); if (st) st.addEventListener('click', () => { this.started = true; if (this.playing) this.pause(); else if (this.done) this.reset(); else this.doStep(); });
      const rs = $('[data-act=reset]', this.el); if (rs) rs.addEventListener('click', () => { this.started = true; this.reset(); });
      scenes.push(this);
    }
    cv(id) { return document.getElementById(id); }
    say(html) { $('.say', this.el).innerHTML = html; }
    sync() { this.playBtn.textContent = this.playing ? 'Pause' : this.done ? 'Replay' : 'Play'; }
    tween(ms, fun) {
      const tok = this.token; if (REDUCED) ms = 0;
      return new Promise(res => { const t0 = performance.now(); const tick = now => { if (tok !== this.token) return res(false); const u = ms ? Math.min(1, (now - t0) / ms) : 1; fun(ease(u)); this.draw(); if (u < 1) requestAnimationFrame(tick); else res(true); }; requestAnimationFrame(tick); });
    }
    sleep(ms) { return new Promise(r => setTimeout(r, REDUCED ? Math.min(ms, 60) : ms)); }
    async doStep() {
      if (this.busy || this.done) return false; this.busy = true; const tok = this.token; let more = false;
      try { more = await this.step(); } finally { if (tok === this.token) { this.busy = false; if (!more) { this.done = true; this.playing = false; } this.sync(); } }
      return more;
    }
    async play() {
      if (this.playing || this.done) return; this.playing = true; this.sync(); const tok = this.token, run = ++this.run, live = () => this.playing && run === this.run && tok === this.token;
      while (live()) { if (this.busy) { await this.sleep(40); continue; } const more = await this.doStep(); if (!more || !live()) return; await this.sleep(this.gap); }
    }
    pause() { this.playing = false; this.autoPaused = false; this.sync(); }
    stop() { this.token++; this.playing = false; this.busy = false; this.autoPaused = false; }
    reset() { this.stop(); this.done = false; this.init(); this.sync(); this.draw(); }
    restart() { this.started = true; this.reset(); if (!REDUCED) this.play(); }
    hoverOn(id, key) {
      const cv = this.cv(id);
      cv.addEventListener('pointermove', e => { const r = cv.getBoundingClientRect(); this.hover = { key, x: e.clientX - r.left, y: e.clientY - r.top }; if (!this.busy) this.draw(); });
      cv.addEventListener('pointerleave', () => { this.hover = null; if (!this.busy) this.draw(); });
    }
    clickOn(id, key, fun) { const cv = this.cv(id); cv.addEventListener('click', e => { const r = cv.getBoundingClientRect(), F = this.F[key]; if (F) fun(F.ix(e.clientX - r.left), F.iy(e.clientY - r.top)); }); }
  }
  const radio = (name, el) => $(`input[name=${name}]:checked`, el).value;

  /* ================= 1 · identity ================= */
  const s1 = new Scene('identity', 1500);
  s1.sliders = ['q1a', 'q1b', 'q1c', 'q1d'].map(id => document.getElementById(id));
  s1.terms = function () { return K.s1Terms(this.q, K.s1LogJoint(this.x)); };
  s1.post = function (x) { return K.s1Terms([.25, .25, .25, .25], K.s1LogJoint(x)).post; };
  s1.mapQ = function () { const p = this.post(this.x); let b = 0; p.forEach((v, k) => { if (v > p[b]) b = k; }); return p.map((_, k) => k === b ? 1 : 0); };
  s1.init = function () { this.x = .4; this.q = [.25, .25, .25, .25]; this.stage = 0; $('#x1').value = this.x; this.say('Start with no opinion: <b>q is uniform</b>. The ELBO sits below the ceiling, and the hatched gap is the KL from q to the true posterior. Press Play, or drag the four sliders.'); };
  s1.stages = [
    { q: s => s.post(s.x), say: 'Move q onto the <b>true posterior</b>. The gap closes: the ELBO now equals log p(x). The ceiling did not move.' },
    { q: s => s.mapQ(), say: 'Bet everything on the <b>single most likely cause</b>. The energy goes up, the entropy drops to zero, and the ELBO falls back below the ceiling.' },
    { q: s => s.post(s.x), say: 'Back to the posterior. It is the best trade between energy and entropy, and the only q with no gap.' },
    { x: 2.6, say: 'Now change the <b>data</b>. The ceiling itself moves, and the old q is no longer the posterior, so a gap opens. In EM the same thing happens when the parameters change.' },
    { q: s => s.post(s.x), say: 'Refit q to the new posterior and the gap closes again. That refit is an E-step. Drag the sliders to try your own q.' }
  ];
  s1.step = async function () {
    const st = this.stages[this.stage]; if (!st) return false;
    const q0 = this.q.slice(), q1 = st.q ? st.q(this) : q0, x0 = this.x, x1 = st.x != null ? st.x : x0; this.say(st.say);
    const ok = await this.tween(1300, u => { this.q = q0.map((v, k) => lerp(v, q1[k], u)); this.x = lerp(x0, x1, u); });
    if (!ok) return false; this.stage++; return this.stage < this.stages.length;
  };
  s1.draw = function () {
    const t = this.terms(), lj = K.s1LogJoint(this.x);
    this.sliders.forEach((s, k) => { if (document.activeElement !== s) s.value = Math.round(this.q[k] * 100); });
    $('#x1').value = this.x; $('#x1o').textContent = f(this.x, 1);
    $('#l1e').textContent = f(t.energy); $('#l1h').textContent = f(t.entropy); $('#l1l').textContent = f(t.elbo); $('#l1k').textContent = f(Math.max(0, t.kl)); $('#l1p').textContent = f(t.logpx);
    { // A: model strip + bars
      const { g, W, H } = ctx(this.cv('c1a')), zr = [-5.4, 5.4], S = K.S1;
      const T = frame({ l: 8, r: W - 8, t: 26, b: H * .30 }, zr, [0, .125]);
      txt(g, 'The model: four possible causes, and the observation x', 8, 13, { size: 11.5 });
      S.mu.forEach((m, k) => { path(g, fn(T, z => S.pi[k] * Math.exp(K.logN(z, m, S.v)), zr[0], zr[1], 90), { c: C.muted, w: 1.5 }); txt(g, String(k + 1), T.X(m), T.Y(S.pi[k] * Math.exp(K.logN(m, m, S.v))) - 5, { a: 'center', c: C.ink, w: 700, size: 12 }); });
      seg(g, T.box.l, T.box.b, T.box.r, T.box.b, C.muted, 1);
      const px = T.X(this.x); seg(g, px, T.box.t - 2, px, T.box.b, C.ink, 1.5, [3, 3]); dot(g, px, T.box.b, 5, C.ink);
      txt(g, 'x = ' + f(this.x, 1), clamp(px, 30, W - 30), T.box.b + 17, { a: 'center', c: C.ink, w: 650 });
      const B = frame({ l: 8, r: W - 8, t: H * .30 + 44, b: H - 24 }, zr, [0, 1.04]);
      [0, .5, 1].forEach(v => { seg(g, B.box.l, B.Y(v), B.box.r, B.Y(v), C.rule, 1); txt(g, f(v, 1), B.box.l + 2, B.Y(v) - 3, { size: 10.5 }); });
      const gapx = B.X(-1) - B.X(-3), bw = Math.min(28, gapx * .3), wide = gapx > 66;
      S.mu.forEach((m, k) => {
        const cx = B.X(m), hp = B.box.b - B.Y(t.post[k]), hq = B.box.b - B.Y(this.q[k]);
        g.fillStyle = rgba(C.exact, .28); g.fillRect(cx - bw - 1.5, B.box.b - hp, bw, hp); g.strokeStyle = C.exact; g.lineWidth = 1.5; g.strokeRect(cx - bw - 1.5, B.box.b - hp, bw, hp);
        g.fillStyle = C.approx; g.beginPath(); g.roundRect(cx + 1.5, B.box.b - hq, bw, Math.max(0, hq), [3, 3, 0, 0]); g.fill();
        txt(g, f(this.q[k]), cx + 1.5 + bw / 2, B.box.b - hq - 5, { a: 'center', c: C.ink, size: 11, w: 650 });
        if (wide) txt(g, f(t.post[k]), cx - 1.5 - bw / 2, B.box.b - hp - 5, { a: 'center', size: 11 });
        txt(g, 'z = ' + (k + 1), cx, H - 8, { a: 'center', size: 11.5 });
      });
      seg(g, B.box.l, B.box.b, B.box.r, B.box.b, C.muted, 1);
    }
    { // B: ladder on a fixed absolute scale, so the ceiling visibly moves when x changes
      const { g, W, H } = ctx(this.cv('c1b')), lo = -6.8, F = frame({ l: 40, r: W - 8, t: 10, b: H - 12 }, [0, 1], [lo, -1.1]); gridY(g, F, 6, { d: 0 });
      const x0 = F.box.l + 14, cw = Math.min(64, (F.box.r - F.box.l) * .24), x1 = x0 + cw, low = t.energy < lo, yE = F.Y(Math.max(lo, t.energy)), yL = F.Y(Math.max(lo, t.elbo)), yP = F.Y(t.logpx);
      g.fillStyle = rgba(C.ink, .08); g.fillRect(x0, yE, cw, F.box.b - yE);
      g.fillStyle = rgba(C.approx, .30); g.fillRect(x0, yL, cw, Math.max(0, yE - yL));
      hatch(g, x0, yP, cw, yL - yP, C.approx);
      if (!low) seg(g, x0, yE, x1, yE, C.ink, 1.5); seg(g, F.box.l, yP, F.box.r, yP, C.exact, 2.5); if (t.elbo >= lo) seg(g, x0 - 6, yL, x1 + 6, yL, C.approx, 3.5);
      sideLabels(g, [
        { y: yP - 10, at: yP - 10, text: 'log p(x) = ' + f(t.logpx), w: 650 },
        { y: (yP + yL) / 2, text: 'KL gap ' + f(Math.max(0, t.kl)), hide: yL - yP < 15 },
        { y: yL + 11, at: yL + 11, text: 'ELBO = ' + f(t.elbo) + (t.elbo < lo ? ' (below the scale)' : ''), c: C.approx, w: 650 },
        { y: (yL + yE) / 2, text: '+ entropy ' + f(t.entropy), hide: yE - yL < 46 },
        { y: yE + 11, at: yE + 11, text: 'energy ' + f(t.energy) + (low ? ' (below the scale)' : ''), c: C.ink }
      ], x1 + 16, 12, H - 14);
    }
  };
  s1.user = function () { this.stop(); this.done = false; this.started = true; this.sync(); };
  s1.sliders.forEach((s, k) => s.addEventListener('input', () => {
    s1.user(); const v = clamp(s.value / 100, 0, 1), rest = s1.q.reduce((a, b, i) => i === k ? a : a + b, 0);
    s1.q = s1.q.map((p, i) => i === k ? v : rest > 1e-9 ? p * (1 - v) / rest : (1 - v) / 3);
    const t = s1.terms(); s1.say(`Your q: ELBO <b>${f(t.elbo)}</b>, gap <b>${f(Math.max(0, t.kl))}</b> nats. The ceiling stays at ${f(t.logpx)}.`); s1.draw();
  }));
  $$('[data-q]', s1.el).forEach(b => b.addEventListener('click', () => {
    s1.user(); const kind = b.dataset.q, q1 = kind === 'uniform' ? [.25, .25, .25, .25] : kind === 'map' ? s1.mapQ() : s1.post(s1.x), q0 = s1.q.slice();
    s1.say(kind === 'post' ? 'q is the true posterior: no gap, ELBO = log p(x).' : kind === 'map' ? 'All mass on the most likely cause: highest energy, zero entropy, and a gap of −log of that cause’s posterior probability.' : 'Uniform q: the most entropy possible, paid for with low energy.');
    s1.tween(500, u => { s1.q = q0.map((v, k) => lerp(v, q1[k], u)); });
  }));
  $('#x1').addEventListener('input', e => { s1.user(); s1.x = Number(e.target.value); const t = s1.terms(); s1.say(`Moving x moves the ceiling: log p(x) = <b>${f(t.logpx)}</b>. Your q did not change, so the gap is now <b>${f(Math.max(0, t.kl))}</b>.`); s1.draw(); });

  /* ================= 2 · KL direction ================= */
  const s2 = new Scene('kl-direction', 40);
  s2.start = { m: 0, ls: Math.log(2.2) };
  s2.kl = function () { return this.dir === 'rev' ? K.revKL(this.m, this.ls, this.T) : K.fwdKL(this.m, this.ls, this.T, this.H); };
  s2.init = function () {
    this.sep = Number($('#sep2').value); $('#sep2o').textContent = f(this.sep, 1); this.T = K.target(this.sep); this.H = K.tEntropy(this.T);
    this.dir = radio('dir2', this.el); this.mode = radio('grad2', this.el); $$('input[name=grad2]', this.el).forEach(i => i.disabled = this.dir === 'fwd');
    this.m = this.start.m; this.ls = this.start.ls; this.hist = [this.kl()]; this.it = 0; this.zs = []; this.rnd = K.rng(11); this.ups = 0;
    this.say(this.dir === 'rev' ? 'q starts wide. Each step follows the gradient of <b>KL(q‖p)</b>. Watch the grey penalty strip: it is large wherever q has mass and the target has none.' : 'Each step follows the gradient of <b>KL(p‖q)</b>. The penalty is now large wherever the target has mass and q has none.');
  };
  s2.step = async function () {
    const stoch = this.dir === 'rev' && this.mode !== 'exact'; let more = true;
    if (!stoch) { const r = K.descend(this.m, this.ls, this.T, this.dir, this.H); this.m = r.m; this.ls = r.ls; this.zs = []; more = r.moved > 2e-4 && this.it < 300; }
    else { const S = this.mode === 'mc1' ? 1 : 10, eps = Array.from({ length: S }, () => K.randn(this.rnd)), s = Math.exp(this.ls); this.zs = eps.map(e => this.m + s * e);
      [this.m, this.ls] = K.ngMove(this.m, this.ls, K.revGrad(this.m, this.ls, this.T, eps), .12); more = this.it < 170; }
    const k = this.kl(); if (k > this.hist[this.hist.length - 1] + 1e-9) this.ups++; this.hist.push(k); this.it++;
    if (!more) this.finish(k, stoch); this.draw(); return more;
  };
  s2.exactEnd = function () { let p = { m: this.start.m, ls: this.start.ls, f: 0 }; for (let i = 0; i < 400; i++) { p = K.descend(p.m, p.ls, this.T, 'rev'); if (p.moved < 1e-5) break; } return p.f; };
  s2.finish = function (k, stoch) {
    const s = Math.exp(this.ls), T = this.T, tail = '';
    if (this.dir === 'fwd') { this.say(`Moment matching: q takes the target’s overall mean <b>${f(this.m)}</b> and spread <b>${f(s)}</b>. It covers both bumps and puts mass in the empty middle. KL(p‖q) = <b>${f(k, 3)}</b>.`); return; }
    const right = Math.abs(this.m - T.mu[1]) < .6 && s < 1.1, left = Math.abs(this.m - T.mu[0]) < .6 && s < 1.1;
    if (stoch) { this.say(`After ${this.it} noisy steps q is ${right ? 'hovering around the <b>right bump</b>' : left ? 'hovering around the <b>left bump</b>' : 'still moving'}: KL = <b>${f(k, 3)}</b>, against ${f(this.exactEnd(), 3)} where the exact gradient settles from the same start. The KL went <b>up on ${this.ups} of ${this.it} steps</b>. Each step uses an unbiased but noisy gradient, so progress holds only on average.`); return; }
    this.say((right ? `q locked onto the <b>right bump</b> (65% of the mass) and ignores the left one. KL = <b>${f(k, 3)}</b>, close to −log 0.65 = 0.431: the price of the missing bump. Click on the left bump to start there.`
      : left ? `q locked onto the <b>left bump</b>, which holds only 35% of the mass. This is a worse local optimum: KL = <b>${f(k, 3)}</b>, against about 0.43 on the right. The objective cannot see that from here.`
      : `At this separation one broad q covers both bumps: m = <b>${f(this.m)}</b>, s = <b>${f(s)}</b>, KL = <b>${f(k, 3)}</b>. Increase the separation and it will pick a side.`) + tail);
  };
  s2.draw = function () {
    const T = this.T, s = Math.exp(this.ls), m = this.m, lq = z => K.logN(z, m, s * s), lp = z => K.tLogp(z, T), zr = [-6, 6];
    { const { g, W, H } = ctx(this.cv('c2a')); let pk = 0; for (let z = -6; z <= 6; z += .05) pk = Math.max(pk, Math.exp(lp(z)));
      const ymax = Math.max(pk, Math.min(Math.exp(lq(m)), 2.2 * pk)) * 1.12, F = frame({ l: 10, r: W - 10, t: 10, b: H * .60 }, zr, [0, ymax]); this.F.a = F;
      const pp = fn(F, z => Math.exp(lp(z)), -6, 6, 240), qq = fn(F, z => Math.exp(lq(z)), -6, 6, 240);
      clipBox(g, F); area(g, pp, F.box.b, rgba(C.exact, .20)); path(g, pp, { c: C.exact, w: 2 }); area(g, qq, F.box.b, rgba(C.approx, .13)); path(g, qq, { c: C.approx, w: 2.5 }); g.restore();
      seg(g, F.box.l, F.box.b, F.box.r, F.box.b, C.muted, 1); this.zs.forEach(z => dot(g, F.X(clamp(z, -6, 6)), F.box.b, 4, C.approx));
      const I = z => this.dir === 'rev' ? Math.exp(lq(z)) * (lq(z) - lp(z)) : Math.exp(lp(z)) * (lp(z) - lq(z)); let hi = .12, lo = -.03;
      for (let z = -6; z <= 6; z += .05) { const v = I(z); if (v > hi) hi = v; if (v < lo) lo = v; } hi = Math.min(hi, 3);
      const G = frame({ l: 10, r: W - 10, t: H * .60 + 34, b: H - 24 }, zr, [lo * 1.1, hi * 1.1]), ii = fn(G, z => Math.min(I(z), hi * 1.1), -6, 6, 240);
      txt(g, 'Where the KL comes from: ' + (this.dir === 'rev' ? 'q · log(q / p)' : 'p · log(p / q)') + ' at each z', 10, G.box.t - 8, { size: 11.5 });
      area(g, ii, G.Y(0), rgba(C.ink, .16)); path(g, ii, { c: C.ink, w: 1.5 }); seg(g, G.box.l, G.Y(0), G.box.r, G.Y(0), C.muted, 1);
      gridX(g, G, 6, { vals: [-6, -4, -2, 0, 2, 4, 6], y: H - 22 }); }
    { const { g, W, H } = ctx(this.cv('c2b')), n = this.hist.length, F = frame({ l: 38, r: W - 16, t: 14, b: H - 34 }, [0, Math.max(30, n - 1)], [0, Math.max(.5, ...this.hist) * 1.12]); this.F.b = F;
      gridY(g, F, 4); gridX(g, F, 5, { d: 0 }); txt(g, 'optimisation step', (F.box.l + F.box.r) / 2, H - 4, { a: 'center', size: 11 });
      const pts = this.hist.map((v, i) => [F.X(i), F.Y(v)]); path(g, pts, { c: C.ink, w: 2 }); const e = pts[n - 1]; dot(g, e[0], e[1], 4.5, C.ink);
      txt(g, 'KL = ' + f(this.hist[n - 1], 3), Math.min(e[0] + 8, F.box.r - 70), e[1] - 10, { c: C.ink, w: 650, halo: true });
      txt(g, `m = ${f(m)}   s = ${f(s)}`, F.box.r, F.box.t + 4, { a: 'right', c: C.ink, size: 12 });
      if (this.hover && this.hover.key === 'b') { const i = clamp(Math.round(F.ix(this.hover.x)), 0, n - 1); seg(g, F.X(i), F.box.t, F.X(i), F.box.b, C.muted, 1, [3, 3]); dot(g, F.X(i), F.Y(this.hist[i]), 4, C.ink); tip(g, F, F.X(i), [{ t: 'step ' + i }, { t: 'KL ' + f(this.hist[i], 3) }]); } }
  };
  $$('input[name=dir2],input[name=grad2]', s2.el).forEach(i => i.addEventListener('change', () => s2.restart()));
  $('#sep2').addEventListener('input', () => s2.restart());
  s2.clickOn('c2a', 'a', z => { s2.start = { m: clamp(z, -5, 5), ls: Math.log(1.3) }; s2.restart(); });
  s2.hoverOn('c2b', 'b');

  /* ================= 3 · mean-field ================= */
  const s3 = new Scene('mean-field', 330);
  s3.init = function () {
    this.rho = Number($('#rho3').value); $('#rho3o').textContent = f(this.rho, 2);
    this.m = this.start ? this.start.slice() : [2, 2 * (this.rho < 0 ? -1 : 1)]; this.v = [1, 1]; this.path = [this.m.slice()]; this.next = 0; this.slice = null; this.updates = 0;
    this.say('q starts off-centre with unit variances. Each update changes <b>one factor only</b>: it reads the slice of the target at the other factor’s current mean and copies its centre and width.');
  };
  s3.step = async function () {
    this.gap = Math.max(110, 330 * Math.pow(.85, this.updates)); const j = this.next, nv = K.mfCavi(this.rho, this.m, this.v, j), m0 = this.m.slice(), v0 = this.v.slice(), k0 = K.mfKL(this.rho, m0, v0); this.slice = { j, at: m0[1 - j] };
    const o = j ? 'z₁ = m₁' : 'z₂ = m₂';
    this.say(`Update <b>q${j ? '₂' : '₁'}</b>: copy the slice of the target at ${o} = ${f(m0[1 - j])}. New mean ρ·${f(m0[1 - j])} = <b>${f(nv.m[j])}</b>, new variance 1 − ρ² = <b>${f(nv.v[j])}</b>.`);
    const ok = await this.tween(Math.max(260, 620 * Math.pow(.88, this.updates)), u => { this.m[j] = lerp(m0[j], nv.m[j], u); this.v[j] = lerp(v0[j], nv.v[j], u); });
    if (!ok) return false; this.m = nv.m; this.v = nv.v; this.path.push(this.m.slice()); this.next = 1 - j; this.updates++; this.slice = null;
    const k = K.mfKL(this.rho, this.m, this.v), best = K.mfBest(this.rho), more = this.updates < 2 || (k - best > 2e-3 && this.updates < 80);
    if (!more) this.say(`Converged after <b>${this.updates} updates</b>. q has the right centre, but each variance is <b>${f(this.v[0])}</b> where the true marginal variance is 1. The remaining KL, <b>${f(best, 3)}</b>, cannot be removed by any factorised q.`);
    else this.say($('.say', this.el).innerHTML + ` KL fell by ${f(k0 - k, 3)} to <b>${f(k, 3)}</b>.`);
    this.draw(); return more;
  };
  s3.draw = function () {
    const rho = this.rho, m = this.m, v = this.v, d = 1 - rho * rho, kl = K.mfKL(rho, m, v), best = K.mfBest(rho);
    $('#chips3').innerHTML = `<span>KL(q ‖ p) now <b>${f(kl, 3)}</b></span><span>lowest possible for a factorised q <b>${f(best, 3)}</b></span><span>variance of q: <b>${f(v[0])}</b>, <b>${f(v[1])}</b></span><span>true marginal variance: <b>1.00</b>, <b>1.00</b></span>`;
    { const { g, W, H } = ctx(this.cv('c3a')), S = Math.min(W - 36, H - 30), l = (W - S) / 2 + 10, R = 4.2, F = frame({ l, r: l + S, t: 6, b: 6 + S }, [-R, R], [-R, R]); this.F.a = F;
      for (let i = -4; i <= 4; i++) { seg(g, F.X(i), F.box.t, F.X(i), F.box.b, C.rule, 1); seg(g, F.box.l, F.Y(i), F.box.r, F.Y(i), C.rule, 1);
        if (i % 2 === 0 && i < 4) { txt(g, f(i, 0), F.X(i), F.box.b + 14, { a: 'center', size: 11 }); txt(g, f(i, 0), F.box.l - 6, F.Y(i), { a: 'right', b: 'middle', size: 11 }); } }
      txt(g, 'z₁', F.X(4), F.box.b + 15, { a: 'center', c: C.ink, w: 700, size: 13 }); txt(g, 'z₂', F.box.l - 6, F.Y(4), { a: 'right', b: 'middle', c: C.ink, w: 700, size: 13 });
      clipBox(g, F);
      seg(g, F.X(-R), F.Y(-rho * R), F.X(R), F.Y(rho * R), C.muted, 1.2, [5, 4]); seg(g, F.X(-rho * R), F.Y(-R), F.X(rho * R), F.Y(R), C.muted, 1.2, [5, 4]);
      const te = ellipse(F, 0, 0, 1, rho, 1); path(g, te, { fill: rgba(C.exact, .10), c: C.exact, w: 2.2 });
      path(g, ellipse(F, 0, 0, 1, 0, 1), { c: C.alt, w: 1.8, dash: [6, 4] });
      // marginal shadows on the two axes
      const hgt = 28, bx = z => [F.X(z), F.box.b], dens = (z, mu, vr) => Math.exp(-.5 * (z - mu) ** 2 / vr) / Math.sqrt(vr);
      const mk = (mu, vr, ax) => { const p = []; for (let i = 0; i <= 120; i++) { const z = -R + 2 * R * i / 120, h = Math.min(hgt * dens(z, mu, vr), S * .3); p.push(ax ? [F.box.l + h, F.Y(z)] : [F.X(z), F.box.b - h]); } return p; };
      path(g, mk(0, 1, 0), { c: C.exact, w: 1.6 }); path(g, mk(0, 1, 1), { c: C.exact, w: 1.6 }); path(g, mk(m[0], v[0], 0), { c: C.approx, w: 1.6 }); path(g, mk(m[1], v[1], 1), { c: C.approx, w: 1.6 });
      if (this.slice) { const j = this.slice.j, at = this.slice.at, c = rho * at, h = 2 * Math.sqrt(d);
        if (j === 0) { seg(g, F.box.l, F.Y(at), F.box.r, F.Y(at), C.ink, 1, [3, 3]); seg(g, F.X(c - h), F.Y(at), F.X(c + h), F.Y(at), rgba(C.exact, .75), 6); }
        else { seg(g, F.X(at), F.box.t, F.X(at), F.box.b, C.ink, 1, [3, 3]); seg(g, F.X(at), F.Y(c - h), F.X(at), F.Y(c + h), rgba(C.exact, .75), 6); } }
      path(g, ellipse(F, m[0], m[1], v[0], 0, v[1]), { fill: rgba(C.approx, .14), c: C.approx, w: 2.5 });
      const pp = this.path.concat([m]).map(p => [F.X(p[0]), F.Y(p[1])]); path(g, pp, { c: C.approx, w: 1.3 }); pp.forEach(p => dot(g, p[0], p[1], 2.3, C.approx, false)); dot(g, F.X(m[0]), F.Y(m[1]), 4.5, C.approx);
      g.restore();
      if (this.slice) txt(g, 'slice of the target', this.slice.j === 0 ? F.box.r - 6 : F.X(this.slice.at) + 8, this.slice.j === 0 ? F.Y(this.slice.at) - 8 : F.box.t + 14, { a: this.slice.j === 0 ? 'right' : 'left', c: C.ink, size: 11.5, halo: true });
    }
    { const { g, W, H } = ctx(this.cv('c3b')), lo = -Math.max(4, 2.2 * best + 1), F = frame({ l: 40, r: W - 8, t: 10, b: H - 12 }, [0, 1], [lo, .7]); gridY(g, F, 6, { d: 0 });
      const x0 = F.box.l + 14, cw = Math.min(64, (F.box.r - F.box.l) * .24), x1 = x0 + cw, y0 = F.Y(0), yb = F.Y(-best), off = -kl < lo, ye = F.Y(Math.max(lo, -kl));
      hatch(g, x0, y0, cw, yb - y0, C.muted); g.fillStyle = rgba(C.approx, .26); g.fillRect(x0, yb, cw, Math.max(0, ye - yb));
      seg(g, F.box.l, y0, F.box.r, y0, C.exact, 2.5); seg(g, F.box.l, yb, F.box.r, yb, C.ink, 1.5, [5, 4]); if (!off) seg(g, x0 - 6, ye, x1 + 6, ye, C.approx, 3.5);
      sideLabels(g, [
        { y: y0 - 10, text: 'ceiling: log evidence = 0', w: 650 },
        { y: (y0 + yb) / 2, text: 'price of independence ' + f(best), hide: yb - y0 < 15 },
        { y: yb + 11, text: 'best any factorised q can do: ' + f(-best) },
        { y: off ? F.box.b - 8 : ye + 11, text: 'ELBO now ' + f(-kl) + (off ? ' (below the scale)' : ''), c: C.approx, w: 650 }
      ], x1 + 16, 12, H - 14);
    }
  };
  $('#rho3').addEventListener('input', () => { s3.start = null; s3.restart(); });
  s3.clickOn('c3a', 'a', (x, y) => { s3.start = [clamp(x, -3, 3), clamp(y, -3, 3)]; s3.restart(); });

  /* ================= 4 · EM as bound chasing ================= */
  const s4 = new Scene('em-bound', 520);
  s4.x = K.s4Data(11); s4.N = s4.x.length; s4.start = .3;
  s4.grid = []; for (let t = -5; t <= 5.0001; t += .05) s4.grid.push([t, K.s4LL(s4.x, t) / s4.N]);
  s4.yr = [Math.min(...s4.grid.map(p => p[1])) - .1, Math.max(...s4.grid.map(p => p[1])) + .16];
  s4.best = s4.grid.reduce((a, b) => b[1] > a[1] ? b : a);
  s4.ll = function (t) { return K.s4LL(this.x, t) / this.N; }; s4.bd = function (r, t) { return K.s4Bound(this.x, r, t) / this.N; };
  s4.init = function () {
    this.th = this.start; this.r = this.x.map(() => .5); this.rD = this.r.slice(); this.thD = this.th; this.next = 'E'; this.trail = [[this.th, this.ll(this.th)]]; this.chain = null; this.iter = 0;
    this.say(`Start at θ = ${f(this.th, 1)} with every point undecided. For that q the orange bound is so loose that it lies below the plot.`);
  };
  s4.step = async function () {
    const dur = Math.max(260, 900 * Math.pow(.82, this.iter)); this.gap = Math.max(130, 520 * Math.pow(.8, this.iter));
    if (this.next === 'E') {
      const r0 = this.r, r1 = K.s4Resp(this.x, this.th);
      this.say(`<b>E-step</b> at θ = ${f(this.th)}: recompute each point’s probability of belonging to the signal. The bound rises until it <b>touches the likelihood</b> at the current θ.`);
      const ok = await this.tween(dur, u => { this.rD = r0.map((v, i) => lerp(v, r1[i], u)); }); if (!ok) return false;
      this.r = r1; this.rD = r1.slice(); this.next = 'M'; this.chain = { c: this.bd(r1, this.th), d: this.ll(this.th), hot: 'c' }; this.draw(); return true;
    }
    const t0 = this.th, t1 = K.s4M(this.x, this.r);
    this.say(`<b>M-step</b>: keep the assignments, move θ to the top of the orange curve, the weighted mean of the signal points.`);
    const ok = await this.tween(dur, u => { this.thD = lerp(t0, t1, u); }); if (!ok) return false;
    this.th = t1; this.thD = t1; this.trail.push([t1, this.ll(t1)]); this.next = 'E'; this.iter++;
    this.chain = { a: this.ll(t1), b: this.bd(this.r, t1), c: this.bd(this.r, t0), d: this.ll(t0), hot: 'ab' };
    const more = Math.abs(t1 - t0) > 2e-3 && this.iter < 60;
    if (more) this.say(`<b>M-step</b>: θ moved from ${f(t0)} to <b>${f(t1)}</b>. The bound rose by ${f(this.chain.b - this.chain.c, 3)}; the likelihood rose by ${f(this.chain.a - this.chain.d, 3)}, which is at least as much. The hatched gap that reopened is the KL at the new θ.`);
    else if (Math.abs(t1 - this.best[0]) < .3) this.say(`Converged at <b>θ = ${f(t1)}</b> after ${this.iter} iterations, on the large cluster. This is the highest peak of the likelihood: ${f(this.chain.a, 3)} nats per point. Try “Start at θ = −1”.`);
    else this.say(`Converged at <b>θ = ${f(t1)}</b> after ${this.iter} iterations, on the <b>small cluster</b>. The likelihood never fell, yet it stopped at ${f(this.chain.a, 3)} nats per point; the peak at θ ≈ ${f(this.best[0], 1)} reaches ${f(this.best[1], 3)}. EM finds a local maximum.`);
    this.draw(); return more;
  };
  s4.draw = function () {
    const x = this.x, th = this.thD, r = this.rD, ch = this.chain || {};
    [['ch4a', ch.a], ['ch4b', ch.b], ['ch4c', ch.c], ['ch4d', ch.d]].forEach(([id, v]) => { const e = document.getElementById(id); e.textContent = v == null ? '–' : f(v, 3); });
    document.getElementById('rl4c').classList.toggle('hot', ch.hot === 'c'); document.getElementById('rl4a').classList.toggle('hot', ch.hot === 'ab'); document.getElementById('rl4b').classList.toggle('hot', ch.hot === 'ab');
    { const { g, W, H } = ctx(this.cv('c4a')), xr = [-6.5, 6.5], base = H - 26, F = frame({ l: 8, r: W - 8, t: 26, b: H * .47 }, xr, [0, .37]), S = K.S4;
      const bg = fn(F, z => (1 - S.pi) * Math.exp(K.logN(z, S.c, S.sb2)), xr[0], xr[1], 120), sgn = fn(F, z => S.pi * Math.exp(K.logN(z, th, S.ss2)), xr[0], xr[1], 260);
      path(g, bg, { c: C.muted, w: 1.6 }); area(g, sgn, F.box.b, rgba(C.alt, .18)); path(g, sgn, { c: C.alt, w: 2.2 }); seg(g, F.box.l, F.box.b, F.box.r, F.box.b, C.muted, 1);
      const px = F.X(th); seg(g, px, 18, px, base, C.ink, 1, [3, 3]); txt(g, 'θ = ' + f(th), clamp(px, 34, W - 34), 13, { a: 'center', c: C.ink, w: 650 });
      const rad = W < 380 ? 3.2 : 4, sw = swarm(x, F.X, rad);
      sw.forEach(([sx, lev], i) => dot(g, sx, base - rad - 1 - lev * 2 * rad, rad - .4, mix([C.dotRgb, C.altRgb], [1 - r[i], r[i]]), false));
      gridX(g, F, 6, { vals: [-6, -4, -2, 0, 2, 4, 6], y: base }); }
    { const { g, W, H } = ctx(this.cv('c4b')), F = frame({ l: 44, r: W - 10, t: 10, b: H - 34 }, [-5, 5], this.yr); this.F.b = F;
      gridY(g, F, 5); gridX(g, F, 5, { vals: [-4, -2, 0, 2, 4] }); txt(g, 'θ', F.box.r, H - 4, { a: 'right', c: C.ink, w: 650 });
      clipBox(g, F);
      const yl = this.ll(th), yb = this.bd(r, th), px = F.X(th);
      path(g, fn(F, t => this.bd(r, t), -5, 5, 200), { c: C.approx, w: 2.2 }); path(g, this.grid.map(p => [F.X(p[0]), F.Y(p[1])]), { c: C.exact, w: 2.6 });
      seg(g, px, F.box.t, px, F.box.b, C.muted, 1, [3, 3]); hatch(g, px - 6, F.Y(yl), 12, F.Y(Math.max(yb, this.yr[0])) - F.Y(yl), C.approx);
      const tr = this.trail.map(p => [F.X(p[0]), F.Y(p[1])]); path(g, tr, { c: rgba(C.ink, .55), w: 1.2 }); tr.forEach(p => dot(g, p[0], p[1], 2.6, C.ink, false));
      if (yb > this.yr[0]) dot(g, px, F.Y(yb), 5, C.approx); dot(g, px, F.Y(yl), 5, C.exact);
      g.restore();
      if (this.hover && this.hover.key === 'b') { const t = clamp(F.ix(this.hover.x), -5, 5); seg(g, F.X(t), F.box.t, F.X(t), F.box.b, C.muted, 1); tip(g, F, F.X(t), [{ t: 'θ = ' + f(t) }, { t: 'log-likelihood ' + f(this.ll(t), 3), c: C.exact }, { t: 'ELBO ' + f(this.bd(r, t), 3), c: C.approx }]); } }
  };
  $$('[data-start]', s4.el).forEach(b => b.addEventListener('click', () => { s4.start = Number(b.dataset.start); s4.restart(); }));
  s4.clickOn('c4b', 'b', t => { s4.start = clamp(t, -4.8, 4.8); s4.restart(); });
  s4.hoverOn('c4b', 'b');

  /* ================= 5 · mixture ================= */
  const s5 = new Scene('mixture', 260);
  s5.X = K.gmmData(3); s5.N = s5.X.length; s5.seeds = [1, 19, 4, 11, 6, 37]; s5.si = 0;
  s5.copy = M => ({ weight: M.weight.slice(), mean: M.mean.map(p => p.slice()), cov: M.cov.map(c => c.slice()) });
  s5.softFinal = function () { let M = K.gmmInit(this.X, 3, this.seeds[this.si]), p = -Infinity; for (let i = 0; i < 400; i++) { const r = K.gmmE(this.X, M); M = K.gmmM(this.X, r, M); const l = K.gmmMetrics(this.X, M, r).ll; if (Math.abs(l - p) < 2e-5 * this.N) { p = l; break; } p = l; } return p / this.N; };
  s5.init = function () {
    this.hard = radio('mode5', this.el) === 'hard'; this.M = K.gmmInit(this.X, 3, this.seeds[this.si]); this.r = this.X.map(() => [1 / 3, 1 / 3, 1 / 3]); this.rD = this.r; this.MD = this.copy(this.M);
    this.next = 'E'; this.iter = 0; this.hist = [Object.assign(K.gmmMetrics(this.X, this.M, this.r), { kind: 'start' })];
    this.say('Three components start at random centres with unit circles, and every point is undecided. ' + (this.hard ? 'In this mode the E-step gives each point <b>entirely</b> to its most likely component.' : 'Press Play to alternate the two half-steps.'));
  };
  s5.step = async function () {
    const dur = Math.max(150, 640 * Math.pow(.8, this.iter)), N = this.N, last = this.hist[this.hist.length - 1]; this.gap = Math.max(60, 260 * Math.pow(.8, this.iter));
    if (this.next === 'E') {
      const r0 = this.r, soft = K.gmmE(this.X, this.M), r1 = this.hard ? K.gmmHard(soft) : soft;
      const ok = await this.tween(dur, u => { this.rD = r0.map((row, i) => row.map((v, k) => lerp(v, r1[i][k], u))); }); if (!ok) return false;
      this.r = r1; this.rD = r1; this.next = 'M'; const m = Object.assign(K.gmmMetrics(this.X, this.M, r1), { kind: 'E' }); this.hist.push(m);
      this.say(this.hard ? `<b>E-step</b> (winner takes all): the ELBO rose to ${f(m.elbo / N, 3)}, but it still sits <b>${f((m.ll - m.elbo) / N, 3)}</b> below the likelihood. A one-hot q is not the posterior, so the gap stays open.`
        : `<b>E-step</b>: points recoloured. The likelihood did not move (${f(m.ll / N, 3)}); the ELBO rose by ${f((m.elbo - last.elbo) / N, 3)} and now <b>touches it</b>.`);
      this.draw(); return true;
    }
    const M0 = this.copy(this.M), M1 = K.gmmM(this.X, this.r, this.M);
    const ok = await this.tween(dur * 1.25, u => { this.MD = { weight: M0.weight.map((v, k) => lerp(v, M1.weight[k], u)), mean: M0.mean.map((p, k) => p.map((v, j) => lerp(v, M1.mean[k][j], u))), cov: M0.cov.map((c, k) => c.map((v, j) => lerp(v, M1.cov[k][j], u))) }; }); if (!ok) return false;
    this.M = M1; this.MD = this.copy(M1); this.next = 'E'; this.iter++; const m = Object.assign(K.gmmMetrics(this.X, M1, this.r), { kind: 'M' }); this.hist.push(m);
    const dl = (m.ll - last.ll) / N, more = Math.abs(dl) > 2e-5 && this.iter < 70;
    if (more) this.say(`<b>M-step</b> ${this.iter}: ellipses refit to the frozen colours. ELBO ${sg((m.elbo - last.elbo) / N)}, likelihood ${sg(dl)}` + (dl < -1e-9 ? ' — <b>the likelihood fell</b>, which exact EM never allows.' : '.') + ` Gap reopened: ${f((m.ll - m.elbo) / N, 3)}.`);
    else { const good = m.ll / N > -3.2; this.say(`Converged after <b>${this.iter} iterations</b> at ${f(m.ll / N, 3)} nats per point. ` + (this.hard ? `A gap of ${f((m.ll - m.elbo) / N, 3)} is still open. ` + (S => `Soft EM from the same start ends at ${f(S, 3)}` + (S - m.ll / N > .005 ? `, <b>${f(S - m.ll / N, 3)} higher</b>.` : ', about the same this time.'))(this.softFinal()) : good ? 'Each component sits on one cluster. Try “New start”, or “Winner takes all”.' : 'This is a <b>worse local maximum</b>: two components share one cluster, and the third covers the other two. Other starts reach −3.163.')); }
    this.draw(); return more;
  };
  s5.draw = function () {
    const X = this.X, M = this.MD, r = this.rD, N = this.N;
    $('#chips5').innerHTML = [0, 1, 2].map(k => `<span><i class="sw dotm" style="--c:${C.comp[k]}"></i>N<sub>${k + 1}</sub> = <b>${f(r.reduce((s, row) => s + row[k], 0), 1)}</b></span>`).join('');
    { const { g, W, H } = ctx(this.cv('c5a')), xr = [-6.2, 4.6], yr = [-4.1, 4.2], sc = Math.min((W - 8) / (xr[1] - xr[0]), (H - 8) / (yr[1] - yr[0])), cx = W / 2, cy = H / 2, mx = (xr[0] + xr[1]) / 2, my = (yr[0] + yr[1]) / 2;
      const F = { X: x => cx + (x - mx) * sc, Y: y => cy - (y - my) * sc };
      X.forEach((p, i) => dot(g, F.X(p[0]), F.Y(p[1]), 3.4, mix(C.compRgb, r[i]), true));
      M.mean.forEach((mu, k) => { const c = M.cov[k]; path(g, ellipse(F, mu[0], mu[1], c[0], c[1], c[2]), { fill: rgba(C.comp[k], .07), c: C.comp[k], w: 2.4 });
        const px = F.X(mu[0]), py = F.Y(mu[1]); seg(g, px - 5, py, px + 5, py, C.comp[k], 2.5); seg(g, px, py - 5, px, py + 5, C.comp[k], 2.5); txt(g, String(k + 1), px + 8, py - 7, { c: C.ink, w: 700, size: 13, halo: true }); }); }
    { const { g, W, H } = ctx(this.cv('c5b')), h = this.hist, n = h.length, from = n >= 4 ? 2 : 0, vals = h.slice(from).flatMap(m => [m.ll / N, m.elbo / N]), hi = Math.max(...vals), lo0 = Math.min(...vals), lo = Math.max(lo0, hi - 1.2), pad = Math.max(.02, (hi - lo) * .08);
      const F = frame({ l: 46, r: W - 14, t: 12, b: H - 36 }, [0, Math.max(12, n - 1)], [lo - pad, hi + pad]); this.F.b = F; gridY(g, F, 5);
      seg(g, F.box.l, F.box.b, F.box.r, F.box.b, C.muted, 1);
      if (n <= 27) h.forEach((m, i) => txt(g, i ? m.kind : '0', F.X(i), F.box.b + 14, { a: 'center', size: 10.5, c: m.kind === 'E' ? C.ink : C.muted, w: m.kind === 'E' ? 700 : 400 })); else gridX(g, F, 6, { d: 0 });
      txt(g, n <= 27 ? 'half-steps: E = assignments, M = parameters' : 'half-step', (F.box.l + F.box.r) / 2, H - 5, { a: 'center', size: 11 });
      const yv = v => F.Y(Math.max(v, lo - pad)), L = h.map((m, i) => [F.X(i), yv(m.ll / N)]), E = h.map((m, i) => [F.X(i), yv(m.elbo / N)]), under = h.some(m => m.elbo / N < lo - pad);
      clipBox(g, F); path(g, E, { c: C.approx, w: 2 }); path(g, L, { c: C.exact, w: 2 }); g.restore();
      const rr = n > 40 ? 2 : 3.2; h.forEach((m, i) => { if (m.elbo / N >= lo - pad) dot(g, E[i][0], E[i][1], rr, C.approx, n <= 40); if (m.ll / N >= lo - pad) dot(g, L[i][0], L[i][1], rr, C.exact, n <= 40); });
      if (under) txt(g, '↓ the first values are below this scale', F.box.l + 8, F.box.b - 8, { size: 11, halo: true });
      const e = h[n - 1]; txt(g, `gap now ${f((e.ll - e.elbo) / N, 3)}`, F.box.r, F.box.t + 10, { a: 'right', c: C.ink, w: 650, halo: true });
      if (this.hover && this.hover.key === 'b') { const i = clamp(Math.round(F.ix(this.hover.x)), 0, n - 1), m = h[i]; seg(g, F.X(i), F.box.t, F.X(i), F.box.b, C.muted, 1, [3, 3]);
        tip(g, F, F.X(i), [{ t: i ? `half-step ${i} (${m.kind})` : 'start' }, { t: 'log-likelihood ' + f(m.ll / N, 3), c: C.exact }, { t: 'ELBO ' + f(m.elbo / N, 3), c: C.approx }, { t: 'gap ' + f((m.ll - m.elbo) / N, 3) }]); } }
  };
  $('#newstart5').addEventListener('click', () => { s5.si = (s5.si + 1) % s5.seeds.length; s5.restart(); });
  $$('input[name=mode5]', s5.el).forEach(i => i.addEventListener('change', () => s5.restart()));
  s5.hoverOn('c5b', 'b');

  /* ================= 6 · variational EM ================= */
  const s6 = new Scene('variational-em', 420);
  s6.x = K.s6Data(5, 80, 1.6); s6.N = 80; s6.wM = K.s6MLE(s6.x); s6.wV = K.s6VEMfix(s6.x); s6.xt = Math.sqrt(K.meanSq(s6.x)); s6.start = 'mle';
  s6.ll = function (w) { return K.s6LL(this.x, w) / this.N; }; s6.env = function (w) { return this.ll(w) - K.s6Gap(w); };
  s6.curve = []; for (let w = .02; w <= 3.0001; w += .02) s6.curve.push([w, s6.ll(w), s6.env(w)]);
  s6.yr = [Math.min(...s6.curve.filter(p => p[0] > .15).map(p => p[2])) - .05, s6.ll(s6.wM) + .14];
  s6.fit = function (w) { const q = K.s6E(this.x, w, this.mode === 'em'); q.wfit = w; return q; };
  s6.init = function () {
    this.mode = radio('mode6', this.el); this.w = this.start === 'mle' ? this.wM : this.start === 'small' ? .3 : this.start; this.q = this.fit(this.w); this.qD = this.q; this.wD = this.w; this.next = 'M'; this.iter = 0;
    this.base = { l: this.ll(this.w), e: K.s6Bound(this.x, this.q, this.w) / this.N }; this.trail = [[this.w, this.base.l]];
    this.say(this.mode === 'vem' ? `Start at w = ${f(this.w)} with the best factorised q for that w. On the right, the dashed curve is the ELBO for this q; it touches the solid orange curve, <b>not the blue one</b>.` : `Exact E-step: q is the true posterior, so the dashed ELBO touches the blue likelihood at w = ${f(this.w)}. This is ordinary EM.`);
  };
  s6.step = async function () {
    const dur = Math.max(150, 800 * Math.pow(.8, this.iter)), N = this.N; this.gap = Math.max(60, 420 * Math.pow(.78, this.iter));
    if (this.next === 'M') {
      const w0 = this.w, w1 = K.s6M(this.x, this.q); this.say(`<b>M-step</b>: with q fixed, move w from ${f(w0, 3)} to the top of the dashed curve, <b>${f(w1, 3)}</b>.`);
      const ok = await this.tween(dur, u => { this.wD = lerp(w0, w1, u); }); if (!ok) return false; this.prev = w0; this.w = w1; this.wD = w1; this.next = 'E'; this.draw(); return true;
    }
    const q0 = this.q, q1 = this.fit(this.w);
    const ok = await this.tween(dur * .8, u => { this.qD = { m: q0.m.map((v, i) => lerp(v, q1.m[i], u)), var1: lerp(q0.var1, q1.var1, u), cov: lerp(q0.cov, q1.cov, u), wfit: lerp(q0.wfit, q1.wfit, u) }; }); if (!ok) return false;
    this.q = q1; this.qD = q1; this.next = 'M'; this.iter++; const l = this.ll(this.w), e = K.s6Bound(this.x, q1, this.w) / N; this.trail.push([this.w, l]);
    const dl = l - this.base.l, de = e - this.base.e, more = Math.abs(this.w - this.prev) > 1.5e-3 && this.iter < 80;
    if (this.mode === 'vem') this.say(more ? `<b>E-step</b>: refit the factorised q at w = ${f(this.w, 3)}. Since the start the ELBO is ${sg(de)} and the likelihood is <b>${sg(dl)}</b> nats per observation.`
      : `Settled at <b>w = ${f(this.w, 3)}</b>, the peak of the orange curve. The likelihood peak is at w = ${f(this.wM, 3)}. ` + (dl < -1e-4 ? `The ELBO rose at every step (${sg(de)} in total) while the likelihood <b>fell</b> by ${f(-dl, 3)}.` : `Likelihood and ELBO both rose from this start, but the method stops short of the likelihood peak, ${f(this.ll(this.wM) - l, 3)} nats per observation below it.`));
    else this.say(more ? `<b>E-step</b>: exact posterior at w = ${f(this.w, 3)}; the gap is closed again. Likelihood since the start: ${sg(dl)}.` : `Exact EM converged at <b>w = ${f(this.w, 3)}</b>; the likelihood peak is at ${f(this.wM, 3)}. Switch to the factorised E-step to see where that one ends up.`);
    this.draw(); return more;
  };
  s6.draw = function () {
    const N = this.N, w = this.wD, q = this.qD, a = w * w, c = 1 + 2 * a, l = this.ll(w), e = K.s6Bound(this.x, q, w) / N;
    $('#d6l').textContent = sg(l - this.base.l); $('#d6e').textContent = sg(e - this.base.e); $('#d6k').textContent = sg((l - e) - (this.base.l - this.base.e));
    { const { g, W, H } = ctx(this.cv('c6a')), S = Math.min(W - 40, H - 30), lft = (W - S) / 2 + 12, F = frame({ l: lft, r: lft + S, t: 6, b: 6 + S }, [-2.6, 3.2], [-2.6, 3.2]);
      for (let i = -2; i <= 3; i++) { seg(g, F.X(i), F.box.t, F.X(i), F.box.b, C.rule, 1); seg(g, F.box.l, F.Y(i), F.box.r, F.Y(i), C.rule, 1); if (i < 3) { txt(g, f(i, 0), F.X(i), F.box.b + 14, { a: 'center', size: 11 }); txt(g, f(i, 0), F.box.l - 6, F.Y(i), { a: 'right', b: 'middle', size: 11 }); } }
      txt(g, 'z₁', F.X(3), F.box.b + 15, { a: 'center', c: C.ink, w: 700, size: 13 }); txt(g, 'z₂', F.box.l - 6, F.Y(3), { a: 'right', b: 'middle', c: C.ink, w: 700, size: 13 });
      clipBox(g, F); const s = this.xt / Math.max(w, .05); seg(g, F.X(-3), F.Y(s + 3), F.X(s + 3), F.Y(-3), C.muted, 1.2, [5, 4]);
      const mt = w * this.xt / c; path(g, ellipse(F, mt, mt, (1 + a) / c, -a / c, (1 + a) / c), { fill: rgba(C.exact, .10), c: C.exact, w: 2.2 });
      const wf = q.wfit, mq = wf * this.xt / (1 + 2 * wf * wf); path(g, ellipse(F, mq, mq, q.var1, q.cov, q.var1), { fill: rgba(C.approx, .13), c: C.approx, w: 2.5, dash: this.mode === 'em' ? [7, 5] : null }); dot(g, F.X(mq), F.Y(mq), 3.5, C.approx);
      g.restore();
      txt(g, `gain w = ${f(w)}`, F.box.l + 8, F.box.b - 26, { c: C.ink, size: 12, w: 650, halo: true }); txt(g, `posterior correlation ${f(K.s6Rho(w))}`, F.box.l + 8, F.box.b - 9, { c: C.ink, size: 12, halo: true }); }
    { const { g, W, H } = ctx(this.cv('c6b')), F = frame({ l: 46, r: W - 10, t: 10, b: H - 34 }, [0, 3], this.yr); this.F.b = F; gridY(g, F, 5); gridX(g, F, 6, { vals: [0, .5, 1, 1.5, 2, 2.5, 3], fmt: v => f(v, 1) }); txt(g, 'gain w', F.box.r, H - 4, { a: 'right', c: C.ink, w: 650 });
      clipBox(g, F);
      [[this.wM, C.exact, 1], [this.wV, C.approx, 2]].forEach(([x, col, j]) => seg(g, F.X(x), F.Y(this.curve.find(p => p[0] >= x)[j]), F.X(x), F.box.b, rgba(col, .6), 1.2, [2, 3]));
      path(g, fn(F, t => K.s6Bound(this.x, q, t) / N, .02, 3, 150), { c: C.approx, w: 1.6, dash: [6, 4] });
      path(g, this.curve.map(p => [F.X(p[0]), F.Y(p[2])]), { c: C.approx, w: 2.4 }); path(g, this.curve.map(p => [F.X(p[0]), F.Y(p[1])]), { c: C.exact, w: 2.6 });
      const px = F.X(w); seg(g, px, F.box.t, px, F.box.b, C.muted, 1, [3, 3]); hatch(g, px - 6, F.Y(l), 12, F.Y(e) - F.Y(l), C.approx);
      const tr = this.trail.map(p => [F.X(p[0]), F.Y(p[1])]); path(g, tr, { c: rgba(C.ink, .55), w: 1.2 }); tr.forEach(p => dot(g, p[0], p[1], 2.6, C.ink, false));
      dot(g, px, F.Y(e), 5, C.approx); dot(g, px, F.Y(l), 5, C.exact); g.restore();
      txt(g, 'likelihood peak', F.X(this.wM) + 5, F.box.b - 8, { size: 11, c: C.ink, halo: true }); txt(g, 'ELBO peak', F.X(this.wV) - 5, F.box.b - 8, { a: 'right', size: 11, c: C.ink, halo: true });
      if (this.hover && this.hover.key === 'b') { const t = clamp(F.ix(this.hover.x), .02, 3); seg(g, F.X(t), F.box.t, F.X(t), F.box.b, C.muted, 1); tip(g, F, F.X(t), [{ t: 'w = ' + f(t) }, { t: 'log-likelihood ' + f(this.ll(t), 3), c: C.exact }, { t: 'best factorised ELBO ' + f(this.env(t), 3), c: C.approx }, { t: 'gap ' + f(K.s6Gap(t), 3) }]); } }
  };
  $$('input[name=mode6]', s6.el).forEach(i => i.addEventListener('change', () => s6.restart()));
  $$('[data-start6]', s6.el).forEach(b => b.addEventListener('click', () => { s6.start = b.dataset.start6; s6.restart(); }));
  s6.clickOn('c6b', 'b', t => { s6.start = clamp(t, .08, 2.95); s6.restart(); });
  s6.hoverOn('c6b', 'b');

  /* ================= 7 · Bayesian VI ================= */
  const s7 = new Scene('bayesian', 480);
  s7.pools = K.s7Pools(26); s7.sizes = [6, 12, 24, 60, 120, 240];
  s7.init = function () {
    const n = this.sizes[Number($('#n7').value)]; $('#n7o').textContent = n; this.x = K.s7Data(this.pools, n / 6, 5 * n / 6); this.nA = n / 6;
    this.m = [-.5, .5]; this.v = [K.S7.t2, K.S7.t2]; this.r = this.x.map(() => [.5, .5]); this.mu = [-.5, .5]; this.D = { m: this.m.slice(), v: this.v.slice(), r: this.r, mu: this.mu.slice() };
    this.next = 'r'; this.iter = 0; this.elbo = K.s7Elbo(this.x, this.r, this.m, this.v);
    this.say(`${n} points: ${n / 6} from the left cluster and ${5 * n / 6} from the right. Before any update, q for each mean is as wide as the prior. EM’s estimates start at the same two positions.`);
  };
  s7.step = async function () {
    const dur = Math.max(180, 760 * Math.pow(.78, this.iter)); this.gap = Math.max(70, 480 * Math.pow(.75, this.iter));
    if (this.next === 'r') {
      const r0 = this.r, r1 = K.s7R(this.x, this.m, this.v); this.say(`Update <b>q(assignments)</b> using the current beliefs about the means, including their uncertainty v<sub>k</sub>.`);
      const ok = await this.tween(dur, u => { this.D.r = r0.map((row, i) => row.map((v, k) => lerp(v, r1[i][k], u))); }); if (!ok) return false; this.r = r1; this.D.r = r1; this.next = 'mu'; this.draw(); return true;
    }
    const u1 = K.s7Mu(this.x, this.r), em = K.s7EM(this.x, this.mu), m0 = this.m, v0 = this.v, mu0 = this.mu;
    const ok = await this.tween(dur, u => { this.D.m = m0.map((a, k) => lerp(a, u1.m[k], u)); this.D.v = v0.map((a, k) => Math.exp(lerp(Math.log(a), Math.log(u1.v[k]), u))); this.D.mu = mu0.map((a, k) => lerp(a, em.mu[k], u)); }); if (!ok) return false;
    this.m = u1.m; this.v = u1.v; this.mu = em.mu; this.D.m = u1.m.slice(); this.D.v = u1.v.slice(); this.D.mu = em.mu.slice(); this.next = 'r'; this.iter++;
    const e = K.s7Elbo(this.x, this.r, this.m, this.v), more = e - this.elbo > 1e-4 && this.iter < 40; this.elbo = e;
    const sd = this.v.map(Math.sqrt), odds = Math.exp(-(this.v[0] - this.v[1]) / (2 * K.S7.s2));
    this.say(more ? `Update <b>q(means)</b>: each bell moves to the weighted mean of its points and narrows to sd ${f(sd[0])} and ${f(sd[1])}. ELBO ${f(e, 2)}.`
      : `Converged after ${this.iter} rounds. The small cluster’s mean is known to within <b>±${f(sd[0])}</b>, the large one to <b>±${f(sd[1])}</b>; EM reports ${f(this.mu[0])} and ${f(this.mu[1])} with no width. The v<sub>k</sub> term multiplies the small cluster’s odds for a borderline point by <b>${f(odds)}</b>. Move the slider to change the amount of data.`);
    this.draw(); return more;
  };
  s7.draw = function () {
    const D = this.D, x = this.x, Nk = [0, 1].map(k => D.r.reduce((s, row) => s + row[k], 0)), sd = D.v.map(Math.sqrt), cols = [C.c1, C.alt], rgbs = [C.c1Rgb, C.altRgb];
    $('#chips7').innerHTML = `<span><i class="sw dotm" style="--c:${C.c1}"></i>A: mean ${f(D.m[0])} ± <b>${f(sd[0])}</b>, N<sub>A</sub> = ${f(Nk[0], 1)}</span><span><i class="sw dotm" style="--c:${C.alt}"></i>B: mean ${f(D.m[1])} ± <b>${f(sd[1])}</b>, N<sub>B</sub> = ${f(Nk[1], 1)}</span><span>EM: ${f(D.mu[0])} and ${f(D.mu[1])}, no width</span>`;
    { const { g, W, H } = ctx(this.cv('c7a')), xr = [-7, 7], base = H - 26, F = frame({ l: 8, r: W - 8, t: 30, b: H * .50 }, xr, [0, 1.06]);
      txt(g, 'Belief about each cluster mean', 8, 13, { size: 11.5 });
      path(g, fn(F, z => Math.exp(-.5 * z * z / K.S7.t2), xr[0], xr[1], 120), { c: C.muted, w: 1.4, dash: [5, 4] });
      [0, 1].forEach(k => { const s = sd[k], lo = Math.max(xr[0], D.m[k] - 4.5 * s), hi = Math.min(xr[1], D.m[k] + 4.5 * s), p = fn(F, z => Math.exp(-.5 * (z - D.m[k]) ** 2 / D.v[k]), lo, hi, 90); area(g, p, F.box.b, rgba(cols[k], .22)); path(g, p, { c: cols[k], w: 2.2 }); });
      seg(g, F.box.l, F.box.b, F.box.r, F.box.b, C.muted, 1);
      D.mu.forEach((mu, k) => { const px = F.X(mu), py = F.box.b + 3; path(g, [[px - 6, py + 11], [px + 6, py + 11], [px, py]], { fill: C.ink, close: true }); if (k === 0) txt(g, 'EM', px - 10, py + 12, { a: 'right', c: C.ink, size: 11, w: 650 }); });
      const rad = this.x.length > 100 || W < 380 ? 2.6 : 3.6, sw = swarm(x, F.X, rad);
      sw.forEach(([sx, lev], i) => dot(g, sx, base - rad - 1 - lev * 2 * rad, rad - .3, mix(rgbs, D.r[i]), false));
      gridX(g, F, 6, { vals: [-6, -4, -2, 0, 2, 4, 6], y: base }); }
    { const { g, W, H } = ctx(this.cv('c7b')), L = Math.log10, F = frame({ l: 40, r: W - 14, t: 12, b: H - 38 }, [L(.4), L(300)], [0, 3.3]); gridY(g, F, 4);
      gridX(g, F, 5, { vals: [1, 3, 10, 30, 100, 300].map(L), fmt: v => String(Math.round(Math.pow(10, v))) }); txt(g, 'points assigned to the cluster', (F.box.l + F.box.r) / 2, H - 6, { a: 'center', size: 11 });
      seg(g, F.box.l, F.Y(3), F.box.r, F.Y(3), C.muted, 1.2, [5, 4]); txt(g, 'prior width', F.box.r, F.Y(3) - 6, { a: 'right', size: 11 });
      path(g, fn(F, t => 1 / Math.sqrt(1 / K.S7.t2 + Math.pow(10, t) / K.S7.s2), L(.4), L(300), 120), { c: C.ink, w: 2 });
      txt(g, 'EM: zero width', F.box.l + 6, F.Y(0) - 6, { size: 11 });
      [0, 1].forEach(k => { const px = F.X(L(clamp(Nk[k], .4, 300))), py = F.Y(Math.min(3.3, sd[k])); dot(g, px, py, 6, cols[k]); txt(g, (k ? 'B' : 'A') + '  ±' + f(sd[k]), px + 10, py - 8, { c: C.ink, w: 650, halo: true }); }); }
  };
  $('#n7').addEventListener('input', () => s7.restart());

  /* ---------- boot ---------- */
  readColors();
  scenes.forEach(s => { s.init(); s.sync(); s.draw(); });
  const redraw = () => { readColors(); scenes.forEach(s => s.draw()); };
  let rz = 0; addEventListener('resize', () => { cancelAnimationFrame(rz); rz = requestAnimationFrame(redraw); });
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', redraw);
  new MutationObserver(redraw).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme', 'class', 'style'] });
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(redraw);
  if ('IntersectionObserver' in window) {
    const first = new Map(), stage = new Map();
    const start = new IntersectionObserver(es => es.forEach(e => { const s = first.get(e.target); if (e.intersectionRatio >= .6 && !s.started && !REDUCED) { s.started = true; s.play(); } }), { threshold: [.6] });
    const vis = new IntersectionObserver(es => es.forEach(e => { const s = stage.get(e.target);
      if (!e.isIntersecting && s.playing) { s.pause(); s.autoPaused = true; } else if (e.isIntersecting && s.autoPaused) { s.autoPaused = false; s.play(); } }), { threshold: [0] });
    scenes.forEach(s => { const c = $('canvas', s.el), st = $('.stage', s.el); first.set(c, s); stage.set(st, s); start.observe(c); vis.observe(st); });
  }
  $$('.toc a, .verdict a').forEach(a => a.addEventListener('click', e => { const t = document.getElementById(a.getAttribute('href').slice(1)); if (t) { e.preventDefault(); t.scrollIntoView({ behavior: REDUCED ? 'auto' : 'smooth', block: 'start' }); } }));
})();
