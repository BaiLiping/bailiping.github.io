// Planar covariance ellipses use the 95th percentile of chi-square(2).
const CHI2_95 = -2 * Math.log(0.05);
const colors = [
  '#007780', '#915b26', '#6456ad', '#ad465c', '#3476af', '#4b812e',
  '#a24f87', '#277c59', '#936732', '#735983', '#2367a0', '#ad592d',
];
const colorFor = id => colors[Math.abs(id) % colors.length];
const clamp = (n, low, high) => Math.min(high, Math.max(low, n));
const labelFont = '12px ui-monospace, SFMono-Regular, Consolas, monospace';

export function formatProbability(value) {
  if (value === 0 || value === 1) return String(value);
  if (value < 0.001) return value.toExponential(2).replace('e+', 'e');
  if (value > 0.9995) return '1−' + (1 - value).toExponential(1).replace('e+', 'e');
  // Significant digits retain small probabilities without suggesting a value of one.
  return String(Number(value.toPrecision(4)));
}

function originLabel(origin) {
  if (origin === -1) return 'clutter';
  return origin == null ? 'unknown' : 'T' + origin;
}

function ellipse(ctx, x, y, scale, [xx, xy, yy]) {
  const d = Math.hypot(xx - yy, 2 * xy);
  const a = scale * Math.sqrt(CHI2_95 * Math.max(0, (xx + yy + d) / 2));
  const b = scale * Math.sqrt(CHI2_95 * Math.max(0, (xx + yy - d) / 2));
  if (a === 0) return;
  // Screen coordinates invert the y axis.
  ctx.beginPath();
  ctx.ellipse(x, y, a, b, -Math.atan2(2 * xy, xx - yy) / 2, 0, 2 * Math.PI);
  ctx.stroke();
}

function polygon(ctx, x, y, radius, sides) {
  ctx.beginPath();
  for (let i = 0; i < sides; i++) {
    const theta = 2 * Math.PI * i / sides - Math.PI / 2;
    const px = x + radius * Math.cos(theta), py = y + radius * Math.sin(theta);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.closePath();
}

function tickStep(rawStep) {
  const magnitude = 10 ** Math.floor(Math.log10(rawStep));
  const unit = rawStep / magnitude;
  return (unit < 1.5 ? 1 : unit < 3.5 ? 2 : unit < 7.5 ? 5 : 10) * magnitude;
}

function histories(frames, field, key) {
  const entries = new Map();
  frames.forEach((frame, index) => {
    for (const point of frame[field] ?? []) {
      const id = point[key];
      if (!entries.has(id)) entries.set(id, []);
      entries.get(id).push({index, x: point.x, y: point.y});
    }
  });
  return entries;
}

function sceneBounds(data) {
  const {x, y, range} = data.station;
  const bounds = {xmin: x-range, xmax: x+range, ymin: y-range, ymax: y+range};
  for (const frame of data.frames) {
    for (const points of [frame.ett, frame.grbp ?? [], frame.truth, frame.returns]) {
      for (const point of points) {
        bounds.xmin = Math.min(bounds.xmin, point.x);
        bounds.xmax = Math.max(bounds.xmax, point.x);
        bounds.ymin = Math.min(bounds.ymin, point.y);
        bounds.ymax = Math.max(bounds.ymax, point.y);
      }
    }
  }
  return bounds;
}

// A very crowded portrait plot has room for only a few tags per row. Discrete
// slots avoid stacking text at the same spot when a cluster contains many births.
function portraitTags(ctx, tracks, rect) {
  const widths = tracks.map(t => Math.ceil(ctx.measureText(t.text).width) + 7);
  const height = 16, rowStep = height + 1;
  const rows = Math.max(1, Math.floor((rect.height - 4) / rowStep));
  const columns = Math.max(Math.ceil(tracks.length / rows),
    Math.floor((rect.width - 4) / (Math.max(...widths) + 1)));
  if ((rect.width - 4) / columns < 76) return null;
  const cell = (rect.width - 4) / columns, slots = [];
  for (let row = 0; row < rows; row++) {
    for (let col = 0; col < columns; col++) {
      const x = rect.left + 2 + cell * (col + 0.5), y = rect.top + 2 + height/2 + rowStep * row;
      const anchors = tracks.filter(t => Math.abs(x-t.x) < cell/2 && Math.abs(y-t.y) < rowStep/2).length;
      slots.push({x, y, anchors});
    }
  }
  return tracks.map((track, i) => {
    let best = 0, bestScore = Infinity;
    slots.forEach((s, j) => {
      const score = Math.hypot(s.x - track.x, s.y - track.y) + s.anchors * 100;
      if (score < bestScore) { bestScore = score; best = j; }
    });
    const [s] = slots.splice(best, 1), w = Math.min(widths[i], cell - 1);
    return {...track, left: s.x - w/2, right: s.x + w/2, top: s.y-height/2, bottom: s.y+height/2};
  });
}

// Pack labels around their exact locations, allowing overlap when space runs out.
// The candidates and tie-breaking order are fixed so a paused frame is reproducible.
function placeTags(ctx, tracks, rect) {
  const height = rect.width < 500 ? 16 : 18, step = height + 3;
  const placed = [];
  const offsets = [0];
  for (let row = 1; row <= Math.min(20, Math.ceil(rect.height / step)); row++) {
    offsets.push(row, -row);
  }
  for (const track of tracks) {
    const {x, y, text} = track;
    const width = Math.ceil(ctx.measureText(text).width) + (rect.width < 500 ? 7 : 10);
    let bestScore = Infinity, best;
    for (let lane = 0; lane < (rect.width < 500 ? 3 : 2); lane++) {
      for (const row of offsets) {
        const top = clamp(y - height / 2 + row * step, rect.top + 2, rect.bottom - height - 2);
        for (const side of [1, -1]) {
          const left = clamp(x + side * (9 + lane * (width + 4)) - (side === -1 ? width : 0),
                             rect.left + 2, rect.right - width - 2);
          const right = left + width, bottom = top + height;
          const dx = x - clamp(x, left, right), dy = y - clamp(y, top, bottom);
          let score = Math.hypot(dx, dy) + Math.abs(top + height / 2 - y) * 0.15;
          if (!dx && !dy) score += 1000;
          if (score >= bestScore) continue;
          for (const other of placed) {
            const overlapX = Math.min(right + 1, other.right) - Math.max(left - 1, other.left);
            const overlapY = Math.min(bottom + 1, other.bottom) - Math.max(top - 1, other.top);
            if (overlapX > 0 && overlapY > 0) score += overlapX * overlapY * 4;
            if (score >= bestScore) break;
          }
          if (score >= bestScore) continue;
          for (const anchor of tracks) {
            if (anchor.x > left - 2 && anchor.x < right + 2 &&
                anchor.y > top - 2 && anchor.y < bottom + 2) score += 90;
          }
          if (score < bestScore) {
            bestScore = score;
            best = {...track, left, right, top, bottom};
          }
        }
        // An unobstructed label close to its center is already optimal.
        if (bestScore <= 9) break;
      }
      if (bestScore < width + 10) break;
    }
    placed.push(best);
  }
  return placed;
}

function drawTags(ctx, tracks, rect) {
  ctx.font = rect.width < 500 ? '11px system-ui, sans-serif' : labelFont;
  const slots = rect.width < 500 && tracks.length > 35 ? portraitTags(ctx, tracks, rect) : null;
  const placed = slots || placeTags(ctx, tracks, rect);
  ctx.setLineDash([]);
  ctx.lineWidth = 0.9;
  for (const tag of placed) {
    ctx.strokeStyle = tag.color;
    ctx.globalAlpha = 0.65;
    ctx.beginPath();
    ctx.moveTo(tag.x, tag.y);
    ctx.lineTo(clamp(tag.x, tag.left, tag.right), clamp(tag.y, tag.top, tag.bottom));
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  for (const t of placed) {
    const width = t.right - t.left;
    ctx.fillStyle = 'rgba(255,255,255,.94)';
    ctx.fillRect(t.left, t.top, width, t.bottom - t.top);
    ctx.strokeStyle = '#d9e2e4';
    ctx.strokeRect(t.left + .5, t.top + .5, width - 1, t.bottom - t.top - 1);
    ctx.fillStyle = t.color;
    ctx.fillRect(t.left, t.top + 1, 2, t.bottom - t.top - 2);
    ctx.fillStyle = '#182d38';
    ctx.fillText(t.text, t.left + 5, (t.top + t.bottom) / 2, width - 7);
  }
}

export function createScene(canvas, onViewChange) {
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('This browser does not support a 2D plotting canvas.');
  let data, bounds, trails, frameIndex = 0, method = 'ett';
  let centerX = 0, centerY = 0, zoom = 1;
  let raf = 0;
  let showTags = true;
  const pointers = new Map();
  canvas.style.cursor = 'grab';

  function geometry() {
    const width = canvas.clientWidth, height = canvas.clientHeight;
    const left = width < 550 ? 43 : 56, top = 14, right = width - 14, bottom = height - 42;
    const rect = {left, top, right, bottom, width: right - left, height: bottom - top};
    const scale = bounds && 0.93 * zoom * Math.min(rect.width / (bounds.xmax - bounds.xmin),
                                                  rect.height / (bounds.ymax - bounds.ymin));
    const mx = (left + right) / 2, my = (top + bottom) / 2;
    const sx = x => mx + (x - centerX) * scale, sy = y => my - (y - centerY) * scale;
    return {width, height, rect, scale, mx, my, sx, sy};
  }

  function axes(g) {
    const {width, height, rect: r, scale, sx, sy, mx, my} = g;
    ctx.fillStyle = '#fbfdfc';
    ctx.fillRect(r.left, r.top, r.width, r.height);
    const step = tickStep((width < 550 ? 62 : 88) / scale);
    const xmin = centerX + (r.left - mx) / scale, xmax = centerX + (r.right - mx) / scale;
    const ymin = centerY - (r.bottom - my) / scale, ymax = centerY - (r.top - my) / scale;
    ctx.font = '12px system-ui, sans-serif';
    ctx.strokeStyle = '#e2e9e9';
    ctx.fillStyle = '#566872';
    ctx.lineWidth = 1;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.beginPath();
    for (let n = Math.ceil(xmin / step); n <= Math.floor(xmax / step); n++) {
      const x = sx(n * step);
      ctx.moveTo(x, r.top); ctx.lineTo(x, r.bottom);
      ctx.fillText(String(Number((n * step).toPrecision(8))), x, r.bottom + 5);
    }
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (let n = Math.ceil(ymin / step); n <= Math.floor(ymax / step); n++) {
      const y = sy(n * step);
      ctx.moveTo(r.left, y); ctx.lineTo(r.right, y);
      ctx.fillText(String(Number((n * step).toPrecision(8))), r.left - 6, y);
    }
    ctx.stroke();
    ctx.strokeStyle = '#c9d5d4';
    ctx.strokeRect(r.left, r.top, r.width, r.height);
    ctx.fillStyle = '#354c57';
    ctx.textAlign = 'center';
    ctx.fillText('x (m)', mx, height - 8);
    ctx.save(); ctx.translate(9, my); ctx.rotate(-Math.PI / 2);
    ctx.fillText('y (m)', 0, 0); ctx.restore();
  }

  function trail(series, sx, sy) {
    ctx.beginPath();
    let previous = -2;
    for (const point of series) {
      if (point.index > frameIndex) break;
      if (previous === point.index - 1) ctx.lineTo(sx(point.x), sy(point.y));
      else ctx.moveTo(sx(point.x), sy(point.y));
      previous = point.index;
    }
    ctx.stroke();
  }

  function draw() {
    raf = 0;
    if (!data) return;
    const g = geometry(), {width, height, rect: r, scale, sx, sy} = g;
    if (r.width < 5 || r.height < 5) return;
    const ratio = window.devicePixelRatio || 1;
    const pw = Math.round(width * ratio), ph = Math.round(height * ratio);
    if (canvas.width !== pw || canvas.height !== ph) { canvas.width = pw; canvas.height = ph; }
    ctx.setTransform(pw / width, 0, 0, ph / height, 0, 0);
    ctx.fillStyle = '#fff';
    ctx.fillRect(0, 0, width, height);
    axes(g);
    ctx.save();
    ctx.beginPath(); ctx.rect(r.left, r.top, r.width, r.height); ctx.clip();
    const frame = data.frames[frameIndex], tracks = frame[method];
    const bsX = sx(data.station.x), bsY = sy(data.station.y);
    ctx.strokeStyle = '#87ac99';
    ctx.lineWidth = 1.5;
    ctx.setLineDash([6, 5]);
    ctx.beginPath(); ctx.arc(bsX, bsY, data.station.range * scale, 0, 2 * Math.PI); ctx.stroke();

    ctx.globalAlpha = 0.62;
    for (const truth of frame.truth) {
      ctx.strokeStyle = colorFor(truth.id);
      ctx.setLineDash([4, 4]);
      trail(trails.truth.get(truth.id), sx, sy);
    }
    ctx.globalAlpha = 0.43;
    ctx.lineWidth = 1.1;
    ctx.setLineDash([]);
    for (const t of tracks) {
      ctx.strokeStyle = colorFor(t.uid);
      trail(trails[method].get(t.uid), sx, sy);
    }
    ctx.globalAlpha = 1;
    for (const m of frame.returns) {
      const x = sx(m.x), y = sy(m.y);
      if (m.origin === -1 || m.origin == null) {
        ctx.strokeStyle = '#8b959b'; ctx.lineWidth = 1.2;
        ctx.beginPath(); ctx.moveTo(x - 2.8, y - 2.8); ctx.lineTo(x + 2.8, y + 2.8);
        ctx.moveTo(x + 2.8, y - 2.8); ctx.lineTo(x - 2.8, y + 2.8); ctx.stroke();
      } else {
        ctx.fillStyle = colorFor(m.origin);
        ctx.beginPath(); ctx.arc(x, y, 2.8, 0, 2 * Math.PI); ctx.fill();
      }
    }
    for (const truth of frame.truth) {
      ctx.strokeStyle = colorFor(truth.id); ctx.fillStyle = '#fff'; ctx.lineWidth = 2;
      polygon(ctx, sx(truth.x), sy(truth.y), 5, 4); ctx.fill(); ctx.stroke();
    }
    ctx.fillStyle = '#245e45'; polygon(ctx, bsX, bsY, 6, 5); ctx.fill();
    ctx.textAlign = 'left'; ctx.textBaseline = 'middle'; ctx.font = 'bold 12px system-ui, sans-serif';
    ctx.fillText('BS' + data.bs, bsX + 9, bsY);
    const tags = [];
    for (const t of tracks) {
      const x = sx(t.x), y = sy(t.y), color = colorFor(t.uid);
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.4; ctx.setLineDash([]);
      ellipse(ctx, x, y, scale, t.extent);
      ctx.lineWidth = 1.5; ctx.setLineDash([1.5, 2.8]);
      ellipse(ctx, x, y, scale, t.cov);
      ctx.fillStyle = color; ctx.fillRect(x - 2.5, y - 2.5, 5, 5);
      if (showTags && x >= r.left && x <= r.right && y >= r.top && y <= r.bottom) {
        const origin = originLabel(t.origin), probability = formatProbability(t.r);
        const compactOrigin = t.origin === -1 ? 'C' : t.origin == null ? '?' : origin;
        const compactR = probability.replace(/(\.\d*?[1-9])0+(?=e)/g, '$1').replace(/\.0+(?=e)/g, '');
        const text = r.width < 500 ? '#' + t.uid + ' ' + compactOrigin + ' r' + compactR
                                  : '#' + t.uid + ' · ' + origin + ' · r ' + probability;
        tags.push({x, y, color, text});
      }
    }
    if (showTags) drawTags(ctx, tags, r);
    ctx.restore();
  }

  function redraw() {
    if (!raf) raf = requestAnimationFrame(draw);
  }

  function fit() {
    if (!bounds) return;
    centerX = (bounds.xmin + bounds.xmax) / 2;
    centerY = (bounds.ymin + bounds.ymax) / 2;
    zoom = 1;
    onViewChange?.(zoom);
    redraw();
  }

  function setFrame(index, tracker) {
    frameIndex = index; method = tracker;
    if (data) canvas.setAttribute('aria-label',
      (method === 'grbp' ? 'GrBP-D' : data.source.newWeight===.5 ? 'Damped ETT-D' : 'Undamped ETT-D') + ' at frame ' + index +
      ', ' + data.frames[index][method].length + ' diagnostic tracks in the spatial plot');
    redraw();
  }

  function setData(dataset,tracker = method) {
    data = dataset;
    bounds = sceneBounds(data);
    trails = {
      ett: histories(data.frames, 'ett', 'uid'), grbp: histories(data.frames, 'grbp', 'uid'),
      truth: histories(data.frames, 'truth', 'id'),
    };
    setFrame(0, tracker);
    fit();
  }

  function zoomBy(factor, point, target) {
    if (!bounds) return;
    const {mx, my, scale} = geometry();
    const from = point || {x: mx, y: my}, to = target || from;
    const next = clamp(zoom * factor, 0.45, 50);
    const ratio = zoom / next;
    centerX += ((from.x - mx) - (to.x - mx) * ratio) / scale;
    centerY -= ((from.y - my) - (to.y - my) * ratio) / scale;
    zoom = next;
    onViewChange?.(zoom);
    redraw();
  }

  function localPoint(e) {
    const b = canvas.getBoundingClientRect();
    return {x: e.clientX - b.left, y: e.clientY - b.top};
  }
  function gesture() {
    const [a, b] = pointers.values();
    return b ? {x: (a.x+b.x)/2, y: (a.y+b.y)/2, span: Math.hypot(a.x-b.x, a.y-b.y)} : {...a, span: 0};
  }

  canvas.addEventListener('pointerdown', e => {
    if (!data || e.button !== 0 || pointers.size >= 2) return;
    canvas.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, localPoint(e));
    canvas.style.cursor = 'grabbing';
  });
  canvas.addEventListener('pointermove', e => {
    if (!pointers.has(e.pointerId)) return;
    const old = gesture();
    pointers.set(e.pointerId, localPoint(e));
    const next = gesture();
    zoomBy(old.span && next.span ? next.span / old.span : 1, old, next);
  });
  function release(e) {
    pointers.delete(e.pointerId);
    if (!pointers.size) canvas.style.cursor = 'grab';
  }
  canvas.addEventListener('lostpointercapture', release);
  canvas.addEventListener('pointercancel', release);
  canvas.addEventListener('pointerup', release);
  canvas.addEventListener('wheel', e => {
    if (!data) return;
    e.preventDefault();
    const delta = e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? canvas.clientHeight : 1);
    zoomBy(Math.exp(clamp(-delta * 0.0018, -0.5, 0.5)), localPoint(e));
  }, {passive: false});
  const observer = new ResizeObserver(redraw);
  observer.observe(canvas);
  return {setData, setFrame, zoomBy, fit, redraw, setTags(value) { showTags = Boolean(value); redraw(); }};
}
