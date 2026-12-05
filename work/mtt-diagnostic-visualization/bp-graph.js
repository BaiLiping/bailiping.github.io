import {availabilityInputs} from "./bp-data.js?v=ett-damping1";

// One association slice of Meyer & Williams, Fig. 2. Each stored return m connects
// to the prefix of candidates given by offsets[m + 1] - offsets[m].
const INK = "#253842";
const MUTED = "#63747b";
const LEGACY = "#3469a4";
const NEWBORN = "#a45124";
const MEASUREMENT = "#267669";
const SELECTED = "#0a515d";
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const font = (size, bold = false) => (bold ? "600 " : "") + size + "px system-ui, sans-serif";

function strength(logValue, direction) {
  if (direction === "alpha") return Math.min(1, Math.exp(logValue));
  // Stable C / (1 + C) even for infinite or extremely large log claims.
  if (logValue >= 0) return 1 / (1 + Math.exp(-logValue));
  const claim = Math.exp(logValue);
  return claim / (1 + claim);
}

function compactNumber(value) {
  if (value === -Infinity) return "−∞";
  if (value === Infinity) return "∞";
  if (value === 0) return "0";
  if (Math.abs(value) < .001) return value.toExponential(3).replace("-", "−");
  return String(Number(value.toPrecision(5)));
}

function availabilityLabel(logAlpha) {
  if (logAlpha === 0) return "1";
  const shortfall = -Math.expm1(logAlpha);
  if (shortfall < .001) return "1 − " + compactNumber(shortfall);
  const value = Math.exp(logAlpha);
  if (value === 0 && Number.isFinite(logAlpha)) return "exp(" + compactNumber(logAlpha) + ")";
  return compactNumber(value);
}

function line(ctx, x1, y1, x2, y2) {
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();
}

function circle(ctx, x, y, radius, fill, border) {
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, Math.PI * 2);
  ctx.fillStyle = fill;
  ctx.fill();
  if (border) { ctx.strokeStyle = border; ctx.stroke(); }
}

function factor(ctx, x, y, half, own, selected = false) {
  ctx.fillStyle = "#fff";
  ctx.fillRect(x - half, y - half, 2 * half, 2 * half);
  ctx.lineWidth = selected ? 1.8 : 1;
  ctx.strokeStyle = selected ? SELECTED : "#58686e";
  ctx.strokeRect(x - half, y - half, 2 * half, 2 * half);
  if (own) {
    line(ctx, x - half, y + half, x + half, y - half);
    if (half >= 4) line(ctx, x, y + half, x + half, y);
  }
}

function arrow(ctx, x1, y1, x2, y2) {
  const x = x1 + 0.6 * (x2 - x1), y = y1 + 0.6 * (y2 - y1);
  const a = Math.atan2(y2 - y1, x2 - x1);
  ctx.beginPath();
  ctx.moveTo(x + 5 * Math.cos(a), y + 5 * Math.sin(a));
  for (const sign of [-1, 1]) {
    ctx.lineTo(x - 5 * Math.cos(a) + sign * 3.5 * Math.sin(a),
               y - 5 * Math.sin(a) - sign * 3.5 * Math.cos(a));
  }
  ctx.closePath(); ctx.fillStyle = SELECTED; ctx.fill();
}

function graphLayout(frame, width, height) {
  const {tracks, measurements, legacyCount} = frame;
  const compact = width < 600;
  const targetX = compact ? 100 : Math.min(184, Math.max(108, width * 0.17));
  const bX = width - (compact ? 46 : Math.min(120, width * 0.11));
  const top = 43, bottom = height - 23;
  const gap = legacyCount && tracks.length > legacyCount ? Math.min(20, (bottom-top)/8) : 0;
  const trackStep = (bottom - top - gap) / Math.max(1, tracks.length);
  const measurementStep = (bottom - top) / Math.max(1, measurements.length);
  const targetY = k => top + (k + .5) * trackStep + (k >= legacyCount ? gap : 0);
  // Reversing the stored measurement order aligns the birth triangle with Fig. 2.
  const measurementY = m => top + (measurements.length - 1 - m + .5) * measurementStep;
  // Spread the likelihood factors across the middle band. Each eligible pair
  // has its own screen position, even when a candidate connects to 88 returns.
  const fX = m => targetX + (bX - targetX) *
    (.25 + .3 * (measurements.length - 1 - m) / Math.max(1, measurements.length - 1));
  // Each object fans out to a small stack of likelihood factors, one per eligible return.
  const factorY = (m, k) => targetY(k) + ((.5 - (m + .5) / measurements.length) * trackStep * .88);
  return {compact, targetX, bX, fX, targetY, measurementY, factorY,
    trackStep, measurementStep, qX:targetX - (compact ? 15 : 30)};
}

function matrixLayout(frame, width, height) {
  const x = width < 600 ? 68 : 92, y = 70;
  const w = width - x - 13, h = height - y - 12;
  const stepX = w / frame.measurements.length, stepY = h / frame.tracks.length;
  const xAt = m => x + (frame.measurements.length - 1 - m) * stepX;
  const yAt = k => y + k * stepY;
  return {x, y, w, h, stepX, stepY, xAt, yAt};
}

function distanceToSegment(px, py, x1, y1, x2, y2) {
  const dx = x2 - x1, dy = y2 - y1;
  const t = clamp(((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy || 1), 0, 1);
  return Math.hypot(px - x1 - t * dx, py - y1 - t * dy);
}

function shade(value) {
  return `rgb(${Math.round(220 - 193 * value)},${Math.round(236 - 145 * value)},${Math.round(238 - 138 * value)})`;
}

export function createBPGraph(canvas, onSelect) {
  const ctx = canvas.getContext("2d");
  let frame = null;
  let state = {pass:0, direction:"alpha", layout:"graph", m:null, k:null};
  let raf = 0;
  const connected = (m, k) => m != null && k != null && m >= 0 && k >= 0 &&
    m < frame.measurements.length && k < frame.offsets[m+1] - frame.offsets[m];

  function selectedLayer(m, k) {
    if (m === state.m && k === state.k) return 2;
    if (m === state.m || k === state.k) return 1;
    return 0;
  }

  function edgeValue(m, k) {
    const values = state.direction === "claim" ? frame.logClaim : frame.logAlpha;
    const edgeCount = frame.offsets.at(-1), row = frame.passRows[state.pass];
    return strength(values[row * edgeCount + frame.offsets[m] + k], state.direction);
  }

  function drawReadout(width) {
    const {m,k,pass,direction} = state;
    if (k === null) return;
    const uid = frame.tracks[k].uid, row = frame.passRows[pass];
    let text;
    if (connected(m,k)) {
      const index = row * frame.offsets.at(-1) + frame.offsets[m] + k;
      if (direction === "claim") {
        text = "#" + uid + " → b" + (m+1) + "   ·   log claim " + compactNumber(frame.logClaim[index]);
      } else {
        const route = "b" + (m+1) + " → #" + uid + "   ·   ";
        const sent = availabilityLabel(frame.logAlpha[index]);
        if (frame.newWeight === .5 && pass > 0) {
          const {previous, fresh} = availabilityInputs(frame,pass,m,k);
          text = route + "½(previous " + compactNumber(previous) + " + fresh " + compactNumber(fresh) + ") ≈ " + sent;
        } else text = route + "availability " + sent;
      }
    } else {
      text = "#" + uid + "   ·   replayed existence " +
        compactNumber(frame.existence[row*frame.tracks.length+k]);
    }
    ctx.fillStyle = INK;
    ctx.font = font(width < 600 ? 11 : 13, true);
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText(text,width/2,31,width-12);
  }

  function drawNetwork(width, height) {
    const g = graphLayout(frame, width, height);
    const {targetX, bX, fX, qX, targetY, measurementY, factorY} = g;
    const edges = frame.offsets.at(-1);
    const nTracks = frame.tracks.length, nMeas = frame.measurements.length;
    const hasFocus = state.m !== null || state.k !== null;
    const density = Math.max(1, Math.sqrt(edges / 95));
    const radius = clamp(Math.min(g.trackStep, g.measurementStep) * .36, 1.9, 7.5);
    const qRadius = Math.min(5, radius * .78);
    const factorPitch = (bX - targetX) * .3 / Math.max(1, nMeas - 1);
    const factorHalf = clamp(Math.min(factorPitch * .37, g.trackStep * .22), .8, 4);
    const trackStride = Math.max(1, Math.ceil(17/g.trackStep));
    const measStride = Math.max(1, Math.ceil(17/g.measurementStep));

    ctx.font = font(g.compact ? 11 : 13, true);
    ctx.fillStyle = MUTED; ctx.textAlign = "left"; ctx.textBaseline = "middle";
    ctx.fillText("Targets", Math.max(9, qX-65), 15);
    ctx.textAlign = "center"; ctx.fillText("Factors", fX((nMeas-1)/2), 15);
    ctx.textAlign = "right"; ctx.fillText("Measurements", Math.min(width-8,bX+38), 15);

    function drawEdge(m, k, layer) {
      const ty = targetY(k), fy = factorY(m,k), by = measurementY(m);
      const value = edgeValue(m, k);
      const focused = layer > 0;
      const selected = layer === 2;
      if (focused && !selected) ctx.globalAlpha = .67;
      else if (!focused && hasFocus) ctx.globalAlpha = .12 / density;
      else ctx.globalAlpha = selected ? 1 : .65 / density;
      ctx.lineWidth = selected ? 2 : focused ? 1 : .65;
      ctx.strokeStyle = "#98a8ad";
      line(ctx, targetX,ty,fX(m),fy);
      const activeColor = selected ? SELECTED : "#315c69";
      ctx.strokeStyle = activeColor;
      ctx.lineWidth = selected ? 1.7 + 3.3 * value : focused ? .8 + 2.2 * value : .5 + 1.8 * value;
      ctx.globalAlpha *= .23 + .77 * value;
      line(ctx, fX(m),fy,bX,by);
      if (selected && state.layout !== "messages") {
        ctx.globalAlpha = 1;
        if (state.direction === "claim") arrow(ctx, fX(m),fy,bX,by);
        else arrow(ctx, bX,by,fX(m),fy);
      }
    }

    // Render in three passes so a selected edge always sits above the surrounding fan.
    for (let layer = 0; layer <= (hasFocus ? 2 : 0); layer++) {
      for (let m = 0; m < nMeas; m++) {
        const degree = frame.offsets[m + 1] - frame.offsets[m];
        for (let k = 0; k < degree; k++) {
          if (selectedLayer(m,k) === layer) drawEdge(m,k,layer);
        }
      }
    }
    ctx.globalAlpha = 1;
    for (let k = 0; k < nTracks; k++) {
      const t = frame.tracks[k], y = targetY(k);
      const color = k < frame.legacyCount ? LEGACY : NEWBORN;
      const chosen = k === state.k;
      const existence = frame.existence[frame.passRows[state.pass] * nTracks + k];
      // The per-row bar remains readable in scans where full rings are only
      // a few pixels wide. All rows use the same zero-to-one linear scale.
      const barWidth = g.compact ? 19 : 26;
      const barLeft = qX - barWidth - 11;
      const barHeight = clamp(g.trackStep * .42, 2, 4);
      ctx.fillStyle = "#d4dde0";
      ctx.fillRect(barLeft,y-barHeight/2,barWidth,barHeight);
      ctx.fillStyle = color;
      ctx.fillRect(barLeft,y-barHeight/2,barWidth*existence,barHeight);
      ctx.strokeStyle = "#a1adaf"; ctx.lineWidth = 1;
      if (k < frame.legacyCount) {
        ctx.setLineDash([2,2]); line(ctx,qX-9,y,qX,y); ctx.setLineDash([]);
      }
      line(ctx,qX,y,targetX,y);
      factor(ctx,qX,y,qRadius,k >= frame.legacyCount);
      ctx.lineWidth = chosen ? 2 : 1;
      if (chosen) circle(ctx,targetX,y,radius+3,"#fff",SELECTED);
      if (radius >= 4.5) {
        circle(ctx,targetX,y,radius,"#fff",null);
        const ringRadius = radius - .9;
        ctx.lineWidth = 1.8;
        ctx.beginPath(); ctx.arc(targetX,y,ringRadius,0,Math.PI*2);
        ctx.strokeStyle = "#c8d2d6"; ctx.stroke();
        if (existence > 0) {
          ctx.beginPath();
          ctx.arc(targetX,y,ringRadius,-Math.PI/2,-Math.PI/2+2*Math.PI*existence);
          ctx.strokeStyle = color; ctx.stroke();
        }
        circle(ctx,targetX,y,radius*.48,color,null);
      } else {
        circle(ctx,targetX,y,radius,color,null);
      }
      const nearSelection = state.k !== null && Math.abs(y - targetY(state.k)) < 14;
      if (chosen || (!nearSelection && k % trackStride === 0)) {
        ctx.textAlign = "right"; ctx.textBaseline = "middle";
        ctx.font = font(g.compact ? 10 : 12, chosen); ctx.fillStyle = color;
        ctx.fillText("#"+t.uid, barLeft-4,y);
      }
    }
    for (let m = 0; m < nMeas; m++) {
      const y = measurementY(m), chosen = m === state.m;
      ctx.lineWidth = chosen ? 2 : 1;
      if (chosen) circle(ctx,bX,y,radius+3,"#fff",SELECTED);
      circle(ctx,bX,y,radius,MEASUREMENT,null);
      const nearSelection = state.m !== null && Math.abs(y - measurementY(state.m)) < 14;
      if (chosen || (!nearSelection && (nMeas-1-m) % measStride === 0)) {
        ctx.textAlign = "left"; ctx.textBaseline = "middle";
        ctx.font = font(g.compact ? 10 : 12, chosen); ctx.fillStyle = MEASUREMENT;
        ctx.fillText("b"+(m+1), bX+radius+5,y);
      }
    }
    // Factor stacks can be finer than a physical pixel in a dense scan. The matrix
    // separates their cells; the network retains every wire and expands the chosen factor.
    for (let k = 0; k < nTracks; k++) {
      const hasBirth = frame.tracks[k].birthMeasurement != null;
      const maxM = hasBirth ? frame.tracks[k].birthMeasurement : nMeas;
      const half = factorHalf;
      for (let m = 0; m < maxM; m++) {
        const own = hasBirth && m === maxM - 1;
        ctx.globalAlpha = hasFocus && !selectedLayer(m,k) ? .45 : 1;
        if (half >= 1.6 || (state.m === m && state.k == null)) {
          factor(ctx,fX(m),factorY(m,k),Math.max(1.6,half),own);
        } else {
          ctx.fillStyle = own ? "#30474e" : "#6f858b";
          ctx.fillRect(fX(m)-half,factorY(m,k)-half,Math.max(1,half*2),Math.max(1,half*2));
        }
      }
    }
    ctx.globalAlpha = 1;
    if (connected(state.m,state.k)) {
      const m = state.m, k = state.k, own = frame.tracks[k].birthMeasurement === m+1;
      const y = factorY(m,k);
      factor(ctx,fX(m),y,5.5,own,true);
      ctx.font = font(12,true); ctx.textAlign = "left"; ctx.textBaseline = "middle";
      const label = own ? "g" : "h";
      ctx.strokeStyle = "#fff"; ctx.lineWidth = 3.5;
      ctx.strokeText(label,fX(m)+8,y-7);
      ctx.fillStyle = INK; ctx.fillText(label,fX(m)+8,y-7);
    }
  }

  function drawMatrix(width, height) {
    const g = matrixLayout(frame, width, height);
    const nTracks = frame.tracks.length, nMeas = frame.measurements.length;
    ctx.fillStyle = "#f4f5f4";
    ctx.fillRect(g.x,g.y,g.w,g.h);
    const stepRows = Math.max(1, Math.ceil(16/g.stepY));
    const stepCols = Math.max(1, Math.ceil(35/g.stepX));
    ctx.textAlign = "left"; ctx.textBaseline = "middle"; ctx.font = font(12,true); ctx.fillStyle = MUTED;
    ctx.fillText("Targets",6,15);
    ctx.textAlign = "center"; ctx.fillText("Measurement associations",g.x+g.w/2,15);
    for (let m = 0; m < nMeas; m++) {
      const x = g.xAt(m), cx = x+g.stepX/2;
      circle(ctx,cx,g.y-5,Math.min(4,g.stepX*.36),MEASUREMENT,null);
      if (m === state.m || ((nMeas-1-m) % stepCols === 0 &&
          (state.m == null || Math.abs(g.xAt(state.m)-x) > 30))) {
        ctx.font = font(11,m === state.m); ctx.fillStyle = MEASUREMENT;
        ctx.fillText("b"+(m+1),cx,g.y-18);
      }
      const degree = frame.offsets[m+1]-frame.offsets[m];
      for (let k = 0; k < degree; k++) {
        const y = g.yAt(k), v = edgeValue(m,k);
        ctx.fillStyle = shade(v);
        ctx.fillRect(x,y,Math.max(1,g.stepX-0.65),Math.max(1,g.stepY-0.65));
        if (frame.tracks[k].birthMeasurement === m+1) {
          ctx.strokeStyle = "#596767"; ctx.lineWidth = 1;
          line(ctx,x+.5,y+g.stepY-1,x+g.stepX-1,y+.5);
        }
      }
    }
    for (let k = 0; k < nTracks; k++) {
      const y = g.yAt(k), cy = y + g.stepY/2;
      const color = k < frame.legacyCount ? LEGACY : NEWBORN;
      circle(ctx,g.x-6,cy,Math.min(4,g.stepY*.36),color,null);
      if (k === state.k || (k % stepRows === 0 &&
          (state.k == null || Math.abs(g.yAt(state.k)-y) > 15))) {
        ctx.font = font(11,k===state.k); ctx.fillStyle = color; ctx.textAlign = "right";
        ctx.fillText("#"+frame.tracks[k].uid,g.x-14,cy);
      }
    }
    ctx.lineWidth = 1; ctx.strokeStyle = "#73868b";
    if (state.k !== null) ctx.strokeRect(g.x,g.yAt(state.k),g.w,g.stepY);
    if (state.m !== null) ctx.strokeRect(g.xAt(state.m),g.y,g.stepX,g.h);
    if (connected(state.m,state.k)) {
      const x = g.xAt(state.m), y = g.yAt(state.k);
      ctx.strokeStyle = "#fff"; ctx.lineWidth = 3; ctx.strokeRect(x,y,g.stepX,g.stepY);
      ctx.strokeStyle = SELECTED; ctx.lineWidth = 1.6; ctx.strokeRect(x,y,g.stepX,g.stepY);
    }
  }

  function pick(px, py) {
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (state.layout === "matrix") {
      const g = matrixLayout(frame,width,height);
      const k = Math.floor((py-g.y)/g.stepY), col = Math.floor((px-g.x)/g.stepX);
      const m = frame.measurements.length-1-col;
      if (k >= 0 && k < frame.tracks.length && px < g.x) return {k, m:null};
      if (m >= 0 && m < frame.measurements.length && py < g.y) return {k:null,m};
      return connected(m,k) ? {m,k} : null;
    }
    const g = graphLayout(frame,width,height);
    if (px <= g.targetX + 9) {
      let best = null, dist = Math.max(8, g.trackStep/2);
      frame.tracks.forEach((_,k) => {
        const d = Math.abs(py-g.targetY(k));
        if (d <= dist) { best = k; dist = d; }
      });
      return best == null ? null : {m:null,k:best};
    }
    if (px >= g.bX - 9) {
      let best = null, dist = Math.max(8, g.measurementStep/2);
      frame.measurements.forEach((_,m) => {
        const d = Math.abs(py-g.measurementY(m));
        if (d <= dist) { best = m; dist = d; }
      });
      return best == null ? null : {m:best,k:null};
    }
    let best = null, score = 6;
    for (let m = 0; m < frame.measurements.length; m++) {
      const degree = frame.offsets[m + 1] - frame.offsets[m];
      for (let k = 0; k < degree; k++) {
        const ty = g.targetY(k), fy = g.factorY(m,k), by = g.measurementY(m);
        const x = g.fX(m);
        const d = px < x ? distanceToSegment(px,py,g.targetX,ty,x,fy)
                         : distanceToSegment(px,py,x,fy,g.bX,by);
        const rank = d - selectedLayer(m,k) * .65;
        if (d <= 6 && rank < score) { best = {m,k}; score = rank; }
      }
    }
    return best;
  }

  function draw() {
    raf = 0;
    const width = canvas.clientWidth, height = canvas.clientHeight;
    if (width < 10 || height < 10) return;
    const ratio = window.devicePixelRatio || 1;
    const pw = Math.round(width * ratio), ph = Math.round(height * ratio);
    if (canvas.width !== pw || canvas.height !== ph) { canvas.width=pw; canvas.height=ph; }
    ctx.setTransform(pw/width,0,0,ph/height,0,0);
    ctx.fillStyle = "#fff"; ctx.fillRect(0,0,width,height);
    if (!frame) return;
    if (state.layout === "matrix") drawMatrix(width,height);
    else drawNetwork(width,height);
    if (state.layout !== "messages") drawReadout(width);
  }

  function redraw() { if (!raf) raf = requestAnimationFrame(draw); }
  new ResizeObserver(redraw).observe(canvas);
  canvas.addEventListener("click", event => {
    if (!frame) return;
    const box = canvas.getBoundingClientRect();
    const selection = pick(event.clientX-box.left,event.clientY-box.top);
    if (selection) onSelect?.(selection);
  });

  function setFrame(data) {
    frame = data;
    state = {...state,pass:0,m:null,k:null};
    redraw();
  }
  function setState(update) {
    state = {...state,...update};
    redraw();
  }
  function messageSegment(step) {
    if (!frame || !canvas.clientWidth) return null;
    const g = graphLayout(frame,canvas.clientWidth,canvas.clientHeight), {m,k} = step;
    const points = {target:[g.targetX,g.targetY(k)],prior:[g.qX,g.targetY(k)]};
    if (m != null) {
      points.factor = [g.fX(m),g.factorY(m,k)];
      points.measurement = [g.bX,g.measurementY(m)];
    }
    return [points[step.from],points[step.to]];
  }
  return {setFrame,setState,redraw,messageSegment};
}
