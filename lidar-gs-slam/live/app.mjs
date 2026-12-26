import {covarianceLab, covarianceDefaults, TrackingLab, transformPoint, makeBudgetScene, manageBudget, ellipseBoundary, clamp} from './model.mjs';

const $ = id => document.getElementById(id);
const colors = {teal: '#16736e', rust: '#b44f37', blue: '#276991', ink: '#182d33', gray: '#8c9c98', line: '#d6dedc', paper: '#fffdfa'};
const format = (x, n = 2) => Number.isFinite(x) ? x.toFixed(n) : '—';
const metric = (label, value, detail = '') => `<div class="metric"><span>${label}</span><strong>${value}</strong>${detail ? `<small>${detail}</small>` : ''}</div>`;
const title = (x, y, content, cls = 'figure-title', anchor = 'start') => `<text x="${x}" y="${y}" class="${cls}" text-anchor="${anchor}">${content}</text>`;
const path = points => points.map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(2)},${p[1].toFixed(2)}`).join(' ');
const circle = (x, y, r, fill, extra = '') => `<circle cx="${x.toFixed(2)}" cy="${y.toFixed(2)}" r="${r}" fill="${fill}" ${extra}/>`;
let lab = ['covariance', 'tracking', 'budget'].includes(new URLSearchParams(location.search).get('lab')) ? new URLSearchParams(location.search).get('lab') : 'covariance';
let covarianceState, tracking = new TrackingLab(), budgetScene = makeBudgetScene(), budgetState, selectedId = 127;

const narrowPlot=window.matchMedia('(max-width: 560px)');
// Stack the two views on phones so plot labels remain legible at normal zoom.
function showViews(id, scene, chart, covariance=false){
  const element=$(id+'-plot');
  if(narrowPlot.matches){
    element.setAttribute('viewBox',covariance?'0 0 390 590':'0 0 450 590');
    const dx=covariance?0:-49, shift=covariance?-390:-430;
    element.innerHTML=`<g transform="translate(${dx},0)">${scene}</g><g transform="translate(${shift},295)">${chart}</g>`;
  }else{
    const x=covariance?390:535;
    element.setAttribute('viewBox','0 0 780 295');
    element.innerHTML=scene+`<line x1="${x}" y1="31" x2="${x}" y2="275" stroke="${colors.line}"/>`+chart;
  }
}
function projected(p, cx, cy, scale) {
  // Orthonormal projection rows avoid distorting the sample cloud. This
  // view keeps both tangent axes visible for the default planar patch.
  const c=Math.cos(.06),s=Math.sin(.06);
  return [cx+scale*(c*p[0]-s*p[1]), cy-scale*(.5*(s*p[0]+c*p[1])+Math.sqrt(.75)*p[2])];
}
function vector(v, scale = 1) { return v.map(x => x * scale); }
function projectedEllipse(center, u, v, a, b, project) {
  return Array.from({length: 65}, (_, i) => {
    const t = i * 2 * Math.PI / 64;
    return project(center.map((x, j) => x + u[j] * a * Math.cos(t) + v[j] * b * Math.sin(t)));
  });
}
function drawArrow(start, end, color, dashed = false, label = '') {
  const dx = end[0] - start[0], dy = end[1] - start[1], length = Math.hypot(dx, dy), ux = dx / Math.max(length, .001), uy = dy / Math.max(length, .001);
  return `<path d="${path([start, end])}" stroke="${color}" stroke-width="1.8" fill="none"${dashed ? ' stroke-dasharray="4 3"' : ''}/><path d="${path([[end[0] - 7 * ux + 3 * uy, end[1] - 7 * uy - 3 * ux], end, [end[0] - 7 * ux - 3 * uy, end[1] - 7 * uy + 3 * ux]])}" stroke="${color}" stroke-width="1.8" fill="none"/>${label ? `<text x="${end[0] + 7}" y="${end[1] + 4}" style="fill:${color};font-size:11px">${label}</text>` : ''}`;
}
function renderCovariance() {
  covarianceState = covarianceLab({shape: $('shape').value, tangent: Number($('tangent').value), noise: Number($('noise').value), range: Number($('range').value), incidence: Number($('incidence').value)});
  const state = covarianceState, [u, v, normal] = state.eigen.vectors;
  const centered = state.points.map(p => p.map((x, i) => x - state.mean[i]));
  const projectedUnits = centered.map(p => projected(p, 0, 0, 1));
  const cloudScale = Math.min(42, 163 / Math.max(...projectedUnits.map(p => Math.abs(p[0]))), 92 / Math.max(...projectedUnits.map(p => Math.abs(p[1]))));
  const cloudProject = p => projected(p, 194, 154, cloudScale), diskProject = p => projected(p, 590, 154, 52);
  const ambiguous = state.normalStatus !== 'Well-separated normal';
  let html = `<title>Covariance from ${state.shape} samples and the corresponding initialized Gaussian disk</title>`;
  html += title(18, 23, 'Normalized 3D neighborhood');

  // Projected coordinate axes stay fixed while the eigensystem changes.
  for (const axis of [[2.4, 0, 0], [0, 2.4, 0], [0, 0, 1.8]]) html += `<path d="${path([cloudProject(axis.map(x => -.30 * x)), cloudProject(axis)])}" stroke="${colors.line}" stroke-width="1"/>`;
  html += `<path d="${path(projectedEllipse([0, 0, 0], u, v, Math.sqrt(state.eigen.values[0]), Math.sqrt(state.eigen.values[1]), cloudProject))}Z" fill="${colors.teal}" fill-opacity=".10" stroke="${colors.teal}" stroke-opacity=".28"/>`;
  const depth = p => Math.sqrt(.75)*(Math.sin(.06)*p[0]+Math.cos(.06)*p[1])-.5*p[2];
  const points = centered.sort((a, b) => depth(a) - depth(b));
  points.forEach(p => { const xy = cloudProject(p); html += circle(xy[0], xy[1], 2, colors.teal, 'opacity=".57"'); });
  html += drawArrow(cloudProject([0, 0, 0]), cloudProject(vector(u, Math.sqrt(state.eigen.values[0]) * 1.5)), colors.teal, false, 'e₀');
  html += drawArrow(cloudProject([0, 0, 0]), cloudProject(vector(v, Math.sqrt(state.eigen.values[1]) * 1.5)), colors.blue, false, 'e₁');
  html += drawArrow(cloudProject([0, 0, 0]), cloudProject(vector(normal, 1.6)), colors.rust, ambiguous, 'n');
  html += title(194, 267, `λ = [${state.eigen.values.map(x => format(x, 3)).join(', ')}]`, 'figure-caption', 'middle');
  html += title(194, 284, 'Samples and eigenvalues in normalized local coordinates', 'figure-caption', 'middle');
  const cloud=html;
  html=title(414, 23, 'Range-adaptive surface disk');
  const grid = [-1.5, -1, -.5, 0, .5, 1, 1.5];
  for (const tick of grid) {
    html += `<path d="${path([diskProject([tick, -1.4, 0]), diskProject([tick, 1.4, 0])])}" stroke="${colors.line}" stroke-opacity=".65" stroke-width=".8"/>`;
    html += `<path d="${path([diskProject([-1.4, tick, 0]), diskProject([1.4, tick, 0])])}" stroke="${colors.line}" stroke-opacity=".65" stroke-width=".8"/>`;
  }
  for (const [factor, opacity] of [[1, .13], [.66, .16], [.33, .21]]) html += `<path d="${path(projectedEllipse([0, 0, 0], u, v, state.diskScales[0] * factor, state.diskScales[1] * factor, diskProject))}Z" fill="${colors.teal}" fill-opacity="${opacity}" stroke="${colors.teal}" stroke-opacity=".6" stroke-width="${factor === 1 ? 1.7 : .7}"/>`;
  html += `<path d="${path([diskProject(vector(u, -state.diskScales[0])), diskProject(vector(u, state.diskScales[0]))])}" stroke="${colors.teal}" stroke-width="1.5"/>`;
  html += `<path d="${path([diskProject(vector(v, -state.diskScales[1])), diskProject(vector(v, state.diskScales[1]))])}" stroke="${colors.blue}" stroke-width="1.5"/>`;
  const angle=state.incidence*Math.PI/180;
  const towardSensor = normal.map((x,j)=>Math.cos(angle)*x+Math.sin(angle)*v[j]);
  html += drawArrow(diskProject([0, 0, 0]), diskProject(vector(normal, 1.15)), colors.rust, ambiguous, 'n');
  html += drawArrow(diskProject(vector(towardSensor, 1.85)),diskProject([0,0,0]),colors.blue,true);
  const [sensorX,sensorY]=diskProject(vector(towardSensor,1.85));
  html += title(sensorX+6,sensorY+3,'ray','figure-caption');
  html += circle(590, 154, 3, colors.ink);
  html += title(590, 267, `r = ${state.range} m · scale factor 0.04 · cap 2 m`, 'figure-caption', 'middle');
  html += title(590, 284, ambiguous ? 'Dashed n: orientation lacks a strong surface constraint' : 'Disk axes follow the covariance tangent plane', 'figure-caption', 'middle');
  showViews('covariance',cloud,html,true);
  $('covariance-metrics').innerHTML = metric('Raw linearity L', format(state.features.linearity, 3)) + metric('Raw curvature C', format(state.features.curvature, 4)) + metric('Initial scales s₀ × s₁', `${format(state.diskScales[0])} × ${format(state.diskScales[1])} m`);
  $('normal-status').textContent = `${state.normalStatus}. Relative gap (λ₁ − λ₂)/λ₀ = ${format(state.features.normalGap, 3)}. ${ambiguous?'Confidence depends on this uncertain normal.':'The blue ray shows the incidence direction at fixed length.'}`;
  $('normal-status').classList.toggle('warning', ambiguous);
  $('tangent-value').value = format(state.tangent); $('noise-value').value = format(state.noise, 3); $('range-value').value = state.range + ' m';
  const r=state.reliability;
  $('incidence-value').value = state.incidence+'°';
  $('confidence').textContent = format(r.confidence,3);
  $('initial-opacity').textContent = format(r.opacity,3);
  $('trackability').textContent = format(r.trackability,3);
  $('confidence-product').textContent = 'Range × incidence = '+format(r.rangeFactor,3)+' × '+format(r.incidenceFactor,3);
  $('result-tag').textContent = '180 seeded 3D samples';
}

function coordinateFrame({xmin, xmax, ymin, ymax, left, top, width, height}) {
  const scale = Math.min(width / (xmax - xmin), height / (ymax - ymin)), ox = left + (width - scale * (xmax - xmin)) / 2, oy = top + (height - scale * (ymax - ymin)) / 2;
  const X = x => ox + (x - xmin) * scale, Y = y => oy + (ymax - y) * scale;
  let svg = '';
  for (let x = Math.ceil(xmin); x <= Math.floor(xmax); x++) {
    svg += `<line x1="${X(x)}" y1="${Y(ymin)}" x2="${X(x)}" y2="${Y(ymax)}" stroke="${colors.line}" stroke-width="${x === 0 ? 1 : .6}" stroke-opacity=".8"/>`;
    svg += `<text x="${X(x)}" y="${Y(ymin) + 15}" text-anchor="middle" class="axis-label">${x}</text>`;
  }
  for (let y = Math.ceil(ymin); y <= Math.floor(ymax); y++) {
    svg += `<line x1="${X(xmin)}" y1="${Y(y)}" x2="${X(xmax)}" y2="${Y(y)}" stroke="${colors.line}" stroke-width="${y === 0 ? 1 : .6}" stroke-opacity=".8"/>`;
    svg += `<text x="${X(xmin) - 8}" y="${Y(y) + 4}" text-anchor="end" class="axis-label">${y}</text>`;
  }
  svg += `<text x="${X(xmax) + 6}" y="${Y(ymin) + 15}" class="axis-label">x [m]</text><text x="${X(xmin)}" y="${Y(ymax) - 8}" class="axis-label">y [m]</text>`;
  return {X, Y, scale, svg};
}
function lossPlot(trace) {
  const x = i => 576 + i / Math.max(6, trace.length - 1) * 176, y = value => 160 - clamp(value / trace[0]) * 93;
  let html = title(563, 36, 'Objective / start', 'figure-title');
  for (const p of [0, .5, 1]) html += `<line x1="576" y1="${160 - p * 93}" x2="752" y2="${160 - p * 93}" stroke="${colors.line}"/><text x="569" y="${164 - p * 93}" text-anchor="end" style="font-size:10px">${p * 100}%</text>`;
  for (let i = 0; i <= Math.max(6, trace.length - 1); i += 2) html += `<text x="${x(i)}" y="177" text-anchor="middle" style="font-size:10px">${i}</text>`;
  html += `<path d="${path(trace.map((v, i) => [x(i), y(v)]))}" fill="none" stroke="${colors.teal}" stroke-width="2.5"/>`;
  trace.forEach((v, i) => html += circle(x(i), y(v), 2.8, colors.teal));
  html += title(752, 192, 'Gauss–Newton iteration', 'figure-caption', 'end');
  return html;
}
function renderTracking() {
  const state = tracking.state(), frame = coordinateFrame({xmin: -4.25, xmax: 3.7, ymin: -2.5, ymax: 3.85, left: 25, top: 33, width: 495, height: 229}), {X, Y, scale} = frame;
  let html = `<title>Registration iteration ${state.iteration}: translation error ${format(state.error.translation * 100, 1)} centimetres</title>` + frame.svg;
  state.scene.points.forEach((p, i) => {
    const t = p.target, q = transformPoint(p.source, state.pose), color = p.type === 'plane' ? colors.teal : colors.rust;
    const [a, b, c] = [p.targetCovariance[0][0], p.targetCovariance[0][1], p.targetCovariance[1][1]], root = Math.sqrt((a - c) ** 2 + 4 * b * b), major = Math.sqrt((a + c + root) / 2), minor = Math.sqrt((a + c - root) / 2), angle = .5 * Math.atan2(2 * b, a - c);
    html += `<ellipse cx="${X(t[0])}" cy="${Y(t[1])}" rx="${major * scale}" ry="${minor * scale}" transform="rotate(${-angle * 180 / Math.PI} ${X(t[0])} ${Y(t[1])})" fill="${color}" fill-opacity=".07" stroke="${color}" stroke-opacity=".18"/>`;
    html += `<path d="${path([[X(t[0]), Y(t[1])], [X(q[0]), Y(q[1])]])}" fill="none" stroke="${colors.gray}" stroke-width=".8" stroke-dasharray="2 3" opacity=".7"/>`;
    html += circle(X(t[0]), Y(t[1]), 3.1, colors.paper, `stroke="${colors.gray}" stroke-width="1.2"`);
    const px = X(q[0]), py = Y(q[1]), radius = 3.2;
    html += `<path d="M${px},${py - radius}l${radius},${radius * 1.7}h${-2 * radius}Z" fill="${color}" opacity=".9"><title>Match ${i + 1}: κ̄=${format(state.weights[i].normalized)}, w=${format(state.weights[i].weight, 1)}</title></path>`;
  });
  const geometry=html;
  html=lossPlot(state.trace);
  html += title(563, 218, `t = (${format(state.pose[0])}, ${format(state.pose[1])}) m`, 'figure-caption');
  html += title(563, 237, `θ = ${format(state.pose[2] * 180 / Math.PI, 1)}°`, 'figure-caption');
  html += title(563, 259, 'Cost comparison: same weights only', 'figure-caption');
  html += title(563, 278, 'Compare pose errors across settings', 'figure-caption');
  showViews('tracking',geometry,html);
  const loss = state.trace[state.trace.length - 1];
  $('tracking-metrics').innerHTML = metric('Objective / its initial value', `${format(100 * loss / state.trace[0], 1)}%`, `Raw objective ${format(loss, 1)}`) + metric('Translation error', `${format(100 * state.error.translation, 1)} cm`, 'Against synthetic truth') + metric('Heading error', `${format(state.error.angle, 2)}°`, 'Against synthetic truth');
  const fixed=state.scene.normalization==='release';
  $('normalization').disabled=!state.weighted;
  $('ratio-explanation').textContent=!state.weighted?'Each scalar weight is one. The solver still uses anisotropic covariance.':fixed?'The code clips (κ − 1) / 3 to [0, 1]. All ratios above four get the same weight.':'Paper Eq. (3) rescales κ between the smallest and largest target ratios.';
  $('tracking-status').textContent = state.stalled?'No acceptable step. Reset the pose or change the initial heading.':state.converged ? `Converged after ${state.iteration} steps. Compare pose errors for paper, code or uniform weighting on these same observations.` : state.iteration ? `Accepted step ${state.iteration} · objective ${format(state.trace[state.iteration - 1], 1)} → ${format(loss, 1)}.` : 'Step updates the pose once. Solve takes up to 24 steps. Changing the weighting restarts the same seeded observations.';
  $('result-tag').textContent = `Iteration ${state.iteration} · ${state.weighted ? (fixed?'fixed scale interval':'population min–max') : 'uniform weights'}`;
  const groupMean = type => { const w = state.weights.filter((_, i) => state.scene.points[i].type === type); return w.reduce((sum, v) => sum + v.weight, 0) / w.length; };
  $('plane-weight').textContent = format(groupMean('plane'), 1); $('mixed-weight').textContent = format(groupMean('mixed'), 1);
  $('bias-value').value = format(Number($('bias').value)) + ' m'; $('heading-value').value = $('heading').value + '°';
  $('track-step').disabled = $('track-solve').disabled = state.converged||state.stalled;
}
function resetTracking() { tracking.reset({weighted: $('weighted').checked, bias: Number($('bias').value), heading: Number($('heading').value), normalization:$('normalization').value}); renderTracking(); }

function scoreColor(score) {
  const a = [22, 115, 110], b = [180, 79, 55], t = clamp(score);
  return `rgb(${a.map((v, i) => Math.round(v + t * (b[i] - v))).join(',')})`;
}
function scoreHistogram(state) {
  const bins = Array.from({length: 10}, () => 0); state.originals.forEach(g => bins[Math.min(9, Math.floor(g.score * 10))]++);
  const max = Math.max(...bins), left = 571, width = 181, base = 169, height = 95, X = score => left + width * score;
  let html = title(563, 36, 'Initial map scores', 'figure-title');
  for (let i = 0; i < bins.length; i++) html += `<rect x="${left + i * width / 10 + 1}" y="${base - bins[i] / max * height}" width="${width / 10 - 3}" height="${bins[i] / max * height}" fill="${scoreColor((i + .5) / 10)}" fill-opacity=".8"><title>c in [${format(i / 10, 1)}, ${format((i + 1) / 10, 1)}]: ${bins[i]} Gaussians</title></rect>`;
  html += `<line x1="${left}" y1="${base}" x2="${left + width}" y2="${base}" stroke="${colors.gray}"/>`;
  for (const value of [0, .5, 1]) html += `<text x="${X(value)}" y="186" text-anchor="middle" style="font-size:10px">${value}</text>`;
  for (const [value, color] of [[state.planeThreshold, colors.teal], [state.splitThreshold, colors.rust]]) html += `<line x1="${X(value)}" y1="61" x2="${X(value)}" y2="172" stroke="${color}" stroke-width="1.4" stroke-dasharray="4 3"/>`;
  html += title(563, 213, `Plane threshold c ≤ ${format(state.planeThreshold)}`, 'figure-caption');
  html += title(563, 232, `Split threshold c ≥ ${format(state.splitThreshold)}`, 'figure-caption');
  html += title(563, 257, `−${state.removed.length} redundant primitives`, 'figure-caption');
  html += title(563, 277, `+${state.splitParents.length} net after splitting`, 'figure-caption');
  return html;
}
function drawBudget() {
  const state = budgetState, frame = coordinateFrame({xmin: -4.25, xmax: 3.7, ymin: -2.6, ymax: 2.6, left: 24, top: 35, width: 495, height: 228}), {X, Y} = frame;
  let html = `<title>Budget pass: ${state.gaussians.length} Gaussians from ${state.originals.length}, ${format(state.coverage * 100, 1)}% sampled footprint coverage</title>` + frame.svg;
  budgetScene.samples.forEach((p, i) => { if (i % 3 === 0) html += circle(X(p.x), Y(p.y), .6, colors.gray, 'opacity=".4"'); });
  const ordered = [...state.gaussians].sort((a, b) => Number(b.operation === 'expanded') - Number(a.operation === 'expanded'));
  ordered.forEach(g => {
    const p = ellipseBoundary(g, 32).map(p => [X(p.x), Y(p.y)]), selected = String(g.id) === String(selectedId), color = scoreColor(g.score);
    html += `<path d="${path(p)}Z" class="splat" data-gaussian="${g.id}" role="button" tabindex="${selected ? 0 : -1}" aria-label="Gaussian ${g.id}, ${g.type}, score ${format(g.score, 3)}${g.operation === 'unchanged' ? '' : ', ' + g.operation}" fill="${color}" fill-opacity="${selected ? .35 : g.operation === 'expanded' ? .10 : .22}" stroke="${selected ? colors.ink : color}" stroke-width="${selected ? 2 : g.operation === 'expanded' ? 1.3 : .7}"><title>${g.type} #${g.id} · c=${format(g.score, 3)} · ${g.operation}</title></path>`;
    html += circle(X(g.x), Y(g.y), g.operation === 'child' ? 1.9 : 1.3, color, 'pointer-events="none"');
  });

  html += title(263, 22, 'Finite 1σ footprints on a synthetic surface patch', 'figure-caption', 'middle');
  showViews('budget',html,scoreHistogram(state));
  $('budget-metrics').innerHTML = metric('Gaussian count', `${state.gaussians.length} / ${state.originals.length}`, `${format((state.gaussians.length / state.originals.length - 1) * 100, 1)}% change`) + metric('Sample coverage', `${format(state.coverage * 100, 1)}%`, `Before ${format(state.beforeCoverage * 100, 1)}%`) + metric('Footprints per sample', format(state.meanCount), 'Before '+format(state.beforeMeanCount));
  $('budget-status').textContent = 'Select a footprint to inspect its score. Coverage counts each sample once. The mean counts every overlapping footprint.';
  $('result-tag').textContent = `${state.gaussians.length} Gaussians · ${state.removed.length} removed`;
  renderSelected();
}
function renderSelected() {
  const state = budgetState;
  let g = state.gaussians.find(g => String(g.id) === String(selectedId));
  if (!g) g = state.gaussians.find(g => g.type !== 'plane') || state.gaussians[0];
  selectedId = g.id;
  $('selected-label').textContent = `${g.type[0].toUpperCase() + g.type.slice(1)} #${g.id}`;
  $('selected-score').textContent = `c = ${format(g.score, 3)}`;
  $('score-breakdown').innerHTML = [['Linearity L̃', g.normalized.linearity, .55], ['Curvature C̃', g.normalized.curvature, .30], ['Residual r̃', g.normalized.residual, .15]].map(([label, value, weight]) => `<div class="score-row"><span>${label}</span><div><i style="width:${value * 100}%" aria-hidden="true"></i></div><span>${format(value)}</span></div>`).join('');
}
function calculateBudget() {
  budgetState = manageBudget(budgetScene, {prune: $('prune').checked, split: $('split').checked, cell: Number($('cell').value), splitQuantile: Number($('split-quantile').value)});
  $('cell-value').value = format(Number($('cell').value)) + ' m'; $('split-quantile-value').value = Math.round(Number($('split-quantile').value) * 100) + '%';
  if (!budgetState.gaussians.some(g => String(g.id) === String(selectedId))) selectedId = budgetState.gaussians.find(g => g.type !== 'plane')?.id ?? budgetState.gaussians[0].id;
  drawBudget();
}
function setLab(name) {
  lab = name;
  document.querySelectorAll('[data-lab]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.lab === lab)));
  for (const key of ['covariance', 'tracking', 'budget']) for (const suffix of ['view', 'controls', 'explanation']) $(key + '-' + suffix).hidden = key !== lab;
  $('result-title').textContent = {covariance: 'How does range affect scale and confidence?', tracking: 'How do scale ratios affect the pose?', budget: 'Can a smaller map have more overlap?'}[lab];
  $('scope').textContent = {covariance: 'Synthetic 3D neighborhood. Eigenvalues are measured from the displayed samples. Range scaling uses stated teaching constants.', tracking: 'Computed SE(2) teaching reduction. Fixed matches and synthetic biased returns. Compare pose error, not raw costs across weighting settings.', budget: 'Synthetic map-control illustration. Coverage counts points inside finite ellipses, not mesh F-score. Splitting is initialization only.'}[lab];
  $('expand').href = './?lab=' + lab;
  const url = new URL(location.href); url.searchParams.set('lab', lab); history.replaceState(null, '', url.pathname + url.search);
  if (lab === 'covariance') renderCovariance(); else if (lab === 'tracking') renderTracking(); else calculateBudget();
}

for (const button of document.querySelectorAll('[data-lab]')) button.addEventListener('click', () => setLab(button.dataset.lab));
for (const id of ['tangent', 'noise', 'range','incidence']) $(id).addEventListener('input', renderCovariance);
$('shape').addEventListener('change', () => { const preset = covarianceDefaults[$('shape').value]; $('tangent').value = preset.tangent; $('noise').value = preset.noise; renderCovariance(); });
$('cov-reset').addEventListener('click', () => { $('shape').value = 'plane'; $('tangent').value = .88; $('noise').value = .035; $('range').value = 12; $('incidence').value=30; renderCovariance(); });
$('weighted').addEventListener('change', resetTracking); for (const id of ['bias', 'heading']) $(id).addEventListener('input', resetTracking);
$('normalization').addEventListener('change', resetTracking);
$('track-reset').addEventListener('click', ()=>{$('weighted').checked=true;$('normalization').value='paper';$('bias').value=.45;$('heading').value=18;resetTracking();});
$('track-step').addEventListener('click', () => { tracking.step(); renderTracking(); });
$('track-solve').addEventListener('click', () => { tracking.solve(); renderTracking(); });
for (const id of ['prune', 'split']) $(id).addEventListener('change', calculateBudget); for (const id of ['cell', 'split-quantile']) $(id).addEventListener('input', calculateBudget);
$('budget-reset').addEventListener('click', () => { $('prune').checked = true; $('split').checked = true; $('cell').value = .9; $('split-quantile').value = .82; selectedId = 127; calculateBudget(); });
$('budget-plot').addEventListener('click', event => { const item = event.target.closest('[data-gaussian]'); if (!item) return; selectedId = item.dataset.gaussian; drawBudget(); });
$('budget-plot').addEventListener('keydown', event => {
  const current = budgetState.gaussians.findIndex(g => String(g.id) === String(selectedId));
  if (['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(event.key) && event.target.closest('[data-gaussian]')) {
    event.preventDefault(); event.stopPropagation(); const step = ['ArrowLeft', 'ArrowUp'].includes(event.key) ? -1 : 1;
    selectedId = budgetState.gaussians[(current + step + budgetState.gaussians.length) % budgetState.gaussians.length].id; drawBudget();
    $('budget-plot').querySelector('[tabindex="0"]')?.focus();
  } else if (event.key === 'Enter' || event.key === ' ') { const item = event.target.closest('[data-gaussian]'); if (item) { event.preventDefault(); selectedId = item.dataset.gaussian; drawBudget(); $('budget-plot').querySelector('[tabindex="0"]')?.focus(); } }
});
// All updates are user-driven. No timers or animation continue in hidden slides.
narrowPlot.addEventListener('change',()=>{
 if(lab==='covariance')renderCovariance();else if(lab==='tracking')renderTracking();else drawBudget();
});
setLab(lab);
