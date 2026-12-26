(() => {
  'use strict';

  const model = window.VariationalEMModel;
  const app = document.querySelector('#app');
  const SIGMA = 0.72;
  const TAU = 2 * Math.PI;
  const defaults = Object.freeze({ separation: 3.2, center: 0.45 });
  const colors = Object.freeze({
    blue: '#496E87',
    rust: '#A94F2A',
    mixture: '#203129',
    teal: '#2F6B4F',
    ink: '#203129',
    muted: '#56695D',
    faint: '#56695D',
    rule: '#D8DED7',
    paper: '#FFFEFB'
  });

  function tex(strings, ...values) {
    const source = String.raw(strings, ...values);
    return `<span class="math-tex math-inline">\\(${source}\\)</span>`;
  }

  function texBlock(strings, ...values) {
    const source = String.raw(strings, ...values);
    return `<span class="math-tex math-display">\\[${source}\\]</span>`;
  }

  const state = {
    separation: defaults.separation,
    center: defaults.center,
    data: [],
    params: null,
    responsibilities: [],
    phase: 'E',
    iteration: 0,
    history: [],
    lastAction: 'Ready for the first E-step.',
    paused: false
  };

  app.innerHTML = `
    <aside class="control-panel" aria-label="EM experiment controls">
      <p class="eyebrow">48 synthetic observations</p>
      <h1>Gaussian mixture lab</h1>
      <p class="intro">Both components use a fixed ${tex`\sigma=0.72`}.</p>

      <div class="control-stack">
        <div class="control">
          <div class="control-head">
            <label for="separation">Data separation</label>
            <output id="separation-value" for="separation">3.20</output>
          </div>
          <input id="separation" data-testid="separation-slider" type="range" min="1.2" max="5.0" step="0.1" value="3.2">
          <p class="control-hint">Reduce the distance to increase overlap.</p>
        </div>

        <div class="control">
          <div class="control-head">
            <label for="center">Initial midpoint</label>
            <output id="center-value" for="center">0.45</output>
          </div>
          <input id="center" data-testid="center-slider" type="range" min="-1.2" max="1.2" step="0.05" value="0.45">
          <p class="control-hint">Both initial means move together.</p>
        </div>

        <div class="button-grid" aria-label="EM steps">
          <button class="primary" data-testid="e-step" type="button">E-step</button>
          <button data-testid="m-step" type="button">M-step</button>
          <button data-testid="converge" type="button">Run ≤ 40 cycles</button>
          <button data-testid="reset" type="button">Reset</button>
        </div>
      </div>

      <div class="step-formulas" aria-label="Current EM equations">
        <section id="e-formula" class="step-formula">
          <span>E-STEP</span>
          ${texBlock`r_{nk}\propto\pi_k\mathcal N(x_n\mid\mu_k,\sigma^2)`}
        </section>
        <section id="m-formula" class="step-formula" hidden>
          <span>M-STEP</span>
          ${texBlock`\mu_k\leftarrow\frac{\sum_n r_{nk}x_n}{\sum_n r_{nk}}`}
        </section>
      </div>

      <p class="keyboard-hint">Each slider restarts the fit. Reset restores defaults.</p>
    </aside>

    <section class="stage-panel" aria-label="EM model state">
      <header class="stage-bar">
        <div>
          <span class="stage-k">NEXT STEP</span>
          <strong id="phase-title">Infer assignments · E-step</strong>
        </div>
        <p class="status"><i></i><span id="status-text">Ready</span></p>
      </header>

      <div class="stage-body">
        <div class="visual-card">
          <canvas id="em-canvas" role="img" aria-label="Weighted component densities, their dashed sum, soft assignments, and ELBO and log likelihood by half-step"></canvas>
          <div class="legend" aria-hidden="true">
            <span class="component-one"><i></i>component 1</span>
            <span class="component-two"><i></i>component 2</span>
            <span class="mixture"><i></i>mixture</span>
          </div>
        </div>

        <aside class="metric-rail" aria-label="EM metrics">
          <section class="metric-card accent">
            <span class="metric-k">M-steps <b id="iteration-value">0</b> · totals in nats</span>
            <div class="parameter-list objectives">
              <span>Log likelihood <code id="likelihood-value">—</code></span>
              <span>ELBO <code id="bound-value">—</code></span>
              <span>KL gap <code id="gap-value">—</code></span>
            </div>
          </section>
          <section class="metric-card">
            <span class="metric-k">Component parameters</span>
            <div class="parameter-list">
              <span>mean 1 <code id="mean-one">−0.45</code></span>
              <span>mean 2 <code id="mean-two">1.35</code></span>
              <span>weight 1 <code id="weight-one">0.50</code></span>
              <span>weight 2 <code id="weight-two">0.50</code></span>
            </div>
          </section>
          <section class="metric-card">
            <span class="metric-k">Ambiguous points</span>
            <strong class="metric-v" id="ambiguous-value">—</strong>
            <p class="metric-copy">Neither probability reaches 75%.</p>
          </section>
          <section class="metric-card action-card">
            <span class="metric-k">Last action</span>
            <p class="action-copy" id="action-copy">Ready for the first E-step.</p>
          </section>
        </aside>
      </div>
    </section>
  `;

  const nodes = {
    separation: app.querySelector('#separation'),
    separationValue: app.querySelector('#separation-value'),
    center: app.querySelector('#center'),
    centerValue: app.querySelector('#center-value'),
    eButton: app.querySelector('[data-testid="e-step"]'),
    mButton: app.querySelector('[data-testid="m-step"]'),
    convergeButton: app.querySelector('[data-testid="converge"]'),
    resetButton: app.querySelector('[data-testid="reset"]'),
    eFormula: app.querySelector('#e-formula'),
    mFormula: app.querySelector('#m-formula'),
    phaseTitle: app.querySelector('#phase-title'),
    statusText: app.querySelector('#status-text'),
    iteration: app.querySelector('#iteration-value'),
    meanOne: app.querySelector('#mean-one'),
    meanTwo: app.querySelector('#mean-two'),
    weightOne: app.querySelector('#weight-one'),
    weightTwo: app.querySelector('#weight-two'),
    likelihood: app.querySelector('#likelihood-value'),
    bound: app.querySelector('#bound-value'),
    gap: app.querySelector('#gap-value'),
    ambiguous: app.querySelector('#ambiguous-value'),
    action: app.querySelector('#action-copy'),
    canvas: app.querySelector('#em-canvas')
  };

  function format(value, digits = 3) {
    if (!Number.isFinite(value)) return '—';
    return value.toFixed(digits).replace('-', '−');
  }

  function record(phase) {
    const likelihood = model.logLikelihood(state.data, state.params, SIGMA);
    const bound = model.elbo(state.data, state.params, SIGMA, state.responsibilities);
    state.history.push({phase, likelihood, bound});
  }

  function resetAlgorithm(reason = 'Both label probabilities start at 50% for every point.') {
    state.data = model.generateDataset({ separation: state.separation, sigma: SIGMA });
    state.params = model.initialParams(state.center);
    state.responsibilities = model.uniformResponsibilities(state.data);
    state.phase = 'E';
    state.iteration = 0;
    state.history = [];
    record('Start');
    state.lastAction = reason;
    update();
  }

  function infer() {
    state.responsibilities = model.eStep(state.data, state.params, SIGMA);
    state.phase = 'M';
    record('E');
  }

  function refit() {
    const before = state.params;
    state.params = model.mStep(state.data, state.responsibilities);
    state.iteration += 1;
    state.phase = 'E';
    record('M');
    return model.maxParameterChange(before, state.params);
  }

  function runEStep() {
    if (state.phase !== 'E') return;
    infer();
    state.lastAction = 'E updated the label probabilities. The gap closed at fixed log likelihood.';
    update();
  }

  function runMStep() {
    if (state.phase !== 'M') return;
    refit();
    const gain = state.history.at(-1).likelihood - state.history.at(-2).likelihood;
    state.lastAction = `M kept the colors fixed. Log likelihood gained ${format(Math.max(0, gain), 4)} nats.`;
    update();
  }

  function runToConvergence() {
    let count = 0;
    let change = Infinity;
    while (count < 40 && change > 1e-7) {
      if (state.phase === 'E') infer();
      change = refit();
      count += 1;
    }
    const result = change <= 1e-7 ? 'Tolerance met' : '40-step limit reached';
    state.lastAction = `${result}. Largest parameter change was ${change.toExponential(1)}.`;
    update();
  }

  function mixColor(firstResponsibility) {
    const a = [73, 110, 135];
    const b = [169, 79, 42];
    const t = 1 - firstResponsibility;
    const channel = index => Math.round(a[index] * (1 - t) + b[index] * t);
    return `rgb(${channel(0)} ${channel(1)} ${channel(2)})`;
  }

  function drawLine(context, points, stroke, width = 2, dash = []) {
    if (!points.length) return;
    context.save();
    context.strokeStyle = stroke;
    context.lineWidth = width;
    context.setLineDash(dash);
    context.beginPath();
    points.forEach(([x, y], index) => index ? context.lineTo(x, y) : context.moveTo(x, y));
    context.stroke();
    context.restore();
  }

  function drawCanvas() {
    if (state.paused) return;
    const canvas = nodes.canvas;
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const ratio = Math.min(2, window.devicePixelRatio || 1);
    canvas.width = Math.round(rect.width * ratio);
    canvas.height = Math.round(rect.height * ratio);
    const context = canvas.getContext('2d');
    context.scale(ratio, ratio);
    const width = rect.width;
    const height = rect.height;
    context.clearRect(0, 0, width, height);
    context.fillStyle = colors.paper;
    context.fillRect(0, 0, width, height);

    const allX = state.data.map(item => item.x).concat(state.params.means);
    const xMin = Math.min(-3.8, Math.min(...allX) - 0.75);
    const xMax = Math.max(3.8, Math.max(...allX) + 0.75);
    const left = 46;
    const right = width - 18;
    const top = 52;
    const densityBottom = Math.max(133, height * 0.47);
    const axisY = densityBottom;
    const plotWidth = right - left;
    const xPixel = value => left + (value - xMin) / (xMax - xMin) * plotWidth;
    const densityScale = (densityBottom - top - 8) / 0.56;

    context.strokeStyle = colors.rule;
    context.lineWidth = 1;
    context.beginPath();
    context.moveTo(left, axisY + 0.5);
    context.lineTo(right, axisY + 0.5);
    context.stroke();

    context.font = '11px system-ui, sans-serif';
    context.textAlign = 'right';
    context.fillStyle = colors.muted;
    for (const height of [0.2, 0.4]) {
      const y = axisY - height * densityScale;
      drawLine(context, [[left, y], [right, y]], colors.rule, 1);
      context.fillText(height.toFixed(1), left - 6, y + 3);
    }
    const samples = 180;
    const firstCurve = [];
    const secondCurve = [];
    const totalCurve = [];
    for (let index = 0; index <= samples; index += 1) {
      const x = xMin + (xMax - xMin) * index / samples;
      const first = state.params.weights[0] * model.density(x, state.params.means[0], SIGMA);
      const second = state.params.weights[1] * model.density(x, state.params.means[1], SIGMA);
      const px = xPixel(x);
      firstCurve.push([px, axisY - first * densityScale]);
      secondCurve.push([px, axisY - second * densityScale]);
      totalCurve.push([px, axisY - (first + second) * densityScale]);
    }
    drawLine(context, firstCurve, colors.blue, 3);
    drawLine(context, secondCurve, colors.rust, 3);
    drawLine(context, totalCurve, colors.mixture, 2, [7, 5]);

    state.params.means.forEach((mean, index) => {
      const px = xPixel(mean);
      context.save();
      context.strokeStyle = index ? colors.rust : colors.blue;
      context.lineWidth = 1.5;
      context.setLineDash([4, 4]);
      context.beginPath();
      context.moveTo(px, top + 8);
      context.lineTo(px, axisY + 2);
      context.stroke();
      context.fillStyle = index ? colors.rust : colors.blue;
      context.font = '700 11px ui-monospace, monospace';
      context.textAlign = 'center';
      const close = Math.abs(xPixel(state.params.means[1]) - xPixel(state.params.means[0])) < 52;
      context.fillText(`mean ${index + 1}`, px + (close ? (index ? 25 : -25) : 0), top);
      context.restore();
    });

    state.data.forEach((item, index) => {
      const radius = 4.5;
      const x = xPixel(item.x);
      const y = axisY + 11 + (index % 4) * 11;
      context.beginPath();
      context.arc(x, y, radius, 0, TAU);
      context.fillStyle = mixColor(state.responsibilities[index][0]);
      context.fill();
      context.lineWidth = 1;
      context.strokeStyle = '#FFFEFB';
      context.stroke();
    });

    context.font = '11px system-ui, sans-serif';
    context.fillStyle = colors.muted;
    context.textAlign = 'center';
    for (let x = Math.ceil(xMin); x <= xMax; x++) context.fillText(String(x), xPixel(x), axisY + 63);
    context.fillText('Observed x  ·  color shows the label probabilities', (left + right) / 2, axisY + 81);

    const historyTop = axisY + 118;
    const historyBottom = height - 23;
    if (historyBottom - historyTop < 28) return;
    const history = state.history;
    const first = history[0].bound, last = history.at(-1).likelihood;
    const spread = Math.max(1e-6, last - first);
    const xAt = i => left + i / Math.max(1, history.length - 1) * plotWidth;
    const yAt = v => historyBottom - (v - first) / spread * (historyBottom - historyTop);
    context.font = 'bold 11px system-ui, sans-serif';
    context.textAlign = 'left';
    context.fillStyle = colors.teal;
    context.fillText('Log likelihood', left, historyTop - 14);
    context.fillStyle = colors.rust;
    context.fillText('ELBO', left + 90, historyTop - 14);
    context.fillStyle = colors.muted;
    context.textAlign = 'right';
    context.fillText('nats', right, historyTop - 14);
    context.font = '11px system-ui, sans-serif';
    for (const value of [first, last]) {
      const y = yAt(value);
      drawLine(context, [[left, y], [right, y]], colors.rule, 1);
      context.fillText(format(value, 0), left - 5, y + 4);
    }
    context.textAlign = 'center';
    const stride = Math.max(1, Math.ceil(40 * history.length / plotWidth));
    history.forEach(({phase}, i) => {
      if (i === history.length - 1 || (i % stride === 0 && history.length - i > stride)) {
        context.fillText(i ? phase + Math.ceil(i / 2) : phase, xAt(i), historyBottom + 17);
      }
    });
    for (const [field, color, size] of [['likelihood', colors.teal, 4], ['bound', colors.rust, 2.5]]) {
      const points = history.map((entry, i) => [xAt(i), yAt(entry[field])]);
      drawLine(context, points, color, field === 'bound' ? 2 : 3.5, field === 'bound' ? [5, 3] : []);
      points.forEach(([x, y], i) => {
        if (history.length > 25 && i !== points.length - 1) return;
        context.beginPath();
        context.arc(x, y, size, 0, TAU);
        context.fillStyle = color;
        context.fill();
      });
    }
  }

  function update() {
    const {likelihood, bound} = state.history.at(-1);
    const gap = Math.max(0, likelihood - bound);
    const summary = model.summarizeResponsibilities(state.responsibilities);

    nodes.separationValue.textContent = format(state.separation, 2);
    nodes.centerValue.textContent = format(state.center, 2);
    nodes.eButton.disabled = state.phase !== 'E';
    nodes.mButton.disabled = state.phase !== 'M';
    nodes.eButton.classList.toggle('primary', state.phase === 'E');
    nodes.mButton.classList.toggle('primary', state.phase === 'M');
    nodes.eFormula.hidden = state.phase !== 'E';
    nodes.mFormula.hidden = state.phase !== 'M';
    nodes.phaseTitle.textContent = state.phase === 'E' ? 'Infer assignments · E-step' : 'Refit parameters · M-step';
    nodes.statusText.textContent = state.paused ? 'Paused while hidden' : (state.phase === 'E' ? 'Parameters fixed' : 'Responsibilities fixed');
    nodes.iteration.textContent = state.iteration;
    nodes.meanOne.textContent = format(state.params.means[0]);
    nodes.meanTwo.textContent = format(state.params.means[1]);
    nodes.weightOne.textContent = format(state.params.weights[0]);
    nodes.weightTwo.textContent = format(state.params.weights[1]);
    nodes.likelihood.textContent = format(likelihood);
    nodes.bound.textContent = format(bound);
    nodes.gap.textContent = gap < 1e-10 ? '0' : gap < .0005 ? '<0.001' : format(gap);
    nodes.ambiguous.textContent = `${summary.ambiguous} / ${state.data.length}`;
    nodes.action.textContent = state.lastAction;
    drawCanvas();
  }

  nodes.separation.addEventListener('input', event => {
    state.separation = Number(event.currentTarget.value);
    resetAlgorithm('New separation. Start with equal label probabilities.');
  });
  nodes.center.addEventListener('input', event => {
    state.center = Number(event.currentTarget.value);
    resetAlgorithm('New starting means. The observations stayed fixed.');
  });
  nodes.eButton.addEventListener('click', runEStep);
  nodes.mButton.addEventListener('click', runMStep);
  nodes.convergeButton.addEventListener('click', runToConvergence);
  nodes.resetButton.addEventListener('click', () => {
    state.separation = defaults.separation;
    state.center = defaults.center;
    nodes.separation.value = String(defaults.separation);
    nodes.center.value = String(defaults.center);
    resetAlgorithm();
  });

  window.addEventListener('resize', drawCanvas);
  window.addEventListener('bento-live-visibility', event => {
    state.paused = Boolean(event.detail?.paused);
    update();
  });
  new ResizeObserver(drawCanvas).observe(nodes.canvas);
  resetAlgorithm();
})();
