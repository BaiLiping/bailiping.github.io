// The fixtures are full-precision exports of the Python walkthrough.
// These checks run in Node without requiring NumPy, SciPy, or a browser.
import test from 'node:test';
import assert from 'node:assert/strict';
import {cases} from '../nlos-positioning/cases.mjs';
import {loadCase, outcomes} from '../nlos-positioning/trace.mjs';
import {BS, UE, SP, TRUE_ALPHA, TRUE_BIAS, score, segments} from '../nlos-positioning/model.mjs';

const rad = Math.PI / 180;
const names = [
  'build_segments', 'compare_segments', 'compute_error_metric',
  'estimate_heading_and_bias', 'estimate_ue', 'map_environment'
];
const labels = [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [1, 3], [1, 4], [2, 3], [2, 4], [3, 4]];

// Compare every entry, including shape and order. The small absolute tolerance
// accommodates different libm rounding in the Python and JavaScript runtimes.
function near(actual, expected, path, tolerance = 1e-10) {
  if (Array.isArray(expected)) {
    assert.ok(Array.isArray(actual), path);
    assert.equal(actual.length, expected.length, path);
    expected.forEach((v, i) => near(actual[i], v, `${path}[${i}]`, tolerance));
  } else if (typeof expected === 'number') {
    assert.ok(Number.isFinite(actual) && Math.abs(actual - expected) <= tolerance,
      `${path}: ${actual} vs ${expected}`);
  } else {
    assert.deepEqual(actual, expected, path);
  }
}

function toRadians(rows) {
  return rows.map(({tau, azD, elD, azA, elA}) => [tau, azD*rad, elD*rad, azA*rad, elA*rad]);
}

function withTrial(data, alpha, bias) {
  return {...data, alpha, bias, trial: score(data.scene, alpha, bias)};
}

test('one exact scene and four distinct noisy Python simulations', () => {
  assert.equal(cases.length, 5);
  assert.deepEqual(cases.map(c => c.samples.length), [1, 10, 10, 10, 10]);
  assert.deepEqual(cases[0].samples[0], cases[0].measurements);
  assert.equal(new Set(cases.slice(1).map(c => c.seed)).size, 4);
  for (const noisy of cases.slice(1)) {
    assert.notDeepEqual(noisy.measurements, cases[0].measurements);
    assert.notDeepEqual(noisy.samples[0], noisy.measurements);
  }
});

for (let index = 0; index < 5; index++) {
  const title = index === 0 ? 'exact' : `noisy case ${index}`;

  test(`${title} · inputs, units, and the six exported outcomes`, () => {
    const data = loadCase(index);
    const {scene, run} = data;
    assert.deepEqual(run, cases[index]);
    assert.deepEqual(run.bs, BS);
    assert.deepEqual(run.truth.scatterers, SP);
    near(run.truth.ue, [...UE, TRUE_ALPHA*rad, TRUE_BIAS], 'truth.ue');
    near(toRadians(scene.measurements), run.measurements, 'measurements', 1e-13);
    near(scene.samples.map(toRadians), run.samples, 'samples', 1e-13);
    const state = withTrial(data, 35, 0);
    near([state.alpha*rad, state.bias], [run.trial.heading, run.trial.bias], 'trial');
    // The initial download should preserve all digits, even when re-parsed.
    assert.deepEqual(JSON.parse(JSON.stringify(outcomes(state))), cases[index]);
  });

  test(`${title} · moving the sliders updates steps 1–3 and preserves steps 4–6`, () => {
    const data = loadCase(index);
    const original = structuredClone(data.run);
    const state = withTrial(data, 46.5, -12.5);
    const current = outcomes(state);
    near([current.trial.heading, current.trial.bias], [46.5*rad, -12.5], 'updated trial');
    const lines = state.scene.samples.map((_, n) => segments(state.scene, 46.5, -12.5, n));
    for (const endpoint of ['start', 'end']) {
      near(current.build_segments[endpoint], lines.map(draw => draw.map(line => line[endpoint])), endpoint);
    }
    const rows = lines.map((_, n) => labels.map((_, k) => state.trial.pairs[n*labels.length+k]));
    near(current.compare_segments.gaps, rows.map(draw => draw.map(pair => pair.d)), 'gaps');
    near(current.compare_segments.midpoints, rows.map(draw => draw.map(pair => pair.mid)), 'midpoints');
    near(current.compute_error_metric, state.trial.cost, 'new trial cost');
    for (const name of names.slice(0, 3)) assert.notDeepEqual(current[name], original[name]);
    for (const name of names.slice(3)) assert.deepEqual(current[name], original[name]);
    assert.deepEqual(data.run, original);
  });

  test(`${title} · same-draw segments, lexicographic pairs and unsquared gap mean`, () => {
    const {scene, run} = loadCase(index);
    const trial = score(scene, 35, 0);
    const {start, end} = run.build_segments;
    const {gaps, midpoints} = run.compare_segments;
    assert.equal(trial.pairs.length, scene.samples.length * labels.length);
    assert.equal(trial.points.length, trial.pairs.length);
    for (let n = 0; n < scene.samples.length; n++) {
      const lines = segments(scene, 35, 0, n);
      near(lines.map(line => line.start), start[n], `draw ${n} start`);
      near(lines.map(line => line.end), end[n], `draw ${n} end`);
      labels.forEach((ij, k) => {
        const pos = n*labels.length + k;
        const {i, j, d, mid} = trial.pairs[pos];
        assert.deepEqual([i, j], ij);
        near(d, gaps[n][k], `gap [${n},${k}]`);
        near(mid, midpoints[n][k], `midpoint [${n},${k}]`);
        near(trial.points[pos], mid, `point ${pos}`);
      });
    }
    near(trial.cost, run.compute_error_metric, 'trial cost');
    near(trial.cost, gaps.flat().reduce((s, d) => s+d, 0)/trial.pairs.length, 'mean gap');
  });

  test(`${title} · rescore every Python search result and recompute UE moments`, () => {
    const {scene, best, run} = loadCase(index);
    const search = run.estimate_heading_and_bias;
    assert.equal(search.sweep.length, 30);
    assert.equal(search.refinements.length, 5);
    assert.equal(search.converged.length, 5);
    search.sweep.forEach(([a, b], k) => near([a, b], [6*k*rad, 0], `sweep ${k}`));
    for (const [a, b, cost] of [...search.sweep, ...search.refinements]) {
      near(score(scene, a/rad, b).cost, cost, `cost at (${a}, ${b})`);
    }
    const lowest = (a, b) => a[2] <= b[2] ? a : b;
    const coarse = search.sweep.reduce(lowest);
    near([search.coarse_heading, search.coarse_bias], coarse.slice(0, 2), 'coarse');
    near(best.coarseAlpha*rad, coarse[0], 'coarse heading');
    const winner = search.refinements.filter((_, i) => search.converged[i]).reduce(lowest, coarse);
    near([best.alpha*rad, best.bias, best.cost], winner, 'winning trial');
    const recomputed = score(scene, best.alpha, best.bias);
    near(recomputed.cost, search.cost, 'winning cost');
    near(recomputed.points, best.points, 'winning midpoints');
    const ue = run.estimate_ue;
    near([...recomputed.mean, best.alpha*rad, best.bias], ue.mean, 'UE state');
    near(recomputed.cov, ue.covariance.slice(0, 3).map(row => row.slice(0, 3)), 'UE covariance');
    near(best.mean, recomputed.mean, 'displayed mean');
    near(best.cov, recomputed.cov, 'displayed covariance');
    if (!index) near(best.mean, UE, 'noiseless UE', 1e-7);
  });

  test(`${title} · Python map means and covariance matrices stay in path order`, () => {
    const {map, run} = loadCase(index);
    assert.equal(map.length, SP.length);
    map.forEach(({mean, cov}, i) => {
      near(mean, run.map_environment.mean[i], `map mean ${i}`);
      near(cov, run.map_environment.covariance[i], `map covariance ${i}`);
      assert.equal(cov.length, 3);
      cov.forEach((row, j) => {
        assert.ok(row[j] >= 0);
        near(row, cov.map(other => other[j]), `symmetric covariance ${i},${j}`);
      });
      if (!index) near(mean, SP[i], `noiseless scatterer ${i}`, 1e-7);
    });
  });
}
