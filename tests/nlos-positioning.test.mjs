import test from 'node:test';
import assert from 'node:assert/strict';
import {
  BS, UE, SP, TRUE_ALPHA, TRUE_BIAS,
  makeScene, segments, closest, score, solve, mapScene, grid
} from '../nlos-positioning/model.mjs';

function near(a, b, tol = 1e-8) {
  assert.ok(Math.abs(a-b) < tol, `expected ${a} within ${tol} of ${b}`);
}
function near3(a, b, tol) {
  assert.equal(a.length, 3);
  a.forEach((v, k) => near(v, b[k], tol));
}
const norm = (a, b) => Math.hypot(...a.map((x, i) => x-b[i]));
const lerp = (a, b, t) => a.map((x, i) => x + t*(b[i]-x));

test('each exact two-leg path gives the same 3D user along its finite segment', () => {
  const scene = makeScene(0);
  assert.equal(scene.samples.length, 1);
  segments(scene, TRUE_ALPHA, TRUE_BIAS).forEach(({start, end, rho, v}, i) => {
    const first = norm(BS, SP[i]), last = norm(UE, SP[i]);
    near(rho, first+last);
    near3(lerp(BS, end, first/rho), SP[i]);
    near3(lerp(start, end, first/rho), UE);
    near3(UE.map((x, k) => x + last*v[k]), SP[i]);
  });
  assert.throws(() => segments(scene, 0, scene.measurements[0].tau), RangeError);
});

test('segment geometry handles skew, clamped, parallel and degenerate cases', () => {
  const origin = [0, 0, 0], unit = [1, 0, 0];
  const skew = closest(origin, unit, [0.25, -2, 1], [0.25, 4, 1]);
  near(skew.d, 1);
  near3(skew.p, [0.25, 0, 0]);
  near3(skew.q, [0.25, 0, 1]);
  near3(skew.mid, [0.25, 0, 0.5]);
  // The infinite extensions meet at x=2, outside the first segment.
  near(closest(origin, unit, [2, -2, 0], [2, 1, 0]).d, 1);
  near(closest(origin, unit, [2, 1, 0], [3, 1, 0]).d, Math.SQRT2);
  near(closest(origin, unit, [0.5, 0, 0], [2, 0, 0]).d, 0);
  near(closest(origin, unit, [0.5, -1e-10, 0], [1, 1e-10, 0]).p[0], 0.75);
  const point = [0.3, 4, 0];
  near(closest(point, point, origin, unit).d, 4);
  near(closest(origin, unit, point, point).d, 4);
  near(closest(origin, origin, unit, unit).d, 1);
});

test('same-index sample pairs give mean distance, mean midpoint and sample covariance', () => {
  const scene = makeScene();
  assert.deepEqual(scene, makeScene(1, 1));
  assert.notDeepEqual(scene.measurements, makeScene(1, 2).measurements);
  const fit = score(scene, 85, 15);
  assert.equal(scene.samples.length, 10);
  assert.equal(fit.points.length, 100);
  assert.equal(fit.pairs.length, 100);
  let total = 0;
  fit.pairs.forEach(({i, j, d, p, q, mid}, k) => {
    const lines = segments(scene, 85, 15, Math.floor(k/10));
    assert.ok(i < j);
    for (const [x, line] of [[p, lines[i]], [q, lines[j]]]) {
      near(norm(x, line.start) + norm(x, line.end), norm(line.start, line.end));
    }
    near(norm(p, q), d);
    near3(lerp(p, q, 0.5), mid);
    near3(fit.points[k], mid);
    total += d;
  });
  near(total/100, fit.cost);
  fit.mean.forEach((x, i) => {
    near(x, fit.points.reduce((s, m) => s+m[i], 0)/100);
    fit.mean.forEach((y, j) => {
      near(fit.cov[i][j], fit.points.reduce((s, m) => s+(m[i]-x)*(m[j]-y), 0)/99);
      near(fit.cov[i][j], fit.cov[j][i]);
    });
  });
});

test('noiseless multistart and mapping recover the hidden state and all scatterers', () => {
  const scene = makeScene(0);
  const fit = solve(scene);
  near(fit.alpha, TRUE_ALPHA);
  near(fit.bias, TRUE_BIAS);
  near(fit.cost, 0);
  near3(fit.mean, UE);
  assert.equal(fit.points.length, 10);
  const map = mapScene(scene, fit);
  assert.equal(map.length, SP.length);
  map.forEach(({mean, points}, i) => {
    assert.equal(points.length, 100);
    near3(mean, SP[i]);
  });
});

test('noisy search improves on coarse hypotheses and matches the plotted objective', () => {
  const scene = makeScene();
  const fit = solve(scene);
  const sweep = Array.from({length: 30}, (_, i) => score(scene, 6*i, 0).cost);
  near(fit.coarseAlpha, 6*sweep.indexOf(Math.min(...sweep)));
  assert.equal(fit.starts.length, 5);
  assert.ok(fit.cost <= Math.min(...sweep, ...fit.starts.map(v => v.cost)));
  assert.ok(fit.cost > 0);
  assert.deepEqual(mapScene(scene, fit), mapScene(scene, fit));
  const {width, height, values, min, max} = grid(scene);
  assert.equal(values.length, width*height);
  near(min, Math.min(...values));
  near(max, Math.max(...values));
  for (const [col, row] of [[0, 0], [14, 53], [width-1, height-1]]) {
    near(values[row*width+col], score(scene, 180*col/(width-1), -100+200*row/(height-1)).cost);
  }
  assert.ok(fit.cost <= min);
});
