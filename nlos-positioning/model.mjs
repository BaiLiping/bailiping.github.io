/*
 * 3D single-bounce initializer from Henk Wymeersch, arXiv:1812.05417.
 * Independent JavaScript implementation following the conventions in
 * https://github.com/henkwymeersch/NLOSPosSynInit/tree/master/NLOSInitializer
 * The fixed scene, browser PRNG and bounded search make this a reproducible
 * example, not a byte-for-byte replay of a MATLAB run.
 *
 * MATLAB reference code, MIT License
 *
 * Copyright (c) 2018 Henk Wymeersch
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

// Positions, tau and bias in meters. All angles in degrees at the API boundary.
export const BS = [0, 0, 40];
export const UE = [70, 0, 0];
export const SP = [[45, 42, 10], [50, 14, 15], [41, 14, 12], [50, 14, -4], [25, -9, 18]];
export const TRUE_ALPHA = 60;
export const TRUE_BIAS = 20;
const rad = Math.PI / 180;
const clip = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
const sub = (a, b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
const shift = (p, s, v) => [p[0]+s*v[0], p[1]+s*v[1], p[2]+s*v[2]];
const dot = (a, b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];

function unit(az, el) {
  const horizontal = Math.cos(el*rad);
  return [horizontal*Math.cos(az*rad), horizontal*Math.sin(az*rad), Math.sin(el*rad)];
}

function normalGenerator(seed) {
  // Mulberry32 and the Box–Muller transform.
  let state = seed | 0;
  function uniform() {
    state = (state + 0x6d2b79f5) | 0;
    let x = Math.imul(state ^ (state >>> 15), 1 | state);
    x ^= x + Math.imul(x ^ (x >>> 7), 61 | x);
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
  }
  return () => Math.sqrt(-2*Math.log(1-uniform())) * Math.cos(2*Math.PI*uniform());
}

export function makeScene(noise = 1, seed = 1) {
  const normal = normalGenerator(seed);
  const angleNoise = () => noise * 0.01 * normal() / rad;
  function perturb(z) {
    return {
      tau: z.tau + noise * 0.1 * normal(),
      azD: z.azD + angleNoise(), elD: z.elD + angleNoise(),
      azA: z.azA + angleNoise(), elA: z.elA + angleNoise()
    };
  }
  const measurements = SP.map(point => {
    const d = sub(point, BS), a = sub(point, UE);
    const rangeD = Math.hypot(...d), rangeA = Math.hypot(...a);
    return perturb({
      tau: rangeD + rangeA + TRUE_BIAS,
      azD: Math.atan2(d[1], d[0])/rad, elD: Math.asin(d[2]/rangeD)/rad,
      azA: Math.atan2(a[1], a[0])/rad - TRUE_ALPHA, elA: Math.asin(a[2]/rangeA)/rad
    });
  });
  // Identical perturbations at all trial states keep the objective smooth.
  const samples = Array.from({length: noise ? 10 : 1}, () => measurements.map(perturb));
  return {measurements, samples, noise, seed};
}

export function segments(scene, alpha, bias, sample = -1) {
  const paths = sample === -1 ? scene.measurements : scene.samples[sample];
  return paths.map(z => {
    const rho = z.tau - bias;
    if (!(rho > 0)) throw new RangeError('Bias must be smaller than every measured range.');
    const u = unit(z.azD, z.elD);
    const v = unit(z.azA + alpha, z.elA); // UE toward scatterer, like getAOA.m
    return {start: shift(BS, -rho, v), end: shift(BS, rho, u), u, v, rho};
  });
}

// Minimize |(a + s u) - (c + t v)| on the unit square. First solve for s
// with t unrestricted. If the projection is outside [c,d], reproject from
// the nearest endpoint. A zero-length segment is just a point.
function gap(a, b, c, d, details) {
  const u = sub(b, a), v = sub(d, c), w = sub(c, a);
  const uu = dot(u, u), vv = dot(v, v);
  const n = cross(u, v), nn = dot(n, n);
  let s = nn ? clip(dot(cross(w, v), n)/nn, 0, 1) : 0;
  const t = vv ? clip((s*dot(u, v)-dot(w, v))/vv, 0, 1) : 0;
  if (uu && (t === 0 || t === 1)) s = clip((dot(w, u)+t*dot(u, v))/uu, 0, 1);
  const p = shift(a, s, u), q = shift(c, t, v);
  const delta = sub(p, q), distance = Math.sqrt(dot(delta, delta));
  if (!details) return distance;
  return {p, q, mid: shift(q, 0.5, delta), d: distance};
}

export function closest(a, b, c, d) {
  return gap(a, b, c, d, true);
}

function moments(points) {
  const mean = [0, 0, 0];
  for (const point of points) {
    for (let k = 0; k < 3; k++) mean[k] += point[k];
  }
  for (let k = 0; k < 3; k++) mean[k] /= points.length;
  // MATLAB cov() sample normalization.
  const cov = mean.map((x, i) => mean.map((y, j) =>
    points.reduce((sum, p) => sum + (p[i]-x)*(p[j]-y), 0) / (points.length-1)
  ));
  return {mean, cov, points};
}

function evaluate(scene, alpha, bias, details = false) {
  const pairs = details ? [] : null;
  let total = 0, count = 0;
  for (let n = 0; n < scene.samples.length; n++) {
    const lines = segments(scene, alpha, bias, n);
    for (let i = 0; i < lines.length; i++) {
      for (let j = i+1; j < lines.length; j++) {
        const a = lines[i], b = lines[j];
        const g = gap(a.start, a.end, b.start, b.end, details);
        if (details) pairs.push({i, j, ...g});
        total += details ? g.d : g;
        count++;
      }
    }
  }
  const cost = total / count;
  if (!details) return cost;
  return {alpha, bias, cost, pairs, ...moments(pairs.map(g => g.mid))};
}

export function score(scene, alpha, bias) {
  return evaluate(scene, alpha, bias, true);
}

// Bounded two-dimensional Nelder–Mead. The initial simplex uses a small
// inward step at endpoints so no two initial vertices coincide.
function refine(scene, alpha, bias) {
  function trial(a, b) {
    a = clip(a, 0, 180);
    b = clip(b, -100, 100);
    return {alpha: a, bias: b, cost: evaluate(scene, a, b)};
  }
  function move(a, b, t) {
    return trial(a.alpha + t*(b.alpha-a.alpha), a.bias + t*(b.bias-a.bias));
  }
  const triangle = [
    trial(alpha, bias),
    trial(alpha + (alpha > 171 ? -1 : 1)*Math.max(0.5, 0.05*alpha), bias),
    trial(alpha, bias + (bias === 100 ? -1 : 1)*Math.max(1, 0.05*Math.abs(bias)))
  ];
  for (let iteration = 0; iteration < 180; iteration++) {
    triangle.sort((a, b) => a.cost-b.cost);
    const [best, next, worst] = triangle;
    if (triangle.every(p => Math.max(Math.abs(p.alpha-best.alpha), Math.abs(p.bias-best.bias)) < 1e-8)) break;
    const center = {alpha: (best.alpha+next.alpha)/2, bias: (best.bias+next.bias)/2};
    const reflected = move(center, worst, -1);
    if (reflected.cost < best.cost) {
      const expanded = move(center, worst, -2);
      triangle[2] = expanded.cost < reflected.cost ? expanded : reflected;
    } else if (reflected.cost < next.cost) {
      triangle[2] = reflected;
    } else {
      const target = reflected.cost < worst.cost ? reflected : worst;
      const contracted = move(center, target, 0.5);
      if (contracted.cost < target.cost) {
        triangle[2] = contracted;
      } else {
        triangle[1] = move(best, next, 0.5);
        triangle[2] = move(best, worst, 0.5);
      }
    }
  }
  return triangle.sort((a, b) => a.cost-b.cost)[0];
}

export function solve(scene) {
  const sweep = Array.from({length: 30}, (_, i) =>
    ({alpha: 6*i, bias: 0, cost: evaluate(scene, 6*i, 0)})
  );
  const cheaper = (a, b) => a.cost < b.cost ? a : b;
  const coarse = sweep.reduce(cheaper);
  const starts = [-100, -50, 0, 50, 100].map(b => refine(scene, coarse.alpha, b));
  const winner = starts.reduce(cheaper, coarse);
  return {...score(scene, winner.alpha, winner.bias), coarseAlpha: coarse.alpha, starts};
}

// Lower triangular covariance square root. Roundoff may put a diagonal
// entry slightly below zero when all midpoint samples nearly coincide.
function cholesky(cov) {
  const L = cov.map(() => [0, 0, 0]);
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j <= i; j++) {
      let x = cov[i][j];
      for (let k = 0; k < j; k++) x -= L[i][k]*L[j][k];
      L[i][j] = i === j ? Math.sqrt(Math.max(x, 0)) : L[j][j] ? x/L[j][j] : 0;
    }
  }
  return L;
}

export function mapScene(scene, solution) {
  const normal = normalGenerator(scene.seed ^ 0x2da37ec5);
  const L = cholesky(solution.cov);
  const users = Array.from({length: 100}, () => {
    const z = [normal(), normal(), normal()];
    return solution.mean.map((x, k) => x + dot(L[k], z));
  });
  return segments(scene, solution.alpha, solution.bias).map(({end, rho, v}) =>
    moments(users.map(x => closest(BS, end, x, shift(x, rho, v)).mid))
  );
}

export function grid(scene) {
  const width = 91, height = 81;
  const values = new Float64Array(width*height);
  let min = Infinity, max = -Infinity;
  for (let row = 0; row < height; row++) {
    for (let col = 0; col < width; col++) {
      const cost = evaluate(scene, 180*col/(width-1), -100 + 200*row/(height-1));
      values[row*width + col] = cost;
      min = Math.min(min, cost);
      max = Math.max(max, cost);
    }
  }
  return {width, height, values, min, max};
}
