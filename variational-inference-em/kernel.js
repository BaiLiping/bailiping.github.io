/* Math kernel for the animated VI/EM explainer. Pure functions, no DOM. */
(function (root) {
  'use strict';
  const LOG2PI = Math.log(2 * Math.PI);
  function rng(seed) { let a = seed >>> 0; return function () { a += 0x6D2B79F5; let t = a; t = Math.imul(t ^ t >>> 15, t | 1); t ^= t + Math.imul(t ^ t >>> 7, t | 61); return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
  function randn(r) { return Math.sqrt(-2 * Math.log(Math.max(1e-12, r()))) * Math.cos(2 * Math.PI * r()); }
  function logsumexp(a) { let m = -Infinity; for (const v of a) if (v > m) m = v; if (m === -Infinity) return m; let s = 0; for (const v of a) s += Math.exp(v - m); return m + Math.log(s); }
  function logN(x, m, v) { return -.5 * (LOG2PI + Math.log(v) + (x - m) * (x - m) / v); }
  const xlogx = p => p > 0 ? p * Math.log(p) : 0;

  /* 1. Identity: one observation, four possible causes ------------------------------- */
  const S1 = { mu: [-3, -1, 1, 3], pi: [.15, .3, .35, .2], v: 1.69 };
  function s1LogJoint(x) { return S1.mu.map((m, k) => Math.log(S1.pi[k]) + logN(x, m, S1.v)); }
  function s1Terms(q, lj) {
    const logpx = logsumexp(lj), post = lj.map(v => Math.exp(v - logpx));
    let energy = 0, entropy = 0, kl = 0;
    q.forEach((p, k) => { if (p > 0) { energy += p * lj[k]; entropy -= p * Math.log(p); kl += p * (Math.log(p) - Math.log(post[k])); } });
    return { logpx, post, energy, entropy, elbo: energy + entropy, kl };
  }

  /* 2. One Gaussian q against a two-bump target ---------------------------------------- */
  function target(sep) { return { w: [.35, .65], mu: [-sep, sep], s: [.6, .75] }; }
  function tLogp(z, T) { return logsumexp(T.w.map((w, k) => Math.log(w) + logN(z, T.mu[k], T.s[k] * T.s[k]))); }
  function tDlogp(z, T) { const a = T.w.map((w, k) => Math.log(w) + logN(z, T.mu[k], T.s[k] * T.s[k])), n = logsumexp(a); let g = 0; a.forEach((v, k) => { g += Math.exp(v - n) * (T.mu[k] - z) / (T.s[k] * T.s[k]); }); return g; }
  const QN = 281, QE = [], QW = [];
  (function () { let s = 0; for (let j = 0; j < QN; j++) { const e = -7 + 14 * j / (QN - 1), w = Math.exp(-.5 * e * e); QE.push(e); QW.push(w); s += w; } for (let j = 0; j < QN; j++) QW[j] /= s; })();
  function revKL(m, ls, T) { const s = Math.exp(ls); let e = 0; for (let j = 0; j < QN; j++) e += QW[j] * tLogp(m + s * QE[j], T); return -ls - .5 - .5 * LOG2PI - e; }
  function revGrad(m, ls, T, eps) {            // pathwise gradient of KL(q||p); eps omitted = deterministic quadrature
    const s = Math.exp(ls); let gm = 0, gs = 0;
    if (eps) { for (const e of eps) { const g = tDlogp(m + s * e, T); gm -= g; gs -= g * s * e; } gm /= eps.length; gs /= eps.length; }
    else for (let j = 0; j < QN; j++) { const g = tDlogp(m + s * QE[j], T); gm -= QW[j] * g; gs -= QW[j] * g * s * QE[j]; }
    return [gm, gs - 1];
  }
  function tMoments(T) { let m1 = 0, m2 = 0; T.w.forEach((w, k) => { m1 += w * T.mu[k]; m2 += w * (T.s[k] * T.s[k] + T.mu[k] * T.mu[k]); }); return { mean: m1, var: m2 - m1 * m1 }; }
  function tEntropy(T) { let h = 0; const n = 4000, a = -14, b = 14, d = (b - a) / n; for (let i = 0; i <= n; i++) { const z = a + i * d, lp = tLogp(z, T); h -= (i === 0 || i === n ? .5 : 1) * Math.exp(lp) * lp * d; } return h; }
  function fwdKL(m, ls, T, H) { const s2 = Math.exp(2 * ls), mo = tMoments(T); return -H + ls + .5 * LOG2PI + (mo.var + (mo.mean - m) * (mo.mean - m)) / (2 * s2); }
  function fwdGrad(m, ls, T) { const s2 = Math.exp(2 * ls), mo = tMoments(T); return [-(mo.mean - m) / s2, 1 - (mo.var + (mo.mean - m) * (mo.mean - m)) / s2]; }
  const LS_MIN = Math.log(.12), LS_MAX = Math.log(4.5);
  function ngMove(m, ls, g, eta) {             // natural-gradient step for (m, log s), clipped
    const s2 = Math.exp(2 * ls), clip = (v, c) => Math.max(-c, Math.min(c, v));
    return [m + clip(-eta * s2 * g[0], .6), Math.max(LS_MIN, Math.min(LS_MAX, ls + clip(-eta * g[1] / 2, .3)))];
  }
  function descend(m, ls, T, dir, H) {         // deterministic gradient with backtracking: objective never rises
    const f = dir === 'rev' ? (a, b) => revKL(a, b, T) : (a, b) => fwdKL(a, b, T, H);
    const g = dir === 'rev' ? revGrad(m, ls, T) : fwdGrad(m, ls, T), f0 = f(m, ls);
    let eta = .35;
    for (let t = 0; t < 30; t++) { const [a, b] = ngMove(m, ls, g, eta), f1 = f(a, b); if (f1 <= f0) return { m: a, ls: b, f: f1, moved: Math.abs(a - m) + Math.abs(b - ls) }; eta /= 2; }
    return { m, ls, f: f0, moved: 0 };
  }

  /* 3. Mean-field on a correlated Gaussian --------------------------------------------- */
  function mfKL(rho, m, v) { const d = 1 - rho * rho; return .5 * ((v[0] + v[1] + m[0] * m[0] + m[1] * m[1] - 2 * rho * m[0] * m[1]) / d - 2 + Math.log(d / (v[0] * v[1]))); }
  function mfCavi(rho, m, v, j) { const a = m.slice(), b = v.slice(); a[j] = rho * m[1 - j]; b[j] = 1 - rho * rho; return { m: a, v: b }; }
  const mfBest = rho => -.5 * Math.log(1 - rho * rho);

  /* 4. EM with one unknown: centre of a narrow signal on a broad background ------------- */
  const S4 = { pi: .5, ss2: .36, c: 0, sb2: 6.76 };
  function s4Data(seed) {
    const r = rng(seed), x = [];
    for (let i = 0; i < 34; i++) x.push(2.2 + .5 * randn(r));
    for (let i = 0; i < 14; i++) x.push(-2.6 + .5 * randn(r));
    for (let i = 0; i < 12; i++) x.push(2.6 * randn(r));
    return x.sort((a, b) => a - b);
  }
  function s4Scores(xi, th) { return [Math.log(S4.pi) + logN(xi, th, S4.ss2), Math.log(1 - S4.pi) + logN(xi, S4.c, S4.sb2)]; }
  function s4Resp(x, th) { return x.map(xi => { const a = s4Scores(xi, th); return Math.exp(a[0] - logsumexp(a)); }); }
  function s4LL(x, th) { let s = 0; for (const xi of x) s += logsumexp(s4Scores(xi, th)); return s; }
  function s4Bound(x, r, th) { let s = 0; x.forEach((xi, i) => { const a = s4Scores(xi, th); s += r[i] * a[0] + (1 - r[i]) * a[1] - xlogx(r[i]) - xlogx(1 - r[i]); }); return s; }
  function s4M(x, r) { let a = 0, b = 0; x.forEach((xi, i) => { a += r[i] * xi; b += r[i]; }); return b > 0 ? a / b : 0; }

  /* 5. Gaussian mixture in the plane ---------------------------------------------------- */
  function gmmData(seed) {
    const r = rng(seed), X = [];
    const spec = [[-2.3, 1.2, 1.0, .5, .55, 60], [2.0, 1.7, .7, .9, -.35, 70], [.3, -2.0, 1.25, .45, 0, 50]];
    for (const [mx, my, sx, sy, rho, n] of spec) for (let i = 0; i < n; i++) { const a = randn(r), b = randn(r); X.push([mx + sx * a, my + sy * (rho * a + Math.sqrt(1 - rho * rho) * b)]); }
    return X;
  }
  function gmmInit(X, K, seed) {
    const r = rng(seed), mean = [];
    for (let k = 0; k < K; k++) { const p = X[Math.floor(r() * X.length)]; mean.push([p[0] + .3 * randn(r), p[1] + .3 * randn(r)]); }
    return { weight: Array(K).fill(1 / K), mean, cov: Array.from({ length: K }, () => [1, 0, 1]) };
  }
  function logN2(p, mu, S) { const det = S[0] * S[2] - S[1] * S[1], dx = p[0] - mu[0], dy = p[1] - mu[1]; return -LOG2PI - .5 * Math.log(det) - .5 * (S[2] * dx * dx - 2 * S[1] * dx * dy + S[0] * dy * dy) / det; }
  function gmmScores(p, M) { return M.weight.map((w, k) => (w > 0 ? Math.log(w) : -Infinity) + logN2(p, M.mean[k], M.cov[k])); }
  function gmmE(X, M) { return X.map(p => { const a = gmmScores(p, M), n = logsumexp(a); return a.map(v => Math.exp(v - n)); }); }
  function gmmHard(r) { return r.map(row => { let b = 0; row.forEach((v, k) => { if (v > row[b]) b = k; }); return row.map((_, k) => k === b ? 1 : 0); }); }
  function floorCov(S, f) {                    // exact maximiser under the constraint: eigenvalues >= f
    const tr = (S[0] + S[2]) / 2, d = Math.sqrt(((S[0] - S[2]) / 2) ** 2 + S[1] * S[1]), l1 = tr + d, l2 = tr - d;
    if (l2 >= f) return S;
    let ux, uy; if (Math.abs(S[1]) > 1e-12) { ux = S[1]; uy = l1 - S[0]; } else if (S[0] >= S[2]) { ux = 1; uy = 0; } else { ux = 0; uy = 1; }
    const n = Math.hypot(ux, uy); ux /= n; uy /= n; const a = Math.max(l1, f), b = Math.max(l2, f);
    return [a * ux * ux + b * uy * uy, (a - b) * ux * uy, a * uy * uy + b * ux * ux];
  }
  function gmmM(X, r, M, f = .02) {
    const K = M.weight.length, N = X.length, out = { weight: [], mean: [], cov: [] };
    for (let k = 0; k < K; k++) {
      let n = 0, sx = 0, sy = 0; X.forEach((p, i) => { n += r[i][k]; sx += r[i][k] * p[0]; sy += r[i][k] * p[1]; });
      out.weight[k] = n / N;
      if (n < 1e-9) { out.mean[k] = M.mean[k].slice(); out.cov[k] = M.cov[k].slice(); continue; }
      const mx = sx / n, my = sy / n; let a = 0, b = 0, c = 0;
      X.forEach((p, i) => { const dx = p[0] - mx, dy = p[1] - my, w = r[i][k]; a += w * dx * dx; b += w * dx * dy; c += w * dy * dy; });
      out.mean[k] = [mx, my]; out.cov[k] = floorCov([a / n, b / n, c / n], f);
    }
    return out;
  }
  function gmmMetrics(X, M, r) {
    let ll = 0, elbo = 0;
    X.forEach((p, i) => { const a = gmmScores(p, M); ll += logsumexp(a); r[i].forEach((q, k) => { if (q > 0) elbo += q * (a[k] - Math.log(q)); }); });
    return { ll, elbo };
  }

  /* 6. Variational EM: x = w (z1 + z2) + noise, unit noise variance --------------------- */
  function s6Data(seed, n, w) { const r = rng(seed), sd = Math.sqrt(2 * w * w + 1), x = []; for (let i = 0; i < n; i++) x.push(sd * randn(r)); return x; }
  const meanSq = x => x.reduce((s, v) => s + v * v, 0) / x.length;
  function s6LL(x, w) { const c = 2 * w * w + 1; return -.5 * x.length * (LOG2PI + Math.log(c) + meanSq(x) / c); }
  function s6Gap(w) { const a = w * w; return .5 * Math.log((1 + a) * (1 + a) / (1 + 2 * a)); }   // min mean-field KL per observation
  function s6Rho(w) { const a = w * w; return -a / (1 + a); }
  function s6E(x, w, exact) {                  // optimal q for this w (factorised, or exact); q_i = N((m_i, m_i), [[var1, cov], [cov, var1]])
    const a = w * w, c = 1 + 2 * a, m = x.map(xi => w * xi / c);
    return exact ? { m, var1: (1 + a) / c, cov: -a / c } : { m, var1: 1 / (1 + a), cov: 0 };
  }
  function s6Bound(x, q, w) {                  // ELBO for a fixed q as a function of w
    const sumVar = 2 * (q.var1 + q.cov), logdet = Math.log(q.var1 * q.var1 - q.cov * q.cov);
    let s = 0; x.forEach((xi, i) => { const m = q.m[i]; s += -.5 * LOG2PI - .5 * ((xi - 2 * w * m) ** 2 + w * w * sumVar) - m * m - q.var1 + 1 + .5 * logdet; });
    return s;
  }
  function s6M(x, q) { const sumVar = 2 * (q.var1 + q.cov); let a = 0, b = 0; x.forEach((xi, i) => { a += 2 * q.m[i] * xi; b += 4 * q.m[i] * q.m[i] + sumVar; }); return b > 0 ? a / b : 0; }
  const s6MLE = x => Math.sqrt(Math.max(0, (meanSq(x) - 1) / 2));
  function s6VEMfix(x) { const S = meanSq(x); return Math.sqrt(Math.max(0, (S - 4 + Math.sqrt(S * S + 8 * S)) / 8)); }

  /* 7. Bayesian mixture: unknown means, known weights and noise ------------------------- */
  const S7 = { pi: [.5, .5], s2: 1, m0: 0, t2: 9 };
  function s7Pools(seed) { const r = rng(seed), A = [], B = []; for (let i = 0; i < 40; i++) A.push(-3 + randn(r)); for (let i = 0; i < 200; i++) B.push(3 + randn(r)); return { A, B }; }
  function s7Data(pools, nA, nB) { return pools.A.slice(0, nA).concat(pools.B.slice(0, nB)); }
  function s7R(x, m, v) { return x.map(xi => { const a = S7.pi.map((p, k) => Math.log(p) - ((xi - m[k]) ** 2 + v[k]) / (2 * S7.s2)), n = logsumexp(a); return a.map(u => Math.exp(u - n)); }); }
  function s7Mu(x, r) { const m = [], v = [], N = []; for (let k = 0; k < 2; k++) { let n = 0, s = 0; x.forEach((xi, i) => { n += r[i][k]; s += r[i][k] * xi; }); v[k] = 1 / (1 / S7.t2 + n / S7.s2); m[k] = v[k] * (S7.m0 / S7.t2 + s / S7.s2); N[k] = n; } return { m, v, N }; }
  function s7Elbo(x, r, m, v) {
    let e = 0;
    x.forEach((xi, i) => r[i].forEach((q, k) => { if (q > 0) e += q * (Math.log(S7.pi[k]) - .5 * Math.log(2 * Math.PI * S7.s2) - ((xi - m[k]) ** 2 + v[k]) / (2 * S7.s2) - Math.log(q)); }));
    for (let k = 0; k < 2; k++) e += -.5 * Math.log(2 * Math.PI * S7.t2) - ((m[k] - S7.m0) ** 2 + v[k]) / (2 * S7.t2) + .5 * Math.log(2 * Math.PI * Math.E * v[k]);
    return e;
  }
  function s7EM(x, mu) { const r = s7R(x, mu, [0, 0]), out = []; for (let k = 0; k < 2; k++) { let n = 0, s = 0; x.forEach((xi, i) => { n += r[i][k]; s += r[i][k] * xi; }); out[k] = n > 0 ? s / n : mu[k]; } return { mu: out, r }; }

  const api = { LOG2PI, rng, randn, logsumexp, logN, S1, s1LogJoint, s1Terms, target, tLogp, tDlogp, revKL, revGrad, tMoments, tEntropy, fwdKL, fwdGrad, ngMove, descend,
    mfKL, mfCavi, mfBest, S4, s4Data, s4Resp, s4LL, s4Bound, s4M, gmmData, gmmInit, logN2, gmmE, gmmHard, gmmM, gmmMetrics, floorCov,
    s6Data, meanSq, s6LL, s6Gap, s6Rho, s6E, s6Bound, s6M, s6MLE, s6VEMfix, S7, s7Pools, s7Data, s7R, s7Mu, s7Elbo, s7EM };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.K = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
