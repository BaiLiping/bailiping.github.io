import { createRequire } from 'node:module';
import assert from 'node:assert/strict';
const K = createRequire(import.meta.url)('./kernel.js');
let n = 0; const ok = (c, m) => { assert.ok(c, m); n++; };
const near = (a, b, t = 1e-8, m = '') => ok(Math.abs(a - b) <= t, `${m} ${a} vs ${b}`);

// 1 identity
for (const x of [-4, 0.4, 2.2, 5]) { const lj = K.s1LogJoint(x); for (const q of [[.25, .25, .25, .25], [0, 0, 1, 0], [.7, .1, .1, .1]]) { const t = K.s1Terms(q, lj); near(t.elbo + t.kl, t.logpx, 1e-12); ok(t.kl >= -1e-12); }
  const t = K.s1Terms(K.s1Terms([.25, .25, .25, .25], lj).post, lj); near(t.kl, 0, 1e-12); }

// 2 KL directions
for (const sep of [0, .6, 1.2, 2, 3]) {
  const T = K.target(sep), H = K.tEntropy(T);
  // quadrature KL vs brute-force integral
  const m = .3, ls = Math.log(.9); let kl = 0, d = .002; for (let z = -14; z <= 14; z += d) { const lq = K.logN(z, m, Math.exp(2 * ls)); kl += Math.exp(lq) * (lq - K.tLogp(z, T)) * d; }
  near(K.revKL(m, ls, T), kl, 2e-4, 'revKL');
  let kf = 0; for (let z = -14; z <= 14; z += d) { const lp = K.tLogp(z, T); kf += Math.exp(lp) * (lp - K.logN(z, m, Math.exp(2 * ls))) * d; }
  near(K.fwdKL(m, ls, T, H), kf, 2e-4, 'fwdKL');
  // gradients vs finite differences
  for (const [f, g] of [[(a, b) => K.revKL(a, b, T), K.revGrad(m, ls, T)], [(a, b) => K.fwdKL(a, b, T, H), K.fwdGrad(m, ls, T)]]) {
    near(g[0], (f(m + 1e-5, ls) - f(m - 1e-5, ls)) / 2e-5, 1e-4, 'gm'); near(g[1], (f(m, ls + 1e-5) - f(m, ls - 1e-5)) / 2e-5, 1e-4, 'gs'); }
  // descent is monotone and converges from several starts
  for (const dir of ['rev', 'fwd']) for (const m0 of [-3.5, -1, 0, 1.5, 4]) {
    let s = { m: m0, ls: Math.log(2.2) }, f = dir === 'rev' ? K.revKL(s.m, s.ls, T) : K.fwdKL(s.m, s.ls, T, H), it = 0;
    for (; it < 400; it++) { const r = K.descend(s.m, s.ls, T, dir, H); ok(r.f <= f + 1e-12, 'monotone'); f = r.f; s = r; if (r.moved < 1e-5) break; }
    ok(it < 400, `converged ${dir} sep=${sep} m0=${m0} it=${it}`);
    if (dir === 'fwd') { const mo = K.tMoments(T); near(s.m, mo.mean, 1e-3); near(Math.exp(2 * s.ls), mo.var, 1e-2); }
    if (dir === 'rev' && sep === 3) ok(Math.abs(Math.abs(s.m) - 3) < .2, 'locks onto one bump: ' + s.m);
  }
}
{ const T = K.target(3); let a = { m: -1.5, ls: 0 }, b = { m: 1.5, ls: 0 }; for (let i = 0; i < 300; i++) { a = K.descend(a.m, a.ls, T, 'rev'); b = K.descend(b.m, b.ls, T, 'rev'); }
  console.log('sep 3 reverse-KL optima: left', a.m.toFixed(2), a.f.toFixed(3), 'right', b.m.toFixed(2), b.f.toFixed(3), '(-log .35 =', (-Math.log(.35)).toFixed(3), ', -log .65 =', (-Math.log(.65)).toFixed(3) + ')'); }
for (const sep of [0, .6, 1, 1.2, 1.5, 2, 3]) { const T = K.target(sep); let s = { m: 0, ls: Math.log(2.2) }, it = 0; for (; it < 400; it++) { const r = K.descend(s.m, s.ls, T, 'rev'); s = r; if (r.moved < 1e-4) break; } console.log(`sep ${sep}: default start -> m=${s.m.toFixed(2)} s=${Math.exp(s.ls).toFixed(2)} KL=${s.f.toFixed(3)} in ${it} its`); }

// 3 mean-field
for (const rho of [-.9, -.5, 0, .5, .8, .95]) { let m = [2, 2 * Math.sign(rho || 1)], v = [1, 1], prev = K.mfKL(rho, m, v); for (let t = 0; t < 400; t++) { ({ m, v } = K.mfCavi(rho, m, v, t % 2)); const k = K.mfKL(rho, m, v); ok(k <= prev + 1e-12); prev = k; } near(prev, K.mfBest(rho), 1e-8); }

// 4 one-parameter EM
{ const x = K.s4Data(11); let best = [-Infinity, 0]; const grid = []; for (let th = -5; th <= 5.0001; th += .02) { const l = K.s4LL(x, th); grid.push([th, l]); if (l > best[0]) best = [l, th]; }
  const maxima = []; for (let i = 1; i < grid.length - 1; i++) if (grid[i][1] > grid[i - 1][1] && grid[i][1] > grid[i + 1][1]) maxima.push(grid[i]);
  console.log('S4 local maxima (theta, ll/N):', maxima.map(g => [g[0].toFixed(2), (g[1] / x.length).toFixed(3)]), 'range ll/N', (Math.min(...grid.map(g => g[1])) / x.length).toFixed(3), (best[0] / x.length).toFixed(3));
  for (const th0 of [-4.5, -3, -1, -.5, 0, .5, 3, 4.5]) { let th = th0, r = x.map(() => .5), ll = K.s4LL(x, th), it = 0;
    for (; it < 300; it++) { const rn = K.s4Resp(x, th); near(K.s4Bound(x, rn, th), K.s4LL(x, th), 1e-9, 'tight'); ok(K.s4Bound(x, rn, th) >= K.s4Bound(x, r, th) - 1e-9); r = rn;
      const tn = K.s4M(x, r); ok(K.s4Bound(x, r, tn) >= K.s4Bound(x, r, th) - 1e-9, 'M raises bound'); ok(K.s4LL(x, tn) >= K.s4Bound(x, r, tn) - 1e-9, 'bound below');
      ok(K.s4LL(x, tn) >= ll - 1e-9, 'monotone'); ll = K.s4LL(x, tn); const d = Math.abs(tn - th); th = tn; if (d < 1e-5) break; }
    console.log(`S4 start ${th0} -> theta ${th.toFixed(3)} ll/N ${(ll / x.length).toFixed(3)} in ${it} its`); }
  // interpolated q is still a lower bound
  const r0 = x.map(() => .5), r1 = K.s4Resp(x, .7); for (const s of [0, .3, .6, 1]) { const r = r0.map((v, i) => (1 - s) * v + s * r1[i]); for (const th of [-3, 0, .7, 2]) ok(K.s4Bound(x, r, th) <= K.s4LL(x, th) + 1e-9); } }

// 5 GMM
for (const seed of [1, 2, 3, 4, 5, 6, 7, 8]) for (const hard of [false, true]) {
  const X = K.gmmData(3); let M = K.gmmInit(X, 3, seed), r = X.map(() => [1 / 3, 1 / 3, 1 / 3]), prevLL = -Infinity, prevE = K.gmmMetrics(X, M, r).elbo, it = 0, fell = 0;
  for (; it < 200; it++) { let rn = K.gmmE(X, M); if (hard) rn = K.gmmHard(rn); const a = K.gmmMetrics(X, M, rn); ok(a.elbo >= prevE - 1e-8, 'E raises ELBO'); if (!hard) near(a.elbo, a.ll, 1e-7); else ok(a.elbo <= a.ll + 1e-9);
    r = rn; M = K.gmmM(X, r, M); const b = K.gmmMetrics(X, M, r); ok(b.elbo >= a.elbo - 1e-8, 'M raises ELBO'); ok(b.ll >= b.elbo - 1e-9); if (!hard) ok(b.ll >= prevLL - 1e-8, 'LL monotone'); else if (b.ll < prevLL - 1e-9) fell++;
    const d = Math.abs(b.ll - prevLL); prevLL = b.ll; prevE = b.elbo; if (d < 1e-7) break; }
  console.log(`GMM seed ${seed} ${hard ? 'hard' : 'soft'}: ll/N ${(prevLL / X.length).toFixed(4)} elbo/N ${(prevE / X.length).toFixed(4)} after ${it} its${hard ? ', LL fell ' + fell + 'x' : ''}; weights ${M.weight.map(w => w.toFixed(2))}`);
}
{ const S = K.floorCov([.5, .49, .5], .05); const tr = (S[0] + S[2]) / 2, d = Math.sqrt(((S[0] - S[2]) / 2) ** 2 + S[1] ** 2); near(tr - d, .05, 1e-12); near(tr + d, .99, 1e-12); }

// 6 variational EM
{ const x = K.s6Data(5, 80, 1.6), N = x.length, S = K.meanSq(x); console.log('S6 mean square', S.toFixed(3), 'MLE w', K.s6MLE(x).toFixed(3), 'VEM fixed point', K.s6VEMfix(x).toFixed(3));
  for (const w of [.2, .7, 1.3, 2.4]) { near(K.s6Bound(x, K.s6E(x, w), w), K.s6LL(x, w) - N * K.s6Gap(w), 1e-9, 'best MF ELBO'); near(K.s6Bound(x, K.s6E(x, w, true), w), K.s6LL(x, w), 1e-9, 'exact tight');
    for (const w2 of [.1, 1, 2.2]) { ok(K.s6Bound(x, K.s6E(x, w), w2) <= K.s6LL(x, w2) - N * K.s6Gap(w2) + 1e-9, 'fixed-q MF bound under envelope'); ok(K.s6Bound(x, K.s6E(x, w, true), w2) <= K.s6LL(x, w2) + 1e-9); }
    const q = K.s6E(x, w), wm = K.s6M(x, q); for (const dw of [-.01, .01]) ok(K.s6Bound(x, q, wm + dw) <= K.s6Bound(x, q, wm) + 1e-12, 'M is argmax'); }
  // brute-force check of the mean-field optimum for one observation (numerical minimisation of KL over diagonal Gaussians)
  for (const [mode, w0] of [['vem', K.s6MLE(x)], ['vem', .3], ['em', .3], ['em', 2.8]]) { let w = w0, it = 0, ll = K.s6LL(x, w), el = K.s6Bound(x, K.s6E(x, w, mode === 'em'), w), fell = 0;
    for (; it < 2000; it++) { const q = K.s6E(x, w, mode === 'em'), wn = K.s6M(x, q); const e2 = K.s6Bound(x, K.s6E(x, wn, mode === 'em'), wn); ok(e2 >= el - 1e-9, 'ELBO monotone'); el = e2; const l2 = K.s6LL(x, wn); if (l2 < ll - 1e-12) fell++; if (mode === 'em') ok(l2 >= ll - 1e-9); ll = l2; const d = Math.abs(wn - w); w = wn; if (d < 1e-6) break; }
    console.log(`S6 ${mode} from ${w0.toFixed(2)} -> w ${w.toFixed(4)} in ${it} its; ll/N ${(ll / N).toFixed(4)}; likelihood fell on ${fell} steps`); } }

// 7 Bayesian mixture
{ const P = K.s7Pools(4); for (const [nA, nB] of [[1, 5], [3, 15], [10, 50], [33, 167]]) { const x = K.s7Data(P, nA, nB); let m = [-.5, .5], v = [9, 9], r = x.map(() => [.5, .5]), e = K.s7Elbo(x, r, m, v), it = 0;
    for (; it < 100; it++) { r = K.s7R(x, m, v); const e1 = K.s7Elbo(x, r, m, v); ok(e1 >= e - 1e-9); const u = K.s7Mu(x, r); m = u.m; v = u.v; const e2 = K.s7Elbo(x, r, m, v); ok(e2 >= e1 - 1e-9); const d = e2 - e; e = e2; if (d < 1e-9) break; }
    let mu = [-.5, .5]; for (let t = 0; t < 200; t++) mu = K.s7EM(x, mu).mu;
    console.log(`S7 N=${nA}+${nB}: VI m=${m.map(a => a.toFixed(2))} sd=${v.map(a => Math.sqrt(a).toFixed(2))} (${it} its) | EM mu=${mu.map(a => a.toFixed(2))} | odds factor for A ${Math.exp(-(v[0] - v[1]) / 2).toFixed(2)}`); } }
console.log('kernel checks passed:', n);
