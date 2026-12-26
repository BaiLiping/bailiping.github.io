/* A linear, fixed-association radio map. A and B have known normals along
   x and y. With clock and attitude calibrated, a path supplies an estimate
   of its unfolded vector L u (receiver toward its last image source). */
const WallGraph = (() => {
  "use strict";
  const delta = (a, b) => a.map((v, k) => v - b[k]);
  const plus = (a, b) => a.map((v, k) => v + b[k]);
  const axes = [0, 1, 2];

  function image(bs, offsets, order) {
    const point = bs.slice();
    for (const axis of order) point[axis] = 2 * offsets[axis] - point[axis];
    return point;
  }

  // This is the only function with access to the true positions and offsets.
  // Standard deviations are in metres per Cartesian coordinate. The noise
  // is applied to the vector, not independently to range and bearing.
  function simulate(bs, trajectory, offsets, singles, doubles, noiseScale = 1) {
    let seed = 41;
    const random = () => ((seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) + 0.5) / 4294967296;
    const noisy = (p, sigma) => p.map(v => v + noiseScale * sigma *
      Math.sqrt(-2 * Math.log(random())) * Math.cos(2 * Math.PI * random()));
    return trajectory.map((p, i) => {
      const odometry = i ? { z: noisy(delta(p, trajectory[i - 1]), .13), sigma: .13 } :
        { z: noisy(p, .04), sigma: .04 };
      const orders = [[], ...singles[i].map(a => [a])];
      if (doubles[i]) orders.push(doubles[i]);
      const radio = orders.map(order => {
        const sigma = [.26, .32, .40][order.length];
        return { order, z: noisy(delta(image(bs, offsets, order), p), sigma), sigma };
      });
      const loop = i === trajectory.length - 1 ?
        { z: noisy(delta(p, trajectory[0]), .03), sigma: .03 } : null;
      return { odometry, radio, loop };
    });
  }

  // Small positive-definite system. Each position is anchored by the prior
  // and odometry, and each introduced offset has a single-bounce observation.
  function solve(rows, n) {
    const h = Array.from({length: n}, () => Array(n + 1).fill(0));
    for (const {terms, z, sigma} of rows) {
      for (const [i, a] of terms) {
        const w = a / sigma ** 2;
        for (const [j, b] of terms) h[i][j] += w * b;
        h[i][n] += w * z;
      }
    }
    for (let k = 0; k < n; k++) {
      if (!(h[k][k] > 1e-10)) throw new Error('Unconstrained graph coordinate');
      for (let i = k + 1; i < n; i++) {
        const ratio = h[i][k] / h[k][k];
        for (let j = k; j <= n; j++) h[i][j] -= ratio * h[k][j];
      }
    }
    const x = Array(n);
    for (let i = n - 1; i >= 0; i--) {
      let rhs = h[i][n];
      for (let j = i + 1; j < n; j++) rhs -= h[i][j] * x[j];
      x[i] = rhs / h[i][i];
    }
    return x;
  }

  // x_t + z_t = image(BS). For a reflected coordinate the observation
  // equation is x_t - 2d = -BS - z_t. Others are simply x_t = BS - z_t.
  // The two perpendicular mirrors commute. Their physical order still
  // matters for the ray intersections in the drawing.
  function replay(bs, scans, includeLoop = true) {
    const frames = [], rows = axes.map(() => []);
    let positions = [], offsets = [], factors = 0;
    for (const [t, scan] of scans.entries()) {
      function motion({z, sigma}, from) {
        factors++;
        axes.forEach(k => rows[k].push({
          terms: from < 0 ? [[t, 1]] : [[t, 1], [from, -1]], z: z[k], sigma
        }));
      }
      function snapshot() {
        let cost = 0;
        rows.forEach((group, k) => {
          for (const {terms, z, sigma} of group) {
            const residual = terms.reduce((r, [i, a]) =>
              r + a * (i === 'wall' ? offsets[k] : positions[i][k]), -z);
            cost += (residual / sigma) ** 2;
          }
        });
        return {cost, factors, positions: positions.slice(), offsets: offsets.slice()};
      }
      motion(scan.odometry, t - 1);
      positions.push(t ? plus(positions[t - 1], scan.odometry.z) : scan.odometry.z.slice());
      const predicted = snapshot();
      for (const {order, z, sigma} of scan.radio) {
        factors++;
        axes.forEach(k => {
          const reflected = order.includes(k);
          if (reflected && offsets[k] == null) {
            offsets[k] = (positions[t][k] + z[k] + bs[k]) / 2;
          }
          rows[k].push({
            terms: reflected ? [[t, 1], ['wall', -2]] : [[t, 1]],
            z: (reflected ? -bs[k] : bs[k]) - z[k], sigma
          });
        });
      }
      if (includeLoop && scan.loop) motion(scan.loop, 0);
      const connected = snapshot();
      // The three Cartesian blocks are independent. Solve the growing system
      // at each scan, including earlier poses and shared wall coordinates.
      const fit = rows.map((group, k) => solve(group.map(row => ({
        ...row, terms: row.terms.map(([i, a]) => [i === 'wall' ? t + 1 : i, a])
      })), t + 1 + Number(offsets[k] != null)));
      positions = positions.map((_, i) => fit.map(x => x[i]));
      offsets = offsets.map((_, k) => fit[k][t + 1]);
      frames.push([predicted, predicted, connected, snapshot()]);
    }
    return frames;
  }
  return {image, simulate, replay};
})();
if (typeof module !== 'undefined') module.exports = WallGraph;
