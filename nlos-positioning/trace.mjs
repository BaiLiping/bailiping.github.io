// Adapt NLOSInitializer's exported NumPy arrays to the interactive geometry.
import {cases} from './cases.mjs';
import {score, segments} from './model.mjs';

export const degrees = 180 / Math.PI;
export const seeds = cases.slice(1).map(run => run.seed);
function path([tau, azD, elD, azA, elA]) {
  return {tau, azD: azD*degrees, elD: elD*degrees, azA: azA*degrees, elA: elA*degrees};
}

export function loadCase(index) {
  const run = cases[index];
  const scene = {
    measurements: run.measurements.map(path),
    samples: run.samples.map(draw => draw.map(path)),
    noise: Number(index !== 0), seed: run.seed
  };
  const fit = run.estimate_heading_and_bias;
  const ue = run.estimate_ue;
  // Reconstruct closest points for drawing. Keep Python's actual optimizer,
  // receiver estimate and Monte Carlo map, including the full covariances.
  const best = {
    ...score(scene, fit.heading*degrees, fit.bias), cost: fit.cost,
    coarseAlpha: fit.coarse_heading*degrees, mean: ue.mean.slice(0,3),
    cov: ue.covariance.slice(0,3).map(row => row.slice(0,3))
  };
  const map = run.map_environment.mean.map((mean,i) => ({
    mean, cov: run.map_environment.covariance[i]
  }));
  return {scene, best, map, run};
}

// Steps 1–3 are trial-dependent. The search in step 4 always uses its own
// heading sweep and starting biases, independent of the sliders.
export function outcomes({scene, run, alpha, bias, trial}) {
  if (alpha === run.trial.heading*degrees && bias === run.trial.bias) return run;
  const lines = scene.samples.map((_,n) => segments(scene,alpha,bias,n));
  const pairs = lines.map((_,n) => trial.pairs.slice(10*n,10*(n+1)));
  return {
    ...run, trial: {heading: alpha/degrees, bias},
    build_segments: {
      start: lines.map(draw => draw.map(line => line.start)),
      end: lines.map(draw => draw.map(line => line.end))
    },
    compare_segments: {
      gaps: pairs.map(draw => draw.map(pair => pair.d)),
      midpoints: pairs.map(draw => draw.map(pair => pair.mid))
    },
    compute_error_metric: trial.cost
  };
}
