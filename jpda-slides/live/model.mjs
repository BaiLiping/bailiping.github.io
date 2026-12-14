// All three experiments use the companion page's two-dimensional JPDA solver.
import {preset, solveScene} from '../../jpda/math.mjs';

export const labs = {
  shared: {
    title: 'One return can move both tracks.',
    prompt: 'Drag the black dot toward A, then into empty space. Which probability grows?',
    label: 'One return', plot: 'Measurement plane', presets: ['Near A', 'Far away']
  },
  events: {
    title: 'Several events can support the same match.',
    prompt: 'Select a marginal probability. The highlighted joint events add up to it.',
    label: 'Joint events', plot: 'Seven feasible events', presets: ['Separated', 'Coincident tracks']
  },
  mixture: {
    title: 'Uncertain matches add to the variance.',
    prompt: 'Choose Split peaks. Compare the two tallest peaks with the single Gaussian that has the same mean and variance.',
    label: 'State uncertainty', plot: 'Track A · horizontal position', presets: ['Split peaks', 'Separated']
  }
};

export function initialState(demo, example) {
  const base = preset(demo === 'shared' ? 'shared' : 'ambiguous');
  const [x,y] = base.measurements[0];
  const state = {x, y, pd: base.pd, lambda: base.lambda, sigma: base.sigma,
    separation: base.separation, gap: 2 * Math.abs(x), target: 0, outcome: 1};
  if (example === 'Near A') state.x = -1;
  if (example === 'Far away') Object.assign(state,{x: 4.4, y: 1.8});
  if (example === 'Separated') Object.assign(state,{separation: 4, gap: 4, sigma: 0.4});
  if (example === 'Coincident tracks') state.separation = 0;
  if (example === 'Split peaks') Object.assign(state,{separation: 0, gap: 3, sigma: 0.25});
  return state;
}

export function experiment(demo, state) {
  const {x,y,pd,lambda,separation,gap,sigma} = state;
  const measurements = demo === 'shared' ? [[x,y]] : [[-gap/2,0.4],[gap/2,-0.4]];
  if (demo === 'mixture') measurements.push([0,2.8]);
  return solveScene({measurements,pd,lambda,separation,sigma});
}

// The third row is the event that the selected measurement has no target.
export function contributes(assignment, target, outcome) {
  return target === assignment.length ? !assignment.includes(outcome) : assignment[target] === outcome;
}

// Marginalize y from each bivariate Gaussian, then mix using the JPDA weights.
// The x marginal of the moment-matched Gaussian has the same first two moments.
export function horizontalDensity(result, x) {
  const density = ({mean,cov}) =>
    Math.exp(-0.5 * (x-mean[0])**2 / cov[0][0]) / Math.sqrt(2*Math.PI*cov[0][0]);
  const track = result.updates[0];
  const mixture = track.branches.reduce((sum,b,j) => sum + result.beta[0][j]*density(b), 0);
  return {mixture, gaussian:density(track)};
}
