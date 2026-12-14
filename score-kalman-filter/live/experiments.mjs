import {DEFAULTS, referenceQuadrature, quarticParameters, referenceDensity, score,
  fitScore, steinClosure, gaussianObservationUpdate} from './model.mjs';

const symmetric = quarticParameters({...DEFAULTS,c:0});
const ref = referenceQuadrature(symmetric);
export const PEAK = Math.sqrt(-DEFAULTS.b/(2*DEFAULTS.a));
export function probe(x) {
  const density = referenceDensity(ref,x);
  const slope = score(symmetric,x);
  return {density, slope, derivative:density*slope};
}

// Simpson integration is only a way to make and check the visible teaching data.
export function mass(density,lo,hi) {
  let total=density(lo)+density(hi);
  const step=(hi-lo)/512;
  for(let i=1;i<512;i++) total+=(i%2 ? 4:2)*density(lo+i*step);
  return total*step/3;
}
export function normal(mean,variance) {
  return x=>Math.exp(-((x-mean)**2)/(2*variance))/Math.sqrt(2*Math.PI*variance);
}
export function belief(state) {
  const lambda=quarticParameters(state);
  const prior=referenceQuadrature(lambda);
  const density=x=>referenceDensity(prior,x);
  const m=prior.moments;
  const variance=m[2]-m[1]**2;
  const gaussian=normal(m[1],variance);
  const fit=fitScore(m.slice(0,7));
  const closure=steinClosure(m.slice(0,7),fit.lambda);
  const fitted=referenceQuadrature(fit.lambda);
  const posterior=referenceQuadrature(gaussianObservationUpdate(fit.lambda,state.z,state.R));
  return {lambda,prior,density,m,variance,gaussian,fit,closure,fitted,posterior};
}
export function balance(z,R) {
  const prior=x=>(.5-x)/2, observation=x=>(z-x)/R;
  const variance=1/(.5+1/R);
  const mean=variance*(.25+z/R);
  return {mean,variance,prior,observation,posterior:x=>prior(x)+observation(x)};
}
export function recovery(z) {
  // With score z - 2x, the directional equations after setting m3=0 are
  // 2m2 - z m1 = 1 and -z m2 = 2m1. Compare to the analytic solution.
  const second=2/(4+z*z);
  return {mean:z/2,second,truncated:-z*second/2};
}
