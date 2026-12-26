// A fixed-map, known-heading example. Display coordinates are the measurement
// units. Only the return position is fitted. The preceding path is illustrative.
(function(root) {
  "use strict";
  const landmarks = {m1:[121,257], m2:[61,189], m3:[72,118], m4:[216,39], m5:[365,109], m6:[285,156]};
  const za = [-55,8], zb = [-105,-130], sigma = 36;
  const subtract = (a,b) => [a[0]-b[0], a[1]-b[1]];
  const distance = (a,b) => Math.hypot(...subtract(a,b));
  // Conditioning on the unambiguous b measurement gives N(b, sigma² I)
  // under a flat translation prior. a, if genuine, has the same noise.
  const b = subtract(landmarks.m3,zb);
  const a = [landmarks.m1,landmarks.m2].map(m => subtract(m,za));
  const fits = [...a.map(p => p.map((x,i) => (x+b[i])/2)),b];
  const gaps = a.map(p => distance(p,b));
  const geom = gaps.map(d => Math.exp(-d*d/(4*sigma*sigma)));

  // Both landmarks are in view. Cancel one shared miss probability and
  // divide all scores by the peak predictive density 1/(4π sigma²).
  // s and 1−s are relative descriptor likelihoods. lambda is scaled to
  // the same units, including the clutter descriptor likelihood.
  function weights(pD,lambda,s) {
    const L = [pD*s*geom[0], pD*(1-s)*geom[1], (1-pD)*lambda];
    const total = L.reduce((x,y) => x+y,0);
    if(!(total>0)) throw new Error('No supported explanation');
    return {L,w:L.map(x=>x/total)};
  }
  const model = {landmarks,za,zb,sigma,distance,fits,gaps,geom,weights};
  if(typeof module==='object' && module.exports) module.exports=model;
  else root.AssociationExample=model;
})(globalThis);
