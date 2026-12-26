import {test} from 'node:test';
import assert from 'node:assert/strict';
import {existsSync} from 'node:fs';
import model from './live/model.js';
import {deck, inlineLiveMap} from './bento-deck.mjs';

const sigma = .72;
const near = (a,b) => assert.ok(Math.abs(a-b) < 1e-9, `${a} vs ${b}`);

test('EM closes the KL gap on E and preserves both ascent guarantees on M', () => {
  for (const separation of [1.2, 3.2, 5]) {
    const data = model.generateDataset({separation, sigma});
    for (const center of [-1.2, .45, 1.2]) {
      let params = model.initialParams(center);
      let q = model.uniformResponsibilities(data);
      for (let i=0; i<40; i++) {
        const old = model.elbo(data, params, sigma, q);
        const likelihood = model.logLikelihood(data, params, sigma);
        q = model.eStep(data, params, sigma);
        for (const [a,b] of q) near(a+b,1);
        const tight = model.elbo(data,params,sigma,q);
        near(tight,likelihood);
        assert.ok(tight >= old - 1e-9);
        params = model.mStep(data,q);
        near(params.weights[0]+params.weights[1],1);
        const refitted = model.elbo(data,params,sigma,q);
        assert.ok(refitted >= tight - 1e-9);
        assert.ok(model.logLikelihood(data,params,sigma) >= refitted - 1e-9);
      }
    }
  }
});

test('the E-step retains tiny probabilities and the M-step keeps component identity', () => {
  const data = [{x:4}, {x:-4}];
  const params = {means:[2,-2], weights:[.5,.5]};
  const q = model.eStep(data,params,sigma);
  assert.ok(q[0][1] > 0 && q[0][1] < 1e-10);
  const updated = model.mStep(data,q);
  assert.ok(updated.means[0] > updated.means[1]);
  near(model.elbo(data, params, sigma, q), model.logLikelihood(data, params, sigma));
  const single = {means:[1,0],weights:[1,0]};
  near(model.elbo(data,single,sigma,[[1,0],[1,0]]), model.logLikelihood(data,single,sigma));
});

test('the seeded experiment and its printable initial state agree', () => {
  const data = model.generateDataset();
  const params = model.initialParams();
  assert.equal(data.length,48);
  const [lab] = inlineLiveMap;
  const fallback = deck.slides[lab.slideIndex].elements.find(e=>e.id==='fallback');
  assert.ok(existsSync(new URL(fallback.src,import.meta.url)));
  const values = [model.logLikelihood(data,params,sigma),model.elbo(data,params,sigma,model.uniformResponsibilities(data))];
  for (const v of values) assert.ok(fallback.alt.includes(v.toFixed(2).replace('-', '−')));
  const ambiguous = separation => model.summarizeResponsibilities(
    model.eStep(model.generateDataset({separation}),params,sigma)
  ).ambiguous;
  assert.equal(ambiguous(3.2),5);
  assert.equal(ambiguous(1.2),12);
});
