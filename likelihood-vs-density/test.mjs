import test from 'node:test';import assert from 'node:assert/strict';
import {normal,binomial,betaPdf,coin,integrate,gaussianUpdate,betaBinomial,sensorComparison} from './math.mjs';
import {deck,inlineLiveMap} from './bento-deck.mjs';
const near=(a,b,t=1e-8)=>assert.ok(Math.abs(a-b)<t,`${a} != ${b}`);
test('binomial PMFs sum to one, including endpoint parameters',()=>{for(const n of [1,2,10,30])for(const t of [0,.2,.5,.8,1])near(Array.from({length:n+1},(_,k)=>binomial(n,k,t)).reduce((a,b)=>a+b,0),1);});
test('binomial likelihood area is 1/(n+1), including all-heads/tails cases',()=>{for(const n of [1,2,10,30])for(const k of [0,Math.floor(n/2),n])near(integrate(t=>binomial(n,k,t),0,1,12000),1/(n+1),2e-8);});
test('coin table and likelihood-ratio examples',()=>{near(binomial(2,2,.2),.04);near(binomial(2,2,.5),.25);near(binomial(2,2,.8),.64);near(binomial(10,7,.7)/binomial(10,7,.5),2.2769316864);});
test('Beta priors and posteriors normalize on the UI parameter range',()=>{for(const [a,b]of [[1,1],[8,4],[17,13],[42,12],[12,42]])near(integrate(t=>betaPdf(t,a,b),0,1,12000),1,1e-7);});
test('Bayes normalization reconstructs the Beta posterior',()=>{for(const [n,k,a,b]of [[10,7,1,1],[10,7,10,10],[30,0,12,12],[30,30,1,1]]){const c=coin(n,k,a,b),f=t=>binomial(n,k,t)*betaPdf(t,a,b),z=integrate(f,0,1,24000);for(const t of [.1,.4,.7])near(f(t)/z,betaPdf(t,c.alpha,c.beta),2e-5);}});
test('Gaussian gain changes likelihood area but not sampling-density area',()=>{for(const b of [.5,1,2,3]){near(integrate(y=>normal(y,b,.7),b-7,b+7),1);near(integrate(t=>normal(1.5,b*t,.7),1.5/b-7/b,1.5/b+7/b),1/b);}});
test('shared-prior Gaussian fusion counts the prior only once',()=>{const local=gaussianUpdate(0,1,2,1),correct=gaussianUpdate(local.mean,local.variance,2,1);near(correct.mean,4/3);near(correct.variance,1/3);near(1/(2/local.variance-1),correct.variance);});
test('invalid numerical inputs are rejected',()=>{assert.throws(()=>normal(0,0,0));assert.throws(()=>binomial(10,11,.5));assert.throws(()=>betaPdf(.5,0,1));assert.throws(()=>coin(0,0));});
test('deck structure, coordinates, named routes, and live-map indexes',()=>{assert.equal(deck.slides.length,25);assert.equal(inlineLiveMap.length,3);const ids=new Set(deck.slides.map(s=>s.id));assert.equal(ids.size,25);for(const s of deck.slides){assert.equal(new Set(s.elements.map(e=>e.id)).size,s.elements.length);for(const e of s.elements){assert.ok(e.x>=0&&e.y>=0&&e.x+e.w<=1280.01&&e.y+e.h<=720.01,`${s.id}/${e.id} outside canvas`);if(e.link&&!e.link.includes(':'))assert.ok(ids.has(e.link),e.link);}}for(const v of inlineLiveMap)assert.equal(deck.slides[v.slideIndex].id,v.slide);});
test('prior controls change evidence and posterior, with the same MLE',()=>{
  const flat=coin(10,7),strong=coin(10,7,10,10);
  near(flat.mean,2/3);near(strong.mean,17/30);near(strong.mle,flat.mle);
  for(const [a,b] of [[1,1],[10,10],[12,1],[1,12],[12,12]]) {
    for(const n of [1,10,30]) {
      const probs=Array.from({length:n+1},(_,k)=>betaBinomial(n,k,a,b));
      near(probs.reduce((x,y)=>x+y),1);
      if(a===b)near(probs[0],probs[n]);
      if(a===1&&b===1) near(probs[0],1/(n+1));
    }
  }
  near(betaBinomial(10,7,10,10),integrate(x=>betaPdf(x,10,10)*binomial(10,7,x),0,1));
});
test('matched sensor axes contain both markers and four widths on either side',()=>{
  for(const theta of [-3,1,3])for(const y of [-3,1.5,3])for(const b of [.5,1,2,3])for(const sd of [.3,.7,2]){
    const c=sensorComparison(theta,y,b,sd);
    near(c.height,normal(y,b*theta,sd));near(c.area,1/b);near(c.width*b,sd);
    assert.ok(c.span>=4*c.width&&c.span>=4*sd);
    assert.ok(Math.abs(y-c.mean)<=c.span&&Math.abs(theta-c.mle)<=c.span);
  }
  assert.throws(()=>sensorComparison(0,0,0,1));
});
test('lab headings, indices, geometry and experiment prompts match their introductions',()=>{
  for(const {slide,slideIndex,source,introSlide,title,bounds} of inlineLiveMap) {
    const intro=deck.slides[slideIndex-1],lab=deck.slides[slideIndex];
    assert.equal(intro.id,introSlide);assert.equal(lab.id,slide);
    assert.equal(intro.elements.find(e=>e.id==='heading').html,title);
    assert.equal(lab.elements.find(e=>e.id==='heading').html,title);
    assert.ok(source.endsWith({coin:'coin',gaussian:'gaussian',beta:'prior'}[introSlide]));
    for(const id of ['fallback','live-demo-mount']){
      const {x,y,w:width,h:height}=lab.elements.find(e=>e.id===id);
      assert.deepEqual({x,y,width,height},bounds);
    }
  }
});
