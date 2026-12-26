import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {balance, belief, compareFits, mass, PEAK, probe, recovery} from '../score-kalman-filter/live/experiments.mjs';
import {DEFAULTS, gaussianObservationUpdate, referenceDensity, score} from '../score-kalman-filter/live/model.mjs';
import {track} from '../score-kalman-filter/live/track.mjs';
import {labs} from '../score-kalman-filter/live/labs.mjs';
import {deck, inlineLiveMap} from '../score-kalman-filter/bento-deck.mjs';

const close=(a,b,tol=1e-9)=>assert.ok(Math.abs(a-b)<tol,`${a} differs from ${b}`);
const read=name=>readFileSync(new URL('../score-kalman-filter/'+name,import.meta.url),'utf8');

test('slide generation preserves the walkthrough, lab pairs and navigation',()=>{
  const slides=deck.slides;
  const ids=new Set(slides.map(s=>s.id));
  const html=read('index.html');
  assert.deepEqual(JSON.parse(read('deck.json')),deck);
  assert.deepEqual(JSON.parse(read('live-demos.json')),inlineLiveMap);
  assert.deepEqual(JSON.parse(html.match(/id="bento-doc">([\s\S]*?)<\/script>/)[1]).slides.map(s=>s.id),slides.map(s=>s.id));
  assert.equal(inlineLiveMap.length,8);
  assert.match(slides[0].elements.find(e=>e.id==='counts').html,new RegExp(slides.length+' SLIDES · 8 LIVE LABS'));
  for(const s of slides) for(const e of s.elements){
    if(e.link&&!e.link.includes(':')) assert(ids.has(e.link));
    if(e.type==='text') assert(!e.html.includes('<table'));
  }
  for(const {slide,slideIndex,introSlide,source} of inlineLiveMap){
    const key=source.split('=')[1];
    assert.equal(slides[slideIndex-1].id,introSlide);
    assert.equal(slides[slideIndex].id,slide);
    assert.equal(slides[slideIndex].lessonTitle,labs[key].title);
    assert.equal(slides[slideIndex-1].lessonTitle,labs[key].title);
    assert.equal(slides[slideIndex].elements.find(e=>e.id==='fallback').src,'./fallback/'+key+'.png');
  }
});

test('both door distributions share two moments but assign different probabilities',()=>{
  const s=belief({...DEFAULTS,c:0,z:1.1,R:.7});
  close(s.m[1],0);
  close(s.m[2],1.5426152462);
  close(mass(s.density,-.4,.4),.103,.0005);
  close(mass(s.gaussian,-.4,.4),.253,.0005);
  close(mass(x=>referenceDensity(s.posterior,x),0,s.posterior.radius),.929,.0005);
});

test('the score is the relative density slope and distinguishes peaks from valleys locally',()=>{
  for(const x of [-PEAK,0,.7,PEAK]){
    const log=y=>Math.log(5*probe(y).density);
    close((log(x+1e-5)-log(x-1e-5))/2e-5,probe(x).slope);
  }
  close(probe(PEAK).slope,0); close(probe(0).slope,0);
  assert(probe(.1).slope>0 && probe(PEAK+.1).slope<0);
});

test('moments fit the quartic, supply the two withheld powers and add one sensor score',()=>{
  for(const c of [-1,0,.25,1]){
    const {m,fit,closure,lambda,posterior}=belief({...DEFAULTS,c,z:1.1,R:.45});
    fit.lambda.forEach((value,i)=>close(value,lambda[i]));
    for(const k of [7,8])close(closure.moments[k],m[k]);
    for(const x of [-1,0,1.3])close(score(posterior.lambda,x),score(lambda,x)+(1.1-x)/.45);
  }
});

test('posterior mean agrees with Kalman gain and illustrates Appendix D truncation error',()=>{
  for(const R of [.1,.5,2.5]){
    const state=balance(1.2,R);
    close(state.mean,.5+2/(2+R)*.7);
    close(state.posterior(state.mean),0);
    close(state.variance,2*R/(2+R));
  }
  const {mean,second,truncated}=recovery(1);
  close(mean,.5); close(truncated,-.2);
  close(2*second-truncated,1); close(-second,2*truncated);
});

test('the nonlinear recursion matches the Python SKF and leaves a missed scan uncorrected',()=>{
  // PolynomialMotion, order 3, full recovery, dt 0.35. Python uses adaptive DOP853.
  const steps=track(), skipped=track(true);
  const expected=[-.6521057053,-.4408875354,-.2618208437,.0820989017,.1756544394,.3838010306,.5530729433,.6424809891];
  steps.forEach(({state,start,z,forecast,posterior},i)=>{
    close(state[1],expected[i]);
    assert(state[2]>0);
    if(i)assert.deepEqual(start,steps[i-1].state);
    close(posterior(.4)-forecast(.4),(z-.4)/.09);
  });
  assert.deepEqual(skipped[3].state,steps[3].pred);
  assert(skipped[3].state[2]>steps[3].state[2]);
  close(steps.at(-1).state[2],.0243618368354);
});

test('both fitted systems solve accurately, but only the quartic matches the reference score',()=>{
  close(compareFits(belief(),2).rms,1.7974243378);
  assert.throws(()=>compareFits(belief(),3),RangeError);
  for(const a of [.15,.35,.8])for(const b of [-2,-1.3,2])for(const c of [-1,0,1]){
    const ref=belief({...DEFAULTS,a,b,c});
    for(const degree of [2,4]){
      const {coefficients,rms,maxResidual}=compareFits(ref,degree);
      const integral=mass(x=>ref.density(x)*(score(coefficients,x)-score(ref.lambda,x))**2,-ref.prior.radius,ref.prior.radius);
      close(rms,Math.sqrt(integral),1e-8);
      close(maxResidual,0,1e-9);
      if(degree===4)close(rms,0,1e-9);
      else assert.ok(rms>0);
    }
  }
});

test('printed checkpoints follow the lab controls',()=>{
  close(balance(1.2,.1).mean,1.17,.005);
  close(balance(1.2,2.5).mean,.81,.005);
  for (const [R,expected] of [[.7,.960],[2.5,.753]]) {
    const {posterior:p}=belief({...DEFAULTS,z:1.35,R});
    close(mass(x=>referenceDensity(p,x),0,p.radius),expected,.0005);
  }
  close(belief().closure.moments[8],31.27,.005);
  for(const z of [-2,-1,0,.7,1,2]){
    const result=recovery(z);
    close(result.residual,0);
    close(result.constantResidual,2*Math.abs(result.truncated-result.mean));
  }
  close(recovery(1).constantResidual,1.4);
  close(track()[3].state[2],.0297,.00005);
  close(track(true)[3].state[2],.0476,.00005);
  for(const R of [0,-1,Infinity,NaN])assert.throws(()=>gaussianObservationUpdate([0,1,0,0],1,R));
});
