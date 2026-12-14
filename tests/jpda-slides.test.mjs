import {test} from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {readDocument,authoringDocument} from '../scripts/authoring-build.mjs';
import {labs,initialState,experiment,contributes,horizontalDensity} from '../jpda-slides/live/model.mjs';
import {deck,inlineLiveMap} from '../jpda-slides/deck.mjs';

const close = (x,y,tol=1e-10) => assert.ok(Math.abs(x-y)<tol,`${x} ≠ ${y}`);
const solve = (id,example) => experiment(id,initialState(id,example));

test('the published deck keeps every lab next to its introduction and all contents links current',()=>{
  const html=readFileSync(new URL('../jpda-slides/index.html',import.meta.url),'utf8');
  const doc=readDocument(html);
  assert.deepEqual(doc,authoringDocument(deck,new URL('../jpda-slides/build.mjs',import.meta.url)));
  const ids=doc.slides.map(s=>s.id);
  const map=JSON.parse(html.match(/id="bento-inline-live-map">([\s\S]*?)<\/script>/)[1]);
  assert.equal(map.length,Object.keys(labs).length);
  assert.equal(inlineLiveMap.length,map.length);
  for (const {slideIndex,slide,introSlide,source} of map) {
    assert.equal(ids[slideIndex-1],introSlide);
    assert.equal(ids[slideIndex],slide);
    assert.ok(labs[source.split('=')[1]]);
    assert.ok(doc.slides.find(s=>s.id==='contents').elements.some(e=>e.link===introSlide));
  }
  for(const s of doc.slides) for(const e of s.elements) {
    if (/^(topic|route)-\d+$/.test(e.id)) assert.equal(parseInt(e.html,10),ids.indexOf(e.link)+1);
  }
});

test('one return gives the analytic probabilities and weighted Kalman correction',()=>{
  const r=solve('shared');
  const variance=1.21+0.65**2;
  const likelihood=0.90*Math.exp(-(1+0.25**2)/(2*variance))/(2*Math.PI*variance*0.020);
  const beta=likelihood/(0.10+2*likelihood);
  close(r.beta[0][1],beta);
  close(r.beta[1][1],beta);
  close(r.independent[0][1],likelihood/(0.10+likelihood));
  close(r.clutter[0],1-2*beta);
  close(r.updates[0].mean[0],-1+1.21/variance*beta);
  close(r.updates[0].mean[1],0.25*1.21/variance*beta);
  assert.ok(solve('shared','Near A').beta[0][1]>0.75);
  assert.ok(solve('shared','Far away').clutter[0]>0.65);
});

test('each selectable cell sums exactly its highlighted assignments',()=>{
  for (const example of [undefined,...labs.events.presets]) {
    const r=solve('events',example);
    assert.equal(r.events.length,7);
    for(let t=0;t<=2;t++) for(let j=t===2?1:0;j<=2;j++) {
      const shown=r.events.filter(e=>contributes(e.assignment,t,j));
      assert.equal(shown.length,t===2||j===0?3:2);
      close(shown.reduce((sum,e)=>sum+e.probability,0),t===2?r.clutter[j-1]:r.beta[t][j]);
    }
  }
  const tied=solve('events','Coincident tracks');
  tied.beta[0].forEach((p,j)=>close(p,tied.beta[1][j]));
});

test('the mixture and its Gaussian agree in mass, mean and variance, even with separate peaks',()=>{
  for (const example of [undefined,...labs.mixture.presets]) {
    const r=solve('mixture',example), u=r.updates[0];
    assert.equal(r.events.length,13);
    const step=0.005, integrals={mixture:[0,0,0],gaussian:[0,0,0]};
    for (let k=-3000;k<=3000;k++) {
      const x=k*step, values=horizontalDensity(r,x);
      for(const key of Object.keys(integrals)) {
        const mass=values[key]*step;
        integrals[key][0]+=mass;
        integrals[key][1]+=x*mass;
        integrals[key][2]+=(x-u.mean[0])**2*mass;
      }
    }
    for (const [mass,mean,variance] of Object.values(integrals)) {
      close(mass,1);
      close(mean,u.mean[0]);
      close(variance,u.cov[0][0]);
      close(variance,u.base[0][0]+u.spread[0][0]);
    }
    if (example==='Split peaks') {
      const middle=horizontalDensity(r,0), side=horizontalDensity(r,1.43);
      assert.ok(side.mixture>middle.mixture && side.gaussian<middle.gaussian);
    }
  }
});

test('all slider corners yield finite, normalized probabilities and valid variances',()=>{
  for(const demo of Object.keys(labs)) {
    const limits=demo==='shared'
      ? {x:[-4.5,4.5],y:[-1.9,1.9],pd:[0.1,0.99],lambda:[0.005,0.3]}
      : {separation:[0,5],gap:[0,5],sigma:[0.2,1.5]};
    const corners=Object.entries(limits).reduce((states,[key,ends])=>
      states.flatMap(s=>ends.map(value=>({...s,[key]:value}))),[initialState(demo)]);
    for (const state of corners) {
      const r=experiment(demo,state);
      close(r.events.reduce((sum,e)=>sum+e.probability,0),1);
      for(const row of r.beta) close(row.reduce((a,b)=>a+b),1);
      r.clutter.forEach((v,j)=>close(v+r.beta[0][j+1]+r.beta[1][j+1],1));
      for(const u of r.updates) assert.ok(Number.isFinite(u.cov[0][0]) && u.cov[0][0]>0);
    }
  }
});
