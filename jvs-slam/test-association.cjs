const {test}=require('node:test');
const assert=require('node:assert/strict');
const {landmarks,za,zb,sigma,fits,geom,weights,distance}=require('./association.js');
const near=(x,y)=>assert.ok(Math.abs(x-y)<1e-10);
const predict=(p,z)=>p.map((x,i)=>x+z[i]);
test('two translation fits minimize reprojection SSE, clutter uses only b',()=>{
  [landmarks.m1,landmarks.m2].forEach((m,k)=>{
    const error=p=>distance(predict(p,za),m)**2+distance(predict(p,zb),landmarks.m3)**2;
    const p=fits[k];
    near(Math.exp(-error(p)/(2*sigma**2)),geom[k]);
    for(const delta of [-1,1]) for(const i of [0,1]){
      const q=p.slice();q[i]+=delta;
      near(error(q)-error(p),2);
    }
  });
  assert.deepEqual(predict(fits[2],zb),landmarks.m3);
});
test('all three associations can lead and zero clutter rules out a false alarm',()=>{
  for(const [k,v] of [[.86,.32,.78],[.86,.32,0],[.5,1,.5]].entries()){
    const {w}=weights(...v);
    near(w.reduce((a,b)=>a+b),1);
    assert.equal(w.indexOf(Math.max(...w)),k);
  }
  assert.equal(weights(.5,0,.4).w[2],0);
  assert.equal(weights(1,1,.4).w[2],0);
});
