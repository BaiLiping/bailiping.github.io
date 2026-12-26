import test from 'node:test';
import assert from 'node:assert/strict';
import {
  cornerReference, corridorReference, corridorFraction,
  rConstructSingle, rConstructDouble, rConstructTriple,
} from '../3dgs/geometry.mjs';
import {compare, lmStep, inspectGraph, WIDTH, HEIGHT} from '../splatting-graph-slam/model.mjs';

const near=(x,y,tol=1e-8)=>assert.ok(Math.abs(x-y)<tol,`${x} differs from ${y}`);
function paths(scene,heading,fraction) {
  const first=rConstructSingle(scene,heading,fraction);
  const second=rConstructDouble(scene,first,heading);
  const third=rConstructTriple(scene,first,second,heading);
  return [first,second,third];
}
test('all paths close at a common receiver and spend the measured path length',()=>{
  for (const [scene,fraction] of [[cornerReference,.5],[corridorReference,corridorFraction]]) {
    const solutions=paths(scene,0,fraction);
    for (const [i,path] of solutions.entries()) {
      assert.ok(path.valid);
      near(path.U.x,scene.U.x);
      near(path.U.y,scene.U.y);
      const points=[scene.B,path.first,path.second,path.P,path.U].filter(Boolean);
      assert.equal(points.length,i+3);
      let length=0;
      for(let j=1;j<points.length;j++) length+=Math.hypot(points[j].x-points[j-1].x,points[j].y-points[j-1].y);
      near(length,scene.measures[i].L);
    }
  }
});
test('a shifted corridor satisfies paths R and RL but fails RLR on the shared wall',()=>{
  for (const fraction of [.36,.49,.5,.55,.72]) {
    const [first,second,third]=paths(corridorReference,0,fraction);
    assert.ok(first.valid && second.valid);
    near(first.U.x,second.U.x);
    assert.equal(third.valid,false);
    assert.match(third.reason,/right wall/);
  }
  assert.equal(paths(corridorReference,.1,corridorFraction)[2].valid,false);
  assert.ok(paths(cornerReference,.1,.4)[2].valid);
});
test('the RGB residual and one-dimensional Jacobian describe the displayed pixels',()=>{
  const buffers=Object.fromEntries(['observed','rendered','error'].map(name=>[name,new Uint8ClampedArray(WIDTH*HEIGHT*4)]));
  near(compare(0,buffers).mse,0);
  assert.deepEqual(buffers.observed,buffers.rendered);
  for (const x of [-18.25,-3.6,.25,11.3]) {
    const eps=1e-4;
    const derivative=(compare(x+eps).mse-compare(x-eps).mse)/(2*eps);
    near(derivative,2*compare(x).Jtr/(3*WIDTH*HEIGHT),1e-9);
  }
});
test('damped RGB steps reduce error from both ends of the control and leave a match alone',()=>{
  for(const start of [-30,-18,-.2,3,18,30]) {
    let x=start;
    for(let i=0;i<8;i++) {
      const next=lmStep(x);
      assert.ok(compare(next).mse<=compare(x).mse);
      x=next;
    }
    assert.ok(Math.abs(x)<.001);
  }
  assert.equal(lmStep(0),0);
});
test('scalar graph marginals distinguish an anchored endpoint from a fully anchored graph',()=>{
  assert.equal(inspectGraph({}).sigma,null);
  near(inspectGraph({odom:true}).sigma,Math.sqrt(1+5*16));
  near(inspectGraph({splat:true}).sigma,3);
  near(inspectGraph({imu:true}).sigma,Math.sqrt(1+2*36));
  const closure=inspectGraph({loop:true});
  assert.equal(closure.anchored.length,2);
  near(closure.sigma,Math.sqrt(1+4));
  near(inspectGraph({odom:true,loop:true}).sigma,Math.sqrt(1+1/(1/80+1/4)));
  for (let mask=0;mask<16;mask++) {
    const [odom,splat,imu,loop]=[1,2,4,8].map(bit=>!!(mask&bit));
    const graph=inspectGraph({odom,splat,imu,loop});
    assert.equal(graph.count,1+5*odom+3*splat+2*imu+loop);
    assert.equal(graph.anchored.length===6,odom);
    assert.equal(graph.sigma===null,mask===0);
    if(mask>0) assert.ok(graph.sigma>0 && graph.sigma<=9+1e-10);
  }
});
