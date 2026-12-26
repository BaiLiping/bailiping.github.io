const {test} = require('node:test');
const assert = require('node:assert/strict');
const {simulate, replay, image} = require('../live/wall-map/graph-model.js');
const bs = [1, .9, 3.15], trajectory = [[1.55,1.45,1.28],[2.95,1.48,1.34],[1.62,1.72,1.29]];
const walls = [11.7,8.8], a = [[0],[0,1],[0,1]], b = [null,[1,0],[0,1]];
const close = (u, v) => assert.ok(Math.abs(u-v) < 1e-9, u + ' != ' + v);
test('Unfolding the two known orthogonal planes gives one image in either order', () => {
  assert.deepEqual(image(bs, walls, [0,1]), image(bs, walls, [1,0]));
  image(bs, walls, [0,1]).forEach((v,k) => close(v,[22.4,16.7,3.15][k]));
});
test('Noiseless radio and odometry recover all active coordinates, even before revisit', () => {
  const frames = replay(bs, simulate(bs, trajectory, walls, a, b, 0));
  for (const [i, [predict,measure,connect,fit]] of frames.entries()) {
    assert.equal(predict.factors,measure.factors);
    assert.equal(connect.factors,fit.factors);
    assert.equal(predict.offsets.length,Math.min(i,2));
    close(fit.cost,0);
    fit.positions.forEach((p,j) => p.forEach((v,k) => close(v,trajectory[j][k])));
    fit.offsets.forEach((v,k) => close(v,walls[k]));
  }
});
test('Cost drops when solving the same noisy graph and the loop uses relative displacement', () => {
  const scans = simulate(bs, trajectory, walls, a, b);
  const frames = replay(bs, scans);
  for (const [,,connect,fit] of frames) assert.ok(fit.cost < connect.cost);
  const fit = frames.at(-1)[3], noLoop = replay(bs, scans, false).at(-1)[3];
  assert.equal(fit.factors, noLoop.factors+1);
  const err = x => Math.hypot(...x.positions.at(-1).map((v,k) => v - x.positions[0][k] - scans.at(-1).loop.z[k]));
  assert.ok(err(fit) < err(noLoop));
  assert.notDeepEqual(fit.positions[0],fit.positions.at(-1));
  assert.deepEqual(frames, replay(bs, simulate(bs, trajectory, walls, a, b)));
});

// Validate the published twelve-scan fixture independently of the renderer.
// The two mirror operations commute algebraically, while the path order
// determines whether both intersections are on the physical segments.
test('Every demonstrated route hits the correct finite wall in forward order', () => {
  const source = require('node:fs').readFileSync(require.resolve('../live/wall-map/app.js'),'utf8');
  const {runInNewContext} = require('node:vm');
  const fixture = runInNewContext(source.slice(source.indexOf('var BS ='), source.indexOf('var state =')) +
    '({ BS,TRAJECTORY,SURFACES,OBSERVATIONS,DOUBLE_OBSERVATIONS })');
  const {BS,TRAJECTORY,SURFACES,OBSERVATIONS,DOUBLE_OBSERVATIONS} = fixture;
  const offsets = SURFACES.map((s,i)=>s.center[i]);
  assert.equal(TRAJECTORY.length,12);
  for(const [i,p] of TRAJECTORY.entries()){
    const orders = OBSERVATIONS[i].map(j=>[j]);
    if (DOUBLE_OBSERVATIONS[i]) orders.push(DOUBLE_OBSERVATIONS[i]);
    for (const order of orders) {
      let next = p;
      for(let j=order.length-1;j>=0;j--){
        const k=order[j], wall=SURFACES[k], target=image(BS,offsets,order.slice(0,j+1));
        const f=(offsets[k]-next[k])/(target[k]-next[k]);
        assert.ok(f>0 && f<1);
        const point=next.map((v,l)=>v+f*(target[l]-v));
        assert.ok(Math.abs(point[1-k]-wall.center[1-k])<=wall.hu);
        assert.ok(Math.abs(point[2]-wall.center[2])<=wall.hv);
        next=point;
      }
    }
  }
  const scans=simulate(BS,TRAJECTORY,offsets,OBSERVATIONS,DOUBLE_OBSERVATIONS);
  const frames=replay(BS,scans);
  for(const [predict,measure,connect,fit] of frames){
    assert.equal(predict.factors,measure.factors);
    assert.ok(connect.cost>fit.cost);
    assert.ok(fit.positions.flat().every(Number.isFinite));
    assert.ok(fit.offsets.every(Number.isFinite));
  }
  assert.equal(frames.at(-1)[3].factors,53);
  assert.equal(replay(BS,scans,false).at(-1)[3].factors,52);
});
