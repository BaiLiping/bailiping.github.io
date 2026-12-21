/** Check speed continuity and shaft positions on the delivered CCGT1 GLB. */
import fs from 'node:fs';
import assert from 'node:assert/strict';
import {teeth, gearing, driveGroup} from '../drive.js';
const raw=fs.readFileSync(new URL('../ccgt1.glb',import.meta.url));
const data=JSON.parse(raw.subarray(20,20+raw.readUInt32LE(12)).toString());
const meshes=data.nodes.filter(o=>o.name?.startsWith('LST_') && o.mesh!==undefined);
const find=n=>meshes.find(o=>o.name.startsWith('LST_'+n));
const check=(x,y)=>assert.ok(Math.abs(x-y)<1e-8, x+' differs from '+y);
const moving=meshes.filter(o=>driveGroup(o.name));
assert.ok(find('Case_') && find('Final_Pinion_20T') && find('Differential_Crown_69T'));
assert.equal(meshes.filter(o=>o.name.includes('_Clutch_basket')).length,7);
for (const [k,[a,b]] of Object.entries(teeth)) {
  assert.ok(find(k+'_Drive_Helical_'+a+'T'));
  assert.ok(find(k+'_Driven_Helical_'+b+'T'));
}
assert.ok(find('1D_Idler_Helical_21T'));
for (const node of moving) {
  const part=driveGroup(node.name);
  const shaft=part.startsWith('1') ?
    part.endsWith('Drive')?'Input':part.endsWith('Idler')?'Reverse':'Intermediate' :
    part.startsWith('2') ? part.endsWith('Drive')?'Intermediate':'Output' :
    part==='Final'?'Output':part;
  const ref=find(shaft==='Differential'?'Differential_Crown':shaft+'_Hollow_shaft');
  assert.ok(ref?.translation && node.translation, node.name);
  const fixed=shaft==='Differential'?[0,1]:[1,2];
  for(const k of fixed) assert.ok(Math.abs(ref.translation[k]-node.translation[k])<.0001,node.name);
}
let prior=Infinity;
for(const n of [1,2,3,4,5,6,7,8,9,'R']) {
  const {first,second,ratio,rates:r}=gearing(n);
  for(const obj of moving) assert.ok(Number.isFinite(r[driveGroup(obj.name)]),obj.name);
  check(r[first+'_Drive'],1);
  check(r[first+'_Driven'],r.Intermediate);
  check(r[second+'_Drive'],r.Intermediate);
  check(r[second+'_Driven'],r.Output);
  for(const [k,[a,b]] of Object.entries(teeth)) {
    const lhs=r[k+'_Drive']*a, rhs=r[k+'_Driven']*b;
    if(k==='1D') {check(lhs,-21*r['1D_Idler']);check(lhs,rhs);}
    else check(lhs,-rhs);
  }
  check(20*r.Final,-69*r.Differential);
  assert.equal(Math.sign(r.Output),n==='R'?-1:1);
  if(n!=='R') {assert.ok(ratio<prior);prior=ratio;}
  console.log(n,first,second,ratio.toFixed(5));
}
console.log(moving.length,'rotating pieces, seven clutch packs, all gear paths passed');
