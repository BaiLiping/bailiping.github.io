import fs from 'node:fs';
const moduleAt = path => import('data:text/javascript;base64,'+fs.readFileSync(new URL(path,import.meta.url)).toString('base64'));
const { Vector3, Mesh, MathUtils } = await moduleAt('../vendor/three-r170.js');
const { doorHinges } = await moduleAt('../hinges.js');
import assert from 'node:assert/strict';
const raw=fs.readFileSync(new URL('../cc850.glb',import.meta.url));
const json=JSON.parse(raw.subarray(20,20+raw.readUInt32LE(12)).toString());
const nodes={},rest=new Map();
for(const n of json.nodes){
 if(!n.name?.startsWith('Pivot_'))continue;
 const joint=new Mesh();
 nodes[n.name]=joint;
 rest.set(joint,new Vector3().fromArray(n.translation??[0,0,0]));
}
const step=doorHinges({Vector3,MathUtils},nodes,rest);
for(const [name,s] of [['L',-1],['R',1]]){
 const door=nodes['Pivot_Door_'+name];
 const c=nodes['Pivot_Hinge_Carrier_'+name];
 const a=nodes['Pivot_Hinge_Crank_'+name];
 const b=nodes['Pivot_Hinge_Follower_'+name];
 const arm=rest.get(c).clone().sub(rest.get(a));
 const spread=rest.get(b).clone().sub(rest.get(a));
 const bearing=rest.get(c).clone().sub(rest.get(door));
 let err=0;
 for(let i=0;i<=200;i++){
  for(const [joint,home] of rest)joint.position.copy(home);
  step(s,i/200,0);
  // Pin ends expressed in body coordinates after applying each rigid transform.
  const linkEnd=arm.clone().applyQuaternion(a.quaternion).add(a.position);
  const followerEnd=arm.clone().applyQuaternion(b.quaternion).add(b.position);
  const doorEnd=bearing.clone().applyAxisAngle(new Vector3(0,0,1),door.rotation.z).add(door.position);
  err=Math.max(err,c.position.distanceTo(linkEnd),c.position.clone().add(spread).distanceTo(followerEnd),doorEnd.distanceTo(c.position));
 }
 const displacement=c.position.clone().sub(rest.get(c)).multiplyScalar(18);
 console.log(name, '201 samples, maximum pin error (mm)',err*18,'travel (mm)',displacement.toArray());
 assert.ok(err*18 < .001);
 assert.ok(displacement.distanceTo(new Vector3(210,73,320*s))<.01);
}

// Both sides are packed into each rigid mesh. Verify the endpoints and
// overlap independently of the rotation computed by the display code.
const { rearLifts } = await moduleAt('../hinges.js');
const lid=nodes.Pivot_Rear_Clam;
lid.position.copy(rest.get(lid));
const members=json.nodes.filter(n=>/^Rear_Lift_(Cylinder|Shaft)/.test(n.name)).map(n=>{
  const part=new Mesh();
  part.name=n.name;
  return part;
});
assert.ok(members.some(m=>m.name.includes('Cylinder')) && members.some(m=>m.name.includes('Shaft')));
const lift=rearLifts({Vector3, MathUtils},nodes,members);
let pinError=0, minimumOverlap=Infinity;
for(const sign of [-1,1]){
  const lower=new Vector3(-936,642,sign*596).divideScalar(18);
  const upper=new Vector3(-1307,772,sign*596).divideScalar(18);
  for(let i=0;i<=200;i++){
    lid.rotation.z=-.625*i/200;
    lift(lid.rotation.z,0);
    const target=upper.clone().sub(lid.position).applyQuaternion(lid.quaternion).add(lid.position);
    const direction=target.clone().sub(lower).normalize();
    const length=target.distanceTo(lower)*18;
    minimumOverlap=Math.min(minimumOverlap, 355+326-length);
    assert.ok(length>326 && length<681);
    for(const part of members){
      const shaft=part.name.includes('Shaft');
      const p=shaft ? upper : lower;
      const end=p.clone().applyQuaternion(part.quaternion).add(part.position);
      const axis=upper.clone().sub(lower).normalize().applyQuaternion(part.quaternion);
      assert.ok(axis.distanceTo(direction)<1e-6);
      pinError=Math.max(pinError,end.distanceTo(shaft ? target : lower)*18);
    }
  }
}
assert.ok(pinError<.001);
console.log('Rear lifts, 201 positions per side, maximum pin error (mm)',pinError,'minimum overlap (mm)',minimumOverlap);
