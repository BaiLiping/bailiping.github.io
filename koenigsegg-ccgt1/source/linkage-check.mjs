import fs from 'node:fs';
const moduleAt = path => import('data:text/javascript;base64,'+fs.readFileSync(new URL(path,import.meta.url)).toString('base64'));
const { Vector3, Mesh, MathUtils } = await moduleAt('../vendor/three-r170.js');
const { doorHinges } = await moduleAt('../hinges.js');
import assert from 'node:assert/strict';
const raw=fs.readFileSync(new URL('../ccgt1.glb',import.meta.url));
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
