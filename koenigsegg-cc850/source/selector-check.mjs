/** Exercise the same selector path planner as the viewer, in gate millimetres. */
import assert from 'node:assert/strict';
import fs from 'node:fs';
const {shiftPath} = await import('data:text/javascript;base64,'+
  fs.readFileSync(new URL('../gate.js', import.meta.url)).toString('base64'));
const raw = fs.readFileSync(new URL('../cc850.glb', import.meta.url));
const {nodes} = JSON.parse(raw.subarray(20,20+raw.readUInt32LE(12)).toString());
for (const part of ['ESS_Lever','ESS_Walnut_Grip','ESS_Slotted_Gate','ESS_Flag_Blue','ESS_Flag_Crystal']) {
  assert(nodes.some(node=>node.name === part && node.mesh !== undefined),part);
}
const positions = {N:[0,0]};
for (const [i, pair] of ['12','34','56','RD'].entries()) {
  for (const [j,key] of Array.from(pair).entries()) positions[key]=[j ? -31 : 31, 27*i - 40.5];
}
function check(from, target, interrupt) {
  let [x,z] = from;
  for (const [u,v] of shiftPath(x,z,target)) {
    assert(x===u || z===v, 'diagonal motion');
    if (v !== z) assert(x===0, 'not in cross-slot');
    if (u !== x) assert([13.5,40.5].includes(Math.abs(z)), 'missed lane');
    if (interrupt) {
      for (const key of Object.keys(positions)) check([(x+u)/2,(z+v)/2],key,false);
    }
    x=u; z=v;
  }
  assert.deepEqual([x,z],positions[target]);
}
for (const point of Object.values(positions)) {
  for (const key of Object.keys(positions)) check(point,key,true);
}
console.log('All 81 position pairs and mid-shift changes follow the slot centre lines.');
