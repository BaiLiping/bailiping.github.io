// Test the viewer's motion functions with the metadata from the shipped model.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { makeTransmission } from '../../transmission.js';
import { sampleChain, sampleValve, updateTiming } from '../../valvetrain.js';

const file = readFileSync(process.argv[2] || new URL('../../honda_civic_type_r.glb', import.meta.url));
const {nodes} = JSON.parse(file.subarray(20, 20 + file.readUInt32LE(12)));
const pivots = {};
for (const node of nodes.filter(n => n.name.startsWith('Pivot_'))) {
  const position = {set(x, y, z) { Object.assign(this, {x,y,z}); }};
  position.set(...node.translation || [0,0,0]);
  pivots[node.name] = {position, rotation: {}, scale: {}, userData: node.extras};
}
const close = (x, y, tolerance = 1e-7) => assert(Math.abs(x-y) < tolerance, x + ' vs ' + y);
const timing = pivots.Pivot_Engine_Head.userData.timing;
assert.equal(timing.valves.length, 16);
assert.equal(timing.links, 176);
assert.equal(timing.camTeeth, 2 * timing.crankTeeth);
const peaks = new Map(timing.valves.map(v => [v.key, 0]));
const start = sampleChain(timing, 0);
const end = sampleChain(timing, -4 * Math.PI);
for (let i = 0; i < timing.links; ++i) {
  const match = start[(i + 2 * timing.crankTeeth) % timing.links];
  end[i].forEach((x, axis) => close(x, match[axis]));
}
for (let deg = 0; deg <= 720; ++deg) {
  const angle = -deg * Math.PI / 180;
  updateTiming(pivots, angle);
  const links = start.map((_, i) => pivots['Pivot_Engine_Chain_' + String(i).padStart(3, '0')].position);
  links.forEach((p,i) => {
    const q = links[(i+1) % links.length];
    close(Math.hypot(p.x-q.x, p.y-q.y, p.z-q.z) * 18, timing.pitch, .02);
  });
  for (const v of timing.valves) {
    const {lift} = sampleValve(v, angle);
    assert(lift >= 0);
    peaks.set(v.key, Math.max(lift, peaks.get(v.key)));
    const pos = pivots['Pivot_Engine_Valve_' + v.key].position;
    const length = pivots['Pivot_Engine_Spring_' + v.key].scale.y * (v.springLength - v.baseLift);
    close(v.springLength - length, lift);
    close(Math.hypot(...[pos.x,pos.y,pos.z].map((x,i) => x*18 + timing.origin[i] - v.closed[i])), lift);
    if (deg === 720) close(lift, v.baseLift);
  }
}
assert([...peaks.values()].every(h => h > 8 && h < 10));
console.log('720° cycle verified for 176 links, 16 valves and 16 springs.');

const train = makeTransmission(pivots);
const {selectors} = pivots.Pivot_Trans_Gearset.userData;
const gears = [...'123456RN'];
const values = [3.625, 2.115, 1.529, 1.125, .911, .735, -3.758];
const state = {gear: '3'};
function tick(gear, dt, turn, instant = false) {
  state.gear = gear;
  train.advance(state, dt, turn, instant);
  const s = train.status();
  // Reset the moving pivots as the Three.js render loop does before positioning.
  for (const key of Object.keys(selectors)) {
    pivots['Pivot_Sleeve_' + key].position.z = pivots['Pivot_ShiftFork_' + key].position.z = 0;
  }
  pivots.Pivot_Clutch_Pressure.position.z = 0;
  train.position();
  close(pivots.Pivot_Clutch_Pressure.position.z * 18, -1.4 * s.release);
  for (const [key, spec] of Object.entries(selectors)) {
    const z = pivots['Pivot_Sleeve_' + key].position.z * 18;
    close(z, pivots['Pivot_ShiftFork_' + key].position.z * 18);
    if (!key.includes(s.sleeveGear)) {
      close(z, 0);
      continue;
    }
    close(z, (key[0] === s.sleeveGear ? 1 : -1) * s.travel * spec.travelMm);
    if (!s.travel) continue;
    // The free gear must line up with the hub before its sleeve can slide.
    const counter = key === '12' || key === 'R';
    const name = key === 'R' ? 'OutRev' : (counter ? 'Out' : 'In') + s.sleeveGear;
    const delta = train.spin['Pivot_Spin_Gear_' + name](state) - (counter ? s.counter : s.input);
    const teeth = spec.dogs * delta / (2 * Math.PI);
    close(teeth, Math.round(teeth));
  }
  return s;
}
for (const from of gears) {
  for (const to of gears) {
    train.reset(from);
    tick(from, .016, -2.31);
    const shift = Array.from({length: 40}, () => tick(to, .016, -.037));
    if (from !== to) assert(shift.some(s => s.release === 1 && s.travel === 0));
    const a = shift.at(-1), b = tick(to, .016, -.037);
    assert.equal(b.engaged, to);
    close(b.release, 0);
    close(b.input - a.input, -.037);
    if (to === 'N') {
      close(b.counter, a.counter);
      close(b.output, a.output);
    } else {
      const ratio = -(b.input - a.input) / (b.counter - a.counter);
      close(+ratio.toFixed(3), values[gears.indexOf(to)]);
      close(+(-(b.counter-a.counter) / (b.output-a.output)).toFixed(3), 4.111);
    }
  }
}
for (const gear of '456RN123') tick(gear, .03, -.06);
for (let i = 0; i < 50; ++i) tick('6', .032, -.07);
assert.equal(train.status().engaged, '6');
assert.equal(tick('R', 0, 0, true).engaged, 'R');
console.log('64 gear transitions, rapid selection and immediate shifts verified.');
