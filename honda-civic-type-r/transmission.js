// The build embeds its tooth counts in the GLB. The selector, free gears,
// locked shafts and ratio readouts all use those same integers.
export function makeTransmission(pivots) {
  const {teeth, selectors} = pivots.Pivot_Trans_Gearset?.userData || {};
  if (!teeth || !selectors) return null;
  const ratio = gear => teeth[gear][1] / teeth[gear][0];
  const rate = gear => gear === 'N' ? 0 : (gear === 'R' ? 1 : -1) / ratio(gear);
  const channel = gear => gear === '1' || gear === '2' ? '12' :
    gear === '3' || gear === '4' ? '34' : gear === '5' || gear === '6' ? '56' : gear;
  const smooth = (x, a, b) => {
    const u = Math.max(0, Math.min(1, (x - a) / (b - a)));
    return u*u*(3 - 2*u);
  };
  const datum = Object.fromEntries(Object.keys(selectors).map(key => {
    const fork = pivots['Pivot_ShiftFork_' + key], sleeve = pivots['Pivot_Sleeve_' + key];
    return [key, {fork, sleeve}];
  }));
  const pressure = pivots.Pivot_Clutch_Pressure;

  // Crank and clutch disc turns can differ while the clutch is released.
  // Stop the output in neutral, as in a stationary car on a stand.
  let engaged = '3', shift = null, sleeveGear = '3', travel = 1, release = 0;
  let input = 0, counter = 0;
  function reset(gear) {
    input = counter = release = 0;
    engaged = sleeveGear = gear;
    travel = gear === 'N' ? 0 : 1;
    shift = null;
  }

  function indexCorrection(gear) {
    if (gear === 'N') return 0;
    const bank = channel(gear), pitch = 2*Math.PI / selectors[bank].dogs;
    // Index the sliding splines with the selected gear while both sides
    // are free. Only the input shaft can move relative to the crank.
    const delta = counter - rate(gear) * input;
    const period = pitch * (bank === '12' || bank === 'R' ? 1 : Math.abs(rate(gear)));
    return (delta - period*Math.round(delta/period)) / rate(gear);
  }

  function advance(state, dt, dCrank, instant) {
    if (!shift && state.gear !== engaged) {
      shift = {from:engaged, to:state.gear, elapsed:0, sync:0, correction:0};
    }
    let source = engaged;
    if (shift) {
      const q = shift;
      q.elapsed += dt;
      const t = instant ? 1 : Math.min(1, q.elapsed / .56);
      release = smooth(t, 0, .13) * (1 - smooth(t, .87, 1));
      if (t <= .36) {
        sleeveGear = q.from;
        travel = q.from === 'N' ? 0 : 1 - smooth(t, .12, .36);
      } else {
        source = sleeveGear = q.to;
        travel = q.to === 'N' ? 0 : smooth(t, .64, .88);
        if (!q.sync) q.correction = indexCorrection(q.to);
        const sync = smooth(t,.36,.64);
        input += (sync-q.sync) * q.correction;
        q.sync = sync;
      }
      if (t === 1) {
        engaged = q.to;
        shift = null;
      }
    }
    input += dCrank;
    counter += rate(source)*dCrank;
    state.counterTheta = counter;
    state.diffTheta = -counter / ratio('final');
    state.inputTheta = input;
  }

  function position() {
    // All rest positions were just restored by the main rig. The sleeves
    // inherit shaft rotation. Forks and rails only slide axially.
    for (const [key, {fork, sleeve}] of Object.entries(datum)) {
      if (key !== channel(sleeveGear)) continue;
      const sign = key[0] === sleeveGear ? 1 : -1;
      const movement = sign * travel * selectors[key].travelMm / 18;
      fork.position.z += movement;
      sleeve.position.z += movement;
    }
    pressure.position.z -= release * 1.4 / 18;
  }
  const spin = {
    Pivot_Spin_InputShaft: () => input,
    Pivot_Spin_CounterShaft: () => counter,
    Pivot_Spin_ReverseIdler: () => -input * teeth.R[0] / teeth.idler,
    Pivot_Spin_Gear_OutRev: () => input * rate('R'),
    Pivot_Spin_FinalDrive_LSD: s => s.diffTheta,
    Pivot_Spin_Axle_L: s => s.diffTheta,
    Pivot_Spin_Axle_R: s => s.diffTheta,
  };
  for (const gear of ['1', '2']) spin['Pivot_Spin_Gear_Out' + gear] = () => input * rate(gear);
  for (const gear of ['3', '4', '5', '6']) spin['Pivot_Spin_Gear_In' + gear] = () => counter / rate(gear);
  return {
    advance, position, reset, spin, ratio, teeth,
    shifting: target => !!shift || engaged !== target,
    status: () => ({engaged: shift ? null : engaged, sleeveGear, travel, release,
      input, counter, output: -counter / ratio('final')})
  };
}

// Both fixed and free gears are part of the cutaway. A single shaft mesh
// contains several fixed wheels, so mark vertices by axial station at rest.
export function markGearPairs(THREE, meshes, layout, unitMm) {
  const active = {value: -1};
  const materials = new Map();
  for (const mesh of meshes) {
    const name = mesh.userData.part;
    if (!/^Civic_Trans_(Gear_|InputShaft|CounterShaft|ReverseIdler|FinalDrive_LSD)/.test(name)) continue;
    const pos = mesh.geometry.attributes.position;
    const ids = new Float32Array(pos.count);
    const point = new THREE.Vector3();
    const stations = Object.entries(layout.stations);
    for (let i = 0; i < pos.count; ++i) {
      point.fromBufferAttribute(pos,i).applyMatrix4(mesh.matrixWorld);
      const z = -point.z*unitMm;
      for (const [key,[center,width]] of stations) {
        if (Math.abs(z-center) > width/2 + .05) continue;
        ids[i] = key === 'R' ? 7 : key === 'final' ? 8 : Number(key);
        break;
      }
    }
    mesh.geometry.setAttribute('pairId',new THREE.BufferAttribute(ids,1));
    const base = mesh.material;
    if (!materials.has(base)) {
      const m = base.clone();
      m.customProgramCacheKey = () => base.customProgramCacheKey() + '|pair';
      m.onBeforeCompile = function (shader, renderer) {
        base.onBeforeCompile.call(this,shader,renderer);
        shader.uniforms.activePair = active;
        shader.vertexShader = 'attribute float pairId; varying float pair;\n' +
          shader.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\n pair = pairId;');
        shader.fragmentShader = 'uniform float activePair; varying float pair;\n' +
          shader.fragmentShader.replace('#include <opaque_fragment>', `
            if (abs(pair-activePair) < .1) {
              outgoingLight = outgoingLight * vec3(.12,.59,1.08) + vec3(.004,.045,.145);
            }
            #include <opaque_fragment>
          `);
      };
      materials.set(base,m);
    }
    mesh.material = mesh.userData.baseMat = materials.get(base);
  }
  return (view, gear) => {
    active.value = view === 'final-drive' ? 8 :
      view === 'gearbox' && gear && gear !== 'N' ? (gear === 'R' ? 7 : Number(gear)) : -1;
  };
}
