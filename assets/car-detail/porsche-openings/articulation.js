// Coordinates in openingRig are measured on the assembled car in viewer units.
// All panels and hardware are siblings in the body frame.
export function bindOpenings(THREE, pivots, restPos) {
  const body = pivots.Pivot_Body_Assembly;
  const rig = body?.userData.openingRig;
  if (!rig) return null;
  const V = a => new THREE.Vector3().fromArray(a);
  const smooth = THREE.MathUtils.smoothstep;
  const cap = pivots.Pivot_Fuel_Cap;
  const flap = pivots.Pivot_Fuel_Flap;
  const f = rig.fuel;
  const n = V(f.axis), vertical = V(f.height);
  const socket = V(f.cap), eye = V(f.eye), parked = V(f.parked);
  const axis = V(flap.userData.hingeAxis);
  const orientation = new THREE.Quaternion().setFromUnitVectors(n,new THREE.Vector3(-1,0,0));
  const links = [];
  if (rig.serviceAxis) {
    const axis = V(rig.serviceAxis);
    links.push(state => pivots.Pivot_Service_Flap.quaternion.setFromAxisAngle(axis,state.lid*Math.PI*.407));
  }
  links.push(state => {
    pivots.Pivot_Front_Lid.rotation.z = state.hood * Math.PI * .375;
    if (pivots.Pivot_Rear_Lid) pivots.Pivot_Rear_Lid.rotation.z = -state.lid * Math.PI * .323;
  });
  // Each gas stay pivots about two eyes. Convert its two tubes from
  // closed body coordinates into local +Y axes exactly once.
  for (const support of rig.supports || []) {
    const lid = pivots[support.lid];
    const barrel = body.getObjectByName(support.body);
    const rod = body.getObjectByName(support.rod);
    if (!barrel || !rod || !lid) continue;
    const base = V(support.base).sub(restPos.get(body));
    const tip = V(support.tip).sub(restPos.get(body));
    const closed = tip.clone().sub(base);
    const axis = new THREE.Vector3(0,1,0);
    const align = new THREE.Quaternion().setFromUnitVectors(closed.clone().normalize(),axis);
    const length = closed.length() * (support.fraction-.015);
    const travel = closed.length() - length;
    for (const mesh of [barrel,rod]) {
      const start = mesh===barrel ? base : base.clone().addScaledVector(closed,support.fraction-.015);
      mesh.geometry.translate(-start.x,-start.y,-start.z);
      mesh.geometry.applyQuaternion(align);
    }
    const offset = tip.clone().sub(restPos.get(lid));
    const segment = new THREE.Vector3();
    links.push(state => {
      const separated = Math.max(0,Math.min(1,state.explode*12));
      segment.copy(offset).applyQuaternion(lid.quaternion).add(lid.position).sub(base).lerp(closed,separated);
      rod.scale.y = Math.max(.02,(segment.length()-length)/travel);
      segment.normalize();
      barrel.position.copy(base);
      rod.position.copy(base).addScaledVector(segment,length);
      barrel.quaternion.setFromUnitVectors(axis,segment);
      rod.quaternion.copy(barrel.quaternion);
    });
  }
  let tether;
  const panes = [];
  for (const side of ['L','R']) {
    const door = pivots['Pivot_Door_'+side];
    door.traverse(o => {
      if (o.isMesh && /Glass_Door/.test(o.name)) panes.push([side,o,o.position.y]);
    });
    links.unshift(state => {
      const travel = state['door'+side];
      door.rotation.y = Math.max(0, (travel-.043)/.957) * door.userData.openAngle;
    });
  }
  body.traverse(mesh => {
    if (!mesh.isMesh) return;
    if (/Fuel_Cap_Tether/.test(mesh.name)) tether = mesh;
  });

  // Preserve the imported sealed pose. The two parking positions use
  // separate pivots so the plate can open while the cap is still seated.
  const last = new THREE.Vector3(Infinity, Infinity, Infinity);
  function updateFuel(state) {
    const t = state.fuel;
    const turn = smooth(t, .48, .63), lift = smooth(t, .58, .75);
    const dock = smooth(t, .75, 1);
    flap.quaternion.setFromAxisAngle(axis, f.openAngle * smooth(t, 0, .48));
    const shift = flap.position.clone().sub(restPos.get(flap));
    const extra = cap.position.clone().sub(restPos.get(cap));
    cap.position.copy(socket).addScaledVector(n, (turn * 5 + lift * 84) / 18)
      .lerp(parked, dock).addScaledVector(shift,dock).addScaledVector(extra,1-dock)
      .addScaledVector(n,Math.sin(dock*Math.PI)).sub(restPos.get(body));
    cap.quaternion.setFromAxisAngle(n,-turn*Math.PI/2).slerp(orientation,dock);
    if (!tether) return;
    const tip = V(f.ear).applyQuaternion(cap.quaternion).add(cap.position).add(restPos.get(body));
    if (tip.distanceToSquared(last) < 1e-10) return;
    last.copy(tip);
    const geometry = tether.geometry;
    const steps = 30, sides = 8, count = (steps + 1) * sides;
    if (!geometry.userData.flexible) {
      const index = [];
      for (let i=0; i<steps; i++) for (let j=0; j<sides; j++) {
        const a=i*sides+j, b=i*sides+(j+1)%sides;
        index.push(a,b,b+sides,a,b+sides,a+sides);
      }
      geometry.setIndex(index);
      for (const k of ['position','normal']) geometry.setAttribute(k,new THREE.BufferAttribute(new Float32Array(count*3),3));
      geometry.userData.flexible = true;
    }
    const p = geometry.attributes.position, normals = geometry.attributes.normal;
    const arm = new THREE.Vector3(), tangent = new THREE.Vector3(), radial = new THREE.Vector3();
    const u = new THREE.Vector3(1,0,0), v = new THREE.Vector3();
    const sag = vertical.clone().multiplyScalar(-1.32).addScaledVector(n,.51);
    for (let i=0; i<=steps; i++) {
      const s=i/steps;
      arm.copy(eye).lerp(tip,s).addScaledVector(sag,4*s*(1-s)).sub(restPos.get(body));
      tangent.copy(tip).sub(eye).addScaledVector(sag,4*(1-2*s)).normalize();
      v.crossVectors(tangent,u).normalize();
      u.crossVectors(v,tangent).normalize();
      for (let j=0; j<sides; j++) {
        const phi = 2*Math.PI*j/sides, k=i*sides+j;
        radial.copy(u).multiplyScalar(Math.cos(phi)).addScaledVector(v,Math.sin(phi));
        normals.setXYZ(k,radial.x,radial.y,radial.z);
        p.setXYZ(k,arm.x+radial.x*.094,arm.y+radial.y*.094,arm.z+radial.z*.094);
      }
    }
    p.needsUpdate = normals.needsUpdate = true;
    geometry.computeBoundingSphere();
    geometry.computeBoundingBox();
  }

  return function articulate(state) {
    updateFuel(state);
    // Index the frameless pane clear of the seal before the hinge rotates.
    for (const [side,glass,y] of panes) {
      const drop = smooth(state['door'+side],0,.055) * (1-(state.roof || 0));
      glass.position.y = y + 16 * state.explode - drop * (1-state.explode) * .75;
    }
    for (const apply of links) apply(state);
  };
}
