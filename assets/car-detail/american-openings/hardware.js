// The GLB records each ball joint in the coordinate system of the body.
// The lid rotates about its actual pivot. A detached lid leaves its stay behind.
export function bindHardware(THREE, root) {
  const fixtures = root.getObjectByName('Pivot_Body_Assembly')?.userData.closureHardware;
  if (!fixtures) return () => {};
  const vec = (value) => new THREE.Vector3().fromArray(value);
  const links = fixtures.map(({base, end, pivot, stem, cable}) => {
    const panel = root.getObjectByName(pivot);
    const start = vec(base), home = vec(end), axis = home.clone().sub(start).normalize();
    const relative = home.clone().sub(panel.position);
    const anchor = panel.position.clone();
    const current = new THREE.Vector3(), direction = new THREE.Vector3();
    const cableObject = cable && root.getObjectByName(cable);
    const cylinder = stem && root.getObjectByName(stem + '_Cylinder');
    const piston = stem && root.getObjectByName(stem + '_Rod');
    const position = cableObject?.geometry.attributes.position;
    const curve = position && position.array.slice();
    const normals = cableObject?.geometry.attributes.normal;
    let previous = -1;
    return function pose(state) {
      current.copy(relative).applyQuaternion(panel.quaternion).add(anchor);
      if (cableObject) {
        if (previous === state.tailgate) return;
        previous = state.tailgate;
        // The cables hang in the jamb at rest and draw taut over the final
        // part of travel. Solve the sag from the length at full release.
        const fullyOpen = relative.clone().applyAxisAngle(new THREE.Vector3(0,0,1),88*Math.PI/180).add(anchor);
        const length = start.distanceTo(fullyOpen);
        const dx = current.x - start.x, dy = current.y - start.y;
        let lo = 0, hi = length / 2;
        for (let k=0; k<14; k++) {
          const mid = (lo + hi) / 2;
          let arc = 0;
          for (let j=0; j<32; j++) arc += Math.hypot(dx, dy-4*mid*(1-(2*j+1)/32))/32;
          if (arc > length) hi = mid;
          else lo = mid;
        }
        for (let i=0; i<position.count; i++) {
          const t = (curve[3*i]-start.x)/(home.x-start.x);
          const ny = -dx, nx = dy-4*lo*(1-2*t);
          const mag = Math.hypot(nx,ny);
          const width = (curve[3*i+1]-start.y)/mag;
          const depth = curve[3*i+2]-start.z;
          position.setXYZ(i, start.x+t*dx+width*nx,
            start.y+t*dy-4*lo*t*(1-t)+width*ny, curve[3*i+2]);
          direction.set(width*nx,width*ny,depth).normalize();
          normals.setXYZ(i,direction.x,direction.y,direction.z);
        }
        position.needsUpdate = normals.needsUpdate = true;
        cableObject.geometry.computeBoundingSphere();
        cableObject.geometry.computeBoundingBox();
      } else {
        direction.copy(current).sub(start).normalize();
        cylinder.quaternion.setFromUnitVectors(axis,direction);
        piston.quaternion.copy(cylinder.quaternion);
        cylinder.position.copy(start).applyQuaternion(cylinder.quaternion).negate().add(start);
        piston.position.copy(home).applyQuaternion(piston.quaternion).negate().add(current);
      }
    };
  });
  // The Model Y cover is carried by a single broad arm. Keep the two
  // ends seated in their respective pockets throughout the opening arc.
  const chargingLid = root.getObjectByName('Pivot_Charge_Port');
  if (chargingLid) {
    const support = root.getObjectByName('MY_Charge_Inlet_Arm');
    const [a,b,u] = root.getObjectByName('Pivot_Body_Assembly').userData.chargeSupport.map(vec);
    const pivot = chargingLid.position.clone(), rel = b.clone().sub(pivot);
    const v = b.clone().sub(a);
    const w = new THREE.Vector3();
    const frame = d => support.matrix.clone().makeBasis(u,d,w.crossVectors(u,d).normalize()).setPosition(a);
    const rest = frame(v).invert();
    support.matrixAutoUpdate = false;
    links.push(() => {
      v.copy(rel).applyQuaternion(chargingLid.quaternion).add(pivot).sub(a);
      support.matrix.multiplyMatrices(frame(v),rest);
      support.matrixWorldNeedsUpdate = true;
    });
  }
  const glass = [];
  if (!root.getObjectByName('Pivot_Tailgate')) {
    root.traverse(obj => {
      if (!obj.isMesh || !/Glass_Door/.test(obj.name)) return;
      const panel = obj.parent.name.replace('Pivot_Door_','door');
      glass.push({obj,panel,y:obj.position.y});
    });
  }
  return (state) => {
    for (const pose of links) pose(state);
    // Drop frameless glass just clear of its top seal as the latch releases.
    for (const {obj,panel,y} of glass) {
      const door = state[panel];
      if (!Number.isFinite(door)) continue;
      const lift = chargingLid ? 16*state.explode : 0;
      obj.position.y = y + lift - (12/18)*THREE.MathUtils.smoothstep(door,0,.065);
    }
  };
}
