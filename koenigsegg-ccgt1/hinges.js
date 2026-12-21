// The two arms have equal lengths. Their origins are the fixed pin centres,
// and the carrier origin is the moving pin of the input arm. Geometry in the
// GLB supplies these coordinates, including the bank angle of the bracket.
export function doorHinges(T, pivots, restPos) {
  const links = {};
  for (const [tag, sign] of [['L', -1], ['R', 1]]) {
    const crank = pivots['Pivot_Hinge_Crank_' + tag];
    const follower = pivots['Pivot_Hinge_Follower_' + tag];
    const carrier = pivots['Pivot_Hinge_Carrier_' + tag];
    const door = pivots['Pivot_Door_' + tag];
    if (!door || !crank || !carrier || !follower) continue;
    const axis = new T.Vector3(0,320,-sign*73).normalize();
    const span = restPos.get(carrier).clone().sub(restPos.get(crank));
    const end = span.clone().add(new T.Vector3(210,73,sign*320).divideScalar(18));
    const travel = span.angleTo(end);
    const bearing = restPos.get(carrier).clone().sub(restPos.get(door));
    const delta = new T.Vector3();
    links[sign] = (progress, separated) => {
      // A detached door leaves the pinned mechanism parked on the body.
      const k = progress * (1 - T.MathUtils.smoothstep(separated, 0, .35));
      crank.quaternion.setFromAxisAngle(axis, sign * travel * k);
      follower.quaternion.copy(crank.quaternion);
      delta.copy(span).applyQuaternion(crank.quaternion).sub(span);
      carrier.position.add(delta);
      door.rotation.z = -Math.PI * .5 * k;
      door.position.add(delta).add(bearing).sub(delta.copy(bearing).applyQuaternion(door.quaternion));
    };
  }
  return (side, progress, separated) => links[side]?.(progress, separated);
}

// Both rear supports share longitudinal and vertical stations. The parts
// pivot in parallel around the service-panel pins. The rod slides inside the
// cylinder, retaining the diameters and lengths of the original meshes.
export function rearLifts(T, pivots, pieces) {
  const members = pieces.filter(o => /^Rear_Lift_(Cylinder|Shaft)/.test(o.name));
  const lid = pivots.Pivot_Rear_Clam;
  if (!members.length || !lid) return () => {};
  const base = new T.Vector3(-936,642,0).divideScalar(18);
  const pin = new T.Vector3(-1307,784,0).divideScalar(18);
  const hinge = lid.position.clone();
  const arm = pin.clone().sub(hinge);
  const axis = pin.clone().sub(base);
  const home = Math.atan2(axis.y,axis.x);
  const moving = new T.Vector3();
  const span = new T.Vector3();
  return (angle, separated) => {
    const turn = angle * (1 - T.MathUtils.smoothstep(separated,0,.35));
    const c = Math.cos(turn), s = Math.sin(turn);
    moving.set(c*arm.x-s*arm.y, s*arm.x+c*arm.y, 0).add(hinge);
    span.copy(moving).sub(base);
    const delta = Math.atan2(span.y,span.x)-home;
    for (const piece of members) {
      const shaft = piece.name.startsWith('Rear_Lift_Shaft');
      piece.rotation.z = delta;
      piece.position.copy(shaft ? pin : base).applyQuaternion(piece.quaternion)
        .negate().add(shaft ? moving : base);
    }
  };
}
