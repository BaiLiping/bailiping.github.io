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
