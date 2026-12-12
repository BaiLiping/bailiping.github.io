// Coordinates match openings.py, converted into the parent pivot's local frame.
// A separated lid must not pull a telescoping support across the entire model.
export function makeSupports(T, pivots, restPos) {
  const body = pivots.Pivot_Body_Assembly;
  const gate = pivots.Pivot_Tailgate;
  const glass = pivots.Pivot_RearGlass;
  if (!body || !gate) return () => {};
  const updates = [];
  const point = (x, y, z) => new T.Vector3(x, z, -y).divideScalar(18);
  const local = (node, x, y, z) => {
    const v = point(x, y, z);
    for (let n = node; n && restPos.has(n); n = n.parent) v.sub(restPos.get(n));
    return v;
  };
  const dark = new T.MeshStandardMaterial({color:0x242528, roughness:.37, metalness:.26});
  const bright = new T.MeshStandardMaterial({color:0xadafac, roughness:.28, metalness:.77});
  const up = new T.Vector3(0,1,0);
  // The compact viewer exports indexed grids. Wrap a grid around the axis
  // once, then update the existing position and normal buffers on flex.
  function tube(steps) {
    const grid = new T.PlaneGeometry(1,1,10,steps);
    grid.index.array.reverse();
    return grid;
  }
  function section(grid,i,c,u,v,r) {
    for (let j=0; j<=10; j++) {
      const t = j*Math.PI/5;
      const n = u.clone().multiplyScalar(Math.cos(t)).addScaledVector(v,Math.sin(t));
      const k = 11*i+j;
      grid.attributes.normal.setXYZ(k,n.x,n.y,n.z);
      grid.attributes.position.setXYZ(k,c.x+r*n.x,c.y+r*n.y,c.z+r*n.z);
    }
  }
  function rod(parent, radius, material) {
    const grid = tube(1);
    section(grid,0,point(0,0,-9),point(18,0,0),point(0,18,0),radius/18);
    section(grid,1,point(0,0,9),point(18,0,0),point(0,18,0),radius/18);
    const bar = new T.Mesh(grid,material);
    const vector = new T.Vector3();
    parent.add(bar);
    return (a,b,visible) => {
      bar.visible = visible;
      if (!visible) return;
      vector.subVectors(b,a);
      bar.position.lerpVectors(a,b,.5);
      bar.scale.y = vector.length();
      bar.quaternion.setFromUnitVectors(up,vector.normalize());
    };
  }
  if (glass && gate) for (const sign of [-1,1]) {
    const a = local(gate,-1878,588*sign,1457);
    const tip = local(glass,-2028,586*sign,1192);
    const sleeve = rod(gate,8,dark);
    const piston = rod(gate,4,bright);
    const ferrule = rod(gate,9,dark);
    updates.push((state,separated) => {
      const b = tip.clone().applyQuaternion(glass.quaternion).add(glass.position);
      const v = b.clone().sub(a);
      const end = a.clone().addScaledVector(v.clone().normalize(),12.7);
      const shown = !separated && v.length()<31;
      sleeve(a,end,shown);
      piston(end,b,shown);
      ferrule(end,end.clone().addScaledVector(v.normalize(),.62),shown);
    });
  }
  const cap = pivots.Pivot_FuelCap, door = pivots.Pivot_FuelDoor;
  if (door && cap) {
    const cable = new T.Mesh(tube(16),dark);
    cable.visible = false;
    body.add(cable);
    let last = null;
    updates.push((state,separated) => {
      cable.visible = !separated && state.fuel > .015;
      if (!cable.visible) return;
      const a = point(-36,-20,-22).applyQuaternion(door.quaternion).add(door.position);
      const b = point(0,4,-33).applyQuaternion(cap.quaternion).add(cap.position);
      cable.visible = a.distanceTo(b)<11;
      if (!cable.visible || (last && last[0].equals(a) && last[1].equals(b))) return;
      const drop = Math.sqrt(Math.max(0, 9.8**2 - a.distanceToSquared(b))) * .4;
      const middle = a.clone().lerp(b,.5).add(new T.Vector3(0,-drop,-.6));
      const v = b.clone().sub(a).cross(up).normalize();
      for (let i=0; i<=16; i++) {
        const t = i/16;
        const h = a.clone().lerp(middle,t), k = middle.clone().lerp(b,t);
        const u = v.clone().cross(k.clone().sub(h)).normalize();
        section(cable.geometry,i,h.lerp(k,t),u,v,.092);
      }
      cable.geometry.attributes.position.needsUpdate = true;
      cable.geometry.attributes.normal.needsUpdate = true;
      cable.geometry.computeBoundingSphere();
      last = [a,b];
    });
  }
  return (state) => {
    const separated = state.explode>.005;
    for (const update of updates) update(state,separated);
  };
}
