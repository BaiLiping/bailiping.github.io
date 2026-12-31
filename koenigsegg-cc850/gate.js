// Coordinates of the guide plate in the Blender generator's millimetres.
// A move is split at the two corners of the open cross-slot, including when
// the next shift is requested before the previous motion has finished.
const paths = {
  N: [0, 0],
  1: [31, -40.5], 2: [-31, -40.5],
  3: [31, -13.5], 4: [-31, -13.5],
  5: [31, 13.5], 6: [-31, 13.5],
  R: [31, 40.5], D: [-31, 40.5]
};
export function shiftPath(x, z, gear) {
  const [toX, toZ] = paths[gear];
  const steps = [];
  if (z !== toZ) {
    if (x !== 0) steps.push([0, z]);
    steps.push([0, toZ]);
    x = 0;
  }
  if (toX !== x) steps.push([toX, toZ]);
  return steps;
}

export function gatedShifter(T, meshes, reducedMotion, wake) {
  const group = document.getElementById('gate');
  const buttons = Array.from(group.querySelectorAll('button'));
  const moving = meshes.filter(m => /^ESS_(Lever|Walnut|Wood_Grain|Flag_)/.test(m.name));
  const pivot = new T.Vector3(114,345,0).divideScalar(18);
  const target = new T.Vector3(), axis = new T.Vector3(0,1,0);
  const rot = new T.Quaternion(), shift = new T.Vector3();
  let active = false, x = 0, z = 0, path = [], segment;
  function place() {
    rot.setFromUnitVectors(axis, target.set(x,92 + .139*x,z).normalize());
    shift.copy(pivot).applyQuaternion(rot).negate().add(pivot);
    for (const mesh of moving) {
      mesh.quaternion.copy(rot);
      mesh.position.copy(shift);
    }
  }
  function select(gear, instant) {
    for (const b of buttons) b.setAttribute('aria-pressed',String(b.value === gear));
    path = shiftPath(x, z, gear);
    segment = undefined;
    if (instant || reducedMotion.matches) {
      [x,z] = paths[gear];
      path = [];
      place();
    }
    wake(true);
  }
  for (const button of buttons) button.addEventListener('click',()=>select(button.value,false));
  return {
    show(visible) {
      if (active === visible) return;
      active = visible;
      group.hidden = !visible;
      if (!visible) select('N',true);
    },
    tick(dt) {
      if (!segment && path.length) {
        const [u,v] = path.shift();
        segment = {x,z,u,v,t:0, duration:.08 + Math.hypot(u-x,v-z)/270};
      }
      if (!segment) return false;
      const s = segment;
      s.t = reducedMotion.matches ? 1 : Math.min(1,s.t + dt/s.duration);
      const f = s.t*s.t*(3-2*s.t);
      x = s.x+(s.u-s.x)*f;
      z = s.z+(s.v-s.z)*f;
      if (s.t === 1) {
        x = s.u; z = s.v;
        segment = undefined;
      }
      place();
      return true;
    }
  };
}
