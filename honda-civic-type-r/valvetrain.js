// FK8 K20C1. The GLB records the chain path in pitches and valve geometry
// in full-size millimetres. The Three.js rig uses 1:18 millimetres.
const TAU = Math.PI * 2;
const wrap = (value, period) => ((value % period) + period) % period;

function pin(timing, position) {
  const pitch = wrap(position, timing.links);
  let section = timing.sections[0];
  for (const candidate of timing.sections) {
    if (candidate.start > pitch) break;
    section = candidate;
  }
  const q = pitch - section.start;
  if (section.a) {
    const fraction = q / section.length;
    return [
      section.a[0] + fraction * (section.b[0] - section.a[0]),
      section.a[1] + fraction * (section.b[1] - section.a[1]),
      timing.z,
    ];
  }
  const angle = section.angle - TAU * q / section.teeth;
  return [
    section.center[0] + section.radius * Math.cos(angle),
    section.center[1] + section.radius * Math.sin(angle),
    timing.z,
  ];
}

export function sampleChain(timing, crankTheta) {
  // Negative crank rotation advances one complete pitch per crank tooth.
  const advance = -crankTheta * timing.crankTeeth / TAU;
  return Array.from({ length: timing.links }, (_, i) => pin(timing, i + advance));
}

export function sampleValve(valve, crankTheta) {
  const phase = wrap(-crankTheta - valve.peak + TAU, 2 * TAU) - TAU;
  const swing = Math.abs(phase) < valve.halfWidth
    ? 0.5 * valve.swing * (1 + Math.cos(Math.PI * phase / valve.halfWidth)) : 0;
  // A rounded rocker pad can slide across the tip. Only the axial part
  // of its displacement compresses the spring and opens the valve.
  const [dx, dy] = valve.rockerArm;
  const a = 1 - Math.cos(swing);
  const b = Math.sin(swing);
  const lift = (dx * a + dy * b) * Math.abs(valve.axis[0]) + (dy * a - dx * b) * valve.axis[1];
  return { lift, swing };
}

const frames = new WeakMap();

export function updateTiming(pivots, crankTheta) {
  const timing = pivots.Pivot_Engine_Head?.userData.timing;
  if (!timing) return;
  let cache = frames.get(timing);
  if (!cache) {
    const pins = sampleChain(timing, 0);
    const links = pins.map(([x, y], i) => {
      const next = pins[(i + 1) % pins.length];
      return {
        joint: pivots['Pivot_Engine_Chain_' + String(i).padStart(3, '0')],
        angle: Math.atan2(next[1] - y, next[0] - x),
      };
    });
    cache = { links, pins, theta: 0 };
    frames.set(timing, cache);
  }
  if (cache.theta !== crankTheta) {
    cache.pins = sampleChain(timing, crankTheta);
    cache.theta = crankTheta;
  }
  const [ox, oy, oz] = timing.origin;
  const { pins, links } = cache;
  for (let i = 0; i < pins.length; ++i) {
    const [x, y, z] = pins[i];
    const next = pins[(i + 1) % pins.length];
    const { joint, angle } = links[i];
    joint.position.set((x - ox) / 18, (y - oy) / 18, (z - oz) / 18);
    joint.rotation.z = Math.atan2(next[1] - y, next[0] - x) - angle;
  }
  for (const valve of timing.valves) {
    const { lift, swing } = sampleValve(valve, crankTheta);
    const { key, bank, axis, closed, baseSwing, baseLift, springLength } = valve;
    pivots['Pivot_Engine_Valve_' + key].position.set(
      (closed[0] - lift * axis[0] - ox) / 18,
      (closed[1] - lift * axis[1] - oy) / 18,
      (closed[2] - oz) / 18,
    );
    pivots['Pivot_Engine_Follower_' + key].rotation.z = bank * (swing - baseSwing);
    pivots['Pivot_Engine_Spring_' + key].scale.y = (springLength - lift) / (springLength - baseLift);
  }
}
