const rAdd = (a, b) => ({ x: a.x + b.x, y: a.y + b.y });
const rSub = (a, b) => ({ x: a.x - b.x, y: a.y - b.y });
const rMul = (a, scalar) => ({ x: a.x * scalar, y: a.y * scalar });
const rDot = (a, b) => a.x * b.x + a.y * b.y;
const rCross = (a, b) => a.x * b.y - a.y * b.x;
const rLength = (a) => Math.hypot(a.x, a.y);
const rDistance = (a, b) => rLength(rSub(a, b));
const rUnit = (a) => {
  const length = rLength(a);
  return length > 1e-9 ? rMul(a, 1 / length) : { x: 1, y: 0 };
};
const rPerp = (a) => ({ x: -a.y, y: a.x });
const rReflect = (direction, normal) => rSub(direction, rMul(normal, 2 * rDot(direction, normal)));
const rDirection = (angle) => ({ x: Math.cos(angle), y: Math.sin(angle) });
const rAngle = (direction) => Math.atan2(direction.y, direction.x);
const rNumber = (value) => Number(value.toFixed(2));

function rIntersectLines(originA, directionA, originB, directionB) {
  const denominator = rCross(directionA, directionB);
  if (Math.abs(denominator) < 1e-7) return null;
  const delta = rSub(originB, originA);
  const t = rCross(delta, directionB) / denominator;
  const s = rCross(delta, directionA) / denominator;
  return { point: rAdd(originA, rMul(directionA, t)), t, s };
}

function rHitRayLine(origin, direction, wallPoint, wallNormal) {
  const denominator = rDot(wallNormal, direction);
  if (Math.abs(denominator) < 1e-7) return null;
  const t = rDot(wallNormal, rSub(wallPoint, origin)) / denominator;
  return { point: rAdd(origin, rMul(direction, t)), t };
}

function rReflectPoint(point, wall) {
  const signedDistance = rDot(wall.n, rSub(point, wall.p));
  return rSub(point, rMul(wall.n, 2 * signedDistance));
}

function rTraceReference(origin, destination, walls) {
  let image = destination;
  for (let index = walls.length - 1; index >= 0; index -= 1) image = rReflectPoint(image, walls[index]);
  let current = origin;
  let direction = rUnit(rSub(image, origin));
  const points = [origin];
  walls.forEach((wall) => {
    const hit = rHitRayLine(current, direction, wall.p, wall.n);
    if (!hit || hit.t <= 0) throw new Error("Invalid reference path");
    points.push(hit.point);
    current = hit.point;
    direction = rReflect(direction, wall.n);
  });
  points.push(destination);
  return points;
}

function rMeasurePath(points) {
  let length = 0;
  for (let index = 1; index < points.length; index += 1) length += rDistance(points[index - 1], points[index]);
  return {
    L: length,
    psi: rAngle(rSub(points[1], points[0])),
    phi: rAngle(rSub(points[points.length - 2], points[points.length - 1])),
    points,
  };
}

function rWallFromBounce(previous, bounce, next) {
  const towardPrevious = rUnit(rSub(previous, bounce));
  const towardNext = rUnit(rSub(next, bounce));
  const tangent = rUnit(rSub(towardPrevious, towardNext));
  return { p: bounce, t: tangent, n: rPerp(tangent) };
}

const cornerReference = (() => {
  const B = { x: 120, y: 390 };
  const U = { x: 550, y: 390 };
  const wallA = { p: { x: 335, y: 200 }, n: { x: 0, y: 1 }, t: { x: 1, y: 0 }, label: "A" };
  const wallB = { p: { x: 620, y: 330 }, n: { x: 1, y: 0 }, t: { x: 0, y: 1 }, label: "B" };
  const path1 = rTraceReference(B, U, [wallA]);
  const path2 = rTraceReference(B, U, [wallA, wallB]);
  const first3 = { x: 400, y: 200 };
  const d3 = rUnit(rSub(first3, B));
  const afterA = rReflect(d3, wallA.n);
  const secondHit = rHitRayLine(first3, afterA, wallB.p, wallB.n).point;
  const afterB = rReflect(afterA, wallB.n);
  const thirdHit = rAdd(secondHit, rMul(afterB, 170));
  const path3 = [B, first3, secondHit, thirdHit, U];
  const wallC = { ...rWallFromBounce(secondHit, thirdHit, U), label: "C" };
  return {
    B,
    U,
    walls: [wallA, wallB, wallC],
    measures: [rMeasurePath(path1), rMeasurePath(path2), rMeasurePath(path3)],
  };
})();

const corridorReference = (() => {
  const B = { x: 360, y: 105 };
  const U = { x: 390, y: 420 };
  const wallR = { p: { x: 610, y: 260 }, n: { x: 1, y: 0 }, t: { x: 0, y: 1 }, label: "R" };
  const wallL = { p: { x: 150, y: 260 }, n: { x: 1, y: 0 }, t: { x: 0, y: 1 }, label: "L" };
  const path1 = rTraceReference(B, U, [wallR]);
  const path2 = rTraceReference(B, U, [wallR, wallL]);
  const path3 = rTraceReference(B, U, [wallR, wallL, wallR]);
  return {
    B,
    U,
    walls: [wallR, wallL],
    measures: [rMeasurePath(path1), rMeasurePath(path2), rMeasurePath(path3)],
  };
})();

function rConstructSingle(scene, theta, bounceFraction) {
  const measurement = scene.measures[0];
  const departure = rDirection(measurement.psi);
  const arrival = rDirection(measurement.phi + theta);
  const E = rAdd(scene.B, rMul(departure, measurement.L));
  const travelled = bounceFraction * measurement.L;
  const P = rAdd(scene.B, rMul(departure, travelled));
  const remaining = measurement.L - travelled;
  const U = rSub(P, rMul(arrival, remaining));
  const normal = rUnit(rSub(U, E));
  return {
    B: scene.B,
    E,
    P,
    U,
    n: normal,
    t: rPerp(normal),
    line: { o: rSub(scene.B, rMul(arrival, measurement.L)), d: rAdd(departure, arrival) },
    departure,
    arrival,
    remaining,
    valid: travelled > 0 && remaining > 0 && rDistance(U, E) > 1e-7,
  };
}

function rConstructDouble(scene, single, theta) {
  if (!single.valid) return { valid:false, reason:"the first reflection is degenerate" };
  const measurement = scene.measures[1];
  const departure = rDirection(measurement.psi);
  const arrival = rDirection(measurement.phi + theta);
  const firstHit = rHitRayLine(scene.B, departure, single.P, single.n);
  if (!firstHit || firstHit.t <= 0 || firstHit.t >= measurement.L) return { valid: false, reason: "path 2 misses wall A in forward order" };
  const reflected = rReflect(departure, single.n);
  const remaining = measurement.L - firstHit.t;
  const E = rAdd(firstHit.point, rMul(reflected, remaining));
  const line = { o: rSub(firstHit.point, rMul(arrival, remaining)), d: rAdd(reflected, arrival) };
  const crossing = rIntersectLines(single.line.o, single.line.d, line.o, line.d);
  let U;
  let distanceToBounce;
  let coincident = false;
  if (crossing) {
    U = crossing.point;
    distanceToBounce = crossing.s;
  } else {
    coincident = true;
    U = single.U;
    distanceToBounce = rDot(rSub(U, line.o), line.d) / Math.max(1e-9, rDot(line.d, line.d));
  }
  const valid = distanceToBounce > 0 && distanceToBounce < remaining && rDistance(U, single.U) < 1e-6;
  if (!valid) return { valid: false, reason: "a line crossing exists, but a bounce lies behind its ray or exceeds the delay" };
  const P = rAdd(firstHit.point, rMul(reflected, distanceToBounce));
  const recoveredU = rSub(P, rMul(arrival, remaining - distanceToBounce));
  // Parallel lines alone do not imply coincidence. Check the reconstructed
  // endpoint and reject a zero-length wall normal before normalization.
  if (rDistance(recoveredU, single.U) > 1e-6 || rDistance(recoveredU, E) < 1e-7)
    return {valid:false, reason:"the reflected path fails to close at the candidate UE"};
  const normal = rUnit(rSub(recoveredU, E));
  return {
    valid: true,
    first: firstHit.point,
    P,
    U: recoveredU,
    E,
    n: normal,
    t: rPerp(normal),
    line,
    reflected,
    coincident,
  };
}

function rConstructTriple(scene, single, double, theta) {
  if (!double.valid) return { valid: false, reason: "the two-bounce prefix is already infeasible" };
  const measurement = scene.measures[2];
  const departure = rDirection(measurement.psi);
  const arrival = rDirection(measurement.phi + theta);
  const firstHit = rHitRayLine(scene.B, departure, single.P, single.n);
  if (!firstHit || firstHit.t <= 0) return { valid: false, reason: "path 3 cannot reach wall A in forward order" };
  const reflectedA = rReflect(departure, single.n);
  const secondHit = rHitRayLine(firstHit.point, reflectedA, double.P, double.n);
  if (!secondHit || secondHit.t <= 0) return { valid: false, reason: "path 3 reaches wall B only on a backward extension" };
  const spent = firstHit.t + secondHit.t;
  const remaining = measurement.L - spent;
  if (remaining <= 0) return { valid: false, reason: "the prefix exhausts the measured delay" };
  const reflectedB = rReflect(reflectedA, double.n);
  const E = rAdd(secondHit.point, rMul(reflectedB, remaining));
  const line = { o: rSub(secondHit.point, rMul(arrival, remaining)), d: rAdd(reflectedB, arrival) };
  const crossing = rIntersectLines(single.line.o, single.line.d, line.o, line.d);
  let U;
  let distanceToBounce;
  if (crossing) {
    U = crossing.point;
    distanceToBounce = crossing.s;
  } else {
    U = single.U;
    distanceToBounce = rDot(rSub(U, line.o), line.d) / Math.max(1e-9, rDot(line.d, line.d));
  }
  const valid =
    distanceToBounce > 0 &&
    distanceToBounce < remaining &&
    rDistance(U, single.U) < 1e-6 &&
    rDistance(U, double.U) < 1e-6;
  if (!valid) return { valid: false, reason: "the final intersection violates order or does not close at the same UE" };
  const P = rAdd(secondHit.point, rMul(reflectedB, distanceToBounce));
  const recoveredU = rSub(P, rMul(arrival, remaining - distanceToBounce));
  // Parallel lines alone do not imply coincidence. Check the reconstructed
  // endpoint and reject a zero-length wall normal before normalization.
  if (rDistance(recoveredU, single.U) > 1e-6 || rDistance(recoveredU, E) < 1e-7)
    return {valid:false, reason:"the reflected path fails to close at the candidate UE"};
  const normal = rUnit(rSub(recoveredU, E));
  if (scene === corridorReference) {
    if (Math.abs(rCross(single.n, double.n)) > 1e-7)
      return {valid:false, reason:"the first two walls are not parallel at this heading"};
    if (Math.abs(rCross(single.n, normal)) > 1e-7 || Math.abs(rDot(single.n, rSub(P, single.P))) > 1e-6)
      return {valid:false, reason:"the third bounce would need a different right wall"};
  }
  return {
    valid: true,
    first: firstHit.point,
    second: secondHit.point,
    P,
    U: recoveredU,
    E,
    n: normal,
    t: rPerp(normal),
  };
}

export const corridorFraction = rDistance(corridorReference.B,corridorReference.measures[0].points[1])/corridorReference.measures[0].L;
export { rAdd, rSub, rMul, rDirection, rNumber, rConstructSingle, rConstructDouble, rConstructTriple, cornerReference, corridorReference };
