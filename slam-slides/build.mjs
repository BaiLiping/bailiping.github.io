import {applyDeckExtensions, installExtensionAssets} from '../assets/deck-extensions.mjs';
import {withAuthoring} from '../scripts/authoring-build.mjs';
import { readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
// Reuse this deck’s licensed runtime only. Other decks carry their own route maps and fallbacks.
const outputPath = path.join(here, "index.html");

const PAPER = "#F7F5EF";
const WHITE = "#FFFFFF";
const INK = "#203129";
const MUTED = "#69736F";
const ACCENT = "#2F6B4F";
const MONO = "'SFMono-Regular', Consolas, monospace";
const I = source => '<span class="math-tex math-inline">\\(' + source + '\\)</span>';
const ACCENT_DARK = "#245A4E";
const SLAM_FILL = "#E5EFEA";
const SOFT_LINE = "#7D8984";
const SERIF = "Georgia, 'Times New Roman', serif";
const SANS = "ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";

function text(id, x, y, w, h, html, fontSize, options = {}) {
  return {
    id,
    type: "text",
    x,
    y,
    w,
    h,
    rotation: options.rotation ?? 0,
    opacity: options.opacity ?? 1,
    html,
    fontSize,
    fontFamily: options.fontFamily ?? SERIF,
    fontWeight: options.fontWeight ?? 400,
    color: options.color ?? INK,
    align: options.align ?? "left",
    valign: "top",
    lineHeight: options.lineHeight ?? 1.18,
    ...(options.letterSpacing !== undefined ? { letterSpacing: options.letterSpacing } : {}),
    ...(options.link ? { link:options.link } : {}),
    ...(options.role ? { role: options.role } : {}),
    ...(options.morphId ? { morphId: options.morphId } : {}),
    ...(options.fx ? { fx: options.fx } : {})
  };
}

function rect(id, x, y, w, h, options = {}) {
  return {
    id,
    type: "shape",
    shape: "rect",
    x,
    y,
    w,
    h,
    fill: options.fill ?? "transparent",
    stroke: options.stroke ?? "none",
    strokeWidth: options.strokeWidth ?? 0,
    radius: options.radius ?? 0,
    rotation: options.rotation ?? 0,
    opacity: options.opacity ?? 1,
    ...(options.strokeStyle ? { strokeStyle: options.strokeStyle } : {}),
    ...(options.morphId ? { morphId: options.morphId } : {}),
    ...(options.fx ? { fx: options.fx } : {})
  };
}

function ellipse(id, x, y, w, h, options = {}) {
  return {
    id,
    type: "shape",
    shape: "ellipse",
    x,
    y,
    w,
    h,
    fill: options.fill ?? "transparent",
    stroke: options.stroke ?? INK,
    strokeWidth: options.strokeWidth ?? 2,
    radius: 0,
    rotation: 0,
    opacity: options.opacity ?? 1,
    ...(options.fx ? { fx: options.fx } : {})
  };
}

function wire(id, x, y, w, h, color = INK, opacity = 1) {
  return rect(id, x, y, w, h, { fill: color, opacity });
}

function arrowhead(id, direction, x, y, color = INK, size = 18) {
  const glyph = { right: "▶", left: "◀", up: "▲", down: "▼" }[direction];
  return text(id, x, y, size + 6, size + 8, glyph, size, {
    fontFamily: SANS,
    fontWeight: 700,
    color,
    align: "center",
    lineHeight: 1
  });
}

function graphEdge(id, x1, y1, x2, y2, options = {}) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const length = Math.hypot(dx, dy);
  const angle = Math.atan2(dy, dx) * 180 / Math.PI;
  const thickness = options.thickness ?? 2;
  const color = options.color ?? INK;

  if (!options.dashed) {
    return [rect(id, (x1 + x2) / 2 - length / 2, (y1 + y2) / 2 - thickness / 2, length, thickness, {
      fill: color,
      rotation: angle,
      radius: thickness / 2,
      opacity: options.opacity ?? 1
    })];
  }

  const dash = options.dash ?? 9;
  const gap = options.gap ?? 7;
  const ux = dx / length;
  const uy = dy / length;
  const pieces = [];
  let offset = 0;
  let index = 0;
  while (offset < length) {
    const segmentLength = Math.min(dash, length - offset);
    const centerDistance = offset + segmentLength / 2;
    const cx = x1 + ux * centerDistance;
    const cy = y1 + uy * centerDistance;
    pieces.push(rect(`${id}-dash-${index}`, cx - segmentLength / 2, cy - thickness / 2, segmentLength, thickness, {
      fill: color,
      rotation: angle,
      radius: thickness / 2,
      opacity: options.opacity ?? 1
    }));
    offset += dash + gap;
    index += 1;
  }
  return pieces;
}

function graphVariable(id, cx, cy, label, options = {}) {
  const radius = options.radius ?? 23;
  return [
    ellipse(`${id}-node`, cx - radius, cy - radius, radius * 2, radius * 2, {
      fill: WHITE,
      stroke: INK,
      strokeWidth: 2.1,
      fx: options.fx
    }),
    text(`${id}-label`, cx - radius, cy - 13, radius * 2, 28, label, options.fontSize ?? 21, {
      fontWeight: 500,
      align: "center",
      lineHeight: 1,
      fx: options.fx
    })
  ];
}

function graphFactor(id, cx, cy, options = {}) {
  const radius = options.radius ?? 6;
  return ellipse(id, cx - radius, cy - radius, radius * 2, radius * 2, {
    fill: INK,
    stroke: INK,
    strokeWidth: 1,
    fx: options.fx
  });
}

function buildFactorGraph(prefix, variables, edges, priors, order) {
  const edgeElements = [];
  const factorElements = [];
  const nodeElements = [];
  const fx = { enter: "fade-up", order };

  for (const edge of edges) {
    const a = variables[edge.a];
    const b = variables[edge.b];
    edgeElements.push(...graphEdge(`${prefix}-${edge.id}`, a.x, a.y, b.x, b.y, {
      dashed: edge.dashed,
      thickness: edge.thickness ?? 2,
      color: edge.color ?? INK,
      opacity: edge.opacity ?? 1
    }));
    const t = edge.t ?? 0.5;
    factorElements.push(graphFactor(`${prefix}-${edge.id}-factor`, a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, { fx }));
  }

  for (const prior of priors) {
    const target = variables[prior.target];
    edgeElements.push(...graphEdge(`${prefix}-${prior.id}`, prior.x, prior.y, target.x, target.y, {
      thickness: 2,
      color: INK
    }));
    factorElements.push(graphFactor(`${prefix}-${prior.id}-factor`, prior.x, prior.y, { fx }));
  }

  for (const [key, variable] of Object.entries(variables)) {
    nodeElements.push(...graphVariable(`${prefix}-${key}`, variable.x, variable.y, variable.label, {
      radius: variable.radius,
      fontSize: variable.fontSize,
      fx
    }));
  }

  return [...edgeElements, ...factorElements, ...nodeElements];
}

const slide1Elements = [
  text("section-kicker", 72, 28, 520, 22, "SECTION 1 · AUTONOMY ARCHITECTURE", 12, {
    fontFamily: SANS,
    fontWeight: 800,
    color: ACCENT,
    letterSpacing: 2.1,
    role: "kicker",
    morphId: "header-kicker",
    fx: { enter: "fade-up", order: 0 }
  }),
  text("slide-title", 72, 52, 1090, 50, "The Role of SLAM in the Autonomy Architecture", 35, {
    fontWeight: 700,
    lineHeight: 1.08,
    role: "title",
    morphId: "header-title",
    fx: { enter: "fade-up", order: 1 }
  }),
  text("slide-number", 1165, 33, 44, 26, "01", 14, {
    fontFamily: SANS,
    fontWeight: 800,
    color: MUTED,
    align: "right",
    letterSpacing: 1.2,
    morphId: "header-number"
  }),
  rect("title-rule", 72, 104, 1136, 2, { fill: "#D9DEDB", morphId: "header-rule" }),

  // SLAM system boundary: intentionally animated as the diagram's quiet focal cue.
  rect("slam-boundary", 338, 280, 690, 372, {
    fill: "transparent",
    stroke: SOFT_LINE,
    strokeWidth: 2,
    strokeStyle: "dashed",
    opacity: 0.86,
    fx: { loop: { type: "dash-march", distance: 14, duration: 5 } }
  }),

  // Top-level autonomy loop wiring.
  wire("wire-goal", 80, 191, 102, 3),
  arrowhead("arrow-goal", "right", 170, 181),
  wire("wire-plan", 380, 191, 88, 3),
  arrowhead("arrow-plan", "right", 456, 181),
  wire("wire-error", 525, 191, 69, 3),
  arrowhead("arrow-error", "right", 582, 181),
  wire("wire-control", 800, 191, 124, 3),
  arrowhead("arrow-control", "right", 912, 181),

  // Robot/environment sensor loop and branch to both SLAM front-ends.
  wire("sensor-top", 1146, 191, 49, 3),
  wire("sensor-down", 1192, 191, 3, 186),
  wire("sensor-odometry", 935, 374, 260, 3),
  arrowhead("sensor-odometry-head", "left", 925, 364),
  wire("sensor-branch", 1004, 374, 3, 182),
  wire("sensor-loop-closure", 935, 553, 72, 3),
  arrowhead("sensor-loop-head", "left", 925, 543),

  // Fast odometry feedback to the motion controller.
  wire("odometry-horizontal", 500, 374, 220, 3),
  wire("odometry-up", 500, 207, 3, 170),
  arrowhead("odometry-head", "up", 490, 203),

  // Globally corrected map and robot state feedback to planning.
  wire("map-horizontal", 290, 473, 100, 3),
  wire("map-up", 290, 239, 3, 237),
  arrowhead("map-head", "up", 280, 231),

  // Bidirectional front-end/back-end exchanges.
  wire("backend-odom-link", 590, 409, 120, 3, SOFT_LINE),
  arrowhead("backend-odom-left", "left", 582, 399, SOFT_LINE, 17),
  arrowhead("backend-odom-right", "right", 699, 399, SOFT_LINE, 17),
  wire("backend-loop-link", 590, 509, 120, 3, SOFT_LINE),
  arrowhead("backend-loop-left", "left", 582, 499, SOFT_LINE, 17),
  arrowhead("backend-loop-right", "right", 699, 499, SOFT_LINE, 17),

  // Main autonomy modules.
  rect("motion-planning-box", 190, 142, 190, 100, {
    fill: WHITE,
    stroke: INK,
    strokeWidth: 2.5,
    fx: { enter: "fade-up", order: 2 }
  }),
  text("motion-planning-label", 207, 164, 156, 62, "motion<br>planning", 25, {
    fontWeight: 500,
    align: "center",
    lineHeight: 1.08,
    fx: { enter: "fade-up", order: 2 }
  }),
  ellipse("sum-node", 475, 167, 50, 50, {
    fill: WHITE,
    stroke: INK,
    strokeWidth: 2.5,
    fx: { enter: "fade-up", order: 3 }
  }),
  text("sum-plus", 486, 170, 28, 22, "+", 22, { align: "center", lineHeight: 1 }),
  text("sum-minus", 486, 191, 28, 28, "−", 22, { align: "center", lineHeight: 1 }),
  rect("motion-controller-box", 600, 142, 200, 100, {
    fill: WHITE,
    stroke: INK,
    strokeWidth: 2.5,
    fx: { enter: "fade-up", order: 4 }
  }),
  text("motion-controller-label", 616, 164, 168, 62, "motion<br>controller", 25, {
    fontWeight: 500,
    align: "center",
    lineHeight: 1.08,
    fx: { enter: "fade-up", order: 4 }
  }),
  rect("system-box", 930, 142, 216, 100, {
    fill: WHITE,
    stroke: INK,
    strokeWidth: 2.5,
    fx: { enter: "fade-up", order: 5 }
  }),
  text("system-label", 946, 154, 184, 78, "system:<br>robot and<br>environment", 22, {
    fontWeight: 500,
    align: "center",
    lineHeight: 1.12,
    fx: { enter: "fade-up", order: 5 }
  }),

  // SLAM modules.
  rect("slam-backend-box", 390, 375, 200, 160, {
    fill: SLAM_FILL,
    stroke: ACCENT_DARK,
    strokeWidth: 2.5,
    fx: { enter: "fade-up", order: 6 }
  }),
  text("slam-backend-label", 408, 430, 164, 74, "SLAM<br>back-end", 25, {
    fontWeight: 600,
    align: "center",
    lineHeight: 1.1,
    fx: { enter: "fade-up", order: 6 }
  }),
  rect("slam-odometry-box", 720, 320, 215, 110, {
    fill: SLAM_FILL,
    stroke: ACCENT_DARK,
    strokeWidth: 2.5,
    fx: { enter: "fade-up", order: 7 }
  }),
  text("slam-odometry-label", 737, 337, 181, 82, "SLAM<br>front-end:<br>odometry", 22, {
    fontWeight: 600,
    align: "center",
    lineHeight: 1.12,
    fx: { enter: "fade-up", order: 7 }
  }),
  rect("slam-loop-box", 720, 500, 215, 110, {
    fill: SLAM_FILL,
    stroke: ACCENT_DARK,
    strokeWidth: 2.5,
    fx: { enter: "fade-up", order: 8 }
  }),
  text("slam-loop-label", 736, 517, 183, 82, "SLAM<br>front-end:<br>loop closures", 22, {
    fontWeight: 600,
    align: "center",
    lineHeight: 1.12,
    fx: { enter: "fade-up", order: 8 }
  }),

  // Flow labels.
  text("motion-goal-label", 66, 139, 108, 56, "motion<br>goal", 20, {
    align: "center",
    lineHeight: 1.14
  }),
  text("motion-plan-label", 384, 126, 88, 58, "motion<br>plan", 20, {
    align: "center",
    lineHeight: 1.12
  }),
  text("error-label", 532, 150, 64, 28, "error", 20, { align: "center" }),
  text("control-inputs-label", 810, 126, 108, 58, "control<br>inputs", 20, {
    align: "center",
    lineHeight: 1.12
  }),
  text("sensor-data-label", 1060, 300, 112, 58, "sensor<br>data", 20, {
    align: "center",
    lineHeight: 1.12
  }),
  text("odometry-label", 514, 328, 118, 30, "odometry", 20, { align: "left" }),
  text("map-state-label", 140, 425, 136, 64, "map and<br>robot state", 20, {
    align: "center",
    lineHeight: 1.15
  }),
  text("slam-boundary-label", 354, 610, 132, 34, "SLAM", 27, {
    fontWeight: 600,
    color: ACCENT,
    lineHeight: 1
  }),

  text("figure-caption", 72, 674, 1060, 22,
    "In this architecture, local odometry drives fast feedback. The planner uses a map and poses refined by verified constraints.",
    13.5,
    { fontFamily: SANS, color: MUTED, lineHeight: 1.2 }
  ),
  text("footer-mark", 1167, 673, 41, 22, "SLAM", 11.5, {
    fontFamily: SANS,
    fontWeight: 800,
    color: ACCENT,
    align: "right",
    letterSpacing: 1.3,
    morphId: "footer-mark"
  })
];

const landmarkSlamVariables = {
  p1: { x: 160, y: 246, label: I("p_1") },
  p2: { x: 300, y: 246, label: I("p_2") },
  p3: { x: 400, y: 190, label: I("p_3") },
  p4: { x: 530, y: 205, label: I("p_4") },
  l1: { x: 210, y: 143, label: I("\\ell_1") },
  l2: { x: 455, y: 135, label: I("\\ell_2") },
  l3: { x: 440, y: 290, label: I("\\ell_3") }
};

const landmarkObservationEdges = [
  { id: "l1-p1", a: "l1", b: "p1", dashed: true },
  { id: "l1-p2", a: "l1", b: "p2", dashed: true },
  { id: "l1-p3", a: "l1", b: "p3", dashed: true },
  { id: "l2-p3", a: "l2", b: "p3", dashed: true },
  { id: "l2-p4", a: "l2", b: "p4", dashed: true },
  { id: "l3-p2", a: "l3", b: "p2", dashed: true },
  { id: "l3-p4", a: "l3", b: "p4", dashed: true }
];

const canonicalSlamEdges = [
  ...landmarkObservationEdges,
  { id: "p1-p2", a: "p1", b: "p2" },
  { id: "p2-p3", a: "p2", b: "p3" },
  { id: "p3-p4", a: "p3", b: "p4" }
];

const bundleAdjustmentVariables = {
  p1: { x: 760, y: 246, label: I("p_1") },
  p2: { x: 895, y: 246, label: I("p_2") },
  p3: { x: 1000, y: 190, label: I("p_3") },
  p4: { x: 1125, y: 205, label: I("p_4") },
  l1: { x: 805, y: 143, label: I("\\ell_1") },
  l2: { x: 1055, y: 135, label: I("\\ell_2") },
  l3: { x: 1040, y: 290, label: I("\\ell_3") }
};

const bundleAdjustmentEdges = [
  { id: "l1-p1", a: "l1", b: "p1", dashed: true },
  { id: "l1-p2", a: "l1", b: "p2", dashed: true },
  { id: "l1-p3", a: "l1", b: "p3", dashed: true },
  { id: "l2-p3", a: "l2", b: "p3", dashed: true },
  { id: "l2-p4", a: "l2", b: "p4", dashed: true },
  { id: "l3-p2", a: "l3", b: "p2", dashed: true },
  { id: "l3-p4", a: "l3", b: "p4", dashed: true }
];

const poseGraphVariables = {
  p1: { x: 160, y: 475, label: I("p_1"), radius: 21, fontSize: 19 },
  p2: { x: 295, y: 475, label: I("p_2"), radius: 21, fontSize: 19 },
  p3: { x: 395, y: 418, label: I("p_3"), radius: 21, fontSize: 19 },
  p4: { x: 515, y: 425, label: I("p_4"), radius: 21, fontSize: 19 },
  p5: { x: 515, y: 500, label: I("p_5"), radius: 21, fontSize: 19 },
  p6: { x: 405, y: 550, label: I("p_6"), radius: 21, fontSize: 19 },
  p7: { x: 280, y: 545, label: I("p_7"), radius: 21, fontSize: 19 },
  p8: { x: 160, y: 565, label: I("p_8"), radius: 21, fontSize: 19 }
};

const poseGraphEdges = [
  { id: "p1-p2", a: "p1", b: "p2" },
  { id: "p2-p3", a: "p2", b: "p3" },
  { id: "p3-p4", a: "p3", b: "p4" },
  { id: "p4-p5", a: "p4", b: "p5" },
  { id: "p5-p6", a: "p5", b: "p6" },
  { id: "p6-p7", a: "p6", b: "p7" },
  { id: "p7-p8", a: "p7", b: "p8" },
  { id: "loop-p1-p8", a: "p1", b: "p8", dashed: true },
  { id: "loop-p2-p6", a: "p2", b: "p6", dashed: true }
];

const steamVariables = {
  x1: { x: 760, y: 500, label: I("x_1"), radius: 21, fontSize: 19 },
  x2: { x: 895, y: 500, label: I("x_2"), radius: 21, fontSize: 19 },
  x3: { x: 1000, y: 445, label: I("x_3"), radius: 21, fontSize: 19 },
  x4: { x: 1125, y: 455, label: I("x_4"), radius: 21, fontSize: 19 },
  l1: { x: 805, y: 408, label: I("\\ell_1"), radius: 21, fontSize: 19 },
  l2: { x: 1055, y: 395, label: I("\\ell_2"), radius: 21, fontSize: 19 },
  l3: { x: 1045, y: 565, label: I("\\ell_3"), radius: 21, fontSize: 19 }
};

const steamEdges = [
  { id: "l1-x1", a: "l1", b: "x1", dashed: true },
  { id: "l1-x2", a: "l1", b: "x2", dashed: true },
  { id: "l1-x3", a: "l1", b: "x3", dashed: true },
  { id: "l2-x3", a: "l2", b: "x3", dashed: true },
  { id: "l2-x4", a: "l2", b: "x4", dashed: true },
  { id: "l3-x2", a: "l3", b: "x2", dashed: true },
  { id: "l3-x4", a: "l3", b: "x4", dashed: true },
  { id: "x1-x2", a: "x1", b: "x2" },
  { id: "x2-x3", a: "x2", b: "x3" },
  { id: "x3-x4", a: "x3", b: "x4" }
];

const slide2Elements = [
  text("section-kicker", 72, 28, 520, 22, "SECTION 1 · FACTOR-GRAPH MODELS", 12, {
    fontFamily: SANS,
    fontWeight: 800,
    color: ACCENT,
    letterSpacing: 2.1,
    role: "kicker",
    morphId: "header-kicker"
  }),
  text("slide-title", 72, 52, 1090, 50, "Four Factor-Graph Views of SLAM", 35, {
    fontWeight: 700,
    lineHeight: 1.08,
    role: "title",
    morphId: "header-title"
  }),
  text("slide-number", 1165, 33, 44, 26, "02", 14, {
    fontFamily: SANS,
    fontWeight: 800,
    color: MUTED,
    align: "right",
    letterSpacing: 1.2,
    morphId: "header-number"
  }),
  rect("title-rule", 72, 104, 1136, 2, { fill: "#D9DEDB", morphId: "header-rule" }),

  ...buildFactorGraph("canonical", landmarkSlamVariables, canonicalSlamEdges, [
    { id: "prior", target: "p1", x: 92, y: 246 }
  ], 2),
  text("canonical-odometry-arrow", 219, 255, 24, 28, "↑", 24, { align: "center", lineHeight: 1 }),
  text("canonical-odometry-label", 181, 282, 100, 22, "odometry", 15.5, { align: "center", color: MUTED }),
  text("canonical-panel-letter", 76, 329, 24, 24, "A", 13, {
    fontFamily: SANS,
    fontWeight: 900,
    color: ACCENT,
    align: "center"
  }),
  text("canonical-caption", 100, 326, 500, 28, "Landmark SLAM · odometry and observations", 19, {
    align: "center",
    fontWeight: 500,
    fx: { enter: "fade-up", order: 2 }
  }),

  ...buildFactorGraph("ba", bundleAdjustmentVariables, bundleAdjustmentEdges, [
    { id: "prior", target: "p1", x: 692, y: 246 }
  ], 3),
  text("ba-no-prior-arrow", 819, 253, 24, 30, "↑", 24, { align: "center", lineHeight: 1 }),
  text("ba-no-prior-label", 789, 281, 108, 42, "no motion<br>prior", 15.5, {
    align: "center",
    color: MUTED,
    lineHeight: 1.08
  }),
  text("ba-panel-letter", 662, 329, 24, 24, "B", 13, {
    fontFamily: SANS,
    fontWeight: 900,
    color: ACCENT,
    align: "center"
  }),
  text("ba-caption", 690, 326, 500, 52, "Bundle adjustment · image observations<br><span style=\"color:#69736F\">Monocular scale needs a separate constraint</span>", 18.5, {
    align: "center",
    fontWeight: 500,
    lineHeight: 1.18,
    fx: { enter: "fade-up", order: 3 }
  }),

  ...buildFactorGraph("pgo", poseGraphVariables, poseGraphEdges, [
    { id: "prior", target: "p1", x: 92, y: 475 }
  ], 4),
  text("pgo-loop-label", 420, 472, 112, 42, "loop<br>closure", 15, {
    align: "center",
    color: MUTED,
    lineHeight: 1.08
  }),
  text("pgo-loop-arrow", 380, 496, 34, 30, "↙", 25, { align: "center", lineHeight: 1 }),
  text("pgo-odometry-arrow", 210, 554, 24, 28, "↑", 23, { align: "center", lineHeight: 1 }),
  text("pgo-odometry-label", 176, 581, 94, 22, "odometry", 15, { align: "center", color: MUTED }),
  text("pgo-panel-letter", 76, 613, 24, 24, "C", 13, {
    fontFamily: SANS,
    fontWeight: 900,
    color: ACCENT,
    align: "center"
  }),
  text("pgo-caption", 100, 607, 500, 54, "Pose graph · relative poses<br><span style=\"color:#69736F\">Dashed links mark verified revisits</span>", 18.5, {
    align: "center",
    fontWeight: 500,
    lineHeight: 1.18,
    fx: { enter: "fade-up", order: 4 }
  }),

  ...buildFactorGraph("steam", steamVariables, steamEdges, [
    { id: "prior", target: "x1", x: 692, y: 500 }
  ], 5),
  text("steam-state-equation", 666, 552, 126, 26, I("x_i=(p_i,v_i)"), 15.5, {
    align: "center",
    color: INK,
    lineHeight: 1
  }),
  text("steam-motion-arrow", 824, 520, 24, 28, "↑", 23, { align: "center", lineHeight: 1 }),
  text("steam-motion-label", 805, 550, 125, 45, "continuous-time<br>motion prior", 15, {
    align: "center",
    color: MUTED,
    lineHeight: 1.08
  }),
  text("steam-panel-letter", 662, 613, 24, 24, "D", 13, {
    fontFamily: SANS,
    fontWeight: 900,
    color: ACCENT,
    align: "center"
  }),
  text("steam-caption", 690, 607, 500, 54, "Continuous-time trajectory and map (STEAM)<br><span style=\"color:#69736F\">Pose and velocity at each support time</span>", 18.5, {
    align: "center",
    fontWeight: 500,
    lineHeight: 1.18,
    fx: { enter: "fade-up", order: 5 }
  }),

  text("factor-graph-legend", 72, 681, 1030, 18,
    "Circles are variables. Filled dots are factors. A lone dot fixes a reference. Dashed links show observations in A, B and D, and loop closures in C.",
    13,
    { fontFamily: SANS, color: MUTED, lineHeight: 1.1 }
  ),
  text("footer-mark", 1167, 680, 41, 20, "SLAM", 11.5, {
    fontFamily: SANS,
    fontWeight: 800,
    color: ACCENT,
    align: "right",
    letterSpacing: 1.3,
    morphId: "footer-mark"
  })
];

const example = [
  text("section-kicker",72,35,1110,23,"03 · A WORKED LOOP CLOSURE",12,{fontFamily:MONO,fontWeight:800,color:"#A94F2A",letterSpacing:1.3}),
  text("slide-title",72,70,1136,58,"How does a loop closure change earlier poses?",38,{fontWeight:700}),
  text("subtitle",72,129,1136,44,"A robot moves on a line. Fix its first position at zero and give all three independent measurements equal variance.",17,{fontFamily:SANS,color:MUTED}),
  rect("equation-band",72,184,1136,111,{fill:SLAM_FILL,radius:14}),
  text("equation-label",92,201,1096,23,"SQUARED RESIDUALS  ·  OUTBOUND + RETURN + LOOP",12,{fontFamily:MONO,fontWeight:700,color:ACCENT}),
  text("objective",92,230,1096,50,I("F(x_1,x_2)=(x_1-2)^2+(x_2-x_1+1)^2+x_2^2"),26,{align:"center"}),
  ...[
    ["chain", "01 · ODOMETRY ALONE", "Move 2 m forward, then 1 m back.", [0,2,1], ["0","2","1"], "#496E87", "Both motion residuals vanish. The robot ends 1 m from the start."],
    ["loop", "02 · ADD THE REVISIT", "The loop measures zero displacement.", [0,5/3,1/3], ["0","5/3","1/3"], ACCENT, "Each residual now has magnitude 1/3 m. Both free positions move."]
  ].flatMap(([id,label,lead,xs,labels,color,explain],i)=>{
    const x=72+i*578, X=k=>x+76+xs[k]*192;
    return [
      rect(id+'-card',x,316,558,321,{fill:WHITE,stroke:"#D8DED7",strokeWidth:1,radius:14}),
      text(id+'-label',x+22,337,514,22,label,13,{fontFamily:MONO,color,fontWeight:800}),
      text(id+'-lead',x+22,371,514,35,lead,21,{fontFamily:SANS,fontWeight:600}),
      wire(id+'-axis',x+55,471,450,2,SOFT_LINE),
      ...xs.flatMap((_,k)=>[
        ellipse(id+'-marker-'+k,X(k)-7,465,14,14,{fill:color,stroke:color}),
        text(id+'-variable-'+k,X(k)-28,425,56,30,I('x_'+k),21,{align:"center",color}),
        text(id+'-value-'+k,X(k)-32,488,64,29,I(labels[k]),20,{align:"center",color})
      ]),
      text(id+'-unit',x+494,481,31,30,"m",16,{fontFamily:SANS,color:MUTED}),
      text(id+'-explain',x+22,549,514,68,explain,19,{fontFamily:SANS,lineHeight:1.35})
    ];
  }),
  wire("rule",72,669,1136,1,"#D8DED7"),
  text("chrome-home",72,684,270,20,"BAI LIPING · SLAM",10,{fontFamily:MONO,color:MUTED,link:"https://bailiping.com/slam/"}),
  text("chrome-source",365,684,550,20,"ORIGINAL EXAMPLE · OPEN THE SE(2) NOTEBOOK →",11,{fontFamily:MONO,color:ACCENT,align:"center",link:"https://bailiping.com/graph-slam/#pose-graph"}),
  text("slide-number",1060,684,148,20,"03",11,{fontFamily:MONO,color:MUTED,align:"right"})
];

const doc = {
  format: "bento/slides",
  version: 1,
  docId: "slam-autonomy-architecture-deck",
  title: "SLAM — Autonomy Architecture",
  readonly: true,
  meta: {
    author: "Liping Bai",
    subject: "Simultaneous localization and mapping",
    company: "bailiping.com"
  },
  size: { width: 1280, height: 720 },
  theme: {
    background: PAPER,
    color: INK,
    accent: ACCENT,
    fontFamily: SERIF
  },
  slides: [
    {
      id: "slam-autonomy-architecture",
      background: PAPER,
      transition: "none",
      notes: "Simultaneous localization and mapping estimates a trajectory and a map from sensor data. This is one possible autonomy architecture. Odometry gives low-latency relative motion. Recognizing a place proposes a revisit that needs geometric verification. The back end fuses accepted constraints. An incorrect closure can distort the map, so consistency with the measurements alone does not guarantee accuracy.",
      elements: slide1Elements
    },
    {
      id: "slam-factor-graph-views",
      background: PAPER,
      transition: "morph",
      notes: "These schematic graphs illustrate connectivity, not observability. The pose prior fixes a reference. Pure monocular bundle adjustment also has a scale ambiguity. The small number of observations drawn here need not suffice for a unique reconstruction. A pose graph can use relative transformations measured directly, for example by scan registration. Eliminating shared landmarks can instead induce dense correlations. The final example uses a Markov motion prior at support states. An observation between those times may touch both adjacent states.",
      elements: slide2Elements
    },
    {
      id: "slam-loop-example", background: PAPER, transition: "none",
      notes: "One-dimensional poses in metres. Anchor the first pose at zero. Independent Gaussian increments of equal variance measure +2 and −1. A verified loop measures zero net change with the same variance. Differentiate the three squared residuals to obtain 2x₁ − x₂ = 3 and −x₁ + 2x₂ = −1. Solving gives x₁ = 5/3 and x₂ = 1/3. With unequal variances the less certain constraints absorb more of the discrepancy. In multiple dimensions, orientation couples translation and rotation.",
      elements: example
    }
  ]
};

applyDeckExtensions(doc, 'slam-slides');
const routes = Object.fromEntries(doc.slides.map((s,i)=>[s.id,i]));
if (Object.keys(routes).length!==doc.slides.length) throw Error('Duplicate slide ID');
for(const [i,slide] of doc.slides.entries()){
  const ids=new Set();
  for(const el of slide.elements){
    if(ids.has(el.id)||el.x<0||el.y<0||el.x+el.w>1281||el.y+el.h>721) throw Error('Invalid element '+slide.id+'/'+el.id);
    ids.add(el.id);
    if(el.link&&!el.link.startsWith('https://')&&!Object.hasOwn(routes,el.link)) throw Error('Missing link '+el.link);
    if(el.id==='slide-number'){
      el.x=1120; el.w=88;
      el.html=String(i+1).padStart(2,'0')+' / '+doc.slides.length;
    }
  }
}

const template = await readFile(outputPath, "utf8");
const docJson = JSON.stringify(doc, null, 1).replaceAll("<", "\\u003c");
const block = /(<script type="application\/bento\+json" id="bento-doc">)[\s\S]*?(<\/script>)/;
if(!block.test(template)) throw Error("Missing Bento document");
const head = [
  '<!-- slam-head -->',
  '<link rel="canonical" href="https://bailiping.com/slam-slides/">',
  '<meta name="description" content="See where SLAM fits in a robot, read four factor graphs and solve a three-pose loop closure.">',
  '<style>.math-inline{display:inline-block;vertical-align:-.12em;line-height:1}.math-inline mjx-container{position:relative}mjx-assistive-mml{position:absolute!important;left:0!important;top:0!important;width:1px!important;height:1px!important;overflow:hidden!important;clip-path:inset(50%)}</style>',
  '<script>window.MathJax={svg:{fontCache:"local"},startup:{typeset:false}};</script>',
  '<script defer src="../mpc-detection-to-bounce-count-slides/assets/vendor/mathjax-3.2.2-tex-svg-full.js"></script>',
  '<script defer src="../assets/mathjax-dynamic.js"></script>',
  '<script>(()=>{const routes='+JSON.stringify(routes)+';function route(){const id=location.hash.replace(/^#\\/?/,"");if(Object.hasOwn(routes,id))history.replaceState(null,"",location.pathname+location.search+"#/"+routes[id]);}addEventListener("hashchange",route);route();})();</script>',
  '<!-- /slam-head -->'
].join('\n');
const output=installExtensionAssets(template
  .replace(block,(_,open,close)=>open+'\n'+docJson+'\n'+close)
  .replace(/<!-- slam-head -->[\s\S]*?<!-- \/slam-head -->\n?/,'')
  .replace('</head>',()=>head+'\n</head>'));

await writeFile(outputPath, withAuthoring(output, import.meta.url, {printSlides:true}), "utf8");
console.log(`Wrote ${outputPath}`);
