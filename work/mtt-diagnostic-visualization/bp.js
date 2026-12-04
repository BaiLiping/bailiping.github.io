import {animationFrame, pauseAnimation, syncAnimationFrame} from "./animation.js?v=bp1";
import {fetchFrame, historyFor, mostVariableEdge} from "./bp-data.js";
import {createBPGraph} from "./bp-graph.js";

const el = id => document.getElementById(id);
const graph = createBPGraph(el("bp-canvas"), ({m, k}) => selectPair(m, k));
const cache = new Map();
const quantities = [
  ["belief", "Association belief", "#375f95"],
  ["existence", "Replayed existence", "#9d502b"],
  ["clutter", "Clutter belief", "#317766"],
  ["change", "Max |Δ availability|", "#6e657d"],
];
let frame = null, frameNumber = 0, pass = 0, m = null, k = null;
let series = [], timer, request, active = false;
let catalogPromise;
const trace = el("bp-trace");

function num(value) {
  if (value == null) return "—";
  if (value === -Infinity) return "−∞";
  if (value === Infinity) return "∞";
  if (value === 0 || value === 1) return String(value);
  if (value > .99999 && value < 1) return "1 − " + (1 - value).toExponential(3);
  return String(Number(value.toPrecision(6)));
}

function origin(id) { return id == null ? "unknown" : id === -1 ? "clutter" : "T" + id; }

function stop() {
  clearInterval(timer);
  timer = undefined;
  el("bp-play").textContent = "Play iterations";
}

function enableInspector(enabled) {
  for (const id of ["bp-play", "bp-pass", "bp-scrub", "bp-target", "bp-measurement", "bp-clear"]) {
    el(id).disabled = !enabled;
  }
}

function valuesTable() {
  if (!el("bp-values").open) return;
  const rows = document.createDocumentFragment();
  series.forEach((v, i) => {
    const row = document.createElement("tr");
    const button = document.createElement("button");
    button.textContent = i + 1;
    button.type = "button";
    button.setAttribute("aria-label", "Show iteration " + (i + 1));
    button.addEventListener("click", () => { stop(); setPass(i); });
    row.insertCell().append(button);
    for (const field of ["claim", "alpha", "belief", "clutter", "existence", "change"]) {
      const cell = row.insertCell();
      cell.textContent = num(v[field]);
      if (v[field] != null) cell.title = String(v[field]);
    }
    if (i === pass) row.setAttribute("aria-current", "step");
    rows.append(row);
  });
  el("bp-rows").replaceChildren(rows);
}

const svgNS = "http://www.w3.org/2000/svg";
function svgElement(name, attrs, content) {
  const node = document.createElementNS(svgNS, name);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (content != null) node.textContent = content;
  return node;
}

function plotTrace() {
  if (!frame || !active) return;
  const w = Math.max(220, trace.clientWidth), h = 160, left = 35, right = w - 24;
  const x = i => left + i / Math.max(1, series.length - 1) * (right - left);
  const y = v => 124 - v * 112;
  const svg = svgElement("svg", {viewBox: "0 0 " + w + " " + h, role: "img",
    "aria-label": "Change in beliefs and maximum availability difference across all iterations. The table gives exact values."});
  const label = (value, x, y, anchor = "middle") => svgElement("text", {
    x, y, fill: "#51656a", "font-size": 12, "text-anchor": anchor}, value);
  for (const tick of [0, .5, 1]) {
    svg.append(svgElement("line", {x1: left, x2: right, y1: y(tick), y2: y(tick), stroke: "#dce4e0"}),
      label(tick, left - 8, y(tick) + 4, "end"));
  }
  const tickCount = Math.min(Math.max(2, Math.floor(w / 125)), series.length, 7);
  for (let i = 0; i < tickCount; i++) {
    const index = Math.round(i / Math.max(1, tickCount - 1) * (series.length - 1));
    svg.append(label(index + 1, x(index), 146));
  }
  const legend = document.createDocumentFragment();
  for (const [field, name, color] of quantities) {
    const points = series.flatMap((v, i) => v[field] == null ? [] : [x(i) + "," + y(v[field])]);
    if (!points.length) continue;
    svg.append(svgElement("polyline", {points: points.join(" "), fill: "none", stroke: color,
      "stroke-width": field === "belief" ? 2.4 : 1.65,
      "stroke-dasharray": field === "change" ? "5 3" : field === "clutter" ? "2 2" : "none"}));
    const li = document.createElement("li"), swatch = document.createElement("i");
    swatch.style.borderColor = color;
    if (field === "change" || field === "clutter") swatch.style.borderTopStyle = field === "change" ? "dashed" : "dotted";
    li.append(swatch, name);
    legend.append(li);
  }
  svg.append(svgElement("line", {id: "bp-cursor", x1: x(pass), x2: x(pass), y1: 6, y2: 130,
    stroke: "#172d24", "stroke-width": 1.5}));
  svg.addEventListener("click", event => {
    const bounds = svg.getBoundingClientRect();
    const fraction = ((event.clientX - bounds.left) * w / bounds.width - left) / (right - left);
    stop(); setPass(Math.round(fraction * (series.length - 1)));
  });
  trace.replaceChildren(svg);
  el("bp-trace-legend").replaceChildren(legend);
}

function updateGraph() {
  const direction = el("bp-direction").value, layout = el("bp-layout").value;
  graph.setState({pass, direction, m, k, layout});
  const scale = direction === "alpha"
    ? "Stronger shading shows greater availability for a target, from 0 to 1."
    : "Stronger shading shows a larger claim relative to clutter. A unit claim is at the midpoint of the color scale.";
  el("bp-encoding").textContent = layout === "graph"
    ? scale + " The bar beside each target shows its replayed existence probability at this iteration."
    : scale + " Each colored cell is an eligible link. Empty cells are outside the graph.";
}

function readout() {
  const v = series[pass];
  const pairs = [];
  if (m != null && k != null) {
    const own = frame.tracks[k].birthMeasurement === m + 1;
    pairs.push(["Selected factor", own ? "g · proposing return" : "h · ordinary link"],
      ["Log claim", v.claim], ["Availability", v.alpha], ["Log availability", v.logAlpha],
      ["Association belief", v.belief]);
  }
  if (m != null) pairs.push(["Measurement clutter belief", v.clutter]);
  if (k != null) pairs.push(["Existence if updated now", v.existence]);
  pairs.push(["Max |Δ availability|", v.change]);
  const fields = document.createDocumentFragment();
  for (const [name, value] of pairs) {
    const div = document.createElement("div"), key = document.createElement("dt"), dd = document.createElement("dd");
    key.textContent = name;
    dd.textContent = typeof value === "string" ? value : num(value);
    if (typeof value === "number") dd.title = String(value);
    div.append(key, dd); fields.append(div);
  }
  el("bp-readout").replaceChildren(fields);
}

function setPass(index) {
  if (!frame) return;
  pass = Math.min(frame.passes - 1, Math.max(0, index));
  el("bp-pass").value = el("bp-scrub").value = pass + 1;
  el("bp-scrub").setAttribute("aria-valuetext", "Iteration " + (pass + 1) + " of " + frame.passes);
  el("bp-prev").disabled = pass === 0;
  el("bp-next").disabled = pass === frame.passes - 1;
  updateGraph();
  readout();
  const svg = trace.querySelector("svg"), cursor = el("bp-cursor");
  if (cursor) {
    const x = 35 + pass / Math.max(1, frame.passes - 1) * (svg.viewBox.baseVal.width - 59);
    cursor.setAttribute("x1", x); cursor.setAttribute("x2", x);
  }
  const rows = el("bp-rows");
  rows.querySelector("[aria-current]")?.removeAttribute("aria-current");
  rows.children[pass]?.setAttribute("aria-current", "step");
}

function selectPair(measurement, target) {
  if (!frame) return;
  m = measurement; k = target;
  el("bp-target").value = k ?? "";
  el("bp-measurement").value = m ?? "";
  el("bp-clear").disabled = m == null && k == null;
  series = historyFor(frame, m, k);
  plotTrace(); valuesTable(); setPass(pass);
}

function indexValue(id) {
  const value = el(id).value;
  return value === "" ? null : Number(value);
}
function adjacent(m, k) { return m == null || k == null || k < frame.offsets[m + 1] - frame.offsets[m]; }

el("bp-target").addEventListener("change", () => {
  const target = indexValue("bp-target");
  selectPair(adjacent(m, target) ? m : null, target);
});
el("bp-measurement").addEventListener("change", () => {
  const measurement = indexValue("bp-measurement");
  selectPair(measurement, adjacent(measurement, k) ? k : null);
});
el("bp-clear").addEventListener("click", () => selectPair(null, null));
el("bp-layout").addEventListener("change", () => { if (frame) updateGraph(); });
el("bp-direction").addEventListener("change", () => { if (frame) updateGraph(); });
el("bp-values").addEventListener("toggle", valuesTable);
new ResizeObserver(plotTrace).observe(trace);

function populateFrame(result, initialPass) {
  frame = result;
  graph.setFrame(frame);
  const trackOptions = [new Option("All targets", "")];
  frame.tracks.forEach((t, i) => {
    const name = i < frame.legacyCount ? "Legacy" : "New";
    trackOptions.push(new Option(name + " #" + t.uid + " · " + origin(t.origin), i));
  });
  el("bp-target").replaceChildren(...trackOptions);
  el("bp-measurement").replaceChildren(new Option("All measurements", ""),
    ...frame.measurements.map((z, i) => new Option("b" + (i + 1) + " · " + origin(z.origin), i)));
  el("bp-total").textContent = "of " + frame.passes;
  el("bp-scrub").max = el("bp-pass").max = frame.passes;
  el("bp-summary").textContent = frame.legacyCount + " legacy targets · " + (frame.tracks.length - frame.legacyCount)
    + " new targets · " + frame.measurements.length + " measurements · " + frame.offsets.at(-1).toLocaleString()
    + " eligible links · " + (frame.converged ? "converged at iteration " : "iteration limit reached at ") + frame.passes;
  el("bp-load").hidden = true;
  enableInspector(true);
  pass = Math.min(frame.passes - 1, Math.max(0, initialPass));
  const pair = mostVariableEdge(frame);
  selectPair(pair.m, pair.k);
}

async function load(number, initialPass = 0) {
  stop();
  request?.abort();
  const current = new AbortController();
  request = current;
  frameNumber = Math.min(99, Math.max(0, number));
  el("bp-frame").value = frameNumber;
  el("bp-frame-prev").disabled = frameNumber === 0;
  el("bp-frame-next").disabled = frameNumber === 99;
  syncAnimationFrame(frameNumber);
  frame = null; series = [];
  graph.setFrame(null);
  enableInspector(false);
  el("bp-prev").disabled = el("bp-next").disabled = true;
  for (const id of ["bp-readout", "bp-summary", "bp-encoding", "bp-total", "bp-trace", "bp-trace-legend", "bp-rows", "bp-target", "bp-measurement"])
    el(id).replaceChildren();
  el("bp-pass").value = el("bp-scrub").value = 1;
  const status = el("bp-load");
  status.hidden = false;
  status.textContent = "Loading frame " + frameNumber + "…";
  try {
    if (!catalogPromise) {
      catalogPromise = fetch("./data/ett-bp/index.json").then(response => {
        if (!response.ok) throw new Error("Could not load BP frame index");
        return response.json();
      }).catch(error => { catalogPromise = null; throw error; });
    }
    const [catalog, result] = await Promise.all([catalogPromise,
      cache.get(frameNumber) ?? fetchFrame(frameNumber, current.signal)]);
    if (current.signal.aborted || !active) return;
    const entry = catalog.frames[result.frame];
    if (catalog.version !== 1 || entry.frame !== result.frame || entry.passes !== result.passes ||
        entry.edges !== result.offsets.at(-1)) throw new Error("Frame does not match the BP index");
    cache.set(result.frame, result);
    if (cache.size > 3) cache.delete(cache.keys().next().value);
    populateFrame(result, initialPass);
  } catch (error) {
    if (current.signal.aborted || !active) return;
    console.error(error);
    const retry = document.createElement("button");
    retry.textContent = "Retry";
    retry.addEventListener("click", () => load(frameNumber, initialPass));
    status.replaceChildren("Could not load frame " + frameNumber + ". ", retry);
  }
}

el("bp-frame").addEventListener("change", () => load(Math.round(el("bp-frame").valueAsNumber) || 0));
el("bp-frame-prev").addEventListener("click", () => load(frameNumber - 1));
el("bp-frame-next").addEventListener("click", () => load(frameNumber + 1));
el("bp-scrub").addEventListener("input", () => { stop(); setPass(Number(el("bp-scrub").value) - 1); });
el("bp-pass").addEventListener("change", () => { stop(); setPass((Math.round(el("bp-pass").valueAsNumber) || 1) - 1); });
el("bp-prev").addEventListener("click", () => { stop(); setPass(pass - 1); });
el("bp-next").addEventListener("click", () => { stop(); setPass(pass + 1); });
el("bp-play").addEventListener("click", () => {
  if (timer !== undefined) { stop(); return; }
  if (pass === frame.passes - 1) setPass(0);
  el("bp-play").textContent = "Pause iterations";
  timer = setInterval(() => {
    setPass(pass + 1);
    if (pass === frame.passes - 1) stop();
  }, 400);
});
document.addEventListener("visibilitychange", () => { if (document.hidden) stop(); });

function switchView(initial = false) {
  const showBP = location.hash === "#bp-graph";
  el("animation").hidden = showBP;
  el("bp-graph").hidden = !showBP;
  (showBP ? el("open-bp") : el("open-animation")).setAttribute("aria-current", "page");
  (showBP ? el("open-animation") : el("open-bp")).removeAttribute("aria-current");
  if (showBP === active) return;
  active = showBP;
  if (!showBP) { stop(); request?.abort(); return; }
  pauseAnimation();
  const params = new URLSearchParams(location.search);
  const start = initial && /^\d+$/.test(params.get("frame") ?? "") ? Number(params.get("frame")) : animationFrame();
  const iteration = initial && /^\d+$/.test(params.get("iteration") ?? "") ? Number(params.get("iteration")) : 1;
  if (frame && frame.frame === start) { plotTrace(); updateGraph(); }
  else load(start, iteration - 1);
}
for (const id of ["open-animation", "open-bp"]) {
  el(id).addEventListener("click", event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey || event.button !== 0) return;
    event.preventDefault();
    if (location.hash !== el(id).hash) history.pushState(null, "", el(id).hash);
    switchView();
  });
}
window.addEventListener("hashchange", () => switchView());
window.addEventListener("popstate", () => switchView());
switchView(true);
