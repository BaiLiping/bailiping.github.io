import { createScene, formatProbability } from "./scene.js?v=ett-damping1";
import { getTrackRun, saveEttRun, selectedEttRun } from "./run-data.js?v=ett-damping1";

const byId = id => document.getElementById(id);
const workspace = byId("workspace");
const scene = createScene(byId("scene"));
const frameInput = byId("frame");
const timeline = byId("scrub");
const trackValues = byId("track-values");
let data;
const initialFrame = new URLSearchParams(location.search).get("frame");
let frameIndex = /^\d+$/.test(initialFrame ?? "") ? Math.min(99,Number(initialFrame)) : 0;
let method = "ett";
let loadedRun, loadId = 0;
let timer;

function ellipseAxes([xx, xy, yy]) {
  const gap = Math.hypot(xx - yy, 2 * xy);
  const axes = [xx + yy + gap, xx + yy - gap];
  return axes.map(value => Math.sqrt(Math.max(0, value / 2) * 5.99146).toFixed(2)).join(" × ");
}

function updateTable() {
  if (!data || !trackValues.open) return;
  const fragment = document.createDocumentFragment();
  for (const track of data.frames[frameIndex][method]) {
    const row = document.createElement("tr");
    const origin = track.origin == null ? "Unknown" : track.origin === -1 ? "Clutter" : "T" + track.origin;
    for (const value of [track.uid, origin, formatProbability(track.r), track.x.toFixed(2),
      track.y.toFixed(2), ellipseAxes(track.extent), ellipseAxes(track.cov), track.reported ? "Yes" : "No"]) {
      row.insertCell().textContent = value;
    }
    fragment.append(row);
  }
  byId("track-rows").replaceChildren(fragment);
}

function displayFrame(index) {
  if (!data) return;
  frameIndex = Math.max(0, Math.min(data.frames.length - 1, index));
  const frame = data.frames[frameIndex];
  const tracks = frame[method];
  frameInput.value = frame.frame;
  timeline.value = frameIndex;
  timeline.setAttribute("aria-valuetext", "Frame " + frame.frame);
  byId("previous").disabled = frameIndex === 0;
  byId("next").disabled = frameIndex === data.frames.length - 1;
  const reported = tracks.filter(track => track.reported).length;
  byId("frame-summary").textContent = tracks.length + " track candidates · " + reported + " reported · "
    + frame.truth.length + " visible true targets · " + frame.returns.length + " radar returns";
  scene.setFrame(frameIndex, method);
  updateTable();
}

function stop() {
  window.clearInterval(timer);
  timer = undefined;
  byId("play").textContent = "Play";
}

function play() {
  if (frameIndex === data.frames.length - 1) displayFrame(0);
  byId("play").textContent = "Pause";
  timer = window.setInterval(() => {
    displayFrame(frameIndex + 1);
    if (frameIndex === data.frames.length - 1) stop();
  }, 1000 / Number(byId("speed").value));
}

function seek(index) {
  stop();
  displayFrame(index);
}

export function animationFrame() { return frameIndex; }
export function pauseAnimation() { stop(); }
export function syncAnimationFrame(index) {
  if (!data) frameIndex = index;
  else seek(index);
}
export function syncEttRun(run) {
  loadAnimation(run==="damped" ? "ett-damped" : "ett");
}

byId("play").addEventListener("click", () => timer === undefined ? play() : stop());
byId("previous").addEventListener("click", () => seek(frameIndex - 1));
byId("next").addEventListener("click", () => seek(frameIndex + 1));
byId("speed").addEventListener("change", () => {
  if (timer !== undefined) { stop(); play(); }
});
timeline.addEventListener("input", () => seek(Number(timeline.value)));
frameInput.addEventListener("change", () => {
  const value = frameInput.valueAsNumber;
  seek(Number.isFinite(value) ? Math.round(value) : frameIndex);
});
byId("methods").addEventListener("change", event => {
  const tracker=event.target.value;
  if (tracker!=="grbp") saveEttRun(tracker==="ett-damped" ? "damped" : "undamped",frameIndex);
  loadAnimation(tracker);
});
trackValues.addEventListener("toggle", updateTable);
document.addEventListener("visibilitychange", () => { if (document.hidden) stop(); });

byId("zoom-in").addEventListener("click", () => scene.zoomBy(1.5));
byId("zoom-out").addEventListener("click", () => scene.zoomBy(1 / 1.5));
byId("fit").addEventListener("click", () => scene.fit());
byId("track-tags").addEventListener("change", event => scene.setTags(event.target.checked));

function updateFullscreen() {
  const expanded = workspace === document.fullscreenElement || workspace.classList.contains("expanded");
  byId("expand").setAttribute("aria-pressed", String(expanded));
  byId("expand").textContent = expanded ? "Exit full screen" : "Full screen";
  document.body.classList.toggle("map-expanded", expanded);
}

document.addEventListener("fullscreenchange", updateFullscreen);
byId("expand").addEventListener("click", async () => {
  if (document.fullscreenElement === workspace) {
    await document.exitFullscreen();
  } else if (workspace.classList.contains("expanded")) {
    workspace.classList.remove("expanded");
  } else {
    try { await workspace.requestFullscreen(); }
    catch { workspace.classList.add("expanded"); }
  }
  updateFullscreen();
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && workspace.classList.contains("expanded")) {
    workspace.classList.remove("expanded");
    updateFullscreen();
    byId("expand").focus();
  }
});

async function loadAnimation(tracker) {
  const status = byId("load-state");
  const run = tracker==="ett-damped" ? "damped" : "undamped";
  const token=++loadId;
  byId("methods").querySelector('[value="'+tracker+'"]').checked=true;
  byId("methods").disabled=false;
  method=tracker==="grbp" ? "grbp" : "ett";
  if (data && loadedRun===run) { displayFrame(frameIndex); return; }
  stop(); data=null;
  status.hidden=false; status.textContent="Loading diagnostic tracks…";
  byId("frame-summary").replaceChildren(); byId("track-rows").replaceChildren();
  for (const id of ["frame","scrub","play","previous","next","speed","track-tags"]) byId(id).disabled=true;
  try {
    const result = await getTrackRun(run);
    if (token!==loadId) return;
    if ((result.source.newWeight ?? 1)!==(run==="damped" ? .5 : 1)) throw new Error("Track run mismatch");
    data=result; loadedRun=run;
    scene.setData(data,method);
    byId("run-info").textContent = "Trial " + data.trial + " · BS" + data.bs + " · " + data.frames.length + " frames";
    timeline.max = frameInput.max = data.frames.length - 1;
    for (const id of ["methods", "frame", "scrub", "play", "speed", "track-tags"]) byId(id).disabled = false;
    displayFrame(frameIndex);
    status.hidden = true;
  } catch (error) {
    if (token!==loadId) return;
    console.error(error);
    const retry=document.createElement("button");
    retry.type="button"; retry.textContent="Retry"; retry.addEventListener("click",()=>loadAnimation(tracker));
    status.replaceChildren("The diagnostic tracks could not be loaded. ",retry);
  }
}

syncEttRun(selectedEttRun());
