import {syncAnimationFrame} from "./animation.js?v=ett-damping1";
import {createScanPlayer} from "./scan-player.js?v=ett-damping1";
import {bindIterations, numberLabel, originLabel, showFields} from "./bp-controls.js";
import {createGrbpGraph} from "./grbp-graph.js?v=messages1";
import {createMessagePlayer} from "./message-player.js";
import {describeGrbp,grbpSteps} from "./grbp-messages.js";

const el = key => document.getElementById("grbp-" + key);
const graph = createGrbpGraph(el("plot"), el("map"), select);
let dataset, pending, active = false;
let frame = null, number = 0, pass = 0, g = null, t = null;
const player = bindIterations("grbp", () => pass, () => frame.changes.length, setPass);
const workspace = el("messages").closest(".workspace");
const full = createScanPlayer(el("full"),"grbp",n=>load(n,0,true));
const messages = createMessagePlayer(el("messages"),el("plot"),{
  steps:grbpSteps,describe:describeGrbp,passes:f=>f.changes.length,setPass,stopIterations:player.stop,
  segment:graph.messageSegment,
  highlight(step) {
    const direction = (step?.from === "target" || step?.to === "measurement") ? "claim" : "kappa";
    graph.setState(frame,{pass,direction,layout:"messages",g:step ? step.m : g,t:step ? step.k : t});
  },
});

function groupBeliefs(frame, j) {
  const xi = frame.groups[j].xi;
  return frame.claim.map(rows => {
    const messages = rows[j];
    const total = messages.reduce((sum, value) => sum + value, xi);
    return messages.map(value => value / total);
  });
}

function openingSelection() {
  if (!frame.tracks.length) {
    const rs = frame.groups.map(group => group.r);
    return {g:rs.indexOf(Math.max(...rs)), t:null};
  }
  let bestRange = -1, bestBelief = -1, selected = {g:null, t:null};
  frame.groups.forEach((group, j) => {
    const beliefs = groupBeliefs(frame, j);
    frame.tracks.forEach((track, i) => {
      const values = beliefs.map(row => row[i]);
      const high = Math.max(...values), range = high - Math.min(...values);
      if (range > bestRange || (range === bestRange && high > bestBelief)) {
        bestRange = range; bestBelief = high; selected = {g:j, t:i};
      }
    });
  });
  return selected;
}

function showSelectionDetails() {
  const fields = [], outcomes = [];
  if (g != null) {
    const group = frame.groups[g];
    const sources = group.sources.map(([id,n]) => originLabel(id) + " × " + n).join(", ");
    fields.push(["Group G" + (g+1), group.members + (group.members === 1 ? " return" : " returns")],
      ["Return sources", sources], ["Local group weight ξ", group.xi]);
    outcomes.push(["Birth normalizer ι",group.iota], ["Newborn #" + group.uid + " existence",group.r],
      ["Newborn reported", group.reported ? "Yes" : "No"]);
  }
  if (t != null) {
    const track = frame.tracks[t];
    fields.push(["Legacy #" + track.uid + " birth origin",originLabel(track.origin)],
      ["Missed-detection weight β₀",frame.beta[0][t]]);
    outcomes.push(["Legacy #" + track.uid + " existence",track.r], ["Legacy reported", track.reported ? "Yes" : "No"]);
  }
  if (g != null && t != null) {
    fields.push(["Group–target weight β",frame.beta[g+1][t]]);
    outcomes.unshift(["Recomputed target → group",frame.finalClaim[g][t]]);
  }
  el("outcome").hidden = !outcomes.length;
  showFields(el("readout"), fields);
  showFields(el("final"), outcomes);
}

function showHistory() {
  const rows = document.createDocumentFragment();
  const pair = g != null && t != null;
  const beliefs = pair ? groupBeliefs(frame, g) : null;
  frame.changes.forEach((change, i) => {
    const tr = document.createElement("tr"), button = document.createElement("button");
    button.type = "button"; button.textContent = i+1;
    button.setAttribute("aria-label", "Show GrBP iteration " + (i+1));
    button.addEventListener("click", () => player.seek(i));
    tr.insertCell().append(button);
    for (const value of [pair ? frame.claim[i][g][t] : null, pair ? frame.kappa[i][g][t] : null,
                         pair ? beliefs[i][t] : null, change]) {
      const cell = tr.insertCell();
      cell.textContent = numberLabel(value);
      if (value != null) cell.title = String(value);
    }
    rows.append(tr);
  });
  el("rows").replaceChildren(rows);
  el("history").hidden = !frame.changes.length;
}

function drawPass() {
  const direction = el("direction").value, layout = el("layout").value;
  const replay = layout === "messages";
  el("graph").classList.toggle("scan-mode",layout==="full");
  workspace.classList.toggle("message-mode",replay);
  el("direction").disabled = replay || layout==="full" || !frame.changes.length;
  if (layout==="full") { messages.clear(); full.show(frame); return; }
  full.clear();
  if (replay) {
    messages.show(frame,pass,g,t);
    el("encoding").textContent = frame.changes.length
      ? "The marker follows one directed message at a time. The consistency factor Ψ relays each binary assignment ratio. Links within a phase are shown in group order."
      : "This scan has no legacy associations. Playback follows each group’s direct birth update.";
    return;
  }
  messages.clear();
  graph.setState(frame, {pass, direction, layout, g, t});
  let label;
  if (g != null && t != null) {
    const track = "#" + frame.tracks[t].uid, group = "G" + (g+1);
    label = direction === "kappa" ? group + " → " + track + "   ·   κ = " : track + " → " + group + "   ·   message = ";
    label += numberLabel(frame[direction][pass][g][t]);
  } else if (g != null) {
    const group = frame.groups[g];
    label = "G" + (g+1) + "  →  newborn #" + group.uid + "   ·   final existence " + numberLabel(group.r);
  } else if (t != null) {
    label = "Legacy #" + frame.tracks[t].uid + "   ·   " + frame.groups.length + " group links";
  } else {
    label = frame.tracks.length ? "All target–group links" : "Direct birth updates";
  }
  el("edge").textContent = label;
  if (!frame.changes.length) {
    el("encoding").textContent = "Each group supplies one newborn proposal. Select a group to inspect its returns and final birth update.";
  } else {
    const scale = direction === "kappa" ? "Darker shading shows larger κ on a scale from 0 to 1."
      : "Darker shading shows a stronger target message. A message of one is at the midpoint of the color scale.";
    el("encoding").textContent = scale + (layout === "matrix" ? " Rows are legacy targets and columns are groups."
      : " Each square Ψ links a target assignment to one group assignment.");
  }
}

function setPass(index) {
  const count = frame.changes.length;
  pass = Math.max(0, Math.min(count-1, index));
  el("pass").value = el("scrub").value = count ? pass+1 : 0;
  el("scrub").setAttribute("aria-valuetext", count ? "Iteration " + (pass+1) + " of " + count : "No iterations");
  el("prev").disabled = pass === 0;
  el("next").disabled = pass >= count-1;
  el("rows").querySelector("[aria-current]")?.removeAttribute("aria-current");
  el("rows").children[pass]?.setAttribute("aria-current","step");
  drawPass();
}

function select(groupIndex, trackIndex) {
  if (!frame) return;
  g = groupIndex; t = trackIndex;
  el("group").value = g ?? ""; el("target").value = t ?? "";
  el("clear").disabled = g == null && t == null;
  showSelectionDetails(); showHistory(); setPass(pass);
}

function showFrame(initialPass) {
  frame = dataset.frames[number];
  if (frame.frame !== number) throw new Error("GrBP frame index mismatch");
  const groups = frame.groups.length, tracks = frame.tracks.length, count = frame.changes.length;
  const returns = frame.groups.reduce((n, group) => n + group.members, 0);
  el("summary").textContent = tracks + " legacy targets · " + groups + " groups from " + returns
    + " returns · " + tracks*groups + " legacy–group links · " + (count
      ? (frame.changes.at(-1) < 1e-5 ? "converged in " : "iteration limit reached at ") + count + " iterations"
      : "direct birth update · 0 BP iterations");
  el("group").replaceChildren(new Option("All groups",""), ...frame.groups.map((group,j) =>
    new Option("G" + (j+1) + " · " + group.members + (group.members === 1 ? " return" : " returns"), j)));
  el("target").replaceChildren(new Option(tracks ? "All legacy targets" : "No legacy targets",""),
    ...frame.tracks.map((track,i) => new Option("#" + track.uid + " · " + originLabel(track.origin), i)));
  el("group").disabled = !groups;
  el("target").disabled = !tracks;
  el("layout").disabled = false;
  el("start-messages").disabled = false;
  el("start-full").disabled = false;
  el("layout").querySelector('[value="matrix"]').disabled = !count;
  if (!count && el("layout").value === "matrix") el("layout").value = "graph";
  el("timeline").hidden = !count;
  el("scrub").disabled = el("pass").disabled = el("play").disabled = count <= 1;
  el("scrub").min = el("pass").min = count ? 1 : 0;
  el("scrub").max = el("pass").max = count;
  el("total").textContent = "of " + count;
  el("load").hidden = true;
  const initial = openingSelection();
  pass = initialPass; select(initial.g, initial.t);
}

function requestPlayback() { (el("layout").value==="full" ? full : messages).requestPlay(); }

async function load(numberToShow, initialPass = 0, autoplay = false) {
  player.stop();
  messages.clear(); full.clear(); el("graph").classList.remove("scan-mode");
  if (autoplay) requestPlayback();
  number = Math.max(0, Math.min(99, numberToShow));
  el("frame").value = number;
  el("frame-prev").disabled = !number; el("frame-next").disabled = number === 99;
  syncAnimationFrame(number);
  if (dataset) { showFrame(initialPass); return; }
  const requested = number;
  el("load").hidden = false; el("load").textContent = "Loading GrBP messages…";
  try {
    if (!pending) pending = fetch("./data/grbp-bp.json").then(response => {
      if (!response.ok) throw new Error("Could not load GrBP messages");
      return response.json();
    }).then(data => {
      if (data.version !== 1 || data.frames.length !== 100) throw new Error("Invalid GrBP dataset");
      dataset = data;
    }).finally(() => { pending = null; });
    await pending;
    if (active && requested === number) showFrame(initialPass);
  } catch (error) {
    if (!active || requested !== number) return;
    console.error(error);
    const retry = document.createElement("button");
    retry.type = "button"; retry.textContent = "Retry";
    retry.addEventListener("click", () => load(number, initialPass, autoplay));
    el("load").replaceChildren("Could not load GrBP messages. ", retry);
  }
}

function selectedIndex(key) {
  const value = el(key).value;
  return value === "" ? null : Number(value);
}
el("frame").addEventListener("change", () => load(Math.round(el("frame").valueAsNumber) || 0));
el("frame-prev").addEventListener("click", () => load(number-1));
el("frame-next").addEventListener("click", () => load(number+1));
el("target").addEventListener("change", () => select(g, selectedIndex("target")));
el("group").addEventListener("change", () => select(selectedIndex("group"), t));
el("clear").addEventListener("click", () => select(null, null));
el("layout").addEventListener("change", () => { player.stop(); if (frame) drawPass(); });
el("start-full").addEventListener("click", () => {
  player.stop(); el("layout").value = "full"; full.requestPlay(); drawPass();
});
el("start-messages").addEventListener("click", () => {
  player.stop(); el("layout").value = "messages"; messages.requestPlay(); drawPass();
});
el("direction").addEventListener("change", drawPass);

export function openGrbp(frameNumber, initialPass, autoplay = false) {
  active = true;
  if (frame && frame.frame === frameNumber) {
    if (autoplay) requestPlayback();
    if (initialPass == null) drawPass(); else setPass(initialPass);
  } else load(frameNumber, initialPass, autoplay);
}

export function closeGrbp() {
  active = false; player.stop(); messages.clear(); full.clear();
}
