import {scanModel, stages, evidence} from "./scan-model.js?v=ett-damping1";
import {createScanDiagram, waveColors} from "./scan-diagram.js";
import {showFields} from "./bp-controls.js";

export function createScanPlayer(root, arm, nextFrame) {
  const instance = root.id;
  root.innerHTML = `
    <div class="scan-status" role="status" data-s="status"></div>
    <div data-s="body" hidden>
      <div class="scan-stages" role="group" aria-label="Jump to scan stage" data-s="stages"></div>
      <div class="scan-heading"><h3 data-s="title"></h3><span data-s="count"></span></div>
      <p class="scan-note" data-s="note"></p>
      <div class="scan-controls">
        <button type="button" class="scan-play" data-s="play">Play scan</button>
        <button type="button" aria-label="Previous transmission" data-s="prev">‹</button>
        <button type="button" aria-label="Next transmission" data-s="next">›</button>
        <input type="range" min="1" value="1" aria-label="Transmission wave" data-s="seek">
        <label>Speed <select data-s="speed"><option value=".5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option><option value="4">4×</option></select></label>
        <label data-s="pass-label" hidden>BP pass <input type="number" min="1" data-s="pass"></label>
        <label><input type="checkbox" data-s="continue"> Continue to next frame</label>
      </div>
      <canvas data-s="canvas" class="scan-canvas" role="img" aria-describedby="${instance}-legend"></canvas>
      <div id="${instance}-legend" class="scan-legend"><span><i class="scan-variable"></i>State or variable</span>
        <span><i class="scan-factor"></i>Factor</span><span><i class="scan-packet"></i>Direction of travel</span>
        <span>Shaded area shows track management.</span></div>
      <div class="scan-inspect">
        <div class="scan-filters"><label>Trace a target <select data-s="target"></select></label>
          <label>${arm==="ett" ? "Return" : "Group"} <select data-s="group"></select></label>
        </div>
        <h4 data-s="example"></h4><dl data-s="values"></dl>
      </div>
      <p class="scan-source">The run saved association messages and state snapshots. Arrows follow their dependencies. Links in each wave travel together at an illustrative speed.</p>
    </div>`;
  const el = key => root.querySelector('[data-s="'+key+'"]');
  const canvas = el("canvas");
  canvas.setAttribute("aria-label",(arm==="ett" ? "ETT" : "GrBP")+" full-scan graph. Use the stage buttons and target or measurement selectors to inspect transmissions.");
  const stageButtons = stages.map((label,i)=>{
    const b=document.createElement("button");
    b.type="button"; b.textContent=label; b.style.setProperty("--wave-color",waveColors[i]);
    b.addEventListener("click",()=>seek(model.waves.findIndex(w=>w.stage===i)));
    el("stages").append(b); return b;
  });
  let model, wanted=null, k=null, m=null, index=0, running=false, auto=false, ticket=0;
  let progress=.58, pausedProgress=null, lastTime=null, tick=0;
  const diagram = createScanDiagram(canvas,point=>{
    let group=point.m ?? null;
    if (point.z != null) group=model.ett ? point.z : model.state.members.findIndex(ids=>ids.includes(point.z));
    setFocus(point.k ?? null,group);
  });
  function adjacent(target,group) {
    if (target==null || group==null) return true;
    if (model.ett) return target < model.frame.offsets[group+1]-model.frame.offsets[group];
    return target<model.legacy || group===target-model.legacy;
  }
  function eligible(edge) {
    if (k!=null && edge.k!=null && edge.k!==k && edge.dest!==model.tracks[k].uid) {
      if (!["report","carry"].includes(model.waves[index].kind)) return false;
      let uid=model.tracks[k].uid;
      while (model.merges.has(uid)) uid=model.merges.get(uid);
      if (uid!==model.tracks[edge.k].uid) return false;
      return true;
    }
    if (m!=null && edge.m!=null && edge.m!==m) return false;
    return adjacent(k,edge.m) && adjacent(edge.k,m);
  }
  function options() {
    el("target").replaceChildren(new Option("All targets",""),...model.tracks.map((t,i)=>
      new Option((i<model.legacy ? "Legacy #" : "New #")+t.uid,i)));
    el("target").value=k ?? "";
    const name=model.ett ? "b" : "G";
    el("group").replaceChildren(new Option(model.ett ? "All returns" : "All groups",""),
      ...model.groups.flatMap((_,i)=>adjacent(k,i) ? [new Option(name+(i+1),i)] : []));
    el("group").value=m ?? "";
  }
  function setFocus(target,group) {
    k=target; m=adjacent(k,group) ? group : null;
    options(); present();
  }
  for (const key of ["target","group"]) el(key).addEventListener("change",()=>{
    const v=el(key).value, value=v==="" ? null : Number(v);
    if (key==="target") setFocus(value,m); else setFocus(k,value);
  });
  function present() {
    const wave=model.waves[index], edges=wave.edges.filter(eligible);
    root.style.setProperty("--wave-color",waveColors[wave.stage]);
    root.dataset.stage=String(wave.stage); root.dataset.wave=wave.kind;
    root.dataset.links=String(edges.length); root.dataset.index=String(index);
    root.dataset.frame=String(model.n);
    stageButtons.forEach((b,i)=>{
      if (i===wave.stage) b.setAttribute("aria-current","step");
      else b.removeAttribute("aria-current");
    });
    const pass=wave.pass==null ? "" : "Pass "+(wave.pass+1)+" of "+model.passes+" · ";
    el("title").textContent=wave.title;
    el("count").textContent=pass+edges.length.toLocaleString()+" active "+(edges.length===1 ? "link" : "links");
    el("note").textContent=wave.note;
    el("prev").disabled=index===0;
    el("next").disabled=index===model.waves.length-1;
    el("seek").value=index+1;
    el("seek").setAttribute("aria-valuetext","Wave "+(index+1)+" of "+model.waves.length+", "+pass+wave.title);
    el("pass-label").hidden=wave.pass==null;
    if (wave.pass!=null) el("pass").value=wave.pass+1;
    diagram.setWave(wave,edges);
    if (running) diagram.draw(progress);
    let sample=edges.find(e=>e.dest!=null && e.dest!==model.tracks[e.k].uid);
    sample ??= edges.find(e=>model.post[e.k]?.reported) ?? edges[0];
    if (sample) {
      const {sample:who,facts}=evidence(model,wave,sample);
      el("example").textContent=(edges.length===1 ? "Transmission" : "Example transmission")+(who ? " · "+who : "");
      showFields(el("values"),facts);
    } else {
      el("example").textContent=wave.edges.length ? "No links for this selection in this wave." : "This scan has no transmissions in this wave.";
      el("values").replaceChildren();
    }
  }
  function stop() {
    if (running) pausedProgress=progress;
    running=false; lastTime=null; cancelAnimationFrame(tick);
    el("play").textContent="Play scan"; el("play").setAttribute("aria-pressed","false");
  }
  function step(now) {
    if (!running || !model) return;
    if (lastTime!=null) {
      const duration=model.waves[index].stage===3 ? 700 : 1280;
      progress+=Math.min(now-lastTime,150)*Number(el("speed").value)/duration;
    }
    lastTime=now;
    if (progress>=1) {
      if (index===model.waves.length-1) {
        stop(); diagram.draw(1);
        if (el("continue").checked && model.n<99) nextFrame(model.n+1);
        return;
      }
      index++; progress=0; present();
    }
    diagram.draw(progress); tick=requestAnimationFrame(step);
  }
  function play() {
    if (!model || running) return;
    if (index===model.waves.length-1 && progress>=1) { index=0; pausedProgress=null; present(); }
    running=true; progress=pausedProgress ?? 0; lastTime=null;
    el("play").textContent="Pause scan"; el("play").setAttribute("aria-pressed","true");
    tick=requestAnimationFrame(step);
  }
  function seek(i) {
    if (!model) return;
    stop(); pausedProgress=null; index=Math.max(0,Math.min(model.waves.length-1,i)); progress=.58; present();
  }
  el("seek").addEventListener("input",()=>seek(Number(el("seek").value)-1));
  el("prev").addEventListener("click",()=>seek(index-1));
  el("next").addEventListener("click",()=>seek(index+1));
  el("play").addEventListener("click",()=>running ? stop() : play());
  el("pass").addEventListener("change",()=>{
    const p=Math.max(1,Math.min(model.passes,Math.round(el("pass").valueAsNumber)||1))-1;
    const kind=model.waves[index].kind;
    seek(model.waves.findIndex(w=>w.stage===3 && w.pass===p && w.kind===kind));
  });
  async function show(frame) {
    root.hidden=false;
    if (wanted===frame) { if (model && auto) { auto=false; play(); } return; }
    wanted=frame;
    const token=++ticket;
    stop(); model=null; diagram.setModel(null);
    el("body").hidden=true; el("status").hidden=false; el("status").textContent="Loading the full scan…";
    try {
      const result=await scanModel(arm,frame);
      if (token!==ticket) return;
      model=result; index=0; k=m=null; progress=.58; pausedProgress=null;
      el("seek").max=model.waves.length; el("pass").max=model.passes;
      el("continue").disabled=model.n===99;
      el("status").hidden=true; el("body").hidden=false; options();
      diagram.setModel(model); present();
      if (auto) { auto=false; play(); }
    } catch (error) {
      if (token!==ticket) return;
      console.error(error);
      wanted=null; model=null; diagram.setModel(null); el("body").hidden=true; el("status").hidden=false;
      const retry=document.createElement("button");
      retry.type="button"; retry.textContent="Retry"; retry.addEventListener("click",()=>show(frame));
      el("status").replaceChildren("The full-scan records could not be loaded. ",retry);
    }
  }
  function clear() {
    if (root.hidden && !wanted) { auto=false; return; }
    ticket++; wanted=null; model=null; auto=false; stop(); diagram.setModel(null); root.hidden=true;
    delete root.dataset.frame;
  }
  return {show,clear,requestPlay(){ auto=true; }};
}
