import {svgElement,showFields} from "./bp-controls.js";

// Each phase is computed from a batch. Serializing its eligible links is a display order.
export function appendPhase(steps, edges, kind, from, to) {
  for (const edge of edges) steps.push({...edge, kind, from, to});
}

export function createMessagePlayer(root, plot, options) {
  root.append(document.getElementById("message-player-template").content.cloneNode(true));
  const control = name => root.querySelector('[data-control="' + name + '"]');
  const play = control("play"), prev = control("previous"), next = control("next");
  const scrub = control("scrub"), scope = control("scope"), speed = control("speed");
  const smallDot = control("small-dot");
  const details = control("details"), fieldList = control("fields");
  let fields;
  function showParameters() {
    if (details.open && fields) showFields(fieldList,fields());
  }
  details.addEventListener("toggle",showParameters);
  const path = svgElement("svg", {class:"message-overlay", "aria-hidden":"true"});
  const wire = svgElement("line", {class:"message-wire"});
  const arrow = svgElement("polygon", {class:"message-head"});
  const dot = svgElement("circle", {class:"message-dot", r:5.5});
  path.append(wire, arrow, dot);
  plot.append(path);

  let context = null, steps = [], index = 0, segment = null;
  let running = false, crossingPass = false, startOnShow = false, progress = 0, raf = 0, previousTime = null;
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");

  function drawDot() {
    if (!segment) return;
    const [[x1,y1],[x2,y2]] = segment;
    const fraction = reduced.matches ? (progress < .5 ? 0 : 1) : progress;
    dot.setAttribute("cx", x1 + fraction*(x2-x1));
    dot.setAttribute("cy", y1 + fraction*(y2-y1));
    smallDot.setAttribute("cx", 8+78*fraction);
  }

  function positionOverlay() {
    segment = context && steps.length ? options.segment(steps[index]) : null;
    path.style.display = segment ? "block" : "none";
    if (!segment) return;
    const [[x1,y1],[x2,y2]] = segment;
    wire.setAttribute("x1", x1); wire.setAttribute("y1", y1);
    wire.setAttribute("x2", x2); wire.setAttribute("y2", y2);
    const length = Math.hypot(x2-x1,y2-y1) || 1;
    const dx = (x2-x1)/length, dy = (y2-y1)/length;
    const x = x1 + .72*(x2-x1), y = y1 + .72*(y2-y1);
    arrow.setAttribute("points", [[x+5*dx,y+5*dy],[x-4*dx-4*dy,y-4*dy+4*dx],
      [x-4*dx+4*dy,y-4*dy-4*dx]].map(point => point.join(",")).join(" "));
    drawDot();
  }

  function stop() {
    cancelAnimationFrame(raf);
    raf = 0; previousTime = null; running = false;
    play.textContent = "Play messages";
    play.setAttribute("aria-pressed","false");
  }

  function displayStep() {
    const step = steps[index];
    const passCount = options.passes(context.frame);
    control("iteration").textContent = passCount ? "Iteration " + (context.pass+1) + " of " + passCount : "Direct birth update";
    scrub.max = Math.max(1,steps.length);
    scrub.value = index+1;
    control("count").textContent = steps.length ? (index+1).toLocaleString() + " of " + steps.length.toLocaleString() : "0";
    play.disabled = !step;
    prev.disabled = !step || (context.pass === 0 && index === 0);
    next.disabled = !step || (context.pass === Math.max(1,passCount)-1 && index === steps.length-1);
    scrub.disabled = steps.length <= 1;
    if (step) {
      const description = options.describe(context.frame,context.pass,step);
      const {from,to,label,value,note,exact} = description;
      fields = description.fields;
      details.hidden = !fields;
      showParameters();
      control("leg").style.display = "";
      const endpoints = [step.from,step.to].map((node,i) => {
        const x = 8+78*i;
        if (["factor","birth","prior"].includes(node)) {
          return svgElement("rect",{x:x-5,y:6,width:10,height:10,fill:"white",stroke:"#40545c"});
        }
        const newTarget = node === "newborn" || context.frame.tracks[step.k]?.birthMeasurement != null;
        const color = node === "measurement" ? "#267669" : newTarget ? "#a45124" : "#3469a4";
        return svgElement("circle",{cx:x,cy:11,r:5,fill:color});
      });
      control("symbols").replaceChildren(...endpoints);
      control("route").textContent = from + " → " + to;
      control("value").textContent = label + " = " + value;
      control("value").title = exact == null ? "" : String(exact);
      control("note").textContent = note;
      scrub.setAttribute("aria-valuetext", (index+1) + " of " + steps.length + ", " + from + " to " + to);
      options.highlight(step);
    } else {
      fields = null; details.hidden = true;
      control("leg").style.display = "none";
      control("route").textContent = "No messages for this selection";
      control("value").textContent = "";
      control("note").textContent = "Choose All links to inspect this scan.";
      options.highlight(null);
    }
    positionOverlay();
  }

  function rebuild() {
    const {frame,pass,m,k} = context;
    const all = scope.value === "all";
    steps = options.steps(frame,pass,all ? null : m,all ? null : k);
    index = 0; progress = 0;
    displayStep();
  }

  function show(frame, pass, m, k) {
    root.hidden = false;
    if (context?.frame === frame && context.pass === pass && context.m === m && context.k === k) return;
    if (!crossingPass) stop();
    context = {frame,pass,m,k};
    rebuild();
    if (startOnShow) { startOnShow = false; start(); }
  }

  function clear() {
    stop(); context = null; steps = []; segment = null; startOnShow = false;
    root.hidden = true; path.style.display = "none";
  }

  function advance(delta) {
    let dest = index + delta;
    if (dest < 0 || dest >= steps.length) {
      const pass = context.pass + delta;
      if (pass < 0 || pass >= Math.max(1,options.passes(context.frame))) return false;
      crossingPass = true;
      options.setPass(pass);
      crossingPass = false;
      dest = delta < 0 ? steps.length-1 : 0;
    }
    index = dest; progress = 0;
    displayStep();
    return true;
  }

  function tick(time) {
    raf = 0;
    if (!context) return;
    if (previousTime != null) progress += Math.min(120,time-previousTime)*Number(speed.value)/900;
    previousTime = time;
    if (progress >= 1) {
      progress = 1; drawDot();
      if (!running || !advance(1)) { stop(); return; }
    } else drawDot();
    raf = requestAnimationFrame(tick);
  }

  function animate() {
    cancelAnimationFrame(raf);
    previousTime = null;
    raf = requestAnimationFrame(tick);
  }

  function start() {
    if (!steps.length) return;
    options.stopIterations();
    if (progress >= 1 && !advance(1)) {
      options.setPass(0); index = 0; progress = 0; displayStep();
    }
    running = true;
    play.textContent = "Pause messages";
    play.setAttribute("aria-pressed","true");
    animate();
  }
  play.addEventListener("click", () => { if (running) stop(); else start(); });
  for (const [button,delta] of [[prev,-1],[next,1]]) {
    button.addEventListener("click", () => {
      stop(); options.stopIterations();
      if (advance(delta)) animate();
    });
  }
  scrub.addEventListener("input", () => {
    stop(); options.stopIterations();
    index = Number(scrub.value)-1; progress = 0; displayStep(); animate();
  });
  scope.addEventListener("change", () => { if (context) { stop(); rebuild(); } });
  document.addEventListener("visibilitychange", () => { if (document.hidden) stop(); });
  new ResizeObserver(positionOverlay).observe(plot);
  clear();
  function requestPlay() { if (context) start(); else startOnShow = true; }
  return {show, clear, requestPlay};
}
