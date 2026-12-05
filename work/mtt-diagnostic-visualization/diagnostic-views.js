import {animationFrame, pauseAnimation} from "./animation.js?v=ett-damping1";
import {openEtt, closeEtt} from "./bp.js?v=ett-damping1";
import {openGrbp, closeGrbp} from "./grbp.js?v=ett-damping1";

const links = [...document.querySelectorAll(".diagnostic-nav a")];
let active;

function switchView(initial = false) {
  const link = links.find(a => a.hash === location.hash) ?? links[0];
  if (link === active) return;
  const previousLayout = active && document.querySelector(active.hash+' select[id$="-layout"]');
  const followFullScan = previousLayout?.value==="full";
  if (active?.hash === "#bp-graph") closeEtt();
  if (active?.hash === "#grbp-graph") closeGrbp();
  for (const a of links) {
    document.getElementById(a.hash.slice(1)).hidden = a !== link;
    if (a === link) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  }
  active = link;
  if (link.hash === "#animation") return;
  pauseAnimation();
  const params = new URLSearchParams(location.search);
  const playbackView = ["messages","full"].includes(params.get("view"));
  const graphView = playbackView || ["graph","matrix"].includes(params.get("view"));
  if ((initial && graphView) || followFullScan) {
    document.getElementById(link.hash === "#bp-graph" ? "bp-layout" : "grbp-layout").value =
      initial && graphView ? params.get("view") : "full";
  }
  const number = initial && /^\d+$/.test(params.get("frame") ?? "") ? Number(params.get("frame")) : animationFrame();
  const pass = initial ? (/^\d+$/.test(params.get("iteration") ?? "") ? Number(params.get("iteration")) - 1 : 0) : undefined;
  const play = initial && playbackView && params.get("play") === "1"
    && !matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (link.hash === "#bp-graph") openEtt(number, pass, play);
  else openGrbp(number, pass, play);
}

for (const link of links) {
  link.addEventListener("click", event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey || event.button !== 0) return;
    event.preventDefault();
    if (location.hash !== link.hash) history.pushState({diagnosticTab:true}, "", link.hash);
    switchView();
  });
}
function followLocation() {
  const messageLink = !history.state?.diagnosticTab && ["messages","full"].includes(new URLSearchParams(location.search).get("view"));
  switchView(messageLink);
}
window.addEventListener("hashchange", followLocation);
window.addEventListener("popstate", followLocation);
switchView(true);
