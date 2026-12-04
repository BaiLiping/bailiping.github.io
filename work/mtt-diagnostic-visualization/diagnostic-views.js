import {animationFrame, pauseAnimation} from "./animation.js?v=bp1";
import {openEtt, closeEtt} from "./bp.js?v=grbp1";
import {openGrbp, closeGrbp} from "./grbp.js";

const links = [...document.querySelectorAll(".diagnostic-nav a")];
let active;

function switchView(initial = false) {
  const link = links.find(a => a.hash === location.hash) ?? links[0];
  if (link === active) return;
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
  const number = initial && /^\d+$/.test(params.get("frame") ?? "") ? Number(params.get("frame")) : animationFrame();
  const pass = initial && /^\d+$/.test(params.get("iteration") ?? "") ? Number(params.get("iteration")) - 1 : 0;
  if (link.hash === "#bp-graph") openEtt(number, pass);
  else openGrbp(number, pass);
}

for (const link of links) {
  link.addEventListener("click", event => {
    if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey || event.button !== 0) return;
    event.preventDefault();
    if (location.hash !== link.hash) history.pushState(null, "", link.hash);
    switchView();
  });
}
window.addEventListener("hashchange", () => switchView());
window.addEventListener("popstate", () => switchView());
switchView(true);
