import {svgElement as svg} from "./bp-controls.js";

const legacy = "#3469a4", group = "#267669", newborn = "#a45124", ink = "#255765";
const text = (x, y, value, anchor = "middle", attrs = {}) =>
  svg("text", {x, y, "text-anchor": anchor, ...attrs}, value);
const line = (x1, y1, x2, y2, attrs = {}) => svg("line", {x1, y1, x2, y2, ...attrs});
const square = (x, y, r, attrs = {}) => svg("rect", {x: x-r, y: y-r, width: 2*r, height: 2*r, ...attrs});

function strength(frame, pass, direction, g, t) {
  const value = frame[direction][pass][g][t];
  return direction === "kappa" ? value : value / (1 + value);
}

function shade(s) {
  return "rgb(" + [224-190*s, 238-145*s, 235-144*s].map(Math.round).join(",") + ")";
}

function selection(attributes, description) {
  const node = svg("g", {...attributes, class: "grbp-pick"});
  node.append(svg("title", {}, description));
  return node;
}

function circle(x, y, color, selected) {
  return svg("circle", {cx:x, cy:y, r:5, fill:color, stroke: selected ? "#183d44" : "white",
    "stroke-width": selected ? 2.5 : 1});
}

function networkLayout(frame, width) {
  const {tracks, groups} = frame;
  const small = width < 550;
  const start = 32, body = Math.max(168, Math.max(groups.length, tracks.length) * (small ? 21 : 24));
  const tx = small ? 54 : Math.max(84, width*.13);
  const gx = width * (small ? .64 : .69);
  const bx = small ? width-45 : width*.89;
  const trackY = i => start + (i+.5) * body / tracks.length;
  const groupY = j => start + (j+.5) * body / groups.length;
  const factorX = j => tx + (gx-tx) * (.28 + .24*(j+.5)/groups.length);
  const factorY = (j,i) => trackY(i) + ((j+.5)/groups.length-.5) * body / tracks.length * .82;
  return {small,start,body,tx,gx,bx,trackY,groupY,factorX,factorY};
}

function network(frame, state, width) {
  const {tracks, groups} = frame, {pass, direction, g, t} = state;
  const {small,start,body,tx,gx,bx,trackY,groupY,factorX,factorY} = networkLayout(frame,width);
  const drawing = document.createDocumentFragment();
  drawing.append(text(tx, 15, small ? "Legacy" : "Legacy targets", "middle", {class:"grbp-heading"}),
    text((tx+gx)*.48, 15, "Ψ", "middle", {class:"grbp-heading"}),
    text(gx, 15, "Groups", "middle", {class:"grbp-heading"}),
    text(bx, 15, "Newborns", "middle", {class:"grbp-heading"}));
  const marker = svg("marker", {id:"grbp-arrow", viewBox:"0 0 8 8", refX:7, refY:4,
    markerWidth:14, markerHeight:12, orient:"auto", markerUnits:"userSpaceOnUse"});
  marker.append(svg("path", {d:"M0 0 L8 4 L0 8 Z", fill:ink}));
  const defs = svg("defs", {}); defs.append(marker); drawing.append(defs);

  // Draw the focused neighborhood last so every selected factor and wire stays visible.
  const layers = [svg("g", {}), svg("g", {}), svg("g", {})];
  const factors = [svg("g", {}), svg("g", {}), svg("g", {})];
  groups.forEach((grp, j) => tracks.forEach((track, i) => {
    const gy = groupY(j), ty = trackY(i), fx = factorX(j), fy = factorY(j,i);
    const selected = j === g && i === t, related = j === g || i === t;
    const faded = (g != null || t != null) && !related;
    const s = strength(frame, pass, direction, j, i);
    const edge = svg("g", {opacity:faded ? .22 : 1});
    const points = [tx+","+ty, fx+","+fy, gx+","+gy].join(" ");
    edge.append(svg("polyline", {points, stroke: selected ? ink : shade(.2+.8*s),
      "stroke-width": (selected ? 2 : .8) + s*2.7, fill:"none"}));
    if (selected && state.layout !== "messages") {
      const endX = direction === "kappa" ? tx : gx, endY = direction === "kappa" ? ty : gy;
      edge.append(line(fx, fy, fx+.65*(endX-fx), fy+.65*(endY-fy),
        {stroke:ink, "stroke-width":1.5, "marker-end":"url(#grbp-arrow)"}));
    }
    const factor = selection({"data-g":j, "data-t":i}, "Legacy #" + track.uid + " · Group G" + (j+1));
    const size = selected ? 4.8 : 2.4;
    factor.append(square(fx, fy, size, {fill:"white", stroke:selected ? ink : "#788d91",
      "stroke-width":selected ? 2 : 1, opacity:faded ? .55 : 1}));
    const layer = selected ? 2 : related ? 1 : 0;
    layers[layer].append(edge);
    factors[layer].append(factor);
  }));
  drawing.append(...layers,...factors);
  tracks.forEach((track, i) => {
    const y = trackY(i), n = selection({"data-t":i}, "Legacy target #" + track.uid);
    n.append(circle(tx,y,legacy,t===i), text(tx-11, y+4, "#" + track.uid, "end", {fill:legacy}));
    drawing.append(n);
  });
  if (!tracks.length) drawing.append(text(tx, start+body/2, "No legacy tracks", "middle", {fill:"#586d70"}));
  groups.forEach((grp, j) => {
    const y = groupY(j), fx = (gx+bx)/2, chosen = j === g;
    const n = selection({"data-g":j}, "Group G" + (j+1) + " · " + grp.members + " returns · newborn #" + grp.uid);
    n.append(line(gx,y,bx,y,{stroke:chosen ? newborn : "#b7a89c", "stroke-width":chosen ? 1.8 : 1}),
      square(fx,y,4,{fill:"#fff",stroke:newborn}), line(fx-4,y+4,fx+4,y-4,{stroke:newborn}),
      circle(gx,y,group,chosen), circle(bx,y,newborn,chosen),
      text(gx-10,y+4,"G"+(j+1),"end",{fill:group}), text(bx+9,y+4,"#"+grp.uid,"start",{fill:newborn}));
    drawing.append(n);
  });
  return {drawing, height:start+body+10, width};
}

function matrix(frame, state, viewport) {
  const {tracks, groups} = frame, {pass, direction, g, t} = state;
  const x = 56, y = 44, right = 12;
  const width = Math.max(viewport, x + right + 32*groups.length);
  const step = (width-x-right) / groups.length, row = 33;
  const drawing = document.createDocumentFragment();
  drawing.append(text(x,15,"Groups","start",{class:"grbp-heading"}));
  groups.forEach((grp,j) => {
    const header = selection({"data-g":j}, "Group G"+(j+1)+" · "+grp.members+" returns");
    header.append(text(x+(j+.5)*step,y-10,"G"+(j+1),"middle",{fill:group,"font-weight":g===j?700:500}));
    drawing.append(header);
  });
  tracks.forEach((track,i) => {
    const top = y+i*row;
    const label = selection({"data-t":i}, "Legacy target #"+track.uid);
    label.append(text(x-8,top+row/2+4,"#"+track.uid,"end",{fill:legacy,"font-weight":t===i?700:500}));
    drawing.append(label);
    groups.forEach((grp,j) => {
      const chosen = i === t && j === g;
      const related = i === t || j === g;
      const n = selection({"data-g":j, "data-t":i}, "#"+track.uid+" · G"+(j+1));
      n.append(svg("rect",{x:x+j*step+1,y:top+1,width:step-2,height:row-2,
        fill:shade(strength(frame,pass,direction,j,i)),stroke:chosen ? ink : related ? "#7f9699" : "none",
        "stroke-width":chosen ? 3 : 1}));
      drawing.append(n);
    });
  });
  return {drawing, width, height:y+row*tracks.length+12};
}

export function createGrbpGraph(container, map, onSelect) {
  let frame = null, state;
  function draw() {
    if (!frame || !container.clientWidth) return;
    const render = state.layout === "matrix" && frame.tracks.length ? matrix : network;
    const {drawing, width, height} = render(frame, state, container.clientWidth);
    map.setAttribute("viewBox", [0,0,width,height].join(" "));
    map.setAttribute("width", width);
    map.setAttribute("height", height);
    map.replaceChildren(drawing);
  }
  map.addEventListener("click", event => {
    const n = event.target.closest(".grbp-pick");
    if (n) onSelect(n.hasAttribute("data-g") ? Number(n.dataset.g) : null,
                    n.hasAttribute("data-t") ? Number(n.dataset.t) : null);
  });
  // Observing width avoids redrawing in response to our own SVG height change.
  let width = 0;
  new ResizeObserver(() => {
    if (width !== container.clientWidth) { width = container.clientWidth; draw(); }
  }).observe(container);
  function messageSegment(step) {
    if (!frame || !container.clientWidth) return null;
    const s = networkLayout(frame,container.clientWidth), {m,k} = step, gy = s.groupY(m);
    const points = {measurement:[s.gx,gy],birth:[(s.gx+s.bx)/2,gy],newborn:[s.bx,gy]};
    if (k != null) {
      points.target = [s.tx,s.trackY(k)];
      points.factor = [s.factorX(m),s.factorY(m,k)];
    }
    return [points[step.from],points[step.to]];
  }
  function setState(data, selection) { frame = data; state = selection; draw(); }
  return {setState,messageSegment};
}
