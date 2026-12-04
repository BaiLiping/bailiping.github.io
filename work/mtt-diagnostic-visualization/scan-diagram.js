const HEIGHT = 551;
const colors = {old:"#396da2", new:"#ad5a27", obs:"#287b70", outcome:"#516b60", lost:"#847b76"};
export const waveColors = ["#2963a2","#22786d","#836021","#70539b","#b15025","#326d4b"];
const clamp = (x,min,max) => Math.max(min,Math.min(max,x));

// Coordinates are fractional across the page and fixed vertically. Each rack
// has one symbol per actual state, factor, return or output in the chosen scan.
function roleLayout(model) {
  const {ett,n} = model;
  return {
    previous:[.16,46,"Previous posterior","old"], returns:[.50,46,"Raw returns z","obs"],
    motion:[.16,97,"Motion factor","old","factor"], groups:[.50,105,"Observed groups","obs"],
    predicted:[.16,147,ett ? "Predicted state" : "Legacy state y","old"],
    legacyLocal:[.16,198,ett ? "Prior q" : "Likelihood ℓ","old","factor"],
    newLocal:[.84,198,ett ? "Birth prior q" : "Birth likelihood","new","factor"],
    legacyState:[.16,249,ett ? "Legacy state y" : "Assignment a","old"],
    newState:[.84,ett ? 249 : 105,"Newborn state ỹ","new"],
    legacyPair:[.325,295,ett ? "Factors h" : "Consistency Ψ","old","pair"],
    newPair:[.675,295,"Factors h / g","new","pair"],
    assignment:[.50,325,ett ? "Return assignment b" : "Group assignment b","obs"],
    postLegacy:[.16,383,"Legacy posterior","old"], postNew:[.84,383,"Newborn posterior","new"],
    eligible:[.25,435,"Passed gates","outcome"], pruned:[.75,ett ? 463 : 435,"Pruned","lost"],
    kept:[.25,ett ? 463 : 479,"Retained","outcome"], reported:[.25,529,"Reported","outcome"],
    carry:[.75,529,n===99 ? "End of recording" : "To frame "+(n+1),"outcome"],
  };
}

function nodePath(ctx, pos, factor, r = pos.r) {
  if (factor) ctx.rect(pos.x-r,pos.y-r,2*r,2*r);
  else { ctx.moveTo(pos.x+r,pos.y); ctx.arc(pos.x,pos.y,r,0,Math.PI*2); }
}

export function createScanDiagram(canvas, select) {
  const ctx = canvas.getContext("2d");
  const layer = document.createElement("canvas"), base = layer.getContext("2d");
  let model, roles, positions = new Map(), paths = new Map(), visibleRoles = [];
  let activeEdges = [], color, progress = .58, width = 0, ratio = 1;
  function geometry() {
    width = Math.max(1,canvas.clientWidth);
    ratio = Math.min(window.devicePixelRatio || 1,2);
    for (const surface of [canvas,layer]) {
      surface.width = Math.round(width*ratio); surface.height = Math.round(HEIGHT*ratio);
    }
    positions = new Map(); paths = new Map();
    const compact = width < 600;
    for (const [role,[x,y,,family,shape]] of Object.entries(roles)) {
      const points = model.racks[role] ?? [];
      const span = Math.min(width*.211,200);
      const columns = Math.min(points.length,Math.max(4,Math.floor(span/(compact ? 6.4 : 9))));
      const rows = Math.ceil(points.length/(columns || 1));
      const dy = Math.min(7,22/Math.max(1,rows-1));
      const dx = Math.min(compact ? 8 : 10,span/Math.max(1,columns-1));
      for (const p of points) {
        let px, py, radius;
        if (shape==="pair") {
          const count = role==="legacyPair" ? model.legacy : model.tracks.length-model.legacy;
          const row = role==="legacyPair" ? p.k : p.k-model.legacy;
          px = width*(x+(model.groups.length===1 ? 0 : (p.m/(model.groups.length-1)-.5)*.136));
          py = y+(count===1 ? 0 : (row/(count-1)-.5)*33);
          radius = clamp(Math.min(width*.13/Math.max(1,model.groups.length),34/Math.max(1,count))*.42,.65,2.4);
        } else {
          const row = Math.floor(p.index/columns), count = Math.min(columns,points.length-row*columns);
          px = width*x+((p.index%columns)-(count-1)/2)*dx;
          py = y+(row-(rows-1)/2)*dy;
          radius = clamp(Math.min(dy,dx)*.43,1.3,3.8);
        }
        positions.set(p,{x:px,y:py,r:radius,family,factor:shape==="factor" || shape==="pair"});
      }
    }
    visibleRoles = Object.keys(roles).filter(role => role!=="newPair" || model.ett)
      .filter(role => (role!=="eligible" && role!=="groups") || !model.ett);
  }
  function edgePath(edge) {
    if (paths.has(edge)) return paths.get(edge);
    const a=positions.get(edge.a), b=positions.get(edge.b), points=[a];
    if (edge.a.role==="predicted" && edge.b.role==="postLegacy") {
      const x=Math.min(a.x,b.x)*.34;
      points.push({x,y:a.y+15},{x,y:b.y-17});
    } else if (edge.a.role==="newState" && edge.b.role==="postNew" && !model.ett) {
      const x=width-(width-Math.max(a.x,b.x))*.34;
      points.push({x,y:a.y+15},{x,y:b.y-17});
    }
    points.push(b);
    let length=0;
    const segments = points.slice(1).map((end,i) => {
      const start = points[i], dx=end.x-start.x, dy=end.y-start.y;
      const size=Math.hypot(dx,dy), from=length;
      length+=size;
      return {start,dx,dy,size,from};
    });
    const path={points,segments,length};
    paths.set(edge,path); return path;
  }
  function strokeEdges(edges,stroke,alpha,lineWidth) {
    base.strokeStyle=stroke; base.globalAlpha=alpha; base.lineWidth=lineWidth;
    base.beginPath();
    for (const edge of edges) {
      const {points}=edgePath(edge);
      base.moveTo(points[0].x,points[0].y);
      for (let i=1;i<points.length;i++) base.lineTo(points[i].x,points[i].y);
    }
    base.stroke(); base.globalAlpha=1;
  }
  function label(text,x,y,size,ink,bold=false) {
    base.font=(bold ? "600 " : "")+size+"px system-ui, sans-serif";
    base.textAlign="center"; base.lineWidth=3.5; base.strokeStyle="#fff"; base.lineJoin="round";
    base.strokeText(text,x,y); base.fillStyle=ink; base.fillText(text,x,y);
  }
  function cacheLayer() {
    if (!model || !width) return;
    base.setTransform(ratio,0,0,ratio,0,0);
    base.fillStyle="#fff"; base.fillRect(0,0,width,HEIGHT);
    base.fillStyle="#f5f8f6"; base.fillRect(0,408,width,HEIGHT-408);
    base.strokeStyle="#d6e0d9"; base.lineWidth=1;
    base.beginPath(); base.moveTo(0,408); base.lineTo(width,408); base.stroke();
    const dense=[], backbone=[];
    for (const e of model.network) {
      if (e.a.role.endsWith("Pair") || e.b.role.endsWith("Pair") || (e.a.role==="groups" && e.b.role==="legacyLocal")) dense.push(e);
      else backbone.push(e);
    }
    strokeEdges(dense,"#82938d",dense.length>700 ? .075 : .22,.55);
    strokeEdges(backbone,"#8c9c96",.34,.9);
    if (activeEdges.length) strokeEdges(activeEdges,color,activeEdges.length>450 ? .15 : activeEdges.length>75 ? .29 : .55,activeEdges.length>75 ? .7 : 1.35);
    const activeNodes = new Set(activeEdges.flatMap(e=>[e.a,e.b]));
    const compact=width<600, fontSize=compact ? 10 : 12;
    for (const role of visibleRoles) {
      const [x,y,title,family,shape] = roles[role], points=model.racks[role] ?? [];
      const active=points.some(p=>activeNodes.has(p));
      for (const lit of [false,true]) {
        base.fillStyle=lit ? color : colors[family]; base.globalAlpha=lit ? 1 : .53;
        base.beginPath();
        for (const p of points) if (activeNodes.has(p)===lit) {
          const pos=positions.get(p);
          nodePath(base,pos,pos.factor);
        }
        base.fill();
      }
      base.globalAlpha=1;
      const labelY = role==="assignment" ? y+24 : y-(shape==="pair" ? 40 : 14);
      label(title,width*x,labelY,fontSize,points.length ? (active ? color : "#52635e") : "#87928e",active);
      if (!points.length && !(role==="carry" && model.n===99)) label("0",x*width,y+4,10,"#818d86");
    }
    for (const [x,title,ink] of [[.16,"Legacy targets",colors.old],[.5,"Measurements",colors.obs],[.84,"New targets",colors.new]]) {
      label(title,x*width,14,compact ? 11 : 13,ink,true);
    }
  }
  function draw(fraction = progress) {
    progress=fraction;
    if (!model || !width) return;
    ctx.setTransform(1,0,0,1,0,0); ctx.drawImage(layer,0,0);
    if (!activeEdges.length) return;
    ctx.setTransform(ratio,0,0,ratio,0,0);
    const count=activeEdges.length, dense=count>90;
    const size=count>1200 ? 1.75 : dense ? 2.45 : count>15 ? 3.2 : 4.3;
    ctx.fillStyle="#ffae42"; ctx.strokeStyle="#713509"; ctx.lineWidth=dense ? .48 : .95;
    ctx.beginPath();
    for (const e of activeEdges) {
      const {segments,length} = edgePath(e), distance = fraction*length;
      let section=segments[segments.length-1];
      for (const s of segments) if (distance<=s.from+s.size) { section=s; break; }
      const {start,dx,dy,size:len,from}=section;
      if (!len) continue;
      const t=clamp((distance-from)/len,0,1), x=start.x+t*dx, y=start.y+t*dy;
      const ux=dx/len, uy=dy/len;
      ctx.moveTo(x+ux*size*1.6,y+uy*size*1.6);
      ctx.lineTo(x-ux*size+uy*size*.86,y-uy*size-ux*size*.86);
      ctx.lineTo(x-ux*size-uy*size*.86,y-uy*size+ux*size*.86); ctx.closePath();
    }
    ctx.fill(); ctx.stroke();
  }
  function resize() {
    if (!model || canvas.clientWidth<=0) return;
    geometry(); cacheLayer(); draw();
  }
  new ResizeObserver(resize).observe(canvas);
  canvas.addEventListener("click",event=>{
    if (!model) return;
    const rect=canvas.getBoundingClientRect(), x=event.clientX-rect.left, y=(event.clientY-rect.top)*HEIGHT/rect.height;
    let best=null, nearest=9;
    for (const [p,pos] of positions) {
      const distance=Math.hypot(x-pos.x,y-pos.y);
      if (distance<nearest) { nearest=distance; best=p; }
    }
    if (best) select(best);
  });
  return {
    setModel(value) {
      model=value; activeEdges=[];
      if (model) { roles=roleLayout(model); resize(); }
      else { positions.clear(); paths.clear(); }
    },
    setWave(value,edges) {
      activeEdges=edges; color=waveColors[value.stage]; cacheLayer(); draw(.58);
    },
    draw,
  };
}
