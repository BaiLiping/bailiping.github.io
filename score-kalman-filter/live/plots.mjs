// Shared numeric axes keep the probe aligned across the density and score.
const color = c => `var(--${c})`;
const tick = v => (Math.abs(v) < 1e-8 ? '0' : String(+v.toPrecision(Math.abs(v)<1 ? 2:3))).replace('-', '−');
const samples = (low, high, n) => Array.from({length:n+1}, (_,i) => low + (high-low)*i/n);
const line = (x1,y1,x2,y2,stroke,width=1,dash='') =>
  `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${stroke}" stroke-width="${width}" stroke-dasharray="${dash}"/>`;
const dot = (x,y,c,r=5) => `<circle cx="${x}" cy="${y}" r="${r}" fill="${color(c)}" stroke="white" stroke-width="1.6"/>`;

export function drawPlots(root, plots) {
  // Retain the pointer-capture element while dragging.
  if (root.childElementCount !== plots.length) {
    root.innerHTML = plots.map(() => '<figure><figcaption></figcaption><div class="chart"></div></figure>').join('');
  }
  plots.forEach((spec,i) => {
    const figure = root.children[i];
    const keys = spec.series.filter(s=>s.name).map(s =>
      `<span><i class="${s.scatter?'point-key':''}" style="border-color:${color(s.color)};border-top-style:${s.dash?'dashed':'solid'}"></i>${s.name}</span>`).join('');
    figure.firstChild.innerHTML = `<h3>${spec.title}</h3>${keys ? `<div class="keys">${keys}</div>` : ''}`;
    renderChart(figure.lastChild, spec, i);
  });
}

function renderChart(node, spec, id) {
  const {width:w, height:h} = node.getBoundingClientRect();
  if (w < 100 || h < 60) return;
  const left=w<470?41:51, right=w-26, top=10, bottom=h-29;
  const [a,b]=spec.range;
  const data = spec.series.map(s => s.points || samples(a,b,360).map(x=>[x,s.fn(x)]));
  const ys = data.flatMap(points => points.map(p=>p[1]));
  const cap = Math.max(.001,...ys.map(Math.abs));
  const divisions=h>240?5:spec.positive?3:2;
  const unit=10**Math.floor(Math.log10(cap/divisions));
  const bound=Math.ceil(cap*1.025/(divisions*unit)*2)*unit*divisions/2;
  const [low,high] = spec.limits || (spec.positive ? [0,bound] : [-bound,bound]);
  const X = x => left + (x-a)/(b-a)*(right-left);
  const Y = y => bottom - (y-low)/(high-low)*(bottom-top);
  const axis = `url(#plot-${id})`;
  const path = pts => pts.map(([x,y],j) => `${j?'L':'M'}${X(x).toFixed(2)},${Y(y).toFixed(2)}`).join(' ');
  let svg = `<defs><clipPath id="plot-${id}"><rect x="${left-1}" y="${top-4}" width="${right-left+2}" height="${bottom-top+9}"/></clipPath></defs>`;
  const yTicks = spec.yTicks || samples(low,high,spec.positive?divisions:4);
  for (const y of yTicks) {
    svg += line(left,Y(y),right,Y(y),'#e1e7e2');
    svg += `<text x="${left-9}" y="${Y(y)+4}" text-anchor="end">${tick(y)}</text>`;
  }
  svg += line(left,top,left,bottom,'#82998b') + line(left,bottom,right,bottom,'#82998b');
  if (low<0 && high>0) svg+=line(left,Y(0),right,Y(0),'#677f70',1.4);
  for (const x of spec.ticks || samples(a,b,w<470?4:(b===3||b===-3?6:8))) {
    svg+=line(X(x),bottom,X(x),bottom+5,'#82998b');
    svg+=`<text x="${X(x)}" y="${bottom+20}" text-anchor="middle">${tick(x)}</text>`;
  }
  svg+=`<g clip-path="${axis}">`;
  if (spec.band) {
    const [l,r] = spec.band;
    svg+=`<rect x="${X(l)}" y="${top}" width="${X(r)-X(l)}" height="${bottom-top}" fill="#f5e8df" opacity=".8"/>`;
  }
  spec.series.forEach((s,j) => {
    const points = data[j];
    if (!points.length) return;
    if (s.fill) svg+=`<path d="${path(points)} L${right},${bottom} L${left},${bottom} Z" fill="${color(s.color)}" opacity=".11"/>`;
    if (!s.scatter) svg+=`<path d="${path(points)}" fill="none" stroke="${color(s.color)}" stroke-width="${s.dash?2.3:3.1}" stroke-linejoin="round" stroke-dasharray="${s.dash?'7 5':''}"/>`;
    if (s.dots || s.scatter) for(const [x,y] of points) svg+=dot(X(x),Y(y),s.color,s.radius||4.7);
  });
  for (const m of spec.marks || []) {
    const x=X(m.x), c=m.color||'rust';
    svg+=line(x,top,x,bottom,color(c),1.8,'5 5');
    if (m.slope!=null) {
      const dx=(b-a)*.06;
      svg+=line(X(m.x-dx),Y(m.y-m.slope*dx),X(m.x+dx),Y(m.y+m.slope*dx),color(c),2.3);
    }
    if(m.y!=null) svg+=dot(x,Y(m.y),c,6.6);
  }
  node.toggleAttribute('data-probe',Boolean(spec.draggable));
  node.valueAt = clientX => {
    const ratio = (clientX-node.getBoundingClientRect().left-left)/(right-left);
    return a+(b-a)*Math.max(0,Math.min(1,ratio));
  };
  node.innerHTML = `<svg role="img" aria-label="${spec.description||spec.title}" viewBox="0 0 ${w} ${h}">${svg}</g></svg>`;
}
