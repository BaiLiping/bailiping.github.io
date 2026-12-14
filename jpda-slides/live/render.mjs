import {contributes, horizontalDensity} from './model.mjs';

const ink = '#203129', green = '#2F6B4F', rust = '#A94F2A', blue = '#496E87';
const colors = [green, rust, blue];
const names = ['A','B','Clutter'];
const pct = p => p > 0 && p < 0.0005 ? '&lt;0.1%' : (p*100).toFixed(1)+'%';
const fixed = (x,k=2) => (Math.abs(x) < 0.5*10**(-k) ? 0 : x).toFixed(k).replace('-','−');
const tag = (x,y,label,align='middle',color='#586a61',size=14) =>
  `<text x="${x}" y="${y}" font-size="${size}" text-anchor="${align}" fill="${color}">${label}</text>`;
const axis = (x,y,x2,y2,stroke='#dce2dc') => `<path d="M${x} ${y} L${x2} ${y2}" stroke="${stroke}"/>`;
const meter = (p,color) => `<span class="meter"><i style="width:${100*p}%; background:${color}"></i></span>`;
const strip = values => `<div class="strip">${values.map((p,i) =>
  `<span style="width:${p*100}%;background:${colors[i]}"></span>`).join('')}</div>`;

export const plane = {cx:310, cy:124, scale:55, width:600, height:270};
export function scene(r) {
  const {cx,cy,scale:unit} = plane;
  const px = ([x,y]) => [cx+unit*x,cy-unit*y];
  const [x,y] = px(r.measurements[0]);
  let svg = `<title>Return at (${r.measurements[0].map(v=>fixed(v)).join(', ')}) metres</title>`;
  for (let j=-4;j<=4;j++) {
    const tx = cx+unit*j;
    svg += axis(tx,14,tx,234,j ? undefined : '#adbcb3') + tag(tx,255,j);
  }
  for (let j=-2;j<=2;j++) {
    const ty = cy-unit*j;
    svg += axis(46,ty,574,ty,j ? undefined : '#adbcb3') + tag(34,ty+5,j,'end');
  }
  svg += tag(598,255,'x (m)','end') + tag(14,86,'y (m)','middle',ink,13).replace('<text','<text transform="rotate(-90 14 86)"');
  r.tracks.forEach((t,i) => {
    const [a,b] = px(t.mean), color = colors[i];
    const radius = unit*Math.sqrt(r.updates[i].S[0][0]);
    svg += `<circle cx="${a}" cy="${b}" r="${radius}" fill="${color}" fill-opacity=".056"
      stroke="${color}" stroke-width="1.6" stroke-dasharray="6 5"/>
      <path d="M${a} ${b} L${x} ${y}" stroke="${color}" stroke-opacity=".62"
        stroke-width="${1+5*r.beta[i][1]}" />`;
  });
  r.tracks.forEach((t,i) => {
    const [a,b] = px(t.mean), [u,v] = px(r.updates[i].mean), color = colors[i];
    svg += `<circle cx="${a}" cy="${b}" r="8" fill="#fffefb" stroke="${color}" stroke-width="3"/>
      <g font-weight="700">${tag(a,b+(y>b?-20:34),names[i],'middle',color,20)}</g>
      <path d="M${u} ${v-7}l7 7-7 7-7-7Z" fill="${color}" stroke="white" stroke-width="1.4"/>`;
  });
  return svg + `<g transform="translate(${x},${y})"><circle r="14" fill="${ink}" fill-opacity=".09"
    stroke="${ink}" stroke-opacity=".44"/><circle r="6" fill="${ink}" stroke="white" stroke-width="1.8"/></g>`;
}

export function sharedResults(r) {
  const origins = [r.beta[0][1],r.beta[1][1],r.clutter[0]];
  const leading = origins.indexOf(Math.max(...origins));
  const observation = leading === 2 ? 'Clutter is the most probable origin.' :
    Math.abs(origins[0]-origins[1])<1e-10 ? 'The return fits A and B equally well.' :
    `Track ${names[leading]} is the most probable origin.`;
  return `<h2>One origin under JPDA</h2>
    <div class="origins">${origins.map((p,i)=>`<div style="color:${colors[i]}">${names[i]}<strong>${pct(p)}</strong></div>`).join('')}</div>
    ${strip(origins)}
    <p class="observation">${observation}</p>
    <h3>Independent PDA</h3>
    ${r.independent.map((row,i)=>`<div class="bar-row"><span>Track ${names[i]}</span>${meter(row[1],colors[i])}<b>${pct(row[1])}</b></div>`).join('')}
    <p class="note">Each filter considers just one track and clutter. These two probabilities can sum to more than 100%.</p>`;
}

const outcomeName = j => j ? `Return ${j}` : 'Miss';
export function eventTable(r,state) {
  const ordered = [...r.events].sort((a,b) => {
    const rank = e => e.assignment.map(j=>j||3).join('');
    return rank(a).localeCompare(rank(b));
  });
  return `<table class="events"><thead><tr><th>Track A</th><th>Track B</th><th>Weight</th><th colspan="2">Probability</th></tr></thead>
  <tbody>${ordered.map(e=>{
    const yes = contributes(e.assignment,state.target,state.outcome);
    const w = Math.exp(e.logWeight);
    return `<tr class="${yes?'included':''}" data-event="${e.id}">
      ${e.assignment.map(j=>`<td>${outcomeName(j)}</td>`).join('')}
      <td>${w<0.001?'&lt;0.001':fixed(w,3)}</td>
      <td>${meter(e.probability,yes?green:'#99aba0')}</td><td>${pct(e.probability)}</td></tr>`;
  }).join('')}</tbody></table>`;
}

export function choices() {
  return `<h2>Marginal probabilities</h2>
    <table class="choices"><thead><tr><th>Origin</th><th>Return 1</th><th>Return 2</th><th>Miss</th></tr></thead>
    <tbody>${names.map((name,t)=>`<tr><th>${name}</th>${[1,2,0].map(j=>
      `<td>${t===2 && !j ? '—' : `<button data-t="${t}" data-j="${j}"></button>`}</td>`).join('')}</tr>`).join('')}</tbody></table>
    <div id="sum" role="status"></div>`;
}

export function renderSelection(node,r,state) {
  const {target,outcome}=state;
  for (const button of node.querySelectorAll('button[data-t]')) {
    const t=Number(button.dataset.t), j=Number(button.dataset.j);
    const p=t===2?r.clutter[j-1]:r.beta[t][j];
    button.setAttribute('aria-pressed',String(t===target && j===outcome));
    button.innerHTML=pct(p);
    button.setAttribute('aria-label',`${names[t]}, ${outcomeName(j)}, ${button.textContent}`);
  }
  const matches=r.events.filter(e=>contributes(e.assignment,target,outcome));
  const total=matches.reduce((s,e)=>s+e.probability,0);
  const title=target===2?`Return ${outcome} is clutter`:
    outcome?`Track ${names[target]} produced return ${outcome}`:`Track ${names[target]} was missed`;
  node.querySelector('#sum').innerHTML=`<b>${title}</b><div>${matches.length} highlighted events<strong>${pct(total)}</strong></div><small>Computed before rounding.</small>`;
}

export function densityPlot(r) {
  const values = Array.from({length:401},(_,i)=>horizontalDensity(r,i/40-5));
  const top = Math.ceil(10*Math.max(...values.map(v=>Math.max(v.mixture,v.gaussian))))/10;
  const px = x => 316+53*x, py = y => 230-192*y/top;
  let svg = '<title>Horizontal density for track A and its Gaussian approximation</title>';
  for (let k=0;k<=4;k++) {
    const y = top*k/4;
    svg += axis(51,py(y),581,py(y))+tag(42,py(y)+5,fixed(y,3),'end',undefined,12);
  }
  for (let k=-4;k<=4;k+=2) {
    svg += axis(px(k),38,px(k),230)+tag(px(k),253,k);
  }
  svg += tag(51,20,'Density per metre','start')+tag(597,253,'x (m)','end');
  const line = key => values.map((p,i)=> (i?'L':'M')+px(i/40-5).toFixed(2)+' '+py(p[key]).toFixed(2)).join('');
  const curve = line('mixture');
  const mean = px(r.updates[0].mean[0]);
  return svg+`<path d="${curve} L581 230H51Z" fill="${green}" fill-opacity=".10"/>
    <path d="M${mean} 38 V230" stroke="${ink}" stroke-dasharray="3 4" stroke-width="1.5"/>
    <path d="${curve}" stroke="${green}" stroke-width="3" fill="none"/>
    <path d="${line('gaussian')}" stroke="${rust}" stroke-dasharray="8 5" stroke-width="2.6" fill="none"/>
    <circle cx="${mean}" cy="230" r="5" fill="${ink}"/>`;
}

export function mixtureResults(r) {
  const u=r.updates[0], variance=u.cov[0][0], within=u.base[0][0], spread=u.spread[0][0];
  return `<h2>Track A’s horizontal variance</h2>
    <div class="variance"><strong>${fixed(variance,3)}</strong> square metres</div>
    ${strip([within/variance,spread/variance])}
    <div class="terms"><span>Within branches <b>${fixed(within,3)}</b></span><span>Between means <b>${fixed(spread,3)}</b></span></div>
    <table class="branches"><thead><tr><th>Outcome</th><th>Probability</th><th>Mean (m)</th></tr></thead>
    <tbody>${u.branches.map((b,j)=>`<tr><td>${outcomeName(j)}</td><td>${pct(r.beta[0][j])}</td><td>${fixed(b.mean[0])}</td></tr>`).join('')}</tbody></table>
    <div class="mean">Weighted mean <b>${fixed(u.mean[0])} m</b></div>`;
}
