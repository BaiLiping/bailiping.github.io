// The same plotting coordinates drive the SVG, pointer selection and keyboard readout.
import {attenuation, HOUR} from './model.mjs';

const NS = 'http://www.w3.org/2000/svg';
export function add(node, tag, attributes, text) {
  const shape = document.createElementNS(NS, tag);
  for (const [k,v] of Object.entries(attributes)) shape.setAttribute(k, v);
  if (text !== undefined) shape.textContent = text;
  node.append(shape);
  return shape;
}

export function text(svg, x, y, value, anchor='middle', cls='') {
  return add(svg, 'text', {x,y,'text-anchor':anchor, class:cls},value);
}

function scale(svg, top, bottom, left, right, peak, divisions) {
  const raw = peak / divisions;
  const unit = 10 ** Math.floor(Math.log10(raw));
  const step = [1,2,2.5,5,10].find(v => v*unit >= raw) * unit;
  const lines = Math.ceil(peak/step - 1e-8);
  const height = bottom-top;
  const y = value => bottom - height*value/(lines*step);
  for (let i=0; i<=lines; i++) {
    const pos = y(i*step);
    add(svg,'line',{x1:left,x2:right,y1:pos,y2:pos,class:i === 0 ? 'axis' : 'grid'});
    text(svg,left-10,pos+5,Number((i*step).toPrecision(5)).toString(),'end');
  }
  add(svg,'line',{x1:left,x2:left,y1:top,y2:bottom,class:'axis'});
  return y;
}

export function histogram(svg, data, selected, format, saved) {
  const w = svg.clientWidth;
  if (w < 145 || svg.clientHeight < 120) return;
  const h = svg.clientHeight;
  const mobile = w < 600;
  const left = mobile ? 32 : 46;
  const right = w - (mobile ? 5 : 8);
  const top = mobile ? 31 : 40;
  const base = h - (mobile ? 48 : 65);
  const dx = (right-left)/48;
  const x = t => left + dx*t;
  const pad = Math.max(.55,dx*.085);
  svg.replaceChildren();
  const pattern = add(add(svg,'defs',{}),'pattern',{id:'hatch',width:6,height:6,patternUnits:'userSpaceOnUse'});
  add(pattern,'path',{d:'M-1 1L1 -1M0 6L6 0M5 7L7 5',stroke:'#c3cfda','stroke-width':1.5});
  const focus = add(svg,'rect',{id:'focus',x:x(selected),y:top,width:dx,height:base-top,class:'focus'});
  const peak = Math.max(0.5,...data.rows.map(r => r.mm ?? 0));
  const y = scale(svg,top,base,left,right,peak,mobile ? 5 : 8);
  const days = new Map();
  data.rows.forEach((r,i) => {
    const mid = x(i+.5);
    const day = format.day.format(r.start);
    if (!days.has(day)) days.set(day, [i,i]);
    days.get(day)[1] = i;
    const label = format.time.format(r.start);
    const every = w < 410 ? 12 : mobile ? 8 : w < 960 ? 6 : 3;
    if (i%every === 0) text(svg,mid,base+(mobile?18:26),label);
    if (r.mm === null) {
      add(svg,'rect',{x:x(i)+pad,y:top,width:dx-2*pad,height:base-top,fill:'url(#hatch)'});
    } else if (r.mm>0) {
      add(svg,'rect',{x:x(i)+pad,y:y(r.mm),width:dx-2*pad,height:base-y(r.mm),rx:Math.min(2,dx/5),class:r.measured?'observed':'forecast'});
    }
  });
  for (const [label,[first,last]] of days) {
    if ((last-first+1)*dx < (mobile ? 55 : 105)) continue;
    text(svg,x((first+last+1)/2),h-7,label);
  }
  const clock = x(24+(data.asOf-data.pivot)/HOUR);
  add(svg,'line',{x1:clock,x2:clock,y1:top-6,y2:base,class:'marker'});
  text(svg,clock,top-16,saved?'Snapshot':'Now','middle','hour-label');
  const mark = add(svg,'path',{class:'hour-label'});
  function select(index) {
    focus.setAttribute('x',x(index));
    const pos = x(index+.5);
    mark.setAttribute('d','M'+(pos-4)+' '+(base+2)+'h8l-4 5Z');
  }
  select(selected);
  return {select, indexAt: px => Math.max(0,Math.min(47,Math.floor((px-left)/dx)))};
}

export function lossCurve(svg, rate, distance, coeff) {
  svg.replaceChildren();
  if (svg.clientWidth < 145 || svg.clientHeight < 120 || distance === null || rate === null) return;
  const w=svg.clientWidth, h=svg.clientHeight;
  const small = w<580;
  const left = small ? 60 : 78, right=w-(small?14:22);
  const top = 20, bottom=h-(small?50:64);
  const maximum = Math.max(100,Math.ceil(rate/100)*100);
  const x = n => left + n/maximum*(right-left);
  const y = scale(svg,top,bottom,left,right,attenuation(maximum,distance,coeff),small?5:7);
  const divisions = small?5:10;
  for (let i=0; i<=divisions; i++) {
    const n=i*maximum/divisions;
    text(svg,x(n),bottom+(small?19:26),n);
    add(svg,'line',{x1:x(n),x2:x(n),y1:bottom,y2:bottom+5,class:'axis'});
  }
  text(svg,(left+right)/2,h-7,'Rain rate (mm/h)');
  const unit=text(svg,0,0,'dB');
  unit.setAttribute('transform','translate('+(small?11:15)+' '+(bottom+top)/2+') rotate(-90)');
  const points=Array.from({length:301}, (_,i) => {
    const v=i*maximum/300;
    return x(v)+','+y(attenuation(v,distance,coeff));
  });
  add(svg,'polyline',{points:points.join(' '),fill:'none',stroke:'#008f82','stroke-width':3});
  const loss=attenuation(rate,distance,coeff);
  add(svg,'line',{x1:x(rate),x2:x(rate),y1:top,y2:bottom,class:'marker'});
  add(svg,'circle',{cx:x(rate),cy:y(loss),r:6.5,fill:'#008f82'});
  return px => Math.max(0,Math.min(maximum,Math.round((px-left)/(right-left)*maximum*10)/10));
}
