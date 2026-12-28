import {add,text} from './charts.mjs?v=lte-1';
import {HOUR} from './model.mjs';
import {values} from './comparison-data.mjs?v=rh-1';

const shortDay=new Intl.DateTimeFormat('en-GB',{timeZone:'Europe/Stockholm',day:'numeric',month:'short'});
const clock=new Intl.DateTimeFormat('en-GB',{timeZone:'Europe/Stockholm',hour:'2-digit',minute:'2-digit'});

function bounds(points,humidity) {
  if (!points.length) return humidity?[0,100]:[-100,-80];
  let lo=Infinity,hi=-Infinity;
  for (const p of points) {lo=Math.min(lo,p.value);hi=Math.max(hi,p.value);}
  if (humidity) {
    // Keep percent ticks within 0–100 while making small changes visible.
    return [Math.max(0,Math.floor((lo-3)/10)*10),Math.min(100,Math.ceil((hi+3)/10)*10)];
  }
  const step=Math.max(1,Math.ceil((hi-lo)/8));
  return [Math.floor((lo-.5)/step)*step,Math.ceil((hi+.5)/step)*step];
}

export function drawComparison(svg,rows,c5) {
  const w=svg.clientWidth,h=svg.clientHeight;
  if (w<180 || !rows.length) return;
  const small=w<600, left=small?38:56, right=w-(small?6:11);
  const dx=(right-left)/rows.length;
  const x=i=>left+dx*(i+.5);
  const band=(h-52)/2;
  const dayGroups=[];
  const series=[[],[]];
  rows.forEach((r,i)=>{
    if (dayGroups[dayGroups.length-1]?.day!==r.day) dayGroups.push({day:r.day,first:i});
    dayGroups[dayGroups.length-1].last=i;
    if (r.rh!==null) series[0].push({i,value:r.rh});
    for (const s of r.signals) {
      const {signal}=values(s,c5);
      if (signal!==null) series[1].push({i,value:signal,id:s.kind+'-'+s.mhz,auto:s.kind==='c5-auto'});
    }
  });
  svg.replaceChildren();
  const pattern=add(add(svg,'defs',{}),'pattern',{id:'lte-hatch',width:5,height:5,patternUnits:'userSpaceOnUse'});
  add(pattern,'path',{d:'M-1 1L1 -1M0 5L5 0M4 6L6 4',stroke:'#c3cfda','stroke-width':1.6});
  const focus=add(svg,'rect',{class:'focus',y:29,width:Math.max(3,dx),height:h-89});
  const titles=['Relative humidity · %','ESP32-C5 · '+(c5==='input'?'input':'pilot '+c5)+' · dBFS'];
  const colors=['#087f78','#545ac2'];
  const line=(x1,y1,x2,y2,cls)=>add(svg,'line',{x1,y1,x2,y2,class:cls});
  let humidityY;
  for (let lane=0;lane<series.length;lane++) {
    const top=band*lane+32, base=band*(lane+1)-5;
    const points=series[lane], [min,max]=bounds(points,lane===0);
    const y=v=>base-(base-top)*(v-min)/(max-min);
    const color=colors[lane];
    add(svg,'rect',{x:0,y:top-23,width:10,height:10,rx:lane?5:1,fill:color});
    text(svg,17,top-13,titles[lane],'start','hour-label');
    if (lane===1) {
      if (!small) {
        text(svg,right,top-13,'Open dots · auto gain   /   Solid dots · fixed gain','end','gain-key');
      } else if (w>340) text(svg,right,top-13,'Open = auto gain','end','gain-key');
    }
    for (let j=0;j<=2;j++) {
      const v=min+(max-min)*j/2;
      line(left,y(v),right,y(v),j?'grid':'axis');
      if (points.length || !lane) text(svg,left-8,y(v)+4,Number(v.toFixed(2)),'end');
    }
    if (!points.length) {
      text(svg,(left+right)/2,(top+base)/2-8,lane?'No readings in this view':'Awaiting observations');
    }
    if (dayGroups.length<=14) for (const g of dayGroups.slice(1)) {
      line(x(g.first)-dx/2,top,x(g.first)-dx/2,base,'lte-divider');
    }
    if (lane===0) {
      humidityY=y;
      // Draw the hourly samples in one path, breaking at gaps and skipped dates.
      rows.forEach((r,i)=>{
        if (r.rh===null) {
          add(svg,'rect',{x:x(i)-dx/2,y:top,width:Math.max(1,dx),height:base-top,fill:'url(#lte-hatch)'});
        }
      });
      const consecutive=(a,b)=>a && b && rows[a.i].start+HOUR===rows[b.i].start;
      const path=points.map((p,j)=>(consecutive(points[j-1],p)?'L':'M')+x(p.i)+','+y(p.value)).join('');
      add(svg,'path',{d:path,fill:'none',stroke:color,'stroke-width':dx<2?1.2:2,'stroke-linejoin':'round'});
      points.forEach((p,j)=>{
        if (dx>=7 || (!consecutive(points[j-1],p) && !consecutive(p,points[j+1]))) {
          add(svg,'circle',{cx:x(p.i),cy:y(p.value),r:dx>=10?3.6:2.5,fill:color,stroke:'white','stroke-width':1});
        }
      });
    } else {
      const paths=new Map();
      for (const p of points) {
        const prev=paths.get(p.id);
        if (prev && rows[prev.i].start+HOUR===rows[p.i].start) {
          add(svg,'line',{x1:x(prev.i),y1:y(prev.value),x2:x(p.i),y2:y(p.value),stroke:color,'stroke-width':1.7});
        }
        paths.set(p.id,p);
      }
      for (const p of points) add(svg,'circle',{cx:x(p.i),cy:y(p.value),r:dx<2?2:small?3.7:4.7,
        stroke:p.auto?color:'white','stroke-width':p.auto?2:1,fill:p.auto?'white':color});
    }
  }
  const labY=h-26;
  if (dayGroups.length<=1 && rows.length>=6) {
    const stride=Math.ceil(rows.length/Math.max(2,Math.floor((right-left)/75)));
    for (let i=0;i<rows.length;i+=stride) {
      text(svg,Math.min(right-21,Math.max(left+17,x(i))),labY,clock.format(rows[i].start));
    }
  } else if (dayGroups.length<=Math.floor((right-left)/(small?63:85)) &&
             dayGroups.every(g=>(g.last-g.first+1)*dx>(small?43:53))) {
    for (const g of dayGroups) {
      const room=(g.last-g.first+1)*dx;
      const step=dx>=42?1:dx>=10?6:dx>=6?12:24;
      for (let k=g.first;k<=g.last;k++) {
        const hour=clock.format(rows[k].start);
        if (dx<42 && (Number(hour.slice(0,2))%step || room<75)) continue;
        if (dx<42 && (x(k)-x(g.first)<18 || x(g.last)-x(k)<16)) continue;
        text(svg,x(k),labY,hour,'middle','lte-tick');
      }
      text(svg,x((g.first+g.last)/2),h-6,shortDay.format(rows[g.first].start));
    }
  } else {
    const n=Math.min(rows.length,Math.max(2,Math.floor((right-left)/(small?68:99))));
    for (let i=0;i<n;i++) {
      const j=Math.round(i*(rows.length-1)/Math.max(n-1,1));
      const anchor=i===0?'start':i===n-1?'end':'middle';
      // Narrow filtered views can have several ticks on the same date.
      const showTime=dayGroups.length<=n;
      if (showTime) text(svg,x(j),labY,clock.format(rows[j].start),anchor,'lte-tick');
      text(svg,x(j),showTime?h-6:labY,shortDay.format(rows[j].start),anchor);
    }
  }
  const cursor=series.map((_,n)=>line(0,band*n+30,0,band*(n+1)-4,'lte-cursor'));
  const marker=add(svg,'circle',{r:4.7,fill:colors[0],stroke:'white','stroke-width':1.5});
  return {
    indexAt:px=>Math.min(rows.length-1,Math.max(0,Math.floor((px-left)/dx))),
    select(i) {
      focus.setAttribute('x',x(i)-Math.max(3,dx)/2);
      for (const line of cursor) {line.setAttribute('x1',x(i));line.setAttribute('x2',x(i));}
      const {rh}=rows[i];
      marker.setAttribute('visibility',rh===null?'hidden':'visible');
      if (rh!==null) {
        marker.setAttribute('cx',x(i));
        marker.setAttribute('cy',humidityY(rh));
      }
    }
  };
}
