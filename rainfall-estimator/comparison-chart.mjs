import {add,text} from './charts.mjs?v=lte2';
import {HOUR} from './model.mjs';
import {board, values} from './comparison-data.mjs?v=lte2';

const shortDay=new Intl.DateTimeFormat('en-GB',{timeZone:'Europe/Stockholm',day:'numeric',month:'short'});
const clock=new Intl.DateTimeFormat('en-GB',{timeZone:'Europe/Stockholm',hour:'2-digit',minute:'2-digit'});

function bounds(points, rain) {
  let lo=Infinity,hi=-Infinity;
  for (const p of points) {lo=Math.min(lo,p.value);hi=Math.max(hi,p.value);}
  if (rain) {
    const top=Math.max(.4,hi);
    const step=[.1,.2,.3,.4,.5,.75,1,1.5,2,2.5,3,4,5,10,20,50,100].find(s=>s*2>=top)??Math.ceil(top/2);
    return [0,step*2];
  }
  if (!points.length) return [-100,-80];
  const step=Math.max(1,Math.ceil((hi-lo)/8));
  return [Math.floor((lo-.5)/step)*step,Math.ceil((hi+.5)/step)*step];
}

export function drawComparison(svg,rows,c5,rx) {
  const w=svg.clientWidth,h=svg.clientHeight;
  if (w<180 || !rows.length) return;
  const small=w<600, left=small?38:56, right=w-(small?6:11);
  const dx=(right-left)/rows.length;
  const x=i=>left+dx*(i+.5);
  const band=(h-52)/3;
  const dayGroups=[];
  const series=[[],[],[]];
  rows.forEach((r,i)=>{
    if (dayGroups[dayGroups.length-1]?.day!==r.day) dayGroups.push({day:r.day,first:i});
    dayGroups[dayGroups.length-1].last=i;
    if (r.mm!==null) series[0].push({i,value:r.mm});
    for (const s of r.signals) {
      const {signal}=values(s,c5,rx);
      if (signal!==null) series[board(s)?1:2].push({i,value:signal,id:s.kind+'-'+s.mhz,auto:s.kind==='c5-auto'});
    }
  });
  svg.replaceChildren();
  const pattern=add(add(svg,'defs',{}),'pattern',{id:'lte-hatch',width:5,height:5,patternUnits:'userSpaceOnUse'});
  add(pattern,'path',{d:'M-1 1L1 -1M0 5L5 0M4 6L6 4',stroke:'#c3cfda','stroke-width':1.6});
  const focus=add(svg,'rect',{class:'focus',y:29,width:Math.max(3,dx),height:h-89});
  const titles=['Precipitation · mm','ESP32-C5 · '+(c5==='input'?'input':'pilot '+c5)+' · dBFS','Xiaomi 15 · RSRP · dBm'];
  const colors=['#087f78','#545ac2','#ad5013'];
  const line=(x1,y1,x2,y2,cls)=>add(svg,'line',{x1,y1,x2,y2,class:cls});
  for (let lane=0;lane<3;lane++) {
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
      // At archive scale retain the maximum of every screen pixel. The
      // inspection control and the CSV always use the individual hourly rows.
      const bins=new Map();
      rows.forEach((r,i)=>{
        if (r.mm===null) {
          add(svg,'rect',{x:x(i)-dx/2,y:top,width:Math.max(1,dx),height:base-top,fill:'url(#lte-hatch)'});
        } else if (r.mm>0) {
          const pixel=dx<1?Math.floor(x(i)):x(i);
          bins.set(pixel,Math.max(bins.get(pixel)??0,r.mm));
        }
      });
      const width=Math.min(32,Math.max(1,dx*.79));
      for (const [pos,mm] of bins) add(svg,'rect',{x:pos-width/2,y:y(mm),width,height:base-y(mm),rx:Math.min(width/5,2),class:'observed'});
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
      text(svg,x(j),labY,shortDay.format(rows[j].start),i===0?'start':i===n-1?'end':'middle');
    }
  }
  const cursor=[0,1,2].map(n=>line(0,band*n+30,0,band*(n+1)-4,'lte-cursor'));
  return {
    indexAt:px=>Math.min(rows.length-1,Math.max(0,Math.floor((px-left)/dx))),
    select(i) {
      focus.setAttribute('x',x(i)-Math.max(3,dx)/2);
      for (const line of cursor) {line.setAttribute('x1',x(i));line.setAttribute('x2',x(i));}
    }
  };
}
