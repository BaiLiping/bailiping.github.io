import {BS, UE, SP, segments, closest} from './model.mjs';

export const ink = '#091d56', blue = '#074af1', sky = '#418fff', orange = '#fa7309', teal = '#007d79';
const rad = Math.PI / 180;
export const mix = (a,b,t) => a.map((v,i)=>v+(b[i]-v)*t);
const tag = (name, attributes, body='') => '<'+name+' '+attributes+'>'+body+'</'+name+'>';
const distance2d=([x,y],[a,b])=>Math.hypot(x-a,y-b);
const xy = ([x,y]) => x.toFixed(2)+','+y.toFixed(2);
const circle = ([x,y],r,fill,stroke='none',width=1) =>
  tag('circle',`cx="${x}" cy="${y}" r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="${width}"`);
const line = (p,q,color,width,extra='') =>
  tag('path',`d="M${xy(p)} L${xy(q)}" stroke="${color}" stroke-width="${width}" fill="none" stroke-linecap="round" ${extra}`);
const group = (p,scale,body) => tag('g',`transform="translate(${xy(p)}) scale(${scale})"`,body);
const tower = `<g stroke="#091d56" stroke-linejoin="round" fill="none" stroke-linecap="round">
  <path d="M-19 38 0-30 19 38M-17 31 12 13-7-5 3-17M17 31-12 13 7-5-3-17" stroke-width="2.6"/>
  <path d="M-11-34q-3-8 6-14M11-34q3-8-6-14M-21-31q-5-17 11-25M21-31q5-17-11-25" stroke-width="3"/>
  <circle cy="-29" r="5.8" fill="#091d56"/></g>`;
const phone = `<rect x="-13" y="-21" width="26" height="42" rx="5" stroke="#061d61" stroke-width="2" fill="#0c49f2"/>
  <rect x="-10" y="-15" width="20" height="29" rx="1" fill="#4a99ff"/><path d="M-3-18H3" stroke="#aaddff" stroke-width="1.6"/>
  <circle cy="17.4" r="1.65" fill="white"/>`;
function diamond(p,r,color){
  return group(p,r,`<path d="M0 -1 1 0 0 1 -1 0Z" fill="${color}" stroke="white" stroke-width=".2"/>`);
}

// Orthographic projection. Fit the full set of possible endpoints so moving
// the single-path split doesn't move the camera.
function camera(width,height,az,el,vertices,scale,step){
  const c=Math.cos(rad*az), s=Math.sin(rad*az), C=Math.cos(rad*el), S=Math.sin(rad*el);
  const rotate = ([x,y,z])=>[x*c+y*s, (x*s-y*c)*S-z*C];
  const projected = vertices.map(rotate);
  const xs=projected.map(v=>v[0]), ys=projected.map(v=>v[1]);
  const l=Math.min(...xs), r=Math.max(...xs), t=Math.min(...ys), b=Math.max(...ys);
  const dx=Math.max(1,r-l), dy=Math.max(1,b-t);
  const marginX=Math.max(46*scale, width*.115);
  const marginY=Math.max((step===1?60:42)*scale,height*.12);
  const k=Math.min((width-2*marginX)/dx,(height-2*marginY)/dy);
  const project = p=>{
    const [x,y]=rotate(p);
    return [width/2+k*(x-(l+r)/2),height*.49+k*(y-(b+t)/2)];
  };
  const lift=step===0||step===1||step===6 ? Math.max(0,61*scale-project(BS)[1]) : 0;
  return {project:p=>{const [x,y]=project(p);return [x,y+lift]},rotate,k};
}

function floor(W,H,cam,plane,top){
  const {project,k}=cam;
  const step = k>36 ? 1 : k>15 ? 2 : k>6 ? 5 : k>3 ? 10 : k>1.5 ? 20 : 40;
  const paths=[];
  for (let d=-600;d<=600;d+=step){
    paths.push('M'+xy(project([d,-650,plane]))+'L'+xy(project([d,650,plane])),
               'M'+xy(project([-650,d,plane]))+'L'+xy(project([650,d,plane])));
  }
  return `<defs><linearGradient id="floor-color" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="0" y2="${H}">
    <stop stop-color="#8ac4ff" stop-opacity="${top ? .17 : 0}"/>
    <stop offset=".46" stop-color="#8ac4ff" stop-opacity="${top ? .31 : .1}"/>
    <stop offset=".79" stop-color="#8ac4ff" stop-opacity=".48"/>
    <stop offset="1" stop-color="#8ac4ff" stop-opacity=".07"/>
  </linearGradient></defs>
  <path d="${paths.join('')}" fill="none" stroke="url(#floor-color)" stroke-width="1"/>`;
}

// Project the 3D sample covariance into screen coordinates. The two
// eigenvalues of R cov Rᵀ give the squared radii of the 1σ silhouette.
function spreadEllipse({rotate,project,k},{mean,cov}){
  const axes=[[1,0,0],[0,1,0],[0,0,1]].map(rotate);
  const entry=(i,j)=>cov.reduce((sum,row,a)=>sum+axes[a][i]*
    row.reduce((s,v,b)=>s+v*axes[b][j],0),0);
  const xx=entry(0,0), yy=entry(1,1), xy=entry(0,1);
  const delta=Math.hypot(xx-yy,2*xy);
  const rx=k*Math.sqrt(Math.max(0,(xx+yy+delta)/2));
  const ry=k*Math.sqrt(Math.max(0,(xx+yy-delta)/2));
  const angle=Math.atan2(2*xy,xx-yy)/(2*rad);
  const [x,y]=project(mean);
  return tag('ellipse',`cx="${x}" cy="${y}" rx="${rx}" ry="${ry}" transform="rotate(${angle} ${x} ${y})" fill="${teal}" fill-opacity=".08" stroke="${teal}" stroke-width="1.8" stroke-opacity=".85"`);
}

function axes(rotate,H,scale,top){
  let markup='';
  for (const [vec,name] of [[[1,0,0],'x'],[[0,1,0],'y'],[[0,0,1],'z']]){
    if(top && name==='z')continue;
    const [x,y]=rotate(vec), len=Math.hypot(x,y);
    const dx=x/len, dy=y/len, tip=[x*42,y*42];
    markup+=line([0,0],tip,ink,1.7);
    markup+=tag('path',`fill="${ink}" d="M${xy(tip)}l${xy([-dx*7+dy*3,-dy*7-dx*3])}l${xy([-dy*6,dx*6])}Z"`);
    markup+=tag('text',`x="${tip[0]+dx*10}" y="${tip[1]+dy*10+4}" text-anchor="middle" fill="${ink}" font-size="15"`,name);
  }
  return group([57*scale,H-(top?18:43)*scale],scale,markup);
}

export function geometry(W,H,state){
  const {step,path,cam,split,scene,trial,pair,sample,map,best}=state;
  const top=cam.el===90;
  const scale=Math.min(1.14,Math.max(.65,W/760),H/330);
  const lines=step>=1&&step<=3 ? segments(scene,trial.alpha,trial.bias,sample) : [];
  const gap=step===2 ? trial.pairs[10*sample+pair] : null;
  const ends=({start,end})=>[start,end];
  let fit=[BS,...SP,UE], fitted;
  if(step===1) fit=[BS,...(state.all ? lines : [lines[path]]).flatMap(ends)];
  if(step===2) fit=[...ends(lines[gap.i]),...ends(lines[gap.j])];
  if(step===3) fit=[UE,...lines.flatMap(ends),...trial.points];
  if(step===5){
    if(best.points.every(p=>Math.hypot(...p.map((x,i)=>x-best.mean[i]))<1e-6)){
      fitted=segments(scene,best.alpha,best.bias);
      fit=[UE,best.mean,...fitted.flatMap(ends)];
    }else{
      fit=[UE,best.mean,...best.points];
    }
  }
  const focus=state.focus??-1;
  let rays;
  if(step===6){
    fit.push(best.mean,...map.map(x=>x.mean));
    if(focus>=0){
      const {end,rho,v}=segments(scene,best.alpha,best.bias)[focus];
      const other=best.mean.map((x,i)=>x+rho*v[i]);
      rays={end,other,...closest(BS,end,best.mean,other)};
      fit.push(end,other);
    }
  }
  const bottom=Math.min(...fit.map(x=>x[2]));
  const plane=step===5 ? bottom-(fitted?2:1) : Math.min(-15,bottom)-2;
  const foot=([x,y])=>[x,y,plane];
  if(step===5) fit.push(foot(UE),foot(best.mean));
  const view=camera(W,H,cam.az,cam.el,fit,scale,step);
  const P=view.project;
  let art=floor(W,H,view,plane,top);
  const size=Math.max(12,scale*16);
  const labels=[], obstacles=[];
  function label(p,name,side='above',color=ink){
    labels.push({p:P(p),name,side,color});
  }
  function mark(p,r,color,outline='white'){
    art+=circle(P(p),r*scale,color,outline,1.5*scale);
    obstacles.push([...P(p),r*scale+1]);
  }
  function stroke(p,q,color,w,extra=''){
    art+=line(P(p),P(q),color,w*Math.max(.77,scale),extra);
  }
  function drop(p,color='#68aaf0',width=1){
    if(!top)stroke(p,foot(p),color,width,'stroke-dasharray="3 4" opacity=".8"');
  }
  function station(){
    art+=group(P(BS),scale,tower);
    obstacles.push([...P(BS),36*scale]);
    label(BS,'BS','tower');
  }
  function receiver(p,name='UE'){
    art+=group(P(p),scale,phone);
    obstacles.push([...P(p),20*scale]);
    label(p,name,'phone');
  }
  function locus(i,color){
    const l=lines[i];
    stroke(l.start,l.end,color,2.7);
    mark(l.start,4.4,'white',color);
    mark(l.end,4.4,'white',color);
    const [x]=P(l.end),[a]=P(l.start);
    label(l.end,'L'+(i+1),x<a?'left':'above',color===sky?'#174b99':color);
  }
  if(step===0){
    SP.forEach(p=>drop(p));
    for(const i of [...SP.keys()].filter(i=>i!==path).concat(path)){
      const color=i===path?orange:sky, w=i===path?3.3:1.55;
      stroke(BS,SP[i],color,w);
      stroke(SP[i],UE,color,w);
      mark(SP[i],7.2,color);
      label(SP[i],'S'+(i+1),i===1?'left':'above');
    }
    station();
    receiver(UE);
  }else if(step===1){
    const {start,end}=lines[path];
    const sp=mix(BS,end,split), user=mix(start,end,split);
    if(state.all)lines.forEach((l,i)=>{
      if(i===path)return;
      stroke(l.start,l.end,sky,1.9,'opacity=".72"');
      mark(l.start,3.8,'white',sky);mark(l.end,3.8,'white',sky);
      label(l.end,'L'+(i+1),'above','#174b99');
    });
    drop(sp);drop(user);
    stroke(BS,end,'#6984ad',1.8,'stroke-dasharray="5 6"');
    stroke(start,end,blue,3.8);
    stroke(BS,sp,orange,3.1);stroke(sp,user,orange,3.1);
    mark(start,5.2,'white',blue);mark(end,5.2,'white',blue);
    label(start,'start','below',blue);label(end,'end','above',blue);
    station();
    if(distance2d(P(sp),P(BS))>20*scale)mark(sp,7,orange);
    if(distance2d(P(sp),P(BS))>42*scale&&distance2d(P(sp),P(user))>34*scale)label(sp,'S'+(path+1));
    if(Math.min(distance2d(P(start),P(user)),distance2d(P(end),P(user)))<24*scale){
      mark(user,10,'none',teal);
      label(user,'UE candidate','left',teal);
    }else receiver(user,'UE candidate');
  }else if(step===2){
    locus(gap.i,blue);locus(gap.j,teal);
    stroke(gap.p,gap.q,'white',7);stroke(gap.p,gap.q,orange,4);
    mark(gap.p,5,orange);mark(gap.q,5,orange);
    art+=diamond(P(gap.mid),9*scale,ink);
    label(gap.mid,gap.d<.005?'Meeting point':'Midpoint','below');
  }else if(step===3){
    lines.forEach((l,i)=>locus(i,i===path?ink:'#2876dd'));
    for(const mid of trial.points)art+=circle(P(mid),3.7*scale,orange,'white',.6);
    mark(UE,9,'none',ink);
    art+=diamond(P(trial.mean),10*scale,teal);

  }else if(step===5){
    if(fitted){
      for(const {start,end} of fitted){
        stroke(start,end,sky,2,'opacity=".45"');
        mark(start,3.4,'white',sky);mark(end,3.4,'white',sky);
      }
    }else{
      art+=spreadEllipse(view,best);
      drop(UE,ink,1.5);
      if(!top)mark(foot(UE),4,'white',ink);
    }
    drop(best.mean,teal,1.5);
    if(!top)mark(foot(best.mean),4,teal);
    art+=tag('g','opacity=".85"',best.points.map(p=>circle(P(p),4.3*scale,orange,'white',.85)).join(''));
    if(fitted)mark(best.mean,14,orange);
    mark(UE,10,'white',ink);
    art+=diamond(P(best.mean),11.5*scale,teal);
    obstacles.push([...P(best.mean),12*scale]);
    if(fitted)label(best.mean,'UE = truth','below');
    else{
      label(UE,'True UE','left');
      label(best.mean,'UE estimate','below',teal);
    }
  }else if(step===6){
    if(rays){
      stroke(BS,rays.end,blue,2,'stroke-dasharray="6 5"');
      stroke(best.mean,rays.other,teal,2,'stroke-dasharray="6 5"');
      stroke(BS,rays.p,blue,3.2);
      stroke(best.mean,rays.q,teal,3.2);
      stroke(rays.p,rays.q,orange,3.2);
    }
    for(const [i,s] of map.entries()){
      if(rays)continue;
      drop(s.mean);
      stroke(BS,s.mean,sky,1.6);stroke(s.mean,best.mean,sky,1.6);
      if(scene.noise)stroke(SP[i],s.mean,orange,2.5);
    }
    for(const [i,s] of map.entries()){
      if(rays&&i!==focus)continue;
      mark(SP[i],9.5,'white',ink);
      mark(s.mean,6.6,blue);
      label(s.mean,'S'+(i+1),i===1?'left':'above');
    }
    if(scene.noise)stroke(UE,best.mean,orange,2.5);
    mark(UE,10,'white',ink);
    art+=diamond(P(best.mean),9*scale,blue);
    label(best.mean,'UE','below'); station();
  }
  const boxes=[[51*scale,H-50*scale,96*scale]];
  for(const {p:[x,y],name,side,color} of labels){
    const w=name.length*size*.61, h=size*1.12;
    const offsets={left:[-w*.9,-size*.8],tower:[0,53*scale],phone:[0,37*scale],below:[0,1.52*size],above:[w*.7,-size*1.12]};
    let bestLabel, penalty=Infinity;
    for(const [dx,dy] of [offsets[side],[-w*.78,-size],[w*.84,size],[-w*.84,size],[0,1.55*size],[0,-1.7*size],[w*.6+20*scale,0],[-w*.6-20*scale,0]]){
      const X=Math.min(W-w/2-4,Math.max(w/2+4,x+dx)),Y=Math.min(H-h/2-2,Math.max(h/2+2,y+dy));
      let cost=Math.abs(X-x-dx)+Math.abs(Y-y-dy);
      for(const [u,v,r] of obstacles)if(Math.abs(X-u)<w/2+r-1&&Math.abs(Y-v)<h/2+r-1)cost+=15;
      for(const [u,v,a] of boxes)if(Math.abs(X-u)<(w+a)/2+4&&Math.abs(Y-v)<h+4)cost+=40;
      if(cost+1e-6<penalty){bestLabel=[X,Y,w];penalty=cost}
      if(cost<1e-6)break;
    }
    boxes.push(bestLabel);
    art+=tag('text',`x="${bestLabel[0]}" y="${bestLabel[1]+size*.34}" text-anchor="middle" font-size="${size}" font-weight="600" stroke="#eff7ff" stroke-width="3.5" paint-order="stroke" fill="${color}"`,name);
  }
  return tag('g','font-family="Arial, sans-serif"',art+axes(view.rotate,H,scale*.86,top));
}
