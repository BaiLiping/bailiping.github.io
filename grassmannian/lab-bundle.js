// Generated from the grassmannian .mjs sources by grassmannian-slides/build.mjs
(()=>{
'use strict';
const M=(()=>{
// Small real-matrix engine shared by the article, slide labs, and numerical tests.
// Matrices are row-major arrays. Bases have orthonormal columns.
const clamp = (x, a = -1, b = 1) => Math.max(a, Math.min(b, x));
const rad = d => d * Math.PI / 180;
const deg = r => r * 180 / Math.PI;
const zeros = (n, m) => Array.from({length:n}, () => Array(m).fill(0));
const eye = n => Array.from({length:n}, (_,i) => Array.from({length:n}, (_,j) => +(i===j)));
const transpose = A => A[0].map((_,j) => A.map(r => r[j]));
const mul = (A,B) => A.map(r => B[0].map((_,j) => r.reduce((s,v,k) => s + v*B[k][j],0)));
const add = (A,B,s=1) => A.map((r,i) => r.map((v,j) => v+s*B[i][j]));
const scale = (A,s) => A.map(r => r.map(x => x*s));
const norm = A => Math.hypot(...A.flat());
const dot = (a,b) => a.reduce((s,x,i) => s+x*b[i],0);
const unit = v => { const n=Math.hypot(...v); if(n<1e-14) throw Error('Zero direction'); return v.map(x=>x/n); };
const cross = (a,b) => [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const projector = Q => mul(Q,transpose(Q));
const orthError = Q => norm(add(mul(transpose(Q),Q),eye(Q[0].length),-1));
const rotation = a => [[Math.cos(a),-Math.sin(a)],[Math.sin(a),Math.cos(a)]];
const planeBasis = a => [[Math.cos(a),0],[0,1],[Math.sin(a),0]];

function qr(A) {
  // Twice-reorthogonalized modified Gram-Schmidt; these labs use tiny matrices.
  const cols=[];
  for (const column of transpose(A)) {
    let v=[...column];
    for(let pass=0;pass<2;pass++) for(const q of cols){const c=dot(q,v);v=v.map((x,i)=>x-c*q[i]);}
    if(Math.hypot(...v)<1e-13) throw Error('Basis lost rank');
    cols.push(unit(v));
  }
  return transpose(cols);
}

function eigenSymmetric(A) {
  const n=A.length, D=A.map(r=>[...r]), V=eye(n);
  for(let it=0;it<100*n*n;it++) {
    let p=0,q=0,largest=0;
    for(let i=0;i<n;i++) for(let j=i+1;j<n;j++) if(Math.abs(D[i][j])>largest){largest=Math.abs(D[i][j]);p=i;q=j;}
    if(largest<1e-14*Math.max(1,norm(D))) break;
    const a=.5*Math.atan2(2*D[p][q],D[q][q]-D[p][p]), c=Math.cos(a),s=Math.sin(a);
    const app=D[p][p],aqq=D[q][q],apq=D[p][q];
    for(let k=0;k<n;k++) if(k!==p&&k!==q){const kp=D[k][p],kq=D[k][q];D[k][p]=D[p][k]=c*kp-s*kq;D[k][q]=D[q][k]=s*kp+c*kq;}
    D[p][p]=c*c*app-2*c*s*apq+s*s*aqq;
    D[q][q]=s*s*app+2*c*s*apq+c*c*aqq;D[p][q]=D[q][p]=0;
    for(let k=0;k<n;k++){const vp=V[k][p],vq=V[k][q];V[k][p]=c*vp-s*vq;V[k][q]=s*vp+c*vq;}
  }
  const order=Array.from({length:n},(_,i)=>i).sort((a,b)=>D[b][b]-D[a][a]);
  return {values:order.map(i=>D[i][i]),vectors:V.map(r=>order.map(i=>r[i]))};
}

function principalAngles(Q,Y) {
  // Use principal vectors of the smaller subspace. The complementary
  // projection keeps first-order accuracy near zero, where acos rounds off.
  const [A,B]=Q[0].length<=Y[0].length?[Q,Y]:[Y,Q];
  const C=mul(transpose(B),A);
  const {vectors}=eigenSymmetric(mul(transpose(C),C));
  return transpose(vectors).map(v=>{
    const a=A.map(row=>dot(row,v)),coeff=C.map(row=>dot(row,v));
    const residual=a.map((x,i)=>x-dot(B[i],coeff));
    return Math.atan2(Math.hypot(...residual),Math.hypot(...coeff));
  }).sort((a,b)=>a-b);
}
function distances(Q,Y) {
  const angles=principalAngles(Q,Y);
  return {angles,geodesic:Math.hypot(...angles),projection:Math.hypot(...angles.map(Math.sin)),spectral:Math.sin(angles.at(-1))};
}
function anglePair(a,b,spin=0) {
  const Q=[[1,0],[0,1],[0,0],[0,0]];
  const Y=mul([[Math.cos(a),0],[0,Math.cos(b)],[Math.sin(a),0],[0,Math.sin(b)]],rotation(spin));
  return {Q,Y,...distances(Q,Y)};
}
function horizontal(Q,A) { return add(A,mul(Q,mul(transpose(Q),A)),-1); }

function exponential(Q,D,t=1) {
  // Q + (QV(cos(tΣ)-I) + U sin(tΣ))Vᵀ, omitting zero singular directions.
  if(norm(mul(transpose(Q),D))>1e-8) throw Error('Expected a horizontal tangent');
  const {values,vectors}=eigenSymmetric(mul(transpose(D),D));
  let out=Q.map(r=>[...r]);
  for(let j=0;j<values.length;j++) {
    const sigma=Math.sqrt(Math.max(0,values[j]));
    if(sigma<1e-12)continue;
    const v=vectors.map(r=>r[j]),qv=Q.map(r=>dot(r,v)),u=D.map(r=>dot(r,v)/sigma);
    const c=Math.cos(t*sigma)-1,s=Math.sin(t*sigma);
    out=out.map((r,i)=>r.map((x,k)=>x+(qv[i]*c+u[i]*s)*v[k]));
  }
  return out;
}
function lineGeodesic(u,v,t) {
  const a=unit(u),raw=unit(v),sign=dot(a,raw)<0?-1:1,b=raw.map(x=>x*sign);
  const theta=Math.acos(clamp(dot(a,b),0,1));
  if(theta<1e-10)return {point:a,aligned:b,theta};
  const w=b.map((x,i)=>(x-a[i]*Math.cos(theta))/Math.sin(theta));
  return {point:a.map((x,i)=>x*Math.cos(t*theta)+w[i]*Math.sin(t*theta)),aligned:b,theta};
}

function pcaData(lambda2=4) {
  // Deterministic, centered teaching cloud with EXACT sample covariance eigenvalues
  // (9, lambda2, 1), using orthogonal Fourier columns over 96 samples. Not Gaussian.
  const E=qr([[1,.2,-.7],[.7,1,.3],[.3,-.5,1]]), lambdas=[9,lambda2,1];
  const points=Array.from({length:96},(_,i)=>{
    const z=lambdas.map((x,j)=>Math.sqrt(2*x)*Math.cos(2*Math.PI*(j+1)*i/96));
    return E.map(r=>dot(r,z));
  });
  const C=scale(mul(transpose(points),points),1/points.length);
  return {points,C,E,lambdas,optimum:9+lambda2,target:E.map(r=>r.slice(0,2))};
}
function pcaScore(Q,C) { const T=mul(transpose(Q),mul(C,Q)); return T.reduce((s,r,i)=>s+r[i],0); }
const pcaGradient = (Q,C) => scale(horizontal(Q,mul(C,Q)),-2);
function pcaStep(Q,C,initialStep=.15) {
  const G=pcaGradient(Q,C),g2=norm(G)**2,before=pcaScore(Q,C);
  if(g2<1e-20)return {Q,score:before,step:0,gradient:Math.sqrt(g2)};
  let step=initialStep,next;
  for(let i=0;i<45;i++) {
    next=qr(add(Q,G,-step));
    if(pcaScore(next,C)>=before+1e-4*step*g2) return {Q:next,score:pcaScore(next,C),step,gradient:norm(pcaGradient(next,C))};
    step*=.5;
  }
  return {Q,score:before,step:0,gradient:Math.sqrt(g2)};
}
const initialPcaBasis = () => qr([[.2,.9],[.9,-.3],[.7,.5]]);

return {clamp,rad,deg,zeros,eye,transpose,mul,add,scale,norm,dot,unit,cross,projector,orthError,rotation,planeBasis,qr,eigenSymmetric,principalAngles,distances,anglePair,horizontal,exponential,lineGeodesic,pcaData,pcaScore,pcaGradient,pcaStep,initialPcaBasis};
})();
const A=(()=>{
// Lusk & How, arXiv:2205.08556v1, Eqs. (2)-(5), (8)-(9), Proposition 1.
// The browser solves the tiny discrete density problem exhaustively, not with CLIPPER.
function affineEmbedding(object,origin=[0,0,0],rho=1) {
  if(!(rho>0))throw Error('rho must be positive');
  const b=object.b.map((x,i)=>(x-origin[i])/rho),P=M.projector(object.A);
  const perpendicular=b.map((x,i)=>x-M.dot(P[i],b));
  const s=Math.hypot(1,...perpendicular);
  return [...object.A.map((row,i)=>[...row,perpendicular[i]/s]),[...Array(object.A[0].length).fill(0),1/s]];
}
function objectDistance(a,b,{rho=3,mode='shifted'}={}) {
  if(mode==='directions')return Math.hypot(...M.principalAngles(a.A,b.A));
  // Both affine coordinates are shifted BEFORE perpendicular displacements
  // are computed. The same first-correspondence anchor is used in both scans.
  const origin=mode==='shifted'?a.b:[0,0,0];
  return Math.hypot(...M.principalAngles(affineEmbedding(a,origin,rho),affineEmbedding(b,origin,rho)));
}
function transformObject(o,R,t) {
  return {...o,A:M.mul(R,o.A),b:R.map((r,i)=>M.dot(r,o.b)+t[i])};
}
function axisRotation(axis,angle) {
  const [x,y,z]=M.unit(axis),c=Math.cos(angle),s=Math.sin(angle),a=1-c;
  return [[c+x*x*a,x*y*a-z*s,x*z*a+y*s],[y*x*a+z*s,c+y*y*a,y*z*a-x*s],[z*x*a-y*s,z*y*a+x*s,c+z*z*a]];
}
function basisFromNormal(normal) {
  const n=M.unit(normal),u=M.unit(M.cross(n,Math.abs(n[0])<.8?[1,0,0]:[0,1,0]));
  return M.transpose([u,M.cross(n,u)]);
}
function line(id,b,d){return {id,type:'line',b,A:M.transpose([M.unit(d)])};}
function plane(id,b,n){return {id,type:'plane',b,A:basisFromNormal(n)};}
function random(seed) { let x=seed>>>0;return()=>{x=(1664525*x+1013904223)>>>0;return x/4294967296;}; }
function makeScene({angle=55,translation=7,noise=0,clutter=true,seed=19,anchorShift=0}={}) {
  const source=[line('L1',[-3,-1,0],[.1,.2,1]),line('L2',[1.1,-2,.3],[.2,-.1,1]),line('L3',[2.2,2,0],[-.2,.3,1]),
    plane('P1',[0,0,-1.4],[.1,.2,1]),plane('P2',[-3.8,0,1],[1,.1,.1]),plane('P3',[0,3.4,.7],[.2,1,-.1])];
  const R=axisRotation([.25,-.15,1],M.rad(angle)),t=[translation,-.35*translation,.2*translation],rng=random(seed);
  let target=source.map(o=>transformObject(o,R,t)).map(o=>{
    const N=axisRotation([rng()+.1,rng()+.1,rng()+.1],(rng()-.5)*noise);
    return {...o,A:M.mul(N,o.A),b:o.b.map(x=>x+2*noise*(rng()-.5))};
  });
  if(clutter)target.push(transformObject(line('outlier-line',[-.8,3.9,.5],[.5,.3,1]),R,t),transformObject(plane('outlier-plane',[1.5,-3,2],[.6,-.4,1]),R,t));
  const order=clutter?[4,1,6,3,7,0,5,2]:[4,1,3,0,5,2];
  target=order.map(i=>target[i]);
  // Move only the stored anchor on the first source line. Its infinite
  // geometry stays fixed. The target still carries the original anchor.
  const originalAnchor=source[0].b;
  source[0].b=originalAnchor.map((x,i)=>x+anchorShift*source[0].A[i][0]);
  return {source,target,R,t,originalAnchor,anchorShift};
}
function buildConsistency(source,target,{rho=3,mode='shifted',epsilon=.16,sigma=.05}={}) {
  const candidates=[];
  source.forEach((a,i)=>target.forEach((b,j)=>{if(a.type===b.type)candidates.push({i,j});}));
  const n=candidates.length,weights=M.eye(n),residual=M.zeros(n,n),pairs=[];
  for(let u=0;u<n;u++)for(let v=u+1;v<n;v++){
    const a=candidates[u],b=candidates[v];
    if(a.i===b.i||a.j===b.j){residual[u][v]=residual[v][u]=null;continue;}
    const d1=objectDistance(source[a.i],source[b.i],{rho,mode});
    const d2=objectDistance(target[a.j],target[b.j],{rho,mode});
    const c=Math.abs(d1-d2),w=c<epsilon?Math.exp(-c*c/(2*sigma*sigma)):0;
    weights[u][v]=weights[v][u]=w;residual[u][v]=residual[v][u]=c;
    pairs.push({u,v,d1,d2,c,w});
  }
  return {candidates,weights,residual,pairs};
}
function densestClique(weights) {
  // Enumerate EVERY feasible clique, including nonmaximal cliques: adding a weak
  // node can lower uᵀMu/uᵀu. Zero off-diagonals are hard incompatibilities.
  let best=[],density=0,visited=0;
  function visit(chosen,available,sum) {
    if(chosen.length){visited++;const score=sum/chosen.length;
      if(score>density+1e-12||(Math.abs(score-density)<1e-12&&chosen.length>best.length)){best=[...chosen];density=score;}}
    for(let p=0;p<available.length;p++){
      const u=available[p],next=available.slice(p+1).filter(v=>weights[u][v]>0);
      visit([...chosen,u],next,sum+weights[u][u]+2*chosen.reduce((s,v)=>s+weights[u][v],0));
    }
  }
  visit([],Array.from({length:weights.length},(_,i)=>i),0);
  return {selected:best,density,visited};
}
function associate(scene,options={}) {
  // Truth IDs are deliberately absent from graph construction and optimization.
  const graph=buildConsistency(scene.source,scene.target,options),solution=densestClique(graph.weights);
  const matches=solution.selected.map(u=>graph.candidates[u]);
  const correct=matches.filter(({i,j})=>scene.source[i].id===scene.target[j].id).length;
  return {...graph,...solution,matches,correct};
}

return {affineEmbedding,objectDistance,transformObject,axisRotation,makeScene,buildConsistency,densestClique,associate};
})();
const V=(()=>{
const colors={ink:'#213D36',muted:'#64746D',teal:'#137B69',gold:'#BC702D',purple:'#8063AB',line:'#D4DDD5',paper:'#F8F6F0'};
function setupCanvas(canvas) {
 const {width,height}=canvas.getBoundingClientRect(),dpr=Math.min(devicePixelRatio||1,2);
 canvas.width=Math.round(width*dpr);canvas.height=Math.round(height*dpr);
 const c=canvas.getContext('2d');c.scale(dpr,dpr);c.clearRect(0,0,width,height);
 return {c,w:width,h:height};
}
function camera(c,w,h,{yaw=.55,pitch=.45,scale=1,cx=w/2,cy=h*.54}={}) {
 const unit=Math.min(w,h)*.29*scale;
 function project(p) { const x=Math.cos(yaw)*p[0]-Math.sin(yaw)*p[1],d=Math.sin(yaw)*p[0]+Math.cos(yaw)*p[1];return [cx+unit*x,cy-unit*(Math.cos(pitch)*p[2]-Math.sin(pitch)*d)]; }
 function path(points,color=colors.line,width=1,fill=null,dash=[]) {
  c.beginPath();points.forEach((p,i)=>{const [x,y]=project(p);i?c.lineTo(x,y):c.moveTo(x,y);});
  if(fill){c.closePath();c.fillStyle=fill;c.fill();}c.strokeStyle=color;c.lineWidth=width;c.setLineDash(dash);c.stroke();c.setLineDash([]);
 }
 function text(p,t,color=colors.ink,dx=7,dy=-7){const [x,y]=project(p);label(c,t,x+dx,y+dy,color);}
 function vector(v,color,labelText,start=[0,0,0]) {
  path([start,v],color,2.5);const a=project(start),b=project(v),ang=Math.atan2(b[1]-a[1],b[0]-a[0]);
  c.beginPath();c.moveTo(...b);c.lineTo(b[0]-8*Math.cos(ang-.42),b[1]-8*Math.sin(ang-.42));c.lineTo(b[0]-8*Math.cos(ang+.42),b[1]-8*Math.sin(ang+.42));c.closePath();c.fillStyle=color;c.fill();
  if(labelText)text(v,labelText,color);
 }
 function dot(p,color=colors.teal,r=3){const v=project(p);c.beginPath();c.arc(...v,r,0,2*Math.PI);c.fillStyle=color;c.fill();}
 function plane(Q,{center=[0,0,0],radius=1.4,color=colors.teal,fill='#137B691C',grid=true}={}) {
  const at=(a,b)=>Q.map((r,i)=>r[0]*a+r[1]*b+center[i]);
  path([at(-radius,-radius),at(radius,-radius),at(radius,radius),at(-radius,radius)],color,1.2,fill);
  if(grid) for(let t=-1;t<=1;t+=.5){path([at(-radius,t*radius),at(radius,t*radius)],color+'38');path([at(t*radius,-radius),at(t*radius,radius)],color+'38');}
 }
 function axes(length=1.6){[[length,0,0],[0,length,0],[0,0,length]].forEach((p,i)=>{path([p.map(x=>-x*.7),p],colors.line,1);text(p,['x','y','z'][i],colors.muted);});}
 return {project,path,text,vector,dot,plane,axes};
}
function label(c,t,x,y,color=colors.ink,size=12){c.fillStyle=color;c.font=`${size}px system-ui, sans-serif`;c.fillText(t,x,y);}
function basisPicture(ctx,Q,Y,view={}) {
 const {c,w,h}=ctx,v=camera(c,w,h,view);v.axes();v.plane(Q);
 const point=[.8,.55,1.25],p=M.projector(Q).map(r=>M.dot(r,point));v.path([point,p],colors.purple,1.5,null,[4,4]);v.dot(point,colors.purple);v.dot(p,colors.purple);v.text(point,'x',colors.purple);v.text(p,'Px',colors.purple);
 M.transpose(Q).forEach((u,i)=>v.vector(u.map(x=>x*1.18),colors.gold,'q'+(i+1)));
 M.transpose(Y).forEach((u,i)=>v.vector(u.map(x=>x*1.18),colors.teal,'y'+(i+1)));
 label(c,'Gold: Q     Teal: QO     Violet: a vector and its projection',16,h-15,colors.muted,11);
}
function anglesPicture(ctx,a,b) {
 const {c,w,h}=ctx,r=Math.min(w*.18,h*.28),cy=h*.50;
 [a,b].forEach((angle,i)=>{
  const cx=w*(i?.75:.25),xy=t=>[cx+r*Math.cos(t),cy-r*Math.sin(t)];
  c.strokeStyle=colors.line;c.lineWidth=1;c.beginPath();c.arc(cx,cy,r,0,2*Math.PI);c.stroke();
  c.beginPath();c.moveTo(cx-r-15,cy);c.lineTo(cx+r+15,cy);c.moveTo(cx,cy+r+15);c.lineTo(cx,cy-r-15);c.stroke();
  c.beginPath();c.moveTo(cx,cy);c.arc(cx,cy,r*.5,0,-angle,true);c.closePath();c.fillStyle='#BC702D20';c.fill();
  [[0,colors.gold],[angle,colors.teal]].forEach(([t,col])=>{c.beginPath();c.moveTo(cx,cy);c.lineTo(...xy(t));c.lineWidth=3;c.strokeStyle=col;c.stroke();});
  label(c,'e'+(i+1),cx+r+9,cy+19,colors.muted);label(c,'e'+(i+3),cx+8,cy-r-9,colors.muted);
  label(c,M.deg(angle).toFixed(0)+'°',cx-15,cy+r+40,colors.teal,22);
  label(c,`Principal-coordinate slice ${i+1}`,cx-r,25,colors.muted,12);
 });
 label(c,'Two independent 2-D slices of R⁴; not a 3-D projection of the whole space.',16,h-12,colors.muted,11);
}
function geodesicPicture(ctx,u,v,t,view={}) {
 const {c,w,h}=ctx,cam=camera(c,w,h,{...view,scale:1.12});
 for(const z of [-.5,0,.5]) {const r=Math.sqrt(1-z*z);cam.path(Array.from({length:65},(_,i)=>[r*Math.cos(i*Math.PI/32),r*Math.sin(i*Math.PI/32),z]),colors.line,1);}
 for(let a=0;a<Math.PI;a+=Math.PI/4)cam.path(Array.from({length:65},(_,i)=>[Math.cos(a)*Math.cos(i*Math.PI/32),Math.sin(a)*Math.cos(i*Math.PI/32),Math.sin(i*Math.PI/32)]),colors.line,1);
 const result=M.lineGeodesic(u,v,t),path=Array.from({length:65},(_,i)=>M.lineGeodesic(u,v,i/64).point);
 cam.path(path,colors.teal,3);cam.path(path.map(p=>p.map(x=>-x)),colors.teal,1,null,[4,4]);
 cam.vector(u,colors.gold,'[u]');cam.vector(result.aligned,colors.purple,'[v]');cam.vector(result.point,colors.teal,'q(t)');cam.path([result.point,result.point.map(x=>-x)],colors.teal,1.2);cam.dot(result.point.map(x=>-x),colors.teal);
 label(c,'Antipodal points represent the same line. The sphere is a double cover.',16,h-12,colors.muted,11);
}
function pcaPicture(ctx,data,Q,history,view={}) {
 const {c,w,h}=ctx,v=camera(c,w,h,{...view,scale:.27,cy:h*.47});v.plane(Q,{radius:4,color:colors.teal});
 data.points.forEach(p=>{v.dot(p,colors.purple+'B0',2.2);});
 const y=h-55,left=35,right=w-20,lo=history[0],span=Math.max(.1,data.optimum-lo);
 c.strokeStyle=colors.line;c.beginPath();c.moveTo(left,y);c.lineTo(right,y);c.stroke();
 c.strokeStyle=colors.teal;c.lineWidth=2;c.beginPath();history.forEach((s,i)=>{const x=left+(right-left)*i/Math.max(35,history.length-1),yy=y-35*(s-lo)/span;i?c.lineTo(x,yy):c.moveTo(x,yy);});c.stroke();
 label(c,'Captured variance per iteration →',left,h-17,colors.muted,11);
}
function associationPicture(ctx,scene,result,view={}) {
 const {c,w,h}=ctx,centers=[w*.25,w*.75],cams=centers.map(cx=>camera(c,w/2,h,{...view,scale:.31,cx,cy:h*.53}));
 label(c,'SCAN A · 6 objects',16,24,colors.ink,13);label(c,`SCAN B · ${scene.target.length} objects`,w/2+16,24,colors.ink,13);
 label(c,'Each scan has its own sensor frame. Object sizes are display windows.',16,h-10,colors.muted,10);
 const selected=result.selected.map(u=>result.candidates[u]),occupied=[[],[]];
 [scene.source,scene.target].forEach((objects,s)=>objects.forEach((o,i)=>{
  const active=selected.some(m=>(s?m.j:m.i)===i),col=active?colors.teal:colors.muted;
  // A display offset centers scan B without changing any descriptor calculation.
  const b=o.b.map((x,k)=>x-(s?scene.t[k]:0));
  if(s===0&&i===0&&scene.anchorShift){
    cams[s].path([scene.originalAnchor,b],colors.gold,2);
    cams[s].dot(scene.originalAnchor,colors.gold,3);
  }
  if(o.type==='line'){const d=M.transpose(o.A)[0];cams[s].path([b.map((x,k)=>x-d[k]*1.1),b.map((x,k)=>x+d[k]*1.1)],col,active?4:2);}
  else cams[s].plane(o.A,{center:b,radius:.65,color:col,fill:active?'#137B6930':'#64746D10',grid:false});
  if(s===0&&i===0)cams[s].dot(b,colors.purple,3.5);
  const [px,py]=cams[s].project(b);let dy=-9;
  for(const candidate of [-9,-23,17,31]){dy=candidate;if(!occupied[s].some(([x,y])=>Math.abs(x-px)<26&&Math.abs(y-(py+dy))<13))break;}
  occupied[s].push([px,py+dy]);cams[s].text(b,(s?'B':'A')+(i+1),col,5,dy);
 }));
 selected.forEach(({i,j})=>{
  const a=cams[0].project(scene.source[i].b),b=cams[1].project(scene.target[j].b.map((x,k)=>x-scene.t[k]));
  c.beginPath();c.moveTo(...a);c.bezierCurveTo(w*.46,a[1],w*.54,b[1],...b);c.lineWidth=1.4;c.strokeStyle='#137B6970';c.stroke();
 });
}
function graphPicture(ctx,result) {
 const {c,w,h}=ctx,n=result.weights.length,side=Math.min(h-34,w*.55),cell=side/n,x=18,y=18,selected=new Set(result.selected);
 result.weights.forEach((row,i)=>row.forEach((v,j)=>{c.fillStyle=v>0?`rgba(19,123,105,${.12+.88*v})`:'#EBEAE4';c.fillRect(x+j*cell,y+i*cell,cell-.5,cell-.5);}));
 c.strokeStyle=colors.gold;c.lineWidth=1.5;result.selected.forEach(i=>c.strokeRect(x-.5,y+i*cell-.5,side+1,cell+1));
 label(c,'CONSISTENCY GRAPH',side+40,30,colors.ink,11);
 label(c,w<550?`${n} candidate vertices`:`${n} candidate matches = graph vertices`,side+40,54,colors.muted,11);
 label(c,w<550?'Teal: weight · pale: forbidden':'Teal: Eq. (8) weight; pale: forbidden',side+40,76,colors.muted,11);
 label(c,'Gold rows: selected clique',side+40,98,colors.gold,11);
 label(c,`${result.visited} feasible cliques evaluated`,side+40,125,colors.muted,11);
}

return {colors,setupCanvas,camera,label,basisPicture,anglesPicture,geodesicPicture,pcaPicture,associationPicture,graphPicture};
})();
const $=id=>document.getElementById(id),params=new URLSearchParams(location.search);
const lab=['basis','angles','geodesic','pca','association'].includes(params.get('lab'))?params.get('lab'):'basis';
document.body.dataset.lab=lab;
const inSlides=params.get('embed')==='slides';
document.body.dataset.embed=params.get('embed')||'';
const state={phi:45,tilt:28,a:30,b:60,spin:0,theta:60,t:.5,flip:false,lambda:4,angle:55,translation:7,noise:0,anchorShift:0,rho:3,epsilon:.16,sigma:.05,mode:'shifted',clutter:true};
let view={yaw:.6,pitch:.5},timer=0,run=false,pca=M.pcaData(),Q=M.initialPcaBasis(),history=[M.pcaScore(Q,pca.C)],iterations=0,result;
const title={basis:'One plane. Many bases.',angles:'Measure the difference between subspaces.',geodesic:'Move along a shortest path.',pca:'Learn a plane from a point cloud.',association:'Match lines and planes without a pose guess.'};
$('title').textContent=title[lab];
function slider(id,label,min,max,step,format=x=>x+'°'){
 const div=document.createElement('div');div.className='control';div.innerHTML=`<label for="${id}">${label}<output id="${id}-out"></output></label><input id="${id}" type="range" min="${min}" max="${max}" step="${step}" value="${state[id]}">`;
 div.querySelector('input').addEventListener('input',e=>{state[id]=Number(e.target.value);if(id==='lambda')resetPca();draw();});
 div.dataset.control=id;div.format=format;$('controls').append(div);
}
function buttons(items){const div=document.createElement('div');div.className='buttons';for(const [id,text,fn,primary]of items){const b=document.createElement('button');b.id=id;b.textContent=text;if(primary)b.className='primary';b.addEventListener('click',fn);div.append(b);}$('controls').append(div);}
function hint(s){const p=document.createElement('p');p.className='hint';p.textContent=s;$('controls').append(p);}
function preset(s){stop();Object.assign(state,s);draw();}
function metrics(items){$('metrics').innerHTML=items.map(([v,t])=>`<div class="metric"><strong>${v}</strong><span>${t}</span></div>`).join('');}
function matrix(A){return A.map(r=>r.map(x=>(Math.abs(x)<5e-6?0:x).toFixed(3).padStart(7)).join(' ')).join('\n');}
function stop(){run=false;clearTimeout(timer);timer=0;if($('play'))$('play').textContent=lab==='pca'?'Run descent':'Animate';}
function resetPca(){stop();pca=M.pcaData(state.lambda);Q=M.initialPcaBasis();history=[M.pcaScore(Q,pca.C)];iterations=0;}
function stepPca(){const r=M.pcaStep(Q,pca.C);Q=r.Q;iterations++;history.push(r.score);if(r.gradient<1e-7||iterations>=160)stop();}
function tick(){if(!run||document.hidden)return;if(lab==='pca'){stepPca();}else{state.t=Math.min(1,state.t+.008);if(state.t>=1)stop();}draw();if(run)timer=setTimeout(tick,lab==='pca'?95:25);}
function play(){if(run){stop();return;}if(lab==='geodesic'&&state.t>=1)state.t=0;run=true;$('play').textContent='Pause';tick();}
if(lab==='basis'){
 slider('phi','Rotate the basis',0,180,1);slider('tilt','Tilt the plane',-60,60,1);
 buttons([['quarter','Quarter turn',()=>preset({phi:90})],['flip','Flip both vectors',()=>preset({phi:180})],['reset','Reset',()=>preset({phi:45,tilt:28})]]);
 hint('Rotate the basis: its columns move, but the plane, projector, and projected vector stay fixed. Tilting the plane changes the subspace.');
}else if(lab==='angles'){
 slider('a','Rotation in (e₁,e₃)',0,90,1);slider('b','Rotation in (e₂,e₄)',0,90,1);slider('spin','Rotate Y’s basis',0,180,1);
 buttons([['same','Same',()=>preset({a:0,b:0})],['shared','Shared direction',()=>preset({a:0,b:60})],['orthogonal','Orthogonal',()=>preset({a:90,b:90})],['reset','Reset',()=>preset({a:30,b:60,spin:0})]]);
 hint('The two slices define Gr(2,4). Changing Y’s basis leaves its singular values and both distances unchanged.');$('view-help').textContent='The two coordinate slices show independent rotations in R⁴.';
}else if(lab==='geodesic'){
 slider('theta','Endpoint principal angle',0,90,1);slider('t','Position along path',0,1,.01,x=>Number(x).toFixed(2));
 buttons([['play','Animate',play,true],['flip','Flip endpoint sign',()=>{state.flip=!state.flip;draw();}],['cut','Cut locus: 90°',()=>preset({theta:90,t:.5})],['reset','Reset',()=>preset({theta:60,t:.5,flip:false})]]);
 hint('This is Gr(1,3). The path is on the space of unoriented lines; opposite sphere points are identified.');
}else if(lab==='pca'){
 slider('lambda','Second covariance eigenvalue',1,6,.1,x=>Number(x).toFixed(1));
 buttons([['step','One step',()=>{stop();stepPca();draw();},true],['play','Run descent',play],['reset','Reset',()=>{resetPca();draw();}],['tie','Close the eigenvalue gap',()=>{state.lambda=1;resetPca();draw();}]]);
 hint('Minimize −tr(QᵀCQ) using a horizontal gradient, QR retraction, and backtracking. The covariance is computed from the plotted centered cloud.');
}else{
 $('graph').hidden=false;
 const div=document.createElement('div');div.className='control wide';div.innerHTML='<label for="mode">Pairwise descriptor</label><select id="mode"><option value="shifted">Shifted affine · paper</option><option value="raw">Raw affine · no pair shift</option><option value="directions">Directions only · ignore offsets</option></select>';
 div.querySelector('select').addEventListener('change',e=>{state.mode=e.target.value;draw();});$('controls').append(div);
 slider('angle','Scan rotation',-150,150,5);slider('translation','Translation parameter s',0,18,.5,x=>Number(x).toFixed(1)+' m');
 slider('noise','Position / angle noise',0,.15,.01,x=>Number(x).toFixed(2));slider('rho','Length scale ρ',.5,12,.5,x=>Number(x).toFixed(1)+' m');
 slider('anchorShift','Slide A1 anchor',-2,2,.1,x=>Number(x).toFixed(1)+' m');
 slider('epsilon','Consistency threshold ε',.02,.4,.01,x=>Number(x).toFixed(2)+' rad');
 buttons([['clean','Clean + clutter',()=>preset({anchorShift:0,noise:0,mode:'shifted',rho:3,epsilon:.16})],['noisy','Noisy + clutter',()=>preset({anchorShift:0,noise:.04,mode:'shifted',rho:3,epsilon:.16})],['reset','Reset',()=>preset({angle:55,translation:7,anchorShift:0,noise:0,mode:'shifted',rho:3,epsilon:.16})]]);
 hint('σ = 0.05 rad. All same-type candidates are scored using geometry. Truth labels are used only to evaluate the selected matches.');
}
function draw(){
 document.querySelectorAll('[data-control]').forEach(d=>{const id=d.dataset.control;$(id).value=state[id];$(id+'-out').textContent=d.format(state[id]);});
 const ctx=V.setupCanvas($('scene'));
 if(lab==='basis'){
  const Q=M.planeBasis(M.rad(state.tilt)),Y=M.mul(Q,M.rotation(M.rad(state.phi))),P=M.projector(Q),err=M.norm(M.add(P,M.projector(Y),-1));
  V.basisPicture(ctx,Q,Y,view);metrics([[M.norm(M.add(Q,Y,-1)).toFixed(3),'Basis difference ‖Q − Y‖F'],[err.toExponential(1),'Projector difference ‖QQᵀ − YYᵀ‖F'],['2','dim Gr(2,3) = 2(3 − 2)']]);
  $('observation').textContent=`At ${state.phi}°, the bases ${state.phi===0?'coincide':'differ'} and represent the same plane. Rotating or flipping a basis changes only the coordinates within that plane.`;
  $('detail').innerHTML=`<div class="matrix-pair"><pre>Q =\n${matrix(Q)}</pre><pre>Y = QO =\n${matrix(Y)}</pre><pre>P = QQᵀ = YYᵀ\n${matrix(P)}</pre></div><p>The colored finite patch is a display window onto an infinite plane through the origin. Orthonormality residual: ${M.orthError(Y).toExponential(2)}.</p>`;
  result={Q,Y,projectorError:err};
 }else if(lab==='angles'){
  result=M.anglePair(M.rad(state.a),M.rad(state.b),M.rad(state.spin));V.anglesPicture(ctx,M.rad(state.a),M.rad(state.b));
  metrics([[result.angles.map(x=>M.deg(x).toFixed(1)+'°').join(' · '),'Sorted principal angles θ₁ ≤ θ₂'],[result.geodesic.toFixed(3)+' rad','Canonical geodesic distance ‖θ‖₂'],[result.projection.toFixed(3),'Projection distance ‖sin θ‖₂']]);
  $('observation').textContent=`Rotations of ${state.a}° and ${state.b}° produce two principal angles, sorted by magnitude. The angle-to-distance calculation uses radians. A ${state.spin}° basis rotation changes no subspace distance.`;
  $('detail').innerHTML=`<pre>QᵀY =\n${matrix(M.mul(M.transpose(result.Q),result.Y))}</pre><p>Singular values: ${result.angles.map(x=>Math.cos(x).toFixed(6)).join(', ')}. Projection distance equals ‖QQᵀ − YYᵀ‖F / √2. In Gr(2,3), two planes always share at least one direction, so one principal angle must be zero; R⁴ lets this experiment vary both.</p>`;
 }else if(lab==='geodesic'){
  const u=[1,0,0],a=M.rad(state.theta),v=[Math.cos(a),Math.sin(a)*.8,Math.sin(a)*.6].map(x=>x*(state.flip?-1:1));
  result=M.lineGeodesic(u,v,state.t);V.geodesicPicture(ctx,u,v,state.t,view);
  metrics([[state.t.toFixed(2),'Interpolation parameter t'],[(state.t*result.theta).toFixed(3)+' rad','Distance from start along this minimizing path'],[Math.abs(M.dot(result.point,result.point)-1).toExponential(1),'Unit-norm residual']]);
  $('observation').textContent=state.theta===90?'At 90°, the minimizing path is not unique. This demo displays one branch; an endpoint sign flip may select the other.':state.theta===0?'Both endpoints represent the same line. A sign flip still leaves a zero-length path.':`A ${state.theta}° endpoint separation traces a constant-speed path between unoriented lines. Flipping the endpoint vector leaves this shortest subspace path unchanged.`;
  $('detail').innerHTML=`<p>After sign alignment, q(t) = u cos(tθ) + w sin(tθ), where w = (v − u cos θ)/sin θ. The zero-angle case is handled separately. The geodesic distance from the start is tθ for 0 ≤ t ≤ 1. No animation runs until you press Animate.</p><pre>q(t) = [${result.point.map(x=>x.toFixed(5)).join(', ')}]</pre>`;
 }else if(lab==='pca'){
  const score=M.pcaScore(Q,pca.C),loss=10+state.lambda-score;
  V.pcaPicture(ctx,pca,Q,history,view);metrics([[score.toFixed(4),'Captured variance · optimum '+pca.optimum.toFixed(1)],[loss.toFixed(4),'Reconstruction loss · optimum 1.0'],[String(iterations),'Gradient steps · eigenvalue gap '+(state.lambda-1).toFixed(1)]]);
  $('observation').textContent=state.lambda===1?'λ₂ = λ₃: more than one plane is globally optimal. Objective convergence cannot identify a unique two-dimensional subspace.':`A positive boundary gap (λ₂ − λ₃ = ${(state.lambda-1).toFixed(1)}) makes the leading two-dimensional eigenspace unique. QR keeps the iterate on the manifold; the line search accepts only sufficient objective improvement.`;
  $('detail').innerHTML=`<p>96 deterministic centered samples, using orthogonal Fourier columns, have covariance eigenvalues (9, ${state.lambda.toFixed(1)}, 1); this is a synthetic teaching cloud, not Gaussian data. We use C = XᵀX / N. Gradient: −2(I − QQᵀ)CQ. Initial step 0.15; Armijo coefficient 10⁻⁴. The spectral solution provides the comparison optimum.</p><pre>C =\n${matrix(pca.C)}\n\n‖grad f‖F = ${M.norm(M.pcaGradient(Q,pca.C)).toExponential(3)}\n‖QᵀQ − I‖F = ${M.orthError(Q).toExponential(3)}</pre>`;
  result={score,loss,iterations,Q,orthError:M.orthError(Q),gap:state.lambda-1};
 }else{
  $('mode').value=state.mode;const scene=A.makeScene(state);result=A.associate(scene,state);
  V.associationPicture(ctx,scene,result,view);V.graphPicture(V.setupCanvas($('graph')),result);
  metrics([[String(result.candidates.length),'Same-type candidate matches'],[String(result.matches.length),'Selected one-to-one matches'],[result.correct+' / 6','Ground-truth objects correctly recovered'],[result.density.toFixed(3),'Density uᵀMu / uᵀu · Eq. (9)']]);
  const names=result.matches.map(({i,j})=>`A${i+1} ↔ B${j+1}`).join('; ');
  $('observation').textContent=`${names||'No matches'}. ${state.mode==='shifted'?'The pair shift uses the first stored anchor.':state.mode==='raw'?'Raw affine distances depend on the scan origin.':'Directions alone discard the offsets that distinguish parallel objects.'}`;
  if(state.anchorShift!==0)$('observation').textContent+=' A1 is still the same line.';
  const edge=result.selected.length>1?result.pairs.find(p=>p.u===result.selected[0]&&p.v===result.selected[1]):result.pairs[0];
  $('detail').innerHTML=`<p><a href="https://arxiv.org/pdf/2205.08556" target="_top">Lusk &amp; How (2022)</a>: affine embedding (4), pair consistency (8), and the discrete weighted density objective (9). The demo exhaustively evaluates all feasible cliques of 24 vertices. The paper uses the CLIPPER relaxation for larger graphs.</p><p>Candidates A${result.candidates[edge.u].i+1} ↔ B${result.candidates[edge.u].j+1} and A${result.candidates[edge.v].i+1} ↔ B${result.candidates[edge.v].j+1} give dA = ${edge.d1.toFixed(6)}, dB = ${edge.d2.toFixed(6)}, discrepancy = ${edge.c.toFixed(6)} rad, weight = ${edge.w.toFixed(6)}. Candidate reuse of an object is forbidden. The graph counts the diagonal ones in its density.</p><p>Controlled synthetic scene: three lines, three planes, and one distractor of each type in scan B. The A1 control moves only its anchor along the same source line, after generating scan B. The shifted descriptor depends on the first anchor, while the raw embedding of the line does not. With the slider at zero, anchors transform with the objects. Positions are perturbed by at most the noise setting per coordinate (m), and orientations by at most half that setting (rad). The translation is (s, −0.35s, 0.2s), where s is the slider. Scan B is centered for display only. Display patches are finite windows of infinite objects.</p><p>Mixed-dimensional comparisons use only min(k₁+1,k₂+1) principal angles, as in the paper. This is a dissimilarity across dimensions: containment can yield zero. This demo stops at association; it does not extract lidar features, run the paper’s pose estimator, or reproduce its KITTI results. Defaults ρ = 3 m, ε = 0.16 rad, σ = 0.05 rad are teaching settings (paper: 40 m, 0.2 rad, 0.02 rad).</p>`;
 }
 window.grassmannLab={lab,state:{...state},result,running:run};
}
let drag;
$('scene').addEventListener('pointerdown',e=>{if(lab==='angles')return;drag=[e.clientX,e.clientY,view.yaw,view.pitch];$('scene').setPointerCapture(e.pointerId);});
$('scene').addEventListener('pointermove',e=>{if(!drag)return;view.yaw=drag[2]+(e.clientX-drag[0])*.008;view.pitch=M.clamp(drag[3]+(e.clientY-drag[1])*.008,-1.2,1.2);draw();});
$('scene').addEventListener('pointerup',()=>drag=null);
$('scene').addEventListener('pointercancel',()=>drag=null);
$('scene').addEventListener('keydown',e=>{if(lab==='angles')return;if(['ArrowLeft','ArrowRight','ArrowUp','ArrowDown','r','R'].includes(e.key)){e.preventDefault();e.stopPropagation();if(e.key.toLowerCase()==='r')view={yaw:.6,pitch:.5};else if(e.key==='ArrowLeft')view.yaw-=.1;else if(e.key==='ArrowRight')view.yaw+=.1;else view.pitch=M.clamp(view.pitch+(e.key==='ArrowUp'?.1:-.1),-1.2,1.2);draw();}});
function navigate(direction){parent.postMessage({type:'bento-inline-nav',direction},location.origin);}
if(inSlides){
 const nav=document.createElement('nav');nav.className='lab-page-nav';nav.setAttribute('aria-label','Slide navigation');
 for(const [label,direction]of [['← Previous page',-1],['Next page →',1]]){const b=document.createElement('button');b.textContent=label;b.addEventListener('click',()=>navigate(direction));nav.append(b);}
 document.body.append(nav);
}
document.addEventListener('keydown',e=>{
 if(!inSlides||e.defaultPrevented)return;
 if(e.key==='Escape'){e.preventDefault();parent.postMessage({type:'bento-inline-focus'},location.origin);}
 else if(e.key==='PageUp'||e.key==='PageDown'){e.preventDefault();navigate(e.key==='PageUp'?-1:1);}
 else if(['ArrowLeft','ArrowRight'].includes(e.key)&&!e.target.closest('input,select,button,a,summary,canvas')){e.preventDefault();navigate(e.key==='ArrowLeft'?-1:1);}
});
window.addEventListener('message',e=>{if(e.origin===location.origin&&e.source===parent&&['grassmann-pause','bento-live-pause'].includes(e.data?.type)){stop();draw();}});
document.addEventListener('visibilitychange',()=>{if(document.hidden){stop();draw();}});
window.addEventListener('pagehide',stop);
new ResizeObserver(()=>draw()).observe($('scene'));
draw();parent.postMessage({type:inSlides?'bento-inline-ready':'grassmann-ready',lab},location.origin);

})();
