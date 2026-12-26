'use strict';
const {test}=require('node:test');
const assert=require('node:assert/strict');
const M=require('../lesson-model.js');
const F=require('../lesson-figures.js');
const near=(a,b,tol=1e-9)=>assert.ok(Math.abs(a-b)<=tol,`${a} != ${b}; tolerance ${tol}`);
const matrixNear=(A,B,tol=1e-9)=>near(M.norm(M.sub(A,B)),0,tol);
const rad=Math.PI/180;
function expm(A){let sum=M.eye(A.length),term=M.eye(A.length);for(let k=1;k<90;k++){term=M.scale(M.mm(term,A),1/k);sum=M.add(sum,term);if(M.norm(term)<1e-16)break;}return sum;}

test('SO(2) tangent is perpendicular and touches the stated point',()=>{for(const a of [-2,-.2,0,.7,2])for(const d of [-1.2,0,.4,1.2]){const r=M.tangent(a,d);near(r.dot,0);near(Math.hypot(...r.exact),1);near(Math.hypot(...r.linear)**2,1+d*d);}});
test('SO(2) repeated shortcut scale and angle match the exact analytic prediction',()=>{for(const d of [-20,-12,0,12,20])for(const n of [0,1,8,24]){const r=M.rotation(d*rad,n);near(M.valid2(r.exact).det,1,1e-12);near(M.valid2(r.exact).error,0,1e-12);matrixNear(M.mm(M.tr(r.naive),r.naive),M.scale(M.eye(2),r.radius*r.radius),1e-9);matrixNear(r.naive,M.scale(M.rot(r.naiveAngle),r.radius),1e-9);}});
test('SO(3) Rodrigues agrees with an independent matrix-exponential series',()=>{for(const v of [[0,0,0],[1e-10,-2e-10,3e-10],[.2,-.4,.8],[2.8,.3,-.2]]){const R=M.exp3(v);matrixNear(R,expm(M.skew(v)));matrixNear(M.mm(M.tr(R),R),M.eye(3));}});
test('SE(2) Exp, principal Log, and inverse round trips',()=>{for(const x of [[0,0,0],[1e-9,2e-9,1e-10],[.4,-.8,.5],[1,2,-2.8],[.3,-.1,Math.PI-1e-5]]){const T=M.exp2(x);M.log2(T).forEach((v,i)=>near(v,x[i],1e-9));matrixNear(M.mm(T,M.inv2(T)),M.eye(3));matrixNear(T,expm([[0,-x[2],x[0]],[x[2],0,x[1]],[0,0,0]]));}});
test('SE(3) finite translation coupling agrees with full matrix exponential',()=>{for(const x of [[.3,-.7,.2,0,0,0],[1,2,-1,.3,-.4,.5],[.4,-.2,.1,2.8,.2,.1]]){const A=[...M.skew(x.slice(3)).map((r,i)=>[...r,x[i]]),[0,0,0,0]];matrixNear(M.expSE3(x),expm(A),1e-9);}});
test('SE(3) adjoint gives the same finite physical pose on both sides',()=>{const T=M.expSE3([1.2,-.6,.8,.2,-.4,.5]);for(const x of [[.2,.3,-.1,.4,-.2,.3],[0,0,0,.8,-.4,.1],[.5,-.3,.1,0,0,0]])matrixNear(M.mm(T,M.expSE3(x)),M.mm(M.expSE3(M.mv(M.adj3(T),x)),T),1e-9);});
test('SE(2) side switching agrees across all frame-control extremes',()=>{for(const a of [-90,0,45,90])for(const t of [-.5,0,1.8])for(const d of [-60,0,35,60])near(M.sides(a*rad,t,d*rad).error,0,1e-10);assert.ok(M.sides(.7,1,.6).wrongError>.1);});
test('SO(3) left differential is checked independently by finite perturbation',()=>{const e=1e-6,d=[.3,-.5,.2];for(const p of [[0,0,0],[.5,-.4,.8],[2.7,.1,-.2]])matrixNear(M.exp3(p.map((v,i)=>v+e*d[i])),M.mm(M.exp3(M.mv(M.jl3(p),d).map(v=>e*v)),M.exp3(p)),2e-12);});
test('SO(3) right differential uses the other side, not an ambiguous J',()=>{const e=1e-6,d=[.3,-.5,.2];for(const p of [[0,0,0],[.5,-.4,.8],[2.7,.1,-.2]])matrixNear(M.exp3(p.map((v,i)=>v+e*d[i])),M.mm(M.exp3(p),M.exp3(M.mv(M.jr3(p),d).map(v=>e*v))),2e-12);});
test('Right-pose residual Jacobian matches central finite differences',()=>{const e=1e-6;for(const a of [-1.5,0,.8]){const T=M.pose(a,.4,-.3),J=M.jacobian(T);for(let j=0;j<3;j++){const d=[0,0,0];d[j]=e;const plus=M.residual(M.mm(T,M.exp2(d))),minus=M.residual(M.mm(T,M.exp2(d.map(v=>-v))));plus.forEach((v,i)=>near((v-minus[i])/(2*e),J[i][j],1e-8));}}});
test('Gauss–Newton demo decreases cost and converges over the UI orientation range',()=>{for(let angle=-100;angle<=100;angle+=10){const r=M.fit(angle*rad,8);for(let i=1;i<r.history.length;i++){assert.ok(r.history[i].cost<=r.history[i-1].cost+1e-11);near(M.valid2(r.history[i].T).error,0,1e-12);}assert.ok(r.cost<1e-12,`angle ${angle}: cost ${r.cost}`);}});
test('Group interpolation reaches endpoints and agrees with the compatible left formula',()=>{for(const a of [-175,0,80,179.99])for(const u of [0,.2,.5,1]){const r=M.interpolate(a*rad,u),left=M.mm(M.exp2(M.log2(M.mm(r.T1,M.inv2(r.T0))).map(v=>u*v)),r.T0);matrixNear(left,r.group);near(M.valid2(r.group).det,1);near(M.valid2(r.split).det,1);if(u===0)matrixNear(r.group,r.T0);if(u===1)matrixNear(r.group,r.T1);}});
test('At 180 degrees the matrix-blended midpoint is singular, while both alternative models are valid',()=>{const r=M.interpolate(Math.PI,.5);near(M.valid2(r.matrix).det,0,1e-15);near(M.valid2(r.group).det,1);near(M.valid2(r.split).det,1);assert.ok(M.norm(M.sub(r.group,r.split))>.1);});
test('B-spline bases are nonnegative, partition unity and obey the active-support bound',()=>{for(const p of [1,3])for(let k=0;k<=240;k++){const t=k/40,N=M.basis(9,p,t);near(N.reduce((a,b)=>a+b,0),1,1e-12);assert.ok(N.every(v=>v>=-1e-14));assert.ok(N.filter(v=>v>1e-12).length<=p+1);}});
test('Open-clamped splines interpolate endpoint coefficients',()=>{for(const p of [1,3]){near(M.spline(p,0,4,.4).value,M.coeff[0]);near(M.spline(p,6,4,.4).value,M.coeff.at(-1));}});
test('A coefficient displacement equals its exact basis influence everywhere',()=>{for(const p of [1,3])for(let i=0;i<9;i++)for(let k=0;k<=60;k++){const t=k/10,a=M.spline(p,t,i,.7),b=M.spline(p,t,i,0);near(a.value-b.value,.7*a.N[i],1e-12);if(t<a.support[0]||t>a.support[1])near(a.value,b.value,1e-12);}});
test('The interior uniform cubic basis agrees with independently known cubic polynomials',()=>{for(const u of [.1,.4,.8]){const N=M.basis(9,3,2+u),expected=[(1-u)**3/6,(3*u**3-6*u*u+4)/6,(-3*u**3+3*u*u+3*u+1)/6,u**3/6];expected.forEach((v,i)=>near(N[i+2],v,1e-12));}});
test('Analytic spline derivatives agree with numerical derivatives away from knots',()=>{const e=1e-6;for(const p of [1,3])for(const t of [.17,.61,1.37,2.23,3.63,4.43,5.83]){const a=M.spline(p,t,4,.7),fd=(M.spline(p,t+e,4,.7).value-M.spline(p,t-e,4,.7).value)/(2*e);near(a.velocity,fd,2e-8);}});
test('Spline derivative endpoint conventions are one-sided and cubic derivatives are continuous',()=>{const e=1e-6;for(const p of [1,3]){const a=M.spline(p,0,4,.4),b=M.spline(p,6,4,.4);near(a.velocity,(M.spline(p,e,4,.4).value-a.value)/e,2e-5);near(b.velocity,(b.value-M.spline(p,6-e,4,.4).value)/e,2e-5);}for(const t of [1,2,3,4,5])near(M.spline(3,t-1e-7,4,.4).velocity,M.spline(3,t+1e-7,4,.4).velocity,2e-6);});
test('CV interval covariance equals numerical integration of the driving-noise response',()=>{for(const h of [.3,1,2]){const N=10000,dt=h/N,S=M.zeros(2);for(let i=0;i<N;i++){const u=(i+.5)*dt;S[0][0]+=.4*u*u*dt;S[0][1]+=.4*u*dt;S[1][0]+=.4*u*dt;S[1][1]+=.4*dt;}matrixNear(S,M.dynamics('cv',h,.4).Q,1e-8);}});
test('Markov posterior precision is block tridiagonal for local observations',()=>{for(const kind of ['rw','cv']){const p=M.posterior(kind,.3,.2),d=p.d;M.chol(p.info);M.chol(p.cov);for(let i=0;i<p.info.length;i++)for(let j=0;j<p.info.length;j++)if(Math.abs(Math.floor(i/d)-Math.floor(j/d))>1)near(p.info[i][j],0);assert.ok(Math.abs(p.cov[0][p.cov.length-1])>1e-12);}});
test('Marginalizing velocity need not preserve tridiagonal position precision',()=>{const p=M.posterior('cv',.3,.2),C=p.times.map((_,i)=>p.times.map((_,j)=>p.cov[2*i][2*j])),I=M.inverse(C);assert.ok(Math.abs(I[0][2])>1e-5);});
test('Exact sparse GP mean and variance agree with independently assembled dense kernels',()=>{for(const kind of ['rw','cv'])for(const q of [.05,.3,1])for(const sigma of [.05,.2,.5]){const p=M.posterior(kind,q,sigma);for(const t of [0,.1,.35,.7,1.35,2.4,3,4.8,5.99,6]){const a=M.queryGP(p,t),b=M.denseQuery(kind,q,sigma,t);near(a.mean,b.mean,2e-7);near(a.variance,b.variance,2e-7);assert.ok(a.bridge>=0);near(a.variance,a.bridge+a.supportVariance,1e-12);}}});
test('Bridge queries agree with adding an unobserved state and re-solving the entire chain',()=>{for(const kind of ['rw','cv'])for(const t of [.7,2.4,4.8]){const a=M.queryGP(M.posterior(kind,.3,.2),t),b=M.queryGP(M.posterior(kind,.3,.2,[t]),t);near(a.mean,b.mean,2e-7);near(a.variance,b.variance,2e-7);}});
test('Bridge variance is zero at support times, but posterior support variance is positive',()=>{for(const kind of ['rw','cv']){const p=M.posterior(kind,.3,.2);for(const t of p.times){const a=M.queryGP(p,t);near(a.bridge,0);assert.ok(a.variance>0);}}});
test('Random-walk bridge has the exact Brownian-bridge variance q a(h-a)/h',()=>{const p=M.posterior('rw',.3,.2);for(const t of [.1,.7,2.4,4.8]){const a=M.queryGP(p,t),[l,r]=a.interval;near(a.bridge,.3*(t-l)*(r-t)/(r-l),1e-12);}});
test('All seven static figures are deterministic and contain finite geometry',()=>{for(const name of Object.keys(F.defaults)){const a=F.render(name),b=F.render(name);assert.equal(a.svg,b.svg);assert.ok(a.svg.includes('<title>'));assert.ok(!/NaN|Infinity|undefined/.test(a.svg),name);assert.ok(a.metrics.length>=2);}});
test('All controls at extreme values produce finite figures and metrics',()=>{const cases={tangent:[{theta:-120,delta:-1.2},{theta:120,delta:1.2}],manifold:[{delta:-20,n:24},{delta:20,n:24}],optimize:[{angle:-100,steps:8},{angle:100,steps:8}],adjoint:[{theta:-90,tx:-.5,delta:-60},{theta:90,tx:1.8,delta:60}],spline:[{degree:1,t:0,selected:0,shift:-.8},{degree:3,t:6,selected:8,shift:.8}],gp:[{kind:'rw',q:.05,sigma:.05,t:0,matrix:'info'},{kind:'cv',q:1,sigma:.5,t:6,matrix:'cov'}],pose:[{angle:-175,u:0},{angle:180,u:.5},{angle:180,u:1}]};for(const [name,states] of Object.entries(cases))for(const s of states){const r=F.render(name,s);assert.ok(!/NaN|Infinity|undefined/.test(r.svg),name);assert.ok(!/NaN|Infinity|undefined/.test(JSON.stringify(r.metrics)),name);}});
test('planar blend axis lengths and determinant match the analytic expression',()=>{
 for (const degrees of [-175,0,45,120,180]) for(const u of [0,.15,.5,.75,1]){
  const angle=degrees*rad,r=M.interpolate(angle,u);
  const squared=1-4*u*(1-u)*Math.sin(angle/2)**2;
  near(r.blendScale**2,squared);
  near(M.valid2(r.matrix).det,squared);
  near(Math.hypot(r.matrix[0][1],r.matrix[1][1])**2,squared);
 }
});
test('live captions reflect the actual query and the selected one-sided slope',()=>{
 const check=F.render('gp',{kind:'rw',t:3});
 assert.match(check.caption,/Dense kernel check/);
 assert.equal(F.render('spline',{degree:1,t:3}).metrics.at(-1)[0],'right slope (m/s)');
 assert.equal(F.render('spline',{degree:1,t:6}).metrics.at(-1)[0],'left slope (m/s)');
});
