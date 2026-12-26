// Generated from model.mjs and app.mjs by build.mjs.
(()=>{
'use strict';
// Original educational reductions of Eqs. (1)–(4) and (21), Wei et al. (2026).
// No author data, pretrained weights, source code, or benchmark claims.
const PI = Math.PI;
const linspace = (a,b,n) => Array.from({length:n},(_,i)=>a+(b-a)*i/(n-1));
function rng(seed=7) {
  let s=Number(seed)>>>0;
  return ()=>{s+=0x6D2B79F5;let t=s;t=Math.imul(t^t>>>15,t|1);t^=t+Math.imul(t^t>>>7,t|61);return((t^t>>>14)>>>0)/4294967296;};
}
function normal(r){return Math.sqrt(-2*Math.log(Math.max(r(),1e-15)))*Math.cos(2*PI*r());}
const dot = (a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
function steering(u,m=6){const d=Math.sqrt(m),k=Array.from({length:m},(_,i)=>i);return {re:k.map(k=>Math.cos(PI*k*u)/d),im:k.map(k=>Math.sin(PI*k*u)/d)};}
function covarianceMatrix(sources,noise,m=6){
  const re=Array.from({length:m},(_,i)=>Array.from({length:m},(_,j)=>i===j?noise:0));
  const im=Array.from({length:m},()=>Array(m).fill(0));
  for(const {u,power} of sources){const a=steering(u,m);for(let i=0;i<m;i++)for(let j=0;j<m;j++){
    re[i][j]+=power*(a.re[i]*a.re[j]+a.im[i]*a.im[j]);
    im[i][j]+=power*(a.im[i]*a.re[j]-a.re[i]*a.im[j]);
  }}return {re,im};
}
function cholesky(matrix){
  const n=matrix.re.length,re=Array.from({length:n},()=>Array(n).fill(0)),im=re.map(row=>row.slice());let logdet=0;
  for(let i=0;i<n;i++)for(let j=0;j<=i;j++){
    let sr=matrix.re[i][j],si=matrix.im[i][j];
    for(let k=0;k<j;k++){sr-=re[i][k]*re[j][k]+im[i][k]*im[j][k];si-=im[i][k]*re[j][k]-re[i][k]*im[j][k];}
    if(i===j){if(!(sr>0))throw new Error('Covariance is not positive definite');re[i][j]=Math.sqrt(sr);logdet+=Math.log(sr);}
    else{re[i][j]=sr/re[j][j];im[i][j]=si/re[j][j];}
  }return{re,im,logdet};
}
function complexGaussianLogLikelihood(samples,matrix){
  const L=cholesky(matrix),n=matrix.re.length;let ll=-samples.length*(n*Math.log(PI)+L.logdet);
  for(const z of samples){const yr=[],yi=[];for(let i=0;i<n;i++){
    let r=z.re[i],v=z.im[i];for(let j=0;j<i;j++){r-=L.re[i][j]*yr[j]-L.im[i][j]*yi[j];v-=L.re[i][j]*yi[j]+L.im[i][j]*yr[j];}
    yr[i]=r/L.re[i][i];yi[i]=v/L.re[i][i];ll-=yr[i]*yr[i]+yi[i]*yi[i];
  }}return ll;
}
function normalizeLogWeights(logw){const mx=Math.max(...logw);const w=logw.map(v=>Math.exp(v-mx)),sum=w.reduce((a,b)=>a+b,0);if(!(sum>0)||!Number.isFinite(sum))throw new Error('Invalid posterior weights');return w.map(v=>v/sum);}
function sampleSignal(sources,noise,m,n,random){return Array.from({length:n},()=>{
  const re=Array.from({length:m},()=>Math.sqrt(noise/2)*normal(random)),im=Array.from({length:m},()=>Math.sqrt(noise/2)*normal(random));
  for(const {u,power}of sources){const a=steering(u,m),cr=normal(random)*Math.sqrt(power/2),ci=normal(random)*Math.sqrt(power/2);for(let j=0;j<m;j++){re[j]+=a.re[j]*cr-a.im[j]*ci;im[j]+=a.re[j]*ci+a.im[j]*cr;}}return{re,im};
});}
function projectedPower(z,a){let r=0,i=0;for(let j=0;j<a.re.length;j++){r+=a.re[j]*z.re[j]+a.im[j]*z.im[j];i+=a.re[j]*z.im[j]-a.im[j]*z.re[j];}return r*r+i*i;}
function covarianceLab({separation=14,snr=8,snapshots=32,seed=7}={}){
  separation=Number(separation);snr=Number(snr);snapshots=Math.max(1,Math.round(snapshots));
  const sensors=6,noise=10**(-snr/10),trueAngles=[-separation/2,separation/2],sources=trueAngles.map(t=>({u:Math.sin(t*PI/180),power:1}));
  const samples=sampleSignal(sources,noise,sensors,snapshots,rng(seed));
  const angles=linspace(-50,50,201),beamRaw=angles.map(t=>samples.reduce((s,z)=>s+projectedPower(z,steering(Math.sin(t*PI/180),sensors)),0)/snapshots);
  const beamMax=Math.max(...beamRaw),beam=beamRaw.map(x=>x/beamMax);
  const logLikelihood=angles.map(t=>complexGaussianLogLikelihood(samples,covarianceMatrix([sources[0],{u:Math.sin(t*PI/180),power:1}],noise,sensors)));
  const posterior=normalizeLogWeights(logLikelihood),mi=posterior.indexOf(Math.max(...posterior));
  const covariance=covarianceMatrix(sources,noise,sensors),sampleRe=Array.from({length:sensors},()=>Array(sensors).fill(0)),sampleIm=sampleRe.map(row=>row.slice());
  for(let i=0;i<sensors;i++)for(let j=0;j<sensors;j++)for(const z of samples){sampleRe[i][j]+=(z.re[i]*z.re[j]+z.im[i]*z.im[j])/snapshots;sampleIm[i][j]+=(z.im[i]*z.re[j]-z.re[i]*z.im[j])/snapshots;}
  // The comparison *models* independent channels by zeroing the off-diagonal
  // entries of Σ. Equal-magnitude steering makes their variances constant.
  // The joint distribution of powers in the original model need not be flat.
  const variance=noise+sources.reduce((s,v)=>s+v.power,0)/sensors;
  const diagonalLL=-snapshots*(sensors*Math.log(PI*variance)+sampleRe.reduce((s,row,i)=>s+row[i],0)/variance);
  const diagonalLogLikelihood=angles.map(()=>diagonalLL);
  const intensityPosterior=normalizeLogWeights(diagonalLogLikelihood);
  const mean=dot(angles,posterior),sd=Math.sqrt(dot(angles.map(x=>(x-mean)**2),posterior));
  return{angles,beam,beamRaw,posterior,intensityPosterior,diagonalLogLikelihood,mapAngle:angles[mi],trueAngles,covarianceRe:covariance.re,covarianceIm:covariance.im,sampleRe,sampleIm,samples,noise,sensors,snapshots,seed,snr,separation,logLikelihood,phaseInformation:Math.max(...logLikelihood)-Math.min(...logLikelihood),posteriorPeak:posterior[mi],posteriorMean:mean,posteriorSD:sd};
}

// The two endpoints lack a neighbor on one side. Count interior maxima only.
function beamPeaks(scan,threshold){
  return scan.angles.filter((angle,i)=>{
    const y=scan.beam;
    return i>0&&i<y.length-1&&y[i]>=threshold&&y[i]>y[i-1]&&y[i]>=y[i+1];
  });
}
const X=linspace(-.92,.92,81),T=linspace(-5,4.5,49),G=T.map(Math.exp),STEP=1.7/80;
const priorMu=Math.log(2),priorSigma=1.1;
const basis=c=>[1,c,Math.sin(PI*c),Math.cos(2*PI*c)];
const trueMu=x=>Math.log(2)+1.1*Math.sin(PI*x)+.4*Math.cos(2*PI*x);
const trueSigma=.45;
function reflect(x){while(x>.85||x<-.85){if(x>.85)x=1.7-x;if(x<-.85)x=-1.7-x;}return x;}
function normalLog(x,mu,sigma){return-.5*((x-mu)/sigma)**2-Math.log(sigma)-.5*Math.log(2*PI);}
function lognormalPDF(g,mu,sigma){return Math.exp(normalLog(Math.log(g),mu,sigma))/g;}
function solve(A,b){
  const n=b.length,M=A.map((r,i)=>[...r,b[i]]);
  for(let k=0;k<n;k++){let p=k;for(let i=k+1;i<n;i++)if(Math.abs(M[i][k])>Math.abs(M[p][k]))p=i;[M[k],M[p]]=[M[p],M[k]];const d=M[k][k];if(Math.abs(d)<1e-12)throw new Error('Singular regression');for(let j=k;j<=n;j++)M[k][j]/=d;for(let i=0;i<n;i++)if(i!==k){const f=M[i][k];for(let j=k;j<=n;j++)M[i][j]-=f*M[k][j];}}
  return M.map(r=>r[n]);
}
const meanOf=p=>dot(X,p);
function predict(p,direction){const out=Array(X.length).fill(0),sigma=.035;for(let i=0;i<X.length;i++){
  const m=reflect(X[i]+direction*STEP),q=X.map(x=>Math.exp(-.5*((x-m)/sigma)**2)),s=q.reduce((a,b)=>a+b,0);for(let j=0;j<X.length;j++)out[j]+=p[i]*q[j]/s;
}return out;}
function filter(predicted,samples,noise,mu,sigma){
  const n=samples[0].re.length,L=samples.length,energy=samples.reduce((s,z)=>s+dot(z.re,z.re)+dot(z.im,z.im),0);
  const projection=X.map(u=>samples.reduce((s,z)=>s+projectedPower(z,steering(u,n)),0));
  const powerPrior=T.map(t=>normalLog(t,mu,sigma)); // equal Δlogγ grid, Gaussian density in logγ; no 1/γ.
  const logw=[];for(let i=0;i<X.length;i++)for(let j=0;j<T.length;j++){
    const g=G[j],logdet=(n-1)*Math.log(noise)+Math.log(noise+g),q=energy/noise-g*projection[i]/(noise*(noise+g));
    logw.push(Math.log(Math.max(predicted[i],1e-300))+powerPrior[j]-L*logdet-q);
  }
  const w=normalizeLogWeights(logw),px=Array(X.length).fill(0),pt=Array(T.length).fill(0);
  for(let i=0;i<X.length;i++)for(let j=0;j<T.length;j++){const v=w[i*T.length+j];px[i]+=v;pt[j]+=v;}
  return{px,pt,elog:dot(T,pt),elog2:dot(T.map(t=>t*t),pt),logPowerBoundaryMass:pt[0]+pt.at(-1)};
}
class LearningLab {
  constructor(options={}){this.reset(options);}
  reset(options={}){
    this.options={snr:6,seed:7,learning:true,...this.options,...options};this.random=rng(this.options.seed);this.frame=0;this.cycle=0;this.trainingCount=0;this.trace=[];this.sumErrorLearned=0;this.sumErrorFixed=0;
    this.noise=2*10**(-this.options.snr/10);this.beta=[priorMu,0,0,0];
    // Tikhonov regularization about the context-free initial mean, not truth.
    this.A=Array.from({length:4},(_,i)=>Array.from({length:4},(_,j)=>i===j?12:0));this.b=[12*priorMu,0,0,0];
    this.pLearned=normalizeLogWeights(X.map(x=>normalLog(x,-.7,.18)));this.pFixed=this.pLearned.slice();
    this.xTruth=-.85;this.xLearned=meanOf(this.pLearned);this.xFixed=this.xLearned;this.context=this.xLearned;this.mu=priorMu;this.expectedLogPower=null;this.sigma=priorSigma;this.samplePower=0;this.boundaryMass=0;
    return this.getState();
  }
  step(){
    // The generator knows the hidden trajectory and field. Estimators receive only samples, noise and motion direction.
    const direction=Math.floor(this.frame/80)%2===0?1:-1;
    this.frame++;this.cycle=Math.floor((this.frame-1)/80)+1;this.xTruth=reflect(-.85+this.frame*STEP);
    const gamma=Math.exp(trueMu(this.xTruth)+trueSigma*normal(this.random));
    const samples=sampleSignal([{u:this.xTruth,power:gamma}],this.noise,4,3,this.random);
    this.samplePower=samples.reduce((s,z)=>s+dot(z.re,z.re)+dot(z.im,z.im),0)/3;
    this.updateFromSamples(samples,direction);
    this.sumErrorLearned+=(this.xLearned-this.xTruth)**2;this.sumErrorFixed+=(this.xFixed-this.xTruth)**2;
    this.trace.push({frame:this.frame,truth:this.xTruth,learned:this.xLearned,fixed:this.xFixed});
    return this.getState();
  }
  updateFromSamples(samples,direction){
    const predLearned=predict(this.pLearned,direction),predFixed=predict(this.pFixed,direction);
    this.context=meanOf(this.pLearned); // frozen preceding posterior mean, never hidden xTruth
    const phi=basis(this.context),mu=this.options.learning?dot(phi,this.beta):priorMu;
    // Same fixed spread in both filters isolates learning the context-dependent mean.
    this.sigma=priorSigma;
    this.mu=mu;
    const qLearned=filter(predLearned,samples,this.noise,mu,this.sigma),qFixed=filter(predFixed,samples,this.noise,priorMu,priorSigma);
    this.expectedLogPower=qLearned.elog;this.pLearned=qLearned.px;this.pFixed=qFixed.px;this.xLearned=meanOf(this.pLearned);this.xFixed=meanOf(this.pFixed);this.boundaryMass=qLearned.logPowerBoundaryMass;
    if(this.options.learning){
      // Exact regularized M-step for μθ(c)=φ(c)ᵀβ with fixed per-step σ.
      // Known existence gives weight one. Posterior targets and contexts stay frozen.
      for(let i=0;i<4;i++){this.b[i]+=phi[i]*qLearned.elog;for(let j=0;j<4;j++)this.A[i][j]+=phi[i]*phi[j];}
      this.beta=solve(this.A,this.b);this.trainingCount++;
    }
    return{posteriorLogPower:qLearned.pt,expectedLogPower:qLearned.elog,context:this.context};
  }
  getState(){
    const powerGrid=linspace(.02,14,200),mu=this.options.learning?dot(basis(this.context),this.beta):priorMu;
    const currentSigma=priorSigma;
    return{frame:this.frame,cycle:this.cycle,xTruth:this.xTruth,xLearned:this.xLearned,xFixed:this.xFixed,context:this.context,mu,previousMu:this.mu,expectedLogPower:this.expectedLogPower,sigma:currentSigma,priorMu,priorSigma,truthMu:trueMu(this.context),truthSigma:trueSigma,trace:this.trace.slice(),
      field:linspace(X[0],X.at(-1),101).map(x=>({x,truth:Math.exp(trueMu(x)+trueSigma**2/2),learned:Math.exp((this.options.learning?dot(basis(x),this.beta):priorMu)+currentSigma**2/2),fixed:Math.exp(priorMu+priorSigma**2/2),medianTruth:Math.exp(trueMu(x)),medianLearned:Math.exp(this.options.learning?dot(basis(x),this.beta):priorMu),medianFixed:Math.exp(priorMu)})),
      powerGrid,pdfLearned:powerGrid.map(g=>lognormalPDF(g,mu,currentSigma)),pdfFixed:powerGrid.map(g=>lognormalPDF(g,priorMu,priorSigma)),pdfTruth:powerGrid.map(g=>lognormalPDF(g,trueMu(this.context),trueSigma)),
      positionGrid:X.slice(),posteriorLearned:this.pLearned.slice(),posteriorFixed:this.pFixed.slice(),samplePower:this.samplePower,rmseLearned:this.frame?Math.sqrt(this.sumErrorLearned/this.frame):0,rmseFixed:this.frame?Math.sqrt(this.sumErrorFixed/this.frame):0,
      trainingCount:this.trainingCount,seed:this.options.seed,snr:this.options.snr,learning:this.options.learning,noise:this.noise,beta:this.beta.slice(),boundaryMass:this.boundaryMass,snapshots:3,sensors:4};
  }
}


const $=id=>document.getElementById(id),C={teal:'#2f6b4f',rust:'#a94f2a',gray:'#84908f',ink:'#203129',line:'#d8ded7'};
const query=new URLSearchParams(location.search);
let lab=(query.get('lab')||query.get('demo'))==='learning'?'learning':'covariance',cov,learning=new LearningLab(),timer=null,busy=false;
const f=(x,n=2)=>Number.isFinite(x)?x.toFixed(n):'—';
const metric=(name,value)=>`<div class="metric"><span>${name}</span><strong>${value}</strong></div>`;
const peakScale=a=>{const m=Math.max(...a);return a.map(x=>x/m);};
function ticks(a,b,n=4){return Array.from({length:n+1},(_,i)=>a+(b-a)*i/n);}
function number(x){return String(Number(x.toFixed(2)));}
function chart(id,{series,xmin,xmax,ymin=0,ymax,xlabel='',ylabel='',markers=[],threshold=null,highlights=[],empty=''}){
 const el=$(id),vb=el.getAttribute('viewBox').split(' ').map(Number),w=vb[2],h=vb[3],m={l:43,r:19,t:markers.some(marker=>marker.label)?26:12,b:31},pw=w-m.l-m.r,ph=h-m.t-m.b;
 if(!Number.isFinite(ymax)||ymax<=ymin)ymax=ymin+1;
 const X=x=>m.l+(x-xmin)/(xmax-xmin)*pw,Y=y=>m.t+(ymax-y)/(ymax-ymin)*ph;
 let html=`<rect x="${m.l}" y="${m.t}" width="${pw}" height="${ph}" fill="#fffefb"/>`;
 for(const y of ticks(ymin,ymax,3))html+=`<line x1="${m.l}" y1="${Y(y)}" x2="${w-m.r}" y2="${Y(y)}" stroke="${C.line}" stroke-width=".8"/><text x="${m.l-7}" y="${Y(y)+4}" text-anchor="end">${number(y)}</text>`;
 for(const x of ticks(xmin,xmax,4))html+=`<text x="${X(x)}" y="${h-15}" text-anchor="middle">${number(x)}</text>`;
 html+=`<text x="${w-m.r}" y="${h-1}" text-anchor="end" style="font-size:11px">${xlabel}</text>`;
 if(ylabel)html+=`<text x="${m.l+3}" y="10" style="font-size:10px">${ylabel}</text>`;
 if(threshold!==null)html+=`<line x1="${m.l}" y1="${Y(threshold)}" x2="${w-m.r}" y2="${Y(threshold)}" stroke="${C.rust}" stroke-dasharray="3 4" opacity=".6"/><text x="${w-m.r-3}" y="${Y(threshold)-4}" text-anchor="end" style="font-size:10px;fill:${C.rust}">threshold</text>`;
 for(const marker of markers){html+=`<line x1="${X(marker.x)}" y1="${m.t}" x2="${X(marker.x)}" y2="${h-m.b}" stroke="${marker.color||C.gray}" stroke-dasharray="3 4" opacity=".5"/>`;if(marker.label)html+=`<text x="${X(marker.x)+(marker.row?4:-4)}" text-anchor="${marker.row?'start':'end'}" y="16" style="font-size:13px;font-weight:600;fill:${marker.color||C.gray}">${marker.label}</text>`;}
 for(const s of series){if(!s.x.length)continue;const path=s.x.map((x,i)=>(i?'L':'M')+X(x).toFixed(2)+','+Y(Math.max(ymin,Math.min(ymax,s.y[i]))).toFixed(2)).join(' ');html+=`<path d="${path}" fill="none" stroke="${s.color}" stroke-width="${s.width||2.2}"${s.dash?' stroke-dasharray="'+s.dash+'"':''} stroke-linejoin="round" stroke-linecap="round"/>`;if(s.x.length===1)html+=`<circle cx="${X(s.x[0])}" cy="${Y(s.y[0])}" r="3" fill="${s.color}"/>`;}
 for(const {x,y} of highlights)html+=`<circle cx="${X(x)}" cy="${Y(y)}" r="4.3" stroke="${C.rust}" stroke-width="2.3" fill="#fffefb"><title>Beam peak at ${f(x,1)}°</title></circle>`;
 if(empty)html+=`<text x="${m.l+pw/2}" y="${m.t+ph/2}" text-anchor="middle" style="font-size:14px;fill:${C.ink}">${empty}</text>`;
 el.innerHTML=html;
}
function heatmap(data){const n=data.length,max=Math.max(...data.flat().map(Math.abs)),left=44,top=15,cell=23;let html='';for(let i=0;i<n;i++){html+=`<text x="${left-10}" y="${top+i*cell+16}" text-anchor="end">${i+1}</text><text x="${left+i*cell+12}" y="${top+n*cell+15}" text-anchor="middle">${i+1}</text>`;for(let j=0;j<n;j++){const z=data[i][j]/max,base=z>=0?[47,107,79]:[169,79,42],rgb=base.map(v=>Math.round(255+(v-255)*Math.abs(z)));html+=`<rect x="${left+j*cell}" y="${top+i*cell}" width="${cell-1}" height="${cell-1}" fill="rgb(${rgb})"><title>Sensor ${i+1}, ${j+1}: ${f(data[i][j],3)}</title></rect>`;}}html+=`<text x="113" y="188" text-anchor="middle" style="font-size:10px">rust −${f(max)} · white 0 · green +${f(max)}</text>`;$('matrix-chart').innerHTML=html;}
function seed(id){const n=Math.max(1,Math.min(9999,Math.round(Number($(id).value)||7)));$(id).value=n;return n;}
function calculateCovariance(){cov=covarianceLab({separation:Number($('separation').value),snr:Number($('snr').value),snapshots:Number($('snapshots').value),seed:seed('cov-seed')});renderCovariance();}
function renderCovariance(){if(!cov)return;const threshold=Number($('threshold').value),peaks=beamPeaks(cov,threshold);
 for(const button of document.querySelectorAll('[data-separation]'))button.setAttribute('aria-pressed',String(+button.dataset.separation===cov.separation));
 $('separation-value').value=cov.separation+'°';$('snr-value').value=cov.snr+' dB';$('threshold-value').value=f(threshold);$('frame-label').textContent=cov.snapshots+' independent snapshot'+(cov.snapshots===1?'':'s');
 chart('angle-chart',{series:[{x:cov.angles,y:peakScale(cov.intensityPosterior),color:C.gray,dash:'5 4',width:1.7},{x:cov.angles,y:cov.beam,color:C.rust},{x:cov.angles,y:peakScale(cov.posterior),color:C.teal,width:2.8}],xmin:-50,xmax:50,ymin:0,ymax:1.05,xlabel:'candidate bearing (degrees)',threshold,highlights:peaks.map(x=>({x,y:cov.beam[cov.angles.indexOf(x)]})),markers:[{x:cov.trueAngles[0],label:'Known '+f(cov.trueAngles[0],1)+'°',color:C.ink,row:0},{x:cov.trueAngles[1],label:'True '+f(cov.trueAngles[1],1)+'°',row:1,color:C.teal}]});
 heatmap(cov.sampleRe);
 $('cov-metrics').innerHTML=metric('Full-likelihood MAP',f(cov.mapAngle,1)+'°')+metric('True second bearing',f(cov.trueAngles[1],1)+'°')+metric('Beam peaks kept',String(peaks.length))+metric('Posterior std. dev.',(cov.posteriorSD<.01?'<0.01':f(cov.posteriorSD,2))+'°');
 $('angle-note').textContent=(peaks.length?'Beam peaks at '+peaks.map(x=>f(x,1)+'°').join(', ')+'. ':'No interior peak passes the threshold. ')+
  (peaks.length===1?'One beam peak for two sources. ':peaks.length===2?'Two candidates pass this cutoff. ':'')+'Threshold changes only the beam selection.';
}
function renderLearning(){const s=learning.getState(),t=s.trace,x=t.map(p=>p.frame),fieldX=s.field.map(p=>p.x);$('frame-label').textContent='Frame '+s.frame+' · '+s.trainingCount+' updates';$('learn-snr-value').value=s.snr+' dB';
 chart('track-chart',{series:[{x,y:t.map(p=>p.truth),color:C.gray,dash:'4 3'},{x,y:t.map(p=>p.fixed),color:C.rust,width:1.8},{x,y:t.map(p=>p.learned),color:C.teal,width:2}],xmin:0,xmax:Math.max(80,s.frame),ymin:-1,ymax:1,xlabel:'frame',empty:s.frame?'':'Press Play, Step or Run to begin'});
 const max=Math.max(...s.field.flatMap(p=>[p.medianTruth,p.medianLearned,p.medianFixed]));chart('field-chart',{series:[{x:fieldX,y:s.field.map(p=>p.medianTruth),color:C.gray,dash:'4 3'},{x:fieldX,y:s.field.map(p=>p.medianFixed),color:C.rust,width:1.6},{x:fieldX,y:s.field.map(p=>p.medianLearned),color:C.teal,width:2.5}],xmin:fieldX[0],xmax:fieldX.at(-1),ymin:0,ymax:Math.ceil(max*1.06),xlabel:'prior position estimate',markers:[{x:s.context,color:C.teal}]});
 const maxPDF=Math.max(...s.pdfLearned,...s.pdfFixed,...s.pdfTruth)*1.08;chart('density-chart',{series:[{x:s.powerGrid,y:s.pdfTruth,color:C.gray,dash:'4 3'},{x:s.powerGrid,y:s.pdfFixed,color:C.rust,width:1.5},{x:s.powerGrid,y:s.pdfLearned,color:C.teal,width:2.5}],xmin:0,xmax:14,ymin:0,ymax:maxPDF,xlabel:'signal power'});
 $('context-label').textContent='previous estimate '+f(s.context)+' · log SD '+f(s.sigma);
 $('learn-metrics').innerHTML=metric('Adaptive RMSE',s.frame?f(s.rmseLearned,4):'—')+metric('Fixed RMSE',s.frame?f(s.rmseFixed,4):'—')+metric('Median before fit',f(Math.exp(s.previousMu),3))+metric('Median after fit',f(Math.exp(s.mu),3));
 $('position-metrics').innerHTML=metric('True position',f(s.xTruth,3))+metric('Adaptive estimate',f(s.xLearned,3));
 $('learning-note').textContent=!s.frame?'The priors start together. Step once to see how the first inferred power changes the median.':
  !s.learning?'Updates are off. Both filters use the fixed prior on the same samples. Their position errors match.':
  'Last step used posterior mean log power '+f(s.expectedLogPower,3)+'. Position RMSE covers all '+s.frame+' frames.';
}
function stop(){if(timer){clearInterval(timer);timer=null;}$('play').textContent='▶ Play';$('play').setAttribute('aria-pressed','false');}
function next(){learning.step();renderLearning();}
function resetLearning(){stop();learning.reset({snr:Number($('learn-snr').value),seed:seed('learn-seed'),learning:$('learning-on').checked});renderLearning();}
function setLab(name){stop();lab=name;document.querySelectorAll('[data-lab]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.lab===lab)));for(const name of ['covariance','learning']){$(name+'-controls').hidden=name!==lab;$(name+'-view').hidden=name!==lab;$(name+'-explanation').hidden=name!==lab;}
 $('result-title').textContent=lab==='covariance'?'Which bearings fit the samples?':'How does the prior change?';$('scope').textContent=lab==='covariance'?'Synthetic data. The likelihood knows the first bearing, both powers and noise variance. Beam power uses the same samples with less information.':'Synthetic data. One object is always present. Both grid filters use the same measurements. Gray curves show truth for evaluation only.';
 if(!document.documentElement.classList.contains('embedded')){const url=new URL(location.href);url.searchParams.set('lab',lab);history.replaceState(null,'',url.pathname+url.search);}if(lab==='covariance'){if(!cov)calculateCovariance();else renderCovariance();}else renderLearning();
}
for(const button of document.querySelectorAll('[data-separation]'))button.onclick=()=>{
  $('separation').value=button.dataset.separation;
  calculateCovariance();
};
for(const id of ['separation','snr'])$(id).addEventListener('input',calculateCovariance);
for(const id of ['snapshots','cov-seed'])$(id).addEventListener('change',calculateCovariance);
$('threshold').addEventListener('input',renderCovariance);$('resample').onclick=()=>{$('cov-seed').value=seed('cov-seed')%9999+1;calculateCovariance();};
$('cov-reset').onclick=()=>{$('separation').value=14;$('snr').value=8;$('snapshots').value=32;$('threshold').value=.6;$('cov-seed').value=7;calculateCovariance();};
$('learn-snr').addEventListener('input',resetLearning);$('learn-seed').addEventListener('change',resetLearning);$('learning-on').addEventListener('change',resetLearning);$('learn-reset').onclick=resetLearning;
$('step').onclick=()=>{stop();next();};$('play').onclick=()=>{if(timer){stop();return;}$('play').textContent='Ⅱ Pause';$('play').setAttribute('aria-pressed','true');next();timer=setInterval(next,100);};
$('run').onclick=async()=>{if(busy)return;
 busy=true;stop();
 const controls=Array.from(document.querySelectorAll('#learning-controls :is(button,input,select)'));
 controls.forEach(el=>el.disabled=true);
 $('run').textContent='Computing…';
 const steps=Number($('passes').value)*80;
 try{
  for(let i=0;i<steps;i++){
   if(i%20===0){
    await new Promise(resolve=>requestAnimationFrame(resolve));
    if(document.hidden||document.documentElement.dataset.bentoPaused==='true'||lab!=='learning')break;
   }
   learning.step();
  }
  if(lab==='learning')renderLearning();
 }finally{
  controls.forEach(el=>el.disabled=false);$('run').textContent='Run selected traversals';busy=false;
 }};
for(const b of document.querySelectorAll('[data-lab]'))b.onclick=()=>setLab(b.dataset.lab);
window.addEventListener('bento-live-visibility',e=>{if(e.detail?.paused)stop();});document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});window.addEventListener('pagehide',stop);
setLab(lab);

})();
