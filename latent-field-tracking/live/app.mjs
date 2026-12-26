import {covarianceLab,beamPeaks,LearningLab} from './model.mjs';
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
