import {track,readings} from './track.mjs';
import {DEFAULTS,referenceDensity,score} from './model.mjs';
import {PEAK,probe,normal,mass,belief,balance,recovery,compareFits} from './experiments.mjs';
import {drawPlots} from './plots.mjs';
import {labs} from './labs.mjs';

const $ = id => document.getElementById(id);
const fmt = (x,n=2) => (Math.abs(x)<.5*10**(-n)?0:x).toFixed(n).replace('-','−');
const signed = x => (x>1e-10?'+':'')+fmt(x,Math.abs(x)>1e-10&&Math.abs(x)<.005?4:2);
const big = (name,value,compact=false) => `<div class="key">${name}</div><div class="big ${compact?'compact':''}">${value}</div>`;
const row = (key,value) => `<div class="row"><span>${key}</span><b class="num">${value}</b></div>`;
const range = (id,label,min,max,step=.05,n=2) => `<label class="control">${label}
  <span class="row"><input aria-label="${label}" id="${id}" type="range" min="${min}" max="${max}" step="${step}">
  <output for="${id}" data-digits="${n}"></output></span></label>`;
const actions = (...buttons) => `<div class="actions">${buttons.map(([id,text])=>`<button id="${id}">${text}</button>`).join('')}</div>`;
const set = patch => { Object.assign(state,patch); render(); };
const curve = (fn,color,name,props) => ({fn,color,name,...props});
const arrow = x => `<svg aria-hidden="true" viewBox="0 0 42 24"><path d="M2 12H39 M28 2L39 12L28 22" fill="none" stroke="currentColor" stroke-width="3" transform="rotate(${x<0?180:0} 21 12)"/></svg>`;

const base={...DEFAULTS};
const presets=actions(['two-wells','Two peaks'],['one-well','One peak']);
const shapeButtons={'two-wells':()=>set({a:.35,b:-1.3,c:0}),'one-well':()=>set({a:.35,b:.8,c:0})};
const shapes=range('a','Tail strength',.15,.8)+range('b','Well shape',-2,2,.1)+range('c','Tilt',-1,1);
const sensor=range('z','Reading',-2.5,2.5)+range('R','Noise variance',.1,2.5);
const plot=(title,range,series,props={})=>({title,range,series,...props});
const densityPlot=(range,series,props)=>plot('Probability density',range,series,{positive:true,...props});
const table=(heads,rows)=>`<table><thead><tr>${heads.map(h=>`<th>${h}</th>`).join('')}</tr></thead><tbody>${rows.map(r=>`<tr>${r.map(x=>`<td>${x}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
const list=(array,decimals=2)=>array.map(v=>fmt(v,decimals)).join('  ·  ');
const percent=x=>x>.9995?'>99.9%':x<.0005?'<0.1%':fmt(100*x,1)+'%';
const detailMoments=m=>table(m.slice(0,7).map((_,i)=>'Order '+i),[m.slice(0,7).map(x=>fmt(x,4))]);
const windowFor=({a,b})=>{
  const bound=Math.max(2,Math.ceil(Math.sqrt((Math.sqrt(b*b+12*a)-b)/(2*a))*2)/2);
  return [-bound,bound];
};
function select(id,active) { $(id).setAttribute('aria-pressed',String(active)); }

const moreViews={
  shape:{
    defaults:{...base},
    title:'Two possible doors',
    controls:range('b','Well shape',-2,1.5,.1)+presets,
    buttons:shapeButtons,
    inspect(s) {
      const {density,gaussian,m,variance}=belief(s);
      select('one-well',s.b===.8);select('two-wells',s.b===-1.3);
      const range=[-4,4];
      const center=fn=>percent(mass(fn,-.4,.4));
      return {
        plots:[densityPlot(range,[curve(density,'green','Quartic',{fill:true}),curve(gaussian,'blue','Gaussian',{dash:true})],
          {band:[-.4,.4],description:'Green and blue share mean and variance. The shaded interval surrounds the midpoint.'})],
        answer: big('Quartic · shaded strip',center(density))+
          row('Gaussian · same strip',center(gaussian))+row('Both means','0.00')+row('Both variances',fmt(variance))+
          `<p>${s.b<0?'Two peaks surround a valley. The Gaussian puts its peak in the middle.':'Both curves now peak at the center. Their tails still differ.'}</p>`,
        detail:table(['Shape','Mean','Variance','Fourth moment'],[['Quartic','0',fmt(variance,4),fmt(m[4],4)],['Gaussian','0',fmt(variance,4),fmt(3*variance**2,4)]])
      };
    }
  },
  balance:{
    defaults:{z:1.2,R:.5},
    title:'A noisy reading',
    controls:sensor+actions(['precise','Precise'],['noisy','Noisy']),
    buttons:{precise:()=>set({R:.1}),noisy:()=>set({R:2.5})},
    inspect({z,R}) {
      const {prior,observation,posterior,mean,variance}=balance(z,R);
      const range=[-4,4];
      return {
        plots:[
          densityPlot(range,[curve(normal(.5,2),'green','Prior',{fill:true}),curve(normal(mean,variance),'blue','Posterior')],{marks:[{x:mean,y:normal(mean,variance)(mean)}]}),
          plot('Scores',range,[curve(prior,'green','Prior'),curve(observation,'rust','Observation',{dash:true}),curve(posterior,'blue','Sum')],{marks:[{x:mean,y:0}]})
        ],
        answer:big('Posterior mean',fmt(mean))+
          row('Prior mean','0.50')+row('Weight on reading',percent(2/(2+R)))+row('Posterior variance',fmt(variance))+
          `<p>At ${fmt(mean)}, the two scores are ${signed(prior(mean))} and ${signed(observation(mean))}. Their sum is zero.</p>`
      };
    }
  },
  score:{
    defaults:{...base,order:2},
    title:'Fit from moments',
    controls:actions(['quad','Quadratic'],['quart','Quartic'])+shapes+presets,
    buttons:{...shapeButtons,quad:()=>set({order:2}),quart:()=>set({order:4})},
    inspect(s) {
      const reference=belief(s);
      const {m,density,gaussian,lambda,fit,fitted}=reference;
      const q=s.order===2;
      select('quad',q);select('quart',!q);
      const range=windowFor(s);
      const {coefficients,rms,maxResidual}=compareFits(reference,s.order);
      const options={dash:true};
      const data=fit.A.slice(0,s.order).map((r,i)=>[...r.slice(0,s.order),fit.rhs[i]].map(x=>fmt(x,3)));
      return {
        plots:[
          densityPlot(range,[curve(density,'green','Reference',{fill:true}),curve(q?gaussian:x=>referenceDensity(fitted,x),'rust','Fit',options)]),
          plot('Score',range,[curve(x=>score(lambda,x),'green','Reference'),curve(x=>score(coefficients,x),'rust','Fit',options)])
        ],
        answer:row('RMS score error',fmt(rms,3))+row('Equation residual',maxResidual.toExponential(1))+
          `<p>${q?'A straight score fits only one Gaussian peak. Try Quartic.':'The cubic score matches this quartic reference.'}</p>`,
        detail:`<h3>Fitted energy coefficients</h3><p class="num">${list(coefficients.slice(0,s.order),5)}</p>
          <h3>Input moments</h3>${detailMoments(m.slice(0,2*s.order-1))}<h3>Linear system</h3>`+
          table([...data.map((_,i)=>'Column '+(i+1)),'Right side'],data)+
          `<p>Largest absolute residual &nbsp; ${maxResidual.toExponential(2)}</p>`
      };
    }
  },
  closure:{
    defaults:{...base,reveal:false},
    title:'Missing moments',
    controls:shapes+actions(['solve','Recover both moments']),
    buttons:{solve:()=>set({reveal:!state.reveal})},
    inspect(s) {
      const {density,closure,m}=belief(s);
      $('solve').className='primary';
      $('solve').textContent=s.reveal?'Hide recovered values':'Recover both moments';
      const points=m.slice(0,7).map((v,i)=>[i,v]);
      const reference=[[7,m[7]],[8,m[8]]];
      const recovered=reference.map(([k])=>[k,closure.moments[k]]);
      const series=[{points,color:'blue',name:'Known',dots:true},{points:reference,color:'rust',name:'Reference',scatter:true,radius:8}];
      if(s.reveal)series.push({points:recovered,color:'green',name:'Recovered',dots:true,dash:true});
      const min=Math.min(...m),max=Math.max(...m);
      const error=Math.max(...reference.map(([k,value])=>Math.abs(value-closure.moments[k])));
      return {
        plots:[
          densityPlot(windowFor(s),[curve(density,'green','Quartic belief',{fill:true})]),
          plot('Moment by order',[-.2,8.2],series,{ticks:m.map((_,i)=>i),limits:[min-.1*(max-min),max+.1*(max-min)],band:[6.5,8.2]})
        ],
        answer:`<div class="key">Stein calculation</div>`+
          row('Seventh moment',s.reveal?fmt(closure.moments[7],4):'?')+
          row('Eighth moment',s.reveal?fmt(closure.moments[8],4):'?')+
          (s.reveal?row('Largest error',error.toExponential(1))+`<p>${s.c?'Return Tilt to zero to restore symmetry.':'Symmetry cancels odd moments. Now add a tilt.'}</p>`:
            '<p>Use orders zero to six. The orange points are held back to check the solve.</p>'),
        detail:detailMoments(m)+table(['Order','Reference','Stein calculation'],reference.map(([k,v])=>[k,fmt(v,6),s.reveal?fmt(closure.moments[k],6):'?']))
      };
    }
  },
  update:{
    defaults:{...base,applied:true},
    title:'One observation',
    controls:sensor+range('c','Prior tilt',-1,1)+actions(['left','Left door'],['right','Right door'])+actions(['apply-update','Show prior only']),
    buttons:{left:()=>set({z:-1.35,applied:true}),right:()=>set({z:1.35,applied:true}),'apply-update':()=>set({applied:!state.applied})},
    inspect(s) {
      const {fit,density,posterior,prior}=belief(s);
      const bound=Math.max(3,windowFor(s)[1]);
      const range=[-bound,bound], shown=s.applied?posterior:prior;
      $('apply-update').textContent=s.applied?'Show prior only':'Apply observation';
      const densities=[curve(density,'green','Prior',{fill:true})];
      const scores=[curve(x=>score(fit.lambda,x),'green','Prior'),curve(x=>(s.z-x)/s.R,'rust','Observation',{dash:true})];
      if(s.applied) {
        densities.push(curve(x=>referenceDensity(posterior,x),'blue','Posterior'));
        scores.push(curve(x=>score(posterior.lambda,x),'blue','Sum'));
      }
      return {
        plots:[
          densityPlot(range,densities,{marks:[{x:s.z}],title:'Density and reading'}),
          plot('Scores',range,scores)
        ],
        answer:big(s.applied?'Posterior · right side':'Prior · right side',percent(mass(x=>referenceDensity(shown,x),0,shown.radius)),true)+
          (s.applied?row('Before reading',percent(mass(density,0,prior.radius))):'')+
          `<p>${s.applied?'Orange marks the reading. Blue adds its score once.':'Only the prior is active. The dashed line shows what the reading would add.'}</p>`,
        detail:table(['Energy term','Prior','Change','Result'],fit.lambda.map((x,i)=>[i+1,fmt(x,4),fmt(shown.lambda[i]-x,4),fmt(shown.lambda[i],4)]))+
          `<p>Reference mean ${fmt(shown.moments[1],4)} · Variance ${fmt(shown.moments[2]-shown.moments[1]**2,4)}</p>`
      };
    }
  },
  recovery:{
    defaults:{z:1},
    title:'Recovery check',
    controls:range('z','Reading',-2,2)+actions(['negative','Left'],['zero','Center'],['positive','Right']),
    buttons:{negative:()=>set({z:-1}),zero:()=>set({z:0}),positive:()=>set({z:1})},
    inspect({z}) {
      const {mean,truncated,residual,constantResidual}=recovery(z);
      const point=(x,color)=>({x,y:normal(mean,.5)(x),color});
      return {
        plots:[
          densityPlot([-3,3],[curve(normal(mean,.5),'blue','Exact posterior',{fill:true})],
            {marks:[point(mean,'green'),point(truncated,'rust')]}),
          plot('Mean vs. reading',[-2,2],[curve(x=>x/2,'green','Exact'),curve(x=>recovery(x).truncated,'rust','Truncated',{dash:true})],
            {marks:[{x:z,y:mean,color:'green'},{x:z,y:truncated,color:'rust'}]})
        ],
        answer:big('Exact mean',fmt(mean))+row('Truncated mean',fmt(truncated))+row('Retained residual',fmt(residual,3))+row('Omitted test error',fmt(constantResidual,3))+
          `<p>${z===0?'Both means agree at zero. Try moving the reading off center.':'The truncated estimate moves the wrong way. The omitted test detects the error.'}</p>
          <p class="small">The filter uses the exact Gaussian mean.</p>`
      };
    }
  },
  track:{
    defaults:{scan:4,stage:0,skip:false},
    title:'A scan in four steps',
    controls:range('scan','Scan',1,readings.length,1,0)+actions(['prev','Back'],['next','Next step'])+actions(['skip','Skip scan 4']),
    buttons:{
      prev:()=>set(state.stage===0?{stage:3,scan:state.scan-1}:{stage:state.stage-1}),
      next:()=>set(state.stage===3?{stage:0,scan:state.scan%readings.length+1}:{stage:state.stage+1}),
      skip:()=>set({scan:4,stage:3,skip:!state.skip})
    },
    inspect({scan,stage,skip}) {
      const steps=track(skip), i=scan-1, s=steps[i];
      const end=stage===3, show=stage>=2;
      $('prev').disabled=stage===0&&scan===1;
      $('next').className='primary';
      $('next').textContent=end?(scan===steps.length?'Start over':'Next scan'):'Next step';
      $('skip').textContent=skip?'Restore scan 4':'Skip scan 4';
      const past=steps.slice(0,i);
      const shown=end?s.state:s.pred;
      const series=[
        {name:'Estimate',color:'green',points:[[0,steps[0].start[1]],...past.map((s,k)=>[k+1,s.state[1]]),...(end?[[scan,s.state[1]]]:[])],dots:true},
        {name:'Prediction',color:'blue',points:[[i,s.start[1]],[scan,s.pred[1]]],dash:true,dots:true},
        {name:'Reading',color:'rust',points:steps.slice(0,i+(show?1:0)).map((s,k)=>[k+1,s.z]).filter(p=>p[1]!==null),scatter:true}
      ];
      const range=[s.pred[1]-.7,s.pred[1]+.7];
      const scores=[curve(s.forecast,'green','Prediction')];
      if(show&&s.z!==null) scores.push(curve(x=>(s.z-x)/.09,'rust','Reading',{dash:true}),curve(s.posterior,'blue','Sum'));
      const second=stage===0?
        plot('Variance by scan',[0,8],[{name:'After prediction',color:'blue',points:[[0,steps[0].start[2]],...steps.slice(0,scan).map((s,k)=>[k+1,s.pred[2]])],dots:true},
          {name:'After update',color:'green',points:[[0,steps[0].start[2]],...past.map((s,k)=>[k+1,s.state[2]])],dots:true}],{positive:true}):
        plot('Local score',range,scores,{ticks:[range[0],s.pred[1]-.35,s.pred[1],s.pred[1]+.35,range[1]]});
      const step=['Predict','Fit the score','Add the reading',s.z===null?'Keep prediction':'Recover and recenter'];
      const messages=[
        'Predict the mean and three central moments. The dotted segment shows the predicted motion.',
        'Fit the green score using only the predicted moments. No reading has entered yet.',
        s.z===null?'No reading arrives. The predicted score stays unchanged.':`The reading is ${fmt(s.z)}. Add its orange slope to the green score to get the blue one.`,
        scan===4?'Compare the two scan 4 outcomes. Only one uses the reading of 0.43.':'Solve for the new moments and shift their center. Carry them into the next prediction.'
      ];
      return {
        plots:[plot('Position by scan',[0,8],series,{limits:[-1,1],marks:[{x:scan,color:'blue'}]}),second],
        answer:`<div class="key">${stage+1} / 4 · ${step[stage]}</div><p>${messages[stage]}</p>`+
          row(end&&s.z!==null?'Updated mean':'Predicted mean',fmt(shown[1],3))+row('Variance',fmt(shown[2],4))+
          (end&&scan===4?row(skip?'Variance with reading':'Variance if skipped',fmt(track(!skip)[3].state[2],4))
            :row('Third central moment',fmt(shown[3],5))),
        detail:table(['Scan','Reading','Predicted mean','Updated mean','Variance'],steps.map((s,j)=>[j+1,s.z===null?'Missing':fmt(s.z),fmt(s.pred[1],4),fmt(s.state[1],4),fmt(s.state[2],4)]))
      };
    }
  }
};

const views = {
  ...moreViews,
  probe: {
    defaults:{x:.7,scale:1},
    title:'Probe position',
    controls: range('x','Probe position',-2,2,.001,3)+actions(['peak','Peak'],['valley','Valley'],['slope','Slope'])+actions(['scale','Multiply heights by 5']),
    buttons:{scale:()=>set({scale:state.scale===1?5:1}),peak:()=>set({x:PEAK}),valley:()=>set({x:0}),slope:()=>set({x:.7})},
    inspect({x,scale}) {
      $('scale').textContent=scale===1?'Multiply heights by 5':'Restore original heights';
      const {density,slope,derivative}=probe(x);
      const atPeak = Math.abs(Math.abs(x)-PEAK)<1e-10;
      const explanation = x===0?'This is a valley. Moving either way increases the density.':
        atPeak?'This is a peak. Moving either way decreases the density.':
        `Move ${slope>0?'right':'left'} to find higher density.`;
      const common={range:[-2,2],draggable:true};
      return {
        plots:[
          {...common,title:scale===1?'Probability density':'Unnormalized height',positive:true,series:[curve(x=>probe(x).density*scale,'green',scale===1?null:'Scaled',{fill:true}),
              ...(scale===1?[]:[curve(x=>probe(x).density,'blue','Original',{dash:true})])],
            marks:[{x,y:density*scale,slope:derivative*scale}],description:'Two equal peaks with a valley at zero. Drag the orange point or use the slider.'},
          {...common,title:'Score',series:[curve(x=>probe(x).slope,'blue')],marks:[{x,y:slope}],
            description:'Log-density slope changes sign at each peak and at the valley.'}
        ],
        answer: big('Local score',signed(slope)+(Math.abs(slope)>1e-10?arrow(slope):''))+
          `<p>${explanation}</p><p class="small">Height &nbsp; ${fmt(scale*density,3)} · Slope &nbsp; ${fmt(scale*derivative,3)}<br>${scale===1?'Divide the slope by the height.':'Both scale together. Their ratio stays fixed.'}</p>`
      };
    }
  }
};

const params=new URLSearchParams(location.search);
const key=params.get('lab')||params.get('demo');
const id=Object.hasOwn(views,key)?key:'shape';
const view=views[id], lesson=labs[id];
document.body.dataset.lab=id;
const state={...view.defaults};
document.querySelector('nav').innerHTML=Object.entries(labs).map(([k,l],i)=>
  `<a href="?lab=${k}" ${k===id?'aria-current="page"':''}>${i+1} · ${l.short}</a>`).join('');
document.querySelector('h1').textContent=lesson.title;
$('prompt').textContent=lesson.prompt;
$('method').textContent=lesson.method;
$('back').href=`../#/${lesson.intro}`;
$('read').href=`../study.html#${lesson.intro}`;
$('control-title').textContent=view.title;
$('controls').innerHTML=view.controls;
$('reset').onclick=()=>set(view.defaults);
for(const [key,handle] of Object.entries(view.buttons||{})) $(key).onclick=handle;
const sliders=Array.from(document.querySelectorAll('input'));
for(const input of sliders) input.oninput=()=>set({[input.id]:Number(input.value)});
let dragging;
function move(event){
  const pos=dragging.valueAt(event.clientX);
  set({x:Math.round(pos*1000)/1000});
}
$('plots').onpointerdown=e=>{
  dragging=e.target.closest('.chart[data-probe]');
  if (!dragging) return;
  dragging.setPointerCapture(e.pointerId);
  move(e);
};
$('plots').onpointermove=e=>{if(dragging&&dragging.hasPointerCapture(e.pointerId))move(e)};
$('plots').onlostpointercapture=()=>{dragging=null};

let charts;
function render() {
  const {plots,answer,detail}=view.inspect(state);
  for(const input of sliders){
    input.value=state[input.id];
    const out=input.nextElementSibling;
    out.textContent=fmt(state[input.id],Number(out.dataset.digits));
    input.setAttribute('aria-valuetext',out.textContent);
  }
  $('answer').innerHTML=answer;
  $('detail').innerHTML=detail||'';
  charts=plots;
  drawPlots($('plots'),plots);
  document.documentElement.dataset.ready='true';
}
render();
new ResizeObserver(()=>drawPlots($('plots'),charts)).observe($('plots'));
document.fonts.ready.then(()=>drawPlots($('plots'),charts));
