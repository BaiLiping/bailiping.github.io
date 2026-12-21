import {BS, UE, SP, TRUE_BIAS, score, grid, segments} from './model.mjs';
import {geometry, ink, blue, sky, orange, teal, mix} from './geometry.mjs?v=3';
import {drawHeatmap} from './heatmap.mjs';
import {loadCase, seeds} from './trace.mjs';
import {methods, source, inspect, download, fmt, vec, distance} from './outputs.mjs?v=4';

const $ = id => document.getElementById(id);
const plot=$('plot');
const icon = id => '<svg aria-hidden="true"><use href="#'+id+'"/></svg>';
const m = x=>fmt(x)+' m';
const angle = x=>fmt(x,1)+'°';
const azimuth = a=>(a+540)%360-180;
const clamp = (x,a,b)=>Math.max(a,Math.min(x,b));
const camera = step=>({1:{az:25,el:20},2:{az:30,el:44},3:{az:-60,el:32},5:{az:35,el:22}}[step]||{az:-30,el:46});
const initial = ()=>({step:1,path:0,split:.32,alpha:35,bias:0,pair:3,sample:0,focus:-1,cam:camera(1),all:false,seed:1,returnStep:1});
let state=initial(), heatPoint, pointer;
const names=['Segments','Pairs','Score','Search','Receiver','Map'];
const headings=['Five observed paths','Build the segments','Compare two paths','Score this trial','Find the best fit','Locate the receiver','Map the scatterers'];
const descriptions=[
  'Each signal bounces once before reaching the receiver. Select a path to inspect the measurements supplied to the estimator.',
  'Each path gives a segment of possible receiver positions. Move the bounce point to follow one candidate along it.',
  'The shortest line between two segments gives their gap. Its midpoint is one guess for the receiver position.',
  'Change the trial heading or clock bias and watch the mean gap across all ten pairs. A smaller gap means closer agreement.',
  'The search repeats steps 1–3. It tests 30 headings, then refines the best one from five different clock biases.',
  'Rebuild the segments at the winning heading and bias. Average the midpoints to estimate the user equipment (UE) position.',
  'Trace a path from both ends. The closest points on the two bearing segments give a midpoint for each sampled receiver position.'
];
const topics=['What the receiver measures','Why one path gives a segment','Closest points in 3D','From ten pairs to a single score','The coarse search and refinement','Position and uncertainty','From the receiver to a map'];
$('steps').innerHTML=names.map((name,i)=>`<button data-step="${i+1}" aria-label="Step ${i+1}, ${name}"><b>${i+1}</b><span>${name}</span></button>`).join('<i></i>');
$('seed').innerHTML=seeds.map(i=>`<option value="${i}">${i}</option>`).join('');

function selectRun(noise){
  Object.assign(state,loadCase(noise ? seeds.indexOf(state.seed)+1 : 0),{sample:0,surface:null});
}
function trial(){
  state.trial=score(state.scene,state.alpha,state.bias);
}
function trueSplit(i){
  const first=distance(BS,SP[i]);
  return first/(first+distance(SP[i],UE));
}
function selectedGap(){
  return state.trial.pairs[10*state.sample+state.pair];
}
function draw(){
  const {width:W,height:H}=plot.getBoundingClientRect();
  if(W<1||H<1)return;
  if(state.step===4){
    state.surface??=grid(state.scene);
    heatPoint=drawHeatmap(plot,state.surface,state.trial,state.best);
  }else{
    plot.setAttribute('viewBox',`0 0 ${W} ${H}`);
    plot.innerHTML=geometry(W,H,state);
    for(const button of $('views').children)button.setAttribute('aria-pressed', (button.dataset.view==='top')===(state.cam.el===90));
  }
}
function legend(){
  const {i,j}=selectedGap();
  const items=[
    [['Base station',ink],['Receiver',blue,'square'],['Scatterer',sky],['Selected path',orange,'line']],
    [['Path '+(state.path+1),orange,'line'],['Possible UE',blue,'line'],['Candidate',blue,'square']],
    [['Path '+(i+1),blue,'line'],['Path '+(j+1),teal,'line'],['Gap',orange,'line'],['Midpoint',ink,'diamond']],
    [['UE segments',blue,'line'],['Midpoints',orange],['Mean',teal,'diamond'],['True UE',ink,'ring']],
    [['Your trial',ink,'ring'],['Best fit',orange,'diamond']],
    [['Midpoints',orange],['Estimated UE',teal,'diamond'],['True UE',ink,'ring']],
    [['True position',ink,'ring'],['Estimated UE',blue,'diamond'],['Estimated scatterer',blue]]
  ];
  if(state.all)items[1].push(['Other segments',sky,'line']);
  if(state.scene.noise)items[5].push(['1σ spread',teal,'ring']);
  if(state.focus>=0)items[6]=[['From BS',blue,'line'],['From UE',teal,'line'],['True position',ink,'ring'],['Estimate',blue]];
  $('legend').innerHTML=items[state.step].map(([label,color,shape=''])=>
    `<span><i class="${shape}" style="--color:${color}"></i>${label}</span>`).join('');
}
function slider(key,label,lo,hi,increment,factor=1){
  return `<div class="slider"><label for="${key}">${label}<output id="${key}-value" for="${key}"></output></label>
    <input type="range" min="${lo}" max="${hi}" step="${increment}" id="${key}" value="${factor*state[key]}"></div>`;
}
const settings=()=>slider('alpha','Heading α',0,180,.1)+slider('bias','Clock bias B',-100,100,.1);
const select=(key,label,options)=>`<label for="${key}">${label}</label><select id="${key}">${options.map((v,i)=>`<option value="${i}" ${state[key]===i?'selected':''}>${v}</option>`).join('')}</select>`;
const presets=(...buttons)=>`<div class="presets">${buttons.map(([key,label])=>`<button data-preset="${key}">${label}</button>`).join('')}</div>`;
function controls(){
  const {step,scene,trial}=state;
  const drawSelect=scene.noise?select('sample','Draw',scene.samples.map((_,i)=>i+1)):'';
  let html='';
  if(step===0)html=`<div class="choices" role="group" aria-label="Signal path">${SP.map((_,i)=>`<button data-path="${i}" aria-label="Path ${i+1}" aria-pressed="${i===state.path}">${i+1}</button>`).join('')}</div>`;
  if(step===1)html=`<div class="row">${select('path','Path',SP.map((_,i)=>'P'+(i+1)))}${drawSelect}
      <button class="minor" id="all" aria-pressed="${state.all}">${state.all?'One path':'All paths'}</button></div>`+
    slider('split','Fraction before the bounce',0,100,.1,100)+presets(['initial','Initial trial'],['match','True trial & split']);
  if(step===2)html=`<div class="row">${select('pair','Paths',trial.pairs.slice(0,10).map(({i,j})=>`${i+1} and ${j+1}`))}${drawSelect}</div>`+presets(['initial','Initial trial'],['true','True values']);
  if(step===3)html=settings()+presets(['heading','Wrong heading'],['bias','Wrong bias'],['true','True values']);
  if(step===4)html=settings()+presets(['coarse','Coarse search'],['best','Use best fit']);
  if(step===5)html='<div class="presets"><button id="toggle-noise">'+(scene.noise?'Compare with exact inputs':'See the spread with noise')+'</button></div>';
  if(step===6)html='<div class="row"><label for="focus">Trace scatterer</label><select id="focus"><option value="-1">Full map</option>'+SP.map((_,i)=>`<option value="${i}" ${i===state.focus?'selected':''}>S${i+1}</option>`).join('')+'</select></div>';
  $('controls').innerHTML=html+'<div id="results"></div>';
}
const readout=(rows,note='')=>`<dl class="compact">${rows.map(([name,value])=>`<div><dt>${name}</dt><dd>${value}</dd></div>`).join('')}</dl>`+(note?`<p class="sub">${note}</p>`:'');
function update(){
  const {step,path,split,scene,trial:t,best,alpha,bias,sample,map,focus}=state;
  const z=scene.measurements[path];
  const params=['Trial α, B',angle(alpha)+', '+m(bias)];
  let out;
  if(step===0){
    out=readout([['Delay × c',m(z.tau)],['Departure',angle(z.azD)+' / '+angle(z.elD)],['Arrival',angle(azimuth(z.azA))+' / '+angle(z.elA)]],
      'Angles are shown as azimuth / elevation. The simulated scene is shown for reference.');
  }else if(step===1){
    $('split-value').textContent=fmt(100*split,1)+'%';
    const line=segments(scene,alpha,bias,sample)[path];
    out=readout([params,['Start (m)',vec(line.start)],['End (m)',vec(line.end)]],
      'Candidate UE at '+vec(mix(line.start,line.end,split))+' m.');
  }else if(step===2){
    const gap=selectedGap();
    out=readout([params,['Gap',m(gap.d)],['Midpoint (m)',vec(gap.mid)]],
      'This pair contributes one of '+t.points.length+' distances to the next step.');
  }else if(step===3||step===4){
    $('alpha-value').textContent=fmt(alpha,2)+'°';
    $('bias-value').textContent=m(bias);
    $('alpha').value=alpha;
    $('bias').value=bias;
    out=step===3 ? readout([['Mean gap E',fmt(t.cost,5)+' m'],['UE error',m(distance(UE,t.mean))]],
        scene.noise?'Segments show draw '+(sample+1)+'. The mean uses 100 distances.':'Compare the mean gap with the distance from the green diamond to the ring.') :
      readout([['Trial gap',m(t.cost)],['Best gap',m(best.cost)],['Best α, B',fmt(best.alpha)+'°, '+m(best.bias)]]);
  }else if(step===5){
    const sigma=best.cov.map((row,i)=>Math.sqrt(row[i]));
    out=readout([['UE (m)',vec(best.mean,2)],['Heading',fmt(best.alpha)+'°'],['Clock bias',m(best.bias)],['UE error',m(distance(UE,best.mean))]],
      scene.noise?'Position spread σ in x, y and z is '+vec(sigma,2)+' m.':'All ten midpoints coincide with the receiver to numerical precision.');
  }else if(focus>=0){
    const estimate=map[focus].mean;
    out=readout([['S'+(focus+1)+' (m)',vec(estimate)],['True xyz (m)',vec(SP[focus])],['Point error',m(distance(estimate,SP[focus]))]],
      'The two directions use the mean receiver position. The estimate averages 100 midpoints.');
  }else{
    out=readout(map.map(({mean},i)=>['S'+(i+1)+' (m)',vec(mean)]),
      scene.noise?'Orange lines show the position errors.':'All five estimates coincide with the simulated scatterers.');
  }
  $('results').innerHTML=out;
  draw();
  inspect(state);
  if($('math').open)explain();
}
function render(){
  const {step,scene}=state;
  trial();
  for(const button of document.querySelectorAll('[data-step]')){
    if(+button.dataset.step===step)button.setAttribute('aria-current','step');
    else button.removeAttribute('aria-current');
  }
  $('number').innerHTML=(step?methods[step]+'()':'NLOSInitializer inputs')+icon('link');
  $('number').href=source(step);
  $('heading').textContent=headings[step];
  $('prompt').textContent=descriptions[step];
  $('topic').textContent=' '+topics[step];
  $('prev').hidden=step<2;
  $('next').innerHTML=step===6?'Start again '+icon('reset-icon'):(step?'Next step':'Back to step '+state.returnStep)+' '+icon('arrow');
  $('views').hidden=step===4;
  $('hint').innerHTML=step===4?'Select a trial on the map':icon('orbit')+'Drag to rotate';
  plot.classList.toggle('heat',step===4);
  plot.setAttribute('aria-label',headings[step]+(step===4?'. Use arrow keys to change the trial.':'. Use arrow keys to rotate the diagram.'));
  for(const b of document.querySelectorAll('[data-noise]'))b.setAttribute('aria-pressed',+b.dataset.noise===scene.noise);
  $('seed-control').hidden=!scene.noise;
  $('seed').value=state.seed;
  $('inputs').textContent=step?'View inputs':'Back to step '+state.returnStep;
  controls();legend();update();
}
function navigate(step){
  if(step===0&&state.step!==0)state.returnStep=state.step;
  if(state.step!==step && state.cam.el!==90)state.cam=camera(step);
  state.step=step;
  history.replaceState(null,'','#'+methods[step]);
  render();
  if($('steps').getBoundingClientRect().top<0)$('steps').scrollIntoView({block:'start'});
}
$('steps').onclick=e=>{
  const b=e.target.closest('button');
  if(b)navigate(+b.dataset.step);
};
$('next').onclick=()=>navigate(state.step?state.step%6+1:state.returnStep);
$('prev').onclick=()=>navigate(Math.max(1,state.step-1));
$('reset').onclick=()=>{state=initial();selectRun(0);navigate(1)};
$('inputs').onclick=()=>navigate(state.step?0:state.returnStep);
$('download').onclick=()=>download(state);
$('seed').onchange=e=>{state.seed=+e.target.value;selectRun(1);render()};
for(const b of document.querySelectorAll('[data-noise]')){
  b.onclick=()=>{if(+b.dataset.noise!==state.scene.noise){selectRun(+b.dataset.noise);render()}};
}
$('views').onclick=e=>{
  const b=e.target.closest('button');
  if(!b)return;
  state.cam=b.dataset.view==='top'?{az:0,el:90}:camera(state.step);
  draw();
};
function selectRow(b){
  for(const id of ['path','pair','focus']){
    if(b.dataset[id]!==undefined){
      state[id]=+b.dataset[id];
      controls();legend();update();
      return true;
    }
  }
  return false;
}
$('values').onclick=e=>{
  const b=e.target.closest('button');
  if(b && selectRow(b))$('steps').scrollIntoView({block:'start'});
};
$('controls').onclick=e=>{
  const b=e.target.closest('button');
  if(!b||selectRow(b))return;
  if(b.id==='all'){
    state.all=!state.all;
    b.setAttribute('aria-pressed',state.all);
    b.textContent=state.all?'One path':'All paths';
    legend();
  }else if(b.id==='toggle-noise'){
    selectRun(1-state.scene.noise);render();return;
  }else if(b.dataset.preset){
    const {best}=state;
    const cases={initial:[35,0],heading:[35,20],bias:[60,0],true:[60,20],match:[60,20],coarse:[best.coarseAlpha,0],best:[best.alpha,best.bias]};
    [state.alpha,state.bias]=cases[b.dataset.preset];
    if(state.step===1){
      state.split=b.dataset.preset==='match'?trueSplit(state.path):.32;
      $('split').value=state.split*100;
    }
    trial();
  }
  update();
};
$('controls').oninput=e=>{
  const {id,value}=e.target;
  if(!['alpha','bias','split','pair','sample','path','focus'].includes(id))return;
  state[id]=+value/(id==='split'?100:1);
  if(id==='alpha'||id==='bias')trial();
  if(id==='pair'||id==='path'||id==='focus')legend();
  update();
};
function setTrial(alpha,bias){
  state.alpha=clamp(Math.round(alpha*10)/10,0,180);
  state.bias=clamp(Math.round(bias*10)/10,-100,100);
  trial();update();
}
function move(e){
  if(e.pointerId!==pointer?.id)return;
  if(state.step===4){
    const {alpha,bias}=heatPoint(e);
    setTrial(alpha,bias);
  }else{
    state.cam={az:pointer.az+(e.clientX-pointer.x)*.42,el:clamp(pointer.el+(e.clientY-pointer.y)*.35,8,90)};
    draw();
  }
}
plot.onpointerdown=e=>{
  if(e.button!==0||!e.isPrimary)return;
  pointer={id:e.pointerId,x:e.clientX,y:e.clientY,...state.cam};
  plot.setPointerCapture(e.pointerId);
  if(state.step===4)move(e);
};
plot.onpointermove=move;
plot.onlostpointercapture=()=>{pointer=null};
plot.onkeydown=e=>{
  const delta={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,1],ArrowDown:[0,-1]}[e.key];
  if(!delta)return;
  e.preventDefault();
  const [dx,dy]=delta;
  if(state.step===4)setTrial(state.alpha+dx,state.bias+dy);
  else{
    state.cam.az+=dx*5;
    state.cam.el=clamp(state.cam.el+dy*5,8,90);
    draw();
  }
};
$('math').ontoggle=()=>{if($('math').open)explain()};

function route(){
  const requested=methods.indexOf(location.hash.slice(1));
  state.step=requested<0 ? 1 : requested;
  state.cam=camera(state.step);
  render();
}
selectRun(0);
route();
window.addEventListener('hashchange',route);
new ResizeObserver(draw).observe(plot);

function explain(){
  const {step,path,scene,split,trial:t,best,map}=state;
  const z=(step===1?scene.samples[state.sample]:scene.measurements)[path],gap=selectedGap();
  const {rho,start,end}=segments(scene,state.alpha,state.bias,state.sample)[path];
  const file=name=>`<a href="https://github.com/henkwymeersch/NLOSPosSynInit/blob/master/NLOSInitializer/${name}.m">${name}.m</a>`;
  const f=(body)=>'<p class="formula">'+body+'</p>';
  const table=(headers,rows)=>'<table><thead><tr>'+headers.map(h=>'<th scope="col">'+h+'</th>').join('')+
    '</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
  let body;
  switch(step){
    case 0:
      body=`<p>Imagine hiding the phone and all five scatterers. The base station position <b>b</b> stays known. Each arriving path gives five numbers, one delay and two angles at each end. The diagram shows the simulated truth so you can check what the measurements mean.</p>
      ${f('τ = ‖<b>s</b> − <b>b</b>‖ + ‖<b>x</b> − <b>s</b>‖ + B')}
      <p>Here <b>s</b> is the scatterer and <b>x</b> is the receiver. The paper expresses delay τ in meters by multiplying time by the speed of light c. A clock offset Δt adds the same B = cΔt to every path.</p>
      <p>For S${path+1}, the two true legs are ${m(distance(BS,SP[path]))} and ${m(distance(UE,SP[path]))}. Adding the 20 m clock bias${scene.noise?' and simulated measurement noise':''} gives ${m(z.tau)}. This measurement alone cannot tell us where the path bent.</p>
      <p>The departure angles point from the base station to S${path+1}. The arrival angles point back toward S${path+1} in the phone’s local frame. Both use azimuth in the horizontal plane and elevation above it. See ${file('getChannelParameters')} and ${file('getAOA')}.</p>`;
      break;
    case 1:
      body=`<p>Suppose we know the heading α and bias B for a moment. Correct the measured length and convert the angles into two unit vectors. Write <b>u</b> for the base station’s direction to the scatterer and <b>v</b> for the receiver’s direction to it in world coordinates.</p>
      ${f('ρ = τ − B = '+m(z.tau)+' − ('+m(state.bias)+') = '+m(rho)+'<br> <b>d</b>(a, e) = (cos e cos a, cos e sin a, sin e)<br><b>u</b> = <b>d</b>(φ<sub>az</sub>, φ<sub>el</sub>) &nbsp; &nbsp; <b>v</b> = <b>d</b>(θ<sub>az</sub> + α, θ<sub>el</sub>)')}
      <p>Let t be the fraction of length before the bounce. Travel tρ along <b>u</b>, then (1 − t)ρ in the direction opposite to <b>v</b>.</p>
      ${f('<b>s</b>(t) = <b>b</b> + tρ<b>u</b><br><b>x</b>(t) = <b>s</b>(t) − (1 − t)ρ<b>v</b><br>= (1 − t)(<b>b</b> − ρ<b>v</b>) + t(<b>b</b> + ρ<b>u</b>)')}
      <p>This last line is a weighted average of two fixed endpoints. At t = 0 the receiver is at ${vec(start)} m. At t = 1 it is at ${vec(end)} m. Moving the slider traces the segment between them. The current candidate is ${vec(mix(start,end,split))} m.</p>
      <p>Use <b>True trial &amp; split</b> to set α to 60°, B to 20 m and t to ${fmt(trueSplit(path),4)}. With exact measurements the candidate lands at the true receiver. Noise can move the entire segment away from it.</p>
      <p>Equations (3) and (4) give the endpoints. This demo follows the scatterer convention in ${file('getAOA')}. The printed arrival azimuth in Section I-B includes an extra π relative to that code. Using the back-bearing here accounts for the direction reversal in the minus sign before <b>v</b>.</p>`;
      break;
    case 3:{
      const wrongHeading=score(scene,35,20),wrongBias=score(scene,60,0),truth=score(scene,60,20);
      body=`<p>Each path can split its distance differently, but all paths must end at one receiver. A heading change rotates the horizontal component of <b>v</b>. A clock change adjusts every length ρ by the same amount. Compare the presets with the scene held fixed.</p>
      ${table(['Trial','Heading','Bias','Mean gap','UE error'],[['Heading off',wrongHeading],['Bias off',wrongBias],['Truth',truth]].map(([label,x])=>[label,angle(x.alpha),m(x.bias),m(x.cost),m(distance(x.mean,UE))]))}
      <p>The orange dots are pairwise midpoint guesses and the green diamond is their mean. The solver can measure how closely the segments agree without knowing the true receiver. We can report position error only because we generated the scene.</p>
      <p>Notice how a bias error can shift the estimate even when the segments still pass quite close together. This is the effect illustrated in Figure 1. See ${file('computeErrorMetric')}.</p>`;
      break;
    }
    case 2:
      body=`<p>Pick one point on each of the two finite segments. Slide both until their distance is as small as possible. The closest points can lie at endpoints. In 3D the two segments can also be skew.</p>
      ${f('d<sub>ij</sub> = min ‖<b>p</b> − <b>q</b>‖, &nbsp; <b>p</b> ∈ L<sub>i</sub>, <b>q</b> ∈ L<sub>j</sub><br><b>m</b><sub>ij</sub> = (<b>p</b>* + <b>q</b>*) / 2')}
      <p>For paths ${gap.i+1} and ${gap.j+1}, the closest points are ${vec(gap.p,2)} m and ${vec(gap.q,2)} m. The orange connector has length ${m(gap.d)}. Its midpoint is ${vec(gap.mid,2)} m.</p>
      <p>Five paths make 5 × 4 / 2 = 10 unordered pairs. For each draw n, compare every pair within that draw. Step 3 averages the distances themselves, giving all pairs equal weight.</p>
      ${f('E(α, B) = (1 / (10 N<sub>s</sub>)) ∑<sub>n</sub> ∑<sub>i&lt;j</sub> d<sub>ij</sub><sup>(n)</sup> = '+m(t.cost))}
      <p>Here N<sub>s</sub> = ${scene.samples.length}. The score uses ${t.points.length} distances. See ${file('DistBetween2Segment')} and ${file('computeErrorMetric')}.</p>`;
      break;
    case 4:
      body=`<p>At B = 0, evaluate 30 headings from 0° to 174° in 6° steps. The lowest mean gap occurs at ${best.coarseAlpha}°. Start five local searches at this heading with different biases. The Nelder–Mead algorithm moves a triangle of trial points toward a lower cost.</p>
      ${f('(α*, B*) = arg min<sub>α,B</sub> E(α, B)')}
      <p>The best trial gives α* = ${fmt(best.alpha)}° and B* = ${m(best.bias)}. The horizontal and vertical axes have different units. Explore the dark region to see how much the bias can vary while the segments still nearly meet.</p>
      <p>The colored surface samples a 91 × 81 grid. Its colors use log(1 + E), with contours at powers of two in meters. The trial readout recomputes E directly. The search can refine between pixels. Compare Figure 2 and ${file('main')}.</p>`;
      break;
    case 5:{
      const sigma=best.cov.map((row,i)=>Math.sqrt(row[i]));
      body=`<p>Keep α* and B* fixed. The receiver estimate is the mean of the K = ${best.points.length} closest-point midpoints. Their sample covariance describes how much the guesses spread out.</p>
      ${f('<b>μ</b> = (1/K) ∑<sub>k</sub> <b>m</b><sub>k</sub> = '+vec(best.mean,2)+' m<br>Σ = ∑<sub>k</sub> (<b>m</b><sub>k</sub> − <b>μ</b>)(<b>m</b><sub>k</sub> − <b>μ</b>)ᵀ / (K − 1)')}
      <p>The x, y and z standard deviations are ${vec(sigma,2)} m. We use the MATLAB sample normalization K − 1. The paper uses K. Midpoints share measurements, so their spread alone does not capture uncertainty in the fitted clock and heading.</p>
      <p>The fitted heading and bias are held fixed. The position block of this covariance is passed to the mapping step.</p>`;
      break;
    }
    case 6:{
      body=`<p>Draw 100 receiver positions from the Gaussian with the mean and position covariance from step 5. For each draw and path, take the closest-point midpoint of the departure segment from the BS and the back-bearing segment from the sampled UE. Both have length ρ. Average those 100 midpoints for each scatterer.</p>
      ${table(['Point','True xyz (m)','Estimated xyz (m)','Error'],[UE,...SP].map((p,i)=>{const q=i?map[i-1].mean:best.mean;return [i?'S'+i:'UE',vec(p,0),vec(q),m(distance(p,q))]}))}
      <p>The fitted bias corresponds to ${fmt(best.bias/.299792458)} ns. The true offset is ${fmt(TRUE_BIAS/.299792458)} ns. A common error in every path length can shift the whole map. See Figure 3 and ${file('mapEnvironment')}.</p>`;
      break;
    }
  }
  $('explanation').innerHTML=body;
}
