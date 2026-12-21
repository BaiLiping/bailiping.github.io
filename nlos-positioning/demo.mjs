import {BS, UE, SP, TRUE_ALPHA, TRUE_BIAS, makeScene, score, solve, mapScene, grid, segments} from './model.mjs';
import {geometry, ink, blue, sky, orange, teal, mix} from './geometry.mjs?v=2';
import {drawHeatmap} from './heatmap.mjs';

const $ = id => document.getElementById(id);
const plot=$('plot');
const icon = id => '<svg aria-hidden="true"><use href="#'+id+'"/></svg>';
const fmt = (x,k=2)=>(Math.abs(x)<.5*10**-k?0:x).toFixed(k).replace('-','−');
const m = x=>fmt(x)+' m';
const angle = x=>fmt(x,1)+'°';
const vec = (v,k=1)=>'('+v.map(x=>fmt(x,k)).join(', ')+')';
const distance = (a,b)=>Math.hypot(...a.map((v,i)=>v-b[i]));
const azimuth = a=>(a+540)%360-180;
const clamp = (x,a,b)=>Math.max(a,Math.min(x,b));
const camera = step=>({2:{az:25,el:20},3:{az:-60,el:32},4:{az:30,el:44}}[step]||{az:-30,el:46});
const initial = ()=>({step:1,path:0,split:.32,alpha:35,bias:0,pair:3,sample:0,focus:-1,cam:camera()});
let state=initial(), heatPoint, pointer;
const names=['Paths','One segment','All segments','Pairwise gaps','Search','Estimate'];
const headings=['Five paths, one receiver','Split the path length','Where do they meet?','Measure the gap','Find the smallest gap','Recover the map'];
const descriptions=[
  'Each signal bounces once before reaching the receiver. Select a path to inspect its measurements.',
  'Subtract the 20 m clock bias and assume a 60° heading. Slide the bounce point to see all possible receiver positions on the blue segment.',
  'Each segment shows where the receiver could be. Try a wrong bias. Can the segments nearly meet and still miss the receiver?',
  'Two segments can cross on screen and still miss in 3D. Their shortest gap gives a distance and its midpoint gives one receiver guess.',
  'Darker blue means closer agreement. Try a point on the map, then compare it with the best fit from the search.',
  'Average the midpoints at the best fit. Select a scatterer to see where the departure and arrival rays come closest.'
];
const topics=['What the receiver measures','Why one path gives a segment','How heading and bias change the geometry','From ten pairs to a single score','The coarse search and refinement','Position, uncertainty and scatterers'];
$('steps').innerHTML=names.map((name,i)=>`<button data-step="${i+1}" aria-label="Step ${i+1}, ${name}"><b>${i+1}</b><span>${name}</span></button>`).join('<i></i>');

function simulate(noise,seed=1){
  const scene=makeScene(noise,seed);
  const best=solve(scene);
  Object.assign(state,{scene,best,map:mapScene(scene,best),sample:0,surface:null});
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
  if(state.step===5){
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
    [['Path '+(state.path+1),orange,'line'],['Possible UE',blue,'line'],['True UE',ink,'ring']],
    [['UE segments',blue,'line'],['Midpoints',orange],['Mean',teal,'diamond'],['True UE',ink,'ring']],
    [['Path '+(i+1),blue,'line'],['Path '+(j+1),teal,'line'],['Gap',orange,'line'],['Midpoint',ink,'diamond']],
    [['Your trial',ink,'ring'],['Best fit',orange,'diamond']],
    [['True position',ink,'ring'],['Estimated UE',blue,'diamond'],['Estimated scatterer',blue]]
  ];
  if(state.focus>=0)items[5]=[['From BS',blue,'line'],['From UE',teal,'line'],['True position',ink,'ring'],['Estimate',blue]];
  $('legend').innerHTML=items[state.step-1].map(([label,color,shape=''])=>
    `<span><i class="${shape}" style="--color:${color}"></i>${label}</span>`).join('');
}
function slider(key,label,lo,hi,increment,factor=1){
  return `<div class="slider"><label for="${key}">${label}<output id="${key}-value" for="${key}"></output></label>
    <input type="range" min="${lo}" max="${hi}" step="${increment}" id="${key}" value="${factor*state[key]}"></div>`;
}
const choices=()=>`<div class="choices" role="group" aria-label="Signal path">${SP.map((_,i)=>`<button data-path="${i}" aria-label="Path ${i+1}" aria-pressed="${i===state.path}">${i+1}</button>`).join('')}</div>`;
const settings=()=>slider('alpha','Heading α',0,180,.1)+slider('bias','Clock bias B',-100,100,.1);
function controls(){
  const {step,scene,trial,pair,sample}=state;
  let html='';
  if(step===1)html=choices();
  if(step===2)html=slider('split','Fraction before the bounce',0,100,.1,100)+
    `<div class="row"><label for="path">Path</label><select id="path">${SP.map((_,i)=>`<option value="${i}" ${state.path===i?'selected':''}>S${i+1}</option>`).join('')}</select><button class="minor" id="match">True split</button></div>`;
  if(step===3)html=settings()+
    '<div class="presets"><button data-preset="heading">Wrong heading</button><button data-preset="bias">Wrong bias</button><button data-preset="true">True values</button></div>';
  if(step===4)html=`<div class="row"><label for="pair">Paths</label><select id="pair">${trial.pairs.slice(0,10).map(({i,j},k)=>
    `<option value="${k}" ${pair===k?'selected':''}>${i+1} and ${j+1}</option>`).join('')}</select>
    ${scene.noise?`<label for="sample">Draw</label><select id="sample">${scene.samples.map((_,i)=>`<option value="${i}" ${sample===i?'selected':''}>${i+1}</option>`).join('')}</select>`:'<button class="minor" data-preset="'+(state.alpha===35&&state.bias===20?'true':'heading')+'">'+(state.alpha===35&&state.bias===20?'True values':'Wrong heading')+'</button>'}</div>`;
  if(step===5)html=settings()+'<div class="presets"><button data-preset="coarse">Coarse search</button><button data-preset="best">Use best fit</button></div>';
  if(step===6)html='<div class="row"><label for="focus">Trace scatterer</label><select id="focus"><option value="-1">Full map</option>'+SP.map((_,i)=>`<option value="${i}" ${i===state.focus?'selected':''}>S${i+1}</option>`).join('')+'</select></div>';
  $('controls').innerHTML=html+'<div id="results"></div>';
}
const readout=(rows,note='',compact=true)=>`<dl class="${compact?'compact':''}">${rows.map(([name,value])=>`<div><dt>${name}</dt><dd>${value}</dd></div>`).join('')}</dl>`+(note?`<p class="sub">${note}</p>`:'');
function update(){
  const {step,path,split,scene,trial:t,best,alpha,bias}=state;
  const z=scene.measurements[path];
  let out;
  if(step===1){
    out=readout([['Delay × c',m(z.tau)],['Departure',angle(z.azD)+' / '+angle(z.elD)],['Arrival',angle(azimuth(z.azA))+' / '+angle(z.elA)]],
      'Angles are shown as azimuth / elevation.',false);
  }else if(step===2){
    const rho=z.tau-TRUE_BIAS;
    $('split-value').textContent=fmt(100*split,1)+'%';
    const line=segments(scene,TRUE_ALPHA,TRUE_BIAS)[path];
    const candidate=mix(line.start,line.end,split);
    out=readout([['Corrected length ρ',m(rho)],['BS to scatterer',m(rho*split)],['Scatterer to UE',m(rho*(1-split))]],
      'This candidate is '+m(distance(candidate,UE))+' from the true receiver.');
  }else if(step===3||step===5){
    $('alpha-value').textContent=fmt(alpha,2)+'°';
    $('bias-value').textContent=m(bias);
    $('alpha').value=alpha;
    $('bias').value=bias;
    out=step===3 ? readout([['Mean gap E',m(t.cost)],['UE error',m(distance(UE,t.mean))]],
        scene.noise?'The lines show draw '+(state.sample+1)+'. The mean uses 100 midpoints.':'Compare the mean gap between segments with the distance from the green diamond to the ring.') :
      readout([['Trial gap',m(t.cost)],['Best gap',m(best.cost)]],
        'Best fit at '+fmt(best.alpha)+'° and '+m(best.bias)+'. Step 6 uses this fit.');
  }else if(step===4){
    const gap=selectedGap();
    out=readout([['Trial α, B',angle(alpha)+', '+m(bias)],['Selected gap',m(gap.d)],['Midpoint (m)',vec(gap.mid)],['Mean gap E',m(t.cost)]],
      'Average over 10 pairs × '+scene.samples.length+(scene.noise?' draws.':' draw.'));
  }else{
    if(state.focus>=0){
      const i=state.focus, estimate=state.map[i].mean;
      out=readout([['S'+(i+1)+' (m)',vec(estimate)],['True xyz (m)',vec(SP[i])],['Point error',m(distance(estimate,SP[i]))]],
        'The rays use the mean UE position. The scatterer estimate averages 100 sampled positions.');
    }else out=readout([['UE (m)',vec(best.mean)],['Heading',fmt(best.alpha)+'°'],['Clock bias',m(best.bias)],['UE error',m(distance(UE,best.mean))]],
      scene.noise?'Green dots show midpoint guesses. Open How it works for each scatterer’s error.':'The estimates coincide with the truth. Turn on measurement noise to see them separate.');
  }
  $('results').innerHTML=out;
  draw();
  if($('math').open)explain();
}
function render(){
  const {step,scene}=state;
  trial();
  for(const button of document.querySelectorAll('[data-step]')){
    if(+button.dataset.step===step)button.setAttribute('aria-current','step');
    else button.removeAttribute('aria-current');
  }
  $('number').textContent='STEP 0'+step+' / 06';
  $('heading').textContent=headings[step-1];
  $('prompt').textContent=descriptions[step-1];
  $('topic').textContent=' '+topics[step-1];
  $('prev').hidden=step===1;
  $('next').innerHTML=step===6?'Start again '+icon('reset-icon'):'Next step '+icon('arrow');
  $('views').hidden=step===5;
  $('hint').innerHTML=step===5?'Select a trial on the map':icon('orbit')+'Drag to rotate';
  plot.classList.toggle('heat',step===5);
  plot.setAttribute('aria-label',headings[step-1]+(step===5?'. Use arrow keys to change the trial.':'. Use arrow keys to rotate the diagram.'));
  for(const b of document.querySelectorAll('[data-noise]'))b.setAttribute('aria-pressed',+b.dataset.noise===scene.noise);
  $('resample').hidden=!scene.noise;
  controls();legend();update();
}
function navigate(step){
  if(state.step!==step && state.cam.el!==90)state.cam=camera(step);
  state.step=step;
  render();
  if($('steps').getBoundingClientRect().top<0)$('steps').scrollIntoView({block:'start'});
}
function reset(){
  state=initial();
  simulate(0);
  navigate(1);
}
$('steps').onclick=e=>{
  const b=e.target.closest('button');
  if(b)navigate(+b.dataset.step);
};
$('next').onclick=()=>navigate(state.step%6+1);
$('prev').onclick=()=>navigate(Math.max(1,state.step-1));
$('reset').onclick=reset;
$('resample').onclick=()=>{simulate(1,state.scene.seed+1);render()};
for(const b of document.querySelectorAll('[data-noise]')){
  b.onclick=()=>{if(+b.dataset.noise!==state.scene.noise){simulate(+b.dataset.noise,state.scene.seed);render()}};
}
$('views').onclick=e=>{
  const b=e.target.closest('button');
  if(!b)return;
  state.cam=b.dataset.view==='top'?{az:0,el:90}:camera(state.step);
  draw();
};
$('controls').onclick=e=>{
  const b=e.target.closest('button');
  if(!b)return;
  if(b.dataset.path!==undefined){
    state.path=+b.dataset.path;
    for(const btn of document.querySelectorAll('[data-path]'))btn.setAttribute('aria-pressed',btn===b);
  }else if(b.id==='match'){
    state.split=trueSplit(state.path);
    $('split').value=state.split*100;
  }else if(b.dataset.preset){
    const {best}=state;
    const cases={heading:[35,20],bias:[60,0],true:[60,20],coarse:[best.coarseAlpha,0],best:[best.alpha,best.bias]};
    [state.alpha,state.bias]=cases[b.dataset.preset];
    trial();
    if(state.step===4){
      b.dataset.preset=b.dataset.preset==='heading'?'true':'heading';
      b.textContent=b.dataset.preset==='heading'?'Wrong heading':'True values';
    }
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
  if(state.step===5){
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
  if(state.step===5)move(e);
};
plot.onpointermove=move;
plot.onlostpointercapture=()=>{pointer=null};
plot.onkeydown=e=>{
  const delta={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,1],ArrowDown:[0,-1]}[e.key];
  if(!delta)return;
  e.preventDefault();
  const [dx,dy]=delta;
  if(state.step===5)setTrial(state.alpha+dx,state.bias+dy);
  else{
    state.cam.az+=dx*5;
    state.cam.el=clamp(state.cam.el+dy*5,8,90);
    draw();
  }
};
$('math').ontoggle=()=>{if($('math').open)explain()};
simulate(0);
render();
new ResizeObserver(draw).observe(plot);


function explain(){
  const {step,path,scene,split,trial:t,best,map}=state;
  const z=scene.measurements[path],gap=selectedGap();
  const {rho,start,end}=segments(scene,TRUE_ALPHA,TRUE_BIAS)[path];
  const file=name=>`<a href="https://github.com/henkwymeersch/NLOSPosSynInit/blob/master/NLOSInitializer/${name}.m">${name}.m</a>`;
  const f=(body)=>'<p class="formula">'+body+'</p>';
  const table=(headers,rows)=>'<table><thead><tr>'+headers.map(h=>'<th scope="col">'+h+'</th>').join('')+
    '</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
  let body;
  switch(step){
    case 1:
      body=`<p>Imagine hiding the phone and all five scatterers. The base station position <b>b</b> stays known. Each arriving path gives five numbers, one delay and two angles at each end. The diagram shows the simulated truth so you can check what the measurements mean.</p>
      ${f('τ = ‖<b>s</b> − <b>b</b>‖ + ‖<b>x</b> − <b>s</b>‖ + B')}
      <p>Here <b>s</b> is the scatterer and <b>x</b> is the receiver. The paper expresses delay τ in meters by multiplying time by the speed of light c. A clock offset Δt adds the same B = cΔt to every path.</p>
      <p>For S${path+1}, the two true legs are ${m(distance(BS,SP[path]))} and ${m(distance(UE,SP[path]))}. Adding the 20 m clock bias${scene.noise?' and simulated measurement noise':''} gives ${m(z.tau)}. This measurement alone cannot tell us where the path bent.</p>
      <p>The departure angles point from the base station to S${path+1}. The arrival angles point back toward S${path+1} in the phone’s local frame. Both use azimuth in the horizontal plane and elevation above it. See ${file('getChannelParameters')} and ${file('getAOA')}.</p>`;
      break;
    case 2:
      body=`<p>Suppose we know the heading α and bias B for a moment. Correct the measured length and convert the angles into two unit vectors. Write <b>u</b> for the base station’s direction to the scatterer and <b>v</b> for the receiver’s direction to it in world coordinates.</p>
      ${f('ρ = τ − B = '+m(z.tau)+' − 20 m = '+m(rho)+'<br> <b>d</b>(a, e) = (cos e cos a, cos e sin a, sin e)<br><b>u</b> = <b>d</b>(φ<sub>az</sub>, φ<sub>el</sub>) &nbsp; &nbsp; <b>v</b> = <b>d</b>(θ<sub>az</sub> + α, θ<sub>el</sub>)')}
      <p>Let t be the fraction of length before the bounce. Travel tρ along <b>u</b>, then (1 − t)ρ in the direction opposite to <b>v</b>.</p>
      ${f('<b>s</b>(t) = <b>b</b> + tρ<b>u</b><br><b>x</b>(t) = <b>s</b>(t) − (1 − t)ρ<b>v</b><br>= (1 − t)(<b>b</b> − ρ<b>v</b>) + t(<b>b</b> + ρ<b>u</b>)')}
      <p>This last line is a weighted average of two fixed endpoints. At t = 0 the receiver is at ${vec(start)} m. At t = 1 it is at ${vec(end)} m. Moving the slider traces the segment between them. The current candidate is ${vec(mix(start,end,split))} m.</p>
      <p>Use <b>True split</b> to set t to ${fmt(trueSplit(path),4)}. With exact measurements the receiver lands on the ring. Noise can move the entire segment away from it.</p>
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
    case 4:
      body=`<p>Pick one point on each of the two finite segments. Slide both until their distance is as small as possible. The closest points can lie at endpoints. In 3D the two segments can also be skew.</p>
      ${f('d<sub>ij</sub> = min ‖<b>p</b> − <b>q</b>‖, &nbsp; <b>p</b> ∈ L<sub>i</sub>, <b>q</b> ∈ L<sub>j</sub><br><b>m</b><sub>ij</sub> = (<b>p</b>* + <b>q</b>*) / 2')}
      <p>For paths ${gap.i+1} and ${gap.j+1}, the closest points are ${vec(gap.p,2)} m and ${vec(gap.q,2)} m. The orange connector has length ${m(gap.d)}. Its midpoint is ${vec(gap.mid,2)} m.</p>
      <p>Five paths make 5 × 4 / 2 = 10 unordered pairs. For each draw n, compare every pair within that draw. Average the distances themselves, giving all pairs equal weight.</p>
      ${f('E(α, B) = (1 / (10 N<sub>s</sub>)) ∑<sub>n</sub> ∑<sub>i&lt;j</sub> d<sub>ij</sub><sup>(n)</sup> = '+m(t.cost))}
      <p>Here N<sub>s</sub> = ${scene.samples.length}. The score uses ${t.points.length} distances. See ${file('DistBetween2Segment')} and ${file('computeErrorMetric')}.</p>`;
      break;
    case 5:
      body=`<p>At B = 0, evaluate 30 headings from 0° to 174° in 6° steps. The lowest mean gap occurs at ${best.coarseAlpha}°. Start five local searches at this heading with different biases. The Nelder–Mead algorithm moves a triangle of trial points toward a lower cost.</p>
      ${f('(α*, B*) = arg min<sub>α,B</sub> E(α, B)')}
      ${table(['Initial B','Final α','Final B','Mean gap'],best.starts.map((x,i)=>[m(-100+50*i),fmt(x.alpha)+'°',m(x.bias),m(x.cost)]))}
      <p>The best trial gives α* = ${fmt(best.alpha)}° and B* = ${m(best.bias)}. The horizontal and vertical axes have different units. Explore the dark region to see how much the bias can vary while the segments still nearly meet.</p>
      <p>The colored surface samples a 91 × 81 grid. Its colors use log(1 + E), with contours at powers of two in meters. The trial readout recomputes E directly. The search can refine between pixels. Compare Figure 2 and ${file('main')}.</p>`;
      break;
    case 6:{
      const sigma=best.cov.map((row,i)=>Math.sqrt(row[i]));
      body=`<p>Keep α* and B* fixed. The receiver estimate is the mean of the K = ${best.points.length} closest-point midpoints. Their sample covariance describes how much the guesses spread out.</p>
      ${f('<b>μ</b> = (1/K) ∑<sub>k</sub> <b>m</b><sub>k</sub> = '+vec(best.mean,2)+' m<br>Σ = ∑<sub>k</sub> (<b>m</b><sub>k</sub> − <b>μ</b>)(<b>m</b><sub>k</sub> − <b>μ</b>)ᵀ / (K − 1)')}
      <p>The x, y and z standard deviations are ${vec(sigma,2)} m. We use the MATLAB sample normalization K − 1. The paper uses K. Midpoints share measurements, so their spread alone does not capture uncertainty in the fitted clock and heading.</p>
      <p>Draw 100 receiver positions from the Gaussian with this mean and covariance. For each draw and path, take the closest-point midpoint of the departure segment from the BS and the back-bearing segment from the sampled UE. Both have length ρ. Average those 100 midpoints for each scatterer.</p>
      ${table(['Point','True xyz (m)','Estimated xyz (m)','Error'],[UE,...SP].map((p,i)=>{const q=i?map[i-1].mean:best.mean;return [i?'S'+i:'UE',vec(p,0),vec(q),m(distance(p,q))]}))}
      <p>The fitted bias corresponds to ${fmt(best.bias/.299792458)} ns. The true offset is ${fmt(TRUE_BIAS/.299792458)} ns. A common error in every path length can shift the whole map. See Figure 3 and ${file('mapEnvironment')}.</p>`;
      break;
    }
  }
  $('explanation').innerHTML=body;
}

