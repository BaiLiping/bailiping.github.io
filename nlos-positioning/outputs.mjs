import {degrees, outcomes} from './trace.mjs';
import {SP} from './model.mjs';

export const methods = ['inputs', 'build_segments', 'compare_segments', 'compute_error_metric',
  'estimate_heading_and_bias', 'estimate_ue', 'map_environment'];
const repo = 'https://github.com/BaiLiping/NLOSPosSynInit/blob/ba31519bee522d61f46c16d9b9e39e24520df012/';
const lines = [56, 79, 94, 104, 111, 162, 174];
export const source = step => repo+'nlos_initializer.py#L'+lines[step];
export const fmt = (x,k=2)=>(Math.abs(x)<.5*10**-k?0:x).toFixed(k).replace('-','−');
export const vec = (v,k=1)=>'('+v.map(x=>fmt(x,k)).join(', ')+')';
export const distance = (a,b)=>Math.hypot(...a.map((v,i)=>v-b[i]));
const vector = v => `<span class="vector">${vec(v,3)}</span>`;
const num = x => Math.abs(x)<.00001 && x!==0 ? x.toExponential(3).replace('-','−') : fmt(x,6);
const button = (key,i,text) => `<button data-${key}="${i}">${text}</button>`;
const p = message => '<p>'+message+'</p>';
const byId = id => document.getElementById(id);
function table(headers, rows, selected=-1, cls=''){
  return `<div class="scroll"><table class="${cls}"><thead><tr>${headers.map(h=>`<th scope="col">${h}</th>`).join('')}</tr></thead>
    <tbody>${rows.map((row,i)=>`<tr class="${i===selected?'active':''}">${row.map(v=>`<td>${v}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
}
const axes=['x','y','z','α','B'];
function covariance(cov){
  return table(['', ...axes.slice(0,cov.length)],cov.map((row,i)=>[axes[i],...row.map(x=>fmt(x,4))]),-1,'cov');
}

export function inspect(state){
  const {step,path,pair,alpha,bias,scene,sample,trial:t,focus,best}=state;
  const data=outcomes(state);
  const fit=data.estimate_heading_and_bias, ue=data.estimate_ue, map=data.map_environment;
  const n=scene.samples.length;
  const trial=`heading, bias = np.deg2rad(${Number(alpha.toFixed(9))}), ${Number(bias.toFixed(9))}\n`;
  const commands=[
    `solver = NLOSInitializer(bs, measurements, covariance, n_samples=${n}, seed=${scene.seed})`,
    trial+'start, end = solver.build_segments(heading, bias)',
    'gaps, midpoints = solver.compare_segments(start, end)',
    trial+'cost = solver.compute_error_metric(heading, bias)',
    'fit = solver.estimate_heading_and_bias()',
    'ue = solver.estimate_ue(fit.heading, fit.bias)',
    'scatterers = solver.map_environment(ue)'
  ];
  byId('outcome-title').textContent=step?'Returned values':'Estimator inputs';
  byId('source').href=source(step);
  byId('call').textContent=commands[step];
  const draw=n>1?`Showing draw ${sample+1} of ${n}. `:'';
  const trialText=`α = ${fmt(alpha,2)}° and B = ${fmt(bias,2)} m.`;
  let html='';
  if(step===0){
    html=p('The base station is at (0, 0, 40) m. Each row of <code>measurements</code> holds one path’s range and its departure and arrival angles in radians. Select a path to highlight it.')+
      table(['Path','cτ (m)','AoD az','AoD el','AoA az','AoA el'],data.measurements.map((row,i)=>[button('path',i,'P'+(i+1)),...row.map(x=>fmt(x,5))]),path)+
      p(scene.noise?'The measurement covariance is diagonal with standard deviations of 0.1 m and 0.01 rad for each angle. The estimator reuses ten draws around these observations.':'All entries of the 5 × 5 measurement covariance are zero. The estimator uses one exact draw.');
  }else if(step===1){
    const {start,end}=data.build_segments;
    html=p(`<code>start</code> and <code>end</code> each have shape (${n}, 5, 3) for draws, paths and coordinates. ${draw}Select a path to trace its segment.`)+
      table(['Path','Start (x, y, z) in m','End (x, y, z) in m'],start[sample].map((v,i)=>[button('path',i,'P'+(i+1)),vector(v),vector(end[sample][i])]),path)+
      p('The split slider moves a candidate along the segment. Only the observations, heading and clock bias determine the endpoints.');
  }else if(step===2){
    const {gaps,midpoints}=data.compare_segments;
    html=p(`<code>gaps</code> has shape (${n}, 10). <code>midpoints</code> has shape (${n}, 10, 3). ${draw}The segments use ${trialText} Select any pair to see the closest points.`)+
      table(['Paths','Gap (m)','Midpoint (x, y, z) in m'],gaps[sample].map((d,k)=>{
        const {i,j}=t.pairs[k];
        return [button('pair',k,`${i+1}–${j+1}`),fmt(d,5),vector(midpoints[sample][k])];
      }),pair);
  }else if(step===3){
    const gaps=data.compare_segments.gaps;
    const means=gaps[0].map((_,k)=>gaps.reduce((sum,row)=>sum+row[k],0)/n);
    const max=Math.max(1e-8,...means);
    html=p(`<code>cost</code> is one number in meters. Sum the lengths of the shortest connectors across ${n} ${n===1?'draw':'draws'} and ten pairs, then divide by the number of connectors.`)+
      `<p class="formula">${fmt(data.compute_error_metric*n*10,6)} m ÷ ${n*10} = ${fmt(data.compute_error_metric,6)} m</p>`+
      table(['Paths','Mean gap (m)','Relative to largest gap'],means.map((d,k)=>{
        const {i,j}=t.pairs[k];
        return [`${i+1}–${j+1}`,fmt(d,5),`<span class="bar" aria-hidden="true"><i style="width:${100*d/max}%"></i></span>`];
      }))+p('The solver minimizes the mean gap. Position error is a separate comparison against the simulated truth.');
  }else if(step===4){
    const coarse=fit.sweep.findIndex(([a])=>a===fit.coarse_heading);
    const winner=fit.refinements.findIndex(([, ,cost],k)=>fit.converged[k]&&cost===fit.cost);
    html=p(`<code>fit.heading</code> = ${fmt(fit.heading,7)} rad (${fmt(best.alpha,4)}°), <code>fit.bias</code> = ${fmt(fit.bias,5)} m and <code>fit.cost</code> = ${num(fit.cost)} m.`)+
      `<h3>Five refinements from ${fmt(best.coarseAlpha,0)}°</h3>`+
      table(['Initial B (m)','Final α (°)','Final B (m)','Gap (m)','Status'],fit.refinements.map(([a,b,c],i)=>[
        -100+50*i,fmt(a*degrees,4),fmt(b,4),num(c),!fit.converged[i]?'Skipped':i===winner?'Best fit':'Converged'
      ]),winner)+
      `<details id="sweep"><summary>Show all 30 coarse trials at B = 0 m</summary>${table(['Heading (°)','Heading (rad)','Gap (m)'],fit.sweep.map(([a,,c])=>[fmt(a*degrees,0),fmt(a,6),fmt(c,6)]),coarse)}</details>`+
      p('The color map shows <code>error_surface(headings, biases)</code> on an 81 × 91 grid. Select a point to test a different trial. Steps 5 and 6 always use the winning fit.');
  }else if(step===5){
    html=p(`<code>ue.mean</code> contains the average of ${best.points.length} midpoint positions and the two fitted parameters.`)+
      table(['x (m)','y (m)','z (m)','α (rad)','B (m)'],[ue.mean.map(x=>fmt(x,5))])+
      '<h3>State covariance · 5 × 5</h3>'+covariance(ue.covariance)+
      p('The upper-left 3 × 3 block is the sample covariance of position in m². The last two diagonal values are MATLAB placeholders. They do not measure heading or bias uncertainty. Values are rounded to four decimals.');
  }else{
    const k=focus<0?0:focus;
    html=p('<code>scatterers.mean</code> has shape (5, 3). Each row averages 100 estimates. Select a scatterer to see its two bearing directions and covariance.')+
      table(['Point','Estimated (x, y, z) in m','True (x, y, z) in m','Error (m)'],map.mean.map((v,i)=>[
        button('focus',i,'S'+(i+1)),vector(v),vector(SP[i]),fmt(distance(v,SP[i]),4)
      ]),focus)+
      `<h3>S${k+1} position covariance (m²)</h3>`+covariance(map.covariance[k])+
      p(`<code>scatterers.covariance[${k}]</code> is one of five 3 × 3 matrices. The position error uses simulated truth only for evaluation.`);
  }
  const expanded=step===4 && document.getElementById('sweep')?.open;
  byId('values').innerHTML=html;
  if(expanded) byId('sweep').open=true;
  byId('export-label').textContent=`JSON · ${scene.noise?'Seed '+scene.seed:'Exact inputs'} · Trial ${fmt(alpha,2)}°, ${fmt(bias,2)} m`;
  byId('replay').textContent='python3 main.py --web-scene '+(scene.noise?'--seed '+scene.seed:'--no-noise')+' --export-json results.json';
}

export function download(state){
  const url=URL.createObjectURL(new Blob([JSON.stringify(outcomes(state),null,2)+'\n'],{type:'application/json'}));
  const link=document.createElement('a');
  link.href=url;
  link.download='nlos-'+(state.scene.noise?'seed-'+state.scene.seed:'exact')+'.json';
  link.click();
  setTimeout(()=>URL.revokeObjectURL(url),2000);
}
