import {labs, initialState, experiment} from './model.mjs';
import {sharedResults, scene, plane, choices, eventTable, renderSelection, densityPlot, mixtureResults} from './render.mjs';

const requested = new URLSearchParams(location.search).get('demo');
const demo = Object.hasOwn(labs,requested) ? requested : 'shared';
const lab = labs[demo];
const find = id => document.getElementById(id);
const plot = find('plot'), results = find('results');
const shared = demo==='shared', events = demo==='events';
let state = initialState(demo);
document.title = 'JPDA · '+lab.label;
document.body.dataset.demo = demo;
find('heading').textContent = lab.title;
find('prompt').textContent = lab.prompt;
find('tabs').innerHTML = Object.entries(labs).map(([id,item]) =>
  `<a href="?demo=${id}" ${id===demo?'aria-current="page"':''}>${item.label}</a>`).join('');
find('subtitle').textContent = lab.plot;
find('presets').innerHTML = [...lab.presets,'Reset'].map(name=>
  `<button type="button" data-example="${name}">${name}</button>`).join('');

const sliders = shared ? [
  ['x','Return x',-4.5,4.5,0.05,2,' m'],
  ['y','Return y',-1.9,1.9,0.05,2,' m'],
  ['pd','Detection probability',0.10,0.99,0.01,2,''],
  ['lambda','Clutter per sq m',0.005,0.30,0.005,3,'']
] : [
  ['separation','Track separation',0,5,0.1,1,' m'],
  ['gap','Horizontal return spacing',0,5,0.1,1,' m'],
  ['sigma','Sensor standard deviation',0.2,1.5,0.05,2,' m']
];
find('controls').innerHTML = sliders.map(([name,label,min,max,step])=>
  `<label>${label} <output id="out-${name}" for="${name}"></output>
    <input id="${name}" type="range" min="${min}" max="${max}" step="${step}" aria-label="${label}"></label>`
).join('');
find('controls').addEventListener('input',e=>{
  state[e.target.id] = Number(e.target.value);
  update();
});
find('presets').addEventListener('click',e=>{
  if (!e.target.dataset.example) return;
  state = initialState(demo,e.target.dataset.example);
  update();
});

if (events) {
  results.innerHTML = choices();
  results.addEventListener('click',e=>{
    if (!e.target.matches('button[data-t]')) return;
    state.target = Number(e.target.dataset.t);
    state.outcome = Number(e.target.dataset.j);
    update();
  });
} else {
  plot.innerHTML = `<svg id="chart" viewBox="0 0 ${plane.width} ${plane.height}" role="img"></svg>
    <div class="legend">${shared ?
      '<span class="circle">Prediction</span><span class="diamond">JPDA mean</span><span class="dot">Return</span><span class="contour">One standard deviation</span>' :
      '<span class="curve">Mixture</span><span class="approx">Matched Gaussian</span><span class="dot">Mean</span>'}</div>`;
}
if (shared) {
  const chart = find('chart');
  const move = event => {
    const {x,y} = new DOMPoint(event.clientX,event.clientY).matrixTransform(chart.getScreenCTM().inverse());
    // Native range controls snap to the step and clamp to each axis.
    find('x').value = (x-plane.cx)/plane.scale;
    find('y').value = (plane.cy-y)/plane.scale;
    state.x = Number(find('x').value);
    state.y = Number(find('y').value);
    update();
  };
  chart.addEventListener('pointerdown',event=>{
    if (!event.isPrimary || event.button!==0) return;
    chart.setPointerCapture(event.pointerId);
    move(event);
  });
  chart.addEventListener('pointermove',event=>{
    if (chart.hasPointerCapture(event.pointerId)) move(event);
  });
}

function update() {
  const result = experiment(demo,state);
  for (const [name,,,,,digits,suffix] of sliders) {
    const value = state[name].toFixed(digits)+suffix;
    find(name).value = state[name];
    find(name).setAttribute('aria-valuetext',value);
    find('out-'+name).value = value;
  }
  if (events) {
    plot.innerHTML = eventTable(result,state);
    renderSelection(results,result,state);
  } else {
    find('chart').innerHTML = shared ? scene(result) : densityPlot(result);
    results.innerHTML = shared ? sharedResults(result) : mixtureResults(result);
  }
}
update();
