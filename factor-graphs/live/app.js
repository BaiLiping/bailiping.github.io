(() => {
  'use strict';
  const BP = window.FactorBP, G = window.FactorGraph, app = document.getElementById('app');
  const $ = sel => app.querySelector(sel);
  const modes = {
    lamp: ['Read the table', 'Lamp off', 'Lamp on', 'Normalize'],
    factor: ['Pair 00', 'Pair 01', 'Pair 10', 'Pair 11', 'Add the rows'],
    combine: ['Sensor D', 'Sensor E', 'Switches', 'Normalize', 'Check 32 cases'],
    schedule: ['Start at the leaves', 'Move inward', 'Exchange summaries', 'Send replies', 'Finish at the leaves']
  };
  const demo = new URLSearchParams(location.search).get('demo');
  const mode = Object.hasOwn(modes, demo) ? demo : 'schedule';
  const steps = modes[mode], adjustable = ['factor','schedule'].includes(mode);
  const initial = { ...BP.defaults, step: 1, reading: 'unknown', setting: '01111', selected:'A>x1', output:1, view:'message', variable:'x3' };
  const state = {...initial};
  let model = BP.run(), timer;
  const R = String.raw;
  const mathCache = new Map();
  const M = s => `<span class="math-tex math-inline" data-latex="${s.replaceAll('&','&amp;').replaceAll('"','&quot;')}">${mathCache.get(s)||`\\(${s}\\)`}</span>`;
  const fmt = n => String(+n.toFixed(6));
  function parameters() {
    return `<div class="parameters">${[['a',R`f_A(1)`,'Switch 1 weight',.05,.95],['b',R`f_B(1)`,'Switch 2 weight',.05,.95],['q','q','XOR agreement',.5,.99]].map(([key,label,hint,min,max]) =>
      `<div class="parameter"><label for="${key}"><span>${hint} · ${M(label)}</span><output id="${key}-value">${state[key].toFixed(2)}</output></label><input id="${key}" type="range" min="${min}" max="${max}" step="0.01" value="${state[key]}"></div>`
    ).join('')}</div>`;
  }
  function scheduleView() {
    return `<div class="schedule-workspace">
      <div class="schedule-scene"><p class="phase-story" id="phase-story"></p><div class="graph-zone" id="graph"></div>
      <div class="beliefs-label">State 1 · partial until all inputs arrive · select a variable</div><div class="beliefs" id="beliefs"></div></div>
      <aside class="schedule-inspector">
      <div class="inspect-tabs" role="group" aria-label="Calculation to inspect"><button data-view="message">Message calculation</button><button data-view="belief">Variable belief</button></div>
      <div class="inspect-toolbar"><select id="message" aria-label="Message to inspect"></select><select id="variable" aria-label="Variable belief to inspect">${BP.variables.map(v=>`<option value="${v}">${v}</option>`).join('')}</select>
      <div class="output-choice" id="output-choice"><span id="output-label"></span><button data-retained="0" aria-label="Compute entry at zero">0</button><button data-retained="1" aria-label="Compute entry at one">1</button></div></div>
      <div class="message-equation" id="equation"></div><div id="calculation"></div><div class="vector" id="vector"></div><p class="message-note" id="message-note"></p></aside>
      </div>`;
  }
  function mount() {
    const phases = steps.map((label,i)=>`<button class="phase-number" data-phase="${i+1}" aria-label="Step ${i+1}, ${label}">${i+1}</button>`).join('');
    app.innerHTML = `<div class="lab ${mode}-lab"><div class="stepbar">
      <button id="prev" aria-label="Previous step">←</button>${phases}<button id="next" class="primary">Next step →</button>
      <span class="phase-title" id="phase-title" role="status" aria-live="polite"></span>
      ${mode==='combine'?'<label class="sensor-mode">Sensor tables <select id="sensor-mode"><option value="weights">Joint weights</option><option value="conditional">Conditional rows</option></select></label>':''}
      ${mode==='schedule'?'<button id="play">Play</button>':''}<button id="reset">Reset</button></div>
      <div id="example">${mode==='schedule'?scheduleView():''}</div>
      ${adjustable?parameters():''}
      <div class="status"><span>${mode==='lamp'?'Illustrative counts · sensor D alone':'Illustrative weights · state order [0, 1]'}</span><span id="verification" class="success"></span></div></div>`;
    if(mode==='combine') $('#sensor-mode').onchange=e=>{
      state.conditional=e.target.value==='conditional';
      model=BP.run(state);
      update();
    };
    $('#prev').onclick = () => advance(state.step-1);
    $('#next').onclick = () => advance(state.step+1);
    app.querySelectorAll('[data-phase]').forEach(b=>b.onclick=()=>advance(+b.dataset.phase));
    if (mode==='schedule') {
      $('#message').onchange=e=>{stop();state.selected=e.target.value;update();};
      $('#variable').onchange=e=>{stop();state.variable=e.target.value;update();};
      $('#play').onclick=()=>{
        if (timer) { stop(); return; }
        if (state.step===steps.length) advance(1);
        $('#play').textContent='Pause';
        timer=setInterval(()=>{advance(state.step+1,true);if(state.step===steps.length)stop();},3400);
      };
    }
    app.addEventListener('click',e=>{
      const control=e.target.closest('[data-reading],[data-output],[data-view],[data-retained],[data-pair],[data-setting]');
      if(!control) return;
      const {reading,output,view,retained,pair,setting} = control.dataset;
      stop();
      if(reading)state.reading=reading;
      if(output||retained)state.output=Number(output||retained);
      if(view)state.view=view;
      if(pair)state.step=+pair;
      if(setting)state.setting=setting;
      update();
    });
    $('#reset').onclick=()=>{
      stop(); Object.assign(state,initial); model=BP.run();
      for (const slider of app.querySelectorAll('input')) slider.value=state[slider.id];
      update();
    };
    for(const slider of app.querySelectorAll('input')) slider.addEventListener('input',()=>{
      stop(); state[slider.id]=+slider.value; model=BP.run(state); update();
    });
    update();
  }
  function stop() {
    clearInterval(timer); timer=null;
    if($('#play')) $('#play').textContent='Play';
  }
  function advance(n,auto=false) {
    if(!auto) stop();
    state.step=Math.max(1,Math.min(steps.length,n));
    if (mode==='schedule') {
      // Follow one computation from the first input to the last sensor.
      state.selected=['A>x1','D>x3','C>x3','x3>D','D>x4'][state.step-1];
    }
    update();
  }
  function update() {
    const focused=document.activeElement;
    const attr=focused?.getAttributeNames().find(k=>/^data-(reading|output|pair|variable|message|belief|setting)$/.test(k));
    const ref=attr?`[${attr}="${focused.getAttribute(attr)}"]`:null;
    app.querySelectorAll('.math-tex[data-latex] mjx-container').forEach(e=>{
      const parent=e.parentElement;
      if(mathCache.size<300)mathCache.set(parent.dataset.latex,parent.innerHTML);
    });
    $('#phase-title').textContent=`${state.step}/${steps.length} · ${steps[state.step-1]}`;
    app.querySelectorAll('[data-phase]').forEach(b=>b.setAttribute('aria-pressed',String(+b.dataset.phase===state.step)));
    $('#prev').disabled=state.step===1;
    $('#next').disabled=state.step===steps.length;
    for(const slider of app.querySelectorAll('input')) $('#'+slider.id+'-value').textContent=state[slider.id].toFixed(2);
    if(mode==='combine') $('#sensor-mode').value=state.conditional?'conditional':'weights';
    if(mode==='schedule') updateSchedule();
    else $('#example').innerHTML=window.Examples[mode](state,model,M);
    const sent = model.phases.slice(0,state.step).flat().length;
    const verified = model.maxError<1e-12 ? 'All 5 marginals match direct sums over 32 configurations to numerical precision' : 'Max. discrepancy '+model.maxError.toExponential(2);
    $('#verification').textContent=mode==='lamp'?'One reading per snapshot':mode==='schedule'&&state.step<5?`${sent} / 18 directed messages sent`:
      mode==='factor'?`${Math.min(state.step,4)} / 4 input pairs included`:mode==='combine'&&state.step<5?'Both sensor readings are unknown':verified;
    if(ref&&!focused.isConnected)$(ref)?.focus({preventScroll:true});
    window.typesetDynamicMath?.();
  }
  function updateSchedule(){
    const Lesson=window.ScheduleLesson;
    $('#phase-story').textContent=Lesson.stories[state.step];
    const available=Object.values(model.messages).filter(m=>m.phase<=state.step);
    const select=app.querySelector('#message');select.innerHTML=available.map(m=>`<option value="${BP.key(m.from,m.to)}">Step ${m.phase} · ${m.from.startsWith('x')?m.from:'f'+m.from} → ${m.to.startsWith('x')?m.to:'f'+m.to}</option>`).join('');select.value=state.selected;
    const m=model.messages[state.selected],beliefMode=state.view==='belief';
    app.querySelectorAll('[data-view]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.view===state.view)));
    app.querySelector('#message').hidden=beliefMode;app.querySelector('#variable').hidden=!beliefMode;app.querySelector('#variable').value=state.variable;
    app.querySelector('#output-choice').hidden=beliefMode;
    app.querySelector('#output-label').innerHTML=M(`${G.tex(m.variable)}=`);
    app.querySelectorAll('[data-retained]').forEach(b=>b.setAttribute('aria-pressed',String(Number(b.dataset.retained)===state.output)));
    app.querySelector('#graph').innerHTML=G.svg(model,state.step,state.selected,M,{explain:true,belief:beliefMode?state.variable:null})+`<div class="graph-legend"><span><i class="legend-color input"></i>Inputs</span><span><i class="legend-color inspected"></i>Selected</span><span><i class="legend-color current"></i>Other new arrows</span></div>`;
    app.querySelectorAll('[data-message]').forEach(g=>{const choose=()=>{state.selected=g.dataset.message;state.view='message';stop();update();};g.onclick=choose;g.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();choose();}};});
    const chooseVariable=v=>{state.variable=v;state.view='belief';stop();update();};
    app.querySelectorAll('[data-variable]').forEach(g=>{g.onclick=()=>chooseVariable(g.dataset.variable);g.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();chooseVariable(g.dataset.variable);}};});
    if(!beliefMode){
      app.querySelector('#equation').innerHTML=Lesson.equation(m,M);
      app.querySelector('#calculation').innerHTML=Lesson.calculation(m,state.output,M);
      app.querySelector('#vector').innerHTML=[0,1].map(v=>`<div class="${v===state.output?'selected-entry':''}"><small>${M(`${G.tex(m.variable)}=${v}`)}</small><strong>${fmt(m.values[v])}</strong></div>`).join('');
      app.querySelector('#message-note').innerHTML=Lesson.reason(m,M);
    }else{
      const b=BP.beliefAt(model,state.variable,state.step),x=G.tex(state.variable);
      app.querySelector('#equation').innerHTML=M(`${b.complete?'p':'b'}(${x}=1)=`+R`\frac{${fmt(b.raw[1])}}{${fmt(b.raw[0])}+${fmt(b.raw[1])}}\approx ${b.belief[1].toFixed(4)}`);
      app.querySelector('#calculation').innerHTML=Lesson.beliefCalculation(b,M);
      app.querySelector('#vector').innerHTML=[0,1].map(v=>`<div><small>${M(`${b.complete?'p':'b'}(${x}=${v})`)}</small><strong>${b.belief[v].toFixed(4)}</strong></div>`).join('');
      app.querySelector('#message-note').innerHTML=b.complete?`Exact marginal. Independent enumeration gives ${M(`p(${x}=1)\\approx ${model.exact.beliefs[state.variable][1].toFixed(4)}`)}.`:`Partial belief uses only the inputs received so far. The full tree gives ${M(`p(${x}=1)\\approx ${model.exact.beliefs[state.variable][1].toFixed(4)}`)}.`;
    }
    app.querySelector('#beliefs').innerHTML=BP.variables.map(v=>{const b=BP.beliefAt(model,v,state.step);return `<button data-belief="${v}" class="${b.complete?'':'pending'}" aria-pressed="${beliefMode&&state.variable===v}" aria-label="Inspect ${b.complete?'exact':'partial'} belief at ${v}"><div class="belief-head">${M(G.tex(v))}<strong>${b.belief[1].toFixed(4)}</strong></div><div class="belief-track"><div class="belief-fill" style="width:${100*b.belief[1]}%"></div></div><div class="belief-exact">${b.complete?'exact':`partial · ${b.received.length}/${b.received.length+b.missing.length}`}</div></button>`;}).join('');
    app.querySelectorAll('[data-belief]').forEach(b=>b.onclick=()=>chooseVariable(b.dataset.belief));
  }
  window.addEventListener('bento-live-visibility',e=>{if(e.detail.paused)stop();});
  document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});
  mount();
})();
