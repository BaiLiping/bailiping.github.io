// Three close-ups of the same two-track scan. The full graph uses app.js.
window.TrackingExamples=(()=>{
  const M=window.TrackingBP;
  const R=String.raw, fixed=(x,d=4)=>x.toFixed(d), percent=x=>fixed(100*x,2)+'%';
  const math=tex=>R`<span class="math-tex math-inline">\(\displaystyle ${tex}\)</span>`;
  const percentTex=x=>fixed(100*x,2)+R`\%`;
  const green='#2f6b4f',blue='#496e87',rust='#a94f2a',gray='#56675d',rule='#d8ded7';
  const line=(x,y,u,v,color=rule,width=1,extra='')=>`<line x1="${x}" y1="${y}" x2="${u}" y2="${v}" stroke="${color}" stroke-width="${width}" ${extra}/>`;
  const label=(x,y,text,color=gray,cls='',anchor='middle')=>`<text x="${x}" y="${y}" fill="${color}" text-anchor="${anchor}" class="${cls}">${text}</text>`;
  function explain(title,body,tex,note){
    return `<h2>${title}</h2><p>${body}</p><div class="worked">${math(tex)}</div><p class="takeaway">${note}</p>`;
  }
  function bars(rows,columns,weights=false){
    const max=weights?Math.max(1,...rows.flat()):1;
    return `<div class="result-bars"><span></span>${columns.map(c=>`<span class="bar-head">${c}</span>`).join('')}
      ${rows.map((row,j)=>`<b class="track${j+1}">Track ${j+1}</b>${row.map(v=>
        `<div class="bar-row track${j+1}"><i><em style="width:${100*v/max}%"></em></i><strong>${weights?fixed(v):percent(v)}</strong></div>`).join('')}`).join('')}</div>`;
  }
  function densities(r){
    const x=z=>43+(z+.35)*320, y=p=>165-191*p;
    let drawing=`<svg class="plot density" viewBox="0 0 620 195" role="img" aria-label="Predicted detection densities for both tracks. Readings at 0.30 and ${fixed(r.p.z2,2)}.">`;
    for(const level of [0,.3,.6]){
      drawing+=line(43,y(level),587,y(level))+label(32,y(level)+4,level,gray,'small','end');
    }
    for(const [j,color] of [green,blue].entries()){
      const curve=Array.from({length:181},(_,i)=>{
        const z=-.35+1.7*i/180;
        return `${x(z).toFixed(2)},${y(M.detectionDensity(r,j,z)).toFixed(2)}`;
      }).join(' ');
      drawing+=`<polygon points="43,165 ${curve} 587,165" fill="${color}" opacity=".085"/>
        <polyline points="${curve}" fill="none" stroke="${color}" stroke-width="3" ${j?'stroke-dasharray="8 4"':''}/>`;
    }
    drawing+=label(x(0),187,'Left cell · 0')+label(x(1),187,'Right cell · 1');
    const close=Math.abs(r.z[0]-r.z[1])<.37;
    r.z.forEach((z,m)=>{
      const left=m===Number(r.z[1]<r.z[0]),align=close?(left?'end':'start'):'middle';
      drawing+=line(x(z),26,x(z),165,rust,2,'stroke-dasharray="4 3"');
      drawing+=label(x(z)+(close?(left?-6:6):0),18,`R${m+1} · ${fixed(z,2)}`,rust,'bold',align);
      for(const j of [0,1])drawing+=`<circle cx="${x(z)}" cy="${y(M.detectionDensity(r,j,z))}" r="5" fill="${j?blue:green}" stroke="#fff" stroke-width="1.6"/>`;
    });
    return drawing+'</svg>';
  }
  function scan(r,t,{step}){
    const a=r.alpha[0],post=r.legacy[0],prob=r.da.aBeliefs[0],w=t.weights[0];
    const rows=[M.priors,r.alpha,r.beta,r.da.aBeliefs,r.legacy][step];
    const columns=step===2||step===3?['No reading','Reading 1','Reading 2']:['Absent','Left','Right'];
    const names=['Previous state','Predicted state','Local weights','BP association','Updated state'];
    const visual=`<div class="eyeline">Predicted detection density<div class="key"><span class="track1"><i></i>Track 1</span><span class="track2"><i></i>Track 2</span></div></div>
      ${densities(r)}<div class="eyeline">${names[step]}</div>${bars(rows,columns,step===2)}`;
    const guide=[
      ['Where were the tracks?', 'Track 1 was probably in the left cell. Track 2 favored the right. Each could also have been absent.',
       R`P_-(\text{track 1 exists})=0.80+0.10=0.90`,
       'The curves predict detection density. The orange markers show the two readings.'],
      ['Allow motion and disappearance', 'A track survives with probability 0.95. If it survives, it stays in its cell 85% of the time and switches cells 15% of the time.',
       R`P(\text{track 1 survives})=0.90\times0.95=${fixed(1-a[0],3)}`,
       `Track 1 now has ${percent(a[1])} on the left and ${percent(a[2])} on the right. Moving a reading leaves this prediction unchanged.`],
      ['Score each reading', 'Take the height of the green curve at reading 1 and divide by the clutter intensity. Repeat for reading 2 and for the blue curve.',
       R`\beta_1(1)\approx\frac{${fixed(M.detectionDensity(r,0,r.z[0]),5)}}{${M.clutter}}\approx ${fixed(r.beta[0][1])}`,
       'These are relative weights. The first column includes both an absent track and a present track the sensor missed.'],
      ['Let the tracks compete', 'Only one track can own a reading. After three sweeps of belief propagation (BP), multiply the local weights by the replies and normalize each row.',
       R`\widetilde P(a^1=1)\approx\frac{${fixed(w[1])}}{${fixed(M.sum(w))}}\approx ${percentTex(prob[1])}`,
       r.p.z2===.3?'The two readings are identical. Within each row the last two probabilities match. The tracks still have different predictions.':
       `Set the readings to “Together”. The two reading columns will agree within each row. Track 1 currently gives reading 2 a probability of ${percent(prob[2])}.`],
      ['Does track 1 still exist?', 'Average over its possible assignments and normalize the three state weights. A missed detection can still leave a track present.',
       R`\widetilde P(r^1=1)\approx ${fixed(post[1])}+${fixed(post[2])}\approx ${percentTex(1-post[0])}`,
       `Track 1 can be present in three ways. It produced reading 1 (${percent(prob[1])}), produced reading 2 (${percent(prob[2])}) or went undetected (${percent(t.miss)}).`]
    ];
    return [visual,explain(...guide[step])];
  }

  // Each line represents both edges of one consistency factor in Figure 4.
  function network(r,t,step){
    const coords=[[94,46],[94,183],[526,46],[526,183]];
    const flow=[
      [[0,2,t.start]],[[1,2,t.rival]],[[2,0,t.reply],[1,2,t.rival]],
      [[0,2,t.updated],[3,0,t.other]],[[2,0,t.reply],[3,0,t.other]]
    ][step];
    let svg=`<svg class="plot network" viewBox="0 0 620 228" role="img" aria-label="${flow.map(([a,b,v])=>`${a<2?'Track':'Reading'} ${a%2+1} to ${b<2?'track':'reading'} ${b%2+1}, ratio ${fixed(v)}`).join('. ')}">
      <defs>${[rust,green].map((c,i)=>`<marker id="tip${i}" markerWidth="5" markerHeight="5" refX="4.6" refY="2.5" orient="auto"><path d="M0 0L5 2.5L0 5Z" fill="${c}"/></marker>`).join('')}</defs>`;
    for(const j of [0,1])for(const m of [2,3])svg+=line(...coords[j],...coords[m],'#cdd7d0',2);
    flow.forEach(([a,b,v],i)=>{
      const k=step===4?1:i,color=k?green:rust;
      const [x,y]=coords[a],[u,w]=coords[b],dx=u-x,dy=w-y;
      const edge=.153;
      svg+=line(x+dx*edge,y+dy*edge,u-dx*edge,w-dy*edge,color,4,`marker-end="url(#tip${k})"`);
      const mid=(y+w)/2;
      svg+=`<rect x="260" y="${mid-16}" width="100" height="32" fill="#fffefb" stroke="${color}" rx="7"/>`+label(310,mid+5,fixed(v),color,'bold');
    });
    coords.forEach(([x,y],i)=>{
      const involved=flow.some(([a,b])=>i===a||i===b),color=i<2?green:blue;
      svg+=`<rect x="${x-65}" y="${y-32}" width="130" height="64" rx="12" stroke="${involved?color:rule}" stroke-width="1.6" fill="${involved?i<2?'#e7f0ea':'#e7eef3':'#fffefb'}"/>`;
      svg+=label(x,y-3,`${i<2?'Track':'Reading'} ${i%2+1}`,color,'bold');
      svg+=label(x,y+17,i<2?percent(1-r.alpha[i][0])+' predicted':'Position '+fixed(r.z[i-2],2),gray,'small');
    });
    return svg+'</svg>';
  }
  function pair(r,t,{step}){
    const [a,b]=r.beta,xi=r.xi[0][0],weights=r.da.rounds[0].nu[0],first=t.sweepBeliefs[0][1];
    const terms=a.map((v,i)=>v*weights[0][i]*weights[1][i]);
    const guide=[
      ['Start with track 1', 'For reading 1, compare a match with both alternatives. Track 1 could have no reading, or it could have produced reading 2.',
       R`\frac{${fixed(a[1])}}{${fixed(a[0])}+${fixed(a[2])}}\approx ${fixed(t.start)}`,
       'The ratio can exceed one. Move reading 2 and watch the denominator change. All calculations use full precision.'],
      ['What does track 2 say?', 'Track 2 also compares reading 1 with the combined weight of no reading and reading 2.',
       R`\frac{${fixed(b[1])}}{${fixed(b[0])}+${fixed(b[2])}}\approx ${fixed(t.rival)}`,
       'These first messages are computed in parallel. Moving reading 2 changes the alternatives even though reading 1 stays fixed.'],
      ['Send a reply to track 1', 'Reading 1 weighs track 1 against clutter, a new target and the competing claim from track 2. It leaves out track 1’s own message.',
       R`\nu^{[1]}_{1,1}(1)\approx\frac{1}{${fixed(xi)}+${fixed(t.rival)}}\approx ${fixed(t.reply)}`,
       `The first term includes 1 for clutter plus ${fixed(xi-1)} for a new target. The reply downweights a match with reading 1.`],
      ['Update the outgoing claim', 'Track 1 uses the reply from reading 2. It excludes the reply from reading 1 because that is where this message is going.',
       R`\frac{${fixed(a[1])}}{${fixed(a[0])}+${fixed(a[2])}\times ${fixed(t.other)}}\approx ${fixed(t.updated)}`,
       `Reading 2 now looks less available. The ratio for reading 1 rises from ${fixed(t.start)} to ${fixed(t.updated)}. This completes the first sweep.`],
      ['Use both replies for a belief', 'To estimate ownership after one sweep, track 1 uses both incoming replies. Multiply each local weight by its reply, then divide by the sum.',
       R`\frac{${fixed(terms[1])}}{${terms.map(v=>fixed(v)).join('+')}}\approx ${percentTex(first)}`,
       `With three sweeps, the estimate is ${percent(r.da.aBeliefs[0][1])}. Summing all valid assignments gives ${percent(r.exact.aBeliefs[0][1])}.`]
    ];
    const visual=`<div class="eyeline">Association messages<div class="key"><span class="reading"><i></i>Outgoing</span><span class="track1"><i></i>Input</span></div></div>
      ${network(r,t,step)}<div class="pair-label">${['Initial claim','Competing claim','Reading 1 reply','Updated claim','Track 1 owns reading 1'][step]}
      <strong>${step<4?fixed([t.start,t.rival,t.reply,t.updated][step]):percent(first)}</strong>
      <span>${['Equation 29 · corrected ratio','Equation 29 · corrected ratio','Equation 28 · sweep 1','Equation 27 · sweep 1','BP after one sweep'][step]}</span></div>`;
    return [visual,explain(...guide[step])];
  }

  function convergence(r,row) {
    const history=M.sweepHistory(r,row);
    const limit=Math.max(.1,Math.ceil(Math.max(...history.map(h=>Math.abs(h.gap)))*10)/10);
    const X=n=>55+(n-1)*30, Y=g=>58-g*36/limit;
    const points=history.map(h=>X(h.sweep)+','+Y(h.gap)).join(' ');
    const selected=history[r.p.iterations-1];
    const signed=v=>(v>0?'+':'')+fixed(v,3);
    return `<svg class="sweep-history" viewBox="0 0 405 124" role="img"
      aria-label="BP minus exact probability, in percentage points. ${history.map(h=>'Sweep '+h.sweep+' '+signed(h.gap)).join('. ')}">
      ${label(3,12,'BP minus exact · percentage points',gray,'','start')}
      ${[-limit,0,limit].map(g=>line(55,Y(g),385,Y(g),g?rule:blue,g?1:1.6,g?'':'stroke-dasharray="4 3"')+label(46,Y(g)+4,g===0?'0':fixed(g,1),g?gray:blue,'','end')).join('')}
      ${line(X(selected.sweep),22,X(selected.sweep),94,rust,1.3,'stroke-dasharray="3 3"')}
      <polyline stroke="${green}" stroke-width="2.3" fill="none" points="${points}"/>
      ${history.map(h=>`<circle data-sweep="${h.sweep}" cx="${X(h.sweep)}" cy="${Y(h.gap)}" r="${h===selected?5:3}" fill="${h===selected?rust:green}"><title>Sweep ${h.sweep} · BP ${percent(h.estimate)} · ${signed(h.gap)} pp</title></circle>`+label(X(h.sweep),114,h.sweep,h===selected?rust:gray)).join('')}
      ${label(2,114,'Sweep',gray,'','start')}
    </svg>`;
  }
  function exact(r,t,{step,row,col}){
    const picked=t.matrix[row][col],p=r.exact.aBeliefs[0][row],bp=r.da.aBeliefs[0][row];
    const valid=t.matrix[row].filter(Boolean),choices=['no reading','reading 1','reading 2'];
    const factors=[...picked.a.map((a,j)=>r.beta[j][a]),...picked.b.map((b,m)=>r.xi[m][b])];
    const product=factors.map(v=>fixed(v,3)).join(R`\times`);
    const sum=valid.map(v=>fixed(v.probability)).join('+');
    const event=`Track 1 has ${choices[row]}`;
    const guide=[
      ['Remove two conflicts','Each track can have no reading, reading 1 or reading 2. A reading can belong to at most one track.',
       R`3\times 3-2=7\ \text{valid assignments}`,
       'Both tracks can have no reading. An unclaimed reading may be clutter or a new target. Pick any valid cell.'],
      ['Weigh the selected assignment',`${event} and track 2 has ${choices[col]}. Multiply the two track weights and the two reading weights.`,
       R`${product}\approx ${fixed(picked.weight)}`,
       `Each claimed reading contributes 1. ${picked.b.includes(0)?'Each unclaimed reading adds a new-target possibility to its clutter weight.':'Here both readings are claimed by existing tracks.'} The numbers shown are rounded.`],
      ['Normalize all seven weights','Divide the selected weight by the sum of all seven weights. Each cell now shows the probability of one complete assignment.',
       R`P(${row},${col})\approx\frac{${fixed(picked.weight)}}{${fixed(r.exact.z)}}\approx ${percentTex(picked.probability)}`,
       'The seven probabilities sum to one before rounding. A single cell fixes what happened to both tracks.'],
      ['Add the highlighted row',`${event}. Allow every compatible choice for track 2. Adding the ${valid.length===2?'two':'three'} highlighted cells gives a marginal probability.`,
       R`${sum}\approx ${percentTex(p)}`,
       'Select a cell in a different row to ask a different question about track 1. The excluded cells contribute zero.'],
    ];
    const grid=t.matrix.map((cells,j)=>`<div class="row">${j?'Reading '+j:'None'}</div>${cells.map((v,m)=>{
      if(!v)return '<div class="impossible" aria-label="Conflict">×<small>Conflict</small></div>';
      const text=step===0?`(${j}, ${m})`:step===1?fixed(v.weight):percent(v.probability);
      return `<button data-cell="${j}${m}" class="${step>=3&&j===row?'in-sum':''}" aria-label="Track 1 has ${choices[j]}, track 2 has ${choices[m]}, ${text}" aria-pressed="${j===row&&m===col}">${text}</button>`;
    }).join('')}`).join('');
    const visual=`<div class="eyeline">Track 1 ↓ &nbsp; <span class="track2">Track 2 →</span><span class="right">${['Assignments','Joint weights','Probabilities','Row sum','Exact probabilities'][step]}</span></div>
      <div class="match-grid"><span></span>${['None','Reading 1','Reading 2'].map(n=>`<div class="col">${n}</div>`).join('')}${grid}</div>
      <div class="grid-key">${step>=3?`<b>${event}</b> · Exact ${percent(p)}${step===4?' · BP '+percent(bp):''}`:step===0?'The pair gives the choices of tracks 1 and 2. Zero means no reading.':step===1?`Sum of all weights &nbsp; <b>${fixed(r.exact.z)}</b>`:'Each cell fixes both tracks. Choose any valid pair to inspect it.'}</div>`;
    if(step!==4)return [visual,explain(...guide[step])];
    const gap=(bp-p)*100;
    return [visual,`<h2>Is a stable answer exact?</h2>
      <p>${event}. At sweep ${r.p.iterations}, BP gives <b>${percent(bp)}</b>. The exact row sum is <b>${percent(p)}</b>.</p>
      ${convergence(r,row)}
      <p class="takeaway">The orange point is ${fixed(Math.abs(gap),3)} percentage points ${gap<0?'below':'above'} the exact value. Change sweeps or choose another row.</p>`];
  }
  const demos={
    scan:{names:['Start','Predict','Weigh','Associate','Update'],draw:scan},
    pair:{names:['Claim','Rival','Reply','Revise','Belief'],draw:pair},
    exact:{names:['Choices','Weigh','Normalize','Sum','Compare'],draw:exact}
  };
  function mount(app,id){
    const demo=demos[id];
    if(!demo)return false;
    const initial={step:0,z2:M.defaults.z2,iterations:3,row:1,col:2};
    const state={...initial};
    app.classList.add('guided');
    app.innerHTML=`<div class="guide-nav" role="group" aria-label="Walkthrough steps">
      ${demo.names.map((n,i)=>`<button data-page="${i}" aria-label="Step ${i+1} · ${n}"><span>${i+1}</span><b class="name">${n}</b></button>`).join('')}
      <button id="prev" aria-label="Previous step">← Back</button><button id="next" class="primary">Next step →</button></div>
      <div class="guide-body"><div id="visual"></div><aside id="explanation" aria-live="polite"></aside></div>
      <div class="guide-footer">
        <label class="slider"><span class="setting">Reading 2 position <output id="z2-value" for="z2"></output></span>
          <input type="range" min="-.2" max="1.2" step=".01" id="z2" aria-label="Reading 2 position"></label>
        <div class="preset">${[[.3,'Together'],[.62,'Original'],[1,'Apart']].map(([z,name])=>`<button data-position="${z}">${name}</button>`).join('')}</div>
        ${id==='exact'?`<label class="sweeps">BP sweeps <select id="iterations">${[1,2,3,5,8,12].map(n=>`<option>${n}</option>`).join('')}</select></label>`:''}
        <button id="reset">Reset</button></div>`;
    const get=s=>app.querySelector(s);
    function render(){
      const r=M.run({z2:state.z2,iterations:state.iterations});
      const [chart,text]=demo.draw(r,M.trace(r),state);
      const focus=document.activeElement?.dataset.cell;
      get('#visual').innerHTML=chart;
      get('#explanation').innerHTML=text;
      if(focus)get(`[data-cell="${focus}"]`)?.focus({preventScroll:true});
      get('#prev').disabled=state.step===0;
      get('#next').textContent=state.step===demo.names.length-1?'Start over ↺':'Next step →';
      get('#z2').value=state.z2;
      get('#z2-value').textContent=fixed(state.z2,2);
      if(id==='exact')get('#iterations').value=state.iterations;
      app.querySelectorAll('[data-page]').forEach(b=>b.setAttribute('aria-pressed',String(+b.dataset.page===state.step)));
      app.querySelectorAll('[data-position]').forEach(b=>b.setAttribute('aria-pressed',String(+b.dataset.position===state.z2)));
      app.dataset.index=state.step;
      app.dataset.step=demo.names[state.step];
      window.typesetDynamicMath?.();
    }
    app.addEventListener('click',e=>{
      const b=e.target.closest('button');
      if(!b)return;
      if(b.id==='prev')state.step=Math.max(0,state.step-1);
      if(b.id==='next')state.step=(state.step+1)%demo.names.length;
      if(b.id==='reset')Object.assign(state,initial);
      if(b.dataset.page!==undefined)state.step=+b.dataset.page;
      if(b.dataset.position!==undefined)state.z2=+b.dataset.position;
      if(b.dataset.cell)[state.row,state.col]=b.dataset.cell.split('').map(Number);
      render();
    });
    get('#z2').oninput=e=>{state.z2=+e.target.value;render();};
    if(id==='exact')get('#iterations').onchange=e=>{state.iterations=+e.target.value;state.step=4;render();};
    render();
    return true;
  }
  return {mount};
})();
