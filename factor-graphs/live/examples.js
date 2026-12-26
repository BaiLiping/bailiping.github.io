// The walkthroughs are views of the same factor tables and messages.
window.Examples = (() => {
  const BP = window.FactorBP, G = window.FactorGraph, R = String.raw;
  const fmt = n => String(+n.toFixed(6));
  const pct = n => (100*n).toFixed(1)+'%';
  const bulb = on => `<svg class="bulb" aria-hidden="true" viewBox="0 0 64 72" fill="none" stroke="${on?'#2f6b4f':'#66756e'}" stroke-width="3" stroke-linecap="round">
    ${on?'<path d="M32 2v5M9 10l5 5M55 10l-5 5M2 32h6M56 32h6"/>':''}
    <path d="M24 52v-3c0-6-10-8-10-20a18 18 0 0 1 36 0c0 12-10 14-10 20v3z" fill="${on?'#ffdc83':'#f1f3f1'}"/>
    <path d="M24 58h16M26 64h12M30 69h4M32 52V36m-6-6 6 6 6-6"/></svg>`;
  function lamp({step, reading}, model, M) {
    const {cells,weights,total,probabilities} = BP.lampTable(reading);
    const [off,on] = weights;
    const rows = BP.tables.D.map((row,i)=>`<tr class="${step===i+2?'highlight':''}">
      <th scope="row">${bulb(i)}Lamp ${i?'on':'off'}</th>
      ${row.map((n,j)=>`<td class="${cells[i][j]?'':'excluded'}"><div class="dots">${'<i></i>'.repeat(n)}</div>${n}</td>`).join('')}
      <td class="total">${step>=i+2?weights[i]:'?'}</td></tr>`).join('');
    const limited=reading!=='unknown';
    const sum = i => M(`${limited?weights[i]:cells[i].join('+')+'='+weights[i]}`);
    const titles=['Read the table','Count the off row','Count the on row','Divide by the total'];
    const headline= [`${total} matching snapshots`,`${off} with the lamp off`,`${on} with the lamp on`,`${pct(probabilities[1])} chance of “on”`][step-1];
    const copy = [
      limited?`Keep only the column where the sensor reads “${reading==='1'?'on':'off'}”. The other column drops out.`:'Each dot is one snapshot. The sensor can disagree with the lamp. One dot in the top right shows a false alarm.',
      limited?'Count the matching snapshots in the top row. Ignore the crossed-out column.':'The top row includes three correct readings and one false alarm. Add them because either reading is possible.',
      'Read the bottom row the same way. The two row totals give one weight for each lamp state, in the order [off, on].',
      'Divide the on count by the total kept. A known reading changes which snapshots count.'
    ][step-1];
    const formula = [limited?M(`x_4=${reading}`):'One dot per snapshot',sum(0),sum(1)+' &nbsp; → &nbsp; '+M(`[${off},${on}]`),
      M(R`\frac{${on}}{${off}+${on}}=\frac{${on}}{${total}}${reading==='0'?'=':R`\approx`} ${probabilities[1].toFixed(4)}`)][step-1];
    return `<div class="example-grid">
      <section><div class="kicker">Seven snapshots of one lamp</div>
      <table class="lamp-table" aria-label="Snapshot counts"><thead><tr><th>Lamp state</th><th>Sensor off</th><th>Sensor on</th><th>Kept</th></tr></thead><tbody>${rows}</tbody></table>
      <div class="reading" role="group" aria-label="Sensor reading"><b>Sensor reading</b>${['Unknown','Off','On'].map((s,i)=>`<button data-reading="${['unknown','0','1'][i]}" aria-pressed="${reading===['unknown','0','1'][i]}">${s}</button>`).join('')}</div>
      </section>
      <aside class="guide"><div class="kicker">${titles[step-1]}</div><h2>${headline}</h2><p>${copy}</p>
      <div class="formula" id="lamp-result">${formula}</div>
      ${step===4?`<div class="share" aria-label="${pct(probabilities[1])} on"><span style="width:${100*probabilities[0]}%">Off · ${pct(probabilities[0])}</span><span>On · ${pct(probabilities[1])}</span></div>`:''}
      <p class="hint">${step===4?'Which reading makes “on” most likely?':'This experiment uses the lamp and sensor D alone.'}</p></aside></div>`;
  }

  function factor({step,output,q},model,M) {
    const m=model.messages['C>x3'], terms=m.terms[output], done=step===5;
    const through=Math.min(4,step);
    const sum=terms.slice(0,through).reduce((s,t)=>s+t.weight,0);
    const rows=terms.map(({assignment:x,incoming:[a,b],factorValue:c,weight},i)=>
      `<tr class="${i+1===step?'highlight':i>=step?'waiting-row':''}">
        <td><button data-pair="${i+1}" aria-pressed="${step===i+1}" aria-label="Inspect input ${x.x1}, ${x.x2}">${x.x1}${x.x2}</button></td>
        <td>${fmt(a)}</td><td>${fmt(b)}</td><td>${fmt(c)}</td><td class="term">${i<through?fmt(weight):'—'}</td>
        <td><div class="contribution">${i<through?`<div style="width:${100*weight}%"></div>`:''}</div></td>
      </tr>`).join('');
    const row=terms[through-1], x=row.assignment, differs=x.x1!==x.x2;
    const agrees=Number(differs)===output;
    const explain=q===.5?'Every switch pair now assigns weight 0.5 to each lamp state.':
      `The switches ${differs?'differ':'match'}, so XOR gives ${Number(differs)}. The lamp state ${agrees?'agrees':'disagrees'}, giving this row a factor weight of ${M(`${agrees?'q':'1-q'}=${fmt(row.factorValue)}`)}.`;
    const bars = [0,1].map(i=>`<div class="output-row">${M(`x_3=${i}`)}<div class="belief-track"><div class="belief-fill" style="width:${100*m.values[i]}%"></div></div><b>${fmt(m.values[i])}</b></div>`).join('');
    return `<div class="example-grid">
      <section><div class="reading"><b>Hold the lamp state fixed</b>${[0,1].map(i=>`<button data-output="${i}" aria-pressed="${output===i}">${i?'On (1)':'Off (0)'}</button>`).join('')}</div>
      <table class="factor-table"><thead><tr><th>Switches</th><th>${M('f_A')}</th><th>${M('f_B')}</th><th>${M('f_C')}</th><th>Product</th><th>Row weight</th></tr></thead>
      <tbody id="terms">${rows}</tbody><tfoot id="term-sum"><tr><td colspan="4">${done?'Message entry for '+(output?'on':'off'):'Running sum · '+through+' of 4 pairs'}</td>
      <td class="term">${fmt(sum)}</td><td></td></tr></tfoot></table></section>
      <aside class="guide"><div class="kicker">${done?'Two entries · one message':'Multiply row '+step}</div>
        <h2>${done?'Add all four products':`Settings ${x.x1} and ${x.x2}${differs?' differ':' match'}`}</h2>
        ${done?`<div class="factor-bars" id="factor-bars">${bars}</div><p>Each lamp state has its own sum. Switch between Off and On to see which rows change.</p>
         <p class="hint">${q===.5?'Equal weights give a uniform message.':'Set XOR agreement to 0.50. Both entries become 0.5.'} The sensors can still favor one lamp state.</p>`:
         `<p>${explain}</p><div class="formula">${M(R`${fmt(row.incoming[0])}\times ${fmt(row.incoming[1])}\times ${fmt(row.factorValue)}=${fmt(row.weight)}`)}</div>
         <p class="hint">${step===4?'All four pairs now have a product. Advance to compare the two lamp states.':'The running sum includes this row and all earlier rows.'}</p>`}
      </aside></div>`;
  }
  function enumeration(model,M,setting) {
    const row = model.exact.rows[parseInt(setting,2)];
    const conditional=model.p.conditional;
    // Keep repeating decimals as exact sensor ratios in the selected product.
    const factors=row.factors.map((value,i)=>{
      if(!conditional||i<3)return fmt(value);
      const table=BP.tables[i===3?'D':'E'][row.x.x3];
      return R`\frac{${table[i===3?row.x.x4:row.x.x5]}}{${table[0]+table[1]}}`;
    });
    const sign=Math.abs(+fmt(row.weight)-row.weight)>1e-12?R`\approx`:'=';
    const block=i=>{
      const rows=model.exact.rows.filter(r=>r.x.x3===i);
      return `<div class="case-block"><b>Lamp ${i?'on':'off'} · 16 settings · total ${fmt(model.exact.raw.x3[i])}</b>
      <div class="cases">${rows.map(r=>{
        const bits=BP.variables.map(v=>r.x[v]).join('');
        return `<button data-setting="${bits}" aria-pressed="${bits===setting}" aria-label="Setting ${bits}, weight ${fmt(r.weight)}">${fmt(r.weight)}</button>`;
      }).join('')}</div></div>`;
    };
    return `<div class="example-grid"><section>${block(0)}${block(1)}</section>
      <aside class="guide case-guide"><div class="kicker">Direct check · 32 settings</div>
      <h2>Trace one weight</h2>
      <p>Choose a weight to see the switches, lamp and sensors.${conditional?' Cells are rounded.':''}</p>
      <div id="case-detail" aria-live="polite">
        ${M(R`(x_1,x_2,x_3,x_4,x_5)=(${setting.split('').join(',')})`)}
        <div class="formula">${M(R`${factors.join(R`\times`)}${sign}${fmt(row.weight)}`)}</div>
      </div>
      <p>The totals match the message products. The on share is ${M(R`${fmt(model.exact.raw.x3[1])}/${fmt(model.exact.z)}\approx ${pct(model.exact.beliefs.x3[1]).replace('%',R`\%`)}`)}.</p>
      </aside></div>`;
  }
  function combine({step,setting},model,M) {
    if(step===5)return enumeration(model,M,setting);
    const progress=BP.combine(model), active=progress[Math.min(step,3)-1];
    const {weights:[off,on],probabilities:[p0,p1]}=active;
    const partial=step<3;
    const names=['Sensor D','Sensor E','The switches'];
    const conditional=model.p.conditional;
    const titles=['Sum each row of D','Multiply matching entries','Include the switches','Find the lamp-on share'];
    const stories=conditional?[
      'Divide each sensor row by its sum. It now gives reading probabilities for a fixed lamp state.',
      'Sensor E also sends two ones. With both readings unknown, neither conditional table favors a lamp state.',
      'Each switch entry is multiplied by one. The lamp now has exactly the switch branch’s weights.',
      'Each sensor sends [1, 1]. Only the switch branch affects the lamp probability.',
    ]:[
      'Use the seven counts as weights. Sensor D favors off because its first row has the larger sum.',
      'Sensor E favors on. Multiply 4 by 3 for off and 3 by 5 for on.',
      'Multiply by each switch entry. The three branches now account for all five factors.',
      'The sensor rows have unequal sums. Together they tilt the lamp toward on.',
    ];
    const detail=step===1?(conditional?R`\left[\frac34+\frac14,\;\frac13+\frac23\right]=[1,\;1]`:R`[3+1,\;1+2]=[4,\;3]`):step<=3?
      R`\begin{aligned}${fmt(active.before[0])}\times ${fmt(active.message[0])}&=${fmt(off)}\\${fmt(active.before[1])}\times ${fmt(active.message[1])}&=${fmt(on)}\end{aligned}`:
      R`\frac{${fmt(on)}}{${fmt(off)}+${fmt(on)}}${conditional?'=':R`\approx`} ${fmt(p1)}`;
    const scene=`<div class="graph-zone">${G.svg(model,3,'',M,{branches:progress.slice(0,step).map(a=>a.from)})}</div>
      <table class="branch-table"><thead><tr><th>Branch</th><th>Lamp off</th><th>Lamp on</th></tr></thead>
      <tbody>${progress.map((r,i)=>`<tr class="${step===i+1?'highlight':''}"><td>${names[i]}</td>${r.message.map(v=>`<td>${i<step?fmt(v):'—'}</td>`).join('')}</tr>`).join('')}</tbody>
      <tfoot><tr><th>Product</th><td>${fmt(off)}</td><td>${fmt(on)}</td></tr></tfoot></table>`;
    return `<div class="example-grid">
      <section>${scene}</section><aside class="guide">
      <div class="kicker">${partial?'Partial product · '+step+' of 3 branches':'All three branches'}</div>
      <h2>${titles[step-1]}</h2><p>${stories[step-1]}</p>
      <div class="formula">${M(detail)}</div>
      ${step>=4?`<div class="share" id="lamp-probability"><span style="width:${100*p0}%">Off · ${pct(p0)}</span><span>On · ${pct(p1)}</span></div><p class="hint">${conditional?'Switch back to Joint weights to restore the original model.':'Try Conditional rows. Which two messages change?'}</p>`:
        `<p class="hint">${partial?'The result still depends on the remaining branches.':'The larger weight favors “on.” How much of the total does it represent?'}</p>`}
      </aside></div>`;
  }
  return {lamp,factor,combine};
})();
