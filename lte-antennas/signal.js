'use strict';

// The archive has four receive chains per metric. Android's live reading has
// one value per metric, with no antenna assignment. Never mix the two sources.
function createSignalView() {
  const names = ['RSRP','RSRQ','RSSI','RSSNR'];
  const units = ['dBm','dB','dBm','dB'];
  const captions = ['Reference signal received power', 'Reference signal received quality',
    'Received signal strength', 'Reference signal-to-noise ratio'];
  const carriers = [2585.2,2605];
  const samples = [[],[]];
  const history = [];
  const visible = [true,true,true,true];
  const svg = $('trend');
  let saved = true, carrier = 0, metric = 0, selected = 8, positions = [], archiveError = false;
  let channelKey = null, lastReport = null;
  const levels = palette.map((_, i) => {
    const b = document.createElement('button');
    b.innerHTML = '<span class="rx-name"><svg aria-hidden="true" viewBox="0 0 12 12"><g stroke="none">' +
      marks[i] + '</g></svg><span></span><svg aria-hidden="true"><use href="#eye"/></svg></span>' +
      '<span class="value"><strong>—</strong><small></small></span>';
    $('levels').append(b);
    b.onclick = () => {
      if (saved) {
        visible[i] = !visible[i];
        if (!visible.some(Boolean)) visible.fill(true);
      } else metric = i;
      renderValues();
    };
    return b;
  });

  async function loadArchive() {
    try {
      const r = await fetch('example.csv', {credentials:'omit'});
      if (!r.ok) throw Error();
      const lines = (await r.text()).trim().split(/\r?\n/);
      const header = ['elapsed_ms','frequency_MHz'];
      for (const suffix of ['rsrp_dBm','rsrq_dB','rssi_dBm','sinr_dB']) {
        for (let i=0; i<4; i++) header.push('rx'+i+'_'+suffix);
      }
      if (lines.shift() !== header.join(',') || lines.length !== 36) throw Error();
      for (const line of lines) {
        const fields = line.split(',');
        const [t,mhz,...v] = fields.map(Number);
        const series = samples[carriers.indexOf(mhz)];
        if (!series || fields.some(f => !f || !Number.isFinite(Number(f))) || v.length !== 16 ||
            t<0 || t>192.5 || (series.length && t <= series.at(-1).t)) throw Error();
        series.push({t,v});
      }
      if (samples.some(s => s.length !== 18)) throw Error();
    } catch {
      archiveError = true;
      samples.forEach(s => s.length = 0);
    }
    if (saved) renderValues();
  }

  function renderValues() {
    const rows = saved ? samples[carrier] : history;
    const row = saved ? rows[selected] : lastReport;
    levels.forEach((b,i) => {
      const active = saved ? visible[i] : i === metric;
      b.setAttribute('aria-pressed',String(active));
      b.querySelector('g').setAttribute('fill',palette[i]);
      b.querySelector('.rx-name span').textContent = saved ? 'RX'+i : names[i];
      b.querySelector('svg:last-child').toggleAttribute('hidden',!saved);
      b.querySelector('use').setAttribute('href',visible[i] ? '#eye' : '#off');
      const value = row?.v[saved ? metric*4+i : i];
      b.querySelector('strong').textContent = format(value, saved ? 1 : 0);
      b.querySelector('small').textContent = value == null ? '' : units[saved ? metric : i];
    });
    const control = (id,index) => [...$(id).children].forEach((b,i) =>
      b.setAttribute('aria-pressed',String(i===index)));
    control('powerMetrics',metric);
    control('carriers',carrier);
    $('signalFigure').hidden = !rows.length;
    $('timeline').hidden = !saved || !row;
    if (saved) {
      $('signalNotice').hidden = !!row;
      text('signalNotice',archiveError ? 'The saved reports could not be loaded.' : 'Loading the saved measurements…');
      $('report').value = selected;
      $('previousReport').disabled = selected === 0;
      $('nextReport').disabled = selected === rows.length-1;
      text('counter','Report '+(selected+1)+' / 18');
      if (row) $('report').setAttribute('aria-valuetext','Report '+(selected+1)+', '+row.t+' milliseconds');
    }
    const label = saved && metric===3 ? 'Signal-to-interference-plus-noise ratio' : captions[metric];
    text('signalCaption', label+' ('+units[metric]+') · '+(saved ? 'Elapsed time (ms)' : 'Seconds ago'));
    drawTrend();
  }

  function drawTrend() {
    const w=svg.clientWidth, h=svg.clientHeight;
    if (!w || !h) return;
    const rows = saved ? samples[carrier] : history;
    if (!rows.length) return;
    const traces = saved ? visible.map((on,i)=>on ? rows.map(r=>r.v[4*metric+i]) : [])
      : [rows.map(r=>r.v[metric])];
    const numbers = traces.flat().filter(Number.isFinite);
    if (!numbers.length) {
      svg.innerHTML = '<text x="50%" y="50%" text-anchor="middle">No reading for this metric</text>';
      return;
    }
    const left=w<600 ? 42 : 62, right=w-(w<600 ? 24 : 34), top=saved ? 37 : 12, bottom=h-29;
    const min=Math.min(...numbers), max=Math.max(...numbers);
    const step=[.5,1,2,5,10,20,50,100].find(s=>s>=(max-min)/5 && (saved || s>=1)) || 100;
    const lo=Math.floor(min/step)*step-step, hi=Math.ceil(max/step)*step+step;
    const high=hi-lo < 4*step ? hi+step : hi, low=hi-lo < 4*step ? lo-step : lo;
    const end=saved ? rows.at(-1).t : performance.now()/1000;
    const range=saved ? end : Math.min(60, Math.max(10, Math.ceil((end-rows[0].t)/10)*10));
    const x=t=>left+(right-left)*(1-(end-t)/range);
    const y=v=>top+(bottom-top)*(high-v)/(high-low);
    positions=rows.map(r=>x(r.t));
    const out=[];
    for (let v=low; v<=high; v+=step) {
      out.push(`<path d="M${left} ${y(v)}H${right}" stroke="#c6d6e8" stroke-dasharray="6 4"/>
        <text x="${left-7}" y="${y(v)+4}" text-anchor="end">${v}</text>`);
    }
    out.push(`<path d="M${left} ${top}V${bottom}H${right}" fill="none" stroke="#516783"/>`);
    const ticks=saved ? [0,25,50,75,100,125,150,175,192.5] : [1,.75,.5,.25,0].map(v=>v*range);
    let last=-Infinity;
    for (const tick of ticks) {
      const xx=x(saved ? tick : end-tick);
      const gap=w<600 ? 49 : 62;
      if (xx-last<gap || (xx!==right && right-xx<gap)) continue;
      out.push(`<text x="${xx}" y="${bottom+22}" text-anchor="middle">${tick}</text>`);
      last=xx;
    }
    if (saved) {
      const xx=positions[selected], label=Math.max(50,Math.min(xx,w-50));
      out.push(`<path d="M${xx} 28V${bottom}" stroke="#081e40" stroke-dasharray="5 4"/>
        <rect x="${label-46}" y="0" width="92" height="26" fill="#052753" rx="4"/>
        <text x="${label}" y="18" fill="#fff" text-anchor="middle">${rows[selected].t} ms</text>`);
    }
    traces.forEach((trace,index) => {
      if (!trace.length) return;
      const color=palette[saved ? index : metric];
      let path='', dots='';
      trace.forEach((v,i)=>{
        if (!Number.isFinite(v)) return;
        const link=i>0 && Number.isFinite(trace[i-1]) && (saved || rows[i].t-rows[i-1].t<12);
        path+=(link?'L':'M')+positions[i]+' '+y(v);
        const focus=i===(saved ? selected : rows.length-1);
        const size=focus ? 1 : (saved ? .63 : .42);
        dots+=`<g transform="translate(${positions[i]} ${y(v)}) scale(${size}) translate(-6 -6)" fill="${focus ? color : 'white'}" stroke-width="${1.45/size}">${marks[saved ? index : metric]}</g>`;
      });
      out.push(`<g stroke="${color}"><path d="${path}" fill="none" stroke-width="2"/>${dots}</g>`);
    });
    svg.innerHTML=out.join('');
  }

  function move(i) {
    selected = Math.min(17,Math.max(0,i));
    renderValues();
  }
  function inspect(e) {
    if (!saved || !positions.length) return;
    const target=e.clientX-svg.getBoundingClientRect().left;
    const i=positions.reduce((best,p,j)=>Math.abs(p-target)<Math.abs(positions[best]-target)?j:best,0);
    if (i!==selected) move(i);
  }
  svg.onpointerdown=inspect;
  svg.onpointermove=e=>{if(e.pointerType==='mouse' || e.buttons) inspect(e);};
  $('report').oninput=e=>move(Number(e.target.value));
  $('previousReport').onclick=()=>move(selected-1);
  $('nextReport').onclick=()=>move(selected+1);
  [...$('carriers').children].forEach((b,i)=>b.onclick=()=>{carrier=i;renderValues();});
  [...$('powerMetrics').children].forEach((b,i)=>b.onclick=()=>{metric=i;renderValues();});
  new ResizeObserver(drawTrend).observe(svg);

  function clear(message) {
    history.length=0;
    positions=[];
    channelKey=null;
    lastReport=null;
    svg.replaceChildren();
    text('carrierInfo','Phone-level LTE signal');
    text('readTime','');
    text('signalNotice',message);
    $('signalNotice').hidden=false;
    renderValues();
  }
  function enter(archive) {
    saved=archive;
    metric=0;
    $('savedTools').hidden=$('savedInfo').hidden=!saved;
    $('phoneTools').hidden=$('phoneInfo').hidden=saved;
    $('levels').classList.toggle('phone',!saved);
    svg.classList.toggle('saved',saved);
    clear('Choose Connect live to read this phone’s current LTE signal.');
    if (saved && !samples[0].length && !archiveError) loadArchive();
  }
  function receive(data) {
    const values=names.map(n=>data.values?.[n.toLowerCase()] ?? null);
    if (!values.some(Number.isFinite) || !values.every(v=>v===null || (Number.isFinite(v) && Math.abs(v)<=200))) {
      throw Error('Invalid signal summary');
    }
    const channel=Number.isSafeInteger(data.channel)?data.channel:null;
    const width=Number.isFinite(data.bandwidth)?data.bandwidth:null;
    const registered=data.source==='registered' && Number.isFinite(data.ageMs) && data.ageMs>=0;
    const age=registered ? data.ageMs/1000 : null;
    const key=[registered,channel,width].join('/');
    if (key!==channelKey) {
      history.length=0;
      lastReport=null;
    }
    channelKey=key;
    const now=performance.now()/1000;
    // Polls are more frequent than phone reports. Only a new modem timestamp
    // (or a changed untimed summary) gets a new point.
    const seq=registered ? data.seq : values.join(',');
    if (!lastReport || seq!==lastReport.seq) {
      lastReport={t:now-(age ?? 0),v:values,seq};
      if (registered) history.push(lastReport);
    }
    while (history.length && (now-history[0].t>60 || history.length>70)) history.shift();
    text('carrierInfo',[registered?'Registered LTE cell':'Android LTE summary',
      channel===null?'':'Channel '+channel,width?width+' MHz bandwidth':''].filter(Boolean).join(' · '));
    const old=!registered || age>=15;
    text('readTime',registered ? 'Report age · '+(age<60 ? age.toFixed(1)+' s' : Math.floor(age/60)+' min')
      : 'Report age unknown');
    $('signalNotice').hidden=!old;
    text('signalNotice',!old ? '' : (registered ? 'Showing the last report. ' : 'Android supplied no measurement time. ') +
      'Keep Phone information open with the cell info refresh rate set to Min 5s for new reports.');
    text('phoneInfo',registered ? 'Each point is a separate LTE report for the phone. A dash means the metric was missing from that report. The chart keeps the last minute.'
      : 'The phone supplied a cached signal summary. Only timestamped reports appear on the graph.');
    renderValues();
    return !old;
  }
  return {enter,clear,receive};
}
