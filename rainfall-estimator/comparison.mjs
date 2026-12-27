import {unpackSnapshot,joinHours,windowRows,coverage,csv,names,freq,values} from './comparison-data.mjs?v=lte2';
import {drawComparison} from './comparison-chart.mjs?v=lte2';

const $=id=>document.getElementById('lte-'+id);
const number=n=>n.toLocaleString('en-GB');
const mm=row=>row.mm===null?(row.pending?'Gauge pending':'Gauge unavailable'):row.mm.toFixed(1)+' mm';
const units=(n,unit)=>n.toFixed(2).replace('-','−')+' '+unit;
const singular=(n,word)=>number(n)+' '+word+(n===1?'':'s');

export function comparison(getJSON, format) {
  let all=[], rows=[], active=0, pinned=0, plot, limit=96, lastCheck=0;
  let indices=[], previousRow=null, feeds;
  const last=(array,test=()=>true)=>{
    for (let i=array.length-1;i>=0;i--) if (test(array[i])) return array[i];
  };
  const point=r=>values(r,$('c5').value,$('rx').value);
  const title=r=>format.detailed.format(r.start)+(r.partial?' · Partial':'');
  const at=i=>rows[i]?.start;
  function jump(direction) {
    return direction<0?last(indices,i=>i<active):indices.find(i=>i>active);
  }
  function select(index,preview=false) {
    if (!rows.length) return;
    if (!preview) pinned=index;
    active=index;
    const r=rows[index];
    $('time').textContent=title(r);
    $('mm').textContent=mm(r);
    const parts=[];
    for (const s of r.signals) {
      const {signal,unit}=point(s);
      if (signal!==null) parts.push(freq(s)+'  '+units(signal,unit).replace(' ',' '));
    }
    $('signal').textContent=parts.join('   ·   ') || (r.signals.length?'No reading on this path':'No LTE recording');
    $('plot').setAttribute('aria-valuenow',index);
    $('plot').setAttribute('aria-valuetext',[title(r),mm(r),$('signal').textContent].join(', '));
    $('prev').disabled=jump(-1)===undefined;
    $('next').disabled=jump(1)===undefined;
    if (previousRow!==index) {
      for (const tr of $('rows').querySelectorAll('[aria-current]')) tr.removeAttribute('aria-current');
      for (const tr of $('rows').querySelectorAll('[data-hour="'+index+'"]')) tr.setAttribute('aria-current','true');
      previousRow=index;
    }
    plot?.select(index);
  }

  function table() {
    $('rows').replaceChildren();previousRow=null;
    for (const i of indices.slice(-limit).reverse()) {
      const r=rows[i];
      for (const s of r.signals) {
        const tr=$('rows').insertRow();
        tr.dataset.hour=i;
        const link=document.createElement('button');
        link.type='button';link.className='link';link.textContent=title(r);
        link.addEventListener('click',()=>{
          select(i);
          $('plot').focus({preventScroll:true});
          $('plot').scrollIntoView({block:'center'});
        });
        tr.insertCell().append(link);
        const {signal,unit,count}=point(s);
        const name=names[s.kind]+(s.kind==='modem'?' RX'+$('rx').value:'');
        for (const value of [mm(r),name,freq(s),signal===null?'—':units(signal,unit),
            signal===null?'—':number(count)]) tr.insertCell().textContent=value;
      }
    }
    $('more').hidden=indices.length<=limit;
    if (!indices.length) $('rows').insertRow().insertCell().textContent='No LTE hours in this period.';
  }

  function draw() {
    if ($('view').hidden || !rows.length) return;
    plot=drawComparison($('chart'),rows,$('c5').value,$('rx').value);
    select(pinned);
  }

  function render(reset=false) {
    const before=at(pinned), follow=before===at(indices[indices.length-1]);
    const carrier=$('carrier').value;
    const displayed=carrier==='all'?all:all.map(r=>({...r,signals:r.signals.filter(s=>String(s.mhz)===carrier)}));
    rows=windowRows(displayed,$('period').value);
    if (!rows.length) {
      $('data').hidden=true;
      $('status').textContent='No measurements in this period. Try All history.';
      return;
    }
    $('data').hidden=false;
    $('period').hidden=false;
    const counts=coverage(rows);
    indices=rows.flatMap((r,i)=>r.signals.length?[i]:[]);
    const prior=rows.findIndex(r=>r.start===before);
    pinned=!reset && !follow && prior>=0?prior:(indices[indices.length-1]??rows.length-1);
    $('plot').setAttribute('aria-valuemax',rows.length-1);
    const waiting=counts.recorded-counts.matched;
    $('coverage').textContent=[singular(counts.recorded,'LTE hour'),
      number(counts.matched)+' matched to the gauge',number(counts.wet)+' with precipitation',
      waiting?number(waiting)+' without a gauge reading':''].filter(Boolean).join('   ·   ');
    const gauge=last(all,r=>r.mm!==null), latest=last(displayed,r=>r.signals.length);
    $('latest').textContent='Latest LTE hour '+(latest?format.stamp.format(latest.start):'—')+
      ' · Latest gauge hour '+(gauge?format.stamp.format(gauge.start):'—')+' · Stockholm time';
    const note=counts.matched===0?'No hours in this view have both measurements.':
      counts.wet===0?'The gauge recorded 0 mm in every matched hour. A wet–dry comparison needs recordings during precipitation.':
      'Each matched hour uses the gauge total and the median signal per carrier. A change in level alone cannot establish rain loss.';
    $('note').textContent=note;
    table();draw();
    $('fallback').hidden=true;
  }

  function show(next) {
    const nextRows=joinHours(next.gauge,next.lte);
    if (!nextRows.some(r=>r.signals.length) || !nextRows.some(r=>r.mm!==null)) {
      throw Error('Incomplete comparison');
    }
    const old=$('carrier').value;
    const channels=new Set(nextRows.flatMap(r=>r.signals.map(s=>s.mhz)));
    $('carrier').replaceChildren(new Option('All carriers','all'));
    for (const mhz of [...channels].sort((a,b)=>(a??Infinity)-(b??Infinity))) {
      $('carrier').add(new Option(freq({mhz}),String(mhz)));
    }
    if ([...channels].some(mhz=>String(mhz)===old)) $('carrier').value=old;
    all=nextRows;
    render();
    feeds=next;
  }

  function saved() {
    try {
      show(unpackSnapshot(JSON.parse($('snapshot').textContent)));
    } catch {
      $('data').hidden=true;
      $('fallback').hidden=false;
    }
  }

  async function load() {
    if ($('refresh').disabled) return;
    if (!feeds) saved();
    lastCheck=Date.now();
    $('refresh').disabled=true;
    if (!feeds) $('status').textContent='Loading hourly observations…';
    const progress=setTimeout(()=>{$('status').textContent='Checking for new observations…';},700);
    const controller=new AbortController();
    const timeout=setTimeout(()=>controller.abort(),12000);
    try {
      // Keep the last known data for either feed independently, including on
      // the first visit. A delayed or unreachable source must not blank the tab.
      const [gauge,lte]=await Promise.allSettled(['api/history/71420.json','api/lte.json']
        .map(url=>getJSON(url,controller.signal)));
      const missing=[];
      const next={};
      for (const [key,res] of Object.entries({gauge,lte})) {
        if (res.status==='fulfilled') next[key]=res.value;
        else {
          next[key]=feeds?.[key];
          missing.push(key==='lte'?'LTE':'SMHI');
        }
      }
      show(next);
      $('status').textContent=missing.length?'Showing saved '+missing.join(' and ')+
        ' readings. Use Refresh to check again.':'';
    } catch {
      if (!feeds) {
        $('data').hidden=true;
        $('fallback').hidden=false;
      }
      $('status').textContent='Showing the saved comparison. Use Refresh to check for new observations.';
    } finally {
      clearTimeout(progress);
      clearTimeout(timeout);
      $('refresh').disabled=false;
    }
  }

  $('refresh').addEventListener('click',load);
  for (const id of ['period','carrier']) $(id).addEventListener('change',()=>{limit=96;render(true);});
  for (const id of ['c5','rx']) $(id).addEventListener('change',()=>{table();draw();});
  $('more').addEventListener('click',()=>{limit+=96;table();select(pinned);});
  for (const [id,direction] of [['prev',-1],['next',1]]) {
    $(id).addEventListener('click',()=>select(jump(direction)??pinned));
  }
  $('plot').addEventListener('keydown',e=>{
    const i={ArrowLeft:active-1,ArrowRight:active+1,ArrowUp:active+1,ArrowDown:active-1,
      PageUp:jump(-1)??0,PageDown:jump(1)??rows.length-1,Home:0,End:rows.length-1}[e.key];
    if (i!==undefined) {e.preventDefault();select(Math.max(0,Math.min(rows.length-1,i)));}
  });
  const inspect=(e,preview)=>{
    if (!plot) return;
    const i=plot.indexAt(e.clientX-$('chart').getBoundingClientRect().left);
    if (!preview || i!==active) select(i,preview);
  };
  $('chart').addEventListener('click',e=>inspect(e,false));
  $('chart').addEventListener('pointermove',e=>{if(e.pointerType==='mouse') inspect(e,true);});
  $('chart').addEventListener('pointerleave',()=>select(pinned));
  $('download').addEventListener('click',()=>{
    const a=document.createElement('a');
    a.href=URL.createObjectURL(new Blob([csv(all)],{type:'text/csv;charset=utf-8'}));
    a.download='goteborg-precipitation-lte.csv';a.click();
    setTimeout(()=>URL.revokeObjectURL(a.href),1000);
  });
  const due=()=>Date.now()-lastCheck>=10*60000;
  window.addEventListener('resize',draw);
  if (typeof ResizeObserver==='function') new ResizeObserver(draw).observe($('chart'));
  setInterval(()=>{if (!$('view').hidden && !document.hidden && due()) load();},60000);
  return {open(){if (all.length) draw();if (!feeds || due()) load();}};
}
