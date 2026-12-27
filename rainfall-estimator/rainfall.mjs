import {stations, endpoints, observations, forecast, makeWindow, total, HOUR,
  floorHour, coefficients, attenuation, rainFromLoss} from './model.mjs';
import {apiStation, recentForecast} from './api.mjs?v=rh-1';
import {comparison} from './comparison.mjs?v=rh-1';
import {histogram, lossCurve} from './charts.mjs?v=c5-1';

const $ = id => document.getElementById(id);
const fmt = options => new Intl.DateTimeFormat('en-GB',{timeZone:'Europe/Stockholm',...options});
const format = {
  time:fmt({hour:'2-digit', minute:'2-digit'}),
  day:fmt({weekday:'short',day:'numeric',month:'short'}),
  short:fmt({weekday:'short'}),
  stamp:fmt({day:'numeric',month:'short',year:'numeric',hour:'2-digit',minute:'2-digit'}),
  detailed:fmt({day:'numeric',month:'short',hour:'2-digit',minute:'2-digit',timeZoneName:'short'})
};
const span = t => format.time.format(t)+'–'+format.time.format(t+HOUR);
const mm = v => v === null ? '—' : v > 0 && v < .05 ? '<0.1 mm' : v.toFixed(1)+' mm';
const number = v => v === null ? '—' : Number(v.toFixed(3)).toString();
const percent = v => v === null ? '—' : number(v)+'%';
const selectedStation = () => stations.find(s => s.id === Number($('station').value));

let weather = null;
let chart, rateAt, active = 24, chosen = 24, request;
let lastCheck = 0;
const cache = new Map();

function status(message) {
  $('status').textContent=message;
  $('status').hidden=!message;
}

async function getJSON(url, signal) {
  const response=await fetch(url,{signal, credentials:'omit',cache:'no-cache'});
  if (!response.ok) throw Error('HTTP '+response.status);
  return response.json();
}

// One request generation per station. A late reply cannot replace the next station's values.
async function update(force=false) {
  request?.abort();
  const controller = new AbortController();
  request=controller;
  const signal=controller.signal;
  const station=selectedStation();
  lastCheck=Date.now();
  $('refresh').disabled=true;
  $('refresh').setAttribute('aria-busy','true');
  $('use').disabled=true;
  $('download').disabled=true;
  status('Getting SMHI data for '+station.name+'…');
  if (weather?.station.id !== station.id) {
    $('previous').disabled=$('next').disabled=true;
    weather=null;
    chart=null;
    $('bars').replaceChildren();
    $('hourly').replaceChildren();
    for (const id of ['hour','tomorrow','past','selected-time','amount','detail']) $(id).textContent='—';
    $('clock').textContent='Stockholm time';
    $('observed').textContent='Observed precipitation';
    $('predicted').textContent='Estimated rain';
    $('freshness').textContent='';
    $('missing').hidden=true;
    $('amount-label').textContent='Estimated rain';
    $('detail-label').textContent='Precipitation chance';
  }
  $('history').href='api/history/'+station.id+'.json';
  $('history').textContent=station.name+' history (JSON)';
  $('archive-status').textContent='';
  let snapshot;
  try {
    const data=await getJSON('api/latest.json',AbortSignal.any([signal,AbortSignal.timeout(4500)]));
    if (request!==controller) return;
    snapshot=apiStation(data,station.id,Date.now());
    const when=format.stamp.format(Date.parse(data.generated_at_utc));
    $('archive-status').textContent='Last collection '+when+' (Stockholm time) · '+
      data.history_count.toLocaleString('en-GB')+' gauge readings across '+data.stations.length+' stations.'+
      (snapshot?'':' Checking SMHI directly because the collection is out of date.');
  } catch {
    if (request!==controller) return;
    $('archive-status').textContent='The hourly API is unavailable. Checking SMHI directly.';
  }
  // Between hourly runs, fill only the feeds that are behind. Refresh always checks both.
  const [obsURL,fcURL] = endpoints(station);
  const timeout=setTimeout(()=>controller.abort(),12000);
  const [obsResult,fcResult]=await Promise.allSettled([
    (force || !snapshot || snapshot.needGauge) && getJSON(obsURL,signal).then(data=>observations(data,station.id)),
    (force || !snapshot || snapshot.needForecast) && getJSON(fcURL,signal).then(forecast)
  ]);
  clearTimeout(timeout);
  if (request!==controller) return;
  const now=Date.now();
  const obs=[...(snapshot?.obs ?? []),...(obsResult.value || [])];
  const fc=[fcResult.value,snapshot?.fc].filter(f=>recentForecast(f,now))
    .sort((a,b)=>b.issued-a.issued)[0];
  let next=makeWindow(obs,fc ?? {issued:null,rows:[]},now);
  let warning='';
  let saved=false;
  const obsCount=total(next.rows.slice(0,24),'mm').count;
  const fcCount=total(next.rows.slice(24),'mm').count;
  if (!obsCount && !fcCount) {
    saved=true;
    try {
      const copy=cache.get(station.id) ?? (await getJSON('examples.json'))[station.id];
      next=makeWindow(copy.obs,copy,copy.asOf ?? copy.issued);
      warning='SMHI is unavailable or out of date. Showing a saved example for '+station.name+' from '+format.stamp.format(next.asOf)+' (Stockholm time).';
    } catch {
      next=makeWindow([],{issued:null,rows:[]},now);
      warning='No weather data available. Check the connection and refresh.';
    }
  } else if (!fcCount) {
    warning='Current forecast unavailable. Showing gauge readings only.';
  } else if (!obsCount) {
    warning='Gauge readings unavailable. Showing the SMHI forecast only.';
  } else {
    cache.set(station.id,{...fc,obs,asOf:now});
  }
  if (request!==controller) return;
  weather={...next,station,saved};
  status(warning);
  $('refresh').disabled=false;
  $('refresh').removeAttribute('aria-busy');
  showWeather();
}

function showWeather() {
  const {rows,pivot,issued,station}=weather;
  const past=total(rows.slice(0,24),'mm');
  const future=total(rows.slice(24),'rain');
  $('hour').textContent=mm(rows[24].rain);
  $('clock').textContent=span(pivot)+' · Stockholm time';
  $('tomorrow').textContent=mm(future.sum);
  $('past').textContent=mm(past.sum);
  $('predicted').textContent='Estimated rain'+(future.count<24?' · '+future.count+'/24 h':'');
  $('observed').textContent=past.count<24?'Precipitation · '+past.count+'/24 h':'Observed precipitation';
  $('missing').hidden=rows.every(r=>r.mm!==null);
  $('download').disabled=rows.every(r=>r.mm===null);
  $('freshness').textContent=issued ? 'Forecast issued '+format.stamp.format(issued)+' · Stockholm time' : 'Station '+station.name;
  $('hourly').replaceChildren();
  for (const r of rows) {
    const row=$('hourly').insertRow();
    for (const value of [format.detailed.format(r.start),r.measured?'Gauge':'Forecast',number(r.mm),
                          number(r.rain),percent(r.frozen),percent(r.chance),r.quality ?? '—']) {
      row.insertCell().textContent=value;
    }
  }
  selectHour(24);
  drawWeather();
}

function selectHour(index, preview=false) {
  if (!weather) return;
  active=Math.max(0,Math.min(index,47));
  if (!preview) chosen=active;
  const r=weather.rows[active];
  const target=weather.rows[Math.max(24,active)];
  $('use').disabled=$('refresh').disabled || target.rain===null;
  $('use').textContent=weather.saved?'Use saved forecast':(active>24?'Use selected forecast':'Use forecast');
  $('use').title=weather.station.name+' · '+format.detailed.format(target.start);
  const time=span(r.start)+' ('+format.short.format(r.start)+')';
  const mixed=!r.measured && r.mm>0 && r.mm!==r.rain;
  const label=r.measured?'Observed precipitation':mixed?'Total / rain':'Estimated rain';
  const value=r.measured?mm(r.mm):mixed?mm(r.mm)+' / '+mm(r.rain):mm(r.rain);
  const detailLabel=r.measured?'Gauge quality':'Precipitation chance';
  const detail=r.measured?(r.quality==='G'?'Approved':r.quality==='Y'?'Provisional':'Missing'):percent(r.chance);
  $('selected-time').textContent=time;
  $('amount-label').textContent=label;
  $('amount').textContent=value;
  $('detail-label').textContent=detailLabel;
  $('detail').textContent=detail;
  $('weather-plot').setAttribute('aria-valuenow',active);
  $('weather-plot').setAttribute('aria-valuetext',[format.detailed.format(r.start),label,value,detailLabel,detail].join(', '));
  $('previous').disabled=active===0;
  $('next').disabled=active===47;
  $('hourly').querySelector('[aria-current]')?.removeAttribute('aria-current');
  $('hourly').rows[active].setAttribute('aria-current','true');
  chart?.select(active);
}
function drawWeather() {
  if (weather && !$('weather-view').hidden) chart=histogram($('bars'),weather,active,format,weather.saved);
}

function download() {
  const {station,rows,issued,saved}=weather;
  const iso = t => new Date(t).toISOString();
  const lines=[['station_id','start_utc','end_utc','source','precipitation_mm','estimated_rain_mm','frozen_percent',
    'precipitation_chance_percent','quality','forecast_issued_utc','saved_example']];
  for (const r of rows) {
    lines.push([station.id,iso(r.start),iso(r.start+HOUR),r.measured?'SMHI gauge':'SMHI SNOW',
      r.mm,r.rain===null?'':Number(r.rain.toFixed(5)),r.frozen,r.chance,r.quality,
      !r.measured && issued ? iso(issued) : '',saved]);
  }
  const file=new Blob([lines.map(line=>line.join(',')).join('\r\n')+'\r\n'],{type:'text/csv;charset=utf-8'});
  const a=document.createElement('a');
  a.href=URL.createObjectURL(file);
  a.download='smhi-'+station.id+'-'+iso(weather.pivot).slice(0,13)+'Z.csv';
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),1000);
}

const model=()=>coefficients(Number($('carrier').value));
const input=id=>$(id).validity.valid && Number.isFinite($(id).valueAsNumber) ? $(id).valueAsNumber : null;
const loss=()=>attenuation(input('rate'),input('km'),model());
function inverse() {
  const v=rainFromLoss(input('loss'),input('km'),model());
  $('inverse-result').textContent=v===null?'—':(v>0 && v<.005 ? '<0.01' : v.toFixed(2))+' mm/h';
}
function radio() {
  const coeff=model();
  const value=loss();
  $('copy-loss').disabled=value===null;
  $('predicted-db').textContent=value===null?'—':(value>0 && value<.00005?'<0.0001':value.toFixed(4))+' dB';
  $('coefficients').textContent='At '+Number($('carrier').value)+' GHz, k = '+coeff.k.toPrecision(5)+' and α = '+coeff.alpha.toFixed(5)+'.';
  if (!$('radio-view').hidden) rateAt=lossCurve($('curve'),input('rate'),input('km'),coeff);
  inverse();
}
function editModel(message='') {
  $('experiment-message').textContent=loss()===null?'Use 0.01–100 km and 0–500 mm/h.':message;
  radio();
}
const lte=comparison(getJSON, format);
function switchView() {
  const view=location.hash==='#radio'?'radio':location.hash==='#comparison'?'lte':'weather';
  for (const id of ['weather','lte','radio']) {
    $(id+'-view').hidden=id!==view;
    if (id===view) $(id+'-link').setAttribute('aria-current','page');
    else $(id+'-link').removeAttribute('aria-current');
  }
  $('weather-tools').hidden=view==='lte';
  $('lte-tools').hidden=view!=='lte';
  if (view==='lte') lte.open();
  else if (view==='radio') radio();
  else drawWeather();
}

for (const s of stations) $('station').add(new Option(s.name,s.id));
$('station').addEventListener('change',()=>update());
$('refresh').addEventListener('click',()=>update(true));
$('previous').addEventListener('click',()=>selectHour(active-1));
$('next').addEventListener('click',()=>selectHour(active+1));
$('weather-plot').addEventListener('keydown',e=>{
  const i={ArrowLeft:active-1,ArrowRight:active+1,ArrowUp:active+1,ArrowDown:active-1,Home:0,End:47}[e.key];
  if (i!==undefined) {e.preventDefault();selectHour(i);}
});
function inspect(e,preview=false) {
  if (!chart) return;
  const index=chart.indexAt(e.clientX-$('bars').getBoundingClientRect().left);
  if (index!==active || !preview) selectHour(index,preview);
}
// Hover previews a reading. Keep the chosen hour as the pointer moves to the radio tab.
$('bars').addEventListener('pointermove',e=>{if(e.pointerType==='mouse') inspect(e,true);});
$('bars').addEventListener('pointerleave',()=>{if (active!==chosen) selectHour(chosen);});
$('bars').addEventListener('click',e=>inspect(e));
$('download').addEventListener('click',download);
for (const id of ['km','rate','carrier']) $(id).addEventListener('input',()=>editModel());
$('use').addEventListener('click',()=>{
  const r=weather.rows[Math.max(24, active)];
  $('rate').value=Number(r.rain.toFixed(5));
  editModel((weather.saved?'Saved example · ':'')+weather.station.name+' · '+format.stamp.format(r.start)+' · Stockholm time');
});
$('reset').addEventListener('click',()=>{
  $('rate').value=25;
  $('km').value=1;
  $('carrier').value='2.6674';
  $('loss').value='';
  editModel();
});
$('curve').addEventListener('click',e=>{
  if (!rateAt) return;
  $('rate').value=rateAt(e.clientX-$('curve').getBoundingClientRect().left);
  editModel();
});
$('loss').addEventListener('input',inverse);
$('copy-loss').addEventListener('click',()=>{
  $('loss').value=Number(loss().toPrecision(10));
  inverse();
});
window.addEventListener('hashchange',switchView);
window.addEventListener('resize',()=>{drawWeather();radio();});
function checkTime() {
  if (document.hidden || $('refresh').disabled) return;
  const age=Date.now()-lastCheck;
  if (age>=15*60000 || floorHour(Date.now())!==floorHour(lastCheck)) update();
}
setInterval(checkTime,60000);
document.addEventListener('visibilitychange',checkTime);
switchView();
update();
