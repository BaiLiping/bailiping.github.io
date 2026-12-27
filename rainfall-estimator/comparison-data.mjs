import {HOUR} from './model.mjs';

const dayKey=new Intl.DateTimeFormat('sv-SE',{timeZone:'Europe/Stockholm',dateStyle:'short'});
const iso=t=>new Date(t).toISOString().replace('.000Z','Z');
export const names={'c5-auto':'ESP32 · auto','c5-fixed':'ESP32 · fixed',modem:'Xiaomi',android:'Android'};
export const board=r=>r.kind.startsWith('c5-');
export const freq=r=>r.mhz===null?'Unknown':r.mhz+' MHz';

function key(row) {
  const hour=Date.parse(row.start_utc);
  if (!Number.isFinite(hour) || hour%HOUR || !row.start_utc.endsWith('Z')) throw Error('Invalid UTC hour');
  return hour;
}

// Keep one row per real UTC hour, including both occurrences of a repeated local hour.
// Both archives contain observations. Only an explicit historical cutoff
// should truncate them. A viewer's system clock can lag behind both feeds.
export function joinHours(gauge,lte,cutoff=Infinity) {
  if (gauge.id!==71420 || gauge.interval_minutes!==60 || lte.station_id!==71420 || lte.version!==1) {
    throw Error('Unexpected station or schema');
  }
  const obs=new Map(), samples=new Map();
  for (const row of gauge.observations) {
    const t=key(row);
    if (obs.has(t)) throw Error('Duplicate gauge hour');
    if (Number.isFinite(row.precipitation_mm) && row.precipitation_mm>=0 && t+HOUR<=cutoff) obs.set(t,row);
  }
  for (const row of lte.hours) {
    const t=key(row);
    if (samples.has(t) || !Array.isArray(row.readings)) throw Error('Duplicate or malformed LTE hour');
    for (const r of row.readings) {
      if (!Object.prototype.hasOwnProperty.call(names,r.kind) || (!Number.isFinite(r.mhz) && r.mhz!==null) ||
          !Number.isInteger(r.count) || r.count<=0 ||
          !(board(r)?Number.isFinite(r.input_dbfs):Array.isArray(r.rsrp_dbm))) throw Error('Invalid signal');
    }
    if (row.readings.length && t<=cutoff) samples.set(t,row);
  }
  const hours=[...obs.keys(),...samples.keys()];
  if (!hours.length) throw Error('No data');
  let first=Infinity, last=-Infinity;
  for (const t of hours) {first=Math.min(first,t);last=Math.max(last,t);}
  if (last-first>HOUR*24*365*30) throw Error('Invalid archive span');
  let latestGauge=-Infinity;
  for (const t of obs.keys()) latestGauge=Math.max(latestGauge,t);
  const rows=[];
  for (let t=first; t<=last; t+=HOUR) {
    const reading=obs.get(t);
    rows.push({start:t,day:dayKey.format(t),mm:reading?.precipitation_mm??null,quality:reading?.quality??null,
      pending:!reading && t>latestGauge,partial:!!samples.get(t)?.partial,signals:samples.get(t)?.readings??[]});
  }
  return rows;
}

export function windowRows(rows,period) {
  if (period==='recorded') return rows.filter(r=>r.signals.length);
  if (period==='days') {
    const days=new Set(rows.filter(r=>r.signals.length).map(r=>r.day));
    return rows.filter(r=>days.has(r.day));
  }
  if (period==='week' || period==='day') return rows.slice(period==='week'?-168:-24);
  return rows;
}

export function coverage(rows) {
  const recorded=rows.filter(r=>r.signals.length);
  const matched=recorded.filter(r=>r.mm!==null);
  return {recorded:recorded.length, matched:matched.length, wet:matched.filter(r=>r.mm>0).length,
    reports:recorded.reduce((n,r)=>n+r.signals.reduce((m,s)=>m+s.count,0),0)};
}

export function values(r,c5,rx) {
  const signal=board(r)?(c5==='input'?r.input_dbfs:r.pilot_dbfs?.[Number(c5)]):
    r.rsrp_dbm[r.kind==='android'?0:Number(rx)];
  const count=board(r) && c5!=='input'?r.pilot_count:r.count;
  return {signal:Number.isFinite(signal)?signal:null,unit:board(r)?'dBFS':'dBm',count};
}

export function csv(rows) {
  const lines=[['station_id','start_utc','end_utc','precipitation_mm','quality','source','carrier_mhz',
    'partial','reports','input_dbfs','pilot_reports','pilot0_dbfs','pilot1_dbfs','pilot2_dbfs','pilot3_dbfs',
    'rx0_rsrp_dbm','rx1_rsrp_dbm','rx2_rsrp_dbm','rx3_rsrp_dbm','phone_rsrp_dbm']];
  const four=xs=>Array.from({length:4},(_,i)=>xs?.[i]??'');
  for (const r of rows) {
    const base=[71420,iso(r.start),iso(r.start+HOUR),r.mm,r.quality];
    if (!r.signals.length) lines.push([...base,...Array(15).fill('')]);
    for (const s of r.signals) lines.push([...base,s.kind,s.mhz,r.partial,s.count,s.input_dbfs,s.pilot_count,
      ...four(s.pilot_dbfs),...four(s.kind==='modem'?s.rsrp_dbm:null),s.kind==='android'?s.rsrp_dbm[0]:'']);
  }
  return lines.map(line=>line.join(',')).join('\r\n')+'\r\n';
}

// The initial chart and table work even when a request fails. Gauge values
// are compacted to a UTC hourly array with explicit nulls for missing hours.
export function unpackSnapshot({start_utc,mm,provisional,lte}) {
  const first=Date.parse(start_utc), flagged=new Set(provisional);
  const observations=[];
  mm.forEach((value,i)=>{
    if (value!==null) observations.push({start_utc:iso(first+i*HOUR),
      precipitation_mm:value,quality:flagged.has(i)?'Y':'G'});
  });
  return {gauge:{id:71420,interval_minutes:60,observations},lte};
}
