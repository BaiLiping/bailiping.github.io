import {HOUR} from './model.mjs';
import {iso,readHumidity} from './api.mjs?v=rh-1';

const dayKey=new Intl.DateTimeFormat('sv-SE',{timeZone:'Europe/Stockholm',dateStyle:'short'});
export const names={'c5-auto':'ESP32 · auto','c5-fixed':'ESP32 · fixed'};
export const board=r=>r.kind==='c5-auto' || r.kind==='c5-fixed';
export const freq=r=>r.mhz+' MHz';
export const humidityText=row=>row.rh===null?(row.pending?'Pending':'Missing'):row.rh+'%';

function key(row) {
  const hour=Date.parse(row.start_utc);
  if (!Number.isFinite(hour) || hour%HOUR || !row.start_utc.endsWith('Z')) throw Error('Invalid UTC hour');
  return hour;
}

// Keep one row per real UTC hour, including both occurrences of a repeated local hour.
// Both archives contain observations. Only an explicit historical cutoff
// should truncate them. A viewer's system clock can lag behind both feeds.
export function joinHours(humidity,lte,cutoff=Infinity) {
  if (lte.station_id!==71420 || lte.version!==1) {
    throw Error('Unexpected station or schema');
  }
  const obs=new Map(), samples=new Map();
  for (const row of readHumidity(humidity)) {
    if (obs.has(row.start)) throw Error('Duplicate humidity hour');
    if (row.start<=cutoff) obs.set(row.start,row);
  }
  for (const row of lte.hours) {
    const t=key(row);
    if (samples.has(t) || !Array.isArray(row.readings)) throw Error('Duplicate or malformed LTE hour');
    // An earlier cached feed can still contain unrelated receiver records.
    const readings=row.readings.filter(board);
    for (const r of readings) {
      if (!Number.isFinite(r.mhz) || !Number.isInteger(r.count) || r.count<=0 ||
          !Number.isFinite(r.input_dbfs)) throw Error('Invalid ESP32 signal');
    }
    if (readings.length && t<=cutoff) samples.set(t,{...row,readings});
  }
  const hours=[...obs.keys(),...samples.keys()];
  if (!hours.length) throw Error('No data');
  let first=Infinity, last=-Infinity;
  for (const t of hours) {first=Math.min(first,t);last=Math.max(last,t);}
  if (last-first>HOUR*24*365*30) throw Error('Invalid archive span');
  let latestHumidity=-Infinity;
  for (const t of obs.keys()) latestHumidity=Math.max(latestHumidity,t);
  const rows=[];
  for (let t=first; t<=last; t+=HOUR) {
    const reading=obs.get(t);
    rows.push({start:t,day:dayKey.format(t),rh:reading?.rh??null,quality:reading?.quality??null,
      pending:!reading && t>latestHumidity,partial:!!samples.get(t)?.partial,signals:samples.get(t)?.readings??[]});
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
  const matched=recorded.filter(r=>r.rh!==null);
  let low=null,high=null;
  for (const {rh} of matched) {
    low=Math.min(low??rh,rh);
    high=Math.max(high??rh,rh);
  }
  return {recorded:recorded.length, matched:matched.length, low, high,
    reports:recorded.reduce((n,r)=>n+r.signals.reduce((m,s)=>m+s.count,0),0)};
}

export function values(r,c5) {
  const input=c5==='input';
  const signal=input?r.input_dbfs:r.pilot_dbfs?.[Number(c5)];
  return {signal:Number.isFinite(signal)?signal:null,unit:'dBFS',count:input?r.count:r.pilot_count};
}

export function csv(rows) {
  const lines=[['station_id','start_utc','end_utc','relative_humidity_percent','quality','source','carrier_mhz',
    'partial','reports','input_dbfs','pilot_reports','pilot0_dbfs','pilot1_dbfs','pilot2_dbfs','pilot3_dbfs']];
  const four=xs=>Array.from({length:4},(_,i)=>xs?.[i]??'');
  for (const r of rows) {
    const base=[71420,iso(r.start),iso(r.start+HOUR),r.rh,r.quality];
    if (!r.signals.length) lines.push([...base,...Array(lines[0].length-base.length).fill('')]);
    for (const s of r.signals) lines.push([...base,s.kind,s.mhz,r.partial,s.count,s.input_dbfs,s.pilot_count,
      ...four(s.pilot_dbfs)]);
  }
  return lines.map(line=>line.join(',')).join('\r\n')+'\r\n';
}

// The initial chart and table work even when a request fails. Humidity values
// are compacted to a UTC hourly array with explicit nulls for missing hours.
export function unpackSnapshot({start_utc,rh,provisional,lte}) {
  const first=Date.parse(start_utc), flagged=new Set(provisional);
  const observations=[];
  rh.forEach((value,i)=>{
    if (value!==null) observations.push({start_utc:iso(first+i*HOUR),
      relative_humidity_percent:value,quality:flagged.has(i)?'Y':'G'});
  });
  return {humidity:{id:71420,parameter:6,interval_minutes:60,observations},lte};
}
