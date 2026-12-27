import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,readFile,rm,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {stations,makeWindow,HOUR,floorHour} from '../rainfall-estimator/model.mjs';
import {iso,apiStation,readForecast,readObservations,readHumidity} from '../rainfall-estimator/api.mjs';
import {collect,collectHumidity} from '../scripts/collect-rainfall.mjs';

const read=async file=>JSON.parse(await readFile(file,'utf8'));
const temp=async t=>{
  const dir=await mkdtemp(join(tmpdir(),'smhi-'));
  t.after(()=>rm(dir,{recursive:true,force:true}));
  return dir;
};
const base=Date.parse('2026-10-25T01:00:00Z');
function source(time, {offline=[], corrected=false, monthlyCalls=[]}={}) {
  return async url=>{
    if (offline.some(s=>url.includes(s))) throw Error('unreachable');
    const station=url.match(/station\/(\d+)/)?.[1];
    if (station) {
      const reading=(offset,value,quality='G')=>({date:time-offset*HOUR,value,quality});
      const monthly=url.includes('latest-months');
      if (monthly) monthlyCalls.push(station);
      const value=monthly?[reading(75,'1.2'),reading(0,'0.8','Y')]:
        [reading(2,'0.0'),reading(0,corrected?'1.3':'0.5'),reading(-1,'9.0')];
      return {station:{key:station},parameter:{key:'7'},value};
    }
    return {createdTime:iso(time),timeSeries:Array.from({length:24},(_,i)=>({
      intervalParametersStartTime:iso(time+i*HOUR),time:iso(time+(i+1)*HOUR),
      data:{precipitation_amount_mean:2,precipitation_frozen_part:25,probability_of_precipitation:35}
    }))};
  };
}

test('backfill, corrections, gaps, one UTC key per gauge hour and idempotent reruns',async t=>{
  const directory=await temp(t);
  const monthlyCalls=[];
  const opts={directory,now:base,get:source(base,{monthlyCalls})};
  const first=await collect(opts);
  assert.equal(first.history_count,3*stations.length);
  assert.equal(monthlyCalls.length,stations.length);
  const s=first.stations[0];
  assert.deepEqual(s.observations.map(r=>r.precipitation_mm),[0,.5]);
  assert.equal(s.latest_observation_end_utc,iso(base));
  assert.equal(s.forecast[0].estimated_rain_mm,1.5);
  const retry=await collect({...opts,now:base+1000});
  assert.deepEqual(retry,first);
  assert.equal(monthlyCalls.length,stations.length);
  const update=await collect({...opts,get:source(base,{corrected:true})});
  assert.equal(update.history_count,first.history_count);
  assert.equal(update.stations[0].observations.at(-1).precipitation_mm,1.3);
  const later=base+26*HOUR;
  const next=await collect({directory,now:later,get:source(later,{monthlyCalls})});
  assert.equal(monthlyCalls.length,2*stations.length);
  assert.equal(next.history_count,2*first.history_count);
  assert.equal(next.stations[0].history_start_utc,s.history_start_utc);
});

test('humidity keeps the measurement hour, accepts corrections and survives source outages',async t=>{
  const directory=await temp(t);
  const file=join(directory,'humidity.json');
  const calls=[];
  let rh='83';
  const row=(i,value,quality='G')=>({date:base+i*HOUR,value,quality});
  const get=async url=>{
    calls.push(url);
    const value=url.includes('latest-months')?[row(-50,'0','Y'),row(0,'81')]:
      [row(-8,null),row(-7,' '),row(-6,'-9'),row(-5,101),row(-4,75,'?'),row(-3.5,50),
        row(-2,'100'),row(0,rh),row(1,82)];
    return {station:{key:'71420'},parameter:{key:'6'},value};
  };
  const opts={directory,now:base+1000,get,warn:()=>{}};
  assert.equal(await collectHumidity(opts),3);
  assert.equal(calls.length,2);
  for (const url of calls) assert.match(url,/\/parameter\/6\/station\/71420\/period\/latest-(months|day)\/data.json$/);
  const first=await read(file);
  assert.deepEqual(readHumidity(first),[
    {start:base-50*HOUR,rh:0,quality:'Y'},
    {start:base-2*HOUR,rh:100,quality:'G'},
    {start:base,rh:83,quality:'G'}
  ]);
  await collectHumidity({...opts,now:base+2000});
  assert.equal(calls.length,3);
  assert.deepEqual(await read(file),first);
  rh='82';
  await collectHumidity(opts);
  const corrected=await read(file);
  assert.equal(corrected.observations.at(-1).relative_humidity_percent,82);
  assert.equal(corrected.observations.length,3);
  for (const unavailable of [source(base),async()=>{throw Error('offline');}]) {
    await collectHumidity({...opts,get:unavailable,now:base+25*HOUR});
    assert.deepEqual(await read(file),corrected);
  }
  await collectHumidity({...opts,now:base+25*HOUR,get:async url=>{
    const data=await get(url);
    return {...data,value:[row(25,'76')]};
  }});
  assert.equal(calls.length,6);
  assert.equal((await read(file)).observations.length,4);
});

test('outages keep past data, expire old forecasts and never replace the archive with examples',async t=>{
  const directory=await temp(t);
  const opts={directory,now:base,get:source(base),warn:()=>{}};
  const initial=await collect(opts);
  const path=join(directory,'latest.json');
  await assert.rejects(collect({...opts,now:base+HOUR,get:source(base,{offline:['https']})}),/All SMHI/);
  assert.deepEqual(await read(path),initial);
  const outage=[String(stations[0].id),'snow1g'];
  const next=await collect({...opts,now:base+HOUR,get:source(base+HOUR,{offline:outage})});
  assert.equal(next.stations[0].history_count,3);
  assert.ok(next.stations[1].history_count>3);
  assert.deepEqual(next.stations[0].unavailable_feeds,['forecast','gauge']);
  assert.equal(next.stations[0].forecast_issued_utc,iso(base));
  assert.equal(next.stations[0].forecast.length,23);
  const expired=await collect({...opts,now:base+7*HOUR,get:source(base+7*HOUR,{offline:outage})});
  assert.equal(expired.stations[0].forecast.length,0);
  assert.equal(expired.stations[0].forecast_issued_utc,null);
  await writeFile(join(directory,'history',stations[0].id+'.json'),'{"observations":[]}');
  await assert.rejects(collect({...opts,now:base+8*HOUR,get:source(base+8*HOUR)}),/Incomplete archive/);
});

test('page uses the correct station, checks for lagging data and rejects stale snapshots',async t=>{
  const data=await collect({directory:await temp(t),now:base,get:source(base)});
  const id=stations[0].id;
  const snapshot=apiStation(data,id,base);
  assert.equal(snapshot.needGauge,false);
  assert.equal(snapshot.needForecast,false);
  const window=makeWindow(snapshot.obs,snapshot.fc,base);
  assert.deepEqual(window.rows.slice(21,25).map(r=>r.mm),[0,null,.5,2]);
  assert.equal(window.rows[24].rain,1.5);
  assert.ok(apiStation(data,id,base+HOUR).needGauge);
  assert.ok(apiStation(data,id,base+HOUR).needForecast);
  assert.equal(apiStation(data,id,base+3*HOUR),null);
  assert.equal(apiStation(data,1,base),null);
  assert.throws(()=>readObservations([{start_utc:iso(base),precipitation_mm:-1,quality:'G'}]));
});

test('published JSON and CSV agree on every station, hour, amount and quality flag',async()=>{
  const api=new URL('../rainfall-estimator/api/',import.meta.url);
  const data=await read(new URL('latest.json',api));
  const pivot=floorHour(Date.parse(data.generated_at_utc));
  assert.equal(data.forecast_start_utc,iso(pivot));
  assert.deepEqual(data.stations.map(s=>s.id),stations.map(s=>s.id));
  const all=new Set();
  for (const s of data.stations) {
    assert.equal(s.history_url,'/rainfall-estimator/api/history/'+s.id+'.json');
    const history=await read(new URL('history/'+s.id+'.json',api));
    assert.equal(history.id,s.id);
    assert.equal(history.observations.length,s.history_count);
    const rows=readObservations(history.observations);
    assert.equal(s.history_start_utc,iso(rows[0].start));
    assert.equal(s.latest_observation_end_utc,iso(rows.at(-1).start+HOUR));
    let last=-1;
    for (const r of rows) {
      assert.ok(r.start>last && r.start<pivot);
      last=r.start;
      all.add([s.id,iso(r.start),iso(r.start+HOUR),r.mm,r.quality].join(','));
    }
    assert.deepEqual(readObservations(s.observations),rows.filter(r=>r.start>=pivot-24*HOUR));
    const win=makeWindow(rows,readForecast(s),pivot);
    const future=win.rows.slice(24).filter(r=>r.mm!==null);
    assert.equal(s.forecast.length,future.length);
    future.forEach((r,i)=>{
      assert.equal(iso(r.start),s.forecast[i].start_utc);
      assert.equal(r.rain===null?null:Number(r.rain.toFixed(5)),s.forecast[i].estimated_rain_mm);
    });
  }
  assert.equal(all.size,data.history_count);
  const [header,...csv]=(await readFile(new URL('observations.csv',api),'utf8')).trimEnd().split('\n');
  assert.equal(header,'station_id,start_utc,end_utc,precipitation_mm,quality');
  for (const row of csv) assert.ok(all.delete(row),row);
  assert.equal(all.size,0);
});
