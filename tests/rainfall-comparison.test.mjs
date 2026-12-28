import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {HOUR} from '../rainfall-estimator/model.mjs';
import {unpackSnapshot,joinHours,windowRows,coverage,csv,values,humidityText} from '../rainfall-estimator/comparison-data.mjs';

const read=file=>JSON.parse(readFileSync(new URL('../rainfall-estimator/api/'+file,import.meta.url)));
const t=Date.parse('2026-10-25T00:00:00Z');
const iso=i=>new Date(t+i*HOUR).toISOString();
const obs=(i,rh)=>({start_utc:iso(i),relative_humidity_percent:rh,quality:'G'});
const humidity={id:71420,parameter:6,interval_minutes:60,observations:[obs(0,0),obs(1,85),obs(3,100),obs(4,76)]};
const scan={kind:'c5-auto',mhz:2667.4,count:200,input_dbfs:-17};
const c5={kind:'c5-fixed',mhz:2655,count:4,input_dbfs:-20,pilot_dbfs:[-40,-42],pilot_count:3};
const radio={version:1,station_id:71420,hours:[
  {start_utc:iso(0),readings:[scan,c5]},{start_utc:iso(1),readings:[c5]},
  {start_utc:iso(2),readings:[scan]},{start_utc:iso(4),partial:true,readings:[c5]}]};
const hours=joinHours(humidity,radio,t+4*HOUR);

test('An hour is counted once across carriers, including the two occurrences of 02 in Stockholm',()=>{
  assert.equal(hours.length,5);
  assert.deepEqual(hours.map(r=>r.rh),[0,85,null,100,76]);
  assert.deepEqual(hours.map(humidityText),['0%','85%','Missing','100%','76%']);
  assert.equal(hours[4].partial,true);
  assert.equal(hours[0].day,hours[1].day);
  assert.deepEqual(coverage(hours),{recorded:4,matched:3,low:0,high:85,reports:412});
  assert.equal(windowRows(hours,'recorded').length,4);
  assert.throws(()=>joinHours({...humidity,id:98230},radio));
  assert.throws(()=>joinHours(humidity,{...radio,hours:[...radio.hours,radio.hours[0]]}));
});
test('Missing and pending observations remain distinct. Reject gauge data and invalid humidity',()=>{
  const delayed=joinHours({...humidity,observations:humidity.observations.slice(0,-1)},radio);
  assert.equal(humidityText(delayed[2]),'Missing');
  assert.equal(humidityText(delayed[4]),'Pending');
  assert.deepEqual(coverage(delayed.slice(-1)),{recorded:1,matched:0,low:null,high:null,reports:4});
  assert.throws(()=>joinHours(read('history/71420.json'),radio),/parameter/);
  for (const value of [-1,101,null,'']) {
    assert.throws(()=>joinHours({...humidity,observations:[obs(0,value)]},radio),/Invalid humidity/);
  }
  assert.throws(()=>joinHours({...humidity,observations:[obs(0,70),obs(0,71)]},radio),/Duplicate/);
});
test('Path, gain and power units are separate and unreported ports stay missing',()=>{
  assert.deepEqual(values(c5,'input'),{signal:-20,unit:'dBFS',count:4});
  assert.deepEqual(values(c5,'1'),{signal:-42,unit:'dBFS',count:3});
  assert.deepEqual(values(scan,'input'),{signal:-17,unit:'dBFS',count:200});
  assert.equal(values(scan,'1').signal,null);
  assert.equal(values(c5,'2').signal,null);
});

test('Cached mixed-source responses contribute only ESP32 measurements',()=>{
  const other={kind:'modem',mhz:930,count:200,rsrp_dbm:[-86,-90]};
  const mixed=joinHours(humidity,{...radio,hours:[
    {start_utc:iso(0),readings:[other,c5]},
    {start_utc:iso(1),readings:[{...other,kind:'android'}]}]});
  assert.deepEqual(coverage(mixed),{recorded:1,matched:1,low:0,high:0,reports:4});
  assert.deepEqual(mixed[0].signals,[c5]);
  assert.equal(mixed[1].signals.length,0);
  assert.doesNotMatch(csv(mixed),/rx0|rsrp|modem|android/i);
});
test('All-hours export preserves humidity values, blank hours and periods without LTE',()=>{
  const [header,...body]=csv(hours).trim().split('\r\n').map(s=>s.split(','));
  assert.equal(header[3],'relative_humidity_percent');
  assert.deepEqual(body.map(r=>r[3]),['0','0','85','','100','76']);
  assert.equal(body.length,6);
  assert.ok(body.every(v=>v.length===header.length));
  assert.equal(body[0][3],'0');
  assert.equal(body[3][3],'');
  assert.ok(body[4].slice(5).every(s=>s===''));
  assert.equal(body[5][7],'true');
  assert.equal(body[0][header.indexOf('input_dbfs')],'-17');
});
test('Deployed LTE hours match actual Göteborg A humidity observations by UTC timestamp',()=>{
  const lte=read('lte.json');
  const archive=read('humidity.json');
  const rows=joinHours(archive,lte);
  const source=new Map(archive.observations.map(r=>[Date.parse(r.start_utc),r.relative_humidity_percent]));
  for (const r of rows) assert.equal(r.rh,source.get(r.start)??null);
  const old=rows.filter(r=>r.start<Date.parse('2026-12-27T00:00:00Z'));
  const historical=coverage(old);
  assert.equal(historical.recorded,4);
  assert.equal(historical.matched,4);
  assert.equal(historical.reports,180);
  assert.equal(windowRows(old,'days').length,48);
  assert.equal(windowRows(rows,'week').length,168);
  assert.equal(windowRows(rows,'day').length,24);
  for (const h of lte.hours){
    assert.ok(Object.keys(h).every(k=>['start_utc','readings','partial'].includes(k)));
    assert.match(h.start_utc,/T\d\d:00:00Z$/);
    for(const s of h.readings) {
      assert.ok(['c5-auto','c5-fixed'].includes(s.kind));
      assert.ok(Object.keys(s).every(k=>['kind','mhz','count','pilot_dbfs','input_dbfs','pilot_count'].includes(k)));
      for(const v of s.pilot_dbfs??[]) assert.ok(v===null || Number.isFinite(v));
    }
  }
});

test('An earlier device clock never hides published LTE or humidity hours',t=>{
  t.mock.method(Date,'now',()=>Date.parse('2025-01-01T00:00:00Z'));
  const rows=joinHours(humidity,radio);
  assert.equal(coverage(rows).recorded,4);
  assert.equal(rows[1].rh,85);
  assert.ok(rows.at(-1).signals.length);
});

test('The page contains an independent first render and a readable table without scripts',()=>{
  const html=readFileSync(new URL('../rainfall-estimator/index.html',import.meta.url),'utf8');
  const snapshot=JSON.parse(html.match(/<script type="application\/json" id="lte-snapshot">([^<]+)<\/script>/)[1]);
  const {humidity:stored,lte}=unpackSnapshot(snapshot);
  const rows=joinHours(stored,lte);
  assert.ok(rows.length>=3000);
  assert.ok(coverage(rows).matched>=4);
  assert.ok(windowRows(rows,'recorded').length>=5);
  assert.deepEqual(windowRows(rows,'recorded').slice(0,4).map(r=>r.rh),[79,78,92,92]);
  const gap=unpackSnapshot({...snapshot,rh:[0,null,100],provisional:[2]});
  assert.deepEqual(gap.humidity.observations.map(r=>[r.relative_humidity_percent,r.quality]),[[0,'G'],[100,'Y']]);
  const table=html.match(/<div id="lte-fallback">([\s\S]*?)<\/div>/)[1];
  assert.ok(table.includes('dBFS') && table.includes('Relative humidity') && table.includes('%'));
  assert.doesNotMatch(html.match(/<section id="lte-view"([\s\S]*?)<\/section>/)[1],/precipitation|gauge|\bmm\b/i);
  assert.doesNotMatch(html,/xiaomi|rsrp_dbm|lte-rx|lte-antennas|android/i);
  assert.ok(html.includes('id="comparison"'));
  assert.ok(html.includes('href="rainfall.css?v=') && html.includes('src="rainfall.mjs?v='));
});

test('The page opens directly to the comparison with no weather or experiment tabs',()=>{
  const read=name=>readFileSync(new URL('../rainfall-estimator/'+name,import.meta.url),'utf8');
  const html=read('index.html');
  assert.match(html,/<main id="comparison">/);
  assert.match(html,/<h1>LTE comparison<\/h1>/);
  assert.equal(html.match(/<section\b/g)?.length,1);
  assert.match(html,/<section id="lte-view" aria-label="[^"]+">/);
  assert.doesNotMatch(html,/weather-view|radio-view|weather-tools|class="tabs"|#rainfall|#radio|Rainfall Estimator|api\/latest\.json/i);
  const entry=read('rainfall.mjs');
  assert.match(entry,/comparison\(getJSON,/);
  assert.doesNotMatch(entry,/location\.hash|hashchange|forecast|api\/latest\.json/);
});
