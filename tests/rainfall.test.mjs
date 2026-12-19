import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {observations, forecast, makeWindow, total, HOUR, liquid, stations,
  coefficients, attenuation, rainFromLoss} from '../rainfall-estimator/model.mjs';

const read = file => JSON.parse(readFileSync(new URL(file,import.meta.url)));
test('SMHI gauge reports the preceding hour and retains zero and provisional values', () => {
  const values = ['0.0', '0.3', '', null, -9, 'bad', 1.1];
  const src = {station:{key:'71420'},parameter:{key:'7'},value:values.map((value,i) =>
    ({date:(i+1)*HOUR,value,quality:i===1?'Y':i===6?'?':'G'}))};
  assert.deepEqual(observations(src,71420), [
    {start:0,mm:0,quality:'G'}, {start:HOUR,mm:.3,quality:'Y'}
  ]);
  assert.throws(()=>observations(src,123));
});

test('liquid amount handles dry sentinel, missing frozen share, mixed precipitation and snow', () => {
  assert.equal(liquid(0,-9),0);
  assert.equal(liquid(1,-9),null);
  assert.equal(liquid(2,25),1.5);
  assert.equal(liquid(5,100),0);
  assert.equal(liquid(null,0),null);
  assert.equal(liquid(.4,0),.4);
});

test('do not treat multi-hour or missing precipitation as a one-hour total', () => {
  const data = {precipitation_amount_mean:2,precipitation_frozen_part:25,probability_of_precipitation:35};
  const source = {createdTime:'2026-03-29T00:15:00Z',timeSeries:[
    {time:'2026-03-29T01:00:00Z',intervalParametersStartTime:'2026-03-29T00:00:00Z',data},
    {time:'2026-03-29T04:00:00Z',intervalParametersStartTime:'2026-03-29T01:00:00Z',data}
  ]};
  const fc=forecast(source);
  const win=makeWindow([],fc,fc.issued);
  assert.equal(win.rows.length,48);
  assert.equal(win.rows[24].rain,1.5);
  assert.equal(win.rows[24].chance,35);
  assert.equal(win.rows[25].mm,null);
  assert.deepEqual(total(win.rows,'mm'),{count:1,sum:2});
  assert.deepEqual(total(win.rows.slice(0,24),'mm'),{count:0,sum:null});
});

test('all stations have dated offline examples with 24 real forecast intervals', () => {
  const samples=read('../rainfall-estimator/examples.json');
  for(const s of stations){
    const d=samples[s.id];
    const win=makeWindow(d.obs,d,d.issued);
    assert.ok(win.rows[24].rain!==null);
    assert.equal(total(win.rows.slice(24),'mm').count,24);
    assert.ok(total(win.rows.slice(0,24),'mm').count>=20);
    assert.equal(new Set(win.rows.map(r=>r.start)).size,48);
  }
});

test('horizontal model matches ITU-R P.838-3 tables and inverts the forward calculation', () => {
  for (const [f,k,alpha] of [[2.5,.0001321,1.1209],[3,.0001390,1.2322],[18,.07078,1.0818],[38,.4001,.8816]]) {
    const c=coefficients(f);
    assert.ok(Math.abs(c.k-k)<k*.0005);
    assert.ok(Math.abs(c.alpha-alpha)<.0001);
    for(const km of [.01,1,100]) for(const r of [0,.001,5,50,100,500]){
      assert.ok(Math.abs(rainFromLoss(attenuation(r,km,c),km,c)-r)<1e-8);
    }
  }
  assert.equal(attenuation(25,1,coefficients(2.6674)).toFixed(4),'0.0057');
  assert.equal(rainFromLoss(1,0,coefficients(18)),null);
  assert.equal(attenuation(-1,1,coefficients(18)),null);
});

test('the 0.49 dB reference is reproducible from the site’s paired LTE pilots', () => {
  const records = read('../lte-csi/pilots.json');
  const power = tones => 10*Math.log10(tones.reduce((s,[,re,im])=>s+re*re+im*im,0)/tones.length);
  const differences=[];
  for(const a of records.filter(r=>r.symbol===0)){
    const b=records.find(r=>r.mhz===a.mhz && r.burst===a.burst && r.subframe===a.subframe && r.symbol===7);
    if (!b) continue;
    for(const [id,tones] of Object.entries(a.ports)){
      assert.deepEqual(tones.map(t=>t[0]),b.ports[id].map(t=>t[0]));
      differences.push(Math.abs(power(tones)-power(b.ports[id])));
    }
  }
  differences.sort((a,b)=>a-b);
  assert.equal(differences.length,48);
  assert.equal(((differences[23]+differences[24])/2).toFixed(2),'0.49');
});
