import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { cellAt, corners, isSnow, verifyIndex, recentDays, latestClear, isStale, snowEnabled, snowLocation, snowSelection, worldview, observationLayers, sourceLabels } from './snow-data.mjs';

const directory = new URL('./api/snow/',import.meta.url);
const index = JSON.parse(readFileSync(new URL('latest.json',directory),'utf8'));

test('published files belong to each observation and match the manifest', () => {
  verifyIndex(index);
  for (const day of index.days) {
    assert.deepEqual(Object.keys(day).sort(), ['date','layers','observedLandPixels','snow']);
    const body = readFileSync(new URL(day.snow,directory));
    assert.ok(day.snow.includes(createHash('sha256').update(body).digest('hex').slice(0,12)));
    assert.equal(body.readUInt32BE(0),0x89504e47);
    assert.equal(body.readUInt32BE(16),index.size[0]);
    assert.equal(body.readUInt32BE(20),index.size[1]);
    assert.equal(body[24],8);
    assert.equal(body[25],0);
  }
  assert.throws(()=>verifyIndex({...index, days:[]}));
  assert.throws(()=>verifyIndex({...index, zoom:9}));
  assert.throws(()=>verifyIndex({...index, layers:[...index.layers,'other']}));
  assert.doesNotThrow(()=>verifyIndex({...index,checked:index.days[0].date}));
  assert.throws(()=>verifyIndex({...index,checked:'2000-01-01'}));
});

test('daily source labels and Worldview links follow the sensors used on that date', () => {
  const layers=['VIIRS_NOAA21_NDSI_Snow_Cover','VIIRS_NOAA20_NDSI_Snow_Cover','MODIS_Aqua_NDSI_Snow_Cover'];
  assert.deepEqual(observationLayers({}),[layers[0]]);
  assert.deepEqual(sourceLabels([{layers}]), {sensors:'NOAA-21 · NOAA-20 · Aqua',instruments:'VIIRS / MODIS'});
  assert.deepEqual(sourceLabels([{layers:[layers[2]]}]),{sensors:'Aqua',instruments:'MODIS'});
  assert.equal(new URL(worldview('2026-12-29',layers)).searchParams.get('l'),layers.join(','));
  const invalid = {...index.days[0], layers:['Unknown']};
  assert.throws(()=>verifyIndex({...index,days:[invalid]}));
});

test('each pixel takes its latest clear observation, including snow that melted', () => {
  const d = latestClear([Uint8Array.of(0,255,255,237,85,255),Uint8Array.of(85,71,255,50,0,255),Uint8Array.of(60,0,0,0,0,255)]);
  assert.deepEqual([...d.values],[0,71,0,237,85,255]);
  assert.deepEqual([...d.ages],[0,1,2,0,0,0]);
  assert.equal(isSnow(255),false);
  assert.equal(isSnow(237),false);
  assert.equal(isSnow(0),false);
  assert.equal(isSnow(1),true);
  assert.equal(isSnow(100),true);
});

test('the seven-day window expires by elapsed date even if there are gaps', () => {
  const days = ['2027-01-03','2027-01-01','2026-12-28','2026-12-27'].map(date=>({date}));
  const state = {latest:days[0].date,days};
  assert.deepEqual(recentDays(state),days.slice(0,3));
});

test('daily updates allow two UTC dates of lag before warning about old observations', () => {
  const state = {latest:'2027-01-03'};
  assert.equal(isStale(state,Date.parse('2027-01-05T23:59:59Z')),false);
  assert.equal(isStale(state,Date.parse('2027-01-06T00:00:00Z')),true);
});

test('the web map, image corners and camera lookup use the same Mercator grid', () => {
  const [[west,north],[east],[,south]] = corners(index);
  assert.equal(west,-123.75);
  assert.equal(east,-118.125);
  assert.ok(Math.abs(north-40.9798981)<1e-6 && Math.abs(south-36.5978891)<1e-6);
  assert.equal(cellAt(index,{lat:38.9766,lng:-119.8886}),475*1024+512+190);
  assert.equal(cellAt(index,{lat:39.339039,lng:-120.347722}),390*1024+512+107);
  assert.ok(cellAt(index,{lat:37.338,lng:-121.888}) >= 0);
  assert.ok(cellAt(index,{lat:37.779,lng:-122.418}) >= 0);
  assert.equal(cellAt(index,{lat:50,lng:-120}),-1);
  assert.equal(new URL(worldview('2026-12-27')).searchParams.get('l'),'VIIRS_NOAA21_NDSI_Snow_Cover');
});

test('default snow spans seven days ending on the latest usable land observation', () => {
  const state = {latest:'2026-12-28',days:[{date:'2026-12-29',observedLandPixels:0},{date:'2026-12-28',observedLandPixels:1}]};
  const daily = {mode:'day',date:state.latest,expired:false};
  const week = {...daily,mode:'week'};
  assert.deepEqual(snowSelection(null,state),week);
  assert.deepEqual(snowSelection('latest',state),daily);
  assert.deepEqual(snowSelection('off',state),week);
  assert.deepEqual(snowSelection('week',state),week);
  assert.deepEqual(snowSelection('2026-12-29',state),{...daily,date:'2026-12-29'});
  assert.deepEqual(snowSelection('2026-12-01',state),{...week,expired:true});
});

test('seven-day snow uses the clean URL and links preserve camera, route and date choices', () => {
  const base = 'https://bailiping.com/tools/traffic-camera/';
  assert.ok(snowEnabled(new URL(base)));
  assert.ok(snowEnabled(new URL(base+'?snow=latest')));
  assert.equal(snowLocation(base+'?snow=latest','week'),base);
  assert.equal(snowLocation(base+'?snow=week','week'),base);
  assert.equal(snowLocation(base,'day'),base+'?snow=latest');
  const airport = base+'#rno/7780';
  const off = snowLocation(airport,'off');
  assert.equal(off,base+'?snow=off#rno/7780');
  assert.equal(snowEnabled(new URL(off)),false);
  assert.equal(snowLocation(off,'week'),airport);
  const oldLink = base+'?snow=2026-12-27&snowView=color#rno/7780';
  const daily = snowLocation(airport,'day','2026-12-27');
  assert.equal(daily,base+'?snow=2026-12-27#rno/7780');
  assert.equal(snowLocation(oldLink,'day','2026-12-27'),daily);
  assert.equal(snowLocation(oldLink,'week'),airport);
  const route = base+'?to=reno#sj120j2';
  const latest = snowLocation(route,'day');
  assert.equal(latest,base+'?to=reno&snow=latest#sj120j2');
  assert.equal(snowLocation(latest,'week'),route);
});
