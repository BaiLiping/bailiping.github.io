import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { cellAt, corners, isSnow, verifyIndex, recentDays, latestClear, isStale, snowEnabled, snowLocation, worldview } from './snow-data.mjs';

const directory = new URL('./api/snow/',import.meta.url);
const index = JSON.parse(readFileSync(new URL('latest.json',directory),'utf8'));

test('published files belong to each observation and match the manifest', () => {
  verifyIndex(index);
  for (const day of index.days) {
    for (const file of [day.snow, day.trueColor]) {
      const body = readFileSync(new URL(file,directory));
      assert.ok(file.includes(createHash('sha256').update(body).digest('hex').slice(0,12)));
      if (file === day.snow) {
        assert.equal(body.readUInt32BE(0),0x89504e47);
        assert.equal(body.readUInt32BE(16),index.size[0]);
        assert.equal(body.readUInt32BE(20),index.size[1]);
        assert.equal(body[24],8);
        assert.equal(body[25],0);
      } else assert.equal(body.readUInt16BE(0),0xffd8);
    }
  }
  assert.throws(()=>verifyIndex({...index, days:[]}));
  assert.throws(()=>verifyIndex({...index, zoom:9}));
});

test('each pixel takes its latest clear observation, including snow that melted', () => {
  const d = latestClear([Uint8Array.of(0,250,255,237,85,250),Uint8Array.of(85,71,250,50,0,250),Uint8Array.of(60,0,0,0,0,255)]);
  assert.deepEqual([...d.values],[0,71,0,237,85,250]);
  assert.deepEqual([...d.ages],[0,1,2,0,0,0]);
  assert.equal(isSnow(250),false);
  assert.equal(isSnow(0),false);
  assert.equal(isSnow(1),true);
  assert.equal(isSnow(100),true);
});

test('the weekly window expires by elapsed date even if there are gaps', () => {
  const days = ['2027-01-03','2027-01-01','2026-12-28','2026-12-27'].map(date=>({date}));
  const state = {latest:days[0].date,days};
  assert.deepEqual(recentDays(state),days.slice(0,3));
  assert.equal(isStale(state,Date.parse('2027-01-11')),false);
  assert.equal(isStale(state,Date.parse('2027-01-12')),true);
});

test('the web map, image corners and camera lookup use the same Mercator grid', () => {
  const [[west,north],[east],[,south]] = corners(index);
  assert.equal(west,-122.34375);
  assert.equal(east,-118.125);
  assert.ok(Math.abs(north-39.9097362)<1e-6 && Math.abs(south-37.7185903)<1e-6);
  assert.equal(cellAt(index,{lat:38.9766,lng:-119.8886}),219*768+256+190);
  assert.equal(cellAt(index,{lat:39.339039,lng:-120.347722}),134*768+256+107);
  assert.equal(cellAt(index,{lat:50,lng:-120}),-1);
  assert.ok(worldview('2026-12-27',true).includes('VIIRS_NOAA21_CorrectedReflectance_TrueColor'));
});

test('snow is on by default and toggle links keep camera and date choices', () => {
  const base = 'https://bailiping.com/tools/traffic-camera/';
  assert.ok(snowEnabled(new URL(base)));
  assert.ok(snowEnabled(new URL(base+'?snow=latest')));
  assert.equal(snowLocation(base+'?snow=latest','week'),base);
  const airport = base+'#rno/7780';
  const off = snowLocation(airport,'off');
  assert.equal(off,base+'?snow=off#rno/7780');
  assert.equal(snowEnabled(new URL(off)),false);
  assert.equal(snowLocation(off,'week'),airport);
  const color = snowLocation(airport,'color','2026-12-27');
  assert.equal(color,base+'?snow=2026-12-27&snowView=color#rno/7780');
  assert.equal(snowLocation(color,'day','2026-12-27'),base+'?snow=2026-12-27#rno/7780');
  assert.equal(snowLocation(color,'week'),airport);
});
