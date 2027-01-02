import test from 'node:test';
import assert from 'node:assert/strict';
import {catalog, results} from './catalog.mjs';
import {colorAt, selectProfile, stops} from './relief.mjs';
import {profiles as local} from './profiles.mjs';
import {drives} from './drives.mjs';
import {skiProfiles} from './ski-profiles.mjs';
const profiles = {...local,...skiProfiles,...drives};

test('the terrain color ramp uses the same values as the legend', () => {
  for (const [feet, hex] of stops) {
    assert.deepEqual(colorAt(feet), hex.slice(1).match(/../g).map(s=>parseInt(s,16)));
  }
  assert.deepEqual(colorAt(13000),colorAt(12000));
});

test('every camera has a profile and airport routes end at the terminal', () => {
  for (const c of catalog) {
    assert.ok(profiles[selectProfile(c,'all')]);
  }
  for (const profile of Object.values({...local,...drives})) {
    assert.ok(profile.miles > 0 && profile.samples.length > 200);
    for (const [,,height] of profile.samples) {
      assert.ok(Number.isFinite(height) && height>=-50 && height<12000);
    }
  }
  assert.ok(results('scenic','Lake Tahoe').every(c=>selectProfile(c,'scenic')===(c.resortIndex?'heavenly':'tahoe')));
  assert.equal(selectProfile(results('scenic','Minden')[0],'scenic'),'rno');
  for (const key of ['rno','truckee']) {
    assert.equal(profiles[key].end,'Reno airport');
    assert.ok(results(key).every(c=>selectProfile(c,key)===key));
  }
  for (const key of ['heavenly','palisades','kirkwood']) {
    assert.ok(results(key).every(c=>selectProfile(c,key)===key));
    assert.ok(profiles[key].samples.length>50 && profiles[key].miles>0);
  }
});

test('the inbound US-395 profile reaches both southern cameras before Gardnerville', () => {
  const {start,miles,samples}=profiles.rno;
  assert.equal(start,'Holbrook Junction');
  assert.ok(miles>64 && miles<66);
  let prev=-1;
  for (const id of ['7839','7894','7852','7837','7780']) {
    const c=results('rno').find(row=>row.id===id);
    const i=samples.findIndex(([y,x])=>Math.hypot(y-c.lat,x-c.lng)<.002);
    assert.ok(i>prev,c.name);
    prev=i;
  }
  assert.equal(selectProfile(results('south','hope valley')[0],'south'),'carson');
  assert.equal(selectProfile(results('south','bear valley')[0],'south'),'sj4');
});

test('Kingsbury climbs from the valley and descends to Lake Tahoe', () => {
  const heights = profiles.kingsbury.samples.map(s=>s[2]);
  assert.ok(heights[0] < 5000 && heights.at(-1) > 6200);
  assert.ok(Math.abs(Math.max(...heights)-7334)<100);
});
