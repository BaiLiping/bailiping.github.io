import test from 'node:test';
import assert from 'node:assert/strict';
import {catalog, results} from './catalog.mjs';
import {colorAt, extent, selectProfile, stops} from './relief.mjs';
import {profiles} from './profiles.mjs';

const within = (lat,lng) => lat >= extent[0][0] && lat <= extent[1][0] && lng >= extent[0][1] && lng <= extent[1][1];

test('the terrain color ramp uses the same values as the legend', () => {
  for (const [feet, hex] of stops) {
    assert.deepEqual(colorAt(feet), hex.slice(1).match(/../g).map(s=>parseInt(s,16)));
  }
  assert.deepEqual(colorAt(13000),colorAt(12000));
});

test('every camera and profile sample fits the DEM and routes end at the correct public destinations', () => {
  for (const c of catalog) {
    assert.ok(within(c.lat,c.lng) && profiles[selectProfile(c,'all')]);
  }
  for (const profile of Object.values(profiles)) {
    assert.ok(profile.miles > 0 && profile.samples.length > 200);
    for (const [lat,lng,height] of profile.samples) {
      assert.ok(within(lat,lng) && height>0 && height<12000);
    }
  }
  for (const key of ['rno','truckee']) {
    assert.equal(profiles[key].end,'Reno airport');
    assert.ok(results(key).every(c=>selectProfile(c,key)===key));
  }
  assert.ok(results('heavenly').every(c=>selectProfile(c,'heavenly')==='heavenly'));
});

test('Kingsbury climbs from the valley and descends to Lake Tahoe', () => {
  const heights = profiles.kingsbury.samples.map(s=>s[2]);
  assert.ok(heights[0] < 5000 && heights.at(-1) > 6200);
  assert.ok(Math.abs(Math.max(...heights)-7334)<100);
});
