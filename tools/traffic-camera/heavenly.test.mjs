import test from 'node:test';
import assert from 'node:assert/strict';
import { tracks } from './heavenly-data.mjs';
import { skiFeatures, skiView } from './heavenly.mjs';
import { results } from './catalog.mjs';

const find = name => tracks.find(t=>t.name===name);
const meters = ([lat,lng],[y,x]) => Math.hypot((lat-y)*111100,(lng-x)*86600);

test('Heavenly track links are distinct and the geometry and ground profiles stay together', () => {
  const wayIds=tracks.flatMap(t=>t.ways);
  assert.equal(new Set(wayIds).size,wayIds.length);
  const {features}=skiFeatures(tracks);
  assert.equal(features.length,tracks.length);
  for (const [i,t] of tracks.entries()) {
    const {samples,grade,name,miles}=t;
    const f=features[i];
    assert.equal(f.properties.key,t.ways[0]);
    assert.ok(name && miles>0 && samples.length>=3);
    assert.ok(['easy','intermediate','advanced','expert','park','lift'].includes(grade));
    assert.deepEqual(f.geometry.coordinates,samples.map(([lat,lng])=>[lng,lat]));
    for (const [j,p] of samples.entries()) {
      const [lat,lng,h]=p;
      assert.ok(lat>38.90 && lat<38.97 && lng>-119.96 && lng< -119.87, name);
      assert.ok(h>5900 && h<10400, name);
      if (j) assert.ok(meters(p,samples[j-1])<17, name);
    }
    const change=samples.at(-1)[2]-samples[0][2];
    assert.ok(grade==='lift' ? change>0 : change<=0,name);
    const view=skiView(samples,360,360);
    assert.ok(view.center.every(Number.isFinite) && view.zoom>10 && view.zoom<=16.5);
  }
});

test('filtering by difficulty and hiding lifts retain only the requested lines', () => {
  for (const g of ['easy','intermediate','advanced','expert','park']) {
    const {features}=skiFeatures(tracks,g,false);
    assert.ok(features.length && features.every(f=>f.properties.grade===g));
    const withLifts=skiFeatures(tracks,g,true).features;
    assert.equal(withLifts.length,features.length+tracks.filter(t=>t.grade==='lift').length);
  }
  assert.ok(skiFeatures(tracks,'all',false).features.every(f=>f.properties.grade!=='lift'));
  assert.equal(find('Ridge Run').ways[0],313466690);
  assert.equal(find('Ridge Run').grade,'intermediate');
  assert.equal(find('Hogsback · 1').grade,'expert');
  assert.equal(find('Boulder Chute').grade,'intermediate');
  for (const side of ['full','ca','nv']) assert.ok(Number.isFinite(skiView(null,320,350,side).zoom));
});

test('existing camera sites align with the appropriate lift or lodge area', () => {
  const locations = Object.fromEntries(results('heavenly').map(c=>[c.id,[c.lat,c.lng]]));
  const dipper = find('Dipper Express').samples;
  assert.ok(meters(locations.heavenlydipper,dipper.at(-1))<5);
  assert.ok(meters(locations.heavenlytram,find('Aerial Tramway').samples.at(-1))<5);
  assert.ok(meters(locations.heavenlyeastpeak,dipper[0])<200);
  assert.ok(Math.min(...find('Heavenly Gondola').samples.map(p=>meters(locations.heavenlymidstation,p)))<100);
});
