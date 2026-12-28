import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { coverage, sceneStyle } from './scene-style.mjs';
import { catalog } from './catalog.mjs';
import { profiles } from './profiles.mjs';
import { drives } from './drives.mjs';

function xyz(lng, lat, z) {
  return [
    Math.floor((lng+180) / 360 * 2**z),
    Math.floor((1-Math.asinh(Math.tan(lat*Math.PI/180))/Math.PI) * 2**(z-1)),
  ];
}

test('the 3D terrain covers all cameras and every route sample', () => {
  const [west,south,east,north] = coverage;
  const inside = (lat,lng) => lat >= south && lat <= north && lng >= west && lng <= east;
  for (const c of catalog) assert.ok(inside(c.lat,c.lng), c.id);
  for (const p of Object.values({...profiles,...drives})) {
    assert.ok(p.samples.every(([lat,lng]) => inside(lat,lng)), p.title);
  }
});

test('each advertised terrain tile is a local RGB PNG of the correct size', () => {
  const {minzoom,maxzoom,tileSize,tiles,encoding} = sceneStyle(true,1).sources.surface;
  const [west,south,east,north] = coverage;
  assert.equal(encoding, 'terrarium');
  for (let z=minzoom; z<=maxzoom; z++) {
    const [x0,y0] = xyz(west,north,z), [x1,y1] = xyz(east,south,z);
    for (let x=x0; x<=x1; x++) for (let y=y0; y<=y1; y++) {
      const file = new URL(tiles[0].replace('{z}',z).replace('{x}',x).replace('{y}',y));
      const data = readFileSync(file);
      assert.equal(data.readUInt32BE(0),0x89504e47);
      assert.equal(data.readUInt32BE(16),tileSize);
      assert.equal(data.readUInt32BE(20),tileSize);
      assert.equal(data[24],8);
      assert.equal(data[25],2);
    }
  }
});

test('changing vertical scale does not change height data or colors', () => {
  const flat = sceneStyle(true,1);
  const raised = sceneStyle(true,3);
  assert.equal(raised.terrain.exaggeration,3);
  assert.deepEqual(raised.sources.surface,flat.sources.surface);
  assert.deepEqual(raised.layers,flat.layers);
  assert.notEqual(raised.terrain.source,raised.layers.find(l=>l.type==='hillshade').source);
});
