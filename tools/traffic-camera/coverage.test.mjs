import test from 'node:test';
import assert from 'node:assert/strict';
import { drives, cellSites } from './drives.mjs';
import { results, cameraHash, filters } from './catalog.mjs';
import { selectProfile } from './relief.mjs';
import { routeFeatures, sectionAt, siteFeatures, endpointFeatures, colors } from './coverage.mjs';
import { readFileSync } from 'node:fs';
import { cellAt } from './snow-data.mjs';

const snow = JSON.parse(readFileSync(new URL('./api/snow/latest.json',import.meta.url)));
const near = ([lat,lng],y,x) => Math.hypot(lat-y,lng-x) < .02;

test('all six drives have public city endpoints, camera lists, snow and profiles', () => {
  assert.deepEqual(Object.keys(drives).sort(),['sf50','sf80','sf88','sj50','sj80','sj88']);
  for (const [key,drive] of Object.entries(drives)) {
    assert.ok(filters.includes(key));
    assert.equal(drive.start,'Gardnerville');
    assert.ok(near(drive.samples[0],38.94,-119.75));
    assert.ok(key.startsWith('sj') ? near(drive.samples.at(-1),37.338,-121.888) :
      near(drive.samples.at(-1),37.779,-122.418));
    assert.deepEqual(endpointFeatures(drive).features.map(f=>f.properties.name),[drive.start,drive.end]);
    const [y,x] = {'88':[38.695,-119.991], '50':[38.81,-120.03], '80':[39.34,-120.34]}[key.slice(2)];
    assert.ok(drive.samples.some(s=>near(s,y,x)),key);
    assert.ok(drive.samples.every(([lat,lng])=>cellAt(snow,{lat,lng})>=0));
    const rows = results(key);
    assert.equal(rows.length,new Set(rows).size);
    assert.ok(rows.some(c=>c.area===drive.end));
    assert.ok(rows.every(c=>selectProfile(c,key)===key));
    assert.equal(cameraHash(key,rows[0]),'#'+key);
    assert.equal(cameraHash(key,rows[1]),'#'+key+'/'+rows[1].id);
  }
});

test('colored road sections meet and each mile selects the corresponding segment', () => {
  for (const drive of Object.values(drives)) {
    const lines = routeFeatures(drive).features;
    assert.equal(drive.sections[0][0],0);
    assert.equal(drive.sections.at(-1)[1],drive.samples.length-1);
    assert.ok(drive.sections.some(s=>s[2]==='gap'));
    for (const [i,section] of drive.sections.entries()) {
      const [start,end,status,name] = section;
      assert.ok(end>start && name && colors[status]);
      assert.equal(sectionAt(drive,start),section);
      assert.equal(sectionAt(drive,end-1),section);
      assert.equal(lines[i].properties.status,status);
      assert.equal(lines[i].geometry.coordinates.length,end-start+1);
      if (i) {
        assert.equal(drive.sections[i-1][1],start);
        assert.deepEqual(lines[i-1].geometry.coordinates.at(-1),lines[i].geometry.coordinates[0]);
      }
    }
    assert.equal(sectionAt(drive,drive.samples.length-1),drive.sections.at(-1));
  }
});

test('cell site locations are distinct and associated only with nearby routes', () => {
  assert.equal(new Set(cellSites.map(([x,y])=>x+','+y)).size,cellSites.length);
  for (const drive of Object.values(drives)) {
    const sites = siteFeatures(drive).features;
    assert.ok(sites.length);
    for (const site of sites) {
      assert.match(site.properties.calls,/^[A-Z0-9, ]+$/);
      const [x,y] = site.geometry.coordinates;
      assert.ok(drive.samples.some(([lat,lng]) =>
        69*Math.hypot(lat-y,Math.cos(y*Math.PI/180)*(lng-x))<5.1));
    }
  }
});
