import test from 'node:test';
import assert from 'node:assert/strict';
import { drives, cellSites } from './drives.mjs';
import { results, cameraHash, filters } from './catalog.mjs';
import { selectProfile } from './relief.mjs';
import { routeFeatures, sectionAt, siteFeatures, endpointFeatures, colors, gapFeatures,
  reverseDrive, cityRoute, driveLabels, passIndex, approachFor, baseRoute, routeFor,
  nearestCamera } from './coverage.mjs';
import { readFileSync } from 'node:fs';
import { cellAt } from './snow-data.mjs';
import { profiles } from './profiles.mjs';

const snow = JSON.parse(readFileSync(new URL('./api/snow/latest.json',import.meta.url)));
const near = ([lat,lng],y,x) => Math.hypot(lat-y,lng-x) < .02;

test('opening map shows the union of route gap cells without counting shared cells twice', () => {
  const areas = features => features.filter(f=>f.geometry.type==='Polygon').map(f=>JSON.stringify(f.geometry.coordinates));
  const all = areas(gapFeatures().features);
  const individual = Object.values(drives).flatMap(d=>areas(gapFeatures(d).features));
  assert.ok(all.length > 0 && individual.length > all.length);
  assert.equal(new Set(all).size,all.length);
  assert.deepEqual(new Set(all),new Set(individual));
});

test('only shared gaps get road highlights and closed cell boundaries on each route', () => {
  for (const drive of Object.values(drives)) {
    const {features} = gapFeatures(drive);
    assert.equal(features.filter(f=>f.geometry.type==='LineString').length,
      drive.sections.filter(s=>s[2]==='gap').length);
    for (const {properties,geometry} of features) {
      assert.equal(properties.key,drive.id);
      assert.equal(drive.sections[properties.section][2],'gap');
      if (geometry.type==='Polygon') {
        const [ring] = geometry.coordinates;
        assert.equal(ring.length,7);
        assert.deepEqual(ring[0],ring.at(-1));
        assert.ok(ring.every(([x,y])=>x>-123 && x<-119 && y>37 && y<40));
      }
    }
  }
});

test('all drives start at the RNO terminal and reach the selected city via the chosen pass', () => {
  assert.deepEqual(Object.keys(drives).sort(),
    ['sf50','sf80','sf88','sj108','sj108h','sj120','sj120h','sj120j2','sj4','sj4h','sj50','sj50h',
      'sj80','sj80a','sj80h','sj88','sj88h','sj89','sj89h']);
  for (const [key,drive] of Object.entries(drives)) {
    const base = baseRoute(key);
    assert.ok(filters.includes(key));
    assert.equal(drive.start,'Reno airport');
    assert.deepEqual(drive.samples[0],profiles.rno.samples.at(-1));
    assert.deepEqual(drive.samples[0],profiles.truckee.samples.at(-1));
    assert.ok(near(drive.samples[0],39.50553,-119.77578));
    assert.ok(key.startsWith('sj') ? near(drive.samples.at(-1),37.338,-121.888) :
      near(drive.samples.at(-1),37.779,-122.418));
    assert.deepEqual(endpointFeatures(drive).features.map(f=>f.properties.name),[drive.start,drive.end]);
    const [y,x] = {'88':[38.695,-119.991], '50':[38.81,-120.03], '80':[39.34,-120.34],
      '4':[38.5443,-119.8119], '89':[38.6754,-119.62146],
      '108':[38.3279,-119.63718], '120':[37.9108,-119.25788]}[base.slice(2)];
    assert.ok(drive.samples.some(s=>near(s,y,x)),key);
    assert.ok(drive.samples.every(([lat,lng])=>cellAt(snow,{lat,lng})>=0));
    const rows = results(key);
    assert.equal(rows[0].id,'7780');
    assert.ok(rows[0].name.includes('Reno airport'));
    assert.ok(!rows.some(c=>c.id==='bigdaddyshwy395'));
    if (base.endsWith('80')) {
      assert.equal(rows[1].id,'7778');
      assert.ok(drive.samples.slice(0,200).every(([lat])=>lat>39.44));
    } else {
      assert.equal(rows[1].id,'7788');
      assert.ok(rows.some(c=>c.id==='7886'));
      assert.ok(drive.samples[200][0]<39.4);
    }
    if (base.endsWith('50')) assert.ok(rows.some(c=>c.id==='7853'));
    assert.equal(rows.length,new Set(rows).size);
    // The final I-680 stretch into San Jose has only stills after Sheridan Road.
    const lastArea=key.startsWith('sj') && !key.endsWith('h') ? 'Fremont' : drive.end;
    assert.equal(rows.at(-1).area,lastArea,key);
    assert.ok(rows.every(c=>selectProfile(c,key)===key));
    assert.equal(cameraHash(key,rows[0]),'#'+key);
    assert.equal(cameraHash(key,rows[1]),'#'+key+'/'+rows[1].id);
  }
});

test('both San Jose approaches connect to every crossing, preserving legacy links and camera order', () => {
  for (const code of ['88','50','80','4','89','108','120']) {
    for (const approach of ['altamont','hamilton']) {
      const base = 'sj'+code;
      const id = routeFor(base,approach);
      const drive = reverseDrive(drives[id]);
      assert.equal(baseRoute(id),base);
      assert.equal(approachFor(id),approach);
      assert.equal(cityRoute('sj',id),id);
      assert.equal(drives[id].crossing,drives[base].crossing);
      const ham = approach === 'hamilton';
      const rows = results(id,'',true);
      assert.equal(rows.some(c=>c.id==='12ebi580woflynnroad'),!ham);
      assert.equal(rows.some(c=>c.id==='105nbi5delpuertocanyonrd'),ham);
      assert.equal(rows.some(c=>c.id==='hamcam1'),ham);
      if (ham) assert.deepEqual(rows.slice(0,4).map(c=>c.id),
        ['tvc70us101alumrockavenue','hamcam1','hamcam2','105nbi5delpuertocanyonrd']);
      const names = driveLabels(drive).features.map(f=>f.properties.name);
      assert.equal(names.includes('Mount Hamilton'),ham);
      assert.equal(names.includes('Altamont Pass'),!ham);
      assert.equal(names.includes('Del Puerto Canyon'),ham);
      const stops = ham ? [[37.3414,-121.6429],[37.4661,-121.2535],[37.4673,-121.1836]] :
        [[37.71948,-121.66043],[37.76474,-121.41308]];
      let prev = -1;
      for (const [y,x] of stops) {
        const index = passIndex(drive,[x,y]);
        assert.ok(index>prev && near(drive.samples[index],y,x),id);
        prev = index;
      }
      // The airport camera is on Plumb Lane, outside the I-80 terminal loop.
      for (const c of rows.slice(0,-1)) {
        assert.ok(drive.samples.some(([lat,lng]) =>
          69*Math.hypot(lat-c.lat,Math.cos(lat*Math.PI/180)*(lng-c.lng)) < .3),id+' '+c.id);
      }
    }
  }
  assert.equal(approachFor('sj80'),'benicia');
  assert.equal(routeFor('sj80','benicia'),'sj80');
  assert.equal(cityRoute('sf','sj80h'),'sf80');
  assert.equal(cityRoute('sf','sj80a'),'sf80');
  assert.equal(cityRoute('sf','sj120h'),'sf50');
  assert.equal(routeFor('sf80','hamilton'),'sf80');
});

test('CR J2 is only a Tioga alternative and follows Tesla and Corral Hollow roads', () => {
  const id = 'sj120j2', drive = reverseDrive(drives[id]);
  assert.equal(baseRoute(id),'sj120');
  assert.equal(approachFor(id),'j2');
  assert.equal(routeFor('sj120','j2'),id);
  for (const base of ['sj4','sj89','sj80','sj88','sj50','sj108','sf50']) {
    assert.equal(routeFor(base,'j2'),base);
  }
  assert.equal(cityRoute('sj',id),id);
  assert.equal(cityRoute('sf',id),'sf50');
  assert.equal(drive.crossing,drives.sj120.crossing);
  assert.deepEqual(driveLabels(drive).features.slice(2).map(f=>f.properties.name),
    ['Tioga Pass','Corral Hollow Pass']);
  let prev = -1;
  for (const coord of [[-121.719,37.66508],[-121.610423,37.648965],[-121.51314,37.62997],
      [-121.45675,37.67234],[-121.45298,37.71966],[-120.282966,37.824318],[-119.257885,37.910783]]) {
    const i = passIndex(drive,coord);
    const [y,x] = drive.samples[i];
    assert.ok(i>prev && Math.hypot(y-coord[1],x-coord[0])<.001);
    prev=i;
  }
  const rows = results(id,'',true);
  assert.deepEqual(results(id,'CR J2').map(c=>c.id),['116wb580corralhollowrd']);
  assert.ok(rows.some(c=>c.id==='144ebmpa120buckmeadows'));
  assert.ok(!rows.some(c=>['hamcam1','hamcam2','12ebi580woflynnroad'].includes(c.id)));
  assert.ok(rows.slice(0,-1).every(c=>drive.samples.some(([lat,lng])=>
    69*Math.hypot(lat-c.lat,Math.cos(lat*Math.PI/180)*(lng-c.lng)) < .3)));
});

test('CA-4 connects San Jose to RNO via Stockton, Arnold, Ebbetts Pass and Markleeville', () => {
  const drive = reverseDrive(drives.sj4);
  const rows = results('sj4','',true);
  const stops = [[37.95,-121.276],[38.2552,-120.352],[38.5443,-119.8119],[38.694,-119.78]];
  let prev = -1;
  for (const [y,x] of stops) {
    const i = drive.samples.findIndex(sample=>near(sample,y,x));
    assert.ok(i > prev);
    prev = i;
  }
  const peak = drive.samples.reduce((a,b) => a[2] > b[2] ? a : b);
  assert.ok(near(peak,...stops[2]) && Math.abs(peak[2]-8732)<50);
  assert.deepEqual(results('sj4','CA-4',true).map(c=>c.id),
    ['71wb4wilsonway','72wb4filbert','166eb4eosr99','167wb4eojacktonerd','arnold','bearvalley']);
  assert.ok(rows.every(c => drive.samples.some(([lat,lng]) =>
    69*Math.hypot(lat-c.lat,Math.cos(lat*Math.PI/180)*(lng-c.lng)) < .3)), 'on-route cameras');
  assert.equal(cityRoute('sf','sj4'),'sf50');
  assert.equal(cityRoute('sf','sj88'),'sf88');
  assert.equal(cityRoute('sj','all'),'sj88');
});

test('Alpine County cameras follow the correct highway and driving order on each crossing', () => {
  for (const [id,drive] of Object.entries(drives)) {
    const rows=results(id);
    for (const [camera, crossings] of [['hopevalley',['sj88','sf88']],['bearvalley',['sj4','sj89']]]) {
      const index=rows.findIndex(c=>c.id===camera);
      assert.equal(index!==-1,crossings.includes(baseRoute(id)),id);
      if (index===-1) continue;
      const c=rows[index];
      const station=row=>passIndex(drive,[row.lng,row.lat]);
      assert.ok(station(rows[index-1])<station(c) && station(c)<station(rows[index+1]));
      assert.ok(near(drive.samples[station(c)],c.lat,c.lng));
      assert.equal(results(id,'',true).at(-index-1).id,camera);
    }
  }
});

test('seasonal routes follow the selected passes, with a separate zoom target for each', () => {
  const expected = {
    sj4: ['Ebbetts Pass'], sj89: ['Ebbetts Pass','Monitor Pass'],
    sj108: ['Sonora Pass'], sj120: ['Tioga Pass'],
  };
  for (const [id,names] of Object.entries(expected)) {
    const drive = reverseDrive(drives[id]);
    const passes = driveLabels(drive).features.slice(2,2+names.length);
    assert.deepEqual(driveLabels(drives[id+'h']).features.slice(2,2+names.length),passes);
    assert.deepEqual(passes.map(p=>p.properties.name),names);
    let previous = -1;
    for (const {geometry} of passes) {
      const [x,y] = geometry.coordinates;
      const i = passIndex(drive,geometry.coordinates);
      const [lat,lng] = drive.samples[i];
      assert.ok(i>previous && Math.hypot(lat-y,lng-x)<.001);
      previous = i;
    }
    const rows = results(id,'',true);
    assert.equal(rows.some(c=>c.id==='7839'),id!=='sj4');
    assert.equal(rows.some(c=>c.id==='arnold'),id==='sj4'||id==='sj89');
    assert.equal(rows.some(c=>c.id==='strawberry'),id==='sj108');
    assert.ok(!rows.some(c=>c.id==='us395conwaysummit'));
    assert.equal(rows.some(c=>c.id==='leevining'),id==='sj120');
    assert.ok(rows.every(c => drive.samples.some(([lat,lng]) =>
      69*Math.hypot(lat-c.lat,Math.cos(lat*Math.PI/180)*(lng-c.lng)) < .3)), id);
    assert.equal(cityRoute('sf',id),'sf50');
  }
  assert.ok(!drives.sj89.samples.some(s=>near(s,38.694,-119.78)));
  assert.ok(drives.sj120.samples.some(s=>near(s,37.9501,-119.1132)));
  assert.ok(drives.sj120.samples.some(s=>near(s,37.8243,-120.283)));
});

test('reversing a drive keeps camera links, road samples and coverage cells aligned', () => {
  for (const original of Object.values(drives)) {
    const drive = reverseDrive(original);
    const rows = results(drive.id,'',true);
    assert.deepEqual(rows,results(drive.id).reverse());
    assert.equal(rows.at(-1).id,'7780');
    assert.equal(cameraHash(drive.id,rows[0],true),'#'+drive.id);
    assert.equal(cameraHash(drive.id,rows.at(-1),true),'#'+drive.id+'/7780');
    assert.equal(drive.start,original.end);
    assert.equal(drive.end,'Reno airport');
    assert.deepEqual(drive.samples,original.samples.slice().reverse());
    const last = drive.samples.length-1;
    for (const [i,[start,end,status,name]] of drive.sections.entries()) {
      assert.deepEqual(original.sections.at(-i-1),[last-end,last-start,status,name]);
    }
    for (const {properties} of gapFeatures(drive).features)
      assert.equal(drive.sections[properties.section][2],'gap');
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

test('all route camera shortcuts follow the selected road and direction', () => {
  for (const drive of Object.values(drives)) {
    const rows=results(drive.id);
    const reversed=reverseDrive(drive);
    assert.equal(rows.some(c=>c.id==='leevining'),baseRoute(drive.id)==='sj120');
    for (const [a,b,status] of drive.sections) {
      if (status!=='gap') continue;
      const midpoint=(a+b)/2;
      const first=nearestCamera(drive,midpoint);
      const back=nearestCamera(reversed,drive.samples.length-1-midpoint);
      assert.ok(rows.some(c=>c.id===first.camera.id));
      assert.ok(first.camera.stream || first.camera.embed);
      assert.equal(first.camera.id,back.camera.id,drive.id);
      assert.ok(Math.abs(first.miles+back.miles)<1e-6,drive.id);
    }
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
