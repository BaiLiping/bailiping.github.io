import test from 'node:test';
import assert from 'node:assert/strict';
import { alertFrame, loadPhoto } from './photos.mjs';

const record = (slug, pan, id = '57617243-1b23-11f0-8845-02420a0001ad') => ({
  id, camera_slug:slug, az_current:pan, last_update_at:'2026-12-29T17:42:01Z',
});

test('fire frames use the selected site, Pacific time and a normalized heading', t => {
  const genoa=record('nv-genoa-peak-1',264.93,'1d30611a-f007-4dac-b8d6-f0e720370567');
  const minden=record('nv-minden-1',104.08);
  const rows=[genoa,minden];
  t.mock.method(Date,'now',()=>Date.parse('2026-12-29T17:43:01Z'));
  const full=alertFrame(rows,minden.camera_slug);
  assert.equal(full.label,'Image · Dec 29, 2026, 9:42 AM PT · E (104°)');
  assert.equal(full.stale,false);
  const url = new URL(full.src);
  assert.equal(url.origin,'https://s3-us-west-2.amazonaws.com');
  assert.equal(url.pathname,'/awf-data-public-prod/'+minden.id+'/latest_full.jpg');
  assert.equal(Number(url.searchParams.get('t')),Date.parse(minden.last_update_at)/1000);
  assert.match(alertFrame(rows,genoa.camera_slug).label,/W \(265°\)$/);
  genoa.az_current=-5;
  assert.match(alertFrame(rows,genoa.camera_slug).label,/N \(355°\)$/);
  genoa.az_current=null;
  genoa.last_update_at='2026-07-12T04:20:00Z';
  const older=alertFrame(rows,genoa.camera_slug,true);
  assert.equal(older.label,'Older image · Jul 11, 2026, 9:20 PM PT');
  assert.equal(older.stale,true);
  assert.ok(older.src.includes('/'+genoa.id+'/latest_thumb.jpg?'));
  assert.throws(()=>alertFrame([],genoa.camera_slug));
  assert.throws(()=>alertFrame([{...genoa,id:'../wrong'}],genoa.camera_slug));
  assert.throws(()=>alertFrame([{...genoa,last_update_at:null}],genoa.camera_slug));
});

test('the fire cameras share a request and a delayed response cannot replace a different camera', async t => {
  const rows=[record('nv-genoa-peak-1',265),record('nv-minden-1',104)];
  let resolve;
  const pending=new Promise(done=>{resolve=done;});
  const get=t.mock.method(globalThis,'fetch',()=>pending);
  const image=()=>({parentElement:{removeAttribute(){}},dataset:{}});
  const first=image(), second=image();
  const genoa=loadPhoto(first,{firecam:rows[0].camera_slug});
  const minden=loadPhoto(second,{firecam:rows[1].camera_slug},true);
  await loadPhoto(first,{photo:'https://example.org/new.jpg',poster:true});
  resolve({ok:true,json:async()=>({features:rows.map(properties=>({properties}))})});
  await Promise.all([genoa,minden]);
  assert.equal(get.mock.calls.length,1);
  assert.equal(first.src,'https://example.org/new.jpg');
  assert.equal(second.src,alertFrame(rows,rows[1].camera_slug,true).src);
});
