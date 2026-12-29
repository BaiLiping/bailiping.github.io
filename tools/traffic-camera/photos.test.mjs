import test from 'node:test';
import assert from 'node:assert/strict';
import { alertFrame, loadPhoto } from './photos.mjs';

const record = (id, pan) => ({
  site:{id}, position:{pan},
  image:{time:'2026-12-29T17:42:01Z',
    url:'https://img.cdn.prod.alertwest.com/data/img/'+id+'/2026/12/29/frame.jpg'},
});

test('fire camera images follow the selected site and use Pacific time and current headings', () => {
  const genoa=record('18268','264.93'), minden=record('15870','104.08');
  const rows=[genoa,minden];
  assert.deepEqual(alertFrame(rows,'15870'),{src:minden.image.url,label:'Image · Dec 29, 9:42 AM PT · E (104°)'});
  assert.match(alertFrame(rows,'18268').label,/W \(265°\)$/);
  genoa.position.pan=null;
  genoa.image.time='2026-07-12T04:20:00Z';
  assert.equal(alertFrame(rows,'18268').label,'Image · Jul 11, 9:20 PM PT');
  assert.throws(()=>alertFrame([], '18268'));
  assert.throws(()=>alertFrame([{...genoa,image:minden.image}],'18268'));
  genoa.image.url='https://example.org/data/img/18268/bad.jpg';
  assert.throws(()=>alertFrame(rows,'18268'));
});

test('the fire cameras share a request and a delayed response cannot replace a different camera', async t => {
  const rows=[record('18268','265'),record('15870','104')];
  let resolve;
  const pending=new Promise(done=>{resolve=done;});
  const get=t.mock.method(globalThis,'fetch',()=>pending);
  const image=()=>({parentElement:{removeAttribute(){}},dataset:{}});
  const first=image(), second=image();
  const genoa=loadPhoto(first,{alertId:'18268'});
  const minden=loadPhoto(second,{alertId:'15870'});
  await loadPhoto(first,{photo:'https://example.org/new.jpg',poster:true});
  resolve({ok:true,json:async()=>rows});
  await Promise.all([genoa,minden]);
  assert.equal(get.mock.calls.length,1);
  assert.equal(first.src,'https://example.org/new.jpg');
  assert.equal(second.src,rows[1].image.url);
});
