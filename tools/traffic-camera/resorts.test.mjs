import test from 'node:test';
import assert from 'node:assert/strict';
import { catalog, results } from './catalog.mjs';
import { resorts, resortOf } from './resorts.mjs';
import { skiFeatures, skiView } from './heavenly.mjs';
import { skiProfiles } from './ski-profiles.mjs';
import { captureTime, loadPhoto } from './photos.mjs';

const meters = ([lat,lng],[y,x]) => Math.hypot((lat-y)*111100,(lng-x)*86600);
const areas = {palisades:['full','olympic','alpine'],kirkwood:['full','front','back']};
const counts = {palisades:[232,36],kirkwood:[72,12]};

for (const [id,views] of Object.entries(areas)) {
  test(id+' paths, lifts, camera locations and profiles refer to the same mountain',async()=>{
    const {tracks}=await resorts[id].load();
    assert.equal(new Set(tracks.flatMap(t=>t.ways)).size,tracks.flatMap(t=>t.ways).length);
    assert.ok(tracks.includes(skiProfiles[id]));
    const lines=skiFeatures(tracks).features;
    const runs=skiFeatures(tracks,'all',false).features;
    assert.deepEqual([runs.length,lines.length-runs.length],counts[id]);
    for (const grade of ['easy','intermediate','advanced','expert']) {
      const shown=skiFeatures(tracks,grade,false).features;
      assert.ok(shown.length && shown.every(f=>f.properties.grade===grade));
    }
    for (const [i,t] of tracks.entries()) {
      const {ways,name,samples,miles,grade}=t;
      assert.equal(lines[i].properties.key,ways[0]);
      assert.ok(name && miles>0 && samples.length>=3);
      assert.deepEqual(lines[i].geometry.coordinates,samples.map(([lat,lng])=>[lng,lat]));
      const up=samples.at(-1)[2]-samples[0][2];
      assert.ok(grade==='lift' ? up>0 : up<=0,name);
      for (const [j,p] of samples.entries()) {
        const [lat,lng,feet]=p;
        assert.ok(id==='palisades' ? lat>39.13 && lat<39.21 && lng> -120.30 && lng< -120.21 :
          lat>38.65 && lat<38.70 && lng> -120.10 && lng< -120.04,name);
        assert.ok(feet>5900 && feet<10000,name);
        if (j) assert.ok(meters(p,samples[j-1])<17,name);
      }
      for (const area of views) {
        const view=skiView(samples,360,360,area,id);
        assert.ok(view.center.every(Number.isFinite) && view.zoom>9 && view.zoom<=16.5);
        assert.ok(meters(view.center.slice().reverse(),samples[0])<miles*1610);
      }
    }
    const points=tracks.flatMap(t=>t.samples);
    for(const c of results(id)) {
      assert.equal(resortOf(c),id);
      assert.ok(Math.min(...points.map(p=>meters(p,[c.lat,c.lng])))<700,c.id);
    }
  });
}

test('the gondola connects both Palisades bases and lift and run called The Wall are distinct',async()=>{
  const {tracks:pal}=await resorts.palisades.load();
  const {tracks:kirk}=await resorts.kirkwood.load();
  const link=pal.find(t=>t.name==='Base to Base Gondola');
  assert.equal(link.grade,'lift');
  assert.ok(link.samples[0][0]>39.19 && link.samples.at(-1)[0]<39.17);
  assert.equal(pal.find(t=>t.name==='Mountain Run').ways[0],248606026);
  assert.deepEqual(kirk.filter(t=>t.name==='The Wall').map(t=>t.grade).sort(),['expert','lift']);
  assert.ok(kirk.find(t=>t.ways[0]===130100784).grade==='expert');
});

test('preview refresh preserves provider query parameters and panorama timestamps',async()=>{
  const img = {parentElement:{removeAttribute(){}}};
  const source=catalog.find(c=>c.id==='highcamp');
  await loadPhoto(img,source);
  const url=new URL(img.src);
  assert.equal(url.searchParams.get('cmd'),'poster');
  assert.equal(url.searchParams.get('oid'),'EMB_EIFC0000015B');
  assert.ok(url.searchParams.has('t'));
  assert.match(captureTime(1798446600),/Dec 28, 8:30 AM PT/);
});
