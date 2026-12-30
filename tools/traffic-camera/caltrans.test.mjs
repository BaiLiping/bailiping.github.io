import test from 'node:test';
import assert from 'node:assert/strict';
import { isOutageCard, alternatives } from './caltrans.mjs';
import { catalog } from './catalog.mjs';

test('bright snow, dark images and a single blue caption do not trigger the Caltrans notice', () => {
  const pixels=new Uint8ClampedArray(320*220*4);
  assert.equal(isOutageCard(pixels),false);
  pixels.fill(255);
  assert.equal(isOutageCard(pixels),false);
  function stripe(start) {
    for (let y=start;y<start+12;y++)
      for (let x=60;x<260;x++) pixels.set([0,0,131,255],4*(320*y+x));
  }
  stripe(94);
  assert.equal(isOutageCard(pixels),false);
  stripe(132);
  assert.equal(isOutageCard(pixels),true);
  pixels.fill(0,0,4*320*60);
  assert.equal(isOutageCard(pixels),false);
});

test('outage options prefer the same highway and exclude the original and remote views', () => {
  const lake=catalog.find(c=>c.id==='hwy80atdonnerlake');
  const choices=alternatives(lake,catalog);
  assert.equal(choices[0].camera.id,'hwy80atdonnersummit');
  assert.ok(choices[0].miles>3 && choices[0].miles<4);
  assert.ok(choices.length<=4);
  for (const {camera,miles} of choices) {
    assert.ok(camera.photo && camera.provider==='Caltrans' && camera.id!==lake.id);
    assert.ok(miles<=(camera.road===lake.road ? 18 : 4));
  }
  assert.deepEqual(alternatives(lake,[lake,{...lake,lat:lake.lat+.5,id:'far'}]),[]);
});
