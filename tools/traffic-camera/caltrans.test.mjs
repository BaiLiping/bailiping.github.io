import test from 'node:test';
import assert from 'node:assert/strict';
import { hasLivePlaylist, isOutageCard } from './caltrans.mjs';
import { catalog, nearby, nearbyVideo } from './catalog.mjs';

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

test('outage links favor the same highway and exclude failed, image-only and remote views', () => {
  const lake=catalog.find(c=>c.id==='hwy80atdonnerlake');
  const choice=nearbyVideo(lake,'all');
  assert.equal(choice.href,'#camera/hwy80atdonnersummit');
  assert.match(choice.text,/I-80 .*Donner Summit .*3\.\d mi/);
  assert.notEqual(nearbyVideo(lake,'all',new Set(['hwy80atdonnersummit']))?.href,choice.href);
  const still={...lake,stream:undefined,id:'image'};
  assert.equal(nearby(lake,new Set(),[lake,still,{...lake,lat:lake.lat+.5,id:'far'}]),undefined);
});

test('a nearby HLS feed must offer a segment in a live playlist', async t => {
  const master='https://example.org/cam/playlist.m3u8';
  const playlist='#EXTM3U\n#EXTINF:10,\npart.ts\n';
  const signal=new AbortController().signal;
  const get=t.mock.method(globalThis,'fetch',async () => new Response(playlist));
  get.mock.mockImplementationOnce(async () =>
    new Response('#EXTM3U\r\n#EXT-X-STREAM-INF:BANDWIDTH=200000\r\ncurrent.m3u8\r\n'));
  assert.equal(await hasLivePlaylist(master,signal),true);
  assert.equal(String(get.mock.calls[1].arguments[0]),'https://example.org/cam/current.m3u8');
  for (const body of ['<html>Unavailable</html>',playlist+'#EXT-X-ENDLIST','#EXTM3U\n#EXTINF:10,\n']) {
    get.mock.mockImplementationOnce(async () => new Response(body));
    assert.equal(await hasLivePlaylist(master,signal),false);
  }
  get.mock.mockImplementationOnce(async () => new Response('',{status:404}));
  assert.equal(await hasLivePlaylist(master,signal),false);
});

test('changing cameras cancels a pending video recommendation', async t => {
  const get=t.mock.method(globalThis,'fetch',(_, {signal})=>new Promise((resolve,reject)=>{
    signal.addEventListener('abort',()=>reject(signal.reason));
  }));
  const controller=new AbortController();
  const pending=hasLivePlaylist('https://example.org/play.m3u8',controller.signal);
  controller.abort();
  assert.equal(await pending,false);
  assert.equal(await hasLivePlaylist('https://example.org/play.m3u8',controller.signal),false);
  assert.equal(get.mock.callCount(),1);
});
