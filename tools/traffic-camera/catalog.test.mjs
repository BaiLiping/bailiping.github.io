import test from 'node:test';
import assert from 'node:assert/strict';
import {cameraHash, catalog, filters, groupPoints, milesBetween, nearby, nearbyVideo, results, unlistedCamera} from './catalog.mjs';

test('each public view has a unique camera link and a matching Google Maps point', () => {
  assert.equal(new Set(catalog.map(c => c.id)).size, catalog.length);
  assert.equal(new Set(catalog.map(c => c.url)).size, catalog.length);
  const fields = ['id','lat','lng','name','road','area','provider','query','url','photo',
    'stream','preview','embed','groups','google','search','feet','resortIndex','poster',
    'videoOnly','approach','firecam'];
  for (const c of catalog) {
    assert.ok(Object.keys(c).every(key => fields.includes(key)));
    assert.ok(c.lat > 37 && c.lat < 40 && c.lng > -123 && c.lng < -119);
    assert.ok(c.name && c.road && c.area);
    assert.notEqual(c.url,c.photo,c.id);
    assert.doesNotMatch(new URL(c.url).pathname,/\.(jpe?g|png|gif|webp|m3u8)$/i,c.id);
    const google = new URL(c.google);
    assert.equal(google.origin, 'https://www.google.com');
    assert.equal(google.searchParams.get('query'), [c.lat,c.lng].join(','));
    for (const url of [c.url,c.photo,c.stream,c.embed].filter(Boolean)) {
      assert.equal(new URL(url).protocol, 'https:');
    }
    assert.ok(Number.isFinite(c.feet) && c.feet >= -50 && c.feet < 12000);
    if (c.videoOnly) {
      assert.equal(c.photo,undefined);
      assert.ok(c.embed || c.stream);
    }
    if (c.firecam) {
      assert.equal(c.provider,'ALERTWildfire');
      const viewer = new URL(c.url);
      assert.equal(viewer.hostname,'www.alertwildfire.org');
      assert.equal(viewer.searchParams.get('currentFirecam'),c.firecam);
      assert.equal(viewer.searchParams.get('pinned'),c.firecam);
      assert.equal(viewer.searchParams.get('viewMode'),'Grid');
      assert.equal(c.photo,undefined);
    } else if (c.id==='johnsonmeadow') {
      const video = new URL(c.url).searchParams.get('v');
      assert.equal(c.provider,'SeeTahoe');
      assert.equal(new URL(c.embed).pathname,'/embed/'+video);
      assert.equal(new URL(c.preview).pathname,'/vi/'+video+'/maxresdefault_live.jpg');
    } else if (c.id==='baybridge') {
      const video = new URL(c.url).searchParams.get('v');
      assert.equal(c.provider,'ABC7 Bay Area');
      assert.equal(new URL(c.embed).hostname,'www.youtube.com');
      assert.equal(new URL(c.embed).pathname,'/embed/'+video);
      assert.equal(new URL(c.preview).pathname,'/vi/'+video+'/maxresdefault_live.jpg');
    } else if (c.id==='carsoncitycam') {
      assert.equal(c.url,'https://carsoncitycam.com/#presets-grid');
      assert.equal(new URL(c.embed).hostname,'www.youtube.com');
      assert.equal(new URL(c.preview).pathname.split('/')[2],new URL(c.embed).pathname.split('/')[2]);
    } else if (c.id==='mindenairport') {
      assert.equal(new URL(c.url).hostname,'hdontap.com');
      assert.equal(new URL(c.preview).hostname,'storage.hdontap.com');
      assert.equal(c.embed,undefined);
    } else if (c.id==='hopevalley') {
      assert.equal(c.url,'https://www.desolationhotel.com/hope-valley/live-stream');
      const player=new URL(c.embed);
      assert.equal(player.origin+player.pathname,'https://www.youtube.com/embed/live_stream');
      assert.equal(player.searchParams.get('channel'),'UCcdgoCyjN0TFSXycjkridBQ');
      assert.match(c.preview,/^https:\/\/i\.ytimg\.com\/vi\/[^/]+\/maxresdefault_live\.jpg$/);
    } else if (c.id==='bearvalley') {
      assert.equal(c.url,'https://www.bvadventures.com/webcam');
      assert.equal(new URL(c.embed).hostname,'player.castr.com');
      assert.equal(c.videoOnly,true);
    } else if (c.id==='leevining') {
      assert.equal(c.url,'https://murpheysyosemite.com/live-webcam');
      assert.equal(new URL(c.embed).hostname,'rtsp.me');
    } else if (c.provider === 'Roundshot') {
      assert.equal(c.photo,c.url+'structure.json');
      assert.equal(new URL(c.url).hostname,'palisadestahoe.roundshot.com');
    } else if (c.provider === 'Palisades Tahoe') {
      assert.equal(new URL(c.url).hostname,'www.palisadestahoe.com');
      assert.equal(new URL(c.photo).hostname,'relay.ozolio.com');
      assert.equal(new URL(c.photo).searchParams.get('cmd'),'poster');
      assert.equal(c.embed,undefined);
      assert.ok(new URL(c.url).hash.startsWith(c.area.startsWith('Alpine') ? '#tab=alpine' : '#tab=palisades'));
    } else if (c.resortIndex) {
      assert.equal(new URL(c.url).hash, '#webcam_brownrice_' + c.resortIndex);
      assert.equal(c.embed, 'https://player.brownrice.com/embed/' + c.id);
    } else if (c.poster) {
      const hosts = {arnold:'corcoranicon.com', strawberry:'strawberrygeneral.com'};
      assert.equal(new URL(c.url).hostname,hosts[c.id]);
      const stream = new URL(c.embed);
      assert.equal(stream.hostname,'www.youtube.com');
      if (c.id === 'strawberry') {
        // Use the store's direct player. Its channel-wide embed is unavailable.
        assert.equal(stream.pathname,'/embed/'+new URL(c.preview).pathname.split('/')[2]);
        assert.equal(stream.searchParams.get('mute'),'1');
      } else {
        assert.equal(stream.pathname,'/embed/live_stream');
        assert.ok(stream.searchParams.has('channel'));
      }
      assert.equal(c.photo,c.preview);
    } else if (c.query) {
      assert.equal(new URL(c.url).searchParams.get('search'), c.query);
      if (!c.videoOnly) assert.equal(new URL(c.photo).pathname, '/map/Cctv/' + c.id);
    } else if (c.provider === 'UC Lick Observatory') {
      assert.match(c.id, /^hamcam[12]$/);
      assert.equal(c.url,'https://mthamilton.ucolick.org/hamcam/'+c.id+'.html');
      assert.equal(c.photo,'https://mthamilton.ucolick.org/hamcam/Cam'+c.id.at(-1)+'.ts.JPG');
      assert.equal(c.stream,undefined);
    } else if (c.provider==='Caltrans') {
      const district=new URL(c.stream).pathname.split('/')[1].toLowerCase();
      assert.match(district,/^d(3|4|9|10)$/);
      assert.equal(new URL(c.url).pathname, '/vm/loc/'+district+'/'+c.id+'.htm');
      if (!c.videoOnly) assert.equal(new URL(c.photo).pathname, '/data/'+district+'/cctv/image/'+c.id+'/'+c.id+'.jpg');
    } else {
      assert.ok(c.stream || c.embed);
      assert.ok(c.url.endsWith('/' + c.id + (c.embed ? '.html' : '.htm')));
    }
  }
});

test('both airport approaches end at Plumb Lane and cover Nevada I-580 views', () => {
  const valley = results('rno');
  const west = results('truckee');
  assert.equal(valley.at(-1).id, '7780');
  assert.equal(west.at(-1).id, '7780');
  assert.ok(valley.every((c,i) => !i || c.lat >= valley[i-1].lat));
  assert.equal(west[0].area, 'Truckee');
  assert.ok(west.findIndex(c => c.road === 'I-580') > 0);
  assert.ok(catalog.filter(c => c.road === 'I-580' && c.query).every(c => valley.includes(c) || west.includes(c)));
  assert.deepEqual(valley.slice(0,3).map(c=>c.id),['7839','7894','7876']);
  assert.ok([...valley,...west].every(c => c.lat >= valley[0].lat && c.lng > -121));
  for (const id of ['7852','7837','7882','7886','7793','7794','7785','7897','7900','7901','7788','7780']) {
    assert.ok(valley.some(c => c.id === id), id);
  }
  assert.ok([...valley,...west].every(c => c.stream || c.embed));
});

test('South of Centerville lists live views in both states from north to south', () => {
  const south=results('south');
  assert.deepEqual(south.map(c=>c.id),['7894','hopevalley','7839','bearvalley']);
  assert.deepEqual(results('south','California'),results('ca-video','south of Centerville'));
  assert.deepEqual(results('south','US 395').map(c=>c.id),['7894','7839']);
  assert.deepEqual(results('rno','Centerville').map(c=>c.id),['7876']);
  const valley=results('valley','south of Centerville');
  assert.deepEqual(new Set(valley),new Set(south));
  for (const c of south) {
    assert.ok(c.lat < results('valley','Centerville')[0].lat);
    assert.ok(c.stream || c.embed);
    assert.equal(results('rno').includes(c),c.provider==='Nevada 511');
  }
});

test('every public traffic pin, search result and route entry has a video player', () => {
  const active = new Set(catalog);
  for (const key of filters) {
    for (const c of results(key)) {
      assert.ok(active.has(c),key+' '+c.id);
      if (c.provider==='Caltrans' || c.provider==='Nevada 511') {
        assert.ok(c.stream || c.embed,c.id);
        assert.equal(unlistedCamera(c.id),undefined);
      }
    }
  }
  assert.equal(results('rno','Duck Hill test').length,0);
  assert.equal(results('all','Tower W2X').length,0);
  assert.equal(unlistedCamera('7842').provider,'Nevada 511');
  assert.equal(unlistedCamera('not-a-camera'),undefined);
});

test('road, region and pass searches include cameras on both sides of Tahoe', () => {
  assert.deepEqual(results('valley','SR 207').map(c=>c.id),['7848','7826']);
  assert.deepEqual(results('all','580'),results('all','i-580'));
  for (const road of ['I-80','US-50','SR-28','SR-89','SR-267','SR-88']) {
    assert.ok(results('ca').some(c => c.road === road));
  }
  assert.equal(results('ca','Donner Summit')[0].name, 'Donner Summit');
  assert.deepEqual(results('tahoe','Genoa').map(c=>c.id),['genoapeak']);
  assert.ok(results('all','US-395 Gardnerville').length >= 2);
  assert.equal(results('rno','Plumb')[0].id,'7780');
  assert.deepEqual(results('all','Forni').map(c => c.id), ['fornied50wb1','fornied50wb2']);
});

test('California can narrow to cameras with a video source without changing existing links', () => {
  const all=results('ca'), video=results('ca-video');
  assert.deepEqual(video,all.filter(c=>c.stream || c.embed));
  assert.ok(video.length>0 && video.length<all.length);
  assert.ok(video.some(c=>c.id==='hwy80atdonnersummit'));
  assert.equal(results('ca-video','Twin Cities').length,0);
  assert.ok(!all.some(c=>c.id==='hwy5attwincities'));
  assert.ok(all.some(c=>c.provider==='Roundshot'));
  assert.equal(cameraHash('ca-video',video[0]),'#ca-video');
  assert.equal(cameraHash('ca',all[0]),'#ca');
});

test('SF Bay video includes the bridge and keeps local streets off Reno driving routes', () => {
  const videos = results('sf-video');
  assert.equal(videos[0].id,'baybridge');
  assert.deepEqual(results('all','SF Bay video'),videos);
  assert.ok(videos.every(c=>c.groups.includes('ca') && (c.stream || c.embed)));
  assert.ok(videos.filter(c=>c.area==='San Francisco').length>=15);
  for (const id of ['sf50','sf80','sf88']) {
    const drive = results(id);
    assert.ok(drive.includes(videos[0]));
    assert.ok(!drive.some(c=>c.id==='tv314i280atindianast'));
    assert.equal(drive.at(-1).id,'tv304i80us101');
  }
  const still = unlistedCamera('tvd04i80attowerw2xupperdeck');
  assert.equal(still.stream,undefined);
  assert.equal(nearbyVideo(still,'sf80').href,'#sf80/baybridge');
  assert.equal(nearbyVideo(still,'all').href,'#camera/baybridge');
  assert.match(nearbyVideo(still,'all').text,/Bay Bridge .*0\.2 mi/);
  const alternate = nearby(still,new Set(),videos,6);
  assert.equal(alternate.id,'baybridge');
  assert.ok(milesBetween(still,alternate)<.3);
  assert.notEqual(nearby(still,new Set(['baybridge']),videos,6)?.id,'baybridge');
  assert.equal(nearby(still,new Set(),videos,.01),undefined);
});

test('old still-only bookmarks offer a video within 18 miles or no substitute', () => {
  assert.equal(nearbyVideo(unlistedCamera('us395conwaysummit'),'sj120').href,'#sj120/leevining');
  for (const id of ['us395sr108sonorajunction','us395bridgeport']) {
    const c=unlistedCamera(id);
    assert.equal(nearbyVideo(c,'all'),undefined);
    assert.ok(catalog.filter(o=>o.stream || o.embed).every(o=>milesBetween(c,o)>18));
  }
});

test('the Gardnerville mountain view is easy to find and keeps its NDOT link', () => {
  const camera = results('all','US-395 Gardnerville')[0];
  assert.equal(camera.name,'US-395 Gardnerville');
  assert.equal(cameraHash('all',camera),'#camera/7852');
  assert.equal(camera.query,'US-395 @ Gardnerville RWIS');
  for (const term of ['Tahoe mountains','mountain view','Carson Range','US-395 Gardnerville camera']) {
    assert.deepEqual(results('all',term),[camera]);
  }
});

test('Scenic views shares each entry with All cameras without duplicate pins', () => {
  const views=results('scenic'), all=results('all');
  assert.deepEqual(views.filter(c=>c.embed).map(c=>c.id),['idlehour-slaketahoe','johnsonmeadow','heavenlytram']);
  assert.deepEqual(results('all','scenic views'),views);
  assert.deepEqual(all.slice(2,2+views.length),views);
  assert.equal(all.length,catalog.length);
  assert.deepEqual(new Set(all),new Set(catalog));
  for (const c of views) {
    assert.equal(all.filter(row=>row.id===c.id).length,1);
    assert.equal(cameraHash('all',c),'#camera/'+c.id);
    assert.ok(!c.groups.some(key=>key==='rno' || key==='truckee' || key.startsWith('sj') || key.startsWith('sf')));
  }
  const tahoe = results('tahoe','scenic webcams');
  assert.deepEqual(new Set(tahoe),new Set(views.filter(c=>c.groups.includes('tahoe'))));
  assert.deepEqual(new Set(results('scenic','Lake Tahoe')),new Set(tahoe));
  assert.ok(tahoe.every(c=>c.lat>38.85 && c.lat<39.35 && c.lng> -120.3 && c.lng< -119.88));
  assert.equal(results('scenic','San Francisco').length,0);
  assert.equal(results('scenic','airport').length,0);
  assert.equal(views[0].embed,'https://player.brownrice.com/embed/idlehour1');
  const tram=results('scenic','Top of Tram')[0];
  assert.equal(tram,results('heavenly','Top of Tram')[0]);
  assert.equal(tram.embed,'https://player.brownrice.com/embed/heavenlytram');
  assert.equal(cameraHash('scenic',tram),'#scenic/heavenlytram');
});

test('scenic lookouts preserve the provider IDs and local camera links', () => {
  const sites = {
    mindenwildfire:'nv-minden-1', diamondpeak:'nv-diamond-peak-nv-1',
    hillsidenv1:'nv-hillside-nv-1', marble1:'nv-marble-1', tahoedonner1:'ca-tahoe-donner-1',
    dlbliss:'ca-dl-bliss-state-park-1', blackwoodcanyon:'ca-blackwood-canyon-temporary-1',
    fallenleaflake1:'ca-fallen-leaf-lake-1', edgewoodtahoe1:'nv-edgewood-tahoe-resort-1',
    heavenlyskiarea1:'ca-heavenly-ski-area-1', heavenlyskiarea2:'ca-heavenly-ski-area-2',
  };
  const views=results('scenic','wildfire');
  assert.deepEqual(Object.fromEntries(views.map(c=>[c.id,c.firecam])),sites);
  for (const c of views) assert.equal(cameraHash('scenic',c),'#scenic/'+c.id);
  const minden=results('scenic','Minden')[0];
  assert.equal(results('valley','Minden wildfire')[0],minden);
  assert.deepEqual(minden.groups,['valley','scenic']);
  const marble=results('scenic','Marble 1')[0];
  assert.deepEqual([marble.lat,marble.lng],[39.874194,-119.382917]);
  const hillside=results('scenic','Hillside NV 1')[0];
  assert.deepEqual([hillside.lat,hillside.lng],[39.525974,-119.675804]);
  assert.equal(results('scenic','Tahoe Donner 1')[0].firecam,'ca-tahoe-donner-1');
  assert.equal(results('scenic','DL Bliss')[0].id,'dlbliss');
  assert.equal(results('valley','Heavenly Sunset')[0].id,'carsoncitycam');
  assert.equal(results('valley','KMEV')[0].id,'mindenairport');
  assert.deepEqual(results('valley','seismic').map(c=>c.id),['genoapeak','mindenwildfire']);
  assert.deepEqual(results('valley','alert wildfire').map(c=>c.firecam),['nv-genoa-peak-1','nv-minden-1']);
});

test('clustering keeps every camera, even at shared coordinates', () => {
  for (const scope of filters) {
    const rows = results(scope);
    for (const selected of rows) {
      const groups = groupPoints(rows, selected, c=>({x:c.lng*500,y:c.lat*500}),39);
      assert.equal(groups[0].rows[0], selected);
      const pins = groups.flatMap(group=>group.rows);
      assert.equal(pins.length, rows.length);
      assert.equal(new Set(pins).size, rows.length);
    }
  }
  const pair = results('rno','South McCarran');
  assert.equal(pair.length,2);
  assert.equal(groupPoints(pair,pair[0],c=>({x:c.lng*1e6,y:c.lat*1e6}),39).length,1);
});

test('default is a clean URL and focused views have their own links', () => {
  assert.equal(cameraHash('all',catalog[0]), '');
  assert.equal(cameraHash('all',undefined), '');
  assert.equal(cameraHash('all',catalog[1]), '#camera/7876');
  for (const name of filters.slice(1)) {
    assert.equal(cameraHash(name,results(name)[0]), '#'+name);
  }
  assert.equal(cameraHash('rno',results('rno').at(-1)), '#rno/7780');
});

test('each mountain feed is a distinct camera and each road stream has a valid path', () => {
  assert.equal(results('heavenly').length,4);
  assert.equal(new Set(results('heavenly').map(c=>c.embed)).size,4);
  assert.equal(results('palisades').length,9);
  assert.deepEqual(results('all','Palisades Tahoe'),results('palisades'));
  assert.equal(results('kirkwood').length,3);
  assert.equal(results('palisades','Alpine').length,4);
  assert.equal(results('kirkwood','Cornice')[0].id,'kirkwoodcornice');
  const videos = catalog.filter(c=>c.resortIndex && c.embed);
  assert.equal(new Set(videos.map(c=>c.embed)).size,7);
  assert.equal(new Set(results('palisades').map(c=>c.photo)).size,9);
  assert.ok(catalog.every(c => !c.stream || !c.stream.includes('.stream.stream/')));
  for (const c of catalog.filter(c=>!c.embed && !c.stream)) {
    const alternative = nearby(c);
    // Marble is beyond the 18-mile video radius. Keep its own camera link.
    if (c.id==='marble1') {
      assert.equal(alternative,undefined);
      assert.ok(catalog.filter(o=>o.stream || o.embed).every(o=>milesBetween(c,o)>18));
      continue;
    }
    assert.ok(alternative?.stream || alternative?.embed);
    assert.notEqual(nearby(c,new Set([alternative.id]))?.id,alternative.id);
  }
});
