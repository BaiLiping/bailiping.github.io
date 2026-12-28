// Geometry loads only when the Heavenly filter is used. See build-heavenly.py.
const $ = selector => document.querySelector(selector);
const levels = {
  easy: ['Easy', '#008342'], intermediate: ['Intermediate', '#075fd1'],
  advanced: ['Advanced', '#141b25'], expert: ['Expert', '#792090'],
  park: ['Terrain park', '#cf5700'], lift: ['Lift', '#c12a12'],
};
const palette = ['match',['get','grade'],...Object.entries(levels).flatMap(([g,v])=>[g,v[1]]),'#526263'];
const width = (offset=0) => ['interpolate',['linear'],['zoom'],11,1.8+offset,13,3+offset,15,5+offset,17,7+offset];
const white = '#ffffff';
const lift = ['==',['get','grade'],'lift'];
const runs = ['!=',['get','grade'],'lift'];
const selected = ['==',['get','key'],-1];
const overviewNames = ['Ridge Run','Big Dipper','Gunbarrel','Heavenly Gondola','Maggie’s',
  'Boulder Bowl','Olympic Downhill','Sky Express','Stagecoach','California Trail',
  'Skyline Trail','Galaxy','Round-a-Bout','Dipper Express','Aerial Tramway'];

export function skiFeatures(tracks,grade='all',lifts=true) {
  const active = tracks.filter(t=>t.grade==='lift' ? lifts : grade==='all' || t.grade===grade);
  return {type:'FeatureCollection', features:active.map(({ways,name,grade,samples})=>({
    type:'Feature', properties:{key:ways[0],name,grade},
    geometry:{type:'LineString',coordinates:samples.map(([lat,lng])=>[lng,lat])},
  }))};
}

function addLayers(map) {
  map.addSource('ski',{type:'geojson',data:skiFeatures([]),tolerance:0});
  function line(id,filter,color,width,paint={}) {
    map.addLayer({id,type:'line',source:'ski',filter,layout:{'line-join':'round','line-cap':'round'},
      paint:{'line-color':color,'line-width':width,...paint}},'towns');
  }
  line('ski-edge',runs,white,width(2.4),{'line-opacity':.88});
  line('ski-runs',runs,palette,width());
  line('ski-cable',lift,white,width(1.3),{'line-opacity':.88});
  line('ski-lifts',lift,palette,width(-.3),{'line-dasharray':[2,2]});
  line('ski-outline',selected,'#122434',12);
  line('ski-glow',selected,'#ffdb54',9);
  line('ski-focus',selected,palette,4.5);
  map.addSource('ski-places',{type:'geojson',data:skiFeatures([])});
  map.addSource('ski-choice',{type:'geojson',data:skiFeatures([])});
  map.addLayer({id:'ski-overview',source:'ski-places',type:'symbol',maxzoom:13.3,layout:{
    'text-field':['get','name'],'text-font':['Noto Sans Bold'],'symbol-sort-key':['get','rank'],
    'text-size':['interpolate',['linear'],['zoom'],11,10,13,12],
    'text-variable-anchor':['bottom','top','left','right'],'text-radial-offset':.45,
    'text-padding':6,'text-max-width':10,
  },paint:{'text-color':['case',lift,'#90230f','#102439'],'text-halo-color':white,
    'text-halo-width':1.8}},'drive-cities');
  map.addLayer({id:'ski-label',source:'ski',type:'symbol',minzoom:13.3,layout:{
    'text-field':['get','name'],'text-font':['Noto Sans Bold'],'symbol-placement':'line-center',
    'text-size':['interpolate',['linear'],['zoom'],11,10,14,13,16,15],
    'text-max-angle':32,'text-padding':5,'text-pitch-alignment':'viewport',
    'text-keep-upright':true,'text-offset':[0,-.8],
  },paint:{'text-color':['case',lift,'#842312','#102439'],'text-halo-color':white,
    'text-halo-width':1.7}},'drive-cities');
  map.addLayer({id:'ski-name',source:'ski-choice',type:'symbol',layout:{
    'text-field':['get','name'],'text-font':['Noto Sans Bold'],'text-size':14,
    'text-variable-anchor':['bottom','top','left','right'],'text-radial-offset':1,
  },paint:{'text-color':'#102439','text-halo-color':white,'text-halo-width':2}});
}

// Look uphill from the lake, with Nevada on the left and California on the right.
const views = {
  full: {center:[-119.909,38.9393],bearing:140,pitch:31,zoom:12.41,width:520,height:380},
  ca: {center:[-119.923,38.926],bearing:192,pitch:23,zoom:13.08,width:600,height:395},
  nv: {center:[-119.8976,38.944],bearing:105,pitch:28,zoom:13.06,width:620,height:325},
};

export function skiView(points,width,height,area='full') {
  if (!points) {
    const view=views[area];
    const scale=Math.min((width-78)/view.width,(height-90)/view.height);
    return {center:view.center,bearing:view.bearing,pitch:view.pitch,zoom:view.zoom+Math.log2(Math.max(.28,scale))};
  }
  const bearing = views[area].bearing, a=bearing*Math.PI/180, c=Math.cos(a), s=Math.sin(a);
  const xScale = Math.cos(38.94*Math.PI/180);
  let minX=Infinity,minY=Infinity,maxX=-Infinity,maxY=-Infinity;
  for (const [lat,lng] of points) {
    const x=(lng+119.91)*xScale, y=38.94-lat;
    const u=x*c+y*s, v=y*c-x*s;
    minX=Math.min(minX,u); maxX=Math.max(maxX,u);
    minY=Math.min(minY,v); maxY=Math.max(maxY,v);
  }
  const u=(minX+maxX)/2, v=(minY+maxY)/2;
  const center=[-119.91+(u*c-v*s)/xScale,38.94-(v*c+u*s)];
  const pixels=Math.min(Math.max(100,width-124)/(maxX-minX),Math.max(100,height-164)/(maxY-minY));
  const zoom=Math.min(15.8,Math.log2(pixels*360*xScale/512));
  return {center,bearing,pitch:31,zoom};
}

export function heavenly(map,heights) {
  const picker=$('#ski-track'), reading=$('#ski-reading'), lifts=$('#ski-lifts');
  const buttons = [...document.querySelectorAll('[data-grade]')];
  const areas = [...document.querySelectorAll('[data-ski-view]')];
  let tracks,active=false,grade='all',chosen=null,revision=0,area='full';
  let baseHash='#heavenly';

  function frame() {
    if (!active || !tracks) return;
    map.resize();
    const box=map.getContainer();
    const view=skiView(chosen?.samples,box.clientWidth,box.clientHeight,area);
    map.jumpTo(view);
    if (!chosen) return;
    const selection=chosen;
    // Exaggerated slopes can push a steep run past the flat projected fit.
    map.once('idle',()=>{
      if (!active || selection!==chosen || Math.abs(map.getZoom()-view.zoom)>.01 ||
          map.getCenter().distanceTo(view.center)>15) return;
      const outside = ([lat,lng]) => {
        const {x,y}=map.project([lng,lat]);
        return x<40 || x>box.clientWidth-34 || y<32 || y>box.clientHeight-(box.clientWidth<650?58:32);
      };
      if (selection.samples.some(outside)) map.setZoom(view.zoom-.35);
    });
  }

  function describe() {
    if (!active || !tracks) return;
    if (!chosen) {
      const count = g => tracks.filter(t=>t.grade===g).length;
      const runs=grade==='all' ? tracks.length-count('lift')-count('park') : count(grade);
      const parks=grade==='all' ? ' · '+count('park')+' parks' : '';
      reading.textContent = runs+(grade==='park' ? ' parks' : ' mapped runs')+parks+
        (lifts.checked ? ' · '+count('lift')+' lifts' : '')+' · Select a line for details.';
      return;
    }
    const metric = $('#units').textContent==='m';
    const feet = chosen.samples.map(p=>p[2]);
    const vertical = Math.round((Math.max(...feet)-Math.min(...feet))*(metric ? .3048 : 1));
    const distance = (chosen.miles*(metric ? 1.609344 : 1)).toFixed(2);
    reading.textContent = levels[chosen.grade][0]+' · ≈ '+distance+(metric ? ' km' : ' mi')+
      ' · '+vertical.toLocaleString('en-US')+(metric ? ' m' : ' ft')+' vertical range';
  }

  function options() {
    const data=skiFeatures(tracks,grade,lifts.checked);
    map.getSource('ski').setData(data);
    const points=[];
    for (const {properties,geometry} of data.features) {
      const rank=overviewNames.indexOf(properties.name);
      if (grade==='all' && (rank<0 || (map.getContainer().clientWidth<510 && rank>=8))) continue;
      const coords=geometry.coordinates;
      points.push({type:'Feature',properties:{...properties,rank:rank<0 ? 99 : rank},
        geometry:{type:'Point',coordinates:coords[Math.floor(coords.length/2)]}});
    }
    map.getSource('ski-places').setData({type:'FeatureCollection',features:points});
    picker.replaceChildren(new Option('Choose a run or lift',''));
    for (const [id,[name]] of Object.entries(levels)) {
      const group = document.createElement('optgroup');
      group.label = id==='lift' ? 'Lifts' : name;
      for (const f of data.features) {
        const p=f.properties;
        if (p.grade===id) group.append(new Option(p.name,p.key));
      }
      if (group.children.length) picker.append(group);
    }
    for (const b of buttons) b.setAttribute('aria-pressed',String(b.dataset.grade===grade));
  }

  function choose(track,fit=true) {
    chosen=track || null;
    const key=chosen?.ways[0];
    picker.value=key || '';
    const filter=['==',['get','key'],key ?? -1];
    for (const id of ['ski-outline','ski-glow','ski-focus']) map.setFilter(id,filter);
    for (const id of ['ski-runs','ski-lifts']) map.setPaintProperty(id,'line-opacity',chosen ? .45 : 1);
    for (const id of ['ski-label','ski-overview']) map.setLayoutProperty(id,'visibility',chosen ? 'none' : 'visible');
    const choice=map.getSource('ski-choice');
    if (chosen) {
      const [lat,lng]=chosen.samples[Math.floor(chosen.samples.length/2)];
      choice.setData({type:'Feature',properties:{name:chosen.name},
        geometry:{type:'Point',coordinates:[lng,lat]}});
    } else choice.setData(skiFeatures([]));
    const hash=chosen ? '#heavenly/trail/'+key : baseHash;
    if (location.hash!==hash) history.replaceState(null,'',hash);
    describe();
    heights.setTrack(chosen);
    if (fit) frame();
  }

  function reset(side='full') {
    if (!tracks || !active) return;
    area=side;
    if (side==='full') {
      grade='all';
      lifts.checked=true;
    }
    options();
    choose(null);
  }

  async function update(enabled,requested,fit,hash) {
    const task=++revision;
    if (!enabled) {
      if (active && tracks)
        for (const id of ['ski','ski-places','ski-choice']) map.getSource(id).setData(skiFeatures([]));
      active=false;
      chosen=null;
      return;
    }
    const entering=!active;
    active=true;
    baseHash=hash;
    if (!tracks) {
      try {
        const data = await import('./heavenly-data.mjs');
        if (task!==revision) return;
        tracks=data.tracks.map(t=>({...t,start:t.grade==='lift' ? 'Base' : 'Start',
          end:t.grade==='lift' ? 'Top' : 'Finish'}));
        addLayers(map);
        picker.disabled=false;
      } catch (error) {
        if (task===revision) reading.textContent='Trails unavailable. Use the official map below.';
        console.error(error);
        return;
      }
    }
    if (entering || requested) {
      area='full';
      grade='all';
      lifts.checked=true;
    }
    options();
    choose(tracks.find(t=>t.ways[0]===Number(requested)),fit);
  }

  function hit(point) {
    if (!active || !tracks) return;
    const {x,y}=point;
    const label=map.queryRenderedFeatures(point,{layers:['ski-overview','ski-label']})[0];
    if (label) return choose(tracks.find(t=>t.ways[0]===label.properties.key));
    const matches=map.queryRenderedFeatures([[x-5,y-5],[x+5,y+5]],{layers:['ski-runs','ski-lifts']});
    let near, best=Infinity;
    for (const feature of matches) {
      const track=tracks.find(t=>t.ways[0]===feature.properties.key);
      if (!track) continue;
      for (const [lat,lng] of track.samples) {
        const d=point.dist(map.project([lng,lat]));
        if (d<best) { best=d; near=track; }
      }
    }
    if (near) choose(near);
  }

  picker.onchange=()=>choose(tracks.find(t=>t.ways[0]===Number(picker.value)));
  lifts.onchange=()=>{
    if (!tracks) return;
    options();
    choose(chosen?.grade==='lift' ? null : chosen,false);
  };
  for (const b of areas) b.onclick=()=>reset(b.dataset.skiView);
  for (const b of buttons) {
    b.querySelector('span')?.style.setProperty('color',levels[b.dataset.grade]?.[1]);
    b.onclick=()=>{
      if (!tracks) return;
      grade=b.dataset.grade;
      options();
      choose(null);
    };
  }
  $('#units').addEventListener('click',describe);
  return {update,frame,hit,reset,destroy() {
    ++revision;
    active=false;
    $('#units').removeEventListener('click',describe);
    picker.onchange=lifts.onchange=null;
    for (const b of [...buttons,...areas]) b.onclick=null;
  }};
}
