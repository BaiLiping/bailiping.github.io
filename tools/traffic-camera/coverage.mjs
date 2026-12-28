import { cellSites, drives } from './drives.mjs?v=15';
import { gapCells } from './gap-cells.mjs?v=15';
import { results } from './catalog.mjs?v=17';

export const colors = {covered: '#006dba', gap: '#db2539', unknown: '#69727c'};
const labels = {covered: 'Some coverage', gap: 'Possible dead zone', unknown: 'Incomplete data'};
const $ = selector => document.querySelector(selector);
const mile = (drive, index) => drive.miles * index / (drive.samples.length - 1);
const percent = (drive, index) => (100*index / (drive.samples.length-1)) + '%';
const collection = features => ({type:'FeatureCollection', features});
const point = (coordinates, properties) => ({
  type:'Feature', properties, geometry:{type:'Point', coordinates},
});
const coords = ([lat,lng]) => [lng,lat];

// Named summits on the road centerline. The two-pass route has two distinct
// zoom targets, even though its highest point is still Ebbetts Pass.
const ebbetts = {name:'Ebbetts Pass', road:4, location:[-119.811909,38.544309]};
const monitor = {name:'Monitor Pass', road:89, location:[-119.62146,38.675406]};
const sonora = {name:'Sonora Pass', road:108, location:[-119.637181,38.327927]};
const tioga = {name:'Tioga Pass', road:120, location:[-119.257885,37.910783]};
const seasonal = {
  sj4: {passes:[ebbetts], camera:'arnold', label:'Arnold webcam'},
  sj89: {passes:[ebbetts,monitor], camera:'arnold', label:'Arnold webcam'},
  sj108: {passes:[sonora], camera:'strawberry', label:'Strawberry webcam'},
  sj120: {passes:[tioga], camera:'144ebmpa120buckmeadows', label:'Buck Meadows camera'},
};
const approaches = {
  altamont: {label:'I-580 · Livermore / Altamont', name:'Altamont Pass', location:[-121.66043,37.71948],
    camera:'12ebi580woflynnroad', cameraLabel:'Flynn Road camera'},
  hamilton: {label:'CA-130 · Mount Hamilton', name:'Mount Hamilton', location:[-121.642915,37.341406],
    camera:'hamcam1', cameraLabel:'Summit webcam'},
  j2: {label:'CR J2 · Tesla / Corral Hollow', shortcut:'sj120j2',
    name:'Corral Hollow Pass', location:[-121.610423,37.648965],
    extent:[[-121.749339,37.669763],[-121.45321,37.739412]],
    camera:'116wb580corralhollowrd', cameraLabel:'I-580 at Corral Hollow'},
  benicia: {label:'I-680 · Benicia', crossing:'sj80'},
};

// Original links keep their alignment, including I-80 via Benicia.
export const baseRoute = id => id === 'sj120j2' ? 'sj120' : id.replace(/(\d)[ha]$/, '$1');
export function approachFor(id) {
  if (!id.startsWith('sj')) return;
  if (id === 'sj120j2') return 'j2';
  return id.endsWith('h') ? 'hamilton' : id === 'sj80' ? 'benicia' : 'altamont';
}
export function routeFor(base, approach) {
  if (!base.startsWith('sj')) return base;
  if (base === 'sj120' && approach === 'j2') return 'sj120j2';
  if (approach === 'hamilton') return base+'h';
  return base === 'sj80' && approach === 'altamont' ? 'sj80a' : base;
}

export function passIndex(drive, [lng,lat]) {
  const distance = ([y,x]) => (y-lat)**2 + ((x-lng)*Math.cos(lat*Math.PI/180))**2;
  return drive.samples.reduce((best,p,i) => distance(p) < distance(drive.samples[best]) ? i : best, 0);
}

// Use distance along the drive so nearby switchbacks and roads across a
// canyon do not incorrectly win over a camera on the selected highway.
const stations = new WeakMap();
export function nearestCamera(drive,index) {
  if (!stations.has(drive)) {
    // Keep ties between views at one interchange stable in either direction.
    const cameras = results(drive.id)
      .filter(c=>c.stream || c.embed || c.preview || c.district)
      .map(camera=>({camera,at:passIndex(drive,[camera.lng,camera.lat])}));
    stations.set(drive,cameras);
  }
  const nearest = stations.get(drive).reduce((best,item)=>
    !best || Math.abs(item.at-index)<Math.abs(best.at-index) ? item : best, null);
  if (!nearest) return;
  return {camera:nearest.camera, miles:mile(drive,nearest.at-index)};
}

// Reverse the display order of the same surveyed corridor. The published
// samples and gap polygons stay in airport-first order for existing links.
export function reverseDrive(drive) {
  const last = drive.samples.length-1;
  return {...drive, start:drive.end, end:drive.start, reversed:true,
    samples:drive.samples.slice().reverse(),
    sections:drive.sections.map(([a,b,...rest]) => [last-b,last-a,...rest]).reverse()};
}

export function cityRoute(city, current) {
  if (current.startsWith(city) && drives[current]) return current;
  const same = city + baseRoute(current).slice(2);
  return drives[same] ? same : city === 'sj' ? 'sj88' : 'sf50';
}

// Show all surveyed corridors until a particular drive is selected. Polygon
// boundaries come from the FCC grid. Line widths only aid visibility at scale.
export function gapFeatures(drive) {
  const features = [];
  for (const [ring,sections] of gapCells) {
    const key = drive?.id ?? Object.keys(sections)[0];
    if (sections[key] == null) continue;
    const section = drive?.reversed ? drive.sections.length-1-sections[key] : sections[key];
    features.push({type:'Feature', properties:{key,section},
      geometry:{type:'Polygon',coordinates:[[...ring,ring[0]]]}});
  }
  for (const route of drive ? [drive] : Object.values(drives)) {
    for (const [section,[start,end,status]] of route.sections.entries()) {
      if (status !== 'gap') continue;
      features.push({type:'Feature', properties:{key:route.id,section},
        geometry:{type:'LineString',coordinates:route.samples.slice(start,end+1).map(coords)}});
    }
  }
  return collection(features);
}

// A section includes its last vertex so neighboring line strings meet exactly.
export function routeFeatures(drive) {
  return collection(drive.sections.map(([start,end,status],i) => ({
    type:'Feature', properties:{status, section:i},
    geometry:{type:'LineString',coordinates:drive.samples.slice(start,end+1).map(coords)},
  })));
}

export function endpointFeatures(drive) {
  return collection([point(coords(drive.samples[0]), {name:drive.start}),
    point(coords(drive.samples.at(-1)), {name:drive.end})]);
}

export function driveLabels(drive) {
  const labels = endpointFeatures(drive);
  for (const {location,name} of seasonal[baseRoute(drive.id)]?.passes || [])
    labels.features.push(point(location,{name}));
  const key = approachFor(drive.id), bay = approaches[key];
  if (bay?.location) labels.features.push(point(bay.location,{name:bay.name}));
  if (key === 'hamilton')
    labels.features.push(point([-121.253516,37.466135],{name:'Del Puerto Canyon'}));
  return labels;
}

export function siteFeatures(drive) {
  return collection(cellSites.filter(([,,,keys])=>keys.includes(drive.id))
    .map(([lng,lat,calls]) => point([lng,lat], {calls})));
}

export function sectionAt(drive,index) {
  return drive.sections.find(([start,end]) => index >= start && index < end) || drive.sections.at(-1);
}

export function routeControls(changeRoute, focus) {
  const panel = $('#coverage'), crossing = $('#crossing'), gaps = $('#gap');
  const bay = $('#bay');
  const slider = $('#drive-mile'), pointer = $('#drive-pointer'), reading = $('#drive-reading');
  const sites = $('#trip-sites');
  const nearby = $('#near-camera');
  const zoom = $('#gap-zoom'), badge = $('#gap-focus'), toggle = $('#gap-toggle');
  let current, selected = 0;
  crossing.onchange = () => changeRoute(routeFor(current.id.slice(0,2)+crossing.value,approachFor(current.id)));
  // J2 is visible from every San Jose approach but has a single surveyed
  // alignment via Tioga. Selecting it must change both menus together.
  bay.onchange = () => changeRoute(approaches[bay.value].shortcut || routeFor(baseRoute(current.id),bay.value));
  sites.addEventListener('change', () => { $('#site-note').hidden = !sites.checked; });

  function clearGap() {
    selected = 0;
    nearby.hidden = true;
    zoom.textContent = 'Zoom to gap';
    badge.hidden = true;
    if (current && location.hash.startsWith('#'+current.id+'/gap/'))
      history.replaceState(null,'','#'+current.id);
  }

  function overview() {
    clearGap();
    pointer.hidden = true;
    gaps.value = '';
    slider.value = 0;
    reading.textContent = '';
    if (current) slider.setAttribute('aria-valuetext','Start at '+current.start);
  }

  function showApproach(drive) {
    const key = approachFor(drive.id), info = approaches[key];
    $('#bay-choice').hidden = !info;
    $('#bay-actions').hidden = !info?.location;
    if (!info) return;
    const available = Object.entries(approaches).filter(([,item]) =>
      !item.crossing || item.crossing === baseRoute(drive.id));
    bay.replaceChildren(...available.map(([id,item]) => {
      const label = item.shortcut && baseRoute(drive.id)!==baseRoute(item.shortcut)
        ? 'CR J2 · via Tioga Pass' : item.label;
      return new Option(label,id);
    }));
    bay.value = key;
    if (!info.location) return;
    $('#hamilton-roads').hidden = $('#patterson-camera').hidden = key !== 'hamilton';
    $('#bay-camera').dataset.camera = info.camera;
    $('#bay-camera').textContent = info.cameraLabel;
    $('#bay-zoom').textContent = 'Zoom to '+(key==='j2' ? 'CR J2' : info.name);
    $('#bay-zoom').onclick = () => {
      const bounds = info.extent?.map(coord=>passIndex(drive,coord)).sort((a,b)=>a-b);
      inspect(passIndex(drive,info.location),true,false,bounds);
    };
  }

  function showCrossings(drive) {
    const base = baseRoute(drive.id);
    const options = [], group = document.createElement('optgroup');
    group.label = 'Seasonal · Closed in winter';
    for (const route of Object.values(drives)) {
      if (baseRoute(route.id) !== route.id || !route.id.startsWith(drive.id.slice(0,2))) continue;
      const option = new Option(route.crossing, route.id.slice(2));
      if (seasonal[route.id]) group.append(option);
      else options.push(option);
    }
    if (group.childElementCount) options.push(group);
    crossing.replaceChildren(...options);
    crossing.value = base.slice(2);
    const info = seasonal[base];
    $('#seasonal').hidden = !info;
    if (!info) return;
    $('#park-links').hidden = $('#lee-camera').hidden = base !== 'sj120';
    $('#approach-camera').dataset.camera = info.camera;
    $('#approach-camera').textContent = info.label;
    $('#road-reports').replaceChildren(...info.passes.map(({road}) => {
      const link = document.createElement('a');
      link.href = 'https://roads.dot.ca.gov/?roadnumber='+road;
      link.textContent = 'CA-'+road+' conditions ↗';
      return link;
    }));
    $('#pass-zoom').replaceChildren(...info.passes.map(({name,location}) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = 'Zoom to '+(info.passes.length > 1 ? name.split(' ')[0] : 'pass');
      button.title = 'Zoom to '+name;
      button.onclick = () => inspect(passIndex(drive,location),true);
      return button;
    }));
  }

  function show(drive) {
    if (drive === current) return;
    clearGap();
    current = drive;
    panel.hidden = $('#trip-header').hidden = !drive;
    if (!drive) return;
    showApproach(drive);
    showCrossings(drive);
    $('#trip-title').textContent = drive.start + ' → ' + drive.end;
    $('#drive-length').textContent = Math.round(drive.miles)+' mi';
    $('#site-count').textContent = '(' + siteFeatures(drive).features.length + ')';
    $('#trip-count').textContent = '('+results(drive.id).length+')';
    slider.setAttribute('aria-label','Explore mobile coverage from '+drive.start);
    slider.max = drive.samples.length-1;
    const stops = [], options = [];
    for (const [i,[start,end,status,place]] of drive.sections.entries()) {
      stops.push(colors[status]+' '+percent(drive,start)+' '+percent(drive,end));
      if (status === 'gap') {
        const extent = mile(drive,start).toFixed(1)+'–'+mile(drive,end).toFixed(1)+' mi';
        options.push(new Option(extent+' · '+place, i));
      }
    }
    $('#coverage-bar').style.background = 'linear-gradient(to right,'+stops.join(',')+')';
    gaps.replaceChildren(new Option('Possible dead zones ('+options.length+')',''), ...options);
    overview();
  }

  function inspect(index, zoom, wholeGap = false, bounds) {
    if (!wholeGap) clearGap();
    const section = sectionAt(current,index);
    const [start,end,status,place] = section;
    const id = current.sections.indexOf(section);
    gaps.value = status === 'gap' ? String(id) : '';
    slider.value = index;
    pointer.style.left = percent(current,index);
    pointer.hidden = false;
    const first = bounds?.[0] ?? (wholeGap ? start : Math.max(0,index-18));
    const last = bounds?.[1] ?? (wholeGap ? end : Math.min(current.samples.length-1,index+18));
    const where = wholeGap || bounds ? mile(current,first).toFixed(1)+'–'+mile(current,last).toFixed(1) :
      mile(current,index).toFixed(1);
    const position = '≈ '+where+' mi from '+current.start;
    const text = (status === 'gap' ? place+' · ' : '')+labels[status];
    if (bounds) {
      const sections=current.sections.filter(([a,b])=>b>first && a<last);
      const count=sections.filter(s=>s[2]==='gap').length;
      const uncertain=sections.some(s=>s[2]==='unknown') ? ' · Some data missing' : '';
      reading.textContent = 'CR J2 · '+position+' · '+count+' possible dead zones'+uncertain;
    } else reading.textContent = position+' · '+text;
    slider.setAttribute('aria-valuetext',bounds ? mile(current,index).toFixed(1)+' mi from '+current.start+' · '+text : reading.textContent);
    const closest = wholeGap && nearestCamera(current,(start+end)/2);
    nearby.hidden = !closest;
    if (closest) {
      const {camera,miles} = closest;
      const offset = Math.abs(miles) < .05 ? 'near the midpoint' :
        '≈ '+Math.abs(miles).toFixed(1)+' mi '+(miles>0 ? 'ahead' : 'back');
      nearby.dataset.camera = camera.id;
      const location = camera.road+' · '+camera.name+(camera.approach ? ' (nearby street)' : '');
      nearby.textContent = 'Nearest listed camera · '+location+' · '+offset;
      nearby.title = camera.road+' · '+camera.area+' · Approximate distance from the middle of this gap';
    }
    focus({index, start:first, end:last, zoom, approach:Boolean(bounds)});
  }

  slider.oninput = () => inspect(Number(slider.value),false);
  slider.onchange = () => inspect(Number(slider.value),true);
  function selectGap(number) {
    if (!current || !Number.isInteger(number) || number < 1 || number >= gaps.options.length) return;
    if (!toggle.checked) toggle.click();
    selected = number;
    gaps.selectedIndex = number;
    const [start,end,,place] = current.sections[Number(gaps.value)];
    zoom.textContent = 'Next gap ›';
    badge.textContent = place + ' · ≈ ' + (mile(current,end)-mile(current,start)).toFixed(1)+' mi';
    badge.hidden = false;
    history.replaceState(null,'','#'+current.id+'/gap/'+number);
    inspect(Math.floor((start+end)/2),true,true);
  }
  function openSection(key, section) {
    if (current?.id !== key) {
      changeRoute(key);
      // The overview map always uses the stored section numbers.
      if (current.reversed) section = current.sections.length-1-section;
    }
    selectGap([...gaps.options].findIndex(o=>o.value===String(section)));
  }
  zoom.onclick = () => {
    if (!current) return changeRoute('sj88',1);
    selectGap(selected % (gaps.options.length-1) + 1);
  };
  gaps.onchange = () => {
    if (gaps.value === '') return $('#trip-fit').click();
    selectGap(gaps.selectedIndex);
  };
  $('#trip-fit').onclick = () => $('#scene-fit').click();
  $('#scene-fit').addEventListener('click',overview);
  return {show, overview, inspect, selectGap, openSection, get selected() {return selected;}};
}
