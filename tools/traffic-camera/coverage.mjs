import { cellSites, drives } from './drives.mjs?v=12';
import { gapCells } from './gap-cells.mjs?v=12';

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

export function passIndex(drive, [lng,lat]) {
  const distance = ([y,x]) => (y-lat)**2 + ((x-lng)*Math.cos(lat*Math.PI/180))**2;
  return drive.samples.reduce((best,p,i) => distance(p) < distance(drive.samples[best]) ? i : best, 0);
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
  const same = city + current.slice(2);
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
  for (const {location,name} of seasonal[drive.id]?.passes || [])
    labels.features.push(point(location,{name}));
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
  const slider = $('#drive-mile'), pointer = $('#drive-pointer'), reading = $('#drive-reading');
  const sites = $('#trip-sites');
  const zoom = $('#gap-zoom'), badge = $('#gap-focus'), toggle = $('#gap-toggle');
  let current, selected = 0;
  crossing.onchange = () => changeRoute(current.id.slice(0,2)+crossing.value);
  sites.addEventListener('change', () => { $('#site-note').hidden = !sites.checked; });

  function clearGap() {
    selected = 0;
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

  function showCrossings(drive) {
    const options = [], group = document.createElement('optgroup');
    group.label = 'Seasonal · Closed in winter';
    for (const route of Object.values(drives)) {
      if (!route.id.startsWith(drive.id.slice(0,2))) continue;
      const option = new Option(route.crossing, route.id.slice(2));
      if (seasonal[route.id]) group.append(option);
      else options.push(option);
    }
    if (group.childElementCount) options.push(group);
    crossing.replaceChildren(...options);
    crossing.value = drive.id.slice(2);
    const info = seasonal[drive.id];
    $('#seasonal').hidden = !info;
    if (!info) return;
    $('#park-links').hidden = drive.id !== 'sj120';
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
    showCrossings(drive);
    $('#trip-title').textContent = drive.start + ' → ' + drive.end;
    $('#drive-length').textContent = Math.round(drive.miles)+' mi';
    $('#site-count').textContent = '(' + siteFeatures(drive).features.length + ')';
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

  function inspect(index, zoom, wholeGap = false) {
    if (!wholeGap) clearGap();
    const section = sectionAt(current,index);
    const [start,end,status,place] = section;
    const id = current.sections.indexOf(section);
    gaps.value = status === 'gap' ? String(id) : '';
    slider.value = index;
    pointer.style.left = percent(current,index);
    pointer.hidden = false;
    const where = wholeGap ? mile(current,start).toFixed(1)+'–'+mile(current,end).toFixed(1) :
      mile(current,index).toFixed(1);
    const text = '≈ '+where+' mi from '+current.start+' · '+(status === 'gap' ? place+' · ' : '')+labels[status];
    reading.textContent = text;
    slider.setAttribute('aria-valuetext',text);
    const first = wholeGap ? start : Math.max(0,index-18);
    const last = wholeGap ? end : Math.min(current.samples.length-1,index+18);
    focus({index, start:first, end:last, zoom});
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
