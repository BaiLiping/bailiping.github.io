import { cellSites } from './drives.mjs';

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
  let current;
  crossing.onchange = () => changeRoute(current.id.slice(0,2)+crossing.value);
  sites.addEventListener('change', () => { $('#site-note').hidden = !sites.checked; });

  function overview() {
    pointer.hidden = true;
    gaps.value = '';
    slider.value = 0;
    reading.textContent = '';
    slider.setAttribute('aria-valuetext','Start in Gardnerville');
  }

  function show(drive) {
    if (drive === current) return;
    current = drive;
    panel.hidden = $('#trip-header').hidden = !drive;
    if (!drive) return;
    crossing.value = drive.id.slice(2);
    $('#trip-title').textContent = drive.start + ' → ' + drive.end;
    $('#drive-length').textContent = Math.round(drive.miles)+' mi';
    $('#site-count').textContent = '(' + siteFeatures(drive).features.length + ')';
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
    const section = sectionAt(current,index);
    const [start,end,status,place] = section;
    const id = current.sections.indexOf(section);
    gaps.value = status === 'gap' ? String(id) : '';
    slider.value = index;
    pointer.style.left = percent(current,index);
    pointer.hidden = false;
    const where = wholeGap ? mile(current,start).toFixed(1)+'–'+mile(current,end).toFixed(1) :
      mile(current,index).toFixed(1);
    const text = '≈ '+where+' mi from Gardnerville · '+(status === 'gap' ? place+' · ' : '')+labels[status];
    reading.textContent = text;
    slider.setAttribute('aria-valuetext',text);
    const first = wholeGap ? start : Math.max(0,index-18);
    const last = wholeGap ? end : Math.min(current.samples.length-1,index+18);
    focus({index, start:first, end:last, zoom});
  }

  slider.oninput = () => inspect(Number(slider.value),false);
  slider.onchange = () => inspect(Number(slider.value),true);
  gaps.onchange = () => {
    if (gaps.value === '') return $('#trip-fit').click();
    const [start,end] = current.sections[Number(gaps.value)];
    inspect(Math.floor((start+end)/2),true,true);
  };
  $('#trip-fit').onclick = () => $('#scene-fit').click();
  $('#scene-fit').addEventListener('click',overview);
  return {show, overview, inspect};
}
