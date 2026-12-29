import { Popup } from './vendor/maplibre/maplibre-gl.mjs';
import { peakRegions, summits } from './peak-data.mjs';

const $ = selector => document.querySelector(selector);

// Draw a crisp summit triangle on both snow and satellite imagery.
function summitIcon() {
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = 32;
  const ctx = canvas.getContext('2d');
  ctx.lineJoin = 'round';
  ctx.lineWidth = 3;
  ctx.strokeStyle = '#fff';
  ctx.fillStyle = '#332954';
  const triangle = new Path2D('M16 4 L29 27 H3 Z');
  ctx.fill(triangle);
  ctx.stroke(triangle);
  ctx.fillStyle = '#fff';
  ctx.fill(new Path2D('M16 11 L21 20 L15 17 L11 20 Z'));
  return ctx.getImageData(0,0,32,32);
}

export function peakControls(map, duration) {
  const menu = $('#peak-menu'), picker = $('#peak-find'), toggle = $('#peak-toggle');
  const units = $('#units');
  const peaks = new Map(summits.map(f=>[f.id,f]));
  let popup, selected, shown = true;
  picker.disabled = toggle.disabled = true;
  map.once('load',()=>{picker.disabled = toggle.disabled = false;});
  map.once('style.load',()=>{
    map.addImage('summit',summitIcon(),{pixelRatio:2});
    map.addImage('pin-space',new ImageData(30,34));
  });

  function close() {
    if (popup) popup.remove();
  }
  function updateHeight() {
    if (!selected) return;
    const metric = units.textContent === 'm';
    const value = Math.round(selected.feet * (metric ? .3048 : 1));
    selected.line.textContent = '≈ '+value.toLocaleString('en-US')+(metric ? ' m' : ' ft')+' · USGS terrain';
  }
  function show(peak, center) {
    close();
    const [lng,lat] = peak.geometry.coordinates;
    const {name,feet} = peak.properties;
    const feature = {source:'summits',id:peak.id};
    if (center) map.easeTo({center:[lng,lat],zoom:12.3,pitch:52,duration:duration()});
    const body = document.createElement('div');
    body.className = 'peak-details';
    const title = document.createElement('strong');
    title.textContent = name;
    const line = document.createElement('span');
    const source = document.createElement('a');
    source.textContent = 'USGS summit record ↗';
    source.href = 'https://edits.nationalmap.gov/apps/gaz-domestic/public/summary/'+peak.id;
    body.append(title,line,source);
    selected = {feet,line};
    updateHeight();
    map.setFeatureState(feature,{open:true});
    popup = new Popup({offset:9,className:'summit-popup',maxWidth:'235px'})
      .setLngLat([lng,lat]).setDOMContent(body).addTo(map);
    popup.on('close',()=>{
      map.removeFeatureState(feature,'open');
      selected=null;
      popup=null;
    });
  }
  function setVisible(visible) {
    shown = visible;
    if (!visible) close();
    for (const id of ['peaks','summits']) map.setLayoutProperty(id,'visibility',visible ? 'visible':'none');
    toggle.textContent = visible ? 'Hide peak names' : 'Show peak names';
  }
  for (const [region,rows] of Object.entries(peakRegions)) {
    const group = document.createElement('optgroup');
    group.label = region;
    for (const [id,name] of [...rows].sort((a,b)=>a[1].localeCompare(b[1],'en')))
      group.append(new Option(name,id));
    picker.append(group);
  }
  function dismiss() {
    menu.open = false;
    menu.querySelector('summary').focus({preventScroll:true});
  }
  toggle.onclick = () => { setVisible(!shown); dismiss(); };
  picker.onchange = () => {
    const peak = peaks.get(Number(picker.value));
    if (!peak) return;
    picker.value = '';
    dismiss();
    if (!shown) setVisible(true);
    show(peak,true);
  };
  function outside(e) {
    if (!menu.contains(e.target)) menu.open = false;
  }
  function escape(e) {
    if (e.key !== 'Escape') return;
    if (menu.open) dismiss();
    else close();
  }
  document.addEventListener('click',outside);
  document.addEventListener('keydown',escape);
  units.addEventListener('click',updateHeight);
  map.on('mouseenter','summits',()=>{map.getCanvas().style.cursor='pointer';});
  map.on('mouseleave','summits',()=>{map.getCanvas().style.cursor='';});
  return {
    close,
    hit(point) {
      const match = shown && map.queryRenderedFeatures(point,{layers:['summits']})[0];
      if (!match) return false;
      show(peaks.get(match.id),false);
      return true;
    },
    destroy() {
      close();
      toggle.onclick = picker.onchange = null;
      document.removeEventListener('click',outside);
      document.removeEventListener('keydown',escape);
      units.removeEventListener('click',updateHeight);
    },
  };
}
