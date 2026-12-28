import { Map as TerrainMap, LngLatBounds, NavigationControl, FullscreenControl, Marker, Popup } from './vendor/maplibre/maplibre-gl.mjs';
import { sceneStyle, emptyLine } from './scene-style.mjs';
import { groupPoints, catalog } from './catalog.mjs?v=2';
import { pin } from './map.mjs?v=3';

const $ = selector => document.querySelector(selector);
const coords = camera => [camera.lng, camera.lat];
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
const duration = () => reduced.matches ? 0 : 550;
const bounds = points => points.reduce((region, p) => region.extend(p), new LngLatBounds());

function openingView(state) {
  const box = $('#landscape');
  const scale = Math.min(box.clientWidth / 920, box.clientHeight / 620);
  if (state.camera && (state.rows.length === 1 || state.camera !== state.rows[0])) {
    return {center: coords(state.camera), zoom: 12.6, bearing: -22, pitch: 62};
  }
  return {center: [-119.95,39.02], zoom: 9.84 + Math.log2(Math.max(.36, scale)) + (box.clientWidth < 500 ? .38 : 0), pitch: 67, bearing: -18};
}

// Project the same public camera coordinates onto the raised terrain. Clustering
// in screen pixels keeps neighboring cameras usable as the viewing angle changes.
function cameraPins(map, select) {
  const layer = $('#scene-pins');
  const nodes = new Map();
  const dot = document.createElement('span');
  dot.className = 'profile-dot';
  dot.hidden = true;
  layer.after(dot);
  let popup;
  function choose(c) {
    popup?.remove();
    const exit = $('#landscape .maplibregl-ctrl-shrink');
    exit?.click();
    select(c);
  }
  function showGroup(rows) {
    popup?.remove();
    const [c] = rows;
    if (rows.length === 1) return choose(c);
    const extent = bounds(rows.map(coords));
    if (map.getZoom() < 15.5 && extent.getNorthEast().distanceTo(extent.getSouthWest()) > 60) {
      map.easeTo({
        center: extent.getCenter(), zoom: Math.min(16, map.getZoom()+2.1),
        duration: duration(), pitch: Math.min(map.getPitch(), 56),
      });
      return;
    }
    const list = document.createElement('div');
    for (const row of rows) {
      const item = document.createElement('button');
      item.className = 'here';
      item.textContent = row.road + ' · ' + row.name;
      item.onclick = () => choose(row);
      list.append(item);
    }
    popup = new Popup({offset: 24, maxWidth: '245px'}).setLngLat(coords(c)).setDOMContent(list).addTo(map);
    list.firstChild.focus({preventScroll: true});
  }
  const position = (node, x, y) => {
    node.style.transform = 'translate(' + Math.round(x) + 'px,' + Math.round(y) + 'px) translate(-50%,-100%)';
  };
  return {
    close() { popup?.remove(); },
    destroy() {
      popup?.remove();
      for (const marker of nodes.values()) marker.remove();
      dot.remove();
    },
    draw({rows, camera}, point) {
      if (point) {
        const {x,y} = map.project([point[1],point[0]]);
        position(dot,x,y+7);
      }
      dot.hidden = !point;
      if (layer.hidden) return;
      const present = new Set();
      const width = layer.clientWidth, height = layer.clientHeight;
      const projected = new Map();
      for (const c of rows) {
        const p = map.project(coords(c));
        if (p.x > 12 && p.y > 30 && p.x < width-12 && p.y < height) projected.set(c,p);
      }
      const groups = groupPoints([...projected.keys()], projected.has(camera) ? camera : null,
        c => projected.get(c), width < 600 ? 49 : 46);
      for (const group of groups) {
        const [c] = group.rows;
        const active = c === camera;
        const count = group.rows.length;
        present.add(c);
        let marker = nodes.get(c);
        if (!marker) {
          const button = document.createElement('button');
          button.type = 'button';
          button.dataset.camera = c.id;
          // Let MapLibre sample the terrain depth and fade pins behind hills.
          marker = new Marker({element: button, anchor: 'bottom', opacityWhenCovered: .43})
            .setLngLat(coords(c)).addTo(map);
          nodes.set(c, marker);
          layer.append(button);
        }
        const button = marker.getElement();
        const label = count === 1 ? c.name + ' · ' + c.road : count + ' cameras near ' + c.name;
        if (button.title !== label || active !== button.classList.contains('active')) {
          button.classList.toggle('pin', active || count === 1);
          button.classList.toggle('active', active);
          button.classList.toggle('bundle', !active && count > 1);
          button.title = label;
          button.dataset.count = count;
          button.setAttribute('aria-label', label);
          button.innerHTML = active || count === 1 ? pin + (count > 1 ? '<b>'+count+'</b>' : '') :
            '<span>'+count+'</span>';
        }
        button.onclick = () => showGroup(group.rows);
      }
      for (const [c,element] of nodes) {
        if (!present.has(c)) {
          element.remove();
          nodes.delete(c);
        }
      }
    },
  };
}

function stylesheet() {
  if ($('#scene-css')?.sheet) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const link = document.createElement('link');
    link.id = 'scene-css';
    link.rel = 'stylesheet';
    link.href = new URL('./vendor/maplibre/maplibre-gl.css',import.meta.url);
    link.onload = resolve;
    link.onerror = () => { link.remove(); reject(new Error('Missing map styles')); };
    document.head.append(link);
  });
}

export async function createScene({select, heights, state, unavailable}) {
  await stylesheet();
  const container = $('#landscape');
  const tilt = $('#tilt'), stretch = $('#stretch');
  const loading = $('#scene-loading');
  const map = new TerrainMap({
    container, ...openingView(state), maxPitch: 78, minZoom: 6.5, maxZoom: 16.5,
    maxBounds: [[-121.41,38.2],[-119.16,39.84]],
    style: sceneStyle($('#shade').checked, Number(stretch.value)),
    renderWorldCopies: false, pixelRatio: Math.min(devicePixelRatio, 1.65),
    attributionControl: {compact: container.clientWidth < 650},
  });
  const navigation = new NavigationControl({visualizePitch: true});
  map.addControl(navigation, 'top-left');
  map.addControl(new FullscreenControl({container: $('.map-column')}), 'top-right');
  const pins = cameraPins(map, select);
  const surface = map.getCanvas();
  surface.setAttribute('aria-label','3D terrain. Drag to pan, right-drag to rotate and tilt, scroll to zoom.');
  const failed = () => { if (!suspended) unavailable(); };
  surface.addEventListener('webglcontextlost', failed);
  let ready = false, suspended = false, path = null;
  const frame = points => {
    if (!points.length) return;
    // The profile can resize the canvas in the same click as a new route.
    // Measure it before calculating the oblique view.
    map.resize();
    const compact = container.clientWidth < 570;
    const airport = !$('#routes').hidden;
    const padding = {top: airport ? 68 : 40, bottom: 38, left: 56, right: compact ? 26 : 48};
    const view = map.cameraForBounds(bounds(points), {padding, bearing: -12, maxZoom: 13.6});
    if (view) {
      map.jumpTo({...view, zoom: view.zoom-.22, pitch: 54});
      // Perspective and relief can push a near endpoint outside the flat fit.
      // Recheck the screen positions once the terrain tiles have settled.
      const framing = map.getCenter();
      map.once('idle', () => {
        if (suspended || map.getCenter().distanceTo(framing) > 10) return;
        const w = container.clientWidth, h = container.clientHeight;
        const inside = ({x,y}) => x >= 18 && x < w-18 && y >= 40 && y < h-20;
        if (points.some(p => !inside(map.project(p)))) {
          map.setZoom(map.getZoom()-.38);
        }
      });
    }
  };
  function reset() {
    if (path) return frame(path.map(([lat,lng]) => [lng,lat]));
    if (state.rows.length && state.rows.length < catalog.length && state.rows.length !== 1)
      return frame(state.rows.map(coords));
    map.resize();
    map.jumpTo(openingView({...state, camera: state.rows[0]}));
  }

  function focus(camera, close = false) {
    if (!camera) return;
    map.easeTo({center: coords(camera), duration: duration(),
      zoom: Math.max(map.getZoom(), close ? 15.4 : 11.6)});
  }
  function draw() {
    if (suspended || !ready) return;
    pins.draw(state,heights.position);
  }
  function profile() {
    if (!ready || suspended) return;
    if (path !== heights.path) {
      path = heights.path;
      const source = map.getSource('profile');
      source.setData(path ? {type:'Feature', properties:{},
        geometry: {type:'LineString',coordinates: path.map(([lat,lng]) => [lng,lat])}} : emptyLine());
      reset();
    }
    draw();
  }
  function shade(enabled) {
    if (ready) map.setPaintProperty('imagery','raster-opacity',enabled ? .82 : 1);
  }
  function update(next, resetView) {
    state = next;
    pins.close();
    $('#scene-focus').disabled = !state.camera;
    if (!ready || suspended) return;
    if (resetView) reset();
    else if (!path) focus(state.camera);
    draw();
  }
  function syncTilt() {
    tilt.value = Math.round(map.getPitch());
    $('#tilt-value').textContent = tilt.value + '°';
  }
  const resize = new ResizeObserver(() => {
    if (!suspended && container.clientWidth) map.resize();
  });
  resize.observe(container);
  map.on('render', draw);
  map.on('pitch', syncTilt);
  map.on('mousemove', e => heights.probe(e.lngLat));
  map.on('click', e => heights.probe(e.lngLat));
  map.on('mouseout', () => heights.probe(null));
  map.on('load', () => {
    ready = true;
    loading.hidden = true;
    shade($('#shade').checked);
    if (!heights.path && state.camera === state.rows[0] && state.rows.length < catalog.length) reset();
    profile();
  });

  $('#scene-fit').onclick = reset;
  $('#scene-focus').onclick = () => focus(state.camera,true);
  $('#scene-pins-toggle').onclick = e => {
    const layer = $('#scene-pins');
    layer.hidden = !layer.hidden;
    e.currentTarget.setAttribute('aria-pressed', String(!layer.hidden));
    pins.close();
    draw();
  };
  $('#turn-left').onclick = () => map.rotateTo(map.getBearing()-30,{duration:duration()});
  $('#turn-right').onclick = () => map.rotateTo(map.getBearing()+30,{duration:duration()});
  tilt.oninput = () => map.setPitch(Number(tilt.value));
  stretch.onchange = () => map.setTerrain({source:'surface',exaggeration: Number(stretch.value)});
  syncTilt();

  return {
    update, profile, shade,
    show(next) {
      const changed = next.rows !== state.rows;
      const selected = next.camera !== state.camera;
      suspended = false;
      map.resize();
      if (changed || selected) update(next,changed);
      profile();
      draw();
    },
    suspend() { suspended = true; map.stop(); pins.close(); },
    destroy() {
      suspended = true;
      resize.disconnect();
      pins.destroy();
      surface.removeEventListener('webglcontextlost',failed);
      map.remove();
    },
  };
}
