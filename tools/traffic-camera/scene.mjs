import { Map as TerrainMap, LngLatBounds, NavigationControl, FullscreenControl, Marker, Popup } from './vendor/maplibre/maplibre-gl.mjs';
import { setupSnow } from './snow.mjs?v=25';
import { peakControls } from './peaks.mjs';
import { sceneStyle, emptyLine } from './scene-style.mjs?v=30';
import { groupPoints, catalog, cameraHash } from './catalog.mjs?v=30';
import { skiMap } from './heavenly.mjs?v=20';
import { routeFeatures, driveLabels, siteFeatures, gapFeatures } from './coverage.mjs?v=30';

const pin = '<svg aria-hidden="true" viewBox="0 0 34 44"><path d="M17 42C12.8 35 1.5 24.9 1.5 17a15.5 15.5 0 0 1 31 0C32.5 24.9 21.2 35 17 42Z" stroke="white" stroke-width="2" fill="currentColor"/><path fill="white" fill-rule="evenodd" d="M8 13h4l2-2.5h6l2 2.5h4v11H8Zm9 1.5a3.7 3.7 0 1 0 0 7.4 3.7 3.7 0 1 0 0-7.4Z"/></svg>';

const $ = selector => document.querySelector(selector);
const coords = camera => [camera.lng, camera.lat];
const reduced = matchMedia('(prefers-reduced-motion: reduce)');
const duration = () => reduced.matches ? 0 : 550;
const bounds = points => points.reduce((region, p) => region.extend(p), new LngLatBounds());

function openingView(state) {
  const box = $('#landscape');
  const scale = Math.min(box.clientWidth / 920, box.clientHeight / 620);
  if (state.missing || (state.camera && (state.rows.length === 1 || state.camera !== state.rows[0]))) {
    return {center: coords(state.missing || state.camera), zoom: 12.6, bearing: -22, pitch: 62};
  }
  return {center: [-119.96,38.94], zoom: 9.49 + Math.log2(Math.max(.36, scale)) + (box.clientWidth < 500 ? .38 : 0), pitch: 63, bearing: -18};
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
  let reserved = '';
  function reserve(cameras) {
    if (map.isMoving()) return;
    const key = cameras.map(c=>c.id).join(',');
    if (key === reserved) return;
    reserved = key;
    map.getSource('pinSpaces').setData({type:'FeatureCollection', features:cameras.map(c=>({
      type:'Feature', properties:{}, geometry:{type:'Point',coordinates:coords(c)},
    }))});
  }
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
    draw({rows, camera, drive, scenic, region}, point) {
      layer.classList.toggle('route-pins',Boolean(drive));
      if (point) {
        const {x,y} = map.project([point[1],point[0]]);
        position(dot,x,y+7);
      }
      dot.hidden = !point;
      if (layer.hidden) return reserve([]);
      const present = new Set();
      const width = layer.clientWidth, height = layer.clientHeight;
      const projected = new Map();
      for (const c of rows) {
        const p = map.project(coords(c));
        if (p.x > 12 && p.y > 30 && p.x < width-12 && p.y < height) projected.set(c,p);
      }
      const spacing = region==='south' ? 28 : scenic || region==='sf-video' ? 38 : width < 600 ? 49 : 46;
      const groups = groupPoints([...projected.keys()], projected.has(camera) ? camera : null,
        c => projected.get(c), spacing);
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
      reserve([...present]);
      for (const [c,element] of nodes) {
        if (!present.has(c)) {
          element.remove();
          nodes.delete(c);
        }
      }
    },
  };
}

export function createScene({select, heights, state, trip, unavailable}) {
  const container = $('#landscape');
  const loading = $('#scene-loading');
  const map = new TerrainMap({
    container, ...openingView(state), maxPitch: 78, minZoom: 5.3, maxZoom: 16.5,
    maxBounds: [[-124.6,36.1],[-117.65,40.86]],
    style: sceneStyle($('#shade').checked),
    renderWorldCopies: false, pixelRatio: Math.min(devicePixelRatio, 1.65),
    attributionControl: {compact: container.clientWidth < 650},
  });
  const navigation = new NavigationControl({visualizePitch: true});
  map.addControl(navigation, 'top-left');
  map.addControl(new FullscreenControl({container: $('.map-column')}), 'top-right');
  const pins = cameraPins(map, select);
  const peaks = peakControls(map,duration);
  const snow = setupSnow(map, () => state.camera);
  const mountain = skiMap(map,heights);
  const surface = map.getCanvas();
  surface.setAttribute('aria-label','3D terrain. Drag to pan, right-drag to rotate and tilt, scroll to zoom.');
  surface.addEventListener('webglcontextlost', unavailable, {once: true});
  let ready = false, path = null, drive = null, resort = null, cursor, sitePopup;
  let localPins = true;
  const toggler = $('#scene-pins-toggle'), tripPins = $('#trip-pins'), sites = $('#trip-sites');
  const gapToggle = $('#gap-toggle');
  let routeColors;
  function displayGaps() {
    if (!ready) return;
    routeColors ??= map.getPaintProperty('drive-line','line-color');
    map.setPaintProperty('drive-line','line-color',gapToggle.checked ? routeColors : '#264054');
    map.setLayoutProperty('drive-unknown','visibility',gapToggle.checked ? 'visible' : 'none');
    map.getSource('blackouts').setData(!state.scenic && !resort && gapToggle.checked ? gapFeatures(drive) : emptyLine());
  }
  function displayPins(visible) {
    if (drive) tripPins.checked = visible;
    else localPins = visible;
    $('#scene-pins').hidden = !visible;
    toggler.setAttribute('aria-pressed',String(visible));
    pins.close();
    draw();
  }
  function displaySites() {
    sitePopup?.remove();
    if (ready) map.getSource('towers').setData(drive && sites.checked ? siteFeatures(drive) : emptyLine());
  }
  function setDrive() {
    if (!ready || (drive === state.drive && resort === state.resort)) return;
    drive = state.drive;
    resort = state.resort;
    cursor = null;
    map.getSource('drive').setData(drive ? routeFeatures(drive) : emptyLine());
    map.getSource('termini').setData(drive ? driveLabels(drive) : emptyLine());
    displayGaps();
    displayPins(drive ? tripPins.checked : localPins);
    displaySites();
  }
  function viewDrive(start=0, end=drive.samples.length-1, mode='full') {
    const points = drive.samples.slice(start,end+1).map(([lat,lng]) => [lng,lat]);
    map.resize();
    const compact = container.clientWidth < 570;
    // Leave room for the airport label below the controls and both city names on phones.
    const full = mode !== 'detail';
    const padding = full ? {top: 74, left: (mode === 'approach' || container.clientWidth < 350) ? 97 : 68, right: 60, bottom: 69} :
      {top: 60, left: compact ? 48 : 68, right: compact ? 45 : 65, bottom: 60};
    const view = map.cameraForBounds(bounds(points), {padding, bearing: 0, maxZoom: 12.35});
    if (view) map.jumpTo({...view, zoom:view.zoom-.1, pitch:full ? 26 : 35});
  }
  function inspect({index,start,end,zoom,approach}) {
    if (!ready || !drive) return;
    peaks.close();
    sitePopup?.remove();
    cursor = drive.samples[index];
    if (zoom) {
      viewDrive(start,end,approach ? 'approach' : 'detail');
    }
    draw();
  }
  const frame = points => {
    if (!points.length) return;
    // The profile can resize the canvas in the same click as a new route.
    // Measure it before calculating the oblique view.
    map.resize();
    const compact = container.clientWidth < 570;
    const subfilters = !$('#routes').hidden;
    const padding = {top: subfilters ? 68 : 40, bottom: 38, left: 56, right: compact ? 26 : 48};
    // Keep nearby cameras distinct in the regional webcam views.
    const scenic = state.scenic && !path;
    const south = state.region==='south' && !path;
    const regional = south || (state.region==='sf-video' && !path);
    // Keep all four pins between the controls and the two-line map credits.
    if (south && compact) {
      padding.top = 124;
      padding.bottom = 62;
    }
    const view = map.cameraForBounds(bounds(points), {padding, bearing:regional ? 0 : scenic ? -26 : -12, maxZoom:13.6});
    if (view) {
      map.jumpTo({...view, zoom:view.zoom-(scenic || regional ? .1 : .22), pitch:south && compact ? 22 : scenic || regional ? 40 : 54});
      // Perspective and relief can push a near endpoint outside the flat fit.
      // Recheck the screen positions once the terrain tiles have settled.
      const framing = map.getCenter();
      map.once('idle', () => {
        if (map.getCenter().distanceTo(framing) > 10) return;
        const w = container.clientWidth, h = container.clientHeight;
        const inside = ({x,y}) => x >= 18 && x < w-18 && y >= 40 && y < h-20;
        if (points.some(p => !inside(map.project(p)))) {
          map.setZoom(map.getZoom()-.38);
        }
      });
    }
  };
  function reset() {
    peaks.close();
    if (resort) return mountain.frame();
    if (drive) {
      cursor = null;
      trip.overview();
      sitePopup?.remove();
      return viewDrive();
    }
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
    if (!ready) return;
    pins.draw(state,cursor || heights.position);
  }
  function profile() {
    if (!ready) return;
    cursor = null;
    if (path !== heights.path) {
      path = heights.path;
      const source = map.getSource('profile');
      source.setData(path ? {type:'Feature', properties:{},
        geometry: {type:'LineString',coordinates: path.map(([lat,lng]) => [lng,lat])}} : emptyLine());
      reset();
    }
    draw();
  }
  function shade() {
    if (ready) map.setPaintProperty('imagery','raster-opacity',$('#shade').checked ? .82 : 1);
  }
  function update(next, resetView) {
    const changedScenic = state.scenic !== next.scenic;
    state = next;
    peaks.close();
    snow.update();
    pins.close();
    $('#scene-focus').disabled = !state.camera;
    if (!ready) return;
    setDrive();
    if (changedScenic) displayGaps();
    mountain.update(resort,state.requestedTrack,resetView,resort && cameraHash(resort,state.camera));
    if (resort) {
      if (!resetView) focus(state.camera,true);
    } else if (state.missing) focus(state.missing);
    else if (resetView && state.camera === state.rows[0]) reset();
    else if (drive || !path) {
      if (drive) {
        cursor = null;
        trip.overview();
        displayPins(true);
      }
      focus(state.camera);
    }
    draw();
  }
  const resize = new ResizeObserver(() => {
    if (container.clientWidth) map.resize();
  });
  resize.observe(container);
  map.on('render', draw);
  function sample({lngLat}) {
    // MapLibre reports meters including the display multiplier.
    const meters = map.queryTerrainElevation(lngLat);
    const scale = map.getTerrain()?.exaggeration;
    heights.probeMap(meters != null && scale ? meters / scale / .3048 : null);
  }
  map.on('mousemove', sample);
  map.on('click', sample);
  map.on('mouseout', heights.showHeight);
  map.on('mouseenter','cell-sites',()=>{ surface.style.cursor = 'pointer'; });
  map.on('mouseleave','cell-sites',()=>{ surface.style.cursor = ''; });
  map.on('click','cell-sites', event => {
    const site = event.features[0];
    const [lng,lat] = site.geometry.coordinates;
    const info = document.createElement('div');
    const title = document.createElement('strong');
    title.textContent = 'Cell site · ' + site.properties.calls;
    const link = document.createElement('a');
    link.href = 'https://www.google.com/maps/search/?api=1&query='+lat+','+lng;
    link.textContent = 'Google Maps ↗';
    info.append(title,document.createElement('br'), 'FCC/HIFLD · Activity unverified',document.createElement('br'),link);
    sitePopup?.remove();
    sitePopup = new Popup({offset: 10}).setLngLat([lng,lat]).setDOMContent(info).addTo(map);
  });
  map.on('click', event => {
    if (ready && peaks.hit(event.point)) return;
    if (resort) return mountain.hit(event.point);
    const hits = map.queryRenderedFeatures(event.point,{layers:['cell-sites','drive-gaps','gap-areas','drive-line']});
    if (hits.some(f => f.layer.id === 'cell-sites')) return;
    const gap = hits.find(f=>f.layer.id==='drive-gaps') || hits.find(f=>f.layer.id==='gap-areas');
    if (gap && gapToggle.checked) {
      trip.openSection(gap.properties.key, gap.properties.section);
      return;
    }
    const line = hits.find(f => f.layer.id === 'drive-line');
    if (!drive || !line) return;
    const [start,end] = drive.sections[line.properties.section];
    let best = Infinity, at = start;
    for (let i=start; i<end; ++i) {
      const [lat,lng] = drive.samples[i];
      const distance = event.lngLat.distanceTo([lng,lat]);
      if (distance<best) { best=distance; at=i; }
    }
    trip.inspect(at,false);
  });
  map.on('load', () => {
    const initialGap = trip.selected;
    ready = true;
    loading.hidden = true;
    setDrive();
    snow.ready();
    shade();
    if (drive && state.camera !== state.rows[0]) displayPins(true);
    if (resort) {
      mountain.update(resort,state.requestedTrack,state.camera===state.rows[0],cameraHash(resort,state.camera));
      if (state.camera!==state.rows[0]) focus(state.camera,true);
    } else if (!heights.path && state.camera === state.rows[0] && state.rows.length < catalog.length) reset();
    else if (!heights.path && state.camera !== state.rows[0]) focus(state.missing || state.camera);
    profile();
    if (initialGap) trip.selectGap(initialGap);
  });

  $('#shade').addEventListener('change', shade);
  heights.onProfile(profile);
  $('#scene-fit').onclick = () => {
    peaks.close();
    if (resort) mountain.reset();
    else reset();
  };
  $('#scene-focus').onclick = () => {
    peaks.close();
    if (drive) {
      trip.overview();
      cursor = null;
      displayPins(true);
    }
    focus(state.camera,true);
  };
  toggler.onclick = () => displayPins($('#scene-pins').hidden);
  tripPins.onchange = () => displayPins(tripPins.checked);
  sites.onchange = displaySites;
  gapToggle.onchange = () => {
    displayGaps();
    if (!gapToggle.checked && trip.selected) {
      cursor = null;
      trip.overview();
      draw();
    }
  };
  $('#turn-left').onclick = () => map.rotateTo(map.getBearing()-30,{duration:duration()});
  $('#turn-right').onclick = () => map.rotateTo(map.getBearing()+30,{duration:duration()});

  return {
    update, inspect,
    destroy() {
      ready = false;
      sitePopup?.remove();
      gapToggle.onchange = tripPins.onchange = sites.onchange = null;
      heights.onProfile(() => {});
      $('#shade').removeEventListener('change', shade);
      resize.disconnect();
      snow.destroy();
      peaks.destroy();
      mountain.destroy();
      pins.destroy();
      surface.removeEventListener('webglcontextlost',unavailable);
      map.remove();
    },
  };
}
