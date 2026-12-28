import { groupPoints } from './catalog.mjs';

export const pin = '<svg aria-hidden="true" viewBox="0 0 34 44"><path d="M17 42C12.8 35 1.5 24.9 1.5 17a15.5 15.5 0 0 1 31 0C32.5 24.9 21.2 35 17 42Z" stroke="white" stroke-width="2" fill="currentColor"/><path fill="white" fill-rule="evenodd" d="M8 13h4l2-2.5h6l2 2.5h4v11H8Zm9 1.5a3.7 3.7 0 1 0 0 7.4 3.7 3.7 0 1 0 0-7.4Z"/></svg>';
const coords = camera => [camera.lat, camera.lng];
const airport = [39.50593, -119.77972];

export function cameraMap(select) {
  const warning = document.querySelector('#map-warning');
  const L = window.L;
  if (!L) {
    warning.hidden = false;
    return { update() {} };
  }
  const map = L.map('map', {
    minZoom: 6, maxZoom: 18, zoomSnap: 0.1, zoomDelta: 1,
    maxBounds: [[35, -125], [43, -115]], maxBoundsViscosity: 0.85,
    zoomAnimation: false, markerZoomAnimation: false,
  });
  map.attributionControl.setPrefix('<a href="https://leafletjs.com/">Leaflet</a>');
  const tiles = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
    attribution: '© <a href="https://www.openstreetmap.org/copyright">OpenStreetMap contributors</a>',
    maxZoom: 18,
  });
  tiles.on('load', () => {
    warning.hidden = !!document.querySelector('#map img.leaflet-tile-loaded');
  });
  function setVisible(visible) {
    if (visible) tiles.addTo(map);
    else tiles.remove();
  }
  setVisible(new URL(location.href).searchParams.get('view') !== '3d');

  let rows = [], active, route = false, profileBounds;
  const markers = L.layerGroup().addTo(map);
  const fitControl = L.control({position: 'topleft'});
  fitControl.onAdd = () => {
    const bar = L.DomUtil.create('div', 'leaflet-bar');
    const button = L.DomUtil.create('button', 'fit', bar);
    button.innerHTML = '<svg aria-hidden="true"><use href="#fit"/></svg>';
    button.title = 'Fit all matching cameras';
    button.setAttribute('aria-label', button.title);
    L.DomEvent.disableClickPropagation(bar);
    button.onclick = fit;
    return bar;
  };
  fitControl.addTo(map);

  function fit() {
    if (!rows.length) return;
    map.closePopup();
    const points = profileBounds || rows.map(coords);
    const pad = map.getSize().x < 490 ? 29 : 46;
    if (route && !profileBounds && rows.some(c => c.id === '7780')) points.push(airport);
    map.fitBounds(points, {
      paddingTopLeft: [pad, route ? 91 : pad + 12],
      paddingBottomRight: [pad, pad], maxZoom: 14, animate: false,
    });
  }

  function expand(group) {
    const bounds = L.latLngBounds(group.map(coords));
    if (map.getZoom() < 17 && bounds.getNorthEast().distanceTo(bounds.getSouthWest()) > 60) {
      map.fitBounds(bounds, {paddingTopLeft: [58, route ? 94 : 62], paddingBottomRight: [58, 40], maxZoom: 17, animate: false});
      return;
    }
    // Multiple lenses can share a mast. Keep the coordinates exact and offer each feed.
    const list = document.createElement('div');
    for (const c of group) {
      const item = document.createElement('button');
      item.className = 'here';
      item.textContent = c.road + ' · ' + c.name;
      item.onclick = () => select(c);
      list.append(item);
    }
    L.popup({maxHeight: 180}).setLatLng(coords(group[0])).setContent(list).openOn(map);
    list.firstChild.focus({preventScroll: true});
  }

  function labelAirport(groups) {
    // At overview zoom the airport is near several other pins. Place the label
    // on a free side of the airport and keep it inside the current viewport.
    const point = map.latLngToContainerPoint(airport);
    const size = map.getSize();
    const offsets = [[22,-8], [14,12], [-68,12], [-78,-8], [18,-52], [-76,-52]];
    const offset = offsets.find(([dx, dy]) => {
      const left = point.x + dx, top = point.y + dy;
      if (left < 4 || top < 6 || left + 58 > size.x || top + 22 > size.y) return false;
      return !groups.some(g => {
        const pos = map.layerPointToContainerPoint([g.x,g.y]);
        return pos.x + 22 > left && pos.x - 22 < left + 56 &&
               pos.y + 5 > top && pos.y - 42 < top + 20;
      });
    });
    if (!offset) return;
    const icon = L.divIcon({className: 'airport-label', iconSize: [56, 20],
      iconAnchor: offset.map(v => -v), html: '<svg aria-hidden="true"><use href="#flight"/></svg> RNO'});
    L.marker(airport, {icon, interactive: false, keyboard: false}).addTo(markers);
  }

  function draw() {
    markers.clearLayers();
    if (!rows.length) return;
    const groups = groupPoints(rows, active, c => map.latLngToLayerPoint(coords(c)), 39);
    for (const group of groups) {
      const [c] = group.rows;
      const count = group.rows.length;
      const selected = c === active;
      const single = count === 1;
      const label = c.name + ' · ' + c.road;
      const title = single ? label : count + ' cameras near ' + c.name;
      const icon = selected || single ?
        L.divIcon({className: 'pin' + (selected ? ' active' : ''), iconSize: [31, 40],
          iconAnchor: [15.5, 38], html: pin + (single ? '' : '<b>' + count + '</b>')}) :
        L.divIcon({className: 'bundle', iconSize: [35, 35], iconAnchor: [17.5, 35], html: '<span>' + count + '</span>'});
      const marker = L.marker(coords(c), {icon, riseOnHover: true, zIndexOffset: selected ? 500 : 0})
        .addTo(markers);
      marker.getElement().setAttribute('aria-label', title);
      marker.getElement().dataset.camera = c.id;
      if (!single) marker.getElement().dataset.count = count;
      if (!L.Browser.mobile) marker.bindTooltip(title, {direction: 'top', offset: [0, -36]});
      marker.on('click', () => single ? select(c) : expand(group.rows));
    }
    if (rows.some(c => c.id === '7780')) labelAirport(groups);
  }

  function update(matches, camera, airportMode, reset) {
    rows = matches;
    active = camera;
    route = airportMode;
    map.closePopup();
    if (reset) fit();
    else if (active) {
      const point = map.latLngToContainerPoint(coords(active));
      const size = map.getSize();
      if (point.x < 32 || point.x > size.x - 32 || point.y < (route ? 88 : 48) || point.y > size.y - 28)
        map.panTo(coords(active), {animate: false});
    }
    draw();
  }

  map.whenReady(() => map.on('zoomend', draw));
  const resize = new ResizeObserver(() => {
    map.invalidateSize({pan: false});
    fit();
  });
  resize.observe(map.getContainer());
  return {update, map, setVisible, profile(points) {
    profileBounds = points;
    fit();
  }};
}
