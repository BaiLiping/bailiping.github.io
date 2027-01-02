import { catalog, filters, results, cameraHash, unlistedCamera } from './catalog.mjs?v=31';
import { showCamera, offerVideo } from './player.mjs?v=31';
import { elevation } from './elevation.mjs?v=31';
import { resorts } from './resorts.mjs';
import { loadPhoto, isPanorama } from './photos.mjs?v=30';
import { unavailablePhoto } from './caltrans.mjs?v=27';
import { drives } from './drives.mjs?v=15';
import { routeControls, reverseDrive, cityRoute } from './coverage.mjs?v=31';

const $ = selector => document.querySelector(selector);
const search = $('#search');
const list = $('#locations');
const menus = document.querySelectorAll('#conditions, .filter-menu');
const routes = $('#routes');
const heights = elevation();
let scene, current, missing, drive, matches = [], filter = 'all';
let sfRoute = 'sf50';
let toReno = new URL(location.href).searchParams.get('to') === 'reno';
const trip = routeControls(switchTo, section => scene?.inspect(section));
let requestedTrack;
const sceneState = () => ({rows: matches, camera: current, missing, drive, scenic: filter==='scenic', region:filter,
  resort: resorts[filter] ? filter : null, requestedTrack});

// Keep old map links usable without carrying a redundant view parameter.
const url = new URL(location.href);
if (url.searchParams.has('view')) {
  url.searchParams.delete('view');
  history.replaceState(null, '', url);
}

// Fetch thumbnails only for the visible part of the list.
const visible = new Set();
const observer = new IntersectionObserver(entries => {
  for (const {target:holder, isIntersecting} of entries) {
    // Keep retrying a visible thumbnail even while its failed image is hidden.
    const target = holder.querySelector('img');
    if (!target) continue;
    if (isIntersecting && target.isConnected) {
      visible.add(target);
      if (!target.src || Date.now() - Number(target.dataset.loaded) > 60000) loadThumb(target);
    } else visible.delete(target);
  }
}, {root: list, rootMargin: '90px'});

function loadThumb(img) {
  img.dataset.loaded = Date.now();
  loadPhoto(img,thumbs.get(img),true);
}

setInterval(() => {
  if (!document.hidden) visible.forEach(loadThumb);
}, 60000);

const thumbs = new WeakMap();
const buttons = new Map(catalog.map(c => {
  const button = $('#row').content.firstElementChild.cloneNode(true);
  button.dataset.id = c.id;
  button.querySelector('strong').textContent = c.name;
  const caption = button.querySelector('small');
  caption.textContent = c.firecam ? c.area+' · '+c.provider :
    c.provider==='HDOnTap' ? 'Runway webcam · HDOnTap' : c.resortIndex ? c.area :
    c.road + ' · ' + c.area + (c.approach ? ' · Nearby' : '') +
    (c.stream || c.embed ? ' · Video' : ' · Image');
  const img = button.querySelector('img');
  button.onclick = event => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    choose(c);
  };
  if (c.videoOnly) {
    img.parentNode.classList.add('video-only');
    img.remove();
    return [c,button];
  }
  if (c.firecam) img.parentNode.classList.add('wildfire');
  if (c.poster) img.parentNode.classList.add('poster');
  if (c.provider === 'Caltrans') img.crossOrigin = 'anonymous';
  thumbs.set(img,c);
  img.onerror = () => {
    if (c.firecam) caption.textContent = c.area+' · '+c.provider;
    img.hidden = true;
    img.parentNode.dataset.unavailable = c.stream || c.embed ? 'Try video' : 'No image';
  };
  img.onload = () => {
    if (c.provider === 'Caltrans' && unavailablePhoto(img)) return img.onerror();
    if (c.firecam) {
      caption.textContent = c.area+' · '+c.provider+(img.dataset.stale==='true' ? ' · Older image' : '');
      img.title = img.dataset.frameInfo;
    }
    delete img.parentNode.dataset.unavailable;
    img.hidden = false;
  };
  return [c, button];
}));

function choose(camera, {reset = false, track, unlisted, play = true} = {}) {
  requestedTrack = track;
  const focusRow = list.contains(document.activeElement);
  if (current) buttons.get(current).hidden = false;
  current = camera;
  missing = unlisted;
  $('#detail').hidden = !camera;
  $('#empty').hidden = !!camera;
  showCamera(camera, filter, play);
  heights.select(camera, filter, reset, drive);
  scene?.update(sceneState(), reset);
  if (!camera) {
    $('#empty h2').textContent = missing ? 'No live video at ' + missing.name : 'No matching cameras';
    const link = $('#near-video');
    // Keep an old bookmark at its own location until the visitor chooses a feed.
    if (missing) {
      offerVideo(link, missing, filter);
      reveal('#empty');
      return;
    }
    link.hidden = true;
  }
  const hash = track ? '#'+filter+'/trail/'+track : cameraHash(filter, camera, toReno);
  if (hash !== location.hash) history.replaceState(null, '', location.pathname + location.search + hash);
  if (!camera) return;
  buttons.get(camera).hidden = true;
  $('#name').textContent = camera.name;
  $('#road').textContent = camera.resortIndex || camera.firecam ? camera.area :
    camera.road + (camera.approach ? ' · Nearby street' : '');
  $('#source').textContent = camera.resortIndex && !isPanorama(camera) ? 'Resort cams' : camera.provider;
  if (camera.provider === 'Caltrans') $('#source').removeAttribute('href');
  else $('#source').href = camera.url;
  $('#google').href = camera.google;
  $('#google').setAttribute('aria-label', 'Open ' + camera.name + ' in Google Maps');
  $('#prev').disabled = $('#next').disabled = matches.length <= 1;
  if (!reset && focusRow) $('#name').focus({preventScroll: true});
  if (play) reveal('#detail');
}

function reveal(selector) {
  if (matchMedia('(max-width: 760px)').matches) {
    $(selector).scrollIntoView({block: 'nearest', behavior: 'instant'});
  }
}

function render(id, track) {
  if (filter.startsWith('sf') && drives[filter]) sfRoute = filter;
  if ((filter==='sf-video' || filter==='south' || filter==='scenic') && !$('#profile').hidden) $('#profile-toggle').click();
  const views = filter === 'rno' || filter === 'truckee' ? ['rno','truckee'] :
    ['valley','south'].includes(filter) ? ['valley','south'] :
    filter === sfRoute || filter === 'sf-video' ? ['sf','sf-video'] :
    filter === 'ca' || filter === 'ca-video' ? ['ca','ca-video'] : [];
  routes.hidden = !views.length;
  routes.setAttribute('aria-label',views[0] === 'ca' ? 'California cameras' :
    views[0] === 'sf' ? 'San Francisco cameras' :
    views[0] === 'valley' ? 'Carson Valley cameras' : 'Route to Reno–Tahoe International Airport');
  const resort = resorts[filter];
  $('#ski-header').hidden = $('#ski-panel').hidden = !resort;
  if (resort) {
    $('#ski-header label').textContent = resort.name;
    $('#ski-track').setAttribute('aria-label','Select a '+resort.name+' ski run or lift');
    $('.ski-views').setAttribute('aria-label',resort.name+' map views');
    $('#ski-panel').setAttribute('aria-label',resort.name+' ski map');
    $('#ski-map-link').href = resort.map;
    $('#ski-status-link').href = resort.status;
    for (const [i,button] of [...document.querySelectorAll('.ski-views button:not(#ski-fit)')].entries())
      button.textContent = resort.sides[i];
  }
  $('#gap-tools').hidden = $('#gap-legend').hidden = filter==='scenic' || Boolean(resort) || $('#scene-controls').hidden;
  if (drive?.id !== filter || Boolean(drive?.reversed) !== toReno) {
    drive = drives[filter];
    if (drive && toReno) drive = reverseDrive(drive);
  }
  trip.show(drive);
  const scope = views[0]==='rno' ? 'airport' : views[0] || (drives[filter] ? filter.slice(0,2) : filter);
  for (const button of document.querySelectorAll('[data-filter]')) {
    button.setAttribute('aria-pressed', button.dataset.filter === scope);
  }
  for (const button of document.querySelectorAll('[data-route]')) {
    button.hidden = !views.includes(button.dataset.route);
    button.setAttribute('aria-pressed', button.dataset.route === 'sf' ? filter===sfRoute : button.dataset.route===filter);
  }
  matches = results(filter, search.value, toReno);
  $('#count').textContent = matches.length;
  $('#count').setAttribute('aria-label', matches.length + ' matching cameras');
  observer.disconnect();
  visible.clear();
  list.replaceChildren(...matches.map(c => {
    const row = buttons.get(c);
    row.href = (filter==='scenic' ? '#scenic/' : '#camera/')+c.id;
    return row;
  }));
  list.scrollTop = 0;
  // Play on an explicit camera selection, never just from typing or filtering.
  const selected = matches.find(c => c.id === id);
  const unlisted = unlistedCamera(id);
  choose(unlisted ? undefined : selected || matches[0], {reset:true, track, unlisted, play:Boolean(selected)});
  list.querySelectorAll('img').forEach(img => observer.observe(img.parentElement));
}

function switchTo(next) {
  filter = next;
  search.value = '';
  render();
}

function load() {
  const [area, id, number] = location.hash.slice(1).split('/');
  filter = filters.includes(area) ? area : 'all';
  // Preserve old bookmarks for cameras that are now only in the valley list.
  if (filter==='scenic' && ['carsoncitycam','mindenairport','genoapeak'].includes(id)) filter='valley';
  search.value = '';
  const track = resorts[filter] && id === 'trail' && /^\d+$/.test(number) ? number : undefined;
  render(id,track);
  if (id === 'gap') trip.selectGap(Number(number));
}

function step(delta) {
  const index = (matches.indexOf(current) + delta + matches.length) % matches.length;
  choose(matches[index]);
  if (matches.length > 1) {
    const next = matches[(index + delta + matches.length) % matches.length];
    const row = buttons.get(next);
    if (row.offsetTop < list.offsetTop + list.scrollTop ||
        row.offsetTop + row.offsetHeight > list.offsetTop + list.scrollTop + list.clientHeight) {
      list.scrollTop = row.offsetTop - list.offsetTop;
    }
  }
}

$('.filters').onclick = event => {
  const option = event.target.closest('button[data-filter]');
  if (!option) return;
  const menu = option.closest('details');
  if (menu) closeMenu(menu);
  const value = option.dataset.filter;
  if (value === 'sj' || value === 'sf') {
    switchTo(cityRoute(value, filter==='sf-video' ? sfRoute : filter));
  } else switchTo(value === 'airport' ? 'rno' : value);
};
$('#reverse-trip').onclick = () => {
  toReno = !toReno;
  const next = new URL(location.href);
  if (toReno) next.searchParams.set('to','reno');
  else next.searchParams.delete('to');
  history.replaceState(null, '', next);
  switchTo(filter);
};
function selectShortcut(event) {
  if (search.value) {
    search.value = '';
    render();
  }
  const camera = matches.find(c => c.id === event.currentTarget.dataset.camera);
  if (camera) choose(camera);
}
for (const button of document.querySelectorAll('[data-camera]')) button.onclick = selectShortcut;
routes.onclick = event => {
  const value = event.target.closest('button')?.dataset.route;
  if (value) switchTo(value==='sf' ? sfRoute : value);
};
$('#prev').onclick = () => step(-1);
$('#next').onclick = () => step(1);
$('#reset').onclick = () => { switchTo('all'); search.focus(); };
search.addEventListener('input', () => render());
window.addEventListener('hashchange', load);
function closeMenu(menu) {
  menu.open = false;
  menu.querySelector('summary').focus({preventScroll:true});
}

function closeOutside(event) {
  for (const menu of menus) {
    if (menu.open && !menu.contains(event.target)) menu.open = false;
  }
}
document.addEventListener('click', closeOutside);
document.addEventListener('focusin', closeOutside);
document.addEventListener('keydown', event => {
  if (event.key === 'Escape') {
    for (const menu of menus) if (menu.open) closeMenu(menu);
    return;
  }
  const menu = event.target.closest('.filter-menu');
  if (!menu || !['ArrowUp','ArrowDown'].includes(event.key)) return;
  event.preventDefault();
  menu.open = true;
  const items = [...menu.querySelectorAll('button')];
  const index = items.indexOf(event.target);
  const next = event.key === 'ArrowDown' ? index+1 : (index<0 ? items.length : index)-1;
  items[(next+items.length)%items.length].focus();
});

function unavailable() {
  scene?.destroy();
  scene = undefined;
  $('#landscape').replaceChildren();
  $('.scene-tools').hidden = true;
  $('#gap-tools').hidden = true;
  $('#pass-zoom').hidden = true;
  $('#bay-zoom').hidden = true;
  $('#scene-controls').hidden = true;
  $('#ski-reading').textContent = 'The trail layer needs a working 3D map. See the official map below.';
  $('#shade').disabled = true;
  const notice = $('#scene-loading');
  notice.textContent = 'The 3D map needs WebGL and a network connection. Cameras and route profiles are still available.';
  notice.hidden = false;
}

load();
// The directory, player and profile chart can run even if WebGL is unavailable.
import('./scene.mjs?v=31').then(({createScene}) => {
  scene = createScene({select: choose, heights, trip, state: sceneState(), unavailable});
}).catch(unavailable);
