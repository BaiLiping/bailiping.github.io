import { catalog, filters, results, cameraHash } from './catalog.mjs?v=2';
import { cameraMap } from './map.mjs?v=3';
import { showCamera } from './player.mjs?v=2';
import { elevation } from './elevation.mjs?v=3';
import { setupViews } from './views.mjs';

const $ = selector => document.querySelector(selector);
const search = $('#search');
const list = $('#locations');
const conditions = $('#conditions');
const routes = $('#routes');
const map = cameraMap(choose);
const heights = elevation(map);
const views = setupViews(choose, heights, map);
let current, matches = [], filter = 'all';

// Fetch thumbnails only for the visible part of the list.
const visible = new Set();
const observer = new IntersectionObserver(entries => {
  for (const {target, isIntersecting} of entries) {
    if (isIntersecting && target.isConnected) {
      visible.add(target);
      if (!target.src || Date.now() - Number(target.dataset.loaded) > 60000) loadThumb(target);
    } else visible.delete(target);
  }
}, {root: list, rootMargin: '90px'});

function loadThumb(img) {
  img.dataset.loaded = Date.now();
  img.src = img.dataset.src + '?t=' + Math.floor(Date.now() / 60000);
}

setInterval(() => {
  if (!document.hidden) visible.forEach(loadThumb);
}, 60000);

const buttons = new Map(catalog.map(c => {
  const button = $('#row').content.firstElementChild.cloneNode(true);
  button.dataset.id = c.id;
  button.querySelector('strong').textContent = c.name;
  button.querySelector('small').textContent = c.resortIndex ? c.area :
    c.road + ' · ' + c.area + (!c.stream && !c.embed ? ' · Source only' : '');
  const img = button.querySelector('img');
  img.dataset.src = c.photo;
  img.onerror = () => { img.hidden = true; };
  img.onload = () => { img.hidden = false; };
  button.onclick = () => choose(c);
  return [c, button];
}));

function choose(camera, reset = false) {
  const focusRow = list.contains(document.activeElement);
  if (current) buttons.get(current).hidden = false;
  current = camera;
  $('#detail').hidden = !camera;
  $('#empty').hidden = !!camera;
  showCamera(camera);
  map.update(matches, camera, filter === 'rno' || filter === 'truckee', reset);
  heights.select(camera, filter, reset);
  views.update(matches, camera, filter, reset);
  const hash = cameraHash(filter, camera);
  if (hash !== location.hash) history.replaceState(null, '', location.pathname + location.search + hash);
  if (!camera) return;
  buttons.get(camera).hidden = true;
  $('#name').textContent = camera.name;
  $('#road').textContent = camera.resortIndex ? camera.area : camera.road;
  $('#source').textContent = camera.resortIndex ? 'Resort cams' : camera.provider;
  $('#source').href = camera.url;
  $('#google').href = camera.google;
  $('#google').setAttribute('aria-label', 'Open ' + camera.name + ' in Google Maps');
  $('#prev').disabled = $('#next').disabled = matches.length <= 1;
  if (!reset) {
    if (focusRow) $('#name').focus({preventScroll: true});
    if (matchMedia('(max-width: 760px)').matches) {
      $('#detail').scrollIntoView({block: 'nearest', behavior: 'instant'});
    }
  }
}

function render(id) {
  const airport = filter === 'rno' || filter === 'truckee';
  routes.hidden = !airport;
  for (const button of document.querySelectorAll('[data-filter]')) {
    button.setAttribute('aria-pressed', button.dataset.filter === (airport ? 'airport' : filter));
  }
  for (const button of document.querySelectorAll('[data-route]')) {
    button.setAttribute('aria-pressed', button.dataset.route === filter);
  }
  matches = results(filter, search.value);
  $('#count').textContent = matches.length;
  $('#count').setAttribute('aria-label', matches.length + ' matching cameras');
  observer.disconnect();
  visible.clear();
  list.replaceChildren(...matches.map(c => buttons.get(c)));
  list.scrollTop = 0;
  choose(matches.find(c => c.id === id) || matches[0], true);
  list.querySelectorAll('img').forEach(img => observer.observe(img));
}

function switchTo(next) {
  filter = next;
  search.value = '';
  render();
}

function load() {
  const [area, id] = location.hash.slice(1).split('/');
  filter = filters.includes(area) ? area : 'all';
  search.value = '';
  render(id);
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
  const value = event.target.closest('button')?.dataset.filter;
  if (value) switchTo(value === 'airport' ? 'rno' : value);
};
routes.onclick = event => {
  const value = event.target.closest('button')?.dataset.route;
  if (value) switchTo(value);
};
$('#prev').onclick = () => step(-1);
$('#next').onclick = () => step(1);
$('#reset').onclick = () => { switchTo('all'); search.focus(); };
search.addEventListener('input', () => render());
window.addEventListener('hashchange', load);
document.addEventListener('click', event => {
  if (!conditions.contains(event.target)) conditions.open = false;
});
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && conditions.open) {
    conditions.open = false;
    conditions.querySelector('summary').focus();
  }
});
load();
views.start();
