const room = document.getElementById('photo-room');
const photo = document.getElementById('photo');
const error = document.getElementById('photo-error');
const angles = document.getElementById('photo-angle');
const more = document.getElementById('more');
const nav = document.querySelector('.mode-switch');
let sourcePromise;
const matchButton = document.getElementById('match-view');
const compareButton = document.getElementById('compare-view');
const comparison = document.getElementById('comparison-controls');
const split = document.getElementById('comparison-split');
function matchPhoto() {
  const view = angles.selectedOptions[0]?.dataset.photoView;
  if (view) window.dispatchEvent(new CustomEvent('match-mr2-view', { detail: view }));
}
function shareFrame() {
  const url = new URL(location.href);
  if (!room.hidden && angles.selectedIndex >= 0) url.searchParams.set('frame', angles.selectedIndex);
  else url.searchParams.delete('frame');
  if (comparison.hidden) url.searchParams.delete('compare');
  else url.searchParams.set('compare', '1');
  if (url.href !== location.href) history.replaceState(history.state, '', url.href);
}
function compare(enabled) {
  comparison.hidden = !enabled;
  compareButton.setAttribute('aria-pressed', String(enabled));
  document.documentElement.classList.toggle('compare-photos', enabled);
  if (enabled) matchPhoto();
  shareFrame();
}
compareButton.addEventListener('click', () => compare(comparison.hidden));
split.addEventListener('input', () => {
  room.style.setProperty('--photo-share', split.value + '%');
  split.setAttribute('aria-valuetext', split.value + ' percent photo');
});
matchButton.addEventListener('click', () => {
  const option = angles.selectedOptions[0];
  if (!option?.dataset.photoView) return;
  // Use the fitted camera's bookmark so sharing or reloading this view keeps
  // the correct engine assembly, lid position, lens and framing.
  location.hash = option.dataset.photoView;
});

function updateMatch() {
  const option = angles.selectedOptions[0];
  compareButton.disabled = matchButton.disabled = !option?.dataset.photoView || document.documentElement.dataset.modelReady !== 'stock';
  matchButton.textContent = 'Match in 3D';
}
window.addEventListener('model-ready', () => {
  updateMatch();
  if (!comparison.hidden) matchPhoto();
});

function showAngle() {
  const option = angles.selectedOptions[0];
  if (!option) return;
  error.hidden = true;
  photo.hidden = false;
  photo.alt = option.dataset.alt || option.label + ' on the reference 1988 Toyota MR2 Supercharged';
  document.getElementById('photo-credit').textContent = option.dataset.credit || 'JWeston listing via Bring a Trailer';
  const listing = document.querySelector('#photo-listing a');
  const license = document.getElementById('photo-license');
  const source = option.dataset.source || 'https://bringatrailer.com/listing/1988-toyota-mr2-supercharged-31/';
  listing.href = source;
  listing.textContent = option.dataset.license ? 'Wikimedia Commons' : 'View listing';
  const unavailable = error.querySelector('a');
  unavailable.href = source;
  unavailable.textContent = option.dataset.license ? 'Open the source photograph' : 'View the Bring a Trailer listing';
  license.hidden = !option.dataset.license;
  if (!license.hidden) {
    license.querySelector('a').href = option.dataset.license;
    license.querySelector('a').textContent = option.dataset.licenseText;
  }
  const fullPhoto = document.getElementById('full-photo');
  fullPhoto.href = option.dataset.original || option.value;
  fullPhoto.hidden = false;
  room.style.setProperty('--frame-aspect', option.dataset.aspect);
  updateMatch();
  if (!comparison.hidden) matchPhoto();
  shareFrame();
  document.getElementById('compare-frames').href = './frame-by-frame/#' + option.dataset.photoView;
  photo.dataset.fallback = './frame-by-frame/frames/' + option.dataset.photoView.slice(6) + '-photo.webp';
  photo.src = option.value;
}

function moveAngle(delta) {
  if (!angles.length) return;
  angles.selectedIndex = (angles.selectedIndex + delta + angles.length) % angles.length;
  showAngle();
}

photo.addEventListener('error', () => {
  // The listing host may block a remote image. Keep the matched view available.
  if (photo.dataset.fallback) {
    photo.src = photo.dataset.fallback;
    delete photo.dataset.fallback;
    return;
  }
  compare(false);
  photo.hidden = true;
  error.hidden = false;
});
photo.draggable = false;
angles.addEventListener('change', showAngle);
document.getElementById('previous-view').addEventListener('click', () => moveAngle(-1));
document.getElementById('next-view').addEventListener('click', () => moveAngle(1));

function selectRequestedPhoto() {
  const preset = document.documentElement.dataset.photoPreset;
  if (!preset) {
    const params = new URLSearchParams(location.search);
    const frame = params.get('frame');
    if (/^\d+$/.test(frame) && Number(frame) < angles.length) {
      angles.selectedIndex = Number(frame);
      if (params.get('compare') === '1' && !params.has('model')) compare(true);
    }
    return;
  }
  const option = [...angles.options].find(item => item.dataset.photoView === preset || item.dataset.preset === preset);
  if (option) angles.selectedIndex = option.index;
  delete document.documentElement.dataset.photoPreset;
}

async function loadAngles() {
  if (angles.length) {
    selectRequestedPhoto();
    showAngle();
    return;
  }
  try {
    sourcePromise ??= fetch('./mr2-views.json?v=4dc3d661b30f').then(response => {
      if (!response.ok) throw new Error('Camera list unavailable');
      return response.json();
    });
    const sources = await sourcePromise;
    if (angles.length || room.hidden) return;
    for (const groupName of ['Interior', 'Powertrain', 'Exterior', 'Engine details']) {
      const group = document.createElement('optgroup');
      group.label = groupName;
      for (const view of sources.filter(item => item.group === groupName)) {
        const option = new Option(view.label, view.preview || view.image);
        option.dataset.original = view.original || view.image;
        if (view.source) option.dataset.source = view.source;
        if (view.license) {
          option.dataset.license = view.license;
          option.dataset.licenseText = view.licenseText;
        }
        if (view.credit) option.dataset.credit = view.credit;
        if (view.alt) option.dataset.alt = view.alt;
        option.dataset.photoView = view.photoView;
        option.dataset.aspect = view.aspect;
        option.dataset.preset = view.preset || '';
        group.append(option);
      }
      angles.append(group);
    }
    selectRequestedPhoto();
    showAngle();
  } catch {
    sourcePromise = undefined;
    photo.hidden = true;
    error.hidden = false;
  }
}

// Each tab is a URL hash. Every hash without its own tab, such as #rear, shows the 3D model.
function updateMode() {
  const gallery = location.hash === '#mr2-views';
  const tab = gallery ? '#mr2-views' : '#model';
  document.documentElement.classList.toggle('show-photos', gallery);
  document.documentElement.classList.remove('hide-hud');
  room.hidden = !gallery;
  if (!gallery) {
    if (!comparison.hidden) compare(false);
    else shareFrame();
  }
  more.open = false;
  for (const link of nav.querySelectorAll('a')) {
    if (link.hash === tab) link.setAttribute('aria-current', 'true');
    else link.removeAttribute('aria-current');
  }
  if (gallery) loadAngles();
  window.dispatchEvent(new Event('studio-mode-change'));
}

window.addEventListener('hashchange', updateMode);
updateMode();
document.addEventListener('pointerdown', event => {
  if (more.open && !more.contains(event.target)) more.open = false;
});
more.addEventListener('click', event => {
  if (event.target.closest('[data-panel]')) {
    more.open = false;
    more.querySelector('summary').focus({ preventScroll: true });
  }
});
window.addEventListener('keydown', event => {
  if (event.altKey || event.ctrlKey || event.metaKey) return;
  if (event.key === 'Escape' && more.open) {
    more.open = false;
    more.querySelector('summary').focus();
  }
  if (room.hidden || event.target === angles || event.target === split) return;
  if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
    event.preventDefault();
    moveAngle(event.key === 'ArrowLeft' ? -1 : 1);
  }
});
let swipe;
room.querySelector('figure').addEventListener('pointerdown', event => {
  if (!event.isPrimary || event.button !== 0 || event.target.closest('a, button')) return;
  swipe = { x: event.clientX, y: event.clientY };
  event.currentTarget.setPointerCapture(event.pointerId);
});
room.addEventListener('pointerup', event => {
  if (!swipe) return;
  const dx = event.clientX - swipe.x;
  if (Math.abs(dx) > 45 && Math.abs(dx) > Math.abs(event.clientY - swipe.y)) moveAngle(dx < 0 ? 1 : -1);
  swipe = null;
});
room.addEventListener('pointercancel', () => { swipe = null; });
