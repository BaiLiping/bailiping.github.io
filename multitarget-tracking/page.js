const toggle = document.querySelector('.contents button');
const links = [...document.querySelectorAll('#sections a')];
const sections = links.map(a => document.querySelector(a.hash));
toggle.hidden = false;

function markChapter() {
  const end = window.scrollY + innerHeight >= document.documentElement.scrollHeight - 2;
  const current = end ? sections.length - 1 : sections.findLastIndex(s => s.getBoundingClientRect().top <= 130);
  links.forEach((a,i) => {
    if (i === current) a.setAttribute('aria-current','location');
    else a.removeAttribute('aria-current');
  });
  const title = links[current]?.textContent || 'On this page';
  if (toggle.textContent !== title) toggle.textContent = title;
}
function closeMenu() {
  toggle.setAttribute('aria-expanded', 'false');
}
toggle.addEventListener('click', () => toggle.setAttribute('aria-expanded', String(toggle.getAttribute('aria-expanded') !== 'true')));
toggle.parentElement.addEventListener('keydown', e => {
  if (e.key === 'Escape') {
    closeMenu();
    toggle.focus();
  }
});
document.addEventListener('click', e => {
  if (e.target !== toggle) closeMenu();
});
function revealTarget() {
  const target = document.getElementById(location.hash.slice(1));
  const group = target?.closest('details');
  if (group) {
    group.open = true;
    target.scrollIntoView();
  }
  markChapter();
}
window.addEventListener('hashchange', revealTarget);
window.addEventListener('scroll', markChapter, {passive:true});
window.addEventListener('resize', markChapter);
revealTarget();

// Show a still from the same GIF when motion is disabled.
const motion = document.querySelector('#motion');
const image = document.querySelector('.hero-figure img');
const still = document.createElement('canvas');
function pause() {
  still.width = image.naturalWidth;
  still.height = image.naturalHeight;
  still.getContext('2d').drawImage(image, 0, 0);
  still.setAttribute('role','img');
  still.setAttribute('aria-label',image.alt);
  image.after(still);
  image.hidden = true;
  motion.textContent = 'Play · 2×';
}
motion.addEventListener('click', () => {
  if (!image.hidden) return pause();
  still.remove();
  image.hidden = false;
  motion.textContent = 'Pause · 2×';
});
function ready() {
  motion.hidden = false;
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) pause();
}
if (image.complete && image.naturalWidth) ready();
else image.addEventListener('load', ready, {once:true});

// The length of the viewing instructions changes with the selected scene.
const viewer = document.querySelector('.viewer');
viewer.addEventListener('load', () => {
  const panel = viewer.contentDocument?.querySelector('main');
  if (!panel) return;
  const observer = new ResizeObserver(() => {
    viewer.style.height = (panel.offsetHeight + 2) + 'px';
  });
  observer.observe(panel);
});
