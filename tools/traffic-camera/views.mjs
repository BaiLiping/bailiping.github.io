// Keep the player and directory mounted while swapping just the map.
export function setupViews(select, heights, flatView) {
  const tabs = [...document.querySelectorAll('.map-tabs button')];
  const flat = document.querySelector('#map');
  const panel = document.querySelector('#scene');
  const controls = document.querySelector('#scene-controls');
  const loading = document.querySelector('#scene-loading');
  const warning = document.querySelector('#view-message');
  const shade = document.querySelector('#shade');
  let active = false;
  let scene, pending, state, noticeTimer;

  function switchTab(use3d) {
    active = use3d;
    tabs.forEach((tab, i) => {
      const current = i === Number(active);
      tab.setAttribute('aria-selected', String(current));
      tab.tabIndex = current ? 0 : -1;
    });
    flat.inert = active;
    flatView.setVisible?.(!active);
    flat.setAttribute('aria-hidden', String(active));
    panel.hidden = controls.hidden = !active;
    document.body.classList.toggle('mode-3d', active);
    const url = new URL(location.href);
    if (active) url.searchParams.set('view','3d');
    else url.searchParams.delete('view');
    if (url.href !== location.href) history.replaceState(null, '', url);
  }

  function unavailable() {
    scene?.destroy();
    scene = pending = undefined;
    document.querySelector('#landscape').replaceChildren();
    if (!active) return;
    switchTab(false);
    tabs[0].focus({preventScroll: true});
    warning.textContent = '3D could not load. Check WebGL and your connection. The 2D map is still available.';
    warning.hidden = false;
    noticeTimer = setTimeout(() => { warning.hidden = true; }, 8000);
  }

  async function change(use3d) {
    if (active === use3d) return;
    clearTimeout(noticeTimer);
    warning.hidden = true;
    switchTab(use3d);
    if (!active) {
      scene?.suspend();
      heights.probe(null);
      return;
    }
    if (!scene) {
      loading.hidden = false;
      pending ??= import('./scene.mjs').then(module =>
        module.createScene({ select, heights, state, unavailable }));
      try {
        scene = await pending;
      } catch {
        unavailable();
        return;
      }
    }
    if (!active) return scene.suspend();
    scene.show(state);
  }

  tabs.forEach((tab, i) => {
    tab.onclick = () => change(i === 1);
    tab.onkeydown = event => {
      if (!['ArrowRight','ArrowLeft','Home','End'].includes(event.key)) return;
      event.preventDefault();
      const next = event.key === 'Home' ? 0 : event.key === 'End' ? 1 : 1-i;
      tabs[next].focus();
      change(next === 1);
    };
  });

  shade.addEventListener('change', () => scene?.shade(shade.checked));
  heights.onProfile(() => { if (active) scene?.profile(); });
  return {
    update(rows, camera, filter, reset) {
      state = {rows, camera, filter};
      if (active) scene?.update(state, reset);
    },
    start() { if (new URL(location.href).searchParams.get('view') === '3d') change(true); },
  };
}
