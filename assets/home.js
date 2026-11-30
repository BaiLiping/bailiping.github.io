/* Shared navigation for the homepage and the standalone category pages.
   Every category has a real URL and works without JavaScript. */
(() => {
  const tablist = document.querySelector('.category-tabs');
  if (!tablist) return;

  const tabs = [...tablist.querySelectorAll('.category-tab')];
  const isHome = location.pathname === '/' || location.pathname === '/index.html';

  function revealTab(tab) {
    const bounds = tab.getBoundingClientRect();
    const rail = tablist.getBoundingClientRect();
    if (bounds.left < rail.left) tablist.scrollLeft -= rail.left - bounds.left;
    if (bounds.right > rail.right) tablist.scrollLeft += bounds.right - rail.right;
  }

  // Keep existing bookmarks and article backlinks working. Only the old
  // homepage category fragments are migrated, not ordinary article anchors.
  function migrateLegacyCategory() {
    if (!isHome) return false;
    const category = location.hash.slice(1).replace(/^group-/, '');
    const tab = tabs.find(item => item.id === 'tab-' + category);
    if (!tab) return false;
    const url = new URL(tab.href);
    url.search = location.search;
    location.replace(url.href);
    return true;
  }

  if (migrateLegacyCategory()) return;
  if (isHome) window.addEventListener('hashchange', migrateLegacyCategory);

  const currentPage = tablist.querySelector('[aria-current="page"]') ||
    (isHome ? tabs.find(tab => tab.id === 'tab-work') : null);

  if (currentPage) {
    currentPage.setAttribute('aria-current', 'page');
    revealTab(currentPage);
  }

  // index.html remains the source for all category lists. On the homepage,
  // show Work by default. Generated category pages already contain only
  // their own section, including when JavaScript is disabled.
  if (isHome) {
    document.querySelectorAll('main > .group').forEach(panel => {
      panel.hidden = panel.id !== 'work';
    });
  }

  // These are ordinary page links: Enter follows a link, modified clicks
  // open new tabs, and browser Back/Forward and refresh work natively.
  // Arrow keys and Home/End also let keyboard users move along the rail.
  tabs.forEach((tab, index) => {
    tab.addEventListener('keydown', event => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      let next;
      if (event.key === 'ArrowRight') next = (index + 1) % tabs.length;
      if (event.key === 'ArrowLeft') next = (index - 1 + tabs.length) % tabs.length;
      if (event.key === 'Home') next = 0;
      if (event.key === 'End') next = tabs.length - 1;
      if (next === undefined) return;
      event.preventDefault();
      tabs[next].focus({ preventScroll: true });
      revealTab(tabs[next]);
    });
  });
})();
