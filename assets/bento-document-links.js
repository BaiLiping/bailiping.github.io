// The presentation engine handles slide IDs. A document URL in the same
// field needs normal browser navigation. Leave the visual editor untouched.
(() => {
  const selector = '.bento-slide [data-link]';
  const isDocument = value => /^(?:https?:\/\/|\.\/)/i.test(value);
  function activeLink(event) {
    const link = event.target.closest?.(selector);
    if (!link || link.closest('.reveal.overview')) return null;
    if (document.body.hasAttribute('data-bailiping-editor') && !link.closest('.bento-present-overlay')) return null;
    return link;
  }
  function decorate() {
    for (const link of document.querySelectorAll(selector)) {
      if (!link.dataset.link || link.hasAttribute('role')) continue;
      link.setAttribute('role', 'link');
      link.tabIndex = 0;
    }
  }
  document.addEventListener('click', event => {
    const link = activeLink(event);
    if (!link || !isDocument(link.dataset.link)) return;
    event.preventDefault();
    event.stopPropagation();
    if (event.ctrlKey || event.metaKey || event.shiftKey) {
      window.open(link.dataset.link, '_blank', 'noopener');
    } else {
      location.assign(link.dataset.link);
    }
  }, true);
  document.addEventListener('keydown', event => {
    if (event.key !== 'Enter' || event.defaultPrevented) return;
    const link = activeLink(event);
    if (!link || link !== event.target) return;
    event.preventDefault();
    event.stopPropagation();
    link.click();
  }, true);
  new MutationObserver(decorate).observe(document.body, {childList:true, subtree:true});
  decorate();
})();
