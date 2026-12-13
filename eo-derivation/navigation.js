/* The index, chapters and deep links are ordinary links. Enhance them in place. */
(() => {
  'use strict';
  const guide = document.querySelector('.guide');
  const toggle = guide.querySelector('.contents-button');
  const searchButton = guide.querySelector('.search-button');
  const locationLabel = guide.querySelector('.location');
  const outline = guide.querySelector('.outline');
  const toc = guide.querySelector('.toc');
  const fold = toc.querySelector('button');
  const models = document.querySelector('#models');
  const field = document.querySelector('#find');
  const matches = document.querySelector('#matches');
  const results = matches.querySelector('nav');
  const status = matches.querySelector('[role=status]');
  const mobile = matchMedia('(max-width: 1000px)');
  const byHash = hash => document.getElementById(hash.slice(1));
  const terms = text => text.toLowerCase().replace(/pre[ -]?cluster(?:ed|ing)?/g, 'precluster')
    .replace(/\b(?:slide|deck|presentation)s?\b/g, 'slide')
    .replace(/\b(?:equation|eq)s?\b/g, 'equation')
    .replace(/\b([as])\s*\.?\s*([1-9])\b/g, '$1$2').replace(/[^a-z0-9]+/g, ' ').trim();

  // Share the article's anchors and labels between the outline and search.
  const entries = [];
  function record(node, link, name, chapter = null) {
    const prefix = chapter?.name || '';
    const heading = node.matches('h3') ? node : node.querySelector('h1,h2');
    const equation = name.startsWith('A.') ? 'equation' : '';
    const words = terms([node.id, prefix, name, equation, node.dataset.terms, heading?.textContent].join(' ')).split(' ');
    if (!node.matches('details')) node.tabIndex = -1;
    const entry = { node, link, name, chapter, words };
    entries.push(entry);
    return entry;
  }
  for (const link of toc.querySelectorAll('a')) {
    const section = byHash(link.hash);
    const chapter = record(section, link, link.textContent.trim());
    if (section.id === 'overview') {
      record(document.getElementById('assumptions'), null, 'Model assumptions and notation', chapter);
    }
    const parts = section.querySelectorAll('[data-step]');
    if (!parts.length) continue;
    const steps = document.createElement('div');
    steps.className = 'steps';
    steps.hidden = true;
    link.after(steps);
    chapter.steps = steps;
    for (const node of parts) {
      const item = document.createElement('a');
      item.href = '#' + node.id;
      const label = node.dataset.step;
      for (const part of label.split('  ')) {
        const span = document.createElement('span');
        span.textContent = part;
        if (item.childElementCount) item.append(' ');
        item.append(span);
      }
      steps.append(item);
      record(node, item, label, chapter);
    }
  }

  // Only surface slide links for a slide query, keeping article results uncluttered.
  const slideLinks = [...document.querySelectorAll('main a[href*="eo-derivation-slides/"][aria-label]')].map(a => {
    const name = a.getAttribute('aria-label');
    return { name, href: a.href, words: terms(name).split(' ') };
  });

  function expandModels(show) {
    models.hidden = !show;
    fold.setAttribute('aria-expanded', String(show));
  }
  fold.addEventListener('click', () => expandModels(models.hidden));

  let current;
  function showCurrent() {
    if (!current || field.value || (mobile.matches && !guide.classList.contains('open'))) return;
    const link = current.link || current.chapter.link;
    if (!link.getClientRects().length) return;
    const box = outline.getBoundingClientRect();
    const rect = link.getBoundingClientRect();
    if (rect.top < box.top || rect.bottom > box.bottom) {
      outline.scrollTop += rect.top - box.top - (box.height - rect.height) / 2;
    }
  }
  function mark(entry) {
    if (current === entry) return;
    const chapter = entry.chapter || entry;
    const previous = current?.chapter || current;
    previous?.link.classList.remove('current-chapter');
    (current?.link || previous?.link)?.removeAttribute('aria-current');
    if (previous?.steps && previous !== chapter) previous.steps.hidden = true;
    if (chapter.steps) {
      chapter.steps.hidden = false;
      if (previous !== chapter) expandModels(true);
    }
    if (chapter !== entry && entry.link) chapter.link.classList.add('current-chapter');
    (entry.link || chapter.link).setAttribute('aria-current', 'location');
    const code = chapter.link.querySelector('b')?.textContent;
    locationLabel.textContent = code && entry.chapter
      ? code + ' · ' + entry.name.split('  ')[0] : chapter.name;
    current = entry;
    showCurrent();
  }

  // Track the reading position without rewriting links in the browser's history.
  let readingWidth;
  let bookmark;
  function stepBounds(start, end) {
    const top = start.getBoundingClientRect().top;
    const bottom = end ? end.getBoundingClientRect().top : document.documentElement.scrollHeight - scrollY;
    return { top: top - parseFloat(getComputedStyle(start).scrollMarginTop), height: Math.max(1, bottom - top) };
  }
  function updatePosition() {
    if (readingWidth && innerWidth !== readingWidth) return;
    const line = (mobile.matches ? toggle.parentElement.offsetHeight : 0) + 60;
    const atBottom = innerHeight + scrollY >= document.documentElement.scrollHeight - 2;
    let active = entries[0];
    for (const entry of entries) {
      if (entry.node.getBoundingClientRect().top > line) break;
      active = entry;
    }
    if (atBottom) {
      const selected = entries.find(e => e.node === byHash(location.hash));
      active = selected && selected.node.getBoundingClientRect().top >= 0 ? selected : entries.at(-1);
    }
    mark(active);
    // Keep progress within the visible step, even when the last clicked
    // link is several pages above the text that is currently being read.
    const start = active.node;
    const end = entries[entries.indexOf(active) + 1]?.node;
    const { top, height } = stepBounds(start, end);
    bookmark = scrollY > 0 ? { start, end, fraction: Math.max(0, -top / height) } : null;
  }
  let frame;
  function track() {
    if (frame) return;
    frame = requestAnimationFrame(() => { frame = 0; updatePosition(); });
  }
  addEventListener('scroll', track, { passive: true });
  addEventListener('resize', track);
  document.querySelector('main').addEventListener('toggle', track, true);

  function filter() {
    const query = terms(field.value);
    matches.hidden = !query;
    toc.hidden = !!query;
    results.replaceChildren();
    outline.scrollTop = 0;
    if (!query) {
      showCurrent();
      return;
    }
    const words = query.split(' ');
    const options = words.includes('slide') ? slideLinks : entries;
    const found = options.filter(entry => words.every(word =>
      entry.words.some(token => token.startsWith(word))));
    for (const entry of found) {
      const link = document.createElement('a');
      link.href = entry.href || '#' + entry.node.id;
      if (entry.chapter) {
        const context = document.createElement('small');
        context.textContent = entry.chapter.name;
        link.append(context);
      }
      link.append(entry.name);
      results.append(link);
    }
    status.textContent = found.length ? found.length + (found.length === 1 ? ' match' : ' matches') : 'No matches';
    if (!found.length) results.textContent = 'Try “GrBP”, “A.9” or “factor graph”.';
  }
  function clearSearch() {
    if (!field.value && matches.hidden) return;
    field.value = '';
    filter();
  }
  field.addEventListener('input', filter);
  function openPanel(open) {
    const visible = mobile.matches && open;
    guide.classList.toggle('open', visible);
    toggle.setAttribute('aria-expanded', String(visible));
    if (!visible) clearSearch();
    if (visible) showCurrent();
  }
  function find() {
    if (mobile.matches) openPanel(true);
    field.focus({ preventScroll: true });
    field.select();
  }
  toggle.addEventListener('click', () => openPanel(!guide.classList.contains('open')));
  searchButton.addEventListener('click', find);
  mobile.addEventListener('change', () => { openPanel(false); showCurrent(); });
  function closeOutside(event) {
    if (guide.classList.contains('open') && !guide.contains(event.target)) openPanel(false);
  }
  document.addEventListener('pointerdown', closeOutside);
  document.addEventListener('focusin', closeOutside);
  document.addEventListener('keydown', event => {
    if (event.altKey || event.metaKey || event.ctrlKey || event.isComposing) return;
    const target = event.target;
    if (event.key === '/' && !target.matches('input, textarea, select, [contenteditable]')) {
      event.preventDefault();
      find();
    } else if (event.key === 'Escape' && guide.contains(target)) {
      event.preventDefault();
      if (field.value) {
        clearSearch();
        field.focus();
      } else if (mobile.matches) {
        openPanel(false);
        toggle.focus({ preventScroll: true });
      } else {
        field.blur();
      }
    } else if (target === field && event.key === 'Enter' && !matches.hidden) {
      event.preventDefault();
      results.querySelector('a')?.click();
    } else if ((target === field || results.contains(target)) && !matches.hidden &&
               (event.key === 'ArrowDown' || event.key === 'ArrowUp')) {
      event.preventDefault();
      if (target === field) results.querySelector('a')?.focus();
      else if (event.key === 'ArrowUp') (target.previousElementSibling || field).focus();
      else target.nextElementSibling?.focus();
    }
  });

  // Fit equations that are just too wide. Keep larger ones legible and show
  // how far the reader has scrolled within the expression.
  function sizeEquations() {
    const formulas = [...document.querySelectorAll('mjx-container[display=true], .cmp mjx-container')];
    for (const formula of formulas) formula.style.removeProperty('--math-size');
    const widths = formulas.map(f => [f.clientWidth, f.scrollWidth]);
    formulas.forEach((f, index) => {
      const [width, content] = widths[index];
      if (width < content && f.hasAttribute('display')) {
        f.style.setProperty('--math-size', Math.max(.9, (width - 3) / content * 1.05) + 'em');
      }
    });
    // Measure the whole group before changing its styles. Reading scrollLeft
    // between changes can force a new layout for every equation.
    const sizes = formulas.map(f => [f.clientWidth, f.scrollWidth, f.scrollLeft]);
    formulas.forEach((f, index) => {
      const [width, content, left] = sizes[index];
      const wide = content > width + 1;
      f.classList.toggle('wide', wide);
      if (!wide) return;
      f.style.setProperty('--thumb', 100 * width / content + '%');
      f.style.setProperty('--position', 100 * left / (content - width) + '%');
    });
  }
  document.addEventListener('scroll', event => {
    const node = event.target;
    if (node.matches?.('mjx-container.wide')) {
      const range = node.scrollWidth - node.clientWidth;
      if (range) node.style.setProperty('--position', 100 * node.scrollLeft / range + '%');
    }
  }, { capture: true, passive: true });

  // Give native hash navigation a stable target before and after math layout.
  function reveal(target) {
    if (target?.matches('details')) target.open = true;
  }
  document.addEventListener('click', event => {
    if (event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    const link = event.target.closest('a[href^="#"]');
    if (!link) return;
    const target = byHash(link.hash);
    if (!target) return;
    reveal(target);
    requestAnimationFrame(() => {
      if (guide.contains(link)) openPanel(false);
      if (target.closest('section')?.querySelector('[data-step]')) expandModels(true);
      const focus = target.matches('details') ? target.querySelector('summary') : target;
      focus.focus({ preventScroll: true });
      track();
    });
  });
  let followHash = true;
  const release = () => {
    followHash = false;
    if (innerWidth !== readingWidth) bookmark = null;
  };
  addEventListener('wheel', release, { passive: true });
  addEventListener('touchmove', release, { passive: true });
  addEventListener('keydown', event => {
    if (['Tab', 'ArrowUp', 'ArrowDown', 'PageUp', 'PageDown', 'End', 'Home', ' '].includes(event.key)) release();
  });
  addEventListener('hashchange', () => {
    followHash = true;
    bookmark = null;
    reveal(byHash(location.hash));
    track();
  });
  document.documentElement.classList.add('enhanced');
  reveal(byHash(location.hash));
  updatePosition();
  addEventListener('load', async () => {
    try {
      await window.MathJax?.startup?.promise;
    } catch (error) {
      console.warn('Math typesetting did not complete', error);
    }
    await document.fonts.ready;
    sizeEquations();
    readingWidth = innerWidth;
    let timer;
    addEventListener('resize', () => {
      clearTimeout(timer);
      if (readingWidth === innerWidth) return;
      timer = setTimeout(() => {
        sizeEquations();
        if (bookmark) {
          const { top, height } = stepBounds(bookmark.start, bookmark.end);
          scrollBy(0, top + height * bookmark.fraction);
        }
        readingWidth = innerWidth;
        track();
      }, 90);
    });
    requestAnimationFrame(() => {
      if (followHash) byHash(location.hash)?.scrollIntoView({ block: 'start' });
      track();
    });
  }, { once: true });
})();
