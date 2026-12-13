/* The archive and source links are static. Search and bookmarks run entirely on this device. */
(() => {
  'use strict';
  const byId = id => document.getElementById(id);
  const form = byId('filters');
  const list = byId('papers');
  const count = byId('count');
  const saved = byId('saved');
  const reset = byId('reset');
  const storageKey = 'blp:paper-bookmarks:v1';
  const pageSize = 10;
  const maxAge = 9 * 86400000;
  let page = 1;
  let savedOnly = false;
  let bookmarks = new Set();
  try {
    const data = JSON.parse(localStorage.getItem(storageKey) || '[]');
    if (Array.isArray(data)) bookmarks = new Set(data.filter(x => typeof x === 'string'));
  } catch {
    byId('storage-error').hidden = false;
  }
  const normalized = value => value.normalize('NFKD').replace(/\p{M}/gu, '').toLowerCase()
    .replace(/[–‑—-]/g, ' ').replace(/\s+/g, ' ').trim();

  const rows = [...list.querySelectorAll('.paper')].map((node, index) => {
    const d = node.dataset;
    const toggle = node.querySelector('.toggle');
    const notes = byId(toggle.getAttribute('aria-controls'));
    const bookmark = node.querySelector('.bookmark');
    const aliases = d.aliases.split('|').filter(Boolean);
    const savedIds = [d.id, ...aliases];
    const isSaved = () => savedIds.some(id => bookmarks.has(id));
    const text = normalized(node.textContent + ' ' + d.topics + ' ' + d.date);
    const topics = d.topics.split('|');
    const setExpanded = value => {
      notes.hidden = !value;
      toggle.setAttribute('aria-expanded', String(value));
    };
    setExpanded(toggle.getAttribute('aria-expanded') === 'true');
    toggle.hidden = false;
    toggle.addEventListener('click', () => setExpanded(notes.hidden));
    bookmark.hidden = false;
    bookmark.setAttribute('aria-pressed', String(isSaved()));
    bookmark.addEventListener('click', () => {
      if (isSaved()) savedIds.forEach(id => bookmarks.delete(id));
      else bookmarks.add(d.id);
      try {
        localStorage.setItem(storageKey, JSON.stringify([...bookmarks]));
      } catch {
        byId('storage-error').hidden = false;
      }
      bookmark.setAttribute('aria-pressed', String(isSaved()));
      if (savedOnly) {
        update();
        count.focus();
      }
    });
    return {node, d, index, topics, text, isSaved};
  });

  function update() {
    const search = normalized(byId('query').value).split(' ').filter(Boolean);
    const level = byId('level').value;
    const topic = byId('topic').value;
    const sort = byId('sort').value;
    const matches = rows.filter(r => (!savedOnly || r.isSaved())
      && (!topic || r.topics.includes(topic))
      && (!level || r.d.level === level || r.d.change === level || r.d.priority === level)
      && search.every(word => r.text.includes(word)));
    if (sort) {
      const field = sort === 'changed' ? 'changed' : 'date';
      const direction = sort === 'oldest' ? 1 : -1;
      matches.sort((a, b) => direction * a.d[field].localeCompare(b.d[field]) || a.index - b.index);
    }
    const pages = Math.max(1, Math.ceil(matches.length / pageSize));
    page = Math.max(1, Math.min(page, pages));
    const visible = matches.slice((page - 1) * pageSize, page * pageSize);
    rows.forEach(r => { r.node.hidden = true; });
    visible.forEach(r => {
      r.node.hidden = false;
      list.appendChild(r.node);
    });
    saved.setAttribute('aria-pressed', String(savedOnly));
    count.textContent = matches.length + (matches.length === 1 ? ' paper' : ' papers');
    byId('empty').textContent = savedOnly && !rows.some(r => r.isSaved())
      ? 'No saved papers yet. Choose Saved again to view all papers and use a bookmark to save one.'
      : 'No matches. Try another term or reset the filters.';
    byId('empty').hidden = matches.length !== 0;
    byId('pages').hidden = pages <= 1;
    byId('page').textContent = 'Page ' + page + ' of ' + pages;
    byId('prev').disabled = page === 1;
    byId('next').disabled = page === pages;
    const args = new URLSearchParams();
    for (const [k, v] of new FormData(form)) if (v) args.set(k, v);
    if (page !== 1) args.set('page', page);
    if (savedOnly) args.set('saved', '1');
    const url = new URL(location.href);
    url.search = args.toString();
    if (location.protocol !== 'file:' && location.href !== url.href) {
      try { history.replaceState(null, '', url); } catch { /* browser rate limit */ }
    }
  }

  const params = new URLSearchParams(location.search);
  for (const field of form.elements) {
    const q = params.get(field.name);
    if (q && (!field.options || Array.from(field.options).some(o => o.value === q))) field.value = q;
  }
  page = Number.parseInt(params.get('page'), 10) || 1;
  savedOnly = params.get('saved') === '1';
  function selectPage(n) {
    page = n;
    update();
    count.focus({preventScroll: true});
    count.scrollIntoView({block: 'start'});
  }
  byId('next').addEventListener('click', () => selectPage(page + 1));
  byId('prev').addEventListener('click', () => selectPage(page - 1));
  form.addEventListener('submit', event => { event.preventDefault(); update(); });
  form.addEventListener('input', () => { page = 1; update(); });
  form.addEventListener('change', () => { page = 1; update(); });
  saved.addEventListener('click', () => { page = 1; savedOnly = !savedOnly; update(); });
  reset.addEventListener('click', () => { form.reset(); page = 1; savedOnly = false; update(); });
  byId('stale').hidden = Date.now() - Date.parse(byId('updated').dateTime) <= maxAge;
  form.hidden = saved.hidden = reset.hidden = false;
  update();
})();
