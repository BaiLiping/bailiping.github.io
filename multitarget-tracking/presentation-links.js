(() => {
  const {slides} = JSON.parse(document.getElementById('bento-doc').textContent);
  const indices = new Map(slides.map((s,i) => [s.id,i]));
  // Resolve the article's stable chapter links before Bento reads its numeric route.
  function resolveChapter() {
    const slug = location.hash.replace(/^#\/?/,'');
    if (indices.has(slug)) history.replaceState(history.state,'','#/'+indices.get(slug));
  }
  resolveChapter();
  window.addEventListener('hashchange',resolveChapter);

  const bar = document.createElement('nav');
  bar.id = 'pager';
  bar.setAttribute('aria-label','Slide navigation');
  bar.innerHTML = '<button aria-label="Previous slide">←</button><button>Contents</button><span aria-live="polite"></span><a>Article</a><button aria-label="Next slide">→</button>';
  const [back,contents,next] = bar.querySelectorAll('button');

  // Bento sanitizes anchors in rich text. Restore the authored same-tab links
  // and image descriptions without changing the licensed presentation engine.
  function enhance(root) {
    const slide = slides[indices.get(root.dataset.slideId)];
    if (!slide) return;
    const elements = new Map(slide.elements.map(e=>[e.id,e]));
    for (const node of root.querySelectorAll('.bento-el')) {
      const item = elements.get(node.dataset.elId);
      if (!item) continue;
      const image = node.querySelector('img');
      if (image && item.alt) image.alt = item.alt;
      if (item.link && item.type==='text') {
        node.setAttribute('role','link');
        node.tabIndex = 0;
      }
      const inner = node.querySelector('.bento-text-inner');
      if (!inner || !item.html.includes('<a ')) continue;
      const template = document.createElement('template');
      template.innerHTML = item.html;
      for (const a of template.content.querySelectorAll('a')) {
        const url = new URL(a.getAttribute('href'),location.href);
        if (!['http:','https:'].includes(url.protocol)) a.removeAttribute('href');
        a.target = '_self';
        a.addEventListener('click',e=>e.stopPropagation());
        a.addEventListener('keydown',e=>{ if (e.key==='Enter') e.stopPropagation(); });
      }
      inner.replaceChildren(template.content);
    }
    root.dataset.enhanced = 'true';
  }

  let pending = false;
  let previous;
  function sync() {
    pending = false;
    const view = document.querySelector('.bento-present-overlay .reveal.ready');
    if (!view) return;
    for (const root of view.querySelectorAll('.bento-slide:not([data-enhanced])')) enhance(root);
    const root = view.querySelector('section.present .bento-slide');
    if (!root || view.classList.contains('overview')) return;
    if (bar.parentElement !== view.parentElement) view.parentElement.append(bar);
    if (previous === root) return;
    previous = root;
    root.scrollTop = 0;
    const i = indices.get(root.dataset.slideId);
    if (location.hash || i) history.replaceState(history.state,'','#/'+i);
    bar.querySelector('span').textContent = (i+1)+' / '+slides.length;
    bar.querySelector('a').href = root.querySelector('[data-el-id="article"] a')?.href || './';
    back.disabled = i===0;
    next.disabled = i===slides.length-1;
    contents.textContent = i===1 ? 'Cover' : 'Contents';
    const click = id => root.querySelector('[data-el-id="'+id+'"]')?.click();
    back.onclick = () => click('previous');
    next.onclick = () => click('next');
    contents.onclick = () => click('index');
  }
  function schedule() {
    if (!pending) requestAnimationFrame(sync);
    pending = true;
  }
  new MutationObserver(schedule).observe(document.body,{subtree:true,childList:true,attributes:true,attributeFilter:['class']});
  document.addEventListener('keydown',event=>{
    const link = event.target.closest?.('[data-link][role="link"]');
    if (link && event.key==='Enter') {
      event.preventDefault();
      event.stopPropagation();
      link.click();
    }
  },true);
  schedule();

  // Read-only Bento does not create its print root. Use the same rendered
  // slides and their static fallback, without copying a running viewer.
  let print = null;
  window.addEventListener('beforeprint',()=>{
    if (document.getElementById('bento-print')) return;
    const view = document.querySelector('.bento-present-overlay .reveal.ready');
    if (!view) return;
    print = document.createElement('div');
    print.id = 'bento-print';
    for (const slide of slides) {
      const original = view.querySelector('.bento-slide[data-slide-id="'+CSS.escape(slide.id)+'"]');
      const copy = original.cloneNode(true);
      copy.querySelectorAll('.companion-demo-stage, iframe').forEach(node=>node.remove());
      copy.className = 'bento-slide';
      for (const jump of copy.querySelectorAll('.bento-el-text[data-link] .bento-text-inner')) {
        const link = document.createElement('a');
        link.href = '#print-' + jump.parentElement.dataset.link;
        link.style.cssText = 'color:inherit;text-decoration:none';
        link.append(...jump.childNodes);
        jump.append(link);
      }
      const page = document.createElement('div');
      page.className = 'bp-page';
      page.id = 'print-' + slide.id;
      page.append(copy);
      print.append(page);
    }
    document.body.append(print);
  });
  window.addEventListener('afterprint',()=>{ print?.remove(); print=null; });
})();
