// Use Bento's native print page structure for the browser's Print command.
// Read-only decks do not expose the editor's Export PDF action.
(() => {
  let owned = null;
  const doc = JSON.parse(document.getElementById('bento-doc').textContent);
  addEventListener('beforeprint', () => {
    if (document.getElementById('bento-print')) return;
    const root = document.createElement('div');
    root.id = 'bento-print';
    for (const slide of doc.slides.filter(s => !s.stateOf)) {
      const native = document.querySelector(`.reveal .slides .bento-slide[data-slide-id="${CSS.escape(slide.id)}"]`);
      if (!native) continue;
      const page = document.createElement('div');
      page.className = 'bp-page';
      const copy = native.cloneNode(true);
      copy.querySelectorAll('.companion-demo-stage, .companion-demo-source, iframe').forEach(n => n.remove());
      copy.classList.remove('companion-demo-slide', 'companion-demo-region');
      copy.style.transformOrigin = '0 0';
      copy.style.transform = 'scale(1.25)';
      copy.style.position = 'relative';
      copy.style.left = '0';
      copy.style.top = '0';
      copy.removeAttribute('aria-hidden');
      page.append(copy);
      root.append(page);
    }
    owned = root;
    document.body.append(root);
  });
  addEventListener('afterprint', () => { owned?.remove(); owned = null; });
})();

// Bento routes its data-link elements to slide IDs. Give links a keyboard
// target and let the external paper open in the current tab as well.
(() => {
  const root = '.bento-present-overlay .reveal';
  const desktop = root+' .slides > section.present .bento-slide';
  const portrait = matchMedia('(max-width: 700px) and (orientation: portrait)');
  const doc = JSON.parse(document.getElementById('bento-doc').textContent);
  const numbers = new Map(doc.slides.map((s,i)=>[s.id,i]));
  const nav = document.createElement('nav');
  nav.id = 'jpda-navigation';
  nav.setAttribute('aria-label','Slide navigation');
  nav.innerHTML = '<button type="button" value="-1">← Back</button><button type="button" value="contents">Contents</button><span></span><button type="button" value="1">Next →</button>';

  function currentPage(view) {
    return Math.max(0, Math.min(doc.slides.length-1, Math.round(view.scrollTop/view.clientHeight)));
  }
  nav.addEventListener('click', event => {
    const view = document.querySelector(root+'.reveal-scroll');
    if (!view || !event.target.matches('button')) return;
    const value = event.target.value;
    const index = value==='contents' ? numbers.get(value) : currentPage(view)+Number(value);
    view.scrollTo({top:index*view.clientHeight,behavior:'instant'});
  });
  document.addEventListener('keydown', event=>{
    const link=event.target.closest?.('[data-link]');
    if (link && event.key==='Enter') {
      event.preventDefault();
      event.stopPropagation();
      link.click();
    }
  },true);
  document.addEventListener('click',event=>{
    const url=event.target.closest?.('[data-link]')?.dataset.link;
    if (url?.startsWith('https://arxiv.org/')) {
      event.preventDefault();
      event.stopPropagation();
      location.assign(url);
    }
  },true);

  function sync() {
    pending=false;
    const view=document.querySelector(root+'.ready');
    if (!view) return;
    for (const link of view.querySelectorAll('[data-link]:not([role])')) {
      link.setAttribute('role','link');
      link.tabIndex=0;
    }
    const mobile=portrait.matches && view.classList.contains('reveal-scroll');
    let index;
    if (mobile) {
      if (!nav.isConnected) view.parentElement.append(nav);
      index=currentPage(view);
      const counter=nav.querySelector('span'), value=(index+1)+' / '+doc.slides.length;
      if (counter.textContent!==value) counter.textContent=value;
      nav.firstElementChild.disabled=index===0;
      nav.lastElementChild.disabled=index===doc.slides.length-1;
    } else {
      nav.remove();
      index=numbers.get(document.querySelector(desktop)?.dataset.slideId);
    }
    // Keep copied links and Back from the companion pages on the actual slide.
    if (Number.isInteger(index) && (index>0 || location.hash) && location.hash!=='#/'+index) {
      history.replaceState(history.state,'',location.pathname+location.search+'#/'+index);
    }
  }
  let pending=false;
  function schedule() {
    if (pending) return;
    pending=true;
    requestAnimationFrame(sync);
  }
  new MutationObserver(schedule).observe(document.body,{subtree:true,childList:true,attributes:true,attributeFilter:['class']});
  window.addEventListener('resize',schedule);
  document.addEventListener('scroll',event=>{
    if (event.target.matches?.('.reveal-scroll')) schedule();
  },{capture:true,passive:true});
  schedule();
})();
