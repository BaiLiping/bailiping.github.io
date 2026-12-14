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

// Bento's phone view is a scroll container. A direct hash must select the
// matching page even when the initial slide geometry changes during startup.
const doc = JSON.parse(document.getElementById('bento-doc').textContent)
const indices = new Map(doc.slides.map((s, i) => [s.id, i]))
const portrait = matchMedia('(max-width: 700px) and (orientation: portrait)')
const nav = document.createElement('nav')
nav.id = 'kalman-navigation'
nav.setAttribute('aria-label', 'Slide navigation')
nav.innerHTML = '<button value="-1">← Back</button><button value="overview">Group map</button><span></span><button value="1">Next →</button>'
const activeView = () => document.querySelector('.bento-present-overlay .reveal.ready')
const isPhone = view => portrait.matches && view?.classList.contains('reveal-scroll')
const pageIndex = view => Math.max(0, Math.min(doc.slides.length - 1, Math.round(view.scrollTop / view.clientHeight)))
function go(view, index) {
  const page = view.querySelectorAll('.scroll-page')[index]
  if (!page) return
  view.scrollTo({ top: page.offsetTop, behavior: 'instant' })
  page.querySelector('.bento-slide')?.scrollTo(0, 0)
}
nav.addEventListener('click', event => {
  const view = activeView(), value = event.target.closest('button')?.value
  if (value && isPhone(view)) go(view, value === 'overview' ? 0 : pageIndex(view) + Number(value))
})
document.addEventListener('click', event => {
  const view = activeView(), target = event.target.closest('[data-link]')?.dataset.link
  if (!target || !view || view.classList.contains('overview')) return
  if (target.startsWith('https://')) {
    event.preventDefault()
    event.stopPropagation()
    location.assign(target)
  } else if (isPhone(view) && indices.has(target)) {
    event.preventDefault()
    event.stopPropagation()
    go(view, indices.get(target))
  }
}, true)
document.addEventListener('keydown', event => {
  const link = event.target.closest?.('[data-link]')
  if (link && event.key === 'Enter') {
    event.preventDefault()
    event.stopPropagation()
    link.click()
  }
}, true)

let requested = location.hash, pending = false
function sync() {
  pending = false
  const view = activeView()
  if (!view || view.classList.contains('overview')) return
  for (const link of view.querySelectorAll('[data-link]:not([role])')) {
    link.setAttribute('role','link')
    link.tabIndex = 0
  }
  if (!isPhone(view)) {
    nav.remove()
    return
  }
  if (!nav.isConnected) view.parentElement.append(nav)
  if (requested && view.querySelectorAll('.scroll-page').length === doc.slides.length) {
    const index = Number(requested.replace(/^#\/?/, ''))
    requested = ''
    if (Number.isInteger(index)) go(view,index)
  }
  const i = pageIndex(view)
  nav.firstElementChild.disabled = i === 0
  nav.lastElementChild.disabled = i === doc.slides.length-1
  const counter = nav.querySelector('span'), label = (i+1) + ' / ' + doc.slides.length
  if (counter.textContent !== label) counter.textContent = label
  if ((location.hash || i) && location.hash !== '#/' + i) {
    history.replaceState(history.state,'',location.pathname + location.search + '#/' + i)
  }
}
function schedule() {
  if (!pending) requestAnimationFrame(sync)
  pending = true
}
new MutationObserver(schedule).observe(document.body,{subtree:true, childList:true, attributes:true, attributeFilter:['class']})
document.addEventListener('scroll',event => {
  if (event.target.matches?.('.reveal-scroll')) schedule()
}, {capture:true, passive:true})
window.addEventListener('hashchange',()=> { requested = location.hash; schedule() })
window.addEventListener('resize',schedule)
schedule()
