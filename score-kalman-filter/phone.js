// Reveal uses a vertical scroll layout on narrow screens. Link the visible
// slide to its reflowed notes without changing the slide order or gestures.
(() => {
  const portrait = matchMedia('(max-width: 700px) and (orientation: portrait)');
  const deck = JSON.parse(document.getElementById('bento-doc').textContent);
  const links = JSON.parse(document.getElementById('bento-inline-live-map').textContent);
  const reader = document.createElement('nav');
  reader.id = 'phone-reader';
  reader.setAttribute('aria-label','Reading options');
  const title = document.createElement('strong');
  const read = document.createElement('a');
  read.textContent = 'Reading view';
  const controls = document.createElement('a');
  controls.textContent = 'Full-size controls';
  reader.append(title, read, controls);


  function sync() {
    if (!portrait.matches) return;
    const overlay = document.querySelector('.bento-present-overlay');
    if (!overlay) return;
    if (reader.parentElement !== overlay) overlay.append(reader);
    const visible = [...overlay.querySelectorAll('section.present .bento-slide')];
    const distance = item => {
      const rect = item.getBoundingClientRect();
      return Math.abs(rect.top + rect.height/2 - innerHeight/2);
    };
    const current = visible.sort((a,b) => distance(a)-distance(b))[0];
    const id = current?.dataset.slideId;
    if (!id || id === reader.dataset.id) return;
    const slide = deck.slides.find(s => s.id === id);
    if (!slide) return;
    reader.dataset.id = id;
    title.textContent = slide.lessonTitle;
    read.href = './study.html#'+id;
    const live = links.find(l => l.slide === id);
    controls.hidden = !live;
    if (live) controls.href = live.source;
  }
  let pending = false;
  function schedule() {
    if (pending || !portrait.matches) return;
    pending = true;
    requestAnimationFrame(() => { pending=false; sync(); });
  }
  document.addEventListener('scroll',schedule,{capture:true, passive:true});
  window.addEventListener('resize',schedule);
  new MutationObserver(schedule).observe(document.body,{subtree:true,childList:true,attributes:true,attributeFilter:['class']});
  schedule();
})();
