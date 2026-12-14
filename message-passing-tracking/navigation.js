// Reveal controls can move to another slide without changing the address.
// In portrait scroll mode the sections live inside .scroll-page wrappers.
(() => {
  const slides=JSON.parse(document.querySelector('#bento-doc').textContent).slides;
  const portrait=matchMedia('(max-width: 760px) and (orientation: portrait)');
  const bar=document.createElement('nav');
  bar.id='tracking-pager';
  bar.setAttribute('aria-label','Slide navigation');
  bar.innerHTML=`<button aria-label="Previous slide">←</button><span></span><button class="contents">Contents</button><a>Notes</a><button aria-label="Next slide">→</button>`;
  document.body.append(bar);
  const [back,contents,next]=bar.querySelectorAll('button');
  let current=-1,queued=false;
  // Reveal scroll mode can initially land one page short on a long deck.
  const requested=Number(location.hash.replace(/^#\/?/,''));
  let starting=true;
  function move(direction){
    const pages=document.querySelectorAll('.reveal-scroll .scroll-page');
    const page=pages[current+direction];
    if(page)page.scrollIntoView({block:'start',behavior:'instant'});
    else location.hash='#/'+(current+direction);
  }
  back.onclick=()=>move(-1);
  next.onclick=()=>move(1);
  contents.onclick=()=>move(1-current);
  function showNotes(root,slide){
    const wrapper=root.closest('.scroll-page-content');
    const template=document.querySelector('#phone-notes');
    const article=template?.content.getElementById(slide.id);
    if(!wrapper||!article||wrapper.querySelector('.phone-note'))return;
    const note=article.cloneNode(true);
    note.removeAttribute('id');
    note.className='phone-note';
    note.querySelector('.number').remove();
    note.addEventListener('click',event=>{
      const link=event.target.closest('a[href^="#"]');
      if(!link)return;
      const index=slides.findIndex(s=>s.id===link.hash.slice(1));
      if(index<0)return;
      event.preventDefault();
      move(index-current);
    });
    wrapper.append(note);
    window.typesetDynamicMath?.();
  }
  function sync(){
    queued=false;
    const root=document.querySelector('.reveal:not(.overview) section.present .bento-slide');
    const index=slides.findIndex(s=>s.id===root?.dataset.slideId);
    if(index<0)return;
    const scroller=root.closest('.reveal-scroll');
    if(starting){
      if(!root.closest('.reveal.ready'))return;
      starting=false;
      if(scroller&&slides[requested]&&requested!==index){
        const target=scroller.querySelectorAll('.scroll-page')[requested];
        if(target){target.scrollIntoView({block:'start',behavior:'instant'});return;}
      }
    }
    const slide=slides[index];
    if(current!==index){
      current=index;
      if(location.hash!==`#/${index}`)history.replaceState(null,'',location.pathname+location.search+`#/${index}`);
      bar.querySelector('span').textContent=`${index+1} / ${slides.length}`;
      bar.querySelector('a').href='./study.html#'+slide.id;
      contents.disabled=slide.id==='contents';
      back.disabled=index===0;
      next.disabled=index===slides.length-1;
    }
    if(!scroller||!portrait.matches||document.body.hasAttribute('data-bailiping-editor'))return;
    // Keep controls inside the presentation when a tap grants fullscreen.
    const host=root.closest('.bento-present-overlay')||document.body;
    if(bar.parentElement!==host)host.append(bar);
    if(!slide.id.endsWith('-live'))showNotes(root,slide);
    else{
      const frame=root.querySelector('iframe');
      if(frame)root.dataset.experiment=frame.title;
    }
  }
  function schedule(){if(!queued){queued=true;requestAnimationFrame(sync);}}
  new MutationObserver(schedule).observe(document.documentElement,{subtree:true,childList:true,attributes:true,attributeFilter:['class']});
  portrait.addEventListener('change',schedule);
  schedule();
})();
