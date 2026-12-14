import './figures.mjs';
import {withAuthoring} from '../scripts/authoring-build.mjs';
import {readFileSync,writeFileSync,existsSync} from 'node:fs';
import {dirname,resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import assert from 'node:assert/strict';
import {installExtensionAssets} from '../assets/deck-extensions.mjs';
import {labs} from './live/labs.mjs';
import {deck,inlineLiveMap,PAPER} from './bento-deck.mjs';

const here=dirname(fileURLToPath(import.meta.url));
// A sandboxed frame has an opaque origin. Inline the local modules so the
// experiments work even on an offline preview server without CORS headers.
const labModules = ['model.mjs','labs.mjs','experiments.mjs','track.mjs','plots.mjs','app.js'];
const labScript = labModules.map(name => {
  const code = readFileSync(resolve(here,'live',name),'utf8')
    .replace(/^import\s*\{[^}]+\}\s*from\s*'\.\/[^']+';\s*/gm,'')
    .replace(/^export (?=(?:function|const) )/gm,'');
  assert.ok(!/^(?:export|import) /m.test(code),'Unsupported lab import in '+name);
  return '// '+name+'\n'+code;
}).join('\n');
// Check for collisions before writing the browser script.
new Function(labScript);
const template = readFileSync(resolve(here,'live/template.html.in'),'utf8');
writeFileSync(resolve(here,'live/index.html'),template.replace(
  '<script type="module" src="./app.js"></script>',()=>'<script type="module">\n'+labScript+'\n</script>'
));
const safe=x=>JSON.stringify(x,null,1).replaceAll('<','\\u003c');
const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const ids=deck.slides.map(s=>s.id);
assert.equal(deck.format,'bento/slides');
assert.equal(new Set(ids).size,ids.length);
for(const s of deck.slides){
 assert.ok(s.notes.includes('Sources:'));
 assert.equal(new Set(s.elements.map(e=>e.id)).size,s.elements.length);
 for(const e of s.elements){
  assert.ok(e.x>=0&&e.y>=0&&e.x+e.w<=1280&&e.y+e.h<=720,`Outside slide: ${s.id}/${e.id}`);
  if(e.link&&!e.link.includes(':')&&!e.link.startsWith('.'))assert.ok(ids.includes(e.link),`Unknown slide ${e.link}`);
  if(e.type==='image')assert.ok(existsSync(resolve(here,e.src)),`Missing figure ${e.src}`);
 }
}
assert.equal(inlineLiveMap.length,Object.keys(labs).length);
for (const lab of inlineLiveMap) {
  assert.equal(ids.indexOf(lab.slide), lab.slideIndex);
  assert.equal(ids.indexOf(lab.introSlide), lab.slideIndex - 1);
  const slide = deck.slides[lab.slideIndex];
  assert.equal(slide.lessonTitle, deck.slides[lab.slideIndex - 1].lessonTitle);
  const {x,y,width,height} = lab.bounds;
  for (const id of ['fallback', 'live-demo-mount']) {
    const e = slide.elements.find(e => e.id === id);
    assert.deepEqual([e.x,e.y,e.w,e.h], [x,y,width,height]);
  }
}

// Keep the established native Bento renderer and its existing license notices.
let html=readFileSync(resolve(here,'../mpc-detection-to-bounce-count-slides/index.html'),'utf8');
assert.ok(html.includes('id="bento-doc"')&&html.includes('id="bento-inline-live-map"'));
html=html.replace(/(<script type="application\/bento\+json" id="bento-doc">\s*)[\s\S]*?(\s*<\/script>)/,(_,a,b)=>a+safe(deck)+b);
html=html.replace(/(<script type="application\/json" id="bento-inline-live-map">\s*)[\s\S]*?(\s*<\/script>)/,(_,a,b)=>a+safe(inlineLiveMap)+b);
html=html.replace(/<title>[\s\S]*?<\/title>/,'<title>The Score Kalman Filter | Bai Liping</title>');
html=html.replace(/<link rel="canonical"[^>]*>/,'<link rel="canonical" href="https://bailiping.com/score-kalman-filter/">');
html=html.replace(/<meta name="description"[^>]*>\s*/,'');
html=html.replace('./assets/vendor/mathjax-3.2.2-tex-svg-full.js','../mpc-detection-to-bounce-count-slides/assets/vendor/mathjax-3.2.2-tex-svg-full.js');
const routes=Object.fromEntries(deck.slides.map((s,i)=>[s.id,i]));
// The bundled Bento runtime routes data-link values only to slide IDs.
// Restore ordinary navigation for the deck's explicit external URLs.
const externalLinksScript=`(()=>{
 const external=el=>{const url=el?.dataset.link;return url&&/^https?:\\/\\//i.test(url)?url:null;};
 const decorate=()=>document.querySelectorAll('[data-link]').forEach(el=>{if(external(el)){el.setAttribute('role','link');el.setAttribute('tabindex','0');}});
 document.addEventListener('click',event=>{
  const el=event.target.closest?.('[data-link]');const url=external(el);if(!url)return;
  event.preventDefault();event.stopPropagation();
  if(event.ctrlKey||event.metaKey||event.shiftKey)window.open(url,'_blank','noopener');else location.assign(url);
 },true);
 document.addEventListener('keydown',event=>{if(event.key==='Enter'&&external(event.target)){event.preventDefault();event.target.click();}},true);
 new MutationObserver(decorate).observe(document.documentElement,{childList:true,subtree:true});
 decorate();
})();`;
const equationCSS=`.bento-slide .math-display{height:auto!important;min-height:0;margin:.48em 0;line-height:1.08}.bento-slide .math-display:first-child{margin-top:.1em}.bento-slide .math-display:last-child{margin-bottom:.1em}.bento-slide .bento-text-inner{overflow:visible;text-rendering:optimizeLegibility}.bento-slide p{margin:.5em 0}.bento-slide p:first-child{margin-top:0}.bento-slide p:last-child{margin-bottom:0}.bento-slide .math-inline{white-space:normal}.companion-demo-stage:not(:has(iframe[data-ready=true])){opacity:0;pointer-events:none}.companion-demo-stage::before{display:none}.bento-slide a:focus-visible{outline:3px solid #2F6B4F;outline-offset:3px}`;
html=html.replace('</head>',`<meta name="description" content="Explore the Score Kalman Filter with ${inlineLiveMap.length} interactive experiments, from the slope of a probability curve to a complete prediction and measurement update.">
<meta name="score-kalman-revision" content="2026-12-14-v2">
<style id="score-kalman-layout">${equationCSS}
#phone-reader{display:none}
@media screen and (max-width:700px) and (orientation:portrait){
  #phone-reader[data-id]{position:fixed;bottom:calc(20px + env(safe-area-inset-bottom));inset-inline:24px;
    display:flex;flex-wrap:wrap;justify-content:center;align-items:center;gap:7px 17px;
    color:#203129;z-index:2147483646;font:16px/1.3 system-ui,sans-serif}
  #phone-reader strong{flex-basis:100%;text-align:center;font:700 21px/1.14 'Source Serif 4',Georgia,serif}
  #phone-reader a{padding:10px 0;color:#2f6b4f;text-underline-offset:4px}
}
</style>
<script defer src="./phone.js"></script>
<style>.bento-slide [data-link][role="link"]{cursor:pointer}.bento-slide [data-link][role="link"]:focus-visible{outline:3px solid #2F6B4F;outline-offset:3px}</style>
<script id="score-kalman-external-links">${externalLinksScript}</script>
<script>(()=>{const routes=${JSON.stringify(routes)};function route(){let r;try{r=decodeURIComponent(location.hash.replace(/^#\\/?/,''));}catch{return;}if(Object.hasOwn(routes,r))history.replaceState(null,'',location.pathname+location.search+'#/'+routes[r]);}addEventListener('hashchange',route);route();})();</script>
</head>`);
writeFileSync(resolve(here,'index.html'),withAuthoring(installExtensionAssets(html), import.meta.url));
writeFileSync(resolve(here,'deck.json'),JSON.stringify(deck,null,2)+'\n');
writeFileSync(resolve(here,'live-demos.json'),JSON.stringify(inlineLiveMap,null,2)+'\n');

// Responsive reading mode comes from the same canonical slide data.
const contents=deck.slides.filter(s=>!inlineLiveMap.some(l=>l.slide===s.id)).map((s,i)=>`<a href="#${s.id}"><span>${String(ids.indexOf(s.id)+1).padStart(2,'0')}</span> ${esc(s.lessonTitle)}</a>`).join('');
const excluded=new Set(['section','home','rule','heading','subtitle','sources','read','contents','number','open-lab']);
const studyTable=e=>'<table class="lesson-table">'+e.rows.map(({cells},i)=>{
 const tag=i?'td':'th';
 return '<tr>'+cells.map(c=>`<${tag}>${c.html}</${tag}>`).join('')+'</tr>';
}).join('')+'</table>';
const sections=deck.slides.map((s,i)=>{
 const lab=inlineLiveMap.find(l=>l.slide===s.id);
 const items=s.elements.filter(e=>!excluded.has(e.id)&&!e.id.startsWith('chrome-')&&!e.id.startsWith('deck-extension-')&&e.id!=='slide-number'&&['text','image','table'].includes(e.type));
 const body=s.id==='s-extensions' ? '<a href="./live/">All interactive experiments</a>' : items.map(e=>{if(e.type==='table')return studyTable(e);const content=e.link?`<a href="${esc(e.link.includes(':')||e.link.startsWith('/')?e.link:'#'+e.link)}">${e.html}</a>`:e.html;return e.type==='image'?`<figure><img src="${esc(e.src)}" alt="${esc(e.alt)}"></figure>`:e.id.endsWith('-label')?`<h3>${content}</h3>`:`<div class="lesson-copy">${content}</div>`;}).join('');
 const [notes,refs]=s.notes.split('\n\nSources:\n');
 const sources=refs.split('\n').map(line=>{const split=line.lastIndexOf(' — ');return `<a href="${esc(line.slice(split+3))}">${esc(line.slice(0,split))}</a>`;}).join(' · ');
 return `<article id="${s.id}"><p class="chapter">${String(i+1).padStart(2,'0')} / ${deck.slides.length}</p><h2>${lab?'Experiment · ':''}${esc(s.lessonTitle)}</h2><p class="intro">${esc(s.lessonSubtitle)}</p><div class="slide-content">${body}</div>${lab?`<p><a class="lab-link" href="${esc(lab.source)}">Try this experiment</a></p>`:''}<section class="notes"><h3>Explanation</h3><p>${esc(notes)}</p></section><p class="source">${sources}</p><a class="back" href="./#/${s.id}">Open slide ${i+1}</a></article>`;
}).join('\n');
const study=`<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>The Score Kalman Filter · Reading Notes | Bai Liping</title><meta name="description" content="Expanded explanations and equation references for the Score Kalman Filter slide deck."><link rel="canonical" href="https://bailiping.com/score-kalman-filter/study.html"><link rel="stylesheet" href="../assets/deck-theme.css"><style>
:root{color-scheme:light;--ink:#203129;--muted:#66756E;--teal:#2F6B4F;--line:#D8DED7}*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:80px}body{margin:0;background:#F7F5EF;color:var(--ink);font:18px/1.65 Arial,Helvetica,sans-serif}a{color:var(--teal);text-underline-offset:3px}a:focus-visible{outline:3px solid #A94F2A;outline-offset:3px}header{position:sticky;top:0;z-index:2;border-bottom:1px solid var(--line);background:#fffdfaee;padding:14px max(20px,calc((100vw - 1100px)/2));display:flex;justify-content:space-between;gap:18px;font-size:16px}main{width:min(1100px,calc(100% - 40px));margin:auto;padding:34px 0 70px}h1,h2{font-family:"Source Serif 4",Georgia,serif;line-height:1.2}h1{font-size:clamp(32px,5vw,48px)}h2{font-size:32px;margin:0 0 12px}h3{font-size:16px;color:var(--teal);letter-spacing:.025em;margin:24px 0 12px}p{margin:.8em 0}.intro{color:var(--muted)}summary{color:var(--teal);cursor:pointer}nav{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px 24px;margin:28px 0}nav a{padding:8px 0;border-bottom:1px solid var(--line);font-size:16px;text-decoration:none}nav span{font-variant-numeric:tabular-nums;color:#A94F2A;margin-right:10px}article{background:#FFFEFB;border:1px solid var(--line);border-radius:10px;padding:30px 34px;margin:28px 0;overflow:hidden}.chapter{font:14px Consolas,monospace;color:#A94F2A}.lesson-copy{margin:10px 0}.math-display{display:block;overflow-x:auto;padding:10px 0}.lesson-table{display:table;width:100%;border-collapse:collapse;font-size:16px;line-height:1.4}.lesson-table th,.lesson-table td{padding:12px 10px;border-bottom:1px solid var(--line);text-align:left}.lesson-table th{background:#E7F0EA}.slide-content{overflow-x:auto}.notes{background:#E7F0EA;border-left:4px solid var(--teal);padding:2px 20px 12px;margin-top:28px}.notes p{font-size:17px}.source,.back{font-size:15px}figure{margin:22px 0}img{display:block;max-width:100%;height:auto}.lab-link{display:inline-block;background:var(--teal);color:white;padding:11px 18px;border-radius:7px;text-decoration:none}@media(max-width:640px){body{font-size:17px}nav{grid-template-columns:1fr}article{padding:24px 18px}main{width:calc(100% - 24px)}h2{font-size:27px}header{font-size:14px}.lesson-table{min-width:600px}.notes{padding-inline:14px}}@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}}@media print{header,nav,.back{display:none}article{break-inside:avoid;box-shadow:none}.notes{background:white}body{background:white;font-size:11pt}h2{font-size:20pt}}
</style><script>window.MathJax={tex:{inlineMath:[['\\\\(','\\\\)']],displayMath:[['\\\\[','\\\\]']]},svg:{fontCache:'local'}};</script><script defer src="../mpc-detection-to-bounce-count-slides/assets/vendor/mathjax-3.2.2-tex-svg-full.js"></script></head><body><header><a href="./">Presentation</a><a href="../random-thoughts/">Random Thoughts</a><a href="${PAPER}">Original paper</a></header><main><h1>The Score Kalman Filter</h1><p class="intro">Start with the <a href="#two-doors">two doors</a>. Follow the examples through the <a href="#recap">recap</a>, then explore the <a href="#notation">derivations</a>.</p><details><summary>Browse the lesson</summary><nav aria-label="Lesson contents">${contents}</nav></details>${sections}</main></body></html>`;
writeFileSync(resolve(here,'study.html'),study);

const homePath=resolve(here,'../index.html');
let home=readFileSync(homePath,'utf8');
if(!home.includes('href="/score-kalman-filter/"')){
 const marker='<h2 class="group-title" id="group-random-thoughts">Random thoughts</h2>\n        <div class="page-list">';
 assert.ok(home.includes(marker),'Homepage structure changed. Inspect before inserting.');
 home=home.replace(marker,marker+'\n          <a class="page-link" href="/score-kalman-filter/">\n            <strong>The Score Kalman Filter</strong>\n          </a>');
 writeFileSync(homePath,home);
}
console.log(`Built ${deck.slides.length} slides, ${inlineLiveMap.length} labs and reading notes.`);
