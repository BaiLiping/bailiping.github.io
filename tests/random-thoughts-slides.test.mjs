// Run from any checkout with node --test tests/random-thoughts-slides.test.mjs.
// Check the published documents, including decks without a separate JSON file.
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync,statSync} from 'node:fs';
import {readDocument} from '../scripts/authoring-build.mjs';

const root=new URL('../',import.meta.url);
const read=file=>readFileSync(new URL(file,root),'utf8');
const category=read('random-thoughts/index.html');
const companion=read('variational-inference-em/index.html');
const decks=[
  'latent-field-tracking','score-kalman-filter','cramer-rao-bound',
  'message-passing-tracking','factor-graphs','mem-kf','kalman-filter-derivations',
  'likelihood-vs-density','variational-inference','variational-inference-em-slides',
  'sampling-playground'
];

for(const name of decks)test(name+' has complete introductions, demos and printable examples',()=>{
  const listing=name==='variational-inference-em-slides' ? companion : category;
  assert.ok(listing.includes(`href="/${name}/"`),'missing entry from the collection');
  const html=read(name+'/index.html');
  const doc=readDocument(html);
  const ids=new Set(doc.slides.map(s=>s.id));
  const live=JSON.parse(html.match(/<script[^>]+id="bento-inline-live-map"[^>]*>([\s\S]*?)<\/script>/)[1]);
  const labs=new Set(live.map(l=>l.slide));
  assert.ok(labs.size>0);
  assert.equal(labs.size,live.length);
  assert.equal(ids.size,doc.slides.length);
  const base=new URL('/'+name+'/','https://bailiping.com');
  function checkFile(src) {
    if(src.startsWith('data:'))return;
    const url=new URL(src,base);
    if(url.origin!==base.origin)return;
    const path=decodeURIComponent(url.pathname.slice(1))+(url.pathname.endsWith('/')?'index.html':'');
    assert.ok(statSync(new URL(path,root)).isFile(),path);
  }
  for(const [,src] of html.matchAll(/<script\b[^>]*?\bsrc="([^"]+)"/g))checkFile(src);
  for(const s of doc.slides){
    assert.ok(!s.stateOf && s.notes.trim(),s.id);
    assert.equal(s.elements.some(e=>e.id==='live-demo-mount'),labs.has(s.id),s.id);
    for(const e of s.elements){
      if(e.type==='image')checkFile(e.src);
      if(e.link&&!ids.has(e.link))checkFile(e.link);
    }
  }
  for(const l of live){
    const s=doc.slides[l.slideIndex];
    assert.equal(s.id,l.slide);
    assert.equal(doc.slides[l.slideIndex-1].id,l.introSlide);
    assert.ok(!labs.has(l.introSlide)&&l.inline,l.slide);
    const {x,y,w:width,h:height}=s.elements.find(e=>e.id==='live-demo-mount');
    assert.deepEqual(l.bounds,{x,y,width,height});
    // A native equation panel can also serve as the printed example.
    assert.ok(s.elements.some(e=>e.type==='image'||(e.id.includes('fallback')&&e.html)),s.id);
    checkFile(l.src);
    checkFile(l.source);
    const embed=new URL(l.src,base),direct=new URL(l.source,base);
    for(const key of ['demo','lab'])assert.equal(embed.searchParams.get(key),direct.searchParams.get(key));
  }
});
