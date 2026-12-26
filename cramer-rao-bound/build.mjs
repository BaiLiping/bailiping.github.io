import {withAuthoring, authoringDocument} from '../scripts/authoring-build.mjs';
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import config from './deck.mjs';
const here=path.dirname(fileURLToPath(import.meta.url));
const doc=authoringDocument({format:'bento/slides',version:1,docId:config.docId,title:config.title,readonly:true,meta:{subject:config.description},size:{width:1280,height:720},theme:{background:config.paper,color:config.ink,accent:config.green,fontFamily:config.fontFamily},slides:config.build()}, import.meta.url);
const escape=s=>String(s).replaceAll('&','&amp;').replaceAll('"','&quot;').replaceAll('<','&lt;');
const pairs={'s-gaussian-lab':'s-experiment-intro','s-bias-lab':'s-bias','s-geometry-lab':'s-geometry-intro'};
const live=[];
const ids=new Set(doc.slides.map(s=>s.id));
if(ids.size!==doc.slides.length)throw Error('Repeated slide id');
for(const [slideIndex,s] of doc.slides.entries()){
 const elementIds=new Set();
 for(const e of s.elements){
  if(elementIds.has(e.id)||e.x<0||e.y<0||e.x+e.w>1280||e.y+e.h>720)throw Error('Invalid element '+s.id+'/'+e.id);
  if(e.link&&!e.link.includes(':')&&!ids.has(e.link))throw Error('Unknown link '+e.link);
  elementIds.add(e.id);
 }
 if(!Object.hasOwn(pairs,s.id))continue;
 const introSlide=pairs[s.id];
 if(doc.slides[slideIndex-1]?.id!==introSlide)throw Error('Missing lab introduction '+introSlide);
 const {x,y,w:width,h:height}=s.elements.find(e=>e.id==='live-demo-mount');
 const source='./live/index.html?lab='+s.id.slice(2);
 live.push({introSlide,slide:s.id,slideIndex,layout:'region',inline:true,bounds:{x,y,width,height},source,src:source+'&embed=slide',
   title:s.elements.find(e=>e.id==='title').html,sandbox:'allow-scripts',hideSource:true,readyMessage:true,unloadWhenHidden:true});
}
if(live.length!==Object.keys(pairs).length)throw Error('Missing experiment');
// Printed links always point back to the public site, including when
// the PDF is rendered from a local checkout.
const publicBase='https://bailiping.com/cramer-rao-bound/';
const url=href=>escape(new URL(href,publicBase).href);
const printSlides=doc.slides.map((slide,index)=>`<section class="crb-print-slide" aria-label="Slide ${index+1}">${slide.elements.map(e=>{
 if(e.id==='live-demo-mount')return '';
 const bounds=`position:absolute;left:${e.x}px;top:${e.y}px;width:${e.w}px;height:${e.h}px;`;
 if(e.type==='shape')return `<div style="${bounds}background:${e.fill};border-radius:${e.radius||0}px"></div>`;
 if(e.type==='image')return `<img src="${escape(e.src)}" alt="${escape(e.alt)}" style="${bounds}object-fit:contain">`;
 let html=e.html.replace('{{page:2}}',String(index+1).padStart(2,'0')).replace('{{pages:2}}',String(doc.slides.length).padStart(2,'0'));
 html=html.replace(/href="([^"]+)"/g,(_,href)=>'href="'+url(href)+'"');
 if(e.link){
  const href=ids.has(e.link)?'#/'+doc.slides.findIndex(s=>s.id===e.link):e.link;
  html=`<a style="color:inherit;text-decoration:none" href="${url(href)}">${html}</a>`;
 }
 return `<div style="${bounds}font-family:${e.fontFamily};font-size:${e.fontSize}px;font-weight:${e.fontWeight};line-height:${e.lineHeight};color:${e.color};text-align:${e.align}">${html}</div>`;
}).join('')}</section>`).join('\n');
// Preserve the checked-in runtime. A packaged copy can rebuild from its own HTML.
const target=path.join(here,'index.html');
const current=fs.readFileSync(target,'utf8');
let html=(current.includes('<!-- crb-host-start -->')?current:fs.readFileSync(path.join(here,'../et-handover/index.html'),'utf8'))
 .replace(/\s*<!-- crb-host-start -->[\s\S]*?<!-- crb-host-end -->/g,'')
 .replace(/\s*<!-- crb-body-start -->[\s\S]*?<!-- crb-body-end -->/g,'')
 .replace(/\s*<!-- eo-host-start -->[\s\S]*?<!-- eo-host-end -->/g,'')
 .replace(/\s*<link[^>]+inline-live\.css[^>]*>/g,'')
 .replace(/\s*<meta name="description" content="[^"]*"\s*\/?>/g,'')
 .replace(/\s*<link rel="canonical"[^>]*>/g,'')
 .replace(/\s*<script type="application\/json" id="companion-demo-map">[\s\S]*?<\/script>\s*/g,'')
 .replace(/\s*<script src="\.\/inline-live\.js(?:\?[^"]*)?"><\/script>\s*/g,'');
const pattern=/(<script type="application\/bento\+json" id="bento-doc">\s*)[\s\S]*?(\s*<\/script>)/;
if(!pattern.test(html))throw new Error('Missing Bento runtime template');
const aliases=Object.fromEntries(doc.slides.map((s,i)=>[s.id.slice(2),i]));
const normalize=`(()=>{const aliases=${JSON.stringify(aliases)};function route(){const key=location.hash.slice(1);if(Object.hasOwn(aliases,key))location.replace('#/'+aliases[key]);}route();addEventListener('hashchange',route);})();`;
html=html.replace(pattern,(_,a,b)=>a+JSON.stringify(doc,null,1).replaceAll('<','\\u003c')+b)
 .replace(/<title>[\s\S]*?<\/title>/,`<title>${config.title}</title>`)
 .replace('</head>',`<!-- crb-host-start --><script>${normalize}</script><meta name="description" content="${escape(config.description)}"><link rel="canonical" href="https://bailiping.com/cramer-rao-bound/"><style>${fs.readFileSync(path.join(here,'deck.css'),'utf8')}</style><!-- crb-host-end --></head>`)
 .replace('</body>',`<!-- crb-body-start --><div id="crb-print" aria-hidden="true">${printSlides}</div>
 <script type="application/json" id="bento-inline-live-map">${JSON.stringify(live).replaceAll('<','\\u003c')}</script>
 <script>${fs.readFileSync(path.join(here,'deck.js'),'utf8')}</script><!-- crb-body-end --></body>`);
fs.writeFileSync(path.join(here,'index.html'),withAuthoring(html, import.meta.url, {documentLinks:true}));
console.log(`${config.title}: ${doc.slides.length} native Bento slides, three compact labs, complete static print layout.`);
