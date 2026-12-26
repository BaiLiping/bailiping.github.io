import {readFileSync,writeFileSync} from 'node:fs';
import {buildModuleDeck} from '../scripts/build-module-deck.mjs';

const file=name=>new URL(name,import.meta.url);
const read=name=>readFileSync(file(name),'utf8');
// Inline the two local ES modules so opaque sandbox frames can run without
// a same-origin exception or CORS support from the preview server.
const app=read('live/app.mjs');
const source=app.replace(/^import [^;]+ from '\.\.\/math\.mjs';/,()=>read('math.mjs'));
if(source===app||/<\/script/i.test(source)) throw Error('Unexpected lab module layout');
const lab=read('live/template.html.in').replace('<script type="module" src="app.mjs"></script>',
  ()=>`<script type="module">\n${source}</script>`);
if(!lab.includes(source)) throw Error('Missing lab entry point');
writeFileSync(file('live/index.html'),lab);

// The authored footers and progress strips also appear in print. Avoid
// rendering a second set of counters and progress bars in presentation mode.
const style='<style id="density-chrome">.bento-present-overlay .reveal :is(.slide-number,.progress){display:none!important}</style>';
await buildModuleDeck(import.meta.url,{
  printSlides:true,documentLinks:true,
  prepareHost:html=>html
    .replace('https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-svg-full.js',
      '../mpc-detection-to-bounce-count-slides/assets/vendor/mathjax-3.2.2-tex-svg-full.js')
    .replace(/<style id="density-chrome">.*?<\/style>/,'')
    .replace('</head>',style+'</head>')
});
