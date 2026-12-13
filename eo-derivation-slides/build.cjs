'use strict';

const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const {createRequire} = require('node:module');
const sourceDir = path.resolve(__dirname, '../eo-derivation/source');
const mathRequire = createRequire(path.join(sourceDir, 'package.json'));
const {mathjax} = mathRequire('mathjax-full/js/mathjax.js');
const {TeX} = mathRequire('mathjax-full/js/input/tex.js');
const {SVG} = mathRequire('mathjax-full/js/output/svg.js');
const {liteAdaptor} = mathRequire('mathjax-full/js/adaptors/liteAdaptor.js');
const {RegisterHTMLHandler} = mathRequire('mathjax-full/js/handlers/html.js');
const {AllPackages} = mathRequire('mathjax-full/js/input/tex/AllPackages.js');
const content = require('./content.cjs');
const articlePath = path.resolve(__dirname, '../eo-derivation/index.html');
const article = fs.readFileSync(articlePath);
const sourceHash = crypto.createHash('sha256').update(article).digest('hex');
const expectedSourceHash = '7a59e91443dee3fc4df148a1d2c95c8bec044eddeee742dd3701a582a133ca49';
if (sourceHash !== expectedSourceHash) {
  throw new Error('The restored article has changed. Review content.cjs against it and update expectedSourceHash before rebuilding.');
}

const adaptor = liteAdaptor();
RegisterHTMLHandler(adaptor);
const mathdoc = mathjax.document('', {
  InputJax: new TeX({packages: AllPackages, macros: {
    ub: ['\\underline{\\boldsymbol{#1}}', 1],
    ob: ['\\overline{\\boldsymbol{#1}}', 1],
    tb: ['\\tilde{\\boldsymbol{#1}}', 1]
  }}),
  OutputJax: new SVG({fontCache: 'none'})
});
const esc = s => String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const mathCache = new Map();
function math(tex, display = true) {
  const key = display + '|' + tex;
  if (!mathCache.has(key)) {
    const html = adaptor.outerHTML(mathdoc.convert(tex, {display}));
    if (/data-mjx-error|<merror|Unknown command/.test(html)) throw new Error('Invalid equation: ' + tex);
    mathCache.set(key, '<span class="' + (display ? 'display-math' : 'inline-math') + '" role="math" aria-label="' + esc(tex) + '">' + html + '</span>');
  }
  return mathCache.get(key);
}
function render(html) {
  const parts = html.split('$');
  if (parts.length % 2 !== 1) throw new Error('Unpaired inline math delimiter: ' + html);
  return parts.map((part, i) => i % 2 ? math(part, false) : part).join('');
}
function equation(key) {
  if (!content.equations[key]) throw new Error('Unknown equation ' + key);
  return '<div class="eq" data-equation="' + key + '">' + math(content.equations[key]) + '</div>';
}
const figures = [];
function figure(slide) {
  if (!slide.figure) return '';
  const file = path.resolve(__dirname, '../eo-derivation/assets', slide.figure);
  const bytes = fs.readFileSync(file);
  figures.push({file:slide.figure, sha256:crypto.createHash('sha256').update(bytes).digest('hex')});
  const mime = path.extname(file) === '.svg' ? 'image/svg+xml' : 'image/png';
  return '<figure class="source-figure"><img src="data:' + mime + ';base64,' + bytes.toString('base64') + '" alt="' + esc(slide.alt || slide.caption) + '"><figcaption>' + esc(slide.caption) + '</figcaption></figure>';
}
function refs(keys) {
  return keys.map(key => {
    const ref = content.references[key];
    return '<a href="' + esc(ref.url) + '" title="' + esc(ref.title) + '">' + key + '</a>';
  }).join('');
}
// The first slide of each model returns to its introduction. Later slides
// can share a more specific step when the article groups several equations.
const articleSteps = {
  cover:'overview', roadmap:'overview', notation:'assumptions', references:'references',
  's1-likelihood':'s1-factorization', 's1-counts':'s1-factorization', 's1-factors':'s1-result',
  's2-counts':'s2-factorization', 's2-birth':'s2-factorization', 's2-result':'s2-result',
  's3-counts':'s3-factorization', 's3-factors':'s3-factorization', 's3-result':'s3-result',
  's4-counts':'s4-expansion', 's4-auxiliary':'s4-expansion', 's4-cancellation':'s4-association',
  's4-prior':'s4-prior', 's4-unaries':'s4-potentials', 's4-legacy-edge':'s4-potentials',
  's4-anchor-edge':'s4-potentials', 's4-later-edge':'s4-potentials', 's4-result':'s4-result',
  'grbp-notation':'grbp-notation', 'grbp-association':'grbp-notation', 'grbp-counts':'grbp-notation',
  'grbp-chain':'grbp-joint', 'grbp-poisson':'grbp-counts', 'grbp-cancel':'grbp-counts',
  'grbp-allocation':'grbp-counts', 'grbp-group-likelihood':'grbp-likelihoods',
  'grbp-likelihood':'grbp-likelihoods', 'grbp-clutter':'grbp-constant', 'grbp-constant':'grbp-constant',
  'grbp-legacy':'grbp-legacy', 'grbp-newborn':'grbp-newborn', 'grbp-final':'grbp-result',
  'grbp-boundary':'grbp-assumptions'
};
const ids = new Set();
const slides = content.slides.map((s, i) => {
  if (ids.has(s.id)) throw new Error('Duplicate slide ID: ' + s.id);
  ids.add(s.id);
  if (!s.notes.trim()) throw new Error('Missing speaker notes: ' + s.id);
  const scenario = /^S([1-4])/.exec(s.chapter);
  const colorClass = s.section === 'grbp' ? ' scenario-grbp' : scenario ? ' scenario-' + scenario[1] : '';
  const destination = s.id.endsWith('-graph') ? s.section + '-factor-graph' : articleSteps[s.id] || s.section;
  if (!article.includes('id="' + destination + '"')) throw new Error('Missing article destination: ' + destination);
  return '<section class="slide ' + esc(s.kind) + colorClass + (i ? '' : ' active') + '" id="' + esc(s.id) + '" aria-label="Slide ' + (i+1) + ': ' + esc(s.title) + '">' +
    '<div class="slide-top"><span class="kicker">' + esc(s.chapter) + '</span><span class="mark">JOINT PDF FACTORIZATION</span></div>' +
    '<h1>' + esc(s.title) + '</h1><div class="slide-content"><div class="panel left">' + render(s.left) + '</div>' +
    '<div class="panel right">' + s.equations.map(equation).join('') + render(s.right) + figure(s) + '</div></div>' +
    '<footer class="slide-footer"><span><a href="../eo-derivation/#' + esc(destination) + '">Corresponding derivation</a>' + (s.refs.length ? ' · ' + refs(s.refs) : '') + '</span>' +
    '<span class="page-num">' + String(i+1).padStart(2,'0') + ' / ' + content.slides.length + '</span></footer>' +
    '<aside class="speaker-notes">' + esc(s.notes) + '</aside></section>';
}).join('\n');
const css = fs.readFileSync(path.join(sourceDir,'style.css'),'utf8') + '\n' + fs.readFileSync(path.join(__dirname,'deck.css'),'utf8');
const runtime = fs.readFileSync(path.join(__dirname,'runtime.js'),'utf8');
const html = '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">' +
  '<meta name="color-scheme" content="light"><meta name="referrer" content="no-referrer">' +
  '<link rel="canonical" href="https://bailiping.com/eo-derivation-slides/"><meta name="eo-source-sha256" content="' + sourceHash + '"><link rel="icon" href="data:,"><title>' + esc(content.title) + '</title><style>' + css + '</style></head>' +
  '<body class="deck"><main class="stage" aria-label="Presentation">' + slides + '</main>' +
  '<nav class="deck-controls" aria-label="Presentation controls"><button data-prev aria-label="Previous slide">←</button><span class="counter" aria-live="polite"></span>' +
  '<button data-next aria-label="Next slide">→</button><a data-article href="../eo-derivation/">Derivation</a><button data-overview>Overview · O</button><button data-notes>Notes · N</button>' +
  '<button data-full>Full screen · F</button><a href="slides.pdf">PDF</a><button data-print>Print</button></nav>' +
  '<dialog class="notes-dialog"><div class="dialog-heading"><h2>Speaker notes</h2><button data-close-notes aria-label="Close speaker notes">Close · Esc</button></div><p></p></dialog>' +
  '<dialog class="overview-dialog"><div class="dialog-heading"><h2>Scenarios and GrBP</h2><button data-close-overview aria-label="Close overview">Close · Esc</button></div><div class="overview-grid"></div></dialog>' +
  '<script>' + runtime + '</script></body></html>';
fs.writeFileSync(path.join(__dirname,'index.html'), html);
fs.writeFileSync(path.join(__dirname,'build.json'), JSON.stringify({
  article:'../eo-derivation/index.html',articleSHA256:sourceHash,sourceSnapshot:'2026-09-15 / 2d2dccc (S1–S4); 2026-09-18 GrBP addition',
  slides:content.slides.length,renderedExpressions:mathCache.size,embeddedFigures:figures,
  externalRuntimeDependencies:0,articleModifiedByBuild:false
},null,2) + '\n');
if (!fs.readFileSync(articlePath).equals(article)) throw new Error('The build modified the restored article.');
console.log('Built ' + content.slides.length + ' slides; embedded ' + figures.length + ' source graphs and ' + mathCache.size + ' math expressions. Restored article unchanged.');
