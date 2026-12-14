import fs from 'node:fs';
import {prepareAnimations} from './prepare-animations.mjs';
import {
  sources, code, figures, groups, ranked, byClass, metrics, figure, figureUrl, esc,
  chapters, num, exampleUrl, frames, logUrl, failureCases
} from './data.mjs';

prepareAnimations();

function evidence(i, caption, archive = false) {
  const alt = esc(caption.replace(/<[^>]*>/g, ''));
  const animation = figure(i).file.endsWith('.gif');
  return `<figure class="evidence"${archive ? ` id="figure-${i}"` : ''}>
    <a class="image" href="${figureUrl(i)}" aria-label="Open full-size figure ${i}">
      <img src="${figureUrl(i)}" alt="${alt}" loading="lazy" decoding="async">
    </a>
    <figcaption>${archive ? `<span class="tag">Figure ${num(i)}${animation ? ' · Animation at 2×' : ''}</span>` : `<a class="tag" href="#figure-${i}">Fig. ${num(i)}</a> `}${caption}</figcaption>
  </figure>`;
}

const archives = groups.map(g => `<details class="archive-group" id="archive-${g.id}">
  <summary>${g.title}<small>${g.indices.length} figures</small></summary>
  <div class="archive-grid">${g.indices.map(i => {
    const f = figure(i);
    return evidence(i, esc(f.caption || (f.title !== 'Untitled' ? f.title : 'No caption in the original archive.')), true);
  }).join('')}</div>
</details>`).join('\n');

function heading(index, intro) {
  const {label, start, question} = chapters[index];
  return `<header class="section-heading">
    <div><p class="tag">${num(index + 1)} / ${label}</p><h2>${question}</h2></div>
    <div><p>${intro}</p><a class="in-deck" href="./presentation.html#${start}">Open this chapter in the slides →</a></div>
  </header>`;
}

const nav = [...chapters, {id:'archive',label:'Figures'}, {id:'code',label:'Code &amp; sources'}];
const html = `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>Multitarget Tracking on nuScenes — Bai Liping</title>
  <meta name="description" content="Follow one car through a missed detection, read the archived nuScenes validation results and inspect original tracking sequences to see why object IDs change.">
  <link rel="canonical" href="https://bailiping.com/multitarget-tracking/">
  <link rel="icon" href="/favicon.ico">
  <link rel="stylesheet" href="../assets/deck-theme.css">
  <link rel="stylesheet" href="./styles.css">
  <script src="./page.js" defer></script>
</head>
<body>
<a href="#main" class="skip">Skip to content</a>
<header class="wrap site-header">
  <a class="brand" href="/">Bai Liping</a>
  <a href="/work/">Work</a>
  <a href="${sources.repo}">RFS_Filters ↗</a>
</header>
<main id="main">
  <section class="wrap hero" aria-labelledby="title">
    <div>
      <p class="tag">Research / Random finite sets</p>
      <h1 id="title">Multitarget tracking<br>on <em>nuScenes</em></h1>
      <p class="lead">How does a tracker tell two vehicles apart after their paths cross? Follow one car through a missed detection, then see how trackers lose identities in real traffic.</p>
      <div class="actions"><a class="button" href="./presentation.html">View presentation <span aria-hidden="true">→</span></a><a href="#sequences">Watch the sequences</a></div>
    </div>
    <figure class="hero-figure">
      <img src="${figureUrl(6)}" width="987" height="968" alt="Bird’s-eye view of crossing tracks in a nuScenes driving sequence" fetchpriority="high">
      <figcaption><a href="#figure-6">Fig. 06</a> &nbsp; Crossing tracks <button id="motion" type="button" hidden>Pause · 2×</button></figcaption>
    </figure>
  </section>
  <nav class="contents" aria-label="On this page">
    <div class="wrap">
      <button type="button" hidden aria-controls="sections" aria-expanded="false">On this page</button>
      <div id="sections">${nav.map(({id,label}, i) => `<a href="#${id}">${i<chapters.length ? `<span>${num(i+1)}</span> ` : ''}${label}</a>`).join('')}</div>
    </div>
  </nav>

  <div class="wrap">
    <section class="chapter" id="approach">
      ${heading(0, 'A detector draws boxes around objects in each frame. The tracker links those boxes over time. If a box disappears, has the object left the scene or just moved out of sight?')}
      <div class="example">
        <h3>One car, four frames, three detections</h3>
        <p>In this <a href="${exampleUrl}">synthetic example</a>, a car travels at 2 m/s. The GNN-PMB tracker reports the same ID, <code>street_car_1</code>, in all four frames.</p>
        <table class="frames">
          <caption>Position along the x-axis in metres</caption>
          <thead><tr><th scope="col">Time</th>${frames.map(f=>`<th scope="col">${f.time.toFixed(1)} s</th>`).join('')}</tr></thead>
          <tbody>
            <tr><th scope="row">Detector</th>${frames.map(f=>`<td>${f.detection ?? 'Miss'}</td>`).join('')}</tr>
            <tr><th scope="row">Tracker</th>${frames.map(f=>`<td>${f.estimate}</td>`).join('')}</tr>
          </tbody>
        </table>
        <p class="calculation">During the gap, the tracker predicts <strong>11 m + 2 m/s × 0.4 s = 11.8 m</strong>. When the detector finds the car again, the new box is close enough to match the existing track.</p>
      </div>
      <h3>What if several matches are possible?</h3>
      <p class="copy">In a crowded scene, several objects may be near the predicted position. A random finite set (RFS) model represents uncertainty about both the number of objects and their states. The Poisson multi-Bernoulli mixture (PMBM) filter uses three ideas to decide which boxes belong together.</p>
      <dl class="concepts">
        <div><dt>New objects</dt><dd>A Poisson component models objects that have yet to be detected. The birth intensity describes where and how often new objects may enter.</dd></div>
        <div><dt>Existing tracks</dt><dd>Each Bernoulli component estimates whether an object exists and where it is. A missed detection can lower confidence while the track survives.</dd></div>
        <div><dt>Competing matches</dt><dd>PMBM keeps multiple possible assignments of detections to tracks. The archived <a href="${code.procedure}">PMBMGNN procedure</a> carries only the highest-weight assignment forward.</dd></div>
      </dl>
      <p class="note">The <a href="${code.runner}">nuScenes runner</a> reads detector boxes, predicts motion, updates tracks by class and writes the IDs and boxes for evaluation.</p>
    </section>

    <section class="chapter" id="results">
      ${heading(1, 'On October 12, 2022, the tracker processed 6,019 validation samples across seven classes. The saved log gives us the scores. It leaves the detector checkpoint and some tracker settings unspecified.')}
      <dl class="metrics">
        <div><dt>${metrics.AMOTA.toFixed(3)} <small>AMOTA ↑</small></dt><dd>Tracking accuracy averaged over recall thresholds. Higher is better.</dd></div>
        <div><dt>${metrics.AMOTP.toFixed(3)} m <small>AMOTP ↓</small></dt><dd>Position error averaged over recall thresholds. Lower is better.</dd></div>
        <div><dt>${metrics.IDS} <small>ID switches</small></dt><dd>The tracker assigns a different ID to the same object.</dd></div>
        <div><dt>${metrics.FRAG} <small>Fragmentations</small></dt><dd>An object goes from tracked to untracked and back again.</dd></div>
      </dl>
      <div class="split">
        <div class="result-table">
          <table>
            <caption>nuScenes validation · v1.0-trainval / val</caption>
            <thead><tr><th scope="col">Class</th><th scope="col">AMOTA ↑</th><th scope="col">AMOTP ↓ (m)</th><th scope="col">ID switches</th><th scope="col"><abbr title="Track fragmentations">Frag.</abbr></th></tr></thead>
            <tbody>${ranked.map(r=>`<tr>
              <th scope="row">${r.name}</th>
              <td><span class="bar" aria-hidden="true"><i style="width:${(r.amota*100).toFixed(1)}%"></i></span>${r.amota.toFixed(3)}</td>
              <td>${r.amotp.toFixed(3)}</td><td>${r.ids}</td><td>${r.fragmentations}</td>
            </tr>`).join('')}</tbody>
          </table>
        </div>
        <div>
          <h3>Accuracy and position error tell different stories</h3>
          <p>Buses had the highest AMOTA (${byClass.Bus.amota.toFixed(3)}). Cars had the smallest position error (${byClass.Car.amotp.toFixed(3)} m) and accounted for ${byClass.Car.ids} of the ${metrics.IDS} ID switches. The counts also depend on how often each class appears.</p>
          <p>The evaluator counts switches and interruptions at one confidence threshold per class. It averages AMOTA and AMOTP across recall thresholds.</p>
          <p class="links"><a href="${logUrl}">Archived log</a> · <a href="${sources.evaluation}#evaluation-metrics">Metric definitions</a></p>
        </div>
      </div>
    </section>

    <section class="chapter" id="analysis">
      ${heading(2, 'The counts tell us how often tracking broke down. To see how it happens, look at the detections just before and after a gap. These archived examples illustrate individual failures across experiments.')}
      <article id="sequences">
        <h3>A pedestrian goes undetected for 13 frames</h3>
        <p class="copy">The car example had one missing box. Here the detector misses a pedestrian for 13 consecutive frames. Follow the path into the gap, then look for the first box that could belong to the same person.</p>
        <iframe class="viewer" src="./live/" title="Four recorded tracking sequences with playback controls" loading="lazy"></iframe>
        <p class="note"><a href="#figure-2">See the annotated gap</a> · <a href="./presentation.html#sequences-live">Open the sequence viewer in the slides</a></p>
      </article>
      <h3 class="cases-title">Three other ways to lose a match</h3>
      <div class="findings">
        ${failureCases.map(c => `<article class="finding" id="${c.id}">
          <div>
            <p class="tag">${c.label}</p><h4>${c.title}</h4>
            <p>${c.observed}</p>
            <p class="test"><b>What to check</b> ${c.test}</p>
            <a class="in-deck" href="#archive-${c.group}">More examples →</a>
          </div>
          ${evidence(c.figure,c.caption)}
        </article>`).join('')}
      </div>
      <article id="comparison">
        <p class="tag">Method comparison</p>
        <h3>Two trackers, one trajectory</h3>
        <p class="copy">The original analysis pairs multiple hypothesis tracking (MHT) with track-oriented Poisson multi-Bernoulli (TO-PMB). Follow the blue curve in both plots. The MHT output favours ending the track here. Other pairs show sudden changes in position.</p>
        <div class="pair">
          ${evidence(43,'<b>MHT.</b> The tracker favours the hypothesis that ends the track.')}
          ${evidence(44,'<b>TO-PMB.</b> The corresponding output for the same object.')}
        </div>
        <p class="note">These labels come from the original figures. The archive lacks settings for a controlled ranking. <a href="#archive-comparison">See all comparison figures</a>.</p>
      </article>
    </section>

    <section class="chapter" id="tuning">
      ${heading(3, 'A high birth rate makes a new track a stronger competitor for the next box. Reduce it and an existing track has a better chance of surviving. What happens when that box belongs to a different object?')}
      <h3>A lower birth rate saved this car track</h3>
      <div class="pair">
        ${evidence(15,'<b>Original setting.</b> The car track ends early.')}
        ${evidence(16,'<b>Birth rate 0.001.</b> The same car stays on one track.')}
      </div>
      <p class="note">The change also helped a <a href="#figure-13">pedestrian</a>. It failed to repair a <a href="#figure-18">curved trajectory</a> and a case where the detector <a href="#figure-20">labelled the object as a truck</a>.</p>
      <div class="tradeoff">
        <div>
          <p class="tag">Separate tuning experiment</p>
          <div class="scores"><div>0.707<small>Reported baseline</small></div><span aria-hidden="true">→</span><div>0.690<small>AMOTA at 0.001</small></div></div>
        </div>
        <div><h3>The overall score fell</h3>
          <p>With fewer new tracks, the tracker sometimes attached a box to the wrong object. The notes report the starting score of 0.707. The saved tuning log confirms 0.690 AMOTA at a birth rate of 0.001.</p>
          <p>These scores come from an earlier experiment. Its full settings are unknown, so the 0.761 run is a separate result.</p></div>
      </div>
      <h3>A longer track can still be wrong</h3>
      <div class="pair">
        ${evidence(66,'<b>Coalescence.</b> The estimated paths of distinct objects can merge.')}
        ${evidence(73,'<b>Long association.</b> The dotted segment connects positions the analysis flags as too far apart.')}
      </div>
      <div id="lessons">
        <p class="tag">Next experiments</p>
        <h3>Test whether each ID still follows the right object</h3>
        <p class="copy">Hold the detector inputs, validation split and evaluation procedure fixed. Record the code revision and settings for each run. These experiments would test the explanations above.</p>
        <dl class="concepts">
          <div><dt>Adapt the birth rate</dt><dd>Compare a fixed rate with a higher rate in crowded regions and a lower one in sparse regions. Count restarts and wrong links together.</dd></div>
          <div><dt>Combine class evidence</dt><dd>Use several frames to estimate the object’s class. Check whether a temporary misclassification still breaks its track.</dd></div>
          <div><dt>Separate turns from gaps</dt><dd>Test a turning model on curves and vary track survival during occlusions. Measure both identity switches and interruptions.</dd></div>
        </dl>
      </div>
    </section>

    <section class="chapter references" id="archive">
      <p class="tag">Reference / Figures</p>
      <h2>Original figure archive</h2>
      <p>${figures.length} entries, including ${figures.filter(f=>f.file.endsWith('.gif')).length} looping animations at 2× speed. The archive preserves repeated images and original captions, including those with only a track identifier. Select an image to open it at full resolution.</p>
      ${archives}
    </section>
    <section class="chapter references" id="code">
      <p class="tag">Reference / Code</p>
      <h2>Code and sources</h2>
      <div class="sources">
        <div>
          <h3>Run the examples</h3>
          <p>The current <a href="${sources.repo}">RFS_Filters repository</a> contains classical association methods and random finite set filters. The <a href="${code.examples}">nuScenes walkthrough</a> covers the synthetic scene and the mini split.</p>
          <p class="links"><a href="${code.runner}">Tracking runner</a> · <a href="${code.filters}">Filters</a> · <a href="${code.simulation}">Simulation</a></p>
        </div>
        <div>
          <h3>Check the archived runs</h3>
          <p>The <a href="${logUrl}">2022 validation summary</a> covers the full validation split. The <a href="${code.archivedReadme}">historical README</a> documents known implementation issues. The code and figures alone cannot reproduce those exact settings.</p>
          <p class="links"><a href="${code.archivedTrackers}">Trackers</a> · <a href="${code.evaluation}">Evaluation</a> · <a href="${code.visualization}">Visualization</a></p>
        </div>
      </div>
      <p class="note">Research figures and analysis by Bai Liping. The historical implementation credits <a href="https://github.com/Agarciafernandez/MTT">Ángel García-Fernández’s MTT code</a> and the <a href="${code.procedure}">PMBMGNN procedure</a>. See the <a href="${sources.evaluation}">nuScenes documentation</a> for the dataset and evaluation protocol.</p>
    </section>
  </div>
</main>
<footer class="wrap page-footer"><a href="/work/">← Back to Work</a><a href="./presentation.html">View presentation →</a></footer>
</body></html>`;

fs.writeFileSync(new URL('./index.html',import.meta.url),html);
console.log(`Project page built: ${chapters.length} chapters, ${figures.length} original figures, ${ranked.length} class rows.`);
