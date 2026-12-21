# Scalable Extended-Target Handover in Distributed Integrated Sensing and Communication

Public presentation at <https://bailiping.com/et-handover/>.
The 27 regular Bento slides include two introduction/live pairs,
GrBP processing diagrams, the factorization and likelihood functions on page 3,
an “Intuitive Interpretation” page 4 with the assigned-existing legacy likelihood
beside the PDA likelihood ratio from equation (38) of “The Probabilistic Data
Association Filter” by Bar-Shalom, Daum, and Huang (2009), with matching colored
boxes around the per-measurement prefactors, target likelihoods, and clutter terms,
a simulation-environment animation, results, and
eight failure-analysis slides immediately before the conclusion, including the
Clustering Error page with the legacy-track existence-belief update and a
Clustering Error Type I page with a numerical table for zero through five
retained detections. Type I means
fewer elements in the estimated cluster than in the true cluster; the true size
of five is highlighted, and zero is treated as the missed-detection case.
The following Clustering Error Type II page adds zero through three farther
clutter points to the five true detections and compares group sizes five through
eight using a fixed smaller per-measurement likelihood ratio for clutter.
The previous `/eo-handover-slides/` and `/eo-handover-slides/live/` URLs redirect
here, preserving query parameters and slide bookmarks.

## Edit and build

`deck.mjs` is the slide authoring source. `build.mjs` replaces the document and
live-demo mapping in `index.html`, preserving its bundled Bento runtime.
All required assets and interactive demonstrations live in this directory.
Links to supporting presentations use site-relative URLs and navigate in the
current browser tab, including when previewing the site locally.
The local MathJax 3.2.2 license is in `assets/vendor/MathJax-LICENSE`.

From the repository root:

```sh
node et-handover/build.mjs
node et-handover/validate.mjs
python3 -m http.server 8767 --bind 127.0.0.1
```

In another terminal on Linux (Node.js 20):

```sh
CHROME_BIN=/usr/bin/google-chrome node --experimental-websocket et-handover/qa.mjs http://127.0.0.1:8767
```

QA uses local headless Chrome (`CHROME_BIN` overrides its macOS default path).
It checks every slide, rendered mathematics, both demos, payload accounting,
ownership transfer, responsive layouts, keyboard navigation, and print fallbacks.
It regenerates the two fallback PNGs in `assets/`; screenshots and the report go
to `/tmp/eo-grbp-qa` (`BENTO_QA_DIR` overrides that path).

`live/demo.js` contains the deterministic timeline/model, toy renderer and
controls, and score widget. `live/index.html` is their standalone route;
`?slide-embed=%23toy` or `?slide-embed=%23handover-score-demo` selects a focused
region. Inactive deck demos unload; Page Up / Page Down return navigation to Bento.
The slide preview stays visible with a loading status until the focused demo's
layout and equations are ready. The full source page is hidden during setup.
With Playwright installed, run the cold-load regression using
`CHROME_BIN=/usr/bin/google-chrome node et-handover/qa-loading.cjs http://127.0.0.1:8767`
(`PLAYWRIGHT_MODULE` can point to an existing Playwright package).
It delays the embed stylesheet and demo script at desktop and mobile widths,
then checks controls, navigation away during loading, revisits, and print previews.

## Preserved presentation details

- The cover uses the title **Scalable Extended-Target Handover in Distributed Integrated Sensing and Communication**,
  and the same white background and dark text as the rest of the deck. Its
  centered Figure 1 is copied unchanged from
  `Drawings/Target Handover.png` at writing revision `7d88f02` to
  `assets/manuscript-figure-1.png`. The central unit depicts the coordinated baseline.
- The cover link **extension of point-target handover** opens the matching
  point-target presentation in the same tab.
- The cover's **Paper · arXiv:2609.25737** link opens
  <https://arxiv.org/abs/2609.25737> in the same tab.
- Slide 2, **Scalability is core design objective for DISAC**, links to the Extended-Target
  Tracking and Density Fusion presentations through two full-box links that
  open in the same tab. Use the browser Back button to return from these public decks. Their hover and keyboard-focus styles live in `slides.css`;
  `topic-links.js` restores the authored page links after Bento renders.
  A **Belief-Propagation MTT** link below **Solution: GrBP** opens <https://bailiping.com/bp-vs-pmbm-slides/>.
- Slide 16 marks the target leaving BS A's field of view. The transfer arrow is
  highlighted only during the request and acknowledgment. BS A owns `(A, 3)`
  until acknowledgment arrives; then BS C owns `(C, 7)`. The original sidebar
  and normal playback speed remain.
- Slide 17 shows centralized posterior fusion (CPF) for trial `mc_0000` across
  seven base stations. The [animation](assets/simulation-environment.gif) is
  identical to the [GrBP-CPF GIF at commit 90ba7cf9](https://github.com/BaiLiping/EO_Target_Handover_Association/blob/90ba7cf98e80963b1cd9e739e5a5feaea4c0f120/example/mc_0000/cpf.gif).
  The [renderer](https://github.com/BaiLiping/EO_Target_Handover_Association/blob/90ba7cf98e80963b1cd9e739e5a5feaea4c0f120/comparison/animate_cpf.py)
  runs ordered legacy BP and applies DBSCAN to unassigned returns. The
  1200 × 1200 GIF plays 100 frames at 100 ms each in a continuous loop.
  Slide 18 presents the aggregate results.
- Slides 14 and 16 use explanatory demonstrations. Diagram and benchmark content follows the current
  *Scalable Extended-Target Handover in Distributed Integrated Sensing and
  Communication* manuscript. Experiment payloads exclude protocol headers;
  the toy additionally counts illustrative 24-byte control messages.

- Slide 3 links to **Derivation for GrBP** at <../eo-derivation/#grbp>, with
  the corresponding offline slide deck.

## Centralized 3D replay

The cover and slide 17 link to the [interactive 3D replay](centralized-3d.html)
in the same tab. Browser Back returns to the presentation. The HTML is
self-contained and includes its Three.js and Sionna notices. Its SHA-256 is
`919d2f8cadd07509902bf07169e58fb344cf1d687418e6fb3ea51089fa89bc31`.

The replay shows **centralized sequential tracking (CS)**. The filter
updates tracks one receiver at a time from BS0 to BS18. Later receivers
can refine tracks initiated earlier in the same frame. The count model
averages 3.4 detections per visible car per receiver per frame on the
recorded geometry. The filter prunes tracks below 0.001 existence
probability. Tracks still in coverage remain internal from 0.001 through
0.7, and the replay shows them above 0.7. The 100 frames contain
1,169 reported track positions. A single track can appear in many frames.

The recorded trial uses a 16 × 24 transmit array with a 10 × 10 beam sweep
and a 4 × 8 receive array with a 4 × 8 sweep. Each of the 100 frames has
42 directed links. The replay contains 11,205 detections, including
those without an associated car ID.

Opening the replay starts playback at frame 0. It plays once at 5 fps
and stops at frame 99. Pause to share a frame. Links with an explicit
frame open paused so the selected event stays in view.

The replay opens with both full-length ray layers on and ground truth hidden.
**Reset** restores these defaults. The **Ground truth** layer shows yellow
rings and dashed trails. Enable **Ground-truth car IDs** to reveal the GT
labels. Click a label to inspect the recorded
coordinates and heading, or choose **Follow** to keep that car in view.
Zoom in for the actual footprint and heading arrow. For example,
[car 3 at frame 0](centralized-3d.html#frame=0&car=3) is partly visible.
The nearest GT center in the inspector is a distance comparison in XY
only. Proximity does not establish a detection source or track match.

Click or tap an orange detection in either view to pause the replay and
see both measured directions. The blue ray starts at the transmitting
station and the pink ray traces the arrival bearing back from the receiver.
Dashed segments show any gap to the fitted point. **Show both BS** fits
both stations and the detection in the main view. The address preserves
the selection, as in [frame 28, detection 0](centralized-3d.html#frame=28&detection=0).

The **Sionna ray** panel shows the closest simulated path in the signal
for the selected detection's frame and directed station pair. Squares
mark its actual bounce points. The overlay compares path length and both
bearings using the reconstruction noise model. The score is a diagnostic
guide, since a fitted detection has no unique simulated ray ID.

- [One close candidate](centralized-3d.html#frame=0&detection=44) appears in solid violet.
- [Several candidates](centralized-3d.html#frame=28&detection=0) can be explored with the arrows. Sharing the URL keeps the selected ray.
- [No close match](centralized-3d.html#frame=0&detection=24) shows the nearest reference in dashed gray.

Use **All TX rays** and **All RX rays** to show the full bearings together
or independently, even when the orange detections are hidden. Select one
link or all station pairs. **Fit rays** frames the endpoints. For detections
and raw path fits, each extension uses the total clock-corrected path
length. The 120 m guide displays all directions at a common length.

Sionna modes show the actual path segments before or after signal selection.
Compare [the retained paths for BS0 to BS1](centralized-3d.html#frame=52&path=0&rays=both&source=retained&link=0-1)
with [the measured bearings](centralized-3d.html#frame=52&path=0&rays=both&link=0-1)
in frame 52. Blue starts at the transmitter, pink at the receiver, and violet
connects successive hits. The dashed line marks the direct path. The path
inspector gives the interaction types and individual segment lengths.

The standalone replay uses a separate 100-frame bistatic simulation with
19 base stations. An outer ring of 12 stations surrounds the original
seven. Each of the 25 cars keeps its original entry pose and start time.
The sensing radius remains 120 m per station. Enable **Scheduled TX → RX
links** to see all 42 directed pairs, including links with no detections.
In [TX / RX](centralized-3d.html#frame=28&tab=links&slot=3), select a
station to see its incoming and outgoing links. Select an arrow to see
the shared coverage and detection count at the receiver. **Show in 3D**
isolates the selected pair’s detection rays when available.
Select **Next multi-bounce path** to inspect the retained double
reflections in frames 51, 52 and 97.

The filter tracks XYZ centers and 3D extents. It uses horizontal turning
motion and a soft height prior centered at 0.75 m above the road. The
inspector gives center height and its standard deviation. Three principal
sections show the 95% ellipsoid for the extent or the center uncertainty.

## Monostatic radar replay

The cover and slide 17 also open the [monostatic radar viewer](radar-3d.html).
This separate 100-frame experiment uses BS0 and BS1–BS6 with the same
25 car trajectories as the bistatic experiment. Each radar illuminates
and receives its own reflections within its 120 m horizontal radius.
The seven radars run independently. The 700 radar scans produced
3,810 detections, and the sequential filter issued 1,195 track reports.

- [BS0 in frame 30](radar-3d.html#frame=30&bs=0&detection=0) shows
  a return near car 1. Enable **Ground truth** to see its recorded pose.
- [Range–Doppler at BS0](radar-3d.html#frame=30&bs=0&tab=rd)
  shows the measured spectrum. Select an orange ring and use **Locate in 3D**.
- [Two reflections in frame 54](radar-3d.html#frame=54&bs=1&detection=15)
  illustrate why a measured range can differ from the distance to the
  last reflection point. Use **Show path** to frame the complete route.

[Sionna RT](https://github.com/NVlabs/sionna-rt) traces the co-located radar
paths on the moving meshes. A custom FMCW pipeline synthesizes the complex
signals and processes the range and Doppler dimensions. It uses
[NVIDIA cuRF](https://github.com/NVIDIA/cuRF/tree/1d0922e10d594829d4d65857b0bdb9c502b33022)
device functions for receive power and cell-averaging CFAR training.
Array processing estimates a bearing at selected peaks. The violet path
is a reference chosen by its projected contribution at the detected cell.
The CS filter receives XYZ detections without simulated car labels.

## Failure-analysis animations

Slides 19 and 20 are **Extent Expansion** (the animations on pages 11 and 12
of `Sep 11.pptx`, side by side) and **Multiple Initiation** (page 13).
The conclusion is slide 27. The animations keep their original 60, 61, and
62 frames, 100 ms frame delays, and infinite looping.

The original plots shifted horizontally by 39, 42, and 33 pixels across their
frames. `prepare-failure-gifs.py` measures the vertical plot borders and uses
FFmpeg to translate whole frames onto a fixed canvas. It clears the embedded
title and crops the top 36 rows, keeps the axis labels and annotations,
and encodes opaque full frames with one global palette and no dithering.
No temporal smoothing or frame interpolation is applied. Source hashes,
frame translations, and output checks are recorded in
`assets/failure-analysis-provenance.json`.

To regenerate from the supplied PowerPoint (requires FFmpeg, Pillow, and NumPy):

```sh
python3 et-handover/prepare-failure-gifs.py '/path/to/Sep 11.pptx'
node et-handover/build.mjs
node et-handover/validate.mjs
```

## Underlying Multimodal distribution

Slides 21–23 share the requested title **Underlying Multimodal distribution**
and use the pictures from slides 6–8 of `Oct 2.pptx`, in that order. Each
picture has its own slide, with both panels enlarged beneath the heading.
The examples are BS5 at frame 182/200, BS5 at frame 91/200, and BS3 at
frame 139/200. Each shows the tracking scene on the left and particle clouds
on the right, including the original red annotation highlighting the case.

`prepare-multimodal-figures.py` resolves PowerPoint slide order and selects
each slide's plot and red ink annotation. It embeds both original PNGs
unchanged in a self-contained SVG, retaining their PowerPoint placement.
A cropped viewport removes both embedded panel titles and unused margins.
On the final figure, a header-only SVG mask clears the title's last
antialiased row without clipping the top axis tick.
Axis labels, trajectories, particle clouds, and red highlights remain intact.
Source hashes, image placement, and crop bounds are recorded in
`assets/multimodal-provenance.json`.

```sh
python3 et-handover/prepare-multimodal-figures.py '/path/to/Oct 2.pptx'
node et-handover/build.mjs
node et-handover/validate.mjs
```

## Multi-target factor graphs

Slides 5, 7, 8, and 9 share the expanded graph authored in
`drawings/build-graphs.cjs`. Each local update shows the first and last legacy
chains and the first and last group/newborn chains, with ellipses between them.
The shared consistency factor couples every target and group association.
This adapts the factor graph preserved in `drawings/graph-drawing-original.tex`.

The diagrams use the deck's colors and render LaTeX labels as self-contained SVG.
The factor labels use `f(\cdot)`, `\underline l(\cdot)`, and `\overline l(\cdot)`.
Arguments are abbreviated by a dot; variable nodes retain their indices.
Orange inputs show the current prediction `\mathcal F_k^-`, with a
BS index in the distributed diagram; blue outputs show the current posterior.
Sequential stages retain the preceding posterior as their input density.
The time index is suppressed. The parallel diagram retains one common
legacy count and BS-specific group counts. Sequential stages take all incoming
components, including the preceding stage's newborn proposals. Dark edges show
factor dependencies; colored arrows between cards show processing flow.

Regenerate the four vector figures before rebuilding the deck:

```sh
npm ci --prefix et-handover/drawings --ignore-scripts --no-audit --no-fund
node et-handover/drawings/build-graphs.cjs
node et-handover/build.mjs
```

The handover-variant packet diagram depicts a shared track's messages, so it
does not use the former one-row factor-graph shorthand.
