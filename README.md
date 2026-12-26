# bailiping.com

GitHub Pages site for `bailiping.com`.

## Homepage

The header shows the name, the role and unit from the Chalmers profile, and
profile links (email, Google Scholar, GitHub, IEEE Xplore, X, Chalmers). The
page uses the decks' self-hosted Source Serif 4 and IBM Plex Mono from
`assets/fonts/` and makes no third-party requests.

The homepage has one horizontal row of category links. Work is selected by
default. Each category has its own static page: `/work/`, `/tools/`, `/slam/`,
`/career/`, `/ideas/`, `/random-thoughts/`, `/life/`, and `/cars/`. Direct entry,
refresh, opening a new tab, and browser Back/Forward use ordinary page navigation.
Old homepage links such as `/#ideas` and `/#group-life` are redirected to their
clean paths while preserving query parameters. Arrow keys, Home, and End move
focus along the category row, and Enter opens the focused link. On narrow screens
the row scrolls horizontally. Each category page also works without JavaScript.
The root homepage shows all its sections when JavaScript is disabled.

Work uses research rows with an existing project figure, title, author details,
and links to public materials. Edit the entries in `index.html`; the homepage
styles and navigation behavior are in `assets/home.css` and `assets/home.js`.
After changing a category's entries or the shared header, regenerate the category
pages from `index.html` before regenerating search discovery:

```sh
python3 scripts/build-category-pages.py
python3 scripts/build-category-pages.py --check
```

Cars retains its existing preview metadata and separate generator. After changing
the shared header or the Cars list, also run `python3 scripts/build-cars-preview.py`.
The category generator deliberately leaves the existing Cars preview untouched.

The Extended-Target Handover thumbnail, `assets/home/handover-sionna.gif`,
shows the 19-station Sionna replay with ground truth and centralized
sequential tracking enabled. It plays frames 56–78, then orbits car 16
at frame 78 and returns to the network view. Visitors who prefer reduced
motion see the still `handover-sionna-still.webp`. The Target Handover
thumbnail uses its own coverage diagram.

The nuScenes preview, `assets/home/nuscenes-crossing.webp`, is a
352-pixel animated WebP made from the project's looping crossing GIF
(`multitarget-tracking/assets/playback/figure-06-2x.gif`) so the homepage does
not download the 1.3 MB original. The full figures and animation remain
available on their project pages. Page lists use two columns on wide screens
and one on phones.

Life and Random thoughts use 640 × 336 WebP thumbnails from the linked
collections, figures and interactive labs. Keep them in `assets/home/life/`
or `assets/home/random-thoughts/` and put each image inside the same
`.page-link` as its title in `index.html`. The image sits above the title
on wide screens and beside it on phones, as in Cars.

`assets/home/social-card.jpg` (1200 × 630) is the link-preview image named in
the homepage's Open Graph tags. `404.html` is the site-wide not-found page;
GitHub Pages serves it for any missing path, so its styles are inline and its
URLs root-absolute. The empty `.nojekyll` file turns off GitHub's Jekyll step,
which otherwise publishes Markdown notes such as `AGENTS.md` as HTML pages.

## Edit presentations visually

Open **Bailiping Editor.command** on the Mac desktop, or run
`scripts/start-authoring.command`. Choose a presentation, edit it in Bento, and
use **Save changes** (Command-S). Visual edits are kept in each deck's
`authoring.json` and survive generator rebuilds. Use **Copy feedback** to bring
comments back to Codex for review and publication. See
[the authoring guide](authoring/README.md) for preview, backup, and recovery.

## Search discovery

`robots.txt` permits crawling and advertises the site-wide `sitemap.xml`.
The homepage links to `/site-map/`, a static directory of all public pages with
ordinary same-tab links, including companion articles, demos, and study notes.

After adding, removing, renaming, or changing the title or description of a page,
stage new HTML files with Git and regenerate both discovery files:

```sh
python3 scripts/build-search-index.py
python3 scripts/build-search-index.py --check
```

The generator uses tracked HTML in this public repository. It excludes redirects,
HTML fragments, verification files, support directories, pages marked `noindex`,
and aliases whose canonical URL points elsewhere. It does not read private
repositories. The Search discovery workflow checks that the generated files
remain current when public HTML changes.

The Google verification file at `/google1add1f3ff1d21ef7.html` must remain unchanged.
After verifying `https://bailiping.com/` in Google Search Console, submit
`https://bailiping.com/sitemap.xml` in **Sitemaps**. Submission helps discovery;
Google decides which pages to index and when.

## Radio SLAM Paper Finder

The first link in **Work → Toolkit** opens [Radio SLAM Paper Finder](/work/papers/).
It combines arXiv, Crossref and OpenAlex results. Readers can distinguish direct
research matches, supporting methods and adjacent work, compare assumptions,
save papers in the browser and export BibTeX. The
[paper finder guide](work/papers/README.md) covers the weekly search,
model reviews, verification, source failures and cost limits.

## Career

The homepage **Career** tab opens `/career/`. Its **Potential Jobs** page at
`/career/potential-jobs/` collects jobs and internships in radio localization,
radar, robotics, SLAM, and integrated sensing and communications. The original
Qualcomm reference and NVIDIA Aerial ISAC internship remain saved.

Swedish opportunities are included through selected official employer feeds.
The **Sweden** location filter is available alongside **Europe**, which continues
to include Swedish roles. The watch is civilian-only: military, defence, and
explicitly dual-use roles are excluded.

The **Update potential jobs and Radio SLAM papers** workflow starts on Mondays
around **09:17 Europe/Stockholm**. Run either project or both from the Actions tab.
The public job page uses official employer data for availability. Its optional
AI notes describe duties and qualifications for verified postings. Use **More
filters → Main responsibility** to compare research, development, software,
systems and testing roles. The static listings remain readable offline.

See [the job watch documentation](career/README.md) for sources, local commands,
status rules, and maintenance. The homepage also links directly to Potential
Jobs under the Career heading.

**Industry Analysis** at `/career/industry-analysis/` leads with robot
localization and the contribution of radio measurements to navigation, mapping,
and sensor fusion. ISAC and next-generation mobile networks remain part of the
coverage. A separate weekly discovery task maintains the dated reading list,
six-method radio guide, and editorial assessment on Monday mornings in
Europe/Stockholm. Entries distinguish analyst research, technical research,
and vendor or standards context, with original dates and access limitations. See
[the industry analysis documentation](career/industry-analysis/README.md)
for the data schema and publishing checks.

## Random thoughts presentations

The [collection](random-thoughts/) includes 11 browser presentations with 47 embedded experiments. The examples use local calculations, seeded simulations or published results. Readers can use them without attaching a sensor. The category also lists separate tools and signal viewers.

- [Learning Latent Fields](latent-field-tracking/README.md) compares beam peaks with a complex-array likelihood and demonstrates online power-field learning. The 28 slides separate the two synthetic experiments from the results of Wei, Rao and Meyer.
- [The Score Kalman Filter](score-kalman-filter/README.md) uses 48 slides and eight experiments to connect score fitting, Stein closure and nonlinear tracking. The fit reports the reference error separately from the equation residual.
- [Cramér–Rao Bound](cramer-rao-bound/README.md) uses 23 slides and three experiments on averaging, shrinkage and localization geometry. Its offline package includes the reading guide, PDF, PowerPoint and presenter notes.
- [Message Passing for Multitarget Tracking](message-passing-tracking/README.md) follows Figure 4 of Meyer et al. through 20 slides and four experiments. Compare the BP result after each sweep with the probabilities from all seven assignments.
- [Factor Graphs and Sum-Product](factor-graphs/README.md) works through a lamp, switches and sensors in 20 slides and four experiments. Compare two sensor models, sum over all 32 settings and trace the five message rounds in Figure 7.
- [Max Entropy Moment Kalman Filter](mem-kf/README.md) uses 28 slides and four experiments to examine reconstruction, prediction, conditioning and a filtering sequence on a finite grid.
- [One Filter, Many Derivations](kalman-filter-derivations/README.md) compares six views of Kalman filtering in 35 slides and nine experiments. The worked example tracks a water level through three missing readings and compares each update with a batch solution.
- [Likelihood and Density](likelihood-vs-density/README.md) uses 25 slides and three comparisons to show what changes when the data, sensor gain or prior changes.
- [Variational Inference](variational-inference/README.md) covers mean-field inference, coordinate ascent and stochastic gradients in 15 slides. The mixture experiment shows the lower bound and log likelihood after every half-step.
- [Variational Inference and EM](variational-inference-em-slides/README.md) links from the [animated companion](variational-inference-em/). The 26 slides use a correlated Gaussian and a mixture model to distinguish variational inference from EM.
- [Monte Carlo Sampling](sampling-playground/README.md) compares seven seeded samplers in 27 slides. The particle filter has an exact Kalman reference.

To rebuild from the repository root, build Kalman first and VI and EM before the two graph lessons. The deck builders reuse these presentation shells. Each linked guide lists the relevant model and browser tests.

```sh
node kalman-filter-derivations/build-bento.mjs
node variational-inference-em-slides/build.mjs
for deck in factor-graphs message-passing-tracking latent-field-tracking score-kalman-filter mem-kf likelihood-vs-density
do
  node "$deck/build.mjs"
done
node variational-inference/build-bento.mjs
node sampling-playground/build-bento.mjs
python3 cramer-rao-bound/build.py
node --test tests/random-thoughts-slides.test.mjs
```

## Structure

- `/jpda-slides/` teaches joint probabilistic data association in 18 slides. Three inline experiments cover a shared return, the seven possible assignments of two returns, and the effect of association uncertainty on the state estimate. See the [slide guide](jpda-slides/README.md) and [full lab](jpda/README.md).

- `/gaussian-splatting-training/` is a 39-slide Bento lesson on the original 3DGS photometric loss, alpha-compositing gradients, continuous optimization, adaptive density control and joint pose–splat estimation. The joint section compares the original photometric objective with MonoGS tracking and mapping losses, traces gradients into pose and splat parameters, and explains differentiability limits and gauge freedoms. Three labs fit anisotropic 2D splats, test depth with a second view, and jointly fit a planar camera and splat centers. The pixel inspector compares each loss term’s contribution to an opacity derivative with the full-image update. It is listed under SLAM and complements the existing `/3dgs/` overview. Build commands and numerical checks are in `gaussian-splatting-training/README.md`.

- `/porsche-911-gt3/` is the interactive 911 GT3 model. The folder is a verbatim copy of `web/` in `BaiLiping/Porsche911_3D_Print`; change it there and copy it here. Its header tabs are **3D model**, **Porsche views**, **Engine lab** (`#engine-lab`) and **Transmission lab** (`#transmission-lab`). The two lab tabs load `/engine-lab/` and `/transmission-lab/` in a frame the first time they are opened. The car opens exploded and then assembles; reduced-motion visitors see it assembled.

- `/toyota-mr2-supercharged/` is the interactive 1988 Toyota MR2 Supercharged (AW11) model in Super Red (`3E5`). The folder is a verbatim copy of `web/` in `BaiLiping/ToyotaMR2_AW11_SC`; change it there and copy it here. Its header tabs are **3D model** and **MR2 views** (32 reference views, including overhead, close-up and underside photographs of the Supercharged engine lid, with **Match in 3D**); the Engine lab, Transmission lab, and Transmission/Clutch modal are intentionally omitted. The car opens exploded and then assembles; reduced-motion visitors see it assembled.

- `/honda-crv-2003/` shows the 2003 U.S. Honda CR-V EX 4WD in Eternal Blue Pearl (`B-96P`) with a black cloth interior. **Engine bay** opens the hood over the transverse K24A1. **CR-V views** and **Compare photos** include 41 references, with Honda's blue studio photograph, two views of the K24A1 and close-ups of the grille, lights, EX wheels and spare cover. The model has articulated doors, tailgate, rear glass, moonroof, picnic table and fuel door. Reduced-motion visitors see the car assembled.

- `/engine-lab/` (**911 Engine Comparison**) shows the European 1978 911 Turbo 3.3 (930/60) alongside the naturally aspirated 911 SC 3.0 (930/03). The engines assemble together on load. Linked views show gas flow, intake, exhaust, cutaways and exploded parts. It is the Engine lab tab of `/porsche-911-gt3/` and has no homepage entry. Opened on its own, it forwards to that tab, and it is excluded from the sitemap. Build and check commands are in `engine-lab/README.md`, with model dimensions and sources in `engine-lab/model/`.

- `/transmission-lab/` compares the six-speed manual and automatic seven-speed PDK of the 2025 Porsche 911 GT3. The two cutaways assemble on entry, then cycle through the gears together. A synchronized hydraulic cross-section follows the clutch pedal and can be operated independently. It is the Transmission lab tab of `/porsche-911-gt3/`, forwards there when opened on its own and is excluded from the sitemap. Its 3D views reuse the Three.js bundle and assembly timing in `engine-lab/`.


- `/snapshot-radio-slam/` is a 25-slide Bento reading of Shen et al., arXiv:2607.04847v2, with three embedded views of a 3D equation lab. It explains the conditional position/clock pseudoinverse, nonlinear orientation search, robust consensus, physical refinement, and QAIC. The live lab exposes its measured snapshot, actual stacked matrix, SVD modes, and local SO(3) updates. It is listed under SLAM.

- `/` is the main website entry point.
- For topics with both slides and an article, the homepage lists the deck. Companion articles appear on each deck's
  final **Extensions** slide, with an **Extensions** shortcut throughout the deck.
  Article headers link back to their slides; site navigation uses the same tab.
- **Work** lists Extended-Target Handover. Its supporting pages—point-target handover,
  extended-target tracking, density fusion, BP vs PMBM, and the joint-PDF derivations—
  remain public and are reached through the handover presentation's links. They do
  not have separate homepage entries.
- **SLAM** groups radio SLAM, signal models, SLAM methods, radar and LiDAR,
  Gaussian splatting, and lectures. Keep the main resource, figure, description
  and companion links together in each Work-style research row in `index.html`.
  Topic links point to sections of `/slam/`. Articles, labs and slides keep
  their original paths, including the Visual SLAM and Graph SLAM notes.
  The Princeton lectures have individual anchors and links to the instructor’s
  slides on `/slam/lectures/`. The December 2026 [print collection](slam/presentations-2026-12.pdf)
  contains a linked directory followed by all 333 slides, with bookmarks and live
  links for 48 experiments. The 12 decks also print independently in Chrome.
  The shared authoring helper accepts `{printSlides:true}` to load the same
  print adapter as the radar deck without inheriting it from a template.
- SLAM thumbnails in `assets/home/slam/` are 640 px WebP previews of the linked
  figures and browser demos. The lecture preview comes from the
  [Lecture 13 video thumbnail](https://i.ytimg.com/vi/3r22OMZiQ4Y/maxresdefault.jpg).
  The radio map and LiDAR-GS-SLAM rows use the original lightweight
  `mpc-route-scene.webp` and `primitive-hero.svg` figures directly.
- Every Bento deck links `assets/deck-theme.css` (shared fonts, panel shadow, presentation frame) through `withAuthoring`; see [the authoring guide](authoring/README.md).
- Companion mappings and appendix layouts live in `assets/deck-extensions.mjs`.
  Run `node scripts/install-deck-extensions.mjs` after editing a static deck.
  The BP vs PMBM builder and the Density Fusion source apply the helper directly.
- `/sales/` is the static English second-hand sale catalog.
- `/books/` is **Books & Podcast** under **Life**, with books and a section for podcast episodes and reflections. Keep the supplied order and leave missing summaries blank; cover sources are recorded in `books/README.md`.
- `/handover/` is the target-handover project page with paper, repository, and result animation links.
- `/vslam/` fits a camera pose with supplied identities and a known revisit. The graph notebook compares bearing-only bundle adjustment with four and six fixed coordinates.
- `/bp-vs-pmbm/` is an interactive side-by-side comparison of belief propagation and PMBM data association for multi-target tracking.
- `/eo-mtt/` is an interactive note on partition uncertainty in extended-object multi-target tracking.
- `/frame-registration-slides/` is the 21-slide interactive Bento deck for rigid frame registration, with live RANSAC, ICP, and NDT labs. It is generated by `frame-registration-slides/build-bento.mjs` in the shared slide system used by `/radar-slam/`.
- `/target-handover-slides/` is the interactive Bento slide deck for point-target handover, with a decision-rule lab using the Figure 3 trajectories, links to the IEEE paper, and the project page as an extension.
- `/et-handover/` is the public Extended-Target Handover presentation, with 27 slides,
  two live demos, a [centralized 3D replay](et-handover/centralized-3d.html) on the cover and slide 17,
  the seven-station centralized posterior fusion animation,
  and links to its supporting presentations and GrBP derivation.
  Legacy `/eo-handover-slides/` URLs redirect here.
- `/eo-derivation/` and `/eo-derivation-slides/` contain the public joint-PDF and GrBP
  derivations, their 50-slide companion, source figures, and PDF. Links in the
  handover presentation and derivations navigate in the current tab.
- `/bp-vs-pmbm-slides/` is the interactive Bento slide deck for normalized data association, with live shared-weight, BP, and joint-hypothesis labs.
- `/eo-mtt-slides/` is the interactive Bento slide deck for extended-object partition uncertainty, with live candidate-partition, hypothesis-management, and inference labs.
- `/mpc-detection-to-bounce-count-slides/` traces path geometry and fits a trajectory with two wall offsets under known orientation, clock, normals and path associations.
- `/radio-cramer-rao-slides/` compares delay and angle bounds under analog sweeps and orthogonal reference training. The analog calculator distinguishes fixed energy from fixed power.
- `/diffuse-multipath/` follows a selected wall patch into the angle–delay spectrum.
- `/slam-slides/` connects the autonomy architecture and factor graphs with an anchored three-pose example.
- `/grassmannian-slides/` and `/grassmannian/` cover subspace geometry and line and plane association.
- `/isam-mh-isam/` covers incremental smoothing and management of competing association histories.
- `/jvs-slam/` contrasts the full joint posterior with a fixed-map translation example with two matches and clutter.
- `/radarsplat/` shows beam integration, range leakage and a one-beam fitting example.
- `/gaussian-splatting/` includes a seeded additive image fitter and a separate planar range-scan mapper. Use Reset and +1 s to compare scan alignment with odometry on the same simulated route.
- `/splat-loam/` is an interactive Bento walkthrough of Giacomini et al., *Splat-LOAM: Gaussian Splatting LiDAR Odometry and Mapping* (ICCV 2025), with spherical-rendering and registration laboratories. It is listed under SLAM. The synthetic browser experiments explain selected mechanisms and do not reproduce the authors' CUDA implementation or benchmark results. Build instructions and numerical checks are in `splat-loam/README.md`.
- `/lidar-gs-slam/` is a 28-slide paper walkthrough of *Real-Time LiDAR Gaussian Splatting SLAM via Geometry-Aware Covariance Coupling* (ECCV 2026), with live covariance, registration, and map-management labs, expanded reading notes, and source-specific benchmark comparisons. The browser labs use synthetic teaching models. Build and numerical verification instructions are in `lidar-gs-slam/README.md`.
- `/3dgs/` is an interactive explainer of the original 3D Gaussian Splatting paper, followed by bridges to visual Gaussian-splatting SLAM and unknown-UE radio multipath optimization.
- `/splatting-graph-slam/` fits a horizontal image shift using RGB derivatives and computes marginal uncertainty in a separate scalar graph. Run `node --test tests/slam-splatting.test.mjs` for both these models and the repeated-wall checks in `/3dgs/`.
- `/differentiable-ray-tracing/` is an interactive explanation of forward ray simulation, smooth path derivatives, visibility discontinuities, and optimization through a renderer.
- `/graph-slam/` is a Jupyter-notebook-style walkthrough of graph SLAM, incremental smoothing with iSAM/iSAM2, bundle adjustment, and structure from motion. Its numbered numerical cells were executed; the printed outputs and figures in `graph-slam/assets/` are reproducible results, while external-library cells are marked as reference snippets.
- `/cir-to-taps/` is an interactive communication-basics lab showing how continuous-delay channel paths become discrete complex channel taps, plus a status-labeled, field-level inventory of the radio-SLAM experiment data and its estimator boundary.
- `/variational-inference/` is a 15-slide interactive Bento deck on ELBOs, mean-field inference, coordinate ascent, and stochastic gradients, with a deterministic step-by-step EM experiment.
- `/advanced-state-representations/` is a 43-slide interactive Bento deck on manifold-valued states, Lie-group optimization, splines, and sparse continuous-time Gaussian processes, with seven deterministic live labs.
## Edit sale items

Update `sales/data/items.js`. The data is grouped by seller:

- `status`: `available`, `reserved`, or `sold`
- `images`: one or more image URLs
- `price`: display text, so currencies can be written exactly as needed

The Feishu link provided by the user is stored in `sourceDocument`, but it was not readable without Feishu login from this environment.

- `/radar-slam/` is a 33-slide Bento presentation with seven inline labs covering range, CFAR, coordinate frames, Doppler velocity, ICP, and pose-graph correction. Build and QA commands are in `radar-slam/README.md`.
