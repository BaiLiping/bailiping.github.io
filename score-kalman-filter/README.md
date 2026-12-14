# The Score Kalman Filter

[Presentation](https://bailiping.com/score-kalman-filter/) · [Reading notes](https://bailiping.com/score-kalman-filter/study.html) · [Experiments](https://bailiping.com/score-kalman-filter/live/)

This 48-slide Bento lesson follows [Iwasaki, Bloch, Lee and Ghaffari, arXiv:2605.16644v2](https://arxiv.org/html/2605.16644v2). The first 24 slides teach the idea using two possible positions and a sequence of eight observations. The rest cover the derivations, evidence, and limits of finite moment recovery.

## Interactive route

Each link opens an introduction. Advance once to use the controls.

| Introduction | What to try |
| --- | --- |
| [Two doors](https://bailiping.com/score-kalman-filter/#/two-doors) | Compare probability near the mean for two densities with equal mean and variance. |
| [Score](https://bailiping.com/score-kalman-filter/#/score) | Drag a probe across the peaks and multiply density heights by five. |
| [Balance](https://bailiping.com/score-kalman-filter/#/gaussian-numbers) | Change the noise to move the zero of the posterior Gaussian score. |
| [Fit](https://bailiping.com/score-kalman-filter/#/quartic-matrix) | Compare quadratic and quartic fits to the same input moments. |
| [Closure](https://bailiping.com/score-kalman-filter/#/quartic-closure) | Recover withheld seventh and eighth moments and change the tilt. |
| [Update](https://bailiping.com/score-kalman-filter/#/scalar-update) | Move the reading from one door to the other. |
| [Recovery](https://bailiping.com/score-kalman-filter/#/posterior-recovery) | Compare the Gaussian solution against the truncated system in Appendix D. |
| [Track](https://bailiping.com/score-kalman-filter/#/algorithm) | Follow prediction, fit, measurement, and recovery. Remove the reading at scan four. |

The quartic examples use numerical integration to supply reference moments, normalized plots and interval probabilities. The linear score fit, two missing moments and likelihood coefficient update use algebra. The tracking example uses a scalar quadratic drift, constant diffusion, a cubic energy, four moments, and one likelihood addition per observed scan. It uses centered moment equations and Stein test powers zero through three for recovery. The [authors’ companion](https://arxiv.org/src/2605.16644v2/anc/score-kalman-filter-companion.zip) uses a different directional test set. Appendix E distinguishes the single-addition method from the historical Table A1 results.

## Edit, build and test

Edit `bento-deck.mjs` for the lesson and `figures.mjs` for the static diagrams. The experiments share labels in `live/labs.mjs`, numerical functions in `live/model.mjs`, `live/experiments.mjs` and `live/track.mjs`, SVG rendering in `live/plots.mjs`, and controls in `live/app.js`. The build inlines these modules in `live/template.html.in` for sandboxed frames on a simple static server. Keep each module’s top-level names distinct.

From the website root run

```sh
node score-kalman-filter/build.mjs
node --test tests/score-kalman-filter.test.mjs
python3 scripts/build-search-index.py --check
python3 -m http.server 8765 --bind 127.0.0.1
```

Open `http://127.0.0.1:8765/score-kalman-filter/`. Test each lab directly with `live/?lab=probe` or `live/?demo=probe`, substituting the keys from `live/labs.mjs`. To refresh fallback PNGs after a visual change, capture each `live/?lab=<key>&embed=region` at 1136 × 475 CSS pixels and device scale 2 after `html[data-ready=true]` and `document.fonts.ready`. Save as `fallback/<key>.png`. The builder checks links, geometry, intro adjacency and assets and preserves local authoring changes.

## Attribution

`figures/se2-density-paper.png` reproduces Figure 1 without modification from [the first version of the paper](https://arxiv.org/html/2605.16644v1#S7.F1), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Source image](https://arxiv.org/html/2605.16644v1/fig_se2_prediction.png). Selected Table A1 entries and Appendix E values are attributed in the slides. Native Bento and bundled dependency licenses remain in the generated page.
