# Learning Latent Fields in Multiobject Tracking

The [28-slide presentation](https://bailiping.com/latent-field-tracking/) and [reading notes](https://bailiping.com/latent-field-tracking/study.html) follow [Wei, Rao and Meyer, arXiv:2610.38898v1](https://arxiv.org/html/2610.38898v1). The slides connect coherent observations to particle belief propagation, conditional flows and an existence-weighted learning objective. The reported results come from Tables I–III and supplementary Table VII.1. The two interactive examples use synthetic data.

## Live examples

- On slide 8, choose **Apart** to increase separation from 14° to 30°. At the default seed the beam changes from one peak to two. The likelihood uses a known first bearing, both powers and noise variance. Beam power uses the same samples with less information. The diagonal Gaussian model treats channels as independent and gives a flat likelihood for this array.
- On slide 18, choose **Step** to see how a posterior log-power estimate changes the prior median. Reset and run two traversals, then clear **Learn power prior** and repeat. Both filters use the same synthetic data and a fixed log standard deviation of 1.1. The generator uses 0.45. This finite-grid, single-object example omits births, deaths and the paper’s full neural flow. The gray curves and position error metrics use truth for evaluation only.

The direct development routes are `live/?lab=covariance` and `live/?lab=learning`. Inside a lab, Page Up and Page Down navigate the deck, and Escape hands focus back to the slides. The standalone views include equations and assumptions.

## Build and check

Edit `bento-deck.mjs`, `live/model.mjs` and `live/app.mjs`. From the site root run

```sh
node latent-field-tracking/build.mjs
node --test latent-field-tracking/tests/model.test.mjs
python3 -m http.server 8786 --bind 127.0.0.1
# In another terminal, with Playwright available on NODE_PATH
node latent-field-tracking/tests/browser.cjs
```

The build preserves the shared Bento runtime, applies saved authoring changes, and writes `index.html`, `deck.json`, `live-demos.json`, `study.html` and the classic script `live/lab.js`. The latter runs inside a scripts-only iframe. Use `LATENT_BASE_URL` and `LATENT_QA_DIR` to override the browser test server and output directory.

To refresh either PNG in `fallback/`, open its direct route with `&embed=region` in Chromium at 1136 × 475 CSS pixels and double pixel density. Capture the initial screen, rebuild and rerun the browser checks. The print view uses the same images. Regenerate public discovery files from the site root when changing a title or description.
