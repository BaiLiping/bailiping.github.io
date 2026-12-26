# Max Entropy Moment Kalman Filter

28 native Bento slides and four browser-local numerical labs for [arXiv:2506.00838v1](https://arxiv.org/html/2506.00838v1). Published under Random Thoughts at /mem-kf/.

## Rebuild

Run `node mem-kf/build.mjs` from the repository root, then `node --test mem-kf/test.mjs`. The build preserves the native Bento runtime in the generated index. On the first build only, it clones the existing advanced-state-representations Bento shell. It also generates study.html, live.html and four model-derived SVG snapshots. The deck shares its portrait reading controls with score-kalman-filter/. Run `PLAYWRIGHT_CHANNEL=chrome node mem-kf/browser.cjs` with Playwright installed for browser checks. Set `MEM_KF_QA_DIR` to choose a scratch directory.

## Numerical scope

These scalar experiments use their own data and numerical solvers. The solver uses finite trapezoidal quadrature, scaled Legendre features, a log-partition dual, covariance Hessian, and damped Newton with line search. Independent polynomial moment propagation is exact relative to supplied moments. All reference curves are numerical. Grid modes use density height. Global optimality certificates require a separate SDP solver. The quartic sensor regenerates a deterministic sequence for each spacing. The filtering demo uses seeded Gaussian noise.

## Checks to try

- Reconstruction at default spacing and weights. Switching from order 2 to 4 reduces forward KL from 0.496 to 0.061 nats.
- Prediction at order 4. A linear transition uses moments through order 4. A nonzero quadratic term needs order 8. The direct reference integrates uniform kernels over grid cells up to 4.5, covering the whole slider range.
- Sensor update at default spacing. Add the second reading to select the peak near 0.59.
- Full filter at step 3. Changing drift from 0 to 0.18 regenerates the data and raises positive-state probability from half to over 99.9%. Changing only order keeps the data fixed.

## Files

- bento-deck.mjs: canonical content, equations, notes, and inline-lab mappings.
- model.mjs: pure numerical functions shared by snapshots, tests, and live controls.
- live.html.in: responsive lab template. The build inlines model.mjs into live.html for scripts-only iframes.
- build.mjs: deterministic output generation and homepage integration.
- test.mjs and browser.cjs: numerical, layout, and integration checks.

Source attribution is included on every slide and in the study companion. The retained Bento runtime keeps its existing license notices.
