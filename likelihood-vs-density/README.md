# Likelihood & Density

A separate 25-slide teaching deck in **Random thoughts**, with three deterministic interactive experiments. It uses the site's existing Bento runtime and visual language; it does not replace or modify the multidensity-fusion deck.

Open this presentation through **Bailiping Editor.command** for visual editing.
Run `node likelihood-vs-density/build.mjs` after source changes; the build
preserves `authoring.json`. See [the authoring guide](../authoring/README.md).

## Learning path

- Probability mass versus continuous density; probability is a sum or an area, not generally a density height.
- The central distinction: hold the parameter fixed and vary possible data for a sampling density; hold the observed data fixed and vary candidate parameters for a likelihood.
- Coin-flip table and binomial likelihood, Gaussian sensor gain, likelihood ratios, and parameter-dependent normalizers.
- Prior, likelihood, evidence, and posterior; Beta-binomial updates; MLE, MAP, and the posterior mean.
- Conditional independence, shared-prior density fusion, and partially observed states.
- Technical extensions: parameter reparameterization, Jacobians, non-normalizable likelihoods, and unknown Gaussian variance.

Every mathematical object is labeled by its varying argument. A Gaussian-looking likelihood is not automatically presented as a posterior, a likelihood ratio is not a probability, and a posterior density is distinguished from a point estimate. Assumptions and boundary cases appear in the speaker notes.

## Experiments

1. `live/?demo=coin`: compare a PMF over possible head counts with a likelihood over the coin parameter. Change the parameter, sample size, or observed heads.
2. `live/?demo=gaussian`: compare the sampling density and likelihood for `Y | theta ~ Normal(b theta, sigma^2)`. The former has unit area in the measurement; the latter has area `1/b` in the parameter, for positive gain.
3. `live/?demo=prior`: change a Beta prior while keeping the observed counts fixed. The posterior changes; the likelihood does not.

Use the green comparison button in each experiment. With seven heads in ten flips, changing the candidate from 0.5 to 0.7 raises the probability of the observed count from 0.117 to 0.267. In the Gaussian lab, changing the gain from 1 to 2 halves both the likelihood width and its area. In the prior lab, switching from Beta(1, 1) to Beta(10, 10) moves the posterior mean from 0.667 to 0.567 without moving the likelihood.

Both coin plots share a height scale. The Gaussian panels share a horizontal span and height scale. Each of the three prior-lab plots has its own vertical scale. All plots report actual heights. Gaussian area metrics refer to the full real line; displayed windows omit tails. The finite-range Beta controls use positive integer shape parameters. Examples are deterministic calculations, not empirical calibration studies.

## Files and dependencies

- `bento-deck.mjs`: slide content, notes, primary source links, and three inline-live map entries.
- `build.mjs`: packages the slide document and unchanged shared Bento engine, then applies saved visual edits. `boot.mjs` is the previous browser-build entry point.
- `index.html`: generated presentation, including the shared engine, MathJax, and inline-live styles. The site serves its local MathJax 3.2.2 bundle.
- `fallback/`: initial-state lab screenshots for the editor and static presentation.
- `math.mjs`: numerical kernels without external dependencies.
- `live/template.html.in` and `live/app.mjs` supply the markup and interaction logic. The build inlines the model and app in `live/index.html`, so a script-only iframe can run without cross-origin imports.
- `test.mjs`: mathematical and document-structure regression tests.
- `test-browser.py`: full-checkout HTTP/Bento integration regression.

The website version requires the repository's shared assets. Serve the **repository root**, not this folder in isolation. The Kalman deck supplies the unchanged engine at build time. Named routes such as `#likelihood`, `#bayes`, and `#fusion` are supported. Escape returns focus to the slide. Page Up and Page Down also work from sliders. Browser printing uses the initial state of each experiment.

## Validation

Run from a full checkout:

```sh
node --test likelihood-vs-density/test.mjs
python likelihood-vs-density/test-browser.py
```

The browser test requires Python Playwright and its Chromium installation. `CHROMIUM` can specify a browser executable.

The browser regression serves the repository over HTTP. It visits all 25 slides, waits for rendered equations and frames, tests the comparison buttons and reset, then exercises the direct labs on desktop and phone. Set `LIKELIHOOD_QA_DIR` to choose where to write its screenshots.

## Sources

Linked on slides and in notes: Chris Piech's Stanford probability course (continuous distributions, maximum likelihood, and MAP); the Stan User's Guide (change of variables); Wu et al., *Bayesian Data Fusion With Shared Priors* (2024). Numerical examples and algebraic walkthroughs are original derivations with executable checks.
