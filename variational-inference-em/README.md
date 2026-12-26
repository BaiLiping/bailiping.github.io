# One Bound, Two Algorithms — animated page

Seven interactive demonstrations of the ELBO, variational inference and EM. Published route: `/variational-inference-em/`.

The 26-slide deck on the same material lives in `variational-inference-em-slides/` and is published at `/variational-inference-em-slides/`. Each page links to the other.

## What each demonstration shows

| # | Anchor | Idea | Model |
|---|--------|------|-------|
| 1 | `#identity` | The expected log joint, entropy and KL gap sum to the fixed log evidence. | one observation, four possible causes |
| 2 | `#kl-direction` | Reverse KL can favour one mode. Forward KL matches the target moments. Compare quadrature and sampled gradients. | one Gaussian fitted to a two-bump target |
| 3 | `#mean-field` | The optimal factor variance is 1 − ρ². At zero correlation the fit is exact. | correlated two-dimensional Gaussian |
| 4 | `#em-bound` | the ELBO as a curve over θ that touches the likelihood; the three-line monotonicity proof; a local maximum | narrow signal cluster on a broad background, one unknown centre |
| 5 | `#mixture` | E and M half-steps on a full mixture; hard assignments as a restricted E-step | three Gaussians in the plane, 180 points |
| 6 | `#variational-em` | variational EM climbs the best factorised ELBO, whose peak is not the likelihood's peak | x = w(z₁ + z₂) + noise, all quantities in closed form |
| 7 | `#bayesian` | Compare posterior standard deviations with EM point estimates as the effective count grows. | two-component mixture with unknown means |

All data are synthetic and seeded. In example 2 the half-separation slider places the component means symmetrically at ±a. In example 5 the fitted covariance eigenvalues have a floor of 0.02. Example 7 fits equal mixture weights to deliberately unbalanced data.

## Files

- `index.html` — markup, text and styles. Hand-written; there is no build step.
- `kernel.js` — the mathematics for all seven demonstrations as pure functions with no DOM access. Loaded by the page and by the tests.
- `app.js` — canvas drawing, the animation controller and the controls. It reads the colour tokens from `:root` in `index.html`.
- `tests.mjs` — numerical checks of `kernel.js`.
- `vendor/katex/` — KaTeX 0.16.9 (MIT, licence included), self-hosted so the page makes no third-party requests. Formulas are written as `\( … \)` and `\[ … \]` in `index.html` and rendered when the page loads.

Fonts are the site's self-hosted Source Serif 4 and IBM Plex Mono from `/assets/fonts/`.

## Checking a change

```sh
node variational-inference-em/tests.mjs
python3 -m http.server 8765   # then open http://127.0.0.1:8765/variational-inference-em/
```

The tests cover the ELBO identity, both KL objectives and their gradients against finite differences, monotone descent, the mean-field optimum, exact-EM monotonicity and bound tightness for demonstrations 4 and 5, the closed forms and the likelihood decrease in demonstration 6, and ELBO ascent for the Bayesian mixture.

## Conventions

- Blue is the exact quantity (true posterior, log-likelihood). Orange is the approximation (q, the ELBO). The three chart colours `--exact`, `--approx`, `--alt` and the component colours `--c1`, `--alt`, `--c3` were checked for colour-blind separation; change them as a set.
- Each demonstration plays once when it scrolls into view and pauses when it leaves. With `prefers-reduced-motion` nothing plays automatically and steps apply instantly.
- Iteration indices follow the deck: the E-step at θ⁽ᵗ⁾ produces q⁽ᵗ⁾, and the M-step produces θ⁽ᵗ⁺¹⁾.
- Links stay in the current tab.
