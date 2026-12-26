# Variational inference

The public URL serves a 15-slide interactive Bento presentation on variational inference.

- Edit `bento-deck.mjs` for slide content, notes, order, and the inline-live mapping.
- Edit `live/model.js` for the pure Gaussian-mixture EM model and `live/app.js` for controls and rendering.
- Run `node variational-inference/build-bento.mjs` from the repository root to regenerate `index.html`.
- Run `node --test variational-inference/test.mjs` to check EM monotonicity, the KL gap, small responsibilities, label order and the seeded example.

The interactive teaching unit is a pair of ordinary slides:

- `em` introduces EM as coordinate ascent on a variational lower bound.
- `em-live` mounts the deterministic Gaussian-mixture experiment automatically.

The direct QA route is `live/`. The embedded region contains no duplicate slide chrome, pauses when hidden, returns keyboard focus to Bento on Escape, and preserves a complete static/print fallback.

## Demonstration

Use **E-step**, then **M-step**. The first step closes the gap at fixed log likelihood. The second keeps the point colours fixed while refitting both means and mixture weights. Change the data separation from 3.2 to 1.2 and repeat. The first E-step leaves 5 and 12 ambiguous observations respectively, using 75% as the probability threshold.

The 48 synthetic observations use a fixed standard deviation of 0.72. The plot records total log likelihood and ELBO in nats after every half-step. **Run ≤ 40 cycles** stops at a maximum parameter change of 1e-7 or reports the iteration cap. Sliders restart the fit. **Reset** restores all defaults.

Capture `live/?demo=em&embed=region` at 1136 × 475 CSS pixels and 2× resolution after MathJax loads to refresh `fallback/em.png`.
