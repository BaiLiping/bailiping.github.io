# See how samplers think — Bento presentation

`index.html` is generated from `bento-deck.mjs` with the site's shared Bento
runtime in `../kalman-filter-derivations/index.html`, the same pipeline and
slide system as `/radar-slam/` and `/frame-registration-slides/`. Do not edit
the generated slide JSON by hand. This deck replaced the earlier single-page
Sampling Playground at the same URL (24 Sep 2026).

```sh
node sampling-playground/build-bento.mjs
node --test tests/sampling-playground.test.cjs
python3 tests/sampling-playground-browser.py   # needs Playwright; PW_CHANNEL=chrome uses installed Chrome
python3 ~/.codex/skills/build-interactive-slides/scripts/audit_bento.py --strict sampling-playground/index.html
```

27 slides: cover, contents, three framing slides, seven intro → live lab pairs
(`gibbs`, `mh`, `hmc`, `slice`, `rejection`, `importance`, `smc`), a Gibbs-as-MH
derivation, a measured chain scorecard, comparison, chooser, diagnostics,
connections, takeaways and references. Stable hashes such as `#hmc` open the
introduction; the next slide (`#hmc-live`) mounts the lab. The contents slide,
cover counts and page numbers are derived from the slide list at build time.

- `model.js`: every sampler, seeded. The live lab, the deck build and the tests
  all run this file, so every number on a slide (acceptance, ESS, envelope
  constant, weight ESS, particle-filter errors) is computed, not typed.
- `live/`: the dependency-free lab (`?demo=gibbs|mh|hmc|slice|rejection|importance|smc`,
  `&embed=region` inside the deck). Colours follow the site palette; the theme
  block is `body[data-interactive-slides="sampling"]` in
  `../assets/interactive-slide-system.css`.
- `fallback/*.png`: each lab's deterministic initial state, shown under the live
  frame and in print. Regenerate after changing the lab (then quantize to 128 colours):
  `"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless
  --force-device-scale-factor=2 --window-size=1136,475
  --screenshot=sampling-playground/fallback/gibbs.png
  "http://localhost:8000/sampling-playground/live/?demo=gibbs&embed=region"`.
- The shared print adapter renders a page for each slide with the saved initial experiment.

## Reproducible experiments

**Reset** rewinds the current seed and settings. **Defaults** restores the initial seed, settings and progress. Changing a parameter repeats the experiment to the same point. Use **Show 120 moves** or **Finish to 60** for a full run. The two independent samplers can add 1,000 draws at a time.

- The four chain labs report mean squared Euclidean jump distance, including zero movement for a rejection. The scorecard separately estimates the effective sample size for the first coordinate using 20,000 retained moves. It counts calls to densities, gradients and conditional samplers separately from elapsed time.
- The slice sampler uses Neal’s random split of a 20-width expansion budget. Shrinkage retries count towards work.
- Rejection with slack below one draws from a density proportional to the minimum of the target and the envelope. The dashed green curve and expected acceptance use numerical integration of that clipped mass.
- The importance lab computes the second moment of the weights by integrating each Gaussian product divided by the proposal. Weight ESS measures concentration. The uncertainty of the weighted mean depends on the function being estimated.
- The particle filter displays pre-resampling ESS and the root mean squared difference from the exact Kalman mean. The world seed stays fixed when filter settings change.
