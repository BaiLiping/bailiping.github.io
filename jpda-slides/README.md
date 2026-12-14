# Joint probabilistic data association

[The 18-slide lesson](https://bailiping.com/jpda-slides/) uses the site's Bento
runtime and the same two-dimensional inference model as [the full lab](../jpda/).
Each experiment starts automatically when the reader advances from its introduction.

| Introduction | Interactive slide | Experiment |
| --- | --- | --- |
| 3 | [4](https://bailiping.com/jpda-slides/#/s-competition-live) | Drag one return to compare independent PDA with the three JPDA origins. |
| 10 | [11](https://bailiping.com/jpda-slides/#/s-explore-live) | Select one probability to see which of seven joint events contribute. |
| 13 | [14](https://bailiping.com/jpda-slides/#/s-covariance-live) | Compare a horizontal position mixture with its Gaussian approximation. |

## Assumptions and checks

The examples condition on one synthetic scan. The two existing tracks have
independent Gaussian position predictions. Independent Bernoulli detections,
additive Gaussian position noise and homogeneous Poisson clutter give the
parametric event weights. All measurements are eligible. The first experiment’s
dashed contours show one standard deviation of the predicted measurements.
The third experiment integrates out vertical position after association.
Exact enumeration here applies to a single scan under these assumptions.

- [Fortmann, Bar-Shalom and Scheffe (1983), p. 177](../et-handover/papers/55JOE.pdf#page=5)
  gives the Poisson-clutter weights and marginalization in (3.18)–(3.20).
  Footnote 5 explains the large-gate convention.
- [Bar-Shalom, Daum and Huang (2009), pp. 90–93](../et-handover/papers/358CSM.pdf#page=9)
  covers the likelihood ratio, state update and JPDA in (37)–(51).
- [Kropfreiter et al. (2024), Section V](https://arxiv.org/abs/2308.06326)
  discusses track coalescence over repeated observations.

## Build and verify

Run these commands from the site root.

```sh
node jpda-slides/build.mjs
node --test jpda/math.test.mjs tests/jpda-slides.test.mjs
python3 scripts/build-search-index.py --check
python3 -m http.server 8837 --bind 127.0.0.1
```

Edit `deck.mjs` for slide content. The build reuses the Bento template in
`kalman-filter-derivations/` and local MathJax 3.2.2. It applies any saved
`authoring.json` edits through `withAuthoring`. The lab builder combines
`../jpda/math.mjs` and the model, renderer and controls in `live/` into
`live/index.html` so that a scripts-only iframe can run without module requests.

After changing a lab, capture its initial view at 1136 × 475 CSS pixels and
device scale 2, using `/jpda-slides/live/?demo=shared&embed=region`. Repeat with
`events` and `mixture`. Save each as `fallback/<demo>.png` and rebuild. These
snapshots also appear in overview, print and the editor.

Verify every preset and control in the deck, including the two return
position sliders as an alternative to dragging. Page Up and Page Down navigate
from a lab. Escape returns focus to the presentation. On portrait phones,
the slides reflow and the bottom navigation stays available while a lab scrolls.
