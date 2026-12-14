# JPDA teaching lab and companion slides

The lab at `/jpda/` and the Bento deck at `/jpda-slides/` share the probability
model in `math.mjs`. Page 4 of `/et-handover/` links to the deck. Its three
experiments run inline, and the Extensions page links to this full lab.

Primary references are the user-provided `55JOE.pdf` (Fortmann, Bar-Shalom and
Scheffe, 1983) and `358CSM.pdf` (Bar-Shalom, Daum and Huang, 2009), already hosted
in `et-handover/papers/`. Source equations and modeling assumptions are identified
in the article and speaker notes. This is a synthetic one-scan example, not a
replication of either paper's experiments.

Run from the repository root:

```sh
node jpda-slides/build.mjs
node --test jpda/math.test.mjs tests/jpda-slides.test.mjs
node et-handover/build.mjs
node et-handover/validate.mjs et-handover/index.html jpda-slides/index.html
python3 -m http.server 8767 --bind 127.0.0.1
```

See the [slide guide](../jpda-slides/README.md) for the Bento template, lab
sources, static fallbacks, navigation checks and numerical assumptions.

Browser checks should cover all four presets, sliders, pointer and keyboard
movement, event selection, desktop and mobile layout, and links to the
handover page and slide deck. Position controls provide an alternative to dragging.
