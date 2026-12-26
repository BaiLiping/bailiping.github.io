# Grassmannian manifold

Public routes: `/grassmannian-slides/` (presentation), `/grassmannian/` (companion
guide), `/grassmannian/lab.html?lab=association` (the requested paper demo), and
`/grassmannian-slides/grassmannian.pdf` (static slide export).

Audience: visual intuition plus graduate-level mathematics. `deck.mjs` is the
editable source; `build.mjs` preserves the existing site's licensed Bento runtime
without editing its compressed code. It generates the presentation, `deck.json`,
and a separate static print layout. Original SVG illustrations come from
`../grassmannian/figures.mjs`.

Open this deck from the local [visual editor](../authoring/README.md). Saved
changes in `authoring.json` survive rebuilding and are included in the static
print layout and `deck.json`. Regenerate the PDF after changing slide content.

```sh
node grassmannian/figures.mjs
node --test grassmannian/tests/*.test.mjs
node grassmannian-slides/build.mjs
python3 -m http.server 8767 --bind 127.0.0.1
```

Five shared labs: basis invariance, principal angles, geodesic interpolation,
PCA, and affine line/plane data association. Each experiment is a dedicated slide
immediately after its explanation, giving 34 sequential slides. The existing
`bento-inline-live` bridge loads only the active experiment and unloads it when
the slide changes. Page Up / Page Down navigate from a lab; Escape returns focus
to the presentation. On phones, experiment pages fill the viewport, with readable
controls, vertical scrolling, and Previous / Next page buttons. Every slide has a
static illustration and result for print and offline reading.
`print.html` exports at 1280 × 720 CSS pixels per page. Wait for local MathJax
typesetting before generating the PDF and verify its page count against the deck.

The association engine follows Lusk & How, arXiv:2205.08556v1, equations (2)–(5),
(8)–(9), Proposition 1. It evaluates every feasible clique in a tiny synthetic
24-vertex graph, including nonmaximal cliques. This solves the displayed discrete
weighted density objective; it does not implement CLIPPER, feature extraction,
the paper's pose registration, or its KITTI evaluation. Mixed-dimensional
principal-angle norms are used as dissimilarities, not claimed to separate
different-dimensional subspaces. Ground-truth IDs are only used to evaluate the
selected associations. The tests verify this separation and pose invariance.

The real manifold is denoted Gr(k,n) with k first. The handbook reverses those
arguments. Geodesic distance uses the canonical horizontal Frobenius metric;
projector distance includes 1/√2. Complex analogues are discussed but not used in
the numerical laboratories. Numerical source and tests live in `../grassmannian/`.

The builder also emits `../grassmannian/lab-bundle.js` from the four lab
modules. Rebuild after changing them. The deferred script allows the embedded
labs to load on a static host inside an opaque sandbox.

Moving the first source anchor by 2 m slides it along its own infinite line.
The raw embedding of the line is unchanged. The ordered pair descriptor can
change because the origin used to embed its second member has moved.
At the defaults this lowers the density from 6 to 5.572 with all six matches
retained. Principal angles use both projection and residual norms in atan2 to
retain precision near zero.
