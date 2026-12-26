# Radio Measurements → Radio Map

Public presentation: <https://bailiping.com/mpc-detection-to-bounce-count-slides/>.
The homepage links to it under **SLAM**.

The 16-slide presentation includes five introductory slides paired with live
labs. Two new explanations cover the incidence-point construction and the 3D
wall estimator. The original public slide IDs are preserved.

The wall lab estimates 3D positions and offsets of two vertical, axis-aligned
walls. Clock, attitude, base station, wall normals, bounds and path labels are
given. Each simulated observation measures an unfolded displacement from the
receiver to the image of the transmitter. See [Leitinger et al.](https://arxiv.org/abs/2211.09241)
for image-source geometry. The browser uses its own linear teaching model.
The two perpendicular mirrors commute. The ordered rays still have to intersect
both finite walls in the correct order.

Noise is independent per Cartesian component, with standard deviations of
4 cm for the first position, 13 cm for odometry, 26/32/40 cm for direct,
single- and double-bounce observations and 3 cm for the final revisit.
The solver minimizes the sum of squared standardized residuals, separately
for each axis. The loop factor measures displacement, allowing a nonzero
separation. Toggle it at scan 12 to compare both fits to the same data.
The reference trajectory and walls generate observations and evaluate errors.
The solver reads only the measurements and base station.

`deck.json` is the editable slide document; `live-demos.json` connects its five
interactive slides to the geometry and wall-map demos in `live/`.
`build.mjs` updates the readable JSON blocks in `index.html`, retaining the
bundled Bento runtime. It also rebuilds the incidence-point scripts, CSS, and
static illustration from their model, renderer, and control sources.

From the repository root:

```sh
node mpc-detection-to-bounce-count-slides/build.mjs
node --test mpc-detection-to-bounce-count-slides/tests/*.test.cjs
node mpc-detection-to-bounce-count-slides/tests/geometry-regression.mjs
python3 -m http.server 8767 --bind 127.0.0.1
```

Open <http://127.0.0.1:8767/mpc-detection-to-bounce-count-slides/>.
Arrow keys navigate the deck. Escape returns focus from a demo to the deck;
Page Up and Page Down navigate from inside the demo. Inactive iframes unload,
and slide-native explanations and illustrations remain available for print.

The required demo files and MathJax distribution are included locally.
Shared Bento bridge files live in the repository's `assets/` directory.
The MathJax license is in `assets/vendor/MathJax-LICENSE`.

### Static lab previews

After a change to the embedded view, serve the repository on loopback,
run the [radio preview capture](../mpc-detection-to-bounce-count-slides/tests/capture-radio-fallbacks.mjs),
then rebuild the affected deck. The script captures each radio lab in a
fresh Chrome context using the exact embedded viewport and a 2× pixel ratio.
Set `BAILIPING_PLAYWRIGHT_MODULE` to an external Playwright module if needed.

```sh
RADIO_TEST_URL=http://127.0.0.1:8765 node mpc-detection-to-bounce-count-slides/tests/capture-radio-fallbacks.mjs
```
