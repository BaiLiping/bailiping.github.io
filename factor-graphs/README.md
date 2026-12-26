# Factor graphs and the sum-product algorithm

[Open the presentation](https://bailiping.com/factor-graphs/) or [read the worked calculations](https://bailiping.com/factor-graphs/study.html). The 20 slides follow Example 1, equations (1)–(6) and Figure 7 in [Kschischang, Frey and Loeliger (2001)](https://doi.org/10.1109/18.910572). The lamp story, binary states and all weights are teaching choices.

## Presenting the example

Use the arrow keys between slides. Each lab follows its introduction and opens at step 1 with the default weights. In a lab, Next step advances the calculation, Page Up and Page Down change slides, and Escape returns keyboard focus to the deck.

| Slide | Direct route for testing | What to try |
| --- | --- | --- |
| 4 | `live/?demo=lamp` | Sum the two rows of seven snapshots. A known sensor reading restricts the isolated table to one column. |
| 10 | `live/?demo=factor` | Fix the lamp state and add the four switch products. At XOR agreement 0.5 both entries equal 0.5. |
| 12 | `live/?demo=combine` | At step 4 switch from Joint weights to Conditional rows. At step 5 inspect all 32 weights under either model. |
| 15 | `live/?demo=schedule` | Play the five rounds or inspect each arrow. Select a variable to see the inputs it has received and when its marginal becomes exact. |

The full tree uses unknown readings. Rows in the sensor tables index the lamp, and columns index the corresponding sensor. These weights need no row normalization. Their row sums are the two sensor messages. With the default weights, the lamp totals are 5.664 and 7.920, giving an on probability of 7.920 / 13.584, about 58.3%. The 0.528 entry from the switch branch is only one of the three inputs. In the alternate model each row is divided by its sum. Both unknown sensors now send [1, 1], so the probability is 52.8%. This changes the joint model.

## Source and verification

- `deck.mjs` owns the Bento objects, chapter links, speaker notes and four live pairs. `build.mjs` preserves the shared runtime, applies saved authoring edits and generates both HTML pages.
- The slide, lab and reading views use the site’s local MathJax 3.2.2 distribution.
- `model.js` computes factor values, the five parallel rounds, partial beliefs and direct enumeration. `graph.js` shares the tree layout between slides, labs and reading notes.
- `live/app.js` manages controls. `live/examples.js` and `live/schedule.js` render the calculations. The four PNG fallbacks show the initial embedded views at 1136 × 475 CSS pixels and double density. They also appear in print.
- `test.cjs` checks every directed message against its own subtree, tests randomized and boundary weights, and independently verifies all 32 default configurations with integer arithmetic.

From the site root run `node factor-graphs/build.mjs` and `node --test factor-graphs/test.cjs`. Serve the root with `python3 -m http.server 8793 --bind 127.0.0.1`. Run `node factor-graphs/browser-test.cjs` with Playwright available on `NODE_PATH`. Optional environment variables are `BP_CHROMIUM` for the browser executable, `BP_BASE_URL` for the deck URL including the trailing slash and `BP_QA_DIR` for output outside the checkout.

To refresh a fallback after changing a lab, open its direct route with `&embed=region` in Chromium at the dimensions above, wait for MathJax to finish and capture the viewport as `fallback/<demo>.png`. Rebuild and run the visual checks. The paper is linked at its source and is not included in the repository.
