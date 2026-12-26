# Message passing for multitarget tracking

The [20-slide presentation](https://bailiping.com/message-passing-tracking/) and [printable worked example](https://bailiping.com/message-passing-tracking/study.html) use one scan to explain Figure 4 and Section IX-A of [Meyer et al. (2018)](https://doi.org/10.1109/JPROC.2018.2789427). Figure 4 is on [printed page 242](https://winslab.lids.mit.edu/wp-content/papercite-data/pdf/meykrowillauhlabrawin-j18.pdf#page=22). The earlier time slice is summarized by its two input beliefs. The current slice retains all four consistency factors and both possible new-target branches.

## Four experiments

| Lab | Direct route | What to try |
| --- | --- | --- |
| One scan | `live/?demo=scan` | Advance through five steps. At Associate, choose Together. Within each track the two reading probabilities become equal. |
| One exchange | `live/?demo=pair` | Trace both claims, a reply, the revised claim and the first belief. The two claims are computed in parallel. |
| Full graph | `live/?demo=schedule` or `live/` | Select a track, measurement and output entry. The 17 default steps include three complete association sweeps. Adjust detection probability or set expected new detections to zero. |
| Exact check | `live/?demo=exact` | Select Compare and a top-row cell. The plot follows BP minus the exact row sum over 12 sweeps. The orange point marks the selected sweep. |

Each experiment opens at the same default scan and has its own controls. The slide before each lab introduces the question. Page Up and Page Down move between slides, and Escape restores slide focus. In portrait scroll mode, presentation notes reflow from the reading view, and each lab keeps its original iframe. The four images in `fallback/` supply the initial lab views for print and overview.

## Model and checks

This finite teaching model uses states `[absent, L, R]` and positions 0 and 1. Absence aggregates the paper’s normalized dummy density. The previous beliefs are `[.1,.8,.1]` and `[.2,.15,.65]`. Survival is .95. Given survival, the track stays in its cell with probability .85. Gaussian measurement noise has standard deviation .35. The readings are .30 and .62, the clutter intensity at each reading is .5, and the new-target location mass is `[.5,.5]`. The plotted curves include predicted state probability and detection probability, so their integrals over the real line are the probabilities of a detection from the respective tracks.

The expected number of newly detected targets is .3, already accounting for detection. Local factors follow (72)–(74) and weights follow (78)–(79). Initialization follows (29) and the [authors’ July 2019 errata, page 1](https://winslab.lids.mit.edu/wp-content/uploads/2019/07/ProcIEEE_MTT_Suppl_Mat.pdf). The divisor is the sum of **every nonmatching choice**, including no detection. Equations (28) and (27) then update the two directions of each sweep. Rescaling each vector sets its nonmatching entries to one.

At the defaults the first claim is about 1.2512. The reply is 0.5876. After three sweeps, the probability of track 1 producing reading 1 is 52.34% under BP and 52.18% by exact enumeration. Track 1 can also produce reading 2 or be present but missed, giving 84.77% BP existence and 85.73% exact existence. For no reading on track 1, BP moves from 26.06% at sweep 1 to 28.79% at sweep 12. Exact enumeration gives 26.89% at every sweep. Results use full precision before display rounding. The reference sums the seven valid assignments in this finite model. Tests additionally sum the full joint distribution over target states and valid assignments.

## Build and validate

Run from the site root with Playwright available through `NODE_PATH`. Set `BP_CHROMIUM` to choose a local Chromium executable. The deck, labs and reading page use the site's local MathJax 3.2.2 distribution.

```sh
node message-passing-tracking/build.mjs
node --test message-passing-tracking/test.cjs
python3 -m http.server 8793 --bind 127.0.0.1
# In another terminal
node message-passing-tracking/browser-test.cjs
```

Edit `deck.mjs` and the model or lab sources, then regenerate `index.html` and `study.html`. If a lab’s initial appearance changes, capture the direct route with `&embed=region` at 1136 × 475 CSS pixels and device scale 2 after MathJax finishes. Save the result to `fallback/<demo>.png` before building.

The browser test checks slides, links, paired experiments, message arithmetic, keyboard and touch navigation, print, portrait reading and standalone routes. Override `TRACKING_BASE_URL` or `TRACKING_QA_DIR` to change its server or screenshot folder.
