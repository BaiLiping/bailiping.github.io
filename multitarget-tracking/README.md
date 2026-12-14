# Multitarget tracking on nuScenes

The [article](./index.html) and [20-slide Bento deck](./presentation.html) follow the same four questions. The article links directly to the first slide of each chapter. The deck’s Contents slide, portrait navigation and page numbers come from the slide order.

| Chapter | Article | Presentation |
| --- | --- | --- |
| How does a track keep its ID? | [Tracking](./index.html#approach) | [03–05](./presentation.html#question) |
| What does the validation score tell us? | [Results](./index.html#results) | [06–08](./presentation.html#validation) |
| Where do identities break? | [Failure cases](./index.html#analysis) | [09–14](./presentation.html#sequences) |
| When should a track end? | [Trade-offs](./index.html#tuning) | [15–19](./presentation.html#birth) |

Slide 20 links to the figures, source code and experiment records. The website retains the original figure numbers, captions and section anchors.

## Rebuild

Run from this directory with Node.js. The builders have no package dependencies.

```sh
node build-page.mjs
node build-deck.mjs
```

Edit shared chapter titles, results parsing, cases and example data in `data.mjs`. Edit the article in `build-page.mjs`, the slides in `deck.mjs` and the viewer in `live/model.mjs`, `live/app.mjs` and `live/index.html`. The two builders regenerate `index.html`, `presentation.html` and the sandbox-compatible `live/app.js`. The deck reuses the licensed Bento shell from `../et-handover/index.html` with its compressed runtime unchanged.

## Evidence

- The [four-frame example](https://github.com/BaiLiping/RFS_Filters/blob/d3385123b78e9f7b09f10db572a28b0ef04fa35b/nuScenes/README.md#try-a-four-sample-scene) uses synthetic detections. GNN-PMB predicts x = 11.8 m at 0.9 s and reports `street_car_1` for all four frames.
- [The archived validation summary](./assets/validation-results.txt) reproduces the final metrics of the October 12, 2022 validation log for 6,019 samples on `v1.0-trainval / val`. The log leaves the detector checkpoint and complete tracker settings unspecified. See the [nuScenes metric definitions](https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/tracking/README.md#evaluation-metrics).
- In a separate tuning experiment the analysis reports a baseline of 0.707. The corresponding lower-birth-rate log confirms 0.690 AMOTA at 0.001. The logs do not establish matched configurations across experiments.
- The [current code](https://github.com/BaiLiping/RFS_Filters) and the [historical implementation](https://github.com/BaiLiping/RFS_Filters/tree/7d7b9bce1846a67c7fe48d9e10236a8b30d7a9c5) have separate links. Paired MHT and TO-PMB examples retain the original method labels. They illustrate individual decisions.
- `assets/figures.json` retains all 73 original entries including repeats. Both builders generate the 2× looping GIFs in `assets/playback/` by changing frame delays and loop metadata only. Both covers use the crossing GIF. Keep original research documents, their identifiers and temporary media URLs out of this project.

## Presentation checks

Use a local HTTP server rooted at the website. Test Contents and the chapter links on desktop and a narrow portrait screen. The viewer on slide 10 should load only after the explanation on slide 9 or a direct link. It replays four recordings without running a tracker. Selecting a sequence starts playback at 2×. Stop shows a still. Escape returns focus to the deck and Page Up or Page Down leaves the viewer. Check that the iframe unloads and that the viewer starts on occlusion when revisited.

Print the presentation from a browser. Expect 20 pages, including the annotated still and an explanation on the viewer page.
