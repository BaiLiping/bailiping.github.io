# LiDAR Gaussian Splatting SLAM

A 28-slide native Bento reading of **Real-Time LiDAR Gaussian Splatting SLAM via Geometry-Aware Covariance Coupling**, with three embedded interactive laboratories and expanded reading notes.

- Presentation: <https://bailiping.com/lidar-gs-slam/>
- Reading notes: <https://bailiping.com/lidar-gs-slam/study.html>
- Standalone laboratories: <https://bailiping.com/lidar-gs-slam/live/>

## Sources and version

SeungJun Tak, Yewon Jeon, Jaeik Hwang, Suk Min Hwang, Seongbo Ha and Hyeonwoo Yu. Tak and Jeon contributed equally. ECCV 2026, pp. 620–637.

- Paper: <https://arxiv.org/html/2607.04127v1>
- Published version: <https://doi.org/10.1007/978-3-032-37595-7_34>
- Repository: <https://github.com/Lab-of-AI-and-Robotics/LiDAR-GS-SLAM>
- Inspected source commit: c51abf31e82a4bf628df2965702ab36177d089cd
- Project: <https://lab-of-ai-and-robotics.github.io/GS-SLAM-Family/>

The canonical slide text and speaker notes are in bento-deck.mjs. Each slide carries source references. Paper benchmarks are author-reported and were not reproduced for this presentation. Dataset, units, table context and hardware remain explicit.

## Build

From the site root:

    node lidar-gs-slam/build.mjs
    node --test lidar-gs-slam/tests/model.test.mjs

The builder validates slide bounds, IDs, links, figure paths and live-slide ordering. It reuses the unchanged Bento runtime and license notices from mpc-detection-to-bounce-count-slides/index.html, the site's existing MathJax asset, and scripts/authoring-build.mjs. It writes index.html, deck.json, live-demos.json and study.html.

The shared authoring helper preserves a future authoring.json sidecar. Read and retain that file before rebuilding if it exists. No build input depends on research files outside the committed website.

After staging new HTML pages, update site discovery:

    python3 scripts/build-search-index.py
    python3 scripts/build-search-index.py --check

## Laboratory scope

The demo runs locally in the browser with deterministic synthetic data.

1. **Covariance** estimates a 3×3 empirical covariance and its eigensystem, then illustrates an oriented surface disk. The incidence slider sets an angle relative to the candidate normal. Confidence, initial opacity and initial trackability follow Eqs. (7)–(8) using the release's 50 m range scale, 0.1 cosine cutoff and [0.1, 0.9] opacity interval.
2. **Tracking** performs SE(2) Gauss–Newton updates with fixed correspondences. Compare the paper’s normalized scale ratio, the pinned tracker’s fixed interval and uniform scalar weights on the same measurements.
3. **Budget** illustrates score-driven planar grouping and symmetric splitting with explicit toy thresholds and caps. The mean number of ellipses touching each test point reveals increasing overlap even at unchanged sample coverage.

These models do not reproduce the complete SLAM pipeline, CUDA spherical rasterization, the three-dimensional multi-pass management implementation or paper benchmark performance. The visible lab descriptions identify the simplifications.

## Interpretation details retained

- The 86.78% F-score and 22.15 system FPS headline is Newer College **Quad**, not the four-sequence mean.
- The four-sequence means are 69.51% F-score and 21.24 FPS.
- The map control score and the tracking scale-ratio weight are separate signals.
- The default uses paper Eq. (3). The Code setting applies the fixed interval in the [pinned tracker](https://github.com/Lab-of-AI-and-Robotics/LiDAR-GS-SLAM/blob/c51abf31e82a4bf628df2965702ab36177d089cd/mp_Tracker.py#L520-L526). Both modes use the same synthetic solver.
- Final map storage can fall while peak VRAM rises. The Quad full-management Table 4 result is 5.0 MB of map storage and 4.5 GB peak VRAM, versus 9.6 MB and 2.9 GB for opacity pruning alone.
- Table 1 and the ablation tables use distinct runs. Their Keble ATE values must not be mixed.
- Loop closure applies keyframe-wise rigid map corrections. It does not globally reoptimize every Gaussian.
- The inspected Newer College config enables splitting but disables plane management. Both flags are required to request the full map-management variant.

## Figure attribution

figures/paper-control-score.png reproduces **Figure 3** from the paper:

<https://arxiv.org/html/2607.04127v1/Control_score.png>

figures/paper-budget.png reproduces **Figure 5**:

<https://arxiv.org/html/2607.04127v1/roi8_groupcaps_toplabels_tnr_v47.png>

Both figures are credited to Tak et al. and reproduced unchanged under the paper's [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/). Scaling in the slide preserves the original aspect ratio. The remaining SVG diagrams are original conceptual teaching illustrations, not experimental data.

The embedded Bento runtime retains its existing MIT and third-party notices. Shared fonts and MathJax retain their existing license files.

### Embedded views and print

The deck reuses `../radar-slam/print.js` to print all 28 slides.
The printed examples and reading notes use `figures/lab-*.png`, captured at
the deterministic initial settings. After changing a lab, capture its
`live/?lab=<name>&embed=1` route at 1136 × 475 CSS pixels after the fonts
load. The build checks that each fallback and its frame use the same bounds.
The sandbox includes `allow-same-origin` for local ES-module imports on static
servers that do not send cross-origin headers. This accounts for the strict
audit warning. The slides require no top-navigation permission.
