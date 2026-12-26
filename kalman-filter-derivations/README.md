# One Filter, Many Derivations

The [35-slide presentation](https://bailiping.com/kalman-filter-derivations/) has nine interactive experiments. The cover links to a [worked example](https://bailiping.com/kalman-filter-derivations/#tracking) and to the comparison of six viewpoints. The earlier experiments retain their named routes and slide numbers.

## Track a water level through a sensor outage

In the [tracking experiment](https://bailiping.com/kalman-filter-derivations/#tracking-live), choose a step using the slider, the buttons or the chart. The green line shows the filtered mean at each step. The band extends two posterior standard deviations above and below it. Each estimate uses only observations up to that step.

The scalar random walk starts with mean 10 cm and variance 0.64 cm². Process and measurement errors are mutually independent, zero-mean Gaussian variables independent of the initial state. The readings are a fixed synthetic example. Changing Q or R changes the assumed variances in cm² and replays the same readings. The observation schedule is independent of the level.

1. Choose step 1 with the default noise settings. Adding Q = 0.36 gives predicted variance 1. The reading is 12 cm with R = 1. Equal variances give gain 0.5, updated mean 11 cm and variance 0.5.
2. Step from 5 through 8 with the outage on. The last mean carries forward while the variance increases by 0.36 each time. At Q = 0 neither value changes during the gap.
3. At step 9 compare the same 15.2 cm reading with and without the gap. The predicted variance is about 1.887 with the gap and 0.806 without it. The respective gains are 65.4% and 44.6%. The predicted means also differ because the two runs use different data.

The prediction and correction follow [Särkkä, Theorem 4.2](https://users.aalto.fi/~ssarkka/pub/cup_book_online_20131111.pdf#page=77). [Sinopoli et al.](https://web.eng.ucsd.edu/~massimo/Papers_files/Kalman.pdf) study intermittent observations. The example uses a fixed gap for comparison.

## Reading map

The first four groups cover probability, projection, weighted least squares and variational updating. Two further groups explain elimination and numerical representations. The 30 catalogue entries include overlapping derivations and computational techniques.

- Scalar fusion compares equivalent mean formulas for a direct observation.
- Bayes compares a two-component prior and a Gaussian with the same prior mean and variance.
- Projection compares the best affine risk with the risk of conditional expectation. With two-point errors of variances 4 and 1, all four innovations identify the prior error. At equal variances, zero innovation is ambiguous.
- Geometry shows the measurement normal, correction and covariance ellipses.
- Weighted least squares shows a Newton step. The default variance 0.5625 equals the square of the scalar lab’s sensor standard deviation 0.75.
- Variational updating separates the mean and variance terms of the Gaussian KL gap.
- Elimination compares the batch solution, filtering, and Rauch–Tung–Striebel smoothing.
- Numerical forms compare covariance, information, Joseph and QR updates with simulated rounding. Select **Stress case** to compare six-digit rounding at a prior condition number of ten million. The reference is a double-precision covariance calculation.
- Tracking brings prediction and correction together over 14 time steps.

## Editing and verification

Run from the root of the site repository.

```sh
node kalman-filter-derivations/build-bento.mjs
node --test kalman-filter-derivations/tests/*.test.cjs
node kalman-filter-derivations/tests/browser-smoke.cjs
```

The browser checks use Playwright with Chromium. Set PLAYWRIGHT_CHANNEL=chrome to use installed Chrome, KALMAN_QA_DIR to select a scratch directory, and KALMAN_UPDATE_FALLBACKS=1 to refresh the eight print figures when changing the renderers.

- Edit the slides and live mappings in `bento-deck.mjs`, the equation sheets in `math-review.mjs`, the group catalogue and order in `family-guide.mjs`, and the cover and comparison in `visual-polish.mjs`.
- `visual.css` and `deck-ui.js` handle presentation styling, portrait layout, navigation and browser print. `index.html` is generated. The legacy presentation stays separate.
- `live/model.js` holds the scalar, geometry and tracking models. `live/tracking.js` and `live/tracking.css` render the timeline. Use `live/?demo=tracking` for direct testing.
- `live/families.js` and `live/families.html` implement the five group experiments. `live/app.js` hosts the remaining labs and numerical comparison.
- `tests/tracking.test.cjs` independently assembles and solves batch normal equations for every prefix of the time series, checks the zero-process-noise case and verifies the 2D results in information form.
