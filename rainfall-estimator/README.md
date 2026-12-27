# Rainfall data API

The [Rainfall Estimator](https://bailiping.com/rainfall-estimator/) reads a public, read-only API. Use HTTP GET without an API key.

| Resource | Contents |
| --- | --- |
| [Latest JSON](https://bailiping.com/rainfall-estimator/api/latest.json) | All eight stations, up to 24 preceding observed hours and 24 forecast hours per station |
| [Stockholm history](https://bailiping.com/rainfall-estimator/api/history/98230.json) | Hourly gauge observations for station 98230. Use each station’s `history_url` for the other stations. |
| [All observations as CSV](https://bailiping.com/rainfall-estimator/api/observations.csv) | One row per station and observed hour, sorted by UTC start time and station ID |

For example, retrieve the Stockholm forecast with its issue time.

```sh
curl -fsS https://bailiping.com/rainfall-estimator/api/latest.json |
  jq '.stations[] | select(.id == 98230) | {name, forecast_issued_utc, forecast}'
```

All intervals are one hour starting at `start_utc`. The current hour begins at `forecast_start_utc` and belongs to the forecast. `generated_at_utc` tracks the latest snapshot change. Check `latest_observation_end_utc`, `forecast_issued_utc` and `unavailable_feeds` on each station for individual source delays. A failed request can leave previously collected values in place. Missing hours are omitted. Zero is a reported dry hour.

[SMHI gauge parameter 7](https://opendata.smhi.se/metobs/resources/data) reports total precipitation in mm, including frozen precipitation as water equivalent. The collector subtracts one hour from the reported end time. Quality G means approved and Y means provisional, aggregated or suspect. Each station archive preserves those flags. The [SMHI SNOW forecast](https://opendata.smhi.se/metfcst/snow1gv1/parameters) uses the nearest grid point. Estimated rain is the mean precipitation multiplied by the liquid fraction. An unknown frozen fraction during a wet hour gives null. Precipitation chance covers all precipitation types. Data from SMHI under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The [hourly workflow](https://github.com/BaiLiping/bailiping.github.io/actions/workflows/rainfall-api.yml) runs at minute 33 UTC. Each run merges the latest day of gauge readings. Once per UTC day it also checks the latest months for delayed data and corrections. Only measurements enter the history. The latest feed replaces forecasts as new issues arrive. If every source fails, the workflow keeps the last successful files. The browser checks SMHI directly when the feed is behind or the user chooses Refresh.

To refresh locally, run these commands from the site root with Node 24. The collector writes only to `rainfall-estimator/api/`.

```sh
node scripts/collect-rainfall.mjs
node --test tests/rainfall*.test.mjs
```

## LTE comparison

The [hourly comparison](https://bailiping.com/rainfall-estimator/#comparison) pairs the [LTE summaries](https://bailiping.com/rainfall-estimator/api/lte.json) with [relative humidity at Göteborg A](https://bailiping.com/rainfall-estimator/api/humidity.json). [SMHI parameter 6](https://opendata-download-metobs.smhi.se/api/version/latest/parameter/6/station/71420/period/latest-day/data.json) measures relative humidity once per hour. Each `start_utc` marks the measurement time and the start of the corresponding LTE interval. For example, the 10:00 UTC observation is paired with the median signal from 10:00 to 11:00 UTC.

The hourly workflow saves `relative_humidity_percent` (0–100) and the SMHI `quality` flag. It checks the latest day each hour and the latest months once per UTC day for corrections. Missing observations leave gaps. An SMHI outage preserves the last successful archive. The rainfall feeds and their timestamp conventions are unchanged.

The LTE feed contains a version, station ID and an array of hours. Each hour includes `start_utc`, an optional `partial` flag while a recording hour is open, and `readings`. Each reading includes the receiver type (`kind`), carrier (`mhz`), contributing sample count (`count`) and hourly medians. A null value means there was no measurement on that path.

| Kind | Measurements |
| --- | --- |
| `c5-auto` | Historical ESP32-C5 scans at automatic gain. Input levels include the full sampled band, with varying tuning and bandwidth. |
| `c5-fixed` | Fixed-gain ESP32-C5 captures. The local receiver checks both LTE carriers roughly every five seconds. Unverified or clipped bursts are excluded. |

The board reports `input_dbfs` relative to the digital receiver's full scale. Where available, `pilot_dbfs` gives reference signal levels on transmit ports 0–3 and `pilot_count` gives the number of usable pilot bursts. Treat automatic and fixed gain as separate series. A signal change can have many causes, including changes in location, gain and multipath.

The workstation publishes hourly summaries after a recording hour closes. Raw samples, per-report times and cell identifiers stay on the workstation. If the receiver is unavailable, the LTE history can have gaps. SMHI updates independently and a delayed humidity reading can match an existing LTE hour later.

The comparison starts with the days that have LTE recordings. The humidity range above the graph covers matched hours in the selected view. Choose **All history** to inspect the full humidity archive. **Download all hours** exports the entire timeline regardless of the visible filters. Multiple carrier rows can share the same humidity reading. Count distinct UTC hours when evaluating weather coverage.

The December 2026 archive includes 180 ESP32 bursts from four hours before automatic collection began. The 48 paired pilot differences on the Radio experiment tab describe variation within a subset of the bursts. They are separate from the hourly power medians.

The comparison opens immediately from the dated data embedded in the page, then requests both archives. If one feed fails, the other can still refresh. With scripts unavailable, the comparison link opens a saved table. The viewer’s system clock does not exclude published archive rows. To refresh the embedded data for a site release, run `node scripts/build-rainfall-comparison.mjs` after updating the two JSON archives. The hourly jobs continue to update the live feeds independently.
