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
