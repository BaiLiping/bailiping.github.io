# Ticket Price Monitor

Public page: https://bailiping.com/tools/ticket-price-monitor/

This monitor records the United U.S. website's cash round-trip total for one
adult in **Basic Economy**, including taxes and mandatory fees and excluding
optional seats, baggage, upgrades, miles, and member-only discounts. The fixed
comparison currency is **USD**. The initial verified quote is $787.89 on
December 8, 2026 ($615.10 base fare plus $172.79 taxes and fees).

## Schedule and scope

The automatic twice-daily check is described in the next section. In addition,
a macOS login agent on the user's computer checks United's own checkout at
**04:00 Europe/Stockholm** (configured on that computer, not in this repo).
It retries at **10:00** and **16:00** if the day's result is missing, blocked
or incomplete. Safari needs an online Mac with the user's desktop unlocked.
When the Mac is asleep or locked at a scheduled time, the check stays due.
The agent checks desktop availability every 15 minutes and starts the search
on the first available wake-up. A desktop lock during the search also leaves
the check due. It runs
`node tools/ticket-price-monitor/check-data.mjs --due` against current `main`.
A verified fare or a completed United search confirming the fare is unavailable
finishes the day's check. December 8 is the initial manual check.
The last scheduled date is **February 19, 2027**, before the outbound
06:00 departure from Gothenburg. Do not fetch a new price at or after
`2027-02-19T05:00:00Z`. Keep the page and history available afterward.

### Automatic check every 12 hours (GitHub Actions)

[Ticket price check (every 12 hours)](../../.github/workflows/ticket-price-api.yml)
runs on GitHub Actions at **07:17 and 19:17 Europe/Stockholm**. It works while
the Mac is off. At 08:17 and 20:17 the workflow retries a missing, empty or
failed check. A successful listing closes that half-day slot. The schedule
allows two attempts per slot and stops at departure. A manual **Run workflow**
performs a fresh check within the monitoring window.

1. `google-flights-lookup.py` builds a link to the public Google Flights
   booking options for all six operating flights with the pinned `flights`
   package. Playwright opens it in a fresh Chrome session without either API
   key. It expands the flight details and fare lists and never proceeds to
   checkout. Google may list a cheaper offer for sale in Sweden in USD.
2. [The ticket reviewer](../../scripts/review_ticket.py) checks the airport
   pairs, flight numbers, local dates including the overnight connection,
   Economy cabin, and required taxes and fees for one adult. It requires a
   single U.S. United Basic Economy option whose displayed amount agrees with
   its booking label. It discards route headlines, other markets and extras.
3. The reviewer uses the same [OpenAI client](../../scripts/watch_api.py) and
   encrypted `OPENAI_API_KEY` repository secret as Potential Jobs and Radio
   SLAM Paper Finder. The model sees only the trip type, fee statement, market
   and offer labels with their prices. It selects a reference from that list.
   Code reads the amount from the source and rejects a conflicting selection.
   Each eligible check allows one request with `store: false`, no tools, at
   most 120 output tokens and a USD 0.005 estimated text budget. Skipped
   checks and missing listings use no model tokens.
4. `check-api-price.mjs` validates and appends the result to `api-prices.json`.
   A Google Flights listing carries `review: "openai"` when the model agreed
   or `review: "rules"` when the API was unavailable and the independent match
   was unambiguous. Neither raw page text, model output nor credentials enter
   the public report. GitHub Actions publishes the feed and checks the live
   timestamp. A failed check leaves earlier prices intact.

The optional `SERPAPI_KEY` secret selects the separate SerpApi lookup, with
a monthly allowance of 240 searches. No additional key is required for the
default workflow.

`api-prices.json` (schema version 3) holds `schedule`, `last_run` and `checks`,
one row per attempt: `date`, `slot` (`morning` or `evening`, Stockholm time),
`checked_at`, `status` (`listed`, `no_match`, `error`), `price` (only when
listed), `searches` and `provider` (`google_flights`, `serpapi` or
`united_search`). A `united_search` row is a price read by hand from United's
search results: the round-trip Basic Economy price United shows for the tracked
outbound, which pairs it with United's cheapest return. It appears on the chart
but is not an automatic check, so it never counts toward or hides one.

The page shows only the price over time: the latest price and its change, one
chart combining the automatic prices and the verified United checkout totals,
the time of the latest price and next check, and a warning when the last
automatic check failed or is overdue.

The monitor's fixed flights are:

| Local departure date | Flight | Route | Reference departure → arrival |
| --- | --- | --- | --- |
| 2027-02-19 | UA 9446 (LH 2433) | GOT → MUC | 06:00 → 07:50 |
| 2027-02-19 | UA 195 | MUC → SFO | 11:50 → 14:50 |
| 2027-02-19 | UA 1639 | SFO → RNO | 16:25 → 17:33 |
| 2027-03-05 | UA 2279 | RNO → SFO | 14:11 → 15:35 |
| 2027-03-05 | UA 926 | SFO → FRA | 18:45 → 14:55 on March 6 |
| 2027-03-06 | UA 9530 (LH 818) | FRA → GOT | 16:15 → 17:55 |

The local collector uses native Computer Use to open United in its own Safari
tab. It checks the public U.S. booking flow without entering traveler details.
Select both directions on United before reading the final round-trip total.
Check all flight numbers, segment airport pairs, local flight dates, passenger
count, and the Basic Economy brand. A flight's timetable may change while its
identity remains the same. Record any such timing change explicitly in the note.
The K/L booking classes in the supplied reference itinerary can change with
availability and do **not** prevent a price from being comparable. Aircraft
type may change as well. A different flight, date, route, fare brand, passenger
count, or currency does not enter this price series.

Do not treat search-result snippets, route-level starting fares, outbound-only
prices, or fares from another seller as an exact verified quote. If the site
cannot be reached or the comparison cannot be verified, record a failed or
unavailable check. Do not bypass login, access challenges, or paywalls. No
booking, purchase, or traveler-data entry is authorized by this monitor.

## Persistent data

`data.json` holds the itinerary and United checkout journal. The local checker
writes only this file. GitHub Actions writes only `api-prices.json`. The public
page loads both files and labels each observation with its source.
Read the latest remote file before updating, preserve all observations, and
publish with an optimistic-concurrency check against the latest branch or blob.
Re-read and merge observations if another update occurs concurrently.

## Daily recording script

The scheduled task first checks the live United booking page and saves one
verified observation or an explicit failed-check record to a temporary JSON
file. It then runs `record-price.mjs` to append that record to the persistent
journal. The script validates and records data. It does not collect fares or
create a second schedule. The static public webpage reads the saved journal
and redraws its plot when opened.

From the repository root, after obtaining the genuine live observation:

```sh
node tools/ticket-price-monitor/record-price.mjs --input /tmp/united-observation.json --dry-run
node tools/ticket-price-monitor/record-price.mjs --input /tmp/united-observation.json
node tools/ticket-price-monitor/check-data.mjs
```

Standard input is also supported:

```sh
node tools/ticket-price-monitor/record-price.mjs --input - < /tmp/united-observation.json
```

The input is one observation object using only the fields listed below. Supply
the actual `checked_at` timestamp from the live check. The recorder never changes
an old input's timestamp to make it look current, and rejects timestamps more
than five minutes ahead of its clock. No historical prices are inferred or
backfilled. A `--data /path/to/data.json` option selects an existing alternate
journal for testing. Tests use temporary copies and never modify the live data.

The recorder returns a JSON result whose `action` is `recorded`, `unchanged`, or
`dry_run`. An identical retry is a no-op, even when the same timestamp uses an
equivalent timezone offset. A conflicting record for the same instant is
rejected. Existing metadata and observations remain unchanged. The command
rejects whole-journal replacement payloads and undocumented input fields, so a
raw browser response cannot accidentally be saved as an observation.

Concurrent recorder processes share a local lock, re-read the latest journal
under that lock, and replace the completed file atomically. The script waits up
to five seconds for another writer, then fails without overwriting it. It also
refuses an observed file change by another editor. `--expect-sha256 HASH` can
require that the local file match the fetched snapshot. A lock left by an
interrupted process is never reclaimed automatically. Confirm that no writer is
running and re-read the current journal before removing a stale `.lock` file.

After the script succeeds, the scheduled task publishes the updated `data.json`
using the latest GitHub blob SHA and verifies that the check appears on the
public site. If deployment is still pending, a later wake-up checks again.
An observation pending publication stays on disk with its original timestamp. A local
file lock does not replace this remote concurrency check. On a remote conflict,
fetch the newest journal and run the same observation through the recorder
again. The timestamp makes that retry idempotent and preserves newer history.

## Observation format

The top-level fields `criteria`, `monitoring`, and `itinerary` define this
monitor and should be preserved. Append a single check to `observations`:

| Field | Meaning |
| --- | --- |
| `date` | `YYYY-MM-DD` of the check in **Europe/Stockholm**, not the UTC date |
| `checked_at` | Exact ISO 8601 timestamp with `Z` or an explicit timezone offset |
| `status` | `available`, `blocked`, `unavailable`, or `error` |
| `price` | Positive numeric USD total only for `available`, otherwise `null` |
| `base_fare`, `taxes_and_fees` | Optional verified breakdown, which must add to `price`. Omit or set to `null` for nonquotes |
| `currency` | `USD` |
| `fare_brand` | `Basic Economy` |
| `passengers` | `1` |
| `exact_itinerary` | Boolean. Set `true` only after verifying all six segments and the comparison conditions |
| `booking_classes` | Optional six single-letter buckets in flight order |
| `source_url` | Stable, public United search or homepage URL |
| `note` | Plain-language evidence, access limitation, or availability explanation |

Status meanings:

- `available`: the full exact round-trip Basic Economy total is verified.
- `blocked`: an access challenge, login wall, or blocked page prevented checking.
- `unavailable`: the site worked, but the exact itinerary or Basic Economy product
  was not offered in completed live search results.
- `error`: a technical failure or incomplete quote prevented a reliable result.

Never store personal account names, MileagePlus numbers, passenger information,
booking/cart identifiers, confirmation codes, authentication tokens, cookies, or
session-specific URLs. Prefer `criteria.source_url`, which contains only the
public search parameters, or `https://www.united.com/en/us`.

Preserve earlier successful checks if a retry fails. A later retry can append a
second observation with a distinct `checked_at` timestamp. The chart combines listings and checkout totals in observation order. A gap
longer than 30 hours breaks the line. Missing prices never become zeros or
copies of an earlier quote. A Google Flights listing is an advertised price.
The United checkout can differ because of rounding or a change in availability.

## Validation and publication

Run the focused checks from the repository root before publishing:

```sh
node --check tools/ticket-price-monitor/monitor.mjs
node --check tools/ticket-price-monitor/record-price.mjs
node tools/ticket-price-monitor/check-data.mjs
node --test tools/ticket-price-monitor/*.test.mjs
python3 -B -m unittest discover -s tests -p 'test_ticket_fare.py'
```

The validator rejects wrong comparison settings, invalid dates, dates that are
not the Stockholm date of the timestamp, duplicate timestamps, post-departure
checks, nonquote prices, inconsistent fare breakdowns, and unsafe source URLs.
The focused tests verify gaps, failed retries, comparison filtering, calendar
axes, the initial quote, CSV escaping, concurrent appends, idempotency,
conflicting retries, lock ownership, unchanged prior history, dry runs, strict
timestamps, and CLI input. They run without network access and keep synthetic
fixtures in temporary test journals.

The Tools link is sourced from the Tools section in root `index.html` and
generated into `tools/index.html`. For navigation or metadata changes, use the
existing repository generators after staging the new page:

```sh
python3 scripts/build-category-pages.py
python3 scripts/build-category-pages.py --check
python3 scripts/build-search-index.py
python3 scripts/build-search-index.py --check
```

Routine data-only updates do not need to regenerate discovery metadata. After
publishing, verify that the public `data.json` contains the new observation and
the page displays it. Report the checked price/change or the failure reason,
and link the monitor page. Do not claim that a fare was checked or an update was
published unless that outcome was observed.
