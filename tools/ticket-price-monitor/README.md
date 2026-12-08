# Ticket Price Monitor

Public page: https://bailiping.com/tools/ticket-price-monitor/

This monitor records the United U.S. website's cash round-trip total for one
adult in **Basic Economy**, including taxes and mandatory fees and excluding
optional seats, baggage, upgrades, miles, and member-only discounts. The fixed
comparison currency is **USD**. The initial verified quote is $787.89 on
December 8, 2026 ($615.10 base fare plus $172.79 taxes and fees).

## Schedule and scope

A ChatGPT scheduled task checks the itinerary daily at approximately **04:00
Europe/Stockholm**, starting December 9, 2026. December 8 is the initial manual
check. The last scheduled date is **February 19, 2027**, before the outbound
06:00 departure from Gothenburg. Do not fetch a new price at or after
`2027-02-19T05:00:00Z`. Keep the page and history available afterward.

The monitor's fixed flights are:

| Local departure date | Flight | Route | Reference departure → arrival |
| --- | --- | --- | --- |
| 2027-02-19 | UA 9446, operated by Lufthansa | GOT → MUC | 06:00 → 07:50 |
| 2027-02-19 | UA 195 | MUC → SFO | 11:50 → 14:50 |
| 2027-02-19 | UA 1639 | SFO → RNO | 16:25 → 17:33 |
| 2027-03-05 | UA 2279 | RNO → SFO | 14:11 → 15:35 |
| 2027-03-05 | UA 926 | SFO → FRA | 18:45 → 14:55 on March 6 |
| 2027-03-06 | UA 9530, operated by Lufthansa | FRA → GOT | 16:15 → 17:55 |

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

`data.json` is the authoritative journal. `index.html` displays the reference
itinerary, `monitor.mjs` loads the journal and draws the chart, and `monitor.css`
supplies local styling. A normal scheduled run updates **only `data.json`**.
Read the latest remote file before updating, preserve all observations, and
publish with an optimistic-concurrency check against the latest branch or blob.
Re-read and merge observations if another update occurs concurrently.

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
second observation with a distinct `checked_at` timestamp. The chart chooses the
last successful comparable quote per Stockholm date, displays all attempts in
the history table, and keeps the last attempt's status separate from the latest
verified fare. Lowest and highest recorded prices include all successful
comparable observations. The change indicator compares the latest two days with
verified quotes. Missing or unsuccessful days break the line. No interpolation,
forward filling, currency conversion, or zero-valued failure prices are used.

## Validation and publication

Run the focused checks from the repository root before publishing:

```sh
node --check tools/ticket-price-monitor/monitor.mjs
node tools/ticket-price-monitor/check-data.mjs
node --test tools/ticket-price-monitor/monitor.test.mjs
```

The validator rejects wrong comparison settings, invalid dates, dates that are
not the Stockholm date of the timestamp, duplicate timestamps, post-departure
checks, nonquote prices, inconsistent fare breakdowns, and unsafe source URLs.
The focused tests verify gaps, failed retries, comparison filtering, calendar
axes, the initial quote, and CSV escaping. They run without network access.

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
