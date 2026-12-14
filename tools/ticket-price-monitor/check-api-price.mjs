#!/usr/bin/env node
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {readFileSync, renameSync, writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {checkedAtMillis, validateData} from './check-data.mjs';

const directory = new URL('./', import.meta.url);
const historyFile = new URL('api-prices.json', directory);
const day = new Intl.DateTimeFormat('en-CA', {timeZone: 'Europe/Stockholm', year: 'numeric', month: '2-digit', day: '2-digit'});
const hour = new Intl.DateTimeFormat('en-GB', {timeZone: 'Europe/Stockholm', hour: '2-digit', hourCycle: 'h23'});
export const MONTHLY_SEARCH_BUDGET = 240;
export const SCHEDULE = {timezone: 'Europe/Stockholm', times_local: ['07:17', '19:17'], retry_after_minutes: 60};
const money = value => Number.isFinite(value) && value > 0 && Number.isSafeInteger(Math.round(value * 100)) &&
  Math.abs(value * 100 - Math.round(value * 100)) < 1e-7;

function number(value) {
  return typeof value === 'string' ? value.toUpperCase().replace(/\s+/g, '').replace(/^([A-Z]{2})0+(?=\d)/, '$1') : '';
}

function sameRoute(segments, expected) {
  return Array.isArray(segments) && segments.length === expected.length && segments.every((segment, i) => {
    const departure = segment?.departure_airport;
    const arrival = segment?.arrival_airport;
    return departure?.id === expected[i].from && arrival?.id === expected[i].to &&
      typeof departure.time === 'string' && /^\d{4}-\d\d-\d\d[ T]\d\d:\d\d$/.test(departure.time) &&
      departure.time.slice(0, 10) === expected[i].departure.slice(0, 10) &&
      typeof arrival.time === 'string' && /^\d{4}-\d\d-\d\d[ T]\d\d:\d\d$/.test(arrival.time) &&
      (!segment.travel_class || segment.travel_class.toLowerCase() === 'economy');
  });
}

function candidates(page, expected, tokenField) {
  if (!Array.isArray(page.best_flights) && !Array.isArray(page.other_flights)) {
    throw new Error('SerpApi returned an unrecognized flight list.');
  }
  const ranked = new Map();
  for (const result of [...(page.best_flights || []), ...(page.other_flights || [])]) {
    const token = result?.[tokenField];
    if (typeof token !== 'string' || !token || !sameRoute(result.flights, expected)) continue;
    // Google may display the operating carrier on a codeshare. Only the final booking option
    // can confirm United's marketing numbers in that case. Timetables help prioritize searches.
    let score = 0;
    for (const [i, segment] of result.flights.entries()) {
      if (number(segment.flight_number) === number(expected[i].flight)) score += 10;
      if (segment.departure_airport.time.replace(' ', 'T') === expected[i].departure.slice(0, 16)) score++;
      if (segment.arrival_airport.time.replace(' ', 'T') === expected[i].arrival.slice(0, 16)) score++;
    }
    ranked.set(token, Math.max(ranked.get(token) ?? 0, score));
  }
  return [...ranked].sort((a, b) => b[1] - a[1]).map(([token]) => token);
}

export function listedPrice(page, itinerary) {
  const legs = page.selected_flights;
  if (!Array.isArray(legs) || legs.length !== 2 || !sameRoute(legs[0]?.flights, itinerary.outbound) ||
      !sameRoute(legs[1]?.flights, itinerary.return)) return null;
  const displayed = legs.flatMap(leg => leg.flights.map(segment => number(segment.flight_number)));
  const expected = [...itinerary.outbound, ...itinerary.return].map(segment => number(segment.flight));
  if (displayed.some((code, i) => code.startsWith('UA') && code !== expected[i])) return null;
  const prices = [];
  for (const option of page.booking_options || []) {
    const offer = option?.together;
    if (option?.separate_tickets || !offer || offer.airline !== true || !/^(?:united|united airlines)$/i.test(offer.book_with?.trim())) continue;
    const brand = String(offer.option_title || '').toLowerCase().replace(/^united(?: airlines)?\s+/, '')
      .replace(/[()]/g, ' ').trim().replace(/\s+/g, ' ');
    if (brand !== 'basic economy' && brand !== 'economy basic') continue;
    if (offer.marketed_as != null && !Array.isArray(offer.marketed_as)) continue;
    const codes = offer.marketed_as?.length ? offer.marketed_as.map(number) : displayed;
    if (codes.length !== expected.length || !codes.every((code, i) => code === expected[i])) continue;
    if (money(offer.price)) prices.push(offer.price);
  }
  return prices.length ? Math.min(...prices) : null;
}

export async function searchFare(itinerary, lookup, {pinnedOnly = false} = {}) {
  const params = {
    engine: 'google_flights', gl: 'us', hl: 'en', currency: 'USD', type: '1', adults: '1', travel_class: '1',
    departure_id: itinerary.origin, arrival_id: itinerary.destination, outbound_date: itinerary.outbound[0].departure.slice(0, 10),
    return_date: itinerary.return[0].departure.slice(0, 10),
  };
  const pin = segments => segments.map(segment => ({flight_number: number(segment.flight),
    departure_id: segment.from, arrival_id: segment.to, date: segment.departure.slice(0, 10)}));
  const selected = {outbound: pin(itinerary.outbound), return: pin(itinerary.return)};
  const pinned = await lookup({...params, selected_flights_json: JSON.stringify(selected)});
  const price = listedPrice(pinned, itinerary);
  if (price !== null || pinnedOnly) return price;

  // A partner-operated flight may be listed under its operating number. Follow one
  // matching round trip and check United's marketed numbers in its booking option.
  const search = {...params, deep_search: 'true', show_hidden: 'true', stops: '3'};
  const [departure_token] = candidates(await lookup(search), itinerary.outbound, 'departure_token');
  if (!departure_token) return null;
  const [booking_token] = candidates(await lookup({...search, departure_token}), itinerary.return, 'booking_token');
  if (!booking_token) return null;
  return listedPrice(await lookup({...params, booking_token}), itinerary);
}

async function requestSearch(params, key) {
  const url = new URL('https://serpapi.com/search.json');
  url.search = new URLSearchParams({...params, no_cache: 'true', api_key: key}).toString();
  let response;
  try {
    response = await fetch(url, {redirect: 'error', signal: AbortSignal.timeout(90000)});
  } catch {
    throw new Error('SerpApi could not be reached.');
  }
  if (!response.ok) throw new Error('SerpApi returned HTTP ' + response.status + '.');
  let page;
  try { page = await response.json(); } catch { throw new Error('SerpApi returned invalid JSON.'); }
  if (page.error && /(?:hasn.t returned any results|no (?:flight )?results (?:found|for this))/i.test(String(page.error))) {
    return {best_flights: [], booking_options: []};
  }
  if (page.error || page.search_metadata?.status !== 'Success') throw new Error('SerpApi could not complete the search.');
  for (const field of ['engine', 'currency', 'gl', 'adults', 'travel_class', 'type', 'outbound_date', 'return_date']) {
    const echoed = page.search_parameters?.[field];
    if (echoed != null && String(echoed).toLowerCase() !== params[field].toLowerCase()) {
      throw new Error('SerpApi returned different search criteria.');
    }
  }
  return page;
}


export const emptyHistory = () => ({schema_version: 3, source: 'Google Flights', currency: 'USD',
  schedule: {...SCHEDULE}, monthly_search_budget: MONTHLY_SEARCH_BUDGET, last_run: null, checks: []});

export const slotOf = when => Number(hour.format(when)) < 12 ? 'morning' : 'evening';

const RUN_STATES = ['ok', 'no_match', 'error', 'not_configured', 'budget'];

export function validateApiHistory(history, data) {
  assert.equal(history.schema_version, 3);
  assert.equal(history.source, 'Google Flights');
  assert.equal(history.currency, 'USD');
  assert.deepEqual(history.schedule, SCHEDULE);
  assert.equal(history.monthly_search_budget, MONTHLY_SEARCH_BUDGET);
  if (history.last_run !== null) {
    const run = history.last_run;
    assert.deepEqual(Object.keys(run).sort(), ['checked_at', 'message', 'state']);
    assert.ok(Number.isFinite(checkedAtMillis(run.checked_at)), 'Invalid last run timestamp');
    assert.ok(RUN_STATES.includes(run.state));
    assert.ok(typeof run.message === 'string' && run.message.length <= 200 && !/https?:|=|[A-Za-z0-9_-]{24,}/.test(run.message));
  }
  assert.ok(Array.isArray(history.checks));
  let previous = -Infinity;
  for (const row of history.checks) {
    const {review, ...fields} = row;
    assert.deepEqual(Object.keys(fields).sort(), ['checked_at', 'date', 'price', 'provider', 'searches', 'slot', 'status']);
    if (review !== undefined) {
      assert.equal(row.provider, 'google_flights');
      assert.equal(row.status, 'listed');
      assert.ok(['openai', 'rules'].includes(review));
    }
    assert.ok(['google_flights', 'serpapi', 'united_search'].includes(row.provider));
    if (row.provider === 'united_search') assert.equal(row.status, 'listed', 'A United search price is only recorded when United lists one');
    const when = checkedAtMillis(row.checked_at);
    assert.ok(when > previous && when < Date.parse(data.itinerary.departure_at), 'Invalid API check timestamp');
    assert.equal(day.format(when), row.date);
    assert.equal(slotOf(when), row.slot);
    assert.ok(row.date >= data.monitoring.start_date && row.date <= data.monitoring.end_date);
    assert.ok(['listed', 'no_match', 'error'].includes(row.status));
    assert.ok(row.status === 'listed' ? money(row.price) : row.price === null);
    assert.ok(Number.isInteger(row.searches) && row.searches >= 0 && row.searches <= 4);
    previous = when;
  }
}

// Two checks a day, 12 hours apart. Each half-day slot gets at most two attempts:
// the scheduled run and one retry an hour later if the first returned no fare or never ran.
export function apiDue(history, data, now, {manual = false} = {}) {
  const today = day.format(now);
  if (today < data.monitoring.start_date || today > data.monitoring.end_date || now >= Date.parse(data.itinerary.departure_at)) return false;
  if (manual) return true; // a run started by hand always checks
  const slot = slotOf(now);
  const attempts = history.checks.filter(row => row.date === today && row.slot === slot && row.provider !== 'united_search');
  if (attempts.some(row => row.status === 'listed')) return false;
  return attempts.length < 2;
}

export function searchesThisMonth(history, now) {
  const month = day.format(now).slice(0, 7);
  return history.checks.filter(row => row.provider === 'serpapi' && row.date.startsWith(month)).reduce((sum, row) => sum + row.searches, 0);
}

function setOutput(name, value) {
  console.log(name + ': ' + value);
  if (process.env.GITHUB_OUTPUT) writeFileSync(process.env.GITHUB_OUTPUT, name + '=' + value + '\n', {flag: 'a'});
}

function save(history, data) {
  validateApiHistory(history, data);
  const temporary = new URL('api-prices.json.tmp', directory);
  writeFileSync(temporary, JSON.stringify(history, null, 2) + '\n');
  renameSync(temporary, historyFile);
}

// A state that is not a price check (missing key, monthly budget used up) is saved only
// when it changes, so an unconfigured schedule does not add a commit every run.
function noteState(history, data, state, message, now) {
  if (history.last_run?.state !== state || history.last_run?.message !== message) {
    history.last_run = {checked_at: new Date(now).toISOString(), state, message};
    save(history, data);
  }
  setOutput('outcome', state);
}

export function migrate(history) {
  if (history.schema_version === 3) return history;
  assert.ok([1, 2].includes(history.schema_version));
  assert.equal(history.checks.length, 0, 'An older history with checks needs a manual migration');
  return emptyHistory();
}

// Only a source price and a fixed review status cross into the public feed.
export function googleLookup(script = fileURLToPath(new URL('../../scripts/review_ticket.py', directory))) {
  let output;
  try {
    output = execFileSync(process.env.PYTHON || 'python3', [script], {encoding: 'utf8', timeout: 240000, stdio: ['ignore', 'pipe', 'inherit']});
  } catch {
    return {status: 'error', price: null, searches: 0, note: 'The Google Flights reader did not finish.'};
  }
  let result;
  try { result = JSON.parse(output.trim().split('\n').at(-1)); } catch { result = null; }
  if (!result || !['listed', 'no_match', 'error'].includes(result.status)) {
    return {status: 'error', price: null, searches: 0, note: 'The Google Flights reader returned no result.'};
  }
  const searches = Number.isInteger(result.searches) && result.searches >= 0 && result.searches <= 4 ? result.searches : 0;
  if (result.status === 'listed' && !money(result.price)) return {status: 'error', price: null, searches, note: 'The listed price was not valid.'};
  return {status: result.status, price: result.status === 'listed' ? result.price : null, searches,
    review: result.status === 'listed' ? (result.reviewed === true ? 'openai' : 'rules') : undefined};
}

async function main() {
  const data = JSON.parse(readFileSync(new URL('data.json', directory), 'utf8'));
  const history = migrate(JSON.parse(readFileSync(historyFile, 'utf8')));
  validateData(data);
  validateApiHistory(history, data);
  const now = Date.now();
  if (!apiDue(history, data, now, {manual: process.env.MANUAL_CHECK === 'true'})) {
    console.log('This half-day check is already complete, or monitoring has ended.');
    setOutput('outcome', 'skipped');
    return;
  }
  const key = process.env.SERPAPI_KEY?.trim();
  let price = null;
  let status;
  let searches = 0;
  let provider = 'google_flights';
  let note, review;
  if (key) {
    // Optional: a SerpApi key, if one is ever added, takes priority over the public booking page.
    provider = 'serpapi';
    const remaining = MONTHLY_SEARCH_BUDGET - searchesThisMonth(history, now);
    if (remaining < 1) {
      noteState(history, data, 'budget', 'This month\u2019s search allowance is used up. Checks resume on the 1st.', now);
      return;
    }
    const counted = params => { searches++; return requestSearch(params, key); };
    try {
      price = await searchFare(data.itinerary, counted, {pinnedOnly: remaining < 4});
      status = price === null ? 'no_match' : 'listed';
    } catch (error) {
      // All transport messages are generated locally. Never log response bodies, keys, or tokens.
      console.error(error instanceof Error && error.message.startsWith('SerpApi ') ? error.message : 'Fare lookup failed.');
      status = 'error';
    }
  } else {
    ({status, price, searches, note, review} = googleLookup());
    if (note) console.log(note);
  }
  const checked = new Date();
  if (checked >= Date.parse(data.itinerary.departure_at)) {
    setOutput('outcome', 'skipped');
    return;
  }
  history.checks.push({date: day.format(checked), slot: slotOf(checked), checked_at: checked.toISOString(),
    status, price, searches, provider, ...(review && {review})});
  const message = {
    listed: 'Round-trip price found for all six flights.',
    no_match: 'Google Flights did not list a price for all six flights.',
    error: 'The fare lookup could not be completed. The next scheduled run will try again.',
  }[status];
  history.last_run = {checked_at: checked.toISOString(), state: status === 'listed' ? 'ok' : status, message};
  save(history, data);
  console.log('Google Flights check: ' + status + (price === null ? '' : ', USD ' + price) + ' (' + searches + ' searches)');
  if (review) console.log('Fare review: ' + review);
  setOutput('outcome', status);
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch(error => { console.error(error.message); process.exitCode = 1; });
}
