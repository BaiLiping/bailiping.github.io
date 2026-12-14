import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import test from 'node:test';
import {apiDue, emptyHistory, googleLookup, listedPrice, migrate, searchFare, searchesThisMonth, slotOf, validateApiHistory} from './check-api-price.mjs';

const data = JSON.parse(readFileSync(new URL('./data.json', import.meta.url), 'utf8'));
const trip = data.itinerary;
const history = emptyHistory;
const codes = [...trip.outbound, ...trip.return].map(s => s.flight);
const flights = leg => leg.map(s => ({
  departure_airport: {id: s.from, time: s.departure.slice(0, 16).replace('T', ' ')},
  arrival_airport: {id: s.to, time: s.arrival.slice(0, 16).replace('T', ' ')},
  flight_number: s.flight, travel_class: 'Economy',
}));

function booking() {
  return {selected_flights: [{flights: flights(trip.outbound)}, {flights: flights(trip.return)}],
    booking_options: [{together: {book_with: 'United Airlines', airline: true, option_title: 'Basic Economy',
      marketed_as: [...codes], price: 905}}]};
}

test('the first search pins all six flights and their local dates, and accepts only the United listing', async () => {
  const calls = [];
  const price = await searchFare(trip, async params => { calls.push(params); return booking(); });
  assert.equal(price, 905);
  assert.equal(calls.length, 1);
  const p = calls[0];
  assert.deepEqual([p.gl, p.currency, p.adults, p.type, p.travel_class], ['us', 'USD', '1', '1', '1']);
  const pinned = JSON.parse(p.selected_flights_json);
  assert.deepEqual([...pinned.outbound, ...pinned.return].map(s => s.flight_number), codes.map(c => c.replace(' ', '')));
  assert.deepEqual(pinned.return[2], {flight_number: 'UA9530', departure_id: 'FRA', arrival_id: 'GOT', date: '2027-03-06'});
});

test('rejects split tickets, other sellers, wrong cabins, mixed fare brands, and invalid prices', () => {
  for (const change of [
    p => {p.booking_options[0].separate_tickets = true;},
    p => {p.booking_options[0].together.book_with = 'Example Travel';},
    p => {p.booking_options[0].together.airline = false;},
    p => {p.booking_options[0].together.option_title = 'Economy';},
    p => {p.booking_options[0].together.option_title = 'Basic Economy / Economy Plus';},
    p => {p.selected_flights[1].flights[0].travel_class = 'Business';},
    p => {p.booking_options[0].together.price = '905';},
    p => {p.booking_options[0].together.price = -1;},
    p => {p.booking_options[0] = {departing: p.booking_options[0].together, returning: p.booking_options[0].together};},
  ]) {
    const p = booking();
    change(p);
    assert.equal(listedPrice(p, trip), null);
  }
});

test('checks both directions, local departure dates, airport pairs and all marketed numbers', () => {
  for (const change of [
    p => {p.selected_flights.pop();},
    p => {p.selected_flights[0].flights[1].arrival_airport.id = 'LAX';},
    p => {p.selected_flights[1].flights[0].flight_number = 'UA 2280';},
    p => {p.selected_flights[1].flights[2].departure_airport.time = '2027-03-05 16:15';},
    p => {p.booking_options[0].together.marketed_as[5] = 'UA 9531';},
    p => {p.booking_options[0].together.marketed_as.pop();},
  ]) {
    const p = booking();
    change(p);
    assert.equal(listedPrice(p, trip), null);
  }
  const p = booking();
  p.selected_flights[0].flights[0].flight_number = 'LH 123';
  assert.equal(listedPrice(p, trip), 905);
  delete p.booking_options[0].together.marketed_as;
  assert.equal(listedPrice(p, trip), null);
  p.selected_flights[0].flights[0].flight_number = 'UA 9446';
  p.selected_flights[0].flights[0].departure_airport.time = '2027-02-19 06:20';
  assert.equal(listedPrice(p, trip), 905);
});

test('codeshare fallback spends at most three more searches and never follows a booking link', async () => {
  const callParams = [];
  const offer = booking();
  const out = {flights: flights(trip.outbound), departure_token: 'out'};
  const back = {flights: flights(trip.return), booking_token: 'return'};
  out.flights[0].flight_number = 'LH 123';
  const responses = [{selected_flights: [], booking_options: []}, {other_flights: [out]}, {best_flights: [back]}, offer];
  const result = await searchFare(trip, async p => {callParams.push(p); return responses.shift();});
  assert.equal(result, 905);
  assert.equal(callParams.length, 4);
  assert.equal(callParams[2].departure_token, 'out');
  assert.equal(callParams[3].booking_token, 'return');
  assert.ok(!('departure_token' in callParams[3]) && !('selected_flights_json' in callParams[2]));
});

test('a route-level headline fare cannot become an exact listing', async () => {
  let calls = 0;
  const price = await searchFare(trip, async () => {calls++; return {best_flights: [], price_insights: {lowest_price: 50}};});
  assert.equal(calls, 2);
  assert.equal(price, null);
});

test('checks run twice a day, 12 hours apart, with one retry per half-day slot', () => {
  const feed = history();
  const morning = Date.parse('2026-12-10T06:17:00Z'); // 07:17 Stockholm
  const evening = morning + 12 * 3600_000; // 19:17 Stockholm
  assert.equal(slotOf(morning), 'morning');
  assert.equal(slotOf(evening), 'evening');
  assert.equal(apiDue(feed, data, morning), true);
  const row = (at, status, price = null) => ({date: '2026-12-10', slot: slotOf(at), checked_at: new Date(at).toISOString(), status, price, searches: 1, provider: 'serpapi'});
  feed.checks.push(row(morning, 'no_match'));
  assert.equal(apiDue(feed, data, morning + 3600_000), true, 'an empty result also gets a retry');
  feed.checks[0].status = 'error';
  assert.equal(apiDue(feed, data, morning + 3600_000), true, 'the 08:17 retry runs after a failure');
  feed.checks.push(row(morning + 3600_000, 'error'));
  assert.equal(apiDue(feed, data, morning + 2 * 3600_000), false, 'no third attempt in one slot');
  assert.equal(apiDue(feed, data, evening), true, 'the evening check is independent');
  feed.checks.push(row(evening, 'listed', 905));
  assert.equal(apiDue(feed, data, evening + 3600_000), false, 'a listed fare completes the slot');
  assert.equal(apiDue(feed, data, evening + 3600_000, {manual: true}), true, 'a run started by hand always checks');
  const searched = history();
  searched.checks.push({date: '2026-12-10', slot: 'evening', checked_at: new Date(evening - 600_000).toISOString(), status: 'listed', price: 810, searches: 1, provider: 'united_search'});
  validateApiHistory(searched, data);
  assert.equal(apiDue(searched, data, evening), true, 'a United search price does not stand in for the automatic check');
  assert.equal(apiDue(feed, data, Date.parse(trip.departure_at), {manual: true}), false, 'but not after departure');
  validateApiHistory(feed, data);
  assert.equal(searchesThisMonth(feed, evening), 3);
  assert.equal(apiDue(feed, data, evening + 12 * 3600_000), true, 'the next morning is due');
  assert.equal(apiDue(feed, data, Date.parse(trip.departure_at)), false);
  assert.equal(apiDue(history(), data, Date.parse('2026-12-07T06:17:00Z')), false);
});

test('a slot recorded under the wrong half of the day is rejected', () => {
  const feed = history();
  feed.checks.push({date: '2026-12-10', slot: 'evening', checked_at: '2026-12-10T06:17:00.000Z', status: 'no_match', price: null, searches: 2, provider: 'google_flights'});
  assert.throws(() => validateApiHistory(feed, data));
  feed.checks[0].slot = 'morning';
  validateApiHistory(feed, data);
});

test('near the monthly allowance only the single pinned search is spent', async () => {
  let calls = 0;
  const price = await searchFare(trip, async () => {calls++; return {selected_flights: [], booking_options: []};}, {pinnedOnly: true});
  assert.equal(price, null);
  assert.equal(calls, 1);
});

test('an empty older history migrates to the twice-daily format', () => {
  const migrated = migrate({schema_version: 1, source: 'Google Flights via SerpApi', currency: 'USD', checks: []});
  validateApiHistory(migrated, data);
  validateApiHistory(migrate({schema_version: 2, checks: []}), data);
  assert.deepEqual(migrated.schedule.times_local, ['07:17', '19:17']);
});

test('the public API history excludes raw provider tokens, secrets and prices on failed checks', () => {
  const feed = history();
  feed.checks.push({date: '2026-12-10', slot: 'morning', checked_at: '2026-12-10T03:07:00.000Z', status: 'no_match', price: 905, searches: 1, provider: 'google_flights'});
  assert.throws(() => validateApiHistory(feed, data));
  feed.checks[0].price = null;
  validateApiHistory(feed, data);
  feed.checks[0].booking_token = 'fixture';
  assert.throws(() => validateApiHistory(feed, data));
  delete feed.checks[0].booking_token;
  feed.checks[0].review = 'openai';
  assert.throws(() => validateApiHistory(feed, data));
  Object.assign(feed.checks[0], {status: 'listed', price: 905});
  validateApiHistory(feed, data);
  feed.checks[0].review = 'untrusted text';
  assert.throws(() => validateApiHistory(feed, data));
  delete feed.checks[0].review;
  feed.last_run = {checked_at: '2026-12-10T03:07:00.000Z', state: 'error', message: 'api_key=abc'};
  assert.throws(() => validateApiHistory(feed, data));
});

test('the Google Flights reader passes on a reviewed source price and turns anything broken into an error', async () => {
  const {mkdtempSync, writeFileSync} = await import('node:fs');
  const {join} = await import('node:path');
  const {tmpdir} = await import('node:os');
  const dir = mkdtempSync(join(tmpdir(), 'reader-'));
  const fake = (name, body) => { const file = join(dir, name); writeFileSync(file, body); return file; };
  assert.deepEqual(googleLookup(fake('ok.py', 'print("progress")\nprint(\'{"status": "listed", "price": 812.4, "searches": 2, "reviewed": true}\')')),
    {status: 'listed', price: 812.4, searches: 2, review: 'openai'});
  assert.equal(googleLookup(fake('skip.py', 'print(\'{"status": "listed", "price": 915, "reviewed": false}\')')).review, 'rules');
  assert.equal(googleLookup(fake('crash.py', 'raise SystemExit(3)')).status, 'error');
  assert.equal(googleLookup(fake('junk.py', 'print("<html>")')).status, 'error');
  assert.equal(googleLookup(fake('zero.py', 'print(\'{"status": "listed", "price": 0, "searches": 2}\')')).status, 'error');
  assert.deepEqual(googleLookup(fake('none.py', 'print(\'{"status": "no_match", "price": 5, "searches": 1}\')')).price, null);
});
