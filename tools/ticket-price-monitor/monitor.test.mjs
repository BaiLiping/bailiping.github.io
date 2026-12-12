import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import test from 'node:test';
import {autoSegments, autoSummary, dayNumber, isComparable, nextScheduledCheck, quoteSummary, quoteSegments, csvText} from './monitor.mjs';
import {dailyCheckStatus, validateData} from './check-data.mjs';

const current = JSON.parse(readFileSync(new URL('./data.json', import.meta.url), 'utf8'));
const initialQuote = current.observations.find(row => row.checked_at === '2026-12-08T06:48:48.547Z');
const baseline = {...current, observations: [initialQuote]};
const quote = (date, overrides = {}) => ({...baseline.observations[0], date, checked_at: `${date}T03:00:00Z`, ...overrides});

test('one quote establishes the starting fare without inventing a change', () => {
  const result = quoteSummary(baseline);
  assert.equal(result.latest.price, 787.89);
  assert.equal(result.previous, null);
  assert.equal(result.lowest.price, result.highest.price);
  assert.equal(validateData(baseline).verified, 1);
});

test('calendar axes retain the exact first day and daily spacing', () => {
  assert.ok(Number.isInteger(dayNumber('2026-12-08')));
  assert.equal(new Date(dayNumber('2026-12-08') * 86400000).toISOString().slice(0, 10), '2026-12-08');
  assert.equal(dayNumber('2026-12-09') - dayNumber('2026-12-08'), 1);
  assert.ok(Number.isNaN(dayNumber('2027-02-30')));
});

test('a failed check and a missing day both break the price line', () => {
  const data = structuredClone(baseline);
  data.observations = [quote('2026-12-08'), quote('2026-12-09', {status: 'blocked', price: null}), quote('2026-12-10', {price: 810}), quote('2026-12-11', {price: 820}), quote('2026-12-13', {price: 800})];
  const summary = quoteSummary(data);
  assert.deepEqual(quoteSegments(summary.quotes).map(segment => segment.map(row => row.date)), [['2026-12-08'], ['2026-12-10', '2026-12-11'], ['2026-12-13']]);
  assert.equal(summary.lowest.price, 787.89);
});

test('failed retries preserve a same-day verified quote and expose last check', () => {
  const data = structuredClone(baseline);
  data.observations.push(quote('2026-12-08', {checked_at: '2026-12-08T10:00:00Z', status: 'blocked', price: null}));
  const summary = quoteSummary(data);
  assert.equal(summary.quotes.length, 1);
  assert.equal(summary.latest.price, 787.89);
  assert.equal(summary.lastCheck.status, 'blocked');
});

test('comparison gates exclude other currencies, products, itineraries, and non-prices', () => {
  for (const overrides of [{currency: 'SEK'}, {fare_brand: 'Economy'}, {exact_itinerary: false}, {passengers: 2}, {price: 0}, {price: '787.89'}, {price: null}, {price: Infinity}, {status: 'blocked'}, {date: '2027-02-20', checked_at: '2027-02-20T03:00:00Z'}]) {
    assert.equal(isComparable({...baseline.observations[0], ...overrides}, baseline), false, JSON.stringify(overrides));
  }
  assert.equal(isComparable({...baseline.observations[0], booking_classes: ['L', 'L', 'L', 'L', 'L', 'L']}, baseline), true);
});

test('validator catches a UTC date incorrectly used for a Stockholm midnight check', () => {
  const data = structuredClone(baseline);
  data.observations = [quote('2026-12-08', {checked_at: '2026-12-08T23:10:00Z'})];
  assert.throws(() => validateData(data), /Stockholm time/);
  data.observations[0].date = '2026-12-09';
  assert.equal(validateData(data).verified, 1);
});

test('daily retries stop after a verified fare or a completed unavailable search, and resume the next Stockholm date', () => {
  const now = Date.parse('2026-12-09T15:00:00Z');
  const data = {...baseline, observations: [...baseline.observations]};
  assert.deepEqual(dailyCheckStatus(data, now), {date: '2026-12-09', due: true, reason: 'needs_check'});
  const failed = quote('2026-12-09', {checked_at: '2026-12-09T09:05:00Z', status: 'error', exact_itinerary: false, price: null, base_fare: null, taxes_and_fees: null});
  for (const status of ['error', 'blocked']) {
    data.observations = [...baseline.observations, {...failed, status}];
    assert.equal(dailyCheckStatus(data, now).due, true);
  }
  data.observations = [...baseline.observations, {...failed, status: 'unavailable'}];
  assert.equal(dailyCheckStatus(data, now).due, false);
  data.observations = [quote('2026-12-09'), failed];
  assert.deepEqual(dailyCheckStatus(data, now), {date: '2026-12-09', due: false, reason: 'available'});
  assert.deepEqual(dailyCheckStatus(data, Date.parse('2026-12-09T23:01:00Z')), {date: '2026-12-10', due: true, reason: 'needs_check'});
});

test('checks stop at the outbound departure, including later recovery slots on the same day', () => {
  assert.equal(dailyCheckStatus(baseline, Date.parse('2027-02-19T03:00:00Z')).due, true);
  for (const when of ['2026-12-07T10:00:00Z', '2027-02-19T05:00:00Z', '2027-02-19T09:00:00Z']) {
    assert.equal(dailyCheckStatus(baseline, Date.parse(when)).reason, 'outside_monitoring_window');
  }
});

test('nonquotes cannot silently reuse a price or a fare breakdown', () => {
  const data = structuredClone(baseline);
  data.observations[0].status = 'blocked';
  assert.throws(() => validateData(data), /null price/);
  data.observations[0].price = null;
  assert.throws(() => validateData(data), /fare breakdown/);
});

test('CSV preserves commas and quotes in the evidence note', () => {
  const data = structuredClone(baseline);
  data.observations[0].note = 'United says "Basic Economy", total verified';
  const csv = csvText(data);
  assert.ok(csv.includes('"United says ""Basic Economy"", total verified"'));
  assert.ok(csv.includes('"787.89"'));
});

const feed = (checks = []) => ({schema_version: 2, source: 'Google Flights via SerpApi', currency: 'USD',
  schedule: {timezone: 'Europe/Stockholm', times_local: ['07:17', '19:17'], retry_after_minutes: 60}, monthly_search_budget: 240, last_run: null, checks});
const auto = (checked_at, status = 'listed', price = 800) => ({date: checked_at.slice(0, 10), slot: 'morning', checked_at, status, price: status === 'listed' ? price : null, searches: 1});

test('the next automatic check is the next 07:17 or 19:17 in Stockholm, across daylight saving time', () => {
  assert.equal(new Date(nextScheduledCheck(feed(), Date.parse('2026-12-12T12:30:00Z'))).toISOString(), '2026-12-12T18:17:00.000Z');
  assert.equal(new Date(nextScheduledCheck(feed(), Date.parse('2026-12-12T18:30:00Z'))).toISOString(), '2026-12-13T06:17:00.000Z');
  assert.equal(new Date(nextScheduledCheck(feed(), Date.parse('2027-03-29T00:00:00Z'))).toISOString(), '2027-03-29T05:17:00.000Z');
  assert.equal(nextScheduledCheck(feed(), Date.parse('2027-02-18T18:30:00Z'), Date.parse('2027-02-19T05:00:00Z')), null);
});

test('automatic prices keep their own line, broken by failures and missed checks', () => {
  const checks = [auto('2026-12-12T06:17:00Z'), auto('2026-12-12T18:17:00Z', 'listed', 810), auto('2026-12-13T06:17:00Z', 'error'),
    auto('2026-12-13T18:17:00Z', 'listed', 790), auto('2026-12-15T06:17:00Z', 'listed', 795)];
  assert.deepEqual(autoSegments(checks).map(seg => seg.map(r => r.price)), [[800, 810], [790], [795]]);
  const summary = autoSummary(feed(checks), Date.parse('2026-12-15T07:00:00Z'));
  assert.equal(summary.latest.price, 795);
  assert.equal(summary.previous.price, 790);
  assert.equal(summary.lowest.price, 790);
  assert.equal(summary.lastCheck.checked_at, '2026-12-15T06:17:00Z');
  assert.equal(autoSummary({...feed(checks), schema_version: 1}).checks.length, 0);
});

test('the CSV download includes both the checkout checks and the automatic checks', () => {
  const csv = csvText(baseline, feed([auto('2026-12-12T06:17:00Z', 'listed', 801.5)]));
  assert.ok(csv.includes('"Google Flights (automatic)"') && csv.includes('"801.5"') && csv.includes('"United checkout"'));
});
