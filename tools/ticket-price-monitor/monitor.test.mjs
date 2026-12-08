import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import test from 'node:test';
import {dayNumber, isComparable, quoteSummary, quoteSegments, csvText} from './monitor.mjs';
import {validateData} from './check-data.mjs';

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
