#!/usr/bin/env node
// Validate the persistent fare journal before publishing an update.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {resolve} from 'node:path';
import {dayNumber, isComparable} from './monitor.mjs';

export function checkedAtMillis(value) {
  if (typeof value !== 'string') return NaN;
  const match = /^(\d{4}-\d{2}-\d{2})T(?:[01]\d|2[0-3]):[0-5]\d:[0-5]\d(?:\.\d{1,3})?(?:Z|[+-](?:(?:0\d|1[0-3]):[0-5]\d|14:00))$/.exec(value);
  return match && Number.isFinite(dayNumber(match[1])) ? Date.parse(value) : NaN;
}

const validMoney = value => typeof value === 'number' && Number.isFinite(value) && value >= 0 &&
  Number.isSafeInteger(Math.round(value * 100)) && Math.abs(value * 100 - Math.round(value * 100)) < 1e-7;
const stockholmDate = new Intl.DateTimeFormat('en-CA', {timeZone: 'Europe/Stockholm', year: 'numeric', month: '2-digit', day: '2-digit'});

export function dailyCheckStatus(data, now = Date.now()) {
  const date = stockholmDate.format(now);
  if (date < data.monitoring.start_date || date > data.monitoring.end_date || now >= Date.parse(data.itinerary.departure_at)) {
    return {date, due: false, reason: 'outside_monitoring_window'};
  }
  const complete = data.observations.find(row =>
    row.date === date && (isComparable(row, data) || row.status === 'unavailable'));
  return {date, due: !complete, reason: complete ? complete.status : 'needs_check'};
}

export function validateData(data) {
  assert.equal(data.schema_version, 1, 'Unsupported schema version');
  assert.equal(data.criteria.currency, 'USD');
  assert.equal(data.criteria.fare_brand, 'Basic Economy');
  assert.equal(data.criteria.passengers, 1);
  assert.equal(data.criteria.point_of_sale, 'US');
  assert.equal(data.criteria.trip_type, 'round_trip');
  assert.equal(data.criteria.payment_type, 'cash');
  assert.equal(data.criteria.taxes_and_mandatory_fees_included, true);
  assert.equal(data.criteria.optional_extras_included, false);
  assert.equal(data.monitoring.start_date, '2026-12-08');
  assert.equal(data.monitoring.end_date, '2027-02-19');
  assert.equal(data.monitoring.timezone, 'Europe/Stockholm');
  assert.equal(data.monitoring.frequency, 'daily');
  assert.equal(data.itinerary.departure_at, '2027-02-19T06:00:00+01:00');
  const flights = [...data.itinerary.outbound, ...data.itinerary.return];
  assert.deepEqual(flights.map(f => [f.flight, f.from, f.to, f.departure.slice(0, 10)]), [
    ['UA 9446', 'GOT', 'MUC', '2027-02-19'],
    ['UA 195', 'MUC', 'SFO', '2027-02-19'],
    ['UA 1639', 'SFO', 'RNO', '2027-02-19'],
    ['UA 2279', 'RNO', 'SFO', '2027-03-05'],
    ['UA 926', 'SFO', 'FRA', '2027-03-05'],
    ['UA 9530', 'FRA', 'GOT', '2027-03-06']
  ], 'The monitored flights or local departure dates changed');
  assert.ok(Array.isArray(data.observations), 'observations must be an array');
  const stamps = new Set();
  for (const [index, row] of data.observations.entries()) {
    const label = `Observation ${index + 1}`;
    assert.ok(['available', 'blocked', 'unavailable', 'error'].includes(row.status), `${label}: invalid status`);
    assert.ok(Number.isFinite(dayNumber(row.date)), `${label}: invalid date`);
    const checkedAt = checkedAtMillis(row.checked_at);
    assert.ok(Number.isFinite(checkedAt), `${label}: checked_at needs a valid ISO timestamp with seconds and timezone`);
    assert.equal(stockholmDate.format(new Date(row.checked_at)), row.date, `${label}: date must use Stockholm time`);
    assert.ok(row.date >= data.monitoring.start_date && row.date <= data.monitoring.end_date, `${label}: check outside monitoring dates`);
    assert.ok(Date.parse(row.checked_at) < Date.parse(data.itinerary.departure_at), `${label}: check after outbound departure`);
    assert.ok(!stamps.has(checkedAt), `${label}: duplicate check timestamp`);
    stamps.add(checkedAt);
    assert.equal(row.currency, data.criteria.currency, `${label}: wrong currency`);
    assert.equal(row.fare_brand, data.criteria.fare_brand, `${label}: wrong fare product`);
    assert.equal(row.passengers, data.criteria.passengers, `${label}: wrong passenger count`);
    assert.equal(typeof row.exact_itinerary, 'boolean', `${label}: exact_itinerary must be explicit`);
    assert.equal(typeof row.note, 'string', `${label}: include a plain-language note`);
    assert.ok(row.note.trim().length > 0, `${label}: note cannot be empty`);
    const source = new URL(row.source_url);
    assert.ok(source.protocol === 'https:' && (source.hostname === 'united.com' || source.hostname.endsWith('.united.com')), `${label}: source must be United HTTPS`);
    assert.ok(!source.username && !source.password && !/cart|session|token|mileageplus|travelerinfo|confirmation/i.test(source.href), `${label}: source URL must not contain booking or account details`);
    if (row.status === 'available') {
      assert.ok(isComparable(row, data), `${label}: available quote must match all comparison criteria`);
      assert.ok(validMoney(row.price), `${label}: quote must be finite money with at most two decimal places`);
      if (row.base_fare != null || row.taxes_and_fees != null) {
        assert.ok(validMoney(row.base_fare) && validMoney(row.taxes_and_fees), `${label}: invalid fare breakdown`);
        assert.equal(Math.round((row.base_fare + row.taxes_and_fees) * 100), Math.round(row.price * 100), `${label}: fare breakdown does not add to total`);
      }
    } else {
      assert.equal(row.price, null, `${label}: unavailable quotes must have null price`);
      assert.ok(row.base_fare == null && row.taxes_and_fees == null, `${label}: unavailable quotes cannot retain a fare breakdown`);
    }
    if (row.booking_classes != null) {
      assert.ok(Array.isArray(row.booking_classes) && row.booking_classes.length === 6 && row.booking_classes.every(value => /^[A-Z]$/.test(value)), `${label}: booking_classes must list six single-letter buckets in flight order`);
    }
  }
  return {checks: data.observations.length, verified: data.observations.filter(row => isComparable(row, data)).length};
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const checkDue = process.argv[2] === '--due';
  const file = process.argv[checkDue ? 3 : 2];
  const data = JSON.parse(readFileSync(file ? resolve(file) : new URL('./data.json', import.meta.url), 'utf8'));
  const result = validateData(data);
  if (checkDue) console.log(JSON.stringify(dailyCheckStatus(data)));
  else console.log(`Ticket monitor data verified: ${result.checks} checks, ${result.verified} comparable quotes.`);
}
