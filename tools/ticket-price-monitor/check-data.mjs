#!/usr/bin/env node
// Validate the persistent fare journal before publishing an update.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {resolve} from 'node:path';
import {dayNumber, isComparable} from './monitor.mjs';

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
  const stockholmDate = new Intl.DateTimeFormat('en-CA', {timeZone: data.monitoring.timezone, year: 'numeric', month: '2-digit', day: '2-digit'});
  for (const [index, row] of data.observations.entries()) {
    const label = `Observation ${index + 1}`;
    assert.ok(['available', 'blocked', 'unavailable', 'error'].includes(row.status), `${label}: invalid status`);
    assert.ok(Number.isFinite(dayNumber(row.date)), `${label}: invalid date`);
    assert.ok(Number.isFinite(Date.parse(row.checked_at)) && /(?:Z|[+-]\d{2}:\d{2})$/.test(row.checked_at), `${label}: checked_at needs a valid timestamp with timezone`);
    assert.equal(stockholmDate.format(new Date(row.checked_at)), row.date, `${label}: date must use Stockholm time`);
    assert.ok(row.date >= data.monitoring.start_date && row.date <= data.monitoring.end_date, `${label}: check outside monitoring dates`);
    assert.ok(Date.parse(row.checked_at) < Date.parse(data.itinerary.departure_at), `${label}: check after outbound departure`);
    assert.ok(!stamps.has(row.checked_at), `${label}: duplicate check timestamp`);
    stamps.add(row.checked_at);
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
      assert.ok(Math.abs(row.price * 100 - Math.round(row.price * 100)) < 1e-7, `${label}: quote must have at most two decimal places`);
      if (row.base_fare != null || row.taxes_and_fees != null) {
        assert.ok(Number.isFinite(row.base_fare) && row.base_fare >= 0 && Number.isFinite(row.taxes_and_fees) && row.taxes_and_fees >= 0, `${label}: invalid fare breakdown`);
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
  const path = process.argv[2] ? resolve(process.argv[2]) : new URL('./data.json', import.meta.url);
  const result = validateData(JSON.parse(readFileSync(path, 'utf8')));
  console.log(`Ticket monitor data verified: ${result.checks} checks, ${result.verified} comparable quotes.`);
}
