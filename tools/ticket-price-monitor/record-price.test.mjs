import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {mkdtemp, readFile, readdir, rm, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import test from 'node:test';
import {assertAppendOnly, prepareObservation, recordObservation, sha256} from './record-price.mjs';
import {checkedAtMillis, validateData} from './check-data.mjs';

const current = JSON.parse(await readFile(new URL('./data.json', import.meta.url), 'utf8'));
const initial = current.observations.find(row => row.checked_at === '2026-12-08T06:48:48.547Z');
const baseline = {...current, observations: [initial]};
const TEST_NOW = Date.parse('2026-12-10T12:00:00Z');
const cli = fileURLToPath(new URL('./record-price.mjs', import.meta.url));
const next = (overrides = {}) => ({...structuredClone(initial), checked_at: '2026-12-08T06:48:48.548Z', note: 'Synthetic recorder test fixture, never a production quote.', ...overrides});

async function fixture(t) {
  const dir = await mkdtemp(join(tmpdir(), 'ticket-recorder-test-'));
  t.after(() => rm(dir, {recursive: true, force: true}));
  const dataPath = join(dir, 'data.json');
  const original = JSON.stringify(baseline, null, 2) + '\n';
  await writeFile(dataPath, original);
  return {dir, dataPath, original, options: {dataPath, now: TEST_NOW}};
}

test('append preserves all metadata and existing history without touching the live journal', async t => {
  const f = await fixture(t);
  const record = next();
  const result = await recordObservation(record, f.options);
  assert.equal(result.action, 'recorded');
  const saved = JSON.parse(await readFile(f.dataPath, 'utf8'));
  assertAppendOnly(baseline, saved);
  assert.deepEqual(saved.observations[0], initial);
  assert.deepEqual(saved.observations[1], record);
  assert.equal(validateData(saved).verified, 2);
  assert.deepEqual(await readdir(f.dir), ['data.json']);
});

test('identical retry is a byte-preserving no-op, including equivalent timezone spelling', async t => {
  const f = await fixture(t);
  const retry = Object.fromEntries(Object.entries({...initial, checked_at: '2026-12-08T07:48:48.547+01:00'}).reverse());
  const result = await recordObservation(retry, f.options);
  assert.equal(result.action, 'unchanged');
  assert.equal(await readFile(f.dataPath, 'utf8'), f.original);
  assert.equal(result.before_sha256, result.after_sha256);
});

test('conflicting same-instant retry is rejected without changing the saved bytes', async t => {
  const f = await fixture(t);
  await assert.rejects(recordObservation({...initial, note: 'Conflicting replacement'}, f.options), /Conflicting observation/);
  assert.equal(await readFile(f.dataPath, 'utf8'), f.original);
  assert.deepEqual(await readdir(f.dir), ['data.json']);
});

test('dry run validates a candidate without writing data, temporary files, or a remaining lock', async t => {
  const f = await fixture(t);
  const result = await recordObservation(next(), {...f.options, dryRun: true});
  assert.equal(result.action, 'dry_run');
  assert.equal(result.observations, 2);
  assert.equal(await readFile(f.dataPath, 'utf8'), f.original);
  assert.deepEqual(await readdir(f.dir), ['data.json']);
});

test('concurrent recorders serialize and retain both newly observed checks', async t => {
  const f = await fixture(t);
  const a = next();
  const b = next({checked_at: '2026-12-08T06:48:48.549Z'});
  const results = await Promise.all([recordObservation(a, f.options), recordObservation(b, f.options)]);
  assert.deepEqual(results.map(r => r.action), ['recorded', 'recorded']);
  const saved = JSON.parse(await readFile(f.dataPath, 'utf8'));
  assert.equal(saved.observations.length, 3);
  assert.deepEqual(saved.observations[0], initial);
  assert.deepEqual(new Set(saved.observations.slice(1).map(r => r.checked_at)), new Set([a.checked_at, b.checked_at]));
  assert.equal(validateData(saved).verified, 3);
});

test('an active lock is never stolen and a stale snapshot cannot overwrite history', async t => {
  const f = await fixture(t);
  const lock = `${f.dataPath}.lock`;
  await writeFile(lock, 'existing writer\n');
  await assert.rejects(recordObservation(next(), {...f.options, lockWaitMs: 1}), /locked by another writer/);
  assert.equal(await readFile(lock, 'utf8'), 'existing writer\n');
  assert.equal(await readFile(f.dataPath, 'utf8'), f.original);
  await rm(lock);
  await recordObservation(next(), {...f.options, expectSha256: sha256(f.original)});
  const updated = await readFile(f.dataPath, 'utf8');
  await assert.rejects(recordObservation(next({checked_at: '2026-12-08T06:48:48.550Z'}), {...f.options, expectSha256: sha256(f.original)}), /changed from the expected snapshot/);
  assert.equal(await readFile(f.dataPath, 'utf8'), updated);
});

test('full-history input, raw payload fields, and attempted deletion are rejected', async t => {
  const f = await fixture(t);
  await assert.rejects(recordObservation({...baseline, observations: []}, f.options), /Unsupported observation field/);
  await assert.rejects(recordObservation({...next(), raw_browser_payload: {}}, f.options), /Unsupported observation field/);
  const candidate = {...baseline, observations: [next()]};
  assert.throws(() => assertAppendOnly(baseline, candidate), /prior observations/);
  assert.equal(await readFile(f.dataPath, 'utf8'), f.original);
});

test('failed check records explicit null without replacing the earlier fare', async t => {
  const f = await fixture(t);
  const record = next({status: 'blocked', price: null, base_fare: null, taxes_and_fees: null, exact_itinerary: false, note: 'Synthetic test: source unavailable.'});
  await recordObservation(record, f.options);
  const saved = JSON.parse(await readFile(f.dataPath, 'utf8'));
  assert.equal(saved.observations[0].price, 787.89);
  assert.equal(saved.observations[1].price, null);
  assert.equal(validateData(saved).verified, 1);
  await assert.rejects(recordObservation({...record, checked_at: '2026-12-08T06:48:48.551Z', price: 0}, f.options), /null price/);
});

test('strict timestamps, actual Stockholm dates, money precision, and source URLs are checked', () => {
  for (const checked_at of ['2027-02-30T03:00:00Z', '2026-12-08 06:48:48Z', '2026-12-08T06:48Z', '2026-12-08T24:00:00Z']) {
    assert.ok(Number.isNaN(checkedAtMillis(checked_at)), checked_at);
    assert.throws(() => prepareObservation(baseline, next({checked_at}), {now: TEST_NOW}), /valid ISO timestamp/);
  }
  for (const overrides of [
    {checked_at: '2026-12-08T23:10:00Z'},
    {date: '2026-12-11', checked_at: '2026-12-11T03:00:00Z'},
    {price: Infinity},
    {price: '787.89'},
    {base_fare: 615.101, taxes_and_fees: 172.789},
    {base_fare: 600, taxes_and_fees: 100},
    {source_url: 'https://www.united.com/en/us?session_token=private'}
  ]) assert.throws(() => prepareObservation(baseline, next(overrides), {now: TEST_NOW}));
});

test('CLI reads a JSON file and stdin and reports idempotent success', async t => {
  const f = await fixture(t);
  const input = join(f.dir, 'observation.json');
  await writeFile(input, JSON.stringify(initial));
  const fromFile = JSON.parse(execFileSync(process.execPath, [cli, '--input', input, '--data', f.dataPath, '--dry-run'], {encoding: 'utf8'}));
  const fromStdin = JSON.parse(execFileSync(process.execPath, [cli, '--input', '-', '--data', f.dataPath], {input: JSON.stringify(initial), encoding: 'utf8'}));
  assert.equal(fromFile.action, 'unchanged');
  assert.equal(fromStdin.action, 'unchanged');
  assert.equal(await readFile(f.dataPath, 'utf8'), f.original);
});
