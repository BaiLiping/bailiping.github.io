#!/usr/bin/env node
// Append one observed United check to the journal. Collection and scheduling
// are performed by the existing daily task, not by this file or the webpage.
import assert from 'node:assert/strict';
import {createHash, randomUUID} from 'node:crypto';
import {open, readFile, realpath, rename, stat, unlink} from 'node:fs/promises';
import {resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {setTimeout as delay} from 'node:timers/promises';
import {isDeepStrictEqual} from 'node:util';
import {checkedAtMillis, validateData} from './check-data.mjs';

const DEFAULT_DATA = fileURLToPath(new URL('./data.json', import.meta.url));
const RECORD_FIELDS = new Set([
  'date', 'checked_at', 'status', 'price', 'base_fare', 'taxes_and_fees',
  'currency', 'fare_brand', 'passengers', 'exact_itinerary', 'booking_classes',
  'source_url', 'note'
]);

export const sha256 = content => createHash('sha256').update(content).digest('hex');

export function assertAppendOnly(before, after) {
  const {observations: beforeRows, ...beforeSettings} = before;
  const {observations: afterRows, ...afterSettings} = after;
  assert.ok(isDeepStrictEqual(beforeSettings, afterSettings), 'Refusing to modify monitor settings');
  assert.ok(Array.isArray(afterRows) && afterRows.length === beforeRows.length + 1 &&
    isDeepStrictEqual(afterRows.slice(0, beforeRows.length), beforeRows), 'Refusing to replace, remove, reorder, or edit prior observations');
}

export function prepareObservation(data, observation, {now = Date.now()} = {}) {
  validateData(data);
  assert.ok(observation && typeof observation === 'object' && !Array.isArray(observation), 'Input must be one observation object');
  for (const key of Object.keys(observation)) assert.ok(RECORD_FIELDS.has(key), `Unsupported observation field: ${key}`);
  const record = structuredClone(observation);
  // Validate the observation independently first, so an idempotent retry still
  // passes every ordinary schema and comparison check.
  validateData({...data, observations: [record]});
  const checkedAt = checkedAtMillis(record.checked_at);
  assert.ok(Number.isFinite(now), 'Recorder clock is invalid');
  assert.ok(checkedAt <= now + 5 * 60 * 1000, 'checked_at is in the future; use the actual observation time');
  const previous = data.observations.find(row => checkedAtMillis(row.checked_at) === checkedAt);
  if (previous) {
    const normalized = row => ({...row, checked_at: new Date(checkedAtMillis(row.checked_at)).toISOString()});
    assert.ok(isDeepStrictEqual(normalized(previous), normalized(record)), 'Conflicting observation already exists at this timestamp; history was not changed');
    return {action: 'unchanged', data};
  }
  const candidate = {...data, observations: [...data.observations, record]};
  assertAppendOnly(data, candidate);
  validateData(candidate);
  return {action: 'recorded', data: candidate};
}

async function acquireLock(path, waitMs) {
  const deadline = Date.now() + waitMs;
  for (;;) {
    let handle;
    try {
      handle = await open(path, 'wx', 0o600);
    } catch (error) {
      if (error.code !== 'EEXIST') throw error;
      if (Date.now() >= deadline) throw new Error('Journal is locked by another writer. Retry after it finishes; do not delete an active lock.');
      await delay(Math.min(50, Math.max(1, deadline - Date.now())));
      continue;
    }
    try {
      await handle.writeFile(JSON.stringify({pid: process.pid, created_at: new Date().toISOString()}) + '\n');
      await handle.sync();
      return handle;
    } catch (error) {
      await handle.close();
      await unlink(path);
      throw error;
    }
  }
}

export async function recordObservation(observation, {dataPath = DEFAULT_DATA, dryRun = false, expectSha256, lockWaitMs = 5000, now = Date.now()} = {}) {
  assert.ok(Number.isFinite(lockWaitMs) && lockWaitMs >= 0 && lockWaitMs <= 10000, 'Invalid lock wait');
  if (expectSha256 !== undefined) assert.match(expectSha256, /^[a-f0-9]{64}$/, 'Expected SHA-256 must contain 64 lowercase hex characters');
  // Resolve aliases before selecting the lock, so two path spellings share it.
  const path = await realpath(resolve(dataPath));
  const lockPath = `${path}.lock`;
  const lock = await acquireLock(lockPath, lockWaitMs);
  let temporary;
  try {
    const before = await readFile(path, 'utf8');
    const beforeHash = sha256(before);
    if (expectSha256 !== undefined) assert.equal(beforeHash, expectSha256, 'Journal changed from the expected snapshot; fetch the latest history before retrying');
    const original = JSON.parse(before);
    const result = prepareObservation(original, observation, {now});
    const after = result.action === 'unchanged' ? before : JSON.stringify(result.data, null, 2) + '\n';
    const action = result.action === 'unchanged' ? 'unchanged' : dryRun ? 'dry_run' : 'recorded';
    if (action === 'recorded') {
      const info = await stat(path);
      assert.ok(info.isFile(), 'Journal must be a regular file');
      temporary = `${path}.${process.pid}.${randomUUID()}.tmp`;
      const output = await open(temporary, 'wx', info.mode & 0o777);
      try {
        await output.writeFile(after, 'utf8');
        await output.sync();
      } finally {
        await output.close();
      }
      // Cooperating recorders are serialized by the lock. Refuse an observed
      // change by any outside editor before replacing the journal atomically.
      assert.equal(sha256(await readFile(path, 'utf8')), beforeHash, 'Journal changed during recording; no overwrite was performed');
      await rename(temporary, path);
      temporary = undefined;
    }
    return {
      action,
      data_file: path,
      observations: result.data.observations.length,
      date: observation.date,
      checked_at: observation.checked_at,
      result: observation.status,
      price: observation.price,
      before_sha256: beforeHash,
      after_sha256: sha256(after)
    };
  } finally {
    try {
      if (temporary) await unlink(temporary).catch(error => { if (error.code !== 'ENOENT') throw error; });
    } finally {
      try { await lock.close(); }
      finally { await unlink(lockPath); }
    }
  }
}

function parseArguments(args) {
  const options = {input: '-'};
  const valued = {'--input': 'input', '--data': 'dataPath', '--expect-sha256': 'expectSha256'};
  for (let i = 0; i < args.length; i++) {
    const flag = args[i];
    if (flag === '--dry-run') options.dryRun = true;
    else if (flag === '--help' || flag === '-h') options.help = true;
    else if (valued[flag]) {
      assert.ok(args[i + 1] && !args[i + 1].startsWith('--'), `Missing value for ${flag}`);
      options[valued[flag]] = args[++i];
    } else throw new Error(`Unknown option: ${flag}`);
  }
  return options;
}

async function main() {
  const {input, help, ...options} = parseArguments(process.argv.slice(2));
  if (help) {
    console.log(`Record one genuine United observation in the daily fare journal.

Usage:
  node tools/ticket-price-monitor/record-price.mjs --input observation.json
  node tools/ticket-price-monitor/record-price.mjs --input - < observation.json

Options:
  --input FILE          Single observation JSON file; - or omitted reads stdin
  --data FILE           Existing journal path (default: adjacent data.json)
  --dry-run             Validate and report without changing the journal
  --expect-sha256 HASH  Refuse if local history differs from this snapshot
  --help                Show this help

The daily task collects the live fare and supplies its actual checked_at time.
This command preserves history, records explicit nulls for failed checks, and
never fetches fares, books tickets, schedules jobs, or publishes to GitHub.`);
    return;
  }
  let source = '';
  if (input === '-') {
    for await (const chunk of process.stdin) source += chunk;
  } else source = await readFile(resolve(input), 'utf8');
  let observation;
  try { observation = JSON.parse(source); }
  catch { throw new Error('Input must be valid JSON containing one observation'); }
  console.log(JSON.stringify(await recordObservation(observation, options)));
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch(error => { console.error(`Record failed: ${error.message}`); process.exitCode = 1; });
}
