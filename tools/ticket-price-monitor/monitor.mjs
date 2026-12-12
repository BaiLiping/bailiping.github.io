const DAY = 86400000;
const NS = 'http://www.w3.org/2000/svg';

export function dayNumber(date) {
  if (typeof date !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(date)) return NaN;
  const parsed = Date.parse(`${date}T00:00:00Z`);
  return Number.isFinite(parsed) && new Date(parsed).toISOString().slice(0, 10) === date ? parsed / DAY : NaN;
}

export function isComparable(record, data) {
  const date = dayNumber(record.date);
  const checked = Date.parse(record.checked_at);
  return record.status === 'available' && typeof record.price === 'number' &&
    Number.isFinite(record.price) && record.price > 0 && record.exact_itinerary === true &&
    record.currency === data.criteria.currency && record.fare_brand === data.criteria.fare_brand &&
    record.passengers === data.criteria.passengers && Number.isFinite(checked) &&
    date >= dayNumber(data.monitoring.start_date) && date <= dayNumber(data.monitoring.end_date) &&
    checked < Date.parse(data.itinerary.departure_at);
}

export function dailyQuotes(data) {
  const byDay = new Map();
  for (const record of [...data.observations].sort((a, b) => Date.parse(a.checked_at) - Date.parse(b.checked_at))) {
    if (isComparable(record, data)) byDay.set(record.date, record);
  }
  return [...byDay.values()].sort((a, b) => a.date.localeCompare(b.date));
}

export function quoteSegments(quotes) {
  const segments = [];
  for (const quote of quotes) {
    const previous = segments.at(-1)?.at(-1);
    if (!previous || dayNumber(quote.date) - dayNumber(previous.date) !== 1) segments.push([]);
    segments.at(-1).push(quote);
  }
  return segments;
}

export function quoteSummary(data) {
  const quotes = dailyQuotes(data);
  const attempts = [...data.observations].sort((a, b) => Date.parse(a.checked_at) - Date.parse(b.checked_at));
  const verified = attempts.filter(record => isComparable(record, data));
  return {
    quotes,
    latest: quotes.at(-1) || null,
    previous: quotes.at(-2) || null,
    lowest: verified.reduce((best, item) => !best || item.price < best.price ? item : best, null),
    highest: verified.reduce((best, item) => !best || item.price > best.price ? item : best, null),
    lastCheck: attempts.at(-1) || null,
    attempts
  };
}

const AUTO_LABEL = {listed: 'Listed', no_match: 'No listing', error: 'Check failed'};

export function autoChecks(feed) {
  if (feed?.schema_version !== 2 || feed.currency !== 'USD' || !Array.isArray(feed.checks)) return [];
  return feed.checks.filter(row => Number.isFinite(Date.parse(row?.checked_at)) &&
    (row.status === 'listed' ? typeof row.price === 'number' && Number.isFinite(row.price) && row.price > 0 : ['error', 'no_match'].includes(row.status)))
    .sort((a, b) => Date.parse(a.checked_at) - Date.parse(b.checked_at));
}

// Wall-clock parts of an instant in the monitor's time zone.
function zoneParts(ms, timezone) {
  const parts = Object.fromEntries(new Intl.DateTimeFormat('en-CA', {timeZone: timezone, year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', hourCycle: 'h23'}).formatToParts(ms).map(p => [p.type, p.value]));
  return {date: `${parts.year}-${parts.month}-${parts.day}`, hour: Number(parts.hour), minute: Number(parts.minute)};
}

function zoneInstant(date, time, timezone) {
  const [h, m] = time.split(':').map(Number);
  const guess = Date.parse(`${date}T${time}:00Z`);
  let ms = guess;
  for (let i = 0; i < 2; i++) {
    const p = zoneParts(ms, timezone);
    const shown = Date.parse(`${p.date}T${String(p.hour).padStart(2, '0')}:${String(p.minute).padStart(2, '0')}:00Z`);
    ms += guess - shown;
  }
  return Number.isFinite(h + m) ? ms : NaN;
}

export function nextScheduledCheck(feed, now = Date.now(), endsAt = Infinity) {
  const schedule = feed?.schedule;
  if (!schedule || !Array.isArray(schedule.times_local) || !schedule.times_local.length) return null;
  const today = zoneParts(now, schedule.timezone).date;
  for (let offset = 0; offset < 3; offset++) {
    const date = new Date(Date.parse(`${today}T12:00:00Z`) + offset * DAY).toISOString().slice(0, 10);
    for (const time of [...schedule.times_local].sort()) {
      const at = zoneInstant(date, time, schedule.timezone);
      if (at > now) return at < endsAt ? at : null;
    }
  }
  return null;
}

export function autoSummary(feed, now = Date.now(), endsAt = Infinity) {
  const checks = autoChecks(feed);
  const listed = checks.filter(row => row.status === 'listed');
  return {
    checks,
    listed,
    latest: listed.at(-1) || null,
    previous: listed.at(-2) || null,
    lastCheck: checks.at(-1) || null,
    lastRun: feed?.last_run || null,
    next: nextScheduledCheck(feed, now, endsAt),
    lowest: listed.reduce((best, row) => !best || row.price < best.price ? row : best, null),
  };
}

// A missed or failed check breaks the automatic line.
export function autoSegments(checks) {
  const segments = [];
  let open = false;
  for (const row of checks) {
    if (row.status !== 'listed') { open = false; continue; }
    const previous = segments.at(-1)?.at(-1);
    if (!open || !previous || Date.parse(row.checked_at) - Date.parse(previous.checked_at) > 18 * 3600000) segments.push([]);
    segments.at(-1).push(row);
    open = true;
  }
  return segments;
}

export function csvText(data, feed = null) {
  const headers = ['source', 'date', 'checked_at', 'status', 'price', 'currency', 'fare_brand', 'passengers', 'exact_itinerary', 'booking_classes', 'source_url', 'note'];
  const cell = value => `"${String(value ?? '').replaceAll('"', '""')}"`;
  const rows = [
    ...data.observations.map(row => ({source: 'United checkout', ...row})),
    ...autoChecks(feed).map(row => ({source: 'Google Flights (automatic)', date: row.date, checked_at: row.checked_at, status: row.status, price: row.price,
      currency: 'USD', fare_brand: 'Basic Economy', passengers: 1, note: `${AUTO_LABEL[row.status]}; ${row.searches ?? 0} searches`}))
  ].sort((a, b) => Date.parse(a.checked_at) - Date.parse(b.checked_at));
  return [headers.map(cell).join(','), ...rows.map(row => headers.map(key => cell(Array.isArray(row[key]) ? row[key].join('/') : row[key])).join(','))].join('\r\n') + '\r\n';
}

const currency = value => new Intl.NumberFormat('en-US', {style: 'currency', currency: 'USD', minimumFractionDigits: 2, maximumFractionDigits: 2}).format(value);
const shortDate = date => new Intl.DateTimeFormat('en-GB', {day: 'numeric', month: 'short', timeZone: 'UTC'}).format(new Date(`${date}T12:00:00Z`));
const checkTime = (date, timezone) => new Intl.DateTimeFormat('en-GB', {day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit', timeZone: timezone}).format(new Date(date));
const setText = (id, value) => { document.getElementById(id).textContent = value; };

function svgElement(name, attrs = {}, text = null) {
  const el = document.createElementNS(NS, name);
  for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
  if (text !== null) el.textContent = text;
  return el;
}

function safeSource(url) {
  try { const parsed = new URL(url); return parsed.protocol === 'https:' && (parsed.hostname === 'united.com' || parsed.hostname.endsWith('.united.com')) ? parsed.href : null; }
  catch { return null; }
}

function statusLabel(record, data) {
  if (isComparable(record, data)) return 'Verified';
  return {available: 'Not comparable', blocked: 'Check blocked', unavailable: 'Not offered', error: 'Check failed'}[record.status] || 'No quote';
}

function renderStats(data, summary, auto, feed) {
  const {latest, previous, lowest, highest, lastCheck} = summary;
  for (const [key, record] of [['latest', latest], ['lowest', lowest], ['highest', highest]]) {
    if (record) {
      setText(`${key}-price`, currency(record.price));
      setText(`${key}-date`, `${shortDate(record.date)} · ${record.date.slice(0, 4)}`);
    }
  }
  if (latest) setText('latest-date', `${checkTime(latest.checked_at, data.monitoring.timezone)} · Stockholm`);
  if (latest && previous) {
    const change = Math.round((latest.price - previous.price) * 100) / 100;
    setText('price-change', change === 0 ? '$0.00' : `${change > 0 ? '+' : '−'}${currency(Math.abs(change))}`);
    setText('change-detail', `${change === 0 ? 'Unchanged' : `${Math.abs(change / previous.price * 100).toFixed(1)}% ${change > 0 ? 'increase' : 'decrease'}`} since ${shortDate(previous.date)}`);
  }
  const ended = Date.now() >= Date.parse(data.itinerary.departure_at);
  setText('monitor-state', ended ? 'Monitoring complete' : 'Checked twice a day');
  const times = feed?.schedule?.times_local;
  setText('schedule-label', ended ? 'History preserved · Monitoring ended 19 February 2027'
    : `Through 19 February 2027 · Automatic checks at ${times?.length ? times.join(' and ') : '07:17 and 19:17'} Stockholm time, 12 hours apart`);
  if (lastCheck) {
    const verified = isComparable(lastCheck, data);
    document.getElementById('check-status').classList.toggle('verified', verified);
    const stale = !ended && Date.now() - Date.parse(lastCheck.checked_at) > 40 * 60 * 60 * 1000;
    const message = `Last United checkout check: ${checkTime(lastCheck.checked_at, data.monitoring.timezone)} Stockholm. ${verified ? 'Exact itinerary and Basic Economy total verified.' : `${statusLabel(lastCheck, data)}. ${lastCheck.note || 'No comparable quote could be verified.'}`} ${stale ? 'No checkout check in the last day and a half.' : ''}`;
    setText('check-message', message.trim());
  } else {
    setText('check-message', 'No United checkout check has been recorded yet.');
  }
  setText('quote-count', `${auto.listed.length} automatic ${auto.listed.length === 1 ? 'price' : 'prices'} · ${summary.quotes.length} verified at United`);
}

function renderAuto(data, auto, feed) {
  const tz = data.monitoring.timezone;
  const ended = Date.now() >= Date.parse(data.itinerary.departure_at);
  const panel = document.getElementById('auto-panel');
  const state = document.getElementById('auto-state');
  let tone = 'ok', label, message;
  if (auto.latest) {
    setText('auto-price', currency(auto.latest.price));
    setText('auto-detail', `Listed ${checkTime(auto.latest.checked_at, tz)} · Stockholm`);
  }
  if (auto.latest && auto.previous) {
    const change = Math.round((auto.latest.price - auto.previous.price) * 100) / 100;
    setText('auto-change', change === 0 ? 'No change' : `${change > 0 ? '+' : '−'}${currency(Math.abs(change))} since ${checkTime(auto.previous.checked_at, tz)}`);
  } else {
    setText('auto-change', 'Needs two listed prices');
  }
  setText('auto-last', auto.lastCheck ? `${checkTime(auto.lastCheck.checked_at, tz)} · ${AUTO_LABEL[auto.lastCheck.status]}` : 'None yet');
  setText('auto-next', ended ? 'Monitoring ended' : auto.next ? checkTime(auto.next, tz) : '—');
  const run = auto.lastRun;
  const overdue = !ended && auto.lastCheck && Date.now() - Date.parse(auto.lastCheck.checked_at) > 14 * 3600000;
  if (ended) { label = 'Finished'; message = 'Monitoring ended at the outbound departure. The history stays available.'; tone = 'idle'; }
  else if (run?.state === 'not_configured') { label = 'Paused'; tone = 'warn'; message = 'Automatic checks are paused: the SerpApi key has not been added to the site’s GitHub settings yet.'; }
  else if (run?.state === 'budget') { label = 'Paused'; tone = 'warn'; message = 'This month’s search allowance is used up. Checks resume on the 1st.'; }
  else if (!auto.lastCheck) { label = 'Waiting'; tone = 'idle'; message = 'No automatic check has run yet.'; }
  else if (auto.lastCheck.status === 'error') { label = 'Last check failed'; tone = 'warn'; message = 'The last lookup could not be completed. An automatic retry runs an hour after each scheduled check.'; }
  else if (overdue) { label = 'Overdue'; tone = 'warn'; message = 'The last automatic check is more than 14 hours old. GitHub may have skipped a scheduled run.'; }
  else if (auto.lastCheck.status === 'no_match') { label = 'No listing'; tone = 'idle'; message = 'Google Flights did not list United Basic Economy for all six flights at the last check.'; }
  else { label = 'Up to date'; message = 'Google Flights’ United Basic Economy price for one adult on all six flights.'; }
  state.textContent = label;
  panel.dataset.tone = tone;
  setText('auto-message', message);
}

function renderChart(data, summary, auto) {
  const svg = document.getElementById('price-chart');
  const wrap = document.getElementById('chart-wrap');
  const width = Math.max(280, Math.round(wrap.clientWidth));
  const narrow = width < 600;
  const height = narrow ? 280 : 340;
  const hasPrices = summary.quotes.length + auto.listed.length > 0;
  const margin = {left: hasPrices ? 67 : 28, right: 24, top: 35, bottom: 52};
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const fullRange = document.getElementById('chart-range').value === 'full';
  const start = dayNumber(data.monitoring.start_date);
  const end = dayNumber(data.monitoring.end_date);
  const lastRecorded = Math.max(start, ...[...data.observations, ...auto.checks].map(r => dayNumber(r.date)).filter(Number.isFinite));
  const xEnd = fullRange ? end : Math.min(end, Math.max(start + 1, lastRecorded));
  const x = day => margin.left + (day - start) / Math.max(1, xEnd - start) * plotWidth;
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
  svg.replaceChildren();
  svg.append(svgElement('title', {id: 'chart-title'}, 'Round-trip price history'));
  const desc = hasPrices ? `${auto.listed.length} automatic Google Flights prices and ${summary.quotes.length} verified daily United quotes in USD. Missing or failed checks break the lines. Full data is in the check history table.` : 'No verified fare has been recorded. The chart will show daily quotes when available. Failed checks are not prices.';
  svg.append(svgElement('desc', {id: 'chart-description'}, desc));
  const futureStart = Math.min(xEnd, Math.max(start, lastRecorded + .5));
  if (futureStart < xEnd) svg.append(svgElement('rect', {x: x(futureStart), y: margin.top, width: Math.max(0, x(xEnd) - x(futureStart)), height: plotHeight, class: 'future-fill'}));
  const at = record => Date.parse(record.checked_at) / DAY;
  const prices = [...summary.quotes, ...auto.listed].map(r => r.price);
  const min = prices.length ? Math.min(...prices) : 0;
  const max = prices.length ? Math.max(...prices) : 1;
  const pad = Math.max((max - min) * .2, max * .06, 10);
  const yMin = Math.max(0, min - pad);
  const yMax = max + pad;
  const y = value => margin.top + (yMax - value) / (yMax - yMin) * plotHeight;
  for (let i = 0; i <= 4; i++) {
    const position = margin.top + plotHeight * i / 4;
    svg.append(svgElement('line', {x1: margin.left, y1: position, x2: width - margin.right, y2: position, class: 'grid-line'}));
    if (prices.length) {
      const value = yMax - (yMax - yMin) * i / 4;
      svg.append(svgElement('text', {x: margin.left - 10, y: position + 4, 'text-anchor': 'end'}, `$${Math.round(value).toLocaleString('en-US')}`));
    }
  }
  if (prices.length) svg.append(svgElement('text', {x: margin.left, y: 17, class: 'axis-title'}, 'USD · round trip'));
  const tickCount = narrow ? 2 : 4;
  const tickDays = [...new Set(Array.from({length: tickCount + 1}, (_, i) => Math.round(start + (xEnd - start) * i / tickCount)))];
  for (const [i, day] of tickDays.entries()) {
    const date = new Date(day * DAY).toISOString().slice(0, 10);
    svg.append(svgElement('text', {x: x(day), y: height - 23, 'text-anchor': i === 0 ? 'start' : i === tickDays.length - 1 ? 'end' : 'middle'}, shortDate(date)));
  }
  const dayWithQuote = new Set([...summary.quotes, ...auto.listed].map(r => r.date));
  const attemptedDays = new Set([...data.observations, ...auto.checks].map(r => r.date));
  for (const date of attemptedDays) {
    const day = dayNumber(date);
    if (dayWithQuote.has(date) || !Number.isFinite(day) || day < start || day > xEnd) continue;
    const px = x(day), py = margin.top + plotHeight + 9;
    const mark = svgElement('g', {'aria-label': `No verified quote on ${date}`});
    mark.append(svgElement('line', {x1: px - 3, y1: py - 3, x2: px + 3, y2: py + 3, class: 'missing-mark'}), svgElement('line', {x1: px + 3, y1: py - 3, x2: px - 3, y2: py + 3, class: 'missing-mark'}));
    svg.append(mark);
  }
  for (const segment of quoteSegments(summary.quotes)) {
    if (segment.length > 1) svg.append(svgElement('polyline', {points: segment.map(r => `${x(at(r))},${y(r.price)}`).join(' '), class: 'price-line'}));
  }
  for (const quote of summary.quotes) {
    const label = `${shortDate(quote.date)} ${quote.date.slice(0, 4)}: ${currency(quote.price)}, verified round-trip Basic Economy total`;
    const dot = svgElement('circle', {cx: x(at(quote)), cy: y(quote.price), r: 4.5, class: 'price-dot', tabindex: '0', role: 'img', 'aria-label': label});
    dot.append(svgElement('title', {}, label));
    svg.append(dot);
  }
  for (const segment of autoSegments(auto.checks)) {
    if (segment.length > 1) svg.append(svgElement('polyline', {points: segment.map(r => `${x(at(r))},${y(r.price)}`).join(' '), class: 'auto-line'}));
  }
  for (const row of auto.listed) {
    const label = `${checkTime(row.checked_at, data.monitoring.timezone)}: ${currency(row.price)}, automatic Google Flights price`;
    const mark = svgElement('rect', {x: x(at(row)) - 3.5, y: y(row.price) - 3.5, width: 7, height: 7, class: 'auto-dot', tabindex: '0', role: 'img', 'aria-label': label});
    mark.append(svgElement('title', {}, label));
    svg.append(mark);
  }
  if (summary.quotes.length === 1 && !auto.listed.length) {
    const first = summary.quotes[0];
    const px = x(at(first));
    const alignRight = px > width - 125;
    svg.append(svgElement('text', {x: px + (alignRight ? -12 : 12), y: y(first.price) - 13, 'text-anchor': alignRight ? 'end' : 'start', class: 'axis-title'}, currency(first.price)));
  }
  document.getElementById('chart-empty').hidden = hasPrices;
}

function renderHistory(data, summary, auto) {
  const body = document.getElementById('history-body');
  body.replaceChildren();
  const rows = [...summary.attempts.map(record => ({kind: 'united', record})), ...auto.checks.map(record => ({kind: 'auto', record}))]
    .sort((a, b) => Date.parse(b.record.checked_at) - Date.parse(a.record.checked_at));
  if (!rows.length) {
    const row = body.insertRow(), cell = row.insertCell();
    cell.colSpan = 4;
    cell.textContent = 'No checks have been recorded yet.';
    return;
  }
  for (const {kind, record} of rows) {
    if (kind === 'auto') {
      const row = body.insertRow();
      row.className = 'auto-row';
      const dateCell = row.insertCell();
      dateCell.textContent = checkTime(record.checked_at, data.monitoring.timezone);
      const sub = document.createElement('small');
      sub.textContent = 'Stockholm time';
      dateCell.append(sub);
      row.insertCell().textContent = record.status === 'listed' ? currency(record.price) : '—';
      const badge = document.createElement('span');
      badge.className = `result-pill auto ${record.status === 'listed' ? 'available' : record.status === 'error' ? 'error' : ''}`;
      badge.textContent = AUTO_LABEL[record.status];
      row.insertCell().append(badge);
      const note = row.insertCell();
      note.className = 'history-note';
      note.textContent = {listed: 'Automatic check. Google Flights listed United Basic Economy for all six flights.', no_match: 'Automatic check. No United Basic Economy listing for all six flights.', error: 'Automatic check. The lookup could not be completed.'}[record.status];
      continue;
    }
    const verified = isComparable(record, data);
    const row = body.insertRow();
    const dateCell = row.insertCell();
    dateCell.textContent = checkTime(record.checked_at, data.monitoring.timezone);
    const dateSub = document.createElement('small');
    dateSub.textContent = 'Stockholm time';
    dateCell.append(dateSub);
    row.insertCell().textContent = verified ? currency(record.price) : '—';
    const stateCell = row.insertCell();
    const badge = document.createElement('span');
    badge.className = `result-pill ${verified ? 'available' : record.status === 'error' ? 'error' : ''}`;
    badge.textContent = verified ? 'Verified at United' : statusLabel(record, data);
    stateCell.append(badge);
    const noteCell = row.insertCell();
    noteCell.className = 'history-note';
    noteCell.textContent = record.note || (verified ? 'All six flights and the Basic Economy total verified.' : 'No comparable fare verified.');
    if (record.booking_classes?.length) {
      const classes = document.createElement('small');
      classes.textContent = `Booking classes: ${record.booking_classes.join(' / ')}`;
      noteCell.append(classes);
    }
    const source = safeSource(record.source_url);
    if (source) {
      const link = document.createElement('a');
      link.href = source;
      link.textContent = 'Source: United';
      noteCell.append(link);
    }
  }
}

async function loadFeed() {
  try {
    const response = await fetch(new URL('./api-prices.json', import.meta.url), {cache: 'no-store'});
    return response.ok ? await response.json() : null;
  } catch {
    return null;
  }
}

async function initialize() {
  try {
    const [response, feed] = await Promise.all([fetch(new URL('./data.json', import.meta.url), {cache: 'no-store'}), loadFeed()]);
    if (!response.ok) throw new Error('The saved data could not be loaded');
    const data = await response.json();
    if (data.schema_version !== 1 || !Array.isArray(data.observations) || !data.criteria || !data.monitoring || !data.itinerary || !Number.isFinite(dayNumber(data.monitoring.start_date)) || !Number.isFinite(dayNumber(data.monitoring.end_date))) throw new Error('The saved data format is not supported');
    const summary = quoteSummary(data);
    const auto = autoSummary(feed, Date.now(), Date.parse(data.itinerary.departure_at));
    renderStats(data, summary, auto, feed);
    renderAuto(data, auto, feed);
    renderHistory(data, summary, auto);
    renderChart(data, summary, auto);
    const updated = [...summary.attempts, ...auto.checks].map(r => Date.parse(r.checked_at)).filter(Number.isFinite);
    if (updated.length) setText('data-updated', `Data updated ${checkTime(Math.max(...updated), data.monitoring.timezone)} Stockholm time`);
    document.getElementById('chart-range').addEventListener('change', () => renderChart(data, summary, auto));
    if (typeof ResizeObserver !== 'undefined') new ResizeObserver(() => renderChart(data, summary, auto)).observe(document.getElementById('chart-wrap'));
    const download = document.getElementById('download-csv');
    download.disabled = data.observations.length + auto.checks.length === 0;
    download.addEventListener('click', () => {
      const url = URL.createObjectURL(new Blob(['\ufeff', csvText(data, feed)], {type: 'text/csv;charset=utf-8'}));
      const link = document.createElement('a');
      link.href = url;
      link.download = 'united-got-rno-2027-price-history.csv';
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    });
  } catch (error) {
    setText('check-message', 'The saved history could not be loaded. Please reload this page or use the source data link below.');
    const row = document.getElementById('history-body').rows[0];
    row.cells[0].textContent = 'History temporarily unavailable. The source data link remains available.';
    document.querySelector('#chart-empty strong').textContent = 'History temporarily unavailable';
    document.querySelector('#chart-empty span').textContent = 'Reload this page to try again.';
  }
}

if (typeof document !== 'undefined') {
  initialize();
}
