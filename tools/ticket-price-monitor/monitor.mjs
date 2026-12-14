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


export function autoChecks(feed) {
  if (feed?.schema_version !== 3 || feed.currency !== 'USD' || !Array.isArray(feed.checks)) return [];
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
  const checks = autoChecks(feed).filter(row => row.provider !== SEARCH_PROVIDER);
  for (let offset = 0; offset < 3; offset++) {
    const date = new Date(Date.parse(`${today}T12:00:00Z`) + offset * DAY).toISOString().slice(0, 10);
    for (const time of [...schedule.times_local].sort()) {
      const at = zoneInstant(date, time, schedule.timezone);
      const slot = Number(time.slice(0, 2)) < 12 ? 'morning' : 'evening';
      const attempts = checks.filter(row => row.date === date && row.slot === slot);
      if (attempts.length >= 2 || attempts.some(row => row.status === 'listed')) continue;
      if (at > now && !attempts.length) return at < endsAt ? at : null;
      const retry = at + schedule.retry_after_minutes * 60000;
      if (attempts.length === 1 && retry > now && retry < endsAt) return retry;
    }
  }
  return null;
}

// Prices read by hand from United's search results (round trip, Basic Economy, the
// tracked outbound with United's cheapest return) share the feed but are not
// automatic checks, so they never hide a failed automatic check.
const SEARCH_PROVIDER = 'united_search';

export function autoSummary(feed, now = Date.now(), endsAt = Infinity) {
  const checks = autoChecks(feed).filter(row => row.provider !== SEARCH_PROVIDER);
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

// Every trustworthy price, from both the automatic checks and the United checkout
// checks, on one timeline.
export function pricePoints(data, feed) {
  const united = data.observations.filter(row => isComparable(row, data)).map(row => ({at: Date.parse(row.checked_at), price: row.price, source: 'United checkout'}));
  const automatic = autoChecks(feed).filter(row => row.status === 'listed').map(row => ({at: Date.parse(row.checked_at), price: row.price,
    source: row.provider === SEARCH_PROVIDER ? 'United search' : 'Google Flights listing'}));
  return [...united, ...automatic].sort((a, b) => a.at - b.at);
}

// A gap of more than 30 hours without a price breaks the line.
export function priceSegments(points) {
  const segments = [];
  for (const point of points) {
    const previous = segments.at(-1)?.at(-1);
    if (!previous || point.at - previous.at > 30 * 3600000) segments.push([]);
    segments.at(-1).push(point);
  }
  return segments;
}

export function priceStatus(data, feed, now = Date.now()) {
  const ended = now >= Date.parse(data.itinerary.departure_at);
  const auto = autoSummary(feed, now, Date.parse(data.itinerary.departure_at));
  const last = auto.lastCheck;
  let warning = null;
  if (!ended) {
    if (!feed || feed.schema_version !== 3 || !Array.isArray(feed.checks)) warning = 'The automatic price history could not be loaded.';
    else if (last?.status === 'error') warning = 'The last automatic check failed. The last recorded price is shown.';
    else if (last?.status === 'no_match') warning = 'The last automatic check found no price for these flights.';
    else if (last && now - Date.parse(last.checked_at) > 14 * 3600000) warning = 'The automatic check is overdue.';
  }
  return {ended, auto, warning};
}

const money = value => new Intl.NumberFormat('en-US', {style: 'currency', currency: 'USD', maximumFractionDigits: 0}).format(value);
const pointPrice = point => point.source === 'United checkout'
  ? new Intl.NumberFormat('en-US', {style: 'currency', currency: 'USD'}).format(point.price)
  : money(point.price);
const when = (ms, tz) => new Intl.DateTimeFormat('en-GB', {day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit', timeZone: tz}).format(new Date(ms));
const shortDay = ms => new Intl.DateTimeFormat('en-GB', {day: 'numeric', month: 'short', timeZone: 'Europe/Stockholm'}).format(new Date(ms));
const setText = (id, value) => { document.getElementById(id).textContent = value; };

function svgElement(name, attrs = {}, text = null) {
  const el = document.createElementNS(NS, name);
  for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
  if (text !== null) el.textContent = text;
  return el;
}

function renderSummary(data, points, status) {
  const tz = data.monitoring.timezone;
  const latest = points.at(-1);
  if (latest) {
    setText('price', pointPrice(latest));
    const previous = points.at(-2);
    const first = points[0];
    const change = (from, label) => {
      const diff = Math.round(latest.price - from.price);
      return diff === 0 ? `unchanged ${label}` : `${diff > 0 ? '+' : '−'}${money(Math.abs(diff))} ${label}`;
    };
    // A rounded listing and a checkout amount can differ on the same day.
    // Label the other price instead of reporting that as a fare movement.
    const comparison = previous && previous.source !== latest.source
      ? `${previous.source} ${pointPrice(previous)}`
      : previous && change(previous, 'since the last check');
    setText('change', previous ? `${comparison} · ${change(first, `since ${shortDay(first.at)}`)}` : 'First recorded price');
  }
  const last = status.auto.lastCheck;
  const parts = [];
  if (latest) parts.push(`${latest.source} · ${when(latest.at, tz)}`);
  if (status.ended) parts.push('Monitoring ended at departure');
  else if (status.auto.next) parts.push(`Next check ${when(status.auto.next, tz)} (Stockholm time)`);
  setText('checked', parts.join(' · '));
  const warning = document.getElementById('warning');
  warning.hidden = !status.warning;
  warning.textContent = status.warning || '';
  if (!last && !latest) setText('checked', 'No price recorded yet.');
}

function renderChart(data, points) {
  const svg = document.getElementById('price-chart');
  const wrap = document.getElementById('chart-wrap');
  const width = Math.max(280, Math.round(wrap.clientWidth));
  const narrow = width < 600;
  const height = narrow ? 260 : 340;
  const margin = {left: 58, right: 18, top: 20, bottom: 40};
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const start = Date.parse(`${data.monitoring.start_date}T00:00:00+01:00`);
  const end = Math.max(start + DAY, points.at(-1)?.at ?? start, Date.now()) + DAY / 2;
  const x = t => margin.left + (t - start) / (end - start) * plotWidth;
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
  svg.replaceChildren(svgElement('title', {}, 'Round-trip price over time'));
  document.getElementById('chart-empty').hidden = points.length > 0;
  if (!points.length) return;
  const prices = points.map(p => p.price);
  const min = Math.min(...prices), max = Math.max(...prices);
  const pad = Math.max((max - min) * .25, 15);
  const yMin = Math.max(0, min - pad), yMax = max + pad;
  const y = v => margin.top + (yMax - v) / (yMax - yMin) * plotHeight;
  for (let i = 0; i <= 4; i++) {
    const value = yMax - (yMax - yMin) * i / 4;
    const py = y(value);
    svg.append(svgElement('line', {x1: margin.left, y1: py, x2: width - margin.right, y2: py, class: 'grid-line'}));
    svg.append(svgElement('text', {x: margin.left - 8, y: py + 4, 'text-anchor': 'end'}, money(value)));
  }
  const ticks = narrow ? 3 : 5;
  for (let i = 0; i <= ticks; i++) {
    const t = start + (end - start) * i / ticks;
    svg.append(svgElement('text', {x: x(t), y: height - 14, 'text-anchor': i === 0 ? 'start' : i === ticks ? 'end' : 'middle'}, shortDay(t)));
  }
  for (const segment of priceSegments(points)) {
    if (segment.length > 1) svg.append(svgElement('polyline', {points: segment.map(p => `${x(p.at)},${y(p.price)}`).join(' '), class: 'price-line'}));
  }
  for (const point of points) {
    const label = `${point.source} · ${when(point.at, data.monitoring.timezone)} · ${pointPrice(point)}`;
    const dot = svgElement('circle', {cx: x(point.at), cy: y(point.price), r: 4, class: 'price-dot', tabindex: '0', role: 'img', 'aria-label': label});
    dot.append(svgElement('title', {}, label));
    svg.append(dot);
  }
}

async function load(name) {
  try {
    const response = await fetch(new URL(`./${name}`, import.meta.url), {cache: 'no-store'});
    return response.ok ? await response.json() : null;
  } catch {
    return null;
  }
}

async function initialize() {
  const [data, feed] = await Promise.all([load('data.json'), load('api-prices.json')]);
  if (!data?.itinerary || !Array.isArray(data.observations)) {
    setText('checked', 'The price history could not be loaded. Please reload the page.');
    return;
  }
  const points = pricePoints(data, feed);
  renderSummary(data, points, priceStatus(data, feed));
  renderChart(data, points);
  if (typeof ResizeObserver !== 'undefined') new ResizeObserver(() => renderChart(data, points)).observe(document.getElementById('chart-wrap'));
}

if (typeof document !== 'undefined') initialize();
