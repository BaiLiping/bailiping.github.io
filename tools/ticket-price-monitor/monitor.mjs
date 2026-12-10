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

export function csvText(data) {
  const headers = ['date', 'checked_at', 'status', 'price', 'currency', 'fare_brand', 'passengers', 'exact_itinerary', 'booking_classes', 'source_url', 'note'];
  const cell = value => `"${String(value ?? '').replaceAll('"', '""')}"`;
  return [headers.map(cell).join(','), ...data.observations.map(row => headers.map(key => cell(Array.isArray(row[key]) ? row[key].join('/') : row[key])).join(','))].join('\r\n') + '\r\n';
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

function renderStats(data, summary) {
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
  setText('monitor-state', ended ? 'Monitoring complete' : 'Daily monitoring');
  const retries = data.monitoring.retry_times_local;
  const times = retries?.length
    ? `${data.monitoring.scheduled_time_local} daily · Retries at ${retries.join(' and ')} if needed`
    : `Around ${data.monitoring.scheduled_time_local}`;
  setText('schedule-label', ended ? 'History preserved · Monitoring ended 19 February 2027' : `Through 19 February 2027 · ${times} · Stockholm time`);
  if (lastCheck) {
    const verified = isComparable(lastCheck, data);
    document.getElementById('check-status').classList.toggle('verified', verified);
    const stale = !ended && Date.now() - Date.parse(lastCheck.checked_at) > 40 * 60 * 60 * 1000;
    const message = `Last check: ${checkTime(lastCheck.checked_at, data.monitoring.timezone)} Stockholm. ${verified ? 'Exact itinerary and Basic Economy total verified.' : `${statusLabel(lastCheck, data)}. ${lastCheck.note || 'No comparable quote could be verified.'}`} ${stale ? 'No recent check has been recorded.' : ''}`;
    setText('check-message', message.trim());
  } else {
    setText('check-message', 'No check has been recorded yet. The first successful check will establish the starting fare.');
  }
  setText('quote-count', `${summary.quotes.length} verified ${summary.quotes.length === 1 ? 'quote' : 'quotes'} · ${data.observations.length} ${data.observations.length === 1 ? 'check' : 'checks'}`);
}

function renderChart(data, summary) {
  const svg = document.getElementById('price-chart');
  const wrap = document.getElementById('chart-wrap');
  const width = Math.max(280, Math.round(wrap.clientWidth));
  const narrow = width < 600;
  const height = narrow ? 280 : 340;
  const margin = {left: summary.quotes.length ? 67 : 28, right: 24, top: 35, bottom: 52};
  const plotWidth = width - margin.left - margin.right;
  const plotHeight = height - margin.top - margin.bottom;
  const fullRange = document.getElementById('chart-range').value === 'full';
  const start = dayNumber(data.monitoring.start_date);
  const end = dayNumber(data.monitoring.end_date);
  const lastRecorded = Math.max(start, ...data.observations.map(r => dayNumber(r.date)).filter(Number.isFinite));
  const xEnd = fullRange ? end : Math.min(end, Math.max(start + 1, lastRecorded));
  const x = day => margin.left + (day - start) / Math.max(1, xEnd - start) * plotWidth;
  svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
  svg.replaceChildren();
  svg.append(svgElement('title', {id: 'chart-title'}, 'United round-trip price history'));
  const desc = summary.quotes.length ? `${summary.quotes.length} verified daily quotes in USD. Latest ${currency(summary.latest.price)} on ${summary.latest.date}. Lowest ${currency(summary.lowest.price)}. Highest ${currency(summary.highest.price)}. Missing days break the line. Full data is in the check history table.` : 'No verified fare has been recorded. The chart will show daily quotes when available. Failed checks are not prices.';
  svg.append(svgElement('desc', {id: 'chart-description'}, desc));
  const futureStart = Math.min(xEnd, Math.max(start, lastRecorded + .5));
  if (futureStart < xEnd) svg.append(svgElement('rect', {x: x(futureStart), y: margin.top, width: Math.max(0, x(xEnd) - x(futureStart)), height: plotHeight, class: 'future-fill'}));
  const prices = summary.quotes.map(r => r.price);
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
  const dayWithQuote = new Set(summary.quotes.map(r => r.date));
  const attemptedDays = new Set(data.observations.map(r => r.date));
  for (const date of attemptedDays) {
    const day = dayNumber(date);
    if (dayWithQuote.has(date) || !Number.isFinite(day) || day < start || day > xEnd) continue;
    const px = x(day), py = margin.top + plotHeight + 9;
    const mark = svgElement('g', {'aria-label': `No verified quote on ${date}`});
    mark.append(svgElement('line', {x1: px - 3, y1: py - 3, x2: px + 3, y2: py + 3, class: 'missing-mark'}), svgElement('line', {x1: px + 3, y1: py - 3, x2: px - 3, y2: py + 3, class: 'missing-mark'}));
    svg.append(mark);
  }
  for (const segment of quoteSegments(summary.quotes)) {
    if (segment.length > 1) svg.append(svgElement('polyline', {points: segment.map(r => `${x(dayNumber(r.date))},${y(r.price)}`).join(' '), class: 'price-line'}));
  }
  for (const quote of summary.quotes) {
    const label = `${shortDate(quote.date)} ${quote.date.slice(0, 4)}: ${currency(quote.price)}, verified round-trip Basic Economy total`;
    const dot = svgElement('circle', {cx: x(dayNumber(quote.date)), cy: y(quote.price), r: 4.5, class: 'price-dot', tabindex: '0', role: 'img', 'aria-label': label});
    dot.append(svgElement('title', {}, label));
    svg.append(dot);
  }
  if (summary.quotes.length === 1) {
    const first = summary.quotes[0];
    const px = x(dayNumber(first.date));
    const alignRight = px > width - 125;
    svg.append(svgElement('text', {x: px + (alignRight ? -12 : 12), y: y(first.price) - 13, 'text-anchor': alignRight ? 'end' : 'start', class: 'axis-title'}, currency(first.price)));
  }
  document.getElementById('chart-empty').hidden = summary.quotes.length > 0;
}

function renderHistory(data, summary) {
  const body = document.getElementById('history-body');
  body.replaceChildren();
  if (!summary.attempts.length) {
    const row = body.insertRow(), cell = row.insertCell();
    cell.colSpan = 4;
    cell.textContent = 'No checks have been recorded yet.';
    return;
  }
  for (const record of [...summary.attempts].reverse()) {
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
    badge.textContent = statusLabel(record, data);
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

async function initialize() {
  try {
    const response = await fetch(new URL('./data.json', import.meta.url), {cache: 'no-store'});
    if (!response.ok) throw new Error('The saved data could not be loaded');
    const data = await response.json();
    if (data.schema_version !== 1 || !Array.isArray(data.observations) || !data.criteria || !data.monitoring || !data.itinerary || !Number.isFinite(dayNumber(data.monitoring.start_date)) || !Number.isFinite(dayNumber(data.monitoring.end_date))) throw new Error('The saved data format is not supported');
    const summary = quoteSummary(data);
    renderStats(data, summary);
    renderHistory(data, summary);
    renderChart(data, summary);
    document.getElementById('chart-range').addEventListener('change', () => renderChart(data, summary));
    if (typeof ResizeObserver !== 'undefined') new ResizeObserver(() => renderChart(data, summary)).observe(document.getElementById('chart-wrap'));
    const download = document.getElementById('download-csv');
    download.disabled = data.observations.length === 0;
    download.addEventListener('click', () => {
      const url = URL.createObjectURL(new Blob(['\ufeff', csvText(data)], {type: 'text/csv;charset=utf-8'}));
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

async function showApiListing() {
  const panel = document.getElementById('api-listing');
  if (!panel) return;
  let feed;
  try {
    const response = await fetch(new URL('./api-prices.json', import.meta.url), {cache: 'no-store'});
    if (!response.ok) return;
    feed = await response.json();
  } catch {
    return;
  }
  if (feed?.schema_version !== 1 || feed.source !== 'Google Flights via SerpApi' || feed.currency !== 'USD' || !Array.isArray(feed.checks)) return;
  const checks = feed.checks.filter(row => Number.isFinite(Date.parse(row?.checked_at)) &&
    (row.status === 'listed' ? Number.isFinite(row.price) && row.price > 0 : ['error', 'no_match'].includes(row.status)));
  const latest = checks.at(-1);
  if (!latest) return;
  const listed = checks.filter(row => row.status === 'listed').at(-1);
  if (listed) {
    const amount = new Intl.NumberFormat('en-US', {style: 'currency', currency: 'USD', minimumFractionDigits: 0, maximumFractionDigits: 2}).format(listed.price);
    setText('api-offer', amount + ' round trip · ' + checkTime(listed.checked_at, 'Europe/Stockholm') + ' Stockholm');
  } else {
    document.getElementById('api-offer').hidden = true;
  }
  if (latest.status === 'listed') {
    setText('api-check', 'United’s Basic Economy listing for one adult on all six flights, via SerpApi.');
  } else {
    const detail = latest.status === 'no_match' ? 'No matching United Basic Economy listing was returned.' : 'The API lookup could not be completed.';
    setText('api-check', checkTime(latest.checked_at, 'Europe/Stockholm') + ' Stockholm. ' + detail);
  }
  panel.hidden = false;
}

if (typeof document !== 'undefined') {
  initialize();
  showApiListing();
}
