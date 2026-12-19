// Coordinates of public SMHI gauges, also used to query the nearest SNOW model grid point.
export const stations = [
  { id: 71420, name: 'Göteborg A', lat: 57.7156, lon: 11.9924 },
  { id: 107420, name: 'Gävle A', lat: 60.7161, lon: 17.1607 },
  { id: 162860, name: 'Luleå-Kallax Flygplats', lat: 65.543, lon: 22.124 },
  { id: 52350, name: 'Malmö A', lat: 55.5715, lon: 13.0708 },
  { id: 98230, name: 'Stockholm-Observatoriekullen A', lat: 59.3417, lon: 18.0549 },
  { id: 97510, name: 'Uppsala Aut', lat: 59.8471, lon: 17.632 },
  { id: 71380, name: 'Vinga A', lat: 57.6322, lon: 11.6048 },
  { id: 78400, name: 'Visby Flygplats', lat: 57.6678, lon: 18.3516 }
];
export const HOUR = 3600000;
export const floorHour = t => Math.floor(t / HOUR) * HOUR;
export function endpoints({id, lon, lat}) {
  return [
    'https://opendata-download-metobs.smhi.se/api/version/latest/parameter/7/station/' + id + '/period/latest-day/data.json',
    'https://opendata-download-metfcst.smhi.se/api/category/snow1g/version/1/geotype/point/lon/' + lon + '/lat/' + lat + '/data.json'
  ];
}

const valid = x => Number.isFinite(x) && x >= 0;
const percent = x => valid(x) && x <= 100;

// SMHI parameter 7 is the accumulation during the hour ending at "date".
// Keep UTC internally so both occurrences of a repeated local hour survive DST.
export function observations(data, id) {
  if (Number(data?.station?.key) !== id || Number(data?.parameter?.key) !== 7) throw Error('Wrong station or parameter');
  return data.value.flatMap(({date, value, quality}) => {
    const mm = typeof value === 'string' && value.trim() ? Number(value) : value;
    if (!valid(mm) || !valid(date) || date % HOUR || !['G','Y'].includes(quality)) return [];
    return [{ start: date - HOUR, mm, quality }];
  });
}

export function liquid(mm, frozen) {
  if (!valid(mm)) return null;
  if (mm === 0) return 0; // SMHI uses a frozen-share sentinel of −9 in dry intervals.
  return percent(frozen) ? mm * (100 - frozen) / 100 : null;
}

export function forecast(data) {
  const issued = Date.parse(data?.createdTime);
  if (!valid(issued)) throw Error('Invalid forecast time');
  const rows = data.timeSeries.flatMap(row => {
    const start = Date.parse(row.intervalParametersStartTime);
    const end = Date.parse(row.time);
    const d = row.data;
    const mm = d?.precipitation_amount_mean;
    // The later SNOW intervals can span several hours. Never present those totals as an hourly reading.
    if (!valid(start) || start % HOUR || end - start !== HOUR || !valid(mm)) return [];
    const frozen = d.precipitation_frozen_part;
    const chance = d.probability_of_precipitation;
    return [{ start, mm, frozen: percent(frozen) ? frozen : null, chance: percent(chance) ? chance : null }];
  });
  return {issued, rows};
}

export function makeWindow(obs, fc, now) {
  const pivot = floorHour(now);
  const recent = new Map(obs.map(r => [r.start, r]));
  const future = new Map(fc.rows.map(r => [r.start, r]));
  const rows = Array.from({length:48}, (_, i) => {
    const start = pivot + (i - 24) * HOUR;
    const measured = i < 24;
    const r = (measured ? recent : future).get(start);
    return {
      start, measured, mm:r?.mm ?? null, rain:measured ? null : liquid(r?.mm, r?.frozen),
      frozen:r?.frozen ?? null, chance:r?.chance ?? null, quality:r?.quality ?? null
    };
  });
  return {rows, pivot, issued:fc.issued, asOf:now};
}

export function total(rows, key) {
  const values = rows.map(r => r[key]).filter(valid);
  return {sum: values.length ? values.reduce((a,b) => a+b, 0) : null, count:values.length};
}

// ITU-R P.838-3, Tables 1 and 3. Horizontal path and horizontal polarization.
// Frequency is in GHz. Coefficients describe direct attenuation by rain alone.
function curve(x, m, c, terms) {
  return terms.reduce((a, [gain, center, width]) =>
    a + gain * Math.exp(-Math.pow((x-center)/width, 2)), m*x+c);
}

export function coefficients(ghz) {
  if (!(ghz >= 1 && ghz <= 1000)) throw new RangeError('Frequency out of model range');
  const x = Math.log10(ghz);
  const k = 10 ** curve(x, -.18961, .71147, [
    [-5.33980, -.10008, 1.13098], [-.35351, 1.26970, .45400],
    [-.23789, .86036, .15354], [-.94158, .64552, .16817]
  ]);
  const alpha = curve(x, .67849, -1.95537, [
    [-.14318, 1.82442, -.55187], [.29591, .77564, .19822],
    [.32177, .63773, .13164], [-5.37610, -.96230, 1.47828], [16.1721, -3.29980, 3.43990]
  ]);
  return {k, alpha};
}
export function attenuation(rate, km, {k,alpha}) {
  return valid(rate) && valid(km) && km > 0 ? km * k * rate ** alpha : null;
}
export function rainFromLoss(loss, km, {k,alpha}) {
  return valid(loss) && valid(km) && km > 0 ? (loss / (km * k)) ** (1 / alpha) : null;
}
