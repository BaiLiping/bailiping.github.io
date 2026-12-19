// Update the dated offline example for each station. Run from the site root with Node 20+.
import {readFile, writeFile} from 'node:fs/promises';
import {stations, endpoints, observations, forecast, makeWindow, HOUR} from '../rainfall-estimator/model.mjs';

const examples = {};
const folder = process.argv[2];
async function source(station, i) {
  if (folder) {
    const kind = i ? 'forecast' : 'observation';
    return JSON.parse(await readFile(folder+'/'+station.id+'-'+kind+'.json','utf8'));
  }
  const response = await fetch(endpoints(station)[i], {signal:AbortSignal.timeout(20000)});
  if (!response.ok) throw Error(station.name+' returned HTTP '+response.status);
  return response.json();
}
for (const station of stations) {
  const obs = observations(await source(station,0),station.id);
  const fc = forecast(await source(station,1));
  // Save just the 48 plotted hours and data provenance. Base the example on its issue time.
  const snapshot = makeWindow(obs,fc,fc.issued);
  if (!snapshot.rows[24].measured && snapshot.rows[24].rain !== null &&
      snapshot.rows.filter(r => r.measured && r.mm !== null).length >= 20 &&
      snapshot.rows.slice(24).every(r => r.mm !== null)) {
    examples[station.id] = {
      issued:fc.issued,
      obs:obs.filter(r => r.start >= snapshot.pivot - 24 * HOUR && r.start < snapshot.pivot),
      rows:fc.rows.filter(r => r.start >= snapshot.pivot && r.start < snapshot.pivot + 24 * HOUR)
    };
  } else throw Error('Incomplete source data for '+station.name);
}
await writeFile(new URL('../rainfall-estimator/examples.json',import.meta.url), JSON.stringify(examples)+'\n');
