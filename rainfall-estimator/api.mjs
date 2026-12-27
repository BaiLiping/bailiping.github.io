// The public API uses ISO timestamps. Convert them to the same UTC model as direct SMHI responses.
import {HOUR, floorHour} from './model.mjs';

export const iso = t => new Date(t).toISOString().replace('.000Z','Z');

export function recentForecast(fc, now) {
  return Number.isFinite(fc?.issued) && fc.issued >= now - 6*HOUR && fc.issued <= now + 15*60000;
}

export function readObservations(rows) {
  return rows.map(({start_utc, precipitation_mm:mm, quality}) => {
    const start=Date.parse(start_utc);
    if (!Number.isFinite(start) || start % HOUR || !Number.isFinite(mm) || mm < 0 ||
        !['G','Y'].includes(quality)) throw Error('Invalid gauge reading');
    return {start,mm,quality};
  });
}

// Parameter 6 is an instantaneous reading at the indicated UTC hour.
export function readHumidity(archive) {
  if (archive.id!==71420 || archive.parameter!==6 || archive.interval_minutes!==60) {
    throw Error('Unexpected humidity station or parameter');
  }
  return archive.observations.map(({start_utc,relative_humidity_percent:rh,quality})=>{
    const start=Date.parse(start_utc);
    if (!Number.isFinite(start) || start%HOUR || !start_utc.endsWith('Z') ||
        !Number.isFinite(rh) || rh<0 || rh>100 || !['G','Y'].includes(quality)) {
      throw Error('Invalid humidity reading');
    }
    return {start,rh,quality};
  });
}

export function readForecast(station) {
  const issued=Date.parse(station.forecast_issued_utc);
  const rows=station.forecast.map(r => {
    const start=Date.parse(r.start_utc);
    const {precipitation_mm:mm, frozen_percent:frozen, precipitation_chance_percent:chance}=r;
    const valid=p => p===null || (Number.isFinite(p) && p>=0 && p<=100);
    if (!Number.isFinite(start) || start % HOUR || !Number.isFinite(mm) || mm<0 ||
        !valid(frozen) || !valid(chance)) throw Error('Invalid forecast');
    return {start,mm,frozen,chance};
  });
  return {issued,rows};
}

export function apiStation(data, id, now) {
  const collected=Date.parse(data.generated_at_utc);
  const station=data.stations.find(s => s.id===id);
  if (data.version!==1 || !station || !Number.isFinite(collected) ||
      collected < now-2*HOUR || collected > now+15*60000) return null;
  const obs=readObservations(station.observations);
  const prediction=readForecast(station);
  const fc=recentForecast(prediction,now) ? prediction : null;
  const pivot=floorHour(now);
  return {obs,fc,
    needGauge:obs.at(-1)?.start !== pivot-HOUR,
    needForecast:!fc || fc.issued<pivot || fc.rows.length<24};
}
