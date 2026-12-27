// Run from the repository root with Node 22+. Only public SMHI weather data is collected.
import {mkdir,readFile,writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {fileURLToPath,pathToFileURL} from 'node:url';
import {setTimeout as delay} from 'node:timers/promises';
import {stations,endpoints,observations,forecast,makeWindow,HOUR,floorHour} from '../rainfall-estimator/model.mjs';
import {iso,readForecast,readObservations,readHumidity,recentForecast} from '../rainfall-estimator/api.mjs';

const apiDir=fileURLToPath(new URL('../rainfall-estimator/api/',import.meta.url));
const source={
  provider:'SMHI Open Data', license:'https://creativecommons.org/licenses/by/4.0/',
  observations:'https://opendata.smhi.se/metobs/resources/data',
  forecast:'https://opendata.smhi.se/metfcst/snow1gv1/parameters'
};

async function fetchJSON(url) {
  for (let attempt=0;;attempt++) {
    try {
      const response=await fetch(url,{signal:AbortSignal.timeout(12000)});
      if (!response.ok) throw Error('HTTP '+response.status);
      return await response.json();
    } catch (error) {
      if (attempt===2) throw error;
      await delay(1000*2**attempt);
    }
  }
}

const gaugeRow=({start,mm,quality}) => ({start_utc:iso(start),precipitation_mm:mm,quality});
const forecastRow=({start,mm,rain,frozen,chance}) => ({
  start_utc:iso(start),precipitation_mm:mm,estimated_rain_mm:rain===null?null:Number(rain.toFixed(5)),
  frozen_percent:frozen,precipitation_chance_percent:chance
});

// Re-read overlapping periods to pick up SMHI corrections without dropping older hours.
// The latest-day feed takes precedence over the slower monthly cache.
function mergeReadings(previous, incoming, endExclusive) {
  const hours=new Map(previous.map(row=>[row.start,row]));
  for (const row of incoming) if (row.start<endExclusive) hours.set(row.start,row);
  return [...hours.values()].sort((a,b)=>a.start-b.start);
}

// One entry per line keeps the archive diff small when adding a reading.
function historyJSON(metadata,rows) {
  const header=JSON.stringify({...metadata,interval_minutes:60}).slice(0,-1);
  return header+',"observations":[\n'+rows.map(r=>JSON.stringify(r)).join(',\n')+'\n]}\n';
}

async function readJSON(path) {
  try {
    return JSON.parse(await readFile(path,'utf8'));
  } catch (error) {
    if (error.code==='ENOENT') return null;
    throw error;
  }
}

// The LTE comparison uses only Göteborg A. Never apply the rain gauge's
// one-hour offset to relative humidity, even while the LTE hour is open.
export async function collectHumidity({directory=apiDir,now=Date.now(),get=fetchJSON,warn=console.warn}={}) {
  const file=join(directory,'humidity.json');
  const station=stations.find(s=>s.id===71420);
  const url='https://opendata-download-metobs.smhi.se/api/version/latest/parameter/6/station/'+station.id+'/period/';
  const previous=await readJSON(file);
  const saved=previous?readHumidity(previous):[];
  const pivot=floorHour(now);
  if (previous && (!saved.length || saved.at(-1).start>pivot)) throw Error('Incomplete or newer humidity archive');
  let backfill=previous?.last_backfill_utc;
  async function fetchPeriod(period) {
    try {
      const data=await get(url+period+'/data.json');
      if (Number(data.station?.key)!==station.id || Number(data.parameter?.key)!==6) throw Error('Wrong station or parameter');
      const rows=[];
      for (const {date:start,value,quality} of data.value) {
        const rh=typeof value==='string' && value.trim()?Number(value):value;
        if (Number.isFinite(start) && start>=0 && start<=pivot && !(start%HOUR) &&
            Number.isFinite(rh) && rh>=0 && rh<=100 && ['G','Y'].includes(quality)) rows.push({start,rh,quality});
      }
      if (!rows.some(r=>r.start>pivot-24*HOUR)) throw Error('No recent observations');
      return rows;
    } catch (error) {
      warn(station.name+' humidity '+period+': '+error.message);
      return [];
    }
  }
  const [months,day]=await Promise.all([
    backfill?.slice(0,10)===iso(now).slice(0,10)?[]:fetchPeriod('latest-months'),
    fetchPeriod('latest-day')
  ]);
  if (!months.length && !day.length) {
    if (!saved.length) throw Error('No humidity archive available');
    return saved.length;
  }
  if (months.length) backfill=iso(now);
  const rows=mergeReadings(saved,[...months,...day],pivot+HOUR);
  const metadata={...station,parameter:6,source:{provider:source.provider,license:source.license,
    observations:url+'latest-months/data.json'},last_backfill_utc:backfill??null};
  await mkdir(directory,{recursive:true});
  await writeFile(file,historyJSON(metadata,rows.map(({start,rh,quality})=>({
    start_utc:iso(start),relative_humidity_percent:rh,quality
  }))));
  return rows.length;
}

export async function collect({directory=apiDir, now=Date.now(), get=fetchJSON, warn=console.warn}={}) {
  const pivot=floorHour(now);
  const today=iso(now).slice(0,10);
  const latestPath=join(directory,'latest.json');
  const previous=await readJSON(latestPath);
  if (previous && (previous.version!==1 || Date.parse(previous.generated_at_utc)>now)) {
    throw Error('Unexpected or newer API snapshot');
  }
  const summaries=[], files=new Map(), csv=[];
  let successes=0;
  for (const station of stations) {
    const {id}=station;
    const prior=previous?.stations.find(s=>s.id===id);
    const historyPath='history/'+id+'.json';
    const archive=await readJSON(join(directory,historyPath));
    if ((prior && !archive) || (archive && (archive.id!==id || !archive.observations.length ||
        (prior && archive.observations.length!==prior.history_count)))) {
      throw Error('Incomplete archive for '+id);
    }
    const saved=readObservations(archive?.observations ?? []);
    const [day,point]=endpoints(station);
    const monthly=day.replace('/latest-day/','/latest-months/');
    // Retry an unsuccessful daily backfill on the next run, including after a long interruption.
    let backfill=prior?.last_backfill_utc ?? null;
    const feeds={gauge:day,forecast:point};
    if (!saved.length || backfill?.slice(0,10)!==today) feeds.backfill=monthly;
    const results={};
    const failed=[];
    await Promise.all(Object.entries(feeds).map(async ([name,url])=>{
      try {
        const data=await get(url);
        if (name==='forecast') {
          const fc=forecast(data);
          if (!recentForecast(fc,now) || !fc.rows.some(r=>r.start===pivot)) throw Error('outdated forecast');
          results.forecast=fc;
        } else {
          const obs=observations(data,id).filter(r=>r.start<pivot);
          if (!obs.some(r=>r.start>=pivot-24*HOUR)) throw Error('no recent observations');
          results[name]=obs;
        }
        successes++;
      } catch (error) {
        failed.push(name);
        warn(station.name+' '+name+': '+error.message);
      }
    }));
    if (results.backfill) backfill=iso(now);
    const history=mergeReadings(saved,[...(results.backfill ?? []),...(results.gauge ?? [])],pivot);
    if (!history.length) throw Error('No gauge archive available for '+id);
    const old=prior && readForecast(prior);
    let fc=results.forecast;
    if (recentForecast(old,now) && (!fc || old.issued>fc.issued)) fc=old;
    const current=makeWindow(history.slice(-24),fc ?? {issued:null,rows:[]},now);
    const rows=history.map(gaugeRow);
    files.set(historyPath,historyJSON({...station,source},rows));
    for (const r of history) csv.push([id,iso(r.start),iso(r.start+HOUR),r.mm,r.quality]);
    const measured=current.rows.slice(0,24).filter(r=>r.mm!==null);
    const predicted=current.rows.slice(24).filter(r=>r.mm!==null);
    summaries.push({...station,
      history_url:'/rainfall-estimator/api/'+historyPath,
      history_count:history.length,history_start_utc:rows[0].start_utc,
      latest_observation_end_utc:iso(history.at(-1).start+HOUR),
      last_backfill_utc:backfill,unavailable_feeds:failed.sort(),
      forecast_issued_utc:fc?iso(fc.issued):null,
      observations:measured.map(gaugeRow),forecast:predicted.map(forecastRow)
    });
  }
  if (!successes) throw Error('All SMHI requests failed. Keeping the last successful collection.');
  csv.sort((a,b)=>a[1].localeCompare(b[1]) || a[0]-b[0]);
  files.set('observations.csv','station_id,start_utc,end_utc,precipitation_mm,quality\n'+csv.map(r=>r.join(',')).join('\n')+'\n');
  const next={version:1,generated_at_utc:iso(now),forecast_start_utc:iso(pivot),interval_minutes:60,
    source,history_csv_url:'/rainfall-estimator/api/observations.csv',history_count:csv.length,stations:summaries};
  // A retry within the same hour with identical data should not cause another Pages deployment.
  if (previous && JSON.stringify({...next,generated_at_utc:previous.generated_at_utc})===JSON.stringify(previous)) {
    next.generated_at_utc=previous.generated_at_utc;
  }
  files.set('latest.json',JSON.stringify(next,null,2)+'\n');
  await mkdir(join(directory,'history'),{recursive:true});
  for (const [file,body] of files) await writeFile(join(directory,file),body);
  return next;
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href===import.meta.url) {
  const [data,humidityCount]=await Promise.all([collect(),collectHumidity()]);
  console.log('Göteborg A',humidityCount,'archived SMHI humidity readings');
  console.log(data.generated_at_utc,data.history_count,'archived SMHI gauge readings');
  for (const s of data.stations) {
    console.log(s.name,s.history_count,'total,',s.observations.length,'recent,',s.forecast.length,'forecast hours');
  }
}
