// Embed an initial comparison for readers with a slow connection, unavailable
// gauge/LTE feeds or blocked scripts. Run after updating the release snapshot.
import {readFile, writeFile} from 'node:fs/promises';
import {joinHours,windowRows,values,names,freq} from '../rainfall-estimator/comparison-data.mjs';

const file=name=>new URL('../rainfall-estimator/'+name,import.meta.url);
const read=async name=>JSON.parse(await readFile(file(name),'utf8'));
const lte=await read('api/lte.json');
const gauge=await read('api/history/71420.json');
const rows=joinHours(gauge,lte);
const snapshot={
  start_utc:new Date(rows[0].start).toISOString(),
  mm:rows.map(r=>r.mm),
  provisional:rows.flatMap((r,i)=>r.quality==='Y'?[i]:[]),
  lte
};
const fmt=new Intl.DateTimeFormat('en-GB',{timeZone:'Europe/Stockholm',
  day:'numeric',month:'short',hour:'2-digit',minute:'2-digit',timeZoneName:'short'});
const htmlText=s=>s.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const recorded=windowRows(rows,'recorded').reverse();
const body=recorded.slice(0,24).map(row=>{
  const signals=row.signals.map(s=>{
    const {signal,unit}=values(s,'input','0');
    return htmlText(names[s.kind]+' · '+freq(s)+' · '+(signal===null?'—':signal.toFixed(2)+' '+unit));
  }).join('<br>');
  const mm=row.mm!==null?row.mm.toFixed(1)+' mm':row.pending?'Pending':'Missing';
  return '            <tr><td>'+fmt.format(row.start)+(row.partial?' · Partial':'')+
    '</td><td>'+mm+'</td><td>'+signals+'</td></tr>';
}).join('\n');
const date=new Date(recorded[0].start).toISOString().slice(0,10);
const markup=[
  '      <!-- comparison snapshot -->',
  '      <div id="lte-fallback">',
  '        <p>Saved comparison through '+date+' · Göteborg A. Signal levels show ESP32 input or Xiaomi RX0.</p>',
  '        <table>',
  '          <thead><tr><th>Hour starting</th><th>Precipitation</th><th>Median signal by carrier</th></tr></thead>',
  '          <tbody>',body,'          </tbody>',
  '        </table>',
  '        <p><a href="api/lte.json">Latest LTE measurements</a> · <a href="api/history/71420.json">SMHI observations</a></p>',
  '      </div>',
  '      <script type="application/json" id="lte-snapshot">'+JSON.stringify(snapshot).replaceAll('<','\\u003c')+'</script>',
  '      <!-- end comparison snapshot -->'
].join('\n');
const html=await readFile(file('index.html'),'utf8');
const range=/      <!-- comparison snapshot -->[\s\S]*?<!-- end comparison snapshot -->/;
if (!range.test(html)) throw Error('Missing comparison snapshot markers');
await writeFile(file('index.html'),html.replace(range,()=>markup));
