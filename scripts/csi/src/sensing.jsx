import React,{useState} from 'react'
import {createRoot} from 'react-dom/client'
import {Info, ChevronDown} from 'lucide-react'
import './sensing.css'
import {Timeline,Tones} from './Plots'
import {band, clock, multiplier} from './data'
import {Live} from './live'

function Status({data}) {
  const desc={Quiet:'No sustained change in the link',Motion:'Sustained change in the link',
    Calibrating:'Learning the quiet level', 'Low data':'Waiting for enough measurements'}
  return <div className={'summary '+(data.state==='Motion'?'moving':'')}>
    <div className="verdict">
      <svg viewBox="0 0 84 54" className="wave" aria-hidden="true"><path d="M3 32C12 32 10 20 16 20S23 38 29 38 35 6 42 6 49 46 56 46 61 19 68 19 74 31 81 31" fill="none" stroke="currentColor" strokeWidth="5.6" strokeLinecap="round"/></svg>
      <div><h2 aria-live="polite">{data.state}</h2><p>{desc[data.state]}</p></div>
    </div>
    <dl><dt>Motion score</dt><dd>{multiplier(data.score)}</dd></dl>
    <dl><dt>Events · 2 min</dt><dd>{data.events.length}</dd></dl>
    <dl><dt>CSI rate</dt><dd>{data.rate?Math.round(data.rate)+' Hz':'—'}</dd></dl>
  </div>
}
function Events({data,select}) {
  return <section className="events"><h3>Recent events</h3>
    <div className="scroll"><table><thead><tr><th>Started</th><th>Duration</th><th>Peak</th></tr></thead>
      <tbody>{data.events.slice(-10).reverse().map(e=><tr key={e.start}
        onPointerEnter={()=>select(e.start)} onPointerLeave={()=>select(null)}>
        <td>{clock(data.now-e.start)}</td>
        <td>{e.end==null?'Ongoing':(e.end-e.start).toFixed(1)+' s'}{e.interrupted?'*':''}</td>
        <td>{multiplier(e.peak)}</td></tr>)}</tbody>
    </table>{!data.events.length&&<p>No recent motion events.</p>}</div>
  </section>
}
function Sensing({data:d,paused}) {
  const [seconds,setSeconds]=useState(60)
  const [help,setHelp]=useState(false), [focus,select]=useState(null)
  const threshold=d.motion_on
  return <>
    <Status data={d}/>
    {d.unstable&&<aside>The baseline varied substantially. These scores may be unreliable.</aside>}
    <section className="middle">
      <div className="row">
        <h2>Motion over time <button className="icon" aria-label="About motion sensing" aria-expanded={help} onClick={()=>setHelp(!help)}><Info/></button></h2>
        <div className="tools">
          <label><select aria-label="Time window" value={seconds} onChange={ev=>setSeconds(Number(ev.target.value))}>
            {[15,30,60,120].map(v=><option key={v} value={v}>{v} s</option>)}</select><ChevronDown size={18}/></label>
        </div>
      </div>
      {help&&<aside className="help">Each score compares one second of variation in normalized Wi-Fi amplitudes with the receiver’s {d.calibrated?'calibrated':'automatic'} quiet baseline. Two consecutive scores at or above {threshold}× start an event. Three below {d.motion_off}× end it. The bars show the interquartile range of each subcarrier as a percentage of the packet mean. Interference and antenna movement can also change the signal. A quiet reading cannot establish that the room is empty. An asterisk marks an interrupted event.</aside>}
      <Timeline data={d} seconds={seconds} focus={focus} paused={paused}/>
      <div className="legend"><span><i/>Score</span><span><i/>Threshold {threshold}×</span><span><i/>Motion</span></div>
    </section>
    <div className="split">
      <section><h3>Subcarrier changes</h3><Tones tones={d.tones}/></section>
      <Events data={d} select={select}/>
    </div>
    <footer><span>ESP32-C5 · Ch {band(d.channel)} · 20 MHz · 52 subcarriers</span>
      <span>Local processing</span>
    </footer>
  </>
}
createRoot(document.getElementById('root')).render(<Live View={Sensing} sensing/>)
