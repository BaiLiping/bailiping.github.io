import React,{useMemo,useState} from 'react'
import {createRoot} from 'react-dom/client'
import {Info, ChevronDown, Download} from 'lucide-react'
import './sensing.css'
import {Timeline,Tones} from './Plots'
import {band, before, rate} from './data'
import {clock, detect, features, multiplier} from './detector'
import {Player} from './player'

function Status({data}) {
  const desc={Quiet:'No sustained change in the link',Motion:'Sustained change in the link',
    Calibrating:'Learning the quiet level', 'Low data':'Waiting for enough measurements'}
  return <div className={'summary '+(data.state==='Motion'?'moving':'')}>
    <div className="verdict">
      <svg viewBox="0 0 84 54" className="wave" aria-hidden="true"><path d="M3 32C12 32 10 20 16 20S23 38 29 38 35 6 42 6 49 46 56 46 61 19 68 19 74 31 81 31" fill="none" stroke="currentColor" strokeWidth="5.6" strokeLinecap="round"/></svg>
      <div><h2 aria-live="polite">{data.state}</h2><p>{desc[data.state]}</p></div>
    </div>
    <dl><dt>Motion score</dt><dd>{multiplier(data.score)}</dd></dl>
    <dl><dt>Events</dt><dd>{data.events.length}</dd></dl>
    <dl><dt>CSI rate</dt><dd>{data.rate?Math.round(data.rate)+' Hz':'—'}</dd></dl>
  </div>
}
function Events({data,select,seek}) {
  return <section className="events"><h3>Recent events</h3>
    <div className="scroll"><table><thead><tr><th>Time</th><th>Duration</th><th>Peak</th></tr></thead>
      <tbody>{data.events.slice(-10).reverse().map(e=><tr key={e.start}
        onPointerEnter={()=>select(e.start)} onPointerLeave={()=>select(null)}>
        <td><button className="event-time" title="Replay to event confirmation"
          onClick={()=>seek(e.confirmed-data.origin+.2)}>{clock(e.start-data.origin)}</button></td>
        <td>{e.end==null?'Open':clock(e.end-e.start)}{e.interrupted?'*':''}</td>
        <td>{multiplier(e.peak)}</td></tr>)}</tbody>
    </table>{!data.events.length&&<p>No events at {data.motion_on}× in this interval.</p>}</div>
  </section>
}
function Picker({name,options,unit,value,change}) {
  return <label><select aria-label={name} value={value} onChange={ev=>change(Number(ev.target.value))}>
    {options.map(v=><option key={v} value={v}>{v}{unit}</option>)}</select><ChevronDown size={18}/></label>
}
function saveScores(clip,series,threshold) {
  const {events}=detect(series,threshold)
  const origin=clip.frames[0].t
  const points=series.map(({t,score,tones,floor})=>({t:t-origin,score,tones,floor}))
  const result={channel:clip.frames[0].ch,time_unit:'seconds from first frame',
    motion_on:threshold,motion_off:threshold*.68,points,
    events:events.map(e=>({...e,start:e.start-origin,confirmed:e.confirmed-origin,end:e.end==null?null:e.end-origin}))}
  const a=document.createElement('a')
  a.href=URL.createObjectURL(new Blob([JSON.stringify(result)],{type:'application/json'}))
  a.download='csi-sensing.json'
  a.click()
  setTimeout(()=>URL.revokeObjectURL(a.href),5000)
}

function Sensing({clip,elapsed,seek}) {
  const [seconds,setSeconds]=useState(60), [threshold,setThreshold]=useState(4)
  const [help,setHelp]=useState(false), [focus,select]=useState(null)
  const frames=clip.frames, origin=frames[0].t
  const now=elapsed>=clip.duration ? frames.at(-1).t : origin+elapsed
  const series=useMemo(()=>features(frames),[frames])
  const points=series.slice(0,before(series,now)+1)
  if(points.at(-1)?.available>now) points.pop()
  const current=points.at(-1)
  const {events,moving}=detect(points,threshold)
  const recent=frames.slice(Math.max(0,before(frames,now-4)),before(frames,now)+1)
  const stale=!current || now-current.t>.6
  const state=stale?'Low data':!current.floor?'Calibrating':current.score==null?'Low data':moving?'Motion':'Quiet'
  const d={state,score:stale?null:current.score,now,origin,offset:-origin,rate:stale?null:rate(recent),
    points,events,motion_on:threshold,tones:stale?[]:current.tones}
  return <>
    <Status data={d}/>
    {current?.floor>.15&&<aside>The baseline varied substantially. These scores may be unreliable.</aside>}
    <section className="middle">
      <div className="row">
        <h2>Motion over time <button className="icon" aria-label="About motion sensing" aria-expanded={help} onClick={()=>setHelp(!help)}><Info/></button></h2>
        <div className="tools">
          <span>Threshold</span>
          <Picker name="Motion threshold" options={[1,2,3,4,5,6]} unit="×" value={threshold} change={setThreshold}/>
          <Picker name="Time window" options={[15,30,60,100]} unit=" s" value={seconds} change={setSeconds}/>
        </div>
      </div>
      {help&&<aside className="help">The first 12 seconds set a quiet baseline. Each score compares one second of variation in normalized Wi-Fi amplitudes with that baseline. Two consecutive scores at or above {threshold}× start an event. Three below {Number((threshold*.68).toFixed(2))}× end it. The bars show the interquartile range of each subcarrier as a percentage of the packet mean. Try 1× to see how small fluctuations can trigger events in an empty room. Interference and antenna movement can also change the signal. A quiet reading cannot establish that the room is empty. An asterisk marks an interrupted event.</aside>}
      <Timeline data={d} seconds={seconds} focus={focus}/>
      <div className="legend"><span><i/>Score</span><span><i/>Threshold {threshold}×</span><span><i/>Motion</span></div>
    </section>
    <div className="split">
      <section><h3>Subcarrier changes</h3><Tones tones={d.tones}/></section>
      <Events data={d} select={select} seek={seek}/>
    </div>
    <footer><span>ESP32-C5 · Ch {band(frames[0].ch)} · 20 MHz · 52 subcarriers</span>
      <button className="export" onClick={()=>saveScores(clip,series,threshold)}><Download size={16}/>Download scores</button>
    </footer>
  </>
}
createRoot(document.getElementById('root')).render(<Player View={Sensing} sensing/>)
