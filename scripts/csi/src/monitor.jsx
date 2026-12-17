import React from 'react'
import {createRoot} from 'react-dom/client'
import './monitor.css'
import Charts from './Charts'
import {number,band,rate} from './data'
import {Live} from './live'

function Monitor({data,iqRef,paused}) {
  const {frames,count,missed,bad,rejected}=data
  const last=frames.at(-1), hz=rate(frames)
  const metrics=[
    ['Receiver','ESP32-C5'],['Bandwidth','20 MHz'],['Channel',band(last.ch)],
    ['RSSI',String(last.r).replace('-','−')+' dBm'],
    ['Rate',hz==null?'—':hz.toFixed(1)+' Hz'],['Frames',number(count)]]
  return <>
    <dl className="metrics">{metrics.map(([k,v])=><div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
    <Charts frames={frames} end={last.t} paused={paused} dropped={missed} bad={bad} rejected={rejected} iqRef={iqRef}/>
  </>
}
createRoot(document.getElementById('root')).render(<Live View={Monitor}/>)
