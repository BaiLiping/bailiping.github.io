import React,{useMemo} from 'react'
import {createRoot} from 'react-dom/client'
import './monitor.css'
import Charts from './Charts'
import {number,band,rate,before,unpack} from './data'
import {Player} from './player'

function Monitor({clip,elapsed,detailRef}) {
  const frames=useMemo(()=>clip.frames.map(unpack),[clip])
  const end=elapsed>=clip.duration ? frames.at(-1).t : frames[0].t+elapsed
  const cursor=before(frames,end)
  const data=frames.slice(before(frames,end-62)+1,cursor+1)
  const last=frames[cursor], hz=rate(data)
  const metrics=[
    ['Receiver','ESP32-C5'],['Bandwidth','20 MHz'],['Channel',band(last.ch)],
    ['RSSI',String(last.r).replace('-','−')+' dBm'],
    ['Rate',hz==null?'—':hz.toFixed(1)+' Hz'],['Frames',number(cursor+1)]]
  return <>
    <dl className="metrics">{metrics.map(([k,v])=><div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
    <Charts frames={data} end={end} isReplay dropped={last.n-frames[0].n-cursor} iqRef={detailRef}/>
  </>
}
createRoot(document.getElementById('root')).render(<Player View={Monitor}/>)
