import React, { useEffect, useRef, useState } from 'react'
import { ArrowLeft, ArrowRight, Download, Pause, Play, RotateCcw, Upload, X } from 'lucide-react'
import { fileURL, readRecording, samples } from './recording'
import { number } from './data'
import './player.css'

const project = 'https://github.com/BaiLiping/ESP32-C5-WiFi-CSI'
const params = new URLSearchParams(location.search)
const initial = samples.find(s => s.id === Number(params.get('run'))) || samples[0]

function Dialog({ title, close, children }) {
  const ref = useRef()
  useEffect(() => { ref.current.showModal() }, [])
  return <dialog ref={ref} aria-label={title} onClose={close}>
    <div className="dialog-heading">
      <h2>{title}</h2><button className="icon" aria-label="Close dialog" onClick={close}><X size={21}/></button>
    </div>
    {children}
  </dialog>
}

function Library({ open, busy }) {
  const input = useRef()
  return <>
    <p>Two 100-second captures of the same empty room. Each uses 52 subcarriers on channel 44 at 5.22 GHz.</p>
    {samples.map(s => <div key={s.id} className="entry">
      <div><strong>{s.name}</strong><small>{number(s.count)} frames · 20 MHz</small></div>
      <button disabled={busy} onClick={() => open(s,0)}><Play size={15}/>Replay</button>
      {['csv','h5'].map(ext => <a key={ext} download href={fileURL(s.id,ext)}>
        <Download size={15}/>{ext==='csv'?'CSV':'HDF5'}</a>)}
    </div>)}
    <p>Open an ESP32-C5 CSV from CSI Monitor. The file stays in this tab and is never uploaded.</p>
    <input hidden ref={input} type="file" accept=".csv,text/csv" onChange={e=>{
      const file=e.target.files[0]
      if(file) open(file,0)
      e.target.value=''
    }}/>
    <button className="dark" disabled={busy} onClick={()=>input.current.click()}><Upload size={17}/>Open CSV</button>
  </>
}

function Live({ sensing, title }) {
  const link=sensing?'http://127.0.0.1:8766/':'http://127.0.0.1:8765/'
  return <>
    <p>This page replays recordings. To {sensing?'calibrate a live link or run a guided motion test':'view or record a live signal'}, connect your own ESP32-C5 and start {title} on this computer.</p>
    <p>From the <a href={project+'#ubuntu-setup'}>WiFi-CSI project</a>, run</p>
    <pre><code>{sensing?'./CSI-Sensing/start.sh':'./ESP32-C5/start.sh'}</code></pre>
    <p>If the app is running, open it below. Your live measurements stay on your computer.</p>
    <a className="dark" href={link} referrerPolicy="no-referrer">Open local {title}<ArrowRight size={17}/></a>
  </>
}

export function Player({sensing=false, View}) {
  const [clip,setClip]=useState(null), [busy,setBusy]=useState(true)
  const [error,setError]=useState(''), [modal,setModal]=useState(null)
  const [playing,setPlaying]=useState(false), [elapsed,setElapsed]=useState(0)
  const [detail,setDetail]=useState(false)
  const pending=useRef(), detailRef=useRef()
  const title=sensing?'CSI Sensing':'CSI Monitor', other=sensing?'CSI Monitor':'CSI Sensing'
  const duration=clip?.duration||0

  async function load(source,position,autoplay=true) {
    pending.current?.abort()
    const task=new AbortController()
    pending.current=task
    setBusy(true)
    setError('')
    setPlaying(false)
    try {
      const next=await readRecording(source,task.signal)
      if(task.signal.aborted) return
      setClip(next)
      setElapsed(Math.max(0,Math.min(position,next.duration)))
      setPlaying(autoplay && position<next.duration)
      setModal(null)
      window.scrollTo(0,0)
    } catch (e) {
      if(!task.signal.aborted) setError(e.message)
    } finally {
      if(!task.signal.aborted) setBusy(false)
    }
  }

  useEffect(()=>{
    const requested=params.has('t') ? Number(params.get('t')) : NaN
    load(initial,Number.isFinite(requested)?requested:65,
         !Number.isFinite(requested) && !matchMedia('(prefers-reduced-motion: reduce)').matches)
    return ()=>pending.current?.abort()
  },[])
  useEffect(()=>{
    if (!clip || !detailRef.current) return
    const watch=new IntersectionObserver(([entry])=>setDetail(entry.isIntersecting),{threshold:.35})
    watch.observe(detailRef.current)
    return ()=>watch.disconnect()
  },[clip])
  const position=useRef(0)
  useEffect(()=>{position.current=elapsed},[elapsed])
  useEffect(()=>{
    if(!playing) return
    const start=performance.now()/1000-position.current
    const timer=setInterval(()=>{
      const pos=performance.now()/1000-start
      setElapsed(Math.min(pos,duration))
      if(pos>=duration) setPlaying(false)
    },80)
    const hide=()=>{if(document.hidden)setPlaying(false)}
    document.addEventListener('visibilitychange',hide)
    return ()=>{clearInterval(timer);document.removeEventListener('visibilitychange',hide)}
  },[playing,duration])
  const toggle=()=>{
    if(elapsed>=duration) setElapsed(0)
    setPlaying(!playing)
  }
  const seek=pos=>{setPlaying(false);setElapsed(Math.min(duration,Math.max(0,pos)))}
  const show=name=>{setError('');setPlaying(false);setModal(name)}
  const otherRoute=sensing?'/csi-monitor/':'/csi-sensing/'
  const otherURL=otherRoute+(clip?.id?'?run='+clip.id+'&t='+(elapsed>=duration ? Math.ceil(duration*1000)/1000 : elapsed.toFixed(3)):'')
  const jump=()=>detailRef.current?.scrollIntoView({block:'start'})
  return <main className={sensing?'sensor':'monitor'}>
    <header>
      <h1 aria-label={title}><a className="return" href="/random-thoughts/" aria-label="Back to Random thoughts" title="Random thoughts"><ArrowLeft size={20}/></a>
        <img src="/assets/csi/icon.svg" width="46" height="36" alt=""/>{title}</h1>
      <nav aria-label="Views">
        <button className={!detail?'selected on':''} onClick={()=>window.scrollTo(0,0)}>Replay</button>
        {!sensing&&<button className={detail?'selected':''} disabled={!clip} onClick={jump}>I/Q</button>}
        <button onClick={()=>show('files')}>Recordings</button>
      </nav>
      <div className="actions">
        <button className="local" onClick={()=>show('live')}>Live setup</button>
        <button className="dark play" disabled={busy||!clip} onClick={toggle}>
          {playing?<Pause size={15} fill="currentColor"/>:elapsed>=duration?<RotateCcw size={16}/>:<Play size={15} fill="currentColor"/>}
          {playing?'Pause':elapsed>=duration?'Restart':'Play'}
        </button>
      </div>
    </header>
    {!modal&&error&&<p role="alert">{error} <button onClick={()=>show('files')}>Choose recording</button></p>}
    {busy&&!clip&&<p className="loading" role="status">Loading the ESP32-C5 recording…</p>}
    {clip&&<>
      <div className="replay">
        <b title={clip.name}>{clip.name}</b>
        <input aria-label="Replay position" type="range" min="0" max={Math.ceil(duration*10)/10} value={elapsed>=duration?Math.ceil(duration*10)/10:elapsed} step="0.1"
          aria-valuetext={elapsed.toFixed(1)+' seconds'} onChange={ev=>seek(+ev.target.value)}/>
        <span>{elapsed.toFixed(1)} / {duration.toFixed(1)} s</span>
        <a href={otherURL}>{other}<ArrowRight size={15}/></a>
      </div>
      <View clip={clip} elapsed={elapsed} detailRef={detailRef} seek={seek}/>
    </>}
    <div className="links">
      <a href="/random-thoughts/"><ArrowLeft size={15}/>Random thoughts</a>
      <a href={project}>ESP32-C5 project</a>
    </div>
    {modal&&<Dialog title={modal==='live'?'Live setup':'Recordings'} close={()=>setModal(null)}>
      {modal==='files'?<Library open={load} busy={busy}/>:<Live sensing={sensing} title={title}/>}
      {busy&&<p role="status">Loading recording…</p>}
      {error&&<p role="alert">{error}</p>}
    </Dialog>}
  </main>
}
