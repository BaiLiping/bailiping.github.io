import React,{useEffect,useRef,useState} from 'react'
import {ArrowLeft,ArrowRight,Pause,Play,Radio,Unplug} from 'lucide-react'
import {subscribe} from './stream.js'
import './live.css'

const project='https://github.com/BaiLiping/ESP32-C5-WiFi-CSI'
const sessionKey='csi-live-view'
const progress=['connecting','waiting','reconnecting']
const messages={
  connecting:'Allow access to this computer if your browser asks.',
  waiting:'The local service is ready. Waiting for the ESP32-C5 to stream measurements.',
  reconnecting:'The connection was interrupted. Reconnecting…',
  unavailable:'Could not reach the local service. Check that it is running and allow local network access in your browser’s site settings.',
  disabled:'Website access is disabled in the local service. Start it with the --web option below.',
  offline:'No fresh measurements arrived. Check the USB connection and the receiver’s Wi-Fi link.'
}
function remember(value){
  try{
    if(value) sessionStorage.setItem(sessionKey,'connected')
    else sessionStorage.removeItem(sessionKey)
  } catch { /* The Connect button also works when storage is disabled. */ }
}
function returning(){
  try{return sessionStorage.getItem(sessionKey)==='connected'}catch{return false}
}

function Connection({sensing,state,connect,cancel}){
  const pending=progress.includes(state), failed=!pending&&state!=='idle'
  const title=failed?'Receiver unavailable':pending?'Connecting to the receiver':'Connect your ESP32-C5'
  return <section className="connection" aria-label="Local receiver">
    <Radio aria-hidden="true" size={48} strokeWidth={1.7}/>
    <h2>{title}</h2>
    <p role={failed?'alert':'status'}>{messages[state] ||
      (sensing?'Watch for motion using changes across 52 Wi-Fi subcarriers.':
        'Inspect live Wi-Fi amplitude, phase and I/Q across 52 subcarriers.')}</p>
    {!pending&&<p>The board must be connected by USB to this computer. Allow local network access if prompted.</p>}
    <button className="primary" onClick={pending?cancel:connect}>
      {pending?'Cancel':failed?'Try again':'Connect'}{!pending&&<ArrowRight size={18}/>}
    </button>
    <details key={failed?'problem':'setup'} open={failed}>
      <summary>Receiver setup</summary>
      <p>On Ubuntu, follow the <a href={project+'#ubuntu-setup'}>ESP32-C5 setup guide</a>. From the project folder, start both local services with</p>
      <code>./CSI-Sensing/start.sh --web</code>
      <p>Live viewing is read-only. Measurements stay on this computer. To turn off website access, run <code>./CSI-Sensing/start.sh --no-web</code>.</p>
    </details>
  </section>
}

export function Live({sensing=false,View}){
  const [enabled,setEnabled]=useState(returning)
  const [feed,setFeed]=useState({state:enabled?'connecting':'idle'})
  const [frozen,setFrozen]=useState(null)
  const iqRef=useRef(null)
  const title=sensing?'CSI Sensing':'CSI Monitor'
  const other=sensing?'CSI Monitor':'CSI Sensing'
  const online=feed.state==='live'
  function disconnect(){
    remember(false)
    setEnabled(false)
    setFrozen(null)
    setFeed({state:'idle'})
    window.scrollTo(0,0)
  }
  function connect(){
    setFeed({state:'connecting'})
    setEnabled(true)
  }
  useEffect(()=>{
    if(!enabled)return
    let hasData=false
    const unsubscribe=subscribe(sensing,next=>{
      if(next.state==='live'){
        if(!hasData)remember(true)
        hasData=true
      } else {
        setFrozen(null)
        if(!progress.includes(next.state)){
          remember(false)
          setEnabled(false)
        }
      }
      setFeed(next)
    })
    return unsubscribe
  },[enabled,sensing])
  const pause=()=>setFrozen(frozen?null:feed.data)
  return <main className={sensing?'sensor':'monitor'}>
    <header>
      <h1 aria-label={title}><a className="return" href="/random-thoughts/" aria-label="Back to Random thoughts" title="Random thoughts"><ArrowLeft size={20}/></a>
        <img src="/assets/csi/icon.svg" width="46" height="36" alt=""/>{title}</h1>
      <nav aria-label="Views">
        {online&&!sensing&&<button onClick={()=>iqRef.current?.scrollIntoView({block:'start'})}>I/Q</button>}
        <a href={sensing?'/csi-monitor/':'/csi-sensing/'}>{other}<ArrowRight size={16}/></a>
      </nav>
      {online&&<div className="actions">
        <span className={'indicator'+(frozen?' frozen':'')} role="status"><i/>{frozen?'Paused':'Live'}</span>
        <button className="pause" onClick={pause} title="Freeze or resume the view while the receiver continues">
          {frozen?<Play size={15} fill="currentColor"/>:<Pause size={15} fill="currentColor"/>}
          {frozen?'Resume':'Pause'}
        </button>
        <button className="disconnect" onClick={disconnect}><Unplug size={16}/>Disconnect</button>
      </div>}
    </header>
    {online?<View data={frozen||feed.data} iqRef={iqRef} paused={!!frozen}/>:
      <Connection sensing={sensing} state={feed.state} connect={connect} cancel={disconnect}/>}
    <div className="links">
      <a href="/random-thoughts/"><ArrowLeft size={15}/>Random thoughts</a>
      <a href={project}>ESP32-C5 project</a>
    </div>
  </main>
}
