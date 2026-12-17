import {before,unpack} from './data.js'

// Read only the two loopback endpoints. Neither URLs nor parameters come from
// links, browser storage or a caller-provided address.
const monitorURL='http://127.0.0.1:8765/api/web-live'
const sensorURL='http://127.0.0.1:8766/api/web-live'

export function appendFrames(previous,batch) {
  const prior=previous?.session===batch.session ? previous.frames : []
  if(!Number.isSafeInteger(batch.session) || !Number.isSafeInteger(batch.count) ||
     !Array.isArray(batch.frames) || batch.frames.length>9600)
    throw Error('Invalid monitor response')
  let last=prior.at(-1)
  for(const frame of batch.frames) {
    if(!Number.isSafeInteger(frame.n) || !Number.isFinite(frame.t) ||
       !Number.isFinite(frame.r) || !Number.isInteger(frame.ch) ||
       !Array.isArray(frame.iq) || frame.iq.length!==52 ||
       !frame.iq.every(x=>x===null || (Array.isArray(x)&&x.length===2&&x.every(Number.isFinite))) ||
       (last && (frame.n<=last.n || frame.t<last.t || frame.ch!==last.ch)))
      throw Error('Invalid channel estimate')
    last=frame
  }
  if(!last) return null
  const frames=prior.concat(batch.frames.map(unpack))
  const from=Math.max(0,before(frames,last.t-61)+1,frames.length-9600)
  return {...batch,frames:from?frames.slice(from):frames}
}

export function validSensor(d) {
  return ['Quiet','Motion','Calibrating','Low data'].includes(d.state) &&
    Number.isFinite(d.now) && Number.isInteger(d.channel) && Number.isFinite(d.motion_on) &&
    Number.isFinite(d.motion_off) && (d.score===null || Number.isFinite(d.score)) &&
    Array.isArray(d.points) && d.points.length<=605 &&
    d.points.every(p=>Number.isFinite(p.t)&&(p.score===null||Number.isFinite(p.score))) &&
    Array.isArray(d.events) && d.events.length<=150 &&
    d.events.every(e=>Number.isFinite(e.start)&&(e.end===null||Number.isFinite(e.end))&&Number.isFinite(e.peak)) &&
    Array.isArray(d.tones) && [0,52].includes(d.tones.length) && d.tones.every(Number.isFinite)
}

export function subscribe(sensing,publish) {
  let timer,active=true,request,stream,lastTime,advanced=0,retries=0,waiting
  function stop(){
    active=false
    clearTimeout(timer)
    request?.abort()
  }
  function fail(reason){
    stop()
    publish({state:reason})
  }
  async function poll(){
    if(!active)return
    request=new AbortController()
    // Leave time for the initial browser permission decision. A stalled stream
    // must lose its Live indicator promptly after the connection is established.
    const timeout=setTimeout(()=>request.abort(),stream?3000:30000)
    try{
      const cursor=stream&&!sensing?stream.session+':'+stream.frames.at(-1).n:'0:0'
      const response=await fetch(sensing?sensorURL:monitorURL,{
        mode:'cors',targetAddressSpace:'loopback',cache:'no-store',credentials:'omit',
        redirect:'error',referrerPolicy:'no-referrer',signal:request.signal,
        headers:{'X-CSI-View':sensing?'sensing':cursor}
      })
      if(!active)return
      if(response.status===403) return fail('disabled')
      if(!response.ok) return fail('unavailable')
      const data=await response.json()
      if(!active)return
      const now=performance.now()
      if(data.online!==true){
        stream=null
        lastTime=null
        waiting??=now
        if(now-waiting>30000) return fail('offline')
        publish({state:'waiting'})
        if(active)timer=setTimeout(poll,500)
        return
      }
      waiting=null
      if(sensing && !validSensor(data)) return fail('unavailable')
      stream=sensing?data:appendFrames(stream,data)
      if(!stream) return fail('offline')
      const t=sensing?stream.now:stream.frames.at(-1).t
      if(lastTime!==t) advanced=now
      if(now-advanced>2500) return fail('offline')
      retries=0
      lastTime=t
      publish({state:'live',data:stream})
      if(active)timer=setTimeout(poll,sensing?150:100)
    } catch {
      if(!active)return
      if(lastTime==null || ++retries>3) return fail('unavailable')
      publish({state:'reconnecting'})
      if(active)timer=setTimeout(poll,900)
    } finally {clearTimeout(timeout)}
  }
  poll()
  return stop
}
