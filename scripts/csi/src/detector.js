// Browser implementation of WiFi-CSI/CSI-Sensing/sensing.py.
// Keep device time in seconds until after binning so slot edges match the receiver.
const tones=Array.from({length:52},(_,i)=>i)
function quantile(values,fraction) {
  const x=values.filter(Number.isFinite).sort((a,b)=>a-b)
  if(!x.length) return NaN
  const i=fraction*(x.length-1), a=Math.floor(i), b=Math.ceil(i)
  return x[a]+(x[b]-x[a])*(i-a)
}
function mean(values) {
  let sum=0,count=0
  for(const v of values) if(Number.isFinite(v)){sum+=v;count++}
  return count ? sum/count : NaN
}
function normalize(frame) {
  const mags=frame.iq.map(pair=>pair?Math.hypot(...pair):NaN)
  const scale=mean(mags)
  if(!(scale>=1) || mags.filter(Number.isFinite).length<50) return null
  return mags.map(x=>x/scale)
}
function smooth(bucket) {
  const median=tones.map(i=>quantile(bucket.map(row=>row[i]),.5))
  // Edge padding ends at DC. Never average across the missing DC tone.
  const row=tones.map(i=>{
    const low=i<26?0:26
    const values=[-2,-1,0,1,2].map(j=>median[Math.min(low+25,Math.max(low,i+j))])
    return mean(values)
  })
  const average=mean(row)
  row.push(Math.sqrt(mean(row.map(x=>(x-average)**2)))/average)
  return row
}
function measure(window) {
  const spread=window[0].row.map((_,i)=>{
    const x=window.map(slot=>slot.row[i])
    return quantile(x,.75)-quantile(x,.25)
  })
  const cv=spread.pop()
  return { strength: Math.hypot(Math.sqrt(mean(spread.map(x=>x*x))),cv),
    tones:spread.map(x=>Number((100*x).toFixed(3))) }
}

export function features(frames) {
  let window=[],bucket=[],slot,origin,baseline=[],floor=null
  const points=[]
  for(const f of frames) {
    const k=Math.floor(f.t*20+1e-7)
    if(slot==null || k-slot>=20) {
      window=[];bucket=[];slot=k;origin=f.t;baseline=[];floor=null
      points.push({t:f.t,score:null,tones:[],floor,reset:true})
    }
    if(k!==slot) {
      if(bucket.length) window.push({slot,row:smooth(bucket)})
      bucket=[]
      window=window.filter(v=>v.slot>=k-20)
      if(Math.floor(slot/4)!==Math.floor(k/4)) {
        const t=k/20
        const result=window.length>=15 ? measure(window) : null
        if(!floor) {
          if(result && t-origin>=1) baseline.push(result.strength)
          if(t-origin>=12 && baseline.length>=20) floor=Math.max(.026,2.8*quantile(baseline,.3))
        }
        points.push({t,available:f.t,score:result&&floor?result.strength/floor:null,
          tones:floor&&result?result.tones:[],floor})
      }
      slot=k
    }
    const row=normalize(f)
    if(row) bucket.push(row)
  }
  return points
}

// Evaluate the visible prefix only. An event's future end and peak are unknown
// at the playhead, even though the entire recording is on the visitor's device.
export function detect(points, threshold=4) {
  const events=[]
  let opened=null,up=0,down=0,rise,peak,last
  function stop(t,interrupted) {
    if(opened) Object.assign(opened,{end:t,interrupted})
    opened=null;up=down=0
  }
  for(const p of points) {
    if(last!=null && p.t-last>.6) stop(last,true)
    last=p.t
    if(p.score==null) { stop(p.t,true); continue }
    if(opened) {
      opened.peak=Math.max(opened.peak,p.score)
      down=p.score<threshold*.68 ? down+1 : 0
      if(down>=3) stop(p.t,false)
    } else if(p.score>=threshold) {
      if(!up) { rise=p.t; peak=p.score }
      peak=Math.max(peak,p.score)
      if(++up>=2) {
        opened={start:rise,confirmed:p.t,peak,end:null,interrupted:false}
        events.push(opened)
        up=0
      }
    } else up=0
  }
  return {events,moving:!!opened}
}
export const multiplier=n=>n==null?'—':n.toFixed(1)+'×'
export const clock=t=>t.toFixed(1)+' s'
