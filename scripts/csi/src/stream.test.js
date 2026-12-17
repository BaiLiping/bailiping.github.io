import test from 'node:test'
import assert from 'node:assert/strict'
import {appendFrames,subscribe,validSensor} from './stream.js'

const frame=(n,t,ch=44)=>({n,t,ch,r:-55,iq:Array.from({length:52},()=>[3,4])})
const batch=(session,...frames)=>({session,online:true,count:frames.at(-1)?.n??0,frames})
test('Keep the live window bounded and reset it on a new receiver session',()=>{
  let live=appendFrames(null,batch(10,frame(1,1),frame(2,20)))
  assert.equal(live.frames[0].phase[26],null)
  live=appendFrames(live,batch(10,frame(3,63)))
  assert.deepEqual(live.frames.map(x=>x.n),[2,3])
  assert.throws(()=>appendFrames(live,batch(10,frame(3,63))))
  assert.throws(()=>appendFrames(live,batch(10,frame(4,64,11))))
  live=appendFrames(live,batch(11,frame(1,1,11)))
  assert.equal(live.frames.length,1)
  assert.equal(live.frames[0].ch,11)
  assert.throws(()=>appendFrames(null,batch(12,{...frame(1,2),iq:[]})))
})
test('Accept actual sensor states and reject malformed charts',()=>{
  const d={now:1,channel:44,state:'Calibrating',score:null,motion_on:4,motion_off:2.72,
    events:[],points:[],tones:[]}
  assert.ok(validSensor(d))
  assert.ok(validSensor({...d,state:'Motion',score:4.2,tones:Array(52).fill(.2)}))
  assert.ok(!validSensor({...d,events:[{}]}))
  assert.ok(!validSensor({...d,score:NaN}))
})
test('Read only the loopback monitor, then ask for newer frames and stop',async t=>{
  const reads=[]
  t.mock.method(globalThis,'fetch',async(url,opts)=>{
    assert.equal(url,'http://127.0.0.1:8765/api/web-live')
    assert.equal(opts.credentials,'omit')
    assert.equal(opts.redirect,'error')
    reads.push(opts.headers['X-CSI-View'])
    return Response.json(batch(74,frame(reads.length,reads.length)))
  })
  const updates=[]
  await new Promise(resolve=>{
    const stop=subscribe(false,next=>{
      updates.push(next)
      if(updates.length===2){stop();resolve()}
    })
  })
  await new Promise(done=>setTimeout(done,150))
  assert.deepEqual(reads,['0:0','74:1'])
  assert.deepEqual(updates.map(x=>x.state),['live','live'])
  assert.equal(updates[1].data.frames.length,2)
})
test('Disabled live access never returns measurements',async t=>{
  t.mock.method(globalThis,'fetch',async(url,opts)=>{
    assert.equal(url,'http://127.0.0.1:8766/api/web-live')
    assert.equal(opts.headers['X-CSI-View'],'sensing')
    return new Response(null,{status:403})
  })
  const result=await new Promise(resolve=>subscribe(true,resolve))
  assert.deepEqual(result,{state:'disabled'})
})
test('Ignore a response that arrives after disconnect',async t=>{
  let finish
  t.mock.method(globalThis,'fetch',()=>new Promise(resolve=>{finish=resolve}))
  const seen=[]
  const stop=subscribe(false,event=>seen.push(event))
  stop()
  finish(Response.json(batch(41,frame(1,1))))
  await new Promise(done=>setTimeout(done,1))
  assert.equal(seen.length,0)
})
