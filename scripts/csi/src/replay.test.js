import {test} from 'node:test'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {parseRecording} from './recording.js'
import {features, detect} from './detector.js'
import {band} from './data.js'

const sample=i=>readFileSync(new URL('../../../assets/csi/data/run-'+i+'.csv',import.meta.url),'utf8')

// These reference values use CSI-Sensing/sensing.py at 85a90b9, with fresh
// automatic calibration per recording and no saved board calibration.
for(const [run,rows,count,peak,atOne] of [
  [1,3185,439,2.291898419120949,3],
  [2,3562,440,2.2529661355919908,2],
]) {
  test('ESP32-C5 recording '+run+' reproduces the Python detector',()=>{
    const frames=parseRecording(sample(run))
    assert.equal(frames.length,rows)
    assert.ok(frames.every(x=>x.ch===44 && x.iq.length===52))
    const checks=features(frames)
    const valid=checks.filter(x=>x.score!=null)
    assert.equal(valid.length,count)
    assert.ok(valid.every(x=>x.floor===.026 && x.tones.length===52))
    assert.ok(Math.abs(Math.max(...valid.map(x=>x.score))-peak)<1e-10)
    assert.equal(detect(checks).events.length,0)
    assert.equal(detect(checks,1).events.length,atOne)
  })
}
test('CSI Monitor imports preserve channel and reject invalid recordings',()=>{
  const [header,a,b]=sample(1).split(/\r?\n/)
  const csv=(...rows)=>[header,...rows].join('\n')
  const change=(line,i,value)=>{
    const fields=line.split(',')
    fields[i]=value
    return fields.join(',')
  }
  const parsed=parseRecording(csv(change(a,6,11),change(b,6,11)))
  assert.equal(band(parsed[0].ch),'11 · 2.462 GHz')
  assert.throws(()=>parseRecording(csv(a,change(b,6,11))))
  assert.throws(()=>parseRecording(csv(a,a)))
  assert.throws(()=>parseRecording(csv(a,change(b,11,128))))
  assert.throws(()=>parseRecording('invalid'))
  const masked=parseRecording(csv(change(a,8,1),b))
  assert.deepEqual(masked[0].iq.slice(0,2),[null,null])
})
test('Motion requires two high scores, ends after three low scores and stops on a gap',()=>{
  const series=[3,4,5,8,2.8,2,2,2,6,6,null].map((score,i)=>({t:i/5,score}))
  assert.equal(detect(series.slice(0,2)).moving,false)
  const first=detect(series.slice(0,3))
  assert.equal(first.moving,true)
  assert.equal(first.events[0].peak,5)
  assert.equal(first.events[0].end,null)
  const {events}=detect(series)
  assert.equal(events[0].end,1.4)
  assert.equal(events[0].peak,8)
  assert.equal(events[1].interrupted,true)
})
