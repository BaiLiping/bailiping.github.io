export const indices = Array.from({length: 52}, (_, i) => i < 26 ? i - 26 : i - 25)
export const sign = n => n > 0 ? '+' + n : String(n).replace('-', '−')
export const number = n => n.toLocaleString('en-US')
export const band = ch => ch ? ch+' · '+((ch > 14 ? 5000 : 2407) + ch*5)/1000+' GHz' : '—'
export function unpack(f) {
  const amplitude = new Array(53).fill(null), phase = new Array(53).fill(null)
  for (let j=0; j<52; j++) {
    const pair = f.iq[j]
    if (!pair) continue
    const [re, im] = pair, k = indices[j] + 26
    const norm = Math.hypot(re,im)
    if (!norm) continue
    amplitude[k] = 20 * Math.log10(norm)
    phase[k] = Math.atan2(im,re) * 180/Math.PI
  }
  return {...f, amplitude, phase}
}
export function before(frames, t) {
  let lo=0, hi=frames.length
  while (lo<hi) {
    const mid = (lo+hi) >> 1
    if (frames[mid].t <= t) lo=mid+1
    else hi=mid
  }
  return lo-1
}
export function rate(frames) {
  if (frames.length<2) return null
  const last=frames.at(-1), i=Math.max(0, before(frames,last.t-3))
  const dt=last.t-frames[i].t
  return dt > .3 ? (frames.length-1-i)/dt : null
}
export const multiplier=n=>n==null?'—':n.toFixed(1)+'×'
export const clock=age=>Math.max(0,age).toFixed(1)+' s ago'
