import { indices } from './data.js'

export const samples = [
  { id: 2, name: 'Empty room · Run 2', count: 3562 },
  { id: 1, name: 'Empty room · Run 1', count: 3185 },
]
export const fileURL = (id, ext) => '/assets/csi/data/run-' + id + '.' + ext
export const limit = 16 * 1024 * 1024

// The monitor exports unquoted numeric columns with empty cells for invalid tones.
// Validate the fixed schema before allocating the time series, including local imports.
export function parseRecording(text) {
  const fail = () => { throw Error('Choose a single-channel CSV exported by CSI Monitor with 52 I/Q pairs.') }
  const lines = text.trim().split(/\r?\n/)
  if (lines.length < 3 || lines.length > 30001) fail()
  const header = lines.shift().split(',')
  const columns = ['frame','device_us','channel','rssi_dbm','first_word_invalid',
    ...indices.flatMap(i => ['I_'+i,'Q_'+i])].map(k => header.indexOf(k))
  if (columns.includes(-1)) fail()
  let prev
  return lines.map(line => {
    const row = line.split(',')
    if (row.length !== header.length) fail()
    const value = (i, min, max) => {
      const field = row[columns[i]]
      const n = Number(field)
      if (!field || !Number.isSafeInteger(n) || n < min || n > max) fail()
      return n
    }
    const n = value(0, 1, 0xffffffff), t = value(1, 0, Number.MAX_SAFE_INTEGER) / 1e6
    const ch = value(2, 1, 177), r = value(3, -128, 0), invalid = value(4, 0, 1)
    if (prev && (n <= prev.n || t <= prev.t || ch !== prev.ch)) fail()
    const iq = indices.map((_,j) => {
      if (invalid && j < 2) return null
      return [value(5+j*2,-128,127), value(6+j*2,-128,127)]
    })
    prev = { n, t, ch, r, iq }
    return prev
  })
}

export async function readRecording(source, signal) {
  let text
  if (source.id) {
    const response = await fetch(fileURL(source.id, 'csv'), { signal })
    if (!response.ok) throw Error('The recording could not be loaded. Try again or open a local CSV.')
    text = await response.text()
  } else {
    if (source.size > limit) throw Error('Choose a CSV smaller than 16 MB.')
    text = await source.text()
  }
  signal.throwIfAborted()
  const frames = parseRecording(text)
  if (source.count && frames.length !== source.count) throw Error('Incomplete recording. Please retry.')
  return { ...source, name:source.name, frames, duration:frames.at(-1).t-frames[0].t }
}
