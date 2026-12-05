import {ettDirectory} from "./run-data.js?v=ett-damping1";

// Each gzip contains one scan. Repeated rows of messages share a lossless
// binary64 record; passRows preserves their full chronological sequence.
export async function fetchFrame(number, signal, run = "undamped") {
  const file = String(number).padStart(4, "0");
  const response = await fetch(ettDirectory(run)+"/frame-" + file + ".bin.gz", {signal});
  if (!response.ok) throw new Error("Frame " + number + " returned HTTP " + response.status);
  let buffer = await response.arrayBuffer();
  const prefix = new Uint8Array(buffer, 0, 2);
  if (prefix[0] === 0x1f && prefix[1] === 0x8b) {
    const stream = new Blob([buffer]).stream().pipeThrough(new DecompressionStream("gzip"));
    buffer = await new Response(stream).arrayBuffer();
  }
  const length = new DataView(buffer).getUint32(0, true);
  const start = Math.ceil((4 + length) / 8) * 8;
  const frame = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, length)));
  const edges = frame.offsets.at(-1), size = frame.uniqueRows * edges;
  if ((frame.newWeight ?? 1) !== (run==="damped" ? .5 : 1) || frame.frame !== number || frame.passRows.length !== frame.passes ||
      buffer.byteLength !== start + (2 * size + frame.uniqueRows * frame.tracks.length) * 8) {
    throw new Error("Invalid frame dimensions");
  }
  // The format specifies little-endian doubles. All common browser platforms
  // can use typed-array views directly, without copying an entire frame.
  const nativeLE = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;
  function doubles(offset, count) {
    if (nativeLE) return new Float64Array(buffer, offset, count);
    const view = new DataView(buffer, offset);
    return Float64Array.from({length: count}, (_, i) => view.getFloat64(8 * i, true));
  }
  frame.logClaim = doubles(start, size);
  frame.logAlpha = doubles(start + 8 * size, size);
  frame.existence = doubles(start + 16 * size, frame.uniqueRows * frame.tracks.length);
  frame.run = run;
  return frame;
}

// Incoming claims plus unit clutter define the return-side belief. Omitting
// the recipient instead gives its fresh, pre-damping availability.
function weights(frame,row,m,omit = null) {
  const offset = row*frame.offsets.at(-1), start = offset+frame.offsets[m], end = offset+frame.offsets[m+1];
  const skip = omit===null ? -1 : start+omit;
  let max = 0;
  for (let e=start; e<end; e++) if (e!==skip) max=Math.max(max,frame.logClaim[e]);
  let sum=Math.exp(-max);
  for (let e=start; e<end; e++) if (e!==skip) sum+=Math.exp(frame.logClaim[e]-max);
  return {start,max,sum};
}

export function availabilityInputs(frame,pass,m,k) {
  const row=frame.passRows[pass], {start,max,sum}=weights(frame,row,m,k);
  const previous = pass ? frame.passRows[pass-1]*frame.offsets.at(-1)+frame.offsets[m]+k : null;
  return {fresh:Math.exp(-max-Math.log(sum)), previous:previous==null ? null : Math.exp(frame.logAlpha[previous]),
    sent:Math.exp(frame.logAlpha[start+k])};
}

export function mostVariableEdge(frame) {
  let best = -1, selected = {m: null, k: null};
  for (let m = 0; m < frame.measurements.length; m++) {
    const count=frame.offsets[m+1]-frame.offsets[m];
    const low=new Float64Array(count).fill(1), high=new Float64Array(count);
    for (let row=0; row<frame.uniqueRows; row++) {
      const {start,max,sum}=weights(frame,row,m);
      for (let k=0; k<count; k++) {
        const value=Math.exp(frame.logClaim[start+k]-max)/sum;
        low[k]=Math.min(low[k],value); high[k]=Math.max(high[k],value);
      }
    }
    for (let k=0; k<count; k++) if (high[k]-low[k]>best) {
      best=high[k]-low[k]; selected={m,k};
    }
  }
  return selected;
}

export function historyFor(frame, m, k) {
  const count = frame.tracks.length;
  return frame.passRows.map((row, p) => {
    const entry = {claim: null, alpha: null, logAlpha: null, belief: null, clutter: null,
      existence: k == null ? null : frame.existence[row * count + k], change: frame.changes[p]};
    if (m == null) return entry;
    const {start,max,sum} = weights(frame,row,m);
    entry.clutter = Math.exp(-max) / sum;
    if (k != null && k < frame.offsets[m+1]-frame.offsets[m]) {
      entry.claim = frame.logClaim[start + k];
      entry.logAlpha = frame.logAlpha[start + k];
      entry.alpha = Math.exp(entry.logAlpha);
      entry.belief = Math.exp(entry.claim-max) / sum;
      if (frame.newWeight===.5) Object.assign(entry,availabilityInputs(frame,p,m,k));
    }
    return entry;
  });
}
