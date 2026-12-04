// Each gzip contains one scan. Repeated rows of messages share a lossless
// binary64 record; passRows preserves their full chronological sequence.
export async function fetchFrame(number, signal) {
  const file = String(number).padStart(4, "0");
  const response = await fetch("./data/ett-bp/frame-" + file + ".bin.gz", {signal});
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
  if (frame.frame !== number || frame.passRows.length !== frame.passes ||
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
  return frame;
}

// exp(logAlpha) excludes this edge's own claim from its denominator.
// Thus claim * availability is the candidate's assignment odds.
function belief(logClaim, logAlpha) {
  const odds = logClaim + logAlpha;
  if (odds >= 0) return 1 / (1 + Math.exp(-odds));
  const value = Math.exp(odds);
  return value / (1 + value);
}

export function mostVariableEdge(frame) {
  const edges = frame.offsets.at(-1);
  let best = -1, selected = {m: null, k: null};
  for (let m = 0; m < frame.measurements.length; m++) {
    for (let e = frame.offsets[m]; e < frame.offsets[m + 1]; e++) {
      let low = 1, high = 0;
      for (let row = 0; row < frame.uniqueRows; row++) {
        const i = row * edges + e;
        const value = belief(frame.logClaim[i], frame.logAlpha[i]);
        low = Math.min(low, value);
        high = Math.max(high, value);
      }
      if (high - low > best) {
        best = high - low;
        selected = {m, k: e - frame.offsets[m]};
      }
    }
  }
  return selected;
}

export function historyFor(frame, m, k) {
  const edges = frame.offsets.at(-1), count = frame.tracks.length;
  return frame.passRows.map((row, p) => {
    const entry = {claim: null, alpha: null, logAlpha: null, belief: null, clutter: null,
      existence: k == null ? null : frame.existence[row * count + k], change: frame.changes[p]};
    if (m == null) return entry;
    const from = row * edges + frame.offsets[m], to = row * edges + frame.offsets[m + 1];
    let max = 0;
    for (let i = from; i < to; i++) max = Math.max(max, frame.logClaim[i]);
    let denominator = Math.exp(-max);
    for (let i = from; i < to; i++) denominator += Math.exp(frame.logClaim[i] - max);
    entry.clutter = Math.exp(-max) / denominator;
    if (k != null && from + k < to) {
      entry.claim = frame.logClaim[from + k];
      entry.logAlpha = frame.logAlpha[from + k];
      entry.alpha = Math.exp(entry.logAlpha);
      entry.belief = belief(entry.claim, entry.logAlpha);
    }
    return entry;
  });
}
