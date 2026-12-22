// Adapt ESP-WebSDR's normalized I/Q to the local newmodem C5 receiver.
// Only the public synchronization block and broadcast channel are decoded.
function createNrDecoder({ memory, nr_work_size, nr_decode, nr_pilots }) {
  const count = 16380;
  const workBytes = Math.ceil(nr_work_size() / 16) * 16;
  const total = workBytes + 4 * (count + 12 + 144 * 4);
  // Reserve scratch pages after the module's stack and static data.
  const base = memory.grow(Math.ceil(total / 65536)) * 65536;
  const scratch = new Uint8Array(memory.buffer, base, total);
  const words = new Uint32Array(memory.buffer, base + workBytes, count);
  const output = new Int32Array(memory.buffer, words.byteOffset + words.byteLength, 12);
  const pilots = new Float32Array(memory.buffer, output.byteOffset + output.byteLength, 144 * 4);
  return function detect(iq) {
    if (iq.length !== 2 * count) return null;
    try {
      // The C5 receiver translates the samples in place, so repack on each try.
      // 850 kHz is the nominal SSB offset. Allow a small oscillator error.
      for (const shift of [854000, 850000, 858000, 846000, 862000]) {
        for (let k = 0; k < count; ++k) {
          const i = iq[k * 2] * 512,
            q = -iq[k * 2 + 1] * 512;
          words[k] = (i & 1023) | ((q & 1023) << 10);
        }
        const ok = nr_decode(base, words.byteOffset, count, shift, output.byteOffset);
        if (ok < 0) throw Error('Invalid 5G decoder input');
        if (ok === 1) {
          const hit = { pci: output[0], frame: output[1], ssb: output[2], scs: output[5] };
          if (nr_pilots && nr_pilots(base, words.byteOffset, pilots.byteOffset) === 144) {
            hit.symbols = [[], [], []];
            for (let i = 0; i < pilots.length; i += 4) {
              hit.symbols[pilots[i] - 1].push([pilots[i + 1], pilots[i + 2], pilots[i + 3]]);
            }
          }
          return hit;
        }
      }
      return null;
    } finally {
      scratch.fill(0);
    }
  };
}
