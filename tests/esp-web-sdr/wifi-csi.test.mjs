import test from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import { readFile } from 'node:fs/promises';

const js = await Promise.all(
  ['radio.js', 'wifi-csi.js'].map((file) => readFile(new URL('../../esp-web-sdr/' + file, import.meta.url), 'utf8')),
);
const { detect } = vm.runInNewContext(js.join('\n') + '\nwifiTraining');

// Independent frequency layout in native FFT order (DC, positives, guards, negatives).
const pilots = [
  0, 1, -1, -1, 1, 1, -1, 1, -1, 1, -1, -1, -1, -1, -1, 1, 1, -1, -1, 1, -1, 1, -1, 1, 1, 1, 1, 0, 0, 0, 0, 0,
  0, 0, 0, 0, 0, 0, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1,
];
function waveform(freq, echo = 0, repeat = true) {
  const x = new Float32Array(2 * 16380);
  const a = 1095;
  for (let t = -32; t < (repeat ? 128 : 64); t++) {
    for (let k = 0; k < 64; k++) {
      const phase = (2 * Math.PI * k * t) / 64 + (2 * Math.PI * freq * t) / 20e6;
      const second = phase - (2 * Math.PI * 3 * k) / 64;
      x[2 * (a + t)] += (pilots[k] * (Math.cos(phase) + echo * Math.cos(second))) / 64;
      x[2 * (a + t) + 1] += (pilots[k] * (Math.sin(phase) + echo * Math.sin(second))) / 64;
    }
  }
  return x;
}
test('52 L-LTF tones retain the response of a known two-path channel with oscillator error', () => {
  for (const f of [0, 26500, -51000]) {
    const x = waveform(f, 0.37),
      before = x.slice();
    const h = detect(x);
    assert.ok(h);
    assert.deepEqual(x, before);
    assert.equal(h.tones.length, 52);
    assert.ok(h.coherence > 0.99 && h.match > 0.8);
    assert.ok(Math.abs(h.cfoHz - f) < 15);
    for (const [k, i, q] of h.tones) {
      assert.ok(Math.abs(k) >= 1 && Math.abs(k) <= 26);
      const phi = (-2 * Math.PI * 3 * k) / 64;
      assert.ok(Math.hypot(i - 1 - 0.37 * Math.cos(phi), q - 0.37 * Math.sin(phi)) < 0.002);
    }
  }
});
test('noise, silence, a sinusoid, and one incomplete long training field give no CSI', () => {
  let seed = 8123;
  const noise = Float32Array.from(
    { length: 32760 },
    () => (seed = (Math.imul(seed, 1664525) + 1013904223) | 0) / 2 ** 31,
  );
  const tone = Float32Array.from(noise, (_, i) => Math.cos((i >> 1) * 0.071 - ((i % 2) * Math.PI) / 2));
  for (const x of [new Float32Array(100), new Float32Array(32760), noise, tone, waveform(0, 0, false)])
    assert.equal(detect(x), null);
});
