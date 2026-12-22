import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';
import vm from 'node:vm';

const source = await readFile(new URL('../../esp-web-sdr/nr-decoder.js', import.meta.url), 'utf8');
const createDecoder = vm.runInNewContext(source + '\ncreateNrDecoder');

test('local NR decoder rejects short input and silence', async () => {
  const module = await WebAssembly.compile(await readFile(new URL('../../esp-web-sdr/nr-c5.wasm', import.meta.url)));
  assert.deepEqual(WebAssembly.Module.imports(module), []);
  const detect = createDecoder(new WebAssembly.Instance(module).exports);
  assert.equal(detect(new Float32Array(2)), null);
  assert.equal(detect(new Float32Array(32760)), null);
});

test('NR retries repack signed C5 words without changing the displayed IQ and clear scratch space', () => {
  const memory = new WebAssembly.Memory({ initial: 1 });
  let attempts = 0;
  const detect = createDecoder({
    memory,
    nr_work_size: () => 16,
    nr_decode(work, input, length, offset, output) {
      const words = new Uint32Array(memory.buffer, input, length);
      assert.equal(length, 16380);
      assert.equal(words[0], 1023 | (512 << 10));
      words.fill(0);
      if (++attempts === 1) return 0;
      new Int32Array(memory.buffer, output, 6).set([111, 22, 3, 0, 0, 15]);
      return 1;
    },
  });
  const iq = new Float32Array(32760);
  iq.set([-1 / 512, 1]);
  const original = iq.slice();
  assert.deepEqual({ ...detect(iq) }, { pci: 111, frame: 22, ssb: 3, scs: 15 });
  assert.equal(attempts, 2);
  assert.deepEqual(iq, original);
  assert.ok(new Uint8Array(memory.buffer).every((v) => v === 0));
});
