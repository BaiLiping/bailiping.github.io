'use strict';
importScripts('nr-decoder.js');

// Only the decoder program is fetched. Measurements stay in this tab's worker.
async function startDecoder() {
  const response = await fetch('nr-c5.wasm');
  if (!response.ok) throw Error('Decoder unavailable');
  const { instance } = await WebAssembly.instantiate(await response.arrayBuffer());
  const detect = createNrDecoder(instance.exports);
  self.onmessage = ({ data }) => {
    try {
      self.postMessage({ hit: detect(data) });
    } catch {
      self.postMessage({ failed: true });
    } finally {
      data.fill(0);
    }
  };
  self.postMessage({ ready: true });
}
startDecoder().catch(() => self.postMessage({ failed: true }));
