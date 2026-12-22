'use strict';

// Local ESP32-C5 receiver presets. Only one radio mode can be active at a time.
globalThis.nrMonitor = (() => {
  const button = $('nrPreset'),
    wifiButton = $('wifiPreset');
  const panel = $('nrPanel'),
    result = $('nrResult'),
    count = $('nrBursts');
  let prior = null,
    mode = '',
    worker = null,
    ready = false,
    tries = 0,
    hits = 0;
  let discard = false;
  const fromHash = () => ({ '#5g-nr': 'nr', '#wifi-csi': 'wifi' })[location.hash];
  let requested = fromHash();
  const isWifi = (f) =>
    (f >= 2412 && f <= 2472 && (f - 2412) % 5 === 0) || (f >= 5180 && f <= 5885 && f % 5 === 0);
  function supported(kind) {
    const wifi = kind === 'wifi',
      bw = wifi ? 20 : 11;
    return (
      connected &&
      radio.family === 'C5' &&
      radio.validFrequency(wifi ? 2412 : 2680) &&
      radio.rxRates.includes(wifi ? 20000000 : 10000000) &&
      radio.sampleBits.includes(10) &&
      radio.bandwidthRange?.[0] <= bw &&
      radio.bandwidthRange[1] >= bw &&
      (wifi || radio.maxSamples === 16380)
    );
  }
  function matches(c) {
    if (c.bits !== 10 || !mode) return false;
    return mode === 'wifi'
      ? isWifi(c.frequency) && c.frequency === tuneFrequency && c.rate === 20000000 && c.bandwidth === 20
      : c.frequency === 2680 && c.rate === 10000000 && c.bandwidth === 11;
  }
  function stop() {
    worker?.terminate();
    worker = prior = null;
    mode = '';
    ready = discard = false;
    tries = hits = 0;
    panel.hidden = true;
    button.setAttribute('aria-pressed', 'false');
    wifiButton.setAttribute('aria-pressed', 'false');
    result.removeAttribute('data-valid');
    result.textContent = count.textContent = '';
    channelView.show('', 0);
  }
  function update() {
    const busy = radio.changingBaud || radio.changingGpio;
    button.disabled = !supported('nr') || busy;
    wifiButton.disabled = !supported('wifi') || busy;
    if (!mode) return;
    if (!connected || spectrumMode || !matches(config())) return stop();
    channelView.show(mode, tuneFrequency);
  }
  function fail() {
    worker?.terminate();
    worker = null;
    ready = false;
    result.removeAttribute('data-valid');
    result.textContent = 'Decoder unavailable. Showing spectrum only.';
    channelView.reset();
  }
  function startNr() {
    panel.hidden = false;
    result.textContent = 'Looking for a broadcast…';
    count.textContent = '1.638 ms per burst · No recording';
    try {
      const session = (worker = new Worker('nr-worker.js'));
      session.onerror = () => {
        if (worker === session) fail();
      };
      session.onmessage = ({ data }) => {
        if (worker !== session) return;
        if (data.failed) return fail();
        ready = true;
        if (data.ready || discard) {
          discard = false;
          return;
        }
        ++tries;
        if (data.hit) {
          ++hits;
          const { pci, ssb, frame, scs, symbols } = data.hit;
          const time = new Date().toLocaleTimeString([], { hour12: false });
          result.dataset.valid = '';
          result.textContent = `Last valid PBCH at ${time} · PCI ${pci} · SSB ${ssb} · Frame ${frame} · ${scs} kHz`;
          if (symbols) channelView.accept(symbols, `PCI ${pci} · Frame ${frame}`);
          else channelView.reset();
        }
        count.textContent = `${hits} verified / ${tries} bursts · No recording`;
      };
    } catch {
      fail();
    }
  }
  function enter(kind) {
    if (!supported(kind)) return;
    if (mode) restore();
    prior = {
      frequency: tuneFrequency,
      rate: $('rate').value,
      bits: $('bits').value,
      fft: $('fft').value,
      bandwidth: analogBandwidth,
      filter: $('bandwidth').value,
      dc: $('dcMode').value,
      spec: spectrumMode,
      gainMode,
    };
    mode = kind;
    const wifi = mode === 'wifi';
    spectrumMode = false;
    tuneFrequency = wifi ? (isWifi(tuneFrequency) ? tuneFrequency : 2412) : 2680;
    $('frequency').value = tuneFrequency;
    $('dcMode').value = 'raw';
    $('rate').value = wifi ? '20000000' : '10000000';
    $('bits').value = '10';
    $('fft').value = '2048';
    analogBandwidth = wifi ? 20 : 11;
    $('bandwidth').value = analogBandwidth;
    gainMode = 'HARDWARE';
    latest = null;
    state();
    labels();
    clear();
    (wifi ? wifiButton : button).setAttribute('aria-pressed', 'true');
    if (!wifi) startNr();
    resize();
  }
  function restore() {
    if (!prior) return;
    const c = prior;
    stop();
    spectrumMode = c.spec;
    tuneFrequency = c.frequency;
    $('frequency').value = c.frequency;
    $('rate').value = c.rate;
    $('bits').value = c.bits;
    $('fft').value = c.fft;
    $('dcMode').value = c.dc;
    analogBandwidth = c.bandwidth;
    $('bandwidth').value = c.filter;
    gainMode = c.gainMode;
    latest = null;
    state();
    labels();
    clear();
    resize();
  }
  button.onclick = () => (mode === 'nr' ? restore() : enter('nr'));
  wifiButton.onclick = () => (mode === 'wifi' ? restore() : enter('wifi'));
  for (const preset of document.querySelectorAll('[data-freq]'))
    preset.addEventListener(
      'click',
      () => {
        if (mode === 'nr') restore();
      },
      { capture: true },
    );
  function capture(f) {
    if (!matches(f) || !f.crc_ok || paused) return;
    if (mode === 'wifi') {
      const hit = wifiTraining.detect(f.iq);
      channelView.accept(hit?.tones, hit ? `L-LTF match ${Math.round(100 * hit.match)}%` : '');
      return;
    }
    if (!ready) return;
    if (f.samples !== 16380) {
      result.removeAttribute('data-valid');
      result.textContent = 'Short USB burst. Reconnect for full-length samples.';
      return;
    }
    const copy = f.iq.slice();
    ready = false;
    worker.postMessage(copy, [copy.buffer]);
  }
  function mark(ctx, w, h, d) {
    if (mode !== 'nr' || (latest && !matches(latest))) return;
    const x = axisTicks(config(), w).x;
    const center = 2680850000,
      lo = x(center - 1800000),
      hi = x(center + 1800000);
    if (hi < 0 || lo > w) return;
    ctx.save();
    ctx.fillStyle = 'rgba(80, 207, 240, 0.095)';
    ctx.fillRect(lo, 0, hi - lo, h);
    ctx.strokeStyle = '#71d5ed';
    ctx.setLineDash([4 * d, 4 * d]);
    ctx.beginPath();
    ctx.moveTo(x(center), 0);
    ctx.lineTo(x(center), h);
    ctx.stroke();
    ctx.fillStyle = '#a4ebff';
    ctx.font = `bold ${13 * d}px Carlito, sans-serif`;
    const label = 'SSB search · 2680.85 MHz';
    const width = ctx.measureText(label).width;
    if (x(center) >= 0 && x(center) <= w)
      ctx.fillText(label, Math.min(w - width - 6 * d, x(center) + 7 * d), 18 * d);
    ctx.restore();
  }
  function onConnected() {
    if (requested) enter(requested);
    requested = undefined;
  }
  function clearChannel() {
    if (mode === 'nr') {
      discard = !ready;
      tries = hits = 0;
      result.removeAttribute('data-valid');
      result.textContent = 'Looking for a broadcast…';
      count.textContent = '1.638 ms per burst · No recording';
    }
    if (mode) channelView.reset();
  }
  window.addEventListener('hashchange', () => {
    requested = fromHash();
    if (connected) onConnected();
  });
  window.addEventListener('pagehide', stop);
  update();
  return { update, capture, mark, onConnected, clearChannel };
})();
