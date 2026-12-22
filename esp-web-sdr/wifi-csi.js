'use strict';

// 20 MHz OFDM, IEEE 802.11 legacy long training field, k = -26 ... +26.
// Only training symbols are examined. No MAC, addresses or payload are decoded.
const wifiTraining = (() => {
  const signs = [
    1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 0, 1, -1, -1, 1, 1,
    -1, 1, -1, 1, -1, -1, -1, -1, -1, 1, 1, -1, -1, 1, -1, 1, -1, 1, 1, 1, 1,
  ];
  const bins = Array.from({ length: 53 }, (_, i) => i - 26).filter((k) => k !== 0);
  // Unit-energy matched filter.
  const ref = new Float64Array(128);
  for (let t = 0; t < 64; ++t) {
    for (const k of bins) {
      const phase = (2 * Math.PI * k * t) / 64,
        a = signs[k + 26] / Math.sqrt(64 * 52);
      ref[2 * t] += a * Math.cos(phase);
      ref[2 * t + 1] += a * Math.sin(phase);
    }
  }

  // Reject arbitrary repeating tones by matching both symbols to the known
  // sequence after removing the measured inter-symbol phase rotation.
  function score(x, at, w) {
    let a = 0,
      b = 0,
      power = 0,
      c = 1,
      s = 0;
    const cs = Math.cos(w),
      sn = Math.sin(w);
    for (let n = 0; n < 128; n += 2) {
      const r = x[2 * at + n],
        i = x[2 * at + n + 1];
      const u = r * c + i * s,
        v = i * c - r * s;
      a += u * ref[n] + v * ref[n + 1];
      b += v * ref[n] - u * ref[n + 1];
      power += r * r + i * i;
      const next = c * cs - s * sn;
      s = s * cs + c * sn;
      c = next;
    }
    return (a * a + b * b) / Math.max(power, 1e-14);
  }

  function estimate(x, peak) {
    // Stay inside the 32-sample cyclic prefix. Compensate this deliberate
    // FFT shift so the displayed phase is relative to the detected peak.
    const early = Math.min(4, peak.at);
    const re = new Float64Array(64),
      im = new Float64Array(64);
    for (let n = 0; n < 128; ++n) {
      const a = peak.w * (n - early),
        c = Math.cos(a),
        s = Math.sin(a);
      const t = 2 * (peak.at - early + n);
      re[n % 64] += (x[t] * c + x[t + 1] * s) / 2;
      im[n % 64] += (x[t + 1] * c - x[t] * s) / 2;
    }
    fft(re, im);
    const tones = bins.map((k) => {
      const i = (k + 64) % 64,
        a = (2 * Math.PI * k * early) / 64;
      const c = Math.cos(a) * signs[k + 26],
        s = Math.sin(a) * signs[k + 26];
      return [k, re[i] * c - im[i] * s, re[i] * s + im[i] * c];
    });
    return { tones, match: peak.score, coherence: peak.rho, cfoHz: (peak.w * 20000000) / (2 * Math.PI) };
  }

  function detect(iq) {
    const n = iq.length / 2;
    if (!Number.isInteger(n) || n < 128) return null;
    // Remove receiver DC before looking for repetitions. Keep the original IQ intact.
    let dcI = 0,
      dcQ = 0;
    for (let j = 0; j < iq.length; j += 2) {
      dcI += iq[j];
      dcQ += iq[j + 1];
    }
    dcI /= n;
    dcQ /= n;
    const x = new Float32Array(iq.length);
    for (let j = 0; j < x.length; j += 2) {
      x[j] = iq[j] - dcI;
      x[j + 1] = iq[j + 1] - dcQ;
    }
    // A sliding 64-sample autocorrelation gates the more costly matched filter.
    let a = 0,
      b = 0,
      r = 0,
      q = 0,
      peak = null;
    function add(t, factor) {
      const u = x[2 * t],
        v = x[2 * t + 1],
        p = x[2 * t + 128],
        s = x[2 * t + 129];
      a += factor * (u * u + v * v);
      b += factor * (p * p + s * s);
      r += factor * (u * p + v * s);
      q += factor * (u * s - v * p);
    }
    for (let k = 0; k < 64; ++k) add(k, 1);
    for (let at = 0; at <= n - 128; ++at) {
      if (at) {
        add(at - 1, -1);
        add(at + 63, 1);
      }
      if (a < 1e-7 || b < 1e-7 || a > 1.8 * b || b > 1.8 * a) continue;
      const rho = (r * r + q * q) / (a * b);
      if (rho < 0.6) continue;
      const w = Math.atan2(q, r) / 64;
      const first = score(x, at, w);
      if (first < 0.18) continue;
      const second = score(x, at + 64, w);
      if (second < 0.18) continue;
      const strength = Math.sqrt(first * second);
      if (strength >= 0.23 && (!peak || strength > peak.score)) peak = { at, w, rho, score: strength };
    }
    const hit = peak && estimate(x, peak);
    x.fill(0);
    return hit;
  }
  return { detect };
})();
