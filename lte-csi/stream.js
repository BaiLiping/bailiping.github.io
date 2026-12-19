'use strict';

// Bound local input to the two downlinks and paired CRS ports this viewer can
// plot. The receiver is configured on the host. A browser can only read it.
const LTEStream = (() => {
  const url = 'http://127.0.0.1:8767/api/web-live';
  const integer = (value, min, max) => Number.isSafeInteger(value) && value >= min && value <= max;

  function unpack(row, now, count) {
    const {mhz, burst, subframe, quality, ageMs, symbols} = row;
    if (![2655, 2667.4].includes(mhz) || !integer(subframe, 0, 9) ||
        !integer(burst, 1, count) || !integer(ageMs, 0, 30000) ||
        !Number.isFinite(quality) || quality < .4 || quality > 1 || !symbols) throw Error('Bad burst');
    const entries = Object.entries(symbols);
    if (!entries.length || entries.length > 6) throw Error('Bad symbol count');
    const size = mhz === 2655 ? 100 : 150;
    return entries.map(([key, ports]) => {
      const symbol = Number(key);
      const pair = [0, 4, 7, 11].includes(symbol) ? '0,1' : '2,3';
      if (key !== String(symbol) || (pair === '2,3' && (mhz !== 2667.4 || ![1, 8].includes(symbol))) ||
          !ports || Object.keys(ports).join() !== pair) throw Error('Bad port pair');
      for (const samples of Object.values(ports)) {
        if (!Array.isArray(samples) || samples.length !== size) throw Error('Bad pilot count');
        let previous = -Infinity;
        for (const point of samples) {
          if (!Array.isArray(point) || point.length !== 3) throw Error('Bad pilot');
          const [k, re, im] = point;
          if (!integer(k, -3*size, 3*size) || k === 0 || k <= previous ||
              !Number.isFinite(re) || !Number.isFinite(im) || Math.hypot(re, im) > 1e5 ||
              (re === 0 && im === 0)) throw Error('Invalid measurement');
          previous = k;
        }
      }
      return {mhz, burst, subframe, symbol, ports, stamp: now - ageMs};
    });
  }

  function subscribe(onUpdate, onFailure) {
    let request, timer, stopped = false, session = 0, count = 0, advanced = 0;
    const cache = new Map();
    function stop() {
      stopped = true;
      clearTimeout(timer);
      request?.abort();
      cache.clear();
    }
    async function poll() {
      if (stopped) return;
      request = new AbortController();
      const deadline = setTimeout(() => request.abort(), session ? 3000 : 30000);
      try {
        const response = await fetch(url, {
          headers: {'X-CSI-View': session + ':' + count},
          mode: 'cors', targetAddressSpace: 'loopback', credentials: 'omit',
          cache: 'no-store', redirect: 'error', referrerPolicy: 'no-referrer', signal: request.signal
        });
        if (!response.ok) throw Error('Local service unavailable');
        const next = await response.json();
        if (stopped) return;
        const now = performance.now();
        if (!integer(next.session, 1, 1e15) || !integer(next.count, 0, 1e12) ||
            !integer(next.accepted, 0, next.count) || !Array.isArray(next.slices) ||
            next.slices.length > 20 || typeof next.online !== 'boolean') throw Error('Bad response');
        if (session !== next.session || next.count < count) {
          cache.clear();
          advanced = now;
        }
        if (count !== next.count) advanced = now;
        session = next.session;
        count = next.count;
        if (!next.online || now - advanced > 3100) {
          cache.clear();
          onFailure('The LTE receiver stopped delivering fresh bursts.');
          stop();
          return;
        }
        for (const row of next.slices) {
          cache.set(row.mhz + '/' + row.subframe, unpack(row, now, count));
        }
        for (const [k, entries] of cache) {
          if (now - entries[0].stamp >= 30000) cache.delete(k);
        }
        const samples = [...cache.values()].flat().sort((a, b) => a.mhz - b.mhz ||
          a.subframe - b.subframe || a.symbol - b.symbol);
        onUpdate({samples, count, session, accepted: next.accepted, now});
        if (!stopped) timer = setTimeout(poll, 300);
      } catch {
        if (!stopped) {
          stop();
          onFailure('Cannot read the local LTE service. Check the receiver and allow local network access.');
        }
      } finally {
        clearTimeout(deadline);
      }
    }
    poll();
    return stop;
  }
  return {subscribe};
})();
