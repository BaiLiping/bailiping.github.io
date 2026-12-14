// The time cursor selects an estimate. Later readings never enter an earlier estimate.
window.mountTracking = function mountTracking(app, model) {
  'use strict'
  const { trackLevel } = model
  const defaults = { Q: .36, R: 1, outage: true, step: 9 }
  const last = trackLevel().length - 1
  const fixed = n => n.toFixed(2)
  const percent = n => (100 * n).toFixed(1) + '%'
  const signed = n => (n < 0 ? '−' : '+') + fixed(Math.abs(n))
  const math = source => '<span class="math-tex math-inline">\\(' + source + '\\)</span>'
  const slider = (key, label, min, max, step) => `
    <div class="track-slider">
      <label for="${key}">${label}</label>
      <output for="${key}" id="${key}-value"></output>
      <input type="range" min="${min}" max="${max}" step="${step}" id="${key}" value="${defaults[key]}">
    </div>`

  app.className = 'track-lab'
  app.removeAttribute('aria-live')
  app.innerHTML = `
    <aside class="track-controls">
      <div class="track-section">
        <p class="track-kicker">Water level · 14 readings</p>
        <h1>Follow the filter</h1>
        ${slider('step', 'Time step', 1, last, 1)}
        <div class="track-buttons">
          <button id="previous" type="button">← Back</button>
          <button id="next" type="button">Next →</button>
        </div>
        <label class="track-switch"><input id="outage" type="checkbox" checked> Skip readings 6–8</label>
      </div>
      <div class="track-section">
        <p class="track-kicker">Assumed variances · ${math('\\mathrm{cm}^2')}</p>
        ${slider('Q', 'Process noise ' + math('Q'), 0, 1.5, .01)}
        ${slider('R', 'Sensor noise ' + math('R'), .1, 4, .05)}
        <p class="track-note">The readings stay fixed. Increase ${math('Q')} to allow faster changes or ${math('R')} to trust the sensor less.</p>
        <button id="track-reset" type="button">Reset example</button>
      </div>
    </aside>
    <section class="track-stage">
      <div class="track-head">
        <h2>Level in cm</h2>
        <div class="track-key">
          <span><i class="reading">×</i>Sensor</span>
          <span><i class="prediction">◇</i>Prediction</span>
          <span><i class="estimate"></i>Filtered</span>
          <span><i class="spread"></i>±2 std. dev.</span>
        </div>
      </div>
      <div id="trajectory"></div>
      <div aria-live="polite" aria-atomic="true" class="track-summary">
        <div class="track-numbers" id="track-numbers"></div>
        <p id="track-insight"></p>
      </div>
    </section>`
  const byId = id => document.getElementById(id)
  const graph = byId('trajectory')
  function chart(rows, current) {
    // All steps use the same vertical scale at a given noise setting.
    const width = Math.max(256, graph.clientWidth), height = graph.clientHeight
    const left = 32, right = width - 15, top = 25, bottom = height - 31
    const X = k => left + (right - left) * k / last
    const edge = (r, side) => r.mean + side * 2 * Math.sqrt(r.variance)
    const lo = Math.min(8, 2 * Math.floor(Math.min(...rows.map(r => edge(r, -1))) / 2))
    const hi = Math.max(16, 2 * Math.ceil(Math.max(...rows.map(r => edge(r, 1))) / 2))
    const Y = y => bottom - (bottom - top) * (y - lo) / (hi - lo)
    const points = (list, fn) => list.map(r => X(r.k) + ',' + Y(fn(r))).join(' ')
    const parts = [`<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Filtered water level and uncertainty by step. Step ${current.k}, prediction ${fixed(current.prediction)} cm, ${current.z === null ? 'no reading' : 'sensor ' + fixed(current.z) + ' cm'}, estimate ${fixed(current.mean)} cm.">`]
    if (rows[6].z === null) {
      parts.push(`<rect x="${X(5.5)}" width="${X(3)-left}" y="${top}" height="${bottom-top}" fill="#f5e8df"/>
        <text x="${X(7)}" y="15" fill="#99451f" font-weight="600">${width<450?'Gap':'Sensor offline'}</text>`)
    }
    for (let y = lo; y <= hi; y += 2) {
      parts.push(`<path d="M${left} ${Y(y)}H${right}" stroke="#d8ded7"/><text x="14" y="${Y(y)+4}">${y}</text>`)
    }
    const x = X(current.k)
    parts.push(`<polygon points="${points(rows,r=>edge(r,1))} ${points([...rows].reverse(),r=>edge(r,-1))}" fill="#76b599" fill-opacity=".29"/>
      <path d="M${x} ${top}V${bottom}" stroke="#496e87" stroke-dasharray="4 3" stroke-width="1.5"/>
      <polyline points="${points(rows,r=>r.mean)}" fill="none" stroke="#246446" stroke-linejoin="round" stroke-width="2.7"/>`)
    for (const r of rows) {
      const cx = X(r.k), cy = Y(r.mean), selected = current.k === r.k
      if (selected) {
        parts.push(`<rect x="${cx-10}" y="${bottom+5}" width="20" height="21" rx="5" fill="#203129"/>
          <path d="M${cx} ${Y(r.prediction)}V${cy}" stroke="#496e87" stroke-width="2.4"/>`)
      }
      parts.push(`<text x="${cx}" y="${bottom+20}" fill="${selected?'white':'#53665d'}">${r.k}</text>
        <circle cx="${cx}" cy="${cy}" r="${selected?6:3.5}" stroke="white" stroke-width="1.3" fill="#246446"/>`)
      if (r.z !== null) {
        parts.push(`<path d="M${cx-4} ${Y(r.z)-4}l8 8m-8 0l8 -8" fill="none" stroke="#a94f2a" stroke-linecap="round" stroke-width="${selected?3:2}"/>`)
      }
    }
    parts.push(`<path d="M${x} ${Y(current.prediction)-7}l7 7-7 7-7 -7Z" stroke="#345f7a" fill="${current.z===null?'none':'#fffefb'}" stroke-width="2.3"/></svg>`)
    graph.innerHTML = parts.join('')
  }

  function draw() {
    const k = +byId('step').value, Q = +byId('Q').value, R = +byId('R').value
    const outage = byId('outage').checked
    const rows = trackLevel({ Q, R, outage })
    const row = rows[k], prev = rows[k - 1], missing = row.z === null
    byId('previous').disabled = k === 1
    byId('next').disabled = k === last
    byId('step-value').value = k + ' / ' + last
    byId('Q-value').value = fixed(Q)
    byId('R-value').value = fixed(R)
    chart(rows, row)
    const metric = (label, value, detail) => `<div><span>${label}</span><strong>${value}</strong><small>${detail}</small></div>`
    byId('track-numbers').innerHTML = [
      metric('Prediction', fixed(row.prediction)+' cm', 'Variance '+fixed(prev.variance)+' → '+fixed(row.P)),
      metric('Reading', missing?'Missing':fixed(row.z)+' cm', missing?'No innovation':'Innovation '+signed(row.innovation)+' cm'),
      metric('Kalman gain', missing?'—':percent(row.K), missing?'Update skipped':'Correction '+signed(row.mean-row.prediction)+' cm'),
      metric('Filtered level', fixed(row.mean)+' cm', 'Variance '+fixed(row.variance))
    ].join('')
    let insight
    if (missing) {
      insight = Q === 0 ? 'The model assumes a constant level. Without a reading, both the estimate and its variance stay fixed.'
        : 'No reading arrives. The predicted mean carries forward, and the variance grows by '+fixed(Q)+' at each missed step.'
    } else if (k === 9) {
      const other = trackLevel({ Q, R, outage: !outage })[k]
      insight = Q === 0 ? 'Even with zero process noise, missing three readings leaves fewer observations to average.'
        : 'After three missed readings, the filter gives the returning sensor more weight.'
      insight += ' At step 9 the gain is '+percent(outage?row.K:other.K)+' with the gap and '+percent(outage?other.K:row.K)+' without it.'
    } else {
      insight = 'At step '+k+', the filter moves '+percent(row.K)+' of the way from prediction to reading. '
      insight += 'The inverse-variance weighted mean gives the same '+fixed((row.prediction/row.P+row.z/R)/(1/row.P+1/R))+' cm.'
    }
    byId('track-insight').textContent = insight
  }

  app.addEventListener('input', draw)
  byId('previous').onclick = () => { byId('step').stepDown(); draw() }
  byId('next').onclick = () => { byId('step').stepUp(); draw() }
  graph.onclick = event => {
    const bounds = graph.getBoundingClientRect()
    byId('step').value = Math.round(last * (event.clientX - bounds.left - 32) / (bounds.width - 47))
    draw()
  }
  byId('track-reset').onclick = () => {
    for (const key of ['step','Q','R']) byId(key).value = defaults[key]
    byId('outage').checked = defaults.outage
    draw()
  }
  new ResizeObserver(draw).observe(graph)
  draw()
}
