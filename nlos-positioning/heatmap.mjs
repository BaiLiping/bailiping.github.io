// Display the sampled objective. The optimizer works on the original distances.
// Both the color bar and the plot use the same log(1 + E) color coordinate.
const palette = [
  [5, 15, 52], [10, 39, 114], [12, 72, 196], [21, 119, 239],
  [80, 175, 255], [157, 213, 255], [226, 242, 255]
];
const clamp = x => Math.max(0, Math.min(1, x));
const rasterCache = new WeakMap();

function raster(grid, limit) {
  if (rasterCache.has(grid)) return rasterCache.get(grid);
  const {width: cols, height: rows, values} = grid;
  const canvas = document.createElement('canvas');
  const w = canvas.width = (cols - 1) * 8;
  const h = canvas.height = (rows - 1) * 5;
  const ctx = canvas.getContext('2d');
  const img = ctx.createImageData(w, h);
  const scale = (palette.length - 1) / Math.log1p(limit);

  // Interpolate at pixel centers. The lowest bias is row 0 in the model
  // and the bottom edge in the displayed plot.
  for (let y = 0; y < h; y++) {
    const row = (1 - (y + 0.5) / h) * (rows - 1);
    const j = Math.floor(row), ty = row - j;
    for (let x = 0; x < w; x++) {
      const col = (x + 0.5) / w * (cols - 1);
      const i = Math.floor(col), tx = col - i;
      const k = j * cols + i;
      const a = values[k], b = values[k + 1], c = values[k + cols], d = values[k + cols + 1];
      const low = a + tx * (b - a), high = c + tx * (d - c);
      const value = low + ty * (high - low);
      const color = Math.log1p(value) * scale;
      const n = Math.min(palette.length - 2, Math.floor(color));
      const rgb = palette[n], next = palette[n + 1];

      // The gradient converts distance to a contour into pixels, keeping
      // the fine isolines equally thin on both steep and shallow slopes.
      const dx = ((1 - ty) * (b - a) + ty * (d - c)) * (cols - 1) / w;
      const dy = (high - low) * (rows - 1) / h;
      const slope = Math.sqrt(dx * dx + dy * dy);
      const level = 2 ** Math.round(Math.log2(Math.max(1, value)));
      const white = 0.46 * clamp(1.05 - Math.abs(value - level) / (slope || 1e-10));
      const p = 4 * (y * w + x);
      for (let ch = 0; ch < 3; ch++) {
        const base = rgb[ch] + (color - n) * (next[ch] - rgb[ch]);
        img.data[p + ch] = base + white * (255 - base);
      }
      img.data[p + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const src = canvas.toDataURL('image/png');
  rasterCache.set(grid, src);
  return src;
}

export function drawHeatmap(svg, grid, trial, best) {
  const box = svg.getBoundingClientRect();
  const W = Math.max(1, box.width), H = Math.max(1, box.height);
  const small = W < 500 || H < 300;
  const size = small ? 12 : 14;
  const left = small ? 53 : 73, right = W - (small ? 21 : 30);
  const top = small ? 49 : 62, bottom = H - (small ? 43 : 54);
  const w = right - left, h = bottom - top;
  const X = alpha => left + w * alpha / 180;
  const Y = bias => top + h * (100 - bias) / 200;
  const x = X(trial.alpha), y = Y(trial.bias);
  const limit = Math.max(10, Math.ceil(grid.max / 5) * 5);
  const barX = small ? 111 : 155, barW = right - barX;
  const ticks = (barW < 220 ? [0, 2, 10] : [0, 1, 3, 10, 30])
    .filter(v => v < limit * 0.6).concat(limit);
  const tx = v => barX + barW * Math.log1p(v) / Math.log1p(limit);
  const angles = W < 320 ? [0, 60, 120, 180] : [0, 30, 60, 90, 120, 150, 180];
  const biases = [-100, -50, 0, 50, 100];
  const ink = '#0c193c';
  const r = small ? 5 : 6;
  svg.setAttribute('viewBox', '0 0 ' + W + ' ' + H);
  svg.innerHTML = `
    <defs>
      <linearGradient id="gap-scale">
        ${palette.map((rgb, i) => `<stop offset="${i / (palette.length - 1)}" stop-color="rgb(${rgb})"/>`).join('')}
      </linearGradient>
    </defs>
    <image href="${raster(grid, limit)}" x="${left}" y="${top}" width="${w}" height="${h}" preserveAspectRatio="none"/>
    <g fill="none" stroke="#fff" stroke-opacity=".20">
      ${angles.slice(1,-1).map(a => `<path d="M${X(a)} ${top}v${h}"/>`).join('')}
      ${biases.slice(1,-1).map(b => `<path d="M${left} ${Y(b)}h${w}"/>`).join('')}
    </g>
    <g fill="${ink}" font-family="Arial, sans-serif" font-size="${size}" text-anchor="middle">
      <text x="${small ? 11 : 29}" y="20" text-anchor="start">Mean gap E (m)</text>
      <rect x="${barX}" y="9" width="${barW}" height="10" rx="2" fill="url(#gap-scale)" stroke="#0c193c" stroke-opacity=".2"/>
      <text x="${X(90)}" y="${H - 5}">Heading α (°)</text>
      <text transform="translate(${small ? 14 : 22} ${Y(0)}) rotate(-90)">Clock bias B (m)</text>
      <g font-family="'IBM Plex Mono', monospace" font-size="${size - 1}">
        ${ticks.map(v => `<text x="${tx(v)}" y="${size + 20}">${v}</text>`).join('')}
        ${angles.map(a => `<text x="${X(a)}" y="${bottom + size + 5}">${a}</text>`).join('')}
        ${biases.map(b => `<text x="${left - 7}" y="${Y(b) + 4}" text-anchor="end">${String(b).replace('-', '−')}</text>`).join('')}
      </g>
    </g>
    <g fill="none" stroke="${ink}">
      <rect x="${left}" y="${top}" width="${w}" height="${h}" stroke-opacity=".28"/>
      <path d="M${left} ${y}H${right}M${x} ${top}V${bottom}" stroke-width="2" stroke-opacity=".36"/>
      <path d="M${left} ${y}H${right}M${x} ${top}V${bottom}" stroke="#fff" stroke-dasharray="4 3"/>
      <circle cx="${x}" cy="${y}" r="${r + 3}" stroke-width="4"/>
      <circle cx="${x}" cy="${y}" r="${r + 3}" stroke="#fff" stroke-width="2.4"/>
      <path transform="translate(${X(best.alpha)} ${Y(best.bias)})" d="M0 -${r}L${r} 0 0 ${r} -${r} 0Z" fill="#ff7412" stroke-width="1.25"/>
    </g>`;

  return event => {
    const rect = svg.getBoundingClientRect();
    const u = (event.clientX - rect.left) * W / rect.width;
    const v = (event.clientY - rect.top) * H / rect.height;
    return {alpha: 180 * clamp((u - left) / w), bias: 100 - 200 * clamp((v - top) / h)};
  };
}
