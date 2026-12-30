// Caltrans sometimes serves a successful, freshly timestamped JPEG containing
// only its two-line blue outage notice. Check the template, never brightness
// alone. White snow or a dark road is not evidence of an outage.
export function isOutageCard(rgba) {
  let white=0, upper=0, lower=0;
  for (let y=0; y<220; y+=2) {
    for (let x=0; x<320; x+=2) {
      const i=4*(y*320+x), r=rgba[i], g=rgba[i+1], b=rgba[i+2];
      if (y<68 || y>=168) {
        if (r>238 && g>238 && b>238) white++;
      } else if (x>=48 && x<272 && b>r+55 && b>g+55) {
        if (y>=80 && y<114) upper++;
        if (y>=124 && y<158) lower++;
      }
    }
  }
  return white>9300 && upper>300 && lower>300;
}

export function unavailablePhoto(img) {
  if (img.naturalWidth!==320 || img.naturalHeight!==260) return false;
  const canvas=document.createElement('canvas');
  canvas.width=320;
  canvas.height=220;
  const ctx=canvas.getContext('2d');
  if (!ctx) return false;
  ctx.drawImage(img,0,0);
  try {
    return isOutageCard(ctx.getImageData(0,0,320,220).data);
  } catch {
    // An unreadable cross-origin image is not a confirmed outage.
    return false;
  }
}

// Caltrans and Nevada 511 can both serve fresh thumbnails for offline streams.
// Check for a segment in an open HLS playlist without starting a second player.
export async function hasLivePlaylist(url, signal) {
  const timeout = new AbortController();
  const cancel = () => timeout.abort();
  const timer = setTimeout(cancel, 4500);
  signal.addEventListener('abort',cancel);
  try {
    for (let depth=0; depth<2; depth++) {
      if (signal.aborted) return false;
      const response = await fetch(url, {signal:timeout.signal, cache:'no-store'});
      if (!response.ok) return false;
      const text = await response.text();
      if (!text.startsWith('#EXTM3U') || text.includes('#EXT-X-ENDLIST')) return false;
      const file = text.split(/\r?\n/).find(line => line && !line.startsWith('#'));
      if (!file) return false;
      if (text.includes('#EXTINF:')) return true;
      if (!text.includes('#EXT-X-STREAM-INF:')) return false;
      url = new URL(file,response.url || url);
      if (url.protocol !== 'https:') return false;
    }
    return false;
  } catch {
    return false;
  } finally {
    clearTimeout(timer);
    signal.removeEventListener('abort',cancel);
  }
}
