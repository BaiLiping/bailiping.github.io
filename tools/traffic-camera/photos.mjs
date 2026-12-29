// Use the newest timestamp supplied by the panorama viewer. These images may
// be hours or days old. Never present one as a live video.
export const isPanorama = camera => camera?.provider === 'Roundshot';
const loads = new WeakMap();
// Roundshot encodes the camera's local wall clock in the UTC fields of
// datetime. Reading the UTC fields preserves the timestamp in its image path.
const stamp = new Intl.DateTimeFormat('en-US',{month:'short',day:'numeric',hour:'numeric',
  minute:'2-digit',timeZone:'UTC'});
export const captureTime = seconds => stamp.format(new Date(seconds*1000))+' PT';

// Both fire cameras use one public, time-stamped directory. Fetch it only
// while a corresponding image or list thumbnail is visible.
const alertApi = 'https://api.cdn.prod.alertwest.com/api/firecams/v0/cameras';
const pacific = new Intl.DateTimeFormat('en-US',{month:'short',day:'numeric',hour:'numeric',
  minute:'2-digit',timeZone:'America/Los_Angeles'});
let directory, fetchedAt;
function alertDirectory() {
  if (!directory || Date.now()-fetchedAt >= 55000) {
    fetchedAt = Date.now();
    directory = fetch(alertApi,{cache:'no-cache',signal:AbortSignal.timeout(15000)})
      .then(response => {
        if (!response.ok) throw new Error('Camera directory unavailable');
        return response.json();
      }).catch(error => {
        directory = null;
        throw error;
      });
  }
  return directory;
}

export function alertFrame(rows,id) {
  const camera = rows.find(row=>String(row.site?.id)===id);
  const time = Date.parse(camera?.image?.time);
  const url = new URL(camera?.image?.url);
  if (!Number.isFinite(time) || url.origin!=='https://img.cdn.prod.alertwest.com' ||
      !url.pathname.startsWith('/data/img/'+id+'/') || !url.pathname.endsWith('.jpg'))
    throw new Error('Invalid camera image');
  const bearing = Number.parseFloat(camera.position?.pan);
  const heading = ['N','NE','E','SE','S','SW','W','NW'][Math.round(bearing/45)%8];
  const direction = heading ? ' · '+heading+' ('+Math.round(bearing)%360+'°)' : '';
  return {src:url.href, label:'Image · '+pacific.format(time)+' PT'+direction};
}

export async function loadPhoto(img,camera) {
  const token={};
  loads.set(img,token);
  const parent=img.parentElement;
  parent.removeAttribute('data-captured');
  if (camera.videoOnly) return;
  if (camera.alertId) {
    try {
      const frame = alertFrame(await alertDirectory(),camera.alertId);
      if (loads.get(img)!==token) return;
      img.dataset.frameInfo = frame.label;
      img.src = frame.src;
    } catch {
      if (loads.get(img)===token) img.onerror?.();
    }
    return;
  }
  const src=new URL(camera.photo);
  if (!isPanorama(camera)) {
    if (!camera.poster) src.searchParams.set('t',Math.floor(Date.now()/60000));
    img.src=src.href;
    return;
  }
  try {
    const response=await fetch(src,{cache:'no-cache'});
    if (!response.ok) throw new Error('Panorama unavailable');
    const {images}=await response.json();
    if (loads.get(img)!==token) return;
    const frame=images.filter(i=>i.status==='finished' && i.structure?.centerprev?.url_full)
      .sort((a,b)=>b.datetime-a.datetime)[0];
    const url=new URL(frame.structure.centerprev.url_full);
    if (url.protocol!=='https:' || !url.hostname.endsWith('.roundshot.com'))
      throw new Error('Invalid panorama preview');
    parent.dataset.captured=captureTime(frame.datetime);
    img.src=url.href;
  } catch {
    if (loads.get(img)===token) img.onerror?.();
  }
}
