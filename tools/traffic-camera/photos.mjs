// Use the newest timestamp supplied by the panorama viewer. These images may
// be hours or days old. Never present one as a live video.
export const isPanorama = camera => camera?.provider === 'Roundshot';
const loads = new WeakMap();
// Roundshot encodes the camera's local wall clock in the UTC fields of
// datetime. Reading the UTC fields preserves the timestamp in its image path.
const stamp = new Intl.DateTimeFormat('en-US',{month:'short',day:'numeric',hour:'numeric',
  minute:'2-digit',timeZone:'UTC'});
export const captureTime = seconds => stamp.format(new Date(seconds*1000))+' PT';

// ALERTWildfire publishes a shared GeoJSON directory for its public viewer.
// Only request it while a lookout or a corresponding thumbnail is visible.
const fireRoot = 'https://s3-us-west-2.amazonaws.com/awf-data-public-prod/';
const pacific = new Intl.DateTimeFormat('en-US',{month:'short',day:'numeric',year:'numeric',
  hour:'numeric',minute:'2-digit',timeZone:'America/Los_Angeles'});
let directory, fetchedAt;
function alertDirectory() {
  if (!directory || Date.now()-fetchedAt >= 55000) {
    fetchedAt = Date.now();
    directory = fetch(fireRoot+'all-cameras.json',{cache:'no-cache',signal:AbortSignal.timeout(15000)})
      .then(response => {
        if (!response.ok) throw new Error('Camera directory unavailable');
        return response.json();
      }).then(data => data.features.map(f=>f.properties)).catch(error => {
        directory = null;
        throw error;
      });
  }
  return directory;
}

export function alertFrame(rows,slug,thumbnail=false) {
  const camera = rows.find(row=>row.camera_slug===slug);
  const time = Date.parse(camera?.last_update_at);
  if (!Number.isFinite(time) || !/^[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$/i.test(camera.id))
    throw new Error('Invalid camera image');
  const bearing = Number.parseFloat(camera.az_current);
  const degrees = (Math.round(bearing)%360+360)%360;
  const heading = ['N','NE','E','SE','S','SW','W','NW'][Math.round(degrees/45)%8];
  const direction = heading ? ' · '+heading+' ('+degrees+'°)' : '';
  const stale = Date.now()-time > 5*60000;
  const src = fireRoot+camera.id+'/latest_'+(thumbnail ? 'thumb' : 'full')+'.jpg?t='+Math.floor(time/1000);
  return {src, stale, label:(stale ? 'Older image' : 'Image')+' · '+pacific.format(time)+' PT'+direction};
}

export async function loadPhoto(img,camera,thumbnail=false) {
  const token={};
  loads.set(img,token);
  const parent=img.parentElement;
  parent.removeAttribute('data-captured');
  if (camera.videoOnly) return;
  if (camera.firecam) {
    try {
      const frame = alertFrame(await alertDirectory(),camera.firecam,thumbnail);
      if (loads.get(img)!==token) return;
      img.dataset.frameInfo = frame.label;
      img.dataset.stale = String(frame.stale);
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
