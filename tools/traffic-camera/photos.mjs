// Use the newest timestamp supplied by the panorama viewer. These images may
// be hours or days old. Never present one as a live video.
export const isPanorama = camera => camera?.provider === 'Roundshot';
const loads = new WeakMap();
// Roundshot encodes the camera's local wall clock in the UTC fields of
// datetime. Reading the UTC fields preserves the timestamp in its image path.
const stamp = new Intl.DateTimeFormat('en-US',{month:'short',day:'numeric',hour:'numeric',
  minute:'2-digit',timeZone:'UTC'});
export const captureTime = seconds => stamp.format(new Date(seconds*1000))+' PT';

export async function loadPhoto(img,camera) {
  const token={};
  loads.set(img,token);
  const parent=img.parentElement;
  parent.removeAttribute('data-captured');
  if (camera.videoOnly) return;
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
