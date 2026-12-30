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

export function alternatives(camera, rows) {
  const scale=Math.cos(camera.lat*Math.PI/180);
  return rows.filter(c=>c.provider==='Caltrans' && c.photo && c.id!==camera.id)
    .map(c=>({camera:c, miles:69*Math.hypot(c.lat-camera.lat,scale*(c.lng-camera.lng))}))
    .filter(({camera:c,miles})=>miles <= (c.road===camera.road ? 18 : 4))
    .sort((a,b)=>Number(a.camera.road!==camera.road)-Number(b.camera.road!==camera.road) || a.miles-b.miles)
    .slice(0,4);
}

function hasImage(camera) {
  return new Promise(resolve=>{
    const img=new Image();
    const timeout=setTimeout(()=>resolve(false),4000);
    img.crossOrigin='anonymous';
    img.onload=()=>{clearTimeout(timeout); resolve(unavailablePhoto(img) ? null : img);};
    img.onerror=()=>{clearTimeout(timeout); resolve(false);};
    img.src=camera.photo+'?t='+Math.floor(Date.now()/60000);
  });
}

// Keep the selected camera and its map pin intact. Offer a verified alternative
// only while the original outage message is still visible.
export async function suggestCamera(parent,camera,rows,showPreview) {
  for (const {camera:next,miles} of alternatives(camera,rows)) {
    if (!parent.isConnected) return;
    const img=await hasImage(next);
    if (!img) continue;
    if (!parent.isConnected) return;
    const link=document.createElement('a');
    link.href='#camera/'+next.id;
    link.textContent='Nearby · '+next.road+' · '+next.name+' · '+
      (miles<.05 ? 'same location' : '≈ '+miles.toFixed(1)+' mi');
    link.title='Working image · Approximate straight-line distance';
    if (showPreview) {
      img.alt='';
      link.className='nearby-view';
      link.prepend(img);
    }
    parent.append(link);
    return;
  }
}
