import { catalog, milesBetween, nearby, results } from './catalog.mjs?v=26';
import { suggestCamera, unavailablePhoto } from './caltrans.mjs';
import { isPanorama, loadPhoto } from './photos.mjs?v=24';

const photo = document.querySelector('#photo');
const preview = document.querySelector('#preview');
const player = document.querySelector('#player');
const message = document.querySelector('#media-message');
const watch = document.querySelector('#watch');
const frameInfo = document.querySelector('#frame-info');
const nearVideo = document.querySelector('#near-video');
const bayVideos = results('sf-video');
const failed = new Set();
let current, playback, previewFailed = false, streamFailed = false;

function status(text, fallback = false, connecting = false) {
  message.textContent = text;
  player.classList.toggle('connecting',connecting);
  const still = !previewFailed && !preview.hidden && preview.naturalWidth>0;
  // An outage message and a nearby link should not obscure the working still.
  if (fallback && still) photo.parentElement.after(message);
  else if (message.parentElement !== photo.parentElement) photo.parentElement.append(message);
  message.classList.toggle('notice',connecting && still);
  if (fallback) {
    const link = document.createElement('a');
    link.href = current.url;
    link.textContent = 'Open ' + current.provider;
    const options = document.createElement('span');
    options.append(link);
    const caltrans = current.provider === 'Caltrans';
    const alternate = !caltrans && nearby(current, failed);
    if (alternate) {
      const shortcut = document.createElement('a');
      shortcut.href = '#camera/' + alternate.id;
      shortcut.textContent = 'Nearby · ' + alternate.name;
      options.append(shortcut);
    }
    message.append(options);
    if (caltrans) suggestCamera(options,current,catalog,previewFailed || preview.hidden);
  }
  message.hidden = !text;
}

function watchLabel(text, symbol) {
  watch.querySelector('span').textContent = text;
  watch.querySelector('use').setAttribute('href', '#' + symbol);
}

function showImage() {
  if (!current || playback) return;
  if (streamFailed) {
    watchLabel('Retry live', 'play');
    status(!previewFailed && !preview.hidden && preview.naturalWidth ?
      'Video unavailable. Showing the camera image.' : 'Live video is temporarily unavailable.', true);
  } else {
    const canPlay = current.stream || current.embed;
    const external = isPanorama(current) ? 'Open 360°' : current.alertId ? 'Open viewer' :
      ['Palisades Tahoe','HDOnTap'].includes(current.provider) ? 'Watch on site' :
      current.district ? 'Open Caltrans' : 'Camera page';
    watchLabel(canPlay ? 'Watch live' : external, canPlay ? 'play' : 'out');
    if (!canPlay && !current.district && !current.preview && !current.alertId) status('No live video listed by ' + current.provider + '.', true);
    else status(previewFailed ? (current.provider==='Caltrans' ? 'Caltrans image unavailable.' : 'Preview unavailable.') : '', previewFailed);
  }
}

function stop(redraw = true) {
  if (playback) {
    const { timer, hls, video } = playback;
    playback = null;
    clearTimeout(timer);
    hls?.destroy();
    if (video) {
      video.pause();
      video.removeAttribute('src');
      video.load();
    }
  }
  player.replaceChildren();
  if (redraw) showImage();
}

export function refreshPhoto() {
  if (playback || !current) return;
  loadPhoto(preview,current);
}

export function showCamera(c, scope) {
  current = c;
  streamFailed = previewFailed = false;
  stop();
  if (!c) return;
  photo.classList.toggle('poster', Boolean(c.poster));
  photo.classList.toggle('video-only', Boolean(c.videoOnly));
  // A preview is always a link to the camera or its player, never a static file.
  photo.href = watch.href = c.url;
  photo.setAttribute('aria-label',c.stream || c.embed ? 'Play live camera' :
    isPanorama(c) ? 'Open panorama' : 'Open '+c.provider+' camera page');
  photo.parentElement.classList.toggle('wildfire',Boolean(c.alertId));
  // A working still can be all Caltrans offers, especially on the Bay Bridge.
  const alternative = c.district==='d4' && nearby(c,failed,bayVideos,6);
  nearVideo.hidden = !alternative;
  if (alternative) {
    const miles = milesBetween(c,alternative);
    const distance = miles<.1 ? 'under 0.1 mi' : '≈ '+miles.toFixed(1)+' mi';
    const group = alternative.groups.includes(scope) ? scope : scope==='all' ? 'camera' : 'sf-video';
    nearVideo.href = '#'+group+'/'+alternative.id;
    nearVideo.textContent = 'Nearby video · '+alternative.road+' · '+alternative.name+' · '+distance;
    nearVideo.title = 'Open a separate camera. Approximate straight-line distance.';
  }
  document.querySelector('#camera-note').hidden = !alternative && !c.groups.includes('scenic') && c.id!=='baybridge';
  document.querySelector('#alert-credit').hidden = !c.alertId;
  document.querySelector('#carson-presets').hidden = c.id!=='carsoncitycam';
  frameInfo.textContent = c.id==='carsoncitycam' ? 'Approximate downtown pin.' :
    c.id==='baybridge' ? 'Approximate pin on the San Francisco approach.' :
    c.provider==='HDOnTap' ? 'Runway preview. Watch the rotating live camera on HDOnTap.' : '';
  preview.hidden = Boolean(c.videoOnly);
  preview.alt = c.road + ' at ' + c.name;
  preview.removeAttribute('src');
  if (c.provider === 'Caltrans') preview.crossOrigin = 'anonymous';
  else preview.removeAttribute('crossorigin');
  preview.classList.remove('narrow');
  preview.onload = () => {
    if (c.provider === 'Caltrans' && unavailablePhoto(preview)) return preview.onerror();
    if (c.alertId) frameInfo.textContent = preview.dataset.frameInfo;
    preview.classList.toggle('narrow', preview.naturalWidth / preview.naturalHeight < 1.55);
    previewFailed = false;
    if (player.classList.contains('connecting')) message.classList.add('notice');
    showImage();
  };
  preview.onerror = () => {
    if (c.alertId) frameInfo.textContent = '';
    previewFailed = true;
    showImage();
  };
  refreshPhoto();
}

// Chrome can advertise native HLS and report canplay without advancing the clock.
// Prefer Media Source playback when available. Retain the native path for Safari.
async function start(attempt = 0) {
  const c = current;
  const session = {};
  const retries = c.provider === 'Caltrans' ? 2 : 1;
  playback = session;
  streamFailed = false;
  watchLabel(c.videoOnly ? 'Close video' : 'Back to image', 'stop');
  if (c.embed) {
    const frame = document.createElement('iframe');
    frame.title = c.name + ' · ' + c.provider;
    frame.allow = 'autoplay; fullscreen; picture-in-picture';
    frame.referrerPolicy = 'origin';
    frame.src = c.embed;
    status('');
    player.replaceChildren(frame);
    return;
  }

  status(attempt ? 'Reconnecting…' : 'Connecting to ' + c.provider + '…',false,true);
  const video = document.createElement('video');
  video.muted = true;
  video.controls = video.playsInline = video.autoplay = true;
  video.setAttribute('aria-label', 'Live camera at ' + c.name);
  session.video = video;
  player.replaceChildren(video);

  function fail() {
    if (session !== playback) return;
    if (attempt < retries && !document.hidden) {
      stop(false);
      // Keep cancellation on selection, navigation and tab changes effective
      // during the short delay between attempts.
      const pending = {};
      playback = pending;
      watchLabel(c.videoOnly ? 'Close video' : 'Back to image', 'stop');
      status('Reconnecting…',false,true);
      pending.timer = setTimeout(() => {
        if (playback === pending) start(attempt+1);
      }, 1100*(attempt+1));
    } else {
      failed.add(c.id);
      streamFailed = true;
      stop();
      refreshPhoto();
    }
  }

  function armTimeout(ms) {
    clearTimeout(session.timer);
    session.timer = setTimeout(fail, ms);
  }
  armTimeout(18000);
  let lastTime = -1;
  video.addEventListener('timeupdate', () => {
    if (session !== playback || video.paused || !video.videoWidth || video.currentTime <= 0 ||
        video.currentTime === lastTime) return;
    if (lastTime < 0) { failed.delete(c.id); status(''); }
    lastTime = video.currentTime;
    armTimeout(20000);
  });
  video.addEventListener('pause', () => {
    if (session === playback && lastTime >= 0) clearTimeout(session.timer);
  });
  video.addEventListener('play', () => {
    if (session === playback) armTimeout(18000);
  });
  video.addEventListener('ended', fail);
  video.addEventListener('error', fail);
  try {
    const native = video.canPlayType('application/vnd.apple.mpegurl');
    const useNative = native && attempt === retries;
    if (!useNative) await import('./vendor/hls.light.min.js');
    if (session !== playback) return;
    if (useNative || !window.Hls?.isSupported()) {
      if (!native) return fail();
      video.src = c.stream;
    } else {
      const hls = new window.Hls({
        maxBufferLength: 20, backBufferLength: 10, liveSyncDurationCount: 2,
        // A camera's first segment can be ten seconds long.
        startFragPrefetch: true,
      });
      session.hls = hls;
      hls.on(window.Hls.Events.ERROR, (_, event) => {
        if (event.fatal) fail();
      });
      hls.loadSource(c.stream);
      hls.attachMedia(video);
    }
    await video.play();
  } catch (error) {
    if (session !== playback) return;
    if (error.name === 'NotAllowedError') {
      clearTimeout(session.timer);
      status('');
    } else fail();
  }
}

photo.addEventListener('click', event => {
  if ((!current?.stream && !current?.embed) ||
      event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  event.preventDefault();
  watch.click();
});
watch.addEventListener('click', event => {
  if (!current || (!current.stream && !current.embed) ||
      event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  event.preventDefault();
  if (playback) {
    stop();
    refreshPhoto();
  } else start();
});
document.addEventListener('visibilitychange', () => {
  if (document.hidden && playback && !document.pictureInPictureElement) stop();
  if (!document.hidden) refreshPhoto();
});
window.addEventListener('pagehide', () => stop());
setInterval(() => { if (!document.hidden) refreshPhoto(); }, 60000);
