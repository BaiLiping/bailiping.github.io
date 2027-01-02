import { nearbyVideo } from './catalog.mjs?v=31';
import { hasLivePlaylist, unavailablePhoto } from './caltrans.mjs?v=27';
import { isPanorama, loadPhoto } from './photos.mjs?v=30';

const photo = document.querySelector('#photo');
const preview = document.querySelector('#preview');
const player = document.querySelector('#player');
const message = document.querySelector('#media-message');
const watch = document.querySelector('#watch');
const frameInfo = document.querySelector('#frame-info');
const enlarge = document.querySelector('#enlarge');
const viewer = document.querySelector('#image-viewer');
const failed = new Set();
let current, scope, playback, previewFailed = false, streamFailed = false;
let suggestion;

// Freeze this frame and its caption together while the map keeps refreshing.
enlarge.onclick = () => {
  const img = viewer.querySelector('img');
  img.src = preview.currentSrc;
  img.alt = preview.alt;
  document.querySelector('#image-title').textContent = current.name;
  const credit = document.querySelector('.camera-credit:not([hidden])');
  viewer.querySelector('p').textContent = frameInfo.textContent+' · '+(credit?.textContent || current.provider);
  viewer.showModal();
};
viewer.querySelector('button').onclick = () => viewer.close();
viewer.addEventListener('close', () => viewer.querySelector('img').removeAttribute('src'));

async function findVideo(camera, filter, signal) {
  const skip = new Set(failed);
  for (let i=0; i<4 && !signal.aborted; i++) {
    const option = nearbyVideo(camera, filter, skip);
    if (!option) return;
    const {id, embed, stream} = option.camera;
    if (embed || await hasLivePlaylist(stream, signal)) return option;
    skip.add(id);
  }
}

// Preview refreshes may rebuild the message. Share one check per selection
// and discard its result if the visitor moved on or retried the camera.
export async function offerVideo(link, camera, filter) {
  link.removeAttribute('href');
  link.removeAttribute('title');
  link.textContent = 'Checking nearby cameras…';
  link.hidden = false;
  if (!suggestion) {
    const controller = new AbortController();
    suggestion = {controller, result:findVideo(camera, filter, controller.signal)};
  }
  const {controller, result} = suggestion;
  const other = await result;
  if (controller.signal.aborted || !link.isConnected) return;
  if (!other) {
    link.hidden = true;
    return;
  }
  link.href = other.href;
  link.textContent = other.text;
  link.title = 'Different camera, approximate straight-line distance';
}

function cancelSuggestion() {
  suggestion?.controller.abort();
  suggestion = undefined;
}

function status(text, fallback = false, connecting = false) {
  message.textContent = text;
  player.classList.toggle('connecting',connecting);
  const still = !previewFailed && !preview.hidden && preview.naturalWidth>0;
  // An outage message and a nearby link should not obscure the working still.
  if (fallback && still) photo.parentElement.after(message);
  else if (message.parentElement !== photo.parentElement) photo.parentElement.append(message);
  message.classList.toggle('notice',connecting && still);
  if (fallback) {
    const shortcut = document.createElement('a');
    message.append(shortcut);
    offerVideo(shortcut, current, scope);
  }
  message.hidden = !text;
}

function watchLabel(text, symbol) {
  watch.querySelector('span').textContent = text;
  watch.querySelector('use').setAttribute('href', '#' + symbol);
}

function showImage() {
  if (!current || playback) return;
  const canPlay = current.stream || current.embed;
  // An unavailable preview must not cover the link to a working video.
  const noPreview = Boolean(current.videoOnly || (previewFailed && canPlay));
  preview.hidden = noPreview;
  photo.classList.toggle('video-only', noPreview);
  if (streamFailed) {
    watchLabel('Retry live', 'play');
    status('Live video is temporarily unavailable.', true);
  } else {
    const external = isPanorama(current) ? 'Open 360°' : current.firecam ? 'Open viewer' :
      ['Palisades Tahoe','HDOnTap'].includes(current.provider) ? 'Watch on site' : 'Camera page';
    watchLabel(canPlay ? 'Watch live' : external, canPlay ? 'play' : 'out');
    if (current.firecam && previewFailed) status('No image available. Check the provider’s viewer for updates.');
    else if (!canPlay && previewFailed) status('Preview unavailable.', true);
    else status('');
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

export function showCamera(c, filter, play = false) {
  cancelSuggestion();
  if (viewer.open) viewer.close();
  enlarge.hidden = true;
  delete frameInfo.dataset.stale;
  current = c;
  scope = filter;
  streamFailed = previewFailed = false;
  stop(false);
  if (!c) return;
  photo.classList.toggle('poster', Boolean(c.poster));
  // Copied links and new tabs should reach the same player as a normal click.
  const link = (filter==='scenic' ? '#scenic/' : '#camera/') + c.id;
  photo.href = watch.href = c.stream || c.embed ? link : c.url;
  photo.setAttribute('aria-label',c.stream || c.embed ? 'Play live camera' :
    isPanorama(c) ? 'Open panorama' : 'Open '+c.provider+' camera page');
  photo.parentElement.classList.toggle('wildfire',Boolean(c.firecam));
  document.querySelector('#centerville-link').hidden = c.id!=='7876';
  document.querySelector('#marble-note').hidden = c.id!=='marble1';
  document.querySelector('#lab-credit').hidden = c.provider!=='ALERTWildfire';
  document.querySelector('#carson-presets').hidden = c.id!=='carsoncitycam';
  frameInfo.textContent = c.id==='carsoncitycam' ? 'Approximate downtown pin.' :
    c.id==='johnsonmeadow' ? 'The pin marks the meadow. Camera location is approximate.' :
    c.id==='idlehour-slaketahoe' ? 'Rotating lake view from the Idle Hour on the south shore.' :
    c.id==='baybridge' ? 'Approximate pin on the San Francisco approach.' :
    c.id==='hopevalley' ? 'Snow conditions on the hotel grounds near Highway 88.' :
    c.id==='bearvalley' ? 'Looking south from the store toward Highway 4 and the meadow.' :
    c.provider==='HDOnTap' ? 'Runway preview. Watch the rotating live camera on HDOnTap.' : '';
  document.querySelector('#camera-note').hidden = !frameInfo.textContent && !c.firecam && c.id!=='7876';
  preview.alt = c.firecam ? c.name+' · '+c.provider : c.road + ' at ' + c.name;
  preview.removeAttribute('src');
  if (c.provider === 'Caltrans') preview.crossOrigin = 'anonymous';
  else preview.removeAttribute('crossorigin');
  preview.classList.remove('narrow');
  preview.onload = () => {
    if (c.provider === 'Caltrans' && unavailablePhoto(preview)) return preview.onerror();
    if (c.firecam) {
      frameInfo.textContent = preview.dataset.frameInfo;
      frameInfo.dataset.stale = preview.dataset.stale;
      enlarge.hidden = false;
    }
    preview.classList.toggle('narrow', preview.naturalWidth / preview.naturalHeight < 1.55);
    previewFailed = false;
    if (player.classList.contains('connecting')) message.classList.add('notice');
    showImage();
  };
  preview.onerror = () => {
    if (c.firecam) {
      frameInfo.textContent = '';
      enlarge.hidden = true;
    }
    previewFailed = true;
    showImage();
  };
  showImage();
  refreshPhoto();
  if (play && (c.stream || c.embed)) start();
}

// Chrome can advertise native HLS and report canplay without advancing the clock.
// Prefer Media Source playback when available. Retain the native path for Safari.
async function start(attempt = 0) {
  cancelSuggestion();
  const c = current;
  const session = {};
  const retries = c.provider === 'Caltrans' ? 2 : 1;
  playback = session;
  streamFailed = false;
  watchLabel('Close video', 'stop');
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
      watchLabel('Close video', 'stop');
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
window.addEventListener('pagehide', () => {stop(); cancelSuggestion();});
setInterval(() => { if (!document.hidden) refreshPhoto(); }, 60000);
