const photo = document.querySelector('#photo');
const preview = document.querySelector('#preview');
const player = document.querySelector('#player');
const message = document.querySelector('#media-message');
const watch = document.querySelector('#watch');
let current, playback;

function status(text, fallback = false) {
  message.textContent = text;
  if (fallback) {
    const link = document.createElement('a');
    link.href = current.url;
    link.textContent = 'Open ' + current.provider;
    message.append(link);
  }
  message.hidden = !text;
}

function watchLabel(text, symbol) {
  watch.querySelector('span').textContent = text;
  watch.querySelector('use').setAttribute('href', '#' + symbol);
}

function stop() {
  if (playback) {
    clearTimeout(playback.timer);
    const { hls, video } = playback;
    playback = null;
    hls?.destroy();
    if (video) {
      video.pause();
      video.removeAttribute('src');
      video.load();
    }
  }
  player.replaceChildren();
  status('');
  watchLabel(current?.stream || current?.embed ? 'Watch live' : 'Camera page',
    current?.stream || current?.embed ? 'play' : 'out');
}

export function refreshPhoto() {
  if (playback || !current) return;
  // One URL per minute prevents a long-open tab reusing a stale decoded frame.
  const snapshot = new URL(current.photo);
  snapshot.searchParams.set('t', Math.floor(Date.now() / 60000));
  preview.src = snapshot.href;
}

export function showCamera(c) {
  current = c;
  stop();
  if (!c) return;
  photo.href = c.photo;
  preview.alt = c.road + ' at ' + c.name;
  preview.removeAttribute('src');
  preview.classList.remove('narrow');
  preview.onload = () => {
    preview.classList.toggle('narrow', preview.naturalWidth / preview.naturalHeight < 1.55);
    if (!playback) status('');
  };
  preview.onerror = () => {
    if (!playback) status('No preview available.', true);
  };
  watch.href = c.url;
  refreshPhoto();
}

async function start() {
  const c = current;
  const session = {};
  playback = session;
  watchLabel('Back to image', 'stop');
  function fail() {
    if (session !== playback) return;
    stop();
    status('The stream is unavailable. Try again or check the source.', true);
  }
  if (c.embed) {
    const frame = document.createElement('iframe');
    frame.title = c.name + ' · ' + c.provider;
    frame.allow = 'autoplay; fullscreen; picture-in-picture';
    frame.src = c.embed;
    status('');
    player.replaceChildren(frame);
    return;
  }
  status('Connecting to ' + c.provider + '…');
  const video = document.createElement('video');
  video.muted = true;
  video.controls = video.playsInline = video.autoplay = true;
  video.setAttribute('aria-label', 'Live camera at ' + c.name);
  session.video = video;
  player.replaceChildren(video);
  session.timer = setTimeout(fail, 18000);
  video.oncanplay = () => {
    if (session !== playback) return;
    clearTimeout(session.timer);
    status('');
  };
  video.addEventListener('error', fail);
  try {
    if (video.canPlayType('application/vnd.apple.mpegurl')) {
      video.src = c.stream;
    } else {
      await import('./vendor/hls.light.min.js');
      if (session !== playback) return;
      if (!window.Hls.isSupported()) return fail();
      const hls = new window.Hls({maxBufferLength: 15, backBufferLength: 15});
      session.hls = hls;
      hls.on(window.Hls.Events.ERROR, (_, event) => {
        if (event.fatal) fail();
      });
      hls.loadSource(c.stream);
      hls.attachMedia(video);
    }
  } catch {
    fail();
  }
}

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
window.addEventListener('pagehide', stop);
setInterval(() => { if (!document.hidden) refreshPhoto(); }, 60000);
