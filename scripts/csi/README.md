# Live Wi-Fi CSI on bailiping.com

The two Random thoughts links are live views of an ESP32-C5 attached to the
visitor's computer. The pages use the local
[WiFi-CSI services](https://github.com/BaiLiping/ESP32-C5-WiFi-CSI).
The services own the serial connection, Wi-Fi setup, rolling history and detector.

## Use

After the Ubuntu receiver setup, run `./CSI-Sensing/start.sh --web` in the
WiFi-CSI checkout. Open [CSI Monitor](https://bailiping.com/csi-monitor/) or
[CSI Sensing](https://bailiping.com/csi-sensing/) on that computer. Choose
**Connect** and allow local access in the browser if prompted.

The green **Live** indicator appears when the service reports fresh data.
**Pause** freezes the display. **Resume** jumps to the latest measurements.
**Disconnect** stops polling and clears the view. A connected tab can switch
between the pages. Session storage holds only the connection preference.
Run `./CSI-Sensing/start.sh --no-web` on the host to revoke website access.

## Data flow

The pages use credential-free GET requests to `/api/web-live` on IPv4 loopback.
Each page has a content security policy restricting fetches to its own service.
The host permits the exact HTTPS origin and gates this endpoint on local opt-in.

* Monitor uses port 8765. The first request returns the current rolling window.
  Subsequent requests carry the session and last frame number in the
  `X-CSI-View` header. The browser decodes new complex I/Q pairs and keeps up
  to 61 seconds for the plots. A session change discards the old window.
* Sensing uses port 8766. The app displays the live Python detector's baseline
  status, scores, thresholds, subcarrier changes and events over the last two
  minutes. Calibrate or run guided tests from the local desktop app.

The 640 × 336 Random thoughts previews are static illustrations based on the
project's public measurements. No visitor data goes into the site build.

## Rebuild

Use Node.js 24 in `scripts/csi/`.

```sh
npm ci
npm test
npm run build
```

The build refreshes both route HTML files, shared bundles under `assets/csi/ui/`
and dependency licenses. Regenerate the search index after changing metadata.
Test browser permissions and the live data flow from the HTTPS production origin.
Do not enable additional origins for testing.
