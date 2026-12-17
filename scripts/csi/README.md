# Wi-Fi CSI on bailiping.com

The Random thoughts entries open `/csi-monitor/` and `/csi-sensing/`.
These pages share playback controls and the original ESP32-C5 plots from
[BaiLiping/ESP32-C5-WiFi-CSI](https://github.com/BaiLiping/ESP32-C5-WiFi-CSI/tree/85a90b959d7484c84677a57788e2f29d59a4a777).
The source project contains the USB receiver, local monitor, guided tests and Python detector.
The website loads a published recording or reads a visitor-selected CSV in memory.
Live setup links to the local applications only when the visitor follows the link.
The website never requests Wi-Fi credentials, serial access or local API data.

## Data

The CSV and HDF5 downloads under `assets/csi/data/` are verbatim copies of the
[two public 5 GHz captures](https://github.com/BaiLiping/ESP32-C5-WiFi-CSI/tree/85a90b959d7484c84677a57788e2f29d59a4a777/data/empty-room).
Run 1 is the initial capture and Run 2 the second capture. The captures use
channel 44, 20 MHz receiver bandwidth and 52 L-LTF subcarriers. Time in the player
is relative to the first recorded frame. The first and last frame span can be
slightly shorter than the 100-second measurement window.

CSI Sensing uses automatic calibration from the first 12 seconds of each
recording, with the original 4× threshold selected by default. Lower thresholds
can register events even in these empty-room measurements. The website computes
scores locally and never uses a private calibration or session file. Download
scores exports the entire selected recording at the chosen threshold.
The Random thoughts thumbnails show the actual charts at 42.2 seconds in Run 2
with a 30-second history and the sensing threshold set to 1×.

## Rebuild

Use Node.js 24 and run the following in `scripts/csi/`.

```sh
npm ci
npm test
npm run build
```

The build refreshes both route HTML files, the shared bundles under
`assets/csi/ui/` and dependency licenses. Keep the two raw recordings outside
the bundle. Serve the repository root over HTTP for local checks.
After changing homepage entries or metadata, follow the site's category
and search discovery instructions.
