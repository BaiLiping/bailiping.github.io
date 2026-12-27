# Traffic Camera

The static page uses Leaflet with [OpenStreetMap](https://www.openstreetmap.org/copyright) tiles. Each Google Maps link uses the public camera coordinates. The initial viewport fits the cameras. The page does not ask for a visitor's location or save a route origin.

## Camera directory

The December 27, 2026 catalog includes 106 [Nevada 511](https://www.nvroads.com/cctv) sites, 57 [Caltrans](https://cwwp2.dot.ca.gov/vm/streamlist.htm) views and five [Tahoe Weather Cam](https://tahoeweathercam.com/) community views. The directory is a snapshot of the public listings. The browser requests images and video directly from their providers. Camera outages, delays and changed stream URLs are possible. Check road reports and posted restrictions before driving.

- For Nevada, compare the [map inventory](https://www.nvroads.com/map/mapIcons/Cameras) with the public camera table. Keep the published site ID, exact roadway search text and public video URL where available. Leave the stream field absent for sites without video. The source link still opens the camera page.
- California coordinates and stream names come from [District 3](https://cwwp2.dot.ca.gov/data/d3/cctv/cctvStatusD03.json) and [District 10](https://cwwp2.dot.ca.gov/data/d10/cctv/cctvStatusD10.json). Keep separate views for multiple cameras at the same interchange.
- Community pins approximate the named public intersection or business. Use the provider's embedded players, thumbnails and camera pages.
- The airport approaches run north from Carson Valley on US-395 and I-580 or east from Truckee on I-80 and south on I-580. Both end at [Plumb Lane](https://www.renoairport.com/parking-transportation/address-directions/). Camera order describes the corridor, not turn-by-turn directions.

Edit the public records in `cameras.mjs`. Region groups can overlap. Use `#rno` and `#truckee` for the airport lists, or append a camera ID such as `#rno/7780` to select a view. Run `node --test tools/traffic-camera/catalog.test.mjs` from the site root. Serve the repository over HTTP to check the map, playback and fallback links.

## Libraries

Local distributions come from Leaflet 1.9.4 and hls.js 1.7.5 (light build). The latter loads on demand for browsers without native HLS. The files under `vendor/` include their licenses. The distributable files omit source map references and trailing whitespace.
