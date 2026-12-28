# Traffic Camera

The static page uses Leaflet with [OpenStreetMap](https://www.openstreetmap.org/copyright) tiles. Each Google Maps link uses the public camera coordinates. The initial viewport fits the cameras. The page does not ask for a visitor's location or save a route origin.

## Camera directory

The December 27, 2026 catalog includes 106 [Nevada 511](https://www.nvroads.com/cctv) sites, 57 [Caltrans](https://cwwp2.dot.ca.gov/vm/streamlist.htm) views, five [Tahoe Weather Cam](https://tahoeweathercam.com/) community views and four [Heavenly](https://www.skiheavenly.com/the-mountain/mountain-conditions/mountain-cams.aspx) mountain cameras. The directory is a snapshot of the public listings. The browser requests images and video directly from their providers. Camera outages, delays and changed stream URLs are possible. Check road reports and posted restrictions before driving.

- For Nevada, compare the [map inventory](https://www.nvroads.com/map/mapIcons/Cameras) with the public camera table. Keep the published site ID, exact roadway search text and public video URL where available. Leave the stream field absent for sites without video. The source link still opens the camera page.
- California coordinates and stream names come from [District 3](https://cwwp2.dot.ca.gov/data/d3/cctv/cctvStatusD03.json) and [District 10](https://cwwp2.dot.ca.gov/data/d10/cctv/cctvStatusD10.json). Keep separate views for multiple cameras at the same interchange. The two Forni Road stream links in the source repeated the `.stream` suffix. The directory uses the verified single-suffix endpoints.
- Community pins approximate the named public intersection or business. Use the provider's embedded players, thumbnails and camera pages. Heavenly pins approximate the public upper lift stations, the gondola observation deck and East Peak Lodge, based on OpenStreetMap. A resort player can require a second tap on its play control.
- The airport approaches run north from Carson Valley on US-395 and I-580 or east from Truckee on I-80 and south on I-580. Both end at [Plumb Lane](https://www.renoairport.com/parking-transportation/address-directions/). Camera order describes the corridor, not turn-by-turn directions.

Edit the public records in `cameras.mjs`. Region groups can overlap. Use `#rno` and `#truckee` for the airport lists, or append a camera ID such as `#rno/7780` to select a view. Use `#heavenly` for the resort. The default has no fragment. Run `node --test tools/traffic-camera/*.test.mjs` from the site root. Serve the repository over HTTP to check the map, playback and fallback links.

## 3D terrain

[Open 3D](https://bailiping.com/tools/traffic-camera/?view=3d) uses MapLibre GL JS. The normal link opens in 2D and loads no 3D tiles or WebGL code. The tabs share camera selection, the player, filters and the profile cursor. The URL can combine the view and a bookmark, such as `?view=3d#heavenly` or `?view=3d#rno/7780`.

Drag to pan and use the wheel or pinch to zoom. Right-drag or use two fingers to turn and tilt. The arrows and tilt slider also control the viewpoint. The crosshair zooms to the selected camera. The camera button hides pins, the corner brackets reset the view and the four arrows open full screen.

The view starts with 2× height for legibility. Choose 1× for true proportions. This multiplier never changes the reported elevations. The ground surface comes from the same USGS 3DEP source grid as the profiles. [USGS and USDA aerial imagery](https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer) is historical. Labels, water, roads and building footprints come from [OpenFreeMap](https://openfreemap.org/), © [OpenMapTiles](https://openmaptiles.org/) and [OpenStreetMap contributors](https://www.openstreetmap.org/copyright). Buildings appear at street zoom where data is available. Heights may be estimates. The terrain does not model road decks or current snow cover.

The local `dem/` pyramid contains 256 px XYZ tiles, zoom levels 6–11, encoded in Terrarium RGB with whole-meter heights. Source pixels are bilinearly sampled and averaged over each output footprint. The most detailed tiles sample about every 59 m at Tahoe. The tiles cover the camera region and its surroundings. Data outside the local region can appear flat. To regenerate from the eight 1 arc-second GeoTIFFs listed below, install NumPy, SciPy and rasterio and run `python3 tools/traffic-camera/build-dem.py /path/to/tiles`. Keep the original file names such as `USGS_1_n39w120.tif`.

## Elevation and route data

The colored overlay uses [USGS 3DEP](https://apps.nationalmap.gov/viewer/) one-arc-second elevation models accessed on December 27, 2026. The eight public tiles cover 38–40° N and 122–118° W. Their names follow the [USGS tile directory](https://prd-tnm.s3.amazonaws.com/index.html?prefix=StagedProducts/Elevation/1/TIFF/current/) pattern from `n39w119` to `n40w122`. The unprojected grid supplies approximate ground heights, not road deck, snow or lift heights.

- Camera and route heights use bilinear sampling of the native grid, converted from meters and rounded to 10 ft.
- `elevation.png` is a data grid in Web Mercator with 50 ft steps and value 255 for Lake Tahoe. The browser uses the same palette for the grid and the scale. The overlay applies only inside the regional extent.
- `profiles.mjs` contains equally spaced samples along ten example road routes from [OSRM](https://project-osrm.org/) and the [Heavenly Gondola alignment](https://www.openstreetmap.org/way/313466568). Route geometry © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), ODbL. Profiles illustrate terrain and do not account for current closures.
- `map-preview.png` is a 1200 × 630 capture of the regional Leaflet map with OpenStreetMap and USGS attribution. Use the same image for Open Graph and Twitter cards.

## Playback checks

A valid page can show a provider outage. Verify that the player clock advances. On failure the app tries a second playback path where supported and keeps the source link and any available image. The nearby link selects a different labeled camera. It never replaces a feed automatically. The application does not store outage flags between visits.

## Libraries

Local distributions come from Leaflet 1.9.4 and hls.js 1.7.5 (light build). The latter loads on demand for browsers without native HLS. The 3D tab uses the browser module, worker and stylesheet from [MapLibre GL JS 6.23.1](https://github.com/maplibre/maplibre-gl-js/releases/tag/v6.23.1). The files under `vendor/` include their licenses. The distributable files omit source map references and trailing whitespace.
