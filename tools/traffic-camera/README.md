# Traffic Camera

The [Traffic Camera page](https://bailiping.com/tools/traffic-camera/) opens directly on the 3D terrain. Each Google Maps link uses the public camera coordinates. The page does not ask for a visitor's location or save a route origin.

## Camera directory

The December 27, 2026 catalog includes 106 [Nevada 511](https://www.nvroads.com/cctv) sites, 57 [Caltrans](https://cwwp2.dot.ca.gov/vm/streamlist.htm) views, five [Tahoe Weather Cam](https://tahoeweathercam.com/) community views and four [Heavenly](https://www.skiheavenly.com/the-mountain/mountain-conditions/mountain-cams.aspx) mountain cameras. The directory is a snapshot of the public listings. The browser requests images and video directly from their providers. Camera outages, delays and changed stream URLs are possible. Check road reports and posted restrictions before driving.

- For Nevada, compare the [map inventory](https://www.nvroads.com/map/mapIcons/Cameras) with the public camera table. Keep the published site ID, exact roadway search text and public video URL where available. Leave the stream field absent for sites without video. The source link still opens the camera page.
- California coordinates and stream names come from [District 3](https://cwwp2.dot.ca.gov/data/d3/cctv/cctvStatusD03.json) and [District 10](https://cwwp2.dot.ca.gov/data/d10/cctv/cctvStatusD10.json). Keep separate views for multiple cameras at the same interchange. The two Forni Road stream links in the source repeated the `.stream` suffix. The directory uses the verified single-suffix endpoints.
- Community pins approximate the named public intersection or business. Use the provider's embedded players, thumbnails and camera pages. Heavenly pins approximate the public upper lift stations, the gondola observation deck and East Peak Lodge, based on OpenStreetMap. A resort player can require a second tap on its play control.
- The airport approaches run north from Carson Valley on US-395 and I-580 or east from Truckee on I-80 and south on I-580. Both end at [Plumb Lane](https://www.renoairport.com/parking-transportation/address-directions/). Camera order describes the corridor, not turn-by-turn directions.

Edit the public records in `cameras.mjs`. Region groups can overlap. Use `#rno` and `#truckee` for the airport lists, or append a camera ID such as `#rno/7780` to select a view. Use `#heavenly` for the resort. The default has no fragment. Run `node --test tools/traffic-camera/*.test.mjs` from the site root. Serve the repository over HTTP to check the map, playback and fallback links.

## 3D terrain

MapLibre GL JS renders the terrain. The camera directory, player and profile chart remain usable when WebGL is unavailable. Older links with a view parameter keep their camera or route selection and use the clean URL.

Drag to pan and use the wheel or pinch to zoom. Right-drag or use two fingers to turn and tilt. The arrows and tilt slider also control the viewpoint. The crosshair zooms to the selected camera. The camera button hides pins, the corner brackets reset the view and the four arrows open full screen.

The view starts with 2× height for legibility. Choose 1× for true proportions. This multiplier never changes the reported elevations. The ground surface comes from the same USGS 3DEP source grid as the profiles. [USGS and USDA aerial imagery](https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer) is historical. Labels, water, roads and building footprints come from [OpenFreeMap](https://openfreemap.org/), © [OpenMapTiles](https://openmaptiles.org/) and [OpenStreetMap contributors](https://www.openstreetmap.org/copyright). Buildings appear at street zoom where data is available. Heights may be estimates. The terrain represents ground height. Satellite observations provide a separate snow layer.

The local `dem/` pyramid contains 256 px XYZ tiles, zoom levels 6–11, encoded in Terrarium RGB with whole-meter heights. Source pixels are bilinearly sampled and averaged over each output footprint. The most detailed tiles sample about every 59 m at Tahoe. The tiles cover the camera region and its surroundings. Data outside the local region can appear flat. To regenerate from the eight 1 arc-second GeoTIFFs listed below, install NumPy, SciPy and rasterio and run `python3 tools/traffic-camera/build-dem.py /path/to/tiles`. Keep the original file names such as `USGS_1_n39w120.tif`.

## Elevation and route data

The colored overlay uses [USGS 3DEP](https://apps.nationalmap.gov/viewer/) one-arc-second elevation models accessed on December 27, 2026. The eight public tiles cover 38–40° N and 122–118° W. Their names follow the [USGS tile directory](https://prd-tnm.s3.amazonaws.com/index.html?prefix=StagedProducts/Elevation/1/TIFF/current/) pattern from `n39w119` to `n40w122`. The unprojected grid supplies approximate ground heights, not road deck, snow or lift heights.

- Camera and route heights use bilinear sampling of the native grid, converted from meters and rounded to 10 ft.
- The pointer reads ground height from the loaded terrain tiles at the current zoom. The readout removes the display multiplier before converting to feet or meters.
- `profiles.mjs` contains equally spaced samples along ten example road routes from [OSRM](https://project-osrm.org/) and the [Heavenly Gondola alignment](https://www.openstreetmap.org/way/313466568). Route geometry © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), ODbL. Profiles illustrate terrain and do not account for current closures.
- Open Graph and Twitter cards use `tahoe-snow-3d.jpg`, a 1200 × 630 snapshot looking over Kingsbury Grade toward Lake Tahoe with the December 21–27, 2026 satellite layer. The thumbnail is a dated illustration. The snow API updates independently. Previous image URLs remain available.

## Satellite snow

The [main page](https://bailiping.com/tools/traffic-camera/) opens with the latest seven-day snow layer. Use **Snow** to hide or restore it. A [snow-off link](https://bailiping.com/tools/traffic-camera/?snow=off) preserves an explicit choice to hide the layer. The 3D model stays interactive and its elevation measurements stay unchanged. Dates refer to UTC observation days.

- **7-day snow** chooses the most recent clear land observation at each pixel in the seven days ending on the latest usable date. It keeps clear ground readings, even if an earlier day showed snow. The date beside the selected camera identifies the reading at that location.
- **Daily snow** displays one NOAA-21 VIIRS Normalized Difference Snow Index (NDSI) snow product. White means the sensor detected snow. Purple means clouds or unavailable data. The sensor measures an area around the pin. The displayed grid spacing is about 475 m near Tahoe. Neither the index nor the color describes snow depth, pavement conditions or traction requirements.
- **True color** shows the [corrected reflectance layer](https://worldview.earthdata.nasa.gov/?v=-121.43,38.17,-119.14,39.865&l=VIIRS_NOAA21_CorrectedReflectance_TrueColor) on the same terrain. Clouds may obscure the surface. The source link opens NASA Worldview for the chosen day. For the weekly view, the link opens the newest day.

### Snow API

The [weekly GitHub Actions workflow](../../.github/workflows/traffic-snow.yml) runs Mondays at 07:17 Pacific time and supports a manual run. It fetches the seven previous complete UTC days from [NASA GIBS](https://nasa-gibs.github.io/gibs-api-docs/access-basics/) and validates both products before publishing each pair. The workflow retains up to 14 daily pairs plus the last usable observation if necessary. A total outage fails the run and preserves the published data. The page flags a latest observation at least nine days old.

The [manifest](https://bailiping.com/tools/traffic-camera/api/snow/latest.json) records observation dates, filenames, layers and the Web Mercator footprint. Resolve each filename relative to the manifest. The date-specific `?snow=YYYY-MM-DD` option selects a daily layer. Add `&snowView=color` for true color. Expired dates fall back to the latest week with a notice.

The collector reads six Level8 snow tiles from the [GIBS tile service](https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/1.0.0/WMTSCapabilities.xml) and maps the [published palette](https://gibs.earthdata.nasa.gov/colormaps/v1.3/MODIS_NDSI_Snow_Cover.xml) to numeric grid codes before compositing. Each 768 × 512 grayscale PNG stores 0 for no snow detected, 1–100 for the scaled NDSI snow signal, 237 for water, 250 for cloud and 255 for unknown. Each 1536 × 1024 JPEG is NASA’s WMS response for the matching footprint. See the [VIIRS snow product guide](https://nsidc.org/sites/default/files/documents/technical-reference/viirs_c2_snow_products_user_guide_version_30.pdf) for measurement limitations.

To refresh locally, install Pillow 12.2.0 and run `python3 scripts/collect-snow.py` from the repository root. Run `python3 -m unittest discover -s tests -p test_traffic_snow.py` and `node --test tools/traffic-camera/snow.test.mjs` to validate the collector and files. After publication, `python3 scripts/collect-snow.py --verify-live` compares the manifest and all referenced files with the live site.

## Playback checks

A valid page can show a provider outage. Verify that the player clock advances. On failure the app tries a second playback path where supported and keeps the source link and any available image. The nearby link selects a different labeled camera. It never replaces a feed automatically. The application does not store outage flags between visits.

## Libraries

The video player loads hls.js 1.7.5 (light build) on demand. The map uses the browser module, worker and stylesheet from [MapLibre GL JS 6.23.1](https://github.com/maplibre/maplibre-gl-js/releases/tag/v6.23.1). The files under `vendor/` include their licenses. The distributable files omit source map references and trailing whitespace.
