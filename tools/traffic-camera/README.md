# Traffic Camera

The [Traffic Camera page](https://bailiping.com/tools/traffic-camera/) opens directly on the 3D terrain. Each Google Maps link uses the public camera coordinates. The page does not ask for a visitor's location or save a route origin.

## Camera directory

The January 2, 2027 catalog has **440 distinct views**. It includes 100 [Nevada 511](https://www.nvroads.com/cctv) sites and 295 [Caltrans](https://cwwp2.dot.ca.gov/vm/streamlist.htm) views. The 45 other views come from [ALERTWildfire](https://www.alertwildfire.org/), [Tahoe Weather Cam](https://tahoeweathercam.com/), [SeeTahoe](https://www.youtube.com/watch?v=0m_laVpVw0k), the [ABC7 Bay Bridge camera](https://www.youtube.com/watch?v=CXYr04BWvmc), [Lick Observatory](https://mthamilton.ucolick.org/hamcam/), community webcams and the three ski resorts. A single camera can appear in multiple filters.

The directory is a snapshot of the public listings. The browser requests images and video directly from their providers. Camera outages, delays and changed stream URLs are possible. Check road reports and posted restrictions before driving.

- For Nevada, compare the [map inventory](https://www.nvroads.com/map/mapIcons/Cameras) with the public camera table. Keep the published site ID, exact roadway search text and public video URL where available. Leave the stream field absent for sites without video. The map omits those sites and still recognizes their old bookmarks.
- California coordinates and stream names come from [District 3](https://cwwp2.dot.ca.gov/data/d3/cctv/cctvStatusD03.json), [District 4](https://cwwp2.dot.ca.gov/data/d4/cctv/cctvStatusD04.json), [District 9](https://cwwp2.dot.ca.gov/data/d9/cctv/cctvStatusD09.json) and [District 10](https://cwwp2.dot.ca.gov/data/d10/cctv/cctvStatusD10.json). Keep separate views for multiple cameras at the same interchange. The two Forni Road stream links in the source repeated the `.stream` suffix. The directory uses the verified single-suffix endpoints.
- Community pins approximate the named public intersection or business. Use the provider's embedded players, thumbnails and camera pages. Heavenly pins approximate the public upper lift stations, the gondola observation deck and East Peak Lodge, based on OpenStreetMap. A resort player can require a second tap on its play control.
- The airport approaches run north from Holbrook Junction through Carson Valley on US-395 and I-580 or east from Truckee on I-80 and south on I-580. Both end at [Plumb Lane](https://www.renoairport.com/parking-transportation/address-directions/). Camera order describes the corridor, not turn-by-turn directions.

Edit the local records in `cameras.mjs` and the Bay Area additions and westbound ordering in `drive-cameras.mjs`. Region groups can overlap. Use `#rno` and `#truckee` for the airport lists, or append a camera ID such as `#rno/7780` to select a view. Use `#heavenly`, `#palisades` or `#kirkwood` to open a ski map. The default has no fragment. Run `node --test tools/traffic-camera/*.test.mjs` from the site root. Serve the repository over HTTP to check the map, playback and fallback links.

### South of Centerville

Choose **Carson Valley → [South of Centerville](https://bailiping.com/tools/traffic-camera/#south)** or follow the link on the [Centerville camera](https://bailiping.com/tools/traffic-camera/#camera/7876). The four cameras appear in order of latitude from north to south. They cover separate highways.

- [Leviathan Mine](https://bailiping.com/tools/traffic-camera/#south/7894) and [Holbrook Junction](https://bailiping.com/tools/traffic-camera/#south/7839) show US-395 in Nevada. Both are also on the [inbound Reno airport list](https://bailiping.com/tools/traffic-camera/#rno). The Holbrook video works independently of Nevada 511's unreliable preview, so that pin offers direct playback. The airport profile uses the US-395 and I-580 section of the existing Monitor Pass drive between the RNO terminal and the sample closest to Holbrook, in reverse order.
- [Hope Valley](https://bailiping.com/tools/traffic-camera/#south/hopevalley) shows [Desolation Hotel's snow camera](https://www.desolationhotel.com/hope-valley/live-stream) on the grounds near CA-88. The pin approximates the [Sorensen's Resort site](https://sierranevadageotourism.org/entries/sorensens-resort/837bad97-47a1-455e-a8ab-48853742e6d9). It appears on all three Carson Pass drives. The hotel embeds the current broadcast from its YouTube channel. Check the preview ID when the broadcast changes.
- [Bear Valley](https://bailiping.com/tools/traffic-camera/#south/bearvalley) uses the [Bear Valley Adventure Co. player](https://www.bvadventures.com/webcam). Its pin represents the store at 1 Bear Valley Road. The view faces south toward CA-4 and the meadow. It appears on the four Ebbetts Pass drives. Both California webcams are listed by the [Alpine County Chamber of Commerce](https://www.alpinecounty.com/live-streams). Neither shows the full pass.

### California feed availability

Select **California → San Francisco → SF Bay video** for [49 video views](https://bailiping.com/tools/traffic-camera/#sf-video) around San Francisco, the Peninsula, Marin and the East Bay. **Reno route** returns to the selected Sierra crossing. The ABC7 camera covers the Bay Bridge approach and its approximate pin marks the road shown. Its camera page is also available on all three San Francisco drives. The 31 new Caltrans locations off those routes appear on the regional and California maps.

Only traffic cameras with video appear in the map, lists, search results and driving routes. The [Caltrans inventories](https://cwwp2.dot.ca.gov/closed-circuit-television-cameras.html) list images and streams separately. Of the 170 omitted Caltrans sites, 154 had no listed stream and 16 returned a 404 in the December 30 check. Six Nevada 511 sites had no video URL. Keep these records in the inventory so their bookmarks can explain the missing video. To restore a site, confirm that its provider publishes a working player, then update its record with the stream URL.

Selecting a traffic pin, camera row or [direct camera link](https://bailiping.com/tools/traffic-camera/#camera/tv303us101s101atsvannessav) starts playback on this page. Typing in search and switching filters leave playback off. Select a preview or **Watch live** to start it. The player and preview links open the same camera in a new tab if requested. The Caltrans directory remains in the source credits.

[California → All California cameras → With video](https://bailiping.com/tools/traffic-camera/#ca-video) limits the region to inline players. **All views** also includes scenic, observatory and resort viewers. Caltrans can return its two-line blue outage notice as a successful JPEG. A missing preview leaves the video control available.

Streams may go offline. A failed Caltrans video gets two reconnect attempts and a **Retry live** control. On failure or when following an old bookmark without a stream, the page looks for a separate camera within 18 miles, favoring the same highway. It checks up to four candidates, checking HLS manifests for a playable segment listing before linking them. Third-party embedded players have no public playlist to check. **Watch nearby video** shows the alternate location and approximate straight-line distance. The link keeps the current route when possible. The visitor chooses whether to switch.

## Scenic views

[Scenic views](https://bailiping.com/tools/traffic-camera/#scenic) includes 14 cameras. **All cameras** shows the same 14 views together, just below Kingsbury Grade and Centerville. On phones the scenic list opens above the map.

- [Lake Tahoe · South Shore](https://bailiping.com/tools/traffic-camera/#scenic/idlehour-slaketahoe) plays [Tahoe Weather Cam’s rotating view](https://tahoeweathercam.com/idlehour-slaketahoe.html) across the lake. The pin marks [the Idle Hour](https://theidlehourlaketahoe.com/best-sunset-spot-on-lake-tahoe-for-wine-fondue/).
- [Johnson Meadow](https://bailiping.com/tools/traffic-camera/#scenic/johnsonmeadow) plays the [SeeTahoe stream](https://www.youtube.com/watch?v=0m_laVpVw0k). The pin uses the [approximate meadow location](https://www.geowebcams.com/en/webcam/johnson-meadow-panorama).
- [Top of Tram](https://bailiping.com/tools/traffic-camera/#scenic/heavenlytram) uses the same [Heavenly player](https://www.skiheavenly.com/the-mountain/mountain-conditions/mountain-cams.aspx#webcam_brownrice_3) as the resort map.

The other 11 views use the latest available frames from [ALERTWildfire](https://www.alertwildfire.org/) at the [Nevada Seismological Laboratory, University of Nevada, Reno](https://www.unr.edu/nevada-seismo-lab/research). **Enlarge image** opens the full frame. **Open viewer** pins the same camera at its source.

- In Nevada, [Minden](https://bailiping.com/tools/traffic-camera/#scenic/mindenwildfire), [Hillside NV 1](https://bailiping.com/tools/traffic-camera/#scenic/hillsidenv1) and [Marble 1](https://bailiping.com/tools/traffic-camera/#scenic/marble1) cover Carson Valley and the hills east and northeast of Reno. Minden also appears under **Carson Valley**. Tower supports enter the frame at some angles on Marble 1.
- Around the south shore, [Fallen Leaf Lake 1](https://bailiping.com/tools/traffic-camera/#scenic/fallenleaflake1) and [Edgewood Tahoe Resort 1](https://bailiping.com/tools/traffic-camera/#scenic/edgewoodtahoe1) have individual pins. [Heavenly Ski Area 1](https://bailiping.com/tools/traffic-camera/#scenic/heavenlyskiarea1) and [Heavenly Ski Area 2](https://bailiping.com/tools/traffic-camera/#scenic/heavenlyskiarea2) share coordinates and have separate images and links.
- The other lookouts are [Diamond Peak](https://bailiping.com/tools/traffic-camera/#scenic/diamondpeak), [Tahoe Donner 1](https://bailiping.com/tools/traffic-camera/#scenic/tahoedonner1), [D.L. Bliss State Park](https://bailiping.com/tools/traffic-camera/#scenic/dlbliss) and [Blackwood Canyon](https://bailiping.com/tools/traffic-camera/#scenic/blackwoodcanyon).

The [public ALERTWildfire directory](https://s3-us-west-2.amazonaws.com/awf-data-public-prod/all-cameras.json) provides coordinates, camera IDs, last updates and headings. Visible previews share one directory request per refresh. The selected image and list thumbnails keep the original information bar and partner logos. The detail panel shows the provider’s update in Pacific time. Frames more than five minutes old are labeled **Older image**. A lookout can retain an earlier image for days during a storm or outage.

## Carson Valley webcams

Minden appears in both **Carson Valley** and **Scenic views**. Older scenic bookmarks for Genoa Peak, Carson City and Minden–Tahoe Airport select the same locations under **Carson Valley**.

- [Carson City Cam](https://bailiping.com/tools/traffic-camera/#valley/carsoncitycam) uses the YouTube player linked by [Carson City Webcam](https://carsoncitycam.com/). Its [snapshot gallery](https://carsoncitycam.com/#presets-grid) includes a Heavenly preset and a 24-hour timelapse. The approximate pin uses the downtown coordinates from [GeoWebcams](https://www.geowebcams.com/en/webcam/downtown-and-the-carson-range). If the stream ID changes, update the player and preview together.
- [Genoa Peak](https://bailiping.com/tools/traffic-camera/#valley/genoapeak) and [Minden](https://bailiping.com/tools/traffic-camera/#valley/mindenwildfire) use the same ALERTWildfire viewer and update labels as the Tahoe lookouts.
- [Minden–Tahoe Airport](https://bailiping.com/tools/traffic-camera/#valley/mindenairport) uses the published coordinates and runway preview from [HDOnTap](https://hdontap.com/stream/705043/minden-tahoe-airport-live-webcam/). The provider blocks third-party framing. **Watch on site** opens the official live stream.

## Ski maps

Open **Ski resorts** to choose Heavenly, Palisades or Kirkwood. Each resort keeps its own map, camera list and trail links.

[Palisades Tahoe](https://bailiping.com/tools/traffic-camera/#palisades) covers Olympic Valley and Alpine Meadows. Its 232 downhill paths and 36 lift lines include [Mountain Run](https://bailiping.com/tools/traffic-camera/#palisades/trail/248606026) and the [Base to Base Gondola](https://bailiping.com/tools/traffic-camera/#palisades/trail/847810336). Seven camera previews refresh from Ozolio. **Watch on site** opens the correct tab on the resort's page for playback. Roundshot's Silverado and Alpine Summit views open in the 360° viewer. Their preview timestamps are Pacific time and may be several days old. Check the [official maps](https://www.palisadestahoe.com/mountain-information/trail-maps) and [mountain report](https://www.palisadestahoe.com/mountain-information/mountain-report).

[Kirkwood](https://bailiping.com/tools/traffic-camera/#kirkwood) includes 72 downhill paths, 12 lifts, front and back views, and the Cornice, Red Cliffs and snow stake cameras. Select [The Wall](https://bailiping.com/tools/traffic-camera/#kirkwood/trail/130100784) under Expert for the ski run or under Lifts for the chair. Check the [official map](https://www.kirkwood.com/the-mountain/about-the-mountain/trail-map.aspx) and [operating status](https://www.kirkwood.com/the-mountain/mountain-conditions/terrain-and-lift-status.aspx).

Pins in `resorts.mjs` use the named lift, base or lodge area and approximate terrain height. The snow stake pin represents the Kirkwood base area. The two panoramas use their published positions. The paths are approximate and the names and ratings can differ from on-mountain signs. Mapped path counts exclude unnamed trails and polygons such as bowls. They do not indicate which runs are open. Regional map buttons change the viewpoint. Each resort's full trail file loads on demand.

Select [Heavenly](https://bailiping.com/tools/traffic-camera/#heavenly) to show its runs, terrain parks, lifts and four cameras. **California** and **Nevada** turn the map toward each side. **Full mountain** restores the ski area overview. The dashed red lines show lifts. The difficulty buttons filter the runs. Choose a line on the map or select its name to highlight it, see its approximate length and vertical range, and share a link. **Profile** follows the selected path. Try [Ridge Run](https://bailiping.com/tools/traffic-camera/#heavenly/trail/313466690), [Big Dipper](https://bailiping.com/tools/traffic-camera/#heavenly/trail/313466502) or the [gondola](https://bailiping.com/tools/traffic-camera/#heavenly/trail/313466568).

The December 28, 2026 snapshot includes 113 mapped downhill paths, two terrain parks and 23 lifts. Each mapped path counts once. The resort can split a path into upper and lower sections or list a whole bowl as a single area. Numbers after a name distinguish separate mapped lines. Coverage is incomplete, especially around learning areas. Use the [official winter map](https://www.skiheavenly.com/the-mountain/about-the-mountain/trail-map.aspx), [lift and trail status](https://www.skiheavenly.com/the-mountain/mountain-conditions/terrain-and-lift-status) and posted signs for current access. The overlay contains no operational or closure data.

The paths and names are derived from [OpenStreetMap contributors](https://www.openstreetmap.org/copyright) under the [Open Database License](https://opendatacommons.org/licenses/odbl/1-0/). The derived path database in `heavenly-data.mjs`, `palisades-data.mjs`, `kirkwood-data.mjs` and `ski-profiles.mjs` is available under the same license. Each record retains the source way IDs. Names and ratings were reviewed against Heavenly’s 2026–27 map. A continuous line with mixed ratings uses the harder rating. Lines follow approximate centerlines. The displayed length follows the horizontal alignment. Profiles use USGS 3DEP ground heights sampled about every 12 m along the paths, rounded to 10 ft. A lift profile shows the ground underneath the cable.

To rebuild Heavenly, save the following [Overpass](https://overpass-turbo.eu/) query result as JSON. With NumPy, pyproj, rasterio and SciPy installed, run `python3 tools/traffic-camera/build-heavenly.py trails.json /path/to/USGS_1_n39w120.tif` from the site root. Review the resort footprint, any changed way IDs and ratings, and the camera alignment before publishing. The client loads the generated paths on demand when Heavenly is selected.

```overpass
[out:json][timeout:35];
(
  way["piste:type"](38.884,-119.96,38.97,-119.84);
  way["aerialway"](38.884,-119.96,38.97,-119.84);
  relation(12152028);
);
out geom;
```

For the December 28, 2026 Palisades Tahoe and Kirkwood data, use the same way queries with the boxes below and include the listed resort boundaries. Save each result in the cache directory. Install Shapely 2 in addition to the packages above. Run `python3 tools/traffic-camera/build-resorts.py /path/to/cache /path/to/tiles`. Contiguous sections with a shared name and rating join only at a unique connecting node. The generator keeps disconnected alignments separate and preserves source IDs. Review the names and ratings against both resort directories each time.

| Cache file | South, west, north, east | OSM boundary | Elevation tile |
| --- | --- | --- | --- |
| palisades.json | 39.116, -120.296, 39.225, -120.198 | Relations 13336421 and 6704136 | n40w121 |
| kirkwood.json | 38.641, -120.115, 38.731, -120.021 | Way 319472357 | n39w121 |

## Bay Area drives

Open **California**, select **San Jose** or **San Francisco**, then choose the crossing. By default, the 19 drives start on the terminal loop at [Reno–Tahoe International Airport (RNO)](https://www.renoairport.com/parking-transportation/address-directions/). The arrow button reverses the order of the cameras, distance scale, elevation profile and coverage sections along the same road alignment. Changing cities retains the crossing when available. Moving from a seasonal crossing to San Francisco selects US-50. The **Reno airport** filter still shows the two inbound routes. Each route is a static example for exploring cameras and mobile coverage. Check current road conditions before travel.

For San Jose, select the **Bay Area approach** separately from the **Sierra crossing**. All seven crossings work with [Livermore and Altamont Pass](https://bailiping.com/tools/traffic-camera/?to=reno#sj80a) or [Mount Hamilton and Del Puerto Canyon](https://bailiping.com/tools/traffic-camera/?to=reno#sj80h). The original I-80 link follows I-680 through Benicia. Append `h` to any San Jose crossing ID for Mount Hamilton. The I-80 variant via Altamont uses `sj80a`.

From any San Jose drive, select **CR J2 · via Tioga Pass** under **Bay Area approach**. This switches both menus to the single [CR J2 · Tesla / Corral Hollow](https://bailiping.com/tools/traffic-camera/?to=reno#sj120j2) route via CA-120. The drive from San Jose follows I-680 and Vallecitos Road toward Livermore, then takes Tesla Road and Corral Hollow Road to Tracy. **Zoom to CR J2** frames this section, with a marker at Corral Hollow Pass. The [Caltrans camera at Corral Hollow Road](https://bailiping.com/tools/traffic-camera/#sj120j2/116wb580corralhollowrd) faces I-580 at the interchange. Check [Tioga Road status](https://www.nps.gov/yose/planyourvisit/conditions.htm) before travel. The through route closes in winter.

The Mount Hamilton route follows CA-130 past Lick Observatory, San Antonio Valley Road and Del Puerto Canyon Road to I-5 near Patterson. The [west](https://bailiping.com/tools/traffic-camera/?to=reno#sj80h/hamcam1) and [east](https://bailiping.com/tools/traffic-camera/?to=reno#sj80h/hamcam2) summit cameras show weather and visibility from the observatory. Portions of CA-130 are visible to the west. The [Patterson traffic camera](https://bailiping.com/tools/traffic-camera/?to=reno#sj80h/105nbi5delpuertocanyonrd) shows the I-5 junction. There is no continuous coverage inside the canyon. Check [CA-130](https://roads.dot.ca.gov/?roadnumber=130), [Santa Clara County](https://roads.santaclaracounty.gov/roads-and-traffic-info/view-closures-and-outages-county-maintained-roads) and [Stanislaus County](https://www.stancounty.com/publicworks/roadclosures.shtm) for restrictions.

| Crossing | San Jose | San Francisco |
| --- | --- | --- |
| CA-88 over Carson Pass | [Stockton and the Altamont Pass](https://bailiping.com/tools/traffic-camera/#sj88) | [Delta and the Bay Bridge](https://bailiping.com/tools/traffic-camera/#sf88) |
| US-50 over Echo Summit | [Sacramento and I-5](https://bailiping.com/tools/traffic-camera/#sj50) | [Sacramento and I-80](https://bailiping.com/tools/traffic-camera/#sf50) |
| I-80 over Donner Summit | [Reno, Sacramento and I-680](https://bailiping.com/tools/traffic-camera/#sj80) | [Reno, Sacramento and the Bay Bridge](https://bailiping.com/tools/traffic-camera/#sf80) |
| CA-4 over Ebbetts Pass (seasonal) | [Arnold, Bear Valley and Markleeville](https://bailiping.com/tools/traffic-camera/?to=reno#sj4) | — |
| CA-4 and CA-89 over Ebbetts and Monitor passes (seasonal) | [Bear Valley, Monitor Pass and US-395 near Topaz](https://bailiping.com/tools/traffic-camera/?to=reno#sj89) | — |
| CA-108 over Sonora Pass (seasonal) | [Strawberry and Sonora Junction](https://bailiping.com/tools/traffic-camera/?to=reno#sj108) | — |
| CA-120 over Tioga Pass (seasonal) | [Yosemite and Lee Vining](https://bailiping.com/tools/traffic-camera/?to=reno#sj120) | — |

The San Jose menu groups the four seasonal state-highway routes separately. Check [Caltrans pass closures](https://dot.ca.gov/travel/winter-driving-tips/) before travel. The [Ebbetts Pass](https://www.recreation.gov/gateways/13635) route via Markleeville leaves CA-4 on CA-89 north. The second route takes CA-89 east across Monitor Pass and requires both passes to be open. It includes a zoom button for each summit. The Tioga route crosses Yosemite National Park. Check [Tioga Road status](https://www.nps.gov/yose/planyourvisit/conditions.htm) and [park fees](https://www.nps.gov/yose/planyourvisit/fees.htm).

Each seasonal route links to an approach camera. The [Arnold](https://bailiping.com/tools/traffic-camera/?to=reno#sj4/arnold) and [Strawberry](https://bailiping.com/tools/traffic-camera/?to=reno#sj108/strawberry) video covers are static previews. Select **Watch live** for the provider’s YouTube player. The [Buck Meadows camera](https://bailiping.com/tools/traffic-camera/?to=reno#sj120/144ebmpa120buckmeadows) shows CA-120 west of the park. The [Lee Vining camera](https://bailiping.com/tools/traffic-camera/?to=reno#sj120j2/leevining) shows US-395 east of the park through the public player at Murphey’s Motel. These cameras cannot establish summit conditions. The US-395 sites at Sonora Junction, Bridgeport and Conway Summit have no published video and are excluded.

**Dead zones** starts on. The opening map shows possible shared gaps on all 19 routes. Select a red area on the map or choose a possible dead zone from the route list to open a close-up. Each drive shows its camera pins by default. Uncheck **Cameras** to hide them. **Nearest video** opens the closest view on that drive. The distance is an estimate along the route from the middle of the selected gap. The camera may be miles away and face another direction.

The distance bar and map use the same segments. The list below the map jumps to any possible gap. The URL preserves the selected drive and gap number, for example [CA-88 near Mesa Vista](https://bailiping.com/tools/traffic-camera/#sj88/gap/3). Gap numbering follows the displayed direction and is specific to this dataset. With `?to=reno`, distances begin in the Bay Area and the Plumb Lane airport camera comes last. Without it, the list starts at Plumb Lane and distances begin at the RNO terminal. Nearby town and pass names are approximate. **Full route** restores the whole drive.

The December 28 route review checked public listings within 475 m of the route, including interchanges. The 207 additional Caltrans route cameras with streams remain on the map. Three SR-123 video views near East Bay interchanges are marked **Nearby street**. On the I-680 approach to San Jose, the final listed video is at Sheridan Road in Fremont. The route itself continues to San Jose. Check the public URLs against the Caltrans feeds before updating this curated list. The site refreshes visible previews once a minute.

### Mobile coverage

The [FCC Broadband Data Collection](https://broadbandmap.fcc.gov/data-download) provides carrier propagation estimates. This snapshot uses the June 2026 release summarized in [Esri's FCC mobile layer](https://www.arcgis.com/home/item.html?id=84cb5f340ab94f428d537cfbdca20746) at H3 resolution 8. [Esri describes the aggregation](https://www.esri.com/arcgis-blog/products/arcgis-living-atlas/telecommunications/fcc-mobile-broadband-data-collection-now-available-in-living-atlas). The source is updated independently of this snapshot. Each grid cell spans roughly a kilometer. Boundaries, especially short crossings of a cell, are approximate. Terrain, congestion, device, plan, vehicle and weather can all affect actual reception. Voice and text service may still be available.

For each 100 m road interval the midpoint selects a grid cell. Only a combined result is published. The [FCC environment field](https://help.bdc.fcc.gov/hc/en-us/articles/6047425308187-Formatting-Mobile-Broadband-Availability-Coverage-Maps) distinguishes outdoor-only (0) from outdoor and in-vehicle (1) coverage for LTE 5/1 and 5G 7/1 or 35/3 Mbps. The line and bar follow these rules.

- **Blue** means at least one of AT&T, T-Mobile or Verizon has an in-vehicle record for at least one technology.
- **Red** marks a possible shared dead zone. Every carrier must have an outdoor-only record and none can have an in-vehicle record. The shaded polygons in `gap-cells.mjs` are the original H3 cell footprints intersected by the sampled routes. Only cells with a qualifying road sample are shown. The thicker red stroke makes the road visible when zoomed out. Unmarked land away from the routes has not been assessed.
- **Gray** means the cell or a carrier record is missing and in-vehicle service is unconfirmed. The map uses a dashed center line for these sections.

**Cell sites** shows a subset of [public FCC/HIFLD cellular license records](https://www.arcgis.com/home/item.html?id=d539610631d04778a6322ce07790c465), dated August 26, 2025. The snapshot contains 184 distinct locations within five miles of at least one route. Selecting a dot shows the license callsign and Google Maps link. Locations may be incomplete or inaccurate. These records cannot confirm current operation, equipment or serving carrier. Site spacing plays no part in the coverage calculation.

To rebuild `drives.mjs`, `seasonal-drives.mjs`, `hamilton-drives.mjs` and `gap-cells.mjs`, install Python with requests, h3, NumPy, SciPy, Shapely 2, pyproj and rasterio. Run `python3 tools/traffic-camera/build-drives.py /path/to/cache /path/to/tiles`. Use an empty cache outside the site for a new release. Check the FCC vintage, site source, drive geometry, camera ordering and gap labels before publishing. The generator uses OSRM road geometry, OpenStreetMap labels, USGS heights, Esri's public summary of FCC coverage and the public HIFLD site layer. Route data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), ODbL. The snow layer refreshes daily.

## 3D terrain

MapLibre GL JS renders the terrain. The camera directory, player and profile chart remain usable when WebGL is unavailable. Older links with a view parameter keep their camera or route selection and use the clean URL.

Drag to pan and use the wheel or pinch to zoom. Right-drag or use two fingers to turn and tilt. The arrow buttons rotate the map. The crosshair zooms to the selected camera. The camera button hides pins, the corner brackets reset the view and the four arrows open full screen.

The 3D terrain uses a fixed 2× vertical scale. Elevation readings and profiles use the original heights. The ground surface comes from the same USGS 3DEP source grid as the profiles. [USGS and USDA aerial imagery](https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer) is historical. Base map labels, water, roads and building footprints come from [OpenFreeMap](https://openfreemap.org/), © [OpenMapTiles](https://openmaptiles.org/) and [OpenStreetMap contributors](https://www.openstreetmap.org/copyright). Buildings appear at street zoom where data is available. Heights may be estimates. The terrain represents ground height. Satellite observations provide a separate snow layer.

The local `dem/` pyramid contains 256 px XYZ tiles, zoom levels 6–11, encoded in Terrarium RGB with whole-meter heights. Source pixels are bilinearly sampled and averaged over each output footprint. The most detailed tiles sample about every 59 m at Tahoe. The tiles cover the camera region and its surroundings. Data outside the local region can appear flat. To regenerate from the 24 one-arc-second GeoTIFFs listed below, install NumPy, SciPy and rasterio and run `python3 tools/traffic-camera/build-dem.py /path/to/tiles`. Keep the original file names such as `USGS_1_n39w120.tif`.

### Mountain peaks

The map labels prominent summits with a triangle. Zoom in for more names. Select a triangle or its label to see the estimated height and a link to the USGS record. **Peaks → Find a peak** centers the 3D map on a summit. **Hide peak names** clears the labels without changing the cameras, trails or snow layer. Selecting a summit restores them. The **ft / m** control also changes the height in the popup.

`peak-data.mjs` lists 138 summits by region. The IDs, names and coordinates use [USGS Geographic Names Information System](https://www.usgs.gov/us-board-on-geographic-names/download-gnis-data) records for [California](https://prd-tnm.s3.amazonaws.com/StagedProducts/GeographicNames/DomesticNames/DomesticNames_CA_Text.zip) and [Nevada](https://prd-tnm.s3.amazonaws.com/StagedProducts/GeographicNames/DomesticNames/DomesticNames_NV_Text.zip), downloaded December 29, 2026. Match each ID to the Summit feature class and use the primary longitude and latitude rounded to six decimal places. Heights estimate the highest point in the 5 × 5 block of one-arc-second 3DEP cells centered on the GNIS location, rounded to 10 ft. These estimates can differ from surveyed elevations, particularly on narrow summits. OpenFreeMap supplies additional local names at close zoom.

## Elevation and route data

The colored overlay uses [USGS 3DEP](https://apps.nationalmap.gov/viewer/) one-arc-second elevation models accessed on December 27–28, 2026. The 24 public tiles cover 37–41° N and 124–118° W, including margins for the distant terrain. Their names follow the [USGS tile directory](https://prd-tnm.s3.amazonaws.com/index.html?prefix=StagedProducts/Elevation/1/TIFF/current/) pattern from `n38w119` to `n41w124`. The unprojected grid supplies approximate ground heights, not road deck, snow or lift heights.

- Camera and route heights use bilinear sampling of the native grid, converted from meters and rounded to 10 ft.
- The pointer reads ground height from the loaded terrain tiles at the current zoom. The readout removes the display multiplier before converting to feet or meters.
- `profiles.mjs` contains equally spaced samples along ten example road routes from [OSRM](https://project-osrm.org/) and the [Heavenly Gondola alignment](https://www.openstreetmap.org/way/313466568). Route geometry © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), ODbL. Profiles illustrate terrain and do not account for current closures.
- Open Graph and Twitter cards use `tahoe-rno-dead-zones.jpg`, a 1200 × 630 snapshot of Lake Tahoe and Carson Valley. The map shows camera pins, snow cover from December 21–27, 2026 and possible shared cellular dead zones on the drives from RNO in red. The daily snow refresh leaves this image unchanged. Previous image URLs remain available.

## Satellite snow

The [main page](https://bailiping.com/tools/traffic-camera/) opens in **7-day snow**. Each location uses its most recent clear reading within the displayed period. Use **Snow** to hide or restore it. A [snow-off link](https://bailiping.com/tools/traffic-camera/?snow=off) preserves an explicit choice to hide the layer. The 3D model stays interactive and its elevation measurements stay unchanged. Dates refer to UTC observation days.

- [**7-day snow**](https://bailiping.com/tools/traffic-camera/?snow=week) chooses the most recent clear land observation at each pixel in the seven days ending on the latest usable date. It keeps clear ground readings, even if an earlier day showed snow. The date beside the selected camera identifies the reading at that location.
- [**Daily snow**](https://bailiping.com/tools/traffic-camera/?snow=latest) uses Normalized Difference Snow Index (NDSI) observations from one UTC date. NOAA-21 VIIRS takes priority. NOAA-20 VIIRS and then Aqua MODIS can fill unobserved land cells for that same date. A clear ground or water reading is preserved. White means the sensor detected snow. Other areas remain transparent. An unavailable observation does not establish bare ground. The sensor measures an area around the pin. The displayed grid spacing is about 475 m near Tahoe. Neither the index nor the color describes snow depth, pavement conditions or traction requirements.
The source link opens NASA Worldview for the selected date or the newest day in the seven-day view.

### Snow API

The [GitHub Actions workflow](../../.github/workflows/traffic-snow.yml) is scheduled at minute 17 of each hour. It checks the current and previous UTC dates for new [NASA GIBS](https://nasa-gibs.github.io/gibs-api-docs/access-basics/) observations. It also fills missing dates from the seven-day window. A manual run rechecks the full window. GitHub can delay scheduled jobs. The map shows satellite observation dates, not the time of the check.

GIBS can advertise the current day before Tahoe imagery is available. The collector probes a Tahoe tile for each satellite first. A transparent placeholder means the source is pending. A real snow layer must pass format and coverage checks before publication. A later pass with fewer valid land readings cannot replace a more complete grid for the same date. The workflow publishes only changed files and verifies the live data.

The workflow retains up to 14 daily snow grids plus the last usable observation if necessary. If the API is unavailable, the published data stays in place. Visible map tabs with snow enabled recheck the published manifest about every ten minutes and when returning to a tab after that interval. Explicit dates stay selected while available. The map warns when the latest usable observation is three or more UTC dates old.

The [manifest](https://bailiping.com/tools/traffic-camera/api/snow/latest.json) records observation dates, filenames, layers used per date and the Web Mercator footprint. Historical grids without a layer list use NOAA-21. Resolve each filename relative to the manifest. The clean URL and `?snow=week` show the rolling seven-day view. Use `?snow=latest` to follow the latest single day. The date-specific `?snow=YYYY-MM-DD` option selects a fixed date. Older links with a view parameter open snow for the same date. Expired dates fall back to the rolling seven-day view with a notice.

For each source the collector reads 16 Level8 snow tiles from the [GIBS tile service](https://gibs.earthdata.nasa.gov/wmts/epsg3857/best/1.0.0/WMTSCapabilities.xml) and maps the [published palette](https://gibs.earthdata.nasa.gov/colormaps/v1.3/MODIS_NDSI_Snow_Cover.xml) to numeric grid codes before compositing. Each 1024 × 1024 grayscale PNG stores 0 for no snow detected, 1–100 for the scaled NDSI snow signal, 237 for water and 255 for unavailable readings. See the [VIIRS snow product guide](https://nsidc.org/sites/default/files/documents/technical-reference/viirs_c2_snow_products_user_guide_version_30.pdf) for measurement limitations.

To refresh locally, install Pillow 12.2.0 and run `python3 scripts/collect-snow.py` from the repository root. Add `--refresh-week` to recheck all seven dates. Run `python3 -m unittest discover -s tests -p test_traffic_snow.py` and `node --test tools/traffic-camera/snow.test.mjs` to validate the collector and files. After publication, `python3 scripts/collect-snow.py --verify-live` compares the manifest and all referenced files with the live site.

## Playback checks

A valid page can show a provider outage. Verify that the player clock advances. On failure the app tries a second playback path where supported and offers a retry in the player. The nearby link selects a different labeled camera. It never replaces a feed automatically. The application does not store outage flags between visits.

## Libraries

The video player loads hls.js 1.7.5 (light build) on demand. The map uses the browser module, worker and stylesheet from [MapLibre GL JS 6.23.1](https://github.com/maplibre/maplibre-gl-js/releases/tag/v6.23.1). The files under `vendor/` include their licenses. The distributable files omit source map references and trailing whitespace.
