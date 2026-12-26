# Lugano Blue 911 GT3 · 992.2 six-speed manual

The detail pass starts from the calibrated viewer model at Git commit `d7c3cb9a1f23d2a6575cad346c59892f359b42e7`. The stages preserve the original rig, Lugano Blue paint, interior graphics, manual transmission and alternate finishes. The viewer stores calibrated camera positions separately from the GLB.

## Rebuild

Run these commands from `porsche-911-gt3/` in a checkout with that commit available. Use Blender 5.2.1 with the bundled Draco glTF extension. The Python stages require NumPy, SciPy, Pillow, DracoPy and embreex.

```sh
export OPENBLAS_NUM_THREADS=1
git show d7c3cb9a1f23d2a6575cad346c59892f359b42e7:porsche-911-gt3/porsche_911_gt3_992_2.glb > base.glb
blender -b --python-exit-code 1 -P source/gt3_service.py -- base.glb detail.glb
python3 ../assets/car-detail/fair-panels.py detail.glb panels.glb
python3 ../assets/car-detail/porsche-cabin/restraints.py panels.glb cabin.glb
python3 ../assets/car-detail/porsche-openings/openings.py cabin.glb openings.glb
python3 ../assets/car-detail/porsche-openings/gt3_front.py openings.glb upper.glb
python3 ../assets/car-detail/porsche-openings/nose.py upper.glb nose.glb
python3 source/surface.py nose.glb front.glb
python3 source/coachwork.py front.glb pre-contact.glb
python3 ../assets/car-detail/bake-contact.py pre-contact.glb shaded.glb
python3 source/optics.py gt3 shaded.glb lamps.glb
python3 source/light_guides.py gt3 lamps.glb porsche_911_gt3_992_2.glb
python3 source/check_front.py porsche_911_gt3_992_2.glb
python3 source/check_rear.py porsche_911_gt3_992_2.glb
```

The Blender step checks the input digest, writes the full editable scene to `detail.blend`, exports the replacement meshes to `detail.parts.glb` and merges them into `detail.glb`. The Python steps smooth the paint and glass, refine both seat belts and their guides, refit the fenders and opening panels, rebuild the rear body, glass, aero parts and wheels, then add per-vertex shading. The cabin step can also take the exact GLB from d3f2288 as input. Keep the unshaded export when editing and run the postprocessing once per export.

## Editing the details

Dimensions in `gt3_service.py` and `service_parts.py` are in vehicle millimeters. The editable scene uses 18 mm per Blender unit, with +X forward, +Y left and +Z up. Meshes are grouped by their moving pivots and follow the existing exploded view.

- The six-rib accessory belt uses tangents between the crank, alternator, reverse idler and pump pulleys. The drive includes a ventilated alternator cage, tensioner and machined faces.
- The ignition loom follows the six coil positions. Each branch has a plug, sleeve and strain relief. Fuel connections travel with the throttle group. The breather pipes, intake valve and filter screws lift with the plenum.
- The bellhousing side has a crankshaft seal and machined mating face. The exhaust has sensor leads, clamps and a ribbed central heat shield.
- The A-pillar liners follow the windshield edges. The cabin includes louver guides, wheel rollers, stalk ends, pedal trim and a knurled drive selector.

## References and limits

The [Porsche 992.2 GT3 cockpit](https://porschepictures.flowcenter.de/pmdb/thumbnail.cgi?id=298382&w=6000&h=4398&crop=0&public=1&cs=ddbe541a03109d8b) and [studio interior](https://porschepictures.flowcenter.de/pmdb/thumbnail.cgi?id=298484&w=6000&h=4500&crop=0&public=1&cs=7b208a6b196f8b5d) guide the trim. The [Valencia engine display](https://cimg6.ibsrv.net/gimg/rennlist.com-vbulletin/1440x1440/porsche_992_2_gt3_in_valencia_engine_eb3cbd906e9a73dfff5c35d382ce901d9acaff9f.jpg) guides the layout of the 992.2 engine. A [used earlier 992 GT3 engine](https://www.ebay.co.uk/itm/305771562799) provided secondary reference for cable clips and hose sleeves.

The internal dimensions, belt routing, connector positions, casting details and concealed surfaces are estimates for visual inspection. Use the existing transmission inspector to view the six-speed manual, linkage and clutch separately.

## Cabin details

See the [cabin build and references](https://github.com/BaiLiping/bailiping.github.io/tree/main/assets/car-detail/porsche-cabin). The editable base scene precedes both the cabin and opening panel passes. Import the final GLB for the latest upholstery, belt geometry and hardware. Dimensions behind the visible trim are approximate.

## Opening panels

The [opening panel source and references](https://github.com/BaiLiping/bailiping.github.io/tree/main/assets/car-detail/porsche-openings) include the paired front fenders, fuel recess, flap, cap, door jambs, luggage compartment and rear service lid. The Python step uses the matching pre-shading cabin export as its input. In the viewer, the flap swings clear before the cap turns and parks on the flap. The seat, sill and latch surfaces remain with their corresponding assemblies when the doors move.

The fender curvature and filler outline were fitted against Porsche views 16, 18, 24 and 25. The unpainted recess and hinge dimensions are visual estimates. Import `pre-contact.glb` to inspect the assembled hardware in Blender. The viewer drives the stays and flexible tether with `articulation.js`.

## Front bodywork

The first two stages, `gt3_front.py` and `nose.py`, establish the opening lid, its fittings, the lamps and the cooling pack. Keep the adjacent `american-cabin/mesh.py` with the other website build tools. The front surface stage, `surface.py`, expects that exact unshaded export. Its input and output digests are recorded in [build.json](build.json).

- [bonnet.py](bonnet.py) fits a smooth centerline and two outer edges. A single quartic section joins them across the lid, following the curvature of the [992.2 Turbo S Cabriolet](https://bailiping.com/porsche-911-turbo-s-cabriolet/) with the GT3's own heights, twin air outlets and leading edge. The crest, stripe, vent screens and inner liner travel with the lid.
- [wings.py](wings.py) fits the two raised fenders to the lid, lamp rims, wheel openings and retained bodywork. The original filler door and hinge stay in place.
- [apron.py](apron.py) joins the painted bumper to the fenders and splitter. [intakes.py](intakes.py) shapes the dark air guides around the grille, blades and radiators.

The [first studio view](https://bailiping.com/porsche-911-gt3/?frame=0&compare=1#porsche-views) sets the main three-quarter check. Its camera was recalibrated against the visible wheel rims. Check the [opposite side](https://bailiping.com/porsche-911-gt3/?frame=18&compare=1#porsche-views), [front](https://bailiping.com/porsche-911-gt3/?frame=21&compare=1#porsche-views) and [overhead](https://bailiping.com/porsche-911-gt3/?frame=26&compare=1#porsche-views) for the lamp shape and spacing of the outlets. Use **Match in 3D**, then **C** to hide the custom stripe. The model retains the black wheels and yellow calipers. Porsche's studio images show silver wheels and red calipers.

[check_front.py](check_front.py) measures the exported mesh. At X = 1500 mm the center of the preceding hood sat 47.5 mm below the two points at Y = ±450 mm. The new center sits 3.7 mm above those points and 19.6 mm below the tops of the fenders at the same station. These are measurements of the reconstruction. The exact curvature between photographed edges and the hidden duct profiles are estimates.

## Rear bodywork and side profile

[coachwork.py](coachwork.py) reads the unshaded `front.glb` and checks its SHA-256 digest. It works in millimeters, with X forward, Y left and Z up. It writes replacement surfaces in the local coordinates of the original pivots. To edit this pass alone, keep `front.glb` and rerun the last six commands.

- [quarters.py](quarters.py) fits a smooth cubic spline across each rear fender. The window sill, door cut, wheel opening and lamp sweep share this surface. Transverse sections control the roll from the rear pillars out over the tires. [fastback.py](fastback.py) adjusts the roof rails, rear glass rise and plan view. [glazing.py](glazing.py) follows the opening with the panes, black surround and heater wires.
- [flanks.py](flanks.py), [flanks_profile.py](flanks_profile.py), [flanks_glass.py](flanks_glass.py) and [flanks_mirrors.py](flanks_mirrors.py) fit the doors, sills, windshield, side glass, handles and mirrors.
- [tail_curves.py](tail_curves.py) defines the common boundaries for the painted tail, deck lip and lamp aperture. The seam above each lamp continues forward to the wheel arch. The tip of each lamp follows the revised seam. [rear_fascia.py](rear_fascia.py) joins the shoulders to the bumper. [lightbar.py](lightbar.py) builds the lenses, blade, wordmark and badge in the recess.
- [aft_wing.py](aft_wing.py) builds the rear grille, center stop lamp, lip, wing and its two supports. The small painted lip above the lamps tapers down and forward into the fenders. Its turned edge follows the curved panel gap. The service flap opens between the supports.
- [valance.py](valance.py) cuts each vertical outlet and its reflector into one continuous bumper surface. The outer rim curves into the reflector recess and follows the painted wheel arch down to the sill. The inner bevel narrows toward the sill. Rounded patches join the vertical edges to the painted sill at both bottom corners. The recessed liner, four slats, red lens and rolled seal follow that opening. [valance_diffuser.py](valance_diffuser.py) carries the sill into the black shelf under each outlet and builds the diffuser and exhaust outlets.
- [wheels.py](wheels.py) and [tyres.py](tyres.py) build the black wheels and tire profiles around the steering and spin pivots. The yellow calipers stay on the uprights.

Compare the [rear three-quarter](https://bailiping.com/porsche-911-gt3/?frame=5&compare=1#porsche-views), [rear](https://bailiping.com/porsche-911-gt3/?frame=8&compare=1#porsche-views), [opposite rear quarter](https://bailiping.com/porsche-911-gt3/?frame=14&compare=1#porsche-views) and [side](https://bailiping.com/porsche-911-gt3/?frame=16&compare=1#porsche-views) to inspect the slope of the rear glass and the roll of the fenders. The 28 [Porsche configurator views](https://configurator.porsche.com/sv-SE/mode/model/992812?options=O1.1NX.1LQ.G0W&viz-mode=3d) set the principal contours. [Porsche’s design photographs](https://newsroom.porsche.com/en/press-kits/911-GT3/Aerodynamics-and-design.html) provide additional detail around the wing and diffuser. A [low rear photograph](https://porschepictures.flowcenter.de/pmdb/thumbnail.cgi?id=298401&w=6000&h=4500&crop=0&public=1&cs=e5117297e9b1aee0) and a [detail of the tail](https://porschepictures.flowcenter.de/pmdb/thumbnail.cgi?id=298496&w=6000&h=4500&crop=0&public=1&cs=37f207eb4cc19de8) help check the shoulders and the overhang above the grille.

[check_rear.py](check_rear.py) probes the compressed, shaded GLB. The glass rises continuously from X = −1590 to −950 mm on five measured lines. At the rear axle, 770 mm off center, the painted fender measures 878.3 mm high. Moving another 100 mm outward at that station, the surface drops 49.3 mm. The checks sample the roll of both shoulders at four stations and compare the height of the deck lip at four points on each side. They also trace the two rear corner openings at seven heights and check the position and spacing of all eight slats. With the inserts hidden, the painted opening tapers from 46 mm at 410 mm above ground to about 18 mm at 300 mm. Sideways rays check the curve from each opening to the rear wheel arch against a 72 mm chord. These limits detect changes to the reconstructed model. The curves between visible edges are estimates.

The viewer uses [finishes.js](../finishes.js) to shade the paint, glass, reflectors and wheels as the camera moves. The studio reflections are approximations. The exact highlights and shadow density vary with the renderer, and the concealed profiles behind the grille and duct mouths are inferred from the visible edges.

## GT3 headlamps and brakes

Run [optics.py](optics.py) after the visibility bake. To edit this final pass on its own, start from the repository root and use the exact shaded model from the previous revision.

```sh
git show bcaa8fee9:porsche-911-gt3/porsche_911_gt3_992_2.glb > shaded.glb
python3 porsche-911-gt3/source/optics.py gt3 shaded.glb lamps.glb
python3 porsche-911-gt3/source/light_guides.py gt3 lamps.glb gt3.glb
```

[Front view 21](../?frame=21&compare=1#porsche-views) sets the rounded projector rim and running-light spacing. Check the depth of the central optic and the trailing marks from [view 0](../?frame=0&compare=1#porsche-views) and [view 18](../?frame=18&compare=1#porsche-views). The bowls, glass coating and castings behind the cover are inferred. Their reflections depend on the viewer lighting.

[Profile 3](../?frame=3&compare=1#porsche-views) and [profile 16](../?frame=16&compare=1#porsche-views) show how the brake discs and calipers sit behind the spokes. The viewer retains its black wheels and yellow ceramic brake calipers. Porsche's configurator shows the silver and red combination. The rotor now has dark through-bores and a vented outer edge. The 64 ventilation vanes, piston reliefs and bleed fittings are visual estimates. Each rotor turns with the corresponding wheel. The bridge details stay on the upright.

## Fitting the light guides

[light_guides.py](light_guides.py) fits a continuous extrusion to each half of the four-point signature described in [Porsche’s design notes](https://newsroom.porsche.com/en/press-kits/911-GT3/Aerodynamics-and-design.html). Each end widens into a pad and has two thin returns set back in the housing. The GT3 keeps its existing opening, clear outer cover and moving assemblies. The viewer adds reflections across the windscreen, lens and fender crowns.

To run this step alone from the site root, use the shaded optics from the previous revision.

```sh
git show c710f37:porsche-911-gt3/porsche_911_gt3_992_2.glb > lamps.glb
python3 porsche-911-gt3/source/light_guides.py gt3 lamps.glb gt3.glb
```

[Front view 21](../?frame=21&compare=1#porsche-views) sets the driver-side pad locations. Four centroids of bright pixels in a 100 × 95 window beginning at (1313, 611) were checked at 2048 × 1152. Median offset from the configurator image fell from 2.39 to 0.61 pixels. The largest fell from 4.20 to 0.87 pixels. The test divides the crop 50 pixels across and 40 pixels down, then uses pixels with all three RGB values above 206. Brightness and camera registration affect this measurement. It measures the light signature only. The cover curvature, internal refraction and reflector depth remain approximations.
