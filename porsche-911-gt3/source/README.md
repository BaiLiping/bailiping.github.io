# Lugano Blue 911 GT3 · 992.2 six-speed manual

The detail pass starts from the calibrated viewer model at Git commit `d7c3cb9a1f23d2a6575cad346c59892f359b42e7`. This preserves the existing rig, camera registration, paint, glazing, interior graphics, manual transmission and alternate finishes.

## Rebuild

Run these commands from `porsche-911-gt3/` in a checkout with that commit available. Use Blender 5.2.1 with the bundled Draco glTF extension. The Python stages require NumPy, SciPy, Pillow, DracoPy and embreex.

```sh
git show d7c3cb9a1f23d2a6575cad346c59892f359b42e7:porsche-911-gt3/porsche_911_gt3_992_2.glb > base.glb
blender -b --python-exit-code 1 -P source/gt3_service.py -- base.glb detail.glb
python3 ../assets/car-detail/fair-panels.py detail.glb panels.glb
python3 ../assets/car-detail/porsche-cabin/restraints.py panels.glb cabin.glb
python3 ../assets/car-detail/porsche-openings/openings.py cabin.glb openings.glb
python3 ../assets/car-detail/porsche-openings/gt3_front.py openings.glb upper.glb
python3 ../assets/car-detail/porsche-openings/nose.py upper.glb pre-contact.glb
python3 ../assets/car-detail/bake-contact.py pre-contact.glb porsche_911_gt3_992_2.glb
```

The Blender step checks the input digest, writes the full editable scene to `detail.blend`, exports the replacement meshes to `detail.parts.glb` and merges them into `detail.glb`. The Python steps smooth the paint and glass, refine both seat belts and their guides, refit the fenders and opening panels, then add per-vertex shading. The cabin step can also take the exact GLB from d3f2288 as input. Keep the unshaded export when editing and run the postprocessing once per export.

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

After the opening panels, `gt3_front.py` raises the hood center between the two shoulders, refits the lamp apertures and builds the painted hood skin around two open vents. The carbon stripe and black inner panel follow the same surface. `nose.py` shapes the bumper and splitter and adds grille rails, radiator fins and honeycomb. Keep the adjacent `american-cabin/mesh.py` with the other website build tools.

Porsche views 00, 18, 19, 21 and 25 show the main surface contours. The stripe, wheel and brake finishes follow the custom configuration. The lighting of the studio reference and the live viewer differs.
