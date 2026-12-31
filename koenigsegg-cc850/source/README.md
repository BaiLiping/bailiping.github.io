# 2022 Koenigsegg CC850 in Gloss Red

[Open the model](https://bailiping.com/koenigsegg-cc850/) or [compare the front view](https://bailiping.com/koenigsegg-cc850/?frame=0&compare=1#koenigsegg-views). The viewer, GLB and Blender master use a custom gloss red finish (`#e3090d`). The reference photographs retain the silver factory finish. The left-hand-drive model comes with a removable hardtop, red-orange upholstery, telephone-dial wheels and an exposed gated shifter. The year refers to the [2022 unveiling](https://news.cision.com/koenigsegg/r/the-new-koenigsegg-cc850--all-press-material%2Cc3620204).

## Using the viewer

The opening sequence assembles the car. With reduced motion enabled, press **Exploded view** to assemble it. Drag the background to orbit, scroll or pinch to zoom, and select a panel to open it. Drag an assembly to move it. On a touchscreen, hold the part before dragging. Double-click for x-ray.

**Cabin view** places the camera at the left seat. **Controls** includes the [gated shifter](https://bailiping.com/koenigsegg-cc850/#shifter), [Chronocluster](https://bailiping.com/koenigsegg-cc850/#instruments), [engine bay](https://bailiping.com/koenigsegg-cc850/#bay) and [gear train](https://bailiping.com/koenigsegg-cc850/#gears). **Reset** returns to the complete car.

The [Engage Shift System](https://www.koenigsegg.com/model/cc850) combines a six-speed manual mode and a nine-speed automatic mode. Open [Gated shifter](https://bailiping.com/koenigsegg-cc850/#shifter) and select any of the nine positions. The lever moves back to the central channel before changing lanes. N is neutral, R is reverse and D selects automatic mode. The motion follows the modelled slots, with an estimated pivot and travel. The instruments remain parked. The selector demonstration runs independently of the transmission cutaway. The rotating [gear train](gearbox-notes.md) illustrates nine forward ratios and reverse using a patent example. Its tooth counts, wiring and casing details are estimates. The [transmission illustrations](https://www.motortrend.com/features/koenigsegg-light-speed-transmission-manual-automatic-how-it-works-explained) show the shift mechanism and the internal layout.

## Detail views

- [Engine and wiring](engine-notes.md) covers the open-bay photographs, related-engine references and inspection controls. Start with the [V8](https://bailiping.com/koenigsegg-cc850/#engine) or go directly to the [coil connectors](https://bailiping.com/koenigsegg-cc850/#coils).

- [Wheel and brakes](https://bailiping.com/koenigsegg-cc850/#wheel) shows five sculpted openings, recessed pockets, the splined centre nut, drilled disc, main caliper and secondary parking brake. A rolled arch edge joins the liner and the ends of the side skirts have separate caps.
- [Headlights](https://bailiping.com/koenigsegg-cc850/#headlights) exposes the individual projector lenses, reflectors and three light guides inside each cover.
- [Side intake](https://bailiping.com/koenigsegg-cc850/#cooler) and [front grille](https://bailiping.com/koenigsegg-cc850/#nose) show the recessed cooling passages, fins and screens.
- [Rear lights](https://bailiping.com/koenigsegg-cc850/#tail) and [central exhaust](https://bailiping.com/koenigsegg-cc850/#diffuser) show the three light wells on each side, the formed carbon tunnels and the rolled outlet.
- [Instruments](https://bailiping.com/koenigsegg-cc850/#instruments) shows the central scales and six smaller gauges. The [seats](https://bailiping.com/koenigsegg-cc850/#seats) have separate leather inserts, pleats and stitching.

## Geometry

[CC850.blend](CC850.blend) is the independent, editable master. The model adapts the gallery’s existing Koenigsegg hinge rig, glazing, central body structure, seats, V8, double wishbones and Light Speed Transmission. The front clamshell and its lights, bumper, wheel faces, lower rear body, central exhaust, spoiler, centre glass, instrument pods and shifter were modelled for the CC850. The hidden mechanical layout, trim, surface reflections and panel clearances remain approximate. No complete public factory CAD model or dimensioned body sections were located.

| Measurement in mm | [Factory](https://www.koenigsegg.com/technical-specifications-cc850) | [Blender](dimensions.json) | Difference |
| --- | ---: | ---: | ---: |
| Overall length | 4364 | 4364 | 0 |
| Width excluding mirrors | 2024 | 2023.993 | −0.007 |
| Height | 1127 | 1127 | 0 |
| Wheelbase | 2700 | 2700 | 0 |

The model spans 2218 mm with the mirrors. The factory comparison uses the body width. These dimensions constrain the model and leave the local curves and panel gaps to be estimated from the images.

The 2,230 meshes contain 3,217,540 triangles before compression. The Blender scene uses metres with X forward, Y left and Z up. The generator uses millimetres with X forward, Y up and Z right. The viewer divides these coordinates by 18. The [GLB](../cc850.glb) stores the assembled car and its 25 pivots. The viewer animates the assemblies, wheels, gears and doors.

## Photographs

The [Koenigsegg press kit](https://news.cision.com/koenigsegg/r/the-new-koenigsegg-cc850--all-press-material%2Cc3620204) supplies ten studio images. Images © Koenigsegg Automotive AB. Each WebP preserves the native dimensions of its source. Five exterior views, one wheel and four cockpit details were available. The set lacks a full orbit, a right profile and a square rear view. The oblique cabin comparisons remove the near door to provide camera access.

The [eleventh view](https://bailiping.com/koenigsegg-cc850/?frame=10&compare=1#koenigsegg-views) shows the open rear bay at Goodwood. [Photo by Andrew Basterfield](https://commons.wikimedia.org/wiki/File:Koenigsegg_CC850_(53047545257).jpg), [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/), converted to WebP at the original resolution.

The [inventory](inventory.json) lists 59 references. [Camera data](cameras.json) contains the picked landmarks, fitted poses and residuals. The [frame review](frame-review.json) describes the visible differences for GLB revision fdd4ab6945e8. The front, left profile and high rear views supported the named layout checks. Eight views have limited agreement because of camera uncertainty, cropped features or simplified geometry. The remaining 48 reference records are alternate views, repeated images or technical studies. The measured residuals are for the points used to fit each camera.

## Rebuilding

Open the master directly to edit the assembled model. To regenerate from the scripts, use a temporary working directory and the original base rig from this repository. Blender 5.2.2 with Draco, Python 3, NumPy, SciPy, DracoPy and embreex were used for this export.

```sh
export SITE_ROOT="$(git rev-parse --show-toplevel)"
cd "$SITE_ROOT"
work="$(mktemp -d)"
cp koenigsegg-cc850/source/*.py koenigsegg-cc850/source/inventory.json "$work/"
git show d40b2ef63fecb7884f965e7649195421e6ff492f:koenigsegg-ccgt1/source/CCGT1.blend > "$work/rig.blend"
cd "$work"
blender -b --factory-startup -t 8 --python-exit-code 1 --python build.py
blender -b --factory-startup CC850.blend --python-exit-code 1 --python dimensions.py
blender -b --factory-startup CC850.blend --python-exit-code 1 --python engine-check.py
python3 ao.py cc850.glb shaded.glb
python3 "$SITE_ROOT/scripts/cars/tangents.py" shaded.glb current.glb
python3 solve.py
```

The build reads the original rig once. The published viewer and editable master contain their own geometry. The browser has no runtime dependency on another car. To check a new export, install current.glb as cc850.glb and the generated camera list beside index.html. Run `node source/selector-check.mjs`, `node source/drive-check.mjs` and `node source/linkage-check.mjs` from the viewer directory. The checks cover all selector positions, mid-shift changes, the gear paths, door pin alignment and rear support travel. They do not test physical clearances under load.

Serve the website root over HTTP. Update versioned asset references, use scripts/render-car-previews.py with the koenigsegg-cc850 filter and regenerate the gallery with scripts/build-cars-preview.py.
