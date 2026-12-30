# Koenigsegg CCGT1 in Gloss Red

The [interactive model](https://bailiping.com/koenigsegg-ccgt1/), GLB and Blender master use a custom gloss red finish (`#e3090d`). Koenigsegg’s [August 2026 launch photographs](https://news.cision.com/koenigsegg/r/the-new-koenigsegg-ccgt1%2Cc4382728) show the original Ghost Fibre finish. The date in the title identifies its unveiling. The left-hand-drive configuration has the removable hardtop, silver five-spoke wheels and sequential shifter. No particular delivery market or chassis number is assumed.

This is an independent reconstruction. The [manufacturer gallery](https://www.koenigsegg.com/model/CCGT1) and launch photographs guide the shell, lamps, aero parts, wheels and trim. No complete public turntable, dimensioned factory body drawing or freely reusable Koenigsegg CAD release was located. The thirteen views include eleven exterior launch images, a straight-down frame from the premiere and a close-up of the instruments. The interior, suspension, drivetrain and gearbox references are described in [cabin notes](cabin-notes.md) and [mechanical notes](mechanical-notes.md). The launch images are credited to Koenigsegg Automotive AB.

## Model and dimensions

[CCGT1.blend](CCGT1.blend) is the editable full-size master. Each Blender unit represents one metre, with X forward, Y left and Z up. The generator works in millimetres, with X forward, Y up and Z right. The viewer uses the same axes as the generator and divides the millimetre coordinates by 18. The GLB contains the assembled model. The viewer animates the named pivots, panel positions and separated parts.

| Measurement in mm | [Factory](https://www.koenigsegg.com/technical-specifications-ccgt1) | [Master](dimensions.json) | Difference |
| --- | ---: | ---: | ---: |
| Overall length | 4478 | 4478 | 0 |
| Width, with mirrors excluded in the model | 2058 | 2058 | 0 |
| Height from the ground plane | 1160 | 1160 | 0 |
| Wheelbase | 2700 | 2700 | 0 |

These measurements constrain the build. They do not independently verify the shape. Including the mirrors gives a width of 2218 mm. The tyre casings touch the ground plane. Their colour and normal maps describe the fine cuts and tread bars. Steering, door lift, panel clearances, wing rotation and the internal drivetrain are illustrative.

## Moving doors and engine inspection

Open **Controls** to choose the [left hinge](https://bailiping.com/koenigsegg-ccgt1/#hinge), [right hinge](https://bailiping.com/koenigsegg-ccgt1/#hinge-right), [V8](https://bailiping.com/koenigsegg-ccgt1/#engine) or [wiring](https://bailiping.com/koenigsegg-ccgt1/#wiring). Click a moving arm or use the door button to see it fold. The wiring view removes the upper intake and charge pipes for access to the loom. Reset returns to the complete car.

The door rig follows [Koenigsegg’s description](https://www.koenigsegg.com/dihedral-synchro-helix-doors) and the linkage in [EP 3 511 500 A1, figures 3c–3h](https://data.epo.org/publication-server/rest/v1.2/publication-dates/20190717/patents/EP3511500NWA1/document.pdf#page=9). The fixed base, crank and follower carry a moving bearing. The door rolls about that bearing. The dimensions, rotary drive ratio, damper and cable attachments are inferred from the launch images. The rig uses a prescribed rotation in place of a simulated gear train. Run `node source/linkage-check.mjs` from the viewer directory to compare the arm endpoints and bearing on both sides at 201 positions. This checks joint alignment only. The model has no collision solver.

The Blender master contains the closed geometry at full size. The viewer drives the crank, follower and door pivots with [hinges.js](../hinges.js). The generated GLB contains the ambient occlusion attribute used by [surfaces.js](../surfaces.js). The model contains 1,934 mesh objects and 2,022,273 triangles before Draco compression.

## Cabin view

[Driver’s seat](https://bailiping.com/koenigsegg-ccgt1/#cabin) sets the eye in the left seat. Drag to turn your head and zoom to change the lens. Press **0** to restore the initial view. In **Controls**, choose [Dashboard](https://bailiping.com/koenigsegg-ccgt1/#cockpit), [Instruments](https://bailiping.com/koenigsegg-ccgt1/#instruments), [Centre console](https://bailiping.com/koenigsegg-ccgt1/#shifter) or [Seats and belts](https://bailiping.com/koenigsegg-ccgt1/#seats). The instruments show the car parked and the screen shows the startup emblem. These are static displays.

The [instrument comparison](https://bailiping.com/koenigsegg-ccgt1/?frame=12&compare=1#koenigsegg-views) uses the factory detail photograph and the calibrated perspective of the assembled cluster. **Match in 3D** opens a slightly wider interior view so the wheel and paddles remain visible. The twelve exterior cameras remain unchanged. See [cabin notes](cabin-notes.md) for the references and reconstruction limits.

## Mechanical views

| View | What to inspect |
| --- | --- |
| [Engine bay](https://bailiping.com/koenigsegg-ccgt1/#bay) | Rear clamshell removed. Follow the carbon ducts past the transverse damper to the cooler and gearbox cradle. |
| [Powertrain](https://bailiping.com/koenigsegg-ccgt1/#powertrain) | Engine output, bellhousing and transmission orientation. |
| [V8](https://bailiping.com/koenigsegg-ccgt1/#engine) | Isolated engine, turbos and intake. Remove the intake to see the runners and wiring. |
| [Wiring](https://bailiping.com/koenigsegg-ccgt1/#wiring) | Choose original finishes, electrical branches, fuel, or oil and cooling. The colours identify the selected system. |
| [Gearbox](https://bailiping.com/koenigsegg-ccgt1/#gearbox) | Inspect the hydraulic valve casing, use Trace leads for the actuator harness, or remove the case. |
| [Gear train](https://bailiping.com/koenigsegg-ccgt1/#gears) | Select gear 1 through 9 or reverse, then press Rotate. Orange and teal identify the two engaged stages. The readout shows tooth counts and the ratio before the final reduction. |

The mechanical study adds 36 records to the [inventory](inventory.json), including 11 CCGT1 frames at 3840 × 2160. See the [bay and assembly notes](mechanical-notes.md), [engine references](engine-notes.md), [wiring references](wiring-notes.md) and [gearing assumptions](gearbox-notes.md). The working images and downloaded videos stay outside the website. Use the source URLs and timestamps for inspection.

## Rear bodywork

In [Rear lights](https://bailiping.com/koenigsegg-ccgt1/#tail), inspect the six light guides, the recessed wordmark and the red panel below the lamps. [Exhaust and diffuser](https://bailiping.com/koenigsegg-ccgt1/#diffuser) shows the vented tips, reflector pockets and lower fences. In the [rear three-quarter view](https://bailiping.com/koenigsegg-ccgt1/#rear), press **L** to lift the clamshell and **A** to tilt the wing. Each telescoping support turns at a lower pin and follows the upper pin on the moving cover. The mounting locations and stroke are estimates.

Seven additional stills document the rear, including five 3840 × 2160 frames. The [DragTimes walkaround](https://www.youtube.com/watch?v=j2LBi_krBZw&t=233s) shows the wing mounts, intake channel, shoulder apertures, deck and lamp housings. The [Shmee150 lighting sequence](https://www.youtube.com/watch?v=gYQokdqN0rU&t=1296s) separates the dark optics from the illuminated guides. The viewer shows the lights on. Reflections, hidden ducts and diffuser depth are approximate.

The [rear comparison](https://bailiping.com/koenigsegg-ccgt1/?frame=4&compare=1#koenigsegg-views) uses the factory view. Four rear cameras were fitted against the lamp centres, wing corners, exhausts and other visible landmarks before the latest profile pass. All eleven poses were then held fixed to check the revised shape. The mirrors, deck reflections and wheel position in the low right-rear photograph still differ.

## Tail profile and roof

[Profile](https://bailiping.com/koenigsegg-ccgt1/#profile) uses a long lens to show the transition from the side glass to the rear wheel opening and the raked lamp housings. [Roof and deck](https://bailiping.com/koenigsegg-ccgt1/#deck) looks into the recessed channel ahead of the raised carbon scoop. [Top](https://bailiping.com/koenigsegg-ccgt1/#top) shows the whole car. The removable panel slides forward to clear the scoop as it lifts. This path and the reflection of the inlet are illustrative.

The [left profile](https://bailiping.com/koenigsegg-ccgt1/?frame=2&compare=1#koenigsegg-views), [high left](https://bailiping.com/koenigsegg-ccgt1/?frame=7&compare=1#koenigsegg-views), [high front](https://bailiping.com/koenigsegg-ccgt1/?frame=6&compare=1#koenigsegg-views) and [high rear](https://bailiping.com/koenigsegg-ccgt1/?frame=8&compare=1#koenigsegg-views) views constrain the roof and the shoulder openings. The overhead film frame supplies a direct check of their plan positions.

The [side trace](profile-check.json) gives the measured vertical difference at ten points on the scoop and the sloping roof behind it. The median absolute difference at 5000 × 3000 fell from 20 to 5 pixels at the same camera. The check covers this short run of the upper silhouette. The wing ends, rear corner curvature and underwing depth remain approximate.

## Direct overhead comparison

[Compare the overhead frame with the model](https://bailiping.com/koenigsegg-ccgt1/?frame=11&compare=1#koenigsegg-views). Drag the slider across the two cooling outlets, the roof and the wing. Use **Match in 3D** to move to that camera, or [open the top view](https://bailiping.com/koenigsegg-ccgt1/#top) for a closer look. The overhead view uses a long lens to minimise differences in apparent size between the raised wing and the splitter.

Koenigsegg Automotive AB’s [CCGT1 world premiere](https://www.youtube.com/watch?v=XHf6PUsb1eE&t=136s) supplies the overhead comparison image. Frame 3405 at 25 fps is 136.20 seconds into the film. The gallery preserves its 3840 × 1600 dimensions, original orientation and lighting. The camera fit uses the landmarks in [solve.py](solve.py). Its distance reached the long-lens limit of the fit, so it represents an approximate projection. The model lighting, reflections, mirror tips and outer rear corners still differ. The other eleven camera poses are unchanged.

The [launch close-up](https://www.youtube.com/watch?v=XHf6PUsb1eE&t=96s) shows the taper and rounded lip of the twin cooling ducts. The overhead and oblique film views support a wing blade with about 350 mm of chord between longer endplates. [James Holm’s Monterey photographs](https://carscollection.com/en/monterey-car-week-2026-part-2/) and walkarounds of the show car help check the glass, mirror housings, headlamp guides and rear duct mouths. The working archive includes 20 distinct video frames and six event photographs for this pass, plus an alternate exposure of the overhead shot. Only the single attributed factory frame was added to the public comparison.

The tinted glass sits in a cut aperture and travels with the hardtop. The scoop travels with the engine cover. The [factory model page](https://www.koenigsegg.com/model/CCGT1) confirms rear-wheel drive. Wheel spin in the viewer illustrates rolling motion on all four tyres.

## Rebuild

Set `SITE_ROOT` to the absolute path of the website checkout. Copy this directory into an empty working directory before running the build. It writes the master and the GLB to that directory. The supplied version used Blender 5.2.2 with Draco support. Camera fitting uses Python 3, NumPy and SciPy. Contact shading also needs DracoPy and embreex.

```sh
blender -b -t 8 --python-exit-code 1 --python build.py
blender -b CCGT1.blend --python-exit-code 1 --python dimensions.py
mv ccgt1.glb unshaded.glb
python3 ao.py unshaded.glb contact.glb
python3 "$SITE_ROOT/scripts/cars/tangents.py" contact.glb ccgt1.glb
python3 solve.py
blender -b -t 4 --python-exit-code 1 --python gearbox-check.py
```

After installing the GLB in the viewer, run `node source/drive-check.mjs` and `node source/linkage-check.mjs` from the viewer directory with Node 24. The checks read the shipped GLB and exercise the same speed and hinge functions as the browser. The linkage check also samples 201 positions of the rear supports and checks their alignment and remaining overlap.

The Python modules separate the geometry helpers and rig, exterior, wheels and cabin, and mechanical assemblies. After reviewing the output, place the generated ccgt1.glb and koenigsegg-views.json beside the viewer HTML. Serve the site over HTTP. The preview and gallery use the repository scripts render-car-previews.py and build-cars-preview.py.

## Surface reconstruction

The front, left profile, high front and front three-quarter cameras were held fixed while reshaping the body. Projecting the lower lid seam, lamp corners and intakes through these views sets the longitudinal and vertical stations in exterior.py and nose.py. The door cut follows the curved trailing edge of the side glass, then sweeps into the sill. The crease below the door continues into a recessed cooler with a separate grille. The aperture and the grille lie at different depths.

The [front](https://bailiping.com/koenigsegg-ccgt1/?frame=0&compare=1#koenigsegg-views), [side](https://bailiping.com/koenigsegg-ccgt1/?frame=2&compare=1#koenigsegg-views) and [open-door](https://bailiping.com/koenigsegg-ccgt1/?frame=9&compare=1#koenigsegg-views) comparisons show the fit. Minor discrepancies remain around the door trim, mirrors, front louvres and bumper corner.

## Exterior details

The profile and high front views constrain the revised mirror housings, folded stalks and twin latch plate. The upper front arch follows the same section for the painted edge and liner. Its nominal crown clearance drops from 32 to 18 mm. At 5000 × 3000, the median projected arch edge over columns 1550–1589 moves from row 1510 to 1520. This is a measurement of the model change at a fixed camera.

The rim windows now have a separate machined bevel. The lamp cover scatters light around the six guide paths in the viewer. The rear corner of the cover clears the outer light guide. The glass reflections and the spectrum of the lamps are estimates.

## Quarter panel and cooling

The [front-left photograph](https://bailiping.com/koenigsegg-ccgt1/?frame=1&compare=1#koenigsegg-views) shows the width of the intake, which is difficult to judge in profile. The revised return leads to a transverse cooler with fins trimmed to the inside rim. At row 2400 on that 3837 × 4796 view, the span between the first and last visible duct pixels grew from 51 to 189 pixels at the same camera. The grille and lower fillet remain estimates.

The brake duct is cut through both the side skirt and rear quarter panel. The carbon sill and the footwell lining follow its recessed shape. A second 380 mm visibility trace estimates light inside the opening. The front brake inlets now have stepped rims, stone guards and separate splitter brackets. The [manufacturer description](https://www.koenigsegg.com/model/CCGT1) and [Monterey photography](https://carscollection.com/en/monterey-car-week-2026-part-2/) inform the details and material finishes.

## Photo comparison

[Inventory](inventory.json) records the source URLs and original filenames used in the working archive. [Cameras](cameras.json) contains the estimated camera parameters and landmark errors in native pixels. The projection uses a centred perspective camera and a separate roll angle. The stored residuals describe the original camera calibration. The profile measurements above document the earlier exterior update.

The [frame review](frame-review.json) records the geometry checks for Ghost Fibre revision `0c2d91b3d7c6`. The red GLB (`ecf980af6be7`) retains the same meshes, cameras and textures. Only the four body paint materials changed. The 12 exterior views show the red model alongside the original photographs. The instrument view retains the original cabin trim. The 118 other records cover duplicates, alternate crops, design studies and detail references kept outside the public comparison. Use [Compare](https://bailiping.com/koenigsegg-ccgt1/?frame=0&compare=1#koenigsegg-views) to inspect a view with the slider. Match in 3D carries the same pose back into the viewer.
