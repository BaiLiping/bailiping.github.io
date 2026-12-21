# Koenigsegg CCGT1 in Ghost Fibre

The [interactive model](https://bailiping.com/koenigsegg-ccgt1/) depicts Koenigsegg’s [August 2026 launch car](https://news.cision.com/koenigsegg/r/the-new-koenigsegg-ccgt1%2Cc4382728). The date in the title identifies its unveiling. The left-hand-drive configuration has the removable hardtop, silver five-spoke wheels and sequential shifter. No particular delivery market or chassis number is assumed.

This is an independent reconstruction. The [manufacturer gallery](https://www.koenigsegg.com/model/CCGT1) and launch photographs guide the shell, lamps, aero parts, wheels and trim. No complete public turntable, dimensioned factory body drawing or freely reusable Koenigsegg CAD release was located. The eleven exterior frames include studio, low-light and elevated views. The interior, suspension, drivetrain and gearbox references are described in [cabin notes](cabin-notes.md) and [mechanical notes](mechanical-notes.md). The launch images are credited to Koenigsegg Automotive AB.

## Model and dimensions

[CCGT1.blend](CCGT1.blend) is the editable full-size master. Each Blender unit represents one metre, with X forward, Y left and Z up. The generator works in millimetres, with X forward, Y up and Z right. The viewer uses the same axes as the generator and divides the millimetre coordinates by 18. The GLB contains the assembled model. The viewer animates the named pivots, panel positions and separated parts.

| Measurement in mm | [Factory](https://www.koenigsegg.com/technical-specifications-ccgt1) | [Master](dimensions.json) | Difference |
| --- | ---: | ---: | ---: |
| Overall length | 4478 | 4478 | 0 |
| Width, with mirrors excluded in the model | 2058 | 2058 | 0 |
| Height from the ground plane | 1160 | 1160 | 0 |
| Wheelbase | 2700 | 2700 | 0 |

These measurements constrain the build. They do not independently verify the shape. Including the mirrors gives a width of 2172 mm. Tyre lettering and tread geometry reach 0.32 mm below the ground datum. Steering, door lift, panel clearances, wing rotation and the internal drivetrain are illustrative.

## Rebuild

Copy this directory into an empty working directory before running the build. It writes the master and the GLB to that directory. The supplied version used Blender 5.2.1 with Draco support. Camera fitting uses Python 3, NumPy and SciPy.

```sh
blender -b -t 8 --python-exit-code 1 --python build.py
blender -b CCGT1.blend --python-exit-code 1 --python dimensions.py
python3 solve.py
```

The Python modules separate the geometry helpers and rig, exterior, wheels and cabin, and mechanical assemblies. After reviewing the output, place the generated ccgt1.glb and koenigsegg-views.json beside the viewer HTML. Serve the site over HTTP. The preview and gallery use the repository scripts render-car-previews.py and build-cars-preview.py.

## Photo comparison

[Inventory](inventory.json) records the source URLs and original filenames used in the working archive. [Cameras](cameras.json) contains the estimated camera parameters and landmark errors in native pixels. The projection uses a centred perspective camera and a separate roll angle. Fitting residuals measure the hand-picked landmarks, not a whole-surface tolerance.

[Frame review](frame-review.json) records the inspected features and limits of each view for GLB revision 904c6ed67fec. Seven views supported the listed checks and four had limited evidence or residual alignment differences. No selected view remains pending. The 32 other records cover duplicates, alternate crops, design studies and detail references kept outside the public comparison. Use [Compare](https://bailiping.com/koenigsegg-ccgt1/?frame=0&compare=1#koenigsegg-views) to inspect a view with the slider. Match in 3D carries the same pose back into the viewer.
