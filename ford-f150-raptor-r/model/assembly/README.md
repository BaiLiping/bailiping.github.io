# Ford F-150 Raptor R panel fitting

This is the final geometry pass on the photo-matched truck. The input can be the GLB supplied with this release. The script recovers the previous mesh data in memory, checks its SHA-256 digest and rebuilds the additions. The original geometry, materials and animation pivots are preserved.

## Rebuild

Use this directory in a checkout with the adjacent `../exterior/` directory and Python 3.10. Supply paths to the input GLB and a separate output file.

```sh
python3 -m pip install -r requirements.txt
python3 rebuild.py /path/to/ford_f150_raptor_r.glb fitted.glb
sha256sum fitted.glb
```

The tested Linux build has SHA-256 `3521ddaa1d870d9fe4a4a5859bd24b79c6428864fc358fb9c3218f5d3308054d`. Its original input has SHA-256 `c75eefa6735b6e741a7e19091404dd453cca6f177005abd361991ce5e4532a6f`.

## Edit

The added surfaces use millimetres. Positive X points forward, positive Y toward the driver and positive Z up. The original design profiles use metres.

- `front.py` forms the hood and grille seals, lamp pockets, fender returns, bumper apron and skid plate edges.
- `wells.py` spans the open wheelhouse crowns and adds the lower splash shields and rear bumper sill.
- `cab.py` follows the door hinges and roof, turns the rear cab and box edges inward independently and closes the ends of the running boards.
- `../exterior/design.py` and `../exterior/geo.py` are the original exterior profiles and interpolation helpers.
- `fitting.py` reads the original assembly, appends the new surfaces on the existing body and frame pivots, and writes compressed glTF with studio visibility attributes.

The fitting dimensions follow the model and the available photographs. Hidden returns are estimated. The natural space between the cab and the cargo box remains, as do the clearances around the tires and suspension.

## Checks

The fitting adds 41 nodes and 99,768 triangles. The model was rendered through the viewer at all 50 gallery cameras and 16 additional inspection angles. Mesh intersection checks sampled the four doors, hood, tailgate, fuel flap and both stages of the tonneau fold in one-degree steps. The steering sweep was sampled from −24.07° to +24.07°. None of the new surfaces intersected the tested moving components, headlight lenses, suspension, tires or exhaust at those samples.

## Editable Blender scene

Run the following command from this directory to create the full-size truck with the fitted geometry, the original pivots, packed materials and 50 reference cameras. The scene records the SHA-256 of the GLB used to build it. The scene was tested with Blender 5.2.1.

~~~sh
blender -b --factory-startup --python-exit-code 1 --python editable.py -- ../../ford_f150_raptor_r.glb Raptor-R.blend
~~~

The interactive steering angle, the opening assembly animation and the reference selection are viewer settings. The viewer starts with its steering centered and keeps both axles straight in the 50 comparison poses.
