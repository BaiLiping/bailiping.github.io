# Porsche 911 Turbo S Cabriolet (992.2 T-Hybrid)

The [interactive viewer](https://bailiping.com/porsche-911-turbo-s-cabriolet/) labels this car **2027**. The dimension reference is Porsche’s [October 2025 EU technical sheet](https://newsroom.porsche.com/dam/jcr%3Aba520cc9-70d6-4b3b-91f0-514c4b1aa3c7/pag-911-turbo-s-cabriolet-en.pdf) for the 992.2 launch model. Model years and equipment vary by market.

The model pairs [Gentian Blue Metallic (1A) with Cabriolet Roof in Blue (7V)](https://configurator.porsche.com/en-US/mode/model/992652?options=1A.7V&viz-mode=3d&prs-environment=Whiteroom+Porsche). Porsche’s [high rear view](https://bailiping.com/porsche-911-turbo-s-cabriolet/?frame=62#porsche-views) shows the crown and rear window. The [side profile](https://bailiping.com/porsche-911-turbo-s-cabriolet/?frame=63#porsche-views) shows how the blue fabric meets the quarter panel. The original black-roof reference views remain available for checking the body geometry.

The Blender material `Mat_SoftTop_Blue` uses Porsche’s 7V swatch (`#242B40` in sRGB). The viewer adjusts the cloth response to its studio lighting. The folded cover and fabric on the quarter caps share this material. The headliner, storage well, seals and other trim keep their original dark finishes.

## Rebuild the model

Extract the rebuild archive and open a terminal in its root directory, where `blender/`, `tools/` and `cameras.json` sit together. The build uses Blender with its glTF exporter, Node.js and npm. Run the three commands in order.

```sh
blender -b --python-exit-code 1 -P blender/build_master.py -- --out-prefix final --no-draco
npm install --no-save draco3d@1.5.9
node tools/pack-draco.cjs blender/out/final.glb porsche.glb
```

Blender writes the editable, meter-scale master to `blender/out/final.blend` and the uncompressed viewer model to `blender/out/final.glb`. The Node script compresses the mesh geometry with Draco and writes `porsche.glb` in the archive root. The viewer supplies its own lighting, material adjustments, camera controls and assembly animation.

## Geometry and scale

In Blender, the origin is on the ground halfway between the axles. +X points forward, +Y to the driver’s left and +Z up. The GLB uses +X forward, +Y up and +Z to the right. One GLB unit represents 18 mm on the car. Named `Pivot_*` objects carry the moving assemblies, including both roof states.

| Measurement on the assembled mesh | Millimeters |
| --- | ---: |
| Length | 4530.9 |
| Width including mirrors | 2013.7 |
| Height | 1299.0 |
| Axle spacing | 2450 |

`dimensions.json` records the factory sources and dimensional conventions. The table reports the modeled geometry.

## Editing the assemblies

The main script builds the body, running gear and cabin, then fits the front, side, rear and roof surfaces using the region data in `blender/exterior2/`. After smoothing the paint normals it runs these seven scripts in the same directory, in order.

| Script | Features |
| --- | --- |
| `refine_front.py` | Bumper openings, lower lip, cooling fins and flaps, lamp modules and flush inserts |
| `refine_side.py` | Recessed Turbo intakes, rolled bezels, guide vanes, filler cap grip and tether, door trim, rocker blades and stowed-roof covers |
| `refine_rear.py` | Light band, active wing and support, deck grille, valance, diffuser and exhaust surrounds |
| `refine_wheels.py` | Caliper castings, lettering and fasteners, tire shoulders and valve stems |
| `refine_cabin.py` | Interior door panels, dashboard, display positions, rear seats and trim around the roof well |
| `refine_engine.py` | Intake housings, exposed compressor faces and upper wiring routes |
| `refine_drive.py` | Sectioned motor housing, rotor, stator, windings, phase leads, front axle joints and battery fittings |

## Body curves

The front fenders, fuel flap and marker seats share the same fitted surface. The section centers follow the hood. A curvature penalty smooths the sweep from the windshield to the lamps. The bumper and rear deck use separate profiles so the panel gaps, intake lips and moving parts remain distinct.

| Source in `blender/exterior2/` | Role |
| --- | --- |
| `front_fit/fair_crowns.py` | Fits crown heights from views 04, 05, 24, 25, 44 and 47 and constrains shoulder width from views 34–37 |
| `front_body.py`, `front_geom.py` | Forms the painted recess around each lens and shares the cut line with the fender |
| `fair_bumper.py` | Rounds the front corners, refines the mesh at the intake creases and reseats the trim |
| `quarter.py` and `rear_data/quarter.csv` | Fit the leading rear wheel opening and the flare from the door to the arch |
| `rear.py` and `side.py` | Share the same boundary and surface normals between the quarter and rocker, including the rounded wheel lip |
| `side_geom.py` and `refine_side.py` | Form the intake, bezel, ramp and vane from a common periodic cubic curve |
| `fair_rear.py` | Fits the deck arc and spoiler height and smooths the reflections across the rear door seam and air intake |

The fitted coefficients ship with the project. To refit after editing the guide points, install NumPy and SciPy and run `python blender/exterior2/front_fit/fair_crowns.py` before rebuilding. The final two scripts in the table run automatically after the seven detail passes. The packer uses 16-bit positions and 13-bit normals on the blue paint, glazing and soft top.

The front half of each rear wheel opening follows the median radial position of the paint edge in Porsche views 02–05, 24–27, 44 and 47. A 4 mm radius turns the lip into the wheelhouse. The cubic surface below the intake uses the door edge, tangent directions and cross sections as guides. The fit penalizes changes in curvature. To regenerate its control points after editing those guides, run `python blender/exterior2/refit_quarter.py` before rebuilding. The longitudinal sections and intake depth are estimated from the images.

## Reference cameras and poses

`cameras.json` stores 64 camera poses in Blender and viewer coordinates. The editable master includes them in **Porsche reference cameras**. Each camera records the reference image size, roof state and viewer pose. When comparing in Blender, select the camera, set the render dimensions from its properties and apply the corresponding part visibility and roof state. The web viewer applies those settings automatically in [Porsche views](https://bailiping.com/porsche-911-turbo-s-cabriolet/#porsche-views).

The [front wheel camera](https://bailiping.com/porsche-911-turbo-s-cabriolet/?frame=53&compare=1#porsche-views) uses the rim, center lock and spoke edges with the axle fixed. The dashboard and two seating cameras use visible landmarks including the steering wheel, display, headrests, armrest and shoulder belt. The four camera records retain the previous poses and fitting notes. The cabin fields of view are approximate.

The [hybrid transmission comparison](https://bailiping.com/porsche-911-turbo-s-cabriolet/?frame=56&compare=1#porsche-views) isolates the gearbox casing and electric motor. The viewer moves the rotor, stator and windings together along the longitudinal axis using `motorOffset` to show the separation in Porsche’s illustration. [PDK and electric motor](https://bailiping.com/porsche-911-turbo-s-cabriolet/#pdk-motor) shows the unit in its assembled position.

## Sources and limitations

`inventory.json` lists the original frames, sources and credits. Porsche’s [powertrain illustrations](https://newsroom.porsche.com/en/press-kits/pfv-porsche-911-turbo-s/Powertrain.html) guide the engine, hybrid transmission and rolling chassis. Some visible surfaces use textures derived from these illustrations. Earlier 992.1 diagrams inform the internal gear layout. The [992 rear brake cover bulletin](https://static.nhtsa.gov/odi/tsbs/2020/MC-10177938-0001.pdf) provides context for the rear disc covers.

Hidden surfaces and connections require interpretation. Examples include gear tooth and spline profiles, the backs of castings, wiring and hose routes, concealed brake clearances, seat contours and internal duct depth. The sectioned motor housing follows the presentation in the technical illustration.

The [Car_Photos catalog](https://github.com/BaiLiping/Car_Photos) also contains third-party models of a 2019 Carrera 4S Cabriolet and a 2025 GT3. Their use was limited to comparing surface sections and reflections. This model contains none of their geometry.
