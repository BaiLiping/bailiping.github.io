# Porsche 911 Turbo S Cabriolet (992.2 T-Hybrid)

The [interactive viewer](https://bailiping.com/porsche-911-turbo-s-cabriolet/) labels this car **2027**. The dimension reference is Porsche’s [October 2025 EU technical sheet](https://newsroom.porsche.com/dam/jcr%3Aba520cc9-70d6-4b3b-91f0-514c4b1aa3c7/pag-911-turbo-s-cabriolet-en.pdf) for the 992.2 launch model. Model years and equipment vary by market.

The model pairs [Gentian Blue Metallic (1A) with Cabriolet Roof in Blue (7V)](https://configurator.porsche.com/en-US/mode/model/992652?options=1A.7V&viz-mode=3d&prs-environment=Whiteroom+Porsche). Porsche’s [high rear view](https://bailiping.com/porsche-911-turbo-s-cabriolet/?frame=62#porsche-views) shows the crown and rear window. The [side profile](https://bailiping.com/porsche-911-turbo-s-cabriolet/?frame=63#porsche-views) shows how the blue fabric meets the quarter panel. The original black-roof reference views remain available for checking the body geometry.

The painted body, spoiler pedestal and wing share one Gentian Blue Metallic base color. The working sRGB value `#2B4075` is an estimate fitted to the studio references. A metallic layer and clear coat pick up different highlights as the view rotates. This is a visual approximation of 1A under studio light. A factory paint sample could look different.

The Blender material `Mat_SoftTop_Blue` uses Porsche’s 7V swatch (`#242B40` in sRGB). The viewer adjusts the cloth response to its studio lighting. The folded cover and fabric on the quarter caps share this material. The headliner, storage well, seals and other trim keep their original dark finishes.

## Rebuild the model

Extract the rebuild archive and open a terminal in its root directory, where `blender/`, `tools/` and `cameras.json` sit together. The geometry build was tested with Blender 4.3.2 and its glTF exporter, Node.js and npm. The final steps smooth the painted panels and glass, refine the cabin, refit moving panels and add local contact shading for the web viewer. They need Python with NumPy, SciPy, Pillow, DracoPy and embreex, and a checkout of the website containing `assets/car-detail/`. Set `WEB` to the absolute path of the `porsche-911-turbo-s-cabriolet` directory in that checkout.

```sh
blender -b --python-exit-code 1 -P blender/build_master.py -- --out-prefix final --no-draco
npm install --no-save draco3d@1.5.9
node tools/pack-draco.cjs blender/out/final.glb detail.glb
python3 "$WEB"/../assets/car-detail/fair-panels.py detail.glb panels.glb
python3 "$WEB"/../assets/car-detail/porsche-cabin/restraints.py panels.glb cabin.glb
python3 "$WEB"/../assets/car-detail/porsche-openings/openings.py cabin.glb pre-contact.glb
python3 "$WEB"/../assets/car-detail/bake-contact.py pre-contact.glb shaded.glb
python3 "$WEB"/../porsche-911-gt3/source/optics.py turbo shaded.glb lamps.glb
python3 "$WEB"/../porsche-911-gt3/source/light_guides.py turbo lamps.glb porsche.glb
```

Blender writes the editable, meter-scale master to `blender/out/final.blend` and the uncompressed viewer model to `blender/out/final.glb`. The Node script compresses the mesh geometry with Draco and writes `detail.glb` in the archive root. The panel smoothing step writes `panels.glb`. The cabin step adds four parked belts and adjusts the seats, inserts and trim. It accepts either the smoothed model or the exact GLB from d3f2288 and writes `cabin.glb`. The opening panel step adds the jambs, lid liners, filler hardware and hinge data to `pre-contact.glb`. The final script stores a per-vertex shading attribute in `porsche.glb`. The contact pass preserves the geometry of `pre-contact.glb`. The viewer supplies its own lighting, material adjustments, camera controls and assembly animation.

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

The main script builds the body, running gear and cabin, then fits the front, side, rear and roof surfaces using the region data in `blender/exterior2/`. After smoothing the paint normals it runs these eight scripts in the same directory, in order.

| Script | Features |
| --- | --- |
| `refine_front.py` | Headlight lenses, bumper openings, lower lip, cooling fins and flaps, lamp modules and flush inserts |
| `refine_side.py` | Recessed Turbo intakes, rolled bezels, guide vanes, filler cap grip and tether, door trim, rocker blades and stowed-roof covers |
| `refine_rear.py` | Light band, rear lettering, active wing and support, deck grille, valance, diffuser and exhaust surrounds |
| `refine_wheels.py` | Center-lock crests, caliper castings, lettering and fasteners, tire shoulders and valve stems |
| `refine_cabin.py` | Interior door panels, dashboard, display positions, rear seats and trim around the roof well |
| `refine_engine.py` | Intake housings, exposed compressor faces and upper wiring routes |
| `refine_drive.py` | Sectioned motor housing, rotor, stator, windings, phase leads, front axle joints and battery fittings |
| `refine_transaxle.py` | Intake and ignition wiring, sensor clips, timing cover, PDK casing ribs and drive flanges, helical gears, shift sleeves, cabin controls and carpet returns |

The last pass uses `blender/mechanicals/service_parts.py` for the hose paths, fasteners, turned parts and switches. It replaces stretched image projections on the case, intake and cylinder heads with three-dimensional details. The eight illustrative gear pairs use matching pitch radii and opposite helix angles at the modeled shaft spacing. The number of teeth, engagement mechanism and cable routes are visual reconstructions. They cannot establish production ratios or tolerances.

## Body curves

The front fenders, fuel flap and marker seats share the same fitted surface. The section centers follow the hood. A curvature penalty smooths the sweep from the windshield to the lamps. The bumper and rear deck use separate profiles so the panel gaps, intake lips and moving parts remain distinct.

| Source in `blender/exterior2/` | Role |
| --- | --- |
| `front_fit/fair_crowns.py` | Fits crown heights from views 04, 05, 24, 25, 44 and 47 and constrains shoulder width from views 34–37 |
| `front_body.py`, `front_geom.py` | Forms the painted recess around each lens and shares the cut line with the fender |
| `front_arch.py` and `fair_bumper.py` | Form the pressed band around the wheel, round the front corners and reseat the side marker and trim |
| `quarter.py` and `rear_data/quarter.csv` | Fit the leading rear wheel opening and the flare from the door to the arch |
| `rear.py` and `side.py` | Share the same boundary and surface normals between the quarter and rocker, including the rounded wheel lip |
| `side_geom.py` and `refine_side.py` | Form the intake, bezel, ramp and vane from a common periodic cubic curve |
| `fair_rear.py` | Fits the deck arc and smooths the reflections across the door seam and air intake |
| `rear_wing.py` | Builds the swept spoiler, recessed brake light and support around the original moving pivot |
| `rear_tail.py` | Trims the rear bumper, corner air outlets and lower valance from shared profiles |
| `greenhouse_glass.py`, `greenhouse_top.py` and `greenhouse_trim.py` | Fit the windshield, seals, side and rear glass and fabric roof |

The fitted coefficients ship with the project. To refit after editing the guide points, install NumPy and SciPy and run `python blender/exterior2/front_fit/fair_crowns.py` before rebuilding. The final fairing passes in `fair_bumper.py` and `fair_rear.py` run automatically after the eight detail passes. The packer uses 16-bit positions and 13-bit normals on the blue paint, glazing and soft top.

The front half of each rear wheel opening follows the median radial position of the paint edge in Porsche views 02–05, 24–27, 44 and 47. A 4 mm radius turns the lip into the wheelhouse. The cubic surface below the intake uses the door edge, tangent directions and cross sections as guides. The fit penalizes changes in curvature. To regenerate its control points after editing those guides, run `python blender/exterior2/refit_quarter.py` before rebuilding. The longitudinal sections and intake depth are estimated from the images.

## Badges and lettering

Open **Badges and lettering** in the viewer controls to inspect the emblems. The hood, steering wheel and four wheel centers use the same Turbonite shield and enamel image. The curved faces, recessed borders and metal rims come from `blender/exterior2/front_crest.py`. The fitted widths are about 55, 36 and 30 mm respectively.

`rear_emblems.py` forms the PORSCHE letters and turbo S script on the rear surfaces. The same script outline supplies the cabin graphics. `side_script.py` builds both t-hybrid door badges. Letterforms, finish and relief depths are estimates from the reference images.

## Reference cameras and poses

`cameras.json` stores 64 camera poses in Blender and viewer coordinates. The original editable master includes the earlier poses in **Porsche reference cameras**. Use the updated records in `cameras.json` for the two seating views. Each camera records the reference image size, roof state and viewer pose. When comparing in Blender, select the camera, set the render dimensions from its properties and apply the corresponding part visibility and roof state. The web viewer applies those settings automatically in [Porsche views](https://bailiping.com/porsche-911-turbo-s-cabriolet/#porsche-views).

The high rear view with the blue roof uses about 19° of front wheel steering. The field `viewer.steer` records this angle in radians. Other exterior views keep the wheels straight.

The [silhouette measurements](https://bailiping.com/porsche-911-turbo-s-cabriolet/source/curve-review.json) compare 52 original exterior frames. The `current` results use the body from d3f2288. The cabin update preserves that exterior geometry and the 52 exterior cameras. The `blender_master` results use the master before web compression and panel smoothing. To reproduce them, follow `tools/README.md`. These scores cover the outside edge of the car. Panel contours, highlights, logos and the blue fabric require separate visual checks. The archived frame-by-frame review shows an earlier black-roof model.

The [front wheel camera](https://bailiping.com/porsche-911-turbo-s-cabriolet/?frame=53&compare=1#porsche-views) uses the rim, center lock and spoke edges with the axle fixed. The dashboard and two seating cameras use visible landmarks including the steering wheel, display, headrests, armrest and shoulder belt. The camera records include fitting notes. The cabin fields of view are approximate.

The [hybrid transmission comparison](https://bailiping.com/porsche-911-turbo-s-cabriolet/?frame=56&compare=1#porsche-views) isolates the gearbox casing and electric motor. The viewer moves the rotor, stator and windings together along the longitudinal axis using `motorOffset` to show the separation in Porsche’s illustration. [PDK and electric motor](https://bailiping.com/porsche-911-turbo-s-cabriolet/#pdk-motor) shows the unit in its assembled position.

## Sources and limitations

`inventory.json` lists the original frames, sources and credits. Porsche’s [powertrain illustrations](https://newsroom.porsche.com/en/press-kits/pfv-porsche-911-turbo-s/Powertrain.html) guide the engine, hybrid transmission and rolling chassis. Some visible surfaces use textures derived from these illustrations. Earlier 992.1 diagrams inform the internal gear layout. The [992 rear brake cover bulletin](https://static.nhtsa.gov/odi/tsbs/2020/MC-10177938-0001.pdf) provides context for the rear disc covers.

Hidden surfaces and connections require interpretation. Examples include gear tooth and spline profiles, the backs of castings, wiring and hose routes, concealed brake clearances, seat contours and internal duct depth. The sectioned motor housing follows the presentation in the technical illustration.

The [Car_Photos catalog](https://github.com/BaiLiping/Car_Photos) also contains third-party models of a 2019 Carrera 4S Cabriolet and a 2025 GT3. Their use was limited to comparing surface sections and reflections. This model contains none of their geometry.

## Cabin details

See the [cabin build and references](https://github.com/BaiLiping/bailiping.github.io/tree/main/assets/car-detail/porsche-cabin). The editable base scene precedes both the cabin and opening panel passes. Import the final GLB for the latest upholstery, belt geometry and hardware. Dimensions behind the visible trim are approximate.

## Opening panels

The [opening panel source and references](https://github.com/BaiLiping/bailiping.github.io/tree/main/assets/car-detail/porsche-openings) include the door returns, jambs, luggage lid, engine grille, filler neck, removable cap and moving stays. The Python step uses the matching pre-shading cabin export as its input. Import `pre-contact.glb` to inspect the assembled hardware in Blender. The viewer drives the stays and flexible tether with `articulation.js`.

The factory fuel-flap pose shows the cap seated on the neck. The interactive control continues the movement until the cap is parked on the flap. The model includes two roof configurations. The transition switches between these meshes. Hinge locations and covered hardware are estimates based on the visible panel shapes.

## Matrix lights, air guides and roof fabric

The last step in the build uses [optics.py](../../porsche-911-gt3/source/optics.py) and [tangent_mesh.py](../../porsche-911-gt3/source/tangent_mesh.py). To repeat just that step, run these commands from the site root with Python, NumPy, SciPy, Pillow and DracoPy 2.2.

```sh
git show bcaa8fee9:porsche-911-turbo-s-cabriolet/porsche.glb > shaded.glb
python3 porsche-911-gt3/source/optics.py turbo shaded.glb lamps.glb
python3 porsche-911-gt3/source/light_guides.py turbo lamps.glb turbo.glb
```

The two pairs of light modules sit under the four running-light strips. [View 35](../?frame=35&compare=1#porsche-views) shows the lower reflector texture and the space between the five air guides on each side. [View 0](../?frame=0&compare=1#porsche-views) shows how the guide edges nearly close the apparent gaps in front of the radiator. The vane sections, emitter spacing and internal reflections are visual approximations.

The raised blue top has a separate UV layout and a repeating basket weave. Compare [view 62](../?frame=62&compare=1#porsche-views) and [view 63](../?frame=63&compare=1#porsche-views) for the transition from the crown to the sides. The weave scale and thread pattern are inferred. The folded cover retains its existing finish.

## Cooling flap spacing

[Porsche’s technical description](https://newsroom.porsche.com/en/press-kits/pfv-porsche-911-turbo-s/Body%2C-aerodynamics-and-design.html) identifies the five visible vertical cooling flaps in each inlet. [light_guides.py](../../porsche-911-gt3/source/light_guides.py) shapes each blade separately, models the end-tank return and adds the lower carrier, spindle collars and outer cap. To repeat this step alone, run the following from the site root.

```sh
git show c710f37:porsche-911-turbo-s-cabriolet/porsche.glb > lamps.glb
python3 porsche-911-gt3/source/light_guides.py turbo lamps.glb turbo.glb
```

At 3840 × 2160 in [the first studio frame](../?frame=0&compare=1#porsche-views), a 275 × 50 region beginning at (1480, 1430) shows the radiator fins through the blade gaps. The two middle gaps now measure 14 and 16 pixels against 15 and 14 in the configurator. Both previously measured 6 pixels. A vertical intensity standard deviation above 4.5 identifies the exposed fin rows. The inner gap still shows about 5 pixels of fins where Porsche’s image shows little detail. The model captures a single flap setting. Actual flap positions change with cooling demand.
