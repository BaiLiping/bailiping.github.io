# Car studio model refinements

The ten [car viewers](https://bailiping.com/cars/) share a neutral studio, a light bank above the car, side reflections and a floor shadow that follows the moving parts. Each viewer keeps its paint colors, trim, reflection environment and exposure calibration. The nearby light panels add parallax as the camera moves. The materials for cast metal, upholstery and rubber receive fine grain at close range where the model has no corresponding texture map.

## Twincharged Toyota MR2

The [AW11 build guide](aw11/README.md) covers the current [twincharged 4A-GZE](https://bailiping.com/toyota-mr2-supercharged/#powertrain), its SC12-only reference configuration and the [4K studio renders](https://bailiping.com/toyota-mr2-supercharged/renders/). The AW11 scripts start from the later rigged exterior and retain its panel, cabin and suspension changes.

## Earlier multi-car workflow

Start with the unmodified model at revision `d7c3cb9a1f23d2a6575cad346c59892f359b42e7`. Keep the original and the intermediate GLBs in a scratch directory. The scripts use Python 3, NumPy, SciPy, Pillow, trimesh, DracoPy 2.2 and embreex. The Honda, Acura and Toyota scripts also use DejaVu Sans and Serif. The CR-V tray uses mapbox-earcut 2.1. The Civic and Integra aperture tools use Shapely. Run from the repository root in an environment with these dependencies installed.

The following example builds the earlier SC12-only MR2. The mechanical pass retains the original pivots. It rebuilds the plug wire runs, retains the molded elbows, adds the throttle linkage and wiring, and restores texture coordinates to the vinyl and carpet. The E51 has separate shift forks, guides and synchronizer details.

```sh
work=$(mktemp -d)
git show d7c3cb9:toyota-mr2-supercharged/toyota_mr2_aw11_sc.glb > "$work/base.glb"
python3 assets/car-detail/mr2-mechanics.py "$work/base.glb" "$work/mechanical.glb"
python3 assets/car-detail/fair-panels.py "$work/mechanical.glb" "$work/panels.glb"
python3 assets/car-detail/cabins.py "$work/panels.glb" "$work/cabin.glb"
python3 assets/car-detail/openings.py "$work/cabin.glb" "$work/openings.glb"
python3 assets/car-detail/bake-contact.py "$work/openings.glb" "$work/finished.glb"
```

For the Integra, Civic coupe, Civic Type R and CR-V, run the following in the same environment. The engine layout, ignition, intake and transmission details have separate definitions for each car.

```sh
work=$(mktemp -d)
mkdir -p "$work/openings" "$work/base" "$work/detail" "$work/panels" "$work/cabin" "$work/finished"
git archive d7c3cb9 -- 'acura-integra-gsr/*.glb' 'honda-*/*.glb' | tar -xf - -C "$work/base"
python3 assets/car-detail/honda-mechanics.py "$work/base" "$work/detail"
for input in "$work"/detail/*/*.glb
do
    python3 assets/car-detail/fair-panels.py "$input" "$work/panels/$(basename "$input")"
done
python3 assets/car-detail/honda-cabin/cabin.py "$work/panels" "$work/cabin"
python3 assets/car-detail/cabins.py "$work/panels/honda-crv-2003.glb" "$work/cabin/honda-crv-2003.glb"
python3 assets/car-detail/honda-openings/openings.py "$work/cabin" "$work/openings"
python3 assets/car-detail/openings.py "$work/cabin/honda-crv-2003.glb" "$work/openings/honda-crv-2003.glb"
python3 assets/car-detail/coupe.py "$work/openings/civic.glb" "$work/exterior.glb"
mv "$work/exterior.glb" "$work/openings/civic.glb"
mkdir -p "$work/dc-front"
python3 assets/car-detail/honda-openings/integra.py "$work/openings/integra.glb" "$work/dc-front/integra.glb"
python3 assets/car-detail/honda-openings/integra-rear.py "$work/dc-front/integra.glb" "$work/openings/integra.glb"
for input in "$work"/openings/*.glb
do
    python3 assets/car-detail/bake-contact.py "$input" "$work/finished/$(basename "$input")"
done
```

The Corvette, F-150 and Model Y each provide a `mechanical-source.zip` beside their viewer, with their own rebuild commands, cameras, reference notes and editable Blender import script. Both Porsches have instructions in the model's `source/README.md`. Run the cabin and opening passes in order on the smoothed model. On the GT3, run [gt3_front.py](porsche-openings/gt3_front.py) and [nose.py](porsche-openings/nose.py) in sequence to build the hood, lamp surrounds, bumper openings and splitter. Finish both cars by baking contact shading.

## Doors and service openings

The [Civics and Integra](honda-openings/README.md), [Corvette, Raptor and Model Y](american-openings/README.md) and [Porsches](porsche-openings/README.md) have separate fitting notes. The fuel controls show the type of filler fitted to each model. Some expose an installed cap, others show the bare filler neck or a capless valve. The Model Y exposes its charging inlet.

- The MR2 and CR-V use [openings.py](openings.py). Compare the [MR2 flap](https://www.ebay.com/itm/183718428900) and the [CR-V cap holder shown on page 185](https://www.carmanual.org/OwnersManual/honda/2003_honda_cr-v.pdf#page=186). The cap turns and clears its recess before moving to the inside of the flap. Open either viewer at `#fuel` to see the parked position. [supports.js](supports.js) moves the CR-V tether and rear glass supports. The threads, clip and hidden mounting dimensions are estimates.
- [coupe.py](coupe.py) follows the measured front and rear wheel openings. The [coupe gallery](https://bailiping.com/honda-civic-coupe-2005/#honda-views) shows the lower bumper, center grille, plate carrier and five-spoke EX wheels. The Rallye Red paint remains unchanged. The camera and trim vary across the references.
- The CR-V assembly separates the chassis and exhaust vertically and moves the tires sideways. The viewer fits its opening camera to the new bounding positions. The MR2 radiator and the detached wheels on the other cars must also clear the studio floor. Check the first frame, assembly, reset and replay when changing any offset.

## Seats and belts

The models depict empty seats. The visible shoulder webbing, latch plates and buckle receivers follow the photographed layout for each vehicle. Webbing is static. Hidden retractors, anchor positions and cushion profiles are estimates.

- The [1988 MR2 Supercharged](https://bringatrailer.com/listing/1988-toyota-mr2-supercharged-31/) shows the black receiver with a bright slotted rim, shoulder hardware and adjusters. Both seat bolsters now leave clearance beside the tunnel.
- The [2003 CR-V EX](https://bringatrailer.com/listing/2003-honda-cr-v-13/) shows two rear headrests, black patterned cloth, the folding backrest insert and the center belt parked on the right side of the roof. The trim reference car is white. The [2003 Honda brochure](https://www.auto-brochures.com/makes/Honda/CR-V/Honda_US%20CR-V_2003.pdf) and [center tray photograph](https://hondanews.com/en-US/photos/photo-adaf8e057a428965eac090004c354525-2003-honda-cr-v-64) supplement the auction views. The close-up hides the two front armrests to expose the tray.
- The [Integra and both Civics](honda-cabin/README.md), [Corvette, F-150 and Model Y](american-cabin/README.md) and [two Porsches](porsche-cabin/README.md) have separate fitting notes and reference lists.

## Surface and lighting checks

- The panel pass treats indexed surfaces separately and locks borders, folds and thin edges. It filters the normals, then moves vertices along their original normals to reduce uneven changes in curvature. The displacement limit is 1.65 mm on paint and 0.42 mm on glass before compression. The reported normal variation measures local smoothness only.
- The contact pass traces 64 directions at each sampled vertex. It stores short-range occlusion as a separate `_CONTACT` attribute. The cabin, gearsets, engine and drive assemblies are sampled separately to avoid dark silhouettes of removed panels in the exploded view.
- The browser reads the new shading data in [surfaces.js](../car-studio/surfaces.js). [lighting.js](../car-studio/lighting.js) sets the shared key and rim directions relative to the car and computes the floor shadow. An ordinary GLB viewer will show the geometric details with its own lighting.
- Open the photo tab, select Compare and move the split over the wheel centers, window edges and roofline. Check the engine and cabin views separately. When changing a GLB, update its version in its viewer and regenerate the assembled previews. Serve the repository root on port 8231, then run `python3 scripts/render-car-previews.py` with Chrome and Playwright installed. Run `python3 scripts/build-cars-preview.py` to update the thumbnails and sharing images. The renderer measures the silhouette at a common 49° angle from the nose, checks for a clean white border and leaves the interactive cameras unchanged.

## Reference limits

The gallery credits identify the source of each angle. Factory configurators and studio images help establish visible body lines. Where available, engine photographs and component drawings guide the mechanical layouts. The galleries also include other colors, nearby model years, different roofs and related drivetrains. The MR2 retains a fixed roof, the Turbo retains its blue roof and the GT3 retains the optional stripe. Hidden cable routes, casting depths, exact gear profiles and many fasteners remain visual estimates. The CR-V automatic has an external case and transfer assembly. Its internal gear train is enclosed and unmodeled.
