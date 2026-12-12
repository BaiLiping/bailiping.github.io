# Car studio model refinements

The ten [car viewers](https://bailiping.com/cars/) share a neutral studio, a light bank above the car, side reflections and a floor shadow that follows the moving parts. Each viewer keeps its paint colors, trim, reflection environment and exposure calibration. The nearby light panels add parallax as the camera moves. The materials for cast metal, upholstery and rubber receive fine grain at close range where the model has no corresponding texture map.

## Rebuild a model

Start with the unmodified model at revision `d7c3cb9a1f23d2a6575cad346c59892f359b42e7`. Keep the original and the intermediate GLBs in a scratch directory. The scripts use Python 3, NumPy, SciPy, Pillow, trimesh, DracoPy 2.2 and embreex. The Honda and Acura scripts also use DejaVu Sans and Serif. Run from the repository root in an environment with these dependencies installed.

The following example builds the MR2. The mechanical pass retains the original pivots. It rebuilds the plug wire runs, retains the molded elbows, adds the throttle linkage and wiring, and restores texture coordinates to the vinyl and carpet. The E51 has separate shift forks, guides and synchronizer details.

```sh
work=$(mktemp -d)
git show d7c3cb9:toyota-mr2-supercharged/toyota_mr2_aw11_sc.glb > "$work/base.glb"
python3 assets/car-detail/mr2-mechanics.py "$work/base.glb" "$work/mechanical.glb"
python3 assets/car-detail/fair-panels.py "$work/mechanical.glb" "$work/panels.glb"
python3 assets/car-detail/bake-contact.py "$work/panels.glb" "$work/finished.glb"
```

For the Integra, Civic coupe, Civic Type R and CR-V, run the following in the same environment. The engine layout, ignition, intake and transmission details have separate definitions for each car.

```sh
work=$(mktemp -d)
mkdir -p "$work/base" "$work/detail" "$work/finished"
git archive d7c3cb9 -- 'acura-integra-gsr/*.glb' 'honda-*/*.glb' | tar -xf - -C "$work/base"
python3 assets/car-detail/honda-mechanics.py "$work/base" "$work/detail"
for input in "$work"/detail/*/*.glb
do
    python3 assets/car-detail/fair-panels.py "$input" "$work/panels.glb"
    python3 assets/car-detail/bake-contact.py "$work/panels.glb" "$work/finished/$(basename "$input")"
done
```

The Corvette, F-150 and Model Y each provide a `mechanical-source.zip` beside their viewer, with their own rebuild commands, cameras, reference notes and editable Blender import script. Both Porsches have instructions in the model's `source/README.md`. The two finishing scripts run once after the model-specific mechanical work.

## Surface and lighting checks

- The panel pass treats indexed surfaces separately and locks borders, folds and thin edges. It filters the normals, then moves vertices along their original normals to reduce uneven changes in curvature. The displacement limit is 1.65 mm on paint and 0.42 mm on glass before compression. The reported normal variation measures local smoothness only.
- The contact pass traces 64 directions at each sampled vertex. It stores short-range occlusion as a separate `_CONTACT` attribute. The cabin, gearsets, engine and drive assemblies are sampled separately to avoid dark silhouettes of removed panels in the exploded view.
- The browser reads the new shading data in [surfaces.js](../car-studio/surfaces.js). [lighting.js](../car-studio/lighting.js) sets the shared key and rim directions relative to the car and computes the floor shadow. An ordinary GLB viewer will show the geometric details with its own lighting.
- Open the photo tab, select Compare and move the split over the wheel centers, window edges and roofline. Check the engine and cabin views separately. When changing a GLB, update its version in its viewer and refresh the assembled preview before running `python3 scripts/build-cars-preview.py`.

## Reference limits

The gallery credits identify the source of each angle. Factory configurators and studio images help establish visible body lines. Where available, engine photographs and component drawings guide the mechanical layouts. The galleries also include other colors, nearby model years, different roofs and related drivetrains. The MR2 retains a fixed roof, the Turbo retains its blue roof and the GT3 retains the optional stripe. Hidden cable routes, casting depths, exact gear profiles and many fasteners remain visual estimates. The CR-V automatic has an external case and transfer assembly. Its internal gear train is enclosed and unmodeled.
