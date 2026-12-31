# Car gallery rebuild notes

The [gallery](https://bailiping.com/cars/) serves one assembled GLB for each vehicle. The GLBs retain the named pivots that drive the opening and exploded views. Import the current GLB into Blender for editable meshes of this revision. Earlier source archives remain available for the base models. The viewer supplies additional paint, glazing, light and animation effects.

The incremental rebuilds use files in Git history. The second pass starts from the gallery at `c710f37` or regenerates that intermediate build. Use a checkout that includes commit `bcaa8fee9c2d3b2a4e19958480cbe23ea0b4e89c`. Run the following examples from the repository root with a fresh output directory. The Honda, Acura and Corvette scripts were tested with Python 3.9, NumPy 2.0.2, SciPy 1.13.1, Pillow and DracoPy 2.2.0.

## Integra, CR-V and Civic Coupe

The [three body and lamp scripts](classics) work from the articulated gallery models. The Integra has revised bumper sections, rear trim, prismatic lamps and cooling details. The CR-V has separate optics, rear-glass hardware, a finished spare cover and roof channels. The Civic has revised rocker and arch sections, lamp bowls, wheel profiles, a recessed door pull, a swept mirror and a rolled exhaust lip.

```sh
out=$(mktemp -d)
python3 scripts/cars/classics/rebuild.py "$out"
```

## Corvette ZR1X

The [wheel and interior script](../../chevrolet-corvette-zr1x/wheel-finish.py) reads the mesh helper from the existing exterior archive. It builds the forged rim bridges, reprojects the carbon-ceramic wear tracks around each hub, restores seven procedural material maps and models the cabin controls, stitching and A-pillar trim. The 20-spoke wheel remains fitted in the comparison with the yellow car, which has a different wheel and caliper.

```sh
out=$(mktemp -d)
car=chevrolet-corvette-zr1x
git show "bcaa8fee9c2d3b2a4e19958480cbe23ea0b4e89c:$car/corvette_zr1x_2027.glb" > "$out/base.glb"
python3 "$car/wheel-finish.py" "$out/base.glb" "$out/corvette_zr1x_2027.glb" "$car/exterior-source.zip"
```

The [second fascia pass](../../chevrolet-corvette-zr1x/nose-fit.py) tapers the painted intake dividers, reshapes the honeycomb sections and adds retaining rings around the projectors. For a standalone rebuild, extract the first revision from Git.

```sh
out=$(mktemp -d)
car=chevrolet-corvette-zr1x
git show "c710f37:$car/corvette_zr1x_2027.glb" > "$out/first.glb"
python3 "$car/nose-fit.py" "$out/first.glb" "$out/corvette_zr1x_2027.glb" "$car/exterior-source.zip"
```

The square-front [Chevrolet view](https://bailiping.com/chevrolet-corvette-zr1x/?frame=28&compare=1#chevrolet-views) sets the divider widths. At row 505 of the 1500 × 750 reference they measure 18 and 20 pixels from left to right. The revised mesh projects to 20 and 21 pixels, down from 27 and 28 pixels. This check is specific to the painted widths. A [2027 auction car](https://bringatrailer.com/listing/2027-chevrolet-corvette-zr1x-3/) supplied additional front and oblique photographs. The dark finish differs from the Torch Red model.

## Other models

- [F-150 Raptor R, Model Y and Civic Type R](optics/README.md)
- [CC850 Blender master and build](../../koenigsegg-cc850/source/README.md)
- [CCGT1 Blender master and build](../../koenigsegg-ccgt1/source/README.md)
- [911 GT3](../../porsche-911-gt3/source/README.md)
- [911 Turbo S Cabriolet](../../porsche-911-turbo-s-cabriolet/source/README.md)
- [MR2 Supercharged](../../toyota-mr2-supercharged/source/README.md)

After installing a model, update its versioned references and re-render the previews with [render-car-previews.py](../render-car-previews.py) and [build-cars-preview.py](../build-cars-preview.py). Compare each saved camera with the corresponding source. A successful export and a valid GLB establish file integrity. Photo agreement depends on the named feature, trim and viewing angle.
