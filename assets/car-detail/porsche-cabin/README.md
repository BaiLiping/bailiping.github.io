# Porsche 992.2 cabin detail pass

Run `restraints.py` between `fair-panels.py` and `bake-contact.py`. Use Python 3, NumPy, SciPy, Pillow and DracoPy 2.2. The script reuses the geometry and Draco exporter in the adjacent `honda-mechanics.py`. All geometry is defined in full-size millimetres. One model unit is 18 mm.

## Rebuild from the previous release

From the repository root, extract the two published source GLBs. For these exact binaries the script removes the old contact streams, recovering the pre-contact models. The input hashes in the script identify the supported builds.

```sh
work=$(mktemp -d)
mkdir -p "$work/base" "$work/final"
git show d3f2288:porsche-911-gt3/porsche_911_gt3_992_2.glb > "$work/base/porsche_911_gt3_992_2.glb"
git show d3f2288:porsche-911-turbo-s-cabriolet/porsche.glb > "$work/base/porsche.glb"
OPENBLAS_NUM_THREADS=1 python3 assets/car-detail/porsche-cabin/restraints.py "$work/base" "$work/cabin"
for input in "$work"/cabin/*.glb
do
    python3 assets/car-detail/porsche-openings/openings.py "$input" "$work/$(basename "$input")"
    model="$work/$(basename "$input")"
    if [ "$(basename "$input")" = porsche_911_gt3_992_2.glb ]
    then
        python3 assets/car-detail/porsche-openings/gt3_front.py "$model" "$work/upper.glb"
        python3 assets/car-detail/porsche-openings/nose.py "$work/upper.glb" "$model"
    fi
    python3 assets/car-detail/bake-contact.py "$model" "$work/final/$(basename "$input")"
done
```

The opening passes also need SciPy and the adjacent [mesh helper](../american-cabin/mesh.py). Baking needs embreex. To work on one car, use `python3 assets/car-detail/porsche-cabin/restraints.py INPUT.glb OUTPUT.glb`. Both file and directory modes accept the original pre-contact outputs from the panel pass.

| Cabin output before opening details | SHA-256 |
| --- | --- |
| `porsche_911_gt3_992_2.glb` | `8ba967bf4bae1eaa43677fdd5df6600aba81c29599161eeb4a5789840e7a7685` |
| `porsche.glb` | `ce6c284ec053fdc52685147d938f0cb294354154faa076abc6f0a0b9e71b9f94` |

## References and limits

- The [GT3 bucket seat](https://porschepictures.flowcenter.de/pmdb/thumbnail.cgi?id=298488&w=6000&h=4500&crop=0&public=1&cs=5a9f95aa3661680f) and [GT3 cabin](https://porschepictures.flowcenter.de/pmdb/thumbnail.cgi?id=298489&w=6000&h=4500&crop=0&public=1&cs=81554fe7142929b0) guide the head pad, release tab, belt route and shoulder keepers. Those photographs show different optional trim. The model retains its yellow webbing, blue-grey stitching and two-seat layout. The pillar inserts and belts move with the interior during disassembly.
- The [Turbo S Cabriolet configurator](https://configurator.porsche.com/en-US/mode/model/992652?options=1A&viz-mode=3d&prs-environment=Whiteroom+Porsche) views of both rows guide the four Turbonite belts, quarter-panel outlets, rear speaker grilles, seat padding and seams. Compare the front and rear cabin photographs in the viewer. The corresponding records in `source/cameras.json` contain the estimated perspective cameras.
- The 47 mm webbing width, concealed mounting points, fabric thickness, latch dimensions and upholstery depths are visual estimates. The models show the belts parked. The buckles, retractors and restraint mechanics are static.
