# Detail pass for the Raptor R, Model Y and Civic Type R

The Python files retain the existing glTF hierarchy, pivots, UVs on untouched parts, and archived base builds. Edit the dimensions in millimetres in each vehicle script. Positive X is forward, Y up, Z to the passenger side. The Ford uses metres in glTF. The Honda and Tesla use 18 mm per glTF unit.

## Reproduce

Run from the repository root with Python 3.11 and the original site revision in local Git history. These commands create new outputs in a scratch directory. The scripts check the input hash, and the verifier checks the decoded attributes and the unchanged rig. Different encoders may produce different bytes.

```sh
work=$(mktemp -d)
tools=scripts/cars/optics
base=bcaa8fee9c2d3b2a4e19958480cbe23ea0b4e89c
python3.11 -m venv "$work/env"
python="$work/env/bin/python"
"$python" -m pip install -r "$tools/requirements.txt"
for spec in raptor:ford-f150-raptor-r/ford_f150_raptor_r.glb gemini:tesla-model-y-2023/model-y.glb fk8:honda-civic-type-r/honda_civic_type_r.glb
do
  file=${spec#*:}
  script=${spec%%:*}
  git show "$base:$file" > "$work/$script-input.glb"
  "$python" "$tools/$script.py" "$work/$script-input.glb" "$work/${file##*/}"
  "$python" "$tools/verify.py" "$work/$script-input.glb" "$work/${file##*/}"
done
node honda-civic-type-r/model/refit/test-motion.mjs "$work/honda_civic_type_r.glb"
```

The Civic viewer also tunes the windshield reflection, wheel lacquer, fog panel and reflector brightness in its HTML. The baseline archives and earlier published measurements retain their original scope.

## Reference scope

* Ford. The [2024 auction photos](https://bringatrailer.com/listing/2024-ford-f-150-raptor-r-18/) show the divided amber insert, the light guide around the front corner and stacked projectors. The [Ford studio set](../../../ford-f150-raptor-r/raptor-views.json) gives the grille, fender marker and wheel views. This set depicts the 2027 configurator. The model retains the 2024 color and tonneau. The projector hardware, optical coatings, light distribution, and rubber grain are visual approximations.
* Tesla. The [JAM20U studio wheel](https://cdn.spinio.fi/carla/JAM20U/extra/152.jpg) and [second wheel detail](https://cdn.spinio.fi/carla/FEZ73B/extra/147.jpg) show the turned center button and two-tone vanes. The primary photo guided the lower stamp and rib layout. The model retains its American all-season fitment and generic molded wording. Its tire brand and relief differ from the Swedish photographs. Earlier source attribution and licensing remain in [the exterior build](../../../tesla-model-y-2023/exterior-refinement.zip).
* Honda. The [Honda stills and manufacturer orbit](../../../honda-civic-type-r/model/inventory.json) guide the lamp cells, fog trim, blade line and glazing. The US amber marker is retained. The [2020–21 front disc specification](https://paragonbrakes.com/honda/civic-type-r/fk8.html) supports a plain, floating 350 × 32 mm rotor with pillar ventilation. Three rows of forty posts are a modeling estimate. The fins behind the lower mesh, optical layers and hidden optical depths are inferred.

The daytime lenses are shaded for display. Light output, thermal performance, and mechanical clearances are outside this visual review.

## Production bumper and glass pass

The next revision uses the first-pass GLBs from `c710f37`. Reuse the virtual environment above to regenerate the three files separately from that build.

```sh
for spec in ford:ford-f150-raptor-r/ford_f150_raptor_r.glb tesla:tesla-model-y-2023/model-y.glb fk8:honda-civic-type-r/honda_civic_type_r.glb
do
  file=${spec#*:}
  car=${spec%%:*}
  git show "c710f37:$file" > "$work/$car-first.glb"
  "$python" "$tools/fascia.py" "$car" "$work/$car-first.glb" "$work/${file##*/}"
  "$python" "$tools/verify.py" "$work/$car-first.glb" "$work/${file##*/}"
done
```

The [Rapid Red 2024 Raptor R](https://bringatrailer.com/listing/2024-ford-f-150-raptor-r-25/) shows the exposed rolled steel guard below the tow hooks, five dark recesses, the empty plate bracket towers and the two separate fog positions on each side. The model keeps its lit amber signature and bed cover. The [Ford specifications](https://media.ford.com/content/dam/fordmedia/North%20America/US/product/2024/f150/2024%20Ford%20Raptor%20and%20Raptor%20R%20Tech%20Specs.pdf) support retaining the existing 37-inch package dimensions. A different model year's configurator image is insufficient evidence to lower the truck.

The [2023 Long Range in Deep Blue](https://carsandbids.com/auctions/KYdZbOm0/2023-tesla-model-y-long-range-awd) supplies a US view of the smooth front without a plate. The deformation tapers out at the seams. The tow-eye outline moves with its painted cover. The intake has rolled edges on its six cross members and separate corner lamp cells. The gallery viewer also adjusts the two cars' glass response and the Model Y's blue finish.

The [2020 US Civic Type R Touring](https://bringatrailer.com/listing/2020-honda-civic-type-r-touring/) shows the rolled fog bezel and inset lamp in white. [The 2021 Boost Blue car](https://bringatrailer.com/listing/2021-honda-civic-type-r-touring-5/) confirms the recess depth from oblique views. The pocket dimensions and internal reflectors are approximations. The lower painted shelf still has a more uneven transition than the photographed car.
