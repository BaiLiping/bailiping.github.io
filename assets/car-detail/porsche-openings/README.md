# Porsche 992.2 doors, lids and fuel fillers

The Python build refits the GT3 and Turbo S Cabriolet openings in the geometry. The web module reads the hinge axes and attachment points stored on the pivots. It indexes each frameless pane, keeps both endpoints of each stay attached and bends the fuel tether as the cap moves.

## Rebuild

Use Python 3 with NumPy, SciPy, Pillow and DracoPy 2.2. Keep the adjacent `porsche-cabin/restraints.py` and `honda-mechanics.py` source files in place. The script reuses their coordinate transforms and Draco exporter. The contact bake also needs embreex.

Start from the pre-shading output of the [cabin pass](../porsche-cabin/README.md). From the repository root, for one model, run

```sh
OPENBLAS_NUM_THREADS=1 python3 assets/car-detail/porsche-openings/openings.py cabin.glb openings.glb
```

Passing two directories processes both `porsche_911_gt3_992_2.glb` and `porsche.glb` under the same filenames. The script checks its inputs because the arch bevel and panel boundaries refer to this mesh topology. The supported inputs are listed in `openings.py`. Use the source README in each car directory for subsequent geometry and contact shading steps.

## GT3 hood and front bumper

The GT3 has three additional geometry steps after the opening panels. From the repository root, run

```sh
python3 assets/car-detail/porsche-openings/gt3_front.py openings.glb upper.glb
python3 assets/car-detail/porsche-openings/nose.py upper.glb nose.glb
OPENBLAS_NUM_THREADS=1 python3 porsche-911-gt3/source/surface.py nose.glb pre-contact.glb
python3 assets/car-detail/bake-contact.py pre-contact.glb porsche_911_gt3_992_2.glb
python3 porsche-911-gt3/source/check_front.py porsche_911_gt3_992_2.glb
```

The upper panel script fits the crown and two headlamp assemblies to the [first Porsche studio view](../../../porsche-911-gt3/porsche-views/view-00.webp), [front](../../../porsche-911-gt3/porsche-views/view-21.webp) and [right front](../../../porsche-911-gt3/porsche-views/view-19.webp). It preserves the custom stripe and rebuilds the two open air outlets and inner liner. The shape and depth of the surfaces between photographed contours are estimates.

The lower bumper script uses the adjacent `american-cabin/mesh.py`. It refits the intake shoulders and splitter, adds rails, ribs, honeycomb and radiator fins, then compacts the retained mesh data. The [final GT3 surface fit](../../../porsche-911-gt3/source/README.md#front-bodywork) shapes the lid, fenders, headlamps and bumper together. The Turbo S Cabriolet proceeds directly from `openings.py` to `bake-contact.py`.

## Reference views

The GT3 uses the matching Porsche studio [side profile](../../../porsche-911-gt3/porsche-views/view-16.webp), [front three-quarter](../../../porsche-911-gt3/porsche-views/view-18.webp), [high right 23°](../../../porsche-911-gt3/porsche-views/view-24.webp) and [high right 34°](../../../porsche-911-gt3/porsche-views/view-25.webp) images. Both fenders share the same spline sections. The passenger-side opening follows that surface and the closed flap uses the same normals across the gap. The center is 910 mm forward of the model origin. The painted flap spans about 202 mm. These distances are image fits.

The [Porsche 992.2 Turbo S Cabriolet configurator](https://configurator.porsche.com/en-US/mode/model/992652?options=1A.7V&viz-mode=3d&prs-environment=Whiteroom+Porsche) shows the open fuel flap with the cap seated. The viewer holds that pose for the factory reference and continues to cap removal and parking when the interactive control opens the filler.

Supplemental views of [a GT3 front luggage compartment](https://editorial.pxcrush.net/carsales/general/editorial/2025-porsche-911-gt3-057.jpg?height=682&width=1024), [hood underside](https://gcb.evs.onl/d4/3011/7732760/155998174/o/c626ad9a577c4edbb7b39cc265b233dc.jpg), [door seal](https://gcb.evs.onl/d4/3011/7732760/155998127/o/37c206ead17d4cdc908cc0597d0dea75.jpg), [filler recess](https://www.europeanprestige.co.uk/blobs/stock/544/images/5ecb8f25-d67b-47e6-b3e2-3bbd76e6c783/hi4a7606.jpg?height=1333&width=2000) and [Turbo rear grille](https://collectingcars.imgix.net/003145/IMG-9983.jpg?auto=format&w=1280) show nearby 992 configurations. Details can vary with trim and year.

## Editing and review

All dimensions in the builder are in millimeters with X forward, Y left and Z up. The glTF scale is 18 mm per unit, with Y up. Import the generated model into Blender to inspect the assembled hardware. Use the web viewer to test moving panels and flexible parts. Inspect the two door jambs, the luggage bin under the raised lid, the rear service opening and the filler at closed, intermediate and fully open positions. On the Cabriolet inspect both roof states and the active wing.

Hinge travel uses fitted pivot axes. The hidden brackets, filler valve, latch internals, parked cap position, support lengths and closed-panel clearances are visual reconstructions. The Cabriolet uses two fitted roof states.
