# Honda and Acura opening panels

Run this stage after [cabin.py](../honda-cabin/cabin.py), before the coupe exterior refinements and before baking contact shading. From the site root run

```sh
python3 assets/car-detail/honda-openings/openings.py ../cabin-build ../opening-build
```

The input directory contains the cabin-stage versions of `civic.glb`, `integra.glb` and `honda_civic_type_r.glb`. The script processes whichever of these files are present. Keep the output directory separate. Install NumPy, SciPy, Pillow, DracoPy 2.2, Shapely and the DejaVu Sans fonts. The script reuses the geometry helpers in `../honda-cabin/cabin.py` and `../honda-mechanics.py`. Include these two files at their relative paths when packaging the script. It reads no photographs or network resources.

The viewer provides panel motion. The coupe uses `studio.json`, `assembly.js` and `studio.js` for opening controls and the hood stay. The Integra uses `studio.js` for the angled filler hinge, hood stay and two telescoping lift supports. The Type R uses the hinge angle stored on the GLB node and the inclined fuel hinge in `index.html`. Opening a fuel door exposes the installed cap or capless valve. The screw caps stay seated.

## Photo checks

* The 2005 Civic EX 5MT [driver](https://bringatrailer.com/wp-content/uploads/2025/09/Civic-65-of-70-78833.jpg) and [passenger](https://bringatrailer.com/wp-content/uploads/2025/09/Civic-67-of-70-78854.jpg) doors show the cloth panels, sloped pulls and different window switches. The [open trunk](https://bringatrailer.com/wp-content/uploads/2025/09/Civic-26-of-70-78323.jpg), [lid](https://bringatrailer.com/wp-content/uploads/2025/09/Civic-29-of-70-78441.jpg) and [hood stay](https://bringatrailer.com/wp-content/uploads/2025/09/Civic-31-of-70-78487.jpg) informed the returns, catches and supports. The [coupe manual, printed page 123](https://www.carmanual.org/OwnersManual/honda/2005_honda_civic_coupe.pdf#page=122) shows a tether and lid holder. The cut in the quarter follows the old model’s cosmetic seam.
* The 2020 Type R [front](https://bringatrailer.com/wp-content/uploads/2024/11/IMG_2502-94788-scaled.jpg) and [rear](https://bringatrailer.com/wp-content/uploads/2024/11/IMG_2504-94804-scaled.jpg) door panels stop along the belt moulding. The four replacement inner pressings keep the trim out of the side glass. The [2020 filler](https://bringatrailer.com/wp-content/uploads/2024/11/IMG_2494-94725-scaled.jpg), [Boost Blue 2021 filler](https://bringatrailer.com/wp-content/uploads/2024/08/2021_honda_civic-type-r-touring_DSC0244-53909.jpg) and [Honda feature guide](https://www.hondainfocenter.com/2020/Civic-Type-R/Feature-Guide/Exterior-Features/Capless-Fuel-Filler/) show the capless valve and lid-mounted dust cover. The [cargo opening](https://bringatrailer.com/wp-content/uploads/2024/11/IMG_2492-94710-scaled.jpg) shows the lower sill and surrounding jamb.
* The 2000 Integra GS-R [door](https://bringatrailer.com/wp-content/uploads/2026/08/PHOTO_190_of_207-scaled-37457.jpg), [liftback](https://bringatrailer.com/wp-content/uploads/2026/08/PHOTO_105_of_207-scaled-37407.jpg) and [engine compartment](https://bringatrailer.com/wp-content/uploads/2026/08/PHOTO_49_of_207-scaled-37377.jpg) informed the upper trim, lift supports and hood geometry. The [2001 GS-R parts catalogue](https://www.acurapartswarehouse.com/parts-list/2001-acura-integra--3dr_gs_r_leather-ka5mt/electrical_exhaust_heater_fuel/fuel_tank.html) was a secondary reference for the older screw cap.

## Limits

These are visual approximations. The exact hinge offsets, trim sections, fasteners, filler depths and service lettering are inferred. Weatherstrips, wiring and tethers do not flex. The assembly and cutaway views intentionally separate parts. The closed, halfway and open states were inspected in headless Chrome from both sides and at the trunk and filler. Small gaps or intersections may remain at the seals, lamp edges and trim corners. The parts are unsuitable for clearance measurements or servicing.

## Integra GS-R exterior

After generating the opening panels, run the two Integra stages in order from the site root. Use the resulting `integra.glb` as the input for contact shading. The front stage uses NumPy, SciPy, Pillow and Shapely with vectorized predicates, plus the same helpers as `openings.py`. The scripts expect the specific node order of the opening-stage model and separate input and output files.

```sh
mkdir -p ../integra-exterior
python3 assets/car-detail/honda-openings/integra.py ../opening-build/integra.glb ../integra-exterior/front.glb
python3 assets/car-detail/honda-openings/integra-rear.py ../integra-exterior/front.glb ../integra-exterior/integra.glb
```

The [front quarter](https://bringatrailer.com/wp-content/uploads/2026/08/PHOTO_184_of_207-scaled-37452.jpg) and [low front view](https://bringatrailer.com/wp-content/uploads/2026/08/PHOTO_152_of_207-scaled-37437.jpg) show a rounded fascia, closed bodywork under the indicators and a more transparent windshield. The [driver-side optics](https://bringatrailer.com/wp-content/uploads/2026/08/PHOTO_144_of_207-scaled-37434.jpg) guided the angle and placement of the four covers, bezels, reflector bowls and low-beam projectors. The [amber indicator](https://bringatrailer.com/wp-content/uploads/2024/07/2000_acura_integra_2000_acura_integra_913abfac-dd09-460e-bcbf-fea818a91fc3-JpJHCV-33906-33907-scaled.jpg) shows four horizontal flutes and an outer field of prisms. The model generates the amber backing procedurally. The [rear alloy](https://bringatrailer.com/wp-content/uploads/2026/08/PHOTO_80_of_207-scaled-37392.jpg) and [second GS-R wheel](https://bringatrailer.com/wp-content/uploads/2024/07/2000_acura_integra_2000_acura_integra_cf277f6f-4c79-40e3-8d9d-63f731aaa3bd-RBEeqH-34110-34111-scaled.jpg) show the six curved spokes, polished lip, recessed four-lug pattern and dished hub.

The paint and glass retain their original base RGB values. Clearcoat, roughness, glass opacity and the studio reflection gains affect their appearance. Wheel and lamp sections are inferred from the photos. Small changes in reflected curvature remain near the bumper seams, and the lens details approximate the appearance of the optics in daylight.
