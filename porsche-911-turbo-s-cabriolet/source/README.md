# Porsche 911 Turbo S Cabriolet (992.2)

The Gentian Blue Metallic car uses the EU launch specification, 20/21-inch Turbo S centre-lock wheels, yellow PCCB brakes, a black textile roof and a left-hand-drive four-seat cabin. Porsche’s October 2025 MY T sheet identifies the 2026 model.

## Build

Extract the rebuild archive. From its root, run the following with Blender 5.2 and its bundled Draco exporter.

```sh
blender -b --python-exit-code 1 -P blender/build_master.py -- --out-prefix final
```

The build writes the editable metre-scale master and the viewer-scale GLB to `blender/out/`. In the master, +X points forward, +Y to the driver's left and +Z up. The origin is on the ground halfway between the axles. One GLB unit represents 18 real millimetres. Each assembly has a named pivot. The master includes both positions of the fabric hood and 62 named reference cameras. Each camera records the reference dimensions and intended roof state.

## How the body follows the photographs (December 2026 rebuild)

The earlier body was one coarse parametric shell, about 9,800 faces for the whole car, moved by a silhouette-fitted displacement. Its outline matched the studio masks, but the surfaces between the outlines did not: the bumper was soft, the lamps sat in bulges, the doors and haunches were lumpy, and the door shut lines were straight cuts.

The exterior is now rebuilt by a region stage, `blender/exterior2/`. It runs after the earlier build, in final coordinates, and no displacement field touches it. Each region is fair by construction, and its feature lines are measured on Porsche's studio frames through their calibrated cameras, usually triangulated in several frames and checked by projection into others:

- **Doors and flanks** (`side*.py`, `side_data/`):
  - The door outline is triangulated from 15 frames, 0.7–2.7 px rms per frame. Its front shut line bows forward behind the front wheel, its rear has a large lower sweep, and it agrees with Porsche's side render to about 3 mm.
  - The door skin lies on a smooth side surface. That surface is fitted to the shut-line depths, the studio-horizon reflection and the overhead outline, and it is published in `shared_data/` for the fenders and quarters to meet flush across the gaps.
  - The mirror is a measured teardrop with its blade line and S-shaped arm.
  - The sill line runs from arch to arch.
- **Front** (`front*.py`, `front_data/`):
  - The lid is a fair surface on its measured shut line, with the raised centre section.
  - The fenders flow into slim lamp bezels.
  - The bumper is built from sections that meet at one measured shelf crease, in front of larger outer intakes with active flaps and a central intake.
  - The headlamp interior follows the four-point DRL triangulated in five views.
  - The fuel door is cut into the right fender on its fitted outline and opens about its forward edge.
- **Rear** (`rear*.py`, `rear_data/`): one fair swept surface from the door gap round the tail, fitted to all 52 silhouettes and to the measured lid, lamp and seam lines. From it are cut:
  - the quarters and haunches with the Turbo intakes;
  - the bumper cover and light band;
  - the deck, which meets the soft-top hem;
  - a rebuilt lower tail: valance, two-channel diffuser, exhaust surrounds, reflectors, plate recess and corner ducts.
- **Greenhouse** (`greenhouse*.py`, `greenhouse_data/`):
  - The windscreen frame is swept along three measured lines.
  - The soft top is a smooth height field fitted to 20 silhouettes, giving one fastback curve.
  - The rear window, side glass, B-seal and stowed cover are refitted to the photos.
- **Wheels** (`mechanicals/wheels*.py`, `wheels_data/params.json`):
  - The Turbo S wheel is measured on rectified frames: five trunks split into slim twin spokes with outer branches.
  - Also measured: the rim lip, the tyre lettering, the drilled ceramic discs and the caliper positions.
  - Each rear upright carries a dark brake disc cover. Its outer edge follows the dark area behind the upper spokes in studio views 04 and 25. The concealed profile and caliper clearance are approximations. [Porsche 992 rear PCCB cover bulletin](https://static.nhtsa.gov/odi/tsbs/2020/MC-10177938-0001.pdf)

## Assembly fit

The lower quarter panels meet the sill and the painted arch lip on both sides. The wheelhouse liner follows the lip around the rear tire. The side intake has a continuous rolled edge, guide vane and recessed pocket. Behind each rear wheel, the bumper skin wraps around a separate lined outlet. Look down the left sill in view 00 and back toward the right bumper corner in view 19. [Before, after and Porsche reference](../comparisons/wheel-arch-fit.webp)

All four sill ends follow the wheel openings. The front wheel liners sit inside the bumper. The cabin side trim, rear seat tub and soft-top well lining fit inside the rear quarters in both roof positions. The license plate follows the slope of its mounting recess. The front luggage tub fits under the closed lid and clears the running gear when opened. Its concealed depth and the internal duct profiles follow the available space in the model.

In the metre-scale master, the 394 sampled rear liner vertices and 189 intake rim vertices on each side coincide with the corresponding panel vertices. The projected rear quarter still shows a slightly different highlight near the lower door seam in the front three-quarter views.

The mean silhouette overlap across the 52 exterior studio masks is 97.50%. The mean per-view median boundary distance is 5.34 pixels. The mean per-view 95th percentile is 22.71 pixels. Masks and geometry were compared at 1920 × 1080 and distances are reported at 3840-pixel width. Per-frame results are in `frame-review.json`.

## Known differences

- **Front bumper:** straight on, the lower edge and lip sit about 1–1.5 cm high and the lower outer corners are slightly narrow. The outer corner edges are softer than on the car.
- **Headlamps:** the interior reads lighter than Porsche's smoked lens.
- **Rear valance:** straight from behind, the valance and lower blade edge end about 1 cm above the photographed outline.
- **Unchanged parts:** the wing, deck grille and plinth are the earlier parts.
- **Wheels:** the calipers are smoother than the real ones.
- **Glass:** clearer than in the photos.
- **Cameras:** the side cameras and the front and rear cameras disagree by about 1–2 cm at the nose and tail, so those ends sit between them.
- **Mechanicals:** the gearbox's internal tooth profiles, the backs of component castings and concealed pipe runs are inferred. The photographed sides of the engine and gearbox combine mesh detail with surface textures derived from Porsche’s illustrations.

The photo references and illustrations are credited to their respective publishers in `inventory.json`. The [Car_Photos catalog](https://github.com/BaiLiping/Car_Photos) includes unofficial third-party meshes of a 2019 Carrera 4S Cabriolet and a 2025 GT3. They were used only to compare surface sections and reflections. None of their geometry is in this model, which follows the Turbo S studio photographs.
