# 2020 Civic Type R (FK8): model and build notes

The live model is `../honda_civic_type_r.glb`, in 1:18-scale millimetres (one unit = 18 mm) with the GT3 page's rig names: `Pivot_Body_Assembly` { doors, `Pivot_Hood`, `Pivot_Hatch` { `Pivot_Rear_Wing` }, `Pivot_Fuel_Flap` }, `Pivot_Drivetrain_Chassis` { `Pivot_Transaxle_6MT` }, `Pivot_K20C1_Engine`, `Pivot_Exhaust_System`, `Pivot_Interior_Cabin` and `Pivot_Corner_*` { `Pivot_WheelSpin_*` }.

## December 16, 2026 engine and six-speed manual

Open the [engine](https://bailiping.com/honda-civic-type-r/#engine), [timing chain](https://bailiping.com/honda-civic-type-r/#timing), [gearbox](https://bailiping.com/honda-civic-type-r/#gearbox) or [final drive](https://bailiping.com/honda-civic-type-r/#final-drive). **Play** runs at inspection speed. **Step 15°** pauses playback and advances the crankshaft. Drag to orbit and scroll or pinch to zoom. Select a gear to see its fork move and the engaged wheels turn blue. In the final drive view, blue identifies the pinion and ring.

![The K20C1 rotating assembly beside the six-speed transaxle with third gear engaged](powertrain.jpg)

### Engine

The [2020 US specifications](https://hondanews.com/en-US/honda-automobiles/releases/release-9349200e0db74014eece042d0a003399-2020-civic-type-r-specifications-features) give an 86.0 mm bore and 85.9 mm stroke. Four open liners surround the pistons. Their wrist pins follow the crankpins through 145 mm connecting rods. The crank throw is 42.95 mm. The rods and 94 mm cylinder spacing retain the previous model’s estimates.

The two overhead camshafts turn once per two crank revolutions. A [176-link chain](https://www.hondapartsnow.com/genuine/honda~chain~176l~14401-rpy-g01.html) follows the guides and three sprockets. The model uses 23 crank teeth and 46 teeth per cam, with pitch fitted to the modeled centers. Sixteen valves, roller rockers and springs move in a four-stroke cycle with firing order 1–3–4–2. The cam lobes follow the roller path. The cutaway hides the block, covers and other stationary components for visibility.

The [FK8 powertrain description](https://hondanews.com/en-US/releases/honda-civic-type-r-powertrain) covers the physical engine’s variable timing and lift mechanisms. This animation uses one fixed profile and fixed phaser positions. Cam timing, lift, clearances and concealed castings are estimates. Combustion, oil flow, boost, heat and hydraulic control are outside this model.

### Transmission

The [countershaft](https://www.hondapartsnow.com/parts-list/2020-honda-civic--5dr_type_r_touring-ka_6mt/transmission_manual/mt_countershaft.html) and [shift fork](https://www.hondapartsnow.com/parts-list/2020-honda-civic--5dr_type_r_touring-ka_6mt/transmission_manual/mt_shift_fork.html) diagrams guide the layout. The table gives **inferred model tooth counts**. The resulting ratios round to the [US specification](https://hondanews.com/en-US/honda-automobiles/releases/release-9349200e0db74014eece042d0a003399-2020-civic-type-r-specifications-features). Honda’s exact tooth profiles, counts and shaft spacing have not been independently established.

| Gear | Driving → driven teeth | Ratio |
|---|---|---:|
| 1 | 16 → 58 | 3.625 |
| 2 | 26 → 55 | 2.115 |
| 3 | 34 → 52 | 1.529 |
| 4 | 32 → 36 | 1.125 |
| 5 | 45 → 41 | 0.911 |
| 6 | 34 → 25 | 0.735 |
| Reverse | 33 → 50 idler → 124 | 3.758 |
| Final drive | 18 → 74 | 4.111 |

First, second and reverse lock a wheel to the countershaft. Third through sixth lock a wheel to the input shaft. While shifting, the pressure plate releases the clutch disc, the old sleeve retracts, the free gear aligns with the hub and the selected sleeve slides into engagement. The reverse idler changes the output direction. Neutral represents a stationary car with the input turning and the output stopped. The differential shows equal axle speeds as on a straight road. The viewer illustrates the sequence geometrically and omits torque, inertia, friction and differential bias.

### Reproduce and test

Run from the repository root with the body revision available. The following commands rebuild the compressed asset, check the decoded meshes, then exercise the same motion functions the viewer uses. The reference build used Python 3.10, Linux and Node 24.

```sh
work=$(mktemp -d)
git show 2c036f735c191a9e71359210c360b534d6a8dada:honda-civic-type-r/honda_civic_type_r.glb > "$work/body.glb"
python3 -m pip install numpy==1.26.4 scipy==1.15.3 DracoPy==2.2.0 embreex==4.4.0.post1 mapbox-earcut==2.1.0 manifold3d==4.0.0
python3 -m pip install trimesh==5.2.2 shapely==1.8.5 python-fcl==0.7.0.11
tools=honda-civic-type-r/model/refit
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 "$tools/powertrain.py" "$work/body.glb" "$work/civic.glb"
python3 "$tools/verify_powertrain.py" "$work/civic.glb"
node "$tools/test-motion.mjs" "$work/civic.glb"
```

The reference GLB has SHA-256 `eb834fa5283c49e647c22ce73f5e6bca8151afcc88fb0216e430210d96507e82`. It includes 303 pivots and 3,469,658 triangles. The GLB stores the rig, timing and gear metadata. The web viewer drives the assembly using [valvetrain.js](../valvetrain.js) and [transmission.js](../transmission.js).

- The mesh checks sample 720 crank positions at 0.5° intervals. The pistons, rods, crankshaft, block and sump cleared the tested pairs. The smallest sampled piston-to-liner gap was about 0.061 mm.
- Five axial sections at 60 positions per tooth pitch across nine gear meshes gave 2,700 samples with no overlapping tooth profiles. The smallest sampled gap was about 0.063 mm, on the input side of the reverse idler.
- The motion test follows all chain links, valves and springs for 720° and checks all 64 starting and ending gear combinations, including neutral. The browser test measured shaft and wheel rotations in every gear.
- The 707 mesh primitives outside the engine and transaxle retained their positions, faces, normals, texture coordinates and materials. The 36-view outline and paint scores below were unchanged.

These are sampled checks on a visual reconstruction. They do not establish factory tolerances or suitability for manufacturing.

## December 16, 2026 body and cabin refinement

The model keeps the US 2020 FK8, Boost Blue Pearl finish, 20-inch wheels, left-hand drive and all 70 original pivots. The [36 Honda views](../index.html?frame=0&compare=1#civic-views) still use the same cameras. The left column below shows the previous model. Both exteriors use the same cameras. The cabin shots show the driver's view for each version.

![Before and after the changes to the grille, lamps, side panels, wheels and dashboard](comparison.webp)

### Rear panel fit

The tailgate now has a continuous crowned panel below the rear glass and a shallow, nearly flat plate recess. The two crisp lines that run from its corners to the lamps follow the [US Touring rear photograph](https://bringatrailer.com/listing/2021-honda-civic-type-r-touring-5/). The stamped edges remain visible as the car rotates. The bumper and rear quarters share a curved section around each wheel arch. The lamp housings and seals sit farther inside the clear covers.

![Same camera and lighting before and after the rear panel corrections](rear-comparison.webp)

The left column shows the first December 16 revision. The right column shows the revised hatch, bumper and rear quarters. For the areas beside the plate, a 1 mm grid samples the surface from 705 through 818 mm above the floor and 175 through 341 mm on each side of the centerline. The root mean square distance in the longitudinal direction from a separate best-fit plane on each side fell from 0.981 and 0.987 mm to 0.075 mm on both sides. The 280 points along the original hatch return stayed within 0.011 mm. These values measure the change in the model. Honda’s manufacturing tolerances are unknown.

### Model changes

- The interior door cards sit inside the outer panels. The A-pillars meet the cowl, the front fenders have continuous upper surfaces, and seals close the sill joints. The hatch sill no longer passes through the taillights. The roof corners, spoiler trim, hatch supports and lamp edges have new mating surfaces.
- The front has separate reflector cups, indicator prisms, recessed fog lamps, intake surrounds, mesh grilles and a raised Type R badge. The rear vents and lower glass follow the adjacent trim. The four tires have recessed shoulder grooves, ribs and molded sidewall lettering. The front calipers, disc fasteners and wheel nuts have shaped faces.
- The three-spoke steering wheel has a red lower grip, stitching, switches and column stalks. The instrument display sits in front of the dashboard structure, in view through the wheel. The center vents, radio, start button, climate controls, glovebox, trim and shift pattern have separate geometry. The screens show static illustrations. The gear controls in the viewer still operate the model's transaxle.
- The viewer adjusts the reflections on the paint and glass, the floor shadow, the driver's eye point and the framing of the raised hatch. The exported GLB includes the level wheel positions and local contact shading. The browser supplies the studio lighting and interactive animation.

### Reference coverage and limits

The primary references are the [American Honda color selector](https://web.archive.org/web/20200924143435/https://automobiles.honda.com/2020/civic-type-r) and [Honda's three-view drawing](https://www.honda.co.jp/factbook/auto/CIVIC_TYPE_R/202010/P24.pdf). The 36 US studio images are 1920 × 1080 renders. Japanese and European studio images supplement the lamps and intake details. The [2020 Touring interior](https://bringatrailer.com/listing/2020-honda-civic-type-r-touring/) shows the [wheel](https://bringatrailer.com/wp-content/uploads/2024/11/IMG_2523-94961.jpg), [gauges](https://bringatrailer.com/wp-content/uploads/2024/11/IMG_2518-94920.jpg) and [center stack](https://bringatrailer.com/wp-content/uploads/2024/11/IMG_2519-94928.jpg). A [2021 Boost Blue Touring](https://bringatrailer.com/listing/2021-honda-civic-type-r-touring-5/) supplies close-ups of the wheels and door trim.

The reference photos do not determine the depth of the ducts, concealed mounts, tire cuts or switch mechanisms. These are visual estimates. At close range a small step remains where the rear skirt tucks under the bumper. The highlight changes slightly at the joint with the wheel arch. The dash graphics and lettering are simplified. This body revision supplied the base for the later engine and transmission rebuild.

### Verification

The same closed-car contour test described below was run on the previous and refined GLBs. It excludes the ground shadow below row 679. The paint comparison uses the same eroded blue-region mask and the browser's own materials at 1920 × 1080. Each angle has equal weight.

| Mean across 36 views | Previous | Refined |
|---|---:|---:|
| Symmetric outline distance | 1.004 px | 0.956 px |
| 95th percentile outline distance | 2.91 px | 2.82 px |
| Silhouette intersection over union | 0.99228 | 0.99273 |
| Absolute RGB difference in blue regions, out of 255 | 23.50 | 18.02 |

The RGB comparison includes the effects of alignment, lighting and reflections. A separate 1 mm depth sweep found no door-card protrusions in 2,334,888 samples across all four doors. All 488 sampled rays through the sill joints met the new backing. A top-down test found no uncovered samples in the two roof-corner regions, each tested at 23,744 positions. These checks cover the sampled areas only.

### Rebuild this revision

Run from the repository root with the pre-refinement commit available. Use the exact input below since applying these changes twice would duplicate geometry. The build uses DejaVu Sans and DejaVu Serif for the modeled lettering and screen graphics.

```sh
work=$(mktemp -d)
git show 024ae9c88b6ba6ffa717af3f01f33ca4bccc6478:honda-civic-type-r/honda_civic_type_r.glb > "$work/previous.glb"
python3 -m pip install numpy==1.26.4 scipy==1.15.3 DracoPy==2.2.0 embreex==4.4.0.post1 mapbox-earcut==2.1.0 matplotlib==3.10.9 Pillow==12.2.0 'opencv-python-headless>=4.8,<4.12'
OPENBLAS_NUM_THREADS=1 python3 honda-civic-type-r/model/refit/detail.py "$work/previous.glb" "$work/civic.glb"
OPENBLAS_NUM_THREADS=1 python3 honda-civic-type-r/model/refit/score.py "$work/civic.glb" --out "$work/outlines"
```

The model was built and scored with Python 3.10 on Linux. The reference build has SHA-256 `da0a107eeac69cfd3c10c7c6864f5eb253269ed0d554c1a9be90e664f805310c`. Fonts and native libraries can affect the exact bytes. The [earlier multi-car workflow](../../assets/car-detail/README.md) documents how the input assembly was made.

## December 12, 2026 exterior refit

This version keeps the v3 assembly, movable panels, and 36 calibrated cameras. It uses American Honda’s Boost Blue Pearl studio views for the exterior. The images constrain the visible shape and finish. The depths of the recesses, hidden brackets, and the reverse sides of the panels remain estimates.

- The hood, fenders, and front bumper follow revised cross sections. The air ducts have open slots, the grille sits behind the badge, and the headlamps have separate concave reflectors. The engine bay clears the headlamps.
- The doors have recessed seals and narrower gaps. The roof crown, side glass, mirrors, lower door crease, and wheel openings follow the corresponding side and three-quarter views. The door and fender normals preserve the sharp shoulder while smoothing the reflections across the wider panels.
- The taillights, spoiler, lower hatch glass, bumper corners, and three exhaust outlets have revised positions and contours. The plate has raised letters.
- The wheels have dished spokes, a narrow rim stripe, visible brakes, and modeled tread. Liners close the gaps behind the tires.
- The viewer applies the same paint and glass settings to numbered copies of each finish. The studio lighting in `../paint-studio.js` was fitted to reflections in 15 views. It stays fixed as the camera moves. The GLB carries local contact shading as vertex colors, sampled with 48 rays per vertex on selected surfaces.

![Previous and updated 3D models at the same front three-quarter, side, and rear three-quarter angles](refit-comparison.webp)

### Checking the fit

The same camera and mask procedure is applied to both compressed assemblies at 1920 × 1080. The comparison uses the largest outer contour in each frame. It scores points above row 680 to exclude the floor shadow baked into the reference images. The mean is taken over all 36 views. The lower edges of the wheels and skirts, interior panel lines, and surface reflections require a separate visual check.

| Measure | v3 | Refit |
| --- | ---: | ---: |
| Mean distance between outlines in both directions | 1.512 px | 0.976 px |
| Mean of the 95th percentile distances | 4.69 px | 2.84 px |
| Mean silhouette intersection over union | 0.98845 | 0.99258 |

As a separate appearance check, the two versions were rendered with their respective Three.js materials and lights at each fixed camera. The mean absolute RGB difference from Honda’s blue regions fell from 35.31 to 21.25 channel levels out of 255. This is an image comparison, sensitive to illumination and alignment. It does not measure paint color under controlled physical lighting.

The blue mask uses reference pixels within columns 435–1484 and rows 368–771, with B > R + 22, B > G + 9, G > R + 15, and B > 68. Four iterations of binary erosion remove most mixed edge pixels. Each frame has the same weight. Earlier results below use different masks and are included for historical context.

### Reproducing the refit

Run these commands from `honda-civic-type-r` with the original commit available locally. Use the v3 input once. Applying the same deformations to the published refit would move the panels a second time.

```sh
git show ff5bf68160d428c80ff107ef798deacc15bb144f:honda-civic-type-r/honda_civic_type_r.glb > /tmp/fk8-v3.glb
python3 -m pip install numpy scipy DracoPy==2.2.0 embreex==4.4.0.post1 opencv-python-headless
OPENBLAS_NUM_THREADS=1 python3 model/refit/build.py /tmp/fk8-v3.glb /tmp/fk8.glb --samples 48
python3 model/refit/score.py /tmp/fk8-v3.glb --out /tmp/fk8-before
python3 model/refit/score.py /tmp/fk8.glb --out /tmp/fk8-after
```

The build was tested with Python 3.12 on Linux. The outline check uses OpenCV and a C99 compiler. Magenta marks areas only in Honda’s image, green marks areas only in the model, and cyan shows the unscored lower contour.

## Early December 2026 build (v3, history)

The November model matched Honda's silhouettes, but close up its panels were lumpy and its paint/black edges ragged: it came from a visual-hull signed-distance field cut by drawing labels. In December the front, the sides and greenhouse, and the upper rear were rebuilt as modelled surfaces made from explicit curves:
- **Sides and greenhouse:** doors with crisp shoulder, kick-up and lower creases, 3.75 mm shut lines with rolled edges, shut faces and inner panels; handles and pockets, mirrors, pillars and frames, glass, windshield with frit and wipers, roof and shark fin, rear quarters with the fuel flap, sills and skirts. The widths follow the P24 plan lines.
- **Front:** hood with its crowned centre, crests and scoop, the hood underside and prop rod, fenders with vents and arch lips, the bumper with fog pockets, painted blades, intakes and slats, LED headlamps with lens, cells and light guide, grilles and badges, the lower grille, the splitter with its red line, and the front wheel-arch liners.
- **Upper rear:** hatch glass, painted side frames, roof spoiler with vortex generators, crossbar and high-mount stop lamp, lower glass, hatch panel with plate recess, badges, wiper, and the wing with its uprights and pylons.
- **Rear corners.** The outer taillights and painted bumper follow the measured edges of both quarter panels. Recessed seals back the lamp and bumper joints. The lower trim turns up behind the bumper, and each rear wheelhouse liner follows the arch from the sill to the lower bumper. The inner taillights move with the hatch.
- **Retained parts.** The exhaust outlets, hatch interior, cargo opening, mechanicals and cabin come from the November model. The wheels and tyres were scaled from 685 mm to the 655 mm diameter of the 245/30ZR20 tyres.

**Cameras.** Every Honda frame now has its own calibrated camera: `cameras.json`, as `view-00`…`view-35`, in both solved and viewer form. They were fitted without any model, from the red rim pinstripes, the wheel caps on the 2700 mm wheelbase, about 30,000 feature tracks and P24 outline anchors. The earlier turntable fit had the wrong lens: an equivalent of 50 mm at 13.4 m, where the right one is 85 mm at 21.5 m. That error caused the "body sits 49 mm low" and "longer nose" mismatches. With the right lens, Honda's renders and the P24 drawing agree within 0.4%, and held-out landmarks reproject within about 0.4 px.

**Fit.** Across Honda’s 36 views the mean silhouette overlap is 0.9756 and the mean outline distance is 2.94 px at 1920 × 1080. On each side, the median distance from the measured panel joint to the outer lamp is 1.9 mm and to the painted bumper is 0.3 mm. These distances use the full-size car dimensions.

**Reference rules.** Honda's renders and the P24 drawing decide. A third-party Sketchfab model, "Honda Civic Type R 2020" by DR1KING100K, CC BY 4.0, was used only to look and compare; none of its geometry is in this model. `inventory.json` lists the references and why any were excluded. The Honda views tab rehosts American Honda's 36 frames with credit. Bring a Trailer photos are linked from Model references rather than rehosted.

**Source.** `source-v3.zip` contains the build scripts, the shared boundary curves and the measured rear sections. Run `python3 agents/rear/build.py --strict --only lamps,bumper,diffuser --out /tmp/fk8-rear` in the extracted archive to rebuild the rear corner parts. During assembly, `integ/fix_wheels.py` fits the rear liners to the combined sill, quarter and bumper surfaces.

**Known gaps:**
- The open hatch shows the inside of the new skins.
- The headlamp's LED cells pick up a blue reflection.
- Hidden details are inferred: the hood hinge axis and the depths of the front recesses.

## November 2026 build (history)


The live model is `../honda_civic_type_r.glb`. The exterior panels were rebuilt from Honda’s references in November 2026 and fitted around the previous model’s running gear, brakes, engine, gearbox and cabin.

## References
- **Honda factory three-view (P24).** The October 2020 Japanese factbook vector drawing: side, top and front at 1 mm per pixel. Every closed area between Honda's lines was labelled as a region. Panels, lamps, openings and creases are taken from these regions and from the strokes between them.
- **American Honda's 2020 Boost Blue 360° colour-selector renders.** 36 frames, recovered from the Internet Archive, with a camera solved for each frame. Their alpha masks carve the car's volume. The rear frame supplies the rear-face layout and the traced lamp and vent outlines, since there is no rear drawing.
- **Honda's factbook studio photos** of the front and rear, for details the drawings do not show.

## How the body is made
1. **Volume.** The 36 masks form a visual hull, a signed-distance field on a 6 mm grid. It is intersected with the drawing's side, top and front outlines.
2. **Designed sections.** Some surfaces are never seen edge-on, so they are designed from the drawing's crease lines:
   - the door section, rear quarters, sill and skirt;
   - the valley-shaped bonnet with its scoop;
   - the C-pillars and tail;
   - the depth of every front opening.
3. **Mesh.** The body starts as a single surface sampled at 12 mm. Edges near fine details are bisected before the panels are cut. Both triangles that meet at an edge share its midpoint.
4. **Panels.** Honda's drawing regions divide the surface into panels. Dark outlines follow the side door openings, window seals and fuel flap. The hood ridges displace all adjoining pieces together. A single curve shared by the body, the hatch and the weatherstrip defines the 3.6 mm hatch shut line. A depth cut keeps the rear wheelhouses on the body when the hatch lifts.
5. **Parts and assembly.** Mirrors, wing, endplates, handles, honeycomb grilles, lamp layers, badges, rear wiper and vortex generators are built from their outlines in the drawing and from Honda's frames. Opened-state surfaces sit hidden behind the closed skin: door jambs, shut faces, sill plates, the hood underside and the hatch trim. Kept cabin and engine parts are fitted at least 4 mm inside the new skin.
6. **Surface refinement.** The finished mesh uses the roof pressing to form the cabin headliner. Cubic patches smooth the glazing, while the cut glass perimeters stay against their seals. The hood ridges, two rows of headlamp optics and recessed bumper vents follow the front three-quarter reference. The rear fascia uses four diffuser fins and three tapered exhaust outlets fitted to the rear and low-angle views. Each door grip has two feet and a painted finger cup fitted to the door surface. The rear reflectors have a solid lens on each bumper insert. The painted rail above each front fog lamp follows the factory drawing and stands clear of its black backing. The paint uses a blue dielectric base with a clear coat.

## Moving panels

The rear opening has a continuous painted flange, a rubber seal, a sill plate and a carpeted load floor. The wing, upper spoiler, glass and inner lamp segments follow the hatch through its 88° travel. Two telescoping supports aim at the body and hatch sockets throughout the motion. A 2021 U.S. FK8 in Boost Blue supplies the open-hatch reference. Its rear seatbacks are folded. [Open-hatch photographs · Bring a Trailer](https://bringatrailer.com/listing/2021-honda-civic-type-r-5/)

The hood seam follows Honda’s P24 plan across the painted strip ahead of the bonnet and along the upper edges of both headlamps. The bumper garnish and lights stay on the body. The moving skin folds into a continuous inner pressing, with four recesses, a crosswise scoop air guide and the latch. The hood pivots on two cowl hinges, lifts clear of the passenger-side support rod and settles at approximately 52° as the rod seats in its socket. The open angle and hinge depth are estimated from photographs of a 2021 Boost Blue FK8. [Open-hood photographs · Bring a Trailer](https://bringatrailer.com/listing/2021-honda-civic-type-r-5/) · [Side photograph](https://bringatrailer.com/wp-content/uploads/2023/05/untitled-98-09851-scaled.jpg) · [Honda hood operation](https://owners.honda.com/utility/download?path=%2Fstatic%2Fpdfs%2F2020%2FCivic+Hatchback%2F2020_Civic_5D_Hood_Release.pdf)

Honda's accessory installation drawing locates the guide and its fasteners. A photograph of a bare FK8 hood supplies the pressing outline. [American Honda installation drawing](https://www.bernardiparts.com/Images/Install/2020_CivicTypeR_AirIntakeTrim_AII11806-113.pdf) · [Redline Auto Parts FK8 hood](https://www.redlineautoparts.com/honda/2017-2021-civic-type-r/2017-2021-fk8-honda-civic-type-r-oem-hood-panel-w-scoop-tr105/)

## Match to Honda's renders
The original visual-hull build recorded these silhouette overlaps against Honda’s alpha masks, using the solved cameras and intersection over union (IoU).
- **Frame 01** (driver side): 0.968
- **Frame 10** (front): 0.958
- **Frame 19** (passenger side): 0.966
- **Frame 28** (rear): 0.955

The page’s Honda views tab shows all 36 of Honda’s studio frames and compares each one with the model through its own camera (Compare). The final compressed model was checked against all 36 original studio frames at 1920 × 1080. With the studio floor shadow removed, the mean silhouette overlap is 0.948 and the mean distance between boundaries is 4.6 pixels. The model measures 4564.6 mm long, 1876.0 mm wide across the body and 1456.4 mm high including the roof antenna. The corresponding U.S. factory dimensions are 4556.8, 1877.1 and 1435.1 mm. The model’s wheelbase matches the 2700 mm factory figure. [Honda U.S. specifications](https://hondanews.com/en-US/honda-automobiles/releases/release-9349200e0db74014eece042d0a003399-2020-civic-type-r-specifications-features) · [Honda Japan three-view drawing](https://www.honda.co.jp/factbook/auto/CIVIC_TYPE_R/202010/P24.pdf)

## Known differences
- Taillamp inner cells and the rear vent detail are simpler than Honda's.
- Faint waviness remains on the hatch near the lamps and on the quarter behind the fuel door.
- The hood pressing depth, rear seatbacks, carpet, cargo-side pockets and small engine-bay fittings are approximate.
- Honda's renders place the wheels and arches about 2–3 cm further forward than the drawing's axle positions. The model follows the drawing.

## Rebuild
The build scripts are in `rebuild/`. Honda's drawing and renders are not included, so the scripts document the method rather than run on their own.

`rebuild/build.sh <tag>` builds the body, assembles the rig, compresses it with `compress_model.mjs` and runs the final surface refinement. To repeat the last step with an unrefined compressed assembly, run `python rebuild/refine_exterior.py <assembly.glb> <output.glb>` from this directory with NumPy, SciPy, OpenCV and DracoPy 2.2 or newer.

Rebuilding the panel edges requires the body field and Honda drawing masks used by `cutpanels.py`. The compressed assembly passed to the final refinement must already contain those panel cuts.

The November viewer used an external per-vertex visibility file (`rebuild/bake_visibility.py`). The December refit stores its own shading in the GLB.

## Viewer rig

The published GLB follows the rig of the Porsche 911 GT3 page: 1:18-scale millimetres (one unit is 18 mm), X forward, Y up, Z to the car’s right, and the GT3 assembly names (`Pivot_Body_Assembly` with the four doors, `Pivot_Hood`, `Pivot_Hatch` with `Pivot_Rear_Wing`, and `Pivot_Fuel_Flap`; `Pivot_Drivetrain_Chassis` with `Pivot_Transaxle_6MT`; `Pivot_K20C1_Engine`; `Pivot_Exhaust_System`; `Pivot_Interior_Cabin`; `Pivot_Corner_*` with `Pivot_WheelSpin_*`). Hinge pivots carry their axis and opening angle as `hingeAxis` and `openAngleDegrees` extras. The conversion from the metre-scale build is scripted in the build workspace (`apply_contract.py` with `rig_contract.json`).
