# Light Speed Transmission

The [CCGT1 technical specification](https://www.koenigsegg.com/technical-specifications-ccgt1) identifies the nine-speed LST and electronic differential. [Koenigsegg’s LST page](https://www.koenigsegg.com/lst) describes seven wet multi-disc clutches. Its six Jesko studio views already in the mechanical inventory supplied the overall cast housing, input face, transverse outlets and valve banks.

## What turns

This study implements the example in [Koenigsegg EP4191093B1, Figs. 3–5](https://patentimages.storage.googleapis.com/21/5b/97/78c17ea57a4b34/EP4191093B1.pdf#page=18). These figures specify one possible gear train. Production CCGT1 tooth counts are unconfirmed. The [photographed Jesko ratio plate](https://www.koenigseggbingosports.jp/car/jesko/jesko/) gives a different reverse ratio.

| Assembly | Tooth counts in drive order | Clutch shaft |
| --- | --- | --- |
| 1A | 30 → 48 | Input |
| 1B | 34 → 42 | Input |
| 1C | 39 → 38 | Input |
| 1D | 26 → 21 → 39 | Intermediate |
| 2A | 20 → 59 | Output |
| 2B | 32 → 45 | Output |
| 2C | 46 → 31 | Intermediate |

For gears 1–3, choose 1A, 1B or 1C with 2A. Gears 4–6 repeat that sequence with 2B and gears 7–9 use 2C. Reverse uses 1D and 2A. The 21-tooth idler reverses direction relative to a forward path. The displayed ratios use the integer counts in Figure 4. A few differ slightly from the table in Figure 5. For example, second gear gives (42/34) × (59/20) = 3.6441, while that table lists 3.66. Ratios follow the exact tooth counts. The 20-tooth pinion and 69-tooth crown wheel give the patent’s 3.45 final reduction. The idler and final-drive tooth counts are modelling choices.

The free gear carries a windowed basket. A separate hub follows the shaft and carries the alternating plates, based on [EP4027032A1, Figs. 2–3](https://patentimages.storage.googleapis.com/87/1a/3c/e33aef9c4aefdc/EP4027032A1.pdf#page=19). The [shaft sections in EP4166817A1](https://patentimages.storage.googleapis.com/a3/34/f4/a31b7ddab85121/EP4166817A1.pdf#page=17) informed hollow centres. The axial plate travel, internal oil circuits and differential torque control are omitted. Bearings are stationary illustrations. Shaft spacing, helical profiles, back-cone bevel approximation and dimensions are inferred.

The [display transmission](https://www.diariomotor.com/noticia/koenigsegg-jesko-transmision/) and factory renders show five cartridges per bank. The model follows this arrangement and uses the dark coating, bright sleeves and yellow-metal bolts of the display unit. The [installed Jesko](https://www.roadandtrack.com/car-shows/geneva-auto-show/a26635857/koenigsegg-gearbox-explanation/) shows four cartridges per bank and provides the connector and clip reference. The exact CCGT1 valve arrangement behind the shield remains uncertain.

## Checks

Headless Blender 5.2.1 reported 211,848 triangles in the isolated transmission. The mesh checks in gearbox-check.py found no intersecting teeth at 32 relative phases for each of the nine interfaces, including both reverse meshes and the final reduction. The same script checked three rotation steps in each of the ten selections against the housing and other rotational groups, with zero surface intersections. These are sampled geometric checks on the uncompressed study. Actual backlash, load capacity, contact stress and production clearances remain unverified. A separate headless browser check rendered the isolated Draco export from seven viewpoints.
