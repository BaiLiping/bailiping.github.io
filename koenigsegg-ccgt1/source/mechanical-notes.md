# CCGT1 engine bay and connected assemblies

The [CCGT1 specifications](https://www.koenigsegg.com/technical-specifications-ccgt1) identify a twin-turbo 5.0 L V8, carbon intake, dry sump, nine-speed Light Speed Transmission (LST), electronic differential, double wishbones and Triplex dampers. The [launch release](https://news.cision.com/koenigsegg/r/the-new-koenigsegg-ccgt1%2Cc4382728) describes the sequential control.

## Installed reference

The [full bay in the DragTimes walkaround](https://www.youtube.com/watch?v=j2LBi_krBZw&t=480s) places the Y-shaped carbon airboxes and bridge above the gearbox, with the transverse damper between the rear rockers. The [close-up four seconds later](https://www.youtube.com/watch?v=j2LBi_krBZw&t=484s) shows the progressive spring, external canisters with looped electrical leads, triangular brace, shield-shaped retainers and perforated guard.

The [rear corner in the Shmee150 tour](https://www.youtube.com/watch?v=gYQokdqN0rU&t=756s) shows a rectangular carbon duct, its fine cooler matrix and the surrounding metalwork. The [Top Gear view](https://www.youtube.com/watch?v=LWoahd-38ec&t=819s) and [Supercar Blondie photograph](https://supercarblondie.com/koenigsegg-ccgt1-supercar-blondie-review/) provide additional checks on the intake seams, small ghost emblem and diagonal supports. The [factory Triplex page](https://www.koenigsegg.com/triplex) illustrates the underlying damper arrangement on other models.

## Modules

- [mechanical.py](mechanical.py) assembles the powertrain, suspension, frame, halfshafts and exhaust. [engine_bay.py](engine_bay.py) supplies outboard cooling hardware, rocker and brace geometry, sensor leads, the actuator harness and bay panels.
- [mechanical_details.py](mechanical_details.py) supplies the [engine](engine-notes.md) castings, raised intake arch, turbochargers, alternator and accessory drive.
- [harness.py](harness.py) supplies [wiring and service lines](wiring-notes.md) with a generated braid, branch transitions, glands and clips.
- [gearbox.py](gearbox.py) builds the split shell, valves, seven wet clutch packs, three main shafts, reverse idler, final drive and differential. [drive.js](../drive.js) assigns speeds to the 151 moving pieces. The [tooth count table](gearbox-notes.md) identifies which parts are based on a patent example.

## Limits

The photographs establish visible shapes and relative placement. Hidden ports, tube runs, sensor destinations, bearing details, service clearances and brackets are estimates. Some hidden assemblies can intersect. The rotating study shows steady gear engagement at reduced speed. It omits shift transients, clutch pressure, engine combustion and hydraulic behaviour. The case and valve arrangement use related Jesko references, with a different example for the internal gear train. There is no confirmed production CCGT1 parts catalogue, harness pinout or transmission drawing in this reference set.
