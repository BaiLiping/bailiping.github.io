# Corvette, Raptor R and Model Y opening panels

## Build order

Run this stage after [the cabin pass](../american-cabin/README.md) and before contact shading. From a working directory one level below the site root, with the same Python environment and the previous stage's `cabin.glb`, run

```sh
export OPENBLAS_NUM_THREADS=1
python3 ../assets/car-detail/american-openings/build-openings.py cabin.glb openings.glb
python3 ../assets/car-detail/bake-contact.py openings.glb finished.glb
```

[build-openings.py](build-openings.py) identifies the source file by SHA-256. It imports the shared Draco encoder in [mesh.py](../american-cabin/mesh.py). The expected intermediate hashes are listed below.

| Vehicle | SHA-256 of openings.glb |
| --- | --- |
| Chevrolet Corvette ZR1X | `c09e0f1e187b8b8fc1452e3506b7305994a5f91c21442ef763ee1197f992490e` |
| Ford F-150 Raptor R | `834b00f21a6e07451356248259adaf3715445ab7b33bb6d53b3e4800d4c58c2d` |
| Tesla Model Y | `0ac69fd3c083227dd7602056cc570e7493e35bd6633acb2ac7ebd6b4f61eda23` |

## Construction and motion

[openings.py](openings.py) specifies points in millimeters, with X forward, Y to the driver's left and Z up. Moving the hinge axes also offsets their children so the original skins keep their assembled positions. The door interiors have curved hems, trim shaped to the openings, latch slots, strikers, rubber seals and sill plates. The Corvette's window edge now moves with the glass. The Ford bed has a ribbed floor, tie-down loops, tailgate stamping and a threshold over the hinge gap. The Model Y has a formed liftgate liner, latch and weatherstrip.

[hardware.js](hardware.js) uses the eye locations in the body node's `closureHardware` field to articulate the supports. Each cylinder turns about a fixed eye. The piston follows the joint on the lid. The tailgate cables sag as the gate rises. The two frameless window designs lower the glass 12 mm as their doors open. The Model Y uses `chargeSupport` to connect one arm to the upper cover and its fixed socket. Other GLB viewers display the assembled components and pivots. These motions run in the interactive car studio.

## Photo basis

- The [2027 Corvette ZR1X auction](https://bringatrailer.com/listing/2027-chevrolet-corvette-zr1x-4/) shows the front compartment and hatch. The location of the fuel opening follows the original quarter panel. The [C8 fuel housing](https://www.corvetteforum.com/forums/c8-stingray-general-discussion/4419619-does-the-c8-fuel-door-lock-like-the-c7-s-did-is-there-a-manual-pull-cable-release.html) and [related C8 Z06 exterior](https://www.corvetteblogger.com/2025/09/12/gm-says-the-fix-for-the-c8-corvette-z06-recall-and-stop-sale-is-almost-ready/) provide supplementary references. A close-up of this exact ZR1X with the filler open was unavailable.
- The [2024 Raptor R auction](https://bringatrailer.com/listing/2024-ford-f-150-raptor-r-18/) shows the door trim, bed, tailgate cables and hood stays. The [round Raptor filler](https://photo.yiche.com/photo/show_3249_9868383/) is from a 3.5-liter truck in another market. The model retains the original paint and round fuel door. Both gas models use recessed capless inlets. The illustrative pictograms do not transcribe the warning labels.
- The [2023 US Model Y inlet](https://imagescdn.dealercarsearch.com/Media/15038/24264501/639240321913021772.jpg) establishes the shape of the NACS receptacle, five contacts, status indicator and single lift arm. [Carla's pre-refresh Model Y](https://www.carla.se/bil/tesla-model-y-2024-daqds2i9io6g00ejc86g) shows the [open liftgate](https://cdn.spinio.fi/carla/FEZ73B/extra/136.jpg), cargo opening and upper trim.

The visible motion and proportions are based on photographs. Concealed linkage paths, attachment points, seal thicknesses and hinge clearances are approximate. The capless shutters stay seated when the exterior doors open.
