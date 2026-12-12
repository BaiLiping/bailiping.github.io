# Seat and belt geometry

This step runs between panel smoothing and the contact bake for the Corvette ZR1X, F-150 Raptor R and five-seat Model Y.

## Rebuild

Extract the vehicle's `mechanical-source.zip` in a temporary directory one level below the site root. Follow its README through the command that produces `panels.glb`. Continue in that directory with the following commands.

```sh
export OPENBLAS_NUM_THREADS=1
python3 ../assets/car-detail/american-cabin/build.py panels.glb cabin.glb
python3 ../assets/car-detail/american-openings/build-openings.py cabin.glb openings.glb
python3 ../assets/car-detail/bake-contact.py openings.glb finished.glb
```

The geometry was tested on Linux with Python 3.10, NumPy 1.26.4, SciPy 1.15.3 and DracoPy 2.2.0. The input checksum selects the model and scene scale. The table gives the expected SHA-256 for each intermediate `cabin.glb` before shading.

| Vehicle | SHA-256 |
| --- | --- |
| 2027 Chevrolet Corvette ZR1X | `8b1278ff080f882ea5808d7833dd4f9bcb38b7f688128d9bb9051db879c69329` |
| 2024 Ford F-150 Raptor R | `57f591eed79429bc0852baf2e2c6b2bba864fd0359b8876e899a3f4ad97e4a52` |
| 2023 Tesla Model Y | `e45801d1317f02a9c1aa832186b6f35c15ee01fafc3386c0bb7b83e786bc7861` |

## Edit the geometry

The three model functions in [build.py](build.py) define routes, attachment points, seat seams and trim. Coordinates are in millimeters, with X forward, Y toward the driver's side and Z up. The route function sweeps a crowned 47 mm belt along the specified path. Width vectors control the turn at each shoulder guide. The webbing has a generated twill texture with a narrow border. Each parked belt has a separate pierced tongue, stop and socket with a recessed mouth and ridged release pad. [mesh.py](mesh.py) handles the Draco meshes, material definitions and texture generation.

## Photo checks and limits

- The [2027 ZR1X auction photos](https://bringatrailer.com/listing/2027-chevrolet-corvette-zr1x-4/) and [Chevrolet's rear cabin panorama](https://www.chevrolet.com/content/dam/chevrolet/na/us/english/index/Performance/2027-corvette-zr1x/colorizer/trims/3lz/interior/panorama-models/hte/v2/pano_b.png) show the GT2 seat shoulders, chevron seams and upper belt guides. The auction car is white. This model retains its red body.
- The [2024 Raptor R SuperCrew](https://bringatrailer.com/listing/2024-ford-f-150-raptor-r-18/) shows the front Recaros, rear armrest and belt outlet at the driver's side of the center backrest. The pair of rear buckles sits on the passenger side. The reference has green paint and a glass roof. The model retains its original red finish and solid roof.
- The [front](https://media.carsandbids.com/c51905b0000b639a185eeb080dd879bf007f5604/photos/rbwpV4d9-Kh6lvbx2OM-%28edit%29.jpg) and [rear](https://media.carsandbids.com/c51905b0000b639a185eeb080dd879bf007f5604/photos/rbwpV4d9-_phJMCyh0I-%28edit%29.jpg) photos by Prawin on Cars & Bids show the two-tone pillars, stowed center head restraint, raised armrest and five-seat layout. A [2024 Model Y](https://www.carla.se/bil/tesla-model-y-2024-daqds2i9io6g00ejc86g) provided supplementary detail of the upper guides and rear bench.

All belts are shown parked. Behind the trim, their paths end at the visible guides or covers. Buckle dimensions, belt color under studio lighting and hidden attachment depths are visual estimates. The painted surfaces, interior trim materials and original pivots are retained.
