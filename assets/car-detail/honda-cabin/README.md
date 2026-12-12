# US Honda and Acura cabin geometry

Run from the site root with Python 3, NumPy, SciPy, Pillow and DracoPy 2.2. Use the three files from the d3f2288 build immediately after `fair-panels.py`, before `bake-contact.py`. Put `civic.glb`, `integra.glb` and `honda_civic_type_r.glb` together in the input directory. The script reuses the geometry writer in `../honda-mechanics.py` and leaves the original material definitions intact.

```sh
python3 assets/car-detail/honda-cabin/cabin.py ../smoothed ../cabin-build
```

Append one or more filename stems to rebuild selected cars. Continue with [opening panels](../honda-openings/README.md), then follow the [full build](../README.md) for the coupe exterior and contact shading. The coupe gallery uses the revised `int-16` and `int-26` poses in `studio.json`.

## Photographic references

* [2005 Civic EX 5MT](https://bringatrailer.com/listing/2005-honda-civic-10/) supplied the [front seats and lever](https://bringatrailer.com/wp-content/uploads/2025/09/Civic-4-of-70-78060.jpg), [pedals](https://bringatrailer.com/wp-content/uploads/2025/09/Civic-56-of-70-78740.jpg), and [three rear belts](https://bringatrailer.com/wp-content/uploads/2025/09/Civic-2-of-70-78039.jpg). The [2004 EX automatic](https://bringatrailer.com/listing/2004-honda-civic-9/) provided closer views of the [open headrest](https://bringatrailer.com/wp-content/uploads/2026/05/2004_honda_civic_DSCF1482-05113.jpg) and [notched armrest and buckle](https://bringatrailer.com/wp-content/uploads/2026/05/2004_honda_civic_DSCF1513-05292.jpg).
* [2000 Integra GS-R, lot 263334](https://bringatrailer.com/listing/2000-acura-integra-36/) supplied the [front restraint routing](https://bringatrailer.com/wp-content/uploads/2026/08/PHOTO_169_of_207-scaled-37445.jpg), [console and release](https://bringatrailer.com/wp-content/uploads/2026/08/PHOTO_13_of_207-scaled-37362.jpg), and [two rear seats, speaker grilles and center tray](https://bringatrailer.com/wp-content/uploads/2026/08/PHOTO_181_of_207-scaled-37448.jpg).
* [2020 Type R Touring](https://bringatrailer.com/listing/2020-honda-civic-type-r-touring/) supplied the [red and black bucket inserts](https://bringatrailer.com/wp-content/uploads/2024/11/IMG_2516-94903-scaled.jpg), [shell and guide](https://bringatrailer.com/wp-content/uploads/2024/11/IMG_2530-95020-scaled.jpg), and [two rear seats and recessed cupholders](https://bringatrailer.com/wp-content/uploads/2024/11/IMG_2526-94989-scaled.jpg). The 2020 car has its rear belts fastened in this photo. A [2021 Boost Blue FK8](https://bringatrailer.com/listing/2021-honda-civic-type-r-touring-5/) shows the [parked red webbing](https://bringatrailer.com/wp-content/uploads/2024/08/061-84169.jpg).

The models show empty seats. Webbing, latch plates and sockets are static visual approximations. Hidden anchors, stalk lengths, upholstery depth and small fittings are inferred. Some seams, trim transitions and cabin clearances remain simplified. No reference photos are embedded in the geometry.
