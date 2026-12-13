# Toyota MR2 AW11 · Twincharged 4A-GZE

[Open the bay](https://bailiping.com/toyota-mr2-supercharged/#engine) · [Turn the engine](https://bailiping.com/toyota-mr2-supercharged/#powertrain) · [Explore both air paths](https://bailiping.com/toyota-mr2-supercharged/#airflow) · [4K studio renders](https://bailiping.com/toyota-mr2-supercharged/renders/)

The owner describes a 4A-GZE with a turbo feeding the original supercharger. This reconstruction retains the fixed roof, Super Red finish and E51 five-speed of the existing model. It uses a single transverse engine, a low-mounted turbo, a top-mounted intercooler, an SC12 and a bypass. No photograph or parts list establishes the exact kit installed on this car. The turbo size, filter, pipe runs, control hardware, wire colors and concealed mounts are interpretations.

| Airflow view | Route through the model |
|---|---|
| [Two stages](https://bailiping.com/toyota-mr2-supercharged/#airflow) | Filter and meter → turbo compressor → throttle → SC12 supercharger → intercooler → intake plenum |
| [SC12 bypass](https://bailiping.com/toyota-mr2-supercharged/#bypass) | Filter and meter → turbo compressor → throttle → open bypass valve → intercooler → intake plenum |

The [belt-driven SC12](https://global.toyota/en/detail/7786631) responds at low engine speed. Once the turbo builds boost, the SC12 can raise the pressure of that air again. When both stages contribute, their [absolute pressure ratios multiply](https://www.garrettmotion.com/knowledge-center-category/racing-and-performance/turbo-tech-compound-turbo-systems-multiplying-boost-for-racing-applications/) before losses. Both stages heat the air. A single [intercooler](https://www.garrettmotion.com/news/newsroom/article/garrett-intercooler-core-technology/) removes heat after the SC12 so the cylinders can receive more oxygen at the same pressure. The bypass rejoins at the inlet tank, so the air still crosses the core.

Select a stage below the 3D assembly to follow its pipes. Select it again to see the entire path. These views illustrate the connections without predicting boost, power or changeover speed. In [Turbo internals](https://bailiping.com/toyota-mr2-supercharged/#rotor), **Spin shaft** turns both wheels together slowly for inspection.

Choose **Controls → SC12 only** for the [reference installation](https://bailiping.com/toyota-mr2-supercharged/?engine=sc#engine). The photo gallery uses that version automatically. Opening a turbo-specific view selects the conversion again. All configurations use the same car and moving lid.

## Evidence for the reconstruction

| Component | Evidence and limits |
|---|---|
| Base engine | [Toyota’s MR2 announcement](https://global.toyota/en/detail/7786631) identifies the 1,587 cc 16-valve 4A-GZE, belt-driven SC12 Roots blower and electromagnetic clutch. |
| Twincharger | [Toysport’s AW11](https://toysport.com/projects.html) retained the original supercharger and added the HKS kit. That car also used an upgraded turbo and another intercooler. [DSPORT](https://dsportmag.com/the-cars/twincharged-power-on-a-carbon-fiber-widebody-exige/) describes the original system’s bypass. |
| Upper charge tubes | [An owner’s twincharged AW11](https://cartune.co.jp/notes/pS75rewKcO) shows the cast elbow, signal hose, couplers, core and welded tanks. [IV Garage](https://www.youtube.com/watch?v=9KY_8q7G9cg&t=90s) identified the removed engine in that series as a replica installation. |
| Lower hardware | [A separate 1989 AW11](https://usedcarnews.jp/archives/200358) shows the relationship between the low turbo, filter, oil pipes and head. [A period 4A turbo manifold](https://www.rollaclub.com/board/topic/12342-hks-4age-turbo-exhaust-manifold/) informed the runner shape. Flange patterns and wheel geometry are approximate. |
| Intake and wiring | [HKS filter history](https://www.hks-power.co.jp/event/tas2023/history/power_flow.html) and the [filter cutaway](https://www.hks-power.co.jp/en/product/intake/spf/) informed the cage and throat. The [donor meter](https://enginelandinc.com/en/accessories/maf-ecu-ignition-coil-pack-washer-reservoir-distributor/1108/jdm-toyota-mr2-mass-air-flow-sensor-maf-22250-16050-jdm-4a-gze/) supplied the plug and casting details. Its Japanese-market part number is omitted. [Jenvey’s drawing](https://www.jenvey.co.uk/media/documents/drawings/MTY02-WEB_ISS2.pdf) gives the large-port dimensions at the mating face. |
| OEM engine bay | The [38k-mile 1988 MR2](https://bringatrailer.com/listing/1988-toyota-mr2-supercharged-31/) and [second five-speed](https://bringatrailer.com/listing/1988-toyota-mr2-supercharged-60/) show the lid, plug leads, hose clips, brackets and bulkhead wiring. The first car has T-bar panels and a TRD header. |
| Engine on a stand | [Accessory drive](https://commons.wikimedia.org/wiki/File:4A-GZE_-_Rebuilt_by_Marshall_Farthing.jpg) and [cam covers](https://commons.wikimedia.org/wiki/File:Toyota_4A-GZE_Engine_-_Rebuilt_by_Marshall_Farthing.jpg) from Marshall Farthing’s US rebuild, photographed by KnightsSoccer82. The two resized gallery images retain [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The [Japanese donor](https://www.jdmwestcoast.com/products/jdm-4a-gze-1985-1989-toyota-mr2-1-6l-supercharged-engine-first-gen-aw11-lsd-5-speed-mt) shows otherwise hidden surfaces. |
| Transmission, starter and clutch | [Toyota’s repair manual](https://back2thestreet.com/files/1988%20Toyota%20MR2%20Repair%20Manual%20-%20Toyota.pdf) supplies the E51 layout and original six-spring disc. The [Denso starter catalogue](https://images.carid.com/denso/pdf/starting-charging-catalog.pdf#page=580) and [Exedy replacement kit](https://shop.battlegarage-rs.com/products/exedy-oe-1988-1989-toyota-mr2-l4-clutch-kit) supply casting and surface details. The Exedy service disc has a different spring pattern. |

## Rebuild the viewer model

The scripts consume the rigged car from the public site at revision `0e46d921c276f30f577afd4835d78bc7cc1c5629`. The SHA-256 of that input is `4b932012aa36b69152c1acbbde41526c4b96f81e6737b30c605a9658fc9782d7`. The exporter checks this before replacing any assemblies.

Run from the root of the public site checkout. In the model repository, set `tools=scripts/aw11` and point `site` to a checkout of the public site containing the base revision. The Linux build uses CPython 3.10, DejaVu Sans, Liberation Sans and Sans Narrow, and Noto Sans CJK. The label generators use the standard Debian font directories.

```sh
tools=assets/car-detail/aw11
site=.
work=$(mktemp -d)
git -C "$site" show 0e46d921c276f30f577afd4835d78bc7cc1c5629:toyota-mr2-supercharged/toyota_mr2_aw11_sc.glb > "$work/base.glb"
python3.10 -m venv "$work/venv"
"$work/venv/bin/python" -m pip install -r "$tools/requirements.txt"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
"$work/venv/bin/python" "$tools/rebuild.py" "$work/base.glb" "$work/aw11.glb" --rays 192
"$work/venv/bin/python" "$tools/verify.py" "$work/aw11.glb" --decode
```

Use `--rays 16` for a quick preview or add `--reference` to export only the SC12 study. The verifier expects the combined file. It checks both component sets, mounting pivots, ignition leads and support movement. It traces both routes through their ports and checks that only the shared segment crosses the cooler core. With `--decode` it also checks the compressed mesh attributes, bounds and triangle indices. Use the Khronos glTF Validator for general file conformance.

## Render in Blender

The studio uses Blender 5.2.1 and Cycles. Continue in the same shell to create a full-size, packed scene from the exported car. The studio works in metres. The script adds lights, material microtexture and inspection cameras. The interactive viewer uses its own real-time lighting.

```sh
blender -b --factory-startup --python-exit-code 1 --python "$tools/studio.py" -- \
  --model "$work/aw11.glb" --save "$work/aw11-studio.blend" --out "$work/stills" \
  --width 3840 --samples 128 --device OPTIX \
  --views system,bay,overhead,ignition,harness,connector,airpath,meter,compressor,compressorWheel,hot,exhaust,blower-case,bypass,wiring,drive,clutch,rear
```

Use `--device CPU` on a machine without an OptiX device. Add `--cameras references/gallery/cameras.json` from the model repository to include the 34 original camera poses. The file opens with the engine lid raised. To change versions in the Outliner, toggle the viewport and render visibility of **Twincharger conversion** and **Supercharged reference parts** in opposite directions.

## How the parts fit

- Geometry is authored in full-size millimetres. X points forward, Y points left and Z points up. The glTF coordinates are `(X, Z, −Y) / 18`. The studio restores full size using 0.018 metres per glTF unit.
- `rebuild.py` preserves the rig and untouched compressed geometry, bakes contact shading, then embeds the new meshes, labels and air paths. The two glTF scenes contain the complete twincharged car and the displaced reference parts. The viewer mounts those spare meshes on their original pivots. It never needs a second download to switch versions.
- `turbo.py`, `turbo_exhaust.py`, `lubrication.py`, `meter.py` and `twin.py` describe the conversion. `twin.airflow()` exports the sampled centerlines for the two SVG traces. The guide hides while a part is detached.
- `camshafts.py`, `looms.py`, `loom_parts.py`, `battery.py`, `starter.py` and `cooling.py` build the wire runs, boots, plugs, terminals, clips, coolant hardware and their mounting details. `underlid.py` and `surround.py` retain the registered exterior while rebuilding the inner lid and aperture.
- The model is for visual inspection. Hidden clearances, printed markings and internal profiles are estimates. Mechanical assemblies may touch or overlap at interfaces. The separate 1:18 solid print exports retain their own build history.
