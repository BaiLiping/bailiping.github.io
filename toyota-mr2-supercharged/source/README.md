# AW11 wheels and exterior trim

The [1988 Supercharged listing](https://bringatrailer.com/listing/1988-toyota-mr2-supercharged-31/) documents the US-market Super Red car with 14-inch teardrop alloys. The [wheel close-up](https://bringatrailer.com/wp-content/uploads/2021/05/1620610031427da6BaTMR2-23-scaled.jpg) shows the shoulder cuts, checker marks, sidewall lettering, four wheel nuts, rim finish, amber marker and black seal where the skirt rises behind the wheel.

[rolling.py](rolling.py) builds the four 185/60 R14 tires in hub coordinates. The sidewall artwork and embossed normals are generated from the visible lettering and circumferential bands. The shoulder cuts use a repeating variable pitch. Their count and section are estimates. The machined aluminum shader follows the wheel centre in the viewer. Small parts on the body include the splash shields, liner retainers, side skirt seals and amber reflector cells.

Run the following commands at the root of a site checkout. Use Python with NumPy, SciPy, Pillow and DracoPy 2.2. The exact lettering uses Arial Bold and Arial Bold Italic from macOS. DejaVu Sans Bold is the fallback. The rigged input is the shaded assembly prior to this pass.

```sh
git show bcaa8fee9:toyota-mr2-supercharged/toyota_mr2_aw11_sc.glb > shaded.glb
python3 toyota-mr2-supercharged/source/rolling.py shaded.glb aw11.glb
```

Keep the shared [mesh writer](../../assets/car-detail/american-cabin/mesh.py) and [tangent-frame helper](../../porsche-911-gt3/source/tangent_mesh.py) with this script. The output preserves the four spin pivots, steering assemblies, opening panels and both engine configurations. For surface inspection, import the GLB in Blender and use 18 mm per scene unit. The viewer adds the final brushed aluminum reflections and pinstripe depth adjustment.
