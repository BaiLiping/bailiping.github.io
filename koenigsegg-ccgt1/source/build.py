"""Run blender -b -t 8 --python build.py from the source directory."""
import os, sys, collections, json
from pathlib import Path

src = Path(__file__).resolve().parent
sys.path.insert(0, str(src))
from kit import *

rig()
for name in ["exterior", "cabin", "mechanical"]:
    if (src / (name + ".py")).exists() and (name == "exterior" or "shell" not in sys.argv):
        __import__(name).build()
# Combine repeated geometry, keeping separate groups for interactive parts.
groups = collections.defaultdict(list)
for o in bpy.data.objects:
    if o.type == "MESH" and "__" in o.name:
        groups[o.parent.name, o.name.split("__")[0], o.data.materials[0]].append(o)
remove = []
for (p, name, m), objs in groups.items():
    if len(objs) == 1:
        objs[0].name = name
        continue
    verts = []
    fs = []
    smooth = []
    for o in objs:
        offset = len(verts)
        verts.extend(o.matrix_basis @ vertex.co for vertex in o.data.vertices)
        for face in o.data.polygons:
            fs.append([i + offset for i in face.vertices])
            smooth.append(face.use_smooth)
        remove.append(o)
    data = bpy.data.meshes.new(name)
    data.from_pydata(verts, [], fs)
    data.materials.append(m)
    data.polygons.foreach_set("use_smooth", smooth)
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    obj.parent = bpy.data.objects[p]
bpy.data.batch_remove(ids=remove)
bpy.data.orphans_purge(do_recursive=True)
bpy.context.view_layer.update()
for a in bpy.context.screen.areas:
    if a.type == "VIEW_3D":
        a.spaces.active.region_3d.view_distance = 6.6
        a.spaces.active.region_3d.view_location = (0, 0, 0.6)
        a.spaces.active.shading.color_type = "MATERIAL"
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=str(src / "CCGT1.blend"), compress=True)
for o in bpy.data.objects:
    o.location *= 1000 / 18
    if o.type == "MESH":
        o.data.transform(__import__("mathutils").Matrix.Scale(1000 / 18, 4))
bpy.context.view_layer.update()
print(
    "Parts",
    len(bpy.data.objects),
    "Triangles",
    sum(len(o.data.loop_triangles) for o in bpy.data.objects if o.type == "MESH"),
)
bpy.ops.export_scene.gltf(
    filepath=str(src / "ccgt1.glb"),
    export_format="GLB",
    export_draco_mesh_compression_enable=True,
    export_draco_mesh_compression_level=6,
    export_draco_position_quantization=15,
    export_draco_normal_quantization=12,
    export_yup=True,
    export_extras=False,
)
