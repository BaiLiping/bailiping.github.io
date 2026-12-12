"""Build a scene from the shipped model and measured comparison cameras.

Run in background Blender with the glTF importer enabled. The cameras
use the original image rectangles, including principal-point shifts.
"""
import json, sys, bpy, mathutils, hashlib
from pathlib import Path

src, dst = map(Path, sys.argv[sys.argv.index("--") + 1 :])
settings = json.loads(Path(__file__).with_name("cameras.json").read_text())
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.unit_settings.system = "METRIC"
assert bpy.ops.import_scene.gltf(filepath=str(src.resolve())) == {"FINISHED"}
scale = settings["meters_per_unit"]
for obj in list(bpy.data.objects):
    if not obj.parent:
        obj.location *= scale
        obj.scale *= scale
bpy.context.view_layer.update()
cams = bpy.data.collections.new("Photo comparison cameras")
sc.collection.children.link(cams)
B = mathutils.Matrix.Rotation(1.5707963267948966, 4, "X")
for i, c in enumerate(settings["poses"]):
    camera = bpy.data.cameras.new(c["id"])
    obj = bpy.data.objects.new(c["id"], camera)
    cams.objects.link(obj)
    obj["credit"] = c["credit"]
    obj["reference_width"] = c["width"]
    obj["reference_height"] = c["height"]
    obj["reference_source"] = c["source"]
    obj["frame_index"] = i
    camera.display_size = 0.08
    camera.clip_start = 0.01
    camera.clip_end = 300
    camera.type = "PERSP"
    camera.sensor_fit = "HORIZONTAL"
    camera.sensor_width = 36
    camera.lens = 36 * c["fx"]
    camera.shift_x = 0.5 - c["cx"]
    camera.shift_y = (c["cy"] - 0.5) * c["height"] / c["width"]
    obj.matrix_world = (
        B @ mathutils.Matrix([c["matrix"][j : j + 4] for j in range(0, 16, 4)]).transposed()
    )
    obj.location *= scale
    if i == 0:
        sc.camera = obj
        sc.render.resolution_x = c["width"]
        sc.render.resolution_y = c["height"]
        sc.render.resolution_percentage = 100
sc["glb_sha256"] = hashlib.sha256(src.read_bytes()).hexdigest()
sc[
    "notes"
] = "The reference cameras store photo framing. Viewer-only isolation, panel opening, overlays and lighting are independent of these cameras."
bpy.ops.file.pack_all()
bpy.ops.object.select_all(action="DESELECT")
bpy.context.view_layer.update()
for ob in bpy.data.objects:
    if ob.type == "EMPTY":
        ob.empty_display_size = 0.035 / scale
assert len(cams.objects) == len(settings["poses"])
assert len(bpy.data.meshes) > 100
print("Scene", src, len(bpy.data.meshes), "meshes", len(cams.objects), "cameras", sc["glb_sha256"])
bpy.ops.wm.save_as_mainfile(filepath=str(dst.resolve()), compress=True)
