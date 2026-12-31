import bpy, json, os
from mathutils import Vector

bpy.context.view_layer.update()
objects = [o for o in bpy.data.objects if o.type == "MESH"]


def limits(ignore):
    a = []
    for o in objects:
        if o.name.startswith(ignore):
            continue
        for q in o.bound_box:
            x, y, z = o.matrix_world @ Vector(q)
            a.append((x * 1000, z * 1000, -y * 1000))
    return [
        (round(min(v), 3), round(max(v), 3), round(max(v) - min(v), 3)) for v in zip(*a)
    ]


result = dict(
    bounds=limits("None_"),
    body=limits("Mirror_"),
    wheelbase=round(
        1000
        * (
            bpy.data.objects["Pivot_Corner_FL"].location.x
            - bpy.data.objects["Pivot_Corner_RL"].location.x
        ),
        3,
    ),
    meshes=len(objects),
    pivots=[o.name for o in bpy.data.objects if o.name.startswith("Pivot_")],
)
json.dump(result, open("dimensions.json", "w"), indent=2)
print(result)
