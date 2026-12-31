"""Run in Blender with the delivered CC850.blend open.

Measure the assembled loom centre lines from actual uncompressed sweep geometry.
This checks branch terminations, not electrical continuity or physical clearances.
"""
import bpy
import math
import json
import re
from mathutils import Vector
from mathutils.geometry import intersect_point_line

bpy.context.view_layer.update()


def meshes(name):
    expr = re.compile(re.escape(name) + r"(?:\.\d+)?$")
    return [
        ob for ob in bpy.data.objects if ob.type == "MESH" and expr.fullmatch(ob.name)
    ]


def spine(o, sides):
    verts = o.data.vertices
    assert len(verts) % sides == 0
    return [
        sum((o.matrix_world @ q.co for q in verts[i : i + sides]), Vector())
        * (1000 / sides)
        for i in range(0, len(verts), sides)
    ]


def distance(point, route):
    value = math.inf
    for a, b in zip(route, route[1:]):
        if (a - b).length < 0.0001:
            continue
        aligned, k = intersect_point_line(point, a, b)
        value = min(value, (point - a.lerp(b, min(1, max(0, k)))).length)
    return value


def examine(name, drop, main, sides, count):
    trunks = [spine(o, sides) for o in meshes(main)]
    assert len(trunks) == 2
    measured = {}
    for o in meshes(drop):
        end = spine(o, 16 if drop == "Ignition_Accessory_Loom" else 12)[-1]
        closest = min(distance(end, trunk) for trunk in trunks)
        assert closest < 0.005, (o.name, closest)
        measured[o.name] = round(closest, 6)
    assert len(measured) == count, (name, len(measured))
    return measured


result = {
    "coil_branch_errors_mm": examine("coil", "Ignition_Drop", "Ignition_Loom", 16, 8),
    "injector_branch_errors_mm": examine(
        "injector", "Injector_Lead", "Injector_Loom", 12, 8
    ),
    "accessory_branch_errors_mm": examine(
        "accessory", "Ignition_Accessory_Loom", "Ignition_Loom", 16, 1
    ),
}
result["mesh_counts"] = {
    pivot: sum(
        ob.type == "MESH" and ob.parent and ob.parent.name == pivot
        for ob in bpy.data.objects
        if ob.type == "MESH" and ob.parent
    )
    for pivot in ("Pivot_V8_Engine", "Pivot_Drivetrain_Chassis")
}
result["engine_triangles"] = sum(
    len(ob.data.loop_triangles)
    for ob in bpy.data.objects
    if ob.type == "MESH" and ob.parent and ob.parent.name == "Pivot_V8_Engine"
)
assert len(meshes("V8_Intake_Crown")) == 1
assert not any(
    meshes(name)
    for name in ["V8_Intake_roof_duct", "V8_Intake_bridge", "V8_Intake_airboxes"]
)
print(json.dumps(result, indent=2))
with open("engine-check.json", "w") as f:
    json.dump(result, f, indent=2)
    f.write("\n")
