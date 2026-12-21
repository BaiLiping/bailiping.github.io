"""Sample the uncompressed gear train and independently moving pieces in Blender."""
from pathlib import Path
import sys, math
from math import *

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gearbox as g
from kit import *
from mathutils.bvhtree import BVHTree as BVH
from mathutils import Matrix

rig()
g.build()
objects = [ob for ob in bpy.data.objects if ob.type == "MESH" and ob.name.startswith("LST_")]
bpy.context.view_layer.update()


def tree(ob, angle=0):
    axis = "Z" if ob.name.startswith("LST_Differential_") else "X"
    R = Matrix.Rotation(angle, 3, "Y" if axis == "Z" else "X")
    if axis == "Z":
        R = Matrix.Rotation(-angle, 3, "Y")
    return BVH.FromPolygons(
        [R @ q.co + ob.location for q in ob.data.vertices],
        [q.vertices[:] for q in ob.data.polygons],
    )


def find(prefix):
    return next(o for o in objects if o.name.startswith("LST_" + prefix))


def inspect(a, b, n, m, steps=32):
    total = 0
    for i in range(steps):
        t = tau * i / steps
        contacts = tree(a, t / n).overlap(tree(b, -t / m))
        total += len(contacts)
    assert total == 0, (a.name, b.name, total)
    print("MESHING", a.name, b.name, total, flush=True)


inspect(find("Final_Pinion"), find("Differential_Crown"), 20, 69)
for label, *_ in g.pairs:
    gears = g.wheels(label)
    for a, b in zip(gears, gears[1:]):
        inspect(
            find(label + "_" + a[1] + "_Helical"), find(label + "_" + b[1] + "_Helical"), a[2], b[2]
        )
from collections import defaultdict

groups = defaultdict(list)
for ob in objects:
    n = ob.name[4:].split("_")
    name = n[0] if not n[0][0].isdigit() else "_".join(n[:2])
    groups[name].append(ob)


def angular_rates(i):
    first = "1D" if i == 9 else "1" + "ABC"[i % 3]
    second = "2A" if i == 9 else "2" + "ABC"[i // 3]
    T = {label: n / m for label, x, n, m, *_ in g.pairs}
    J = (1 if i == 9 else -1) * T[first]
    O = -J * T[second]
    rates = dict(Input=1, Intermediate=J, Output=O, Final=O, Differential=-O * 20 / 69)
    for k in ("1A", "1B", "1C", "2A", "2B", "2C"):
        if k in ("2A", "2B"):
            a, b = J, -J * T[k]
        else:
            b = O if k == "2C" else J
            a = -b / T[k]
        rates[k + "_Drive"] = a
        rates[k + "_Driven"] = b
    return dict(rates, **{"1D_Drive": 1, "1D_Idler": -26 / 21, "1D_Driven": 26 / 39})


fixed = {
    o: tree(o)
    for name, obs in groups.items()
    if name in ("Case", "Bearing", "Reverse")
    for o in obs
}
errors = 0
for i in range(10):
    rates = angular_rates(i)
    for t in (0.0367, 0.2753, 1.1631):
        moving = [
            (tree(o, t * rates[name]), o, rates[name])
            for name, obs in groups.items()
            if name in rates
            for o in obs
        ]
        for j, (b, o, w) in enumerate(moving):
            for other, geom in fixed.items():
                score = b.overlap(geom)
                if score:
                    print("FIXED CONTACT", i, t, o.name, other.name, len(score), flush=True)
                    errors += 1
            for b2, o2, w2 in moving[:j]:
                if abs(w - w2) < 1e-8:
                    continue
                score = b.overlap(b2)
                if score:
                    print("CONTACT", i, t, o.name, o2.name, len(score), flush=True)
                    errors += 1
    print(
        "Gear",
        i + 1 if i < 9 else "R",
        "passed 3 rotation steps" if not errors else "check",
        flush=True,
    )
print("Contact count", errors)

assert errors == 0, "Moving components intersected"
