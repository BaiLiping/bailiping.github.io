"""CC850 master. Work in real mm in the viewer's right-handed coordinate system."""
import bpy, math, bmesh
from math import *
from mathutils import Vector, Euler

XF, XR, ZF, ZR, RF, RR = 1300, -1400, 850, 846, 350, 367
origins = {}


def v(xyz):
    x, y, z = xyz
    return Vector((x, -z, y)) * 0.001


def mat(name, hexcolor, metal=0, rough=0.4, alpha=1, glow=0):
    if bpy.data.materials.get(name):
        return bpy.data.materials[name]
    m = bpy.data.materials.new(name)
    b = m.node_tree.nodes.get("Principled BSDF") if m.node_tree else None
    if not b:
        m.use_nodes = True
        b = m.node_tree.nodes.get("Principled BSDF")
    col = tuple(
        (a / 255 / 12.92 if a <= 10 else ((a / 255 + 0.055) / 1.055) ** 2.4)
        for a in bytes.fromhex(hexcolor.strip("#"))
    ) + (1.0,)
    m.diffuse_color = col
    b.inputs["Base Color"].default_value = col
    b.inputs["Metallic"].default_value = metal
    b.inputs["Roughness"].default_value = rough
    painted = name.startswith("Body_paint")
    if painted or name.startswith(("Carbon_twill", "Carbon inlet", "Glazing")):
        b.inputs["Coat Weight"].default_value = 0.65 if painted else 0.35
        b.inputs["Coat Roughness"].default_value = 0.115 if painted else 0.18
    if glow:
        b.inputs["Emission Color"].default_value = col
        b.inputs["Emission Strength"].default_value = glow
    if alpha < 1:
        m.surface_render_method = "BLENDED"
        b.inputs["Alpha"].default_value = alpha
    m.use_backface_culling = False
    return m


def mesh(p, n, m, verts, faces, smooth=False):
    data = bpy.data.meshes.new(n)
    data.from_pydata([v(q) - origins[p] for q in verts], [], list(faces))
    data.materials.append(m)
    if smooth:
        data.shade_smooth()
    obj = bpy.data.objects.new(n, data)
    bpy.context.collection.objects.link(obj)
    obj.parent = bpy.data.objects[p]
    return obj


def box(p, n, m, center, size, bevel=0, rot=(0, 0, 0)):
    R = Euler(rot).to_matrix()
    vs = [
        R @ Vector((i * size[0] / 2, j * size[1] / 2, k * size[2] / 2)) + Vector(center)
        for k in (-1, 1)
        for i, j in [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    ]
    obj = mesh(
        p,
        n,
        m,
        vs,
        [(3, 2, 1, 0), (4, 5, 6, 7)]
        + [(i, (i + 1) % 4, (i + 1) % 4 + 4, i + 4) for i in range(4)],
    )
    if bevel:
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bmesh.ops.bevel(
            bm,
            geom=list(bm.edges) + list(bm.verts),
            offset=min(bevel, min(size) * 0.495) * 0.001,
            segments=3,
            affect="EDGES",
            clamp_overlap=True,
        )
        for f in bm.faces:
            f.smooth = len(f.verts) < 4 or f.calc_area() < bevel**2 * 0.000003
        bm.to_mesh(obj.data)
        bm.free()
    return obj


def sweep(p, n, m, pts, seg, closed=False, caps=True):
    h = len(pts)
    fs = [
        (
            i * seg + j,
            i * seg + (j + 1) % seg,
            ((i + 1) % h) * seg + (j + 1) % seg,
            ((i + 1) % h) * seg + j,
        )
        for i in range(h if closed else h - 1)
        for j in range(seg)
    ]
    if caps and not closed:
        fs += [list(reversed(range(seg))), list(range((h - 1) * seg, h * seg))]
    obj = mesh(p, n, m, [q for row in pts for q in row], fs, True)
    if caps and not closed:
        for i in [-2, -1]:
            obj.data.polygons[i].use_smooth = False
    return obj


def tube(p, n, m, points, r, seg=8, closed=False):
    ps = list(map(Vector, points))
    if closed and (ps[0] - ps[-1]).length < 1e-5:
        ps.pop()
    vs = []
    u = None
    for i, c in enumerate(ps):
        a = (
            (ps[(i + 1) % len(ps)] - c).normalized()
            if i < len(ps) - 1 or closed
            else Vector()
        )
        b = (c - ps[i - 1]).normalized() if i or closed else Vector()
        d = (a + b).normalized()
        if not d.length:
            d = Vector((0, 0, 1))
        if u is None or abs(d.dot(u)) > 0.999:
            u = d.orthogonal().normalized()
        t = d.cross(u).normalized()
        u = t.cross(d).normalized()
        rad = r[i] if isinstance(r, (list, tuple)) else r
        vs.append(
            [
                c + rad * (u * cos(tau * j / seg) + t * sin(tau * j / seg))
                for j in range(seg)
            ]
        )
    return sweep(p, n, m, vs, seg, closed)


def cyl(p, n, m, a, b, r, seg=24, r2=None):
    return tube(p, n, m, [a, b], [r, r if r2 is None else r2], seg)


def ball(p, n, m, center, radii, seg=16, rings=10):
    x, y, z = center
    a, b, c = radii
    return sweep(
        p,
        n,
        m,
        [
            [
                (
                    x + a * cos(t) * cos(tau * j / seg),
                    y + b * cos(t) * sin(tau * j / seg),
                    z + c * sin(t),
                )
                for j in range(seg)
            ]
            for t in [(i / rings - 0.5) * 3.14 for i in range(rings + 1)]
        ],
        seg,
    )


def torus(p, n, m, center, R, r, axis="z", seg=48, sides=8):
    d = Vector(
        {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}[axis]
        if isinstance(axis, str)
        else axis
    ).normalized()
    u = d.orthogonal().normalized()
    w = d.cross(u)
    return tube(
        p,
        n,
        m,
        [
            Vector(center) + R * (cos(tau * j / seg) * u + sin(tau * j / seg) * w)
            for j in range(seg)
        ],
        r,
        sides,
        True,
    )


def lerp(a, b, t):
    return a + (b - a) * t


def clip(t):
    return min(1, max(0, t))


def ease(t):
    return clip(t) ** 2 * (3 - 2 * clip(t))


def bell(t):
    return exp(-t * t)


def vals(a, b, n):
    return [lerp(a, b, i / n) for i in range(n + 1)]


def interp(k, x):
    if x <= k[0][0]:
        return k[0][1]
    for i in range(1, len(k)):
        if x <= k[i][0]:
            (x0, y0), (x1, y1) = k[i - 1 : i + 1]
            a, b = k[max(0, i - 2)], k[min(len(k) - 1, i + 1)]
            d = x1 - x0
            t = (x - x0) / d
            return lerp(y0, y1, ease(t)) + t * (1 - t) * d * (
                (1 - t) * (y1 - a[1]) / (x1 - a[0]) - t * (b[1] - y0) / (b[0] - x0)
            )
    return k[-1][1]


def grid(p, n, m, rows, rev=False, smooth=True):
    nx, ny = len(rows), len(rows[0])
    fs = [
        (k, k + ny, k + ny + 1, k + 1)
        for i in range(nx - 1)
        for j in range(ny - 1)
        for k in [i * ny + j]
    ]
    return mesh(p, n, m, sum(rows, []), [f[::-1] for f in fs] if rev else fs, smooth)


def patch(p, n, m, fn, uu, vv, rev=False):
    return grid(p, n, m, [[fn(u, t) for t in vv] for u in uu], rev)


def line(p, n, m, fn, uu, r=2):
    return tube(p, n, m, [fn(u) for u in uu], r)


def loop2(x, y, w, h, expn=0.52, steps=48):
    def f(a):
        return copysign(abs(a) ** expn, a)

    return [
        (x + w * f(cos(tau * i / steps)), y + h * f(sin(tau * i / steps)))
        for i in range(steps)
    ]


def inset(p, n, m, outline, mapper, depth=0, lip=0, trim=None, rev=False):
    # Drape concentric loops over a panel to follow its curvature.
    x = sum(a for a, b in outline) / len(outline)
    y = sum(b for a, b in outline) / len(outline)

    def contour(t, d):
        return [
            mapper(lerp(x, a, t), lerp(y, b, t), d) for a, b in outline + [outline[0]]
        ]

    grid(
        p,
        n,
        m,
        [contour(i, depth) for i in [0.001, 0.24, 0.46, 0.66, 0.82, 0.92, 1]],
        rev,
    )
    if lip:
        tube(p, n + "_Rim", trim or m, contour(1, depth)[:-1], lip, 8, True)


def slab(p, n, m, pts, delta):
    l = len(pts)
    fs = [list(range(l))[::-1], list(range(l, l * 2))] + [
        (i, (i + 1) % l, (i + 1) % l + l, i + l) for i in range(l)
    ]
    return mesh(p, n, m, pts + [Vector(q) + Vector(delta) for q in pts], fs)
