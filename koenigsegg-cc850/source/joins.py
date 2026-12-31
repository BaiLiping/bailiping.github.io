"""Scuttle, sills and shut lines shared with the gallery Koenigsegg rig."""
from kit import *
from mathutils.geometry import convex_hull_2d

B, F, A, W, C = (
    "Pivot_Body_Assembly",
    "Pivot_Front_Lid",
    "Pivot_Rear_Clam",
    "Pivot_Active_Wing",
    "Pivot_Interior_Cabin",
)
paint = bpy.data.materials["Body_paint"]
dark = mat("Shadow", "#080a10", 0.1, 0.52)
edge = mat("Seal", "#171b20", 0.1, 0.41)
carbon = mat("Carbon_twill", "#262932", 0.5, 0.32)
chrome = mat("Polished_edge", "#e7e9ef", 0.94, 0.16)
metal = mat("Bright_steel", "#a0a8b6", 0.81, 0.22)
# Body stations. Longitudinal coordinate, central spine, shoulder crest and width.
stations = [
    (-2135, 630, 668, 925),
    (-2120, 661, 700, 932),
    (-2080, 695, 737, 950),
    (-1990, 730, 776, 967),
    (-1770, 773, 816, 1009),
    (-1430, 805, 846, 1029),
    (-1150, 821, 842, 1015),
    (-900, 826, 831, 987),
    (-590, 815, 815, 962),
    (-300, 803, 802, 954),
    (300, 775, 779, 931),
    (820, 755, 762, 942),
    (1060, 737, 757, 974),
    (1300, 716, 751, 991),
    (1510, 684, 714, 990),
    (1690, 624, 646, 982),
    (1840, 556, 568, 970),
    (1970, 489, 494, 956),
    (2050, 436, 451, 937),
    (2100, 396, 416, 912),
    (2115, 368, 388, 900),
]
table = [[(row[0], row[i]) for row in stations] for i in (1, 2, 3)]
from functools import lru_cache


@lru_cache(None)
def dims(x):
    return [interp(k, x) for k in table]


def arch(x):
    d, r = min([(abs(x - XF), RF), (abs(x - XR), RR)])
    a = r + (17 if x < 0 else 32)
    if d < a:
        # The front opening flattens slightly over the crown. The liner,
        # return, paint and joint are all sampled on this same section.
        crown = (14 * (1 - (d / a) ** 2) ** 2) if x > 0 else 0
        return r + sqrt(a * a - d * d) - crown
    if d < a + 22:
        return lerp(r, 126, sqrt((d - a) / 22))
    return 126


def lower(x):
    if x >= 820:
        return 471 + 90 * ease((2115 - x) / 1030)
    if x <= -940:
        return 478 + 66 * ease((-x - 940) / 1110)
    return 130


@lru_cache(None)
def top(x, u, s=1, dy=0):
    c, h, w = dims(x)
    # Dished hood over the radiators and rising front wheel shoulders.
    y = lerp(c, h, ease((u - 0.39) / 0.35))
    y += 11 * (1 - u * u)
    y += (
        bell((x - XF) / 410) * ease((u - 0.67) / 0.28) * 70
        + bell((x - XR) / 410) * ease((u - 0.72) / 0.28) * 17
    )
    y -= 21 * ease((u - 0.76) / 0.19)
    y -= 22 * ease((u - 0.84) / 0.10)
    y -= 32 * ease((u - 0.941) / 0.059) + 12 * ease((u - 0.92) / 0.09)

    z = w * (u - 0.032 * ease((u - 0.80) / 0.20))
    if u > 0.95:
        z = w * (
            0.95
            - 0.032 * ease(0.75)
            + (0.968 - 0.95 + 0.032 * ease(0.75)) * sin((u - 0.95) * pi * 10)
        )
    z += ease((u - 0.68) / 0.31) * (
        28 * bell((x - XF) / 430) + 12 * bell((x - XR) / 440)
    )
    return x, y + dy, s * z


def wall(x, t, s):
    X, Y, Z = top(x, 1, s)
    y = lerp(Y, max(arch(x), lower(x)), t)
    z = abs(Z) + (dims(x)[2] - abs(Z)) * sin(min(1, (Y - y) / 92) * pi / 2)
    return X, y, s * z


def seam_height(x):
    return 241 + 38 * ease((530 - x) / 675) + 8 * bell((x - 520) / 168)


def side(x, t, s):
    X, Y, Z = top(x, 1, s)
    w = dims(x)[2]
    base = seam_height(x)
    y = lerp(Y, base, t / 0.82) if t <= 0.82 else lerp(base, 134, (t - 0.82) / 0.18)
    # Continuous convex crown. Below the slash the surface turns sharply
    # inboard before curling back out into the scalloped lower sill.
    z = abs(Z) + (w - abs(Z)) * (1 - exp(-max(0, Y - y) / 66))
    z += 10 * bell((y - 544) / 165) * bell((x - 172) / 780)
    z -= 44 * ease((432 - y) / 234)
    z -= 30 * ease((205 - y) / 68)
    height = interp(
        [
            (-990, 488),
            (-799, 591),
            (-658, 585),
            (-418, 535),
            (-128, 458),
            (149, 352),
            (410, 251),
            (746, 206),
        ],
        x,
    )
    level = interp(
        [
            (-990, 256),
            (-719, 278),
            (-515, 271),
            (-216, 248),
            (103, 239),
            (409, 233),
            (747, 251),
        ],
        x,
    )
    # Wide, ruled curvature between the shoulder peak and the rolled sill.
    fraction = clip((height - y) / max(10, height - level))
    # The NACA feed is a deep side channel. The profile constrains X/Y
    # at the two lips. Their Z separation is measured in the front-left
    # view, where the rear wall, screen and sill must all remain visible.
    centre = -553 - 0.61 * (y - 281)
    back = ease((x - centre + 55) / 118)
    upper = ease((height - y) / 41)
    depth = 172 * ease((418 - x) / 888)
    turn = 0.285 * upper + 0.715 * fraction**0.91
    z -= depth * turn * ease((y - level + 52) / 67) * back
    z += (
        3.2
        * bell((height - y + 14) / 34)
        * ease((380 - x) / 700)
        * ease((x + 913) / 207)
    )
    # Round the inside of the forward lip. At the other edge of the
    # opening the body flows out to the full width of the quarter panel.
    weight = ease((591 - y) / 115) * ease((y - 225) / 77)
    opening_zone = (
        ease((x + 960) / 184) * ease((-x - 275) / 241) * ease((height + 17 - y) / 78)
    )
    local_z = lerp(
        970 - 14 * ease((385 - y) / 110), 749 + 42 * ease((y - 427) / 130), back
    )
    z = lerp(z, local_z, weight * opening_zone)
    z += 4 * bell((y - 218) / 33) * bell((x + 419) / 595)
    # Keep a faired parent surface for the cut-through brake duct.
    # The duct ramp is built independently between its two rolled edges.
    if x < -869:
        # Match the leading arch return in both height and slope.
        f = ease((-869 - x) / 71)
        end = lower(-940)
        if y >= end:
            limit = abs(wall(-940, clip((Y - y) / (Y - end)), s)[2])
        else:
            d = clip((end - y) / (end - 144))
            limit = abs(wall(-940, 1, s)[2]) - 23 * d * d - 9 * d
        z = lerp(z, limit + dims(x)[2] - dims(-940)[2], f)
    return X, y, s * z


def doorbox(t):
    # The bottom follows a rising sill and two tangent fillets. The
    # non-linear parameter keeps the curve smooth as its tangent goes flat.
    f = t / 0.82
    a = 1 - sqrt(max(0, 1 - f))
    rear = interp(
        [
            (0, -502),
            (0.23, -404),
            (0.43, -310),
            (0.63, -222),
            (0.79, -138),
            (0.896, -58),
            (1, 72),
        ],
        a,
    )
    front = interp(
        [(0, 749), (0.209, 737), (0.5, 689), (0.78, 628), (0.89, 593), (1, 529)], a
    )
    return rear, front


def shoulder_limit(x, u):
    # Shut lines curve in plan toward the base of each window, without the
    # square corner of the earlier ruled patch.
    j = clip((1 - u) / 0.226)
    return lerp(-502, -529, sin(pi * j * 0.5)) if x < 0 else lerp(749, 687, j * j)


def aperture(a):
    # Inclined side cooler. The upper and lower edges taper in opposite
    # directions; the leading edge vanishes into the concave side wall.
    q = sin(a)
    k = cos(a)
    h = q
    z = clip((h + 1) * 0.5)
    mid = interp(
        [(0, -551), (0.10, -575), (0.4, -631), (0.73, -690), (0.90, -728), (1, -749)], z
    )
    x = mid + (88 + 19 * h) * k + 9 * k * k
    return x, 434 + 149 * h


def outer_duct(s):
    # Skin the quarter panel around a real aperture. Mapping the boundary
    # to the inner loop avoids boolean slivers near the shoulder crease.
    boundary = []
    count = 56
    for i in range(4):
        for j in range(count):
            f = j / count
            u, t = [(f, 0), (1, f), (1 - f, 1), (0, 1 - f)][i]
            boundary.append((u, t * 0.82))

    def ring(u, t, f):
        a = atan2((t - 0.41) / 0.41, (u - 0.5) / 0.5)
        x, y = aperture(-a)
        v = 0.82 * (top(x, 1, s)[1] - y) / (top(x, 1, s)[1] - seam_height(x))
        # Interpolate in the panel's parametric space to follow the side return.
        b = lerp(t, v, f)
        c = lerp(u, (x + 940) / (doorbox(v)[0] + 940), f)
        return side(lerp(-940, doorbox(b)[0], c), b, s)

    rows = [[ring(u, t, f) for u, t in boundary + boundary[:1]] for f in vals(0, 1, 47)]
    surround = grid(B, "Intake_Surround", paint, rows, s < 0)
    rim = rows[-1]

    def throat(q, t):
        x, y, z = q
        # The cooler is transverse. The old Z-constant screen was
        # edge-on from the forward quarter and hid behind the intake.
        yy = 432 + 0.92 * (y - 432)
        zz = 849 + 0.92 * (abs(z) - 849)
        xx = -766 - 0.35 * (yy - 432) + 0.13 * (zz - 849)
        return (lerp(x, xx, t), lerp(y, yy, t), s * lerp(abs(z), zz, t))

    grid(
        B,
        "Intake_Return",
        mat("Intake_shadow", "#171b1e", 0.27, 0.45),
        [[throat(q, t) for q in rim] for t in (0, 0.025, 0.11, 0.44, 0.81, 1)],
        s < 0,
    )
    tube(B, "Quarter_Intake_Bead", paint, rim[:-1], 2.45, 10, True)
    inner = [throat(q, 1) for q in rim]
    grid(B, "Side_Intake", dark, [[q, (-766, 432, 849 * s)] for q in inner])

    # Clip each fin to the true inner rim by intersecting the YZ loop.
    def fin(x, y, z):
        return (-766 - 0.35 * (y - 432) + 0.13 * (z - 849) + x, y, s * z)

    core = mat("Heat exchanger foil", "#53575b", 0.48, 0.43)
    for j in range(32):
        z = 769 + j * 5.25
        ys = []
        for a, b in zip(inner, inner[1:]):
            if min(abs(a[2]), abs(b[2])) <= z < max(abs(a[2]), abs(b[2])):
                ys.append(lerp(a[1], b[1], (z - abs(a[2])) / (abs(b[2]) - abs(a[2]))))
        if len(ys) >= 2 and max(ys) - min(ys) > 12:
            low, high = min(ys) + 4, max(ys) - 4
            grid(
                B,
                "Intake_Fins__",
                core,
                [
                    [
                        fin(x, y, z + dz)
                        for x, dz in (
                            (0.1, -0.82),
                            (3.8, -0.72),
                            (4, 0.72),
                            (0.1, 0.82),
                        )
                    ]
                    for y in (low, high)
                ],
                s > 0,
            )
    for j in range(7):
        y = 333 + 29 * j
        line(B, "Intake_Grille__", edge, lambda z: fin(5, y, z), [777, 918], 1.2)

    def quarter_join(x):
        y = lerp(478, 481, (x + 940) / 211)
        a, b, z = side(
            x, 0.82 * (top(x, 1, s)[1] - y) / (top(x, 1, s)[1] - seam_height(x)), s
        )
        return a, b, z + s * 2

    line(B, "Quarter_Shutline", edge, quarter_join, vals(-940, -757, 36), 1.48)
    return surround


def wind(u, t, s):
    # Match the wraparound glass and the leading edge of the roof to a
    # single curved header. The corners roll inboard over the A pillars.
    z = u * 513
    leading = 622 - 98 * u * u - 170 * u**5 - 104 * u**14
    sill = 1279 - 678 * (1 - sqrt(1 - 0.998 * u * u)) - 143 * u**2
    # The central bay under the carbon wiper cowl projects beyond
    # the long arc at the base of the windscreen.
    sill += 54 * ease((0.245 - u) / 0.153)
    x = lerp(sill, leading, t)
    h = 1017 + 16 * (1 - u * u)
    y = lerp(717 + 27 * u * u + 35 * u**4, h, t) + 10 * sin(pi * t)
    return x, y, s * lerp(756 * u, z, t)


# Clip actual voids for the optics, brake cooling and hood inlets. Only
# polygons which touch the feature are subdivided. The convex cutter extends
# through the sheet along the selected axis, leaving the nearby curves intact.
def opening(ob, outline, axes=(0, 1)):
    parent = ob.parent.name

    def uv(p):
        return Vector((p[axes[0]], p[axes[1]]))

    pts = [uv(v(p) - origins[parent]) for p in outline]
    hull = [pts[i] for i in convex_hull_2d(pts)]
    center = sum(hull, Vector((0, 0))) / len(hull)
    lo = [min(q[i] for q in hull) for i in (0, 1)]
    hi = [max(q[i] for q in hull) for i in (0, 1)]
    planes = []
    for a, b in zip(hull, hull[1:] + hull[:1]):
        d = (b - a).normalized()
        n = Vector((d.y, -d.x))
        if (center - a).dot(n) < 0:
            n.negate()
        planes.append((a, n))
    old = ob.data
    coords = [vert.co.copy() for vert in old.vertices]
    tex = [uv(p) for p in coords]
    faces = []

    def add(ids):
        if len(set(ids)) >= 3:
            faces.append(ids)

    cut = False
    for polygon in old.polygons:
        face = list(polygon.vertices)
        if any(
            min(tex[k][i] for k in face) > hi[i] or max(tex[k][i] for k in face) < lo[i]
            for i in range(2)
        ):
            add(face)
            continue
        if any(all((tex[k] - a).dot(n) < 0 for k in face) for a, n in planes):
            add(face)
            continue
        cut = True
        for a, n in planes:
            outer = []
            inner = []
            for j, k in zip(face[-1:] + face[:-1], face):
                p, q = (tex[j] - a).dot(n), (tex[k] - a).dot(n)
                if (p >= 0) != (q >= 0):
                    f = p / (p - q)
                    if f < 1e-5:
                        i = j
                    elif f > 1 - 1e-5:
                        i = k
                    else:
                        i = len(coords)
                        coords.append(coords[j].lerp(coords[k], f))
                        tex.append(uv(coords[-1]))
                    inner.append(i)
                    outer.append(i)
                (inner if q >= 0 else outer).append(k)
            add(list(dict.fromkeys(outer)))
            face = list(dict.fromkeys(inner))
            if len(face) < 3:
                break
    if not cut:
        return
    new = bpy.data.meshes.new(old.name + "_cut")
    new.from_pydata(coords, [], faces)
    # Weld the shared aperture boundary before regenerating smooth normals.
    bm = bmesh.new()
    bm.from_mesh(new)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=0.000003)
    bmesh.ops.delete(
        bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS"
    )
    bm.to_mesh(new)
    bm.free()
    new.materials.append(old.materials[0])
    new.shade_smooth()
    ob.data = new
    bpy.data.meshes.remove(old)


def skin(p, n, m, contours, smooth=True):
    return grid(p, n, m, [q + [q[0]] for q in contours], smooth=smooth)


def shield(mapper, p, n, k):
    # Rounded shield on the nose and ahead of the doors. The bright and
    # shaded facets form staggered lozenges meeting along the centre ridge.
    def q(u, v, d):
        return mapper(u * k, v * k, d * k)

    half = [
        (0, 31),
        (22, 24),
        (26, 22),
        (26, 18),
        (25, 9),
        (22, 0),
        (19, -6),
        (13, -14),
        (5, -22),
        (0, -26),
    ]
    contour = half[:-1] + [(-u, v) for u, v in half[:0:-1]]

    def face(r, d):
        return [q(u * r, v * r, d) for u, v in contour]

    skin(
        p,
        n + "_Rim__",
        edge,
        [
            face(r, d)
            for r, d in [
                (1.02, 0),
                (1.02, 2.7),
                (0.98, 3.8),
                (0.91, 4),
                (0.89, 3.1),
                (0.66, 3.1),
                (0.001, 3.1),
            ]
        ],
    )
    skin(p, n + "_Edge__", chrome, [face(0.96, 4), face(0.923, 4.2)])
    for i in range(5):
        h = 19 - 8 * i
        w = (19, 20, 19, 15, 10)[i]
        for s in (-1, 1):
            for j in range(3):
                u0 = w * j / 3
                u1 = w * (j + 1) / 3

                def tile(u, d):
                    return q(s * u, h + 0.38 * (u - 10) + d, 3.8)

                vs = [
                    tile(u0, 0),
                    tile(u1, 0),
                    tile(u1, -6.8),
                    tile(u0, -6.8),
                    q(
                        s * (u1 + u0) * 0.5,
                        h + 0.38 * ((u1 + u0) * 0.5 - 10) - 3.4,
                        5.9,
                    ),
                ]
                for b, m in enumerate([metal, edge, chrome, carbon]):
                    mesh(p, n + "_Lozenge__", m, vs, [(b, (b + 1) % 4, 4)])


def typeface(parent, name, material, word, size, place, bold=0.035, slant=0.08):
    """Make raised lettering with the Blender built-in outline font."""
    font = bpy.data.curves.new("inscription", "FONT")
    font.body = word
    font.align_x = "CENTER"
    font.align_y = "CENTER"
    font.size = size * 1.35
    font.shear = slant
    font.offset = bold * size
    font.extrude = 0.18
    font.resolution_u = 4
    o = bpy.data.objects.new("temporary", font)
    bpy.context.collection.objects.link(o)
    bpy.context.view_layer.update()
    shape = o.to_mesh()
    obj = mesh(
        parent,
        name,
        material,
        [place(*q.co) for q in shape.vertices],
        [list(f.vertices) for f in shape.polygons],
    )
    o.to_mesh_clear()
    bpy.data.objects.remove(o, do_unlink=True)
    return obj
