"""CCGT1 front clam and nose details.

Reference images o13, p00, p06, o00 and p14. Distances are real millimetres,
in the same X-forward, Y-up, Z-right frame as exterior.py.
"""
from exterior import *
from mathutils.geometry import convex_hull_2d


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
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bm.to_mesh(new)
    bm.free()
    new.materials.append(old.materials[0])
    new.shade_smooth()
    ob.data = new
    bpy.data.meshes.remove(old)


def skin(p, n, m, contours, smooth=True):
    return grid(p, n, m, [q + [q[0]] for q in contours], smooth=smooth)


def headlight(s, fender):
    housing = mat("Headlamp graphite", "#151e27", 0.47, 0.31)
    internal = mat("Optic cavity", "#040812", 0.22, 0.35)
    crystal = mat("Projector crystal", "#182e46", 0.67, 0.09)
    blue = mat("Projector coating", "#618ea8", 0.8, 0.12)
    edgeglass = mat("Light pipe edges", "#9acde8", 0.22, 0.19, 1, 0.28)
    drl = mat("Daylight LED", "#ecfaff", 0.03, 0.22, 1, 6.6)

    # The lower rim, rolled outer corner, and much flatter upper edge were
    # recovered from the front and high-front frames in world X/Z. Sampling
    # the actual fender here keeps the return seated on the sculpted panel.
    from mathutils.bvhtree import BVHTree

    data = fender.data
    surface = BVHTree.FromPolygons(
        [vert.co for vert in data.vertices], [p.vertices[:] for p in data.polygons]
    )

    def drape(x, z, d):
        ray = Vector((x * 0.001, -z * s * 0.001, 1.3)) - origins[F]
        pt = surface.ray_cast(ray, Vector((0, 0, -1)), 1.0)[0]
        if pt is None:
            raise ValueError(f"Headlamp off front panel: {x:.1f}, {z:.1f}")
        y = (pt + origins[F]).z * 1000
        return Vector((x + 0.48 * d, y + 0.88 * d, s * z))

    # Each curve enters and leaves tangent to the next. The inboard tip
    # is intentionally tighter than the shoulder above the last projector.
    controls = [
        ((1996, 502), (2011, 501), (2001, 528), (1984, 557)),
        ((1984, 557), (1949, 628), (1897, 749), (1856, 810)),
        ((1856, 810), (1836, 840), (1804, 858), (1761, 874)),
        ((1761, 874), (1734, 884), (1728, 873), (1735, 847)),
        ((1735, 847), (1757, 760), (1816, 616), (1868, 563)),
        ((1868, 563), (1897, 534), (1949, 509), (1996, 502)),
    ]
    curve = []
    for a, b, c, e in controls:
        for t in vals(0, 1, 16)[:-1]:
            f = 1 - t
            x, z = (
                Vector(a) * f**3
                + Vector(b) * (3 * f * f * t)
                + Vector(c) * (3 * f * t * t)
                + Vector(e) * t**3
            )
            curve.append((x, z))

    def ring(scale, d):
        return [drape(lerp(1869, x, scale) - 11, lerp(688, z, scale), d) for x, z in curve]

    def head(z, v, d=0):
        x = 1857 - 0.467 * (z - 680) + 0.735 * v
        return drape(x, z, d)

    opening(fender, ring(1, 0))
    # Recess, exterior rolled edge and the clear protective cover. Leave
    # a painted return attached to the clam when the headlamp is removed.
    skin(
        F,
        "Optic_Aperture__",
        paint,
        [
            ring(k, d)
            for k, d in [
                (1.014, 0.18),
                (1.005, 0.9),
                (0.993, -1),
                (0.99, -7),
                (0.965, -20),
                (0.957, -44),
            ]
        ],
    )
    skin(
        F,
        "Headlamp_Sealing_Bead__",
        edge,
        [ring(k, d) for k, d in [(1.013, 1.3), (1.001, 2), (0.987, 1.2), (0.983, -5)]],
    )
    skin(
        F,
        "Headlamp_Blackout__",
        internal,
        [ring(k, d) for k, d in [(0.99, 1), (0.97, 1.5), (0.943, -2), (0.92, -19), (0.9, -29)]],
    )
    skin(
        F,
        "Headlamp_Housing__",
        housing,
        [
            ring(k, d)
            for k, d in [
                (0.975, -3),
                (0.961, -29),
                (0.88, -50),
                (0.75, -57),
                (0.54, -60),
                (0.3, -61),
                (0.001, -61),
            ]
        ],
    )
    skin(
        F,
        "Headlamp_Backing__",
        internal,
        [ring(k, -34) for k in [0.928, 0.81, 0.65, 0.5, 0.32, 0.2, 0.001]],
    )
    skin(F, "Headlamp_Lens__", lens, [ring(k, 1 + 8 * (1 - k * k)) for k in vals(0.001, 0.99, 9)])
    for i, c in enumerate((584, 687, 790)):
        # Machined hexagonal lips, a dark stepped bore and the convex
        # blue-black glass of each individual projector.
        def portal(u, v, d):
            return head(c + u - 0.147 * v, v - 11, d)

        facet = [
            (-34, -21),
            (-20, -33),
            (20, -33),
            (34, -21),
            (34, 12),
            (21, 26),
            (-21, 26),
            (-34, 13),
        ]

        def profile(k, d):
            return [portal(x * k, y * k, d) for x, y in facet]

        skin(
            F,
            "Headlamp_Projector_Cup__",
            housing,
            [profile(k, d) for k, d in [(1.20, -35), (1.19, -21), (1.13, -13), (1, -12)]],
            False,
        )
        skin(
            F,
            "Headlamp_Bezel__",
            metal,
            [profile(k, d) for k, d in [(1.06, -14), (0.995, -11), (0.968, -11), (0.89, -15)]],
            False,
        )
        skin(
            F,
            "Headlamp_Projector_Baffle__",
            internal,
            [profile(k, d) for k, d in [(0.91, -14), (0.8, -22), (0.47, -23), (0.01, -24)]],
            False,
        )

        def optic(k, d):
            return [portal(u, v, d) for u, v in loop2(0, -2, k * 22, k * 20, 0.95, 32)]

        skin(F, "Headlamp_Optic_Lip__", blue, [optic(1.05, -22), optic(1, -19), optic(0.93, -19)])
        skin(
            F,
            "Headlamp_Condenser__",
            crystal,
            [optic(k, -12 - 8 * k * k) for k in [0.001, 0.24, 0.46, 0.66, 0.82, 0.92, 1]],
        )
        # The running light is a bent, tapered pipe around the lower and
        # outer edges. Each return is backed by a dark inset reflector.
        path = [
            (-39, 41),
            (-17, 41),
            (11, 41),
            (24, 41),
            (29, 40),
            (33, 37),
            (35, 34),
            (36, 31),
            (36, 16),
            (36, -9),
            (36, -24),
        ]
        for n, m, d, r in [
            ("Channel", housing, -15, 9.5),
            ("Guide", edgeglass, -7, 7.1),
            ("DRL", drl, -2.8, 5.85),
        ]:
            tube(
                F,
                "Headlamp_" + n + "__",
                m,
                [head(c + u - 0.15 * v, v, d) for u, v in path],
                [r * 0.62, r, r, r, r, r, r, r, r * 0.79, r * 0.64, r * 0.5],
                8,
            )
        # Recessed fins around the optical unit.
        for vv in (-19, -7, 5):
            cyl(
                F,
                "Headlamp_Projector_Fins__",
                metal,
                portal(-40, vv, -15),
                portal(-34, vv, -13),
                0.85,
                5,
            )


def honey(p, n, m, mapper, rx, ry, r, depth):
    # Hexagonal perforations with actual open cells. Each cell has thin
    # edge walls and an unfilled centre. The dark backing is recessed.
    verts = []
    faces = []
    du = 1.5 * r
    dv = sqrt(3) * r
    for i in range(-int(rx / du), int(rx / du) + 1):
        for j in range(-int(ry / dv) - 1, int(ry / dv) + 1):
            u, v = i * du, (j + (i % 2) * 0.5) * dv
            if ((abs(u) + r) / rx) ** 3.6 + ((abs(v) + r * 0.87) / ry) ** 3.6 > 1:
                continue
            idx = len(verts)
            for radius, d in [(r, 0.0), (r * 0.85, 0), (r * 0.85, -depth)]:
                verts.extend(
                    mapper(u + radius * cos(k * pi / 3), v + radius * sin(k * pi / 3), d)
                    for k in range(6)
                )
            for q in (idx, idx + 6):
                for k in range(6):
                    a = q + k
                    b = q + (k + 1) % 6
                    faces.append((a, b, b + 6, a + 6))
    mesh(p, n, m, verts, faces)


def bumper(s):
    # The painted corner pods overhang a recessed central intake. Round the
    # lower return into the shadow of the secondary splitter blade.
    def apron(u, t):
        X, Y, Z = top(2115, u, s)
        # At Z=450 the lower return curves down into the brake duct pod.
        # The outer edge meets the same lower station as the side apron.
        z = abs(Z)
        pod = ease((z - 446) / 48)
        corner = ease((z - 665) / 283)
        lower = 274 - 51 * pod + 15 * corner
        xret = lerp(36, 15, pod)

        x = X + 1.1 * sin(pi * t) - xret * t * t * 0.45 - xret * 0.55 * t**8
        y = lerp(Y, lower, t) + 1.5 * pod * t * (1 - t)
        # Round into the flanks, holding the shut line and both end stations.
        z = (
            z
            - (23 * t * t + 9 * t) * corner
            + 274 * ease((u - 0.755) / 0.236) * (1 - u) * sin(pi * t * 0.68)
        )
        # The last station lands exactly on the matching side valance.
        x = lerp(x, X - 12 * t * t, corner)
        return (x, y, s * z)

    ob = patch(B, "Front_Bumper", paint, apron, vals(0, 1, 112), vals(0, 1, 24), s > 0)
    line(
        B,
        "Front_Lid_Seam",
        edge,
        lambda u: tuple(Vector(apron(u, 0)) + Vector((0.85, 0, 0))),
        vals(0, 1, 96),
        1.6,
    )
    grid(
        B,
        "Front_Bumper_Return",
        paint,
        [
            [apron(u, 1), (apron(u, 1)[0] - 32, apron(u, 1)[1] - 3, apron(u, 1)[2])]
            for u in vals(0, 1, 72)
        ],
    )

    # Actual cut-out with folded metal flange, carbon tube, stepped inner
    # liner and a stone screen located 55 mm behind the outer aperture.
    def port(u, v, d):
        # Keep a nearly horizontal duct even though the bumper rises rapidly at
        # its outer extremity. Work in physical mm for each rolled return.
        a = (610 + u) / 974
        high = apron(a, 0)[1]
        low = apron(a, 1)[1]
        t = (high - (306 + u * 0.021 + v)) / (high - low)
        x, y, z = apron(a, t)
        return (x + d, y, z)

    def ring(k, d):
        return [port(u, v, d) for u, v in loop2(0, 0, 116 * k, 47.5 * k, 0.74, 72)]

    opening(ob, ring(1, 0), (1, 2))
    skin(
        B,
        "Brake_Cooling_Return__",
        paint,
        [
            ring(k, d)
            for k, d in [
                (1.072, 0.45),
                (1.034, 1.4),
                (1, 0.5),
                (0.963, -1.7),
                (0.935, -6),
                (0.91, -22),
            ]
        ],
    )
    skin(
        B,
        "Brake_Cooling_Bezel__",
        carbon,
        [
            ring(k, d)
            for k, d in [
                (0.974, -0.8),
                (0.96, 1.6),
                (0.94, 2.4),
                (0.905, 1.9),
                (0.886, 0.25),
                (0.88, -4),
            ]
        ],
    )
    # The narrow polished return catches light at the outer edge of
    # the carbon socket. A separate dark channel rings the stone guard.
    tube(B, "Brake_Cooling_Rim__", mat("Smoked metal rim", "#757981", .82,.21),
         ring(.948,2.4),1.35,8,True)
    tube(B, "Brake_Cooling_Seat__", edge,ring(.875,-5.7),2.1,8,True)
    skin(
        B,
        "Brake_Cooling_Duct__",
        edge,
        [ring(k, d) for k, d in [(0.9, -1), (0.874, -11), (0.86, -36), (0.836, -66), (0.817, -83)]],
    )
    skin(B, "Brake_Cooling_Cavity__", dark, [ring(k, -80) for k in [0.85, 0.61, 0.41, 0.19, 0.01]])
    honey(
        B,
        "Brake_Cooling_Stone_Guard__",
        mat("Intake mesh", "#252a31", 0.39, 0.51),
        lambda u, v, d: port(u, v, d - 55),
        93,
        37,
        9.8,
        4,
    )
    for z in (344, 871):

        def fn(t):
            u = (z + 8 * cos(t)) / 974
            y = (353 if z < 440 else 360) + 8 * sin(t)
            q = apron(u, (apron(u, 0)[1] - y) / (apron(u, 0)[1] - apron(u, 1)[1]))
            return q[0] + 0.5, q[1], q[2]

        tube(
            B, "Parking_Sensor_Seal__", edge, [fn(a) for a in vals(0, tau, 22)[:-1]], 0.58, 6, True
        )
    # Stack of carbon turn vanes with the main vertical wall tucked below
    # the painted apron. The centre throat curves back to the radiator.

    def throat(u, t):
        x, y, z = apron(u, 1)
        shoulder = ease((u - 0.411) / 0.063)
        # Recess the radiator behind the lip. The sidewall rounds outward
        # into the splitter through a small fillet at the base.
        retreat = (1 - shoulder) * 143 * ease(t * 2.7)
        fillet = shoulder * (24 * t**8 - 8 * sin(t * pi))
        return (x - 2 - retreat + fillet, lerp(y, 136, t), z + s * 6 * shoulder * t**6)

    patch(B, "Grille_Throat", dark, throat, vals(0, 0.438, 40), vals(0, 1, 16), s > 0)
    patch(B, "Splitter_Carbon_Dam", carbon, throat, vals(0.438, 1, 60), vals(0, 1, 18), s > 0)
    line(B, "Splitter_Dam_Join", carbon, lambda u: throat(u, 0.041), vals(0.469, 1, 56), 3.7)

    # The curved end wall is narrowest where it joins the front throat.
    # A trimmed shoulder turns upwards into the thin upper canard and
    # continues around the leading edge of the tread.
    def channel(u, t):
        x, y, z = throat(1, t)
        x = lerp(x, 1654 - 15 * t, u)
        z = lerp(z, s * (986 + 4 * t), sin(u * pi / 2))
        return (x, lerp(y, lerp(343, 105, t), sin(u * pi / 2) ** 2), z)

    patch(B, "Splitter_Wheel_Deflector", carbon, channel, vals(0, 1, 29), vals(0, 1, 12), s > 0)
    grid(
        B,
        "Splitter_Duct_Seal",
        edge,
        [
            [channel(u, 0), (channel(u, 0)[0], channel(u, 0)[1] - 15, s * 920)]
            for u in vals(0, 1, 28)
        ],
    )
    grid(
        B,
        "Splitter_Duct_Back",
        dark,
        [
            [
                channel(1, t),
                (1660, lerp(325, 110, t), s * 990),
                (1692, lerp(312, 108, t), s * 933),
                (1698, lerp(334, 109, t), s * 605),
            ]
            for t in vals(0, 1, 12)
        ],
    )
    # The central vertical rib and the shaded radiator mesh visible inside.
    box(B, "Grille_Support__", carbon, (2024, 216, s * 2.4), (29, 123, 4.8), 1.8)
    for y in (172, 267):
        box(B, "Grille_Bracket__", carbon, (2026,y,s*9),(34,5,18),1.5)
        cyl(B,"Grille_Fastener__",metal,(2037,y+1,s*11),(2037,y+4.4,s*11),2.3,8)
    for i in range(10):
        y = 159 + i * 9
        cyl(B, "Grille_Radiator_Fins__", edge, (1942, y, 0), (1934, y, s * 399), 1.25, 5)


def blades():
    carbon = mat("Carbon_twill_splitter", "#20232a", 0.47, 0.265)
    # The leading edge is one continuously rounded profile. The upper face
    # rolls gently into a thick undertray instead of terminating in a sheet.
    # Stations run from the centre to the outside of each tyre.
    lower = [
        (2217, 158, 0, 1660, 156, 0),
        (2218, 158, 170, 1660, 156, 156),
        (2222, 154, 221, 1660, 155, 207),
        (2229, 143, 253, 1660, 150, 240),
        (2236, 133, 282, 1660, 140, 261),
        (2239, 131, 324, 1660, 139, 307),
        (2235, 131, 413, 1660, 138, 398),
        (2203, 131, 561, 1660, 138, 516),
        (2158, 131, 695, 1660, 138, 643),
        (2093, 132, 808, 1660, 140, 742),
        (2009, 137, 905, 1660, 142, 813),
        (1918, 143, 968, 1660, 144, 873),
        (1827, 157, 993, 1688, 145, 914),
        (1741, 187, 1008, 1663, 146, 951),
        (1679, 228, 1016, 1653, 146, 975),
        (1637, 247, 1021, 1638, 148, 995),
    ]
    upper = [
        (2066, 218, 468, 2041, 215, 452),
        (2074, 221, 505, 1990, 213, 480),
        (2057, 220, 590, 1942, 209, 563),
        (2021, 221, 704, 1866, 207, 680),
        (1955, 224, 818, 1808, 209, 751),
        (1871, 237, 924, 1751, 214, 831),
        (1808, 256, 973, 1712, 218, 879),
        (1757, 297, 1005, 1691, 251, 936),
        (1698, 350, 1015, 1665, 282, 987),
        (1645, 373, 1022, 1655, 318, 991),
    ]

    def paths(table):
        series = [list(enumerate(a)) for a in zip(*table)]
        return [
            [interp(col, f) for col in series]
            for f in vals(0, len(table) - 1, (len(table) - 1) * 6)
        ]

    for s in (-1, 1):
        for main, table, title in [
            (True, lower, "Splitter_Lower_Blade"),
            (False, upper, "Splitter_Canard"),
        ]:
            rows = []
            for x, y, z, xa, ya, za in paths(table):
                outer = Vector((min(2239, x), y, s * z))
                inner = Vector((xa, ya, s * za))
                length = (outer - inner).length
                outerup = ease((z - 960) / 65)

                def coord(t):
                    q = outer.lerp(inner, t)
                    q.y = lerp(y, ya, 1 - (1 - t) ** (1 + 1.65 * outerup))
                    if main:
                        q.y += 14 * sin(t * pi) * ease((1 - t) * 2) * (1 - outerup)
                    return q

                # A rolled edge, then the main upper surface and the
                # chamfer to the dark floor. The front bevel is 8 mm deep.
                section = []
                for f, h in [
                    (0, 5),
                    (0.002, 2.1),
                    (0.009, 0.25),
                    (0.024, 0),
                    (0.05, 0),
                    (0.10, 0),
                    (0.17, 0),
                    (0.26, 0),
                    (0.39, 0),
                    (0.56, 0),
                    (0.74, 0),
                    (0.91, 0),
                    (1, 0),
                ]:
                    section.append(coord(f) - Vector((0, h, 0)))
                for f in (1, 0.83, 0.62, 0.44, 0.28, 0.17, 0.10, 0.065, 0.04, 0.021, 0.009, 0.002):
                    q = coord(f)
                    if main:
                        q.y = lerp(q.y - 8, 102, ease(f / 0.185))
                    else:
                        q.y -= 8
                    section.append(q)
                rows.append(section + [section[0]])
            grid(B, title, carbon, rows, rev=s > 0)
            for i in [0, -1] if not main else [-1]:
                mesh(B, title + "_End__", carbon, rows[i][:-1], [list(range(len(rows[i]) - 1))])
            if main:
                # Close the inside edge to the flat central carbon tray.
                grid(
                    B,
                    "Splitter_Floor__",
                    carbon,
                    [[r[13], (1430, 105, min(700, abs(r[13].z)) * s)] for r in rows],
                )
                # Curved fence rising from the undertray to the upturned
                # leading edge. The termination wraps back towards the tyre.
                grid(
                    B,
                    "Splitter_Fence",
                    carbon,
                    [
                        [
                            r[0],
                            (r[0].x + 1, lerp(107, r[0].y, 0.33), r[0].z - s * 6),
                            (r[0].x - 3, 104, r[0].z - s * 12),
                        ]
                        for r in rows[-29:]
                    ],
                )
                grid(
                    B,
                    "Splitter_Floor_End",
                    carbon,
                    [[r[13], (r[0].x - 3, 104, r[0].z - s * 12)] for r in rows[-29:]],
                )
    from rear import script

    script(
        B,
        "Splitter_Insignia",
        lambda u, v, d: (2168 - v, 164.75 + 0.081 * v + d, -u),
        "CCGT1",
        198,
        1.3,
    )
    for n, r, a, b, m in [
        ("Seat", 8.4, 2105, 2116, edge),
        ("Bezel", 6.8, 2115, 2117, metal),
        ("Glass", 5.5, 2116, 2119, screen),
    ]:
        cyl(B, "Front_Camera_" + n, m, (a, 352, 0), (b, 352, 0), r, 18)


def ducts(s, fender, wallpanel):
    # NACA ramp: nearly flush at its narrow leading end, falling into a
    # shadowed slot at the rear. The short top bridge has a rolled intake lip.
    def ramp(x, z, h=0):
        return top(x + 58, 0.212 + z / dims(x)[2], s, h)

    limits = [
        (1816, 26),
        (1817, 29),
        (1822, 31),
        (1836, 31.5),
        (1849, 30),
        (1865, 26),
        (1898, 11),
        (1907, 5),
        (1909, 3),
    ]
    edgepts = [(x, z) for x, z in limits] + [(x, -z) for x, z in limits[::-1]]

    def outline(k, d):
        return [ramp(1860 + k * (x - 1860), k * z, d) for x, z in edgepts]

    opening(fender, outline(1, 0))
    skin(
        F,
        "Hood_Cooling_Return__",
        paint,
        [outline(k, d) for k, d in [(1.07, 0.6), (1, 0.5), (0.975, -1.2), (0.97, -27)]],
    )
    grid(
        F,
        "Hood_Cooling_Ramp__",
        paint,
        [
            [ramp(x, z * t, -20 * (1 - ease((x - 1816) / 89))) for t in vals(-1, 1, 6)]
            for x, z in limits[1:]
        ],
        s > 0,
    )
    grid(
        F,
        "Hood_Cooling_Throat__",
        dark,
        [[ramp(1819, t, -22), ramp(1822, t, -3), ramp(1826, t, -1)] for t in vals(-30, 30, 10)],
    )
    line(
        F, "Hood_Cooling_Rolled_Lip__", paint, lambda t: ramp(1824, t, -0.2), vals(-30, 30, 12), 1.2
    )

    # A thin sculpted shoulder accent tracks the edge of the central panel.
    def crease(x, t):
        u = (0.475 + 0.179 * ease((1960 - x) / 905)) + t * 0.006
        return top(
            x, u, s, 0.6 + 2.6 * (1 - abs(t) ** 2) * ease((2116 - x) / 56) * ease((x - 1347) / 96)
        )

    patch(F, "Hood_Divide", paint, crease, vals(1348, 2111, 72), vals(-1, 1, 7), s > 0)

    # The inward sloping recess fits on the vertical face behind the arch.
    def gill(x, y, h):
        x = x + 0.88 * (y - 631)
        base = wall(x, 0, s)
        t = clip((base[1] - y) / max(1, base[1] - lower(x)))
        return x, y, wall(x, t, s)[2] + s * h

    def vent(k, d):
        return [gill(x, y, d) for x, y in loop2(918, 632, 72 * k, 33 * k, 0.45, 44)]

    opening(wallpanel, vent(1, 0), (0, 2))
    skin(
        F,
        "Fender_Gill_Radius__",
        paint,
        [vent(k, d) for k, d in [(1.10, 0.28), (1.04, 0.8), (1, 0.9), (0.985, -1), (0.98, -28)]],
    )
    patch(
        F,
        "Fender_Gill_Scoop__",
        paint,
        lambda x, y: gill(x, y, -20 * ease((x - 848) / 124) - 1),
        vals(845, 990, 18),
        vals(598, 666, 6),
        s > 0,
    )
    patch(
        F,
        "Fender_Gill_Slot__",
        dark,
        lambda t, y: gill(984 - 20 * t, y, -21 * t),
        vals(0, 1, 4),
        vals(601, 664, 10),
        s > 0,
    )
    # The upper vent sits on the fender's blended screen transition.
    # Sample that actual mesh, since the width and curvature change here.
    from mathutils.bvhtree import BVHTree

    data = fender.data
    bvh = BVHTree.FromPolygons(
        [v.co for v in data.vertices], [p.vertices[:] for p in data.polygons]
    )

    def sample(x, z):
        pt = bvh.ray_cast(v((x, 1300, z * s)) - origins[F], Vector((0, 0, -1)), 1.0)[0]
        if pt is None:
            return top(x, z / dims(x)[2], s)[1]
        return (pt + origins[F]).z * 1000

    def ventplate(t, u, d=0):
        # First and last slots share a raked trailing edge. The forward
        # slot reaches farther inboard towards the scoop's outside wall.
        x = lerp(912, 1359, t) - u * lerp(40, 56, t)
        z = lerp(802, 760, t) + u * lerp(79, 138, t)
        return x, sample(x, z) + d, s * z

    contour = loop2(0.5, 0, 0.5, 1, 0.21, 84)
    skin(
        F,
        "Fender_Outlet_Plate__",
        paint,
        [
            [ventplate(0.5 + (a - 0.5) * k, b * k, d) for a, b in contour]
            for k, d in [
                (0.001, 3),
                (0.22, 3),
                (0.45, 3),
                (0.72, 3),
                (0.93, 3),
                (0.98, 2.45),
                (1, 0.4),
            ]
        ],
    )
    tube(
        F, "Fender_Outlet_Reveal__", edge, [ventplate(a, b, 3.3) for a, b in contour], 0.91, 6, True
    )
    # Six formed outlets. The flanks of each blade fade into the
    # stamping. Round over the ridge and recess the mouth behind it.
    for j in range(6):
        base = 0.058 + j * 0.153

        def slot(u, t, d=0):
            taper = ease((0.89 - abs(u)) / 0.42)
            offset = t * 0.137 + (1 - taper) * 0.023 + 0.022 * (u*u - 1)
            shape = (1 - t**1.56)**1.83
            return ventplate(
                base + offset, u, 3.65 + (19.8 + 0.7 * j) * taper * shape + d
            )

        patch(F, "Fender_Louvres__", paint, slot, vals(-0.88, 0.88, 34), vals(0, 1, 14), s < 0)
        grid(F, "Fender_Louvre_Mouth__", dark, [
            [slot(u, 0.012, -1.65), slot(u, 0.032, -3.25),
             slot(u, 0.066, -6.5), ventplate(base + 0.005, u, 3.25)]
            for u in vals(-0.715, 0.715, 30)
        ])
        grid(F, "Fender_Louvre_Lip__", paint, [
            [slot(u, t, -d * ease((0.86 - abs(u)) / 0.18))
             for t, d in ((0.046, 0.08), (0.011, 0.03), (-0.0, 0.48),
                          (0, 1.57), (0.013, 2.15), (0.047, 2.8))]
            for u in vals(-0.86, 0.86, 32)
        ])
    D = "Pivot_Door_" + ("R" if s > 0 else "L")
    from rear import script

    script(
        D,
        "Door_Badge",
        lambda u, v, d: Vector(side(549 + s * u, 0.079 - v / 545, s))
        + Vector((0, 0, (7.2 + d) * s)),
        "CCGT1",
        157,
        1,
    )
    for obj in bpy.data.objects:
        if obj.name.startswith("Door_Badge__letter"):
            obj.data.materials[0] = edge
    shield(lambda a, b, d: (777 - a, 358 + b, (981 + d) * s), B, "Winglet_Crest", 0.89)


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
                    q(s * (u1 + u0) * 0.5, h + 0.38 * ((u1 + u0) * 0.5 - 10) - 3.4, 5.9),
                ]
                for b, m in enumerate([metal, edge, chrome, carbon]):
                    mesh(p, n + "_Lozenge__", m, vs, [(b, (b + 1) % 4, 4)])


def nose():
    blades()
    for s in (-1, 1):

        def panel(prefix):
            return next(
                obj
                for obj in bpy.data.objects
                if obj.name.startswith(prefix) and obj.data.vertices[-1].co.y * s < 0
            )

        fender = panel("Front_Fender")
        headlight(s, fender)
        ducts(s, fender, panel("Front_Shoulder"))
        bumper(s)
    shield(
        lambda a, b, d: top(2060 - b, abs(a) / dims(2060 - b)[2], copysign(1, -a), d + 2.1),
        F,
        "Ghost_Shield",
        1,
    )
