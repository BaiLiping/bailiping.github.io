"""Second-pass CC850 V8. Replace only the named assembly components."""
from engine_parts import *


def replace_parts():
    # Keep the existing common block, shaft centres, suspension hard points and LST.
    discard = []
    for o in bpy.data.objects:
        if o.type != "MESH":
            continue
        parent = o.parent.name
        n = o.name
        if parent == E:
            if n.startswith("V8_Intake_") and not n.startswith(
                (
                    "V8_Intake_Manifold",
                    "V8_Intake_connectors",
                    "V8_Intake_runners",
                    "V8_Intake_runner_clamps",
                    "V8_Intake_Throttle",
                    "V8_Intake_Branch",
                    "V8_Intake_Feed_Union",
                )
            ):
                discard.append(o)
            elif n.startswith(
                (
                    "V8_Water_Cap_Ghost",
                    "V8_Turbo_lines",
                    "V8_Fuel_supply",
                    "V8_Exhaust_Shield",
                    "V8_Exhaust_Sewn_Edge",
                    "V8_Exhaust_Strap",
                )
            ):
                discard.append(o)
        elif (
            parent == P
            and n.startswith("Triplex_")
            and not n.startswith(("Triplex_Clevis", "Triplex_Pin", "Triplex_Bearing"))
        ):
            discard.append(o)
    bpy.data.batch_remove(ids=discard)
    # Remove the old central damper sender tail as a complete connected piece.
    # The two reservoir connections are retained on their respective sides.
    import bmesh

    for obj in list(bpy.data.objects):
        if not obj.name.startswith("Damper_Wire") or obj.type != "MESH":
            continue
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        remove = set(v for v in bm.verts if v.co.z > 0.618)
        stack = list(remove)
        while stack:
            vtx = stack.pop()
            for e in vtx.link_edges:
                q = e.other_vert(vtx)
                if q not in remove:
                    remove.add(q)
                    stack.append(q)
        if remove:
            bmesh.ops.delete(bm, geom=list(remove), context="VERTS")
            bm.to_mesh(obj.data)
        bm.free()


def upper():
    # The shoulders broaden into two short downturned chambers. The rear
    # edge rises at the centre, leaving the cap and brace visible beneath it.
    sections = [
        (0, -969, 738, 211, 64),
        (58, -972, 739, 210, 63),
        (112, -982, 734, 197, 61),
        (169, -1004, 725, 177, 59),
        (236, -1051, 710, 175, 65),
        (285, -1091, 691, 194, 81),
        (326, -1137, 665, 217, 96),
        (362, -1161, 637, 222, 117),
        (396, -1173, 622, 216, 125),
        (440, -1176, 614, 196, 118),
        (475, -1187, 606, 149, 94),
        (492, -1190, 603, 88, 54),
        (501, -1190, 603, 1, 1),
    ]
    tables = [[(r[0], r[i]) for r in sections] for i in range(1, 5)]

    @lru_cache(None)
    def section(t):
        # A low-pass spline keeps the highlight continuous across the Y joint.
        return [
            sum(
                weight * interp(a, abs(t + q))
                for q, weight in [
                    (-26, 0.12),
                    (-13, 0.22),
                    (0, 0.32),
                    (13, 0.22),
                    (26, 0.12),
                ]
            )
            if abs(t) < 342
            else interp(a, abs(t))
            for a in tables
        ]

    def shell(t, a, k=1):
        x, y, h, r = section(t)
        return vec(
            (x + h * k * signed(cos(a), 0.62), y + r * k * signed(sin(a), 0.74), t)
        )

    stations = sorted(
        set(
            vals(-501, 501, 146)
            + [
                s * z
                for z in [442, 462, 470, 480, 486, 491, 495, 497, 499, 500, 500.7]
                for s in (-1, 1)
            ]
        )
    )
    rows = [[shell(z, a) for a in vals(0, tau, 74)] for z in stations]
    grid(E, "V8_Intake_Crown", fibre, rows, True)
    # A thin parting line wraps below each carbon shoulder.
    for s in (-1, 1):
        path = [shell(s * u, pi, 1.001) for u in vals(254, 500, 61)]
        path.extend(shell(s * u, 0, 1.001) for u in vals(500, 251, 61))
        tube(E, "V8_Intake_Split__", ink, path, 1.56, 8)
        for t in (313, 366, 412):
            c = shell(s * t, pi - 0.024, 1.002)
            axis = (shell(s * (t + 1), pi) - shell(s * (t - 1), pi)).cross(
                Y
            ).normalized() * s
            stud("V8_Intake_Cover", c, axis, 3.2, E, silver)
        # Rubber-collared elbow from the side of each box to the charge duct.
        neck = pipe(
            "V8_Intake_Return",
            [
                (-1177, 582, 399 * s),
                (-1130, 584, 454 * s),
                (-1063, 594, 485 * s),
                (-964, 610, 493 * s),
                (-848, 613, 467 * s),
                (-781, 590, 440 * s),
            ],
            42,
            composite,
            segments=32,
            samples=10,
        )
        for t in (0.42, 0.73, 0.92):
            c, d = station(neck, t)
            collar("V8_Intake_Return_Clamp", c, d, 42, 8)
        # Upper cooling branch that enters the front of the manifold.
        pipe(
            "V8_Intake_Collector",
            [
                (-754, 709, 89 * s),
                (-713, 699, 125 * s),
                (-691, 682, 163 * s),
                (-702, 670, 212 * s),
                (-737, 656, 259 * s),
            ],
            35,
            fibre,
            segments=26,
        )
        ring(
            "V8_Intake_Front_Union",
            satin,
            (-731, 657, s * 252),
            (-35, -12, s * 44),
            38,
            13,
            E,
            32,
        )
        stud("V8_Intake_Collector", (-737, 691, 244 * s), Y, 4.8)

    # Plaque wraps the back of the central collector. The shallow, raised
    # emblem is made of separate enamel lozenges and a nickel rim.
    def back(u, v, d):
        a = pi - asin(copysign(min(0.98, abs(v / section(u)[3])) ** (1 / 0.74), v))
        return shell(u, a) - X * d

    def rim(k, d):
        return [back(u * k, v * k, d) for u, v in loop2(0, 0, 78, 23, 0.44, 58)]

    skin(
        E,
        "V8_Intake_CC850_Plate",
        ink,
        [
            rim(k, d)
            for k, d in [
                (1.025, 0),
                (1, 3.5),
                (0.96, 4),
                (0.77, 4.12),
                (0.45, 4.25),
                (0.001, 4.25),
            ]
        ],
    )
    tube(E, "V8_Intake_Plate_Rim", titanium, rim(0.983, 3.91), 0.81, 7, True)
    for h in (-12, 0, 12):
        line(
            E,
            "V8_Intake_Plate_Rules__",
            silver,
            lambda u: back(u, h, 4.38),
            vals(-74, 74, 47),
            0.39,
        )
    typeface(
        E,
        "V8_Intake_Lettering",
        silver,
        "CC850",
        16.5,
        lambda x, y, d: back(x, y, 5 + d),
        0.042,
        0.21,
    )
    for sign in (-1, 1):
        stud("V8_Intake_Plaque", back(66 * sign, 0, 4.47), -X, 2.1, E, silver)
    shield(
        lambda a, b, d: (-929 + b, 801.45 - 0.002 * a * a + d, -a),
        E,
        "V8_Intake_Shield",
        1.23,
    )
    shield(lambda a, b, d: (-1248.5 - d, 576 + b, a), E, "V8_Water_Cap_Crest", 0.772)
    for o in bpy.data.objects:
        if o.name.startswith("V8_Water_Cap_Crest_Lozenge") and o.data.materials[0] in (
            metal,
            chrome,
        ):
            o.data.materials[0] = red


def transverse():
    centre = vec((-1540, 583, 0))

    def lathe(name, m, steps):
        skin(
            P,
            name,
            m,
            [
                [
                    centre + vec((-cos(a) * r, sin(a) * r, z))
                    for a in vals(0, tau, 64)[:-1]
                ]
                for z, r in steps
            ],
        )

    lathe(
        "Triplex_Centre",
        satin,
        [
            (-399, 14),
            (-386, 22),
            (-375, 27),
            (-359, 28),
            (-352, 28),
            (-345, 26.8),
            (345, 26.8),
            (352, 28),
            (375, 27),
            (390, 20),
            (399, 14),
        ],
    )
    lathe(
        "Triplex_Insignia",
        composite,
        [(-61, 27), (-58, 28.2), (-54, 28.6), (54, 28.6), (58, 28.2), (61, 27)],
    )
    for s in (-1, 1):
        for z, r, h, m in [
            (388, 21, 24, bright),
            (369, 28.25, 8, silver),
            (357, 28.6, 2, titanium),
            (348, 27.28, 1.6, ink),
            (59, 28.48, 1.85, titanium),
        ]:
            ring("Triplex_Ferrule", m, centre + Z * z * s, Z, r, h, P, 42)
        stud("Triplex_Hinge", centre + Z * 410 * s - X * 23, -X, 9, P, titanium)
        # A separate two-pin lead plugs into the rear of the transverse unit.
        point = centre + Z * 46 * s + X * 31 - Y * 19
        box(P, "Triplex_Sensor__", black, point, (28, 18, 29), 3.35)
        box(P, "Triplex_Sensor_Lock__", red, point + Y * 10, (11, 3, 14), 1)
        path = pipe(
            "Damper_Wire",
            [
                point,
                point + Y * 17,
                (-1483, 584, s * 92),
                (-1445, 555, s * 129),
                (-1440, 519, s * 192),
                (-1477, 512, s * 230),
                (-1538, 505, s * 239),
                (-1584, 513, s * 235),
            ],
            3.33,
            loom,
            P,
        )
        for t in [0.0, 0.2, 0.52, 0.86, 0.96]:
            tie("Damper_Strain_Relief", path, t, 3.6, 6, rubber, P)
        ring("Damper_Lead_Collar", silver, (-1580, 511, 235 * s), X, 5, 11, P, 14)

    def written(x, h, d=0):
        a = 0.50 + h / 28.75
        return centre + vec((-(29.12 + d) * cos(a), (29.12 + d) * sin(a), x))

    for label, y, w in [
        ("Koenigsegg", 9.8, 10.8),
        ("TRIPLEX", -0.8, 8.35),
        ("SUSPENSION", -9.7, 6.34),
    ]:
        typeface(
            P,
            "Triplex_Lettering__",
            red,
            label,
            w,
            lambda a, b, d: written(a, b + y, d),
            0.044,
            0.05,
        )
    for o in list(bpy.data.objects):
        if o.type != "MESH" or not o.name.startswith("Suspension_Springs"):
            continue
        o.data.materials.append(red)
        # The front coils share the mesh but retain their own dark finish.
        for poly in o.data.polygons:
            if poly.center.x < 0:
                poly.material_index = len(o.data.materials) - 1


bright = mat("Brushed aluminium damper", "#c6c7cb", 0.72, 0.218)


def build():
    replace_parts()
    upper()
    transverse()
    import loom as bank_looms

    takeoff = bank_looms.build()
    import plumbing

    plumbing.accessories(takeoff)
    clamshell()
    bridge_mounts()
    service_lines()


def clamshell():
    # Keep the inside finished when matching the open Goodwood car. Copy the
    # fitted panel surfaces with a small inward return, in parent coordinates.
    lining = mat("Rear hood carbon lining", "#1c2026", 0.22, 0.42)
    for o in list(bpy.data.objects):
        if (
            o.type != "MESH"
            or o.parent.name != A
            or not o.name.startswith(
                ("Rear_Fender", "Rear_Haunch", "Sail_Panel", "Rear_Cowl")
            )
        ):
            continue
        side = 1 if sum(q.co.y for q in o.data.vertices) < 0 else -1
        verts = []
        for pt in o.data.vertices:
            x, z, y = 1000 * (pt.co + origins[A])
            verts.append(
                (
                    x + 1.7 * ease((-x - 1620) / 189),
                    y - 3.85,
                    -z - side * 3.7 * ease((abs(z) - 518) / 238),
                )
            )
        mesh(
            A,
            "Bay_Underlining__",
            lining,
            verts,
            [tuple(reversed(f.vertices[:])) for f in o.data.polygons],
            True,
        )
    # The second telescoping collar retains the shaft with the cover at the
    # Goodwood angle. It rotates on the same axis as its lower barrel.
    for s in (-1, 1):
        a = vec((-936, 642, s * 589))
        d = normalized((-371, 130, 0))
        for lo, hi, r, m in [
            (280, 345, 7.88, ink),
            (290, 311, 8.12, titanium),
            (342, 351, 8.4, black),
            (351, 355, 7.4, silver),
        ]:
            cyl(B, "Rear_Lift_Cylinder_Extension__", m, a + d * lo, a + d * hi, r, 22)
        panel = [
            (-672, 812, 508 * s),
            (-794, 806, 559 * s),
            (-931, 799, 581 * s),
            (-1150, 804, 581 * s),
            (-1303, 808, 586 * s),
            (-1480, 800, 540 * s),
            (-1680, 772, 484 * s),
        ]
        pipe("Bay_Hood_Reinforcement", panel, 8.4, composite, A)
        lead = pipe(
            "Bay_Lamp_Lead",
            [
                (-590, 815, 470 * s),
                (-678, 815, 508 * s),
                (-812, 801, 556 * s),
                (-987, 794, 567 * s),
                (-1170, 792, 574 * s),
                (-1370, 790, 552 * s),
                (-1480, 778, 526 * s),
            ],
            3.08,
            loom,
            A,
        )
        for t in (0.11, 0.28, 0.48, 0.68, 0.86):
            c, n = tie("Bay_Hood_Clip", lead, t, 3.8, 8, grey, A)
            stud("Bay_Hood_Clip", c - Y * 3, -Y, 2.1, A, silver)
        box(A, "Bay_Lamp_Pad__", black, (-1483, 783, 523 * s), (83, 14, 34), 6)
        box(
            A,
            "Bay_Lamp_Lens__",
            mat("Service light diffuser", "#dae3e1", 0.06, 0.36, 1, 0.43),
            (-1483, 775, 523 * s),
            (54, 4, 22),
            1.85,
        )
        for x in (-1517, -1450):
            stud("Bay_Lamp", vec((x, 777, 523 * s)), -Y, 2.65, A, silver)


def service_lines():
    # Short sensor and reservoir leads on the rear support frame. These remain
    # with the chassis when the V8 or clamshell is pulled free.
    from loom import jacket

    for s in (-1, 1):

        def p(x, y, z):
            return vec((x, y, z * s))

        path = jacket(
            "Bay_Sensor_Return",
            [
                p(-1579, 509, 238),
                p(-1594, 520, 212),
                p(-1612, 522, 176),
                p(-1639, 528, 129),
                p(-1664, 528, 119),
                p(-1684, 512, 110),
                p(-1689, 473, 118),
                p(-1640, 421, 118),
                p(-1579, 392, 110),
            ],
            4.91,
            P,
        )
        for t in [0.16, 0.46, 0.58, 0.72, 0.90]:
            tie("Bay_Sensor_Strain", path, t, 5.23, 6, black, P)
        tag("Bay_Sensor", path, 0.77, 5.24, 11, P)
        end = path[-1]
        box(P, "Bay_Return_Housing__", black, end, (29, 22, 22), 3)
        box(P, "Bay_Return_Lock__", red, end + Y * 11, (15, 3, 7), 1.21)
        # Fork cheeks and tracery on the upright just below the top damper.
        for dx in [-17, 17]:
            for a, b in [
                ((583, 410), (509, 411)),
                ((508, 411), (483, 364)),
                ((483, 364), (494, 423)),
            ]:
                cyl(
                    P,
                    "Triplex_Rocker_Rib__",
                    satin,
                    p(-1540 + dx, *a),
                    p(-1540 + dx, *b),
                    4.47,
                    12,
                )
        for y, z in [(508, 411), (482, 364)]:
            ring("Triplex_Pivot", titanium, p(-1540, y, z), X, 10.22, 46, P, 26)
            stud("Triplex_Fork", p(-1563, y, z), -X, 6.12, P, silver)
        # Knurled adjuster and lock rings on both damper reservoirs.
        v = normalized((0, 40, s * 137))
        cap = p(-1579, 497, 267)
        u, w = basis(v)
        for j in range(34):
            a = j * tau / 34
            q = cap - v * 17 + 23.47 * (u * cos(a) + w * sin(a))
            cyl(P, "Damper_Adjuster_Knurl__", gold, q - v * 3.7, q + v * 3.7, 0.55, 6)
        for k, r, h, m in [(5, 12, 4, steel), (7, 8, 4, gold), (10, 4, 3, titanium)]:
            ring("Damper_Adjuster", m, cap + v * k, v, r, h, P, 24)
        for j in range(4):
            q = p(-1708 + (-8 if j % 2 == 0 else 8), 511, 398 + 27 * (j // 2))
            stud("Bridge_End_Mount", q, Y, 4.7, P, titanium)
            q = p(-1540, 507, 179 + 26 * j)
            torus(
                P,
                "Damper_Hose_Ring__",
                black,
                cap - v * (30 + j * 2.35),
                23.56,
                0.63,
                v,
                32,
                5,
            )


def bridge_mounts():
    # The bolted feet are separate from the carbon support. A seat, collar
    # and recessed head at each end carry the frame tubes into the bridge.
    for sign in (-1, 1):
        h = vec((-1712, 497, sign * 385))
        box(P, "Bay_Bridge_End__", titanium, h, (75, 38, 103), 11)
        for z in (-29, 29):
            for x in (-19, 19):
                stud("Bay_Bridge_Seat", h + vec((x, 19, z)), Y, 5, P, silver)
        foot = vec((-1708, 513, 157 * sign))
        v = normalized(vec((-1505, 531, 0)) - foot)
        ring("Bay_Brace_Foot", satin, foot + v * 11, v, 23, 23, P)
        torus(P, "Bay_Brace_Seam__", steel, foot + v * 24, 20.36, 1.79, v, 30, 7)
        for z in (105, 219, 314):
            stud("Bay_Beam_Retainer", vec((-1736, 498, z * sign)), -X, 5, P, silver)
        # Threaded bulkhead rings at the outboard harness coupling.
        for dz in (-1, 1):
            q = vec((-607, 577 + 18 * dz, 518 * sign))
            stud("Harness_Bulkhead_Fixing", q, -X, 3, P, titanium)
        for n in range(3):
            ring(
                "Bay_Filter_Clamp",
                black,
                vec((-743, 578, 590 * sign)) + X * (n - 1) * 3,
                X,
                15,
                2,
                P,
                16,
            )
    mid = vec((-1505, 531, 0))
    ring("Bay_Brace_Centre", composite, mid, Y, 43, 33, P, 32)
    stud("Bay_Brace_Centre", mid + Y * 18, Y, 8, P, titanium)
