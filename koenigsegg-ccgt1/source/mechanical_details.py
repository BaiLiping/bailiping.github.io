"""CCGT1 V8 external castings and power transmission details.

The geometry follows the CCGT1 V8 architecture. Casting radii,
port positions, pulleys, attachment details and turbo internals are illustrative.
Dimensions in mm in the engine's frame with X along the crank.
"""
from kit import *
import harness

E = "Pivot_V8_Engine"
dx = Vector((1, 0, 0))
up = Vector((0, 1, 0))
across = Vector((0, 0, 1))


def band(name, m, c, axis, r, h, k=16):
    v = Vector(axis).normalized() * h * 0.5
    cyl(E, name + "__", m, Vector(c) - v, Vector(c) + v, r, k)


def bolt(name, o, normal, r=6):
    o = Vector(o)
    n = Vector(normal).normalized()
    band(name + "_Seat", satin, o, n, r * 1.35, 1.8, 12)
    band(name + "_Bolt", steel, o + n * r * 0.52, n, r, r * 0.9, 6)
    band(name + "_Socket", dark, o + n * r * 0.97, n, r * 0.48, 0.6, 6)


def ring(name, m, c, r, profile, k=28):
    """Turn a radial profile (axial offset, radius factor) about X."""
    c = Vector(c)
    rows = []
    for h, v in profile:
        rows.append(
            [c + Vector((h, r * v * cos(tau * j / k), r * v * sin(tau * j / k))) for j in range(k)]
        )
    sweep(E, name + "__", m, rows, k, caps=False)


def case(name, m, p, profile, start, end, r=5):
    """Extrude a shaped casting with rounded outside corners and turned-in end faces."""
    outline = []
    for i, b in enumerate(profile):
        a, b, c = map(Vector, (profile[i - 1], b, profile[(i + 1) % len(profile)]))
        u, v = a - b, c - b
        f = min(u.length * 0.36, v.length * 0.36, r * 1.75)
        outline.extend(
            [
                b + u.normalized() * f,
                b + (u.normalized() + v.normalized()) * f * 0.23,
                b + v.normalized() * f,
            ]
        )
    mid = sum(outline, Vector((0, 0))) / len(outline)
    radius = min(r * 0.6, (end - start) * 0.25)
    pts = []
    for x, w in [
        (start, radius),
        (start + radius * 0.3, radius * 0.28),
        (start + radius, 0),
        (end - radius, 0),
        (end - radius * 0.3, radius * 0.28),
        (end, radius),
    ]:
        pts.append([p(x, *(v + (mid - v).normalized() * w)) for v in outline])
    sweep(E, name + "__", m, pts, len(outline))


def assemble(x):
    global cast, alloy, cam, steel, satin, dark, panel, machined, ceramic, housing, bronze, rubber
    cast = mat("Aluminium crankcase", "#858c91", 0.65, 0.43)
    alloy = mat("Cast aluminium ribs", "#bac1c5", 0.7, 0.39)
    cam = mat("Anodised cam cover", "#2c323b", 0.58, 0.33)
    steel = mat("Cap screws", "#d0d5df", 0.83, 0.24)
    satin = mat("Tumbled stainless", "#a9a69d", 0.73, 0.34)
    dark = mat("Machined relief", "#101218", 0.3, 0.51)
    panel = mat("Black timing covers", "#4d545c", 0.55, 0.37)
    machined = mat("Bearing race", "#ced2d6", 0.81, 0.22)
    ceramic = mat("Thermal barrier", "#aa815f", 0.68, 0.37)
    housing = mat("Compressor casting", "#91989c", 0.57, 0.44)
    bronze = mat("Turbine casting", "#865b3e", 0.6, 0.41)
    rubber = mat("Accessory belt EPDM", "#181b20", 0.14, 0.47)
    block(x)
    accessories(x)
    for s in (-1, 1):
        bank(x, s)
        turbo(x, s)
        headers(x, s)


def block(x):
    p = lambda u, v, w: Vector((x + u, v, w))
    case(
        "V8_Dry_sump",
        panel,
        p,
        [
            (171, -91),
            (176, -121),
            (192, -131),
            (201, -136),
            (222, -136),
            (231, -146),
            (240, -146),
            (240, 146),
            (231, 146),
            (222, 136),
            (201, 136),
            (192, 131),
            (176, 121),
            (171, 91),
        ],
        -232,
        232,
        8,
    )
    case(
        "V8_Lower_block",
        cast,
        p,
        [
            (241, -145),
            (296, -153),
            (327, -153),
            (359, -126),
            (347, -69),
            (329, 0),
            (347, 69),
            (359, 126),
            (327, 153),
            (296, 153),
            (241, 145),
        ],
        -240,
        240,
        9,
    )
    for t in (-1, 1):
        # Horizontal oil galleries and the visible sump return.
        tube(E, "V8_Oil_Galleries__", alloy, [p(-230, 311, t * 144), p(229, 311, t * 144)], 7, 10)
        for i in range(5):
            xb = -216 + 108 * i
            cyl(E, "V8_Crankcase_Supports__", cast, p(xb, 248, t * 147), p(xb + 8, 329, t * 146), 11, 10)
            bolt("V8_Crankcase", p(xb, 263, t * 157), across * t, 6)
        for i in range(4):
            xb = -194 + i * 128
            cyl(E, "V8_Sump_Pin__", panel, p(xb, 179, t * 118), p(xb, 234, t * 139), 10, 10)
    # Coupling face, stepped pilot bore, ring of threaded holes and crank web.
    c = p(-245, 307, 0)
    band("V8_Bellhousing", cast, c + dx * 8, dx, 137, 19, 48)
    ring(
        "V8_Bellhousing_Rim",
        alloy,
        c,
        1,
        [(11, 139), (-3, 139), (-6, 135), (-6, 126), (-2, 123), (4, 123)],
        48,
    )
    ring("V8_Rear_Main_Seal", dark, c, 1, [(0, 83), (-5, 81), (-7, 76), (-7, 70), (1, 68)], 40)
    ring(
        "V8_Drive_Hub",
        machined,
        c,
        1,
        [(0, 67), (-7, 65), (-10, 52), (-35, 52), (-39, 49), (-39, 28), (-35, 24), (-9, 24)],
        40,
    )
    ring("V8_Pilot_Bore", panel, c, 1, [(-38, 25), (-12, 23), (-10, 0.1)], 30)
    for j in range(12):
        a = tau * j / 12
        r = Vector((0, cos(a), sin(a)))
        b = Vector((0, cos(a + 0.12), sin(a + 0.12)))
        cyl(E, "V8_Rear_Webs__", alloy, c + r * 77, c + b * 132, 5, 8)
        bolt("V8_Rear_Flange", c + r * 112 - dx * 2, -dx, 6)
        o = c + r * 39 - dx * 39
        band("V8_Coupling_Holes", dark, o, dx, 5, 1.5, 10)
        torus(E, "V8_Coupling_Seat__", satin, o, 5, 0.9, "x", 10, 4)
        if j % 2 == 0:
            band("V8_Coupling_Dowel", steel, o - dx * 1.5, dx, 3.8, 4, 8)
    for s in (-1, 1):
        for i in range(4):
            xb = -169 + 107 * i
            cyl(E, "V8_Sump_Buttress__", panel, p(xb - 8, 182, s * 122), p(xb, 234, s * 136), 8, 9)


def bank(x, s):
    # Local deck coordinates, height along the bore and distance normal to it.
    n = Vector((0, 1, s)).normalized()
    t = Vector((0, -1, s)).normalized()

    def p(u, v, w):
        return Vector((x + u, 261, 0)) + v * n + w * t

    def d(u, v, w):
        return Vector((x + u, v, s * w))

    case(
        "V8_Cylinder_banks",
        cast,
        p,
        [
            (54, -76),
            (120, -94),
            (178, -93),
            (213, -105),
            (231, -104),
            (231, 112),
            (205, 110),
            (178, 93),
            (129, 93),
            (91, 102),
            (58, 81),
        ],
        -228,
        225,
        12,
    )
    # Cylinder jackets and individual machined upper ledges.
    for i in range(4):
        u = (i - 1.5) * 104 + s * 11
        cyl(E, "V8_Water_Jackets__", alloy, p(u, 125, 10), p(u, 231, 10), 60, 20)
        for side in (-1, 1):
            cyl(E, "V8_Casting_Window__", panel, p(u, 165, 90 * side), p(u, 165, 98 * side), 25, 18)
            cyl(E, "V8_Welch_Plugs__", satin, p(u, 165, 96 * side), p(u, 165, 101 * side), 21, 18)
            cyl(E, "V8_Pressed_Cup__", cast, p(u, 165, 100 * side), p(u, 165, 102 * side), 17, 18)
            cyl(
                E,
                "V8_Head_Bolt_Boss__",
                alloy,
                p(u - 36, 103, 84 * side),
                p(u - 33, 197, 91 * side),
                10,
                10,
            )
    # Sectioned head with narrowed lower casting and canted cam housings.
    case(
        "V8_Cylinder_heads",
        alloy,
        p,
        [
            (191, -110),
            (207, -119),
            (227, -119),
            (234, -109),
            (271, -117),
            (283, -129),
            (319, -129),
            (323, 129),
            (291, 129),
            (283, 121),
            (248, 118),
            (227, 122),
            (201, 114),
            (191, 107),
        ],
        -241,
        241,
        7,
    )
    for h, m in [(205, panel), (216, cast), (289, panel)]:
        case("V8_Head_split", m, p, [(h, -122), (h + 5, -122), (h + 5, 122), (h, 122)], -242, 242, 3)
    case(
        "V8_Cam_covers",
        cam,
        p,
        [
            (324, -122),
            (334, -127),
            (341, -116),
            (345, -105),
            (362, -96),
            (369, -62),
            (361, -42),
            (350, -30),
            (350, 30),
            (361, 41),
            (369, 62),
            (363, 96),
            (346, 106),
            (337, 123),
            (324, 123),
        ],
        -236,
        236,
        10,
    )
    for j in range(4):
        u = (j - 1.5) * 104 + s * 11
        band("V8_Coil_Well", panel, p(u, 352, 0), n, 32, 28, 20)
        band("V8_Coil_Seal", dark, p(u, 368, 0), n, 28, 8, 18)
        torus(E, "V8_Coil_Bead__", satin, p(u, 370, 0), 27, 1.6, n, 18, 5)
        # Header collars and threaded mounts seat beneath the primary pipes.
        center = d(u, 408, 287)
        axis = Vector((0, -0.52, s)).normalized()
        band("V8_Exhaust_Port", cast, center, axis, 35, 27, 18)
        band("V8_Exhaust_Flange", satin, center + axis * 16, axis, 34, 8, 18)
        for side in (-1, 1):
            band("V8_Exhaust_Tab", cast, center + side * dx * 32, axis, 13, 27, 12)
            bolt("V8_Manifold", center + side * dx * 32 + axis * 14, axis, 5)
    for h in (-1, 1):
        y = 521 - 49 * h
        z = 251 + 49 * h
        a = d(-228, y, z)
        b = d(233, y, z)
        cyl(E, "V8_Cam_caps__shell", cam, a, b, 34, 24)
        for w in (-18, -9, 0, 9, 18):
            r = math.sqrt(34**2 - w**2)
            v = n * r + t * w
            cyl(E, "V8_Cam_Flutes__", panel, a + v + dx * 14, b + v - dx * 14, 2.4, 6)
        for j in range(5):
            u = (j - 2) * 104
            o = p(u, 351, 104 * h)
            band("V8_Cam_Boss", cam, o, n, 14, 34, 12)
            bolt("V8_Cam", o + n * 17, n, 7)
            # Vertical ribs on the exposed upper side of each head.
            cyl(E, "V8_Head_Web__", cast, p(u, 210, h * 114), p(u, 315, h * 125), 8, 9)
        for j in (-1, 1):
            band("V8_Cam_Bearing", alloy, d(j * 221, y, z), dx, 36, 13, 22)
        band("V8_Cam_Nose", panel, b, dx, 33, 17, 28)
        band("V8_Cam_Nose_Bezel", alloy, b + dx * 8, dx, 29, 4, 26)
        band("V8_Cam_Plug", dark, b + dx * 10, dx, 24, 4, 22)
        bolt("V8_Cam_Plug", b + dx * 12, dx, 12)
    # Cast timing chest on each end, nested shoulder and trussed bearing pockets.
    for end in (-1, 1):
        a, b = sorted([end * 231, end * 253])
        case(
            "V8_Timing_Case",
            cast,
            p,
            [
                (62, -43),
                (138, -78),
                (230, -94),
                (285, -123),
                (345, -114),
                (361, -93),
                (332, -34),
                (332, 23),
                (353, 63),
                (321, 112),
                (284, 115),
                (234, 94),
                (123, 74),
                (53, 44),
            ],
            a,
            b,
            12,
        )
        for h in (-1, 1):
            edge = [
                p(end * 253, w, h * off)
                for w, off in [(82, 39), (152, 67), (232, 88), (288, 108), (321, 103)]
            ]
            tube(E, "V8_Timing_Ledge__", alloy, edge, 5, 9)
            for j in range(3):
                level = 136 + 66 * j
                o = p(end * 252, level, h * (56 + 17 * j))
                band("V8_Timing_Boss", alloy, o, dx, 12, 10, 12)
                bolt("V8_Timing", o + dx * end * 5, dx * end, 6)
                cyl(E, "V8_Timing_Ribs__", alloy, o, p(252 * end, level - 48, 0), 4, 8)
                cyl(E, "V8_Timing_Ribs__", alloy, o, p(252 * end, level + 22, 0), 4, 8)
        tube(E, "V8_Timing_Spine__", alloy, [p(252 * end, 88, 0), p(252 * end, 307, 0)], 6, 10)
        o = p(end * 253, 214, 0)
        band("V8_Timing_Pocket", alloy, o, dx, 39, 12, 24)
        band("V8_Timing_Seal", dark, o + dx * end * 6, dx, 32, 3, 24)
        band("V8_Timing_Cap", panel, o + dx * end * 8, dx, 27, 4, 22)
        bolt("V8_Timing_Cap", o + dx * end * 10, dx * end, 12)
    # Valley-side moulding ridges where the stepped head meets the gasket.
    for h in (-1, 1):
        cyl(E, "V8_Head_Lip__", alloy, p(-233, 278, 117 * h), p(233, 278, 117 * h), 5, 8)
    # A bulkhead union and retaining nut terminate the fuel supply line.
    a = d(183, 222, 242)
    cyl(E, "V8_Fuel_feed_return__", cast, a, d(183, 222, 145), 11, 14)
    cyl(E, "V8_Fuel_feed_boss__", panel, d(183, 222, 168), d(183, 222, 128), 18, 14)
    band("V8_Fuel_feed_nut", satin, d(183, 222, 179), across, 15, 12, 6)
    band("V8_Fuel_feed_band", steel, d(183, 222, 213), across, 12.5, 12, 16)
    band("V8_Fuel_feed_elbow", alloy, d(183, 222, 238), across, 13, 16, 14)
    band("V8_Fuel_feed_terminal", satin, d(188, 233, 238), Vector((0.4, 1, -0.28 * s)), 11.5, 13, 12)
    # Coupling boots carry the eight runners into the carbon collector.
    for j in range(4):
        u = (j - 1.5) * 104 + s * 11
        a = d(u, 605, 69)
        b = d(u, 684, 85)
        cyl(E, "V8_Intake_connectors__", rubber, a, b, 34, 18, 38)
        band("V8_Intake_runner_clamps", steel, d(u, 619, 72), b - a, 36, 7, 18)
    # Additional intake parting line and removable access doors.
    for y, z, ry, rz, u in [(594, 317, 31, 56, -404)]:
        profile = [(u + 3, 1), (u, 1), (u - 2, 0.94), (u - 2, 0.89), (u, 0.87)]
        rows = [
            [d(h, y + ry * r * cos(tau * i / 32), z + rz * r * sin(tau * i / 32)) for i in range(32)]
            for h, r in profile
        ]
        sweep(E, "V8_Intake_Access__", panel, rows, 32, caps=False)
        for h in (-1, 1):
            band("V8_Intake_Countersink", cam, d(u - 2, y, z + 43 * h), dx, 9, 3, 12)
            bolt("V8_Intake_Fastener", d(u - 4, y, z + 43 * h), -dx, 5)


def accessories(x):
    pulleys = [(435, 80, 42), (341, 160, 45), (307, 0, 65), (341, -160, 45), (435, -80, 42)]

    def tangent(a, b):
        dy = b[0] - a[0]
        dz = b[1] - a[1]
        return atan2(dz, dy) - acos((a[2] - b[2]) / hypot(dy, dz))

    belt = []
    for i, (y, z, r) in enumerate(pulleys):
        entry = tangent(pulleys[i - 1], pulleys[i])
        span = (tangent(pulleys[i], pulleys[(i + 1) % 5]) - entry) % tau
        for j in range(13):
            a = entry + span * j / 12
            belt.append((y, z, r, a))
        c = Vector((x + 247, y, z))
        band("V8_Accessory_drive", cam, c, dx, r, 39, 36)
        ring(
            "V8_Accessory_Pulley",
            machined,
            c,
            r,
            [(14, 1.02), (16, 1.03), (19, 1), (20, 0.93), (20, 0.77), (22, 0.72), (23, 0.70)],
            36,
        )
        band("V8_Accessory_drive_hubs", cast, c + dx * 20, dx, 0.71 * r, 7, 32)
        band("V8_Accessory_drive_crown", satin, c + dx * 23, dx, 0.34 * r, 4, 22)
        bolt("V8_Accessory_drive_hub", c + dx * 25, dx, r * 0.235)
        for j in range(6):
            a = tau * j / 6
            center = c + dx * 24 + Vector((0, r * 0.45 * cos(a), r * 0.45 * sin(a)))
            torus(E, "V8_Accessory_Countersink__", steel, center, 0.135 * r, 1.3, "x", 12, 4)
        # Each grooved sheave has a wrap of its own.
        for dd in (-9, -4, 1, 6, 11):
            band("V8_Accessory_drive_ribs", panel, c + dx * dd, dx, r + 1.1, 2.1, 26)
    # Continuous flat belt wrapped about the common external tangents.
    strips = []
    for y, z, r, a in belt:
        strips.append(
            [
                (x + w, y + (r + v) * cos(a), z + (r + v) * sin(a))
                for w, v in [(235, 1), (235, 4.7), (236, 5.6), (259, 5.6), (260, 4.7), (260, 1)]
            ]
        )
    sweep(E, "V8_Drive_belt", rubber, strips, len(strips[0]), closed=True, caps=False)
    for off in (237, 258):
        tube(
            E,
            "V8_Drive_belt_Edge__",
            panel,
            [(x + off, y + (r + 5.64) * cos(a), z + (r + 5.64) * sin(a)) for y, z, r, a in belt],
            0.45,
            5,
            True,
        )
    # The belt returns behind the crank pulley to an aluminium timing plate.
    for s in (-1, 1):
        for y, z in ((435, 80), (341, 160)):
            cyl(E, "V8_Accessory_bracket__", cast, (x + 224, y, z * s), (x + 221, 307, 0), 17, 12)
            cyl(E, "V8_Accessory_axle__", satin, (x + 205, y, z * s), (x + 254, y, z * s), 22, 14)


def turbo(x, s):
    c = Vector((x - 231, 402, s * 468))
    band("V8_Turbo_shaft", panel, c, dx, 43, 137, 32)
    # A saddle ties the cartridge to the outer face of the block.
    mount = Vector((x - 184, 314, 241 * s))
    lug = c + Vector((0, -15, -69 * s))
    for j in (-1, 1):
        a = mount + dx * 36 * j
        p = lug + dx * 17 * j
        cyl(E, "V8_Turbo_Saddle__", panel, a, p, 10, 10)
        cyl(E, "V8_Turbo_Saddle__", cast, a, Vector((a.x, 295, 144 * s)), 12, 10)
        bolt("V8_Turbo_Saddle", a, up, 6)
    cyl(E, "V8_Turbo_Saddle__", panel, mount - dx * 51, mount + dx * 51, 13, 12)
    cyl(E, "V8_Turbo_Saddle__", panel, lug, lug + Vector((0, 5, 57 * s)), 20, 12)

    for i in (-1, 1):
        o = c + dx * i * 54
        d = dx * i
        warm = i == -1
        m = ceramic if warm else housing
        hub = bronze if warm else alloy
        radial = lambda a: Vector((0, cos(a), sin(a)))

        def p(a, h, r):
            return o + d * h + radial(a) * r

        # Volute with a changing cross-section and a tangential connection.
        rows = []
        for j in range(49):
            t = j / 48
            a = (pi if warm else -0.2) + s * t * tau
            l = 29 + 9 * t
            center = p(a, 0, 61 + 3 * t)
            rows.append(
                [
                    center + radial(a) * l * cos(tau * k / 16) + d * (l + 2) * sin(tau * k / 16)
                    for k in range(16)
                ]
            )
        sweep(E, "V8_Turbo_" + ("turbines" if warm else "compressors") + "__scroll", m, rows, 16)
        # Machined split flange, exposed studs and the oil-fed core.
        ring(
            "V8_Turbo_Vband",
            satin,
            o,
            1,
            [(i * h, r) for h, r in [(-14, 92), (-11, 95), (-8, 95), (-8, 90)]],
            36,
        )
        band("V8_Turbo_Bearing", cast, c + d * 14, dx, 54, 10, 26)
        ring(
            "V8_Turbo_Centre_Band",
            steel,
            c,
            1,
            [(i * h, r) for h, r in [(8, 53), (10, 56), (13, 56), (14, 54)]],
            26,
        )
        for j in range(8):
            a = j * pi / 4
            band("V8_Turbo_Stud_Boss", hub, p(a, 12, 82), d, 10, 28, 12)
            band("V8_Turbo_Stud_Seat", satin, p(a, 24, 82), d, 9, 4, 12)
        # Bell mouth with real internal depth. A raised lip protects the flange.
        ring(
            "V8_Turbo_flange",
            hub,
            o,
            1,
            [
                (i * h, r)
                for h, r in [
                    (6, 64),
                    (17, 63),
                    (26, 60),
                    (34, 56),
                    (41, 53),
                    (45, 53),
                    (46, 60),
                    (48, 63),
                    (53, 63),
                    (55, 61),
                    (55, 47),
                    (53, 44),
                    (51, 43),
                ]
            ],
            36,
        )
        ring(
            "V8_Turbo_throat",
            dark,
            o,
            1,
            [(i * h, r) for h, r in [(51, 43), (48, 42), (18, 42), (15, 39), (14, 0.1)]],
            32,
        )
        torus(E, "V8_Turbo_bands__band", steel, o + d * 55, 47, 2, "x", 36, 6)
        for j in range(8):
            a = (j + 0.5) * pi / 4
            bolt("V8_Turbo_Flange", p(a, 55, 55), d, 4)
            cyl(E, "V8_Turbo_Flange_Web__", hub, p(a, 28, 57), p(a, 48, 57), 3.7, 7)
        # Swept turbine and compressor vanes recessed in each scroll.
        for j in range(11):
            a = j * tau / 11
            pts = []
            faces = []
            for h in (0, 0.025):
                for v in range(5):
                    t = v / 4
                    for k in (0, 1):
                        angle = a + h + s * i * (0.62 * t * t - 0.11 * t + 0.21 * k)
                        radius = 11.4 + 30 * t
                        pts.append(p(angle, 19 + k * (21 - 11 * t), radius))
            for v in range(4):
                k = 2 * v
                faces += [
                    (k, k + 2, k + 3, k + 1),
                    (k + 10, k + 11, k + 13, k + 12),
                    (k + 1, k + 3, k + 13, k + 11),
                    (k, k + 10, k + 12, k + 2),
                ]
            mesh(E, "V8_Turbo_Impeller__vane", satin if warm else steel, pts, faces, True)
        band("V8_Turbo_Spindle", cast, o + d * 28, d, 13, 22, 18)
        cyl(E, "V8_Turbo_Rotor__nose", machined, o + d * 37, o + d * 43, 13, 18, 8)
        bolt("V8_Turbo_Nut", o + d * 43, d, 6)
    # Join the four headers through a neck instead of ending at the scroll surface.
    cyl(
        E,
        "V8_Turbo_collector__tube",
        ceramic,
        c + Vector((-42, -48, 0)),
        c + Vector((-18, -93, 0)),
        39,
        20,
        57,
    )
    for y, r in ((321, 53), (329, 49)):
        torus(E, "V8_Turbo_Collector_Seam__", bronze, (x - 253, y, 468 * s), r, 2, "y", 22, 6)
    # Wastegate actuator, short pull rod and pivot.
    end = c + Vector((-42, 38, 86 * s))
    cap = c + Vector((30, 61, 83 * s))
    cyl(E, "V8_Turbo_Actuator__body", steel, cap, end, 21, 20, 19)
    cyl(E, "V8_Turbo_Actuator__lip", cast, cap - dx * 5, cap + dx * 5, 23, 20)
    cyl(E, "V8_Turbo_Actuator__pin", machined, end, end + Vector((-12, -22, -32 * s)), 6, 10)
    cyl(E, "V8_Turbo_Actuator__mount", cast, cap, cap + Vector((7, -34, -32 * s)), 11, 10)
    v = (cap - end).normalized()
    for pos, r, h in [(cap + v, 21, 5), (cap - v * 8, 23, 4), (end + v * 7, 20, 4)]:
        band("V8_Turbo_Wastegate", panel, pos, v, r, h, 18)
    band("V8_Turbo_Wastegate", cast, end - v, v, 15, 4, 18)
    bolt("V8_Turbo_Actuator", end - v * 3, -v, 8)
    a = cap + up * 18
    band("V8_Turbo_Wastegate_Line", satin, a, up, 6, 14, 10)
    harness.pipe(
        E,
        "V8_Turbo_Wastegate_Line__",
        rubber,
        [
            a,
            a + Vector((2, 12, -2 * s)),
            c + Vector((41, 99, 51 * s)),
            c + Vector((48, 97, 26 * s)),
            c + Vector((51, 91, 16 * s)),
        ],
        3,
        7,
    )
    a = c + Vector((51, 91, 16 * s))
    band("V8_Turbo_Wastegate_Ferrule", satin, a, up, 6, 12, 10)
    for i in (-1, 1):
        c0 = c + dx * i * 54
        torus(E, "V8_Turbo_Cast_Seam__", bronze if i < 0 else cast, c0, 95, 1.8, "x", 36, 5)
    # Cast-in ribs around the bearing cartridge.
    for j in range(8):
        a = tau * j / 8
        u = Vector((0, cos(a), sin(a)))
        cyl(E, "V8_Turbo_Bearing_Rib__", alloy, c + u * 44 - dx * 17, c + u * 44 + dx * 17, 4, 6)
    # Braided feed cover and moulded compensator ribs.
    feed = c + dx * 124
    w = Vector((49, 7, 0)).normalized()
    band("V8_Turbo_feeds_Sleeve", rubber, feed + w * 13, w, 49.5, 35, 28)
    for j in range(4):
        torus(E, "V8_Turbo_feeds_Bead__", panel, feed + w * (4 + 7 * j), 50, 1.9, w, 24, 5)


def headers(x, s):
    # Four distinct sweeps with a staggered merge below each turbocharger.
    # Position tube welds normal to the tangent, including the tail of each bend.
    weld = mat("Inconel weld", "#a38971", 0.78, 0.26)
    oxide = mat("Heated Inconel", "#887675", 0.72, 0.34)
    for i in range(4):
        xb = (i - 1.5) * 104 + s * 11

        def p(a, b, c):
            return Vector((x + a, b, s * c))

        rings = [p(xb, 406, 286), p(xb, 382, 335), p(xb, 364, 366)]
        if i == 0:
            rings += [p(xb - 2, 338, 383), p(-198, 307, 391), p(-220, 291, 414), p(-238, 315, 441)]
        elif i == 1:
            rings += [
                p(xb - 2, 329, 406),
                p(xb - 20, 296, 440),
                p(-115, 284, 446),
                p(-188, 287, 449),
                p(-230, 311, 457),
            ]
        elif i == 2:
            rings += [
                p(xb - 1, 345, 422),
                p(xb - 5, 305, 469),
                p(xb - 31, 271, 485),
                p(-78, 266, 487),
                p(-172, 264, 488),
                p(-216, 270, 480),
                p(-241, 310, 473),
            ]
        else:
            rings += [
                p(xb + 11, 339, 421),
                p(xb + 17, 304, 475),
                p(xb + 3, 271, 510),
                p(xb - 43, 247, 524),
                p(-44, 244, 524),
                p(-185, 240, 522),
                p(-250, 251, 513),
                p(-265, 276, 489),
                p(-266, 312, 481),
            ]
        path = harness.curve(rings, 5)
        tube(E, "V8_Exhaust_headers__pipe", ceramic, path, 21.5, 18)
        for t in (0.24, 0.54, 0.79):
            k = round(t * (len(path) - 1))
            axis = (path[k + 1] - path[k - 1]).normalized()
            band("V8_Header_Heat_Tint", oxide, path[k], axis, 21.95, 6, 18)
            torus(E, "V8_Header_Weld__ring", weld, path[k], 22, 1.05, axis, 18, 5)
    # Composite airbox end plate and sealed joints on both ducts.
    for j in (-1, 1):
        o = Vector((x - 399, 594 + 26 * j, s * 317))
        band("V8_Intake_Pin", dark, o, dx, 5, 12, 10)
        band("V8_Intake_Pin", steel, o - dx * 6, dx, 3.8, 3, 6)
