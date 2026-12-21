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
    global thermal, cast, alloy, cam, steel, satin, dark, panel, machined, ceramic, housing, bronze, rubber
    cast = mat("Aluminium crankcase", "#858c91", 0.65, 0.43)
    alloy = mat("Cast aluminium ribs", "#bac1c5", 0.7, 0.39)
    cam = mat("Anodised cam cover", "#2c323b", 0.58, 0.33)
    steel = mat("Cap screws", "#d0d5df", 0.83, 0.24)
    satin = mat("Tumbled stainless", "#a9a69d", 0.73, 0.34)
    dark = mat("Machined relief", "#101218", 0.3, 0.51)
    panel = mat("Black timing covers", "#4d545c", 0.55, 0.37)
    machined = mat("Bearing race", "#ced2d6", 0.81, 0.22)
    ceramic = mat("Thermal barrier", "#938575", 0.7, 0.43)
    housing = mat("Compressor casting", "#91989c", 0.57, 0.44)
    bronze = mat("Turbine casting", "#865b3e", 0.6, 0.41)
    rubber = mat("Accessory belt EPDM", "#181b20", 0.14, 0.47)
    thermal = mat("Heat shield emboss", "#ae9771", 0.76, 0.39)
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
    # Broad moulded carbon covers with a recessed central plug channel.
    lid = mat("Carbon_twill_cam", "#30343a", 0.33, 0.23)
    gold = mat("Yellow zinc fasteners", "#bea25e", 0.78, 0.26)
    case(
        "V8_Cam_covers",
        lid,
        p,
        [
            (324, -122),
            (336, -126),
            (365, -117),
            (385, -96),
            (392, -71),
            (389, -43),
            (376, -35),
            (366, -28),
            (366, 28),
            (376, 35),
            (389, 43),
            (392, 71),
            (385, 96),
            (365, 117),
            (336, 126),
            (324, 122),
        ],
        -238,
        238,
        15,
    )
    for side in (-1, 1):
        for v, w in [(327, 125), (362, 118)]:
            cyl(E, "V8_Cam_Lip__", panel, p(-233, v, w * side), p(233, v, w * side), 2.7, 8)
        for j in range(5):
            u = (j - 2) * 104
            o = p(u, 382, side * 98)
            band("V8_Cam_Recess", dark, o, n, 12, 8, 12)
            band("V8_Cam_Washer", satin, o + n * 5, n, 10, 3, 12)
            band("V8_Cam_Nut", gold, o + n * 8, n, 7, 6, 6)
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
        for j in range(5):
            u = (j - 2) * 104
            # Vertical ribs on the exposed upper side of each head.
            cyl(E, "V8_Head_Web__", cast, p(u, 210, h * 114), p(u, 315, h * 125), 8, 9)
        for j in (-1, 1):
            band("V8_Cam_Bearing", alloy, d(j * 221, y, z), dx, 36, 13, 22)
        band("V8_Cam_Nose", panel, b, dx, 33, 17, 28)
        band("V8_Cam_Nose_Bezel", alloy, b + dx * 8, dx, 29, 4, 26)
        band("V8_Cam_Plug", dark, b + dx * 10, dx, 24, 4, 22)
        bolt("V8_Cam_Plug", b + dx * 12, dx, 12)
    # Cast timing chest on each end, nested shoulder and trussed bearing pockets.
    for end in (-1,):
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


def accessories(x):
    """Asymmetric two-plane front drive from the factory Jesko V8 walk-through
    and complete engine photograph. Pulley radii and centres estimated from both."""
    gold = mat("Yellow zinc fasteners", "#bea25e", 0.78, 0.26)
    acetal = mat("Anodized sheaves", "#16181b", 0.48, 0.29)
    copper = mat("Alternator winding", "#994d2d", 0.5, 0.4)

    def p(a, y, z):
        return Vector((x + a, y, z))

    # Ribbed main timing plate, with one continuous, shallow rim around each side.
    outline = [
        (183, -112),
        (212, -136),
        (266, -204),
        (365, -277),
        (414, -333),
        (502, -249),
        (594, -133),
        (571, -109),
        (521, -104),
        (478, -83),
        (447, 0),
        (478, 83),
        (521, 104),
        (571, 109),
        (594, 133),
        (502, 249),
        (414, 333),
        (365, 277),
        (266, 204),
        (212, 136),
        (183, 112),
    ]
    case("V8_Timing_Front_Plate", cast, p, [(y, z) for y, z in outline], 231, 255, 11)
    tube(E, "V8_Timing_Perimeter", alloy, [p(255, y, z) for y, z in outline], 4, 8, True)
    for i in [0, 2, 4, 6, 7, 9, 11, 13, 14, 16, 18, 20]:
        y, z = outline[i]
        o = p(254, y, z)
        band("V8_Timing_Tower", cast, o, dx, 13, 18, 14)
        band("V8_Timing_Stud", gold, o + dx * 10, dx, 7, 7, 6)
    # Three-way mounting lugs near each bank, chamfered bosses and cast ribs.
    for sign in (-1, 1):
        for y, z in [(477, 195), (393, 252), (520, 151)]:
            center = p(256, y, z * sign)
            for i in range(3):
                a = tau * i / 3
                cyl(
                    E,
                    "V8_Timing_Radial_Web__",
                    alloy,
                    center,
                    center + Vector((0, 21 * cos(a), 21 * sin(a))),
                    3,
                    6,
                )
            band("V8_Timing_Boss", alloy, center, dx, 10, 15, 12)
            band("V8_Timing_Bore", dark, center + dx * 8, dx, 5, 2, 10)

    def wrap(pulleys, depth, w, profile=4):
        # Common external tangent round consecutive wheels.
        strips = []

        def tangent(a, b):
            dy = b[0] - a[0]
            dz = b[1] - a[1]
            return atan2(dz, dy) - acos((a[2] - b[2]) / hypot(dy, dz))

        for i, (y, z, r) in enumerate(pulleys):
            a = tangent(pulleys[i - 1], pulleys[i])
            b = tangent(pulleys[i], pulleys[(i + 1) % len(pulleys)])
            span = (b - a) % tau
            if span > pi * 1.1:
                span -= tau
            for j in range(13):
                angle = a + span * j / 12
                strips.append(
                    [
                        p(depth + u, y + (r + v) * cos(angle), z + (r + v) * sin(angle))
                        for u, v in [
                            (-w, 1),
                            (-w, profile),
                            (-w + 1, profile + 1),
                            (w - 1, profile + 1),
                            (w, profile),
                            (w, 1),
                        ]
                    ]
                )
        sweep(E, "V8_Drive_belt__strap", rubber, strips, len(strips[0]), closed=True, caps=False)
        for k in (2, 3):
            tube(E, "V8_Drive_belt_Edge__", panel, [q[k] for q in strips], 0.6, 5, True)

    def pulley(o, r, finish, vented=False):
        band("V8_Accessory_drive", acetal, o, dx, r, 19, 32)
        ring(
            "V8_Accessory_Pulley",
            finish,
            o,
            r,
            [(-10, 0.94), (-8, 1.03), (8, 1.03), (10, 0.98), (12, 0.81), (12, 0.68), (10, 0.6)],
            32,
        )
        for k in (-8, -4, 0, 4, 8):
            band("V8_Accessory_drive_ribs", rubber, o + dx * k, dx, r + 1.3, 1.6, 24)
        if vented:
            for j in range(10):
                a = tau * j / 10
                t = Vector((0, cos(a), sin(a)))
                c1 = o + t * r * 0.65 + dx * 12
                band("V8_Accessory_Recess", dark, c1, dx, r * 0.157, 2, 10)
        band("V8_Accessory_Hub", finish, o + dx * 12, dx, 0.39 * r, 5, 18)
        band("V8_Accessory_Stud", gold, o + dx * 16, dx, 0.20 * r, 6, 6)
        band("V8_Accessory_Key", dark, o + dx * 19, dx, 0.087 * r, 1.2, 6)

    # Central coolant pump, tensioner and compressor. Upper vented alternator
    # sits in front of the Y plenum in the complete Jesko power-unit portrait.
    pulleys = [(619, 1, 29), (500, 138, 33), (296, 212, 51), (307, 0, 65), (481, -27, 62)]
    for j, (y, z, r) in enumerate(pulleys):
        o = p(268, y, z)
        band("V8_Accessory_axle", cast, o - dx * 25, dx, max(22, r * 0.48), 60, 16)
        pulley(o, r, acetal, j in (3, 4))
    wrap(pulleys, 267, 8)
    for j in range(4):
        a = tau * j / 4
        band("V8_Pump_Bolt", gold, p(284, 481 + 32 * sin(a), -27 + 32 * cos(a)), dx, 6.5, 7, 6)
    # The second triangular belt sits ahead of the crank pulley.
    second = [(345, -129, 26), (307, 0, 30), (255, -274, 41)]
    for j, (y, z, r) in enumerate(second):
        o = p(285, y, z)
        band("V8_Accessory_Spindle", cast, o - dx * 23, dx, r * 0.6, 50, 16)
        pulley(o, r, acetal if j == 2 else satin, j == 2)
    wrap(second, 285, 5, 3)
    case(
        "V8_Accessory_Left_Stay",
        panel,
        p,
        [(202, -247), (228, -305), (278, -306), (336, -132), (282, -80), (254, -124)],
        214,
        249,
        8,
    )
    # Offset tensioner arm with polished gussets and spring drum.
    pulley(p(270, 385, 106), 31, panel)
    band("V8_Tensioner_Hub", alloy, p(267, 438, 213), dx, 46, 37, 28)
    cover = [(476, 200), (463, 239), (422, 252), (367, 115), (380, 85), (403, 95)]
    case("V8_Tensioner", alloy, p, cover, 278, 289, 11)
    for k in (-1, 0, 1):
        cyl(E, "V8_Tensioner_Flute__", cast, p(289, 432 + k * 12, 193), p(289, 393 + k * 6, 117), 3.7, 7)
    band("V8_Tensioner_Cap", acetal, p(289, 438, 213), dx, 29, 5, 22)
    band("V8_Tensioner_Insert", cast, p(293, 438, 213), dx, 21, 5, 20)
    bolt("V8_Tensioner", p(295, 438, 213), dx, 9)
    bolt("V8_Tensioner", p(289, 385, 106), dx, 8)
    # The alternator has exposed ventilation slots, backing winding and bezel.
    oc = p(228, 619, 1)
    band("V8_Alternator_Core", dark, oc, dx, 60, 55, 32)
    band("V8_Alternator_Windings", copper, oc + dx * 20, dx, 50, 12, 32)
    for w in (-23, 23):
        torus(E, "V8_Alternator_Frame__", alloy, oc + dx * w, 62, 5, "x", 40, 8)
    for i in range(16):
        a = tau * i / 16
        rv = Vector((0, cos(a), sin(a)))
        b = oc + rv * 62 + dx * 24
        cyl(E, "V8_Alternator_Ribs__", alloy, b, oc + dx * 26 + rv * 25, 3, 7)
        cyl(E, "V8_Alternator_Cage__", alloy, b, b - dx * 48, 3.8, 7)
        if i % 4 == 0:
            bolt("V8_Alternator", b, dx, 5)
    # Vented rear face visible with the manifold pulled off.
    band("V8_Alternator_Back", panel, oc - dx * 28, dx, 42, 6, 26)
    band("V8_Alternator_Back_Seal", dark, oc - dx * 32, dx, 34, 4, 22)
    band("V8_Alternator_Journal", satin, oc - dx * 34, dx, 14, 5, 16)
    for i in range(12):
        a = tau * i / 12
        r = Vector((0, cos(a), sin(a)))
        cyl(E, "V8_Alternator_Back_Ribs__", alloy, oc - dx * 26 + r * 62, oc - dx * 29 + r * 36, 3.8, 7)
    bolt("V8_Alternator_Rear_Stud", oc - dx * 37, -dx, 9)
    torus(E, "V8_Alternator_Ring", satin, oc + dx * 26, 44, 2.4, "x", 32, 6)
    for s in (-1, 1):
        cyl(E, "V8_Alternator_Bracket__", alloy, p(224, 612, 58 * s), p(236, 523, 91 * s), 12, 12)
        bolt("V8_Alternator_Foot", p(245, 530, s * 91), dx, 8)
    # Raised shield detail on the front of the timing case.
    origin = p(257, 417, -176)
    contour = [(0, 49), (-35, 33), (-30, -9), (-19, -36), (0, -55), (19, -36), (30, -9), (35, 33)]
    tube(E, "V8_Timing_Shield", machined, [origin + Vector((0, v, u)) for u, v in contour], 2, 6, True)
    for i, w in enumerate((31, 31, 29, 27, 24, 17, 10)):
        y = 33 - i * 11
        tube(
            E,
            "V8_Timing_Diamonds__",
            alloy,
            [
                origin + Vector((0, y - 7, -w)),
                origin + Vector((0, y, 0)),
                origin + Vector((0, y - 7, w)),
            ],
            1.45,
            6,
        )
    cyl(E, "V8_Timing_Shield_Spine", alloy, origin - up * 52, origin + up * 47, 1.6, 7)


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
            a = (pi if warm or s > 0 else 0) + s * t * tau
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
        for j in range(8 if warm else 0):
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
    # The Jesko family compressor has a circular perforated anti-surge inlet,
    # rough-cast scroll and tangential exit visible from the front. Behind the
    # bellmouth the pressure line turns back toward a side cooler connection.
    gold = mat("Yellow zinc fasteners", "#bea25e", 0.78, 0.26)
    inlet = c + dx * 54
    for i in range(18):
        t = tau * (i + 0.5) / 18
        pos = inlet + Vector((55.4, 53.8 * cos(t), 53.8 * sin(t)))
        band("V8_Turbo_Surge_Port", dark, pos, dx, 4.7, 1.1, 10)
        torus(E, "V8_Turbo_Port_Lip__", satin, pos, 4.9, 0.75, "x", 10, 4)
    for i in range(3):
        t = tau * i / 3 + 0.21
        bolt("V8_Turbo_Key", inlet + Vector((38, 72 * cos(t), 72 * sin(t))), dx, 4.7)
    # Opposed exits reflect the handed installation on the accessory-drive photograph.
    loc = lambda u, v, w: inlet + Vector((u, v, s * w))
    sy = -1 if s == 1 else 1
    exit_points = [loc(0, sy * 61, -12), loc(0, sy * 65, 31), loc(2, sy * 74, 88), loc(4, sy * 83, 131)]
    tube(E, "V8_Turbo_Compressor_Outlet__", housing, harness.curve(exit_points, 4), 33, 22)
    tip = exit_points[-1]
    slope = Vector((0.02, sy * 0.19, s)).normalized()
    for d, r, h, m in [
        (-16, 35, 3, alloy),
        (-6, 35, 4, satin),
        (0, 34, 11, housing),
        (11, 34.8, 13, rubber),
        (21, 36, 6, steel),
        (30, 33, 13, rubber),
    ]:
        band("V8_Turbo_Outlet_Collar", m, tip + d * slope, slope, r, h, 22)
    # Ears on the outboard clamp hold the pinch bolt clear of the pipe wall.
    q = tip + slope * 21 + dx * 36
    box(E, "V8_Turbo_Clamp_Lug__", steel, q, (10, 22, 10), 2)
    bolt("V8_Turbo_Clamp", q + up * 11, up, 4)
    # Intercooler-side coupling at the outer edge of the engine assembly.
    ring_axis = slope
    # Roll the end of the sleeve back into the shadowed throat.
    u = ring_axis.cross(dx).normalized()
    sleeve = [
        [tip + slope * h + r * (u * cos(tau * j / 24) + dx * sin(tau * j / 24)) for j in range(24)]
        for h, r in [(36, 31), (37, 30), (38, 29), (37, 28)]
    ]
    sweep(E, "V8_Turbo_Coupling_Roll__", satin, sleeve, 24, caps=False)
    band("V8_Turbo_Coupling", dark, tip + slope * 37, slope, 28, 1, 24)
    torus(E, "V8_Turbo_Coupling_Rim__", steel, tip + slope * 37, 31, 1.4, slope, 26, 6)
    # The thermal wrap trails the turbine backplate and leaves the shaft exposed.
    neck = c - dx * 54
    ring(
        "V8_Turbo_Turbine_Blanket",
        thermal,
        neck,
        1,
        [(-32, 67), (-29, 76), (-22, 94), (-8, 100), (10, 100), (23, 94), (27, 80)],
        32,
    )
    for a0 in (-22, 16):
        torus(E, "V8_Turbo_Blanket_Tie__", satin, neck + dx * a0, 96, 2.1, "x", 36, 6)
    for j in range(12):
        t = tau * j / 12
        r = Vector((0, cos(t), sin(t)))
        tube(
            E,
            "V8_Turbo_Blanket_Crimp__",
            alloy,
            [neck + dx * i + r * v for i, v in [(-24, 94), (-12, 99), (0, 101), (12, 100), (22, 95)]],
            1.2,
            5,
        )
    for j in range(8):
        t = tau * (j + 0.5) / 8
        pos = neck + Vector((-55, 55 * cos(t), 55 * sin(t)))
        band("V8_Turbo_Stud_Cap", gold, pos - dx * 3.5, dx, 4, 2, 6)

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

        # Follow each header around the bend instead of piercing one shield
        # with all four branches. Corrugated rings describe the foil blanket.
        start = 3
        end = min(len(path) - 5, 17 + 2 * i)
        jacket = path[start:end]
        radii = [25.5 + 1.55 * (j % 2) for j in range(len(jacket))]
        tube(E, "V8_Exhaust_Shield__", thermal, jacket, radii, 18)
        for j in (1, len(jacket) - 2):
            axis = (jacket[j + 1] - jacket[j - 1]).normalized()
            band("V8_Exhaust_Strap", satin, jacket[j], axis, 27.2, 5.5, 18)
        seam = [pt + Vector((21.5, 0, 15 * s)) for pt in jacket[2:-2]]
        tube(E, "V8_Exhaust_Sewn_Edge__", oxide, seam, 1.1, 5)


def inlet_assembly(x, loft, carbon, black):
    """Match the two separate upper ducts, stepped centre saddle and hollow cooling outlets
    visible in the CCGT1 rear-bay frames at 13:39, 13:45 and 24:55."""
    lacquer = mat("Carbon inlet clearcoat", "#23272b", 0.38, 0.19)
    lip = mat("Carbon inlet return", "#16191e", 0.36, 0.27)
    cap = mat("Anodized cap", "#171a1f", 0.59, 0.26)
    logo = mat("Ghost emblem silver", "#d2d6dc", 0.48, 0.24)
    vx = Vector((1, 0, 0))

    def point(a, y, z):
        return Vector((x + a, y, z))

    def signed(t, w):
        return copysign(abs(t) ** w, t)

    # Central spine, separate from the transverse manifold that carries the wordmark.
    loft(
        E,
        "V8_Intake_roof_duct",
        lacquer,
        [
            (x + u, y, 0, ry, rz)
            for u, y, ry, rz in [
                (-209, 719, 34, 103),
                (-191, 726, 45, 111),
                (-161, 734, 51, 116),
                (-73, 743, 52, 124),
                (74, 748, 53, 128),
                (204, 748, 48, 124),
                (245, 744, 43, 117),
                (254, 742, 39, 112),
            ]
        ],
        0.49,
    )
    for u, y, ry, rz in [(-181, 729, 49, 114), (245, 744, 44, 118)]:
        tube(
            E,
            "V8_Intake_Collar__",
            black,
            [
                point(u, y + ry * signed(cos(a * pi / 20), 0.49), rz * signed(sin(a * pi / 20), 0.49))
                for a in range(40)
            ],
            2.1,
            6,
            True,
        )

    # Flanged inlet with a recessed cellular screen and a rolled black rim.
    def mouth(u, r):
        return [
            point(
                u,
                742 + 37 * r * signed(cos(i * pi / 20), 0.54),
                109 * r * signed(sin(i * pi / 20), 0.54),
            )
            for i in range(40)
        ]

    sweep(
        E,
        "V8_Intake_Bellmouth",
        lip,
        [
            mouth(u, r)
            for u, r in [(251, 1.05), (256, 1.04), (259, 1), (260, 0.96), (259, 0.93), (255, 0.92)]
        ],
        40,
        caps=False,
    )
    sweep(E, "V8_Intake_Screen", dark, [mouth(254, 0.94), mouth(255, 0.94)], 40)
    for j in range(-9, 10):
        z = j * 10
        h = 31 * pow(max(0, 1 - pow(abs(z) / 100, 3.8)), 0.27)
        cyl(E, "V8_Intake_Screen_Bars__", panel, point(256, 742 - h, z), point(256, 742 + h, z), 1, 6)
    for j in range(-2, 3):
        v = j * 10
        w = 95 * pow(max(0, 1 - pow(abs(v) / 33, 3.8)), 0.27)
        cyl(E, "V8_Intake_Screen_Grid__", panel, point(256, 742 + v, -w), point(256, 742 + v, w), 1, 6)

    # A shallow raised arch over the two free-standing carbon outlets. The crossing
    # ridge and its underside are bowed vertically, so that the middle clears the cap.
    rows = []
    for i in range(29):
        f = (1 - cos(pi * i / 28)) * 0.5
        a = -394 + 205 * f
        cy = 644 + 85 * f + 8 * sin(f * pi)
        ry = 19 + 12 * sin(f * pi) ** 0.66
        rz = 136 + 20 * sin(f * pi * 0.7)
        row = []
        for j in range(40):
            angle = tau * j / 40
            side = signed(sin(angle), 0.64)
            row.append(point(a, cy + ry * signed(cos(angle), 0.64) - 15 * side**4, rz * side))
        rows.append(row)
    sweep(E, "V8_Intake_bridge", carbon, rows, 40)
    tube(E, "V8_Intake_Saddle_Joint", lip, rows[-1], 2, 6, True)
    # CCGT1 centre Ghost plate and the cast Y fitting below it.
    o = point(-330, 555, 0)
    cyl(E, "V8_Water_Distributor", alloy, o - up * 49, o + up * 2, 36, 22, 44)
    ball(E, "V8_Water_Crossing", cast, o - up * 22, (42, 42, 45), 20, 11)
    band("V8_Water_Neck", satin, o, up, 39, 6, 24)
    band("V8_Water_Cap", cap, o + up * 21, up, 34, 45, 28)
    for i in range(16):
        a = tau * i / 16
        o1 = o + Vector((32 * cos(a), 20, 32 * sin(a)))
        band("V8_Water_Cap_Flutes", black, o1, up, 4.7, 40, 9)
    box(E, "V8_Water_Cap_Badge", cap, o + Vector((-33, 22, 0)), (10, 52, 54), 4)
    outline = [
        (-21, 10),
        (-13, 6),
        (-10, 6),
        (-6, 13),
        (-3, 15),
        (3, 15),
        (9, 10),
        (15, 14),
        (19, 10),
        (21, 6),
        (21, -6),
        (18, 1),
        (15, 0),
        (13, -5),
        (9, -1),
        (7, -4),
        (9, -12),
        (16, -23),
        (7, -18),
        (-1, -10),
        (-7, -3),
        (-9, -7),
        (-14, -4),
        (-11, -12),
        (-18, -6),
        (-21, 0),
    ]
    plate = [o + Vector((-39, 26 + v, u)) for u, v in outline]
    mesh(E, "V8_Water_Cap_Ghost", logo, plate, [tuple(range(len(plate)))])
    for s in (-1, 1):
        vz = Vector((0, 0, s))

        def p(a, y, z):
            return point(a, y, z * s)

        harness.pipe(
            E,
            "V8_Water_Outlet__",
            alloy,
            [p(-320, 539, 11), p(-324, 549, 56), p(-305, 540, 80), p(-274, 506, 97), p(-242, 462, 99)],
            17,
            14,
        )
        band("V8_Water_Outlet_Ring", satin, p(-323, 549, 43), vz, 21, 9, 16)
        # Diagonal airboxes below the scoop. Both raised shells narrow towards
        # the central plenum. The wide rear cap has a horizontal parting line.
        sections = [
            (-472, 575, 330, 2, 2),
            (-470, 575, 330, 18, 23),
            (-460, 577, 330, 43, 53),
            (-438, 580, 331, 65, 75),
            (-403, 582, 331, 79, 90),
            (-346, 588, 330, 85, 101),
            (-292, 598, 320, 85, 108),
            (-238, 621, 303, 79, 110),
            (-190, 647, 277, 67, 103),
            (-119, 685, 231, 55, 89),
            (-46, 713, 190, 49, 78),
            (5, 734, 149, 43, 74),
            (53, 748, 95, 34, 65),
        ]
        loft(
            E,
            "V8_Intake_airboxes__box",
            lacquer,
            [(x + u, y, s * z, a, b) for u, y, z, a, b in sections],
            0.72,
        )
        for t in (-1, 1):
            # The seam follows the broad rear mould, including the outer dome.
            path = [p(u, y - 1, z + t * b) for u, y, z, a, b in sections[:8]]
            harness.pipe(E, "V8_Intake_Airbox_Seam__", lip, path, 1.5, 6)
        for u, y, z in [(-410, 593, 420), (-319, 605, 433), (-248, 623, 413)]:
            band("V8_Intake_Screw_Seat", cap, p(u, y, z - 4), vz, 6, 10, 12)
            bolt("V8_Intake_Screws", p(u, y, z), vz, 3.7)
        for u, y, z, ry, rz in [(-346, 588, 330, 85, 101), (-46, 713, 190, 49, 78)]:
            tube(
                E,
                "V8_Intake_Seals__",
                lip,
                [
                    p(
                        u,
                        y + (ry + 0.5) * signed(cos(a * pi / 22), 0.72),
                        z + (rz + 0.5) * signed(sin(a * pi / 22), 0.72),
                    )
                    for a in range(44)
                ],
                1.35,
                6,
                True,
            )

        # Distinct hollow rectangular downward outlets on either side of the
        # wordmark, seen between the large diagonal boxes and the X brace.
        def section(a, y, z, ry, rz, f=1):
            return [
                p(
                    a,
                    y + ry * f * signed(cos(tau * j / 24), 0.4) + 7 * signed(sin(tau * j / 24), 0.4),
                    z + rz * f * signed(sin(tau * j / 24), 0.4),
                )
                for j in range(24)
            ]

        ends = [
            (-487, 560, 185, 10, 34),
            (-482, 562, 184, 11, 35),
            (-420, 601, 166, 17, 31),
            (-364, 636, 149, 21, 28),
            (-307, 684, 139, 25, 30),
            (-224, 722, 133, 22, 32),
            (-190, 727, 134, 17, 30),
        ]
        duct = [section(*q) for q in ends]
        sweep(E, "V8_Intake_Side_Outlet__", carbon, duct, 24, caps=False)
        sweep(E, "V8_Intake_Outlet_Liner__", dark, [section(*q, 0.85) for q in ends[:3]], 24, caps=False)
        sweep(
            E,
            "V8_Intake_Rolled_Outlet__",
            lip,
            [section(*ends[0], f) for f in (1.03, 0.82)],
            24,
            caps=False,
        )
        tube(E, "V8_Intake_Outlet_Seam__", black, duct[3], 1.6, 6, True)
        # Coupling from the outer charge pipe to each broad inlet. A cast
        # throttle body under the forward lip feeds a flanged split collector.
        harness.pipe(
            E,
            "V8_Intake_Branch__",
            carbon,
            [p(49, 647, 276), p(42, 661, 246), p(38, 679, 221), p(49, 712, 174), p(55, 732, 127)],
            48,
            22,
        )
        direction = Vector((0.12, 0.52, -s)).normalized()
        o = p(44, 666, 231)
        for h, r, w, m in [(-7, 50, 5, satin), (0, 56, 11, cast), (10, 56, 8, alloy), (18, 52, 6, dark)]:
            band("V8_Intake_Throttle_Body", m, o + direction * h, direction, r, w, 26)
        cappt = o + Vector((48, 2, 8 * s))
        box(E, "V8_Intake_Throttle_Motor__", panel, cappt, (43, 47, 63), 9)
        for k in (-1, 1):
            bolt("V8_Intake_Throttle_Fastening", cappt + Vector((21, 11 * k, 15 * s * k)), vx, 4)
        # Carbon plenum under the scoop and the inner runner couplings.
        loft(
            E,
            "V8_Intake_Manifold__",
            black,
            [
                (x + u, y, 77 * s, r, h)
                for u, y, r, h in [
                    (-235, 672, 23, 41),
                    (-211, 674, 37, 56),
                    (-112, 680, 43, 60),
                    (128, 685, 45, 64),
                    (191, 679, 42, 64),
                    (211, 676, 24, 51),
                ]
            ],
            0.64,
        )
        harness.pipe(
            E,
            "V8_Intake_Manifold_Neck__",
            carbon,
            [
                p(182, 679, 75),
                p(192, 686, 132),
                p(192, 677, 185),
                p(182, 674, 237),
                p(124, 666, 261),
                p(63, 661, 242),
            ],
            34,
            18,
        )
        for u, y, z in [(151, 672, 249), (169, 674, 244)]:
            band("V8_Intake_Feed_Union", steel, p(u, y, z), Vector((1, 0.13, -0.29 * s)), 36, 4, 20)
