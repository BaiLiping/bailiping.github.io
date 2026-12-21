"""CCGT1 running gear. Dimensions in millimetres. See mechanical-notes.md."""
from kit import *
from harness import pipe as tube
import harness

E = "Pivot_V8_Engine"
C = "Pivot_Drivetrain_Chassis"
X = "Pivot_Exhaust_System"


def loft(p, n, m, stations, power=0.72, seg=20):
    """Sculpt closed sections normal to X. Each station is x, y, z, ry, rz."""
    if n.startswith("V8_Intake") and len(stations) > 3:
        # Smooth stations and section radii together on the molded carbon inlets.
        samples = []
        for i, (a, b) in enumerate(zip(stations, stations[1:])):
            prev = stations[max(0, i - 1)]
            nxt = stations[min(i + 2, len(stations) - 1)]
            d = b[0] - a[0]
            for j in range(5):
                t = j / 5
                samples.append(
                    tuple(
                        x
                        + (y - x) * t * t * (3 - 2 * t)
                        + d
                        * t
                        * (1 - t)
                        * ((1 - t) * (y - p) / (b[0] - prev[0]) - t * (r - x) / (nxt[0] - a[0]))
                        for x, y, p, r in zip(a, b, prev, nxt)
                    )
                )
        stations = samples + [stations[-1]]
        seg = 44
    v = []
    f = []

    def sc(t):
        return math.copysign(abs(t) ** power, t)

    for i, (x, y, z, ry, rz) in enumerate(stations):
        for j in range(seg):
            a = 2 * pi * j / seg
            v.append((x, y + ry * sc(cos(a)), z + rz * sc(sin(a))))
            if i:
                k = (i - 1) * seg + j
                l = (i - 1) * seg + (j + 1) % seg
                f.append((k, l, l + seg, k + seg))
    f.extend([tuple(reversed(range(seg))), tuple(range(len(v) - seg, len(v)))])
    shell = mesh(p, n, m, v, f, True)
    shell.data.polygons[-1].use_smooth = False
    shell.data.polygons[-2].use_smooth = False


def helix(p, n, m, a, b, radius=32, turns=7, wire=5):
    a = Vector(a)
    delta = Vector(b) - a
    u = delta.cross(Vector((1, 0, 0))).normalized()
    v = delta.normalized().cross(u)
    points = []
    for i in range(20 * turns + 1):
        t = i / 20
        points.append(
            tuple(a + delta * (t / turns) + radius * (u * cos(t * 2 * pi) + v * sin(t * 2 * pi)))
        )
    harness.tube(p, n, m, points, wire, 9)


def build():
    global carbon, alloy, steel, satin, black, bronze, copper, gold, rubber, cast
    carbon = mat("Carbon inlet housing", "#26292e", 0.38, 0.21)
    alloy = mat("Pressure cast alloy", "#adb3b9", 0.68, 0.37)
    steel = mat("Turned steel", "#c6ccd1", 0.88, 0.23)
    satin = mat("Brushed titanium", "#adaba6", 0.67, 0.32)
    cast = mat("Graphite castings", "#50565e", 0.57, 0.38)
    black = mat("Black anodized alloy", "#1c1e22", 0.52, 0.32)
    rubber = mat("Boots and hoses", "#151719", 0.09, 0.56)
    bronze = mat("Hot manifold", "#a47a57", 0.63, 0.37)
    copper = mat("Clutch friction plates", "#966c4c", 0.69, 0.36)
    gold = mat("Damper reservoir", "#d99728", 0.69, 0.28)
    engine()
    harness.build()
    import gearbox

    gearbox.build()
    chassis()
    import engine_bay

    engine_bay.build()
    for front in (False, True):
        suspension(front)


def engine():
    x = XR + 520
    import mechanical_details

    mechanical_details.assemble(x)
    mechanical_details.inlet_assembly(x, loft, carbon, black)
    for s in (-1, 1):
        a = (s * pi / 4, 0, 0)
        for i in range(4):
            xb = x + (i - 1.5) * 104 + s * 11
            cyl(E, "V8_Coil_packs__coil", black, (xb, 506, 245 * s), (xb, 555, 294 * s), 22, 10)
            box(E, "V8_Coil_plugs__plug", cast, (xb, 555, 294 * s), (42, 28, 52), 4, a)
            cyl(E, "V8_Fuel_injectors__feed", gold, (xb, 467, 86 * s), (xb, 571, 115 * s), 9, 12)
            tube(
                E,
                "V8_Intake_runners__port",
                cast,
                [(xb, 478, 116 * s), (xb, 541, 84 * s), (xb, 579, 67 * s), (xb, 621, 72 * s)],
                31,
                10,
            )
        cyl(
            E,
            "V8_Fuel_rails__rail",
            satin,
            (x - 222, 571, 115 * s),
            (x + 222, 571, 115 * s),
            15,
            12,
        )
        tube(
            E,
            "V8_Fuel_supply__hose",
            rubber,
            [
                (x + 212, 571, 115 * s),
                (x + 236, 565, 110 * s),
                (x + 257, 605, 149 * s),
                (x + 263, 605, 209 * s),
                (x + 264, 543, 273 * s),
                (x + 242, 473, 337 * s),
                (x + 234, 398, 342 * s),
                (x + 209, 296, 306 * s),
                (x + 183, 222, 242 * s),
            ],
            8,
            6,
        )
        # Paired scrolls and couplings.
        tx = x - 231
        ty = 402
        tz = 468 * s
        tube(
            E,
            "V8_Turbo_feeds__feed",
            carbon,
            [
                (tx + 109, ty, tz),
                (x - 72, 409, tz),
                (x + 49, 466, 505 * s),
                (x + 117, 525, 511 * s),
                (x + 119, 578, 476 * s),
                (x + 103, 603, 404 * s),
                (x + 48, 647, 272 * s),
            ],
            48,
            26,
        )
        for dx, y, z in [(112, 404, 468), (155, 414, 471)]:
            cyl(
                E,
                "V8_Turbo_clamps__clip",
                steel,
                (tx + dx, y, z * s),
                (tx + dx + 14, y + 3, (z + 4) * s),
                52,
                28,
            )
        tube(
            E,
            "V8_Turbo_lines__return",
            steel,
            [
                (tx + 52, 469, tz),
                (tx + 19, 526, 442 * s),
                (x + 166, 555, 377 * s),
                (x + 190, 415, 307 * s),
            ],
            9,
            6,
        )
        # Downpipes and rear branches. The final trim rings move with the rear fascia.
        tube(
            X,
            "Exhaust_Downpipes__tube",
            satin,
            [
                (tx - 108, ty, tz),
                (XR + 123, 411, 469 * s),
                (XR + 69, 433, 409 * s),
                (XR + 31, 450, 359 * s),
                (XR - 45, 450, 335 * s),
                (XR - 203, 432, 335 * s),
            ],
            43,
            16,
        )
        cyl(
            X,
            "Exhaust_Catalyst__can",
            satin,
            (XR - 199, 432, 335 * s),
            (XR - 422, 384, 335 * s),
            74,
            20,
        )
        for xa, xb, ya, yb, r1, r2 in [
            (-152, -200, 437, 432, 43, 74),
            (-421, -483, 384, 369, 74, 45),
        ]:
            cyl(
                X,
                "Exhaust_Transitions__cone",
                satin,
                (XR + xa, ya, 335 * s),
                (XR + xb, yb, 335 * s),
                r1,
                16,
                r2,
            )
        for dx in (200, 226, 392, 421):
            y = 432 - (dx - 200) * 0.216
            cyl(
                X,
                "Exhaust_Bands__clamp",
                steel,
                (XR - dx, y, 335 * s),
                (XR - dx - 8, y - 2, 335 * s),
                77,
                16,
            )
        tube(
            X,
            "Exhaust_Tailpipes__branch",
            satin,
            [
                (XR - 478, 369, 335 * s),
                (XR - 536, 346, 360 * s),
                (-1980, 311, 449 * s),
                (-2002, 292, 536 * s),
                (-2037, 277, 575 * s),
                (-2072, 277, 575 * s),
            ],
            46,
            16,
        )


def chassis():
    # Carbon floor and tapered passenger cell. Wheel cut-outs follow both axles.
    stations = [
        (-1810, 447),
        (-1680, 609),
        (-1080, 601),
        (-946, 781),
        (-659, 846),
        (520, 853),
        (844, 805),
        (969, 630),
        (1630, 604),
        (1790, 522),
        (1870, 443),
    ]
    loft(C, "Chassis_Undertray", carbon, [(x, 117, 0, 17, z) for x, z in stations], 0.17, 16)
    box(C, "Chassis_Carbon_cell", black, (139, 147, 0), (1370, 38, 1512), 18)
    box(C, "Chassis_Rear_bulkhead", carbon, (-559, 409, 0), (36, 547, 1330), 16)
    box(C, "Chassis_Front_bulkhead", black, (829, 309, 0), (28, 341, 1105), 12)
    box(C, "Chassis_Front_crash_beam", alloy, (1833, 253, 0), (94, 83, 1154), 10)
    for s in (-1, 1):
        loft(
            C,
            "Chassis_Sills__side",
            carbon,
            [
                (x, h, z * s, d, w)
                for x, h, z, d, w in (
                    (-998, 230, 601, 71, 63),
                    (-848, 244, 670, 105, 63),
                    (-563, 239, 675, 105, 59),
                    (618, 218, 675, 87, 56),
                    (786, 260, 670, 122, 57),
                    (959, 251, 546, 91, 70),
                )
            ],
            0.4,
            12,
        )
        tube(
            C,
            "Chassis_Coolant__run",
            cast,
            [
                (-943, 200, s * 575),
                (-698, 182, s * 655),
                (775, 182, s * 655),
                (920, 186, s * 525),
                (1636, 192, s * 483),
            ],
            16,
            8,
        )
        # Diagonal subframe braces and tubular lower rails.
        for a, b in [
            ((-566, 579, 557), (-1047, 464, 514)),
            ((-566, 172, 522), (-1047, 464, 514)),
            ((-566, 172, 522), (-1584, 194, 449)),
            ((-1047, 464, 514), (-1584, 194, 449)),
            ((-1584, 194, 449), (-1748, 494, 443)),
            ((-1047, 464, 514), (-1540, 544, 409)),
            ((-1540, 544, 409), (-1748, 494, 372)),
            ((826, 418, 494), (1383, 445, 348)),
            ((826, 175, 476), (1383, 445, 348)),
            ((826, 175, 476), (1833, 248, 512)),
            ((1383, 445, 348), (1833, 248, 512)),
        ]:
            cyl(
                C,
                "Chassis_Subframe__tube",
                satin,
                (a[0], a[1], s * a[2]),
                (b[0], b[1], s * b[2]),
                21,
                10,
            )
        # Forward heat exchangers and intake hoses.
        box(
            C,
            "Chassis_Radiators__core",
            cast,
            (1629, 253, 276 * s),
            (279, 59, 450),
            8,
            (0, 0, -0.34),
        )
        for i in range(16):
            box(
                C,
                "Chassis_Radiator_fins__core",
                black,
                (1637, 282, (66 + 28 * i) * s),
                (281, 12, 9),
                rot=(0, 0, -0.34),
            )
        for dx in (-120, 130):
            box(
                C,
                "Chassis_Header_tanks__header",
                alloy,
                (1638 + dx, 268 - dx * 0.35, 276 * s),
                (33, 81, 463),
                11,
                (0, 0, -0.34),
            )
    box(C, "Chassis_Front_bin", black, (1062, 295, 0), (399, 290, 719), 32)
    box(C, "Chassis_Service_panel", carbon, (1062, 440, 0), (385, 19, 711), 9)
    for s in (-1, 1):
        for xx in (922, 1195):
            cyl(C, "Chassis_Latches__latch", alloy, (xx, 449, 316 * s), (xx, 457, 316 * s), 18, 14)
            cyl(
                C,
                "Chassis_Latches_studs__bolt",
                black,
                (xx, 457, 316 * s),
                (xx, 460, 316 * s),
                8,
                6,
            )
        tube(
            C,
            "Chassis_Radiator_feeds__hose",
            rubber,
            [
                (1518, 293, s * 495),
                (1438, 241, s * 500),
                (1332, 232, s * 495),
                (1282, 226, 488 * s),
                (1214, 202, 458 * s),
                (978, 156, 462 * s),
            ],
            25,
            10,
        )
        box(C, "Chassis_Service_panel_edge__trim", cast, (1062, 455, 347 * s), (359, 19, 14), 6)


def suspension(front):
    x, y, z = (XF, RF, ZF) if front else (XR, RR, ZR)
    # The upper transverse damper spans the two rocker arms.
    px = x + 85 if front else x - 140
    py = 465 if front else 555
    width = 360 if front else 410

    def axle(n, m, start, end, r, r2=None):
        cyl(C, "Suspension_Triplex_" + n + "__axial", m, (px, py, start), (px, py, end), r, 16, r2)

    if front:
        axle("rod", steel, -width, width, 14)
        axle("sleeve", alloy, -161, 52, 36)
        axle("barrel", satin, -44, 170, 39)
        axle("collar", black, 61, 237, 33)
        axle("reservoir", alloy, 193, 245, 30)
        axle("rod", alloy, -211, -142, 22, 32)
        axle("sleeve", steel, -105, -83, 41)
        axle("sleeve", steel, 29, 53, 41)
        for dz in (-159, -80, 48, 57, 195, 244):
            axle("clips", steel, dz, dz + 8, 43)
        helix(C, "Suspension_Triplex_spring__coil", black, (px, py, 63), (px, py, 244), 39, 7, 5)
    rack = x + 142 if front else x - 160
    cyl(
        C, "Suspension_Steering_rack__rack", cast, (rack, y - 28, -466), (rack, y - 28, 466), 26, 14
    )
    for s in (-1, 1):

        def pt(xx, yy, zz):
            return (xx, yy, s * zz)

        node = "Pivot_Corner_" + ("F" if front else "R") + ("L" if s < 0 else "R")
        hub = z - 109
        cyl(
            node,
            "Suspension_Upright",
            cast,
            pt(x, y - 118, hub - 18),
            pt(x, y + 120, hub - 18),
            31,
            12,
        )
        cyl(node, "Suspension_Bearing", alloy, pt(x, y, hub - 44), pt(x, y, z), 54, 16)
        # Double wishbones terminate at the upright, preserving the chassis pivot.
        for a in (-1, 1):
            for b in (-1, 1):
                inside = pt(x + a * (198 if b > 0 else 243), y + b * 112, 425)
                outside = pt(x, y + b * 102, hub - 18)
                cyl(
                    C, "Suspension_Wishbones__link", satin, inside, outside, 16 if b > 0 else 21, 10
                )
                cyl(
                    C,
                    "Suspension_Bushings__liner",
                    black,
                    pt(inside[0] - 23, inside[1], 425),
                    pt(inside[0] + 23, inside[1], 425),
                    25,
                    10,
                )
            cyl(
                C,
                "Chassis_Wishbone_mounts__support",
                cast,
                pt(x + a * 243, y - 112, 425),
                pt(x + a * 198, y + 112, 425),
                19,
                10,
            )
            cyl(
                C,
                "Chassis_Wishbone_mounts__base",
                cast,
                pt(x + a * 243, y - 112, 425),
                pt(x + a * 253, 128, 408),
                21,
                10,
            )
        cyl(
            node,
            "Suspension_Steering_arm",
            cast,
            pt(x, y - 20, hub - 18),
            pt(x + (-86 if not front else 86), y, hub - 11),
            15,
            10,
        )
        cyl(
            C,
            "Suspension_Tie_rods__rod",
            steel,
            pt(rack, y - 28, 436),
            pt(x + (-86 if not front else 86), y, hub - 11),
            9,
            8,
        )
        # Machined rocker, braced to the lateral third damper.
        rocker = pt(px, py, width)
        for h in (py - 19, py + 19) if front else ():
            cyl(C, "Suspension_Rockers__truss", alloy, pt(px, h, width), pt(px, py, 190), 9, 8)
        for h in (py - 49, py):
            cyl(
                C,
                "Suspension_Spring_pivots__boss",
                alloy,
                pt(px - 23, h, width),
                pt(px + 23, h, width),
                20,
                10,
            )
            cyl(
                C,
                "Suspension_Studs__hex",
                satin,
                pt(px - 29, h, width),
                pt(px + 29, h, width),
                12,
                6,
            )
        cyl(
            C,
            "Suspension_Pushrods__pushrod",
            satin,
            pt(px, py - 39, width),
            pt(x, y - 104, hub - 32),
            14,
            10,
        )
        cyl(C, "Suspension_Brackets__rocker", alloy, pt(px, py - 58, width), rocker, 19, 10)
        # Inboard spring and reservoir. Bright anodized cylinders flank the Triplex in the bay.
        a = pt(px, py - 118, 169)
        b = pt(px, py - 50, width)
        cyl(C, "Suspension_Damper_shaft__shaft", steel, a, b, 16, 12)
        cyl(C, "Suspension_Dampers__body", cast, a, pt(px, py - 80, 294), 31, 14)
        cyl(C, "Suspension_Damper_seats__collar", alloy, a, pt(px, py - 111, 184), 44, 14)
        helix(C, "Suspension_Springs__spring", black, a, b, 40, 7, 6)
        da = pt(px - 39, py - 98, 130)
        db = pt(px - 39, py - 58, 267)
        for t in (0.1, 0.14, 0.81, 0.92):
            d = Vector(da).lerp(Vector(db), t)
            cyl(
                C, "Suspension_Reservoir_clips__band", black, d, d + Vector((0, 1, 3 * s)), 23.7, 14
            )
        cyl(C, "Suspension_Damper_shoes__collar", alloy, b, pt(px, py - 54, width - 17), 44, 14)
        cyl(C, "Suspension_Reservoirs__gas", gold, da, db, 23, 16)
        cyl(C, "Suspension_Reservoir_caps__cap", alloy, da, a, 19, 12)
        cyl(C, "Suspension_Reservoir_trim__end", cast, db, pt(px - 39, py - 56, 276), 24, 14)
        if not front:
            cyl(C, "Chassis_Halfshafts__shaft", steel, pt(x, y, 55), pt(x, y, hub), 18, 12)
            for h in (161, hub - 66):
                cyl(C, "Chassis_CV_joints__joint", cast, pt(x, y, h - 24), pt(x, y, h + 24), 47, 16)
                for i in range(4):
                    dh = h + (24 + 11 * i) * (1 if h == 161 else -1)
                    cyl(
                        C,
                        "Chassis_CV_boots__rib",
                        rubber,
                        pt(x, y, dh - 5),
                        pt(x, y, dh + 5),
                        42 - 3 * i,
                        12,
                    )
