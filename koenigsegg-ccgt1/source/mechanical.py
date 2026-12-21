"""CCGT1 running gear. Dimensions in millimetres. See mechanical-notes.md."""
from kit import *

E = "Pivot_V8_Engine"
C = "Pivot_Drivetrain_Chassis"
X = "Pivot_Exhaust_System"


def loft(p, n, m, stations, power=0.72, seg=20):
    """Sculpt closed sections normal to X. Each station is x, y, z, ry, rz."""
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


def seam(n, center, radii):
    def sc(t):
        return math.copysign(abs(t) ** 0.72, t)

    x, y, z = center
    ry, rz = radii
    tube(
        E,
        "V8_Intake_seams__" + n,
        black,
        [(x, y + ry * sc(cos(a * pi / 10)), z + rz * sc(sin(a * pi / 10))) for a in range(20)],
        3,
        6,
        True,
    )


def helical_gear(p, n, m, x, y, z, teeth, h=14, phase=0, sense=1):
    """Schematic helical teeth on a 3 mm module, using a trapezoid profile."""
    v = []
    f = []
    k = 4 * teeth
    for side in (-1, 1):
        for i in range(teeth):
            for t, dr in [(-0.39, -3), (-0.17, 2.7), (0.17, 2.7), (0.39, -3)]:
                a = (i + t + phase + side * 0.17 * sense) * 2 * pi / teeth
                radius = 1.5 * teeth + dr
                v.append((x + side * h / 2, y + radius * cos(a), z + radius * sin(a)))
    for i in range(k):
        j = (i + 1) % k
        f.append((i, j, j + k, i + k))
    f.extend([tuple(reversed(range(k))), tuple(range(k, k * 2))])
    mesh(p, n, m, v, f)


def helix(p, n, m, a, b, radius=32, turns=7, wire=5):
    a = Vector(a)
    delta = Vector(b) - a
    u = delta.cross(Vector((1, 0, 0))).normalized()
    v = delta.normalized().cross(u)
    points = []
    for i in range(12 * turns + 1):
        t = i / 12
        points.append(
            tuple(a + delta * (t / turns) + radius * (u * cos(t * 2 * pi) + v * sin(t * 2 * pi)))
        )
    tube(p, n, m, points, wire, 6)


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
    transmission()
    chassis()
    for front in (False, True):
        suspension(front)


def engine():
    x = XR + 520
    box(E, "V8_Dry_sump", cast, (x, 206, 0), (478, 70, 276), 13)
    box(E, "V8_Lower_block", alloy, (x, 284, 0), (486, 127, 302), 14)
    cyl(E, "V8_Crankshaft_coupling", steel, (x - 286, 307, 0), (x + 270, 307, 0), 58, 20)
    # Ringed crank pulley and front drive.
    for i, (y, z, r) in enumerate(
        [(307, 0, 65), (435, -80, 42), (435, 80, 42), (341, -160, 45), (341, 160, 45)]
    ):
        cyl(E, "V8_Accessory_drive__pulley", black, (x + 229, y, z), (x + 267, y, z), r, 16)
        cyl(
            E,
            "V8_Accessory_drive_hubs__boss",
            alloy,
            (x + 266, y, z),
            (x + 270, y, z),
            r * 0.69,
            16,
        )
        cyl(E, "V8_Accessory_fasteners__center", black, (x + 270, y, z), (x + 277, y, z), 12, 6)
    tube(
        E,
        "V8_Drive_belt",
        rubber,
        [
            (x + 257, y, z)
            for y, z in [
                (245, 0),
                (301, -180),
                (345, -202),
                (467, -110),
                (473, -80),
                (473, 80),
                (467, 110),
                (345, 202),
                (301, 180),
            ]
        ],
        6,
        6,
        True,
    )
    # The inlet bifurcates into two rounded carbon side housings in the open-bay view.
    loft(
        E,
        "V8_Intake_bridge",
        carbon,
        [
            (x + dx, y, 0, ry, rz)
            for dx, y, ry, rz in (
                (-394, 643, 25, 130),
                (-383, 659, 44, 154),
                (-311, 687, 53, 168),
                (-191, 718, 56, 158),
                (-115, 730, 56, 135),
                (56, 740, 51, 110),
                (246, 751, 41, 98),
                (254, 751, 38, 92),
            )
        ],
    )
    loft(E, "V8_Intake_mouth", black, [(x + 254, 751, 0, 36, 90), (x + 255, 751, 0, 36, 90)])
    seam("bridge", (x - 191, 718, 0), (57, 159))
    seam("mouth", (x + 246, 751, 0), (42, 99))
    # Bellhousing flange and machined recesses at the rear of the engine.
    cyl(E, "V8_Bellhousing", cast, (x - 237, 307, 0), (x - 241, 307, 0), 138, 28)
    torus(E, "V8_Coupling_ring", alloy, (x - 242, 307, 0), 122, 10, "x", 32, 6)
    for i in range(10):
        a = i * pi / 5
        cyl(
            E,
            "V8_Coupling_bolts__hex",
            steel,
            (x - 240, 307 + 96 * cos(a), 96 * sin(a)),
            (x - 248, 307 + 96 * cos(a), 96 * sin(a)),
            8,
            6,
        )
    for s in (-1, 1):
        a = (s * pi / 4, 0, 0)
        box(E, "V8_Cylinder_banks__block", alloy, (x, 377, 117 * s), (457, 235, 220), 15, a)
        box(E, "V8_Cylinder_heads__casting", cast, (x, 470, 208 * s), (486, 94, 260), 12, a)
        box(E, "V8_Cam_covers__head", black, (x, 509, 247 * s), (470, 46, 232), 17, a)
        for t in (-1, 1):
            cyl(
                E,
                "V8_Cam_caps__shell",
                cast,
                (x - 228, 521 + 49 * t, (251 - 49 * t) * s),
                (x + 228, 521 + 49 * t, (251 - 49 * t) * s),
                26,
                14,
            )
            for i in range(5):
                xb = x + 104 * (i - 2)
                cyl(
                    E,
                    "V8_Cam_fasteners__hex",
                    steel,
                    (xb, 524 + 62 * t, (255 - 62 * t) * s),
                    (xb, 536 + 62 * t, (267 - 62 * t) * s),
                    8,
                    6,
                )
        for i in range(4):
            xb = x + (i - 1.5) * 104 + s * 11
            cyl(E, "V8_Coil_packs__coil", black, (xb, 506, 245 * s), (xb, 555, 294 * s), 22, 10)
            box(E, "V8_Coil_plugs__plug", cast, (xb, 555, 294 * s), (42, 28, 52), 4, a)
            tube(
                E,
                "V8_Coil_wiring__lead",
                rubber,
                [(xb, 555, 294 * s), (xb + 19, 548, 328 * s), (xb + 28, 514, 337 * s)],
                5,
                6,
            )
            cyl(E, "V8_Fuel_injectors__feed", gold, (xb, 467, 86 * s), (xb, 542, 131 * s), 9, 8)
            tube(
                E,
                "V8_Intake_runners__port",
                cast,
                [(xb, 478, 116 * s), (xb, 541, 84 * s), (xb, 579, 67 * s), (xb, 621, 72 * s)],
                31,
                10,
            )
            # Four swept headers per bank feeding one turbine.
            tube(
                E,
                "V8_Exhaust_headers__pipe",
                bronze,
                [
                    (xb, 406, 286 * s),
                    (xb, 379, 341 * s),
                    (xb - 18, 367, 377 * s),
                    (xb - 38, 338, 405 * s),
                    (xb - 62, 307, (410 + i * 27) * s),
                    (x - 203, 279, (430 + i * 21) * s),
                    (x - 251, 320, 462 * s),
                ],
                23,
                10,
            )
        cyl(
            E,
            "V8_Fuel_rails__rail",
            satin,
            (x - 222, 542, 131 * s),
            (x + 222, 542, 131 * s),
            15,
            12,
        )
        tube(
            E,
            "V8_Fuel_supply__hose",
            rubber,
            [
                (x + 212, 542, 131 * s),
                (x + 236, 526, 140 * s),
                (x + 233, 341, 209 * s),
                (x + 183, 222, 242 * s),
            ],
            8,
            6,
        )
        cyl(
            E,
            "V8_Coil_harness__loom",
            rubber,
            (x - 204, 514, 337 * s),
            (x + 209, 514, 337 * s),
            10,
            8,
        )
        loft(
            E,
            "V8_Intake_airboxes__box",
            carbon,
            [
                (x + dx, y, s * z, ry, rz)
                for dx, y, z, ry, rz in (
                    (-403, 594, 317, 42, 69),
                    (-391, 591, 312, 69, 117),
                    (-355, 591, 301, 88, 149),
                    (-298, 600, 291, 101, 154),
                    (-193, 629, 259, 99, 150),
                    (-61, 663, 221, 94, 130),
                    (52, 685, 180, 81, 120),
                    (137, 703, 146, 69, 114),
                    (173, 721, 127, 52, 101),
                )
            ],
        )
        seam("airbox", (x - 355, 591, 301 * s), (89, 150))
        seam("neck", (x - 61, 663, 221 * s), (95, 131))
        for t in (-1, 1):
            cyl(
                E,
                "V8_Intake_fasteners__hex",
                steel,
                (x - 398, 594, (317 + 43 * t) * s),
                (x - 407, 594, (317 + 43 * t) * s),
                6,
                6,
            )
        for t in (-1, 1):
            for i in range(4):
                xc = x + 122 * t + 33 * i
                cyl(
                    E, "V8_Block_studs__roller", cast, (xc, 263, 141 * s), (xc, 263, 163 * s), 12, 8
                )
                cyl(E, "V8_Block_nuts__hex", steel, (xc, 263, 163 * s), (xc, 263, 169 * s), 8, 6)
        tube(
            E,
            "V8_Intake_charges__hose",
            rubber,
            [(x - 77, 578, 103 * s), (x - 77, 648, 117 * s), (x - 92, 678, 152 * s)],
            51,
            16,
        )
        # Paired scrolls and couplings.
        tx = x - 231
        ty = 402
        tz = 468 * s
        cyl(E, "V8_Turbo_shaft__axle", cast, (tx - 71, ty, tz), (tx + 83, ty, tz), 43, 14)
        for sign, m in [(-1, bronze), (1, alloy)]:
            k = tx + sign * 54
            torus(
                E,
                "V8_Turbo_" + ("compressors" if sign == 1 else "turbines") + "__scroll",
                m,
                (k, ty, tz),
                62,
                34,
                "x",
                22,
                9,
            )
            cyl(
                E,
                "V8_Turbo_flange__flange",
                satin,
                (k, ty, tz),
                (k + sign * 55, ty, tz),
                61,
                18,
                53,
            )
            cyl(
                E,
                "V8_Turbo_throat__throat",
                black,
                (k + sign * 55, ty, tz),
                (k + sign * 56, ty, tz),
                43,
                16,
            )
            torus(E, "V8_Turbo_bands__band", steel, (k + sign * 56, ty, tz), 51, 4, "x", 18, 5)
        for i in range(8):
            a = i * pi / 4
            cyl(
                E,
                "V8_Turbo_clips__bolt",
                (satin if i % 2 else steel),
                (tx - 102, ty + 56 * cos(a), tz + 56 * sin(a)),
                (tx - 109, ty + 56 * cos(a), tz + 56 * sin(a)),
                5,
                6,
            )
        cyl(
            E,
            "V8_Turbo_collector__tube",
            bronze,
            (tx - 26, 336, tz),
            (tx - 22, 310, tz),
            49,
            16,
            57,
        )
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
            14,
        )
        for dx, y, z in [(112, 404, 468), (155, 414, 471)]:
            cyl(
                E,
                "V8_Turbo_clamps__clip",
                steel,
                (tx + dx, y, z * s),
                (tx + dx + 14, y + 3, (z + 4) * s),
                52,
                14,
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


def transmission():
    x = XR
    # Jesko LST reference. Six forward pairs in two three-ratio stages.
    # This is a layout illustration, not a reconstruction of actual gear ratios.
    shafts = [(307, 0), (379, 54), (379, -36)]
    for i, (y, z) in enumerate(shafts):
        cyl(
            C,
            "LST_" + ["Input", "Intermediate", "Output"][i] + "_shaft",
            steel,
            (x + [126, 62, 54][i], y, z),
            (x + [285, 244, 238][i], y, z),
            14,
            12,
        )
        for dx in (55, 238) if i else (124, 241):
            cyl(C, "LST_Shaft_bearings__ring", cast, (x + dx, y, z), (x + dx + 9, y, z), 23, 18)
    for i, t in enumerate((22, 28, 34, 25, 30, 35)):
        dx = x + 225 - i * 26
        k = i // 3
        y1, z1 = shafts[k]
        y2, z2 = shafts[k + 1]
        angle = math.atan2(z2 - z1, y2 - y1) / (2 * pi)
        helical_gear(C, "LST_Drive_gears__gear", alloy, dx, y1, z1, t, 12, phase=angle * t)
        helical_gear(
            C,
            "LST_Driven_gears__gear",
            satin,
            dx,
            y2,
            z2,
            60 - t,
            12,
            phase=(angle + 0.5) * (60 - t) + 0.5,
            sense=-1,
        )
        for j in range(3):
            offset = dx - 7 - j * 3
            cyl(
                C,
                "LST_Wet_clutches__disc",
                copper,
                (offset - 1.6, y2, z2),
                (offset, y2, z2),
                31,
                14,
            )
            cyl(
                C,
                "LST_Separator_plates__plate",
                steel,
                (offset - 3, y2, z2),
                (offset - 1.6, y2, z2),
                30,
                14,
            )
    # Suggest a reverse clutch and the final reduction at the differential.
    cyl(C, "LST_Reverse_clutch", copper, (x + 201, 379, -36), (x + 228, 379, -36), 34, 18)
    cyl(C, "LST_Final_drive", alloy, (x + 43, 379, -36), (x + 65, 379, -36), 39, 18, 24)
    cyl(C, "LST_Differential", cast, (x, 367, -88), (x, 367, 88), 64, 18)
    cyl(C, "LST_Crown_wheel", alloy, (x, 367, -67), (x, 367, -47), 90, 32)
    for k in range(36):
        a = k * 2 * pi / 36
        box(
            C,
            "LST_Crown_teeth__gear",
            alloy,
            (x + 90 * cos(a), 367 + 90 * sin(a), -56),
            (10, 9, 21),
            rot=(0, 0, a),
        )
    for s in (-1, 1):
        torus(C, "LST_Differential_bead__rim", steel, (x, 367, 88 * s), 53, 6, "z", 24, 6)
        cyl(C, "LST_Differential_socket__socket", black, (x, 367, 88 * s), (x, 367, 98 * s), 30, 18)
        for i in range(8):
            a = i * pi / 4
            cyl(
                C,
                "LST_Differential_studs__hex",
                alloy,
                (x + 40 * cos(a), 367 + 40 * sin(a), 88 * s),
                (x + 40 * cos(a), 367 + 40 * sin(a), 93 * s),
                5,
                6,
            )
    # Ribbed shell, outboard actuator bank, bellhousing and bearing bosses.
    loft(
        C,
        "LST_Case_housing",
        alloy,
        [
            (x + dx, y, 0, ry, rz)
            for dx, y, ry, rz in (
                (-107, 353, 72, 109),
                (-84, 353, 104, 121),
                (-18, 353, 119, 135),
                (77, 334, 128, 138),
                (109, 337, 131, 137),
                (141, 337, 131, 137),
                (200, 337, 131, 137),
                (224, 337, 131, 137),
                (249, 337, 122, 142),
                (264, 337, 119, 144),
            )
        ],
        0.76,
    )
    for dx in (-59, 99, 144, 238):
        for s in (-1, 1):
            box(C, "LST_Case_ribs__web", alloy, (x + dx, 340, s * 112), (10, 190, 54), 4)
            box(C, "LST_Case_flange__rib", alloy, (x + dx, 448, s * 55), (10, 47, 114), 4)
            for y in (283, 341, 398):
                cyl(
                    C,
                    "LST_Case_bolts__hex",
                    black,
                    (x + dx - 10, y, s * 130),
                    (x + dx + 10, y, s * 130),
                    7,
                    6,
                )
    for s in (-1, 1):
        for y in (283, 341, 398):
            cyl(C, "LST_Case_web__rib", alloy, (x + 44, y, s * 127), (x + 247, y, s * 127), 9, 7)
        cyl(C, "LST_Case_bearing__ring", alloy, (x, 367, s * 108), (x, 367, s * 168), 65, 20, 54)
        torus(C, "LST_Case_retainer__ring", steel, (x, 367, s * 173), 47, 7, "z", 20, 6)
        for i in range(7):
            a = i * 2 * pi / 7
            bx = x + 55 * cos(a)
            by = 367 + 55 * sin(a)
            cyl(C, "LST_Case_pins__hex", black, (bx, by, s * 149), (bx, by, s * 167), 6, 6)
        for i in range(5 if s == 1 else 2):
            z = -90 + 45 * i if s == 1 else -40 + 80 * i
            cyl(
                C,
                "LST_Case_solenoids__actuator",
                black,
                (x - 160, 340 + s * 54, z),
                (x - 84, 340 + s * 54, z),
                19,
                10,
            )
            cyl(
                C,
                "LST_Case_plugs__plug",
                cast,
                (x - 176, 340 + s * 54, z),
                (x - 160, 340 + s * 54, z),
                15,
                8,
            )
    cyl(C, "LST_Case_bellhousing", alloy, (x + 238, 307, 0), (x + 279, 307, 0), 106, 24, 159)
    torus(C, "LST_Case_lip", steel, (x + 273, 307, 0), 154, 9, "x", 30, 6)
    torus(C, "LST_Case_hub", cast, (x + 280, 307, 0), 129, 6, "x", 24, 6)
    cyl(C, "LST_Case_flange_socket", black, (x + 278, 307, 0), (x + 283, 307, 0), 64, 24)
    torus(C, "LST_Case_flange_ring", steel, (x + 283, 307, 0), 49, 6, "x", 24, 6)
    for i in range(12):
        a = i * pi / 6
        cyl(
            C,
            "LST_Case_spokes__rib",
            cast,
            (x + 281, 307 + 64 * cos(a), 64 * sin(a)),
            (x + 281, 307 + 133 * cos(a - 0.09), 133 * sin(a - 0.09)),
            7,
            6,
        )
        cyl(
            C,
            "LST_Case_bosses__hex",
            cast,
            (x + 263, 307 + 152 * cos(a), 152 * sin(a)),
            (x + 281, 307 + 152 * cos(a), 152 * sin(a)),
            8,
            6,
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
    box(C, "Chassis_Rear_crash_beam", alloy, (-1827, 491, 0), (72, 69, 1016), 9)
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
            ((-1584, 194, 449), (-1827, 492, 479)),
            ((-1047, 464, 514), (-1540, 544, 409)),
            ((-1540, 544, 409), (-1827, 492, 479)),
            ((-1540, 544, 409), (-1827, 492, 213)),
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
        for j in range(4):
            box(
                C,
                "Chassis_Rear_beam_ribs__web",
                cast,
                (-1863, 491, s * (69 + 125 * j)),
                (12, 58, 14),
                rot=(s * 0.55, 0, 0),
            )
    box(C, "Chassis_Front_bin", black, (1062, 295, 0), (399, 290, 719), 32)
    box(C, "Chassis_Service_panel", carbon, (1062, 440, 0), (385, 19, 711), 9)
    for s in (-1, 1):
        # Tubular diagonal bracing supports both rear suspension rockers.
        cyl(
            C,
            "Chassis_Crossbrace__tie",
            satin,
            (-1257, 487, 312 * s),
            (-1257, 498, 465 * s),
            17,
            10,
        )
        cyl(
            C,
            "Chassis_Crossbrace__tube",
            satin,
            (-1257, 487, 312 * s),
            (-1796, 506, -221 * s),
            19,
            10,
        )
        cyl(
            C,
            "Chassis_Rocker_brace__tube",
            alloy,
            (-1540, 433, 169 * s),
            (-1810, 489, 62 * s),
            19,
            10,
        )
        for xx, yy, zz in [(-1795, 506, -221 * s), (-1540, 433, 169 * s)]:
            cyl(
                C, "Chassis_Rocker_seats__body", alloy, (xx, yy - 15, zz), (xx, yy + 20, zz), 30, 14
            )
            cyl(C, "Chassis_Rocker_bolts__head", cast, (xx, yy + 20, zz), (xx, yy + 29, zz), 15, 6)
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
        for h in (py - 19, py + 19):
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
