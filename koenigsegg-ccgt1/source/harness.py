"""CCGT1 V8 detail. Hoses and looms follow the modelled ports; concealed runs are inferred."""
from kit import *

E = "Pivot_V8_Engine"
C = "Pivot_Drivetrain_Chassis"
X = "Pivot_Exhaust_System"
ax = Vector((1, 0, 0))
up = Vector((0, 1, 0))


def curve(pts, res=6):
    pts = list(map(Vector, pts))
    result = []
    for i, (a, b) in enumerate(zip(pts, pts[1:])):
        span = (a - b).length
        u = (b - pts[max(i - 1, 0)]).normalized() * span * 0.86
        v = (pts[min(i + 2, len(pts) - 1)] - a).normalized() * span * 0.86
        for j in range(res):
            t = j / res
            result.append(a.lerp(b, t * t * (3 - 2 * t)) + t * (1 - t) * ((1 - t) * u - t * v))
    return result + [pts[-1]]


def pipe(p, n, m, points, r, seg=10, closed=False):
    if not closed and len(points) > 2:
        points = curve(points, 5)
    return tube(p, n, m, points, r, max(seg, 14 if r >= 18 else 8), closed)


def band(n, m, c, d, r, h=5, seg=20, parent=E):
    a = Vector(c)
    v = Vector(d).normalized() * h * 0.5
    cyl(parent, n + "__", m, a - v, a + v, r, seg)


def cable(name, m, pts, r, ties=(), cover=None, parent=E, seg=8):
    path = curve(pts, 6)
    tube(parent, name + "__", m, path, r, seg)
    for t in ties:
        j = max(1, min(len(path) - 2, round(t * (len(path) - 1))))
        band(
            name + "_Clip",
            cover or zinc,
            path[j],
            path[j + 1] - path[j - 1],
            r * 1.14,
            max(3, r * 0.72),
            12,
            parent,
        )
    return path


def bolt(o, d, r=5, parent=E, name="V8_Head"):
    v = Vector(d).normalized()
    o = Vector(o)
    band(name + "_Washer", dark, o, v, 1.35 * r, 2, 12, parent)
    band(name + "_Nut", zinc, o + v * (0.48 * r), v, r, 0.9 * r, 6, parent)
    band(name + "_Socket", dark, o + v * (0.97 * r), v, r * 0.43, 0.5, 6, parent)


def fitting(n, pt, direction, r):
    a = Vector(pt)
    v = Vector(direction).normalized()
    for dist, w, h, m, k in [
        (-1, 1.45, 5, zinc, 14),
        (6, 1.51, 10, titanium, 6),
        (13, 1.18, 7, dark, 14),
        (21, 1.28, 12, zinc, 16),
        (28, 1.2, 2, dark, 16),
        (31, 1.14, 4, zinc, 16),
    ]:
        band(n, m, a + v * dist, v, w * r, h, k)
    return a + v * 30


def build():
    global zinc, titanium, dark
    zinc = mat("Zinc plated fittings", "#d4d7db", 0.86, 0.24)
    titanium = mat("Machined titanium", "#9e9c92", 0.79, 0.31)
    dark = mat("Harness clips", "#101317", 0.19, 0.47)
    cablecover = mat("Braided cable sleeve", "#252934", 0.18, 0.54)
    sheathing = mat("EPDM rubber hose", "#161a1c", 0.06, 0.40)
    casting = mat("Block casting", "#76797b", 0.65, 0.43)
    cover = mat("Cam cover satin", "#292e36", 0.55, 0.32)
    alloy = mat("Satin rib", "#b1b8c2", 0.74, 0.35)
    gold = mat("Brass ferrules", "#be8f48", 0.66, 0.35)
    copper = mat("Heat tint bronze", "#96674d", 0.54, 0.34)
    trim = mat("Connector locks", "#9a3722", 0.2, 0.37)
    stripe = mat("Harness labels", "#e9dfbc", 0.19, 0.53)
    wires = [
        mat("TXL_" + str(i), c, 0.12, 0.43)
        for i, c in enumerate(["#a84f30", "#273846", "#b69d6c", "#1a2024", "#555d47"])
    ]
    x = -880
    # Plate ribs, bolted split line, oil pan lips.
    for y, m, h, w in [
        (184, titanium, 6, 283),
        (235, dark, 8, 303),
        (243, alloy, 7, 312),
        (336, casting, 9, 316),
    ]:
        box(E, "V8_Sump_flange__", m, (x, y, 0), (497, h, w), 3)
    for s in (-1, 1):
        z = Vector((0, 0, s))
        bank = (up + z).normalized()

        def pt(dx, y, b):
            return Vector((x + dx, y, s * b))

        def local(a):
            return [pt(*c) for c in a]

        for j in range(9):
            dx = -219 + 54 * j
            box(E, "V8_Crankcase_webs__", casting, pt(dx, 290, 153), (9, 98, 8), 3)
            bolt(pt(dx, 240, 143), -up, 5)
            if j % 2 == 0:
                band("V8_Core_Plug", titanium, pt(dx, 284, 159), z, 14, 9, 16)
                band("V8_Core_Plug_inset", casting, pt(dx, 284, 164), z, 10, 3, 14)
        # Intake interface remaining in place when the upper carbon ducting comes off.
        for j in range(4):
            dx = (j - 1.5) * 104 + s * 11
            socket = pt(dx, 523, 86)
            normal = Vector((0, 0.94, -s * 0.34)).normalized()
            band("Runner_Casting", casting, socket - normal * 26, normal, 37, 77, 32)
            band("Runner_Flange", alloy, socket + normal * 11, normal, 38.5, 12, 32)
            torus(E, "Runner_Seal__", dark, socket + normal * 17, 34, 2, normal, 32, 6)
            band("Runner_Throat", dark, socket + normal * 17, normal, 30, 1, 32)
            band("Runner_Port", cover, socket + normal * 17.6, normal, 25, 0.6, 32)
            for k in (-1, 1):
                band("Runner_Ear", casting, socket + ax * 39 * k, normal, 10, 26, 12)
                bolt(socket + ax * 39 * k + normal * 14, normal, 5, E, "Runner")
            # Form the electrical branch as two separate conductors held in a rubber gland.
            for k in (-1, 1):
                cable(
                    "Injector_Conductor",
                    wires[1 if k < 0 else 0],
                    local(
                        [
                            (dx + 4 * k, 558, 134),
                            (dx + 5 * k, 569, 140),
                            (dx + 12 + 3 * k, 580, 139),
                            (dx + 18, 596, 126),
                        ]
                    ),
                    1.6,
                )
            for jx in (-1, 1):
                band("Injector_Sleeve", titanium, pt(dx + 18 * jx, 542, 131), ax, 16.3, 4, 16)
            box(E, "Injector_Terminal__", cover, pt(dx, 566, 135), (23, 17, 18), 3)
            box(E, "Injector_Clip__", trim, pt(dx, 574, 138), (11, 4, 15), 1)
            band("Ignition_Grommet", dark, pt(dx, 552, 280), bank, 28, 5, 20)
        # A shielded crossover runs in the valley between the two rails.
        cable(
            "Valley_Harness",
            cablecover,
            local(
                [
                    (-196, 598, 126),
                    (-227, 600, 104),
                    (-244, 578, 61),
                    (-221, 547, 36),
                    (-166, 520, 30),
                    (-75, 511, 28),
                    (66, 510, 28),
                    (194, 520, 33),
                    (237, 552, 58),
                    (224, 576, 116),
                    (213, 560, 134),
                ]
            ),
            7.8,
            [0.12, 0.33, 0.52, 0.70, 0.90],
            dark,
            seg=10,
        )
        cable(
            "Fuel_Hardline",
            zinc,
            local(
                [
                    (-212, 542, 131),
                    (-230, 542, 131),
                    (-246, 550, 110),
                    (-247, 549, 51),
                    (-236, 523, 19),
                    (-236, 521, 0),
                ]
            ),
            5.2,
            [0.23, 0.52],
            gold,
        )
        for t in (-1, 1):
            band("Fuel_Rail_Plug", titanium, pt(220 * t, 542, 131), ax, 17, 11, 6)
            band("Fuel_Rail_Seal", dark, pt(211 * t, 542, 131), ax, 16, 6, 16)
        for i in (-1, 0, 1):
            dx = i * 141
            box(E, "Valley_Loom_Bridge__", casting, pt(dx, 496, 45), (21, 17, 82), 4)
            bolt(pt(dx, 504, 48), up, 5, E, "Valley")
            band("Valley_P_Clip", alloy, pt(dx, 513, 30), ax, 10, 10, 16)
        # A stamped bridge and a central signal connector between the two banks.
        box(E, "Valley_Plate__", casting, pt(0, 464, 38), (422, 38, 86), 12)
        for dx in range(-175, 188, 30):
            box(E, "Valley_Plate_Fin__", alloy, pt(dx, 486, 40), (7, 8, 66), 2)
        box(E, "Fuel_Pressure_Body__", dark, pt(198, 549, 118), (34, 22, 32), 5)
        cable(
            "Fuel_Pressure_Wire",
            wires[3],
            local(
                [
                    (196, 558, 118),
                    (188, 580, 102),
                    (158, 578, 107),
                    (147, 560, 125),
                    (142, 550, 132),
                ]
            ),
            3,
            [0.22, 0.7],
            trim,
        )
        # Red retainers, fine latch ribs and strain relief on the coil harness.
        for j in range(4):
            dx = (j - 1.5) * 104 + s * 11
            for i in (-1, 1):
                box(
                    E,
                    "Ignition_Lock_Ear__",
                    casting,
                    pt(dx + i * 16, 576, 310),
                    (4, 7, 24),
                    1.5,
                    (s * pi / 4, 0, 0),
                )
            for k in (-1, 0, 1):
                band("Ignition_Socket", dark, pt(dx + 7 * k, 571, 317), bank, 3.8, 7.5, 9)
            # Moulded carrier for the wiring bundle along each cam cover.
            box(
                E,
                "Ignition_Retainer__",
                cover,
                pt(dx + 30, 527, 332),
                (17, 25, 48),
                4,
                (s * pi / 6, 0, 0),
            )
            bolt(pt(dx + 30, 539, 325), bank, 4, E, "Ignition")
        box(
            E, "Ignition_Cable_Tray__", cover, pt(-6, 522, 346), (395, 8, 29), 3, (s * pi / 7, 0, 0)
        )
        for t in (-1, 1):
            band("V8_Cam_end", casting, pt(-238, 521 + t * 49, 251 - t * 49), ax, 38, 27, 32)
            band("V8_Cam_ring", alloy, pt(-252, 521 + t * 49, 251 - t * 49), ax, 34, 7, 32)
            band("V8_Cam_seal", dark, pt(-257, 521 + t * 49, 251 - t * 49), ax, 29, 6, 32)
            bolt(pt(-261, 521 + t * 49, 251 - t * 49), -ax, 11)
        # Two multi-way connectors at the end of each loom.
        box(E, "V8_Electrical_junction__", cover, pt(215, 548, 337), (78, 78, 73), 10)
        box(E, "V8_ECU_Connector__", dark, pt(204, 556, 376), (61, 48, 21), 5)
        for i in range(6):
            box(E, "V8_Junction_fins__", casting, pt(193 + i * 9, 587, 336), (3, 7, 50), 1)
        box(E, "V8_Secondary_lock__", trim, pt(204, 579, 386), (33, 7, 6), 2)
        box(E, "V8_Plug_Label__", stripe, pt(204, 563, 387), (25, 10, 2))
        trunk = [
            (-212, 516, 333),
            (-190, 535, 350),
            (-89, 537, 354),
            (34, 535, 356),
            (158, 534, 351),
            (201, 550, 346),
        ]
        cable(
            "Ignition_Loom",
            cablecover,
            local(trunk),
            10.5,
            [0.12, 0.32, 0.49, 0.7, 0.9],
            dark,
            seg=12,
        )
        for j in range(4):
            dx = (j - 1.5) * 104 + s * 11
            # Individual pins leave the boot, then gather into a taped branch of the loom.
            box(E, "Ignition_Plug__", dark, pt(dx, 566, 305), (36, 24, 33), 5, (s * pi / 4, 0, 0))
            box(E, "Ignition_Tab__", trim, pt(dx, 581, 311), (19, 5, 11), 1, (s * pi / 4, 0, 0))
            for k in range(3):
                q = k - 1
                cable(
                    "Ignition_Conductor",
                    wires[k],
                    local(
                        [
                            (dx + q * 7, 570, 313),
                            (dx + q * 7, 576, 322),
                            (dx + q * 5 + 5, 579, 330),
                            (dx + 14 + q * 3, 576, 338),
                            (dx + 23 + q, 567, 346),
                        ]
                    ),
                    1.85,
                )
            cable(
                "Ignition_Boot",
                sheathing,
                local(
                    [
                        (dx + 20, 571, 343),
                        (dx + 25, 564, 348),
                        (dx + 29, 546, 352),
                        (dx + 36, 535, 353),
                    ]
                ),
                6.2,
                [0.23, 0.82],
                dark,
            )
            band("Ignition_Loom_Retainer", dark, pt(dx + 32, 535, 353), ax, 13, 16, 14)
            # Fuel rail ferrules, electrical injector connectors and the shared lead.
            band("V8_Fuel_Collar", titanium, pt(dx, 527, 121), bank, 15, 12, 16)
            box(E, "Injector_Plug__", dark, pt(dx, 551, 136), (24, 17, 26), 3)
            box(E, "Injector_Latch__", trim, pt(dx, 561, 136), (12, 4, 11), 1)
            cable(
                "Injector_Lead",
                cablecover,
                local(
                    [(dx, 554, 143), (dx + 8, 572, 148), (dx + 16, 591, 136), (dx + 19, 597, 126)]
                ),
                3.7,
                [0.2],
                dark,
            )
            for k in (-1, 1):
                band("Manifold_Stud", titanium, pt(dx + 37 * k, 412, 287), z, 8, 13, 10)
            band("V8_Exhaust_Collar", copper, pt(dx, 391, 315), Vector((0, -0.55, s)), 31, 11, 20)
        cable(
            "Injector_Loom",
            cablecover,
            local(
                [
                    (-199, 596, 125),
                    (-94, 598, 126),
                    (104, 598, 127),
                    (190, 599, 129),
                    (226, 601, 186),
                    (236, 588, 273),
                    (224, 570, 325),
                ]
            ),
            7,
            [0.12, 0.32, 0.48, 0.74, 0.91],
            dark,
        )
        # Ignition loom returns to a shielded connector on the aft cam bearing housing.
        cable(
            "Ignition_Return",
            sheathing,
            local(
                [
                    (-198, 527, 341),
                    (-236, 527, 343),
                    (-272, 514, 317),
                    (-278, 505, 268),
                    (-261, 521, 243),
                ]
            ),
            8,
            [0.30, 0.76],
            titanium,
        )
        box(E, "Ignition_Terminal__", dark, pt(-251, 523, 243), (27, 36, 32), 4)
        # Oil pressure manifold, a crimped supply and braided return at each turbo.
        box(E, "V8_Oil_Distributor__", casting, pt(159, 335, 252), (77, 73, 42), 7)
        for t in (-1, 1):
            a = fitting("Oil_Union", pt(159 + 20 * t, 342, 274), z, 8)
            b = fitting("Turbo_Union", pt(-227 + 13 * t, 442, 460), up, 7)
            cable(
                "Turbo_Oil_Line",
                cablecover,
                [
                    a,
                    *local(
                        [
                            (178 + 21 * t, 374, 332),
                            (164 + 19 * t, 485, 373),
                            (90, 557 + t * 13, 381),
                            (-40, 560 + t * 13, 389),
                            (-150, 553 + t * 13, 422),
                            (-230 + 15 * t, 518, 460),
                        ]
                    ),
                    b,
                ],
                6.1,
                [0.08, 0.32, 0.61, 0.90],
                zinc,
            )
        # Water outlet and hose with a double-lipped bead and retaining clip.
        a = fitting("Coolant_Union", pt(104, 276, 150), z, 15)
        b = fitting("Coolant_Union", pt(205, 410, 266), bank, 15)
        cable(
            "Coolant_Bypass",
            sheathing,
            [a, *local([(134, 270, 218), (222, 311, 245), (270, 391, 299), (246, 449, 312)]), b],
            14,
            [0.09, 0.86],
            zinc,
            seg=12,
        )
        # Three small signal wires enter a sealed pressure sensor on the charge tube.
        box(E, "Boost_Sensor__", dark, pt(103, 598, 507), (50, 44, 44), 7)
        box(E, "Sensor_Connector__", casting, pt(78, 604, 508), (15, 23, 26), 3)
        box(E, "Sensor_Lock__", trim, pt(77, 615, 512), (13, 5, 13), 1)
        for k in range(3):
            cable(
                "Sensor_Lead",
                wires[k + 2],
                local(
                    [
                        (78, 601 + 4 * k, 511),
                        (61, 602 + 4 * k, 510),
                        (49, 609 + 4 * k, 502),
                        (45, 628 + 3 * k, 482),
                    ]
                ),
                1.7,
            )
        cable(
            "Boost_Sensor_Loom",
            cablecover,
            local(
                [(47, 627, 485), (63, 651, 450), (114, 637, 401), (172, 592, 388), (203, 555, 386)]
            ),
            5.2,
            [0.06, 0.39, 0.82],
            dark,
        )
        # Turbo blanket bands, flanged heat shields and studded shield plates.
        for side in (-1, 1):
            tx = -231 + side * 54
            for kind, r, dx, material in [("Backing", 88, 0, casting), ("Lip", 89, 5, alloy)]:
                band("Turbo_" + kind, material, pt(tx + dx, 402, 468), ax, r, 7, 32)
            for j in range(8):
                a = tau * j / 8
                bolt(pt(tx + 26 * side, 402 + 82 * cos(a), 468 + 82 * sin(a)), ax * side, 5)
        # Carbon charge pipe clamps and latch ears.
        for o, d in [
            (pt(115, 566, 484), Vector((0, 1, -0.65 * s))),
            (pt(58, 638, 301), Vector((-0.5, 0.2, -s))),
        ]:
            band("Charge_Clamp", alloy, o, d, 51, 13, 28)
            for k in (-1, 1):
                band("Charge_Bead", zinc, o + d.normalized() * k * 6, d, 52, 2.4, 28)
            box(E, "Charge_Latch__", titanium, o + ax * 50, (14, 23, 24), 2)
            bolt(o + ax * 57, ax, 5, E, "Charge_Bolt")
        # Loom to the chassis-side connectors along the subframe.
        box(C, "Harness_Bulkhead__", dark, (-583, 577, s * 541), (49, 57, 90), 5)
        for i in (-1, 1):
            cable(
                "Chassis_Sensor_Loom",
                cablecover,
                [
                    (-591, 578 + i * 12, s * 545),
                    (-740, 552 + i * 12, s * 557),
                    (-1047, 480 + i * 12, s * 534),
                    (-1346, 517 + 12 * i, s * 481),
                    (-1530, 550 + 12 * i, s * 438),
                ],
                5,
                [0.2, 0.45, 0.61, 0.88],
                dark,
                C,
            )
        # Paired rear suspension brackets, machined retainers and adjuster.
        for zb in (159, 194, 228, 314, 359, 399):
            band("Triplex_Pivot", titanium, (-1540, 555, s * zb), z, 21, 6, 16, C)
        for j in range(3):
            xx = -1861
            qj = 101 + 125 * j
            bolt((xx, 499, s * qj), -ax, 7, C, "Brace")
        for j in range(12):
            xx = -1792
            box(C, "Cooling_Vanes__", dark, (xx, 535, (65 + 28 * j) * s), (47, 4, 10), 1)
        box(C, "Cooling_Bridge__", cover, (-1792, 530, 215 * s), (65, 8, 336), 3)
    # Crimped cam sensing returns, joined through a central rubber gland.
    box(E, "Valley_Control_Box", cover, (x + 124, 508, 0), (78, 45, 38), 8)
    for k in (-1, 1):
        cable(
            "Cam_Signal",
            wires[3],
            [
                (x + 141, 523, 0),
                (x + 179, 544, 13 * k),
                (x + 220, 562, 24 * k),
                (x + 236, 577, 88 * k),
                (x + 211, 601, 139 * k),
            ],
            3.7,
            [0.28, 0.70],
            titanium,
        )
    # Ribbed oil pan, drain plug, intermediate shaft and crank pulley details.
    for i in range(11):
        box(E, "V8_Sump_Fins__", casting, (x - 209 + 42 * i, 171, 0), (7, 9, 236), 2)
    bolt((x + 124, 164, 45), -up, 10)
    for y, z, r in [(307, 0, 65), (435, -80, 42), (435, 80, 42), (341, -160, 45), (341, 160, 45)]:
        for j in range(6):
            a = tau * j / 6
            band(
                "Accessory_Drive_Recess",
                dark,
                (x + 271, y + cos(a) * r * 0.45, z + sin(a) * r * 0.45),
                ax,
                r * 0.134,
                3,
                12,
            )
        for d in (233, 262):
            band("Accessory_Sheave", titanium, (x + d, y, z), ax, r + 1, 3, 32)
    # Oil fill cap, laser-cut mark on the plenum bridge and its clamping tabs.
    band("V8_Filler_neck", casting, (x + 103, 603, -190), up, 29, 31, 24)
    band("V8_Filler_cap", dark, (x + 103, 622, -190), up, 36, 14, 24)
    for j in range(10):
        a = tau * j / 10
        box(
            E,
            "V8_Filler_grip__",
            dark,
            (x + 103 + 34 * cos(a), 622, -190 + 34 * sin(a)),
            (9, 17, 9),
            2,
            (0, -a, 0),
        )
    from rear import script

    script(
        E, "V8_Intake_wordmark", lambda u, v, d: (x - 395 - d, 646 + v, u), "Koenigsegg", 133, 1.1
    )
    for s in (-1, 1):
        for dx, y, zz in [(-393, 642, 119), (-310, 705, 169), (-191, 718, 159)]:
            bolt((x + dx, y, zz * s), -ax if dx == -393 else (0, 0, s), 4, E, "V8_Intake")
