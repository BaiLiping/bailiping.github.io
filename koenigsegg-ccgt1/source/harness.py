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


def jacket():
    """Create one repeatable woven jacket for the looms and flexible feeds.
    Mapping follows arc length, including after an individual part is pulled.
    """
    import numpy as np

    name = "Engine loom | braided PET"
    if bpy.data.materials.get(name):
        return bpy.data.materials[name]
    m = mat(name, "#ffffff", 0.085, 0.50)
    tex = bpy.data.images.new("Herringbone jacket", 128, 128, alpha=False)
    y, x = (np.mgrid[:128, :128] + 0.5) / 128
    p, q = 8 * (x + y), 8 * (x - y)
    band = np.where((np.floor(p) + np.floor(q)) % 2 == 0, p, q)
    shade = 0.107 + 0.114 * abs(np.sin(np.pi * band)) ** 0.45 + 0.020 * np.sin(np.pi * band * 8)
    rgba = np.ones((128, 128, 4), dtype=np.float32)
    rgba[:, :, :3] = shade[:, :, None] * [0.86, 0.94, 1.0]
    tex.pixels.foreach_set(rgba.ravel())
    tex.update()
    tex.pack()
    node = m.node_tree.nodes.new("ShaderNodeTexImage")
    node.image = tex
    m.node_tree.links.new(
        node.outputs["Color"], m.node_tree.nodes.get("Principled BSDF").inputs["Base Color"]
    )
    return m


def locate(path, fraction=None, x=None):
    """Sample the actual parent spline. Branches and clips share its centre."""
    lengths = [0.0]
    for p, q in zip(path, path[1:]):
        lengths.append(lengths[-1] + (p - q).length)
    for i, (p, q) in enumerate(zip(path, path[1:])):
        if x is None:
            t = (fraction * lengths[-1] - lengths[i]) / max(1.0e-6, lengths[i + 1] - lengths[i])
        elif abs(p.x - q.x) > 1.0e-5:
            t = (x - p.x) / (q.x - p.x)
        else:
            continue
        if -0.0001 <= t <= 1.0001:
            return p.lerp(q, t), (q - p).normalized()
    raise ValueError(f"No harness station at {fraction}, {x} on {path}")


def braided(name, material, points, r, seg=10, parent=E):
    path = curve(points, 5)
    obj = tube(parent, name, material, path, r, seg)
    # These sweeps keep separate UVs, unlike the repeated clips grouped by __.
    data = obj.data
    uv = data.uv_layers.new(name="Jacket")
    ran = [0.0]
    for p, q in zip(path, path[1:]):
        ran.append(ran[-1] + (q - p).length)
    for i, face in enumerate(data.polygons):
        if i >= (len(path) - 1) * seg:
            continue
        row, col = divmod(i, seg)
        for k, (u, v) in zip(face.loop_indices, ((0, 0), (1, 0), (1, 1), (0, 1))):
            uv.data[k].uv = ((col + u) * round(r * 0.42) / seg, ran[row + v] / 15.0)
    return path


def boot(name, material, path, r, steps=6, seg=10):
    """A ribbed moulding with a plain cuff and a tapered strain relief."""
    path = curve(path, 5)
    points = []
    radii = []
    for f, w in (
        [(0, 1.24), (0.08, 1.21)]
        + [
            (0.11 + 0.77 * (i + t) / steps, scale)
            for i in range(steps)
            for t, scale in ((0, 1.02), (0.31, 1.15), (0.72, 1.15))
        ]
        + [(0.89, 1), (0.98, 0.89), (1, 0.82)]
    ):
        points.append(locate(path, f)[0])
        radii.append(w * r)
    tube(E, name + "__boot", material, points, radii, seg)


def ties(name, material, path, r, stations, parent=E):
    for f in stations:
        c, d = locate(path, f)
        band(name, material, c, d, r * 1.14, min(8, max(3, r * 0.75)), 12, parent)


def build():
    global zinc, titanium, dark
    zinc = mat("Zinc plated fittings", "#d4d7db", 0.86, 0.24)
    titanium = mat("Machined titanium", "#9e9c92", 0.79, 0.31)
    dark = mat("Harness clips", "#101317", 0.19, 0.47)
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
    woven = jacket()
    x = XR + 520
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
        # A low-profile harness follows each fuel rail. The longer tail exits
        # under the front end of the collector and enters an inboard connector.
        inject = braided(
            "Injector_Loom",
            woven,
            local(
                [
                    (-203, 596, 118),
                    (-177, 601, 117),
                    (-72, 602, 117),
                    (90, 601, 117),
                    (193, 602, 119),
                    (228, 621, 144),
                    (248, 626, 202),
                    (260, 604, 256),
                    (251, 573, 310),
                ]
            ),
            6.6,
        )
        ties("Injector_Loom_Clip", dark, inject, 6.6, [0.06, 0.22, 0.38, 0.54, 0.67, 0.91])
        # Feed-through at the top corner of the cam-cover junction.
        box(E, "V8_Electrical_junction__", dark, pt(249, 571, 306), (23, 33, 23), 4)
        band("Injector_Loom_Clip", stripe, *locate(inject, 0.77), 7.1, 10, 14)
        # Bridge the banks to the central signal housing. The clips straddle
        # the same path as the cloth loom, including the offset at each end.
        valley = braided(
            "Valley_Harness",
            woven,
            local(
                [
                    (-203, 596, 118),
                    (-221, 588, 100),
                    (-220, 564, 59),
                    (-205, 535, 32),
                    (-171, 521, 22),
                    (-83, 520, 21),
                    (62, 521, 21),
                    (108, 518, 16),
                ]
            ),
            6.1,
        )
        ties("Valley_Harness_Clip", dark, valley, 6.1, [0.07, 0.26, 0.88])
        box(E, "Valley_Control_Box__", dark, pt(97, 517, 15), (21, 19, 17), 3)
        for dx in [-142, -43, 49]:
            c, d = locate(valley, x=x + dx)
            box(E, "Valley_Loom_Bridge__", casting, pt(dx, 502, 31), (16, 24, 55), 3)
            band("Valley_P_Clip", dark, c, d, 8.5, 12, 14)
            band("Valley_P_Clip", alloy, c, d, 9, 7, 14)
            box(E, "Valley_Loom_Bridge__", alloy, c + z * 11 - up * 4, (7, 2, 17), 0.7)
            bolt(c + z * 16 - up * 3, up, 3.8, E, "Valley")
        # Ground strap seat and signal input at the head of the valley.
        camEnd, _ = locate(inject, x=x + 199)
        cam = cable(
            "Cam_Signal",
            sheathing,
            [
                pt(141, 522, 9),
                pt(156, 539, 17),
                pt(195, 533, 36),
                pt(209, 545, 61),
                pt(209, 574, 85),
                pt(199, 595, 94),
                camEnd,
            ],
            3.7,
            [0.33, 0.68],
            dark,
        )
        band("Cam_Signal", dark, cam[4], cam[4] - cam[2], 6.3, 14, 12)
        # Mount each rail and terminate the branches on their corresponding tees.
        for j in range(4):
            dx = (j - 1.5) * 104 + s * 11
            end, along = locate(inject, x=x + dx + 21)
            joint = end + Vector((-8, 16, s * 14))
            box(E, "Injector_Plug__", dark, pt(dx, 584, 125), (23, 18, 22), 3)
            box(E, "Injector_Latch__", trim, pt(dx, 594, 131), (14, 5, 7), 1)
            box(E, "Injector_Plug__", cover, pt(dx, 588, 127), (27, 8, 15), 1.6)
            for k in (-1, 1):
                band("Injector_Sleeve", titanium, pt(dx + 18 * k, 571, 115), ax, 16.3, 4, 16)
                band("Injector_Plug", dark, pt(dx + 4.4 * k, 595, 132), up, 3.6, 7, 10)
                # Rear seal to the mouth of the common strain relief.
                cable(
                    "Injector_Conductor",
                    wires[1 if k < 0 else 0],
                    [
                        pt(dx + 4.4 * k, 596, 132),
                        pt(dx + 4.4 * k, 605, 134),
                        pt(dx + 6 + 4 * k, 611, 135),
                        joint + ax * 2.15 * k,
                    ],
                    1.45,
                )
            boot(
                "Injector_Lead",
                sheathing,
                [joint, joint * 0.58 + end * 0.42 + up * 2, end],
                4.65,
                4,
                8,
            )
            band("Injector_Lead", dark, end, along, 8, 14, 12)
            band("V8_Fuel_Collar", titanium, pt(dx, 555, 111), Vector((0, 104, 29 * s)), 15, 12, 16)
            band("Ignition_Grommet", dark, pt(dx, 545, 284), bank, 25, 5, 18)
            # Heat sleeve ends at the machined exhaust flange.
            band("V8_Exhaust_Collar", copper, pt(dx, 391, 315), Vector((0, -0.55, s)), 28, 10, 18)
        for k in (-1, 1):
            # Saddles support the loom above the circular rail.
            c, d = locate(inject, x=x + k * 104)
            band("Injector_Loom_Clip", alloy, c, d, 8.5, 8, 12)
            box(E, "Injector_Sleeve__", titanium, c - up * 13, (9, 16, 10), 2)
            band("Injector_Sleeve", titanium, pt(k * 104, 571, 115), ax, 17.4, 11, 16)
        # High pressure crossover below the two valley looms.
        cable(
            "Fuel_Hardline",
            zinc,
            local(
                [
                    (-212, 571, 115),
                    (-230, 571, 115),
                    (-246, 569, 95),
                    (-243, 552, 63),
                    (-238, 524, 27),
                    (-238, 524, 0),
                ]
            ),
            5.2,
            [0.24, 0.57],
            gold,
        )
        for t in (-1, 1):
            band("Fuel_Rail_Plug", titanium, pt(220 * t, 571, 115), ax, 17, 11, 6)
            band("Fuel_Rail_Seal", dark, pt(211 * t, 571, 115), ax, 16, 6, 16)
        box(E, "Valley_Plate__", casting, pt(0, 464, 38), (422, 38, 86), 12)
        for dx in range(-175, 188, 30):
            box(E, "Valley_Plate_Fin__", alloy, pt(dx, 486, 40), (7, 8, 66), 2)
        # Terminate the sender into the loom instead of the adjacent fuel pipe.
        band("Fuel_Pressure_Body", titanium, pt(207, 571, 122), z, 12, 18, 6)
        band("Fuel_Pressure_Body", gold, pt(207, 571, 128), z, 10, 7, 12)
        box(E, "Fuel_Pressure_Body__", dark, pt(207, 578, 134), (22, 18, 20), 4)
        box(E, "Fuel_Pressure_Body__", trim, pt(207, 586, 134), (13, 6, 8), 1)
        c, d = locate(inject, x=x + 218)
        cable(
            "Fuel_Pressure_Wire",
            sheathing,
            [pt(207, 580, 134), pt(208, 591, 137), pt(218, 605, 144), pt(220, 612, 139), c],
            3.1,
            [0.12, 0.91],
            dark,
        )
        # A shaped carrier fastened to each cam cover supports the ignition
        # loom, held above the lower cam rail by individual stand-offs.
        for t in (-1, 1):
            at = pt(-238, 521 + t * 49, 251 - t * 49)
            band("V8_Cam_end", casting, at, ax, 38, 27, 32)
            band("V8_Cam_ring", alloy, at - ax * 14, ax, 34, 7, 32)
            band("V8_Cam_seal", dark, at - ax * 19, ax, 29, 6, 32)
            bolt(at - ax * 23, -ax, 11)
        # Two multi-way connectors at the end of each loom.
        box(E, "V8_Electrical_junction__", cover, pt(215, 548, 337), (78, 78, 73), 10)
        box(E, "V8_ECU_Connector__", dark, pt(204, 556, 376), (61, 48, 21), 5)
        for i in range(6):
            box(E, "V8_Junction_fins__", casting, pt(193 + i * 9, 587, 336), (3, 7, 50), 1)
        box(E, "V8_Secondary_lock__", trim, pt(204, 579, 386), (33, 7, 6), 2)
        box(E, "V8_Plug_Label__", stripe, pt(204, 563, 387), (25, 10, 2))
        # Individual boots terminate on a common braided trunk. Carry the
        # aft tail back onto the lower cam sensing boss.
        trunk = braided(
            "Ignition_Loom",
            woven,
            local(
                [
                    (-266, 499, 300),
                    (-277, 489, 321),
                    (-261, 492, 346),
                    (-226, 530, 350),
                    (-184, 535, 356),
                    (-83, 536, 357),
                    (64, 535, 355),
                    (136, 535, 354),
                    (164, 538, 349),
                    (186, 543, 345),
                ]
            ),
            10,
            12,
        )
        box(E, "Ignition_Terminal__", dark, pt(-265, 493, 297), (25, 31, 37), 4)
        box(E, "Ignition_Terminal__", trim, pt(-270, 508, 304), (12, 5, 17), 1)
        ties("Ignition_Loom_Clip", dark, trunk, 10, [0.05, 0.17, 0.27, 0.54, 0.91])
        for f in (0.138, 0.846):
            c, d = locate(trunk, f)
            band("Ignition_Loom_Clip", stripe, c, d, 10.6, 11, 14)
            for offset in (-4, 2):
                band("Ignition_Loom_Clip", dark, c + offset * d, d, 10.9, 1, 14)
        band("Ignition_Loom_Clip", dark, pt(174, 541, 347), ax, 15, 16, 14)
        for j in range(4):
            dx = (j - 1.5) * 104 + s * 11
            # The last pair turns aft away from the electrical junction.
            direction = -1 if j == 3 else 1
            q0 = dx + direction * 29
            toe = pt(q0, 491, 318)
            c, d = locate(trunk, x=x + q0)
            band("Ignition_Loom_Retainer", dark, c, d, 12.3, 16, 14)
            band("Ignition_Loom_Retainer", titanium, c, d, 13.3, 7, 14)
            cyl(E, "Ignition_Retainer__", cover, toe, c - bank * 9, 8, 10)
            joint = c + up * 25 - z * 12 - ax * direction * 7
            # Plug housing, recessed catch, terminals and red secondary lock.
            rot = (s * pi / 4, 0, 0)
            box(E, "Ignition_Plug__", dark, pt(dx, 566, 305), (36, 24, 33), 4, rot)
            box(E, "Ignition_Plug__", cover, pt(dx, 576, 315), (35, 6, 28), 2, rot)
            box(E, "Ignition_Tab__", trim, pt(dx, 582, 306), (22, 6, 12), 2, rot)
            for h in (-1, 1):
                box(E, "Ignition_Plug__", dark, pt(dx + 14 * h, 578, 308), (3, 10, 16), 1, rot)
            for t in range(3):
                h = t - 1
                socket = pt(dx + 7 * h, 577, 317)
                band("Ignition_Socket", dark, socket, bank, 3.35, 8, 10)
                band("Ignition_Socket", gold, socket + bank * 4, bank, 2.4, 1.5, 9)
                cable(
                    "Ignition_Conductor",
                    wires[t],
                    [
                        socket + bank * 3,
                        pt(dx + 7 * h, 578, 325),
                        pt(dx + 5.8 * h + direction * 6, 573, 333),
                        pt(dx + direction * 16 + 3.9 * h, 568, 341),
                        joint + ax * 3.4 * h,
                        joint.lerp(c, .16) + z + ax * 3.3 * h,
                    ],
                    1.32,
                )
            boot("Ignition_Boot", sheathing, [joint, joint * 0.55 + c * 0.45 + z * 3, c], 6.28, 5)
            # Offset mounting clip retains each drop without crossing the branch.
            bracket = pt(q0 + 17 * direction, 500, 329)
            box(E, "Ignition_Retainer__", cover, bracket, (18, 15, 23), 3, rot)
            bolt(bracket + bank * 7, bank, 4, E, "Ignition")
            band("Ignition_Loom_Retainer", dark, c + ax * direction * 9, d, 11.3, 8, 12)
        # Two-level connector and sealed forward feed. The engine plug and
        # bulkhead receptacle mate on x=-607, disengaging on explosion.
        box(E, "V8_ECU_Connector__", dark, pt(216, 554, 391), (42, 39, 14), 4)
        box(E, "V8_Secondary_lock__", trim, pt(215, 573, 394), (27, 5, 8), 1)
        for i in range(3):
            box(E, "V8_Secondary_lock__", cover, pt(217, 541 + i * 8, 399), (35, 3, 7), 0.8)
        out = pt(218, 552, 417)
        boot("Ignition_Boot", sheathing, [pt(218, 552, 397), pt(218, 552, 408), out], 12, 4, 10)
        lead = braided(
            "Ignition_Feed",
            woven,
            [
                out,
                pt(212, 554, 453),
                pt(210, 570, 483),
                pt(214, 578, 504),
                pt(230, 578, 515),
                pt(248, 577, 518),
                pt(259, 577, 518),
            ],
            10.7,
        )
        ties("Ignition_Loom_Clip", dark, lead, 11, [0.16, 0.65])
        for y1, r1, l1, m1 in [
            (254, 13, 13, dark),
            (261, 17, 8, titanium),
            (267, 18, 5, dark),
            (271, 17, 4, cover),
        ]:
            band("Ignition_Feed_Plug", m1, pt(y1, 577, 518), ax, r1, l1, 14)
        band("Harness_Bulkhead", titanium, pt(276, 577, 518), ax, 21, 6, 16, C)
        box(C, "Harness_Bulkhead__", dark, pt(297, 577, 540), (43, 62, 132), 5)
        for h in (-1, 1):
            for t in (-1, 1):
                bolt(pt(275, 577 + 21 * h, 539 + 33 * t), -ax, 3.2, C, "Harness_Bulkhead")
        # Pressure and return lines leave the oil distributor forward of the
        # primary pipes and run as a matched pair below the steel hardline.
        box(E, "V8_Oil_Distributor__", casting, pt(159, 335, 252), (77, 73, 42), 7)
        cyl(E, "V8_Oil_Distributor__", casting, pt(159, 334, 220), pt(159, 334, 250), 23, 18)
        for t in (-1, 1):
            a = fitting("Oil_Union", pt(159 + 20 * t, 342, 274), z, 8)
            tee = pt(-230 + 9 * t, 446, 466)
            b = fitting("Turbo_Union", tee, up, 7)

            pipepath = braided(
                "Turbo_Oil_Line",
                woven,
                [
                    a,
                    *local(
                        [
                            (148, 343, 325) if t < 0 else (188, 338, 324),
                            (195, 358, 333) if t < 0 else (205, 357, 302),
                            (198, 402, 344) if t < 0 else (213, 390, 349),
                            (209 + t * 12, 468, 378),
                            (178, 489 + t * 9, 395),
                            (77, 500 + t * 9, 396),
                            (-39, 505 + t * 9, 400),
                            (-133, 507 + t * 9, 411),
                            (-177 + 4 * t, 524 + t * 9, 396 + 6 * t),
                            (-220 + 9 * t, 514 + t * 8, 406 + 9 * t),
                            (-231 + 10 * t, 493, 437 + 4 * t),
                            (-230 + 9 * t, 485, 458),
                        ]
                    ),
                    b,
                ],
                6.1,
            )
            ties("Oil_Union", zinc, pipepath, 6.1, [0.079, 0.32, 0.49, 0.79, 0.94])
            # Tap into the turbo bearing carrier.
            band("Turbo_Union", titanium, tee - up * 4, up, 10, 14, 12)
            for x1 in (-72, 119):
                p0, d0 = locate(pipepath, x=x + x1)
                band("Oil_Union", dark, p0, d0, 8.6, 13, 12)
                band("Oil_Union", alloy, p0, d0, 9.3, 9, 14)
                if t > 0:
                    foot = pt(x1, 470, 329)
                    cyl(E, "Oil_Union__", titanium, p0 - z * 6 - up * 8, foot, 4.2, 8)
                    bolt(foot, z, 5, E, "Oil_Union")
        # Double-lipped coolant hose, with its ends tangent to the crimp
        # barrels. Keep a little extra length for relative engine movement.
        a = fitting("Coolant_Union", pt(104, 276, 150), z, 15)
        b = fitting("Coolant_Union", pt(40, 199, 147), z, 15)
        hose = cable(
            "Coolant_Bypass",
            sheathing,
            [
                a,
                a + z * 13,
                *local(
                    [
                        (115, 252, 205),
                        (127, 223, 210),
                        (125, 192, 218),
                        (99, 176, 220),
                        (58, 181, 214),
                    ]
                ),
                b + z * 8,
                b,
            ],
            14,
            [0.08, 0.87],
            zinc,
            seg=13,
        )
        for f in (0.118, 0.83):
            c, d = locate(hose, f)
            band("Coolant_Union", titanium, c, d, 15.7, 12, 16)
            band("Coolant_Union", zinc, c + d * 4, d, 16, 2, 16)
            box(E, "Coolant_Union__", zinc, c + ax * 13, (12, 10, 9), 1)
        # Three small signal wires enter a sealed pressure sensor on the charge tube.
        center = pt(113, 611, 504)
        band("Boost_Sensor", titanium, center - bank * 9, bank, 16, 25, 16)
        box(E, "Boost_Sensor__", dark, center, (41, 31, 37), 6)
        box(E, "Sensor_Connector__", casting, center - ax * 24, (14, 23, 24), 3)
        box(E, "Sensor_Lock__", trim, center - ax * 25 + up * 11, (11, 4, 12), 1)
        branch = pt(57, 643, 487)
        for k in (-1, 0, 1):
            p0 = center - ax * 30 + z * k * 5
            band("Sensor_Connector", dark, p0, ax, 2.4, 6, 9)
            cable(
                "Sensor_Lead",
                wires[k + 2],
                [
                    p0,
                    p0 - ax * 9,
                    pt(64, 622, 499 + 5 * k),
                    pt(58, 636, 492 + 4 * k),
                    branch + z * 2.7 * k,
                ],
                1.28,
            )
        boot("Boost_Sensor_Loom", sheathing, [branch, pt(57, 650, 474), pt(66, 657, 460)], 5.3, 5)
        signal = braided(
            "Boost_Sensor_Loom",
            woven,
            local(
                [
                    (66, 657, 460),
                    (86, 677, 445),
                    (147, 652, 418),
                    (178, 603, 394),
                    (185, 573, 391),
                    (183, 557, 381),
                ]
            ),
            5.2,
        )
        ties("Boost_Sensor_Loom_Clip", dark, signal, 5.2, [0.12, 0.54, 0.87])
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
        # A pair of clipped sensor runs along the outboard subframe.
        # The forward couplers remain on the stationary bulkhead.
        for t in (-1, 1):

            def pickup(xx, y, z0):
                return Vector((xx, y + t * 8, s * z0))

            front = pickup(-597, 577, 580)
            rear = pickup(-1524, 551, 439)
            path = braided(
                "Chassis_Sensor_Loom",
                woven,
                [
                    front,
                    pickup(-602, 581, 600),
                    pickup(-652, 593, 604),
                    pickup(-744, 578, 590),
                    pickup(-918, 525, 562),
                    pickup(-1049, 543, 567),
                    pickup(-1206, 549, 538),
                    pickup(-1347, 560, 493),
                    pickup(-1493, 573, 462),
                    rear,
                ],
                4.6,
                8,
                C,
            )
            for f in (0.05, 0.12, 0.33, 0.52, 0.76, 0.95):
                c, d = locate(path, f)
                band("Chassis_Sensor_Loom", dark, c, d, 6.2, 10, 12, C)
                if t == 1:
                    box(C, "Chassis_Sensor_Loom__", dark, c - up * 8, (9, 22, 12), 2)
            band("Harness_Bulkhead", dark, front, z, 7, 24, 12, C)
            band("Harness_Bulkhead", titanium, front + z * 6, z, 7.8, 5, 12, C)
            band("Chassis_Sensor_Loom", dark, rear, -ax, 7.6, 18, 14, C)
        box(C, "Chassis_Sensor_Loom__", cover, (-1536, 551, s * 433), (22, 35, 34), 4)
        band("Chassis_Sensor_Loom", alloy, (-1540, 544, s * 423), z, 16, 27, 14, C)
        bolt((-1540, 544, s * 443), z, 6, C, "Chassis_Sensor_Loom")
    # Crimped cam sensing returns, joined through a central rubber gland.
    box(E, "Valley_Control_Box", cover, (x + 124, 508, 0), (78, 45, 38), 8)
    # Ribbed oil pan and drain plug.
    for i in range(11):
        box(E, "V8_Sump_Fins__", casting, (x - 209 + 42 * i, 171, 0), (7, 9, 236), 2)
    bolt((x + 124, 164, 45), -up, 10)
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
        for dx, y, zz in [(-393, 642, 119)]:
            bolt((x + dx, y, zz * s), -ax if dx == -393 else (0, 0, s), 4, E, "V8_Intake")
