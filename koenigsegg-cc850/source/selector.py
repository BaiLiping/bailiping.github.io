"""Engage Shift System. The gated selector sits in a vented bridge over the tunnel."""
from joins import *
from mathutils.geometry import tessellate_polygon

nickel = mat("Machined ESS gate", "#aaaeb2", 0.83, 0.24)
chromeEdge = mat("Edge-polished steel", "#d7dade", 0.92, 0.17)
shadow = mat("ESS black channel", "#09090d", 0.33, 0.25)
alloy = mat("Nickel sidewall", "#555967", 0.8, 0.235)
gloss = mat("ESS piano black", "#181a22", 0.48, 0.117)
legend = mat("ESS silk print", "#e8e7dd", 0.21, 0.38, 1, 0.21)
ink = mat("Slot engraving", "#090b0e", 0.05, 0.44)
orange = mat("Key LED", "#ff6f1c", 0.15, 0.28, 1, 0.5)


def gate(u, w, h=0):
    return 114 + u, 437 + 0.139 * u + h, w


def gate_shape(delta=0):
    # Sketch one bank of the H gate with circular ends and rounded fingers.
    r = 8 + delta
    edge = 10 + delta
    centres = (-40.5, -13.5, 13.5, 40.5)
    half = []
    for j, c in enumerate(centres):
        if j == 0:
            half.append((0, c - r))
        half.extend((33 + r * sin(t), c - r * cos(t)) for t in vals(0, pi, 19))
        if j < 3:
            q = c + 13.5
            half.extend(
                (edge + (13.5 - r) * (1 - sin(t)), q - (13.5 - r) * cos(t))
                for t in vals(0, pi, 15)
            )
        else:
            half.append((0, c + r))
    return half + [(-x, y) for x, y in half[-2:0:-1]]


def loops(p, n, m, outside, inside, y):
    # Planar milled profile with the slotted inner contour left open.
    outer = [Vector((x, z, 0)) for x, z in outside]
    inner = [Vector((x, z, 0)) for x, z in reversed(inside)]
    tris = tessellate_polygon([outer, inner])
    points = [gate(x, z, y) for x, z, _ in outer + inner]
    geo = mesh(p, n, m, points, tris)
    for poly in geo.data.polygons:
        if poly.normal.z < 0:
            poly.flip()
    geo.data.update()


def border(a, b, k=0.34):
    return loop2(0, 0, a, b, k, 96)


def build():
    def ring(a, b, h, k=0.34):
        return [gate(x, z, h) for x, z in border(a, b, k)]

    loops(C, "ESS_Slotted_Gate", nickel, border(58, 54), gate_shape(1.5), 4.8)

    def slot(r, y):
        return [gate(u, w, y) for u, w in gate_shape(r)]

    skin(
        C,
        "ESS_Burnished_Bevel",
        chromeEdge,
        [slot(r, y) for r, y in [(1.5, 4.8), (0.74, 4.68), (0.18, 4.1), (0, 3.54)]],
    )
    skin(
        C,
        "ESS_Slot_Walls",
        alloy,
        [slot(r, y) for r, y in [(0, 3.54), (0, -1.7), (0.56, -2.36)]],
    )
    skin(
        C,
        "ESS_Rubber_Sleeves",
        shadow,
        [
            slot(r, y)
            for r, y in [(0.56, -2.36), (0.5, -3.3), (0.2, -6.8), (0.87, -7.7)]
        ],
    )
    box(C, "ESS_Well", ink, gate(0, 0, -13), (112, 7, 111), 3, (0, 0, 0.138))
    # Piano black flared shoulders and the upper frame around the slot plate.
    skin(
        C,
        "ESS_Carrier",
        gloss,
        [
            ring(a, b, y, k)
            for a, b, y, k in [
                (57, 53, 4.75, 0.34),
                (59, 55, 5.3, 0.34),
                (60, 56, 6.65, 0.36),
                (63, 61, 7.92, 0.34),
                (74, 76, 8.52, 0.40),
                (84, 82, 6.7, 0.45),
                (85, 83, 4.7, 0.45),
                (85, 83, 0.4, 0.45),
                (84, 82, -1.6, 0.45),
                (76, 77, -3.1, 0.38),
                (57, 55, -5.3, 0.32),
            ]
        ],
    )
    for a, b, y, m in [
        (58.8, 54.7, 5.42, shadow),
        (60.5, 57.3, 7.1, chromeEdge),
        (84.6, 82.6, 5.5, alloy),
    ]:
        tube(C, "ESS_Trim__", m, ring(a, b, y, 0.45 if a > 80 else 0.35), 0.47, 7, True)
    for s in (-1, 1):
        for i, z in enumerate((-40.5, -13.5, 13.5, 40.5)):
            label = (("1", "3", "5", "R") if s == 1 else ("2", "4", "6", "D"))[i]
            typeface(
                C,
                "ESS_Engraving__",
                ink,
                label,
                7.35,
                lambda a, b, d: gate(s * 49 + b, z + a, 5 + d),
                0.022,
                0,
            )
        # Exposed pillars, dampers, pivot caps and paired metal side plates.
        for x in (-52, 52):
            pos = Vector(gate(x, s * 66, -3))
            pt = Vector((114 + x, 374, 60 * s))
            cyl(C, "ESS_Stanchion__", polish(), pt, pos, 6.7, 24, 7.9)
            for k in range(5):
                torus(
                    C,
                    "ESS_Bellows__",
                    alloy,
                    pt.lerp(pos, 0.25 + 0.074 * k),
                    7.88,
                    0.97,
                    "y",
                    18,
                    6,
                )
            cyl(
                C,
                "ESS_Pillar_Washer__",
                chromeEdge,
                pos - Vector((0, 3, 0)),
                pos + Vector((0, 1.8, 0)),
                11.3,
                24,
            )
            centre = Vector(gate(x, s * 72, 7.94))
            cyl(C, "ESS_Cap__", alloy, centre, centre + Vector((0, 0.63, 0)), 2.46, 18)
            cyl(
                C,
                "ESS_Socket__",
                shadow,
                centre + Vector((0, 0.59, 0)),
                centre + Vector((0, 0.84, 0)),
                1.44,
                6,
            )
        for z, mt in [(54, alloy), (58, chromeEdge)]:
            tube(
                C,
                "ESS_Follower__",
                mt,
                [
                    (62, 382, z * s),
                    (87, 394, z * s),
                    (126, 409, z * s),
                    (170, 393, z * s),
                ],
                2.73,
                9,
            )
        for x in (94, 134):
            cyl(
                C,
                "ESS_Cross_Bearing__",
                alloy,
                (x, 399, 40 * s),
                (x, 399, 65 * s),
                9,
                22,
            )
            cyl(
                C,
                "ESS_Retainer__",
                chromeEdge,
                (x, 399, 65 * s),
                (x, 399, 67 * s),
                6,
                20,
            )
            cyl(
                C,
                "ESS_Retaining_Bolt__",
                shadow,
                (x, 399, 67 * s),
                (x, 399, 67.6 * s),
                3,
                6,
            )
    # Thumb switch and the protected shifter button at the rear of the gate.
    box(C, "ESS_Start_Base", gloss, gate(-77, 0, 4), (30, 10, 69), 4.8, (0, 0, 0.138))
    start = loop2(-77, 0, 13.3, 31, 0.46, 56)
    inset(C, "ESS_Start_Switch", polish(), start, gate, 10, 0.88, chromeEdge)
    for word, x in [("START", -72.6), ("STOP", -81.7)]:
        typeface(
            C,
            "ESS_Ignition_Inlay__",
            legend,
            word,
            5.8,
            lambda u, v, d: gate(x + v, u, 10.26 + d),
            0.015,
            0.02,
        )
    box(
        C,
        "ESS_Switch_Bank",
        gloss,
        gate(87, 0, 0.5),
        (28, 13.9, 173),
        5.2,
        (0, 0, 0.138),
    )
    for j, z in enumerate([-66, -33, 0, 33, 66]):
        path = loop2(88, z, 10.5, 14.2, 0.36, 40)
        inset(C, "ESS_Clam_Key__", gloss, path, gate, 7.8, 0.57, alloy)
        icon = (
            [(5, 0), (-4, -6), (-4, 6), (5, 0)]
            if j == 2
            else [(4, -8), (4, 6), (1, 8), (-4, 7), (-4, -6), (0, -8), (4, -8)]
        )
        tube(
            C,
            "ESS_Switch_Icon__",
            orange if j == 2 else legend,
            [gate(x + 88, z + a, 8.42) for x, a in icon],
            0.59,
            6,
        )
        if j != 2:
            tube(
                C,
                "ESS_Switch_Mark__",
                legend,
                [
                    gate(88 + v, z + u, 8.42)
                    for u, v in [(-6, 0), (0, 2 if j in (0, 3) else -2), (6, 0)]
                ],
                0.42,
                6,
            )
    # Moving parts share a virtual ball pivot at y=345 in the viewer.
    cyl(C, "ESS_Lever", polish(), (114, 349, 0), (114, 546, 0), 5.55, 48, 6.02)
    cyl(C, "ESS_Lever_Collar", gloss, (114, 516, 0), (114, 554, 0), 6.2, 45, 17.4)
    for y, r, metal in [
        (531, 11.3, chromeEdge),
        (537, 13.1, polish()),
        (543, 15.2, alloy),
        (548, 17.4, chromeEdge),
    ]:
        torus(C, "ESS_Lever_Band__", metal, (114, y, 0), r, 0.87, "y", 48, 7)
    levels = [
        (544, 13),
        (547, 21),
        (554, 26),
        (579, 29.4),
        (590, 28.5),
        (597, 23),
        (601, 14),
        (602, 0.1),
    ]

    def knob(a, y):
        r = interp(levels, y)
        return 114 + r * cos(a), y, r * sin(a)

    patch(
        C,
        "ESS_Walnut_Grip",
        mat("Oiled walnut", "#4a281e", 0.06, 0.22),
        knob,
        vals(0, tau, 112),
        vals(544, 602, 56),
        False,
    )
    for j in range(180):
        a = tau * j / 180
        line(
            C,
            "ESS_Wood_Grain__",
            mat("Walnut grain", "#21130f", 0.06, 0.24)
            if j % 5
            else mat("Walnut streak", "#673b26", 0.04, 0.28),
            lambda y: knob(
                a + 0.012 * sin(y * 0.13 + j * 0.3) + 0.00085 * (y - 571), y
            ),
            vals(551 + 5 * sin(j), 599.5, 18),
            0.13 + 0.056 * sin(j),
        )
    cyl(C, "ESS_Flag_Bead", chromeEdge, (114, 599, 0), (114, 602, 0), 14, 56)
    cyl(
        C,
        "ESS_Flag_Blue",
        mat("Flag blue", "#103b86", 0.28, 0.27),
        (114, 602, 0),
        (114, 602.55, 0),
        13,
        56,
    )
    gold = mat("Flag yellow", "#ffca0b", 0.09, 0.34)
    box(C, "ESS_Flag_Cross", gold, (114, 602.7, -2.3), (24.8, 0.31, 3.5))
    box(C, "ESS_Flag_Cross", gold, (114, 602.71, 0), (3.5, 0.31, 25.64))
    torus(C, "ESS_Flag_Seal", shadow, (114, 602.36, 0), 13.1, 0.49, "y", 60, 8)
    ball(
        C,
        "ESS_Flag_Crystal",
        mat("Lamp_Lens_Badge", "#586982", 0.12, 0.044, 0.10),
        (114, 602.29, 0),
        (12.98, 2.1, 12.98),
        48,
        14,
    )


def polish():
    return mat("ESS polished jet", "#2d303a", 0.78, 0.142)
