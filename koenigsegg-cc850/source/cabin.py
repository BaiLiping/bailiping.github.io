"""CC850 ESS console and analogue instrument binnacle, in full-size millimetres."""
from joins import *

ink = mat("Gauge face", "#131319", 0.18, 0.43)
tick = mat("Instrument ivory", "#fffbec", 0.13, 0.37, 1, 0.28)
dial = mat("Recessed gauge", "#252329", 0.33, 0.4)
polish = mat("Polished black alloy", "#35353c", 0.83, 0.15)
leather = mat("Vermilion leather", "#df4621", 0.02, 0.41)
hide = mat("Steering leather", "#1d1b1b", 0.025, 0.42)
wood = mat("Walnut grip", "#4b2c21", 0.06, 0.27)
gold = mat("Flag yellow", "#ffca0b", 0.09, 0.34)
blue = mat("Flag blue", "#0c44a6", 0.28, 0.27)
steel = mat("Shifter guide plate", "#b4b1ac", 0.73, 0.26)


def clockwork():
    # The concentric dial is flanked by two smaller three-instrument pods.
    def face(y, z, d=0):
        return 250 + 0.29 * (y - 677) - d, y, z - 345

    for offset in (-1, 0, 1):
        cy = 698 if not offset else 655
        cz = offset * 90
        r = 52 if not offset else 38

        def at(a, b, d=0):
            return face(cy + b, cz + a, d)

        def ring(r, d):
            return [at(r * cos(a), r * sin(a), d) for a in vals(0, tau, 88)[:-1]]

        skin(
            C,
            "Chronocluster_Case__",
            polish,
            [
                ring(r * k, d)
                for k, d in [
                    (0.001, -58),
                    (0.8, -55),
                    (1, -18),
                    (1, 4),
                    (0.985, 8),
                    (0.925, 9),
                    (0.9, 4),
                    (0.001, 2),
                ]
            ],
        )
        tube(C, "Chronocluster_Rim__", chrome, ring(r * 0.982, 7.3), 0.82, 8, True)
        tube(
            C,
            "Chronocluster_Glint__",
            bezel_material(),
            ring(r * 0.87, 5.8),
            0.54,
            8,
            True,
        )

        def disc(rad, d, m):
            skin(
                C,
                "Chronocluster_Face__",
                m,
                [ring(rad * t, d) for t in (0.001, 0.4, 1)],
            )

        disc(r * 0.91, 4.7, ink)
        if not offset:
            disc(42, 4.85, dial)
            disc(36, 4.96, ink)
            disc(29, 5.04, dial)
            disc(23, 5.12, ink)
            for radius, ns, count, digits, height in [
                (46, 85, 10, 1, 3.8),
                (34, 70, 5, 30, 3.3),
                (21, 30, 5, 0.5, 2.7),
            ]:
                for i in range(ns + 1):
                    a = -pi / 2 - i * (1.93 * pi / ns)
                    u, w = cos(a), sin(a)
                    m = 2.7 if i % count == 0 else 0.92
                    tube(
                        C,
                        "Chronocluster_Index__",
                        tick,
                        [
                            at((radius - m) * u, (radius - m) * w, 5.4),
                            at(radius * u, radius * w, 5.4),
                        ],
                        0.20 if i % count == 0 else 0.112,
                        5,
                    )
                    if i % count == 0:
                        num = f"{digits*(i//count):g}"
                        typeface(
                            C,
                            "Chronocluster_Print__",
                            tick,
                            num,
                            height,
                            lambda x, y, d: at(
                                (radius - 5.3) * u + x, (radius - 5.3) * w + y, 5.46 + d
                            ),
                            0.012,
                            0,
                        )
            for word, x, y in [
                ("BOOST", -8, 0),
                ("bar", 8, 0),
                ("km/h", 5, -29),
                ("rpm", 6, -40),
            ]:
                typeface(
                    C,
                    "Chronocluster_Print__",
                    tick,
                    word,
                    1.63,
                    lambda a, b, d: at(x + a, y + b, 5.5 + d),
                    0.023,
                    0,
                )
            tube(
                C,
                "Chronocluster_Speed_Hand",
                tick,
                [at(0.1, -31, 6.6), at(0, 0, 6.6)],
                0.59,
                8,
            )
            tube(
                C,
                "Chronocluster_Needle",
                tick,
                [at(x, y, 7.4) for x, y in loop2(0, -11, 2.14, 12, 0.56)],
                0.52,
                8,
                True,
            )
            ball(C, "Chronocluster_Hub", metal, at(0, 0, 7.4), (1.6, 2.2, 2.2), 24, 12)
        else:
            for j, label in enumerate(
                ("FUEL", "OIL", "V") if offset > 0 else ("C", "OIL", "C")
            ):
                a = pi * 0.5 + tau * j / 3
                x, y = 18 * cos(a), 18 * sin(a)
                skin(
                    C,
                    "Chronocluster_Subdial__",
                    dial,
                    [
                        [
                            at(x + k * cos(t), y + k * sin(t), 5.24)
                            for t in vals(0, tau, 42)[:-1]
                        ]
                        for k in (0.03, 14.58)
                    ],
                )
                for i in range(13):
                    t = a - 1.11 + i * 2.22 / 12
                    tube(
                        C,
                        "Chronocluster_Aux_Index__",
                        tick,
                        [
                            at(x + q * cos(t), y + q * sin(t), 5.6)
                            for q in (10.4 if i % 4 == 0 else 12, 13.4)
                        ],
                        0.22,
                        5,
                    )
                typeface(
                    C,
                    "Chronocluster_Print__",
                    tick,
                    label,
                    2.6,
                    lambda u, v, d: at(x + u, y + v + 2, 5.72 + d),
                    0.021,
                    0,
                )
                tube(
                    C,
                    "Chronocluster_Aux_Hand__",
                    tick,
                    [
                        at(x + q * cos(a + 0.62), y + q * sin(a + 0.62) - 2, 6)
                        for q in (0, 10)
                    ],
                    0.57,
                    9,
                )
        tube(
            C,
            "Chronocluster_Mount__",
            polish,
            [at(0, 0, -12), face(597, cz * 0.74, -28)],
            6,
            12,
        )
    path = [
        face(608 + 173 * sin(t), 145 * cos(t), -30) for t in vals(-0.26, pi + 0.26, 100)
    ]
    tube(C, "Chronocluster_Hood", leather, path, 10, 16)
    tube(
        C,
        "Chronocluster_Back",
        carbon,
        [Vector(q) + Vector((28, -6, 0)) for q in path],
        24,
        18,
    )

    # Continuous circular rim with leather grips and an exposed carbon crown.
    def arc(a):
        return 141 + 36 * sin(a), 620 + 152 * sin(a), -345 + 156 * cos(a)

    for i, (l, r, m) in enumerate(
        [(pi * 0.33, pi * 0.67, carbon), (pi * 0.67, pi * 2.33, hide)]
    ):
        tube(C, "Steering_Rim__", m, [arc(a) for a in vals(l, r, 180)], 16.8, 20)
    for t in vals(0.76 * pi, 2.23 * pi, 144):
        tube(
            C,
            "Steering_Stitch__",
            leather,
            [
                Vector(arc(t + k)) + Vector((-12, -9 * sin(t), -9 * cos(t)))
                for k in (0, 0.018)
            ],
            0.61,
            6,
        )
    typeface(
        C,
        "Dash_Badge",
        tick,
        "CC850",
        13,
        lambda u, v, d: (346 - d, 602 + v, 390 + u),
        0.045,
        0.14,
    )


def bezel_material():
    return mat("Dial lip", "#47454d", 0.6, 0.18)


def selector():
    # The H plate is assembled from milled fingers. The gaps reach the rocker
    # below the surface, and the far-right slot carries reverse and drive.
    def gate(x, z, h=0):
        return x, 437 + 0.139 * (x - 114) + h, z

    def block(n, m, x, z, y, w, b, h, rad):
        box(C, n, m, gate(x, z, y), (w, h, b), rad, (0, 0, 0.138))

    block("ESS_Well", ink, 116, 0, -14, 136, 135, 12, 5)
    for s in (-1, 1):
        block("ESS_Outer_Rail__", polish, 119, s * 71, 0, 173, 27, 13, 6)
        block("ESS_Well_Lip__", chrome, 114, s * 59, 4, 125, 2.4, 4, 1)
        block("ESS_Gate_Side__", steel, 115, s * 52, 1, 121, 12, 9, 3)
        block("ESS_Gate_End__", steel, 115 + 53 * s, 0, 1, 15, 113, 9, 4)
        for z in (-26, 0, 26):
            block("ESS_Gate_Finger__", steel, 115 + s * 30, z, 1, 45, 11, 9, 4.4)
        block("ESS_Frame__", polish, 117 + s * 69, 0, -1, 21, 145, 14, 6)
        for i, z in enumerate((-39, -13, 13, 39)):
            label = (("1", "3", "5", "R") if s == 1 else ("2", "4", "6", "D"))[i]
            typeface(
                C,
                "ESS_Slot_Label__",
                ink,
                label,
                6.3,
                lambda a, b, d: gate(115 + s * 53 + b, z + a, 5.71 + d),
                0.018,
                0,
            )
    block("ESS_Start_Base", polish, 30, 0, -6, 35, 102, 18, 8)
    block("ESS_Start_Button", steel, 31, 0, 3, 26, 57, 4, 2)
    for word, x in [("START", 36), ("STOP", 26)]:
        typeface(
            C,
            "ESS_Start_Legend__",
            ink,
            word,
            6,
            lambda a, b, d: gate(x + b, a, 5.4 + d),
            0.018,
            0,
        )
    tube(
        C,
        "ESS_Lever",
        polish,
        [(114, 398, 0), (114, 437, 0), (106, 538, 0), (104, 548, 0)],
        7,
        24,
    )
    cyl(C, "ESS_Ferrule", chrome, (104, 531, 0), (104, 551, 0), 8, 36, 19)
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
        return 103 + r * cos(a), y, r * sin(a)

    patch(C, "ESS_Walnut_Grip", wood, knob, vals(0, tau, 88), vals(544, 602, 48), False)
    for j in range(75):
        a = tau * j / 75
        line(
            C,
            "ESS_Wood_Grain__",
            mat("Walnut grain", "#241616", 0.05, 0.31),
            lambda y: knob(a + 0.008 * sin(y * 0.18 + j), y),
            vals(550 + 4 * sin(j), 599, 19),
            0.20 + 0.08 * sin(j),
        )
    cyl(C, "ESS_Flag_Bead", chrome, (103, 599, 0), (103, 602, 0), 14, 56)
    cyl(C, "ESS_Flag_Blue", blue, (103, 602, 0), (103, 602.55, 0), 13, 56)
    box(C, "ESS_Flag_Cross", gold, (103, 602.7, -2.3), (24.8, 0.31, 3.5))
    box(C, "ESS_Flag_Cross", gold, (103, 602.71, 0), (3.5, 0.31, 25.64))


def build():
    clockwork()
    selector()
