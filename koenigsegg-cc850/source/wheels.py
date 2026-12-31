"""Five true circular windows per wheel, including turned inner walls and rim pockets."""
from joins import *

satin = mat("Forged wheel face", "#d6dbe0", 0.79, 0.245)
cut = mat("Machined pocket", "#78828a", 0.74, 0.265)
rim = mat("Machined lip", "#d9dde1", 0.84, 0.186)
orange = mat("Caliper enamel", "#fa480c", 0.28, 0.25)
rubber = mat("Sidewall print", "#11151a", 0.02, 0.52)
white = mat("Tyre stencil", "#e5e8e8", 0.04, 0.47)


def face(p, x, y, z, s, r):
    scale = r / 254

    # The five radial sectors share the same centre and outer boundaries.
    def local(angle, u, v, d):
        return (
            x + scale * (u * cos(angle) - v * sin(angle)),
            y + scale * (u * sin(angle) + v * cos(angle)),
            s * (z + d),
        )

    def depth(u, v):
        # Mill recesses between the five apertures. The small pockets and
        # centre relief are cut into the same curved blank as the wheel face.
        q = hypot(u, v)
        cs, sn = cos(pi / 5), sin(pi / 5)
        U = u * cs + abs(v) * sn
        V = abs(v) * cs - u * sn
        slot = (
            (abs(U - 209) / 21) ** 6 + (abs(V) / (25 + 6 * clip((U - 188) / 42))) ** 6
        ) ** (1 / 6)
        floor = ease((1.09 - slot) / 0.36)
        lip = bell((slot - 1.11) / 0.11)
        clearance = hypot(u - 157, v) - 85.3
        core = ease((clearance - 3) / 10) * ease((127 - q) / 27)
        return (
            3
            + 4.4 * bell((q - 163) / 90)
            - 17 * core
            - 4.5 * ease((q - 219) / 32)
            - 11.6 * floor
            + 0.5 * lip
            - 1.4 * ease((12 - clearance) / 12)
        )

    for k in range(5):
        phase = -pi / 2 + k * tau / 5
        R = 250
        d = 157
        rad = 85.3
        outer = [(R * cos(a), R * sin(a)) for a in vals(-pi / 5, pi / 5, 78)[:-1]]
        outer.extend((r * cos(pi / 5), r * sin(pi / 5)) for r in vals(R, 0, 76)[:-1])
        outer.extend((r * cos(pi / 5), -r * sin(pi / 5)) for r in vals(0, R, 76)[:-1])
        inner = []
        for a, b in outer:
            phi = atan2(b, a - d)
            inner.append((d + rad * cos(phi), rad * sin(phi)))

        def loop(k, dd):
            return [
                local(
                    phase,
                    lerp(a, c, k),
                    lerp(b, e, k),
                    depth(lerp(a, c, k), lerp(b, e, k)) + dd,
                )
                for (a, b), (c, e) in zip(inner, outer)
            ]

        skin(
            p,
            "Rim_Telephone_Dial__",
            satin,
            [loop(a, 0) for a in vals(0, 1, 25)],
        )

        def circle(r, dd):
            return [
                local(phase, d + (a - d) * r, b * r, depth(a, b) + dd) for a, b in inner
            ]

        skin(
            p,
            "Rim_Polished_Fillet__",
            rim,
            [
                circle(1, 0),
                circle(0.991, -0.3),
                circle(0.977, -1.7),
                circle(0.97, -3.3),
            ],
        )
        skin(
            p,
            "Rim_Aperture__",
            cut,
            [
                circle(0.97, -3.3),
                circle(0.967, -8),
                circle(0.98, -22),
                circle(1.025, -37),
            ],
        )
        skin(
            p,
            "Rim_Inner_Web__",
            cut,
            [loop(a, -37) for a in [0.02, 0.18, 0.52, 0.79, 1]],
        )

        # Narrow highlight on the inner bevel, and a recessed five-lobed hub.
        tube(p, "Rim_Bored_Edge__", rim, circle(0.976, -2.1), 0.59, 6, True)

        def lip(a):
            ang = phase + pi / 5 + a
            rho = 65 + 32 * (cos(a * 5) * 0.5 + 0.5) ** 2
            return local(
                ang,
                rho,
                0,
                depth(rho * cos(pi / 5 - abs(a)), rho * sin(pi / 5 - abs(a))) + 0.4,
            )

        line(p, "Rim_Hub_Bead__", cut, lip, vals(-pi / 5, pi / 5, 72), 0.69)
    torus(p, "Rim_Turned_Lip", rim, (x, y, z * s), 249 * scale, 2.1, "z", 112, 10)

    # Recessed washer, castle nut, six rivets and stamped shield.
    def annulus(radius, front):
        return [
            (x + radius * cos(a), y + radius * sin(a), s * (z + front))
            for a in vals(0, tau, 86)[:-1]
        ]

    skin(
        p,
        "Centerlock_Flange",
        rim,
        [
            annulus(a, b)
            for a, b in [
                (51, -15),
                (50.5, -8.2),
                (49, -7),
                (47, -6.8),
                (46, -8.2),
                (42, -8.5),
                (40, -14),
            ]
        ],
    )
    skin(
        p,
        "Centerlock_Nut",
        polish,
        [
            annulus(a, b)
            for a, b in [
                (43, -16),
                (42, -11),
                (40, -10),
                (40, 3),
                (37, 5),
                (31, 5.5),
                (30, 4),
            ]
        ],
    )
    for j in range(24):
        a = tau * j / 24

        def tooth(r, h, k):
            return [
                (x + r * cos(a + ph), y + r * sin(a + ph), s * (z + h))
                for ph in [-k, k]
            ]

        points = [
            tooth(r, h, w)
            for r, h, w in [
                (39, -9, 0.103),
                (42, -8, 0.091),
                (42.5, 2, 0.088),
                (41, 4, 0.076),
                (38, 5, 0.078),
            ]
        ]
        grid(p, "Centerlock_Spline__", bezel, points, s > 0, False)
        for k in (0, 1):
            mesh(
                p,
                "Centerlock_Flat__",
                polish,
                [pt[k] for pt in points],
                [tuple(range(len(points)))],
            )
    skin(
        p,
        "Centerlock_Orange_Cap",
        orange,
        [
            annulus(a, b)
            for a, b in [
                (31, 1),
                (31, 5),
                (30.5, 5.95),
                (29.7, 6.6),
                (26, 6.85),
                (14, 7),
                (0.01, 7.2),
            ]
        ],
    )
    for k in range(6):
        a = tau * (k + 0.28) / 6
        xx = x + 25.8 * cos(a)
        yy = y + 25.8 * sin(a)
        for name, mt, t, r, n in [
            ("Cup", bezel, 6.9, 2.4, 16),
            ("Socket", polish, 7.12, 1.57, 6),
        ]:
            cyl(
                p,
                "Centerlock_" + name + "__",
                mt,
                (xx, yy, s * (z + 5)),
                (xx, yy, s * (z + t)),
                r,
                n,
            )
    crest = [
        (0, 16),
        (13, 12),
        (12, 4),
        (9, -5),
        (0, -16),
        (-9, -5),
        (-12, 4),
        (-13, 12),
    ]
    tube(
        p,
        "Centerlock_Emboss",
        mat("Orange emboss", "#c63207", 0.25, 0.25),
        [(x + dx, y + dy, s * (z + 7.3)) for dx, dy in crest],
        0.49,
        7,
        True,
    )

    for row in range(4):
        for j in range(4 - row):
            dx = (j - 1.5 + row * 0.5) * 5.6
            dy = 8 - row * 5
            mesh(
                p,
                "Centerlock_Stamp__",
                mat("Orange emboss", "#c63207", 0.25, 0.25),
                [
                    (x + dx + u, y + dy + v, s * (z + 7.35))
                    for u, v in ((-2.4, 0), (0, 1.7), (2.4, 0), (0, -1.7))
                ],
                [(0, 1, 2, 3)],
            )
    # Capped valve on the inside of a machined hole.
    at = local(-pi / 2, 224, -18, -18)
    k = Vector(at)
    for start, end, r, mt in (
        (0, 6, 7.2, rubber),
        (6, 12, 4.1, rim),
        (12, 19, 4.9, bezel),
    ):
        cyl(
            p,
            "Rim_Pressure_Valve__",
            mt,
            k + Vector((0, start, 0)),
            k + Vector((0, end, 0)),
            r,
            16,
        )
    for start in range(13, 20, 2):
        torus(
            p,
            "Rim_Valve_Rib__",
            rubber,
            k + Vector((0, start, 0)),
            4.9,
            0.45,
            "y",
            18,
            6,
        )


polish = mat("Black nickel", "#1b2028", 0.72, 0.175)
bezel = mat("Recessed bolts", "#434349", 0.69, 0.31)


def sidewall(p, x, y, s, r, z):
    # White sidewall bands and dark model name on opposite arcs.
    def q(t, dy=0, d=0):
        return (
            x + (r + dy) * cos(t),
            y + (r + dy) * sin(t),
            s * (z - 0.004 * dy * dy + d),
        )

    # Raised tyre mould lines, vent marks and size lettering run with the tyre.
    for delta in (-21, -17, 16, 19):
        tube(
            p,
            "Tyre_Bead__",
            rubber,
            [q(a, delta, 0.26) for a in vals(0, tau, 164)[:-1]],
            0.62,
            6,
            True,
        )
    for a in (pi - 0.62, tau - 0.62):
        patch(
            p,
            "Tyre_Label__",
            white,
            lambda t, v: q(t, v),
            vals(a - 0.40, a + 0.40, 56),
            [-14, 14],
        )
        typeface(
            p,
            "Tyre_Michelin__",
            rubber,
            "MICHELIN",
            20,
            lambda u, v, d: q(a - s * u * 1.23 / r, v, 1.8 + d),
            0.048,
            0.18,
        )
        for i in range(9):
            t = a - 0.48 - i * 0.08
            patch(
                p,
                "Tyre_Checker__",
                white,
                lambda k, v: q(t + k + 0.009 * v / 8, (-6 if i % 2 else 6) + v, 0.25),
                vals(0, 0.068, 4),
                [-5.8, 5.8],
            )
        typeface(
            p,
            "Tyre_Model__",
            rubber,
            "PILOT SPORT CUP 2 R",
            16,
            lambda u, v, d: q(a + 1.0 - s * u / r, v, 0.45 + d),
            0.039,
            0.13,
        )

    for a in (pi - 2.09, tau - 2.09):
        typeface(
            p,
            "Tyre_Rating__",
            rubber,
            "265/35 ZR20" if r < 310 else "325/30 ZR21",
            9.6,
            lambda u, v, d: q(a - s * u / r, v, 0.9 + d),
            0.032,
            0.04,
        )
        for i in range(-5, 6):
            t = a + 0.23 + i * 0.012
            tube(
                p,
                "Tyre_Mould__",
                rubber,
                [q(t, -4, 0.46), q(t + 0.009, 4, 0.46)],
                0.63,
                5,
            )


def brakes(axle, x, y, z, s, back):
    # The disc holes follow the rotating friction track. The parking brake,
    # its carrier and both bleed screws remain on the stationary upright.
    face = 924 if back else 890
    for radius in (118, 124, 165, 183, 190):
        torus(
            axle,
            "Brake_Wear_Line__",
            mat("Carbon ceramic groove", "#4a4b4d", 0.53, 0.39),
            (x, y, s * (face + 0.25)),
            radius,
            0.32,
            "z",
            112,
            5,
        )
    for i in range(12):
        a = tau * (i + 0.5) / 12
        u, w = x + 103 * cos(a), y + 103 * sin(a)
        cyl(
            axle,
            "Brake_Floating_Bobbin__",
            rim,
            (u, w, s * (face - 6)),
            (u, w, s * (face + 3)),
            5.3,
            14,
        )
        cyl(
            axle,
            "Brake_Bobbin_Socket__",
            polish,
            (u, w, s * (face + 2)),
            (u, w, s * (face + 3.4)),
            3.6,
            6,
        )
    if back:
        # The auxiliary orange carrier is visible behind the two lower ports.
        def bracket(u, v, d):
            angle = pi * 1.175 + u / 181
            return (
                x + (176 + v) * cos(angle),
                y + (176 + v) * sin(angle),
                s * (face + d),
            )

        def flange(k, d):
            return [bracket(a * k, b * k, d) for a, b in loop2(0, 0, 55, 33, 0.52, 48)]

        skin(
            axle,
            "Brake_Parking_Caliper",
            orange,
            [
                flange(r, d)
                for r, d in [
                    (0.001, -48),
                    (0.9, -47),
                    (1, -36),
                    (1, 9),
                    (0.96, 18),
                    (0.89, 23),
                    (0.7, 25),
                    (0.1, 26),
                    (0.001, 26),
                ]
            ],
        )
        for h in [-1, 1]:
            pt = bracket(h * 36, -5, 24)
            cyl(
                axle,
                "Brake_Parking_Retainer__",
                bezel,
                pt,
                Vector(pt) + Vector((0, 0, 4 * s)),
                7.8,
                12,
            )
            cyl(
                axle,
                "Brake_Parking_Fastener__",
                rim,
                Vector(pt) + Vector((0, 0, 4 * s)),
                Vector(pt) + Vector((0, 0, 8 * s)),
                5,
                6,
            )
        tube(
            axle,
            "Brake_Parking_Bridge",
            polish,
            [bracket(a, 7, 26.5) for a in vals(-31, 31, 16)],
            3,
            9,
        )
    for side in (-1, 1):
        a = (-0.51 if back else pi + 0.49) + side * 0.32
        u = x + (188 if back else 197) * cos(a)
        v = y + (188 if back else 197) * sin(a)
        for d, r, m in [(16, 6.5, bezel), (19, 5.1, rim), (24, 3.8, polish)]:
            cyl(
                axle,
                "Brake_Bleeder__",
                m,
                (u, v, s * (face + 8)),
                (u, v, s * (face + d)),
                r,
                6,
            )


def build():
    for s, tag in [(-1, "L"), (1, "R")]:
        for suffix, x, y, z, r, rt, width in [
            ("F", XF, 350, 972, 254, 303, 983.4),
            ("R", XR, 367, 997, 267, 318, 1009.86),
        ]:
            p = "Pivot_WheelSpin_" + suffix + tag
            face(p, x, y, z, s, r)
            sidewall(p, x, y, s, rt, width)
            brakes("Pivot_Corner_" + suffix + tag, x, y, z, s, suffix == "R")
