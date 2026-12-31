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
        q = hypot(u, v)
        return (
            2.4
            + 5.2 * bell((q - 163) / 90)
            - 16 * ease((92 - q) / 40)
            - 4.5 * ease((q - 219) / 32)
        )

    for k in range(5):
        phase = -pi / 2 + k * tau / 5
        R = 250
        d = 156
        rad = 84.6
        outer = [(R * cos(a), R * sin(a)) for a in vals(-pi / 5, pi / 5, 52)[:-1]]
        outer.extend((r * cos(pi / 5), r * sin(pi / 5)) for r in vals(R, 0, 66)[:-1])
        outer.extend((r * cos(pi / 5), -r * sin(pi / 5)) for r in vals(0, R, 66)[:-1])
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
            [loop(a, 0) for a in [0, 0.02, 0.08, 0.17, 0.3, 0.44, 0.62, 0.78, 0.9, 1]],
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

        # Small milled pockets at the outer end of the web.
        def recess(a, b, h):
            u, v = 210 + a * 18, b * (24 + a * 4)
            return local(phase + pi / 5, u, v, depth(u, v) + h)

        outline = loop2(0, 0, 1, 1, 0.28, 32)
        skin(
            p,
            "Rim_Scallop__",
            cut,
            [
                [recess(a * k, b * k, h) for a, b in outline]
                for k, h in [
                    (1.05, 0.45),
                    (1, 1.1),
                    (0.90, 1.75),
                    (0.77, 0.85),
                    (0.6, 0.64),
                    (0.26, 0.64),
                    (0.001, 0.64),
                ]
            ],
        )

        def hub(a):
            ang = phase + pi / 5 + a
            rho = 52 + 29 * (cos(a * 5) * 0.5 + 0.5) ** 2
            return local(ang, rho, 0, depth(rho, 0) + 0.7)

        line(p, "Rim_Hub_Bead__", rim, hub, vals(-pi / 5, pi / 5, 48), 1.25)
    torus(p, "Rim_Turned_Lip", rim, (x, y, z * s), 249 * scale, 2.1, "z", 112, 10)
    cyl(p, "Centerlock_Recess", edge, (x, y, (z - 25) * s), (x, y, s * (z - 8)), 46, 60)
    cyl(
        p,
        "Centerlock_Orange_Cap",
        orange,
        (x, y, (z + 1) * s),
        (x, y, s * (z + 6)),
        31,
        60,
    )
    for k in range(6):
        a = tau * k / 6
        cyl(
            p,
            "Centerlock_Fastener__",
            bezel,
            (x + 26 * cos(a), y + 26 * sin(a), s * (z + 5)),
            (x + 26 * cos(a), y + 26 * sin(a), s * (z + 6.6)),
            2.3,
            12,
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
        [(x + dx, y + dy, s * (z + 6.65)) for dx, dy in crest],
        0.74,
        7,
        True,
    )


bezel = mat("Recessed bolts", "#434349", 0.69, 0.31)


def sidewall(p, x, y, s, r, z):
    # White sidewall bands and dark model name on opposite arcs.
    def q(t, dy=0, d=0):
        return (
            x + (r + dy) * cos(t),
            y + (r + dy) * sin(t),
            s * (z - 0.004 * dy * dy + d),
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
            lambda u, v, d: q(a - s * u / r, v, 1.6 + d),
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
            15,
            lambda u, v, d: q(a + 1.19 - s * u / r, v, 0.45 + d),
            0.039,
            0.13,
        )


def build():
    for s, tag in [(-1, "L"), (1, "R")]:
        for suffix, x, y, z, r, rt, width in [
            ("F", XF, 350, 972, 254, 303, 983.4),
            ("R", XR, 367, 997, 267, 318, 1010.45),
        ]:
            p = "Pivot_WheelSpin_" + suffix + tag
            face(p, x, y, z, s, r)
            sidewall(p, x, y, s, rt, width)
