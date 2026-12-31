"""CC850 ESS console and analogue instrument binnacle, in full-size millimetres."""
from joins import *

ink = mat("Gauge face", "#131319", 0.18, 0.43)
tick = mat("Instrument ivory", "#fffbec", 0.13, 0.37, 1, 0.28)
polish = mat("Polished black alloy", "#35353c", 0.83, 0.15)
leather = mat("Vermilion leather", "#df4621", 0.02, 0.41)
hide = mat("Steering leather", "#1d1b1b", 0.025, 0.42)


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
        import dials

        dials.build(at, offset)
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


def build():
    import selector

    clockwork()
    selector.build()
