"""Concentric scales, gauge wells and open pointer hands on the CC850 Chronocluster."""
from joins import *

ink = mat("Dials | silk black", "#100e10", 0.11, 0.47)
ivory = mat("Dials | luminous ink", "#f9f4e9", 0.08, 0.38, 1, 0.46)
brush = mat("Dials | brushed ring", "#4a4442", 0.63, 0.32)
brown = mat("Dials | warm charcoal", "#322a2c", 0.29, 0.43)
flat = mat("Dials | graphite", "#211d21", 0.31, 0.375)
red = mat("Dials | redline", "#d94732", 0.22, 0.31, 1, 0.28)
glass = mat("Lamp_Lens_Instruments", "#c0c6d6", 0.28, 0.07, 0.085)
pin = mat("Dials | swivel", "#3a2421", 0.64, 0.19)


def build(at, side):
    def trace(n, mt, pts, d, rad=0.17, closed=False):
        tube(
            C,
            "Chronocluster_" + n + "__",
            mt,
            [at(u, v, d) for u, v in pts],
            rad,
            6,
            closed,
        )

    def circle(x, y, r):
        return [(x + r * cos(a), y + r * sin(a)) for a in vals(0, tau, 74)[:-1]]

    def disc(m, x, y, r, d):
        skin(
            C,
            "Chronocluster_Recess__",
            m,
            [[at(a, b, d) for a, b in circle(x, y, r * k)] for k in (0.001, 0.66, 1)],
        )

    def text(t, x, y, size, d=5.86, color=ivory):
        typeface(
            C,
            "Chronocluster_Lettering__",
            color,
            t,
            size,
            lambda a, b, h: at(x + a, y + b, d + h),
            0.009,
            0,
        )

    def hand(x, y, length, ang, w, d):
        def pt(a, b):
            return x + a * cos(ang) - b * sin(ang), y + a * sin(ang) + b * cos(ang)

        def edges(k):
            return [
                pt(a, b)
                for a, b in loop2(0.38 * length, 0, 0.4 * length * k, w * k, 0.62, 44)
            ]

        trace("Pointer", ivory, edges(1), d, 0.32, True)
        mesh(
            C,
            "Chronocluster_Pointer_Tip__",
            ivory,
            [
                at(*pt(a, b), d)
                for a, b in [
                    (0.79 * length, -0.59),
                    (0.79 * length, 0.59),
                    (length, 0.14),
                    (length, -0.14),
                ]
            ],
            [(0, 1, 2, 3)],
        )
        disc(pin, x, y, w * 1.13, d + 0.15)
        trace("Pointer_Cap", brush, circle(x, y, w * 1.16), d + 0.27, 0.16, True)
        disc(ink, x, y, w * 0.66, d + 0.32)

    if not side:
        for i, (r, m) in enumerate(
            (
                (45, brown),
                (36.5, ink),
                (34, flat),
                (25, brown),
                (20, flat),
                (17.3, brown),
            )
        ):
            disc(m, 0, 0, r, 4.87 + 0.115 * i)
            trace("Scale_Edge", ink, circle(0, 0, r), 5.58, 0.22, True)
        for radius, n, division, step, height, extent in [
            (46, 85, 10, 1, 3.8, 1.90),
            (34, 70, 5, 30, 3.21, 1.864),
        ]:
            for i in range(n + 1):
                a = -pi / 2 - extent * pi * i / n
                dx, dy = cos(a), sin(a)
                primary = i % division == 0
                end = radius - (2.53 if primary else 1.15)
                trace(
                    "Tick",
                    red if radius > 40 and i >= 81 else ivory,
                    [(dx * r, dy * r) for r in (end, radius)],
                    5.88,
                    0.18 if primary else 0.105,
                )
                if primary and (radius > 40 or i):
                    text(
                        str(i // division * step),
                        dx * (radius - 5.3),
                        dy * (radius - 5.3),
                        height,
                    )
        # Boost is a separate inner scale. Reserve room for the units around zero.
        for j, value in enumerate((0.5, 1, 1.5, 2, 2.5, -1, -0.5)):
            a = -pi / 2 - (j + 1) * pi / 4
            u, v = cos(a), sin(a)
            trace(
                "Boost_Mark",
                ivory,
                [(u * 13.4, v * 13.4), (u * 16.1, v * 16.1)],
                5.8,
                0.21,
            )
            for sign in (-1, 1):
                trace(
                    "Boost_Mark",
                    ivory,
                    [
                        (u * 13.2, v * 13.2),
                        (u * 12.23 - v * sign * 0.81, v * 12.23 + u * sign * 0.81),
                    ],
                    5.8,
                    0.16,
                )
            text(f"{value:g}", u * 18.6, v * 18.6, 2.52)
        for t in range(8):
            a = pi * (2 * t + 1) / 8
            trace(
                "Boost_Minor",
                ivory,
                [(r * cos(a), r * sin(a)) for r in (14.4, 15.55)],
                5.8,
                0.162,
            )
        text("BOOST", -8.1, 0, 2.07)
        text("bar", 6.1, -4, 2)
        text("km/h", 5, -32, 1.92)
        text("rpm", 6, -40.5, 2.15)
        text("x1000", 6, -43, 1.58)
        text("0", 0, -19.6, 2.67)
        hand(0, 0, 32.4, -pi / 2, 2.74, 7.44)
        hand(0, 0, 16.3, -pi / 2 + 0.011, 1.84, 7.81)
        trace("Tachometer", ivory, [(0, -26), (0, -36.8)], 7.89, 0.36)
        ball(C, "Chronocluster_Axle", pin, at(0, 0, 8.48), (0.9, 2.11, 2.11), 28, 12)
        trace("Hub", chrome, circle(0, 0, 2.21), 8.65, 0.18, True)
    else:

        def symbol(x, y, k):
            def mark(coords, r=0.18):
                trace("Pictogram", ivory, [(x + u, y + w) for u, w in coords], 5.94, r)

            if k in ("coolant", "transmission", "oil"):
                mark([(0, -0.8), (0, 3.25)])
                for a in range(3):
                    mark([(0, 2.65 - a * 0.83), (1.2, 2.65 - a * 0.83)])
                disc(ivory, x, y - 0.56, 0.78, 5.86)
                for yy in (-2.28, -1.47):
                    mark([(u, yy + 0.24 * sin(u * 3.1)) for u in vals(-2.56, 2.56, 19)])
                if k == "transmission":
                    outline = [
                        (
                            (3.86 + j % 2 * 0.48) * cos(j * pi / 16),
                            (3.86 + j % 2 * 0.48) * sin(j * pi / 16),
                        )
                        for j in range(33)
                    ]
                    mark(outline, 0.29)
            elif k == "fuel":
                mark([(-2, -2.4), (-2, 2.8), (0.55, 2.8), (0.55, -2.4), (-2, -2.4)])
                mark([(-1.85, 0.64), (0.5, 0.64)])
                mark(
                    [
                        (0.55, 0),
                        (1.36, -0.35),
                        (1.42, -1.76),
                        (2.15, -1.73),
                        (2.15, 1.65),
                        (1.51, 2.42),
                    ]
                )
                mark([(-2.55, -2.46), (1, -2.46)])
            elif k == "pressure":
                mark(
                    [
                        (-2, 1.6),
                        (1, 1.6),
                        (2.95, 2.62),
                        (1.33, -0.53),
                        (-2, -0.53),
                        (-2, 1.6),
                    ]
                )
                mark([(-0.61, 1.66), (-0.61, 2.76), (-1.6, 2.76), (0.4, 2.76)])
                disc(ivory, x + 2.35, y - 1.6, 0.64, 5.97)
            else:
                mark([(-3, -1.68), (-3, 1.6), (3, 1.6), (3, -1.68), (-3, -1.68)])
                mark([(-2.45, 0.14), (-0.92, 0.14)])
                mark([(1, 0.14), (2.45, 0.14)])
                mark([(1.71, -0.58), (1.71, 0.86)])

        for j, item in enumerate(
            ("fuel", "pressure", "battery")
            if side > 0
            else ("coolant", "oil", "transmission")
        ):
            a = pi * 0.5 + tau * j / 3
            x, y = 18.4 * cos(a), 18.4 * sin(a)
            disc(flat, x, y, 14.95, 5.05)
            trace("Subdial_Bezel", brush, circle(x, y, 14.7), 5.33, 0.23, True)
            trace("Subdial_Bezel", ink, circle(x, y, 14.18), 5.39, 0.24, True)
            # Pivots sit toward the outside of each of the three leaf-shaped gauges.
            x += cos(a) * 3.05
            y += sin(a) * 3.05
            b = a + pi
            for i in range(17):
                theta = b + (-1.065 + 2.13 * i / 16)
                u, v = cos(theta), sin(theta)
                trace(
                    "Subdial_Index",
                    red if i > 14 and j else ivory,
                    [
                        (x + u * t, y + v * t)
                        for t in ((12.5 if i % 4 == 0 else 13.88), 15.08)
                    ],
                    5.77,
                    0.16,
                )
                if i >= 13:
                    trace(
                        "Warning_Band",
                        ivory,
                        [
                            (x + u * 14 - v * 0.72, y + v * 14 + u * 0.72),
                            (x + u * 16.46 + v * 0.45, y + v * 16.46 - u * 0.45),
                        ],
                        5.76,
                        0.2,
                    )
            symbol(x + cos(b) * 6.45, y + sin(b) * 6.45, item)
            if side < 0:
                u, v = cos(b + 0.85), sin(b + 0.85)
                text(("120", "125", "150")[j], x + u * 10.65, y + v * 10.65, 1.96)
                u, v = cos(b - 0.89), sin(b - 0.89)
                text("°C", x + u * 10.6, y + v * 10.6, 1.91)
            hand(x, y, 14.3, b + (-1.22 if not j else 1.26), 1.27, 6.51)
    radius = 34.78 if side else 47.8
    for r, d, m in [(0.96, 6.8, brush), (0.985, 7.1, chrome), (1, 7.43, ink)]:
        trace("Crystal_Seat", m, circle(0, 0, radius * r), d, 0.21, True)
    # Thin, gently domed glass stands clear of both hands.
    skin(
        C,
        "Chronocluster_Lens__",
        glass,
        [
            [at(x, y, 9.12 + 2.06 * (1 - q * q)) for x, y in circle(0, 0, q * radius)]
            for q in vals(0.001, 1, 19)
        ],
    )
