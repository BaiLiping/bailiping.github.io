from kit import *

B = "Pivot_Body_Assembly"
F = "Pivot_Front_Lid"
A = "Pivot_Rear_Clam"
R = "Pivot_Roof"
W = "Pivot_Active_Wing"
paint = mat("Ghost_Fibre", "#d3dae2", 0.4, 0.28)
carbon = mat("Carbon_twill", "#262932", 0.5, 0.32)
dark = mat("Shadow", "#080a10", 0.1, 0.52)
edge = mat("Seal", "#171b20", 0.1, 0.41)
clear = mat("Glazing", "#38506a", 0.42, 0.105, 0.48)
screen = mat("Shaded_Roof", "#151821", 0.38, 0.13)
metal = mat("Bright_steel", "#a0a8b6", 0.81, 0.22)
chrome = mat("Polished_edge", "#e7e9ef", 0.94, 0.16)
red = mat("Scarlet", "#c40811", 0.42, 0.23)
stop = mat("Stop_LEDs", "#ff2525", 0.19, 0.25, 1, 2.1)
light = mat("LED", "#def7ff", 0.1, 0.19, 1, 2.7)
lens = mat("Lamp_Lens", "#566679", 0.65, 0.1, 0.24)


def lerp(a, b, t):
    return a + (b - a) * t


def clip(t):
    return min(1, max(0, t))


def ease(t):
    return clip(t) ** 2 * (3 - 2 * clip(t))


def bell(t):
    return exp(-t * t)


def vals(a, b, n):
    return [lerp(a, b, i / n) for i in range(n + 1)]


def interp(k, x):
    if x <= k[0][0]:
        return k[0][1]
    for i in range(1, len(k)):
        if x <= k[i][0]:
            (x0, y0), (x1, y1) = k[i - 1 : i + 1]
            a, b = k[max(0, i - 2)], k[min(len(k) - 1, i + 1)]
            d = x1 - x0
            t = (x - x0) / d
            return lerp(y0, y1, ease(t)) + t * (1 - t) * d * (
                (1 - t) * (y1 - a[1]) / (x1 - a[0]) - t * (b[1] - y0) / (b[0] - x0)
            )
    return k[-1][1]


def grid(p, n, m, rows, rev=False, smooth=True):
    nx, ny = len(rows), len(rows[0])
    fs = [
        (k, k + ny, k + ny + 1, k + 1)
        for i in range(nx - 1)
        for j in range(ny - 1)
        for k in [i * ny + j]
    ]
    return mesh(p, n, m, sum(rows, []), [f[::-1] for f in fs] if rev else fs, smooth)


def patch(p, n, m, fn, uu, vv, rev=False):
    return grid(p, n, m, [[fn(u, t) for t in vv] for u in uu], rev)


def line(p, n, m, fn, uu, r=2):
    return tube(p, n, m, [fn(u) for u in uu], r)


def loop2(x, y, w, h, expn=0.52, steps=48):
    def f(a):
        return copysign(abs(a) ** expn, a)

    return [
        (x + w * f(cos(tau * i / steps)), y + h * f(sin(tau * i / steps))) for i in range(steps)
    ]


def inset(p, n, m, outline, mapper, depth=0, lip=0, trim=edge, rev=False):
    # Drape concentric loops over a panel to follow its curvature.
    x = sum(a for a, b in outline) / len(outline)
    y = sum(b for a, b in outline) / len(outline)

    def contour(t, d):
        return [mapper(lerp(x, a, t), lerp(y, b, t), d) for a, b in outline + [outline[0]]]

    grid(p, n, m, [contour(i, depth) for i in [0.001, 0.24, 0.46, 0.66, 0.82, 0.92, 1]], rev)
    if lip:
        tube(p, n + "_Rim", trim, contour(1, depth)[:-1], lip, 8, True)


def slab(p, n, m, pts, delta):
    l = len(pts)
    fs = [list(range(l))[::-1], list(range(l, l * 2))] + [
        (i, (i + 1) % l, (i + 1) % l + l, i + l) for i in range(l)
    ]
    return mesh(p, n, m, pts + [Vector(q) + Vector(delta) for q in pts], fs)


# Body stations. Longitudinal coordinate, central spine, shoulder crest and width.
stations = [
    (-2135, 630, 668, 925),
    (-2120, 661, 700, 932),
    (-2080, 695, 737, 950),
    (-1990, 730, 776, 967),
    (-1770, 773, 816, 1009),
    (-1430, 805, 846, 1029),
    (-1150, 821, 842, 1015),
    (-900, 826, 831, 987),
    (-590, 815, 815, 962),
    (-300, 803, 802, 928),
    (300, 775, 779, 911),
    (820, 755, 762, 942),
    (1060, 737, 757, 974),
    (1300, 716, 751, 991),
    (1510, 684, 714, 990),
    (1690, 624, 646, 982),
    (1840, 556, 568, 970),
    (1970, 489, 494, 956),
    (2050, 436, 451, 937),
    (2100, 396, 416, 912),
    (2115, 368, 388, 900),
]
table = [[(row[0], row[i]) for row in stations] for i in (1, 2, 3)]
from functools import lru_cache


@lru_cache(None)
def dims(x):
    return [interp(k, x) for k in table]


def wx(x, u):
    return (
        x
        - (47 * u**2 + 186 * u**5) * ease((x - 1680) / 435)
        + (52 * u**2 + 137 * u**5) * ease((-x - 1730) / 405)
    )


def arch(x):
    d, r = min([(abs(x - XF), RF), (abs(x - XR), RR)])
    a = r + 32
    if d < a:
        return r + sqrt(a * a - d * d)
    if d < a + 22:
        return lerp(r, 126, sqrt((d - a) / 22))
    return 126


def lower(x):
    if x >= 820:
        return 406 + 155 * ease((2115 - x) / 975)
    if x <= -940:
        return 465 + 79 * ease((-x - 940) / 1110)
    return 130


def top(x, u, s=1, dy=0):
    c, h, w = dims(x)
    # Dished hood over the radiators and rising front wheel shoulders.
    y = lerp(c, h, ease((u - 0.39) / 0.35))
    y += 11 * (1 - u * u)
    y += (
        bell((x - XF) / 410) * ease((u - 0.67) / 0.28) * 70
        + bell((x - XR) / 410) * ease((u - 0.72) / 0.28) * 17
    )
    y -= 21 * ease((u - 0.76) / 0.19)
    y -= 22 * ease((u - 0.84) / 0.10)
    y -= 32 * ease((u - 0.941) / 0.059) + 12 * ease((u - 0.92) / 0.09)
    if x > 1900:
        y += 54 * ease((x - 1900) / 230) * ease((u - 0.79) / 0.195)
    if x > 1750:
        y += (
            ease((x - 1750) / 365)
            * (390 + 14 * u * u + 24 * u**8 - y)
            * 0.70
            * ease((x - 1920) / 204)
        )
    y -= 24 * bell((u - 0.445) / 0.08) * bell((x - 1660) / 520)
    if 965 < x < 1510 and u < 0.7:
        t = (x - 965) / 545
        y -= (
            104
            * ease(t / 0.72)
            * ease((1 - t) / 0.10)
            * ease((u - 0.058) / 0.09)
            * ease((0.66 - 0.18 * t - u) / 0.12)
        )
    y += 15 * bell((u - 0.71) / 0.065) * bell((x + 1200) / 490)
    # Smooth shoulder return into the vertical side.
    z = w * (u - 0.032 * ease((u - 0.80) / 0.20))
    if u > 0.95:
        z = w * (
            0.95
            - 0.032 * ease(0.75)
            + (0.968 - 0.95 + 0.032 * ease(0.75)) * sin((u - 0.95) * pi * 10)
        )
    z += ease((u - 0.68) / 0.31) * (28 * bell((x - XF) / 430) + 12 * bell((x - XR) / 440))
    return (wx(x, u), y + dy, s * z)


def wall(x, t, s):
    X, Y, Z = top(x, 1, s)
    w = dims(x)[2]
    low = arch(x)
    end = lower(x)
    h = max(low, end)
    y = lerp(Y, h, t)
    if h > Y - 4:
        y = lerp(Y, max(low, Y - 4 + 3.9 * ease((x - 2010) / 105)), t)
    z = abs(Z) + (w - abs(Z)) * sin(min(1, (Y - y) / 92) * pi / 2)
    if y < 420:
        z -= 38 * ease((420 - y) / 290)
    z = lerp(z, abs(Z), max(ease((x - 2010) / 105), ease((-x - 2035) / 100)))
    return (X, y, s * z)


def shell():
    for s in (-1, 1):
        for p, name, x0, x1, axle in [(F, "Front", 820, 2115, XF), (A, "Rear", -2135, -940, XR)]:
            xs = sorted(
                set(
                    vals(x0, x1, 84)
                    + [
                        axle + (32 + (RF if axle == XF else RR)) * cos(i * pi / 64)
                        for i in range(65)
                    ]
                    + [
                        axle + d * (32 + (RF if axle == XF else RR) + i)
                        for d in (-1, 1)
                        for i in (1, 3, 7, 12, 22)
                    ]
                )
            )
            us = sorted(
                vals(0, 0.92, 38)
                + [0.75, 0.767, 0.773, 0.774, 0.786, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 1]
            )

            def fender(x, u):
                if p == F and x < 1350:
                    # Trim hood at the lower screen seal, outside of the driver aperture.
                    b = wind(min(1, u / 0.774), 0, s)
                    a = (x - 820) / 530
                    x = lerp(b[0], 1350, a)
                    center = top(x, u, s)
                    if u < 0.774:
                        return x, lerp(b[1], center[1], ease(a * 1.52)), lerp(b[2], center[2], a)
                    # Join the raised shoulder exactly at u = 1.
                    blend = ease((u - 0.774) / 0.16)
                    lip = lerp(744 * s + (u - 0.774) * 865 * s, center[2], a)
                    return x, center[1], lerp(lip, center[2], blend)
                return top(x, u, s)

            patch(p, name + "_Fender", paint, fender, xs, us, s == 1)
            if p == F:
                # Shallow inner return below the curved wheel shoulder.
                grid(
                    F,
                    "Shoulder_Return",
                    paint,
                    [
                        [top(x, 1, s), Vector(top(x, 1, s)) + Vector((0, -6, -2 * s))]
                        for x in xs
                        if x < 1330
                    ],
                )

            patch(
                p, name + "_Shoulder", paint, lambda x, t: wall(x, t, s), xs, vals(0, 1, 10), s == 1
            )
            # Lower fenders continue down to the undertray around the arched wheel opening.
            for i, side in enumerate([[x for x in xs if x < axle], [x for x in xs if x >= axle]]):
                cols = [x for x in side if arch(x) < lower(x) + 10]

                def valance(x, t):
                    X, Y, Z = wall(x, 1, s)
                    bottom = max(
                        arch(x),
                        lerp(150, 240, ease((x - 1620) / 460))
                        if x > XF
                        else lerp(180, 478, ease((-x - 1710) / 180))
                        if x < XR
                        else 144,
                    )
                    return (
                        X - 12 * t * t * (1 if x > 0 else -1),
                        lerp(Y, bottom, t),
                        Z - s * (23 * t * t + 9 * t),
                    )

                patch(B, name + "_Apron", paint, valance, cols, vals(0, 1, 12), s == 1)
                line(
                    B,
                    name + "_Clam_Join",
                    edge,
                    lambda x: Vector(valance(x, 0)) + Vector((0, 0, s)),
                    cols,
                    1.9,
                )
            q = []
            for x in xs:
                if arch(x) <= 126:
                    continue
                X, Y, Z = wall(x, 1, s)
                q.append(
                    (
                        X,
                        arch(x),
                        s * (abs(Z) - 32 * clip((Y - arch(x)) / (Y - 144) if Y > 144 else 0)),
                    )
                )
            grid(
                B,
                name + "_Wheelhouse",
                dark,
                [[a, (a[0], a[1] + 4, a[2] - s * 295)] for a in q],
                s > 0,
            )
            tube(B, name + "_Arch_Bead", edge, q, 3, 6)
            # Tub back and radial return prevent a sightline through the opposite arch.
            grid(
                B,
                name + "_Tub",
                dark,
                [[(a[0], a[1] + 4, a[2] - s * 295), (a[0], 119, s * 634)] for a in q],
            )
            grid(
                B,
                name + "_Tub_Seal",
                edge,
                [[(a[0], a[1] - 1, a[2] - s * 9), (a[0], a[1] + 7, a[2] - s * 26)] for a in q],
            )
            for x in (
                axle - (RF if axle == XF else RR) - 54,
                axle + (RF if axle == XF else RR) + 54,
            ):
                box(B, name + "_Bulkhead__", edge, (x, 276, 804 * s), (9, 302, 283), 4)
            # Bridge the lower front and rear fender joins to their curved bumper surfaces.
            if p == F:
                grid(
                    B,
                    "Apron_Return",
                    paint,
                    [
                        [wall(2115, t, s), (1876 - 10 * t, lerp(339, 236, t), s * (837 - 15 * t))]
                        for t in vals(0, 1, 12)
                    ],
                )
            else:
                grid(
                    B,
                    "Rear_Apron_Return",
                    paint,
                    [
                        [wall(-2135, 0, s), wall(-2135, 1, s), valance(-2135, 1)],
                        [(-1946, 605, 829 * s), (-1940, 490, 816 * s), (-1932, 479, 801 * s)],
                    ],
                )
        # Rear deck, shoulders and sill between the wheels.
        patch(
            A,
            "Rear_Cowl",
            paint,
            lambda x, u: top(x, u, s),
            vals(-940, -510, 18),
            vals(0, 1, 27),
            s > 0,
        )


def side(x, t, s):
    # Side profile from top of shoulder down to the sill.
    X, Y, Z = top(x, 1, s)
    w = dims(x)[2]
    y = lerp(Y, 132, t)
    z = abs(Z) + (w - abs(Z)) * sin(min(1, (Y - y) / 92) * pi / 2)
    z -= 46 * ease((430 - y) / 288)
    # Side vent undercut grows from crease in door and ends in recessed cooler.
    a = clip((520 - x) / 1180)
    h = 196 + 423 * a
    b = clip((y - 235) / max(10, h - 235))
    z -= 134 * ease(a) * ease((h - y) / 113) * ease((y - 206) / 106) * ease((x + 972) / 300)
    return X, y, s * z


def doorbox(t):
    return -498 + 263 * t + 94 * t * t + 127 * ease((t - 0.568) / 0.273) + 88 * ease(
        (t - 0.754) / 0.083
    ), 748 - 93 * t * t - 135 * ease((t - 0.676) / 0.168)


def flanks():
    for s, suffix in [(-1, "L"), (1, "R")]:
        D = "Pivot_Door_" + suffix
        # The centre of the scuttle is open under the hardtop.
        for p, name, lo, hi in [(A, "Quarter", -510, -486), (D, "Door_Skin", -486, 567)]:

            def sill(x, u):
                X, Y, Z = top(x, u, s)
                return X, Y, Z

            patch(p, name, paint, sill, vals(lo, hi, 32), vals(0.778, 1, 16), s > 0)
        for p, name, i in [
            (B, "Intake_Surround", 0),
            (D, "Door_Skin", 1),
            (B, "Sill_Leading_Edge", 2),
        ]:

            def skin(t, f):
                l, r = doorbox(t)
                a, b = [(-940, l), (l, r), (r, 820)][i]
                return side(lerp(a, b, f), t, s)

            patch(p, name, paint, skin, vals(0, 0.82, 40), vals(0, 1, [31, 50, 12][i]), s < 0)
            if i == 1:
                outline = (
                    [skin(0, t) for t in vals(0, 1, 24)]
                    + [skin(t, 1) for t in vals(0, 0.82, 24)]
                    + [skin(0.82, t) for t in vals(1, 0, 24)]
                    + [skin(t, 0) for t in vals(0.82, 0, 24)]
                )
                tube(D, "Door_Shutline", edge, outline, 2.4, 6, True)
                grid(
                    D,
                    "Door_Edge_Return",
                    carbon,
                    [[q, (q[0], q[1], s * 756)] for q in outline + [outline[0]]],
                )
                patch(
                    D,
                    "Door_Card",
                    edge,
                    lambda t, f: (skin(t, f)[0], skin(t, f)[1], 756 * s),
                    vals(0, 0.82, 12),
                    vals(0, 1, 12),
                    s > 0,
                )
                inset(
                    D,
                    "Door_Insert",
                    mat("Door_Ivory", "#e1e4e6", 0.06, 0.5),
                    loop2(69, 578, 248, 60, 0.55),
                    lambda x, y, d: (x, y + 0.10 * x, s * (754 - d)),
                    3,
                )
                tube(
                    D,
                    "Door_Pull",
                    metal,
                    [(x, y, 744 * s) for x, y in [(-88, 468), (98, 527), (311, 554), (410, 605)]],
                    13,
                )
                tube(
                    D,
                    "Armrest",
                    carbon,
                    [(x, y, 740 * s) for x, y in [(-114, 440), (89, 468), (257, 469), (420, 449)]],
                    31,
                )
        patch(
            B,
            "Side_Skirt",
            paint,
            lambda x, t: side(x, t, s),
            vals(-940, 820, 70),
            vals(0.82, 1, 10),
            s > 0,
        )

        # Duct with shaped throat and radiator blades
        def vent(x, y, d):
            x = x + 0.47 * (413 - y)
            a, b, z = side(x, 1 - (y - 132) / (top(x, 1, s)[1] - 132), s)
            return x, y, z + s * d

        inset(B, "Side_Intake", dark, loop2(-642, 420, 121, 144, 0.84), vent, 6, 4, carbon, s < 0)
        for j in range(13):
            x = -749 + 18 * j
            a = 120 * sqrt(max(0, 1 - ((x + 640) / 129) ** 2))
            line(
                B, "Intake_Fins__", carbon, lambda y: vent(x, y, 9), vals(420 - a, 420 + a, 10), 1.7
            )

        # Project the trailing quarter inlet and lower aero blade.
        def recess(x, y, d):
            q = side(x, 1 - (y - 132) / (top(x, 1, s)[1] - 132), s)
            return x, y, q[2] + s * d

        inset(
            B,
            "Rear_Brake_Duct",
            mat("Duct_lip", "#87919f", 0.38, 0.47),
            [
                (-803, 230),
                (-849, 216),
                (-864, 220),
                (-861, 344),
                (-850, 349),
                (-810, 326),
                (-731, 273),
            ],
            recess,
            4,
        )
        line(B, "Rear_Brake_Vent", edge, lambda y: recess(-862, y, 7), vals(228, 340, 14), 4)
        # Small inboard duct surround with the woven face visible at grazing angles.
        line(B, "Sill_Highlight", metal, lambda x: recess(x, 172, 3), vals(-926, 614, 36), 2.3)
        slab(
            B,
            "Side_Splitter",
            carbon,
            [
                (x, 112, s * z)
                for x, z in [
                    (-978, 698),
                    (913, 698),
                    (913, 995),
                    (729, 994),
                    (507, 939),
                    (-965, 1006),
                ]
            ],
            (0, 29, 0),
        )
        grid(
            B,
            "Side_Winglet",
            carbon,
            [
                [
                    (x, 112, s * z),
                    (x, y, s * (z + 4)),
                    (x, y + 2, s * (z - 7)),
                    (x, 130, s * (z - 25)),
                ]
                for x, y, z in [
                    (899, 464, 970),
                    (812, 467, 977),
                    (747, 456, 982),
                    (685, 392, 982),
                    (650, 279, 977),
                    (593, 192, 953),
                    (517, 151, 943),
                    (390, 134, 945),
                ]
            ],
        )
        for x in [-940, 820]:
            grid(
                B,
                "Inner_Arch_Return",
                paint,
                [
                    [
                        side(x, t, s),
                        wall(x, t, s)
                        if t == 0
                        else (x, side(x, t, s)[1], s * (dims(x)[2] - max(0, t * 44))),
                    ]
                    for t in vals(0, 1, 14)
                ],
            )


def wind(u, t, s):
    # Wraparound screen tangent to the scuttle and curved A-pillars
    x = lerp(
        1210 - 567 * (1 - sqrt(1 - 0.992 * u * u)) - 130 * u * u,
        602 - 344 * (1 - sqrt(1 - 0.993 * u * u)),
        t,
    )
    y = lerp(717 + 27 * u * u + 35 * u**4, 1005 - 25 * u**2, t) + 10 * sin(pi * t)
    return x, y, s * u * lerp(744, 565, t)


def roof(x, u, s):
    y = interp(
        [
            (-1650, 819),
            (-1310, 890),
            (-1000, 998),
            (-720, 1058),
            (-480, 1084),
            (-180, 1098),
            (40, 1100),
            (300, 1083),
            (489, 1046),
            (610, 1004),
        ],
        x,
    )
    a = ease((-x - 410) / 1110)
    z = lerp(568, 672, a)
    y -= (34 + 16 * a) * u * u + (47 + 29 * a) * u**6
    y -= ease((-x - 420) / 400) * bell(u / 0.36) * 88
    return x, y, s * z * u


def greenhouse():
    for s, suffix in [(-1, "L"), (1, "R")]:
        D = "Pivot_Door_" + suffix
        patch(
            B,
            "Windscreen",
            clear,
            lambda u, t: wind(u, t, s),
            [sin(i * pi / 96) for i in range(49)],
            vals(0, 1, 14),
            s > 0,
        )
        for i in [0, 1]:
            line(
                B,
                "Windscreen_Seal",
                edge,
                lambda u: wind(u, i, s),
                [sin(j * pi / 90) for j in range(46)],
                10,
            )
        line(B, "A_Pillar", carbon, lambda t: wind(1, t, s), vals(0, 1, 20), 19)
        patch(
            B,
            "Cowl_Seal",
            carbon,
            lambda u, t: (wind(u, 0, s)[0], wind(u, 0, s)[1] - t * 43, wind(u, 0, s)[2]),
            [sin(j * pi / 90) for j in range(46)],
            vals(0, 1, 3),
        )
        for p, a, b in [(R, -460, 1), (A, -1570, -460)]:

            def roofsurface(u, t):
                end = wind(u, 1, s)[0] if b == 1 else b
                return roof(lerp(a, end, t), u, s)

            patch(
                p,
                "Removable_Hardtop" if p == R else "Rear_Haunch",
                paint,
                roofsurface,
                vals(0, 1, 22),
                vals(0, 1, 40),
                s < 0,
            )
        line(R, "Hardtop_Seal", edge, lambda u: roof(-460, u, s), vals(0, 1, 24), 2.6)

        def window(t, f):
            a = wind(1, t, s)
            b = roof(-460, 1, s)
            x = lerp(a[0], -461 + 85 * (1 - t) ** 3, f)
            h = lerp(a[1], lerp(815, b[1], t), f)
            return (x, h, s * (lerp(744, 565, t) + 18 * sin(t * pi) + 15 * sin(pi * f) * (1 - t)))

        patch(D, "Door_Glass", clear, window, vals(0, 1, 15), vals(0, 1, 28), s > 0)
        for i in (0, 1):
            line(D, "Door_Glass_Seal", edge, lambda u: window(i, u), vals(0, 1, 24), 9)
        line(D, "Door_Glass_Frame", carbon, lambda u: window(u, 1), vals(0, 1, 16), 12)

        # Fill sail panel behind the side glass. Its height fades into the engine cover.
        def sail(x, t):
            a = roof(x, 1, s)
            b = top(x, 0.796, s)
            return (
                x + 85 * ease((x + 600) / 140) * t**3,
                lerp(a[1], b[1], t),
                lerp(a[2], b[2], t),
            )

        patch(A, "Sail_Panel", paint, sail, vals(-1560, -460, 37), vals(0, 1, 16), s > 0)
        inset(
            A,
            "Quick_Release",
            carbon,
            loop2(-664, 0.44, 109, 0.235, 0.77),
            lambda x, t, d: Vector(sail(x, t)) + Vector((0, d, s * d)),
            5,
            2,
            edge,
        )
        for x in [-710, -624]:
            pos = Vector(sail(x, 0.44)) + Vector((0, 8, 8 * s))
            torus(A, "Fastener", chrome, pos, 13, 2.8, (0, 0.72, 0.69 * s), 24, 6)
        # Door shoulder below the glass.
        patch(
            D,
            "Window_Sill",
            paint,
            lambda u, t: tuple(
                Vector(window(0, u)).lerp(Vector(top(window(0, u)[0], 0.822, s)), t)
            ),
            vals(0, 1, 32),
            vals(0, 1, 6),
        )
        grid(
            D,
            "Door_Header",
            edge,
            [[window(0, t), (window(0, t)[0], 683, 754 * s)] for t in vals(0, 1, 16)],
        )
        # Put a dark inner seal directly under the scuttle edge.
        line(
            B,
            "Windscreen_Base",
            edge,
            lambda u: tuple(Vector(wind(u, 0, s)) + Vector((1, 2, 0))),
            [sin(j * pi / 90) for j in range(46)],
            10,
        )
        # The A-pillar joins the inside of the dashboard behind the moving door.
        grid(
            B,
            "Dash_End_Cap",
            edge,
            [
                [(x, y, z * s) for y, z in [(337, 704), (666, 715), (747, 739), (750, 792)]]
                for x in (559, 761)
            ],
        )
        # Mirror blades and silver pods.
        tube(
            D,
            "Mirror_Stalk",
            paint,
            [
                (409, 766, 835 * s),
                (407, 815, 835 * s),
                (402, 833, 865 * s),
                (377, 841, 976 * s),
                (368, 865, 1010 * s),
            ],
            [21, 14, 12, 10, 14],
        )

        def mirror(t, a):
            b = sin(t) ** 0.66
            return (
                396 + 80 * cos(t),
                896 + 51 * sin(a) * b + 13 * cos(a) * b,
                s * (1010 + 76 * cos(a) * b),
            )

        patch(
            D, "Mirror_Housing", paint, mirror, vals(0.001, pi - 0.001, 21), vals(0, tau, 28), s > 0
        )
        line(D, "Mirror_Seal", edge, lambda a: mirror(2.23, a), vals(0, tau, 32), 2.7)
        ball(D, "Mirror_Reflector", chrome, (333, 898, s * 1010), (24, 44, 65), 28, 16)
    line(
        B,
        "Windscreen_Wiper",
        carbon,
        lambda t: (wind(0, t, 1)[0] + 18, wind(0, t, 1)[1] + 9, 0),
        vals(0, 1, 12),
        5,
    )
    tube(B, "Wiper_Motor", carbon, [(1225, 721, 0), (1135, 767, 0), (890, 876, 0)], [29, 16, 6])
    for s in (-1, 1):
        # Windshield header and the small triangular sections above each A pillar
        patch(
            R,
            "Roof_Header",
            carbon,
            lambda u, t: tuple(Vector(wind(u, 1, s)).lerp(Vector(roof(wind(u, 1, s)[0], u, s)), t)),
            [sin(j * pi / 90) for j in range(46)],
            vals(0, 1, 6),
        )
        patch(
            R,
            "Hardtop_Rail",
            edge,
            lambda u, t: tuple(Vector(window(1, u)).lerp(Vector(roof(window(1, u)[0], 1, s)), t)),
            vals(0, 1, 24),
            vals(0, 1, 4),
        )
    # Glazed roof slot with carbon air scoop rising out of the engine lid.
    inset(
        R,
        "Roof_Glass",
        screen,
        loop2(-91, 0, 351, 168, 0.38),
        lambda x, z, d: (x, roof(x, abs(z) / 568, 1)[1] + d, z),
        5,
        4,
        edge,
    )
    for s in (-1, 1):

        def scoop(x, t):
            k = clip((-x - 321) / 641)
            cy = 1112.13 - 280 * k * k
            return (
                x,
                cy + (40 + 94 * k) * copysign(abs(cos(t)) ** 0.61, cos(t)),
                s * (131 + 34 * k) * sin(t) ** 0.52,
            )

        patch(A, "Roof_Scoop", carbon, scoop, vals(-1000, -321, 30), vals(0, pi, 18), s < 0)
        grid(
            A,
            "Roof_Scoop_Return",
            carbon,
            [[scoop(-1000, t), (-956, 848, 0)] for t in vals(0, pi, 18)],
        )
        line(A, "Scoop_Lip", red, lambda t: scoop(-321, t), vals(0, pi, 20), 3)
    inset(
        A,
        "Roof_Scoop_Mouth",
        dark,
        loop2(0, 1112.13, 130, 39, 0.59),
        lambda z, y, d: (-320, y, z),
        1,
    )


def build():
    shell()
    flanks()
    greenhouse()
    wing()
    tail()
    nose()
    # The endplates project past the launch car's rounded rear panel.
    for ob in bpy.data.objects:
        if ob.type != "MESH":
            continue
        parent = ob.parent.name
        if parent == W:
            ob.location.x -= 0.107
            continue
        if parent == "Pivot_Exhaust_System":
            continue
        off = origins[parent]
        for vert in ob.data.vertices:
            q = (vert.co + off) * 1000
            if q.x < -1590:
                aft = ease((-q.x - 1590) / 570)
                wrap = ease((abs(q.y) - 500) / 360) * ease((q.z - 480) / 150)
                vert.co.x += (0.086 + 0.096 * wrap) * aft


def badge(p, n, m, fn, t, size, redone=True):
    from cabin import legend

    legend(p, n, m, fn, t, size, 0.208, 0.31, 1.08)
    if redone:
        legend(
            p,
            n + "_One",
            red,
            lambda u, v: fn(u + size * (len(t) * 0.54 + 0.43), v - 0.2 * size),
            "1",
            size * 1.63,
            0.18,
            0.27,
        )


def wing():
    for s in (-1, 1):
        # Twin curved pylons and a thin airfoil with a full-width brake lamp.
        slab(
            W,
            "Wing_Pylon",
            carbon,
            [
                (x, y, 335 * s)
                for x, y in [(-1815, 678), (-1599, 704), (-1770, 1045), (-1885, 1050)]
            ],
            (0, 0, s * 34),
        )
        tube(W, "Wing_Leading_Edge", edge, [(-1599, 704, 352 * s), (-1770, 1045, 352 * s)], 17)
        box(W, "Wing_Endplate", carbon, (-1885, 1055, 1020.6 * s), (494, 151, 16), 7)
        badge(W, "Wing_Emblem", paint, lambda u, v: (-1850 + u * s, 1081 + v, 1029 * s), "CCGT", 65)

    def aero(z, t):
        return (-1644 - 476 * t, 1045 + 35 * t - 8 * sin(t * pi) + 12 * (z / 1029) ** 4, z)

    grid(
        W,
        "Wing_Airfoil",
        carbon,
        [
            [aero(z, t) for t in vals(0, 1, 26)]
            + [Vector(aero(z, t)) - Vector((0, 13 + 25 * sin(t * pi), 0)) for t in vals(1, 0, 26)]
            + [aero(z, 0)]
            for z in vals(-1021, 1021, 40)
        ],
    )
    line(
        W,
        "Wing_LED",
        stop,
        lambda z: Vector(aero(z, 1)) + Vector((-4, -5, 0)),
        vals(-1017, 1017, 44),
        5.4,
    )
    from cabin import legend

    legend(
        W,
        "Wing_Lettering",
        paint,
        lambda u, v: Vector(aero(-u, 0.49 - v / 476)) + Vector((0, 4, 0)),
        "KOENIGSEGG",
        154,
        0.22,
        0.21,
        1.14,
    )


def tail():
    for s in [-1, 1]:

        def back(u, t, d=0):
            X, Y, Z = top(-2135, u, s)
            return (X + 12 * t * t - d, lerp(Y, 478, t), Z - s * 32 * t * t)

        patch(B, "Tail_Apron", paint, back, vals(0, 1, 56), vals(0, 1, 12), s < 0)

        def black(u, t):
            x, y, z = back(u, 1)
            return (
                x + 28 * t + 17 * t * t,
                lerp(478, 221 + 110 * bell((u - 0.615) / 0.34), t),
                z * (1 - 0.055 * t),
            )

        patch(B, "Diffuser_Upper", carbon, black, vals(0, 1, 55), vals(0, 1, 12), s < 0)
        patch(
            B,
            "Diffuser_Lower",
            dark,
            lambda u, t: (black(u, 1)[0] + 25, lerp(black(u, 1)[1] + 18, 176, t), black(u, 1)[2]),
            vals(0, 1, 48),
            vals(0, 1, 3),
        )
        grid(
            B,
            "Tail_Corner",
            carbon,
            [[black(1, t), (-1800, black(1, t)[1], s * 968)] for t in vals(0, 1, 10)],
        )
        grid(
            B,
            "Taillamp_Bridge",
            edge,
            [
                [
                    (-2140 + 143 * u**4, 638 + 13 * u**2, 907 * u * s),
                    (-2139 + 143 * u**4, 680 + 49 * u**3, 907 * u * s),
                ]
                for u in vals(0, 1, 32)
            ],
        )
        for i in range(3):
            z = 606 + i * 105

            def lamp(a, b, d):
                return (-2150 + 146 * (a / 908) ** 4 + 0.22 * (b - 684) - d, b, s * a)

            y = 681 + 10 * i
            loop = loop2(z, y, 52, 43, 0.67)
            inset(B, "Taillamp_Housing", dark, loop, lamp, 4, 4, red, s < 0)
            inset(B, "Taillamp_Lens", red, loop2(z, y, 44, 35, 0.69), lamp, 12, 3, stop, s < 0)
            inset(
                B, "Taillamp_Center", carbon, loop2(z, y, 32, 25, 0.74), lamp, 13, 1.7, dark, s < 0
            )

        # Shoulder NACA inlets and rear louvres.
        def scoop(x, u, d):
            return top(x, u, s, d)

        patch(
            A,
            "Rear_Service_Inlet",
            carbon,
            lambda u, x: top(x, u, s, 5),
            vals(0.0, 0.206, 10),
            vals(-1740, -1601, 10),
        )
        for j in range(4):
            line(
                A,
                "Rear_Service_Louvre__",
                edge,
                lambda u: top(-1726 + 34 * j, u, s, 9),
                vals(0, 0.202, 14),
                5,
            )
        inset(A, "Rear_NACA", dark, loop2(-1690, 0.76, 83, 0.088, 0.58), scoop, 4, 3, paint)
        for k in range(3):
            line(
                A,
                "Rear_Cooling_Fins__",
                carbon,
                lambda u: top(-1723 + 24 * k, u, s, 6),
                vals(0.69, 0.83, 18),
                4,
            )

        def reflector(y):
            u = 0.956
            t = (478 - y) / (478 - black(u, 1)[1])
            return Vector(black(u, t)) + Vector((-8, 0, 0))

        line(B, "Diffuser_Reflector", red, reflector, vals(291, 398, 8), 10)
        grid(
            B,
            "Diffuser_Intake_Sides",
            carbon,
            [[Vector(black(1, t)), (-1790, black(1, t)[1], s * 946)] for t in vals(0, 1, 8)],
        )
        patch(
            B,
            "Diffuser_Exhaust_Shroud",
            dark,
            lambda u, t: (-2097 + 63 * u**4, lerp(225, 345, t), u * 770 * s),
            vals(0, 1, 24),
            vals(0, 1, 6),
        )
        grid(
            B,
            "Taillamp_Return",
            edge,
            [
                [
                    (-2140 + 143 * u**4, 638 + 13 * u**2, 907 * u * s),
                    (-2139 + 143 * u**4, 680 + 49 * u**3, 907 * u * s),
                    (-2030 + 143 * u**4, 659 + 49 * u**3, 907 * u * s),
                ]
                for u in vals(0, 1, 48)
            ],
        )
        grid(
            B,
            "Taillamp_Shroud",
            edge,
            [
                [
                    (-2144 + 143 * u**4, 642 + 11 * u, 907 * u * s),
                    (-2135 + 143 * u**4, 724 + 12 * u, 907 * u * s),
                    (-2072 + 143 * u**4, 720 + 12 * u, 907 * u * s),
                ]
                for u in vals(0.595, 0.964, 27)
            ],
        )
        # Short heat shield around the exhaust exits.
        cyl(
            B,
            "Diffuser_Heat_Shield",
            carbon,
            (-1943, 277, 575 * s),
            (-2173, 277, 575 * s),
            99,
            40,
            82,
        )
        grid(
            B,
            "Diffuser_Shield",
            carbon,
            [
                [
                    (x, y, s * z)
                    for y, z in [
                        (245, 747),
                        (240, 717),
                        (267, 669),
                        (321, 633),
                        (367, 536),
                        (375, 310),
                        (293, 170),
                    ]
                ]
                for x in (-1830, -2140)
            ],
        )
        # Tip, bore and double-wall rim.
        z = s * 575
        cyl(
            "Pivot_Exhaust_System",
            "Exhaust_Tip",
            carbon,
            (-2040, 277, z),
            (-2122, 277, z),
            59,
            40,
            65,
        )
        cyl("Pivot_Exhaust_System", "Exhaust_Bore", dark, (-2122, 277, z), (-2126, 277, z), 56, 40)
        torus("Pivot_Exhaust_System", "Exhaust_Rim", metal, (-2126, 277, z), 59, 4, "x", 52)
        for v in (346, 742):
            slab(
                B,
                "Diffuser_Strake",
                carbon,
                [
                    (x, y, s * v)
                    for x, y in [(-2239, 100), (-1730, 106), (-1740, 169), (-2239, 222)]
                ],
                (0, 0, 19 * s),
            )
        grid(
            B,
            "Diffuser_Airfoil",
            carbon,
            [
                [(x, y, u * s) for u in vals(0, 763, 20)]
                for x, y in [
                    (-1750, 111),
                    (-1830, 132),
                    (-2080, 194),
                    (-2239, 219),
                    (-2239, 236),
                    (-1850, 155),
                    (-1750, 151),
                ]
            ],
        )
        grid(
            B,
            "Diffuser_Undertray",
            dark,
            [[(-1800, 111, s * u), (-1844, 477, s * u)] for u in vals(0, 864, 16)],
        )
    box(B, "Plate_Plinth", carbon, (-2144, 427, 0), (59, 130, 526), 20)
    box(B, "Rear_Plate", dark, (-2176, 423, 0), (11, 102, 509), 4)
    badge(B, "Diffuser_Badge", metal, lambda u, v: (-2133, 322 + v, u), "CCGT", 30)
    badge(B, "Tail_Wordmark", metal, lambda u, v: (-2145, 655 + v, u), "KOENIGSEGG", 19, False)


def nose():
    for s in (-1, 1):
        # Front bumper and the low central throat under the nose.
        def apron(u, t):
            X, Y, Z = top(2115, u, s)
            a = ease((u - 0.456) / 0.095)
            return (
                X + 11 * sin(pi * t) - 12 * t * t,
                lerp(Y, 285 - 53 * a + 9 * u**3, t),
                Z - s * 32 * t * t * ease((u - 0.77) / 0.23),
            )

        patch(B, "Front_Bumper", paint, apron, vals(0, 1, 71), vals(0, 1, 12), s > 0)
        grid(
            B,
            "Bumper_Corner",
            paint,
            [
                [
                    apron(1, t),
                    (apron(1, t)[0] - 9, apron(1, t)[1], apron(1, t)[2] + s * 7),
                    (apron(1, t)[0] - 36, apron(1, t)[1], apron(1, t)[2] + s * 12),
                ]
                for t in vals(0, 1, 18)
            ],
        )
        line(B, "Front_Lid_Seam", edge, lambda u: apron(u, 0), vals(0, 1, 80), 2)

        def throat(u, t):
            x, y, z = apron(u, 1)
            return (
                x - 12 - 123 * (1 - ease((u - 0.49) / 0.1)) * ease(t * 2) - 14 * t,
                lerp(y, 127, t),
                z,
            )

        patch(B, "Grille", dark, throat, vals(0, 1, 56), vals(0, 1, 12), s > 0)
        for j in range(19):
            u = 0.013 + j * 0.025
            line(
                B,
                "Grille_Vanes__",
                carbon,
                lambda t: Vector(throat(u, t)) + Vector((3, 0, 0)),
                vals(0.12, 0.99, 14),
                3.7,
            )
        line(B, "Grille_Rim", carbon, lambda u: apron(u, 1), vals(0, 1, 50), 5)
        patch(
            B,
            "Air_Curtain",
            carbon,
            lambda u, t: tuple(Vector(apron(u, 1)).lerp(Vector(throat(u, 1)), t)),
            vals(0.565, 1, 26),
            vals(0, 1, 5),
            s > 0,
        )

        def port(u, v, d):
            q = apron(u, v)
            return q[0] + d, q[1], q[2]

        inset(
            B,
            "Brake_Cooling_Inlet",
            dark,
            loop2(0.698, 0.51, 0.117, 0.258, 0.57),
            port,
            4,
            8,
            carbon,
            s > 0,
        )
        inset(
            B,
            "Brake_Cooling_Mesh",
            edge,
            loop2(0.698, 0.51, 0.101, 0.21, 0.6),
            port,
            7,
            3,
            dark,
            s > 0,
        )
        for i in range(-5, 6):
            line(
                B,
                "Brake_Cooling_Vanes__",
                dark,
                lambda t: port(0.698 + i * 0.015, t, 9),
                vals(0.36, 0.66, 6),
                2,
            )

        # Splitter wraps the front corners then rolls up ahead of the tyre.
        def splitter(u, t):
            x = lerp(1710, 2239 - 79 * u * u - 366 * u**8, t)
            return (
                x,
                109 + 17 * (1 - ease((u - 0.24) / 0.059)) + 105 * u**40 + 7 * (1 - t),
                s * 1019 * u,
            )

        patch(B, "Splitter", carbon, splitter, vals(0, 1, 78), vals(0, 1, 11), s < 0)
        line(
            B,
            "Splitter_Bead",
            carbon,
            lambda u: Vector(splitter(u, 1)) + Vector((-8, 0, 0)),
            vals(0, 1, 85),
            8,
        )
        grid(
            B,
            "Splitter_Return",
            carbon,
            [
                [splitter(u, 1), Vector(splitter(u, 1)) + Vector((-7, -9, 0))]
                for u in vals(0, 1, 85)
            ],
        )
        grid(
            B,
            "Splitter_Fence",
            carbon,
            [
                [(x, y, z * s), (x, y - 9, (z - 90) * s), (x, y - 12, (z - 143) * s)]
                for x, y, z in [
                    (1699, 348, 1023),
                    (1732, 281, 1022),
                    (1828, 217, 1019),
                    (1934, 189, 978),
                    (2044, 164, 851),
                    (2081, 153, 707),
                    (2108, 148, 502),
                ]
            ],
        )
        grid(
            B,
            "Front_Aero_Return",
            edge,
            [[throat(1, t), (1697, lerp(207, 122, t), s * 949)] for t in vals(0, 1, 6)],
        )
        # Join the raised splitter fence to the inner front wheelhouse.
        grid(
            B,
            "Splitter_Duct",
            carbon,
            [[splitter(u, 0.06), (1710, 242 + 38 * u, 930 * u * s)] for u in vals(0.5, 1, 28)],
        )
        grid(
            B,
            "Front_Turn_Vane",
            carbon,
            [
                [(x, y, s * z), (x, 126, s * (z - 21))]
                for x, y, z in [
                    (1699, 348, 1023),
                    (1732, 281, 1022),
                    (1828, 217, 1019),
                    (1934, 189, 978),
                    (2044, 164, 851),
                    (2081, 153, 707),
                    (2108, 148, 502),
                ]
            ],
        )

        # Dipped LED clusters and swept internal light guides.
        def head(z, v, d):
            x = 1909 - 0.29 * (z - 679) + v
            return top(x, z / dims(x)[2], s, d)

        surround = loop2(692, 0, 176, 91, 0.58)
        inset(F, "Headlamp_Bezel", dark, surround, head, 7, 4, carbon, s < 0)
        for i in range(3):
            u = 583 + 109 * i
            inset(
                F,
                "Headlamp_Projector__",
                carbon,
                loop2(u, 0, 46, 66, 0.56, 22),
                head,
                11,
                0,
                edge,
                s < 0,
            )
            inset(
                F,
                "Headlamp_Optic__",
                screen,
                loop2(u, -19, 35, 34, 0.84, 18),
                head,
                14,
                2,
                metal,
                s < 0,
            )
            line(
                F, "Headlamp_LED__", light, lambda j: head(j, 48, 19), vals(u - 37, u + 33, 7), 6.2
            )
            line(F, "Headlamp_LED__", light, lambda j: head(u + 36, j, 19), vals(48, -23, 6), 6.2)
        inset(F, "Headlamp_Lens", lens, surround, head, 22, 0, edge, s < 0)
        # Hood pins, NACA ducts and heat extractor panel above the wheel.
        inset(
            F,
            "Hood_Cooling_Duct",
            metal,
            [(1807, 0.17), (1800, 0.23), (1830, 0.231), (1890, 0.201), (1831, 0.169)],
            lambda x, u, d: top(x, u, s, d),
            4,
        )
        inset(
            F,
            "Hood_Cooling_Inlet",
            dark,
            loop2(1816, 0.20, 16, 0.031, 0.41),
            lambda x, u, d: top(x, u, s, d),
            7,
        )

        def louvre(x, u, d):
            return top(x, u + 0.00013 * (x - 1140), s, d)

        inset(F, "Fender_Outlet", edge, loop2(1140, 0.803, 209, 0.104, 0.43), louvre, 6, 2, paint)
        for i in range(6):
            start = 961 + i * 62
            patch(
                F,
                "Fender_Louvres__",
                paint,
                lambda u, t: louvre(
                    start + t * 76, u, 8 + (3 + sin(pi * (u - 0.702) / 0.20) * 21) * (1 - t**1.5)
                ),
                vals(0.7, 0.905, 12),
                vals(0, 1, 7),
                s < 0,
            )
        line(
            F,
            "Hood_Divide",
            metal,
            lambda x: top(x, 0.49 + 0.18 * ease((1890 - x) / 900), s, 1),
            vals(1070, 2101, 56),
            1.6,
        )
        # Duct screen located on the steep wall below the hood.
        patch(
            F,
            "Radiator_Exit",
            carbon,
            lambda u, t: top(t, u, s, 9),
            vals(0.145, 0.432, 35),
            vals(1424, 1487, 18),
            s < 0,
        )

        def gill(x, y, d):
            a = x + 0.88 * (y - 632)
            b = wall(a, 0, s)
            u = clip((b[1] - y) / max(1, b[1] - lower(a)))
            return a, y, wall(a, u, s)[2] + s * d

        inset(
            F,
            "Fender_Gill",
            mat("Side_Duct", "#808893", 0.35, 0.43),
            loop2(914, 633, 101, 32, 0.54),
            gill,
            4,
        )
        inset(F, "Fender_Gill_Opening", dark, loop2(992, 633, 20, 29, 0.57), gill, 6)
        line(F, "Fender_Gill_Bead", paint, lambda x: gill(x, 608, 8), vals(826, 1002, 12), 4)
        D = "Pivot_Door_" + ("R" if s > 0 else "L")
        badge(
            D,
            "Door_Badge",
            edge,
            lambda u, v: Vector(side(552 + s * u, 0.082 - v / 540, s)) + Vector((0, 0, s * 5)),
            "CCGT",
            24,
        )
    badge(B, "Splitter_Insignia", paint, lambda u, v: (2174 - v, 132, -u), "CCGT", 30)

    # Helmet-shaped shield with raised diagonal lattice.
    def crest(x, z, d):
        return top(x, abs(z) / dims(x)[2], copysign(1, z), d)

    shield = [(2011, -25), (2005, 0), (2011, 25), (2041, 22), (2063, 0), (2041, -22)]
    inset(F, "Ghost_Shield", carbon, shield, crest, 6, 2.4, metal)
    for i in range(4):
        line(
            F,
            "Shield_Inlay__",
            metal,
            lambda u: crest(2015 + 9 * i + u, u, 10),
            vals(-11, 11, 5),
            1.4,
        )
