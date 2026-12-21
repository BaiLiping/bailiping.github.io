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
    (-300, 803, 802, 954),
    (300, 775, 779, 931),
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
    # The front lid wraps around each wing. Positions are triangulated from the
    # straight and elevated studio views, not a linear sweep across the nose.
    # Leave the axle opening circular. Ease into the shorter shoulder ahead
    # of the tyre, and back out over the last few millimetres of apron.
    start = 1440 + 242 * ease((u - 0.59) / 0.27)
    delta = 2115 - start
    t = clip((x - start) / delta)
    f = (
        t * t / (0.16 * 1.68)
        if t < 0.16
        else (1 - (1 - t) ** 2 / (0.16 * 1.68) if t > 0.84 else (t - 0.08) / 0.84)
    )
    return (
        x
        - (139 * u**2 + 155 * u**5) * f
        + (52 * u**2 + 137 * u**5) * ease((-x - 1730) / 405)
    )


def front_profile(x, u):
    # Crest sections start at the painted lid seam and run aft to the axle.
    # Each tuple is a longitudinal, vertical station, measured in mm.
    controls = [
        (
            0,
            [
                (2115, 373),
                (2112, 407),
                (2097, 435),
                (2058, 458),
                (1970, 509),
                (1885, 558),
                (1720, 638),
                (1525, 687),
                (1320, 719),
            ],
        ),
        (
            0.22,
            [
                (2108, 373),
                (2105, 407),
                (2088, 434),
                (2054, 456),
                (1966, 509),
                (1885, 558),
                (1720, 635),
                (1525, 681),
                (1320, 718),
            ],
        ),
        (
            0.459,
            [
                (2083, 378),
                (2078, 404),
                (2065, 426),
                (2020, 451),
                (1930, 505),
                (1840, 556),
                (1700, 608),
                (1510, 669),
                (1320, 718),
            ],
        ),
        (
            0.53,
            [
                (2070, 381),
                (2065, 411),
                (2046, 439),
                (1994, 477),
                (1900, 547),
                (1815, 599),
                (1680, 647),
                (1510, 691),
                (1320, 735),
            ],
        ),
        (
            0.70,
            [
                (2021, 397),
                (2016, 427),
                (1997, 456),
                (1920, 503),
                (1813, 586),
                (1730, 623),
                (1640, 664),
                (1500, 713),
                (1320, 750),
            ],
        ),
        (
            0.86,
            [
                (1939, 423),
                (1934, 448),
                (1917, 467),
                (1833, 535),
                (1735, 603),
                (1670, 643),
                (1580, 684),
                (1470, 722),
                (1320, 761),
            ],
        ),
        (
            0.95,
            [
                (1868, 449),
                (1864, 467),
                (1849, 487),
                (1790, 536),
                (1710, 595),
                (1650, 627),
                (1550, 680),
                (1440, 718),
                (1320, 741),
            ],
        ),
        (
            1,
            [
                (1821, 471),
                (1817, 477),
                (1807, 487),
                (1760, 520),
                (1690, 562),
                (1600, 618),
                (1510, 681),
                (1410, 720),
                (1320, 739),
            ],
        ),
    ]
    section = []
    for i in range(len(controls[0][1])):
        px = interp([(a, pts[i][0]) for a, pts in controls], u)
        py = interp([(a, pts[i][1]) for a, pts in controls], u)
        section.append((px, py))
    # Align the first station exactly, so the crown has no flat return.
    tip = wx(2115, u)
    offset = tip - section[0][0]
    return interp(
        [(a + offset * clip((a - 1510) / 600), b) for a, b in reversed(section)], wx(x, u)
    )


def arch(x):
    d, r = min([(abs(x - XF), RF), (abs(x - XR), RR)])
    a = r + (17 if x < 0 else 32)
    if d < a:
        return r + sqrt(a * a - d * d)
    if d < a + 22:
        return lerp(r, 126, sqrt((d - a) / 22))
    return 126


def tail_shift(x, y, z):
    return (86 + 96 * ease((abs(z) - 500) / 360) * ease((y - 480) / 150)) * ease((-x - 1590) / 570)


def tail_point(x, y, z):
    # Work in final millimetres for the LED strip and surrounding panels.
    # Invert the smooth wrap used to blend the older lower tub and haunches.
    a = x - tail_shift(x, y, z)
    for _ in range(3):
        q = clip((-a - 1590) / 570)
        shift = tail_shift(a, y, z)
        gradient = (
            1
            - (86 + 96 * ease((abs(z) - 500) / 360) * ease((y - 480) / 150)) * 6 * q * (1 - q) / 570
        )
        a -= (a + shift - x) / gradient
    return (a, y, z)


def lamp_x(z):
    # Centre plane of the raked lamp recess, measured in the finished car.
    return interp(
        [
            (0, -1984),
            (310, -1981),
            (455, -1971),
            (526, -1949),
            (617, -1920),
            (730, -1877),
            (843, -1830),
            (893, -1810),
            (923, -1794),
        ],
        abs(z),
    )


def lamp_plane(z, y):
    # At the outer corners the top of each lens is forward of its foot.
    return lamp_x(z) + 0.815 * (y - 721) * ease((abs(z) - 463) / 114)


def tail_section(u):
    z = 925 * u
    end = ease((z - 858) / 46)
    upper = 728 + 46 * ease((z - 438) / 170) + 5 * ease((z - 693) / 163)
    lower = 678 - 10 * ease((z - 466) / 152) + 7 * ease((z - 608) / 226)
    seam = 728 - 13 * clip((z - 893) / 32)
    return z, lerp(upper, seam, end), lerp(lower, seam, end)


def tail_edge(u):
    z, cap, low = tail_section(u)
    # The clamshell curls over the lamps. The white lip falls away into
    # the fixed bumper in one diagonal seam at each rear wheel opening.
    turn = ease((z - 860) / 44)
    capx = lamp_plane(z, cap) - lerp(9, 17, ease((z - 456) / 126))
    return lerp(capx, -1823 + 0.67 * (z - 902), turn), cap, z


def bumper(u, t, s):
    z, cap, low = tail_section(u)
    shoulder = ease((u - 0.39) / 0.56)
    outer = ease((u - 0.81) / 0.19)
    foot = -2070 + 42 * u * u + 118 * u**5
    bottom = 503 + 23 * shoulder
    start = lerp(lamp_plane(z, low) + 4, tail_edge(u)[0], ease((z - 863) / 41))
    # A shallow curved shelf at the lamps feeds a nearly upright lower
    # face. Its outer limit is the rounded nose of the bumper in profile.
    q = interp(
        [
            (0, 0),
            (0.05, 0.169),
            (0.16, 0.565),
            (0.29, 0.879),
            (0.4, 0.99),
            (0.49, 1.016),
            (0.65, 1.02),
            (0.88, 1.006),
            (1, 1),
        ],
        t,
    )
    q = lerp(q, t + 0.09 * sin(t * pi), outer)
    h = interp(
        [(0, 0), (0.05, 0.053), (0.16, 0.148), (0.29, 0.266), (0.4, 0.37), (0.65, 0.63), (1, 1)], t
    )
    breadth = lerp(z, 878 * u, h) + 6 * shoulder * sin(t * pi)
    return tail_point(lerp(start, foot, q), lerp(low, bottom, h), s * breadth)


def tail_shut(v):
    return (-1807.59 + 131.59 * v, 715 - 81 * v, 925 + 86 * v + 18 * sin(pi * v))


def quarter(x, t, s):
    v = (x + 2135) / 325
    X, Y, Z = tail_shut(v)
    lower = (-1910 + 154 * v, 526, 878 + 114 * v + 14 * sin(pi * v))
    # The trailing wheel-opening radius is tangent to the arch above it.
    bow = -13.7 * sin(t * pi / 2) * cos(t * pi / 2) * 2
    x0, y0, z0 = bumper(1, t, 1)
    x0 += tail_shift(x0, y0, z0)
    rail = lerp(X, lower[0], t) + bow
    edge = lerp(tail_shut(0)[0], -1910, t) + bow
    return tail_point(
        rail + (x0 - edge) * (1 - v),
        lerp(y0, lerp(634, 526, t), v),
        s
        * (lerp(abs(z0), lerp(1011, 992, t) + 6 * sin(pi * t), v) + lerp(18, 14, t) * sin(pi * v)),
    )


def rear_station(x):
    # Unwrap the old shoulder parameter into physical distances. One
    # monotonic station sequence links the lamp seam and arch to the axle.
    if x < -1810:
        return tail_shut((x + 2135) / 325)[0]
    return (
        interp([(-1810, -1676), (-1710, -1633), (-1610, -1571), (-1495, -1495), (-1300, -1300)], x)
        if x < -1495
        else x
    )


def tail_surface(x, u, s, y, z, dy):
    ox, oy, oz = tail_edge(u)
    t = clip((x + 2135) / 640)
    outboard = ease((u - 0.52) / 0.48)
    X = lerp(ox, -1495, t) + outboard * (rear_station(x) - lerp(tail_edge(1)[0], -1495, t))
    z = lerp(oz, z, ease(t * 1.27)) + 12 * ease((u - 0.7) / 0.3) * sin(pi * t)
    # Match the longitudinal fall of the haunch before it rolls over the
    # optics. Cross sections turn into the wheel lip with a convex radius.
    crest = interp(
        [
            (-2060, 710),
            (-1988, 733),
            (-1925, 755),
            (-1885, 783),
            (-1830, 808),
            (-1790, 817),
            (-1730, 825),
            (-1650, 834),
            (-1540, 846),
            (-1450, 851),
        ],
        X,
    )
    lateral = ease((u - 0.39) / 0.34)
    mid = interp([(-2030, 727), (-1910, 749), (-1760, 780), (-1640, 794), (-1495, 811)], X)
    roll = 83 * (max(0, (u - 0.684) / 0.316)) ** 3.45
    deck = lerp(mid, crest, lateral) - roll
    # Blend the measured edge height into the deck over the first 100 mm.
    off = interp(
        [
            (-2060, 710),
            (-1988, 733),
            (-1925, 755),
            (-1885, 783),
            (-1830, 808),
            (-1790, 817),
            (-1730, 825),
            (-1650, 834),
        ],
        ox,
    )
    start = lerp(interp([(-2030, 727), (-1910, 749), (-1760, 780)], ox), off, lateral) - roll
    deck += (oy - start) * (1 - ease(t / 0.32))
    deck += 3.8 * (1 - exp(-t * 53)) * (1 - ease(t / 0.37))
    deck += 6 * bell((u - 0.953) / 0.031) * bell((x + 2074) / 71)
    deck += 28 * ease((0.268 - u) / 0.083) * ease((x + 2049) / 197) * ease((-x - 1610) / 107)
    deck -= 24 * ease((0.222 - u) / 0.064) * ease((x + 1790) / 60) * ease((-x - 1550) / 84)
    deck -= 18 * bell((u - 0.442) / 0.133) * bell((x + 1666) / 258)
    deck += 10 * bell((u - 0.584) / 0.077) * bell((x + 1581) / 271)
    y = lerp(deck, y, ease((t - 0.615) / 0.385))
    return tail_point(X, y + dy + duct_relief(x, u), z * s)


def duct_relief(x, u):
    if not (-1840 < x < -1365 and 0.60 < u < 0.89):
        return 0
    a = clip((-x - 1446) / 289)
    zz = (u - 0.737) / (0.089 - 0.012 * a)
    side = ease((1.08 - abs(zz)) / 0.26)
    ramp = ease((x + 1740) / 236)
    feed = ease((-x - 1448 - 18 * zz**4) / 57)
    return (
        3.6 * bell((abs(zz) - 1.04) / 0.25) * sin(pi * a) ** 2
        + 8.5 * bell((x + 1462 + 18 * zz**4) / 38) * side
        - 48 * side * feed * ramp
    )


def lower(x):
    if x >= 820:
        return 471 + 90 * ease((2115 - x) / 1030)
    if x <= -940:
        return 478 + 66 * ease((-x - 940) / 1110)
    return 130


@lru_cache(None)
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
    if x > 1260:
        k = ease((x - 1260) / 245)
        y = lerp(y, front_profile(x, u), k)
        z = lerp(
            z,
            (974 + 14 * ease((1900 - x) / 485)) * (u - 0.026 * ease((u - 0.865) / 0.14)),
            ease((x - 1420) / 470),
        )
    if 880 < x < 1660 and u < 0.74:
        # Rounded twin tunnels widen at the screen and reduce to a narrow spine.
        # The exit lip is rolled over a concave floor, falling away behind it.
        q = clip((x - 1000) / 685)
        inner = 0.045 + 0.03 * q
        outer = 0.715 - 0.238 * q**1.8
        edgeRadius = (
            abs((u - (outer + inner) * 0.5) / ((outer - inner) * 0.5)) ** 4
            + abs((x - 1170) / 501) ** 5
        ) ** 0.25
        dish = ease((1.0 - edgeRadius) / 0.44)
        sidewall = ease((u - inner) / 0.128) * ease((outer - u) / 0.166)
        depth = 136 * ease((x - 880) / 622) * ease((1660 - x) / 193)
        y -= depth * (0.72 * sidewall + 0.28 * dish)
        y += 9 * bell((u - outer) / 0.048) * ease((x - 880) / 380) * ease((1765 - x) / 212)
    if 1380 < x < 2115:
        # Ridge between the falling central hood and the independent front pods.
        edgepos = 0.46 + 0.153 * ease((2060 - x) / 818)
        y += (
            bell((u - edgepos - 0.029) / 0.062)
            * bell((x - 1830) / 213)
            * 10
            * ease((2115 - x) / 109)
        )
        y -= (
            bell((u - edgepos + 0.029) / 0.046)
            * bell((x - 1830) / 216)
            * 9
            * ease((2115 - x) / 109)
        )
    if x < -1495:
        return tail_surface(x, u, s, y, z, dy)
    y += duct_relief(x, u)
    return (wx(x, u), y + dy, s * z)


def wall(x, t, s):
    X, Y, Z = top(x, 1, s)
    w = dims(x)[2]
    if x < -1495:
        xx = rear_station(x)
        if x < -1810:
            _, seam, join_z = tail_shut((x + 2135) / 325)
        else:
            seam = arch(xx)
            join_z = lerp(1011, w, ease((x + 1810) / 315))
        return tail_point(xx, lerp(Y, seam, t), s * lerp(abs(Z), join_z, sin(t * pi / 2)))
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
                    + (
                        vals(1990, 2115, 36)[:-1]
                        if p == F
                        else [-2134, -2132, -2129, -2125, -1810, -1495] + vals(-1801, -1390, 59)
                    )
                    + [
                        axle + (32 + RF if axle == XF else 17 + RR) * cos(i * pi / 64)
                        for i in range(65)
                    ]
                    + [
                        axle + d * ((32 + RF if axle == XF else 17 + RR) + i)
                        for d in (-1, 1)
                        for i in (1, 3, 7, 12, 22)
                    ]
                )
            )
            us = sorted(
                vals(0, 0.92, 64)
                + [0.75, 0.767, 0.773, 0.774, 0.786, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 1]
            )

            if p == A:
                us = sorted(set(us + vals(0.884, 1, 24) + vals(0.638, 0.879, 32)))

            def fender(x, u):
                if p == F and x < 1350:
                    # Continuous arc around the lower screen and over the upper door.
                    b = wind(min(1, u / 0.774), 0, s)
                    a = (x - 820) / 530
                    if u >= 0.774:
                        corner = shoulder_limit(749, u)
                        return top(lerp(corner, 1350, a), u, s)
                    flare = ease((u - 0.736) / 0.038)
                    start = lerp(b[0], 687, flare)
                    x = lerp(start, 1350, a)
                    center = top(x, u, s)
                    return (
                        x,
                        lerp(lerp(b[1], top(start, u, s)[1], flare), center[1], ease(a * 1.17)),
                        lerp(lerp(b[2], top(start, u, s)[2], flare), center[2], a),
                    )
                return top(x, u, s)

            if p == A:
                # The clam is one continuous surface up to the shut line.
                rows = [
                    [Vector(fender(x, u)) for u in us]
                    + [Vector(wall(x, t, s)) for t in vals(0, 1, 10)[1:]]
                    for x in xs
                ]
                # Area-weighted neighbours avoid facets where extra knots
                # were inserted for the ducts. Keep the edges at their datums.
                mask = [
                    (i, j, 0.36 * ease((u - 0.83) / 0.10) * ease((-x - 1460) / 192))
                    for i, x in enumerate(xs)
                    for j, u in enumerate(us + [1] * 10)
                    if 0 < i < len(xs) - 1 and 0 < j < len(rows[0]) - 1 and u > 0.83 and x < -1460
                ]
                for step in range(13):
                    changes = []
                    for i, j, w in mask:
                        q = rows[i][j]
                        mean = Vector()
                        for p1, p2 in [
                            (rows[i - 1][j], rows[i + 1][j]),
                            (rows[i][j - 1], rows[i][j + 1]),
                        ]:
                            d1 = (p1 - q).length
                            d2 = (p2 - q).length
                            mean += p1.lerp(p2, d1 / max(0.0001, d1 + d2))
                        changes.append((i, j, q.lerp(0.5 * mean, w)))
                    for i, j, q in changes:
                        rows[i][j] = q
                grid(A, "Rear_Fender", paint, rows, s == 1)
            else:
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

            if p == F:
                patch(
                    p,
                    name + "_Shoulder",
                    paint,
                    lambda x, t: wall(x, t, s),
                    xs,
                    vals(0, 1, 10),
                    s == 1,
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
                        else lerp(180, 478, ease((-x - 1640) / 151))
                        if x < XR
                        else 144,
                    )
                    return (
                        X - 12 * t * t * (1 if x > 0 else -1),
                        lerp(Y, bottom, t),
                        Z - s * (23 * t * t + 9 * t),
                    )

                # The last section around the tail belongs to the single
                # bumper skin in rear.py. Continue it up to the arch here.
                if p == A and i == 0:
                    continue
                patch(
                    B,
                    name + "_Apron",
                    paint,
                    valance,
                    cols,
                    vals(0, 1, 24 if p == A and i == 0 else 12),
                    s == 1,
                )
                line(
                    B,
                    name + "_Clam_Join",
                    edge,
                    lambda x: Vector(valance(x, 0)) + Vector((0, 0, s)),
                    cols,
                    1.9,
                )
            q = []
            if p == A:
                q = [
                    tail_point(-1785 + 29 * ease(t), lerp(337, 526, t), s * (989 + 3 * t))
                    for t in vals(0, 1, 16)[:-1]
                ]
                q.extend(quarter(-1810, t, s) for t in vals(1, 0, 24))
            for x in xs:
                if p == A and x <= -1810:
                    continue
                if p == A and x < -1495:
                    q.append(wall(x, 1, s))
                    continue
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
                [
                    [a, (a[0], a[1] + 4, a[2] - s * 295)]
                    for a in q
                    if p != A or a[0] >= XR or a[1] >= 475
                ],
                s > 0,
            )
            # Seat the rubber bead inside the rear lip so the finished
            # wheel opening stays within the 2058 mm body envelope.
            bead = [(x, y, z - 2.5 * s) for x, y, z in q] if p == A else q
            tube(B, name + "_Arch_Bead", edge, bead, 3, 6)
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
                if p == A and x < XR:
                    continue
                box(B, name + "_Bulkhead__", edge, (x, 276, 804 * s), (9, 302, 283), 4)
        # Rear deck, shoulders and sill between the wheels.
        patch(
            A,
            "Rear_Cowl",
            paint,
            lambda x, u: top(lerp(-940, shoulder_limit(-502, u) if u >= 0.774 else -529, x), u, s),
            vals(0, 1, 25),
            vals(0, 1, 55),
            s > 0,
        )


def seam_height(x):
    return 241 + 38 * ease((530 - x) / 675) + 8 * bell((x - 520) / 168)


def side(x, t, s):
    X, Y, Z = top(x, 1, s)
    w = dims(x)[2]
    base = seam_height(x)
    y = lerp(Y, base, t / 0.82) if t <= 0.82 else lerp(base, 134, (t - 0.82) / 0.18)
    # Continuous convex crown. Below the slash the surface turns sharply
    # inboard before curling back out into the scalloped lower sill.
    z = abs(Z) + (w - abs(Z)) * (1 - exp(-max(0, Y - y) / 66))
    z += 10 * bell((y - 544) / 165) * bell((x - 172) / 780)
    z -= 44 * ease((432 - y) / 234)
    z -= 30 * ease((205 - y) / 68)
    height = interp(
        [
            (-990, 488),
            (-769, 591),
            (-628, 585),
            (-390, 535),
            (-128, 458),
            (149, 352),
            (410, 251),
            (746, 206),
        ],
        x,
    )
    level = interp(
        [(-990, 256), (-719, 278), (-515, 271), (-216, 248), (103, 239), (409, 233), (747, 251)], x
    )
    # Wide, ruled curvature between the shoulder peak and the rolled sill.
    fraction = clip((height - y) / max(10, height - level))
    depth = 162 * ease((483 - x) / 1040) * ease((x + 818) / 234)
    upper = ease((height - y) / 34)
    turn = lerp(0.18 * upper + 0.82 * fraction**0.78, fraction, 0.25)
    z -= depth * turn * ease((y - level + 44) / 72)
    z += 3.5 * bell((height - y + 14) / 34) * ease((380 - x) / 700) * ease((x + 913) / 207)
    z += 8 * bell((y - 216) / 26) * bell((x + 419) / 595)
    # Shallow, tapering NACA inlet in the sill.
    ramp = clip((-x - 676) / 200)
    z -= 32 * ramp**1.5 * ease((910 + x) / 43) * ease((72 * ramp + 9 - abs(y - 282)) / 19)
    if x < -869:
        # Match the leading arch return in both height and slope.
        f = ease((-869 - x) / 71)
        end = lower(-940)
        if y >= end:
            limit = abs(wall(-940, clip((Y - y) / (Y - end)), s)[2])
        else:
            d = clip((end - y) / (end - 144))
            limit = abs(wall(-940, 1, s)[2]) - 23 * d * d - 9 * d
        z = lerp(z, limit + dims(x)[2] - dims(-940)[2], f)
    return X, y, s * z


def doorbox(t):
    # The bottom follows a rising sill and two tangent fillets. The
    # non-linear parameter keeps the curve smooth as its tangent goes flat.
    f = t / 0.82
    a = 1 - sqrt(max(0, 1 - f))
    rear = interp(
        [(0, -502), (0.23, -404), (0.43, -310), (0.63, -222), (0.79, -138), (0.896, -58), (1, 72)],
        a,
    )
    front = interp([(0, 749), (0.209, 737), (0.5, 689), (0.78, 628), (0.89, 593), (1, 529)], a)
    return rear, front


def shoulder_limit(x, u):
    # Shut lines curve in plan toward the base of each window, without the
    # square corner of the earlier ruled patch.
    j = clip((1 - u) / 0.226)
    return lerp(-502, -529, sin(pi * j * 0.5)) if x < 0 else lerp(749, 687, j * j)


def aperture(a):
    # Inclined side cooler. The upper and lower edges taper in opposite
    # directions; the leading edge vanishes into the concave side wall.
    q = sin(a)
    k = cos(a)
    h = q
    z = clip((h + 1) * 0.5)
    mid = interp([(0, -529), (0.10, -553), (0.4, -608), (0.73, -658), (0.90, -696), (1, -737)], z)
    x = mid + (95 + 18 * h) * k + 12 * k * k
    return x, 434 + 149 * h


def outer_duct(s):
    # Skin the quarter panel around a real aperture. Mapping the boundary
    # to the inner loop avoids boolean slivers near the shoulder crease.
    boundary = []
    count = 56
    for i in range(4):
        for j in range(count):
            f = j / count
            u, t = [(f, 0), (1, f), (1 - f, 1), (0, 1 - f)][i]
            boundary.append((u, t * 0.82))

    def ring(u, t, f):
        a = atan2((t - 0.41) / 0.41, (u - 0.5) / 0.5)
        x, y = aperture(-a)
        v = 0.82 * (top(x, 1, s)[1] - y) / (top(x, 1, s)[1] - seam_height(x))
        # Interpolate in the panel's parametric space to follow the side return.
        b = lerp(t, v, f)
        c = lerp(u, (x + 940) / (doorbox(v)[0] + 940), f)
        return side(lerp(-940, doorbox(b)[0], c), b, s)

    rows = [[ring(u, t, f) for u, t in boundary + boundary[:1]] for f in vals(0, 1, 47)]
    grid(B, "Intake_Surround", paint, rows, s < 0)
    rim = rows[-1]

    def throat(q, t):
        x, y, z = q
        return (lerp(x, x - 73, t), lerp(y, 434 + 0.94 * (y - 434), t), lerp(z, s * 768, t))

    grid(
        B,
        "Intake_Return",
        mat("Intake_shadow", "#0b0c11", 0.84, 0.58),
        [[throat(q, t) for q in rim] for t in (0, 0.04, 0.16, 0.55, 1)],
        s < 0,
    )
    tube(B, "Quarter_Intake_Bead", paint, rim[:-1], 1.65, 8, True)
    inner = [throat(q, 1) for q in rim]
    grid(B, "Side_Intake", dark, [[q, (-716, 434, s * 766)] for q in inner])
    for j in range(25):
        a = (j - 12) / 12
        h = 123 * sqrt(1 - 0.92 * a * a)
        line(
            B,
            "Intake_Fins__",
            mat("Cooling matrix", "#35373a", 0.27, 0.46),
            lambda y: (-703 + 88 * a + 0.54 * (434 - y), y, 771 * s),
            [434 - h, 434 + h],
            1.44,
        )
    for i in range(7):
        y = 434 + 33 * (i - 3)
        w = 88 * sqrt(1 - ((y - 416) / 132) ** 2)
        line(
            B,
            "Intake_Grille__",
            edge,
            lambda x: (x + 0.54 * (434 - y), y, 773 * s),
            [-703 - w, -703 + w],
            1.5,
        )

    def quarter_join(x):
        y = lerp(478, 481, (x + 940) / 211)
        a, b, z = side(x, 0.82 * (top(x, 1, s)[1] - y) / (top(x, 1, s)[1] - seam_height(x)), s)
        return a, b, z + s * 2

    line(B, "Quarter_Shutline", edge, quarter_join, vals(-940, -719, 36), 1.48)


def flanks():
    for s, suffix in [(-1, "L"), (1, "R")]:
        D = "Pivot_Door_" + suffix

        # The centre of the scuttle is open under the hardtop.
        def cap(u, f):
            x = lerp(shoulder_limit(-502, u), shoulder_limit(749, u), f)
            return top(x, u, s)

        patch(D, "Door_Shoulder", paint, cap, vals(0.774, 1, 27), vals(0, 1, 82), s < 0)
        # Rolled end sections align precisely with each clamshell in closed position.
        for f in (0, 1):
            grid(
                D,
                "Door_Crown_End",
                paint,
                [
                    [
                        cap(u, f),
                        (cap(u, f)[0], cap(u, f)[1] - 12, cap(u, f)[2] - s * 6),
                        (cap(u, f)[0], cap(u, f)[1] - 22, 756 * s),
                    ]
                    for u in vals(0.774, 1, 24)
                ],
            )
        for p, name, i in [
            (B, "Intake_Surround", 0),
            (D, "Door_Skin", 1),
            (B, "Sill_Leading_Edge", 2),
        ]:

            def skin(t, f):
                l, r = doorbox(t)
                a, b = [(-940, l), (l, r), (r, 820)][i]
                return side(lerp(a, b, f), t, s)

            ts = [0.82 * (2 * t - t * t) for t in vals(0, 1, 71)]
            if i == 0:
                outer_duct(s)
            else:
                patch(p, name, paint, skin, ts, vals(0, 1, [36, 92, 24][i]), s < 0)
            if i == 1:
                outline = (
                    [skin(0, t) for t in vals(0, 1, 60)[:-1]]
                    + [skin(t, 1) for t in ts[:-1]]
                    + [skin(0.82, t) for t in vals(1, 0, 52)[:-1]]
                    + [skin(t, 0) for t in ts[:0:-1]]
                )
                tube(
                    D,
                    "Door_Shutline",
                    edge,
                    [Vector(q) + Vector((0, 0, s * 2.6)) for q in outline[60:] + [outline[0]]],
                    2.18,
                    8,
                )
                for x in (-502, 749):
                    line(
                        D,
                        "Door_Shoulder_Seam",
                        edge,
                        lambda u: top(shoulder_limit(x, u), u, s, 1),
                        vals(0.788, 1, 29),
                        1.85,
                    )
                line(
                    D,
                    "Door_Belt_Seal",
                    edge,
                    lambda x: top(x, 0.788, s, 1.3),
                    vals(-508, 746, 65),
                    1.55,
                )
                # Body-side reveal, tread and continuous inner weather seal.
                jamb = (
                    [skin(t, 1) for t in ts[:-1]]
                    + [skin(0.82, t) for t in vals(1, 0, 50)[:-1]]
                    + [skin(t, 0) for t in reversed(ts)]
                )
                sill = [(a, y - 5, s * min(720, abs(z) - 15)) for a, y, z in jamb]
                grid(
                    B,
                    "Door_Jamb",
                    carbon,
                    [
                        [q, (q[0], q[1] - 3, q[2] - s * 6), b, (b[0], b[1] + 13, b[2] - s * 29)]
                        for q, b in zip(jamb, sill)
                    ],
                )
                tube(B, "Door_Weatherstrip", edge, sill, 8, 10)
                grid(
                    B,
                    "Sill_Trim",
                    carbon,
                    [
                        [
                            (x, 223, s * 850),
                            (x, 241, s * 819),
                            (x, 255, s * 767),
                            (x, 301, s * 725),
                            (x, 302, s * 659),
                        ]
                        for x in vals(-240, 561, 15)
                    ],
                )
                # Reinforced fixed panel at the footwell. The open door exposes
                # a boxed jamb with the hinge mounting pocket in its centre.
                grid(
                    B,
                    "Hinge_Pillar",
                    carbon,
                    [
                        [
                            (x, y, s * z)
                            for x, z in [(806, 579), (757, 717), (747, 807), (770, 861), (802, 891)]
                        ]
                        for y in vals(232, 698, 12)
                    ],
                )
                grid(
                    B,
                    "Jamb_Scuttle",
                    edge,
                    [
                        [
                            (x, 690, s * 712),
                            (x, 721, s * 759),
                            (x, 716, s * 789),
                            (x, 713, s * 829),
                            (x, 669, s * 869),
                        ]
                        for x in vals(620, 811, 10)
                    ],
                )
                grid(
                    B,
                    "Jamb_Liner",
                    edge,
                    [
                        [(x, 180, s * 655), (x, 298, s * 647), (x, 464, s * 664), (x, 640, s * 691)]
                        for x in vals(477, 819, 8)
                    ],
                )
                grid(
                    B,
                    "Jamb_Upper_Return",
                    carbon,
                    [
                        [(x, 665, s * 715), (x, 664, s * 872), (x, 694, s * 850), (x, 704, s * 770)]
                        for x in vals(621, 769, 14)
                    ],
                )
                # Box in the upper jamb and close the unfinished return below the mirror.
                grid(
                    B,
                    "Jamb_Hood_Return",
                    carbon,
                    [
                        [
                            (x, 676, s * 747),
                            (x, 704, s * 763),
                            (x, 717, s * 801),
                            (x, 688, s * 860),
                            (x, 651, s * 871),
                        ]
                        for x in vals(613, 801, 12)
                    ],
                )
                grid(
                    B,
                    "Jamb_Cap",
                    carbon,
                    [
                        [(x, 652, s * 743), (x, 667, s * 809), (x, 685, s * 856), (x, 642, s * 857)]
                        for x in vals(573, 808, 15)
                    ],
                )
                box(B, "Hinge_Anchor_Recess", carbon, (764, 466, s * 824), (57, 224, 110), 16)
                tube(
                    B,
                    "A_Pillar_Seal",
                    edge,
                    [
                        (561, 757, 735 * s),
                        (582, 711, 749 * s),
                        (628, 659, 753 * s),
                        (647, 613, 750 * s),
                        (661, 561, 734 * s),
                    ],
                    10,
                )
                box(B, "Jamb_Striker", metal, (-347, 512, 755 * s), (63, 93, 13), 6)
                tube(
                    B,
                    "Door_Latch",
                    chrome,
                    [
                        (-356, 491, 749 * s),
                        (-325, 491, 762 * s),
                        (-324, 538, 762 * s),
                        (-356, 538, 749 * s),
                    ],
                    7,
                )
                for yy in (478, 545):
                    cyl(B, "Striker_Pin__", edge, (-356, yy, s * 757), (-356, yy, s * 768), 5, 8)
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
                    [(x, y, 738 * s) for x, y in [(-88, 468), (98, 527), (311, 554), (410, 605)]],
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
            vals(-940, 820, 142),
            vals(0.82, 1, 22),
            s > 0,
        )

        def recess(x, y, d):
            t = (
                0.82 * (top(x, 1, s)[1] - y) / (top(x, 1, s)[1] - seam_height(x))
                if y > seam_height(x)
                else 0.82 + 0.18 * (seam_height(x) - y) / (seam_height(x) - 134)
            )
            q = side(x, t, s)
            return x, y, q[2] + s * d

        # Small triangular brake duct with a rolled upper cut and a recessed exit.
        naca = [
            (-695, 284),
            (-730, 294),
            (-803, 335),
            (-843, 357),
            (-856, 358),
            (-863, 349),
            (-863, 229),
            (-859, 221),
            (-849, 218),
            (-811, 233),
            (-734, 273),
        ]
        inset(
            B,
            "Rear_Brake_Vent",
            mat("Duct_inside", "#bfc6ce", 0.36, 0.41),
            naca,
            recess,
            6,
            1.9,
            paint,
        )
        line(B, "Brake_Duct_Opening", carbon, lambda y: recess(-861, y, 3), vals(225, 348, 24), 5.4)
        line(B, "Rear_Brake_Lip", paint, lambda y: recess(-881, y, 1), vals(211, 342, 36), 3.7)
        for k in range(8):
            line(
                B,
                "Rear_Brake_Fins__",
                edge,
                lambda x: recess(x, 227 + k * 14, 4),
                vals(-868, -860, 3),
                1.1,
            )
        # Small inboard duct surround with the woven face visible at grazing angles.
        line(B, "Sill_Highlight", metal, lambda x: recess(x, 172, 3), vals(-926, 614, 36), 2.3)

        # Continuous radius along the lower edge instead of a flat slab.
        def rail(x, t):
            z = 936 + 56 * ease((-x - 222) / 716) + 48 * ease((x - 393) / 425)
            return (
                x,
                132 + 28 * copysign(abs(sin(t)) ** 0.61, sin(t)),
                s * (z - 104 + 104 * copysign(abs(cos(t)) ** 0.65, cos(t))),
            )

        patch(B, "Side_Splitter", carbon, rail, vals(-961, 903, 44), vals(0, tau, 22))
        line(B, "Sill_Edge", edge, lambda x: rail(x, -0.48), vals(-962, 904, 45), 3)
        # Rounded carbon side fence, tucked against the leading edge of the sill.
        for j in (0, 1):

            def fence(x, t):
                y = 143 + 318 * ease((x - 517) / 221) - 30 * ease((x - 875) / 30)
                z = 941 + 39 * ease((x - 484) / 210) + 3 * sin(t * pi) - 7 * j
                return x, lerp(112, y, t), s * z

            patch(B, "Side_Winglet", carbon, fence, vals(430, 901, 45), vals(0, 1, 9), s < 0)
            if j == 0:
                line(B, "Side_Winglet_Bead", carbon, lambda x: fence(x, 1), vals(430, 901, 45), 4)
        for x in (820,):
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


def roof_rail(x):
    # Height and half-width of the window seal where the hardtop ends.
    y = interp(
        [
            (-428, 977),
            (-320, 985),
            (-200, 994),
            (-100, 1000),
            (0, 1007),
            (100, 1011),
            (200, 1016),
            (250, 1017),
        ],
        x,
    )
    z = interp(
        [
            (-428, 552),
            (-320, 547),
            (-200, 544),
            (-100, 542),
            (0, 538),
            (100, 529),
            (200, 518),
            (250, 513),
        ],
        x,
    )
    return y, z


def wind(u, t, s):
    # Match the wraparound glass and the leading edge of the roof to a
    # single curved header. The corners roll inboard over the A pillars.
    z = u * 513
    leading = 622 - 98 * u * u - 170 * u**5 - 104 * u**14
    x = lerp(1210 - 567 * (1 - sqrt(1 - 0.992 * u * u)) - 130 * u * u, leading, t)
    h = 1017 + 16 * (1 - u * u)
    y = lerp(717 + 27 * u * u + 35 * u**4, h, t) + 10 * sin(pi * t)
    return x, y, s * lerp(744 * u, z, t)


def roof_channel(x, z):
    # The leading end rounds away just ahead of the duct. Its flanks
    # taper to the rear collar either side of the centre intake.
    w = 153 - 6 * ease((-x - 220) / 253) + 6 * ease((-x - 725) / 435)
    end = max((x - 132) / 179, (-x - 1095) / 120, 0)
    return (abs(z / w) ** 3.65 + end**3.65) ** (1 / 3.65)


def roof(x, u, s):
    # Crown heights traced at the shoulder of the central channel. The
    # rear pair of ridges run down to the deck, just ahead of the axle.
    spine = interp(
        [
            (-1650, 786),
            (-1450, 824),
            (-1320, 859),
            (-1274, 873),
            (-1173, 908),
            (-1055, 950),
            (-954, 983),
            (-768, 1030),
            (-546, 1071),
            (-428, 1085),
            (-180, 1105),
            (40, 1107),
            (300, 1093),
            (489, 1060),
            (610, 1016),
        ],
        x,
    )
    aft = ease((-x - 424) / 915)
    width = roof_rail(x)[1] + 71 * aft
    z = width * u
    r = roof_channel(x, z)
    side = ease((u - 0.39) / 0.56)
    y = spine - (13 + 12 * aft) * u * u - (90 + 6 * aft) * u**6
    y += (
        ease((-x - 436) / 314) * ease((x + 1430) / 308) * (5 * bell((u - 0.447) / 0.19) - 13 * side)
    )
    # A continuous ram-air channel extends from the hardtop into the
    # engine cover. Its shallow entry becomes deeper toward the scoop.
    depth = 18 + 14 * ease((274 - x) / 389) + 47 * ease((-x - 405) / 214)
    depth *= ease((343 - x) / 141) * ease((x + 1260) / 318)
    y -= depth * (0.72 * ease((1.1 - r) / 0.29) + 0.28 * ease((1.2 - r) / 0.78))
    y -= 22 * bell((u / 0.39)) * ease((-x - 994) / 220) * ease((x + 1521) / 226)
    if x >= -428:
        nose = wind(u, 1, s)
        railHeight = roof_rail(x)[0]
        # Vary the whole transverse curve, keeping its highlight smooth.
        y += (railHeight + 4 - (spine - 103)) * u**5.75
        a = ease((x - nose[0] + 229) / 229)
        # Match the leading roof edge to the wraparound glass with a
        # short, continuously curving roll above the top seal.
        y = lerp(y, nose[1] + 4 + 0.16 * (1 - u**4) * (nose[0] - x), a)
        z = lerp(z, abs(nose[2]), a)
    return x, y, s * z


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
        for p, a, b in [(R, -428, 1), (A, -1570, -428)]:

            def roofsurface(u, t):
                end = wind(u, 1, s)[0] if b == 1 else b
                return roof(lerp(a, end, t), u, s)

            patch(
                p,
                "Removable_Hardtop" if p == R else "Rear_Haunch",
                mat("Ghost_Fibre_roof", "#d3dae2", 0.4, 0.28) if p == R else paint,
                roofsurface,
                vals(0, 1, 88),
                vals(0, 1, 84),
                s < 0,
            )
        line(R, "Hardtop_Seal", edge, lambda u: roof(-428, u, s), vals(0, 1, 88), 1.65)

        def window(t, f):
            a = wind(1, t, s)
            tail = -421 + 180 * (1 - sqrt(max(0, 1 - (1 - t) ** 2)))
            x = lerp(a[0], tail, f)
            rail, width = roof_rail(lerp(250, -421, f))
            h = lerp(lerp(779, 834, f) - 10 * sin(f * pi), rail, t) + 10 * sin(t * pi) * (1 - f)
            return (
                x,
                h,
                s * (lerp(744, width, t) + 18 * sin(t * pi) * f + 15 * sin(pi * f) * (1 - t)),
            )

        patch(
            D, "Door_Glass", clear, window, [i * i / 1600 for i in range(41)], vals(0, 1, 46), s > 0
        )
        for i in (0, 1):
            line(D, "Door_Glass_Seal", edge, lambda u: window(i, u), vals(0, 1, 24), 9)
        line(
            D,
            "Door_Glass_Frame",
            carbon,
            lambda u: window(u, 1),
            [f * f for f in vals(0, 1, 32)],
            8,
        )

        # Fill sail panel behind the side glass. Its height fades into the engine cover.
        def sail(x, t):
            a = Vector(roof(x, 1, s))
            k = ease((x + 873) / 445)
            b = Vector(top(x - k * 101, 0.796 - 0.022 * k, s))
            v = t - 0.128 * sin(pi * t) * ease((-x - 430) / 171)
            return Vector(
                (lerp(a.x, b.x, t), lerp(a.y, b.y, t) + 4 * sin(t * pi), lerp(a.z, b.z, v))
            )

        patch(
            A,
            "Sail_Panel",
            paint,
            sail,
            vals(-1560, -428, 62),
            [2 * t - t * t for t in vals(0, 1, 29)],
            s > 0,
        )
        inset(
            A,
            "Quick_Release",
            carbon,
            loop2(-651, 0.453, 113, 0.267, 0.78),
            lambda x, t, d: Vector(sail(x, t)) + Vector((0, d, s * d)),
            5,
            2,
            edge,
        )
        for x in [-703, -602]:
            pos = Vector(sail(x, 0.453)) + Vector((0, 8, 8 * s))
            torus(A, "Fastener", chrome, pos, 13, 2.8, (0, 0.72, 0.69 * s), 24, 6)
        # Compound corner below the window. The lower sweep is part of the
        # opening door while the fixed pillar runs into the engine cover.

        def corner(t, q):
            a = Vector(window(1 - t, 1))
            end = Vector(sail(-428, t))
            return a.lerp(end, q) + Vector((0, 0, s * 6 * sin(pi * q)))

        def belt(f):
            if f < 0.17:
                return Vector(wind(1, 0, s)).lerp(Vector(top(687, 0.774, s)), 1 - f / 0.17)
            if f < 0.78:
                return Vector(window(0, (f - 0.17) / 0.61))
            return corner(1, (f - 0.78) / 0.22)

        def belt_return(f, t):
            a = belt(f)
            b = Vector(top(a.x, 0.793, s))
            return a.lerp(b, t) + Vector((0, 5 * sin(t * pi), s * 11 * sin(t * pi)))

        uvals = vals(0, 0.17, 12)[:-1] + vals(0.17, 0.78, 48)[:-1] + vals(0.78, 1, 25)
        patch(D, "Window_Sill", paint, belt_return, uvals, vals(0, 1, 7))
        grid(
            D,
            "Door_Header",
            edge,
            [
                [belt(t), (belt(t).x, belt(t).y - 12, s * 716), (belt(t).x, 670, s * 728)]
                for t in uvals
            ],
        )
        # Fill the lower corner to the rear pillar with a light return and the
        # curved boundary running back to the roof joint.
        patch(
            D,
            "B_Pillar_Fairing",
            paint,
            corner,
            [2 * f - f * f for f in vals(0, 1, 32)],
            vals(0, 1, 14),
        )
        line(D, "B_Pillar_Seal", edge, lambda t: corner(t, 1), vals(0, 1, 30), 1.85)

        def corner_inside(t, q):
            return corner(t, q) + Vector((7, 0, -16 * s))

        patch(
            D,
            "B_Pillar_Trim",
            carbon,
            corner_inside,
            [2 * f - f * f for f in vals(0, 1, 32)],
            vals(0, 1, 8),
        )
        for q in (0, 1):
            grid(
                D,
                "B_Pillar_Return",
                paint,
                [
                    [corner(t, q), corner_inside(t, q)]
                    for t in [2 * f - f * f for f in vals(0, 1, 31)]
                ],
            )
            grid(
                D,
                "Door_Post_End",
                paint,
                [[corner(q, t), corner_inside(q, t)] for t in vals(0, 1, 20)],
            )
        # A continuous end wall between upper rim, belt moulding and interior card.
        for f in (0, 1):
            grid(
                D,
                "Door_Crown_Back",
                carbon,
                [
                    [belt(f), (belt(f).x, 684, 727 * s)],
                    [(belt(f).x, 753, s * 829), (belt(f).x, 692, s * 738)],
                ],
            )

        grid(
            B,
            "Door_Jamb_Trailing",
            carbon,
            [
                [
                    sail(-428, t),
                    (-487, corner(t, 1).y - 24, s * 498),
                    (-542, corner(t, 1).y - 37, s * 459),
                ]
                for t in vals(0, 1, 23)
            ],
        )
        grid(
            B,
            "Jamb_Haunch",
            carbon,
            [
                [sail(-428, 1), top(-529, 0.774, s), top(-502, 1, s)],
                [(-510, 730, s * 620), (-503, 736, s * 724), (-508, 713, s * 829)],
            ],
        )
        # Body-colour fillet under the fixed glass corner and recessed entry flange.

        grid(
            D,
            "Window_End_Cap",
            paint,
            [
                [corner(1, t), top(corner(1, t).x, 0.833, s), (corner(1, t).x, 686, s * 726)]
                for t in vals(0, 1, 32)
            ],
        )
        grid(
            D,
            "Window_Front_Cap",
            carbon,
            [[top(x, 0.774, s, -7), (x, 688, s * 749)] for x in vals(558, 687, 16)],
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
        # Graduated black ceramic border with a narrow urethane bead.
        for t1, t2 in [(0, 0.032), (0.954, 1)]:
            patch(
                B,
                "Windscreen_Frit",
                edge,
                lambda u, t: tuple(Vector(wind(u, t, s)) - Vector((3, 2, 0))),
                [sin(j * pi / 90) for j in range(46)],
                vals(t1, t2, 4),
                s > 0,
            )
        line(
            D,
            "Quarter_Glass_Trim",
            carbon,
            lambda t: window(t, 0.861 - 0.006 * t),
            vals(0, 1, 14),
            4,
        )
        line(
            D,
            "Quarter_Glass_Guide",
            metal,
            lambda t: window(t, 0.872 - 0.006 * t),
            vals(0, 1, 14),
            1.6,
        )
        # Tapered teardrop mirror with an aerofoil stalk.
        sections = [
            (831, 424, 770, 58, 14),
            (832, 424, 790, 56, 13),
            (837, 424, 806, 52, 10),
            (853, 422, 816, 51, 9),
            (898, 416, 823, 45, 7),
            (943, 405, 830, 40, 7),
            (969, 391, 840, 35, 11),
            (978, 390, 853, 32, 14),
        ]
        sweep(
            D,
            "Mirror_Stalk",
            paint,
            [
                [(x + dx, y + dy, s * z) for dx, dy in loop2(0, 0, w, h, 0.77, 24)]
                for z, x, y, w, h in sections
            ],
            24,
        )

        def mirror(t, a):
            # Elliptical sections gradually narrow toward the leading tip.
            ux = cos(t)
            scale = sin(t) ** 0.72
            lateral = copysign(abs(cos(a)) ** 0.81, cos(a)) * scale
            vertical = copysign(abs(sin(a)) ** 0.78, sin(a)) * scale
            return (
                385 + 81 * ux - 19 * vertical,
                894 + 55 * vertical + 18 * lateral - 14 * ux - 10 * lateral * lateral,
                s * (1014 + 72 * lateral + 5 * vertical - 7 * vertical * vertical),
            )

        patch(D, "Mirror_Housing", paint, mirror, vals(0.001, 2.38, 34), vals(0, tau, 40), s > 0)
        line(D, "Mirror_Seal", paint, lambda a: mirror(2.38, a), vals(0, tau, 54), 3.4)
        grid(
            D,
            "Mirror_Reflector",
            chrome,
            [
                [
                    tuple(Vector((321, 902, s * 1014)).lerp(Vector(mirror(2.38, a)), t))
                    for a in vals(0, tau, 40)
                ]
                for t in vals(0, 1, 8)
            ],
        )
        ball(D, "Mirror_Indicator", edge, (351, 909, s * 1073), (19, 8, 7))
        ball(D, "Mirror_Repeat_Lens", metal, (351, 910, s * 1076), (12, 4, 5))
    line(
        B,
        "Windscreen_Wiper",
        carbon,
        lambda t: (wind(0, t, 1)[0] + 18, wind(0, t, 1)[1] + 9, 0),
        vals(0, 1, 12),
        5,
    )
    tube(
        B,
        "Wiper_Motor",
        carbon,
        [(1223, 720, 0), (1170, 752, 0), (1135, 771, 0), (892, 878, 0)],
        [34, 29, 14, 6],
    )
    line(
        B,
        "Windscreen_Blade",
        edge,
        lambda t: tuple(Vector(wind(0, t, 1)) + Vector((7, 6, 0))),
        vals(0, 1, 24),
        6.4,
    )
    for t in (0.24, 0.48, 0.72):
        x, y, z = wind(0, t, 1)
        cyl(B, "Wiper_Link__", carbon, (x + 7, y + 6, z), (x + 18, y + 9, z), 6, 10)
        cyl(B, "Wiper_Rivet__", metal, (x + 18, y + 9, -6), (x + 18, y + 9, 6), 3.7, 10)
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

    # Radiused duct entry carved into the white hardtop. A narrow
    # carbon edge follows the shoulder down the sides of the channel.
    def bed(x, z, h=0):
        width = roof(x, 1, 1)[2]
        return (x, max(roof(x, abs(z) / width, 1)[1], top(x, abs(z) / dims(x)[2], 1)[1]) + h, z)

    def channel(t, k):
        x = (
            lerp(-428, 132, t)
            if t <= 1
            else 132
            + 179 * copysign(abs(sin((t - 1) * pi / 2)) ** 0.548, sin((t - 1) * pi / 2)) * k
        )
        width = 153 - 6 * ease((-x - 220) / 253)
        z = width * k * (max(0, cos((t - 1) * pi / 2)) ** 0.548 if t > 1 else 1)
        return x, z

    for s in (-1, 1):
        steps = vals(0, 1, 34) + vals(1, 2, 30)[1:]
        grid(
            R,
            "Roof_Channel_Wall",
            carbon,
            [
                [
                    bed(x, z * s, h)
                    for k, h in [(0.991, 1), (0.968, 2.2), (0.914, 1.4), (0.899, -0.6)]
                    for x, z in [channel(t, k)]
                ]
                for t in steps
            ],
            s < 0,
        )
        line(
            R,
            "Roof_Channel_Rim",
            paint,
            lambda t: bed(channel(t, 1.055)[0], channel(t, 1.055)[1] * s, 1.4),
            steps,
            2.4,
        )

    feed = mat("Carbon inlet roof scoop", "#292d34", 0.41, 0.225)

    def scoop(x, t, s):
        k = clip((-x - 350) / 826)
        # The mouth is the high point. A single convex arc carries the
        # crown all the way back into the recessed collar.
        h = interp(
            [
                (-1176, 854),
                (-1105, 902),
                (-986, 974),
                (-885, 1041),
                (-795, 1084),
                (-666, 1124),
                (-560, 1142),
                (-418, 1155),
                (-350, 1157),
            ],
            x,
        )
        depth = 37 + 33 * ease(k / 0.57) + 16 * k
        return (
            x,
            h - depth + depth * copysign(abs(cos(t)) ** 0.63, cos(t)),
            s * (138 - 13 * ease(k)) * abs(sin(t)) ** 0.53,
        )

    for s in (-1, 1):
        patch(
            A,
            "Roof_Scoop",
            feed,
            lambda x, t: scoop(x, t, s),
            vals(-1176, -350, 78),
            vals(0, pi, 28),
            s < 0,
        )
        grid(
            A,
            "Roof_Scoop_Return",
            feed,
            [[scoop(-1176, t, s), (-1176, 770, 0)] for t in vals(0, pi, 28)],
        )
        line(A, "Scoop_Lip", red, lambda t: scoop(-350, t, s), vals(0, pi, 34), 3)
        # Inlet has a rolled mouth with a tapered carbon inner wall.
        patch(
            A,
            "Roof_Scoop_Throat",
            mat("Intake_throat", "#08090b", 0.45, 0.49),
            lambda t, d: (
                -350 - 78 * d,
                1119 + (scoop(-350, t, s)[1] - 1119) * (1 - 0.13 * d) - 9 * d,
                scoop(-350, t, s)[2] * (1 - 0.036 * d),
            ),
            vals(0, pi, 30),
            vals(0, 1, 8),
            s > 0,
        )
        for z in [s * 55]:
            box(A, "Roof_Scoop_Divider", edge, (-390, 1113, z), (66, 65, 3.8), 1.6)
    inset(
        A, "Roof_Scoop_Mouth", dark, loop2(0, 1110, 134, 35, 0.6, 64), lambda z, y, d: (-426, y, z)
    )

    # Narrow floor under the scoop and rolled carbon surround. Follow
    # the real height of both banks so the rear rim cannot fall below them.
    def collar_ring(scale, dy):
        loop = loop2(-828, 0, 374 * scale, 148 * scale, 0.43, 104)
        return [bed(x, z, dy) for x, z in loop + [loop[0]]]

    grid(
        A,
        "Roof_Scoop_Seal",
        edge,
        [collar_ring(k, h) for k, h in [(1.025, 1.3), (1.014, 2.1), (1, 3)]],
    )
    grid(
        A,
        "Roof_Scoop_Bezel",
        feed,
        [collar_ring(k, h) for k, h in [(1, 3), (0.987, 5), (0.958, 9), (0.908, 11), (0.902, 5)]],
    )
    grid(A, "Roof_Scoop_Trough", dark, [collar_ring(k, 4) for k in vals(0.91, 0.001, 26)])
    for x in [-986, -844, -701, -579]:
        for s in (-1, 1):
            line(
                A, "Roof_Feed_Rail__fin", carbon, lambda z: bed(x, z * s, 13), vals(100, 135, 8), 5
            )


def build():
    shell()
    flanks()
    greenhouse()
    import hinges

    hinges.build()
    import rear, nose

    rear.wing()
    rear.tail()
    nose.nose()
    for sign in (-1, 1):
        # Recessed core darkens toward the lower wall and follows the filleted bowl.
        patch(
            F,
            "Radiator_Exit",
            carbon,
            lambda u, q: top(1525 + q * 65 - 61 * (u - 0.28) ** 2, u, sign, 2.4),
            vals(0.157, 0.405, 37),
            vals(0, 1, 12),
            sign < 0,
        )
        for u in vals(0.16, 0.403, 18):
            line(
                F,
                "Radiator_Screen__",
                edge,
                lambda x: top(x, u, sign, 4),
                vals(1526, 1589, 10),
                1.55,
            )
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
                vert.co.x += tail_shift(q.x, q.z, q.y) * 0.001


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
