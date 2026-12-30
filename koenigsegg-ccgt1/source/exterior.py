from kit import *

B = "Pivot_Body_Assembly"
F = "Pivot_Front_Lid"
A = "Pivot_Rear_Clam"
R = "Pivot_Roof"
W = "Pivot_Active_Wing"


def body_paint(suffix=""):
    return mat("Body_paint" + suffix, "#e3090d", 0.4, 0.28)


paint = body_paint()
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
        # The front opening flattens slightly over the crown. The liner,
        # return, paint and joint are all sampled on this same section.
        crown = (14 * (1 - (d/a)**2)**2) if x > 0 else 0
        return r + sqrt(a * a - d * d) - crown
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
    end = ease((z - 869) / 39)
    upper = 728 + 46 * ease((z - 438) / 170) + 5 * ease((z - 693) / 163)
    lower = 678 - 10 * ease((z - 466) / 152) + 7 * ease((z - 608) / 226)
    seam = 728 - 13 * clip((z - 893) / 32)
    return z, lerp(upper, seam, end), lerp(lower, seam, end)


def tail_edge(u):
    z, cap, low = tail_section(u)
    # The clamshell curls over the lamps. The painted lip falls away into
    # the fixed bumper in one diagonal seam at each rear wheel opening.
    turn = ease((z - 869) / 39)
    capx = lamp_plane(z, cap) - lerp(9, 17, ease((z - 456) / 126))
    return lerp(capx, -1823 + 0.67 * (z - 902), turn), cap, z


def bumper(u, t, s):
    z, cap, low = tail_section(u)
    shoulder = ease((u - 0.39) / 0.56)
    outer = ease((u - 0.81) / 0.19)
    foot = -2070 + 42 * u * u + 118 * u**5
    bottom = 503 + 23 * shoulder
    start = lerp(lamp_plane(z, low) + 4, tail_edge(u)[0], ease((z - 869) / 39))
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


def deck_form(x, z):
    # The buttresses narrow to the two wing feet, enclosing a recessed
    # centre strip behind the intake. The same section is used on the
    # sloping roof and the lower clamshell to blend their intersection.
    a = abs(z)
    ratio = clip((-x - 465) / 1300)
    width = 480 - 139 * ratio
    ridge = bell((a - width) / (100 - 42 * ratio))
    trough = bell((a - width - 172) / (148 - 37 * ratio))
    centre = bell((a - 202) / (110 - 33 * ratio))
    blend = ease((-x - 426) / 465) * ease((x + 1900) / 386)
    return blend * (13 * ridge - 24 * trough - 29 * centre)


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
    return tail_point(X, y + dy + duct_relief(x, u) + deck_form(X, z), z * s)


def duct_relief(x, u):
    if not (-1840 < x < -1365 and 0.59 < u < 0.91):
        return 0
    a = clip((-x - 1410) / 343)
    zz = (u - 0.749) / (0.106 - 0.015 * a)
    side = ease((1.08 - abs(zz)) / 0.26)
    ramp = ease((x + 1753) / 285)
    feed = ease((-x - 1408 - 18 * zz**4) / 48)
    return (
        3.6 * bell((abs(zz) - 1.04) / 0.25) * sin(pi * a) ** 2
        + 8.5 * bell((x + 1421 + 18 * zz**4) / 38) * side
        - 48 * side * feed * ramp
    )


def lower(x):
    if x >= 820:
        return 471 + 90 * ease((2115 - x) / 1030)
    if x <= -940:
        return 478 + 66 * ease((-x - 940) / 1110)
    return 130


def radiator_station(u):
    # Leading edge of the aperture, in the bonnet's unwrapped grid.
    # In the calibrated launch plan the inner radius is near x=1710 mm.
    inner = min(1, max(0, (0.156 - u) / 0.105))
    outer = max(0, (u - 0.150) / 0.270)
    return 1700 - 51 * inner**2.45 - 63 * outer**2.05


def inlet_fibre():
    # The upper returns expose a greyer, woven finish in the launch close-up.
    # Preserve the painted perimeter and project the same graduated finish on
    # both sides. UVs follow the panel when the clamshell is lifted or pulled.
    import numpy as np

    y, x = np.mgrid[:384, :512] + 0.5
    x = 600 + x * (1600 / 512)
    z = y * (1120 / 384)
    u = z / 990

    def blend(v):
        t = np.clip(v, 0, 1)
        return t * t * (3 - 2 * t)

    nose = (
        1700
        - 51 * np.clip((0.156 - u) / 0.105, 0, 1) ** 2.45
        - 63 * np.maximum(0, (u - 0.150) / 0.270) ** 2.05
    )
    slope = blend((x - 878) / 726)
    edge = 0.65 - 0.075 * slope
    sides = blend((u - 0.053) / 0.068) * blend((edge - u) / 0.192)
    area = sides * blend((nose - x) / 54) * blend((x - 848) / 320)
    twill = np.cos((x + z) * 0.91) * np.sin((x - z) * 0.455)
    lum = 1 - area * (0.11 + 0.20 * slope + 0.30 * blend((x - 1319) / 273) + 0.092 * twill)
    rgba = np.ones((384, 512, 4), dtype=np.float32)
    rgba[:, :, :3] = np.clip(lum[:, :, None], 0.14, 1)
    image = bpy.data.images.new("Hood cooling ramps", 512, 384, alpha=False)
    image.pixels.foreach_set(rgba.ravel())
    image.update()
    image.pack()
    m = body_paint("_cooling")
    tex = m.node_tree.nodes.new("ShaderNodeTexImage")
    tex.image = image
    tex.extension = "EXTEND"
    tex.location = (-860, 100)
    # Keep the ramp shading as a multiplier so glTF exports both the paint
    # colour and the greyscale texture.
    tint = m.node_tree.nodes.new("ShaderNodeMix")
    tint.location = (-480, 100)
    tint.data_type = "RGBA"
    tint.blend_type = "MULTIPLY"
    tint.inputs["Factor"].default_value = 1.0
    tint.inputs["A"].default_value = m.diffuse_color
    shader = m.node_tree.nodes.get("Principled BSDF")
    m.node_tree.links.new(tex.outputs["Color"], tint.inputs["B"])
    m.node_tree.links.new(tint.outputs["Result"], shader.inputs["Base Color"])
    for obj in bpy.data.objects:
        if not obj.name.startswith("Front_Fender") or obj.parent.name != F:
            continue
        data = obj.data
        data.materials[0] = m
        layer = data.uv_layers.new(name="Cooling")
        for loop in data.loops:
            q = (data.vertices[loop.vertex_index].co + origins[F]) * 1000
            layer.data[loop.index].uv = ((q.x - 600) / 1600, abs(q.y) / 1120)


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
    if 848 < x < 1730 and u < 0.75:
        # The inboard walls start either side of the wiper plinth. The
        # outboard radius runs back to the base of the windscreen, blending
        # into the long crest separating each light pod from the bonnet.
        mouth = radiator_station(u)
        start = 1242 - 337 * (u / 0.72) ** 1.85
        ramp = ease((x - start) / max(250, 1650 - start))
        ramp = 0.73 * ramp + 0.27 * ease((x - 1030) / 584)
        front = ease((mouth + 7 - x) / 105)
        inside = 1 - bell(max(0, u - 0.041) / 0.109)
        outside = ease((0.664 - u) / 0.392)
        # One continuous dished surface. The return rolls steeply upward
        # beneath the forward lip, exposing the screen from above and aft.
        y -= 144 * ramp * inside * outside * front
        y -= 10 * bell((u - 0.303) / 0.24) * ramp * front
        y += 4 * bell((u - 0.644) / 0.052) * ease((x - 863) / 213) * ease((1482 - x) / 250)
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
    y += duct_relief(x, u) + deck_form(x, z)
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

            if p == F:
                # The lip needs several rows across the fillet, including the
                # diagonal part at the outer edge of the cooling outlet.
                xs = sorted(set(xs + vals(1435, 1722, 36)))
                us = sorted(set(us + vals(0.042, 0.559, 36)))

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
            (-799, 591),
            (-658, 585),
            (-418, 535),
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
    # The NACA feed is a deep side channel. The profile constrains X/Y
    # at the two lips. Their Z separation is measured in the front-left
    # view, where the rear wall, screen and sill must all remain visible.
    centre = -553 - .61 * (y - 281)
    back = ease((x - centre + 55) / 118)
    upper = ease((height - y) / 41)
    depth = 172 * ease((418 - x) / 888)
    turn = (.285 * upper + .715 * fraction**.91)
    z -= depth * turn * ease((y - level + 52) / 67) * back
    z += 3.2 * bell((height - y + 14) / 34) * ease((380 - x) / 700) * ease((x + 913) / 207)
    # Round the inside of the forward lip. At the other edge of the
    # opening the body flows out to the full width of the quarter panel.
    weight = ease((591-y)/115) * ease((y-225)/77)
    opening_zone = ease((x+960)/184) * ease((-x-275)/241) * ease((height+17-y)/78)
    local_z = lerp(970 - 14 * ease((385-y)/110), 749 + 42*ease((y-427)/130), back)
    z = lerp(z,local_z,weight*opening_zone)
    z += 4 * bell((y - 218) / 33) * bell((x + 419) / 595)
    # Keep a faired parent surface for the cut-through brake duct.
    # The duct ramp is built independently between its two rolled edges.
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
    mid = interp([(0, -551), (0.10, -575), (0.4, -631), (0.73, -690), (0.90, -728), (1, -749)], z)
    x = mid + (88 + 19 * h) * k + 9 * k * k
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
    surround = grid(B, "Intake_Surround", paint, rows, s < 0)
    rim = rows[-1]

    def throat(q, t):
        x, y, z = q
        # The cooler is transverse. The old Z-constant screen was
        # edge-on from the forward quarter and hid behind the intake.
        yy = 432 + .92*(y-432)
        zz = 849 + .92*(abs(z)-849)
        xx = -766 - .35*(yy-432) + .13*(zz-849)
        return (lerp(x,xx,t),lerp(y,yy,t),s*lerp(abs(z),zz,t))

    grid(B, "Intake_Return", mat("Intake_shadow", "#171b1e", .27, .45),
         [[throat(q,t) for q in rim] for t in (0,.025,.11,.44,.81,1)], s<0)
    tube(B, "Quarter_Intake_Bead", paint, rim[:-1], 2.45, 10, True)
    inner = [throat(q,1) for q in rim]
    grid(B,"Side_Intake",dark,[[q,(-766,432,849*s)] for q in inner])
    # Clip each fin to the true inner rim by intersecting the YZ loop.
    def fin(x,y,z):
        return (-766-.35*(y-432)+.13*(z-849)+x, y, s*z)
    core=mat("Heat exchanger foil","#53575b",.48,.43)
    for j in range(32):
        z=769+j*5.25
        ys=[]
        for a,b in zip(inner,inner[1:]):
            if min(abs(a[2]),abs(b[2]))<=z<max(abs(a[2]),abs(b[2])):
                ys.append(lerp(a[1],b[1],(z-abs(a[2]))/(abs(b[2])-abs(a[2]))))
        if len(ys)>=2 and max(ys)-min(ys)>12:
            low,high=min(ys)+4,max(ys)-4
            grid(B,"Intake_Fins__",core,
                 [[fin(x,y,z+dz) for x,dz in ((.1,-.82),(3.8,-.72),(4,.72),(.1,.82))]
                  for y in (low,high)],s>0)
    for j in range(7):
        y=333+29*j
        line(B,"Intake_Grille__",edge,lambda z:fin(5,y,z),[777,918],1.2)
    def quarter_join(x):
        y = lerp(478, 481, (x + 940) / 211)
        a, b, z = side(x, 0.82 * (top(x, 1, s)[1] - y) / (top(x, 1, s)[1] - seam_height(x)), s)
        return a, b, z + s * 2

    line(B, "Quarter_Shutline", edge, quarter_join, vals(-940, -757, 36), 1.48)
    return surround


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
                rear_quarter = outer_duct(s)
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
                            (x, 223, s * (848 - 112*ease((92-x)/319))),
                            (x, 241, s * (817 - 91*ease((92-x)/319))),
                            (x, 255, s * (763 - 55*ease((92-x)/319))),
                            (x, 301, s * (725 - 39*ease((92-x)/319))),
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
                # Carbon inner door with separate leather pads, slotted armrest and
                # die-cast pull. Stations follow the driver's door in the launch image.
                lining = mat("Carbon_twill_inner_door", "#25292c", 0.27, 0.31)
                pad = mat("Door ivory leather", "#edf0ed", 0.012, 0.50)
                rubber = mat("Door flock lining", "#111418", 0.03, 0.82)
                alloy = mat("Brushed pull", "#aab0b5", 0.65, 0.32)
                lever = mat("Door latch", "#434a50", 0.54, 0.34)

                def depth(x, y):
                    # All heights are measured inward from the 756 mm return plane.
                    shoulder = 18 * bell((y - 680) / 56)
                    bolster = 43 * bell((y - 347) / 59) * bell((x - 140) / 375)
                    carrier = (
                        86
                        * ease((x - 164) / 240)
                        * ease((754 - x) / 165)
                        * ease((y - 290) / 110)
                        * ease((655 - y) / 115)
                    )
                    reveal = 9 * bell((x + 44) / 195) * bell((y - 561) / 76)
                    return 17 + shoulder + bolster + carrier + reveal

                def card(t, f):
                    x, y, _ = skin(t, f)
                    edgefactor = ease(min(f * 11, (1 - f) * 10)) * ease(
                        min(t * 17, (0.82 - t) * 15)
                    )
                    return x, y, s * (756 - depth(x, y) * edgefactor)

                patch(D, "Door_Card", lining, card, ts, vals(0, 1, 79), s > 0)

                def inner(x, y, extra=0):
                    return x, y, s * (756 - depth(x, y) - extra)

                def oval_panel(name, material, fn, outline, sections):
                    # Ruled return with a small rolled edge. Scale factors progress
                    # from the outer seal to the face of the upholstery.
                    rows = []
                    for f, h in sections:
                        row = [fn(u * f, w * f, h) for u, w in outline]
                        rows.append(row + [row[0]])
                    grid(D, "Door_" + name + "__" + suffix, material, rows, s < 0)

                def ellipse(name, material, cx, cy, dx, dy, power, fall, sections):
                    def placement(u, w, h):
                        return inner(cx + u, cy + w + fall * u, h)

                    oval_panel(name, material, placement, loop2(0, 0, dx, dy, power, 56), sections)

                # The upper insert tapers toward the latch. A second broad section
                # forms the top of the handle, leaving a continuous cut-out underneath.
                def pad_strip(name, material, stations):
                    rows = []
                    for x, y, h, e in stations:
                        rows.append(
                            [inner(x, y + h * a, e * b) for a, b in loop2(0, 0, 1, 1, 0.69, 22)]
                        )
                    sweep(
                        D,
                        "Door_" + name + "__" + suffix,
                        material,
                        [row if s < 0 else row[::-1] for row in rows],
                        22,
                    )

                pad_strip(
                    "Shoulder_pad",
                    pad,
                    [
                        (-350, 690, 5, 4),
                        (-347, 690, 15, 10),
                        (-342, 690, 22, 12),
                        (-331, 690, 29, 15),
                        (-320, 690, 33, 17),
                        (-299, 690, 36, 19),
                        (-248, 686, 37, 22),
                        (-192, 681, 34, 25),
                        (-140, 676, 31, 23),
                        (-89, 675, 27, 19),
                        (-61, 674, 21, 15),
                        (-49, 674, 15, 12),
                        (-44, 674, 9, 7),
                        (-42, 674, 3, 3),
                    ],
                )
                pad_strip(
                    "Handle_pad",
                    pad,
                    [
                        (-290, 570, 3, 7),
                        (-263, 571, 9, 13),
                        (-209, 572, 14, 18),
                        (-91, 577, 23, 24),
                        (-16, 580, 29, 28),
                        (51, 580, 34, 30),
                        (109, 576, 31, 30),
                        (156, 567, 25, 29),
                        (201, 558, 19, 29),
                        (233, 551, 13, 28),
                        (252, 547, 9, 23),
                    ],
                )
                # Small perforated grille at the top release, plus a recessed lower
                # speaker. The perforation pattern is illustrative.
                ellipse(
                    "Release_recess",
                    rubber,
                    192,
                    626,
                    54,
                    30,
                    0.63,
                    0.02,
                    [(1, -2), (0.98, 3), (0.91, 6), (0.6, 6), (0.01, 5)],
                )
                ellipse(
                    "Release",
                    lever,
                    209,
                    628,
                    29,
                    17,
                    0.59,
                    0.13,
                    [(1, 5), (0.99, 7), (0.91, 11), (0.65, 13), (0.02, 16)],
                )
                ellipse(
                    "Release_tweeter",
                    lever,
                    165,
                    626,
                    20,
                    24,
                    0.87,
                    0,
                    [(1, 4), (0.93, 9), (0.4, 10), (0.01, 10)],
                )
                tube(
                    D,
                    "Door_Release_lip__",
                    alloy,
                    [inner(x, 641 + 0.1 * (x - 210), 15) for x in vals(187, 229, 14)],
                    1.3,
                    6,
                )
                ellipse(
                    "Bass_surround",
                    edge,
                    40,
                    447,
                    126,
                    37,
                    0.82,
                    0.16,
                    [(1, 0), (0.97, 5), (0.95, 8), (0.74, 9), (0.45, 10), (0.01, 10)],
                )
                ellipse(
                    "Bass_mesh",
                    rubber,
                    40,
                    447,
                    119,
                    33,
                    0.82,
                    0.16,
                    [(1, 8), (0.94, 9), (0.82, 10), (0.61, 10.5), (0.3, 11), (0.01, 11.3)],
                )
                grille = []
                holes = []
                for cx, cy, r1, r2, step, h, fall in [
                    (165, 626, 16, 19, 3.8, 11, 0),
                    (40, 447, 110, 29, 6, 12, 0.16),
                ]:
                    for row in range(-5, 6):
                        w = row * step * 0.85
                        for col in range(-18, 19):
                            u = (col + 0.5 * (row % 2)) * step
                            if (u / r1) ** 2 + (w / r2) ** 2 >= 1:
                                continue
                            k = len(grille)
                            for i in range(6):
                                a = tau * i / 6
                                grille.append(
                                    inner(
                                        cx + u + 0.275 * step * cos(a),
                                        cy + w + u * fall + 0.275 * step * sin(a),
                                        h,
                                    )
                                )
                            holes.append(tuple(range(k, k + 6)))
                mesh(D, "Door_Speaker_perforations", dark, grille, holes)
                # Lower shelf, curved loop in brushed alloy and a tapered grip insert.
                pad_strip(
                    "Armrest",
                    lining,
                    [
                        (-131, 396, 4, 12),
                        (-103, 395, 14, 28),
                        (-35, 404, 17, 32),
                        (47, 415, 19, 38),
                        (121, 428, 20, 43),
                        (174, 441, 17, 45),
                        (201, 450, 13, 41),
                    ],
                )
                outline = [
                    (-115, 405, 17, 2, 7),
                    (-88, 404, 29, 5, 10),
                    (-35, 409, 36, 6, 12),
                    (46, 421, 40, 6.7, 13),
                    (123, 434, 44, 7, 14),
                    (160, 441, 47, 8, 15),
                    (171, 444, 47, 8, 15),
                    (183, 449, 48, 9, 16),
                    (191, 453, 49, 10, 16),
                    (206, 469, 49, 11, 16),
                    (223, 496, 45, 11, 16),
                    (238, 523, 40, 12, 16),
                    (241, 530, 37, 12, 16),
                    (242, 534, 35, 12, 16),
                    (241, 540, 32, 12, 16),
                    (238, 544, 30, 11, 15),
                    (228, 550, 29, 7, 13),
                    (195, 561, 28, 5, 12),
                    (149, 578, 25, 4, 9),
                    (118, 591, 21, 1, 5),
                ]
                sections = []
                for j, (x, y, e, w, h) in enumerate(outline):
                    pre = outline[max(0, j - 1)]
                    nxt = outline[min(len(outline) - 1, j + 1)]
                    a = atan2(nxt[1] - pre[1], nxt[0] - pre[0])
                    sections.append(
                        [
                            inner(x - u * sin(a), y + u * cos(a), e + v)
                            for u, v in loop2(0, 0, w, h, 0.66, 16)
                        ]
                    )
                sweep(D, "Door_Pull", alloy, [row if s < 0 else row[::-1] for row in sections], 16)
                # Finishing bead along the carbon sill and the cover for the folding
                # mechanism. The cover stays with the door when it rotates clear.
                tube(
                    D,
                    "Door_Card_lower_welt",
                    edge,
                    [inner(x, 333 - 20 * bell((x - 251) / 270), 4) for x in vals(-55, 554, 52)],
                    2,
                    6,
                )
                ellipse(
                    "Hinge_cover",
                    lining,
                    472,
                    439,
                    171,
                    127,
                    0.56,
                    0,
                    [
                        (1, -3),
                        (0.985, 1),
                        (0.94, 5),
                        (0.86, 7),
                        (0.72, 7),
                        (0.5, 8),
                        (0.27, 12),
                        (0.02, 13),
                    ],
                )

        lower_skirt = patch(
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

        # In profile the shallow brake ramp ends immediately ahead of
        # the rear wheel. Cut through both patches at their shared seam
        # so the lip and recessed screen remain visible from below.
        from nose import opening
        corners = [(-772, 298), (-911, 358), (-921, 356), (-926, 346),
                   (-926, 221), (-920, 212), (-914, 212), (-774, 286)]
        def moulded(k, d):
            result = []
            for i,b in enumerate(corners):
                a, c = corners[i-1], corners[(i+1) % len(corners)]
                for t in vals(0, 1, 10)[:-1]:
                    # Quadratic tangential transition at each corner.
                    p = [b[j] + .1*((1-t)**2*(a[j]-b[j]) + t*t*(c[j]-b[j])) for j in (0,1)]
                    result.append((lerp(-867, p[0], k), lerp(286,p[1], k)))
                for t in vals(.10, .90, 14)[:-1]:
                    result.append((lerp(-867,lerp(b[0],c[0],t),k),
                                   lerp(286,lerp(b[1],c[1],t),k)))
            return [recess(x,y,d(x) if callable(d) else d) for x,y in result]
        lip = moulded(1,0)
        for obj in [lower_skirt, rear_quarter]:
            opening(obj,lip,(0,2))
        def sink(x):
            return 5 + 43*clip((-x-762)/155)**1.85
        rings = [moulded(k,h) for k,h in [
            (1.11, .38),(1.045,.76),(1.01,.92),(.98, -.22),(.959,-2.7),
            (.942,lambda x: -sink(x)*.63), (.915,lambda x: -sink(x)*.91),
            (.88,lambda x:-sink(x)), (.72,lambda x:-sink(x)), (.5,lambda x:-sink(x)),
            (.18,lambda x:-sink(x)), (.001,lambda x:-sink(x))]]
        grid(B,"Rear_Brake_Vent",paint,[r+[r[0]] for r in rings],s<0)
        # Recessed mouth with separate vertical wall and slim stone guard.
        def mouth(u,v):
            x=-917+u*7
            y=284+v*(50-5*u)
            base=recess(x,y,0)
            return x,y,base[2]-s*(9+u*36)
        patch(B,"Brake_Duct_Opening",dark,mouth,vals(0,1,10),vals(-1,1,24))
        for j in range(10):
            line(B,"Rear_Brake_Fins__",edge,
                 lambda u: Vector(mouth(u,-.86+j*.19))+Vector((.85,0,1.0*s)),vals(.12,.95,6),.84)
        line(B, "Sill_Highlight", edge, lambda x: recess(x, 172, 2), vals(-926, 614, 74), 1.7)

        # Continuous radius along the lower edge instead of a flat slab.
        def rail(x, t):
            z = 939 + 52 * ease((-x - 222) / 716) + 45 * ease((x - 393) / 425)
            return (
                x,
                135 + 31 * copysign(abs(sin(t)) ** 0.61, sin(t)) + 15 * bell((x+627)/179) * max(0, sin(t)),
                s * (z - 104 + 104 * copysign(abs(cos(t)) ** 0.65, cos(t))),
            )

        patch(B, "Side_Splitter", mat("Carbon_twill_rocker", "#252932", .51, .245), rail, vals(-1000, 920, 81), vals(0, tau, 22))
        line(B, "Sill_Edge", edge, lambda x: rail(x, -0.48), vals(-1000, 920, 81), 3)
        # Rounded carbon side fence, tucked against the leading edge of the sill.
        for j in (0, 1):

            def fence(x, t):
                y = 143 + 312 * ease((x - 476) / 242) - 30 * ease((x - 875) / 30)
                z = 943 + 36 * ease((x - 484) / 210) + 3 * sin(t * pi) - 7 * j
                return x, lerp(112, y, t), s * z

            patch(B, "Side_Winglet", carbon, fence, vals(430, 913, 69), vals(0, 1, 9), s < 0)
            if j == 0:
                line(B, "Side_Winglet_Bead", carbon, lambda x: fence(x, 1), vals(430, 913, 69), 4)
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
    sill = 1279 - 678 * (1 - sqrt(1 - 0.998 * u * u)) - 143 * u**2
    # The central bay under the carbon wiper cowl projects beyond
    # the long arc at the base of the windscreen.
    sill += 54 * ease((0.245 - u) / 0.153)
    x = lerp(sill, leading, t)
    h = 1017 + 16 * (1 - u * u)
    y = lerp(717 + 27 * u * u + 35 * u**4, h, t) + 10 * sin(pi * t)
    return x, y, s * lerp(756 * u, z, t)


def roof_channel(x, z):
    # Rounded front of the through-glass, tapering to the scoop collar.
    half = 149 + 5 * ease((x + 430) / 409)
    end = max((x - 130) / 167, (-x - 1090) / 120, 0)
    return ((abs(z) / half) ** 3.4 + end**3.4) ** (1 / 3.4)


def glass_edge(k):
    # One half of the aperture, in plan. The aft edge is open at the
    # transverse roof seal. Use a single curve for the flange and glass.
    xz = [
        (-444, 149),
        (-428, 149),
        (-315, 149.8),
        (-226, 151.6),
        (-128, 153.4),
        (-39, 154),
        (44, 154),
        (106, 154),
        (130, 154),
    ]
    for j in range(1, 33):
        a = j * pi / 64
        xz.append((130 + 167 * sin(a) ** (2 / 3.4), 154 * max(0, cos(a)) ** (2 / 3.4)))
    return [(x * k, z * k) for x, z in xz]


def glass_panel():
    # The film shows the console through the roof. The opening is real
    # geometry with a painted return, an inner seal and a single tinted pane.
    glass = mat("Glazing_skylight", "#18343a", 0.28, 0.071, 0.73)

    def height(x, z):
        return (
            interp(
                [(-430, 1047), (-350, 1055), (-150, 1068), (80, 1078), (250, 1077), (300, 1073)], x
            )
            - 3.5 * (z / 150) ** 2
        )

    def outline(k, s, h, transition=0):
        points = []
        for x, z in glass_edge(k)[1:]:
            x = max(-428, x)
            skin = roof(x, z / roof_rail(x)[1], s)[1]
            points.append((x, lerp(height(x, z), skin, transition) + h, s * z))
        return points

    for s in (-1, 1):
        grid(
            R,
            "Roof_Channel_Wall",
            paint,
            [
                outline(k, s, h, q)
                for k, h, q in [
                    (1.07, -1.7, 1),
                    (1.044, 0.75, 1),
                    (1.015, 2, 1),
                    (1, 1, 1),
                    (0.988, -1, 0.86),
                    (0.982, -2, 0.54),
                    (0.978, -3, 0),
                ]
            ],
            s > 0,
        )
        grid(
            R,
            "Roof_Channel_Seal",
            edge,
            [
                outline(k, s, h)
                for k, h in [(0.985, -3), (0.981, 1.3), (0.964, 2), (0.944, 1.7), (0.94, -3)]
            ],
            s > 0,
        )
        line(
            R,
            "Roof_Channel_Frit",
            edge,
            lambda u: (-428, height(-428, u), s * u),
            vals(0, 148, 18),
            4,
        )
    rows = []
    for x, z in glass_edge(0.957)[1:]:
        # The pane meets the rear edge of the removable panel.
        if x < 0:
            x = x / 0.957
        rows.append([(x, height(x, y), y) for y in vals(-z, z, 24)])
    grid(R, "Roof_Glass", glass, rows, True)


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
    y += deck_form(x, z)
    if x < -640:
        # Taper the return smoothly into the deck and carry the shoulder
        # ridge forward beside the intake.
        y -= 19 * ease((0.558 - u) / 0.27) * ease((-x - 640) / 304) * ease((x + 1430) / 302)
        height = top(x, z / dims(x)[2], 1)[1]
        d = y - height + 2.6
        y = height - 2.6 + max(0, d) + max(0, 49 - abs(d)) ** 2 / 196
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

            panel = patch(
                p,
                "Removable_Hardtop" if p == R else "Rear_Haunch",
                body_paint("_roof") if p == R else paint,
                roofsurface,
                vals(0, 1, 88),
                vals(0, 1, 84),
                s < 0,
            )
            if p == R:
                from nose import opening

                sides = glass_edge(1)
                opening(
                    panel,
                    [(x, 0, z) for x, z in sides] + [(x, 0, -z) for x, z in sides[::-1]],
                    (0, 1),
                )
        line(R, "Hardtop_Seal", edge, lambda u: roof(-428, u, s), vals(0.267, 1, 72), 1.65)

        def window(t, f):
            a = wind(1, t, s)
            tail = -421 + 103 * (1 - sqrt(max(0, 1 - (1 - t) ** 2))) - 14 * sin(pi * t)
            x = lerp(a[0], tail, f)
            rail, width = roof_rail(lerp(250, -421, f))
            h = lerp(lerp(779, 834, f) - 10 * sin(f * pi), rail, t) + 10 * sin(t * pi) * (1 - f)
            return (
                x,
                h,
                s * (lerp(756, width, t) + 18 * sin(t * pi) * f + 15 * sin(pi * f) * (1 - t)),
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
            pos = Vector(
                (lerp(a.x, b.x, t), lerp(a.y, b.y, t) + 4 * sin(t * pi), lerp(a.z, b.z, v))
            )
            # The outer return dives under the deck at the end of the
            # buttress. Its blended edge stays clear of the shoulder ducts.
            pos.y -= 36 * ease((-x - 854) / 280) * sin(t * pi) + 16 * ease((-x - 1080) / 274)
            return pos

        patch(
            A,
            "Sail_Panel",
            paint,
            sail,
            vals(-1560, -428, 62),
            [2 * t - t * t for t in vals(0, 1, 29)],
            s > 0,
        )

        # In profile the two quick releases share a shallow capsule,
        # centred about 906 mm above the floor. Trace it on the ACTUAL
        # rail and buttress rather than drawing an oval in parameter space.
        def catch(x, y, h):
            def surface(u):
                if u < 0:
                    return Vector(roof(x, 1 + u * 0.36, s))
                # Undo the longitudinal shear of the lower rail.
                a = x
                for _ in range(7):
                    q = Vector(sail(a, u))
                    a += x - q.x
                return q
            lo, hi = -0.75, 0.94
            for _ in range(14):
                mid = (lo + hi) / 2
                if surface(mid).y > y:
                    lo = mid
                else:
                    hi = mid
            q = surface((lo + hi) / 2)
            return q + Vector((0, 0.64 * h, s * 0.77 * h))

        def recess(x, y, h):
            return catch(x, y + 0.075 * (x + 656), h)

        inset(
            A,
            "Quick_Release",
            carbon,
            loop2(-656, 906, 109, 41, 0.74, 72),
            recess,
            3.1,
            1.65,
            edge,
        )
        for x in [-705, -607]:
            pos = recess(x, 906, 4)
            normal = (recess(x + 2, 906, 4) - pos).cross(recess(x, 908, 4) - pos).normalized() * s
            cyl(A, "Roof_Latch__pad", edge, pos - 3 * normal, pos + normal, 18, 30)
            torus(A, "Fastener", chrome, pos + 1.3 * normal, 16, 1.55, normal, 32, 8)
            ux = normal.orthogonal().normalized()
            uz = ux.cross(normal)
            for a in vals(0, tau, 12)[:-1]:
                pin = pos + 15.8 * (ux * cos(a) + uz * sin(a))
                cyl(A, "Roof_Latch__stud", light, pin, pin + 3 * normal, 2.1, 8)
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
                [corner(1, t), top(corner(1, t).x, 0.833, s, -11), (corner(1, t).x, 686, s * 726)]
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

        # Narrow, rear-swept stalk and asymmetric shell. The tapered
        # outboard tip trails the inner portion of the mirror by 110 mm.
        # Drape the mirror foot on the shoulder and centre its pivot
        # on the inclined joint between the fixed shoe and folding stalk.
        def mount(x, z):
            a, b = 0.775, 0.999
            for _ in range(13):
                mid = 0.5 * (a + b)
                if top(x, mid, 1)[2] < z:
                    a = mid
                else:
                    b = mid
            return top(x, mid, 1)[1]

        for name, m, rings in [
            ("Door_Mirror_Flange", edge, [(1, -2), (1, 1.5), (0.966, 3.8)]),
            ("Door_Mirror_Shoe", paint, [(0.976, 2), (0.935, 6), (0.795, 11), (0.72, 16)]),
            ("Door_Mirror_Bearing", carbon, [(0.72, 15), (0.72, 19)]),
        ]:
            rows = []
            for size, height in rings:
                row = []
                for x, z in loop2(472, 831, 66 * size, 36 * size, 0.84, 44):
                    y = lerp(mount(x, z), 744, ease(height / 14))
                    row.append((x, y + height, s * z))
                rows.append(row)
            sweep(D, name, m, rows, 44)
        # The mirror rises almost vertically from the swivel then runs
        # level under the pod. The front and profile views constrain
        # opposite edges of the same swept housing.
        sections = [
            (823, 472, 761, 39, 6), (829, 472, 773, 41, 15),
            (835, 471, 791, 40, 17), (842, 465, 809, 37, 13),
            (853, 458, 818, 35, 10), (873, 441, 824, 31, 7),
            (904, 418, 827, 29, 6), (932, 397, 830, 26, 6),
            (955, 381, 832, 27, 8), (976, 375, 836, 29, 11),
            (995, 371, 842, 31, 16), (1012, 367, 850, 32, 18),
        ]
        sweep(
            D, "Mirror_Stalk", paint,
            [[(x + dx, y + dy, s * z) for dx, dy in loop2(0, 0, w, h, 0.82, 32)]
             for z, x, y, w, h in sections], 32,
        )

        def mirror(t, a):
            # Lower outboard tip and convex upper shoulder. The inner
            # leading corner sits above the narrow return of the stalk.
            ux = cos(t)
            extent = sin(t) ** 0.76
            lateral = copysign(abs(cos(a)) ** 0.82, cos(a)) * extent
            vertical = copysign(abs(sin(a)) ** 0.78, sin(a)) * extent
            return (
                370 - 48 * lateral + 80 * ux - 19 * vertical,
                892 + 57 * vertical - 15 * lateral - 15 * ux - 6 * lateral**2,
                s * (1026 + 80 * lateral - 6 * vertical + 3 * ux),
            )

        patch(D, "Mirror_Housing", paint, mirror, vals(0.001, 2.25, 44), vals(0, tau, 64), s > 0)

        def silvering(a, t, recess=0):
            centre = Vector((319, 899, s * 1024))
            q = centre.lerp(Vector(mirror(2.25, a)), t)
            return q + Vector((recess - 1.8 * (1 - t*t), 0, 0))

        # Rolled black glazing channel. Leave an actual reveal around the
        # reflective face and keep the whole cap on its folding pivot.
        grid(D, "Mirror_Seal", edge, [
            [silvering(a, t, d) for a in vals(0, tau, 64)]
            for t, d in ((1.02, 2), (1.01, -1), (0.98, -2.6), (0.93, -2.5), (0.91, 1.8), (0.86, 5))
        ])
        grid(D, "Mirror_Reflector", chrome, [
            [silvering(a, t, 1) for a in vals(0, tau, 64)]
            for t in vals(0.001, 0.92, 12)
        ])
        # Smoked oval repeater flush to the outside of each pod.
        def repeater(t, a, d):
            q = Vector(mirror(t, a))
            q.z += s * d
            return q

        inset(D, "Mirror_Indicator", edge, loop2(1.53, -0.035, 0.213, 0.102, 0.88, 40),
              repeater, 1.6, 0.86, metal)
        inset(D, "Mirror_Repeat_Lens", dark, loop2(1.53, -0.035, 0.17, 0.078, 0.92, 40),
              repeater, 2.25)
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
        [(1334, 722, 0), (1276, 750, 0), (1187, 799, 0), (909, 913, 0)],
        [44, 37, 15, 6],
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

    # The roof glass sits in a return ahead of the raised intake.
    def bed(x, z, h=0):
        width = roof(x, 1, 1)[2]
        return (x, max(roof(x, abs(z) / width, 1)[1], top(x, abs(z) / dims(x)[2], 1)[1]) + h, z)

    glass_panel()
    feed = mat("Carbon inlet roof scoop", "#292d34", 0.41, 0.225)

    def scoop(x, t, s):
        k = clip((-x - 366) / 810)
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
                (-366, 1157),
            ],
            x,
        )
        depth = 37 + 33 * ease(k / 0.57) + 16 * k
        return (
            x,
            h - depth + depth * copysign(abs(cos(t)) ** 0.63, cos(t)),
            s * (138 - 6 * ease(k)) * abs(sin(t)) ** 0.53,
        )

    for s in (-1, 1):
        patch(
            A,
            "Roof_Scoop",
            feed,
            lambda x, t: scoop(x, t, s),
            vals(-1176, -366, 78),
            vals(0, pi, 28),
            s < 0,
        )
        grid(
            A,
            "Roof_Scoop_Return",
            feed,
            [[scoop(-1176, t, s), (-1176, 770, 0)] for t in vals(0, pi, 28)],
        )
        line(A, "Scoop_Lip", red, lambda t: scoop(-366, t, s), vals(0, pi, 34), 3)
        # Inlet has a rolled mouth with a tapered carbon inner wall.
        patch(
            A,
            "Roof_Scoop_Throat",
            mat("Intake_throat", "#08090b", 0.45, 0.49),
            lambda t, d: (
                -366 - 62 * d,
                1119 + (scoop(-366, t, s)[1] - 1119) * (1 - 0.13 * d) - 9 * d,
                scoop(-366, t, s)[2] * (1 - 0.036 * d),
            ),
            vals(0, pi, 30),
            vals(0, 1, 8),
            s > 0,
        )
        for z in [s * 55]:
            box(A, "Roof_Scoop_Divider", edge, (-396, 1113, z), (57, 65, 3.8), 1.6)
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
    inlet_fibre()
    for sign in (-1, 1):
        # Rounded apertures follow the curved return in both axes.
        # They are slightly inset from the narrow spine at the wiper root.
        def outlet(a, b, d=0):
            u = 0.249 + a * 0.162
            x = radiator_station(u) - 46 + b * 41 + 2.4 * a
            return top(x, u, sign, d)

        loop = loop2(0, 0, 1, 1, 0.61, 100)

        def contour(k, d):
            return [outlet(a * k, b * k, d) for a, b in loop + [loop[0]]]

        grid(
            F,
            "Radiator_Exit",
            dark,
            [
                contour(k, d)
                for k, d in [
                    (0.001, 2.7),
                    (0.18, 2.7),
                    (0.34, 2.7),
                    (0.52, 2.7),
                    (0.70, 2.7),
                    (0.82, 2.7),
                    (0.94, 2.7),
                    (0.98, 2.7),
                    (1, 1.1),
                ]
            ],
            sign < 0,
        )
        tube(F, "Radiator_Exit_Seal__", carbon, contour(0.994, 2.8)[:-1], 1.7, 6, True)
        for t in range(31):
            a = (t - 15) / 15.4
            span = 0.98 * (1 - abs(a) ** (2 / 0.48)) ** (0.48 / 2)
            line(
                F,
                "Radiator_Screen__",
                carbon,
                lambda b: outlet(a, b, 3.8),
                vals(-span, span, 13),
                0.86,
            )
        for t in range(9):
            b = (t - 4) / 4.5
            span = 0.975 * (1 - abs(b) ** (2 / 0.48)) ** (0.48 / 2)
            line(
                F,
                "Radiator_Screen__",
                edge,
                lambda a: outlet(a, b, 3.84),
                vals(-span, span, 23),
                0.63,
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
