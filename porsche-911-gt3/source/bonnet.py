"""Shared shut lines, bonnet crown, pressed channels and lid fittings."""
import numpy as np
from scipy.interpolate import CubicSpline
from surface import LID, HOOD, Z, chord, previous, vec, unit, ease, triangulate, normal_uv

# The two long curves define the whole lid. The section between them
# follows the 992.2 Turbo S lid's even quartic, refitted to the positions
# of the GT3 shut lines, crest and scuttle. The lamps sit above the sides.
width = CubicSpline(
    [880, 980, 1040, 1150, 1300, 1450, 1600, 1750, 1900, 2010, 2080, 2140],
    [698, 686, 670.9, 641.3, 603.3, 565.1, 524.7, 481.3, 435.6, 402.5, 379.2, 358.0],
)
stations = [
    680,
    830,
    950,
    1040,
    1150,
    1250,
    1350,
    1450,
    1550,
    1650,
    1750,
    1850,
    1950,
    2040,
    2090,
    2145,
    2180,
]
centre = CubicSpline(
    stations,
    [
        881.0,
        873.0,
        864.3,
        858.6,
        849.8,
        838.1,
        823.3,
        804.0,
        779.6,
        749.8,
        715.4,
        675.7,
        630.6,
        586.2,
        560.5,
        532.0,
        513.8,
    ],
)
crest = CubicSpline(
    stations,
    [
        855.0,
        851.0,
        847.5,
        844.16,
        838.6,
        829.6,
        816.4,
        797.5,
        772.6,
        741.3,
        703.8,
        660.5,
        612.6,
        564.8,
        536.6,
        504.7,
        484.0,
    ],
)


def leading(y):
    return 2145.0 - 0.00029 * y**2 - 5.3e-10 * y**4


def walls(v):
    # A finite radius where the diagonal crease meets the end of the vent.
    inner = 110.5 + 0.028 * v
    outer = 365.0 - 0.19 * v + 0.22 * (v + np.sqrt(v * v + 17.0**2))
    return inner, outer


def height(x, y):
    # The common section preserves the sign of the curvature all the way
    # across each half. There are no separate fitted patches down the lid.
    a = abs(y)
    r = a / width(x)
    w = r**2 * (0.76 + 0.24 * r**2)
    z = centre(x) + (crest(x) - centre(x)) * w
    # Recess at the base of the windscreen, between two tapered folds.
    edge = 143.0 - 0.039 * (x - 1040.0)
    z -= 7.4 * ease(x, 1580, 989) * (0.5 + 0.5 * np.tanh((edge - a) / 8.0))
    # Each outlet cuts into its own drawn-in ramp. The outer wall runs
    # on the same diagonal as the corresponding side shut line.
    u = a - 112
    rear = 2010.0 - 0.117 * u - 0.00024 * u * u
    v = rear - x
    t = ease(v, 248.0, -10.0)
    dz = (24.5 + 3.0 * r * r) * t * (0.10 + 0.90 * ease(v, -86.0, 2.0)) * ease(v, -112.0, -75.0)
    inner, outer = walls(v)
    roll = 5.1 + 0.012 * np.maximum(v, 0)
    # The outer return is shallower and trails off before the inner one.
    outer_roll = roll + 3.0 + 9.0 * ease(v, 0.0, 160.0)
    z -= dz * 0.25 * (1 + np.tanh((a - inner) / roll)) * (1 + np.tanh((outer - a) / outer_roll))
    # Retain the original hinge height and the end under the wipers.
    d = ease(x, 814, 1026) * ease(a, 717, 635) + ease(x, 1000, 1040) * ease(a, 635, 717)
    return z + (previous["top"](x, y) - z) * (1.0 - d)


def top(x, y):
    return vec(x, y, height(x, y))


def lid_normal(x, y):
    return normal_uv(top, x, y, 0.15)


def side(x):
    return top(x, width(x))


def mouth(c=0):
    # Plan shape of the die-cut opening. Dimension along Y is measured
    # between the outer lip on the fender side and the center channel.
    p = previous["rounded"](76 - 2 * c, 253 - 2 * c, 15 - c, 10)
    r = []
    for a, b in zip(p, np.roll(p, -1, axis=0)):
        r.extend(np.linspace(a, b, int(np.ceil(np.linalg.norm(a - b) / 5)), endpoint=False))
    u, v = np.array(r).T
    y = v + 239.0 + (7.0 * u / 38.0) * (v / 126.5)
    x = 2048.0 + u - 0.112 * (y - 115) - 0.000226 * (y - 115) ** 2
    return np.c_[x, y]


def lid_edge(car):
    v, n, f, m = car.get(HOOD)
    old = previous["outer"](v, f)
    old = np.roll(old, -np.argmax(old[:, 0]), axis=0)
    a = old[old[:, 0] < chord, :2]
    # The original loop runs clockwise in plan, from the right rear
    # corner toward the left at the windshield.
    assert a[0, 1] < 0 < a[-1, 1]
    x = np.linspace(chord, 2077.0, 135)
    b = np.c_[x, width(x)]
    y = np.linspace(366.0, 0.0, 56)
    c = np.c_[leading(y), y]
    s = np.linspace(0, 1, 7)[1:-1, None]
    r = (1 - s) ** 2 * b[-1] + 2 * s * (1 - s) * np.array([2089.0, 375]) + s * s * c[0]
    h = np.vstack((b, r, c))
    return np.vstack([a, h, h[-2::-1] * [1, -1]])


def shift_details(car):
    # Project the stripe, crest and mesh screens onto the revised crown.
    # Nesting of the front lid under the body pivot is retained in Car.part.
    for name in car.nodes:
        if car.parents.get(car.lookup[name]) != LID:
            continue
        badge = name.startswith("GT3_Porsche_Nose_Crest_")
        trim = name.startswith("GT3_Weissach_CenterStripe_Weissach_Carbon_")
        mesh = name == "GT3_Hood_Nostril_Wheel_Satin_Blac"
        ribs = name in ("GT3_Front_Lid_Ribs", "GT3_Front_Lid_Catch")
        if not (badge or trim or mesh or ribs):
            continue
        v, n, f, mat = car.get(name)
        x, y, z = v.T
        base = previous["top"](x, y)
        d = z - base
        if trim:
            x = x + 27 * ease(x, 1340, 2087)
            y = y * (1 - 0.118 * ease(x, 1660, 1980))
            d = d * 0.61 + 0.18
        if badge:
            x = x + 23
            d = 1.28 + 0.57 * d
        if mesh:
            r = abs(y)
            u = x - 2003 + (r - 244) * 0.158
            r = 240 + (r - 244) * 1.13
            y = r * np.sign(y)
            x = 2048 + u * 1.41 - 0.112 * (r - 115) - 0.000226 * (r - 115) ** 2
            d = d - 2.0
        if ribs and "Catch" in name:
            # The latch still meets its fixed receiver on the tub.
            d -= np.minimum(19.0, (height(x, y) - base) * ease(d, -7, -26))
        p = top(x, y) + d[:, None] * Z
        if trim or badge:
            w = ease(abs(n[:, 2]), 0.3, 0.75)[:, None]
            N = unit(n * (1 - w) + lid_normal(x, y) * np.sign(n[:, 2:]) * w)
        else:
            N = n
        car.use(name)
        car.layer(mat, p, f, N)


def surround(car, outline):
    # The tub, flange and rubber stay on the body when the lid swings up.
    # Refair the outer part of the surround, retaining the attachment to
    # the storage compartment at the inner edge.
    name = "GT3_Frunk_Aero_Matte_Black"
    v, n, f, m = car.get(name)
    x, y, z = v.T
    a = np.abs(y)
    q = ease(a, 386.0, width(x) - 11.0) * ease(x, 948.0, 1100.0) * ease(x, 1940.0, 1830.0)
    h = height(x, width(x)) - 26.0
    p = v + Z * (q * (h - z))[:, None]
    car.use(name)
    car.layer(m, p, f)

    name = "GT3_Frunk_Tire_Rubber"
    rubber = car.get(name)[3]
    car.use(name)
    tangent = unit(np.roll(outline, -1, axis=0) - np.roll(outline, 1, axis=0))
    inward = tangent[:, [1, 0]] * [1, -1]
    # The tight corners have a smaller horizontal flange width.
    r = 1.0 - 0.5 * ease(outline[:, 0], 2040.0, 2090.0) * ease(abs(outline[:, 1]), 310.0, 366.0)

    def seat(u, d):
        a = outline + inward * (u * r)[:, None]
        return top(*a.T) - d * Z

    profiles = [
        (5.0, 19.0),
        (5.1, 16.0),
        (6.6, 12.5),
        (9.0, 11.1),
        (12.0, 10.4),
        (15.0, 11.2),
        (16.9, 13.7),
        (17.3, 17.0),
        (16.0, 21.0),
        (11.0, 23.0),
        (5.0, 19.0),
    ]
    car.grid(rubber, [seat(u, d) for u, d in profiles], loop=True)
    car.grid(
        m,
        [
            seat(u, d)
            for u, d in [
                (-2.0, 31.0),
                (1.0, 23.0),
                (6.0, 19.0),
                (14.0, 19.0),
                (21.0, 24.0),
                (23.0, 42.0),
                (23.0, 69.0),
            ]
        ],
        loop=True,
    )


def bonnet(car):
    B = lid_edge(car)
    R = mouth()
    holes = [R, R * [1, -1]]
    # Extra stations capture the narrow formed crease alongside an outlet.
    v, d = np.meshgrid(np.arange(-95.0, 260.0, 4.25), np.arange(-19.5, 20.0, 1.5))
    y = np.hstack(walls(v)) + np.hstack([d, d])
    v = np.hstack([v, v])
    u = y - 112
    x = 2010.0 - 0.117 * u - 0.00024 * u * u - v
    x2, y2 = np.meshgrid(np.arange(985.0, 1560.0, 6.0), np.arange(100.0, 170.0, 2.5))
    more = np.vstack([np.c_[x.ravel(), y.ravel()], np.c_[x2.ravel(), y2.ravel()]])
    q, f, rings = triangulate(B, holes, 7.0, [more, more * [1, -1]])
    x, y = q.T
    N = lid_normal(x, y)
    v = top(x, y)
    B = rings[0]
    tangent = unit(np.roll(B, -1, axis=0) - np.roll(B, 1, axis=0))
    out = tangent[:, [1, 0]] * [-1, 1]  # clockwise viewed from above

    def rim(rad, h):
        return top(*(B + out * rad).T) + h * Z

    car.use(HOOD)
    car.layer(car.paint, v, f, N)
    car.grid(
        car.paint,
        [rim(r, h) for r, h in [(0, 0), (0.55, -0.24), (0.89, -1.2), (0.48, -4), (-1.0, -10.2)]],
        loop=True,
    )
    car.use("GT3_Front_Lid_Inner")
    car.layer(car.black, v - Z * 10.0, f, -N, flip=True)
    car.use("GT3_Hood_Nostril_Black_Duct")
    car.grid(
        car.seal,
        [rim(r, h) for r, h in [(-0.6, -4), (0.85, -2.3), (2.3, -1.8), (4.1, -2.4), (6.0, -7.0)]],
        loop=True,
    )
    for sign, ring in zip((1, -1), rings[1:]):
        name = "GT3_GT3_Hood_Outlet_Liner_" + str(sign) + "_Aero_Matte_Black"
        tangent = unit(np.roll(ring, -1, axis=0) - np.roll(ring, 1, axis=0))
        inward = tangent[:, [1, 0]] * [-1, 1] * sign
        # Always use the local normal pointing into the mouth.
        if np.sum((ring.mean(0) - ring) * inward) < 0:
            inward = -inward
        car.use(name)
        car.grid(
            car.black,
            [
                top(*(ring + inward * r).T) + h * Z
                for r, h in [
                    (-0.4, -1.2),
                    (0.0, 0),
                    (0.75, -0.3),
                    (1.6, -1.5),
                    (2.25, -3.6),
                    (3.1, -17.5),
                    (5.5, -21.0),
                ]
            ],
            loop=True,
            flip=sign == 1,
        )
    shift_details(car)
    surround(car, B)
