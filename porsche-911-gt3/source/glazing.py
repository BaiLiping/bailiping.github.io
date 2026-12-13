"""Fair the rear screen and fixed lights into their matching openings.

Glazing is a pair of opposed optical faces with real edge thickness. The
window reveal and the two lips of each gasket follow the trimmed glass.
"""
import numpy as np
from scipy.interpolate import CubicHermiteSpline, CubicSpline
from surface import unit, vec, X, Y, ease, triangulate
from quarters import rear_side, reveal, arc
from tail_curves import clip

SCREEN = "GT3_Glass_RearFastback_"
FIXED = "GT3_Glass_Quarter_"
POST = "GT3_BPillar_Trim_Aero_Matte_Black"
LINING = "GT3_Body_Shell_Interior_RaceTex"


_center = CubicHermiteSpline([-1660.0, -909.0], [972.0, 1198.7], [0.294, 0.255])
_crown = CubicSpline(
    [0.0, 0.21, 0.55, 0.79, 1.0, 1.10],
    [55.7, 48.75, 43.72, 39.6, 27.75, 21.0],
    bc_type=((1, -42.0), (1, -62.0)),
)


def glass_edge(y):
    return -909.0 - 26.4 * (np.asarray(y) / 468.1) ** 3.0


def _screen_z(x, y):
    # Define camber at constant abscissa. Interpolating from edge to edge
    # directly would carry the corner radius into the middle of the pane.
    t = (-935.4 - x) / 667.6
    a = 19.0 + 10.0 * t - 7.0 * t * t
    r = (y / 500.0) ** 2
    return _center(x) - (a + (_crown(t) - a) * r) * r


def screen(x, y):
    a = 0.05
    dzdx = (_screen_z(x + a, y) - _screen_z(x - a, y)) / (2 * a)
    dzdy = (_screen_z(x, y + a) - _screen_z(x, y - a)) / (2 * a)
    return vec(x, y, _screen_z(x, y)), unit(vec(-dzdx, -dzdy, 1.0))


def _plate(car, mat, p, n, f, depth, mirror=True):
    car.layer(mat, p, f, n, mirror=mirror)
    car.layer(mat, p - depth * n, f, -n, flip=True, mirror=mirror)


def backlight(car):
    # Match the upper and lower bows to their individual mating faces.
    u = arc(60)
    front = vec(glass_edge(u * 468.1), u * 468.1)
    side = rear_side(np.r_[np.linspace(0, 0.1, 18)[:-1], np.linspace(0.1, 1, 86)])[:, :2]
    base = vec(-1660.0 + 57.0 * u**2.65, 491.5 * u)
    center = np.linspace(base[0], front[0], 85)
    rim = np.vstack([front[:-1], side[:-1], base[:0:-1], center[:-1]])
    v, f, _ = triangulate(rim, [], 10.3)
    p, n = screen(*v.T)
    name = SCREEN + "Rear_Window_Smok"
    m = car.get(name)[-1]
    car.use(name)
    _plate(car, m, p, n, f, 4.7)
    car.use(SCREEN + "Aero_Matte_Black")
    border = np.vstack([front[:-1], side[:-1], base[::-1]])
    u = unit(np.gradient(border, axis=0))
    w = np.c_[-u[:, 1], u[:, 0]]
    w[[0, -1], 1] = 0.0
    p, n = screen(*border.T)
    car.grid(car.seal, [p, p - 5.8 * n, p - 14.0 * n], mirror=True, flip=True)
    # A thin front gasket and a wider ceramic masking band inside the pane.
    rows = []
    for d, h in [
        (-4.3, -4.2),
        (-2.2, -0.25),
        (-1.5, 0.85),
        (0.6, 1.4),
        (2.8, 1.0),
        (4.0, 0.23),
        (5.0, -0.47),
        (7.0, -4.9),
    ]:
        a, b = screen(*(border + w * d).T)
        rows.append(a + h * b)
    car.grid(car.black, rows, mirror=True)
    rows = []
    for d in [0.0, 6.0, 13.0]:
        a, b = screen(*(border + w * d).T)
        rows.append(a - 4.85 * b)
    car.grid(car.seal, rows, mirror=True)
    # Opaque ceramic apron between the demister and the engine cover. Its
    # arch rises above the central stop lamp and dies away at the uprights.
    x, y = base.T
    width = 14.0 + 55.0 * (1.0 - (y / 491.5) ** 2)
    rows = []
    for t in (0.0, 0.3, 0.7, 1.0):
        a, b = screen(x + t * width, y)
        rows.append(a - 4.9 * b)
    car.grid(car.seal, rows, mirror=True, flip=True)
    # Copper traces lie just inside the outer lamination. Terminate before
    # the gasket so the ends of the curves remain visible through the screen.
    trace = car.coat("Backlight_Heater", [0.107, 0.097, 0.083], 0.20, 0.53)
    for t in np.linspace(0.075, 0.886, 14):
        limit = rear_side(t)[1] - 21.0
        y = np.linspace(-limit, limit, 114)
        x = (-909.0 - 26.4 * (y / 468.1) ** 2) * (1.0 - t) + (-1660.0 + 57.0 * (y / 491.5) ** 2) * t
        lines = []
        for d in [-0.24, 0.24]:
            a, b = screen(x + d, y)
            lines.append(a - 2.9 * b)
        car.grid(trace, lines, flip=True)


# The B-pillar edge already mates to the door glass. Fit a low-order bow
# across the panel, leaving the trailing radius entirely in the trim curve.
def _quarter_base(z):
    r = (z - 889.0) / 289.0
    return 728.3 - 103.0 * r + 32.0 * r * r - 71.5 * r**7


def _terms(x, z):
    a = (-x - 562.8 - 0.19 * (z - 889.0)) / 620.0
    b = (z - 889.0) / 289.0
    return np.stack(np.broadcast_arrays(a, a * a, a * b, a * a * b, a * b * b, a**3), axis=-1)


def _coefficients():
    p = reveal(np.linspace(0, 1, 74))
    x, y, z = p.T
    b = _terms(x, z)
    return np.linalg.lstsq(
        np.vstack([b, 0.056 * np.eye(6)]),
        np.r_[y - _quarter_base(z), 0.056 * np.array([-42.0, -49.0, -20.0, -3.0, -4.0, -5.0])],
        rcond=None,
    )[0]


_FIXED = _coefficients()


def _qy(x, z):
    return _quarter_base(z) + _terms(x, z) @ _FIXED


def pane(x, z):
    dz = (_qy(x, z + 0.05) - _qy(x, z - 0.05)) * 10.0
    dx = (_qy(x + 0.05, z) - _qy(x - 0.05, z)) * 10.0
    return vec(x, _qy(x, z), z), unit(vec(-dx, 1.0, -dz))


def _line():
    # The gasket laps onto the body at the base, as it does on the roof.
    lo = np.array(
        [
            [-561.0, 888.6],
            [-602.0, 890.7],
            [-656.0, 892.1],
            [-774.0, 897.4],
            [-849.0, 901.4],
            [-926.0, 906.9],
            [-1010.0, 915.2],
            [-1110.0, 927.2],
            [-1160.0, 934.4],
            [-1190.0, 943.0],
            [-1204.0, 954.0],
            [-1210.7, 970.0],
            [-1205.0, 983.0],
            [-1187.0, 1000.0],
            [-1156.0, 1018.0],
            [-1096.0, 1042.0],
            [-990.0, 1080.0],
            [-860.0, 1119.0],
            [-748.0, 1149.0],
            [-676.0, 1167.0],
            [-616.0, 1180.0],
        ]
    )
    t = np.r_[0.0, np.linalg.norm(np.diff(lo, axis=0), axis=-1).cumsum()]
    return CubicSpline(t / t[-1], lo)(arc(190))


def _quarter_frit(car, outline):
    """Opaque inner band and the bonded rear corner of the fixed pane."""
    # The window has a round clear aperture inside the tighter gasket.
    inner = np.array(
        [
            [-600.0, 915.0],
            [-728.0, 920.0],
            [-832.0, 924.0],
            [-934.0, 930.0],
            [-1044.0, 941.0],
            [-1121.0, 953.0],
            [-1157.0, 965.0],
            [-1159.0, 977.0],
            [-1133.0, 994.0],
            [-1064.0, 1021.0],
            [-960.0, 1058.0],
            [-850.0, 1092.0],
            [-732.0, 1122.0],
            [-663.0, 1137.0],
            [-644.0, 1132.0],
            [-630.0, 1082.0],
            [-615.0, 1002.0],
            [-603.0, 949.0],
            [-600.0, 915.0],
        ]
    )
    spacing = np.r_[0.0, np.linalg.norm(np.diff(inner, axis=0), axis=1).cumsum()]
    window = CubicSpline(spacing / spacing[-1], inner, bc_type="periodic")(arc(163)[:-1])
    v, f, _ = triangulate(outline, [window], 7.8)
    p, n = pane(*v.T)
    car.layer(car.seal, p - 4.9 * n, f, flip=True, mirror=True)


def _upper_channel(car):
    """Seat the frameless door glass in the rubber channel behind the rail."""
    from flanks_glass import reshape

    points = np.array(
        [
            [-594.0, 593.5, 1180.5],
            [-538.0, 596.1, 1187.9],
            [-483.0, 596.4, 1193.5],
            [-427.0, 594.0, 1197.9],
            [-372.0, 593.9, 1201.1],
            [-316.0, 595.1, 1203.7],
            [-261.0, 595.8, 1205.9],
            [-205.0, 596.1, 1207.0],
            [-150.0, 596.6, 1205.9],
            [-95.0, 598.6, 1202.1],
            [-39.0, 600.8, 1196.5],
            [16.0, 607.9, 1184.4],
            [72.0, 619.3, 1165.0],
            [127.0, 627.7, 1142.9],
            [183.0, 638.3, 1116.5],
            [238.0, 651.2, 1086.6],
            [294.0, 668.8, 1052.4],
            [349.0, 685.0, 1016.5],
            [405.0, 699.2, 979.8],
            [460.0, 714.1, 942.0],
            [515.0, 729.8, 904.8],
            [572.0, 744.4, 866.9],
        ]
    )
    x = np.linspace(-608.0, 558.0, 174)
    y, z = CubicSpline(points[:, 0], points[:, 1:], bc_type="natural")(x).T
    # Channel depth follows the corner underneath the A pillar and tapers
    # towards the mirror sail. The outer lip stays with the fixed body.
    width = (29.0 + 11.0 * ease(x, 44.0, 221.0)) * (1.0 - 0.85 * ease(x, 485.0, 560.0))
    slope = 0.80 - 0.32 * ease(x, -67.0, 315.0)
    rows = []
    for d, w in [
        (-0.22, -7.0),
        (-0.15, -3.0),
        (-0.04, -3.0),
        (0.20, -7.0),
        (0.22, -9.0),
        (0.55, -11.5),
        (0.86, -12.5),
        (0.97, -14.5),
        (1.0, -17.0),
        (1.0, -24.0),
        (0.9, -29.0),
        (0.0, -28.0),
        (-0.22, -7.0),
    ]:
        q = vec(x, y + w + width * slope * d, z - width * d)
        rows.append(reshape(q, np.tile(Y, (len(q), 1)))[0])
    inset = ease(-x, 113.0, 389.0) * (1.0 - ease(-x, 590.0, 706.0))
    car.grid(car.black, np.asarray(rows) - 4.2 * inset[:, None] * Y, mirror=True)


def fixed(car):
    border = _line()
    # Tangential coordinates in the side elevation, with the bottom and
    # top edges carried just under the existing black B-pillar applique.
    trim = unit(np.gradient(border, axis=0))
    w = np.c_[trim[:, 1], -trim[:, 0]]
    w[:4] = [-0.19, 1.0]
    w[-4:] = [0.19, -1.0]
    end = np.linspace(border[-1], border[0], 40)
    v, f, _ = triangulate(np.vstack([border[:-1], end[:-1]]), [], 8.0)
    p, n = pane(*v.T)
    name = FIXED + "Fixed_Quarter_Gl"
    mat = car.get(name)[-1]
    car.use(name)
    _plate(car, mat, p, n, f[:, ::-1], 4.0)
    car.use(FIXED + "Aero_Matte_Black")
    _quarter_frit(car, np.vstack([border[:-1], end[:-1]]))
    p, n = pane(*end.T)
    car.grid(car.black, [p + n, p - 10.0 * n, p - 14.0 * n - X * 5.0], mirror=True)
    p, n = pane(*border.T)
    # Both lips follow the actual outer radius, including the rounded tip.
    rows = []
    width = 17.0 + 3.6 * ease(border[:, 1], 918, 985) - 3.0 * ease(-border[:, 0], 1150.0, 1210.0)
    for d, h in [
        (-0.16, -5.0),
        (-0.046, 1.1),
        (0.0, 2.05),
        (0.13, 2.4),
        (0.42, 2.65),
        (0.70, 2.4),
        (0.835, 1.9),
        (0.945, 1.13),
        (1.0, 0.28),
        (1.04, -0.83),
    ]:
        a, b = pane(*(border + w * (d * width[:, None])).T)
        # Rolled base follows the return of the blue shoulder beneath it.
        ledge = ease(-border[:, 0], 577.0, 791.0) * (1.0 - ease(-border[:, 0], 878.0, 1096.0))
        ledge *= 1.0 - ease(border[:, 1], 934.0, 1006.0)
        rows.append(a + h * b + (15.0 * (1.0 - ease(d, 0.0, 0.78)) * ledge)[:, None] * Y)
    car.grid(car.black, rows, mirror=True)
    car.grid(car.seal, [rows[0], p - 13 * n, p - 29 * n], mirror=True)
    a, b = pane(*(border + w * (1.3 * width[:, None])).T)
    car.grid(car.seal, [p - 5.0 * n, a - 5.0 * b], mirror=True)
    car.grid(car.mats["Gloss_Black_Trim"], [rows[4] + 0.08 * n, rows[5] + 0.08 * n], mirror=True)
    # The ceramic black strip hides the painted B-pillar underneath the
    # bonded light. Its fine outer reveal joins both the upper and lower seals.
    z = np.linspace(892.5, 1175.0, 54)
    a = -561.0 - 0.1919 * (z - 889.0)
    a -= 0.8 * np.sin((z - 890.0) * np.pi / 286.0)
    column = []
    for dx, h in [
        (4.0, -4.0),
        (2.4, 0.4),
        (1.6, 1.32),
        (-0.32, 1.56),
        (-2.2, 1.1),
        (-3.9, 0.65),
        (-14.6, 0.61),
        (-16.5, 0.47),
        (-18.2, 0.1),
        (-18.6, -1.6),
    ]:
        u, g = pane(a + dx, z + 0.148 * dx)
        column.append(u + h * g)
    garnish = car.coat("Quarter_Glass_Garnish", [0.080, 0.087, 0.095], 0.13, 0.34)
    car.grid(garnish, column, mirror=True, flip=True)
    car.grid(car.seal, [column[-1], column[-1] - 14 * Y], mirror=True, flip=True)
    # Retain the trim over the door, including the corner by the mirror.
    from flanks_glass import reshape

    v, n, f, m = car.get(POST)
    car.use(POST)
    v, n, f = clip(
        v, n, f, np.minimum(v[:, 0] + 619.0, v[:, 2] - 906.0 + np.maximum(0.0, v[:, 0] + 562.0))
    )
    v, n = reshape(v, n)
    tuck = ease(-v[:, 0], 84.0, 331.0) * ease(v[:, 2], 1100.0, 1188.0)
    v[:, 1] -= 5.2 * np.sign(v[:, 1]) * tuck
    car.layer(m, v, f, n)
    _upper_channel(car)
    name = "GT3_BPillar_Trim_Gloss_Black_Trim"
    v, n, f, m = car.get(name)
    car.use(name)
    car.layer(garnish, v, f, n)


def build(car):
    backlight(car)
    fixed(car)
