"""GT3 rear wing and sculpted deck in full-size vehicle millimetres."""

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from tail_curves import deck_edge, lamp_edge
from surface import vec, ease, unit


def lid_edge(t):
    """Outer edge of the black engine cover, from the rear glass to the spoiler."""
    t = np.asarray(t, float)
    x = -1603.0 - 229.0 * t
    y = 479.0 + 12.5 * (1.0 - ease(t, 0.0, 0.44))
    z = CubicSpline(
        [0.0, 0.20, 0.42, 0.72, 1.0],
        [962.0, 957.0, 946.5, 924.0, 902.4],
        bc_type=((1, -14.0), (1, -81.0)),
    )(t)
    return vec(x, y, z)


def _loop(points, spacing=4.0):
    """Sample a rounded perimeter at approximately even arc lengths."""
    p = np.asarray(points, float)
    p = np.vstack([p, p[:1]])
    d = np.r_[0.0, np.linalg.norm(np.diff(p, axis=0), axis=1).cumsum()]
    g = CubicSpline(d, p, bc_type="periodic")
    return g(np.linspace(0.0, d[-1], int(np.ceil(d[-1] / spacing)), endpoint=False))


def _plate(car, mat, outline, center, half, radius, holes=(), split=None, inner=None):
    """A closed, rolled sheet with optional cut-outs. Center gives Y at (X, Z)."""
    from surface import triangulate

    # Counter-clockwise outer perimeter in XZ, clockwise internal apertures.
    paths = []
    for j, p in enumerate([outline, *holes]):
        pts = _loop(p, 3.2 if j else 4.0)
        q = np.roll(pts, -1, axis=0)
        if ((pts[:, 0] * q[:, 1] - pts[:, 1] * q[:, 0]).sum() < 0.0) != (j > 0):
            pts = pts[::-1]
        paths.append(pts)

    extra = []
    if split is not None:
        x = np.arange(paths[0][:, 0].min(), paths[0][:, 0].max(), 7.5)
        for h in (-4.0, -1.6, -0.55, 0.55, 1.6, 4.0):
            extra.append(np.column_stack([x, split(x) + h]))
    q, faces, rings = triangulate(paths[0], paths[1:], 11.0, extra)

    def form(q, offset):
        x, z = q.T
        return vec(x, center(x, z) + offset, z)

    def perp(q):
        x, z = q.T
        gx = (center(x + 0.01, z) - center(x - 0.01, z)) / 0.02
        gz = (center(x, z + 0.01) - center(x, z - 0.01)) / 0.02
        return unit(vec(-gx, 1.0, -gz))

    for side in (-1, 1):
        car.layer(
            inner if side < 0 and inner is not None else mat,
            form(q, side * half),
            faces,
            perp(q) * side,
            flip=side > 0,
            mirror=True,
        )

    for pts in rings:
        tangent = unit(np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0))
        out = tangent[:, [1, 0]] * [1.0, -1.0]
        rows, normal = [], []
        for side in (-1, 1):
            for a in np.linspace(0.0, np.pi / 2, 5)[::-side]:
                q = pts + radius * np.sin(a) * out
                p = form(q, side * (half - radius + radius * np.cos(a)))
                n = perp(q)
                r = unit(np.cross(n, np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)))
                normal.append(r * np.sin(a) + n * side * np.cos(a))
                rows.append(p)
        car.grid(mat, rows, loop=True, n=np.asarray(normal), flip=True, mirror=True)


def _fold(x):
    return 1061.0 - 0.039 * (x + 2090.0)


def _fin_center(x, z):
    # The upper panel is nearly vertical. A narrow, radiused break rolls
    # the lower panel outwards. Both panels have the same plan-view sweep.
    d = _fold(x) - z
    drop = 0.5 * (d + np.sqrt(d * d + 2.0**2))
    return (
        666.5
        + 0.110 * (x + 2080.0)
        + 0.037 * (1118.0 - z)
        + 0.313 * drop
        + 5.25 * (1.0 - np.exp(-drop / 7.5))
    )


def _coated(car, name, rgb, metal, rough, coat, gloss):
    mat = car.coat(name, rgb, metal, rough)
    car.g["materials"][mat]["extensions"] = {
        "KHR_materials_clearcoat": {"clearcoatFactor": coat, "clearcoatRoughnessFactor": gloss}
    }
    return mat


def _endplates(car):
    car.use("GT3_Wing_Endplate_Lugano_Blue_Q5G")
    finish = _coated(car, "Lugano_Wing_Fin", [0.051, 0.174, 0.453], 0.10, 0.285, 0.36, 0.10)
    inside = _coated(car, "Lugano_Wing_Inside", [0.017, 0.082, 0.231], 0.14, 0.36, 0.32, 0.13)
    _plate(
        car,
        finish,
        [
            (-1718.0, 1049.0),
            (-1721.0, 1059.0),
            (-1733.0, 1074.0),
            (-1754.0, 1092.0),
            (-1770.0, 1105.0),
            (-1793.0, 1111.0),
            (-1848.0, 1113.0),
            (-1934.0, 1115.0),
            (-2036.0, 1116.0),
            (-2070.0, 1115.0),
            (-2080.0, 1111.0),
            (-2087.0, 1101.0),
            (-2099.0, 1084.0),
            (-2106.0, 1066.0),
            (-2107.0, 1057.0),
            (-2103.0, 1049.0),
            (-2083.0, 1034.0),
            (-2059.0, 1016.0),
            (-2033.0, 997.0),
            (-2012.0, 988.0),
            (-1991.0, 987.0),
            (-1946.0, 994.0),
            (-1842.0, 1017.0),
            (-1769.0, 1032.0),
            (-1738.0, 1039.0),
            (-1727.0, 1043.0),
        ],
        _fin_center,
        5.2,
        2.7,
        split=_fold,
        inner=inside,
    )


def _blade_section(y):
    """Leading and trailing sweeps from the two overhead GT3 studio views."""
    t = (y / 680.0) ** 2
    # Retreat a few millimetres around the saddle. The service lid
    # swings past this radius near two-thirds of its travel.
    leading = -1956.0 + t * (111.0 + t * (-25.0 + t * 66.0))
    trailing = -2232.0 + t * (193.0 + t * (-46.0 + t * 10.0))
    front_z = 1087.0 - 17.5 * t
    back_z = 1112.5 - 11.0 * t
    return leading, trailing, front_z, back_z


# Inverted airfoil. The vertical offsets describe the departures from
# the chord line, in mm at the centre section. The trailing edge is radiused.
_PROFILE = [
    (0.0, 0.0),
    (0.003, 3.8),
    (0.012, 7.3),
    (0.035, 10.3),
    (0.077, 12.1),
    (0.136, 12.8),
    (0.225, 11.3),
    (0.36, 7.4),
    (0.53, 1.9),
    (0.70, -1.15),
    (0.83, -1.2),
    (0.92, -0.1),
    (0.965, 1.0),
    (0.987, 1.6),
    (0.996, 1.35),
    (1.0, 0.0),
    (0.997, -1.6),
    (0.98, -2.8),
    (0.935, -5.7),
    (0.85, -12.4),
    (0.73, -21.5),
    (0.59, -28.6),
    (0.44, -31.6),
    (0.31, -30.6),
    (0.20, -26.4),
    (0.12, -21.3),
    (0.067, -16.5),
    (0.032, -11.7),
    (0.012, -7.2),
    (0.003, -3.6),
]


def _section_xyz(y, t, h):
    a, b, low, high = _blade_section(y)
    # The pressure face tucks down past each saddle. The underside has
    # a continuous spanwise curvature at the same section.
    turn = ease(np.abs(y), 415.0, 543.0) * ease(h, -17.0, 4.0)
    height = low + (high - low) * t + h * (a - b) / 276.0
    return vec(a + (b - a) * t, y, height - 11.5 * turn * (1.0 - ease(t, 0.16, 0.69)))


def _mainplane(car):
    from surface import normals, grid_faces

    coords = np.array(_PROFILE, float)
    uv = _loop(coords * [276.0, 1.0], 6.0) / [276.0, 1.0]
    # Retain exact nose and knife-edge stations even at the tightest radii.
    uv = np.concatenate(
        [
            coords[:6],
            uv[(uv[:, 0] > 0.136) & (uv[:, 0] < 0.965) & (np.arange(len(uv)) < 0.5 * len(uv))],
            coords[12:18],
            uv[(uv[:, 0] < 0.98) & (uv[:, 0] > 0.131) & (np.arange(len(uv)) >= 0.5 * len(uv))],
            coords[25:],
        ]
    )
    t, h = uv.T
    for stripe in (False, True):
        if stripe:
            car.use("GT3_Weissach_CenterStripe_Weissach_Carbon_.002")
            mat = car.mats["Weissach_Carbon_Stripe"]
            y = np.linspace(-1.0, 1.0, 13)[:, None] * (126.0 + 5.5 * t)
        else:
            car.use("GT3_Wing_Mainplane_Lugano_Blue_Q5G")
            mat = car.paint
            y = np.linspace(-680.0, 680.0, 143)[:, None]
        rows = _section_xyz(y, t, h)
        if not stripe:
            # Follow the angled inner face of each endplate all around
            # the airfoil so the underside cannot protrude through the fin.
            target = _fin_center(rows[..., 0], rows[..., 2]) - 1.7
            rows[..., 1] += np.sign(y) * ease(np.abs(y), 575.0, 680.0) * (target - 680.0)
        faces = grid_faces(*rows.shape[:2], loop=True)[:, ::-1]
        n = normals(rows.reshape(-1, 3), faces).reshape(rows.shape)
        if stripe:
            # Thin removable vinyl wrap, also visible on the underside.
            rows = rows + n * 0.72
            car.layer(mat, rows, faces, n)
        else:
            # Keep continuous normals around the leading edge and the same
            # clear-coated pressure face as the body. The shaded underside
            # receives a softer, lower-intensity blue bounce from the deck.
            shade = _coated(
                car, "Lugano_Wing_Lower", [0.003, 0.033, 0.183], 0.12, 0.595, 0.125, 0.11
            )
            underside = (np.arange(len(faces)) // 2) % len(t) >= np.argmax(t)
            for finish, sel in ((mat, ~underside), (shade, underside)):
                keep, inv = np.unique(faces[sel], return_inverse=True)
                car.layer(
                    finish, rows.reshape(-1, 3)[keep], inv.reshape(-1, 3), n.reshape(-1, 3)[keep]
                )
        # Stitch the upper and lower boundaries across the cambered ends.
        a, b = 0, len(t) - 1
        tail = np.argmax(t)
        cap = []
        while a < tail or b > tail:
            if b == tail or (a < tail and t[a + 1] <= t[b - 1]):
                cap.append([a, a + 1, b])
                a += 1
            else:
                cap.append([a, b - 1, b])
                b -= 1
        for i, side in ((0, -1), (-1, 1)):
            rim = rows[i]
            car.layer(mat, rim, cap[:-1], np.tile((0.0, side, 0.0), (len(rim), 1)), flip=side > 0)


# The cant increases toward the rear saddle. Viewed squarely from behind,
# the front and back of each web lie nearly on one sight line.
_POST = CubicSpline(
    [-2110.0, -1900.0, -1810.0, -1762.0, -1698.0, -1603.0],
    [446.8, 465.6, 474.0, 476.3, 476.4, 479.5],
    bc_type=((1, 0.088), (1, 0.036)),
)


def _pylon(x, z):
    return _POST(x)


def _supports(car):
    # The web has one long open slot by the foot. The other openings
    # are spanned by the saddle, leaving both bolt pads readily visible.
    car.use("GT3_SwanNeck_Pylon_Aero_Matte_Black")
    finish = car.coat("Wing_Charcoal", [0.119, 0.126, 0.143], metal=0.17, rough=0.39)
    _plate(
        car,
        finish,
        [
            (-1604.0, 963.0),
            (-1606.0, 969.0),
            (-1616.0, 982.0),
            (-1653.0, 1028.0),
            (-1708.0, 1090.0),
            (-1733.0, 1119.0),
            (-1759.0, 1140.0),
            (-1787.0, 1151.0),
            (-1820.0, 1155.0),
            (-1890.0, 1156.0),
            (-1980.0, 1154.7),
            (-2035.0, 1151.7),
            (-2050.0, 1148.5),
            (-2059.0, 1144.0),
            (-2065.0, 1137.0),
            (-2079.0, 1112.0),
            (-2080.0, 1106.0),
            (-2078.0, 1103.0),
            (-2073.0, 1102.0),
            (-2051.0, 1101.0),
            (-2044.0, 1103.0),
            (-2040.0, 1108.0),
            (-2036.0, 1113.0),
            (-2028.0, 1116.0),
            (-1991.0, 1116.0),
            (-1983.0, 1113.0),
            (-1979.0, 1109.0),
            (-1975.0, 1105.0),
            (-1967.0, 1103.0),
            (-1948.0, 1103.0),
            (-1940.0, 1105.0),
            (-1936.0, 1109.0),
            (-1930.0, 1113.0),
            (-1924.0, 1115.0),
            (-1874.0, 1116.0),
            (-1859.0, 1111.0),
            (-1846.0, 1098.0),
            (-1818.0, 1053.0),
            (-1803.0, 1026.0),
            (-1798.0, 1004.0),
            (-1799.0, 971.0),
            (-1803.0, 938.0),
            (-1814.0, 924.0),
            (-1815.0, 918.0),
            (-1811.0, 916.0),
            (-1791.0, 921.0),
            (-1732.0, 940.0),
            (-1673.0, 954.0),
            (-1627.0, 959.0),
            (-1609.0, 960.0),
        ],
        _pylon,
        5.2,
        3.15,
        holes=[
            [
                (-1672.0, 981.0),
                (-1675.0, 989.0),
                (-1714.0, 1037.0),
                (-1752.0, 1081.0),
                (-1770.0, 1099.0),
                (-1783.0, 1107.0),
                (-1802.0, 1109.0),
                (-1805.0, 1106.0),
                (-1802.0, 1098.0),
                (-1772.0, 1044.0),
                (-1740.0, 988.0),
                (-1728.0, 971.0),
                (-1722.0, 969.0),
                (-1681.0, 978.0),
            ]
        ],
    )

    # The foot follows the lower backlight edge and rests on the narrow
    # strip outside the hinged grille. A slight inset keeps the seals engaged.
    car.use("GT3_Wing_BaseFlange_Aero_Matte_Black")
    top = lid_edge(np.linspace(1.0, 0.0, 42))
    x, _, z = top.T
    yc = _pylon(x, z)
    rows = np.stack(
        [
            vec(x, yc + w, z + h)
            for w, h in [
                (-6.0, -6.0),
                (8.0, -6.0),
                (9.0, -3.0),
                (9.0, 3.0),
                (7.0, 5.2),
                (-5.0, 5.2),
                (-6.5, 3.0),
                (-6.5, -3.0),
            ]
        ],
        axis=1,
    )
    _closed_rail(car, finish, rows)

    # Fair the saddle into the pressure face of the wing. Each relief
    # changes along the chord and across the width of the inboard bosses.
    car.use("GT3_Wing_Saddle_Aero_Matte_Black")
    x = np.linspace(-2100.0, -1910.0, 64)
    yc = _pylon(x, 0.0) - 8.5
    width = 17.2 - 7.0 * (1.0 - ease(x, -2100.0, -2075.0)) - 4.0 * ease(x, -1930.0, -1910.0)
    a = []
    for span, h in [
        (-0.98, -1.7),
        (0.98, -1.7),
        (1.0, 0.45),
        (0.91, 2.4),
        (0.83, 3.0),
        (0.0, 3.1),
        (-0.83, 3.0),
        (-0.91, 2.4),
        (-1.0, 0.45),
    ]:
        y = yc + width * span
        a.append(vec(x, y, _top(x, y) + h))
    _closed_rail(car, car.black, np.stack(a, axis=1))

    for front, x, z in ((False, -2060.0, 1108.5), (True, -1952.0, 1107.0)):
        y = _pylon(x, z) - 13.2
        bottom = _top(x, y) + 1.0
        hi = z + (12.0 if front else 10.0)
        _plate(
            car,
            finish,
            [
                (x - 15.0, bottom),
                (x - 15.0, bottom + 4.0),
                (x - 9.0, hi - 4.0),
                (x - 5.0, hi - 1.0),
                (x + 5.0, hi - 1.0),
                (x + 10.0, hi - 5.0),
                (x + 14.0, bottom + 5.0),
                (x + 14.0, bottom),
            ],
            lambda u, v: y + 0.0 * u,
            9.5,
            1.45,
        )
        car.use("GT3_Wing_Saddle_Bolt_Black_Oxide")
        for side in (-1, 1):
            axis = np.array([0.0, -side, 0.0])
            p = np.array([x, side * (y - 9.3), z])
            car.disc(car.mats["Bolt_Black_Oxide"], p + axis * 0.65, axis, 7.6, 1.8, 24, 0.4)
            car.disc(car.mats["Service_Shaft"], p + axis * 2.0, axis, 5.25, 2.2, 18, 0.5)
            car.disc(car.seal, p + axis * 3.1, axis, 2.7, 0.45, 6, 0.1)
        car.use("GT3_Wing_Saddle_Aero_Matte_Black")


def _top(x, y):
    a, b, _, _ = _blade_section(y)
    t = np.clip((a - x) / (a - b), 0.0, 1.0)
    h = CubicSpline(*np.array(_PROFILE[:16]).T)(t)
    return _section_xyz(y, t, h)[..., 2]


def _closed_rail(car, mat, p):
    car.grid(mat, p, loop=True, mirror=True)
    for i, sign in ((0, -1), (-1, 1)):
        ring = p[i]
        w = np.arange(len(ring))
        vertex = np.vstack([ring, ring.mean(axis=0)])
        f = np.column_stack((w, (w + 1) % len(ring), np.full(len(ring), len(ring))))
        n = np.tile((sign, 0.0, 0.0), (len(vertex), 1))
        car.layer(mat, vertex, f, n, flip=sign < 0, mirror=True)


# The deck is a single rolled skin. Sample the lid opening separately from
# the smooth crest so the tight corner of the service cover doesn't propagate
# into the highlights across the top of the spoiler.


def _even_curve(stations, data):
    return CubicSpline(stations, data, bc_type=((1, np.zeros(np.shape(data)[1:])), "natural"))


_REAR_LID_X = PchipInterpolator(
    [0.0, 80.0, 144.0, 176.0, 240.0, 300.0, 351.0, 400.0, 431.0, 447.0, 463.0, 479.0],
    [
        -1959.0,
        -1957.3,
        -1954.3,
        -1952.0,
        -1943.2,
        -1932.0,
        -1919.8,
        -1905.0,
        -1894.4,
        -1886.6,
        -1873.4,
        -1832.0,
    ],
)
_DECK_T = np.linspace(0.0, 1.0, 201)
_DECK_T = CubicSpline(deck_edge(_DECK_T)[:, 1], _DECK_T)

# The transverse crest sweeps back around the shoulders. The last three
# stations extend the curve behind the fade into the quarter panel.
_CREST = _even_curve(
    [0.0, 180.0, 300.0, 400.0, 460.0, 520.0, 560.0, 595.0, 630.0, 660.0],
    [
        [-2193.0, 910.9],
        [-2186.0, 907.8],
        [-2165.7, 904.6],
        [-2144.1, 898.4],
        [-2118.0, 889.3],
        [-2069.0, 877.5],
        [-2034.0, 868.2],
        [-2004.0, 859.5],
        [-1967.0, 849.0],
        [-1932.0, 832.0],
    ],
)

# A fair datum for the meridians. Trim to the actual opening afterwards,
# keeping the corner of the service-cover cutout out of the paint highlights.
_BOW = CubicSpline(
    [0.0, 160.0, 300.0, 380.0, 423.0, 450.0, 465.0, 479.0],
    [-1959.0, -1953.0, -1932.0, -1913.0, -1887.0, -1857.0, -1838.0, -1832.0],
    bc_type=((1, 0.0), (1, 0.072)),
)
_DECK_SLOPE = _even_curve(
    [0.0, 200.0, 350.0, 420.0, 479.0, 530.0, 580.0, 620.0, 655.0, 685.0, 702.0],
    [0.187, 0.19, 0.203, 0.241, 0.288, 0.241, 0.178, 0.161, 0.20, 0.323, 0.497],
)
_ROLL = CubicSpline(
    [0.0, 12.0, 17.0, 20.0, 22.0, 24.0, 26.0, 28.0, 30.0, 32.0, 34.0],
    [
        [28.0, -5.4],
        [16.0, -2.56],
        [11.0, -1.40],
        [8.0, -0.78],
        [6.0, -0.58],
        [4.4, -0.92],
        [2.98, -2.05],
        [1.84, -3.59],
        [0.91, -5.39],
        [0.25, -7.38],
        [0.0, -9.4],
    ],
    bc_type=((1, [-1.0, 0.24]), (1, [0.0, -1.0])),
)
_COVE = CubicSpline(
    [0.0, 0.14, 0.3, 0.50, 0.7, 0.835, 0.925, 0.963, 1.0],
    [
        [0.0, 0.0],
        [0.041, 0.14],
        [0.155, 0.303],
        [0.400, 0.504],
        [0.736, 0.700],
        [0.969, 0.835],
        [1.078, 0.934],
        [1.063, 0.979],
        [1.0, 1.0],
    ],
    bc_type=((1, [0.0, 1.0]), (1, [-1.8, 0.0])),
)
_APERTURE = CubicSpline(
    [0.0, 0.14, 0.3, 0.50, 0.7, 0.835, 0.925, 0.963, 1.0],
    [0.0, 0.079, 0.301, 0.681, 0.947, 1.064, 1.092, 1.061, 1.0],
    bc_type=((1, 0.0), (1, -1.8)),
)
_SILL = CubicSpline(
    [0.0, 9.0, 18.0, 22.0, 25.0, 27.5, 30.5, 34.5, 38.5, 41.0, 43.0],
    [
        [27.0, 18.6],
        [18.0, 18.34],
        [9.0, 17.78],
        [5.0, 17.25],
        [2.0, 16.3],
        [0.0, 14.84],
        [-1.29, 12.4],
        [-1.60, 8.2],
        [-1.59, 4.10],
        [-1.34, 1.65],
        [0.0, 0.0],
    ],
    bc_type=((1, [-1.0, 0.0]), (1, [0.95, -0.72])),
)


def _trim_x(y):
    deck = deck_edge(_DECK_T(np.maximum(479.0, y)))
    return np.where(y < 479.0, _REAR_LID_X(y), deck[..., 0]) - 1.5 * (1.0 - ease(y, 690.0, 703.0))


def _hermite(x, a, b, za, zb, ma, mb):
    t = (x - a) / (b - a)
    return (
        za
        + (zb - za) * t * t * (3.0 - 2.0 * t)
        + (b - a) * t * (1.0 - t) * ((1.0 - t) * ma - t * mb)
    )


def _finish_rate(t, rate):
    """Unit span with a specified final speed and zero acceleration at both ends."""
    return t + (1.0 - rate) * t**3 * (1.0 - t) * (4.0 - 3.0 * t)


def _fade(t):
    t = np.clip(t, 0.0, 1.0)
    return t**3 * (10.0 - 15.0 * t + 6.0 * t * t)


def _lip(y, s):
    """Meridians. s = 0 at the lid, 134 at the crown, 234 at the vent sill."""
    y, s = np.broadcast_arrays(y, s)
    ay = np.abs(y)
    xl, _, zl = np.moveaxis(lamp_edge(ay), -1, 0)
    xf = _trim_x(ay)
    ze = deck_edge(_DECK_T(np.maximum(479.0, ay)))[..., 2]
    xp, zp = np.moveaxis(_CREST(np.minimum(ay, 662.0)), -1, 0)
    a = np.where(ay < 479.0, _BOW(ay) - 1.5, xf)
    b = np.where(ay < 479.0, _cover_z(a + 1.5, ay), ze)
    m = _DECK_SLOPE(ay)

    # Gentle hollow above the lid, followed by a much smaller return radius.
    # Match the speed as well as the tangent at every section junction.
    # This keeps the changing outer blend from imprinting a parting line.
    t = np.clip(s / 100.0, 0.0, 1.0)
    rate = np.minimum(2.0, 100.0 / (xf - xp - 28.0))
    xt = xf + (xp + 28.0 - xf) * _finish_rate(t, rate)
    zt = _hermite(xt, a, xp + 28.0, b, zp - 5.4, m, -0.24)
    t = np.clip((s - 100.0) / 34.0, 0.0, 1.0)
    lift = -2.25 + 5.15 * ease(ay, 329.0, 492.0)
    upper_rate = (zp - zl - 28.0 - lift) / 100.0
    roll = 34.0 * _finish_rate(t, upper_rate)
    xr, zr = np.moveaxis(_ROLL(roll), -1, 0)
    x = np.where(s < 100.0, xt, xp + xr)
    z = np.where(s < 100.0, zt, zp + zr)

    # Undercut, vent and the second, much lower radius over the light bar.
    t = np.clip((s - 134.0) / 100.0, 0.0, 1.0)
    xc, zc = np.moveaxis(_COVE(t), -1, 0)
    xc = xc + (_APERTURE(t) - xc) * (1.0 - ease(ay, 281.0, 459.0))
    x = np.where(s < 134.0, x, xp + (xl + 27.0 - xp) * xc)
    z = np.where(s < 134.0, z, zp - 9.4 + (zl + 28.0 + lift - zp) * zc)
    t = np.clip((s - 234.0) / 43.0, 0.0, 1.0)
    lower_rate = 1.8 * (xl + 27.0 - xp) / 100.0
    sill = 43.0 * (1.0 - _finish_rate(1.0 - t, lower_rate))
    xb, zb = np.moveaxis(_SILL(sill), -1, 0)
    x = np.where(s < 234.0, x, xl + xb)
    z = np.where(s < 234.0, z, zl + zb * (1.0 + lift / 18.6))

    # Roll both ridges away into one continuous curved outer shoulder.
    w = _fade((ay - 540.0) / 110.0)

    # Carry the roll and sill speeds through the runout so the grazing
    # reflection narrows continuously at the tip.
    speed = 0.00225
    u0 = 0.561
    u1 = u0 + 34.0 * speed
    u2 = 0.748
    u = _hermite(s, 0.0, 100.0, 0.0, u0, 0.006, speed)
    u = np.where(s < 100.0, u, u0 + speed * roll)
    mid = _hermite(s, 134.0, 234.0, u1, u2, speed * upper_rate, speed * lower_rate)
    u = np.where(s < 134.0, u, mid)
    u = np.where(s < 234.0, u, _hermite(sill, 0.0, 43.0, u2, 1.0, speed, 0.0059))
    # Redistribute the last few columns by distance as the plain strip
    # narrows to a point at the lamp, without changing its surface.
    u = u + (s / 277.0 - u) * _fade((ay - 650.0) / 18.0)
    x_plain = xf + (xl - xf) * u
    dz = m * (xl - xf)
    z_plain = ze + dz * u + (zl - ze - dz) * u**3 * (0.75 + 0.25 * u)
    return vec(x + w * (x_plain - x), y, z + w * (z_plain - z))


def _lip_normal(y, s):
    across = _lip(y + 0.015, s) - _lip(y - 0.015, s)
    along = _lip(y, np.minimum(277.0, s + 0.01)) - _lip(y, np.maximum(0.0, s - 0.01))
    return unit(np.cross(across, along))


def _lip_grid(car, y, s):
    from surface import grid_faces

    Y, S = np.meshgrid(y, s)
    p, n = _lip(Y, S), _lip_normal(Y, S)

    # Collapse adjacent rows in stages as the panel reaches its pointed
    # ends. Keep the two shared boundaries of every patch unchanged.
    rows = len(s)
    row = np.arange(rows)
    indices = np.broadcast_to(row[:, None], Y.shape).copy()
    for stop, stride in [(675.0, 2), (692.0, 4), (698.0, 8), (701.5, 16), (702.5, 32)]:
        end = np.abs(y) >= stop
        count = max(2, round((rows - 1) / stride) + 1)
        keep = np.linspace(0, rows - 1, count).round().astype(int)
        indices[:, end] = keep[np.abs(row[:, None] - keep).argmin(1)][:, None]
    if s[0] == 0:
        # Roll the perimeter into the shut line. Scale the radius down at
        # the very ends where the crest, lamp and shoulder meet.
        along = unit(np.gradient(p[0], axis=0))
        out = unit(np.cross(along, n[0]))
        next_row = np.argmax(indices > 0, axis=0)
        first = p[indices[next_row, np.arange(len(y))], np.arange(len(y))]
        width = np.sum((p[0] - first) * out, axis=-1)
        radius = np.minimum(0.90, 0.48 * width)[:, None]
        center = p[0] - radius * (out + n[0])
        arc = np.linspace(0.0, np.pi * 0.5, 5)[:, None, None]
        normal = np.cos(arc) * out + np.sin(arc) * n[0]
        wall = np.array([9.0, 3.0])[:, None, None]
        p = np.concatenate((p[0] - wall * n[0], center + radius * normal, p[1:]))
        n = np.concatenate(([out, out], normal, n[1:]))
        edge = np.broadcast_to(np.arange(6)[:, None], (6, len(y))).copy()
        edge[[3, 5]] -= (radius[:, 0] < 0.21).astype(int)
        indices = np.vstack((edge, indices + 6))

    indexed = indices * len(y) + np.arange(len(y))
    f = indexed.ravel()[grid_faces(*p.shape[:2])]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    used, remap = np.unique(f, return_inverse=True)
    car.layer(car.paint, p.reshape(-1, 3)[used], remap.reshape(-1, 3), n=n.reshape(-1, 3)[used])


def _deck(car):
    from surface import triangulate

    car.use("GT3_GT3_Rear_Ducktail_Lip_Lugano_Blue_Q5G")
    mid = np.linspace(-420.0, 420.0, 141)
    outer = np.r_[
        np.linspace(420.0, 479.0, 14),
        np.linspace(485.0, 605.0, 25),
        np.linspace(608.0, 686.0, 27),
        689.0,
        692.0,
        695.0,
        697.0,
        699.0,
        701.0,
        702.0,
        702.7,
    ]
    y = np.r_[-outer[:0:-1], mid, outer[1:]]
    _lip_grid(
        car,
        y,
        np.r_[
            np.linspace(0.0, 100.0, 38), np.linspace(102.0, 118.0, 9), np.linspace(119.0, 134.0, 19)
        ],
    )
    _lip_grid(
        car,
        y,
        np.r_[
            234.0,
            238.0,
            243.0,
            247.0,
            252.0,
            255.0,
            258.0,
            261.0,
            264.0,
            266.0,
            268.0,
            271.0,
            273.0,
            275.0,
            276.0,
            277.0,
        ],
    )
    s = np.r_[134.0, 138.0, np.linspace(144.0, 216.0, 13), 221.0, 225.0, 228.0, 230.0, 232.0, 234.0]
    for side in (-1, 1):
        _lip_grid(car, (side * outer)[::side], s)

    # Cut the actual aperture through the continuous face. The inner return
    # follows this exact boundary, which lets the mesh sit well behind it.
    edge = np.vstack(
        [vec(mid, s[0]), vec(mid[-1], s[1:-1]), vec(mid[::-1], s[-1]), vec(mid[0], s[-2:0:-1])]
    )
    arch = _loop_symmetric(
        [
            (0.0, 157.0),
            (130.0, 157.0),
            (230.0, 156.5),
            (295.0, 156.1),
            (312.0, 156.9),
            (328.0, 160.2),
            (341.0, 166.5),
            (354.0, 177.0),
            (363.0, 190.0),
            (371.5, 205.0),
            (378.5, 221.0),
            (379.0, 227.0),
            (375.0, 230.0),
            (365.0, 230.3),
            (329.0, 230.3),
            (270.0, 230.3),
            (180.0, 230.3),
            (0.0, 230.3),
        ],
        4.4,
    )
    qs, f, rings = triangulate(edge, [arch], 5.7, [vec(mid[1:-1], 232.3)])
    car.layer(car.paint, _lip(*qs.T), f, _lip_normal(*qs.T))
    _vent_returns(car, rings[1])

    # A continuous dark seal under both the lid and the painted shoulders.
    p = _lip(y, 0.0)
    n = _lip_normal(y, 0.0)
    out = unit(np.cross(np.gradient(p, axis=0), n))
    foot = p - 5.5 * n
    car.use("GT3_Rear_Deck_Vent_Aero_Matte_Black")
    car.grid(car.seal, [foot - out, foot + 7.0 * out])
    _screen(car)


def _loop_symmetric(half, spacing):
    p = np.asarray(half, float)
    return _loop(np.vstack([p, p[-2:0:-1] * [-1.0, 1.0]]), spacing)


def _vent_returns(car, ring):
    y, s = ring.T
    p = _lip(y, s)
    depth = lamp_edge(y)[:, 0] + 35.0 - p[:, 0]
    # In the low rear press photograph, the painted ceiling of the tunnel
    # spans 27 px above 46 px of mesh. The 22 mm drop preserves that step.
    fall = 0.9 + 21.3 * (1.0 - ease(s, 157.0, 230.3))
    end = vec(p[:, 0] + depth, y * 0.998, p[:, 2] - fall)
    car.grid(car.paint, [p, p + (end - p) * 0.13], loop=True)
    tunnel = car.coat("Deck_Cove", [0.003, 0.025, 0.118], metal=0.58, rough=0.61)
    car.grid(tunnel, [p + (end - p) * 0.13, end], loop=True)
    car.use("GT3_Rear_Deck_Vent_Aero_Matte_Black")
    car.grid(car.black, [end, end + [19.0, 0.0, 0.0]], loop=True)
    car.use("GT3_GT3_Rear_Ducktail_Lip_Lugano_Blue_Q5G")


def _screen(car):
    from surface import grid_faces

    # Point-up hexagons on a swept surface. Each cell has a distinct face
    # and a dark return. The holes remain open into the black duct.
    car.use("GT3_Rear_Deck_Vent_Rear_Deck_Honeyc")
    pitch = 9.45
    i, j = np.meshgrid(np.arange(-41, 42), np.arange(0, 6))
    y = pitch * (i + (j % 2) * 0.5)
    z = lamp_edge(y)[..., 2] + 21.0 + j * pitch * np.sqrt(0.75)
    y, z = y.ravel()[:, None], z.ravel()[:, None]
    r = np.arange(6) * np.pi / 3.0 + np.pi / 6.0

    def ring(width, inset):
        radius = width / np.sqrt(3.0)
        a = y + np.cos(r) * radius
        b = z + np.sin(r) * radius
        return vec(lamp_edge(a)[..., 0] + 36.0 + inset, a, b)

    def cells(mat, rows, which=slice(None)):
        p = np.stack(rows, axis=1)[which]
        f = grid_faces(*p.shape[1:3], loop=True)
        f = f[None, :, :] + np.arange(len(p))[:, None, None] * (6 * len(rows))
        car.layer(mat, p, f, flip=True)

    alloy = car.coat("Deck_Screen", [0.288, 0.284, 0.276], metal=0.28, rough=0.42)
    shade = car.coat("Deck_Screen_Shadow", [0.056, 0.094, 0.230], metal=0.15, rough=0.52)
    opening = pitch - 1.18
    face = [ring(pitch, 0.0), ring(opening, 0.0)]
    shaded = j.ravel() >= 4
    cells(alloy, face, ~shaded)
    cells(shade, face, shaded)
    cells(car.black, [ring(opening, 0.0), ring(opening - 0.08, 3.0)])
    car.use("GT3_Rear_Deck_Vent_Black_Duct")
    y = np.linspace(-400.0, 400.0, 81)
    p = lamp_edge(y)
    car.grid(car.seal, [p + [55.0, 0.0, 11.0], p + [55.0, 0.0, 82.0]], flip=True)


def _stop_lamp(car):
    """High-mounted stop lens, with a swept red face and a recessed black surround."""
    from surface import triangulate

    car.use("GT3_EngineLid_Center_Stop_Lamp")
    ruby = _coated(car, "Deck_Ruby_Lens", [0.197, 0.016, 0.009], 0.065, 0.28, 0.26, 0.15)
    car.g["materials"][ruby]["emissiveFactor"] = [0.012, 0.003, 0.0015]
    rim = _loop_symmetric(
        [
            (0.0, 972.4),
            (90.0, 972.25),
            (170.0, 971.9),
            (200.0, 971.6),
            (212.0, 971.3),
            (216.0, 970.8),
            (217.0, 969.6),
            (215.5, 966.7),
            (210.0, 961.6),
            (205.0, 958.3),
            (200.0, 957.3),
            (190.0, 957.0),
            (144.0, 956.9),
            (58.0, 956.7),
            (0.0, 956.65),
        ],
        2.5,
    )
    q, f, rings = triangulate(rim, [], 3.2)

    def face(y, z):
        x = -1764.3 + 0.000145 * y * y + 0.012 * (z - 964.5) ** 2
        return vec(x, y, z)

    y, z = q.T
    normal = unit(vec(-1.0, 0.00029 * y, 0.024 * (z - 964.5)))
    car.layer(ruby, face(y, z), f, n=normal, flip=True)

    rim = rings[0]
    tangent = unit(np.roll(rim, -1, axis=0) - np.roll(rim, 1, axis=0))
    outward = tangent[:, [1, 0]] * [-1.0, 1.0]

    def bevel(width, depth):
        return face(*(rim + width * outward).T) + [depth, 0.0, 0.0]

    car.grid(
        ruby,
        [bevel(0.0, 0.0), bevel(0.72, 0.36), bevel(1.0, 0.82), bevel(1.05, 1.6)],
        loop=True,
        flip=True,
    )
    car.grid(
        car.seal,
        [bevel(1.05, 1.6), bevel(1.9, 1.6), bevel(2.5, 1.95), bevel(2.6, 6.7)],
        loop=True,
        flip=True,
    )


def _cover_z(x, y):
    # The outer corner is tangent to the seam flowing off the quarter.
    a = np.abs(y) / 479.0
    shoulder = lid_edge(np.clip((-1603.0 - x) / 229.0, 0.0, 1.0))[..., 2]
    base = 899.0 + 0.199 * (x + 1959.0)
    drop = 21.873 + (base - shoulder - 21.873) * ease(x, -1834.0, -1770.0)
    seam = 4.5 * (1.0 - ease(x, -1949.0, -1810.0)) * (1.0 - ease(np.abs(y), 390.0, 479.0))
    return base - drop * a**5.57 - seam


def _inlet_z(x, y):
    return 937.0 + 0.221 * (x + 1853.0) - 6.5 * (y / 460.0) ** 2


def _scoop(x, y):
    # The upper radius is pulled forward over the inlet. The heel still
    # follows the cut line of the engine service tray.
    return x + 29.0 * (1.0 - ease(x - 0.20 * (y - 165.0), -1921.0, -1788.0))


def _grille_plan(x, y):
    return -1747.0 + 0.885 * (x + 1740.0), 164.5 + 0.932 * (y - 157.6)


def _grille(v):
    x, y, z = v.T
    x1, y1 = _grille_plan(x, np.abs(y))
    height = z - (914.0 + 0.248 * (x + 1853.0))
    x2 = _scoop(x1, y1)
    return vec(x2, np.sign(y) * y1, _inlet_z(x2, y1) + 0.72 * (height + 3.1))


def _louvers(car, feet, ribs, moving, fixed):
    """Press four tapered ribs into the inclined upper face of each scoop."""
    from surface import triangulate

    edge_x, edge_y = feet.T
    outline = np.c_[_scoop(edge_x, edge_y), edge_y]
    centers = np.arange(194.0, 406.0, 70.0)
    extra = []
    for y in centers:
        x = -1889.0 + 0.198 * (y - 165.0) + np.arange(0.0, 114.0, 4.5)
        for dy in (-7.0, -4.0, -3.0, -2.0, -1.4, -0.78, 0.0, 0.78, 1.4, 2.0, 3.0, 4.0, 7.0):
            extra.append(vec(x, y + dy))

    def skin(x, y):
        # The crests taper flush with the forward header. Deep channels
        # run down into the shadow behind the intake's rolled rear edge.
        u = x - 0.198 * (y - 165.0)
        reach = 1.0 - ease(u, -1888.0, -1796.0)
        d = (y - 194.0 + 35.0) % 70.0 - 35.0
        rib = 1.0 / (1.0 + (d / 2.75) ** 4)
        return (
            _inlet_z(x, y)
            - 0.42
            - reach * (1.0 - rib) * (8.55 + 0.58 * np.sin(np.pi * d / 70.0) ** 2)
        )

    q, f, _ = triangulate(outline, [], 4.5, extra)
    x, y = q.T
    v = vec(x, y, skin(x, y))
    n = unit(
        vec(
            (skin(x - 0.01, y) - skin(x + 0.01, y)) / 0.02,
            (skin(x, y - 0.01) - skin(x, y + 0.01)) / 0.02,
            1.0,
        )
    )
    for sign, part in ((1, moving), (-1, fixed)):
        side = np.array([1.0, sign, 1.0])
        car.use(part)
        car.layer(ribs, v * side, f, n * side, flip=sign < 0)


def _map(car, name, transform, mat=None, mirror_to=None):
    """Transform a closed component and its normals with the local Jacobian."""
    v, n, f, m = car.get(name)
    J = np.stack([(transform(v + a) - transform(v - a)) / 0.02 for a in 0.01 * np.eye(3)], axis=1)
    g = np.linalg.solve(J, n[..., None])[..., 0]
    car.use(name)
    q = transform(v)
    # Discard zero-area remnants of the old compressed intake seams.
    a, b, d = q[f].transpose(1, 0, 2)
    cross = np.cross(b - a, d - a)
    valid = np.linalg.norm(cross, axis=1) > 0.003
    f = f.copy()
    inward = (cross * g[f].sum(1)).sum(1) < 0.0
    f[inward] = f[inward, ::-1]
    # At the smallest pressed corners the two faces meet along a crease.
    # Split the surviving face there rather than averaging across its fold.
    score = np.abs((unit(cross) * unit(g)[f].mean(1)).sum(1))
    sharp = valid & (score < 0.1)
    if np.any(sharp):
        close = f[sharp]
        f[sharp] = len(q) + np.arange(close.size).reshape(close.shape)
        normals = unit(np.cross(q[close[:, 1]] - q[close[:, 0]], q[close[:, 2]] - q[close[:, 0]]))
        q = np.vstack([q, q[close.ravel()]])
        g = np.vstack([g, np.repeat(normals, 3, axis=0)])
    sel, index = np.unique(f[valid], return_inverse=True)
    m = m if mat is None else mat
    car.layer(m, q[sel], index.reshape(-1, 3), unit(g[sel]))
    if mirror_to is not None:
        car.use(mirror_to)
        car.layer(
            m,
            q[sel] * [1.0, -1.0, 1.0],
            index.reshape(-1, 3),
            unit(g[sel]) * [1.0, -1.0, 1.0],
            flip=True,
        )


def _engine(car):
    from surface import triangulate, split_groups

    # Place both grilles, their wells and the operating flap in one frame.
    # Preserve the pivot and its opening axis, lifting its pinned hardware
    # with the new cover to keep the grille clear of the leading edge.
    moving = "GT3_Service_Flap_Aero_Matte_Black"
    underside = "GT3_Service_Flap_Black_Duct"
    hinges = ["GT3_Service_Flap_Hinge_" + str(s) for s in (-1, 1)]
    for name in [moving, underside, *hinges]:
        for index in range(len(car.g["meshes"][car.nodes[name]["mesh"]]["primitives"])):
            car.get(name, index)
    car.nodes["Pivot_Service_Flap"]["translation"][1] += 16.0 / 18.0
    cover = "GT3_EngineLid_Aero_Matte_Black"
    fixed = "GT3_EngineLid_Intake_Aero_Matte_Black"
    finish = car.coat("Deck_Graphite", [0.064, 0.071, 0.085], metal=0.24, rough=0.48)
    crown = car.coat("Deck_Crown", [0.132, 0.141, 0.161], metal=0.22, rough=0.35)
    ribs = car.coat("Deck_Louvers", [0.08, 0.089, 0.111], metal=0.39, rough=0.24)
    car.use(cover)
    v, n, f, _ = car.get(cover)
    ll, ids = split_groups(v, f)
    # Retain only the molded shroud below the glass and its rolled edge.
    keep = [i for i in ids if np.max(v[ll == i, 0]) > -1600.0]
    tri = f[np.isin(ll[f[:, 0]], keep)]
    k, inv = np.unique(tri, return_inverse=True)
    car.layer(crown, v[k], inv.reshape(-1, 3), n[k])

    # The carrier spans the whole deck but is open beneath both scoops.
    # Its sides follow the measured edge under the two wing feet.
    y = np.r_[np.linspace(0.0, 420.0, 55), np.linspace(425.0, 475.0, 11), 479.0]
    y = np.r_[-y[:0:-1], y]
    xr = _REAR_LID_X(np.abs(y))
    xf = -1754.0 + 55.0 * (y / 479.0) ** 2.0
    side = np.linspace(xr[0], xf[0], 16)[1:-1]
    outline = np.vstack(
        [np.c_[xr, y], vec(side, 479.0), np.c_[xf, y][::-1], vec(side[::-1], -479.0)]
    )
    # Fitted to the pressed louver boundary, retaining its longer
    # aft outside radius. Leave a second radius around the service well.
    path = _loop(
        [
            (-1936.0, 162.0),
            (-1935.0, 159.0),
            (-1931.0, 157.8),
            (-1905.0, 157.6),
            (-1820.0, 157.2),
            (-1776.0, 157.2),
            (-1769.0, 157.5),
            (-1767.0, 159.0),
            (-1764.0, 176.0),
            (-1752.0, 254.0),
            (-1739.0, 333.0),
            (-1724.0, 424.0),
            (-1718.0, 459.0),
            (-1718.5, 463.8),
            (-1723.0, 465.2),
            (-1744.0, 464.5),
            (-1807.0, 463.0),
            (-1822.0, 462.0),
            (-1844.0, 455.5),
            (-1864.0, 443.5),
            (-1878.0, 426.5),
            (-1889.0, 384.0),
            (-1907.0, 302.0),
            (-1926.0, 211.0),
            (-1935.0, 170.0),
        ],
        3.1,
    )
    feet = np.stack(_grille_plan(*path.T), axis=1)
    tangent = unit(np.roll(feet, -1, axis=0) - np.roll(feet, 1, axis=0))
    outer = tangent[:, [1, 0]] * [1.0, -1.0]
    aperture = feet + (5.9 + 6.2 * np.maximum(-outer[:, :1], 0.0) ** 2) * outer
    xy, tri, rings = triangulate(outline, [aperture, aperture * [1.0, -1.0]], 8.0)
    X, Y = xy.T
    top = vec(X, Y, _cover_z(X, Y))
    grad = unit(
        vec(
            (_cover_z(X - 0.05, Y) - _cover_z(X + 0.05, Y)) / 0.1,
            (_cover_z(X, Y - 0.05) - _cover_z(X, Y + 0.05)) / 0.1,
            1.0,
        )
    )
    car.layer(finish, top, tri, n=grad)
    car.layer(car.black, top - [0.0, 0.0, 9.0], tri, n=-grad, flip=True)
    for i, ring in enumerate(rings):
        x, y = ring.T
        p = vec(x, y, _cover_z(x, y))
        car.grid(finish, [p, p - [0.0, 0.0, 9.0]], loop=True, flip=i == 2)
        if i:
            # Line the well out to the original molded fluid-filler tray.
            low = _tray_edge(car, x, y)
            # Turn inward over the tray edge and tuck the return under its
            # wall. This seals the small difference between trim and tray radii.
            j = low.copy()
            j[:, :2] -= 6.5 * unit(j[:, :2] - vec(-1821.0, np.sign(y) * 307.0))
            j[:, 2] -= 2.0
            car.grid(
                car.seal,
                [p - [0.0, 0.0, 9.0], low, j, low - [0.0, 0.0, 6.0]],
                loop=True,
                flip=i == 2,
            )

    # The left vanes and their backing rotate together on the service pivot.
    _louvers(car, feet, ribs, moving, fixed)
    _map(car, underside, _grille, mirror_to="GT3_EngineLid_Intake_Black_Duct")

    # A rolled edge around each grille. The near one lifts with the louvers.
    trim = []
    for d, h, t in (
        (0.0, -15.0, 0.0),
        (1.3, -1.3, 0.0),
        (2.0, 0.15, 0.0),
        (3.3, 0.65, 0.0),
        (4.0, -0.3, 0.01),
        (4.1, -1.4, 0.05),
        (4.0, -1.6, 0.34),
        (3.8, -1.0, 0.72),
        (3.7, -0.3, 1.0),
    ):
        x, y = (feet + outer * d).T
        xt = _scoop(x, y)
        z = _inlet_z(xt, y)
        zb = _cover_z(x, y) - 3.0
        u = t + 1.9 * t * (1.0 - t) ** 2
        trim.append(vec(xt + u * (x - xt), y, z + t * (zb - z) + h))
    # A short inner skirt hides the edge of the service tray through
    # the wider shut line across the aft end of each grille.
    skirt = trim[-1].copy()
    skirt[:, 2] -= 0.8 + 5.2 * np.maximum(-outer[:, 0], 0.0) ** 2
    for sign, part in ((1, moving), (-1, fixed)):
        car.use(part)
        side = np.array([1.0, sign, 1.0])
        car.grid(crown, np.array(trim) * side, loop=True, flip=sign < 0)
        car.grid(car.seal, [trim[-1] * side, skirt * side], loop=True, flip=sign < 0)

    def badge(v):
        x, y, z = v.T
        h = z - (914.0 + 0.248 * (x + 1853.0))
        return vec(x, y, _cover_z(x, y) + (h + 18.45) * 0.55)

    _map(car, "GT3_EngineLid_Rear_Graphite", badge, car.mats["Rear_Graphite"])

    for sign, name in zip((-1, 1), hinges):
        for part in (name, "GT3_Service_Hinge_Base_" + str(sign)):
            car.use(part)
            for i in range(len(car.g["meshes"][car.nodes[part]["mesh"]]["primitives"])):
                v, n, f, m = car.get(part, i)
                car.layer(m, v + [0.0, 6.0, (19.0 if sign < 0 else 13.0)], f, n)


def _tray_edge(car, x, y):
    """Project the open grille down onto the existing service tray rim."""
    from scipy.spatial import ConvexHull

    tray = car.get("GT3_GT3_Service_Well_Aero_Matte_Black")[0]
    lip = tray[tray[:, 2] > 885.5 + 0.248 * (tray[:, 0] + 1853.0), :2]
    hull = ConvexHull(lip).equations
    center = np.array([-1821.0, 307.0])
    ray = np.c_[x, np.abs(y)] - center
    a = -(hull[:, :2] @ center + hull[:, 2])
    b = ray @ hull[:, :2].T
    t = np.min(a / np.maximum(b, 1e-8), axis=1)
    point = center + ray * t[:, None] + unit(ray) * 1.3
    u, v = point.T
    return vec(u, np.sign(y) * v, 884.7 + 0.248 * (u + 1853.0))


def build(car):
    _mainplane(car)
    _endplates(car)
    _supports(car)
    _deck(car)
    _stop_lamp(car)
    _engine(car)
