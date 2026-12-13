"""Lower GT3 rear panels in vehicle millimetres. See coachwork.py.

The crown and wheel-opening trim curves are shared with the upper quarter.
Parameter t follows the bumper from the centre to the driver's wheel arch.
"""
import numpy as np
from scipy.interpolate import BSpline, CubicSpline
from surface import X, Y, Z, ease, unit, vec, triangulate, normal_uv


def _arch_flare(z):
    # The return is almost vertical just behind the rear tire. The extra
    # width dies out at the top shut line and tapers toward the sill.
    u = np.maximum(0.0, (638.0 - np.asarray(z)) / 380.0)
    return (14.2 - 3.95 * u**2) * (1.0 - np.exp(-4.5 * u)) ** 2


def _inset(z):
    # The outer lip opens out as it meets the curved reflector housing.
    return 3.80 * (1.0 - ease(z, 368.0, 629.0))


def arch(z):
    """Rearward outside edge of the painted wheel arch, plus its lower runout."""
    dz = np.asarray(z) - 361.2
    x = -1228.5 - np.sqrt(np.maximum(0, 417.0**2 - np.maximum(0, dz) ** 2))
    x -= 9.5 * (np.minimum(0.0, dz) / 103.2) ** 2
    y = 893.0 + 0.024 * dz + 0.0000865 * np.maximum(0.0, dz) ** 2
    y -= 3.5 * (np.minimum(0.0, dz) / 103.2) ** 2
    return vec(x, y + _arch_flare(z), z)


# Full-width horizontal sweep, fitted to the visible painted cap from both
# profiles and oblique views 04–15. Near the corner an inward kink of only
# 3–4 mm can break the long light reflection. Keep the curvature continuous.
_LENGTH = 1342.4
_PLAN = CubicSpline(
    np.array([0, 428, 601, 735, 905, 1138, _LENGTH]) / _LENGTH,
    [
        [-2286, 0],
        [-2248.4, 430],
        [-2184.6, 585],
        [-2089, 689],
        [-1947, 786],
        [-1732, 874],
        arch(648)[:2],
    ],
    bc_type=((1, [0, 1347]), (1, [1317, 124])),
)


def _tuck(x):
    # Very slight tuck between the lamp corner and wheel opening.
    # Position and both derivatives run out at each end.
    u = np.clip((x + 1900) / 340, 0.0, 1.0)
    w = 4 * u * (1 - u)
    q = 0.5 + u
    depth = 4 * w**3 * q**2
    gradient = 4 * w**2 * q * (12 * (1 - 2 * u) * q + 2 * w) / 340.0
    return depth, gradient


def shoulder(t):
    x, y = np.moveaxis(_PLAN(t), -1, 0)
    return vec(x, y - _tuck(x)[0], 653 - 5 * np.asarray(t) ** 2)


def _recede(t):
    """Inward unit normals of the horizontal plan."""
    a, b = np.moveaxis(_PLAN(t, 1), -1, 0)
    return unit(vec(b - _tuck(_PLAN(t)[..., 0])[1] * a, -a, 0))


def _flare(t):
    return ease(t, 0.50, 0.70) * (1 - ease(t, 0.90, 0.995))


def _edge(t, offset_z):
    """Common shoulder point and tangent, continued a few mm up the panel."""
    t, dz = np.broadcast_arrays(t, offset_z)
    p = shoulder(t)
    lean = _recede(t) * (0.17 - 0.12 * ease(t, 0.42, 0.78))[..., None]
    tangent = (arch(648.01) - arch(647.99)) / 0.02
    lean += ease(t, 0.72, 1.0)[..., None] * (tangent - Z - lean)
    offset = 0.23 - (lean * _recede(t)).sum(-1)
    lean += (_flare(t) * offset)[..., None] * _recede(t)
    return p + dz[..., None] * (Z + lean)


def _round(s):
    # The crease above the reflector follows the bend of the outer corner.
    # Roll onto it gradually from the flat back up to the lamp shelf.
    return ease(s, 552.0, 716.0) * (1.0 - ease(s, 936.0, 1120.0))


def edge(t, offset_z):
    dz = np.asarray(offset_z) * _round(t * _LENGTH)
    return _edge(t, offset_z) + (0.201 * dz)[..., None] * _recede(t)


_CHEEK = CubicSpline(
    [245, 274, 310, 343, 376, 410, 455, 490, 522, 560],
    [
        [13.8, -1.7],
        [14.0, -0.75],
        [15.4, 1.95],
        [18.6, 3.8],
        [21.5, 5.75],
        [22.0, 5.4],
        [20.0, 4.2],
        [19.0, 2.2],
        [18.0, 0.1],
        [17.0, -1.7],
    ],
)


def _inboard(s, z, bevel=True):
    """Convex cap. Its underside slopes under the lip, then turns back
    toward the viewer at the broad lower bevel just ahead of each duct."""
    t = s / _LENGTH
    top = shoulder(t)
    h = top[..., 2] - z
    slope = 0.111 + 0.038 * ease(s, 150, 610) - 0.046 * ease(s, 630, 940)
    tangent = 0.17 - 0.12 * ease(t, 0.42, 0.78)
    tangent += _flare(t) * (0.23 - tangent)
    distance = slope * h - (tangent + slope) * 9 * (1 - np.exp(-h / 9))
    turn = 371.1 - 0.011 * (s - 730.0)
    depth = np.logaddexp(0.0, (turn - z) / 2.4) * 2.4
    distance -= 0.427 * depth * ease(s, 523.0, 759.0)
    root = _inner(z) - s
    facet = np.logaddexp(0.0, (62.0 - root) / 5.2) * 5.2 / 62.0
    facet *= 1 - ease(z, 526, 556)
    offset = _CHEEK(np.clip(z, 245, 560))
    # Broad rolled bevel, losing its side tangent at the painted radius
    # beneath the long narrow garnish. The curve is concave in plan here.
    rise = 0.343 * root * np.exp(-np.maximum(root, -1.0) / 40.0)
    rise *= (1.0 - ease(root, 110.0, 231.0)) * (1.0 - ease(z, 386.0, 528.0))
    return (
        top
        + _recede(t) * distance[..., None]
        - h[..., None] * Z
        - (_inset(z) * ease(s, 595.0, 931.0))[..., None] * Y
        + bevel
        * (facet[..., None] * vec(offset[..., 0], offset[..., 1], 0.0) + rise[..., None] * Y)
    )


# Cubic controls fitted to both rear three-quarter photographs. The
# three coefficients at each station adjust the curvature between
# the shoulder tangent and the lower lip.
_BOW = CubicSpline(
    [700.0, 805.0, 875.0, 936.0, 1003.0, 1075.0, 1146.0, 1207.0, 1275.0, 1342.4],
    [
        [-0.02621, 0.17576, 0.05782],
        [-0.00588, 0.01144, 0.01307],
        [0.11597, -0.0193, 0.04862],
        [0.1163, 0.27664, -0.1211],
        [0.09773, 0.47374, -0.13689],
        [0.16054, 0.16251, 0.39185],
        [0.16378, 0.11485, 0.44078],
        [0.10452, 0.27566, 0.113],
        [0.07626, 0.07997, 0.10471],
        [0.0, 0.0, 0.0],
    ],
)


def _outboard(s, z):
    """Uninterrupted side return. The wheel lip and valance share both
    coordinates and the running tangent along the painted edge."""
    t = s / _LENGTH
    top = shoulder(t)
    h = top[..., 2] - z
    anchor = top[..., 2]
    base = arch(anchor)
    derivative = (arch(anchor + 0.01) - arch(anchor - 0.01)) / 0.02
    lean = _edge(t, 1.0) - top
    alpha = ease(t, 0.72, 1)
    ease_x = _recede(t)[..., 0] * (0.17 - 0.12 * ease(t, 0.42, 0.78))
    base_x = ease_x + alpha * (derivative[..., 0] - ease_x)

    def side_x(height):
        dz = height - anchor
        offset = arch(height)[..., 0] - base[..., 0] - dz * derivative[..., 0]
        lean_x = base_x + (lean[..., 0] - base_x) * np.exp(dz / 55.0)
        return top[..., 0] + dz * lean_x + alpha * offset

    x = side_x(z)
    # A single shallow bow from crown to sill, measured inwards from
    # the wheel opening. Follow the common edge tangents at each end.
    total = anchor - 258
    dx = arch(258)[0] - side_x(258)
    start = top[..., 1] - base[..., 1]
    distance = -(0.113 + 0.00034 * dx) * dx - start
    u = h / total
    tangent = derivative[..., 1] - lean[..., 1] - 1.125 * distance / total
    a, b, c = np.moveaxis(_BOW(s), -1, 0)
    bow = a + (b + c * u) * u + (tangent - a) * np.exp(-h / 25.0)
    y = arch(z)[..., 1] + start + distance * u * (1.125 - 0.125 * u) + bow * h * (1 - u) ** 2
    # Carry the flare from the opening into the rear wall of the wheel
    # arch, matching the tangent of the wheel lip at the join.
    reach = (_LENGTH - s) / (_LENGTH - _outer(z))
    lip = _inset(z) + 0.30 * (1.0 - ease(z, 423.0, 523.0))
    y -= (_arch_flare(z) + lip) * reach**2
    return vec(x, y, z)


_FOOT = 274.0


def _inner(z):
    # The edge under the reflector is nearly upright. A second slope
    # follows the rise of the lower bevel into the side of the opening.
    return 924.0 + 0.220 * (521.4 - z) + 1.29 * np.logaddexp(0.0, (388 - z) / 7.5)


def _outer(z):
    return 941.0 + 0.285 * (524.0 - z) + 6.5 * (1.0 - ease(z, 273.0, 439.0))


# B-spline offsets normal to the plan curve, in millimeters. The control
# net follows the bumper around the corner (rows) and down from the lamp
# seam (columns). Fit the outlet, reflector and diffuser edges together,
# fairing the intervening sections to keep the highlights continuous.
# Drop two terms at each end to match position and tangent at the seams.


def _blend(knots):
    t = np.r_[[knots[0]] * 3, knots, [knots[-1]] * 3]
    return BSpline(t, np.eye(len(t) - 4)[:, 2:-2], 3)


_AROUND = _blend(
    [
        470,
        525,
        575,
        627,
        680,
        741,
        790,
        831,
        862,
        896,
        938,
        978,
        1024,
        1080,
        1146,
        1207,
        1262,
        1306,
        1342.4,
    ]
)
_DOWN = _blend([0, 13, 31, 53, 70, 83, 94, 105, 124, 145, 172, 209, 249, 277, 309, 349, 390, 444])
# fmt: off
_ROLL_MM = np.array([
    [0.2101, -0.4308, -0.8281, -0.7698, -0.6292, -0.3881, -0.2419, 0.0069, 0.3164, 0.4617, 0.0189, -1.2617, -0.4594, -9.2801, -13.0037, -13.7782],
    [-0.7731, -2.7314, -3.7888, -3.5509, -2.7968, -2.203, -1.0148, 0.0322, 0.6609, 0.8187, -0.1502, -2.7076, -4.9818, -21.7906, -26.9626, -22.7394],
    [-0.2433, -1.8843, -3.1613, -3.286, -2.5667, 0.4382, -0.9419, 0.0665, 0.9644, 1.5562, 1.1607, -0.2732, -2.5505, -21.0075, -31.9361, -25.3187],
    [-0.1703, -1.1988, -2.0388, -2.3423, -2.2507, -1.3414, -0.1422, -0.3743, -0.3294, 0.1155, 0.7375, 0.4599, -0.1581, -12.3394, -15.5415, -6.1728],
    [-0.124, -0.7267, -1.1184, -1.3611, -1.4229, -1.5416, 0.4805, -0.2562, -1.016, -1.6348, -1.7411, -1.596, -1.8556, -6.553, -7.1755, -5.3046],
    [-0.406, -1.3869, -2.0313, -1.9253, -1.6175, -0.8558, 0.9405, -0.3821, -1.6778, -2.8467, -3.3, -3.5775, -3.8538, -4.8396, -4.8544, -2.5311],
    [-0.6642, -1.6966, -2.1967, -1.7694, -1.1004, -0.1173, 1.2067, -0.4586, -1.6702, -2.3412, -2.7042, -2.9025, -3.3005, -3.5923, -3.7391, -2.1526],
    [-0.6023, -0.9918, -0.7776, 0.11, 0.8076, 1.4655, 1.9386, 0.6816, -0.7992, -2.0285, -2.3431, -2.2742, -3.1227, -2.963, -3.5221, -2.283],
    [-0.392, 0.1213, 0.9673, 1.9431, 2.3717, 2.5042, 1.9671, 0.5168, -0.6849, -1.8665, -3.5856, -4.1636, -3.9128, -3.9808, -4.2763, -3.3544],
    [-0.3287, 0.1022, 0.5081, 0.6944, 0.5153, 0.2351, 0.0165, 0.1437, 0.6284, 1.458, 1.5656, 0.7435, -1.2226, -5.6556, -6.7952, -4.3742],
    [-0.3464, -0.4306, -0.5547, -0.5854, -0.6417, -0.5744, -0.3684, 0.152, 1.0402, 2.2392, 2.7373, 2.2273, 1.3884, 0.7409, 0.2827, 0.016],
    [-0.1475, 0.2921, 0.6682, 0.9227, 1.0683, 1.2152, 1.4598, 1.9356, 2.6031, 3.515, 4.3737, 4.3961, 3.1916, 1.4451, -1.1463, -0.4249],
    [0.3702, 1.868, 2.9435, 3.3343, 3.4451, 3.4905, 3.5342, 3.6672, 3.8678, 4.3177, 5.2039, 5.9444, 5.1384, 2.8523, -1.3396, -3.5054],
    [0.3978, 1.8373, 3.0044, 3.5693, 3.8142, 3.9243, 3.9764, 3.971, 3.8855, 3.9108, 4.2866, 4.7258, 3.9851, 1.7526, -1.8184, -3.619],
    [0.2685, 0.7337, 1.2524, 1.7196, 2.0655, 2.3268, 2.5759, 2.7651, 2.747, 2.5365, 2.2668, 2.0219, 1.4397, 0.3, -1.7637, -2.6815],
    [0.7099, 1.0883, 1.0776, 0.9854, 0.8634, 0.7222, 0.5539, 0.3989, 0.3363, 0.3829, 0.4096, 0.3926, 0.318, 0.1064, -0.753, -1.1374],
    [-0.0461, -0.1962, -0.7857, -1.4898, -1.9342, -2.1726, -2.3025, -2.2356, -1.8489, -1.1128, -0.3956, -0.1397, -0.0649, 0.1205, 0.1839, 0.4144],
])
# fmt: on


def _corner(s, h):
    a = _AROUND(np.clip(s, 470.0, _LENGTH))
    b = _DOWN(np.clip(h, 0.0, 372.0))
    return np.einsum("...i,ij,...j->...", a, _ROLL_MM, b)


# The crease above the reflector swings down towards the vertical lip.
# It continues past the cut and into the painted wheel return.
_CREST = CubicSpline(
    [470, 531, 584, 675, 758, 822, 866, 896, 924, 947, 1000, 1100, 1190],
    [584.3, 582.9, 580.8, 577.5, 574.0, 570.9, 565.8, 559.2, 551.1, 544.6, 536.5, 535.0, 542.0],
)


def _crest(s, z):
    dz = z - _CREST(np.clip(s, 470.0, 1190.0))
    # Quarter round into the opening, pinching down towards the plate.
    size = ease(s, 490.0, 598.0) * (1.0 - ease(s, 944.0, 1123.0))
    grain = 1.0 - ease(s, 705.0, 875.0)
    rise = 0.26 + 0.65 * ease(s, 765.0, 879.0)
    rise *= np.exp(-(((dz - 4.1 - 3.1 * grain) / (8.8 + 3.1 * grain)) ** 2))
    return rise * size


def _sections(w, z):
    """Untrimmed half of the fascia at the chosen station and elevation."""
    # Use a fixed transition across the upper cap. The change to the
    # wheel-side return is contained entirely in the outlet aperture.
    cut = ease(w, _inner(z) + 1, _outer(z) - 1)
    upper = ease(w, 650, 936) ** 2
    lift = ease(w, 735, 917)
    transition = ease(z, 534 - 11 * lift, 560 - 20 * lift)
    mix = cut + (upper - cut) * transition
    inner, outer = _inboard(w, z), _outboard(w, z)
    h = shoulder(w / _LENGTH)[..., 2] - z
    run = 9 + 88 * ease(w, 555, 833) - 49 * ease(w, 731, 867)
    roll = run * (1 - np.exp(-h / run)) - 9 * (1 - np.exp(-h / 9))
    inner -= _recede(w / _LENGTH) * (0.302 * transition * roll)[..., None]
    p = inner + (outer - inner) * mix[..., None]
    fall = -0.201 * h * np.exp(-h / 10.25)
    fall += 1.02 * ease(h, 2.0, 59.0) * (1.0 - ease(h, 59.0, 184.0)) * ease(w, 717.0, 852.0)
    p += _recede(w / _LENGTH) * (_round(w) * fall + _corner(w, h))[..., None]
    # The outer elbow of the duct flares into the transition below the lamps.
    side = ease(w, 679.0, 966.0) * (1.0 - ease(w, 966.0, 1330.0))
    u = h / 389.0
    shell = 6.75 * u * (1.0 - u) ** 2 * (1.0 - np.exp(-h / 22.0))
    offset = vec(1.75, -3.95 + 1.28 * ease(z, 411.0, 566.0), 0.0)
    flare = shell[..., None] * vec(-3.2, 16.0, 0.0) + ease(h, 0.0, 107.0)[..., None] * offset
    p += (side * mix)[..., None] * flare
    p -= _recede(w / _LENGTH) * _crest(w, z)[..., None]
    return p


# Depth of the return as the panel turns above the reflector. Its tangent
# dies away at the lip and at the joint with the upper bumper.
_CAP_DEPTH = CubicSpline(
    [528.0, 545.0, 563.0, 574.0, 585.0, 600.0, 615.0, 628.0, 639.0, 648.0],
    [0.0, 3.6, 11.2, 12.74, 12.65, 11.2, 8.05, 4.75, 1.62, 0.0],
    bc_type="clamped",
)


def panel(s, z):
    """Round the side of the bumper from the mouth into the wheel arch."""
    s, z = np.broadcast_arrays(s, np.asarray(z, dtype=float))
    w = np.abs(s)
    p = _sections(w, z)
    start = _outer(z)
    # The outer strip of paint rolls away from the aperture quickly. Join
    # the wheel opening with a continuous tangent in each horizontal slice.
    use = (w > start - 8.0) & (z < 616.0)
    if np.any(use):
        edge, h = start[use], z[use]
        lip = _sections(edge, h)
        arch_side = _sections(np.full_like(h, _LENGTH), h)
        prev = _sections(np.full_like(h, _LENGTH - 0.16), h)
        slope = (arch_side[:, 1] - prev[:, 1]) / (arch_side[:, 0] - prev[:, 0])
        # Match the curvature in longitudinal distance. A uniform change
        # of station covers less distance as the bumper turns the corner.
        x = p[..., 0][use]
        delta = arch_side[:, 0] - lip[:, 0]
        along = x - lip[:, 0]
        along = np.where(along < 0.0, 4.0 * np.tanh(along / 4.0), along)
        t = np.minimum(along / delta, 1.0)
        tail = (1.0 - t) ** 2
        # The turn softens as it meets the elbow below the reflector.
        depth = np.clip((525.0 - h) / (525.0 - _FOOT), 0.0, 1.0)
        roll = 9.25 + 9.6 * depth + 7.8 * depth**2
        y0 = lip[:, 1] + 0.03
        rise = arch_side[:, 1] - y0 - slope * delta
        y = y0 + slope * along + rise * (1.0 - tail)
        y += roll * tail * (1.0 - np.exp(-along / 9.8))
        # The cubic has unit peak height and vanishes at both ends.
        y -= 1.24 * (6.75 * t * tail)
        # Stop just inside the opening so the wall below the lamp retains
        # the same attachment, then blend up to the painted cap above it.
        hinge = ease(w[use] - edge, 0.0, 139.0)
        blend = ease(w[use] - edge, -8.0, -0.18) * (
            1.0 - ease(h, 498.0 + hinge * 35.0, 546.0 + hinge * 70.0)
        )
        p[..., 1][use] += blend * (y - p[..., 1][use])
        p[..., 0][use] -= (blend * 3.95) * np.exp(-along / 68.0) * tail
    # Draw the cap in above the outer crease. The cheek of the lamp
    # rolls gently out before meeting the edge of the vertical cut.
    rim = np.maximum(0.0, 1.0 - ((w - 985.0) / 230.0) ** 2) ** 3
    fall = _CAP_DEPTH(np.clip(z, 528.0, 648.0))
    p += (rim * fall)[..., None] * _recede(w / _LENGTH)
    return p * vec(1, np.where(s < 0, -1, 1), 1)


def _sample(f, a, b, step=6):
    return f(np.linspace(a, b, 1 + int(np.ceil(abs(b - a) / step))))


def _curve(*controls, n):
    """Sample a Bezier curve with both endpoints."""
    p = np.asarray(controls, float)
    t = np.linspace(0, 1, n + 1)[:, None, None]
    for _ in range(len(p) - 1):
        p = (1 - t) * p[..., :-1, :] + t * p[..., 1:, :]
    return p[:, 0]


def _chain(*paths):
    return np.vstack([v[:-1] for v in paths] + [paths[-1][-1:]])


def _rounded(a, b, lo, hi, r, steps=(24, 8, 24, 8), corner=6):
    """Round the corners of a symmetric trapezoid, starting at its sill."""
    p = np.array([[-a, lo], [a, lo], [b, hi], [-b, hi]])
    r = np.broadcast_to(np.array(r)[..., None], (4, 1))
    u = p + unit(np.roll(p, 1, axis=0) - p) * r
    v = p + unit(np.roll(p, -1, axis=0) - p) * r
    return np.vstack(
        [
            q[:-1]
            for i in range(4)
            for q in (
                _curve(u[i], p[i], v[i], n=corner),
                _curve(v[i], u[(i + 1) % 4], n=steps[i]),
            )
        ]
    )


def _project(path):
    return panel(*path.T)


def _face_normal(path):
    return -normal_uv(panel, *path.T)


_QUARTER_ARC = np.linspace(0.0, np.pi / 2, 8)[:, None, None]


def _lower_return(car, a, radius, depth):
    """A rolled edge from the painted front to the inner plastic surround."""
    p = _project(a)
    outward = _face_normal(a)
    cross = unit(np.cross(outward, np.gradient(p, axis=0)))
    # Follow the bend with independent normals at each ring. In particular
    # the rim must leave the face tangent at every station.
    angle = _QUARTER_ARC
    normals = np.cos(angle) * outward + np.sin(angle) * cross
    rows = p + radius * (normals - outward)
    rows = np.concatenate((rows, [rows[-1] - (depth - radius) * outward]))
    normals = np.concatenate((normals, normals[-1:]))
    car.grid(car.paint, rows, n=normals, mirror=True)
    return rows, normals


def lower_line():
    """Lower paint edge, from the rear centre to each side of the outlet."""
    inner = _chain(
        _curve([0, 406], [326, 406], [499, 394.6], [568, 389.5], n=80),
        _curve([568, 389.5], [599, 387.2], [610, 388.5], [626, 374.7], n=13),
        _curve([626, 374.7], [706, 302.4], n=26),
        _curve([706, 302.4], [717, 292.4], [730, 289.6], [761, 289.0], n=13),
        _curve([761, 289.0], [874, 286.8], [_inner(_FOOT), _FOOT], n=55),
    )
    outer = _curve([_outer(_FOOT), _FOOT], [1090, 266.7], [1244, 260.5], [_LENGTH, 258], n=49)
    return inner, outer


def _duct_boundary():
    """A single cut, ending on the sill, for reflector and wheel-house vent."""
    return _chain(
        _sample(lambda z: vec(_inner(z), z), _FOOT, 521.4, 3.2),
        _curve([_inner(521.4), 521.4], [881, 523.5], [741, 529.05], [614, 537.7], n=69),
        _curve([614, 537.7], [603.6, 538.4], [597.6, 542.3], [591.8, 548.9], n=8),
        _curve([591.8, 548.9], [573, 572], n=5),
        _curve([573, 572], [565, 580.4], [572, 581.2], [583, 580.8], n=8),
        _curve([583, 580.8], [666, 577.5], [758, 575.0], [821, 570.9], n=40),
        _curve([821, 570.9], [862, 568.25], [900.8, 561.9], [922.3, 548.55], n=25),
        _curve([922.3, 548.55], [933.5, 541.6], [937.9, 534.8], [_outer(524), 524], n=12),
        _sample(lambda z: vec(_outer(z), z), 524, _FOOT, 3.2),
    )


def _duct_roll():
    # The outside edge continues over the elbow, thinning into the bezel.
    q = _duct_boundary()
    s, z = q.T
    i = np.argmax(s < 880)
    side = ease(s, 793.0, 925.0) * (np.arange(len(s)) > np.argmin(s))
    lead = (1.0 - ease(z, 501.0, 521.4)) * (np.arange(len(s)) < i)
    radius = 1.14 + 3.86 * side + 1.13 * lead
    n = _face_normal(q)
    p = _project(q)
    t = unit(np.cross(n, np.gradient(p, axis=0)))
    a = _QUARTER_ARC
    normals = np.cos(a) * n + np.sin(a) * t
    layers = p + radius[None, :, None] * (normals - n)
    rim = layers[-1] - (4.8 + 0.1 * side)[:, None] * n
    return layers, normals, rim


def _duct_rails():
    layers, _, rim = _duct_roll()
    return layers[-1], rim


def _heel(car, lip, side, lower, down, flip):
    """Join the two fillets at the foot of the outlet over their common apex."""
    point, up = lip[0], side[0]
    t = np.linspace(0.0, 1.0, 13)[:, None]
    run = unit((1.0 - t) * side[-1] + t * down[-1])
    u = ease(t)
    a = (lip[-2] - point) @ side[-1]
    b = (lower[-2] - point) @ down[-1]
    radius = a + u * (b - a)
    end_a = (lip[-2] - lip[-1]) @ up
    end_b = (lower[-2] - lower[-1]) @ up
    depth = end_a + u * (end_b - end_a)
    angles = _QUARTER_ARC[1:]
    normals = np.cos(angles) * up + np.sin(angles) * run
    rows = point + radius * (normals - up)
    rows = np.concatenate((rows, [rows[-1] - depth * up]))
    normals = np.concatenate((normals, [run]))
    # Only one vertex belongs at the apex. A collapsed grid row would
    # produce degenerate triangles on both sides after compression.
    j = np.arange(len(t) - 1)
    fan = np.column_stack([np.zeros_like(j), j + 1, j + 2])
    car.layer(
        car.paint,
        np.vstack([point, rows[0]]),
        fan,
        np.vstack([up, normals[0]]),
        mirror=True,
        flip=flip,
    )
    car.grid(car.paint, rows, n=normals, mirror=True, flip=not flip)


def _painted_rim(car, inner, outer):
    layers, normals, rim = _duct_roll()
    layers = np.concatenate((layers, [rim]))
    normals = np.concatenate((normals, normals[-1:]))
    car.grid(car.paint, layers, n=normals, mirror=True)
    for j, k, (bottom, down) in ((0, -1, inner), (-1, 0, outer)):
        _heel(car, layers[:, j], normals[:, j], bottom[:, k], down[:, k], flip=j == -1)


def _access(a):
    return vec(-393 + 22.8 * np.cos(a), 475 + 22.8 * np.sin(a))


def _cover(car, ring):
    """Flush relief of the towing point in the right-hand painted cheek."""
    centre = np.array([-393.0, 475.0])

    def at(r, d):
        path = centre + r / 22.8 * (ring - centre)
        return _project(path) - d * _face_normal(path)

    car.use("GT3_GT3_Rear_Bumper_Cover_Seam_Black_Duct")
    car.grid(car.seal, [at(22.8, 0), at(22.5, 0.4), at(22.5, 1.3), at(21.1, 1.3)], loop=True)
    car.use("GT3_GT3_Rear_Bumper_Cover_Lugano_Blue_Q5G")
    rows = [
        at(21.5, 1.8),
        at(21.5, 0.7),
        at(21.1, 0.3),
        at(20.3, 0.15),
        at(10, 0.15),
        at(0.4, 0.15),
    ]
    car.grid(car.paint, rows, loop=True, flip=True)
    _cap(car, car.paint, rows[-1], -X)


def _cap(car, mat, path, normal):
    """Close a convex end, controlling its winding independently of the sweep."""
    p = np.asarray(path)
    q = np.vstack((p.mean(axis=0), p))
    idx = np.arange(1, len(q))
    f = np.column_stack((idx * 0, idx, np.roll(idx, -1)))
    if np.cross(q[1] - q[0], q[2] - q[0]) @ normal < 0:
        f = f[:, ::-1]
    car.layer(mat, q, f, np.tile(unit(normal), (len(q), 1)))


def _plate_opening():
    return _rounded(364, 310, 426.5, 599, [18, 18, 41, 41], (92, 25, 78, 25), 9)


def apron(car):
    a, b = lower_line()
    duct = _duct_boundary()
    rim = _sample(lambda z: vec(_LENGTH, z), 258, 648)
    half = _chain(a, duct, b, rim)
    s = np.linspace(_LENGTH, -_LENGTH, 369)
    crown = vec(s, 653 - 5 * (s / _LENGTH) ** 2)
    boundary = _chain(half, crown, half[::-1] * [-1, 1])[:-1]
    plate = _plate_opening()
    cover = _access(np.arange(64) * (2 * np.pi / 64))
    extra = [crown + [0, -k] for k in (1.65, 3.4, 5.1, 6.9, 8.8, 11, 13.5, 16.4, 20, 24.7, 30.0)]
    extra.extend(
        _sample(lambda s: vec(sign * s, 371.1 - 0.011 * (s - 730) + k), 660, 909, 7)
        for sign in (-1, 1)
        for k in (-9, -4, -2, 0, 2, 4, 9)
    )
    for sign in (-1, 1):
        for k in (-9, -5, -2.5, 0, 2.5, 5, 9):
            extra.append(_sample(lambda z: vec(sign * (_inner(z) - 62 + k), z), 285, 508, 5))
    extra.extend(
        _sample(lambda s: vec(sign * s, _CREST(s) + k), 510, 1120, 5.25)
        for k in (-9.0, -6.0, -3.0, 0.0, 3.0, 6.0, 9.0, 12.0, 15.0, 19.0)
        for sign in (-1, 1)
    )
    q, f, rings = triangulate(boundary, [plate, cover], 7.5, extra=extra)
    car.use("GT3_Body_Shell_Rear_Apron")
    car.layer(car.paint, _project(q), f, _face_normal(q), flip=True)
    inner = _lower_return(car, a, 3.8, 14)
    outer = _lower_return(car, b, 2.1, 11)
    _painted_rim(car, inner, outer)
    _recess(car, rings[1])
    _cover(car, rings[2])


def _recess(car, ring):
    # Narrow fillet at the rear edge, generous inside radius at the back
    # wall. The opening is trapezoidal even though the number plate is not.
    p = _project(ring)
    n = _face_normal(ring)
    d = unit(np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0))
    c = unit(np.cross(d, n))
    # The upper and side returns roll into a lightly raked back wall.
    # The sill is shallower at its corners where the bumper curves away.
    u = (p[:, 2] - 426.5) / 172.5
    y = p[:, 1] * (0.879 + 0.031 * u)
    z = p[:, 2] + 11.6 - 22 * u

    def back(y, z):
        dz = z - 499
        return vec(-2222 + dz * (0.139 - 0.000118 * dz), y, z)

    wall = back(y, z)
    slope = 0.139 - 0.000236 * (z - 499)
    inward = unit((wall - [0, 0, 508]) * [0, 0.005, 0.012])
    inward[..., 0] = slope * inward[..., 2]
    edge = p + 2.4 * (c - n)
    direction = wall - edge
    lift = (1.0 - ease(p[:, 2], 426.5, 444))[:, None] * Z
    rows = [
        p,
        p + 1.2 * c - 0.3 * n,
        p + 2 * c - 1.4 * n,
        edge,
        edge + 0.13 * direction + 1.6 * lift,
        edge + 0.33 * direction + 2.0 * lift,
        edge + 0.54 * direction + 0.4 * lift,
        edge + 0.69 * direction - 0.7 * inward - 0.2 * lift,
        edge + 0.84 * direction - 2.8 * inward,
        edge + 0.95 * direction - 6.6 * inward,
        edge + 0.99 * direction - 10.1 * inward,
        back(*(wall - 14 * inward)[:, 1:].T),
        back(*(wall - 18 * inward)[:, 1:].T),
    ]
    car.grid(car.paint, rows, loop=True, flip=True)
    uv, f, _ = triangulate(rows[-1][:, 1:], [], 13.0)
    car.layer(car.paint, back(*uv.T), f, -normal_uv(back, *uv.T), flip=True)


def _plate_skin(r, inset):
    yz = _rounded(256 - r, 256 - r, 444 + r, 557 - r, 9.5 - r)
    y, z = yz.T
    return vec(-2243 + (z - 497) * 0.050 + inset, y, z + 3)


def registration(car):
    car.use("GT3_GT3_Rear_License_Plate_Edge_Black_Duct")
    trim = car.coat("Rear_Plate_Gasket", [0.021, 0.039, 0.074], 0.15, 0.39)
    rows = [
        _plate_skin(r, d)
        for r, d in (
            (2.1, 7),
            (0, 5),
            (0, 1.45),
            (0.50, 0.35),
            (1.25, 0),
            (2.35, 0.30),
            (3.1, 1.45),
        )
    ]
    car.grid(trim, rows, loop=True)
    _cap(car, trim, rows[0], X)
    # Concealed spacer pads behind the display plate follow the rake
    # of the panel and keep the thin blue edge clear of the paint.
    for sign in (-1, 1):
        for height in (479, 527):
            plate = -2243 + 0.050 * (height - 500)
            seat = -2222 + 0.139 * (height - 499)
            car.disc(
                trim, [(seat + plate) * 0.5 + 4, sign * 210, height], X, 13, seat - plate, 20, 0.8
            )
    car.use("GT3_GT3_Rear_License_Plate_Rear_Display_Pla")
    m = car.g["materials"][car.mats["Rear_Display_Plate_Blue"]]
    m["pbrMetallicRoughness"].update(baseColorFactor=[0.072, 0.113, 0.199, 1], roughnessFactor=0.56)
    m["emissiveFactor"] = [0.012, 0.014, 0.017]
    car.g["materials"][car.mats["Plate_Print"]]["emissiveFactor"] = [0.36, 0.37, 0.39]
    face = _plate_skin(3.2, 1.4)
    _cap(car, car.mats["Rear_Display_Plate_Blue"], face, [-1, 0, 0.048])
    car.use("GT3_GT3_Rear_License_911_Plate_Print")
    p, n, f, m = car.get(car.name)
    p = p.copy()
    p[:, 2] -= 10.5
    p[:, 0] += -23.15 - 0.032 * (p[:, 2] - 500)
    car.layer(m, p, f, n)


def camera(car):
    car.use("GT3_GT3_Rear_Plate_Camera_Black_Duct")
    trim = car.mats["Gloss_Black_Trim"]
    rows = [
        _rounded(13 + r, 16 + r, 583 - r, 594 + r, 3.5, (8, 4, 8, 4), 5)
        for r in (3.0, 3.0, 1.0, 0.0)
    ]
    profile = [
        vec(d + 0.40 * (590 - r[:, 1]), *r.T) for d, r in zip((-2225, -2251, -2265, -2267), rows)
    ]
    car.grid(car.black, profile, loop=True)
    _cap(car, car.black, profile[-1], [-1, 0, -0.4])
    axis = unit(np.array([-1.0, 0, -0.40]))
    center = np.array([-2265.0, 0.0, 588.7])
    car.ring(trim, center + axis * 1.7, axis, 5.3, 4.0, 1.8, 24)
    car.disc(car.mats["Rear_Graphite"], center + axis * 2.9, axis, 3.8, 1.3, 24, 0.5)
    car.disc(trim, center + axis * 3.4, axis, 2.7, 0.9, 24, 0.4)
    for sign in (-1, 1):
        car.box(car.seal, [-2238.0, sign * 161.0, 592.6], [19, 48, 3], 0.8)
        car.box(car.mats["Rear_Graphite"], [-2238.0, sign * 161.0, 591.0], [13, 41, 1.2], 0.4)


def _outlet_strip(car, trim, edge, lip, rim, outer):
    """Continue the paint flange with a small rolled black bead and a duct wall."""
    along = unit(np.gradient(lip, axis=0))
    deep = unit(rim - lip)
    across = unit(np.cross(deep, along)) * (1 if outer else -1)
    if outer:
        weight = (0.25 + 0.75 * ease(edge[:, 0], 846.0, 880.0))[:, None]
        section = [
            (0.0, 0.0),
            (0.055, 0.67),
            (0.095, 1.24),
            (0.18, 1.85),
            (0.31, 2.26),
            (0.51, 2.39),
            (0.74, 2.28),
            (0.93, 1.95),
            (1.04, 1.38),
            (1.095, 0.58),
        ]
    else:
        weight = 1.0
        section = [(0.0, 0.0), (0.10, 0.5), (0.08, 1.15), (0.1, 1.85), (0.2, 2.8)]
    bead = [lip + f * (rim - lip) + r * weight * across for f, r in section]
    if not outer:
        # Keep a clear opening where the channel converges into the sill.
        foot = 1.0 - ease(edge[:, 1], _FOOT, _FOOT + 46)
        bead = [bead[0]] + [r + foot[:, None] * (rim - lip) * 1.07 for r in bead[1:]]
    car.grid(trim, bead, mirror=True, flip=outer)
    return bead[-1]


def _outlet_bay(car, liner, wall, lip, rim, left, right, cut):
    """Continue the two rails up behind the reflector and into the wheel house."""
    _, corner, start, span, _, arc = cut
    shelf = rim[corner : start + 1] + 15.0 * X - 3.2 * Y
    turn = _reflector_turn(arc)[::-1]
    roof = np.vstack([left[-1], shelf, turn, right[-1]])

    def back(p, shift):
        depth = -1820.0 + 0.23 * (515.0 - p[:, 2]) - p[:, 0]
        return p + depth[:, None] * (X - shift * Y)

    # Indirect light fades as the panels run into the duct.
    shade = []

    def channel(p, q, flip=False):
        a = np.linalg.norm(q - p, axis=1)
        rows = [p + (k / a)[:, None] * (q - p) for k in (0.0, 8.0, 19.0, 36.0)] + [q]
        levels = np.array([255, 250, 232, 90, 25], np.uint8)
        shade.extend([np.repeat(levels, len(p))] * 2)
        car.grid(wall, rows, mirror=True, flip=flip)

    a = back(left, 0.050)
    b = back(right, 0.018)
    c = back(roof, 0.035)
    c[0], c[-1] = a[-1], b[-1]
    channel(left, a)
    channel(right, b, True)
    tint = np.concatenate(shade)
    car.restore[car.name, wall] = {"color": np.stack([tint] * 3, axis=-1)}

    # Dark end caps under the two ends of the curved reflector housing.
    car.use("GT3_Rear_AirCurtain_Black_Duct")
    seat = _reflector_back(*arc.T)
    for k, point, tip in [(0, right[-1], span.stop - 1), (-1, shelf[-1], start)]:
        path = [lip[tip], rim[tip], point]
        nose = seat[k]
        strip = np.array([nose, nose + 2.6 * X - 1.2 * Y, turn[-1 - k]])
        car.grid(liner, [path, strip], mirror=True, flip=k == 0)

    # A horizontal transition strip between the housing and upright insert.
    q = np.array([lip[corner], rim[corner], shelf[0]])
    t = np.linspace(0, 1, 3)[:, None]
    p = left[-1] + t * (14.0 * X - 0.70 * Y)
    car.grid(liner, [q, p], mirror=True)

    # Keep both horizontal limits closed. The lower edge continues eight
    # millimetres below the paint and tucks into the black diffuser step.
    creases = [0, 1, len(shelf), len(shelf) + 1, len(roof) - 2, len(roof) - 1]
    for i, j in zip(creases, creases[1:]):
        if i < j:
            car.grid(liner, [roof[i : j + 1], c[i : j + 1]], mirror=True)
    # Follow the lower painted return around the inside of the corner.
    # This leaves room for the bottom roll before the black sill.
    t = np.linspace(0.0, 1.0, 10)
    floor = np.linspace(left[0], right[0], len(t))
    floor[:, 0] = left[0, 0] + (right[0, 0] - left[0, 0]) * t**3
    car.grid(liner, [floor, np.linspace(a[0], b[0], len(t))], mirror=True, flip=True)
    car.grid(
        liner, [floor, floor - 2.0 * Z + 1.4 * X, floor - 8.0 * Z + 11.0 * X - 2.8 * Y], mirror=True
    )

    boundary = np.vstack([a, c[1:-1], b[::-1]])
    yz, f, _ = triangulate(boundary[:, 1:], [], 10.0)
    y, z = yz.T
    car.layer(liner, vec(-1820.0 + 0.23 * (515.0 - z), y, z), f, flip=True, mirror=True)


def _outlet_blade(car, mat, inner, outer, h):
    """The shallow airfoil has a rolled nose and a gentle rise into the channel."""
    p = np.array(
        [
            [0.0, -1.32],
            [0.03, 1.41],
            [0.18, 2.25],
            [0.58, 2.94],
            [1.35, 3.36],
            [2.67, 3.43],
            [6.9, 3.63],
            [17.0, 3.81],
            [30.5, 3.91],
            [31.5, 3.54],
            [31.9, 2.95],
            [31.9, -1.88],
            [31.35, -2.52],
            [30.0, -2.71],
            [16.5, -3.2],
            [5.0, -3.45],
            [2.5, -3.35],
            [1.15, -3.1],
            [0.42, -2.74],
            [0.09, -2.13],
        ]
    )
    p[:, 1] *= 1.073
    width = np.linspace(-0.006, 1.006, 10)[:, None]
    z = h + p[:, 1] + 1.29 * (width - 0.5) + 0.52 * width * (1.0 - width)
    distance = 3.8 + p[:, 0] + 1.2 * (width - 0.5) ** 2
    a = inner(z) + distance[..., None] * (X - 0.050 * Y)
    b = outer(z) + distance[..., None] * (X - 0.018 * Y)
    car.grid(mat, a + width[..., None] * (b - a), loop=True, mirror=True)
    # Light falls off across the upper face as it turns under the bumper.
    factor = 1.0 - 0.95 * ease(p[:, 0], 0.6, 11.6)
    factor = factor * (1.0 - 0.12 * ease(np.abs(width - 0.5), 0.26, 0.51))
    return np.rint(factor[..., None] * [242, 250, 255]).astype(np.uint8).reshape(-1, 3)


def outlets(car):
    """Twin rear wheel-house outlets below the corner reflectors."""
    car.use("GT3_Rear_AirCurtain_Aero_Matte_Black")
    trim = car.coat("Rear_Outlet_Bead", [0.038, 0.041, 0.047], metal=0.07, rough=0.53)
    wall = car.coat("Rear_Outlet_Wall", [0.040, 0.042, 0.047], metal=0.0, rough=0.79)
    for m, level in [(trim, 0.48), (wall, 0.24)]:
        car.g["materials"][m]["extensions"] = {"KHR_materials_specular": dict(specularFactor=level)}
    mat = car.coat("Rear_Outlet_Liner", [0.012, 0.013, 0.016], 0.0, 0.91)
    car.g["materials"][mat]["extensions"] = {"KHR_materials_specular": dict(specularFactor=0.025)}
    cut = _reflector_cut()
    edge, corner, _, span, _, _ = cut
    lip, rim = _duct_rails()
    a, b = slice(None, corner + 1), slice(None, span.stop - 2, -1)
    left = _outlet_strip(car, trim, edge[a], lip[a], rim[a], False)
    right = _outlet_strip(car, trim, edge[b], lip[b], rim[b], True)
    _outlet_bay(car, mat, wall, lip, rim, left, right, cut)
    car.use("GT3_Rear_AirCurtain_Rear_Corner_Louv")
    blade = car.mats["Rear_Corner_Louvre_Satin"]
    material = car.g["materials"][blade]
    material["pbrMetallicRoughness"].update(
        baseColorFactor=[0.081, 0.080, 0.079, 1], metallicFactor=0.0, roughnessFactor=0.65
    )
    material["extensions"] = {"KHR_materials_specular": dict(specularFactor=0.147)}
    inner = CubicSpline(left[:, 2], left)
    open_side = right[: np.argmax(right[:, 2] > 531.0)]
    outer = CubicSpline(open_side[:, 2], open_side)
    shades = []
    for height in (338.5, 396.0, 453.5, 511.0):
        colors = _outlet_blade(car, blade, inner, outer, height)
        shades.extend([colors, colors])
    car.restore[car.name, blade] = {"color": np.vstack(shades)}


def _red():
    """Unrolled face of the unlit reflector, above the black lower rail."""
    return _chain(
        _curve([590.0, 576.0], [670, 573.4], [750, 569.3], [799, 565.1], n=56),
        _curve([799, 565.1], [833.0, 562.1], [869.3, 551.6], [884.8, 536.8], n=21),
        _curve([884.8, 536.8], [887.5, 534.2], [887.0, 532.6], [882.8, 532.7], n=7),
        _curve([882.8, 532.7], [813, 534.3], [693, 539.85], [635.2, 543.6], n=58),
        _curve([635.2, 543.6], [618.8, 544.6], [607.8, 548.9], [601.8, 555.5], n=12),
        _curve([601.8, 555.5], [587.6, 570.1], n=8),
        _curve([587.6, 570.1], [584.8, 573.0], [585.8, 576.1], [590.0, 576.0], n=7),
    )[:-1]


def _lens_position(s, z, *, front=True):
    """The clear cover has a gentle crown over the recessed prisms."""
    s, z = np.broadcast_arrays(s, z)
    p = _inboard(s, z, bevel=False)
    height = (z - 559.9 + 0.051 * (s - 580.0)) / 17.0
    rise = (z - 536.0 + 0.046 * (s - 610.0)) / 43.0
    reach = (2.1 + 10.1 * ease(s, 570.0, 852.0)) * rise
    crown = 4.80 * ease(s, 568.0, 690.0) * (1.0 - ease(s, 768.0, 897.0))
    inset = 1.8 * ease(s, 850.0, 918.0) * (1.0 - rise)
    depth = 2.90 + 0.85 * height**2 + inset - reach - crown
    if front:
        # Keep the backing inside the housing and bring the lower face
        # of the lens forward until it sits just behind the rolled seal.
        depth -= (3.65 + 4.94 * ease(s, 592.0, 755.0)) * (1.0 - rise)
    return p + _recede(s / _LENGTH) * depth[..., None]


def _reflector_cut():
    # The vertical aperture continues above the upper vane and rolls into
    # the top of the reflector. Keep its curved, wheel-side end open.
    boundary = _duct_boundary()
    turn = np.argmin(boundary[:, 0])
    corner = np.argmin(np.linalg.norm(boundary - [_inner(521.4), 521.4], axis=1))
    start = corner + np.argmin(np.abs(boundary[corner:turn, 0] - 901.0))
    end = turn + np.argmin(np.abs(boundary[turn:, 0] - 851.0))
    span = slice(start, end + 1)
    rim = boundary[span]
    a, b = rim[-1], rim[0]
    lip = _curve(a, a + [26, -3.4], b + [6.8, 21.0], b, n=20)

    return boundary, corner, start, span, rim, lip


def _reflector_back(s, z):
    return _lens_position(s, z, front=False) + _recede(s / _LENGTH) * 7.2


def _reflector_turn(lip):
    """Common inner edge of the housing return and the vent wall."""
    return _reflector_back(*lip.T) + 25 * X - 8 * Y


def _reflector_housing(car, seal, trim):
    boundary, corner, start, span, rim, lip = _reflector_cut()
    q, f, _ = triangulate(np.vstack([rim, lip[1:-1]]), [], 5.0)
    car.layer(
        trim, _reflector_back(*q.T), f, -normal_uv(_reflector_back, *q.T), flip=True, mirror=True
    )
    mouth, foot = _duct_rails()
    contour = slice(corner, span.stop)
    path = boundary[contour]
    normal = _face_normal(path)
    tangent = np.gradient(_project(path), axis=0)
    offset = unit(np.cross(normal, tangent))
    # The radius at the inboard turn is only 2.6 mm. Pinch the seal
    # at its apex so the inner offsets remain monotone.
    width = 0.245 + 0.755 * ease(path[:, 0], 570.0, 581.0)
    offset *= width[:, None]
    n, inward = normal[start - corner :], offset[start - corner :]
    seat = _reflector_back(*rim.T)
    # A thin elastomer edge on the painted return followed by a deep
    # shadow gap. The seal follows the inner elbow without a hard corner.
    edge = mouth[span]
    car.grid(
        seal,
        [
            edge - 2.5 * n - 0.4 * inward,
            edge - 0.7 * n + 0.2 * inward,
            edge - 0.45 * n + 0.9 * inward,
            edge - 0.85 * n + 1.5 * inward,
            edge - 1.9 * n + 1.85 * inward,
            seat,
        ],
        mirror=True,
    )
    # A rounded lip along the bottom of the housing shades the painted
    # edge of the opening. It winds around the inner corner of the insert.
    rim, edge, n, inward = path, mouth[contour], normal, offset
    belt = 1.0 - ease(rim[:, 0], 780.0, 842.0)
    lower = 1.0 - ease(rim[:, 1], 546.0, 561.0)
    mask = (belt + lower - belt * lower)[:, None]
    runout = 1.0 - ease(rim[:, 0], 890.0, _inner(521.4))
    mask *= (0.45 + 0.55 * runout)[:, None]
    drop = (ease(rim[:, 0], 678.0, 819.0) * lower * runout)[:, None]
    taper = 0.61 + 0.39 * ease(rim[:, 0], 644.0, 755.0)[:, None]
    bead = [
        (-1.28, -1.55),
        (-1.33, 0.85),
        (-1.25, 1.49),
        (-0.82, 1.82),
        (0.18, 2.07),
        (1.21, 1.94),
        (2.35, 1.30),
        (2.90, 0.06),
        (3.15, -1.25),
        (3.0, -3.4),
    ]
    rows = [
        edge + (w * taper - 2.25 * drop * (3.2 - w) / 4.6) * inward + (d - 4.0 * (1.0 - mask)) * n
        for w, d in bead
    ]
    car.grid(seal, rows, mirror=True, flip=True)
    # Wall between the curved end of the housing and the air duct.
    outer = _reflector_back(*lip.T)
    car.grid(trim, [outer, outer + 2.6 * X - 1.2 * Y, _reflector_turn(lip)], mirror=True)
    run = slice(corner, start + 1)
    n = normal[: start - corner + 1]
    shelf = mouth[run]
    car.grid(
        seal,
        [shelf - 0.9 * n, foot[run], foot[run] + 15.0 * X - 3.2 * Y],
        mirror=True,
    )


def reflectors(car):
    car.use("GT3_Reflector_Gloss_Black_Trim")
    trim = car.coat("Rear_Reflector_Bezel", [0.077, 0.081, 0.091], 0.09, 0.39)
    car.g["materials"][trim]["extensions"] = {"KHR_materials_specular": dict(specularFactor=0.39)}
    seal = car.coat("Rear_Reflector_Gasket", [0.023, 0.024, 0.030], 0.04, 0.53)
    _reflector_housing(car, seal, trim)

    car.use("GT3_Reflector_Rear_Reflector_R")
    ruby = car.mats["Rear_Reflector_Red"]
    mat = car.g["materials"][ruby]
    mat["pbrMetallicRoughness"].update(
        baseColorFactor=[0.545, 0.041, 0.016, 1.0], roughnessFactor=0.235, metallicFactor=0.07
    )
    mat["emissiveFactor"] = [0.023, 0.0015, 0.00065]
    mat.setdefault("extensions", {}).setdefault("KHR_materials_clearcoat", {}).update(
        clearcoatFactor=0.38, clearcoatRoughnessFactor=0.16
    )
    q, f, rings = triangulate(_red(), [], 3.0)
    face = _lens_position(*q.T)
    normal = -normal_uv(_lens_position, *q.T)
    car.layer(ruby, face, f, normal, flip=True, mirror=True)

    # Roll the transparent cap into its groove. Use the same normal at
    # the first sample on the radius and at the edge of the clear face.
    count = len(rings[0])
    p, n = face[:count], normal[:count]
    d = unit(np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0))
    out = unit(np.cross(d, n))
    angle = np.linspace(0.0, np.pi * 0.5, 6)[:, None, None]
    radial = np.cos(angle) * n + np.sin(angle) * out
    edge = p + 1.2 * (radial - n)
    edge = np.concatenate((edge, [p + 1.2 * out - 5.8 * n]))
    car.grid(ruby, edge, n=np.concatenate((radial, [out])), loop=True, flip=True, mirror=True)

    # UVs are attached to the part so that the prismatic pattern travels
    # with the lamp during disassembly. The return darkens below its edge.
    s, z = q.T
    uv = np.c_[(s - 560.0) / 320.0, (z - 520.0 + 0.051 * (s - 720.0)) / 64.0]
    brightness = 0.89 + 0.075 * np.cos((z - 551.0 + 0.051 * (s - 720.0)) * 0.16)
    brightness *= 0.92 + 0.08 * np.cos((s + z * 1.60) * 0.72)
    color = np.rint(brightness[:, None] * [255, 242, 238]).astype(np.uint8)
    shade = np.array([1.0, 0.91, 0.72, 0.54, 0.32, 0.21, 0.11])
    side = np.rint(shade[:, None, None] * color[:count]).astype(np.uint8).reshape(-1, 3)
    side_uv = np.tile(uv[:count], (len(edge), 1))
    car.restore[car.name, ruby] = {
        "uv": np.vstack([uv, uv, side_uv, side_uv]),
        "color": np.vstack([color, color, side, side]),
    }

    car.use("GT3_Reflector_Gloss_Black_Trim")
    profile = [
        (1.16, 5.7),
        (1.17, 2.1),
        (1.40, 1.30),
        (1.80, 0.85),
        (2.40, 0.68),
        (3.15, 0.82),
        (3.56, 1.22),
        (3.82, 2.12),
        (3.85, 6.4),
    ]
    # The cap presents a broader rolled black rim at the outer corner.
    # It faces back where the red insert turns to face the wheel.
    rim = ease(q[:count, 0], 812.0, 883.0) * ease(out[:, 2], -0.84, 0.45)
    rim = rim[:, None] * Y
    rows = [p + w * out - h * n + 4.5 * ease(w, 1.45, 3.8) * rim for w, h in profile]
    car.grid(trim, rows, mirror=True, loop=True, flip=True)


def build(car):
    apron(car)
    registration(car)
    camera(car)
    outlets(car)
    reflectors(car)
    from valance_diffuser import diffuser

    diffuser(car)
