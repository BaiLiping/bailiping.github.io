"""Lower GT3 rear panels in vehicle millimetres. See coachwork.py.

The crown and wheel-opening trim curves are shared with the upper quarter.
Parameter t follows the bumper from the centre to the driver's wheel arch.
"""
import numpy as np
from scipy.interpolate import BSpline, CubicSpline
from surface import X, Y, Z, ease, unit, vec, triangulate, normal_uv


def arch(z):
    """Rearward outside edge of the painted wheel arch, plus its lower runout."""
    dz = np.asarray(z) - 361.2
    x = -1228.5 - np.sqrt(np.maximum(0, 417.0**2 - np.maximum(0, dz) ** 2))
    x -= 9.5 * (np.minimum(0.0, dz) / 103.2) ** 2
    y = 893.0 + 0.024 * dz + 0.0000865 * np.maximum(0.0, dz) ** 2
    y -= 3.5 * (np.minimum(0.0, dz) / 103.2) ** 2
    return vec(x, y, z)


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
    turn = 391.0 - 0.086 * (s - 730.0)
    depth = np.logaddexp(0.0, (turn - z) / 8.0) * 8.0
    distance -= 0.47 * depth * ease(s, 570, 950)
    root = _inner(z) - s
    facet = np.logaddexp(0.0, (50.0 - root) / 3.2) * 3.2 / 50.0
    facet *= 1 - ease(z, 526, 556)
    facet *= ease(z, 268, 384)
    return (
        top
        + _recede(t) * distance[..., None]
        - h[..., None] * Z
        + bevel * facet[..., None] * vec(17.0, -2.0, 0.0)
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
    return vec(x, y, z)


def _inner(z):
    # Lower cheek bevel meets the narrowest end of the opening.
    return 910 + 0.2 * (530 - z) + 1.92 * np.logaddexp(0.0, (390 - z) / 8.0)


def _outer(z):
    return 930 + 0.275 * (530 - z)


# Correct the radius between the rear lamps and the wheel arch. The long
# reflection in the studio views turns up toward the arch, passing just
# below the red reflector. Rows follow the perimeter, columns go down
# from the top of the bumper. The outer rows and columns are clamped
# to zero displacement and slope to preserve the neighboring seams.
def _blend(knots):
    t = np.r_[[knots[0]] * 3, knots, [knots[-1]] * 3]
    return BSpline(t, np.eye(len(t) - 4)[:, 2:-2], 3)


_AROUND = _blend(
    [
        470.0,
        557.0,
        640.0,
        717.0,
        786.0,
        855.0,
        900.0,
        943.0,
        978.0,
        1024.0,
        1080.0,
        1146.0,
        1207.0,
        1262.0,
        1306.0,
        1342.4,
    ]
)
_DOWN = _blend([0.0, 12.0, 31.0, 56.0, 86.0, 106.0, 125.0, 145.0, 180.0, 232.0, 298.0, 372.0])
_ROLL_MM = np.array(
    [
        [-1.238, -5.91, -4.978, -2.067, -0.633, -0.08, 0.081, 0.019, -0.004, 0.0],
        [0.48, -1.343, -4.164, -2.834, -0.803, -0.152, 0.116, 0.025, -0.005, 0.001],
        [0.098, -0.856, -0.695, -1.872, -0.365, 0.001, 0.166, 0.033, -0.002, 0.001],
        [0.098, -1.221, -2.22, -2.49, -0.71, -0.232, 0.01, -0.025, -0.02, -0.005],
        [0.16, -1.231, -2.452, -1.768, -0.25, -0.012, 0.055, 0.022, -0.028, -0.041],
        [0.774, 0.697, 0.978, 2.9, 1.99, 0.885, 0.401, 0.296, 0.137, -0.067],
        [0.82, -0.559, -0.552, 1.297, -0.153, 0.326, 0.465, 1.285, 0.692, -0.178],
        [1.28, 0.334, -0.229, -0.792, -1.408, -1.713, -0.816, 1.032, 1.018, -0.289],
        [-0.003, -0.179, -0.726, -0.933, -1.475, -1.338, -0.447, 1.012, 0.864, -0.308],
        [0.095, 0.079, -0.065, -0.706, -1.226, -1.24, -0.511, 1.268, 0.796, -0.296],
        [0.124, -0.09, -0.108, 0.204, -0.089, -0.01, 0.545, 1.397, 0.209, -0.117],
        [0.365, 1.401, 1.16, -0.165, -0.369, -0.258, -0.006, 0.222, 0.071, -0.064],
        [0.904, 0.396, 1.396, 1.706, 0.653, -0.191, -1.167, -0.621, 0.163, -0.084],
        [-0.02, -0.047, -4.661, -7.507, -5.959, -4.316, -1.914, -0.41, 0.117, -0.05],
    ]
)


def _corner(s, h):
    a = _AROUND(np.clip(s, 470.0, _LENGTH))
    b = _DOWN(np.clip(h, 0.0, 372.0))
    return np.einsum("...i,ij,...j->...", a, _ROLL_MM, b)


def panel(s, z):
    """Signed surface coordinates measured along the belt and from ground."""
    s, z = np.broadcast_arrays(s, z)
    w = np.abs(s)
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


def _return(car, material, a, direction, radius, depth, flip=False, mirror=False):
    """A rolled edge from the painted front to the inner plastic surround."""
    p = _project(a)
    outward = _face_normal(a)
    cross = unit(np.cross(outward, np.gradient(p, axis=0)))
    # Follow the bend with independent normals at each ring. In particular
    # the rim must leave the face tangent at every station.
    angle = np.linspace(0, 0.5 * np.pi, 6)[:, None, None]
    normals = np.cos(angle) * outward + direction * np.sin(angle) * cross
    rows = p + radius * (normals - outward)
    rows = np.concatenate((rows, [rows[-1] - (depth - radius) * outward]))
    normals = np.concatenate((normals, normals[-1:]))
    car.grid(material, rows, flip=flip, n=normals, mirror=mirror)
    return rows[-1]


def lower_line():
    """Lower paint edge, from the rear centre to each side of the outlet."""
    inner = _chain(
        _curve([0, 406], [326, 406], [480, 404], [545, 401], n=74),
        _curve([545, 401], [565, 400], [577, 397], [596, 379], n=10),
        _curve([596, 379], [683, 297], n=18),
        _curve([683, 297], [696, 285], [705, 282], [726, 281], n=10),
        _curve([726, 281], [850, 275], [_inner(268), 268], n=42),
    )
    outer = _curve([_outer(268), 268], [1130, 262], [1250, 259], [_LENGTH, 258], n=49)
    return inner, outer


def _duct_boundary():
    """A single cut, ending on the sill, for reflector and wheel-house vent."""
    return _chain(
        _sample(lambda z: vec(_inner(z), z), 268, 521.4, 5),
        _curve([_inner(521.4), 521.4], [881, 523.0], [744, 530.5], [612, 537], n=47),
        _curve([612, 537], [601, 537.7], [597, 541], [591, 548], n=8),
        _curve([591, 548], [573, 572], n=5),
        _curve([573, 572], [565, 580.4], [572, 581.2], [583, 580.8], n=8),
        _curve([583, 580.8], [666, 577.5], [758, 573], [821, 568.5], n=35),
        _curve([821, 568.5], [872, 565], [893, 561], [914, 549], n=16),
        _curve([914, 549], [925, 542], [928.9, 534], [_outer(524), 524], n=9),
        _sample(lambda z: vec(_outer(z), z), 524, 268, 5),
    )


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
        _sample(lambda s: vec(sign * s, 391 - 0.086 * (s - 730) + k), 660, 909, 7)
        for sign in (-1, 1)
        for k in (-9, 0, 9)
    )
    for sign in (-1, 1):
        for k in (-8, -4, 0, 4, 8):
            extra.append(_sample(lambda z: vec(sign * (_inner(z) - 50 + k), z), 285, 508, 5))
    q, f, rings = triangulate(boundary, [plate, cover], 7.5, extra=extra)
    car.use("GT3_Body_Shell_Rear_Apron")
    car.layer(car.paint, _project(q), f, _face_normal(q), flip=True)
    _return(car, car.paint, a, 1, 3.8, 14, mirror=True)
    _return(car, car.paint, b, 1, 2.1, 11, mirror=True)
    _return(car, car.paint, duct, 1, 0.64, 8, mirror=True)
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


def outlets(car):
    """Deep black returns with rear-facing, thin, bevelled guide vanes."""
    z = np.linspace(268, 528, 54)
    a = panel(_inner(z), z)
    b = panel(_outer(z), z)
    car.use("GT3_Rear_AirCurtain_Aero_Matte_Black")
    inner = a + normal_uv(panel, _inner(z), z) * 4.0
    outer = b + normal_uv(panel, _outer(z), z) * 4.0
    left = [inner, a + X * 35 - Y * 6, a + X * 85 - Y * 10]
    right = [outer, b + X * 47 - Y * 3, b + X * 85 - Y * 6]
    car.grid(car.seal, left, mirror=True)
    car.grid(car.seal, right, mirror=True, flip=True)
    for k in (0, -1):
        car.grid(
            car.seal, [np.asarray(left)[:, k], np.asarray(right)[:, k]], mirror=True, flip=k == 0
        )
    car.use("GT3_Rear_AirCurtain_Black_Duct")
    mat = car.coat("Rear_Outlet_Liner", [0.003, 0.0035, 0.0045], 0.0, 0.86)
    car.grid(mat, [left[-1], right[-1]], mirror=True)
    car.use("GT3_Rear_AirCurtain_Rear_Corner_Louv")
    blade = car.mats["Rear_Corner_Louvre_Satin"]
    car.g["materials"][blade]["pbrMetallicRoughness"].update(
        baseColorFactor=[0.022, 0.025, 0.028, 1], roughnessFactor=0.54
    )
    for z in (344, 401, 458, 515):
        a, b = panel(_inner(z), z), panel(_outer(z), z)
        t = np.linspace(-0.015, 1.015, 12)[:, None]
        points = a + t * (b - a) + (18 + 1.5 * t) * X
        section = np.array(
            [
                [0, -1.7],
                [0, 1.8],
                [0.45, 2.4],
                [1.3, 2.8],
                [33, 4.7],
                [35.5, 4.3],
                [36, 3.8],
                [36, -1.7],
                [35.2, -2.5],
                [33, -2.7],
                [2, -3],
                [0.58, -2.6],
            ]
        )
        rim = vec(section[:, 0], 0, section[:, 1])
        car.grid(blade, points[:, None, :] + rim, loop=True, mirror=True)


def _red():
    # The upper inboard point is the highest point on the red insert.
    # A shallow arch on both edges keeps them level in the rear view.
    return _chain(
        _curve([576, 575.5], [662, 572.4], [757, 566.4], [822, 562], n=46),
        _curve([822, 562], [848, 560], [863, 549], [876, 532], n=16),
        _curve([876, 532], [877.6, 530], [877, 528.7], [872, 529], n=6),
        _curve([872, 529], [803, 532.5], [687, 538.8], [617, 541.75], n=43),
        _curve([617, 541.75], [601, 542], [599, 544], [591, 555], n=11),
        _curve([591, 555], [574.8, 569.5], n=5),
        _curve([574.8, 569.5], [571.5, 574.0], [572.1, 575.65], [576, 575.5], n=6),
    )[:-1]


def _lens_position(s, z):
    p = _inboard(s, z, bevel=False)
    depth = 3.2 + 1.55 * (1.0 - ease(s, 814, 908))
    return (
        p
        + _recede(s / _LENGTH) * depth[..., None]
        + ease(s, 650, 902)[..., None] * vec(1.9, -1.9, 0.0)
    )


def reflectors(car):
    car.use("GT3_Reflector_Gloss_Black_Trim")
    trim = car.mats["Gloss_Black_Trim"]
    a = _duct_boundary()
    top = a[(a[:, 1] >= 521.4)]
    q, f, _ = triangulate(top, [], 7.0)

    def surround(s, z):
        return _lens_position(s, z) + _recede(s / _LENGTH) * 4.5

    p = surround(*q.T)
    car.layer(trim, p, f, -normal_uv(surround, *q.T), flip=True, mirror=True)
    foot = _project(top) - _face_normal(top) * 3.1
    car.grid(trim, [foot, surround(*top.T)], mirror=True)
    # The upper step on the inside of the vent is lined in black. Its
    # edge continues into the gloss surround before the first louvre.
    q = top[:60]
    under = _project(q)
    face = _face_normal(q)
    step = unit(np.cross(face, np.gradient(under, axis=0)))
    seal = car.coat("Rear_Reflector_Gasket", [0.012, 0.013, 0.016], 0.15, 0.42)
    car.grid(
        seal,
        [
            under - 1.35 * face + 1.8 * step,
            under - 0.25 * face + 0.41 * step,
            under + 0.31 * face + 0.57 * step,
            under + 0.52 * face + 1.6 * step,
            under - 0.15 * face + 2.8 * step,
            under - 1.65 * face + 3.4 * step,
        ],
        mirror=True,
    )
    car.use("GT3_Reflector_Rear_Reflector_R")
    ruby = car.mats["Rear_Reflector_Red"]
    mat = car.g["materials"][ruby]
    mat["pbrMetallicRoughness"]["baseColorFactor"] = [0.765, 0.102, 0.018, 1.0]
    mat["emissiveFactor"] = [0.104, 0.010, 0.001]
    red = _red()
    q, f, rings = triangulate(red, [], 2.6)
    p = _lens_position(*q.T)
    n = -normal_uv(_lens_position, *q.T)
    # The fine corrugations behind the red lens modulate its reflected
    # colour. Strength tapers off at the low, rounded outer point.
    u, v = q.T
    pattern = (np.cos(np.pi * (u + 1.50 * v) / 5.5) + 1) / 2.0
    level = (1 - pattern * (0.245 - 0.185 * ease(u, 690, 846))) * (0.87 + 0.13 * ease(v, 531, 571))
    level *= 0.92 - 0.26 * ease(u, 665, 846)
    tint = np.rint(level[:, None] * [255, 233, 208]).astype(np.uint8)
    side = np.tile(np.array([[114, 100, 92]], np.uint8), (len(rings[0]) * 4, 1))
    car.restore[car.name, ruby] = {"color": np.vstack([tint, tint, side, side])}
    car.layer(ruby, p, f, n, flip=True, mirror=True)
    k = len(rings[0])
    p, n = p[:k], n[:k]
    d = unit(np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0))
    c = unit(np.cross(d, n))
    car.grid(
        ruby,
        [p, p + 0.53 * c - 0.3 * n, p + 1.15 * c - 1.3 * n, p + c - 5.8 * n],
        mirror=True,
        loop=True,
        flip=True,
    )
    car.use("GT3_Reflector_Gloss_Black_Trim")
    car.grid(
        trim,
        [
            p + c - 3.5 * n,
            p + 1.2 * c - 1.1 * n,
            p + 1.9 * c - 0.6 * n,
            p + 2.7 * c - 0.8 * n,
            p + 3.4 * c - 1.7 * n,
            p + 3.6 * c - 5.4 * n,
        ],
        mirror=True,
        loop=True,
    )


def build(car):
    apron(car)
    registration(car)
    camera(car)
    outlets(car)
    reflectors(car)
    from valance_diffuser import diffuser

    diffuser(car)
