"""Station curves shared by the GT3 doors, sills, filler and front wings."""

import numpy as np
from scipy.interpolate import CubicSpline, RectBivariateSpline, make_interp_spline

from surface import unit, vec, X

# The oblique projection spans both the vertical door skin and the
# horizontal wing. At the circular filler recess this is its native frame.
O = np.array([910.0, 827.0, 765.0])
U = np.array([0.0, -0.6, 0.8])
N = np.array([0.0, 0.8, 0.6])


def chart(p):
    p = np.asarray(p)
    return vec(p[..., 0], (p - O) @ U)


def point(x, u, d):
    return vec(x, 827.0 - 0.6 * u + 0.8 * d, 765.0 + 0.8 * u + 0.6 * d)


def step(x, a, b):
    """Quintic blend, including curvature continuity at each end."""
    s = np.clip((x - a) / (b - a), 0.0, 1.0)
    return s**3 * (10.0 + s * (-15.0 + s * 6.0))


# Profile and longitudinal tangent at the quarter-panel join. From the
# original assembled body at X = -680 mm, through the painted sill and hip.
_JOIN = np.array(
    [
        # z    half width   dy/dx
        [130, 835.6, -0.171],
        [145, 840.6, -0.170],
        [166, 847.9, -0.161],
        [185, 852.8, -0.154],
        [205, 854.9, -0.155],
        [225, 853.8, -0.170],
        [245, 850.8, -0.187],
        [267, 847.4, -0.209],
        [300, 844.1, -0.230],
        [330, 843.6, -0.237],
        [365, 845.0, -0.232],
        [410, 847.2, -0.210],
        [460, 849.0, -0.182],
        [510, 849.2, -0.159],
        [550, 848.2, -0.148],
        [600, 845.4, -0.139],
        [650, 841.1, -0.129],
        [690, 837.0, -0.121],
        [720, 833.9, -0.116],
        [750, 831.0, -0.110],
        [767, 829.1, -0.106],
        [780, 827.2, -0.100],
        [793, 824.6, -0.093],
        [808, 820.6, -0.083],
        [823, 815.5, -0.071],
        [835, 810.5, -0.064],
        [845, 805.2, -0.064],
        [852, 800.6, -0.069],
        [858, 796.1, -0.076],
        [864, 791.0, -0.087],
        [870, 785.1, -0.105],
        [875, 779.0, -0.125],
        [880, 770.5, -0.155],
        [885, 755.9, -0.201],
    ]
)
_join = CubicSpline(_JOIN[:, 0], _JOIN[:, 1:])


# Longitudinal stations across the pressed sill (03, 05, 14 and 16).
# X, half-width of the fold, crest height and width of the reveal.
_rocker = CubicSpline(
    [
        -770,
        -680,
        -645,
        -600,
        -520,
        -410,
        -300,
        -160,
        0,
        180,
        360,
        485,
        610,
        645,
        675,
        740,
        835,
        960,
    ],
    [
        [872, 244, 10],
        [852, 242, 14],
        [847, 240, 34],
        [842, 239, 48],
        [838, 237, 58],
        [836, 235, 58],
        [834, 231, 56],
        [833, 228, 54],
        [833, 225, 50],
        [833, 222, 42],
        [835, 218, 35],
        [837, 216, 29],
        [841, 213, 22],
        [843, 212, 18],
        [846, 212, 9],
        [854, 210, 6],
        [871, 205, 5],
        [894, 200, 5],
    ],
    bc_type="natural",
)
_recess = CubicSpline(
    [
        -191,
        -104,
        -68,
        -41,
        -21,
        -8,
        -3,
        0,
        3,
        7,
        17,
        30,
        44,
        52,
        57,
        62,
        70,
        94,
        122,
        176,
        220,
        265,
        321,
        398,
        600,
    ],
    [
        48,
        12.5,
        6.6,
        3.8,
        1.9,
        0.61,
        0.12,
        0.02,
        0.22,
        0.86,
        2.62,
        4.90,
        7.36,
        8.76,
        9.49,
        9.92,
        10.05,
        9.45,
        8.16,
        5.1,
        2.8,
        1.3,
        0.1,
        0.0,
        0.0,
    ],
    bc_type="natural",
)
# Rounded relief on the rear part of the fold. The rear of the sill
# catches the studio lights from both above and behind at oblique views.
_relief = CubicSpline(
    [
        -3,
        0,
        3,
        7,
        12,
        18,
        24,
        30,
        36,
        42,
        48,
        54,
        60,
        65,
        74,
        95,
        120,
        176,
        220,
        265,
        321,
        398,
        600,
    ],
    [
        0,
        0,
        0.24,
        0.89,
        1.87,
        3.04,
        4.14,
        5.08,
        5.78,
        6.23,
        6.48,
        6.6,
        6.63,
        6.62,
        6.57,
        6.2,
        5.2,
        3.1,
        1.7,
        0.75,
        0.1,
        0.0,
        0.0,
    ],
    bc_type="natural",
)
_intensity = CubicSpline(
    [-680, -630, -590, -540, -465, -350, -235, -135, -30, 105, 230, 355, 490, 560, 645, 710, 805],
    [
        0.0,
        0.22,
        0.71,
        0.95,
        1.0,
        0.985,
        0.942,
        0.89,
        0.76,
        0.39,
        0.255,
        0.211,
        0.157,
        0.134,
        0.108,
        0.07,
        0.00,
    ],
    bc_type="natural",
)
_waist = CubicSpline(
    [-785, -680, -600, -500, -350, -130, 120, 350, 525, 635, 720, 790, 850, 940],
    [868, 849, 840.5, 838, 840, 844, 848, 852, 855, 858, 864, 873, 883, 900],
    bc_type="natural",
)


def fold(x):
    w, h, width = np.moveaxis(_rocker(x), -1, 0)
    # A shallow depression with a crisp lip and a softer upper shoulder.
    # Preserve the section slope as the reveal tapers towards the wheel.
    h -= 4.0 * step(x, 630.0, 190.0)
    width += 5.0 * step(x, 550.0, -20.0) + 1.0
    return w, h, width


def _lower_section(x, z):
    w, h, width = fold(x)
    height = np.maximum(0.11, width / 57.0)
    t = z - h
    upper = np.clip(t / height, 0.0, 398.0)
    amplitude = _intensity(x)
    w += 4.0 * amplitude * step(x, -680.0, -610.0)
    y = (
        w
        - _recess(np.minimum(t, 0.0))
        - height * (_recess(upper) * 1.12 + amplitude * _relief(upper)) * step(x, 755.0, 622.0)
    )
    main = _waist(x) - 0.000255 * (z - 497.0) ** 2
    y += step(z, h + width, 503.0) * (main - y)
    return y


def _sill():
    # Keep the crease crisp vertically and fair it lengthwise. The first
    # value and tangent are common with the adjoining rear quarter panel.
    x = np.arange(-680.0, 931.0, 10.0)
    z = np.arange(88.0, 646.0, 2.0)
    y = _lower_section(x[:, None], z[None, :])
    a = make_interp_spline(x, np.eye(len(x)), k=5)
    t = np.linspace(x[0], x[-1], len(x) * 2)
    d = a(t, 3) * 27.0**3
    smooth = np.eye(len(x)) + d.T @ d * 0.5
    basis = np.vstack([a(-680.0), a(-680.0, 1)])
    k = np.block([[smooth, basis.T], [basis, np.zeros((2, 2))]])
    values = np.linalg.solve(k, np.vstack([y, _join(z).T]))[:-2]
    return RectBivariateSpline(x, z, values, kx=3, ky=3)


_sill_patch = _sill()


def rocker(x, z):
    return _sill_patch.ev(x, z)


def lower(x, u):
    # Invert the rocker section so it can be joined in the same projection
    # as the shoulder. The inner points under the car are retained separately.
    x = np.clip(x, -700.0, 930.0)
    z = 765.0 + 1.25 * u
    for _ in range(6):
        d = rocker(x, z) - 827.0
        dy = _sill_patch.ev(x, z, dy=1)
        z -= (0.8 * (z - 765.0) - 0.6 * d - u) / np.maximum(0.3, 0.8 - 0.6 * dy)
    return 0.8 * (rocker(x, z) - 827.0) + 0.6 * (z - 765.0)


# Half section offsets in the oblique frame. Each column runs from the
# rear jamb to the headlamp and each row from the waist to the bonnet.
_xs = np.array(
    [-680, -535, -350, -100, 155, 400, 585, 710, 805, 915, 1040, 1150, 1240, 1350, 1460, 1580]
)
_us = np.array([-310, -245, -190, -145, -110, -80, -50, -20, 10, 40, 70, 100, 130, 160, 195])
# fmt: off
_d = np.array([
    [-208,-231,-231,-228,-223,-218,-215,-208,-193,-168,-154,-148,-147,-152,-177,-210],
    [-156,-172,-171,-167,-162,-158,-155,-148,-134,-109, -90, -88, -90, -95,-119,-154],
    [-116,-127,-125,-120,-115,-111,-108,-101, -90, -67, -39, -33, -33, -43, -72,-109],
    [ -85, -96, -94, -89, -84, -80, -77, -71, -60, -39, -10,   2,   6,  -2, -30, -60],
    [ -64, -73, -71, -66, -61, -57, -54, -48, -38, -18,  12,  28,  33,  27,   5, -34],
    [ -45, -54, -52, -47, -42, -38, -35, -30, -21,  -2,  26,  44,  53,  46,  16, -25],
    [ -27, -35, -33, -28, -23, -19, -17, -13,  -5,  11,  34,  49,  54,  41,  13, -28],
    [  -9, -17, -15, -10,  -6,  -3,  -1,   2,   7,  17,  31,  40,  44,  32,   5, -33],
    [   8,  -1,   1,   5,   8,  10,  11,  12,  14,  18,  23,  28,  29,  18,  -5, -47],
    [  21,  12,  14,  17,  18,  19,  18,  17,  16,  14,  11,  10,  10,   1, -18, -68],
    [  30,  22,  23,  24,  23,  20,  15,  11,   7,   1,  -6, -11, -12, -20, -35, -87],
    [  31,  24,  23,  20,  15,   8,   0,  -6, -12, -20, -28, -34, -37, -45, -56,-101],
    [  21,  14,  11,   5,  -1, -10, -20, -31, -38, -45, -53, -61, -67, -76, -89,-115],
    [  -5, -11, -15, -20, -27, -38, -49, -59, -65, -71, -80, -89, -96,-106,-123,-144],
    [ -37, -46, -51, -58, -65, -72, -83, -93,-103,-109,-116,-125,-133,-146,-160,-183],
])
# fmt: on


def _fair(stations, samples, length):
    """Minimum variation of curvature with a soft constraint at each station."""
    basis = make_interp_spline(stations, np.eye(len(stations)), k=5)
    t = np.linspace(stations[0], stations[-1], 251)
    penalty = basis(t, 3) * length**3
    return np.linalg.solve(
        np.eye(len(stations)) + penalty.T @ penalty * len(stations) / len(t), samples
    )


def _fit():
    data = _d.copy().astype(float)
    x, u = np.meshgrid(_xs[:10], _us[:3])
    data[:3, :10] = lower(x, u)
    # Shoulder crown meeting the arch lip, then rolling into the bonnet.
    data[2:10, 9:13] += [
        [6, 9, 8, 8],
        [8, 11, 6, 1],
        [7, 10, 4, -3],
        [4, 6, 1, -4],
        [2, 1, -1, -5],
        [1, -1, -2, -4],
        [0, -1, -2, -3],
        [1, -1, -1, -1],
    ]
    data[10:14, 7:11] += [[1, 2, 2, -1], [2, 4, 4, -1], [2, 5, 4, 0], [1, 3, 2, 0]]
    data = _fair(_xs, data.T, 66.0)
    data = _fair(_us, data.T, 23.0).T
    return RectBivariateSpline(_xs, _us, data, kx=5, ky=5)


_meridian = _fit()


def _depth(x, u):
    x, u = np.broadcast_arrays(x, u)
    d = _meridian.ev(x, u)
    use = u < -142.0
    if np.any(use):
        q = u[use]
        d = np.array(d)
        w = step(q, -142, -249)
        d[use] += w * (lower(x[use], q) - d[use])
    return d


def _transition():
    z, y, dx = _JOIN.T
    u = 0.8 * (z - 765.0) - 0.6 * (y - 827.0)
    d = 0.6 * (z - 765.0) + 0.8 * (y - 827.0)
    dd = dx / (0.8 - 0.6 * _join(z, 1)[:, 0])
    x = -680.0
    offset = d - _depth(x, u)
    slope = dd - (_depth(x + 0.1, u) - _depth(x, u)) * 10.0
    return CubicSpline(u, np.c_[offset, slope], bc_type="natural")


_join_delta = _transition()


def _base_depth(x, u):
    x, u = np.broadcast_arrays(x, u)
    d = _depth(x, u)
    d += 11.6 * step(x, 920.0, 1190.0) * step(u, 47.0, -85.0)
    delta = _join_delta(np.clip(u, -514.0, 145.0))
    t = x + 680.0
    d += step(t, 225.0, 0.0) * (delta[..., 0] + t * delta[..., 1]) * step(u, -374.0, -306.0)
    return d


# Height of the shoulder through the door, then dropping into the wheel arch.
# These stations are fitted to the side and rear three-quarter photographs.
_feature = CubicSpline(
    [
        -680,
        -630,
        -565,
        -430,
        -240,
        0,
        295,
        575,
        705,
        764,
        805,
        846,
        883,
        925,
        984,
        1035,
        1110,
        1250,
    ],
    [
        [674.0, 0.079],
        [691.0, 0.076],
        [697.0, 0.074],
        [699.0, 0.074],
        [697.0, 0.074],
        [692.0, 0.075],
        [684.0, 0.077],
        [678.0, 0.079],
        [671.0, 0.080],
        [662.0, 0.081],
        [643.0, 0.084],
        [602.0, 0.092],
        [594.0, 0.094],
        [613.0, 0.091],
        [663.0, 0.086],
        [695.0, 0.084],
        [723.0, 0.081],
        [740.0, 0.081],
    ],
    bc_type="natural",
)


def _shoulder_profile():
    """Integrate the transverse tangent field across the waist.

    The long uninterrupted reflection across the shut line is the critical
    constraint. A single subtle fold just below the handle rolls away over
    the front wheel. Limit its influence to the middle of the side panel.
    """
    from scipy.integrate import cumulative_trapezoid
    from scipy.ndimage import gaussian_filter1d

    xx = np.arange(-680.0, 1171.0, 10.0)
    uu = np.arange(-350.0, 113.0, 2.0)
    x, u = np.meshgrid(xx, uu, indexing="ij")
    d = _base_depth(x, u)
    z = 765.0 + 0.8 * u + 0.6 * d
    h, slope = np.moveaxis(_feature(x), -1, 0)
    dz = z - h
    front = step(x, 675.0, 861.0)
    w = 14.0 + front * 32.0
    a = slope + 0.000245 * dz + (0.020 + 0.012 * front) * np.tanh(dz / w)
    # Convert dy/dz into the oblique projection before integration.
    target = (0.6 - 0.8 * a) / (0.8 + 0.6 * a)
    current = np.gradient(d, uu, axis=1)
    strength = step(z, 477.0, 605.0) * step(dz, 104.0, 37.0) * step(x, 955.0, 825.0)
    change = cumulative_trapezoid(strength * (target - current), uu, axis=1, initial=0.0)
    offset = np.sum(change * strength, axis=1, keepdims=True) / np.maximum(
        0.01, np.sum(strength, axis=1, keepdims=True)
    )
    delta = (change - offset) * step(z, 373.0, 557.0) * step(z, 847.0, 749.0)
    t = step(x, 430.0, 735.0)
    fair = gaussian_filter1d(delta, 3.8, axis=0, mode="nearest")
    fair = gaussian_filter1d(fair, 3.5, axis=1, mode="nearest")
    delta += t * (fair - delta)
    # Ease the roll of the broad door surfaces below the waist. Avoid a
    # secondary change of curvature in the reflected line near mid-height.
    soft = gaussian_filter1d(d + delta, 13.0, axis=1, mode="nearest")
    delta += (
        (soft - d - delta)
        * step(x, -677.0, -565.0)
        * step(x, 985.0, 846.0)
        * step(z, 351.0, 473.0)
        * step(z, 652.0, 560.0)
    )

    return RectBivariateSpline(xx, uu, delta, kx=3, ky=3)


_delta = _shoulder_profile()


def depth(x, u):
    x, u = np.broadcast_arrays(x, u)
    d = _base_depth(x, u)
    d += _delta.ev(x, u) * step(u, -340.0, -260.0) * step(u, 106.0, 65.0) * step(x, 1160.0, 1070.0)
    return d


def side(x, z):
    """Half-width and tangent extension used by the adjacent rear wing."""
    w, slope = np.moveaxis(_side(z), -1, 0)
    return w + (x + 680.0) * slope


def surface(x, u):
    return point(x, u, depth(x, u))


def normal(x, u):
    lo = np.maximum(-680.0, x - 0.05)
    dx = (depth(x + 0.05, u) - depth(lo, u)) / (x + 0.05 - lo)
    du = (depth(x, u + 0.05) - depth(x, u - 0.05)) * 10
    return unit(N - dx[..., None] * X - du[..., None] * U)


def at_z(x, z):
    x, z = np.broadcast_arrays(x, z)
    u = 0.8 * (z - 765.0) - 0.6 * (838 - 827.0)
    for _ in range(6):
        d = depth(x, u)
        slope = (depth(x, u + 0.05) - d) * 20.0
        u -= (0.8 * u + 0.6 * d + 765.0 - z) / np.maximum(0.15, 0.8 + 0.6 * slope)
    return surface(x, u)


def _edge():
    z = np.arange(130.0, 886.0)
    p = at_z(-680.0, z)
    n = normal(*chart(p).T)
    w = (step(z, 375.0, 425.0) * step(z, 850.0, 832.0))[:, None]
    return CubicSpline(z, _join(z) + w * (np.c_[p[:, 1], -n[:, 0] / n[:, 1]] - _join(z)))


_side = _edge()
