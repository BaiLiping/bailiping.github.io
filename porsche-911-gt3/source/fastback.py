"""Profile correction shared by the roof, screen, rear pillars and cowl.

Height offsets are in millimetres. The center contour is constrained by both
side views and the transverse crown by views 08, 24 and 25. Fade across the
pillar to preserve the quarter-light aperture and the door glass.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from surface import unit, X, Y, Z

# x station from the roof apex, then rise at centerline and at the roof rail
_CROWN = CubicSpline(
    [
        250.0,
        360.0,
        510.0,
        700.0,
        820.0,
        930.0,
        1090.0,
        1240.0,
        1425.0,
        1550.0,
        1610.0,
        1660.0,
        1725.0,
        1760.0,
    ],
    [
        [0.0, 0.0],
        [1.0, 1.0],
        [3.3, 4.0],
        [6.8, 8.5],
        [8.8, 12.5],
        [11.0, 17.0],
        [15.8, 23.5],
        [20.1, 26.8],
        [23.9, 25.8],
        [23.3, 21.0],
        [23.1, 15.2],
        [19.9, 8.2],
        [2.0, 0.8],
        [0.0, 0.0],
    ],
    bc_type="clamped",
)


def blend(x, a, b):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t**3 * (10.0 + t * (-15.0 + 6.0 * t))


def rise(p):
    x, y, z = p.T
    a, b = _CROWN(np.clip(-x, 250.0, 1760.0)).T
    # Hold the leading edge of the side glass. Follow the center bow
    # around the corner onto the flanks, then relax into the seal.
    r = np.abs(y)
    h = a + (b - a) * blend(r, 130.0, 525.0)
    transition = blend(-x, 965.0, 1470.0)
    h *= 1.0 - blend(r, 454.0 + 54.0 * transition, 624.0 + 32.0 * transition)
    h *= blend(z, 808.0, 952.0)
    return h


# Lateral bow of the shoulder uprights. Keep the seal and its surrounding
# metal together as the quarter glass curves around the rear of the cabin.
_LEAN = CubicSpline(
    [
        -1530.0,
        -1360.0,
        -1190.0,
        -1010.0,
        -860.0,
        -715.0,
        -580.0,
        -360.0,
        -140.0,
        50.0,
        260.0,
        380.0,
    ],
    [0.0, 3.8, 7.3, 1.3, -7.2, -17.0, -26.0, -32.0, -30.0, -26.0, -7.0, 0.0],
    bc_type="clamped",
)


def tumblehome(p):
    x, y, z = p.T
    r = np.abs(y)
    shift = _LEAN(np.clip(x, -1530.0, 380.0))
    upper = blend(r, 465.0, 621.0)
    upper *= 1.0 - blend(r, 653.0, 747.0)
    low = blend(z, 883.0, 1027.0)
    return shift * upper * low * np.sign(y)


def footprint(p):
    x, y, z = p.T
    r = np.abs(y)
    # Gently crown the door up to its waist, tying out into the
    # established highlights above the front arch and behind the door.
    a = blend(x, -710.0, -255.0) * (1.0 - blend(x, 555.0, 1085.0))
    a *= blend(r, 672.0, 767.0) * (1.0 - blend(r, 856.0, 930.0)) * (1.0 - blend(z, 814.0, 919.0))
    a *= blend(z, 163.0, 496.0)
    # Narrow the runout of the quarter into the corner above the outlet.
    b = blend(x, -2010.0, -1740.0) * (1.0 - blend(x, -1740.0, -1510.0))
    b *= blend(z, 255.0, 667.0) * (1.0 - blend(z, 707.0, 849.0)) * blend(r, 730.0, 847.0)
    # Follow the lower bumper section out to the break above the diffuser.
    c = blend(r, 260.0, 548.0) * (1.0 - blend(r, 548.0, 753.0))
    c *= (
        blend(z, 302.0, 402.0) * (1.0 - blend(z, 399.0, 670.0)) * (1.0 - blend(x, -2075.0, -1950.0))
    )
    # Ease the oblique silhouette into the chamfer above the reflectors.
    # Return to the mounting faces of the lights and the base of each arch.
    d = blend(x, -2250.0, -1980.0) * (1.0 - blend(x, -1910.0, -1600.0))
    d *= blend(r, 425.0, 657.0) * blend(z, 318.0, 551.0) * (1.0 - blend(z, 634.0, 706.0))
    return (
        p
        + ((11.4 * a - 4.9 * b - 6.1 * d) * np.sign(y))[:, None] * Y
        + (3.4 * d - 21.4 * c)[:, None] * X
    )


# In assembled coordinates, the outer edge of the glass, followed by
# radial and vertical shifts. Each section also acts on the adjoining seals,
# inner trim and the edge of the roof. The top of the roof is held fixed.
_RAIL = CubicSpline(
    [
        -1240.0,
        -1190.0,
        -1100.0,
        -980.0,
        -845.0,
        -747.0,
        -616.0,
        -534.0,
        -380.0,
        -258.0,
        -135.0,
        -39.0,
        39.0,
        104.0,
        162.0,
        226.0,
        293.0,
        357.0,
        435.0,
        505.0,
    ],
    [
        [614.0, 953.0, 0.0, 0.0],
        [605.0, 1001.0, 0.0, -7.5],
        [595.0, 1044.0, 0.0, -7.4],
        [590.0, 1086.0, 0.0, -7.5],
        [583.0, 1125.0, 0.0, -9.3],
        [578.0, 1149.0, 0.0, -12.6],
        [562.0, 1181.0, 3.0, -18.7],
        [563.0, 1188.0, 1.0, -20.4],
        [558.0, 1201.0, 0.0, -17.5],
        [566.0, 1206.0, 0.0, -16.5],
        [567.0, 1206.0, 2.0, -19.7],
        [571.0, 1196.0, 11.0, -23.4],
        [585.0, 1177.0, 16.0, -26.5],
        [599.0, 1150.0, 17.5, -26.0],
        [618.0, 1117.0, 14.5, -23.0],
        [642.0, 1076.0, 10.4, -19.0],
        [670.0, 1028.0, 2.8, -13.6],
        [694.0, 983.0, -2.0, -11.0],
        [715.0, 928.0, -3.0, -8.0],
        [740.0, 883.0, 0.0, 0.0],
    ],
    bc_type="clamped",
)


def window_rail(p):
    x, y, z = p.T
    r = np.abs(y)
    g, h, dy, dz = _RAIL(np.clip(x, -1240.0, 505.0)).T
    # Across the roof follow the sloping section back to the glass edge.
    room = 110.0 - 34.0 * blend(x, 10.0, 180.0)
    rail = blend(r - g - 0.94 * (z - h), -room, -2.0)
    rail *= blend(z - h, -146.0, -14.0) * (1.0 - blend(r - g, 33.0, 106.0))
    rail *= blend(z, 920.0, 983.0)
    return p + (dy * rail * np.sign(y))[:, None] * Y + (dz * rail)[:, None] * Z


# Lateral adjustment to the side glass, seals and roof return. A single
# cubic surface follows the aperture and the adjacent metal. Its control
# points are 140 mm apart along the car, 38 mm apart in height. The
# opposite silhouettes constrain the width above the pillar and the
# radius as the upper rail rolls over into the roof.
_RETURN = np.pad(
    np.array(
        [
            [-0.33, 0.63, 2.74, 4.59, 5.03, 5.27, 4.52, 2.63, 0.48, -0.60, -0.58],
            [-0.10, 1.39, 3.13, 4.19, 5.56, 6.72, 6.35, 5.19, 4.30, 4.42, 3.84],
            [0.20, 0.97, 1.61, 1.53, 2.70, 4.11, 4.85, 6.64, 10.29, 14.13, 12.93],
            [-0.26, -2.38, -3.25, -0.93, -0.94, -2.36, -0.87, 4.35, 13.97, 22.79, 21.59],
            [-1.33, -7.38, -10.60, -6.78, -4.47, -9.06, -9.16, -1.47, 12.54, 25.16, 24.74],
            [-1.77, -11.07, -17.06, -15.61, -12.19, -14.27, -13.97, -4.15, 10.44, 23.71, 24.45],
            [-1.79, -12.36, -20.60, -22.47, -18.91, -15.85, -11.28, -1.01, 12.17, 23.75, 24.82],
            [-2.48, -12.44, -20.70, -24.38, -20.99, -15.39, -8.41, 0.85, 13.70, 25.76, 26.60],
            [-3.54, -11.81, -18.37, -21.63, -18.72, -13.72, -7.42, 1.18, 13.25, 26.19, 27.12],
            [-2.87, -7.53, -12.50, -15.50, -13.44, -10.08, -4.53, 1.76, 12.20, 25.52, 26.40],
            [-0.95, -1.52, -4.81, -8.40, -7.87, -5.11, 0.30, 5.16, 13.35, 24.24, 24.29],
            [0.40, 1.71, -0.02, -3.10, -2.95, -0.68, 3.08, 6.64, 12.25, 19.00, 18.28],
            [0.54, 1.50, 0.84, -0.24, 0.03, 0.94, 2.34, 4.01, 6.51, 8.99, 8.05],
        ]
    ),
    2,
)


def roof_return(p):
    from scipy.ndimage import map_coordinates

    x, y, z = p.T
    r = np.abs(y)
    q = p.copy()
    ix = (x > -1550.0) & (x < 690.0) & (r > 318.0) & (z > 780.0)
    if not ix.any():
        return p
    x, y, z, r = x[ix], y[ix], z[ix], r[ix]
    grid = [(x + 1270.0) / 140.0 + 2.0, (z - 856.0) / 38.0 + 2.0]
    dy = map_coordinates(_RETURN, grid, order=3, prefilter=False)
    q[ix, 1] += dy * blend(r, 327.0, 551.0) * np.sign(y)
    crown = blend(r, 318.0, 568.0) * blend(z, 1090.0, 1235.0)
    crown *= blend(x, -1290.0, -711.0) * (1.0 - blend(x, 146.0, 538.0))
    q[ix, 2] += 3.8 * crown
    return q


def align(p):
    """Match the headliner to the roof without changing the dashboard."""
    p = footprint(p)
    p = p + rise(p)[:, None] * Z
    p = p + tumblehome(p)[:, None] * Y
    # Ease the upper windshield corner forward into the rail.
    x, y, z = p.T
    a = blend(x, -65.0, 98.0) * (1.0 - blend(x, 145.0, 370.0))
    a *= blend(np.abs(y), 290.0, 515.0) * blend(z, 1090.0, 1182.0)
    return roof_return(window_rail(p + 12.5 * a[:, None] * X))


def refit(v, n):
    # Transport normals by the inverse transpose of the local derivative.
    mask = (v[:, 0] < 515.0) & (v[:, 0] > -1760.0) & (v[:, 2] > 780.0)
    mask |= (v[:, 0] < 1085.0) & (v[:, 2] > 163.0) & (v[:, 2] < 920.0) & (np.abs(v[:, 1]) > 240.0)
    if not mask.any():
        return v, n
    v, n = v.copy(), n.copy()
    p = v[mask]
    step = 0.1
    jac = np.stack(
        [(align(p + step * u) - align(p - step * u)) / (2.0 * step) for u in (X, Y, Z)], axis=1
    )
    n[mask] = unit(np.linalg.solve(jac, n[mask, :, None])[..., 0])
    v[mask] = align(p)
    return v, n


def build(car):
    # The roof stripe is a thin strip of actual geometry so it needs the
    # same curvature as the painted metal under it.
    name = "GT3_Weissach_CenterStripe_Weissach_Carbon_.001"
    v, n, f, m = car.get(name)
    car.use(name)
    car.layer(m, v, f, n)
    for parts in car.parts.values():
        for layers in parts.values():
            for i, (p, n, f) in enumerate(layers):
                p, n = refit(p, n)
                layers[i] = p, n, f
