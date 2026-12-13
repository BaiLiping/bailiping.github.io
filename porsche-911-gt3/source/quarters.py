"""GT3 rear wings, window reveals and wheel housings in assembled millimetres.

The entire compound bend from sill to C-pillar is one surface on each side.
In the oblique cross section (Y-Z, Y+Z), even the flat top of the haunch and
the near-vertical side are single valued. Fair this field before trimming the
openings. The wheel lip is a separate narrow fold with its own rolled edge.
"""
import numpy as np
from scipy.interpolate import CubicSpline, BSpline
from scipy.sparse import csr_matrix, diags, kron, vstack
from scipy.sparse.linalg import spsolve
from surface import SHELL, Y, Z, vec, unit, ease, split_groups, triangulate
from tail_curves import clip, lamp_edge, deck_edge
from valance import arch
from aft_wing import lid_edge
from flanks import side

RADIUS, CX, CZ = 417.0, -1228.5, 361.2
TOP = lamp_edge(911.0)
A = np.arctan2(TOP[2] - CZ, TOP[0] - CX)

# Outer edge of the painted wheel lip, seen in the side elevation.
_rim = CubicSpline(
    [0.0, 18.0, 40.0, 57.0, 75.0, 91.0, 102.0, np.degrees(A), 124.0, 136.5],
    [889.0, 894.5, 906.0, 913.4, 917.4, 918.1, 917.6, 915.6, 912.0, 909.0],
    bc_type=((1, 0.10), (1, -0.33)),
)


def lip_curve(a):
    a = np.asarray(a)
    x = CX + RADIUS * np.cos(a)
    z = CZ + RADIUS * np.sin(a)
    y = _rim(np.degrees(a))
    return vec(x, y, z)


def front_run(z):
    z = np.asarray(z)
    r = (CZ - z) / (CZ - 130)
    x = CX + RADIUS - 3.0 * r * r
    y = 889.0 - 3.5 * r - 12 * r**4
    return vec(x, y, z)


def rear_run(z):
    p = arch(z)
    y = _rim(np.degrees(np.pi - np.arcsin(np.minimum((np.asarray(z) - CZ) / RADIUS, 0.99))))
    a = ease(z, 648.0, 692.0)
    return p + (a * (y - p[..., 1]))[..., None] * Y


def roof_edge(u):
    u = np.asarray(u)
    return vec(-680 - 255.4 * u, 482.7 - 14.6 * u, 1202.0 - 48.5 * u - 8.6 * u * u)


# The reveal of the quarter light rounds off forward of the axle. Its
# projected radii are particularly well defined in views 03, 05, 16 and 24.
_window = np.array(
    [
        [-680.0, 710.4, 907.6],
        [-783.0, 700.4, 913.4],
        [-901.0, 685.3, 919.6],
        [-1015.0, 666.7, 926.8],
        [-1095.0, 651.4, 933.8],
        [-1157.0, 635.9, 942.3],
        [-1191.0, 624.5, 950.9],
        [-1207.0, 616.2, 960.0],
        [-1212.0, 610.8, 970.3],
        [-1208.0, 606.6, 981.4],
        [-1194.0, 602.8, 993.3],
        [-1162.0, 599.4, 1009.8],
        [-1096.0, 596.2, 1037.9],
        [-990.0, 594.7, 1075.5],
        [-861.0, 595.3, 1114.6],
        [-754.0, 596.3, 1141.2],
        [-680.0, 597.1, 1156.6],
    ]
)
_w = np.r_[0.0, np.linalg.norm(np.diff(_window, axis=0), axis=-1).cumsum()]
reveal = CubicSpline(_w / _w[-1], _window)


def rear_side(t):
    """Glazing edge, eased out from the narrow gutter and back into the lid."""
    t = np.asarray(t)
    return vec(
        -935.4 - 667.6 * t,
        468.1 + 53.0 * (1.0 - np.exp(-t * 36.0)) - 29.6 * t**2,
        1144.9
        - 179.1 * t
        - 34.6 * t * t
        + 30.8 * t**5
        - 14.6 * (1.0 - np.exp(-t * 36.0)) * (1.0 - t) ** 2,
    )


def surround(t):
    """Surface-side boundary references, just outside the gasket."""
    p = lid_edge(t)
    return p + np.asarray(t)[..., None] * 0 + 1.5 * Y


# Offset the top of the rolled edge from the deck pressing. The stations
# start at the outer edge of the service cover and land on the lamp gap.
# The opening narrows at its lower end and the return radius fades there.
_JOINT_Y = 705.5
_ridge = CubicSpline(
    [0.0, 0.21, 0.43, 0.66, 0.82, 0.92, 1.0],
    [
        [2.78, 1.50, 0.80],
        [2.90, 0.49, 0.90],
        [2.89, 0.72, 0.58],
        [2.64, 1.60, 0.03],
        [2.56, 2.15, -0.46],
        [3.27, 2.33, -0.64],
        lamp_edge(_JOINT_Y) - deck_edge(1.0),
    ],
)


def quarter_edge(t):
    return deck_edge(t) + _ridge(t)


def wheel_part(t):
    return lamp_edge(_JOINT_Y + (911.0 - _JOINT_Y) * np.asarray(t))


def _basis(grid, x, order=0):
    """Cubic spline values or first derivatives on an extended uniform grid."""
    return BSpline(grid, np.eye(len(grid) - 4), 3)(x, nu=order)


def _coeff(xgrid, kgrid, x, k, dx=0, dk=0):
    # Row-wise tensor products. Each point touches at most 16 control points.
    x, k = np.broadcast_arrays(x, k)
    b = _basis(xgrid, x.ravel(), dx)
    a = _basis(kgrid, k.ravel(), dk)
    i = np.clip(np.searchsorted(xgrid, x.ravel(), "right") - 4, 0, b.shape[1] - 4)
    j = np.clip(np.searchsorted(kgrid, k.ravel(), "right") - 4, 0, a.shape[1] - 4)
    m = np.arange(len(i))
    i = i[:, None] + np.arange(4)
    j = j[:, None] + np.arange(4)
    data = b[m[:, None], i][:, :, None] * a[m[:, None], j][:, None, :]
    idx = i[:, :, None] * a.shape[1] + j[:, None, :]
    return csr_matrix(
        (data.ravel(), idx.ravel(), 16 * np.arange(len(m) + 1)),
        shape=(len(m), b.shape[1] * a.shape[1]),
    )


def uv(p):
    return np.stack((p[..., 0], (p[..., 1] - p[..., 2]) * 0.5), axis=-1)


class Skin:
    """Least squares control net with a penalty on curvature changes."""

    def __init__(self):
        self.x = np.arange(-2200.0, -400.0, 65.0)
        self.k = np.arange(-500.0, 510.0, 27.0)
        self.terms = []
        self.goals = []
        self.sections()
        nx, nk = len(self.x) - 4, len(self.k) - 4

        def D(n, power):
            return csr_matrix(np.diff(np.eye(n), n=power, axis=0))

        for i, j, w in [
            (3, 0, 2.4),
            (2, 1, 2.5),
            (1, 2, 1.35),
            (0, 3, 0.73),
            (2, 0, 0.24),
            (1, 1, 0.20),
            (0, 2, 0.095),
        ]:
            p = kron(D(nx, i), D(nk, j), format="csr")
            self.terms.append(w * p)
            self.goals.append(np.zeros(p.shape[0]))
        b = vstack(self.terms, format="csr")
        self.controls = spsolve((b.T @ b).tocsc(), b.T @ np.concatenate(self.goals))

        # Final fairing of the shoulder. Both visible outlines in the rear
        # view and the far shoulders in views 07 and 09 constrain the roll
        # above the wheels. Keep the reflection of the side glass fair in
        # views 03–06 and 11–16. Each row moves a transverse set of cubic
        # controls, in mm, from K = -122 to 121. X runs from -1680 to -835.
        adjustment = np.array(
            [
                [-0.003, 0.007, -0.041, -0.064, -0.051, -0.001, 0.182, 0.307, 0.098, -0.005],
                [-0.037, -0.057, -0.282, -0.464, -0.500, -0.378, 0.237, 0.790, 0.283, 0.008],
                [0.167, -0.167, -1.027, -1.658, -1.878, -1.750, -0.468, 1.133, 0.482, 0.065],
                [0.477, -0.362, -2.278, -3.825, -4.453, -4.437, -2.446, 0.889, 0.656, 0.223],
                [0.391, -0.504, -4.050, -6.933, -7.885, -7.952, -5.367, -0.281, 0.926, 0.593],
                [-0.350, -1.682, -6.123, -9.558, -10.529, -10.826, -7.915, -1.433, 1.835, 1.280],
                [-1.131, -1.537, -6.062, -10.344, -11.464, -11.801, -8.975, -1.439, 3.248, 2.103],
                [-1.294, -1.214, -5.240, -9.399, -10.893, -10.557, -8.209, -1.081, 3.570, 2.596],
                [-0.705, -1.694, -4.714, -7.759, -9.299, -7.693, -5.493, -0.990, 2.162, 2.438],
                [0.065, -1.250, -4.279, -6.035, -7.521, -5.540, -2.963, -0.638, 0.926, 1.689],
                [0.208, 1.108, -3.618, -5.366, -6.487, -5.515, -3.532, -1.293, 0.621, 0.756],
                [0.066, 1.276, -1.729, -3.684, -5.234, -5.741, -5.296, -2.821, -0.115, 0.107],
                [-0.086, 0.456, -0.999, -1.719, -2.231, -2.986, -3.771, -2.435, -0.646, -0.113],
                [-0.167, 0.282, -1.694, -1.763, -0.803, -0.749, -1.059, -0.714, -0.388, -0.077],
            ]
        )
        self.controls.reshape(nx, nk)[6:20, 12:22] += adjustment

        # Roll the metal into the lower quarter-light seal over a broad
        # radius. Keep the high glass edge and outer wheel arch unchanged.
        self.controls.reshape(nx, nk)[16:22, 11:15] += np.array(
            [
                [-0.28, -0.41, -0.18, -0.03],
                [-0.45, -0.98, -0.49, -0.09],
                [-0.72, -1.60, -0.95, -0.23],
                [-0.92, -2.04, -1.31, -0.34],
                [-1.0, -2.20, -1.50, -0.39],
                [-1.0, -2.11, -1.52, -0.41],
            ]
        )

    def guide(self, points, weight):
        p = np.atleast_2d(points)
        w = np.broadcast_to(weight, (len(p),))
        self.terms.append(diags(w) @ _coeff(self.x, self.k, *uv(p).T))
        self.goals.append(0.5 * (p[:, 1] + p[:, 2]) * w)

    def slope(self, points, normal, weight):
        # n = (-2 h_x, 1 - h_k, 1 + h_k)
        d = normal[:, 1] + normal[:, 2]
        for i, value in enumerate([-normal[:, 0], normal[:, 2] - normal[:, 1]]):
            self.terms.append(weight * _coeff(self.x, self.k, *uv(points).T, 1 - i, i))
            self.goals.append(weight * value / d)

    def sections(self):
        # Carry the running tangents and transverse crown through the flank joint.
        z = np.r_[np.arange(130.0, 755.0, 12.0), np.arange(755.0, 885.0, 3.0)]
        j = vec(-680.0, side(-680.0, z), z)
        self.guide(j, 10.0)
        self.slope(
            j,
            vec(
                side(-681.0, z) - side(-680.0, z),
                1.0,
                (side(-680.0, z - 0.1) - side(-680.0, z + 0.1)) * 5,
            ),
            110.0,
        )
        self.guide(
            [
                [-680, 745, 887.4],
                [-680, 733, 890],
                [-680, 721, 896],
                [-680, 710.4, 907.6],
                [-680, 597.1, 1156.6],
                [-680, 573, 1171.8],
                [-680, 546, 1183.9],
                [-680, 514, 1194.3],
                [-680, 482.7, 1202],
            ],
            13.0,
        )
        self.guide(roof_edge(np.linspace(0, 1, 23)), 6.0)
        self.guide(rear_side(np.linspace(0, 1, 64)), 3.7)
        self.guide(reveal(np.linspace(0, 1, 86)), 1.65)
        self.guide(surround(np.linspace(0, 1, 26)), 4.5)
        self.guide(quarter_edge(np.linspace(0, 1, 49)), 8.0)
        self.guide(wheel_part(np.linspace(0, 1, 45)), 6.5)
        self.guide(lip_curve(np.linspace(0, A, 73)), 4.3)
        self.guide(front_run(np.linspace(130.0, CZ, 24)), 4.0)
        # For each station, work inward from the shoulder to the C pillar.
        # The outer peak migrates smoothly toward the wheel crown. The small
        # channel along the glass flattens out well before the lamp corner.
        for x, sliders in [
            (
                -770,
                [
                    (869, 385),
                    (866, 560),
                    (849, 729),
                    (838, 799),
                    (814, 843),
                    (782, 882),
                    (743, 894),
                    (718, 899),
                    (572, 1151),
                    (540, 1165),
                ],
            ),
            (
                -875,
                [
                    (892, 620),
                    (881, 730),
                    (863, 810),
                    (824, 847),
                    (775, 869),
                    (729, 893),
                    (704, 903),
                    (633, 1002),
                    (574, 1129),
                    (541, 1144),
                ],
            ),
            (
                -1000,
                [
                    (905, 728),
                    (890, 785),
                    (860, 835),
                    (817, 860),
                    (758, 884),
                    (702, 901),
                    (690, 910),
                    (639, 997),
                    (569, 1099),
                    (544, 1109),
                ],
            ),
            (
                -1120,
                [
                    (904, 805),
                    (892, 841),
                    (850, 878),
                    (795, 894),
                    (728, 899),
                    (683, 902),
                    (654, 916),
                    (626, 968),
                    (576, 1056),
                    (543, 1076),
                ],
            ),
            (
                -1230,
                [
                    (903, 808),
                    (883, 851),
                    (851, 876),
                    (795, 895),
                    (717, 899),
                    (677, 905),
                    (653, 922),
                    (632, 956),
                    (613, 997),
                    (585, 1028),
                    (548, 1046),
                ],
            ),
            (
                -1360,
                [
                    (892, 808),
                    (874, 841),
                    (836, 869),
                    (782, 886),
                    (711, 895),
                    (678, 902),
                    (648, 916),
                    (619, 945),
                    (594, 972),
                    (554, 997),
                ],
            ),
            (
                -1470,
                [
                    (865, 790),
                    (836, 833),
                    (790, 859),
                    (738, 876),
                    (692, 885),
                    (646, 897),
                    (609, 919),
                    (568, 951),
                    (536, 966),
                ],
            ),
            (
                -1580,
                [
                    (802, 794),
                    (754, 833),
                    (711, 852),
                    (657, 870),
                    (617, 889),
                    (576, 919),
                    (540, 942),
                ],
            ),
            (
                -1700,
                [
                    (761, 797),
                    (724, 820),
                    (681, 838),
                    (639, 857),
                    (591, 884),
                    (549, 916),
                    (507, 935),
                ],
            ),
            (-1800, [(724, 801), (680, 827), (642, 846), (598, 868), (544, 889), (507, 902)]),
        ]:
            self.guide([[x, y, z] for y, z in sliders], 1.15)
        # Far-side silhouette and the roll across the wheel opening.
        # The arch lip turns out through the painted shoulder. The
        # vertical tangent varies much more slowly than the plan curvature.
        # Tangents in the side elevation at fixed heights. Their integral
        # through each section ties the fold into the nearly vertical sides.
        offsets = np.array(
            [
                # x   y500, then -dy/dz at z = 400..800
                [-680.0, 848.0, -0.035, -0.005, 0.026, 0.032, 0.041, 0.054, 0.107, 0.099, 0.272],
                [-705.0, 852.0, -0.031, 0.002, 0.033, 0.049, 0.069, 0.094, 0.111, 0.117, 0.287],
                [-735.0, 859.0, -0.027, 0.010, 0.047, 0.077, 0.102, 0.122, 0.129, 0.135, 0.297],
                [-760.0, 866.0, -0.021, 0.016, 0.059, 0.096, 0.117, 0.132, 0.138, 0.152, 0.306],
                [-789.0, 875.0, -0.014, 0.027, 0.073, 0.105, 0.126, 0.140, 0.149, 0.165, 0.312],
                [-815.0, 884.0, -0.010, 0.034, 0.079, 0.107, 0.129, 0.146, 0.158, 0.173, 0.317],
                [-839.0, 891.0, -0.008, 0.034, 0.072, 0.100, 0.122, 0.143, 0.160, 0.178, 0.325],
                [-870.0, 903.0, -0.012, 0.032, 0.068, 0.091, 0.111, 0.133, 0.153, 0.177, 0.314],
                [-920.0, 916.0, -0.012, 0.032, 0.068, 0.088, 0.102, 0.121, 0.143, 0.169, 0.294],
                [-960.0, 920.0, -0.012, 0.032, 0.068, 0.085, 0.098, 0.119, 0.141, 0.174, 0.298],
                [-1015.0, 925.0, -0.012, 0.032, 0.068, 0.085, 0.098, 0.119, 0.155, 0.191, 0.325],
            ]
        )
        zz = np.arange(400.0, 801.0, 50.0)
        profile = CubicSpline(zz, offsets[:, 2:], axis=1)
        z = np.arange(425.0, 796.0, 24.0)
        ys = offsets[:, 1, None]
        widths = ys + profile.antiderivative()(500.0)[:, None] - profile.antiderivative()(z)
        x, y, h = np.broadcast_arrays(offsets[:, 0, None], widths, z)
        radial = np.hypot(x - CX, h - CZ)
        mask = (radial > RADIUS - 35.0) & (x < -680.0)
        points = vec(x[mask], y[mask], h[mask])
        tangent = profile(z)[mask]
        weight = 380.0 * (1.0 - 0.95 * ease(h[mask], 697.0, 777.0))
        self.terms.append(diags(weight) @ _coeff(self.x, self.k, *uv(points).T, 0, 1))
        self.goals.append(weight * ((tangent - 1.0) / (1.0 + tangent)))
        # Views 07-10 constrain the outside radius of the rear shoulders.
        # The elevation drops increasingly fast beyond the outer shoulder.
        rows = np.array(
            [
                [-810.0, 910.0, 891.0, 877.0, 848.0, 798.0, 754.0, 698.0],
                [-925.0, 905.0, 888.0, 874.0, 853.0, 821.0, 772.0, 741.0],
                [-1000.0, 905.0, 890.0, 877.0, 858.0, 833.0, 801.0, 765.0],
                [-1080.0, 902.0, 892.0, 882.0, 867.0, 845.0, 820.0, 792.0],
                [-1160.0, 899.0, 893.0, 886.0, 876.0, 857.0, 838.0, 816.0],
                [-1250.0, 898.0, 893.0, 887.0, 878.0, 862.0, 843.0, 820.0],
                [-1350.0, 894.0, 890.0, 884.0, 873.0, 855.0, 836.0, 814.0],
                [-1450.0, 883.0, 876.0, 868.0, 852.0, 829.0, 807.0, 779.0],
                [-1550.0, 864.0, 852.0, 839.0, 820.0, 795.0, 762.0, 720.0],
            ]
        )
        for x, *z in rows:
            yz = np.array([710.0, 740.0, 770.0, 805.0, 842.0, 870.0, 893.0])
            p = vec(x, yz, np.array(z))
            outside = np.hypot(x - CX, p[:, 2] - CZ) > RADIUS + 8.0
            self.guide(p[outside], 2.15 if x > -1180.0 else 3.9)
        self.guide(
            [
                [-1520, 570, 950],
                [-1480, 608, 917],
                [-1280, 662, 913],
                [-1180, 668, 910],
                [-1010, 697, 905],
            ],
            0.45,
        )

        # Upturn of the rear shoulders away from the straight waist.
        guides = np.array(
            [
                # x,y,z and unit normal
                [-785.0, 748.0, 888.0, 0.016, 0.478, 0.874],
                [-855.0, 745.0, 887.0, 0.025, 0.466, 0.885],
                [-920.0, 749.0, 886.0, 0.030, 0.414, 0.906],
                [-980.0, 749.0, 885.0, 0.040, 0.374, 0.930],
                [-1030.0, 749.0, 888.0, 0.051, 0.309, 0.950],
                [-1090.0, 749.0, 890.0, 0.059, 0.234, 0.971],
                [-1180.0, 749.0, 892.0, 0.012, 0.175, 0.984],
                [-1230.0, 749.0, 891.0, -0.011, 0.174, 0.984],
                [-860.0, 815.0, 855.0, 0.058, 0.685, 0.726],
                [-918.0, 818.0, 856.0, 0.125, 0.586, 0.795],
                [-982.0, 819.0, 859.0, 0.173, 0.470, 0.864],
                [-1050.0, 825.0, 866.0, 0.154, 0.371, 0.916],
                [-1115.0, 831.0, 866.0, 0.099, 0.364, 0.923],
                [-1190.0, 836.0, 863.0, 0.040, 0.391, 0.919],
                [-921.0, 855.0, 824.0, 0.219, 0.801, 0.553],
                [-991.0, 858.0, 829.0, 0.238, 0.670, 0.700],
                [-1041.0, 867.0, 834.0, 0.200, 0.601, 0.773],
                [-1113.0, 873.0, 838.0, 0.159, 0.562, 0.827],
                [-1210.0, 875.0, 839.0, 0.012, 0.562, 0.827],
                [-920.0, 883.0, 767.0, 0.283, 0.918, 0.279],
                [-963.0, 889.0, 776.0, 0.315, 0.895, 0.312],
                [-1000.0, 895.0, 786.0, 0.303, 0.841, 0.448],
                [-1050.0, 895.0, 802.0, 0.249, 0.778, 0.562],
                [-1110.0, 898.0, 812.0, 0.149, 0.779, 0.612],
                [-1190.0, 897.0, 822.0, 0.040, 0.765, 0.643],
            ]
        )
        self.slope(guides[:, :3], guides[:, 3:], 165.0)

    def sample(self, q):
        x, k = q.T

        def h(i, j):
            return _coeff(self.x, self.k, x, k, i, j) @ self.controls

        y = h(0, 0)
        dk = h(0, 1)
        return vec(x, y + k, y - k), unit(vec(-2 * h(1, 0), 1 - dk, 1 + dk))

    def fit(self, p):
        return self.sample(uv(p))


def arc(d=160):
    return np.linspace(0.0, 1.0, d + 1)


def retain(car):
    """Keep the original roof, gutters and front. Recover the exact side cut."""
    import flanks

    p, n, f, m = car.get(SHELL)
    p, n, f = flanks.shell(p.copy(), n.copy(), f.copy())
    labels, order = split_groups(p, f)
    keep = []
    for i in order:
        q = p[labels == i]
        if q[:, 2].min() > 1100 and np.abs(q[:, 1]).max() < 553:
            keep.append(i)
    d = p[:, 0] + 680.0
    roof = np.isin(labels, keep)
    d[roof] = 1000.0
    # Remove the old lap behind the transparent screen.
    from glazing import glass_edge

    trim = roof & (np.abs(p[:, 1]) < 468.3)
    d[trim] = p[trim, 0] - glass_edge(np.abs(p[trim, 1])) + 2.0
    p, n, f = clip(p, n, f, d)
    car.use(SHELL)
    car.layer(m, p, f, n=n)
    join = (np.abs(p[:, 0] + 680) < 1e-5) & (p[:, 1] > 465) & (n[:, 1] > 0.10) & (p[:, 1] > 472)
    idx = np.nonzero(join)[0]
    idx = idx[np.argsort(p[idx, 2])]
    return p[idx], unit(n[idx])


def panel(car, skin, join):
    """Trim the exterior net. Blend residuals into the exact flank cross section."""
    p, n = join
    low = p[p[:, 2] < 1000]
    high = p[p[:, 2] > 1000]
    reveal_pts = reveal(arc(174))
    rail = roof_edge(arc(32))
    glass = rear_side(np.r_[np.linspace(0, 0.1, 18)[:-1], np.linspace(0.1, 1, 86)])
    lid = surround(arc(36))
    deck = quarter_edge(arc(68))
    lid[-1] = deck[0]
    split = wheel_part(arc(82))
    arcpts = lip_curve(A * arc(124))[::-1]
    straight = front_run(np.linspace(CZ, 130.0, 32))
    sill = np.linspace(straight[-1], low[0], 22)
    rim = np.vstack(
        [
            low,
            reveal_pts[1:-1],
            high,
            rail[1:-1],
            glass[:-1],
            lid[:-1],
            deck[:-1],
            split[:-1],
            arcpts[:-1],
            straight[:-1],
            sill[:-1],
        ]
    )
    v, f, rings = triangulate(uv(rim), [], 8.0)
    q, m = skin.sample(v)
    i = np.argsort(uv(p)[:, 1])
    delta = np.diff(uv(p[i])[:, 1])
    i = i[np.r_[True, delta > 0.001]]
    orig, axis = skin.fit(p[i])
    t = uv(p[i])[:, 1]
    # The retained pieces of the shell are an earlier scan with a different
    # tessellation. Meet their positions and normals on the actual cut edges.
    blend = (1 - ease(-v[:, 0], 680.0, 784.0))[:, None]

    def offset(values):
        return np.stack([np.interp(v[:, 1], t, d) for d in values.T], axis=-1) * blend

    q += offset(p[i] - orig)
    m = unit(m + offset(n[i] - axis))
    car.layer(car.paint, q, f, n=m, mirror=True)
    # Full depth around each aperture and a rolled return into the shut line.
    for path, depth in [
        (reveal_pts, 14.0),
        (glass, 10.0),
        (lid, 30.0),
        (split, 8.0),
        (rail, 6.0),
        (sill, 6.0),
    ]:
        b, l = skin.fit(path)
        v = uv(path)
        blend = (1 - ease(-v[:, 0], 680.0, 784.0))[:, None]
        b += offset(p[i] - orig)
        car.grid(car.paint, [b, b - 2.0 * l, b - depth * l], mirror=True, flip=True)
        if path is sill:
            car.grid(car.paint, [b, b - 345 * Y], mirror=True)
    # The upper crown rolls into the edge of the deck opening. Keep
    # a real gap and a small radius when viewed from the rear or overhead.
    b, l = skin.fit(deck)
    along = unit(np.gradient(b, axis=0))
    inward = unit(np.cross(along, l))
    radius = 1.15 * (1.0 - 0.88 * ease(arc(len(b) - 1), 0.974, 1.0))[:, None]
    angle = np.linspace(0.0, np.pi * 0.5, 6)[:, None, None]
    n = np.cos(angle) * l - np.sin(angle) * inward
    fold = b + radius * (n - l)
    car.grid(car.paint, fold, n=n, mirror=True)
    foot = fold[-1]
    car.grid(car.seal, [foot, foot - 5.5 * l, foot - 25.0 * l], mirror=True)
    # The narrow shadow behind the painted reveal is visible in exploded view.
    path = np.vstack([glass[:-1], lid])
    b, l = skin.fit(path)
    car.grid(car.seal, [b - 2 * l, b - 4 * l - 8 * Y, b - 14 * l - 18 * Y], mirror=True)


def arch_outer():
    a = np.r_[np.linspace(0, A, 125)[:-1], np.linspace(A, np.pi, 83)]
    return np.vstack(
        [
            front_run(np.linspace(130.0, CZ, 32)[:-1]),
            lip_curve(a[a <= A]),
            rear_run(CZ + RADIUS * np.sin(a[a > A])),
            rear_run(np.linspace(CZ, 258.0, 18)[1:]),
        ]
    )


def rolled_lip(car, skin):
    edge = arch_outer()
    x, y, z = edge.T
    # Continuous offset in the side elevation including the vertical runouts.
    r = unit(vec((x - CX), 0.0, np.maximum(z - CZ, 0.0)))
    toe = ease(260.0 - z, 0.0, 135.0) * (x > CX)
    turn = ease(z, 310.0, 770.0)
    taper = ease(CZ - z, 0.0, 103.2) * (x < CX)
    depth = 35.5 + 2.0 * turn + 1.5 * toe - 20.5 * taper
    flare = 8.0 - 0.2 * turn - 3.5 * toe - 4.0 * taper + 4.6 * ease(CX - x, 230.0, 380.0) * turn
    # The rolled inner corner ends before the outermost tire tread.
    # Follow the trimmed edge exactly where the arch meets the upper
    # quarter. Fair any sub-millimetre differences out by the inner bend.
    join = int(np.argmin(np.linalg.norm(edge - TOP, axis=1)))
    outer = edge.copy()
    outer[: join + 1] = skin.fit(edge[: join + 1])[0]
    seam = 2.45
    grid = []
    for t, b in [
        (0.0, 0.0),
        (0.022, 0.115),
        (0.048, 0.15),
        (0.084, 0.18),
        (0.44, 0.48),
        (0.80, 0.803),
        (0.944, 0.956),
        (0.98, 0.998),
        (0.993, 1.0),
        (1.0, 0.945),
        (1.02, 0.75),
        (1.025, 0.42),
    ]:
        row = edge - r * (depth * t)[:, None] + (b * flare)[:, None] * Y
        row += (outer - edge) * (1.0 - ease(t, 0.0, 0.86))
        grid.append(row)
    back = edge - r * (depth * 1.025)[:, None] - 14 * Y
    # The bumper release line crosses the wheel lip at a shallow angle.
    # Split the curl along that line, then turn the paint back in on each
    # cut face and close the channel behind both returns with a dark seal.
    rows = np.stack(grid + [back])
    local = np.arange(join - 23, join + 18)
    pivot = edge[join]
    sweep = np.zeros(len(rows))
    sweep[:-1] = np.clip((pivot[2] - rows[:-1, join, 2]) / 34.6, 0.0, 1.0)
    sweep[-1] = sweep[-2]
    shift = -6.0 * sweep
    border = []
    for half in (-1, 1):
        block = []
        for j, row in enumerate(rows):
            curve = CubicSpline(local, row[local])
            dx = shift[j] + (0.0 if half == -1 else seam / 6.1)
            if half == -1:
                x = np.arange(join - 22, join + 1, dtype=float)
                x += dx * ease(x, join - 23.0, join)
                section = np.vstack([row[: join - 22], curve(x)])
            else:
                x = np.arange(join, join + 17, dtype=float)
                x += dx * (1.0 - ease(x, join, join + 17.0))
                section = np.vstack([curve(x), row[join + 17 :]])
            block.append(section)
        car.grid(car.paint, block[:-1], mirror=True, flip=True)
        car.grid(car.paint, block[-2:], mirror=True, flip=True)
        a = np.array(block)[:, -1 if half == -1 else 0]
        border.append(a)
    recess = -Y + 0.32 * Z
    for j, c in enumerate(border):
        car.grid(car.paint, [c, c + 1.6 * recess, c + 7.5 * recess], mirror=True, flip=bool(j))
    car.grid(car.seal, [a + 1.55 * recess for a in border], mirror=True, flip=True)
    return back, r


def liner(car, back, radial):
    name = "GT3_Body_Shell_Wheelhouse_Liner"
    v, n, f, m = car.get(name)
    car.use(name)
    front = f[np.all(v[f, 0] > 0, axis=1)]
    idx, remap = np.unique(front.ravel(), return_inverse=True)
    car.layer(m, v[idx], remap.reshape(-1, 3), n[idx])
    # Wheel tubs follow the new opening on the exterior. Leave a black edge
    # behind the curl of paint, and a return along the inside of the liner.
    outer = back - 3.0 * radial + 6.0 * Y
    inner = outer.copy()
    inner[:, 1] = 495.0
    car.grid(
        m,
        [back + 2 * radial, outer, outer - 24 * Y, inner, inner + 15 * radial - 8 * Y],
        mirror=True,
    )
    # The tub rolls inward behind the tire. Close its inboard face with
    # a single trimmed section down to the underside of the rocker panel.
    boundary = inner[:, [0, 2]]
    toe = vec(np.linspace(inner[-1, 0] + 4.0, inner[0, 0] - 3.0, 66), 121.0)
    q, f, _ = triangulate(np.vstack([boundary, toe]), [], 23.0)
    car.layer(m, vec(q[:, 0], 495.0, q[:, 1]), f, flip=True, mirror=True)


def build(car):
    join = retain(car)
    skin = Skin()
    panel(car, skin, join)
    liner(car, *rolled_lip(car, skin))
    return skin
