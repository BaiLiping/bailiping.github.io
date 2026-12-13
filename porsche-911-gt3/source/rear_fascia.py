"""Upper GT3 rear fascia and its continuous light-bar recess.

The upper surface is parameterized by distance along the bumper crown
and height, then trimmed against the lamp, rear quarters and wheel arches.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.sparse import vstack, csr_matrix, kron, diags
from scipy.sparse.linalg import spsolve
from surface import Z, unit, ease, triangulate, SHELL
from tail_curves import lamp_edge
from valance import shoulder, _recede, edge
from quarters import Skin, rear_run, _coeff, arc

# First point behind the outer tail insert where the painted parting line starts.
END = 810.0
L = 1342.4


def station(p):
    """Foot of each surface point on the curved bumper baseline."""
    p = np.atleast_2d(p)
    s = np.arctan2(p[:, 1], -p[:, 0] - 1450.0) * 0.675
    for _ in range(8):
        d = (shoulder(s + 0.00001) - shoulder(s - 0.00001)) / 0.00002
        d[:, 2] = 0.0
        s = s + np.sum((p - shoulder(s)) * d, 1) / np.sum(d * d, 1)
    return s


def _at(p):
    s = station(p)
    h = p[:, 2] - shoulder(s)[:, 2]
    return np.c_[L * s, h]


def _d(s, p):
    return np.sum((p - shoulder(s)) * _recede(s), -1)


def _low(s):
    # Outer chamfer rolls into the upturned corner of the insert.
    tip = _parting(0.0)
    end = station(tip)[0]
    return CubicSpline(
        [0.0, 0.18, 0.38, 0.53, 0.66, 0.75, 0.782, 0.801, 0.819, 0.838, 0.861, 0.883, end],
        [
            721.5,
            719.5,
            714.4,
            710.2,
            705.7,
            703.6,
            703.0,
            703.9,
            707.7,
            715.3,
            729.4,
            746.6,
            tip[2],
        ],
        bc_type=((1, 0.0), (1, 1060.0)),
    )(s)


def _parting(t):
    return lamp_edge(END + (911.0 - END) * np.asarray(t))


def _opening():
    # Keep a nearly horizontal lower edge below the wordmark. At the ends
    # the surround rises into the fender with a rolled corner.
    t = station(_parting(0.0))[0]
    s = np.r_[np.linspace(0, 0.76, 158, endpoint=False), np.linspace(0.76, t, 50)]
    h = _low(s) - shoulder(s)[:, 2]
    h[-1] = _parting(0.0)[2] - shoulder(s[-1])[2]
    return np.c_[L * s, h]


def _boundary(h):
    # A small fillet carries the foremost tangent of the lower part up
    # onto the painted ledge. The second term has zero slope on that edge.
    return 7.8 * (1.0 - np.exp(-h / 7.8))


class Fascia:
    def __init__(self, skin=None):
        self.skin = Skin() if skin is None else skin
        self.x = np.arange(-400.0, 1880.0, 95.0)
        self.y = np.arange(-150.0, 310.0, 45.0)
        nx, ny = len(self.x) - 4, len(self.y) - 4

        def D(n, power):
            return csr_matrix(np.diff(np.eye(n), n=power, axis=0))

        terms = []
        goals = []
        for i, j, w in [
            (3, 0, 1.7),
            (1, 2, 1.5),
            (2, 1, 1.9),
            (0, 3, 1.9),
            (2, 0, 0.92),
            (1, 1, 1.15),
            (0, 2, 1.2),
            (0, 1, 0.48),
        ]:
            p = kron(D(nx, i), D(ny, j), format="csr")
            terms.append(w * p)
            goals.append(np.zeros(p.shape[0]))

        def constrain(s, h, slope, weight):
            w = np.broadcast_to(weight, np.shape(s))
            terms.append(diags(w) @ _coeff(self.x, self.y, L * s, h))
            goals.append(slope * w)

        def meet(p, weight):
            x, h = _at(p).T
            s = x / L
            a = _d(s, edge(s, 1.0))
            b = _boundary(h)
            safe = h - b
            k = safe > 0.01
            constrain(s[k], h[k], ((_d(s, p) - a * b)[k] / safe[k]), safe[k] * weight)

        # Profile guides across the flat, through the corner and along
        # the side. The panel relaxes continuously toward the wheel.
        guides = np.array(
            [
                [0.0, 0.727, 0.774],
                [0.12, 0.78, 0.826],
                [0.25, 0.913, 0.989],
                [0.40, 1.075, 1.114],
                [0.53, 1.15, 1.20],
                [0.64, 1.30, 1.38],
                [0.71, 1.45, 1.60],
                [0.755, 1.58, 1.73],
                [0.797, 1.58, 1.69],
                [0.836, 1.32, 1.33],
                [0.88, 0.91, 0.89],
                [0.935, 0.506, 0.578],
                [0.974, 0.296, 0.452],
                [1.0, 0.04, 0.345],
                [1.045, -0.06, 0.241],
                [1.09, -0.09, 0.135],
                [1.115, -0.09, 0.055],
            ]
        )
        for j, h in enumerate([20.0, 91.0]):
            s = np.r_[-guides[3:0:-1, 0], guides[:, 0]]
            values = np.r_[guides[3:0:-1, j + 1], guides[:, j + 1]]
            constrain(s, h + s * 0, values, 3.8)
        meet(rear_run(np.linspace(648.1, 747.0, 35)), 0.64)
        meet(_parting(arc(35)), 0.48)
        # Bring the returning corner to the outer point of the smoked optic.
        meet(_parting(np.array([0.0])), 5.0)
        # Bring the shoulder around to the tangent of the rear wing as
        # well as its edge. No isolated bulge above the bumper release.
        seam = _parting(arc(29))
        q, n = self.skin.fit(seam)
        u, h = _at(q).T
        s = u / L
        t = -n[:, 2] / (_recede(s) * n).sum(1)
        w = 88.0 * (1.0 - ease(s, 0.994, 1.08)) + 12.0
        roll = np.exp(-h / 7.8)
        terms.append(
            diags(w * (1.0 - roll)) @ _coeff(self.x, self.y, u, h)
            + diags(w * (h - _boundary(h))) @ _coeff(self.x, self.y, u, h, 0, 1)
        )
        goals.append(w * (t - roll * _d(s, edge(s, 1.0))))
        b = vstack(terms, format="csr")
        self.controls = spsolve((b.T @ b).tocsc(), b.T @ np.concatenate(goals))

    def point(self, q):
        s, h = q[:, 0] / L, q[:, 1]
        a = _d(s, edge(s, 1.0))
        u = _coeff(self.x, self.y, q[:, 0], h) @ self.controls
        b = _boundary(h)
        d = a * b + u * (h - b)
        return shoulder(s) + h[:, None] * Z + _recede(s) * d[:, None]

    def form(self, q):
        normal = unit(
            np.cross(
                self.point(q + [0, 0.01]) - self.point(q - [0, 0.01]),
                self.point(q + [0.01, 0]) - self.point(q - [0.01, 0]),
            )
        )
        normal[np.abs(q[:, 0]) < 0.001, 1] = 0.0
        return self.point(q), normal

    def sill(self, s):
        s = np.atleast_1d(s)
        z = _low(s)
        return self.form(np.c_[L * s, z - shoulder(s)[:, 2]])

    def build(self, car):
        shoulder_q = np.c_[L * arc(184), np.zeros(185)]
        wheel = _at(rear_run(np.linspace(648.0, 747.0, 35)))
        side = _at(_parting(arc(52)))
        side[:, 1] -= 2.38
        side[-1] = _at(rear_run(np.array([744.65])))[0]
        wheel[-1] = side[-1]
        opening = _opening()
        # End the painted return at the lower side of the panel gap.
        # The last few mm of the pointed light continue within the seam.
        a, b = opening[-2:].copy()
        cut = (side[0, 1] - a[1]) / (b[1] - a[1])
        opening[-1] = side[0] = a + cut * (b - a)
        center = np.linspace(opening[0], shoulder_q[0], 16)
        trim = np.vstack(
            [shoulder_q[:-1], wheel[:-1], side[::-1][:-1], opening[::-1][:-1], center[:-1]]
        )
        extra = [shoulder_q + [0, h] for h in (2.0, 5.0, 9.0, 14.0, 21.0, 29.0)]
        q, f, _ = triangulate(trim, [], 7.3, extra)
        p, n = self.form(q)
        car.use(SHELL)
        car.layer(car.paint, p, f, n=n, flip=True, mirror=True)
        for rim in (side, opening):
            p, n = self.form(rim)
            car.grid(car.paint, [p, p - n * 2.2, p - n * 9.5 + Z * 2.0], mirror=True, flip=True)
        p, n = self.form(side)
        q, m = self.skin.fit(_parting(arc(52)))
        car.grid(
            car.seal,
            [q + 3.0 * Z - 3.0 * m, q - 1.3 * m, p - 1.25 * n, p - 4.0 * n - 3.0 * Z],
            mirror=True,
        )
        car.grid(
            car.seal, [q - 5.0 * m, q + 3.0 * Z - 9.0 * m, p - 14.0 * n - 3.0 * Z], mirror=True
        )
