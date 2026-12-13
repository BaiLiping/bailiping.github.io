"""Tail light cassette, reflectors and dimensional rear lettering.

All dimensions are in full-size millimetres. Use the same belt station for
the quarter-panel trim, the smoked housing, and the machined lower shelf.
"""
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from surface import unit, vec, Z, ease, triangulate
from tail_curves import lamp_edge
from valance import _recede
from rear_fascia import END, station, _opening, L

TRIM = "GT3_Taillight_Gloss_Black_Trim"
RED = "GT3_Taillight_Rear_Ruby_Lens"
TAIL = "GT3_Taillight_LED_Tail_Red"
CLEAR = "GT3_Taillight_Rear_Clear_Optic"
DARK = "GT3_Taillight_Outer_Tail_Optic"
SCRIPT = "GT3_Rear_PorscheWordmark_Rear_Graphite"
BADGE = "GT3_Rear_GT3Badge_Gloss_Black_Trim"


class Cassette:
    def __init__(self, car, cap):
        hi = lamp_edge(np.linspace(0.0, END, 405))
        s = station(hi)
        s[0] = 0.0
        self.end = s[-1]
        self.top = CubicSpline(s, hi)
        q = _opening()
        p, n = cap.form(q)
        self.bottom = CubicSpline(q[:, 0] / L, p)
        self.s = np.linspace(0.0, self.end - 0.001, 194)
        self.limit = PchipInterpolator(p[:63, 1], q[:63, 0] / L)
        self.gloss = car.mats["Gloss_Black_Trim"]
        self.trim = car.coat("Tail_Anthracite", [0.043, 0.044, 0.048], 0.21, 0.36)
        self.chrome = car.coat("Tail_Black_Chrome", [0.035, 0.037, 0.044], 0.67, 0.29)
        self.recess = car.coat("Tail_Letter_Recess", [0.003, 0.0035, 0.004], 0.065, 0.47)
        self.mat = car.mats["Rear_Graphite"]
        self.smoke = car.coat("Tail_Smoke", [0.073, 0.075, 0.082], 0.23, 0.26)

    def form(self, s, h, d=0.0):
        """Station, fractional height down from the lid, depth toward observer."""
        s, h, d = np.broadcast_arrays(s, h, d)
        v = np.abs(s)
        a, b = self.top(v), self.bottom(v)
        r = (1.0 - 0.64 * ease(v, 0.39, 0.62)) * (1.0 - ease(v, 0.79, self.end))
        # The blade turns under a deeper outer rim, leaving a tapered black
        # pocket below the end of the fender.
        inset = 17.5 * ease(v, 0.105, 0.700) * (1.0 - ease(v, 0.778, self.end))
        inset *= ease(h, 0.03, 0.105) * (1.0 - ease(h, 0.35, 0.525))
        p = a + (b - a) * h[..., None] - _recede(v) * (r * d - inset)[..., None]
        return p * vec(1, np.where(s < 0, -1.0, 1.0), 1.0)

    def belt(self, car, mat, profile, s=None):
        s = self.s if s is None else s
        h, d = np.asarray(profile).T
        car.grid(mat, self.form(s, h[:, None], d[:, None]), mirror=True)

    def case(self, car):
        car.use(TRIM)
        # Shadow line behind the lid, roof of the slot, and an actual step
        # around the lettering panel. Each shelf has its own small edge radius.
        self.belt(
            car,
            self.recess,
            [
                [-0.05, -10.0],
                [0.0, -5.0],
                [0.040, -0.5],
                [0.13, -13.0],
                [0.45, -19.0],
                [0.784, -26.0],
                [1.0, -9.0],
                [1.04, -6.0],
            ],
        )
        self.belt(
            car,
            self.trim,
            [
                [0.012, -1.0],
                [0.031, 0.15],
                [0.056, 0.18],
                [0.075, -0.45],
                [0.17, -7.0],
                [0.35, -7.0],
                [0.407, -5.0],
                [0.427, 0.5],
                [0.449, 5.0],
                [0.475, 10.0],
                [0.50, 13.0],
                [0.527, 14.0],
            ],
        )
        self.belt(
            car,
            self.chrome,
            [
                [0.51, 13.58],
                [0.536, 14.2],
                [0.551, 13.9],
                [0.567, 12.0],
                [0.569, 5.0],
                [0.56, -8.0],
            ],
        )
        # Matte backing in the deep central slot. The sides of the raised
        # letters remain visible in both rear three-quarter views.
        self.belt(car, self.recess, [[0.546, -9.0], [0.878, -24.0], [0.927, -22.0]])
        shelf = car.coat("Tail_Reflection_Shelf", [0.005, 0.006, 0.008], 0.18, 0.40)
        self.belt(
            car, shelf, [[0.876, -23.0], [0.885, -19.0], [0.889, -4.0], [0.895, 1.5], [0.898, 3.0]]
        )
        self.belt(
            car,
            self.gloss,
            [
                [0.898, 3.0],
                [0.902, 4.0],
                [0.919, 5.0],
                [0.943, 4.0],
                [0.962, 2.6],
                [0.98, 0.5],
                [1.0, -0.7],
                [1.03, -5.0],
            ],
        )
        self.belt(
            car,
            self.trim,
            [[0.53, 13.0], [0.59, 12.0], [0.735, 8.0], [0.88, 3.8], [0.92, 1.0]],
            np.linspace(0.225, self.end - 0.001, 151),
        )
        # Slender divisions between the smoked end pieces and center blade.
        s = 0.224 + np.array([0.0008, 0.0008, 0.0008, -0.0008, -0.0008])
        v = np.array([0.53, 0.61, 0.90, 0.90, 0.53])
        d = np.array([12.0, 10.0, 2.0, 2.0, 12.0])
        car.grid(self.trim, [self.form(s, v, d), self.form(s, v, d - 22.0)], mirror=True, loop=True)
        self.belt(
            car,
            self.recess,
            [
                [0.421, 1.7],
                [0.469, 10.8],
                [0.541, 15.2],
                [0.601, 14.1],
                [0.752, 9.3],
                [0.909, 6.6],
                [0.993, 0.7],
            ],
            np.linspace(0.212, 0.2146, 4),
        )
        self.belt(
            car,
            self.recess,
            [[0.03, -1.0], [0.15, -7.0], [0.50, -6.0], [0.93, -10.0], [0.985, -1.0]],
            np.linspace(self.end - 0.0025, self.end - 0.0001, 4),
        )
        # Behind the removable cassette, close the body to the engine bay.
        car.use("GT3_Body_Shell_Rear_Lamp_Carrier")
        s = self.s
        a = self.top(s)
        b = self.bottom(s)
        u = _recede(s)
        car.grid(
            car.seal,
            [
                a + u * 5.0 + 4.0 * Z,
                a + u * 42.0 + 6.0 * Z,
                b + u * 53.0 - 7.0 * Z,
                b + u * 6.0 - 3.0 * Z,
            ],
            mirror=True,
        )
        for t in (0.26, 0.555, 0.79):
            center = self.form(t, 0.50) + _recede(t) * 46.0
            car.disc(car.mats["Bolt_Black_Oxide"], center, -_recede(t), 8.0, 6.0, 18, 0.7)
            car.disc(
                car.mats["Bolt_Black_Oxide"],
                center * [1, -1, 1],
                -_recede(t) * [1, -1, 1],
                8.0,
                6.0,
                18,
                0.7,
            )

    def red(self, car):
        # The red blade projects beyond the black housing at the centre.
        # Its end rolls inward under the quarter, leaving a separate dark optic.
        car.use(RED)
        ruby = car.mats["Rear_Ruby_Lens"]
        dark = car.mats["Outer_Tail_Optic"]
        car.g["materials"][ruby]["pbrMetallicRoughness"]["baseColorFactor"] = [
            0.155,
            0.002,
            0.006,
            1.0,
        ]
        p = np.array(
            [
                [0.044, -1.0],
                [0.055, 4.0],
                [0.081, 9.0],
                [0.141, 14.0],
                [0.204, 16.0],
                [0.264, 15.8],
                [0.329, 13.6],
                [0.376, 9.6],
                [0.382, 5.0],
                [0.405, 0.4],
                [0.417, -2.0],
                [0.411, -7.0],
                [0.32, -15.0],
                [0.12, -12.0],
                [0.050, -1.0],
            ]
        )

        def blade(h, d, u):
            s = u * (
                0.751
                - 0.025 * ease(h, 0.078, 0.40)
                - 0.022 * (1.0 - ease(h, 0.058, 0.18))
                - 0.005 * ease(h, 0.32, 0.415)
            )
            return self.form(s, h, d - 8.0 * ease(s, 0.44, 0.74))

        def layer(mat, q):
            h, d = q.T
            car.grid(mat, blade(h[:, None], d[:, None], np.linspace(0, 1, 165)), mirror=True)

        layer(ruby, p[1:8])
        layer(dark, p[7:])
        layer(dark, p[:2])
        # Narrow individual red carriers form the secondary line under the lens.
        car.use(TAIL)
        led = car.mats["LED_Tail_Red"]
        car.g["materials"][led]["emissiveFactor"] = [0.083, 0.001, 0.001]
        car.g["materials"][led]["pbrMetallicRoughness"]["baseColorFactor"] = [
            0.21,
            0.002,
            0.004,
            1.0,
        ]
        layer(led, np.array([[0.173, 15.3], [0.213, 16.6], [0.239, 16.5], [0.262, 16.1]]))
        layer(led, np.array([[0.356, 12.0], [0.368, 11.0], [0.378, 9.5]]))
        car.use(DARK)
        car.grid(dark, [blade(*p.T, u) for u in (1.0, 1.003)], mirror=True)
        self.belt(
            car,
            self.trim,
            [[0.06, -6.0], [0.14, -4.0], [0.40, -4.0], [0.43, 0.0]],
            np.linspace(0.675, 0.87, 48),
        )
        # Recessed smoked trapezoids over the outer end of each reversing lamp.
        for mat, size, depth in [(self.recess, 0.0, 0.0), (self.smoke, 0.005, 2.2)]:
            v = np.linspace(0.0, 1.0, 14)[:, None]
            a = 0.754 - 0.030 * v + size
            b = 0.837 - 0.023 * v - 0.028 * v**3 - size
            h = 0.106 + size * 6.0 + (0.31 - 13.0 * size) * v
            w = np.linspace(0.0, 1.0, 20)
            car.grid(
                mat,
                self.form(a + (b - a) * w, h, 3.0 + depth + 2.4 * np.sin(np.pi * w)),
                mirror=True,
            )

    def clear(self, car):
        car.use(CLEAR)
        optic = car.mats["Rear_Clear_Optic_Crisp"]
        car.g["materials"][optic]["pbrMetallicRoughness"].update(
            baseColorFactor=[0.286, 0.300, 0.325, 1.0], metallicFactor=0.27, roughnessFactor=0.29
        )

        def pane(h, d, t):
            a = 0.256 - 0.0061 * (h - 0.613) / 0.24
            b = 0.769 - 0.021 * ease(h, 0.595, 0.885)
            return self.form(a + (b - a) * t, h, d)

        t = np.linspace(0, 1, 118)
        grid = [
            [0.591, 10.9],
            [0.604, 12.9],
            [0.631, 13.3],
            [0.665, 13.1],
            [0.727, 11.65],
            [0.785, 9.55],
            [0.831, 7.23],
            [0.857, 5.7],
            [0.873, 3.8],
            [0.88, 1.2],
        ]
        h, d = np.array(grid).T
        car.grid(optic, pane(h[:, None], d[:, None], t), mirror=True)
        for r in (0.0, 1.0):
            car.grid(self.smoke, [pane(h, d, r), pane(h, d - 8.0, r)], mirror=True, flip=r == 0.0)
        # Chamfered ends to the light guide under the clear lens.
        for t0 in [0.016, 0.032, 0.968, 0.984]:
            h, d = np.array(grid).T
            car.grid(
                self.smoke, [pane(h, d + 0.12, t0), pane(h, d + 0.13, t0 + 0.0017)], mirror=True
            )
        guide = car.coat("Tail_Light_Guide", [0.46, 0.48, 0.52], 0.31, 0.27)
        self.belt(
            car,
            guide,
            [[0.668, 13.2], [0.682, 13.15], [0.699, 12.85]],
            np.linspace(0.268, 0.739, 152),
        )
        # Prismatic facets below the upper chamfer of each clear strip.
        a = np.linspace(0.013, 0.987, 136)
        xyz = np.stack(
            [
                pane(0.65, 13.3, a),
                pane(0.707, 12.55, a),
                pane(0.692, 12.83, a + 0.00265),
                pane(0.657, 13.43, a + 0.00265),
            ],
            1,
        )
        f = np.arange(len(a))[:, None] * 4 + np.array([0, 2, 1, 0, 3, 2])
        car.layer(optic, xyz, f, mirror=True)


def build(car, cap):
    b = Cassette(car, cap)
    b.case(car)
    b.red(car)
    b.clear(car)
    _script(car, b)
    _badge(car, cap, b)


def _round(controls):
    """Quadratic fillets at the vertices of a glyph in face coordinates."""
    a, b, r = np.asarray(controls, float).T
    c = np.stack((a, b), 1)
    out = []
    for i, p in enumerate(c):
        left, right = c[i - 1] - p, c[(i + 1) % len(c)] - p
        d = min(r[i], np.linalg.norm(left) * 0.49, np.linalg.norm(right) * 0.49)
        t = np.linspace(0.0, 1.0, 6 if d > 1 else 3)[:, None]
        out.extend(p + d * (unit(left) * (1.0 - t) ** 2 + unit(right) * t**2))
    return np.array(out)


def _rect(a, b, c, d, r):
    return _round([(a, b, r), (c, b, r), (c, d, r), (a, d, r)])


def _letter(car, mat, wall, outline, mapper, depth, r=0.38):
    """Independent face, bevel and extrusion following a curved carrier."""
    u, f, rings = triangulate(outline[0], outline[1:], 6.75)
    car.layer(mat, mapper(u, depth), f, flip=True)
    for i, ring in enumerate(rings):
        # Offset toward the material, including the opposite side of holes.
        a = np.roll(ring, 1, axis=0)
        b = np.roll(ring, -1, axis=0)
        positive = (ring[:, 0] * b[:, 1] - ring[:, 1] * b[:, 0]).sum() > 0
        flip = bool(i) == positive
        d = unit(unit(ring - a) + unit(b - ring))
        inset = np.stack((d[:, 1], -d[:, 0]), 1) * (-1 if flip else 1)
        p = mapper(ring, depth)
        edge = mapper(ring + inset * r, depth - r)
        car.grid(
            mat, [p, mapper(ring + inset * r * 0.72, depth - 0.27 * r), edge], loop=True, flip=flip
        )
        car.grid(wall, [edge, mapper(ring + inset * r, 0.0)], loop=True, flip=flip)


def lettering():
    """Outlines shared by the raised rear emblem and the PCCB calipers."""
    p = [
        (0, 0, 0.7),
        (61, 0, 4.4),
        (61, 12.8, 4.5),
        (5.5, 12.8, 0.85),
        (5.5, 19, 0.62),
        (0, 19, 0.65),
    ]
    hole = _rect(5.5, 3.8, 55.55, 9.15, 1.4)
    r = [
        (0, 0, 0.7),
        (61, 0, 4.1),
        (61, 12.4, 4.1),
        (55.2, 12.4, 1.0),
        (61.5, 18.95, 0.49),
        (54.4, 18.95, 0.42),
        (48.15, 12.5, 0.75),
        (5.5, 12.5, 0.8),
        (5.5, 19, 0.64),
        (0, 19, 0.61),
    ]
    s = [
        (61.0, 0.0, 0.74),
        (61.0, 3.8, 0.64),
        (5.4, 3.8, 1.6),
        (5.4, 7.55, 1.55),
        (61.0, 7.55, 4.8),
        (61.0, 19.0, 4.9),
        (0.0, 19.0, 0.72),
        (0.0, 15.2, 0.72),
        (55.6, 15.2, 1.5),
        (55.6, 11.38, 1.44),
        (0.0, 11.38, 4.7),
        (0.0, 0.0, 4.7),
    ]
    c = [
        (61, 0, 0.72),
        (61, 3.92, 0.68),
        (5.45, 3.92, 1.5),
        (5.45, 15.08, 1.45),
        (61, 15.08, 0.72),
        (61, 19, 0.72),
        (0, 19, 4.7),
        (0, 0, 4.7),
    ]
    h = [
        (0, 0, 0.71),
        (5.6, 0, 0.68),
        (5.6, 7.6, 0.68),
        (55.4, 7.6, 0.68),
        (55.4, 0, 0.68),
        (61, 0, 0.7),
        (61, 19, 0.7),
        (55.4, 19, 0.68),
        (55.4, 11.4, 0.68),
        (5.6, 11.4, 0.68),
        (5.6, 19, 0.68),
        (0, 19, 0.71),
    ]
    e = [
        (61, 0, 0.68),
        (61, 3.8, 0.68),
        (5.5, 3.8, 0.65),
        (5.5, 7.63, 0.65),
        (59.2, 7.63, 0.68),
        (59.2, 11.37, 0.68),
        (5.5, 11.37, 0.65),
        (5.5, 15.2, 0.65),
        (61, 15.2, 0.68),
        (61, 19, 0.68),
        (0, 19, 0.68),
        (0, 0, 0.68),
    ]
    faces = [
        (_round(p), hole),
        (_rect(0, 0, 61, 19, 4.3), _rect(5.4, 3.8, 55.6, 15.2, 1.6)),
        (_round(r), hole),
        (_round(s),),
        (_round(c),),
        (_round(h),),
        (_round(e),),
    ]
    return faces


def _script(car, b):
    # Seven separate graphite faces. A small radius on each letter catches
    # the light, with deeper black shanks sitting behind the face.
    faces = lettering()
    car.use(SCRIPT)
    metal = car.coat("Tail_Raised_Type", [0.17, 0.179, 0.19], 0.54, 0.35)
    for i, face in enumerate(faces):

        def place(q, depth):
            y = (3 - i) * 81.8 + 30.5 - q[:, 0]
            s = np.sign(y) * b.limit(np.abs(y))
            return b.form(s, 0.584 + q[:, 1] / 79.0, -11.0 - q[:, 1] * 0.535 + depth)

        _letter(car, metal, b.recess, face, place, 25.0, 0.54)


def _badge(car, cap, b):
    # The stamped G and 3 have a curved outline in their own plane.
    def path(data):
        p = []
        for v in data:
            if len(v) == 2:
                p.append(np.array(v, float))
            else:
                t = np.linspace(0.1, 1.0, 10)[:, None]
                a, c, d = np.asarray(v).reshape(3, 2)
                p.extend(
                    p[-1] * (1.0 - t) ** 3
                    + 3 * a * t * (1.0 - t) ** 2
                    + 3 * c * t * t * (1.0 - t)
                    + d * t**3
                )
        return np.array(p)

    g = path(
        [
            (54, 0),
            (48.8, 3.5),
            (39, 3.5),
            (22, 3.5, 8, 10.8, 7.6, 13.3),
            (7, 16.3, 25.9, 14.4, 31, 12.1),
            (35, 10.25),
            (28, 10.25),
            (32.4, 7.2),
            (47.0, 7.2),
            (37.9, 13.8),
            (32.5, 17.1, 24.6, 18.1, 11.2, 18.1),
            (-6.0, 18.1, -0.8, 11.4, 7.2, 7.65),
            (15.0, 3.92, 27.7, 0.0, 40.1, 0.0),
        ]
    )
    t = _round(
        [
            (56, 0, 0.3),
            (95.7, 0, 0.26),
            (90.8, 3.5, 0.3),
            (74.9, 3.5, 0.24),
            (54.0, 18.0, 0.3),
            (46.6, 18, 0.21),
            (67.4, 3.5, 0.3),
            (51.0, 3.5, 0.29),
        ]
    )
    three = path(
        [
            (98.0, 0),
            (119.0, 0),
            (137.6, 0.1, 131.0, 6.9, 118.5, 8.5),
            (128.0, 11.0, 112.7, 18.0, 97.0, 18.0),
            (73.7, 18.0),
            (78.9, 14.5),
            (99.0, 14.5),
            (109.3, 14.5, 117.7, 10.4, 106.9, 10.5),
            (93.6, 10.5),
            (98.2, 7.3),
            (109.2, 7.3),
            (119.7, 7.3, 127.6, 3.5, 116.3, 3.5),
            (93.0, 3.5),
        ]
    )

    def place(q, depth):
        y = 65.0 - q[:, 0]
        z = 704.0 - q[:, 1] * 1.05
        s = np.abs(y) / L
        for _ in range(3):
            param = np.c_[L * s, z - 653.0 + 5.0 * s * s]
            s = s + (np.abs(y) - cap.point(param)[:, 1]) / L
        p, n = cap.form(param)
        return (p + (depth - 0.45) * n) * vec(1, np.sign(y), 1)

    car.use(BADGE)
    graphite = car.coat("GT3_Script_Black_Chrome", [0.114, 0.122, 0.136], 0.55, 0.29)
    for glyph in [g - vec(1.7, 0.0), t, three + vec(1.9, 0.0)]:
        _letter(car, graphite, b.recess, [glyph], place, 2.72, 0.38)
