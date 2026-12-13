"""Forged center-lock GT3 wheels. Dimensions are millimetres in the assembled car.

The two cameras looking squarely at each wheel establish the window widths,
branch angles and barrel radii. The oblique views set the front and rear dish.
Keep the original wheelspin nodes for steering, rolling and disassembly.
"""
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from surface import unit, vec, ease, triangulate, grid_faces, normals


def _ring(r, count):
    a = np.arange(count) * (2.0 * np.pi / count)
    return r * np.c_[np.sin(a), np.cos(a)]


def _symmetric(points, spacing):
    p = np.asarray(points, float)
    p = np.vstack([p, p[-2::-1] * [-1.0, 1.0]])
    u = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    curve = CubicSpline(u, p, bc_type="periodic")
    # Preserve the tight radii at the head and foot of each aperture.
    n = np.ceil(np.diff(u) / spacing).astype(int)
    return curve(
        np.concatenate([np.linspace(a, b, k, endpoint=False) for a, b, k in zip(u, u[1:], n)])
    )


def _rotate(p, angle):
    a = np.deg2rad(angle)
    return p @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def _windows(front):
    """Two large negative spaces and one through-window per 72-degree sector."""
    dr = 0.0 if front else 13.5
    da = 0.0 if front else -0.35
    db = 0.0 if front else 0.68

    def polar(r, deg):
        a = np.deg2rad(deg)
        return r * np.array([np.sin(a), np.cos(a)])

    broad = _symmetric(
        [
            (0.0, 66.0),
            (10.0, 66.4),
            (19.0, 69.5),
            (31.7, 81.1),
            (44.0, 95.4),
            (50.9, 105.3),
            (54.9, 114.5),
            (57.1, 124.6),
            (61.2, 153.3),
            (65.8, 189.0),
            (69.9, 219.0),
            polar(238.0 + dr, 17.4 + da),
            polar(244.0 + dr, 17.2 + da),
            polar(247.0 + dr, 16.75 + da),
            polar(249.0 + dr, 15.8 + da),
            polar(249.8 + dr, 14.4 + da),
            polar(250.0 + dr, 10.0),
            polar(250.0 + dr, 5.0),
            (0.0, 250.0 + dr),
        ],
        14.0,
    )
    split = _symmetric(
        [
            (0.0, 123.7),
            (6.2, 123.9),
            (10.6, 126.6),
            (16.5, 136.0),
            (23.0, 148.3),
            (30.6, 162.2),
            (38.4, 175.9),
            (49.1, 193.9),
            (56.7, 207.4),
            polar(235.0 + dr, 16.4 + db),
            polar(242.0 + dr, 16.7 + db),
            polar(246.5 + dr, 16.45 + db),
            polar(249.0 + dr, 15.7 + db),
            polar(249.8 + dr, 14.25 + db),
            polar(250.0 + dr, 10.0),
            polar(250.0 + dr, 5.0),
            (0.0, 250.0 + dr),
        ],
        14.0,
    )
    slot = _symmetric(
        [
            (0.0, 62.0),
            (6.0, 62.4),
            (10.0, 64.6),
            (11.4, 69.0),
            (11.5, 83.0),
            (11.3, 103.0),
            (10.9, 111.0),
            (9.5, 115.5),
            (6.2, 117.7),
            (0.0, 118.0),
        ],
        12.0,
    )
    return [
        _rotate(p, a + e)
        for a in range(0, 360, 72)
        for p, e in [(broad, 0.0), (split, 36.0), (slot, 36.0)]
    ]


class Wheel:
    def __init__(self, car, name, inlay):
        self.car = car
        self.name = name
        self.sign = 1 if name[1] == "L" else -1
        self.front = front = name[0] == "F"
        self.axis = np.array([0.0, float(self.sign), 0.0])
        self.origin = np.array([1228.5, 0.0, 343.25] if front else [-1228.5, 0.0, 361.2])
        self.pivot = "Pivot_WheelSpin_" + name
        self.radius = 272.0 if front else 285.5
        self.face = 913.5 if front else 920.5
        self.cap = 878.0 if front else 863.0
        self.satin = car.mats["Wheel_Satin_Black"]
        self.inlay = inlay
        self.oxide = car.mats["Bolt_Black_Oxide"]
        self.orientation = np.array([1.0, self.sign, 1.0])

    def turn(self, mat, profile, count=100):
        """Revolve a section in order from front face to back of barrel."""
        p = np.asarray(profile, float)
        x, z = _ring(1.0, count).T
        r, h = p.T[:, :, None]
        rows = vec(x * r, h, z * r)
        self.car.grid(mat, rows * self.orientation + self.origin, loop=True, flip=self.sign > 0)

    def alloy(self):
        car = self.car
        car.use("GT3_YSpoke_Rim_" + self.name + "_Wheel_Satin_Blac")
        R, front = self.radius, self.front
        y = self.face
        # The rear wheel has a deeper bowl but the same center lock and
        # window dimensions. The back face rises over the brake caliper.
        a = [53.0, 64.0, 80.0, 98.0, 116.0, 130.0, 149.0, 180.0, 218.0, R - 21.0, R - 3.5]
        hi = PchipInterpolator(
            a,
            [878.0, 879.0, 883.0, 889.0, 897.0, 901.0, 905.0, 909.5, 912.5, 913.5, 913.35]
            if front
            else [864.0, 867.0, 874.0, 883.0, 894.0, 900.0, 906.0, 912.0, 917.5, 920.5, 920.35],
        )
        lo = PchipInterpolator(
            a,
            [842.0, 844.0, 849.0, 856.0, 868.0, 881.0, 883.0, 884.0, 886.0, 885.0, 885.0]
            if front
            else [841.0, 843.0, 847.0, 854.0, 865.0, 875.0, 878.0, 881.0, 885.0, 888.0, 888.0],
        )

        # Mill the whole web as one continuous face. The narrow openings
        # between the necks extend right through the wheel, like the forks.
        count = 120
        outline = _ring(R - 15.5, count)
        windows = [_ring(53.0, 50)[::-1], *_windows(front)]
        # Follow the slight crown on each branch all the way to its pointed
        # runout in the outer bead. An annular reveal surrounds the center lock.
        z = np.r_[106.0, 119.0, 135.0, 161.0, 188.0, 210.0, 222.0, R - 39.0, R - 27.0]
        ridge = np.c_[44.9 + 0.135 * z, z]
        extra = [_rotate(ridge * [side, 1.0], a) for side in (-1, 1) for a in range(0, 360, 72)]
        extra.append(_ring(57.0, 50))
        q, f, rings = triangulate(outline, windows, 7.8, extra)

        def height(x, z, curve):
            r = np.hypot(x, z)
            h = curve(r)
            if curve is lo:
                return h
            turn = np.pi / 5.0
            a = np.abs((np.arctan2(x, z) + turn) % (2.0 * turn) - turn)
            d = r * (np.sin(a) - 0.135 * np.cos(a)) - 44.9
            soft = np.exp(-((d / 4.7) ** 2))
            blend = ease(r, 106.0, 138.0) * (1.0 - ease(r, R - 15.0, R - 4.0))
            reveal = 2.45 * np.exp(-(((r - R + 20.0) / 7.9) ** 2))
            seat = 2.3 * np.exp(-(((r - 57.0) / 3.2) ** 2))
            return h + seat - (1.33 + reveal) * blend * (1.0 - soft)

        def skin(q, curve):
            x, z = q.T
            gx = (height(x - 0.02, z, curve) - height(x + 0.02, z, curve)) / 0.04
            gz = (height(x, z - 0.02, curve) - height(x, z + 0.02, curve)) / 0.04
            return vec(x, height(x, z, curve), z), unit(vec(gx, 1.0, gz))

        def face(curve, front_face):
            p, n = skin(q, curve)
            if not front_face:
                n = -n
            car.layer(
                self.satin,
                p * self.orientation + self.origin,
                f,
                n * self.orientation,
                flip=(self.sign > 0) == front_face,
            )

        face(hi, True)
        face(lo, False)

        # Only the outboard skin reaches the outer bead. Return the web
        # inside the barrel wall so the back of the web and rim channel
        # join without any coplanar faces or a zero-thickness seam.
        lip_rows = [skin(_ring(R - t, count), hi) for t in (15.5, 11.5, 7.5, 3.5)]
        p, n = map(np.array, zip(*lip_rows))
        car.grid(
            self.satin,
            p * self.orientation + self.origin,
            n=n * self.orientation,
            loop=True,
            flip=self.sign > 0,
        )

        for edge in rings[1:]:
            tangent = unit(np.roll(edge, -1, axis=0) - np.roll(edge, 1, axis=0))
            inward = tangent[:, [1, 0]] * [-1.0, 1.0]
            dd = np.roll(tangent, -1, axis=0) - np.roll(tangent, 1, axis=0)
            span = np.linalg.norm(np.roll(edge, -1, axis=0) - np.roll(edge, 1, axis=0), axis=1)
            curvature = np.sum(dd * inward, axis=1) / span
            lip = np.minimum(2.55, 0.72 / np.maximum(curvature, 0.0001))
            rows = []
            for shift, drop, curve in [
                (0.0, 0.0, hi),
                (0.73, -0.84, hi),
                (1.0, -2.95, hi),
                (1.0, 2.15, lo),
                (0.0, 0.0, lo),
            ]:
                x, z = (edge + inward * (lip * shift)[:, None]).T
                rows.append(vec(x, height(x, z, curve) + drop, z))
            p = np.array(rows)
            walls = grid_faces(*p.shape[:2], loop=True)
            n = normals(p.reshape(-1, 3), walls[:, ::-1]).reshape(p.shape)
            n[0] = skin(edge, hi)[1]
            n[-1] = -skin(edge, lo)[1]
            car.layer(
                self.satin,
                p * self.orientation + self.origin,
                walls,
                n * self.orientation,
                flip=self.sign > 0,
            )

        # Visible bead, drop into the rim channel, then the back of the wheel.
        back = (674.0 if front else 621.0) - y
        B = lo(R - 15.5) - y
        self.turn(
            self.satin,
            [
                (R + r, y + h)
                for r, h in [
                    (-3.5, -0.15),
                    (-0.65, -1.2),
                    (0.0, -3.6),
                    (0.0, -9.0),
                    (-12.0, -18.0),
                    (-12.0, back + 18.0),
                    (-3.0, back + 9.0),
                    (-4.0, back + 2.0),
                    (-7.0, back),
                    (-16.0, back),
                    (-21.0, back + 7.0),
                    (-28.0, -83.0),
                    (-28.0, -58.0),
                    (-35.0, -50.0),
                    (-36.0, -40.0),
                    (-34.0, B - 4.0),
                    (-28.0, B - 1.6),
                    (-15.5, B),
                ]
            ],
            count,
        )

    def center(self):
        car = self.car
        y, s = self.cap, self.sign
        car.use("GT3_CenterLockHub_" + self.name + "_Wheel_Satin_Blac")

        def spin(mat, profile, n=44):
            self.turn(mat, [(r, y + t) for r, t in profile], n)

        # Recessed lock seat, bearing sleeve and outer shoulder.
        spin(
            self.satin,
            [
                (30.0, -5.0),
                (44.0, -4.8),
                (46.0, -4.1),
                (48.0, -1.0),
                (50.0, -0.75),
                (51.0, -1.6),
                (51.0, -12.0),
                (31.0, -16.0),
                (29.0, -18.0),
                (29.0, -95.0),
                (20.0, -95.0),
                (20.0, -14.0),
                (30.0, -5.0),
            ],
        )
        car.use("GT3_CenterLockHub_" + self.name + "_Black_Oxide", self.pivot)
        # Twelve scallops and a narrow turned bevel around the lock.
        count = 72
        a = np.arange(count) * (2.0 * np.pi / count)
        teeth = np.tile([0.0, 0.13, 0.89, 1.0, 0.89, 0.13], 12)
        p = []
        for r, h, depth in [
            (31.1, -5.7, 0.0),
            (31.1, -0.8, 0.0),
            (31.8, 0.0, 0.0),
            (33.8, 0.32, 0.0),
            (35.4, 0.28, 2.1),
            (36.2, -0.44, 2.6),
            (36.5, -3.3, 2.6),
            (37.5, -4.0, 2.6),
            (43.8, -4.0, 0.0),
            (44.7, -4.6, 0.0),
            (44.7, -6.4, 0.0),
            (31.1, -5.7, 0.0),
        ]:
            radius = r + depth * teeth
            p.append(vec(radius * np.sin(a), y + h, radius * np.cos(a)))
        car.grid(self.oxide, np.array(p) * self.orientation + self.origin, loop=True, flip=s > 0)

        car.use("GT3_CenterCrestCap_" + self.name + "_Wheel_Satin_Blac")
        car.disc(self.satin, self.origin + (y - 4.5) * self.axis, self.axis, 30.5, 9.0, 44, 1.1)
        spin(self.satin, [(27.5, -0.1), (28.0, 0.27), (29.0, 0.28), (29.5, -0.1), (27.5, -0.1)])
        # Keep the original three-dimensional GT3 lettering on the cap.
        label = "GT3_CenterCrestCap_" + self.name + "_Machined_Billet_"
        v, n, f, _ = car.get(label)
        car.use(label)
        origin = self.origin + y * self.axis
        scale = np.array([1.17, 1.36, 1.84])
        car.layer(self.inlay, origin + (v - origin) * scale, f, unit(n / scale))

    def valve(self):
        car = self.car
        car.use("GT3_YSpoke_Valve_" + self.name, self.pivot)
        p = self.origin + self.axis * (self.face - 41.0) - [0.0, 0.0, self.radius - 39.0]
        axis = unit(self.axis * 0.64 + [0.0, 0.0, 1.0])
        car.disc(self.oxide, p + axis * 4.0, axis, 6.6, 8.5, 16, 0.72)
        car.disc(self.oxide, p + axis * 11.0, axis, 3.8, 9.0, 16, 0.35)
        car.disc(self.oxide, p + axis * 16.0, axis, 4.4, 6.2, 12, 0.55)


def build(car):
    # The hollow spokes catch a broad reflection even on a black wheel.
    satin = car.g["materials"][car.mats["Wheel_Satin_Black"]]
    satin["pbrMetallicRoughness"].update(
        baseColorFactor=[0.067, 0.070, 0.078, 1.0], roughnessFactor=0.335, metallicFactor=0.45
    )
    inlay = car.coat("Wheel_Cap_Inlay", [0.72, 0.758, 0.797], metal=0.34, rough=0.32)
    for name in ("FL", "FR", "RL", "RR"):
        wheel = Wheel(car, name, inlay)
        wheel.alloy()
        wheel.center()
        wheel.valve()
