"""Round the sidewalls into the new wheel lips, retaining the existing tread.

The molded sizes come from the technical sheet. Raised marks and checks follow
the sidewall curvature and turn with the wheel under its original pivot.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator
from surface import unit, vec, triangulate, Y

# Short closed outlines in the tangent plane of the rubber. Reading direction
# is from the observer's left, on either side of the car.
_STAMPS = {
    "M": "00 0a 4a 65 8a ca c0 90 96 73 53 36 30",
    "I": "00 0a 3a 30",
    "C": "a8 8a 3a 18 06 04 12 30 80 a2 84 63 43 34 36 47 67 86",
    "H": "00 0a 3a 37 77 7a aa a0 70 74 34 30",
    "E": "00 0a 8a 87 37 36 75 74 34 32 82 80",
    "L": "00 0a 3a 33 83 80",
    "N": "00 0a 3a 75 7a aa a0 70 35 30",
    "0": "03 07 18 2a 6a 89 98 97 93 82 71 60 20 11/24 27 38 58 67 63 52 32",
    "1": "23 28 07 09 2a 4a 42 62 60 00 02 22",
    "2": "00 03 66 67 58 38 26 06 08 2a 6a 89 97 96 85 32 92 90",
    "3": "01 03 32 62 63 54 25 26 56 68 38 09 0a 6a 88 86 75 83 82 60 30",
    "5": "09 0a 8a 88 28 27 67 85 83 70 30 01 03 32 52 64 55 25 04",
    "/": "00 4a 6a 20",
    "Z": "00 02 68 08 0a 9a 98 32 92 90",
    "R": "00 0a 6a 88 86 75 64 90 60 33 23 20/26 28 58 67 56",
}


def _characters():
    shapes = {}
    for letter, path in _STAMPS.items():
        loops = [
            np.array([[int(a, 16), int(b, 16)] for a, b in loop.split()], dtype=float)
            for loop in path.split("/")
        ]
        p, f, _ = triangulate(loops[0], loops[1:], 11.0)
        shapes[letter] = (p, f, p[:, 0].max())
    return shapes


def _stamp(curve, front, letters):
    radius = 299.0 if front else 313.5

    def mark(a, r):
        return curve(a, r, 0.69)

    pieces = []
    code = "255/35 ZR 20" if front else "315/30 ZR 21"
    for phase in (0.0, np.pi):
        for text, angle, height, advance in [
            ("MICHELIN", -0.032, 15.4, 1.22),
            (code, 0.495 if front else 0.47, 10.8, 0.91),
        ]:
            widths = np.array([4.0 if c == " " else letters[c][2] + 3.2 for c in text]) * (
                height * 0.1 * advance
            )
            left = phase + angle - widths.sum() * 0.5 / radius
            for c, w in zip(text, widths):
                if c != " ":
                    points, faces, _ = letters[c]
                    u, v = points.T * (height * 0.1)
                    a = left + (advance * u + 0.22 * v) / radius
                    r = radius + v - height * 0.5
                    pieces.append((mark(a, r), faces))
                left += w / radius
    return pieces


def _tyre(car, pos, letters):
    name = f"GT3_Tire_{pos}_Tire_Rubber"
    car.use(name)
    p, n, f, _ = car.get(name)
    front = pos[0] == "F"
    sign = 1.0 if pos[-1] == "L" else -1.0
    cx, h, rim, out = (1228.5, 343.25, 272.0, 913.5) if front else (-1228.5, 361.2, 285.5, 920.5)
    x, y, z = p.T
    r = np.hypot(x - cx, z - h)
    tread = f[(r[f].min(1) > h - 13.0) | (np.abs(y[f]).min(1) < 885.0)]
    use, inv = np.unique(tread.ravel(), return_inverse=True)
    rubber = car.mats["Performance_Rubber"]
    car.layer(rubber, p[use], inv.reshape(-1, 3), n[use])
    # Each outer tread block has two different heights at the groove.
    # Join to those same vertices instead of terminating on a perfect circle.
    pick = use[(np.abs(y[use] * sign - out + 7.5) < 0.2) & (r[use] > h - 13.0)]
    angles = np.arctan2(-sign * (x[pick] - cx), z[pick] - h)
    _, idx = np.unique(angles, return_index=True)
    edge = pick[idx]
    t = angles[idx]
    if len(edge) != 288:
        raise ValueError(f"Unexpected shoulder of {pos}")
    radii = [
        rim - 21.0,
        rim - 9.0,
        rim - 3.0,
        rim - 0.6,
        rim + 0.9,
        rim + 2.6,
        rim + 5.0,
        rim + 6.6,
        rim + 8.6,
        rim + 12.0,
        rim + 20.0,
        rim + 27.0,
        rim + 36.0,
        rim + 43.0,
        h - 22.0,
        h - 16.0,
        h - 11.0,
    ]
    widths = [
        -16.5,
        -11.0,
        -7.5,
        -4.1,
        -0.8,
        1.1,
        1.75,
        2.1,
        2.05,
        2.45,
        3.54,
        4.2,
        4.4,
        3.9,
        1.54,
        -2.0,
        -7.5,
    ]
    profile = PchipInterpolator(radii, widths)

    def curve(a, r, offset=0.0):
        return vec(cx - sign * r * np.sin(a), sign * (out + profile(r) + offset), h + r * np.cos(a))

    rows = [curve(t, r) for r in radii[:-1]] + [p[edge]]
    car.grid(rubber, rows, loop=True)
    # Thin mold ribs bound the lettering field.
    for r in (rim + 12.45, rim + 42.75):
        car.grid(
            rubber,
            [
                curve(t, r + b, d)
                for b, d in [(-0.82, -0.10), (-0.39, 0.38), (0.39, 0.38), (0.82, -0.10)]
            ],
            loop=True,
        )
    letters_face = car.mats["Molded_Sidewall"]
    for v, faces in _stamp(curve, front, letters):
        u = (v - np.array([cx, 0.0, h])) * [1.0, 0.0, 1.0]
        slope = profile(np.linalg.norm(u, axis=1), nu=1)
        normal = unit(sign * Y - slope[:, None] * unit(u))
        car.layer(letters_face, v, faces, normal)
    # Offset checker blocks gradually fade out around the narrow shoulder.
    for phase in (0.0, np.pi):
        for direction in (-1.0, 1.0):
            for i in range(7):
                a = phase + direction * ((0.44 if direction < 0.0 else 0.71) + i * 0.079)
                r = rim + (22.0 if i % 2 else 31.7)
                v = curve(
                    a + np.array([-0.019, 0.02, 0.027, -0.012]),
                    r + np.array([-5.0, -5.0, 5.0, 5.0]),
                    0.54,
                )
                car.layer(car.mats["Sidewall_Check"], v, [[0, 1, 2], [0, 2, 3]])


def _imprint(p, f, s, points):
    """Project the markings onto the actual triangulated bridge face."""
    a, b, c = p[f].transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    pick = abs(normal[:, 1]) > 1.0e-4
    a, b, c = a[pick], b[pick], c[pick]
    uv = np.stack((b - a, c - a), axis=2)[:, [0, 2]]
    q = points[:, [0, 2]]
    delta = q - a[:, None, [0, 2]]
    v = np.einsum("ijk,imk->jim", np.linalg.inv(uv), delta)
    w = np.concatenate((1.0 - v.sum(axis=0, keepdims=True), v), axis=0)
    value = np.einsum("eij,ei->ij", w, np.array([a[:, 1], b[:, 1], c[:, 1]]))
    height = np.where(w.min(axis=0) >= -1.0e-7, s * value, -np.inf).max(axis=0)
    if not np.all(np.isfinite(height)):
        raise ValueError("Caliper marking crosses bridge edge")
    points[:, 1] = s * (height + 0.28)
    return points


def _brakes(car, pos, glyphs):
    """Match the visible bridge castings and the annulus inside the new rims."""
    side = 1.0 if pos[-1] == "L" else -1.0
    front = pos[0] == "F"
    cx, h, rc, y, crown = (
        (1228.5, 343.25, 175.0, 872.5, 42.0) if front else (-1228.5, 361.2, 168.0, 865.6, 55.0)
    )
    axis = side * Y
    direction = -1.0 if front else 1.0

    def face(r, t, depth):
        a = t - np.pi / 18.0
        return vec(
            cx + direction * r * np.cos(a), side * (y + depth - crown * t * t), h + r * np.sin(a)
        )

    car.use(f"GT3_PCCB_Caliper_{pos}_PCCB_Yellow_Cali")
    p, n, f, m = car.get(car.name)
    car.layer(m, p, f, n)
    for i, (q, faces) in enumerate(glyphs):
        u = (i - 3) * 18.8 + (q[:, 0] - 30.5) * 0.24
        r = rc + (q[:, 1] - 9.5) * 0.49
        a = -direction * side * u / rc
        pts = _imprint(p, f, side, face(r, a, 0.0))
        car.layer(car.seal, pts, faces, flip=True)
    car.use(f"GT3_CaliperBolt_{pos}_Bolt_Hardware_St")
    for sgn in (-1, 1):
        a = sgn * (0.471 if front else 0.406)
        center = face(rc, a, 0.0)
        car.disc(car.mats["Brake_Graphite"], center - axis * 1.25, axis, 8.5, 5.0, 24, 1.15)
        car.disc(car.mats["Bolt_Hardware_Steel"], center + axis * 1.36, axis, 6.65, 2.1, 18, 0.38)
        car.disc(car.mats["Bolt_Black_Oxide"], center + axis * 2.35, axis, 3.8, 0.46, 6, 0.1)
    # Dark floating-disc fasteners sit behind the spoke roots.
    car.use(f"GT3_PCCB_Rotor_{pos}_Bolt_Hardware_St")
    p, n, f, _ = car.get(car.name)
    car.layer(car.mats["Brake_Graphite"], p, f, n)
    # Form a narrow bright lip and dark rear heat shield, leaving the
    # original cross-drilled annulus and all of its ventilation holes open.
    car.use(f"GT3_PCCB_Rotor_{pos}_PCCB_Ceramic_Rot")
    p, n, f, m = car.get(car.name)
    car.layer(m, p, f, n)
    cap = np.array([cx, side * (842.5 if front else 839.6), h])
    car.lathe(
        car.mats["Brake_Wear_Edge"],
        cap,
        axis,
        [
            (-3.2, 205.4 if front else 195.4),
            (-0.5, 205.4 if front else 195.4),
            (0.05, 204.9 if front else 194.9),
            (0.05, 202.9 if front else 192.9),
        ],
        96,
    )
    car.use(f"GT3_Brake_Dust_Shield_{pos}", parent="Pivot_Corner_" + pos)
    shade = car.mats["Brake_Graphite"]
    r = 215.0 if front else 207.0
    car.lathe(
        shade,
        cap - 72.0 * axis,
        axis,
        [
            (0.0, 92.0),
            (0.0, r - 18.0),
            (3.0, r - 14.0),
            (3.0, r - 7.0),
            (6.0, r - 4.0),
            (12.0, r),
            (12.0, r - 1.6),
            (6.0, r - 5.8),
            (4.5, r - 8.0),
            (4.5, r - 15.0),
            (1.6, r - 19.0),
            (1.6, 92.0),
            (0.0, 92.0),
        ],
        76,
    )


def build(car):
    car.coat("Performance_Rubber", [0.052, 0.053, 0.056], 0.0, 0.62)
    car.coat("Molded_Sidewall", [0.131, 0.134, 0.139], 0.0, 0.54)
    car.coat("Sidewall_Check", [0.017, 0.018, 0.019], 0.0, 0.69)
    from lightbar import lettering

    glyphs = [triangulate(g[0], g[1:], 7.0)[:2] for g in lettering()]
    car.coat("Brake_Graphite", [0.037, 0.039, 0.043], 0.43, 0.57)
    car.coat("Brake_Wear_Edge", [0.165, 0.168, 0.17], 0.48, 0.41)
    rotor = car.g["materials"][car.mats["PCCB_Ceramic_Rotor"]]
    rotor["pbrMetallicRoughness"].update(
        baseColorFactor=[0.325, 0.339, 0.36, 1.0], roughnessFactor=0.45
    )
    caliper = car.g["materials"][car.mats["PCCB_Yellow_Caliper"]]
    caliper["pbrMetallicRoughness"].update(
        baseColorFactor=[0.87, 0.503, 0.004, 1.0], roughnessFactor=0.25
    )
    stamps = _characters()
    for pos in ["FL", "FR", "RL", "RR"]:
        _tyre(car, pos, stamps)
        _brakes(car, pos, glyphs)
