"""Rebuild the US 2020 FK8 steering wheel at its original column and badge.

Sections and controls follow Bring a Trailer's 28-mile 2020 Type R, photos
73–75. Coordinates here are millimetres right, up and toward the driver
in the inclined wheel plane. Depth and the back of the spokes are inferred.
"""
from collections import defaultdict

import numpy as np
from detail import add_part
from sides import unit

BLACK = "Mat_Interior_Black_Suede"
RED = "Mat_TypeR_Red_Alcantara"
SILVER = "Mat_Cabin_Brushed_Aluminum"
SATIN = "Mechanical | clip"
TRIM = "Mechanical | tube"
LIGHT = "Mechanical | ivory"
SHADOW = "Mechanical | shadow"


def grid(rows, cols, loop=False):
    a = np.arange(rows * cols).reshape(rows, cols)
    b = np.roll(a, -1, axis=1)
    c = np.roll(b, -1, axis=0)
    d = np.roll(a, -1, axis=0)
    stop = None if loop else -1
    i, j, k, l = [v[:stop].ravel() for v in (a, b, c, d)]
    return np.vstack((np.c_[i, j, k], np.c_[i, k, l]))


def loft(v):
    """Close each end of a profiled solid around its local center."""
    count, m = v.shape[:2]
    base = np.arange(m)
    center = count * m
    bottom = np.c_[base, np.full(m, center), np.roll(base, -1)]
    top = np.c_[base + (count - 1) * m, np.roll(base, -1) + (count - 1) * m, np.full(m, center + 1)]
    return (
        np.vstack((v.reshape(-1, 3), v[0].mean(0), v[-1].mean(0))),
        np.vstack((grid(count, m), bottom, top)),
    )


def normals(v, f):
    a, b, c = v[f].transpose(1, 0, 2)
    fn = unit(np.cross(b - a, c - a))
    n = np.zeros_like(v)
    for i in f.T:
        np.add.at(n, i, fn)
    return unit(n)


class Wheel:
    def __init__(self):
        self.parts = defaultdict(list)

    def mesh(self, mat, v, f, n=None):
        v = np.asarray(v, float).reshape(-1, 3)
        f = np.asarray(f, int)
        if n is None:
            n = normals(v, f)
        self.parts[mat].append((v, f, n))

    def mould(self, mat, outline, back, front, rounding=0.09, passes=3):
        q = np.asarray(outline, float)
        if np.sum(q[:, 0] * np.roll(q[:, 1], -1) - q[:, 1] * np.roll(q[:, 0], -1)) < 0:
            q = q[::-1]
        for _ in range(passes):
            other = np.roll(q, -1, axis=0)
            q = np.stack((0.75 * q + 0.25 * other, 0.25 * q + 0.75 * other), axis=1).reshape(-1, 2)
        center = q.mean(0)
        rows = []
        for r, t in (
            (0.85, 0.0),
            (0.97, 0.08),
            (1, 0.23),
            (1, 0.70),
            (1 - 0.22 * rounding, 0.90),
            (1 - rounding, 0.99),
            (1 - rounding * 1.35, 1.0),
        ):
            rows.append(
                np.c_[center + r * (q - center), np.full(len(q), back + (front - back) * t)]
            )
        self.mesh(mat, *loft(np.array(rows)))

    def disc(self, mat, x, y, r, back, front):
        a = np.arange(44) * (2 * np.pi / 44)
        self.mould(mat, np.c_[x + r * np.cos(a), y + r * np.sin(a)], back, front, 0.12, 0)

    def line(self, mat, path, r):
        q = np.asarray(path, float)
        d = unit(np.gradient(q, axis=0))
        left = unit(np.cross(d, [0, 0, 1.0]))
        normal = np.cross(d, left)
        a = np.arange(8) * np.pi / 4
        n = (
            left[:, None, :] * np.cos(a)[None, :, None]
            + normal[:, None, :] * np.sin(a)[None, :, None]
        )
        v, f = loft(q[:, None, :] + r * n)
        self.mesh(mat, v, f, np.vstack((n.reshape(-1, 3), -d[0], d[-1])))

    def finish(self, car, wheel):
        # Column inclination measured on the undistorted emblem.
        basis = np.array([[0, 0, 1], [0.33730, 0.941397, 0], [-0.941397, 0.33730, 0]])
        center = np.array([440.0, 875.0, -365.0])
        names = {
            BLACK: "Grip",
            RED: "Alcantara",
            SILVER: "Spoke_Trim",
            SATIN: "Buttons",
            TRIM: "Switch_Panels",
            SHADOW: "Recesses",
            LIGHT: "Legends",
            "Cabin | steel": "Stalk_Trim",
        }
        for mat, objects in self.parts.items():
            v = np.vstack([m[0] for m in objects]) @ basis + center
            n = unit(np.vstack([m[2] for m in objects]) @ basis)
            off = np.cumsum([0] + [len(m[0]) for m in objects])
            f = np.vstack([m[1] + offset for m, offset in zip(objects, off)])
            if mat == wheel.mat:
                wheel.v, wheel.n, wheel.f, wheel.uv = v, n, f, None
            else:
                add_part(car, wheel, "Civic_SteeringWheel_" + names[mat], mat, v, n, f)


def section(theta, phi):
    # The lower arc flattens out around six o'clock. The thumb rests swell
    # on the inside of the rim, leaving the outer arc circular.
    a, b = np.cos(theta), np.sin(theta)
    y = b * 167.0
    flatten = np.logaddexp(0.0, (-153.0 - y) / 4.0) * 4.0
    y += flatten
    normal = unit(np.c_[a / (1 + np.exp((-153.0 - b * 167.0) / 4.0)), b, np.zeros(len(a))])
    mid = np.c_[a * 167.0, y, 5 + 2 * a * a]
    grip = np.exp(-(((b - 0.39) / 0.145) ** 2)) * 9 + np.exp(-((b / 0.23) ** 2)) * 5
    radii = 17.6 + grip[:, None] * np.maximum(-np.cos(phi), 0.0)[None, :] ** 2
    pts = mid[:, None, :] + normal[:, None, :] * (np.cos(phi) * radii)[:, :, None]
    pts[:, :, 2] += 18.8 * np.sin(phi)
    return pts


def rim(w):
    a = np.arange(192) * (2 * np.pi / 192)
    profile = np.arange(32) * 2 * np.pi / 32
    v = section(a, profile)
    # Check that the normal points out through the leather at three o'clock.
    f = grid(len(a), len(profile), True)
    normal = normals(v.reshape(-1, 3), f)
    if normal[0, 0] < 0:
        f = f[:, [0, 2, 1]]
        normal = -normal
    # Split the outer wrap and the red Alcantara on the same rings so the
    # contrasting inserts meet cleanly without coplanar faces or sawteeth.
    azimuth = np.degrees(a)[f[:, 0] // len(profile)] + 180.0 / len(a)
    cross = np.degrees(profile)[f[:, 0] % len(profile)]
    # For each triangle use its first unwrapped grid cell, including the
    # last-to-first seams, to keep both halves of each quad together.
    red = (
        ((azimuth >= 188) & (azimuth < 263) | (azimuth >= 277) & (azimuth < 352))
        & (cross >= 102)
        & (cross < 245)
    )
    for material, mask in [(RED, red), (BLACK, ~red)]:
        ids, indices = np.unique(f[mask], return_inverse=True)
        w.mesh(material, v.reshape(-1, 3)[ids], indices.reshape(-1, 3), normal[ids])
    # Short red threads visible on the inside of the upper arc.
    for angle in np.linspace(0.21, np.pi - 0.21, 72):
        t = np.array([angle - 0.013, angle + 0.013])
        p = section(t, np.radians([153.0, 158.0]))
        w.line(RED, p[[0, 1], [0, 1]], 0.61)


def trim(w, mat):
    # Steering column, round boss and sculpted horn pad.
    w.disc(TRIM, 0.0, 0.0, 39.0, -248.0, -18.0)
    w.disc(SHADOW, 0.0, 0.0, 53.0, -76.0, -12.0)
    pad = [
        (-78, 35),
        (-53, 51),
        (0, 54),
        (53, 51),
        (78, 35),
        (74, -36),
        (50, -79),
        (36, -92),
        (-36, -92),
        (-50, -79),
        (-74, -36),
    ]
    w.mould(mat, pad, -35.0, 26.5, 0.20)
    # Keep the original red H decal, on a shallow dark surround.
    edge = [
        (-24, 9),
        (-21, 13),
        (-17, 14),
        (16, 14),
        (21, 13),
        (24, 9),
        (23, -19),
        (21, -24),
        (16, -26),
        (-16, -26),
        (-21, -24),
        (-23, -19),
    ]
    w.mould(SHADOW, edge, 25.0, 27.8, 0.05, 2)
    w.mould(SILVER, np.array(edge) * [0.96, 0.97], 27.0, 28.1, 0.05, 2)
    # Lower spoke and brushed aluminium edging.
    w.mould(BLACK, [(-69, -44), (69, -44), (23, -161), (-23, -161)], -24.0, 14.0, 0.10)
    w.mould(RED, [(-40, -117), (40, -117), (36, -154), (-36, -154)], -5.0, 13.0, 0.11)
    w.mould(SILVER, [(-63, -50), (63, -50), (27, -157), (-27, -157)], -12.0, 18.0, 0.10)
    w.mould(
        TRIM,
        [
            (-57, -71),
            (57, -71),
            (44, -103),
            (28, -112),
            (17, -159),
            (-17, -159),
            (-28, -112),
            (-44, -103),
        ],
        12.0,
        19.0,
        0.06,
        1,
    )
    # The upper bright edge joins the two switch housings.
    w.mould(SILVER, [(-78, 32), (-48, 56), (48, 56), (78, 32)], -10, 15)
    for s in (-1, 1):

        def panel(material, outline, a, b, rounding=0.08):
            w.mould(material, np.array(outline) * [s, 1], a, b, rounding)

        panel(BLACK, [(46, 59), (161, 16), (164, -40), (54, -48)], -17, 12)
        panel(BLACK, [(133, 24), (158, 39), (164, -32), (119, -33)], -16, 15)
        panel(RED, [(60, -34), (161, -21), (156, -39), (61, -47)], 2, 17, 0.1)
        panel(SILVER, [(53, 54), (140, 20), (146, -31), (138, -36), (60, -43)], 7, 20.5)
        panel(TRIM, [(68, 43), (134, 17), (140, -27), (136, -31), (68, -35)], 16, 21.6)
        # Directional pad / adaptive cruise, with a separate center button.
        x = s * 111.0
        w.disc(SHADOW, x, 3, 17.4, 21.0, 22.5)
        w.disc(SATIN, x, 3, 16.0, 22.0, 24.6)
        w.disc(TRIM, x, 3, 13.8, 24.0, 25.3)
        w.disc(SHADOW, x, 3, 6.6, 25.0, 25.7)
        w.disc(SATIN, x, 3, 5.9, 25.5, 26.8)
        for i in range(3):
            u = 80 + i * 18
            panel(SATIN, [(u, -16), (u + 17, -15), (u + 17, -26), (u, -27)], 21.0, 23.4, 0.03)
        if s < 0:
            for a in np.arange(4) * np.pi / 2:
                rot = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
                tri = np.array([[13, 0], [9, 1.7], [9, -1.7]]) @ rot
                w.mould(LIGHT, tri + [x, 3], 25.1, 25.65, 0.05, 0)
            panel(
                SATIN,
                [(91, 26), (84, 24), (80, 16), (79, -2), (88, 0), (90, 13), (96, 20)],
                21.0,
                24.0,
            )
            w.disc(SATIN, -86, -8, 5.0, 21.0, 24.0)
            for xx, y in [(-89, 20), (-84, 3)]:
                w.line(LIGHT, [(xx - 1.6, y, 24.3), (xx + 1.6, y, 24.3)], 0.36)
            w.line(LIGHT, [(-89, 18.3, 24.3), (-89, 21.7, 24.3)], 0.36)
            for xx in [-125, -107]:
                w.line(
                    LIGHT,
                    [
                        (xx - 4, -23, 23.5),
                        (xx - 2, -20, 23.5),
                        (xx + 2, -20, 23.5),
                        (xx + 4, -23, 23.5),
                    ],
                    0.56,
                )
        else:
            for y in [-4.5, 10.5]:
                w.line(LIGHT, [(109, y, 25.45), (113, y, 25.45)], 0.4)
            w.line(LIGHT, [(111, 8.5, 25.45), (111, 12.5, 25.45)], 0.4)
            for j in [-1, 1]:
                w.line(LIGHT, [(125 + 4 * j, -25, 23.6), (125 + 2 * j, -18, 23.6)], 0.42)


# Raised control markings. Each stroke uses a three by five grid.
STROKES = {
    "A": ("0369deb852", "68"),
    "O": ("1069de8521",),
    "U": ("c96301258be",),
    "B": ("0369cdeb875210", "68"),
    "C": ("210369cde",),
    "E": ("210369cde", "68"),
    "G": ("210369cdeb8", "78"),
    "I": ("012", "147ad", "cde"),
    "L": ("c963012",),
    "M": ("0369c7eb852",),
    "N": ("0369c2", "eb852"),
    "R": ("0369cdeb86", "72"),
    "S": ("edc9685210",),
    "T": ("cde", "da741"),
}


def lettering(w, text, x, y, d, height, mat=LIGHT):
    stride = height * 0.74
    for i, letter in enumerate(text):
        for stroke in STROKES[letter]:
            path = []
            for point in stroke.replace(" ", ""):
                q = int(point, 16)
                path.append(
                    (
                        x + (i - (len(text) - 1) * 0.5) * stride + (q % 3 - 1) * height * 0.25,
                        y + (q // 3 - 2) * height * 0.25,
                        d,
                    )
                )
            w.line(mat, path, 0.093 * height)


def legends(w):
    # Audio, phone and adaptive-cruise controls.
    lettering(w, "ENTER", -111, 3, 26.86, 2.4)
    lettering(w, "CANCEL", 111, 3, 26.85, 2.25)
    lettering(w, "RES", 111, 14, 25.45, 2.15)
    lettering(w, "SET", 111, -8.4, 25.45, 2.15)
    lettering(w, "MAIN", 88, -21, 23.5, 2.8)
    lettering(w, "I", -86, -8, 24.12, 3.8)
    w.line(LIGHT, [(-91, -19, 23.5), (-92, -21, 23.5), (-90, -23, 23.5)], 0.4)
    for x in [-88, -86]:
        w.line(LIGHT, [(x, -19, 23.5), (x + 1, -21, 23.5), (x, -23, 23.5)], 0.35)
    lettering(w, "SRS", 0, -43, 26.55, 5.6, TRIM)
    lettering(w, "AIRBAG", 0, -49, 26.5, 3.7, TRIM)


def stalks(w):
    # Indicator and wiper stalks emerge behind the wheel at the column
    # shroud. Their switches and grip rings are visible through the spokes.
    for side in (-1, 1):

        def spindle(mat, profile, rib=0):
            q = np.asarray(profile, float)
            phase = np.arange(80 if rib else 32) * (2 * np.pi / (80 if rib else 32))
            radius = q[:, 1:2] + rib * np.cos(40 * phase)[None, :]
            x = np.broadcast_to(q[:, 0:1], radius.shape)
            y = 9 + 0.265 * x + radius * np.cos(phase)
            z = -79 + 0.11 * x + radius * np.sin(phase)
            v, f = loft(np.stack((side * x, y, z), axis=-1))
            if side < 0:
                f = f[:, ::-1]
            w.mesh(mat, v, f)

        spindle(
            TRIM, [(20, 13), (34, 16), (49, 13), (79, 8.5), (104, 9), (158, 9), (161, 8), (162, 1)]
        )
        spindle(SATIN, [(78, 9), (79, 11), (82, 12), (110, 12), (111, 11), (112, 10)])
        spindle(TRIM, [(113, 11), (114, 13), (128, 13), (129, 11)], 0.38)
        spindle(SATIN, [(130, 10), (131, 13), (154, 13), (160, 11), (162, 9), (163, 0.2)])
        for p in (112, 129, 148):
            spindle("Cabin | steel", [(p - 1, 10), (p - 0.6, 12.5), (p + 0.6, 12.5), (p + 1, 10)])
        for j in range(3):
            x = 96 + j * 3
            w.line(
                LIGHT,
                [
                    (side * x, 9 + 0.265 * x - 4, -67.5 + 0.11 * x),
                    (side * x, 9 + 0.265 * x + 3, -67.5 + 0.11 * x),
                ],
                0.4,
            )
        if side > 0:
            lettering(w, "INT", 140, 46, -50.0, 3.2)
        else:
            lettering(w, "AUTO", -140, 46, -50.0, 3.2)


def apply(car):
    steering = next(p for p in car if p.name == "Civic_SteeringWheel")
    w = Wheel()
    rim(w)
    trim(w, steering.mat)
    legends(w)
    stalks(w)
    w.finish(car, steering)
