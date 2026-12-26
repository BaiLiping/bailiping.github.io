"""Refine the two sealed beams and lower front apron of the 1988 MR2.

Measurements use full-size millimetres. Build the optics in raised coordinates
and rotate them into each original lid's rest pose before writing its mesh.
"""

from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from numpy import pi, sin, cos

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "assets/car-detail/american-cabin"))
from mesh import Model, X, Y, Z, add, norm, grid

BASE = "62edb45d23be5c6a080d2ffe05ba014950b2d1b15382f514667dc4111a0f05e8"
BODY = "Pivot_Body_Assembly"


def surface(m, name, rgb, metal, rough):
    return add(
        m.g["materials"],
        {
            "name": name,
            "doubleSided": True,
            "pbrMetallicRoughness": {
                "baseColorFactor": [*rgb, 1],
                "metallicFactor": metal,
                "roughnessFactor": rough,
            },
        },
    )


def rim(section):
    x, hw, hh, r = section
    vertices = []
    for i, (sy, sz) in enumerate([(1, 1), (-1, 1), (-1, -1), (1, -1)]):
        for a in np.linspace(i * pi / 2, (i + 1) * pi / 2, 13):
            vertices.append([x, sy * (hw - r) + r * cos(a), 16.6 + sz * (hh - r) + r * sin(a)])
    return np.array(vertices)


def ring(m, mat, profile):
    rows = np.stack([rim(q) for q in profile])
    n = norm(np.cross(np.roll(rows, -1, 1) - np.roll(rows, 1, 1), np.gradient(rows, axis=0)))
    m.put(mat, rows, n, grid(*rows.shape[:2]))


def headlamp(m, tag, side):
    pivot = "Pivot_Headlight_" + tag
    name = "MR2_Headlight_Housing_" + tag + "_Stamped_Bezel"
    m.part(pivot, name)
    origin = m.t[[0, 2, 1]] * [18.0, -18.0, 18.0]
    # Rolled edge of the stamped surround, followed by the bonded seal.
    ring(
        m,
        m.flange,
        [
            (163.5, 105, 76, 15),
            (171.8, 105, 76, 16),
            (174.8, 104.7, 75.6, 16.3),
            (176.0, 103.3, 74.9, 17),
            (176.35, 101.2, 73.6, 16),
            (175.2, 99.7, 72.3, 15),
        ],
    )
    ring(
        m,
        m.rubber,
        [
            (167.3, 107.5, 78.5, 17),
            (172.9, 107.4, 78.5, 17),
            (174.2, 106.7, 78, 17),
            (174.4, 105.8, 77.1, 17),
            (173.7, 104.3, 75.5, 16),
        ],
    )
    ring(
        m,
        m.polish,
        [
            (173.6, 98.8, 71.15, 15),
            (174.85, 98.3, 70.8, 15),
            (174.97, 97.68, 70.0, 14.5),
            (174.2, 97.15, 69.3, 14),
            (172.7, 96.8, 68.6, 13.3),
        ],
    )
    # Close-set vertical prisms at the upper and lower margins and a pair
    # of very fine horizontal die lines through the centre of the optic.
    for sign in (-1, 1):
        for u in np.linspace(-84, 84, 66):
            run = 6.9 + 3.45 * (1 - abs(u / 84) ** 1.6)
            a = 16.6 + sign * (67.3 - run)
            b = 16.6 + sign * 67.3
            points = [[173.6, u - 0.42, a], [174.1, u, (a + b) * 0.5], [174.3, u + 0.33, b]]
            m.pipe(m.glint, points, 0.315, 5, 1)
        h = 16.6 + sign * 22.2
        m.pipe(
            m.dim,
            [[174.2, y, h - 0.44 * (y / 94) ** 2] for y in np.linspace(-94, 94, 12)],
            0.42,
            6,
            1,
        )
    # Screw heads in the original triangular side plates. Both sets
    # rise with the pod and disappear under the lid as it retracts.
    for s in (-1, 1):
        axis = Y * s
        for x, z in [(134.0, 69.0), (148.0, 43.0)]:
            c = np.array([x, s * 128.35, z])
            m.disc(m.rubber, c, axis, 5.6, 1.3, 16, 0.47)
            m.disc(m.steel, c + axis * 0.85, axis, 3.8, 1.6, 16, 0.46)
            m.box(m.rubber, c + axis * 1.72, [4.1, 0.25, 0.92], 0.08)
            m.box(m.rubber, c + axis * 1.72, [0.92, 0.25, 4.1], 0.08)
    # Return the complete batch to the original 52-degree hinge frame.
    R = Rotation.from_euler("y", 52, degrees=True).as_matrix()
    for parts in m.parts[pivot, name].values():
        for j, (v, n, f) in enumerate(parts):
            parts[j] = (v @ R.T + origin, n @ R.T, f)


def apron(m):
    m.part(BODY, "MR2_Front_ChinSpoiler_Joint")
    # The centre tongue wraps from the grill sill around the front lip.
    # Sample the original section. Both sides blend into the existing part.
    section = np.array(
        [
            [1862.3, 228.2],
            [1875.6, 213.5],
            [1895.0, 200.3],
            [1907.4, 191.9],
            [1915.7, 185.0],
            [1921.8, 176.9],
            [1926.5, 163.3],
            [1927.4, 158.4],
            [1926.9, 155.0],
            [1924.2, 152.6],
            [1920.2, 151.7],
            [1896.3, 152.3],
        ]
    )
    outer = norm(np.gradient(section, axis=0)[:, ::-1] * [-1, 1])
    profile = [
        (-17.0, -0.6),
        (-16.0, 0.2),
        (-14.0, 1.4),
        (-12.0, 2.05),
        (11.0, 2.05),
        (14.0, 1.5),
        (16.0, 0.4),
        (17.0, -0.6),
    ]
    rows = []
    for offset, depth in profile:
        x, z = (section + outer * depth).T
        rows.append(np.column_stack([x, np.full_like(x, offset), z]))
    v = np.stack(rows)
    n = norm(np.cross(np.gradient(v, axis=1), np.gradient(v, axis=0)))
    idx = np.arange(len(v) * v.shape[1]).reshape(v.shape[:2])[:-1, :-1].ravel()
    f = np.stack(
        [idx, idx + 1, idx + len(section), idx + 1, idx + len(section) + 1, idx + len(section)], 1
    )
    m.put(m.red, v, n, f)
    for sign in (-1, 1):
        x, z = (section + outer * 0.08).T
        m.pipe(m.seam, np.column_stack([x, np.full_like(x, 16.2 * sign), z]), 0.44, 6, 1)
    # Recessed plate screws, with a bright land inside the black cup.
    m.part(BODY, "MR2_Front_LicensePlate_Mounting_Screws")
    for s in (-1, 1):
        for z in (233.2, 367.9):
            c = np.array([1914.8, 107.5 * s, z])
            m.disc(m.rubber, c, X, 5.3, 1.7, 14, 0.32)
            m.disc(m.steel, c + X * 0.82, X, 3.8, 1.2, 12, 0.27)
            m.box(m.rubber, c + X * 1.52, [0.27, 4.1, 0.94], 0.06)
            m.box(m.rubber, c + X * 1.52, [0.27, 0.93, 4.1], 0.06)
    # The strip at the front of the rectangular pod recess is fixed.
    m.part(BODY, "MR2_Body_Shell_Headlight_Well_Pressings")
    for s in (-1, 1):
        c = np.array([1752.0, 564.5 * s, 599.0])
        m.box(m.rubber, c, [43.0, 241.0, 5.0], 2.0)
        m.pipe(
            m.steel,
            [c + np.array([17.0, u, 2.4]) for u in (-117.0, -84.0, 0.0, 84.0, 117.0)],
            1.53,
            7,
            1,
        )
        m.box(m.steel, c + [5.0, 0.0, 4.0], [37.0, 12.0, 6.0], 1.6)


if __name__ == "__main__":
    source, destination = sys.argv[1:]
    car = Model(source, 18.0, BASE)
    mats = {q["name"]: i for i, q in enumerate(car.g["materials"])}
    car.red = mats["Mat_Super_Red_3E5"]
    car.flange = surface(car, "AW11 headlamp folded steel", [0.24, 0.249, 0.25], 0.78, 0.30)
    car.rubber = surface(car, "AW11 headlamp rubber", [0.009, 0.011, 0.014], 0.055, 0.43)
    car.glint = surface(car, "AW11 fluted glass return", [0.29, 0.34, 0.36], 0.37, 0.23)
    car.dim = surface(car, "AW11 optical boundary", [0.116, 0.132, 0.146], 0.24, 0.25)
    car.polish = surface(car, "AW11 headlamp rolled edge", [0.42, 0.438, 0.451], 0.79, 0.21)
    car.steel = surface(car, "AW11 black zinc", [0.08, 0.087, 0.095], 0.45, 0.31)
    car.seam = surface(car, "AW11 red apron seam", [0.215, 0.003, 0.004], 0.04, 0.42)
    for key, rgb in [
        ("Mat_Front_Amber_Prism", [0.39, 0.084, 0.004]),
        ("Mat_Front_Unlit_Amber", [0.17, 0.029, 0.0015]),
    ]:
        car.g["materials"][mats[key]]["pbrMetallicRoughness"]["baseColorFactor"] = [*rgb, 1.0]
    for tag, s in [("L", 1), ("R", -1)]:
        headlamp(car, tag, s)
    apron(car)
    car.save(destination)
