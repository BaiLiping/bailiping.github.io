"""Recessed air intakes on the 992.2 GT3 front cover.

The outside guide is one shaped blade with two pressed ribs. Its top edge
is independent of the thin louver, leaving a continuous slot into the duct.
Retain the expanded-metal screen and individual radiator fins behind it.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator
from surface import unit, vec, X, Y, Z, ease, curve, nose
from apron import Duct, cheek, TURN, deck, lip, upper_plate

# Curves along the inside, upper and lower edges of the air guide. Each
# surface and its returns share the same stations, including the inside heel.
inside = curve(
    [
        [2164, 454, 346],
        [2162, 456, 337],
        [2157, 465, 324],
        [2141, 491, 292],
        [2112, 539, 233],
        [2093, 570, 195],
        [2087, 577, 188],
        [2081, 586, 185],
    ],
    [0, 0.061, 0.14, 0.338, 0.699, 0.92, 0.968, 1.0],
    kind=PchipInterpolator,
)
upper = curve(
    [
        [2164, 454, 346],
        [2162, 457, 360],
        [2159, 462, 372],
        [2154, 470, 379],
        [2148, 482, 383],
        [2135, 505, 386],
        [2104, 561, 393],
        [2062, 622, 401],
        [2013, 689, 408],
        [1976, 736, 413],
    ],
    [0, 0.042, 0.08, 0.113, 0.15, 0.217, 0.396, 0.596, 0.825, 1.0],
    kind=PchipInterpolator,
)
lower = curve(
    [[2081, 586, 185], [2072, 598, 184.5], [2041, 642, 185.2], [1995, 703, 186], [1945, 768, 188]],
    [0, 0.08, 0.31, 0.64, 1.0],
)


def outside(t):
    a = cheek(TURN, 0.049 + 0.89 * t)
    b = cheek(TURN, 0.049)
    d = cheek(TURN, 0.939)
    return a + (1.0 - t)[..., None] * (upper(1) - b) + t[..., None] * (lower(1) - d)


def loft(u, t):
    # Coons patch bounded by the cheek, divider and upper and lower sweeps.
    u, t = np.broadcast_arrays(u, t)
    a = inside(t)
    b = outside(t)
    u1 = u[..., None]
    t1 = t[..., None]
    p = (1 - t1) * upper(u) + t1 * lower(u)
    p += (1 - u1) * (a - (1 - t1) * inside(0) - t1 * inside(1))
    p += u1 * (b - (1 - t1) * upper(1) - t1 * lower(1))
    p += 5.2 * X * (np.sin(u * np.pi) * np.sin(t * np.pi))[..., None]
    return p


def section(z, y):
    # Wedge-shaped raised flutes and the small shadow line on their
    # undersides. Keep a little draft along the main face, too.
    return vec(z - 325.0 - 0.092 * (y - 490), z - 199.0 - 0.034 * (y - 589))


def guide(u, t):
    p = loft(u, t)
    x, y, z = np.moveaxis(p, -1, 0)
    a, b = np.moveaxis(section(z, y), -1, 0)
    h = ease(y, 486.0, 654.0) * ease(t, 0.005, 0.12)
    zoff = 12.7 * ease(a, -7.2, 1.5) * ease(a, 37.0, 1.5) * h
    zoff += 6.8 * ease(b, -5.0, 1.0) * ease(b, 11.0, 3.0) * ease(y, 576, 613)
    # Let the rail run forward of the screen and seat the ends under the rim.
    zoff += ease(y, 711.0, 550.0) * (6.0 - 9.0 * ease(t, 0.39, 0.01))
    zoff -= 6.9 * ease(y, 575, 730) * ease(t, 0.5, 0.04)
    zoff -= (4.0 + 4.7 * ease(y, 460, 583)) * ease(t, 0.31, 0.06)
    zoff -= 3.0 * ease(y, 500, 450) * ease(t, 0.42, 0.0)
    dip = 5.7 * ease(t, 0.83, 1.0) * ease(y, 777.0, 577.0)
    dip += 5.2 * ease(t, 0.185, 0.01) * ease(y, 479.0, 625.0)
    return p + zoff[..., None] * X - Z * dip[..., None]


def at_height(u, z):
    t = np.zeros_like(u) + 0.5
    for _ in range(6):
        p = loft(u, t)
        slope = (loft(u, t + 0.0001)[..., 2] - p[..., 2]) * 1.0e4
        t = np.clip(t + (z(p[..., 1]) - p[..., 2]) / np.minimum(slope, -12.0), 0.001, 0.999)
    return guide(u, t)


def setback(y):
    return 32.0 * ease(np.abs(y), 564.0, 209.0)


def inset_grille(car):
    # Set back the whole cooling pack as one unit. The front rim stays
    # inside the bumper and the outer rails still meet both dividers.
    for name in car.nodes:
        if not name.startswith("GT3_Front_Grille_"):
            continue
        car.use(name)
        for i in range(len(car.g["meshes"][car.nodes[name]["mesh"]]["primitives"])):
            v, n, f, m = car.get(name, i)
            y = v[:, 1]
            d = setback(y)
            slope = (setback(y + 0.01) - setback(y - 0.01)) / 0.02
            N = n + n[:, 0:1] * slope[:, None] * Y
            car.layer(m, v - d[:, None] * X, f, unit(N))


def opening(car):
    inset_grille(car)
    frame = car.mats["Front_InletReturn"]
    trim = car.mats["Front_InletEdges"]
    grey = car.mats["Front_AirGuide"]

    def revise(name, rgb, metal, rough):
        pbr = car.g["materials"][car.mats[name]]["pbrMetallicRoughness"]
        pbr.update(baseColorFactor=[*rgb, 1], metallicFactor=metal, roughnessFactor=rough)

    revise("Front_CoolerFins", [0.096, 0.101, 0.108], 0.21, 0.56)
    revise("Front_ExpandedScreen", [0.029, 0.031, 0.034], 0.16, 0.5)
    revise("Front_AirGuide", [0.071, 0.074, 0.081], 0.055, 0.525)
    revise("Front_InletEdges", [0.11, 0.115, 0.126], 0.075, 0.405)

    # Full depth around the top of the original grille. Roll a dark bead
    # behind the blue flange and close the sides at the diagonal dividers.
    car.use("GT3_Front_Grille_Upper_Bead")
    s = np.linspace(0, 445, 100)
    p = Duct(s)
    y = p[:, 1] * 1.012
    end = nose["fair"](nose["skin"](y, np.full_like(y, 331.0), -3)) - setback(y)[:, None] * X
    car.grid(
        frame,
        [
            p - 8 * X - Z,
            p - 14 * X - 3.7 * Z,
            p - 17 * X - 5.8 * Z,
            end + 3.5 * X + Z,
            end + 1.0 * X - Z,
            end - 55 * X - Z,
        ],
        mirror=True,
    )

    u = np.linspace(0, 1, 71)
    t = np.linspace(0, 1, 99)
    h = guide(u, 0)
    b = guide(u, 1)
    left = guide(0, t)
    right = guide(1, t)
    outer = np.vstack([h[:-1], right[:-1], b[:0:-1], left[:0:-1]])
    E = Duct(449 + u * (TURN - 449))
    slot = E - 5.0 * X - 3.25 * Z + X * ease(E[:, 1], 735.0, 520.0)[:, None] * 3.0
    wall = -unit(np.cross(np.roll(outer, -1, 0) - np.roll(outer, 1, 0), X))
    # Inside corners, louver and box are still separately selectable on
    # each side when the body is exploded.
    for sign, letter in [(1, "L"), (-1, "R")]:
        M = np.array([1.0, sign, 1.0])

        def mesh(part, suffix, material, rows, loop=False, flip=False):
            name = f"GT3_GT3_Front_Intake_{part}_{letter}_{suffix}"
            car.use(name)
            car.grid(material, np.asarray(rows) * M, loop=loop, flip=flip ^ (sign < 0))

        mesh("OuterBaffle", "Front_Intake_Sat", grey, guide(*np.meshgrid(u, t)), flip=True)
        mesh(
            "OuterBox",
            "Front_Intake_Sat",
            frame,
            [
                outer,
                outer - 1.6 * X + 2.55 * wall,
                outer - 5 * X + 4.15 * wall,
                outer - 41 * X + 5.25 * wall,
                outer - 109 * X + 9.0 * wall,
            ],
            True,
        )
        mesh(
            "OuterBack",
            "Black_Duct",
            car.seal,
            loft(*np.meshgrid(u, t[::7])) - 108.0 * X,
            flip=True,
        )
        # Louver rolls beneath the opening and projects slightly forward
        # of the central guide, leaving a reveal that thickens outboard.
        gain = (0.12 + 0.88 * ease(u, 0.0, 0.122))[:, None]
        mesh(
            "OuterLouver",
            "Front_Intake_Lou",
            trim,
            [
                slot + gain * vec(dx, 0, dz)
                for dx, dz in [
                    (-34.0, 3.0),
                    (-1.0, 1.0),
                    (0.6, -0.3),
                    (0.25, -3.3),
                    (-1.65, -9.6),
                    (-3.2, -11.2),
                    (-14.0, -10.8),
                    (-31.0, -4.1),
                    (-34.0, 3.0),
                ]
            ],
            flip=True,
        )
        mesh(
            "UpperSlotBack",
            "Black_Duct",
            car.seal,
            [
                slot - 97 * X + 12 * Z,
                slot - 96 * X - 31 * Z,
                h - 99 * X - 23 * Z,
                h - 51 * X - 18 * Z,
            ],
        )
        # Taper the visible blade into the curved screen. A broad return
        # behind it carries the end of the honeycomb into shadow.
        inward = unit(np.cross(X, np.gradient(left, axis=0)))
        mesh(
            "Divider",
            "Front_Intake_Sat",
            frame,
            [
                left + dx * X + dd * inward
                for dx, dd in [
                    (-59.0, 3.0),
                    (-1.0, 2.0),
                    (0.1, 0.2),
                    (-0.5, -3.0),
                    (-2.2, -6.8),
                    (-4.0, -8.1),
                    (-18.0, -7.9),
                    (-78.0, -6.4),
                    (-92.0, 2.5),
                    (-59.0, 3.0),
                ]
            ],
        )
        # Return under the side edge is continuous with the painted cheek.
        mesh(
            "OuterBox",
            "Front_Intake_Sat",
            frame,
            [
                right,
                right - 1.7 * X + 2.25 * Y,
                cheek(TURN, t) - X * 7.0 - 3.5 * Y,
                cheek(TURN, t) - X * 72.0 + 6.0 * Y,
            ],
        )
        mesh(
            "OuterBack",
            "Black_Duct",
            car.seal,
            [
                b - 6 * X + Z,
                b - 10 * X - 3 * Z,
                b - 15 * X - 9 * Z,
                b - 24 * X - 14 * Z,
                b - 52 * X - 26 * Z,
            ],
        )
    car.use("GT3_Front_Intake_Outer_AirGuides")
    # A lip at the foot of each rib picks up the light only where the
    # pressed ribs have emerged from the surface.
    for up in (True, False):
        u = np.linspace(0.13 if up else 0.052, 1, 58)
        ridge = (
            (lambda y: 325.0 + 0.092 * (y - 490)) if up else (lambda y: 199.0 + 0.034 * (y - 589))
        )
        rows = [
            at_height(u, lambda y: ridge(y) + dz) + X * ease(u, 0.07, 0.29)[:, None] * offset
            for dz, offset in [(1.8, -1.0), (1.0, 0.6), (0.2, 0.8), (-1.1, 0.4), (-2.55, -0.4)]
        ]
        car.grid(trim, rows, flip=True, mirror=True)
    # Small plinth at the foot of the guide. Continue the deck under the
    # final few mm, rounding this reveal independently from the leading step.
    u = np.linspace(0, 1, len(b))
    # Project the rounded foot onto the swept splitter deck, allowing
    # for the changing draft and for the raised inside edge of the lip.
    s = 584.0 + u * 205.0
    t = np.full_like(u, 0.25)
    foot = b + X * (12.5 - 9.0 * ease(u, 0.16, 0) - 4.0 * ease(u, 0.75, 1.0))[:, None]
    for _ in range(6):
        p = upper_plate(s, t)
        A = np.stack([(upper_plate(s + 0.01, t) - p) * 100, lip(s) - deck(s)], 2)
        delta = np.linalg.solve(A[:, :2, :], (foot - p)[:, :2, None])[:, :, 0]
        s += delta[:, 0]
        t += delta[:, 1]
    foot = upper_plate(s, t)
    base = b - 4.1 * X - 4.3 * Z
    join = vec(base[:, 0], base[:, 1], foot[:, 2])
    rows = [b - 8 * X - Z, b - 6.1 * X - 4.0 * Z]
    for v in np.linspace(0.0, 1.0, 10):
        rows.append((1 - v) ** 2 * base + 2 * v * (1 - v) * join + v**2 * foot)
    rows.append(foot - 1.3 * Z)
    car.grid(car.mats["Front_ChinLip"], rows, mirror=True, flip=True)
    wall = np.array(rows)[:, 0]
    car.grid(
        car.mats["Front_ChinLip"], [wall, wall - Y - 3 * X, wall - 22.0 * X - 3.0 * Y], mirror=True
    )
    car.grid(
        frame,
        [
            slot - 42.0 * X - 3.0 * Z,
            slot - 67 * X - 7.0 * Z,
            slot - 71.0 * X - 9.0 * Z,
            slot - 48.0 * X - 10.0 * Z,
        ],
        mirror=True,
    )
