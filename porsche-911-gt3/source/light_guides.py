"""Refit the visible air guides and light pipes on the two 992.2 cars.

The inputs are the shipped c710f37 models. Keep all existing pivots and
use millimetres for all measurements. X forward, Y left, Z up.
"""

from pathlib import Path
import sys
import numpy as np
from optics import BODY, ribbon, coating
from mesh import Model, X, Y, Z, norm

INPUT = {
    "gt3": "52d2a0b9f54f16cccb698b193913b64dae6136ad251dced895f9fd7ea99df0a6",
    "turbo": "5cdea4b9696042de20c2628b02410d3dfb34aff195189657f0b180a9a3199c29",
}


def guide(m, material, side, arm, t, radius, width, offset, depth):
    # Section through the guide. Round the clear outer lip independently
    # from the edge of the dark extrusion that holds it in position.
    sections = np.array(
        [
            [-0.8, -1],
            [-1, -0.60],
            [-1, 0.32],
            [-0.85, 0.85],
            [-0.54, 1],
            [0.54, 1],
            [0.85, 0.85],
            [1, 0.32],
            [1, -0.6],
            [0.8, -1],
        ]
    )
    base = radius + width[:, None] * sections[:, 0]
    z = 678.7 + base * np.sin(t[:, None]) * 0.961
    y = side * (690.52 + arm * base * np.cos(t[:, None]) + 1.42 * arm * np.clip(-t[:, None], 0, 1))
    x = 1697.0 - 1.044 * (z - 679.0) - 1.9 * arm + offset + sections[:, 1] * depth
    rows = np.stack((x, y, z), axis=-1)
    ribbon(m, material, rows, flip=side * arm < 0)
    for end in (0, -1):
        p = rows[end]
        normal = norm(rows[end].mean(0) - rows[1 if end == 0 else -2].mean(0))
        f = np.array([[0, i, i + 1] for i in range(1, len(p) - 1)])
        if np.cross(p[1] - p[0], p[2] - p[0]) @ normal < 0:
            f = f[:, ::-1]
        m.put(material, p, np.tile(normal, (len(p), 1)), f)


def gt3(m):
    # Front view 21 establishes the four pad centroids, the two oblique
    # views establish how far the paired axial ticks sit behind the guides.
    mat = {a["name"]: i for i, a in enumerate(m.g["materials"])}
    led = mat["Mat_Headlight_DRL_Crisp"]
    m.g["materials"][led]["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"] = 4.1
    shell = mat["Headlight deep graphite bezel"]
    smoked = mat["Headlight satin reflector"]
    for housing in (False, True):
        name = (
            "GT3_Headlight_LightGuide_Returns" if housing else "GT3_Headlight_DRL_Headlight_DRL_Cr"
        )
        m.part(BODY, name)
        m.replacements[name] = True
        for side in (-1, 1):
            for arm in (-1, 1):
                t = np.linspace(-0.904, 0.904, 78)
                alpha = np.abs(t)
                flare = np.exp(-(((alpha - 0.718) / 0.183) ** 4))
                taper = np.clip((0.924 - alpha) / 0.09, 0.12, 1)
                w = (2.1 + 3.9 * flare) * np.sqrt(taper)
                if housing:
                    guide(m, shell, side, arm, t, 77.84, w + 1.12, -6.8, 4.7)
                    guide(m, smoked, side, arm, t, 80.8, np.full_like(t, 0.72), -7.9, 1.3)
                else:
                    guide(m, led, side, arm, t, 77.84, w, 0, 1.8)
                    for sign in (-1, 1):
                        for d in (-18.0, -30.0):
                            ticks = sign * np.linspace(0.579, 0.798, 14)
                            guide(
                                m, led, side, arm, ticks, 77.05, np.full_like(ticks, 1.45), d, 1.02
                            )
    # The silver rim catches a white highlight above the glass pupil.
    m.g["materials"][mat["Headlight electrodeposited edge"]]["pbrMetallicRoughness"].update(
        baseColorFactor=[0.57, 0.59, 0.63, 1.0], metallicFactor=0.61, roughnessFactor=0.235
    )
    # Face of the moulded corner repeater and its serrated diffuser.
    name = "GT3_SideMarker_Rear_Graphite"
    m.part(BODY, name)
    v, n, f = m.read(name, 2)
    m.part(BODY, "GT3_SideMarker_Reflector_Cells")
    cell = coating(m, "Side marker cut return", [0.38, 0.40, 0.42], 0.42, 0.27, 0.25)
    for side in (-1, 1):
        src = v[v[:, 1] * side > 0]
        for x in np.linspace(1517, 1648, 37):
            section = src[np.argsort(abs(src[:, 0] - x))[:16]]
            y = np.polyval(np.polyfit(section[:, 0], abs(section[:, 1]), 1), x) + 0.18
            z = 0.5 * (section[:, 2].max() + section[:, 2].min())
            points = np.array(
                [
                    [x - 0.84, side * (y + 0.17), z - 1.31],
                    [x, side * (y + 0.47), z + 0.12],
                    [x + 0.84, side * (y + 0.14), z + 1.54],
                ]
            )
            m.pipe(cell, points, 0.31, 5, 1)


def turbo(m):
    mats = {q["name"]: i for i, q in enumerate(m.g["materials"])}
    mould = mats["Active flap charcoal"]
    edge = mats["Active flap molded lip"]
    polymer = mats["Headlight deep graphite bezel"]
    seat = coating(m, "Intake shaft dust cap", [0.01, 0.012, 0.014], 0.14, 0.42)
    m.g["materials"][mould]["pbrMetallicRoughness"].update(
        baseColorFactor=[0.043, 0.044, 0.048, 1.0], roughnessFactor=0.485
    )
    for tag, side in [("L", 1), ("R", -1)]:
        m.part(BODY, "TSC_Active_Flap_" + tag)
        m.replacements[m.name] = True
        # The inboard guide overlaps the return at the studio camera.
        # Shorter chords expose the fins in each of the other three gaps.
        for j, (x, y, z0, z1, gain) in enumerate(
            [
                (2103, 499, 239, 401, 1.168),
                (2063, 551, 214, 411, 0.97),
                (2018.6, 613, 214, 417, 0.906),
                (1975.8, 680.5, 216, 419, 0.969),
                (1938, 743, 227, 395, 1.007),
            ]
        ):
            rows = []
            for t in (0.0, 0.022, 0.052, 0.11, 0.21, 0.37, 0.52, 0.67, 0.81, 0.9, 0.96, 0.985, 1.0):
                end = (2 * t - 1) ** 2
                a = gain * (1.0 - 0.26 * end**3)
                c = [x - 14 * end, y - 1.4 * end, z0 + (z1 - z0) * t]
                section = np.array(
                    [
                        [-38, -8],
                        [-36, -10.6],
                        [-20, -10.95],
                        [10, -10.85],
                        [30, -9],
                        [35, -7],
                        [37, -4],
                        [37, 4],
                        [35, 7],
                        [30, 9],
                        [10, 10.85],
                        [-20, 10.95],
                        [-36, 10.6],
                        [-38, 8],
                    ]
                )
                rows.append(
                    (
                        np.asarray(c)
                        + section @ np.array([[0.951 * a, -0.428 * a, 0.0], [0.415, 0.91, 0.0]])
                    )
                    * [1, side, 1]
                )
            ribbon(m, mould, rows, flip=side < 0)
            for ii in (-1, 0):
                p = rows[ii]
                f = np.array([[0, h, h + 1] for h in range(1, len(p) - 1)])
                m.put(
                    mould,
                    p,
                    np.tile(Z if ii == -1 else -Z, (len(p), 1)),
                    f[:, :: side if ii == -1 else -side],
                )
            m.pipe(edge, np.asarray(rows)[:, 8, :], 0.91, 8, 1)
            for z, sz in [(z0, -1), (z1, 1)]:
                m.disc(polymer, np.array([x - 9, side * y, z + sz * 8.0]), Z, 5.75, 19, 12)
                m.ring(seat, np.array([x - 9, side * y, z + sz * 3.0]), Z, 10.25, 4.4, 3.0, 18)
        # Horizontal return along the lower edge and the cap over the
        # outboard spindle are visible from oblique and head-on angles.
        m.part(BODY, "TSC_Front_Intake_Vane_Carrier_" + tag)
        # Inner return over the radiator end tank and short bottom lip.
        m.box(polymer, np.array([2078.0, 455 * side, 316.0]), [24.0, 38.0, 157.0], 9.0)
        m.box(seat, np.array([2092.0, 457 * side, 300.0]), [12.0, 18.0, 108.0], 4.0)
        seat_points = np.array(
            [
                [2104, 468, 216],
                [2060, 543, 212],
                [2027, 605, 211],
                [1971, 682, 213],
                [1939, 741, 221],
            ]
        ) * [1, side, 1]
        m.pipe(polymer, seat_points, 4.0, 9, 4)
        # A long shallow eyebrow wraps around the visible outer shaft.
        path = np.array(
            [
                [1981, 690, 429],
                [1971, 700, 416],
                [1954, 722, 408],
                [1937, 744, 406],
                [1924, 762, 405],
            ]
        ) * [1, side, 1]
        # A slim transition surface closes the corner over the outer
        # blade. The binding follows the curved edge below the actuator.
        rail = norm(np.array([1.0, 0.51 * side, 0.0]))
        sleeve = [
            path - 13 * Z - 7 * rail,
            path - 10 * Z + 7 * rail,
            path - 6 * Z + 12 * rail,
            path + 10 * Z + 12 * rail,
            path + 13 * Z + 6 * rail,
            path + 12 * Z - 7 * rail,
        ]
        ribbon(m, polymer, np.stack(sleeve, axis=1), flip=side < 0)
        cap = np.array([1964, 734 * side, 407])
        axis = norm(X + 0.51 * Y * side)
        m.disc(polymer, cap, axis, 11.3, 9.0, 24, 2.1)
        m.disc(seat, cap + axis * 4.8, axis, 9.0, 2.0, 24, 0.5)
        m.disc(edge, cap + axis * 5.45, axis, 7.2, 2.0, 18, 0.6)
    # Higher contrast between the matrix modules and the clear polycarbonate.
    m.g["materials"][mats["Headlight coated return"]]["pbrMetallicRoughness"].update(
        baseColorFactor=[0.018, 0.021, 0.025, 1.0], roughnessFactor=0.35
    )
    m.g["materials"][mats["Headlight micro reflectors"]]["pbrMetallicRoughness"].update(
        baseColorFactor=[0.174, 0.194, 0.217, 1.0], roughnessFactor=0.17
    )


if __name__ == "__main__":
    kind, src, dst = sys.argv[1:]
    m = Model(src, 18.0, INPUT[kind])
    {"gt3": gt3, "turbo": turbo}[kind](m)
    m.save(dst)
