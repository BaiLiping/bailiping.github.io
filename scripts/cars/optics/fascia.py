"""Refine the production bumper, grille, lighting and closures from the December models.
Run with one of ford, tesla or fk8, followed by input and output GLB paths.
"""

import sys
import numpy as np
from vehicle import Model, combine, grid, unit, lathe

sources = {
    "ford": (1000, "b101b9bfb6949db3b1cb83c8296012df4951c397eb56f060c7047fd29c27ae11"),
    "tesla": (18, "0e8195583ccd4efdeb072eb8804e262aedd2f3bc66c56bed531c60915af98229"),
    "fk8": (18, "1d290d6160d035a1f48025fbd83f9c89c031123cde14bb51a1ca6a24e67bd575"),
}
X, Y, Z = np.eye(3)


def box(center, axis, depth, height, width, roundness=1.6):
    """Rounded closed casting, with an independent lip fillet at each edge."""
    center = np.array(center)
    axis = unit(np.array(axis, dtype=float))
    u = unit(np.cross(axis, Y))
    v = np.cross(u, axis)
    r = min(roundness, 0.36 * min(width, height, depth))
    sections = []
    for d, trim in [
        (-depth * 0.5, r),
        (-depth * 0.5 + 0.32 * r, 0.25 * r),
        (-depth * 0.5 + r, 0),
        (depth * 0.5 - r, 0),
        (depth * 0.5 - 0.32 * r, 0.25 * r),
        (depth * 0.5, r),
    ]:
        row = []
        for a, b, phase in [(1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)]:
            for t in np.radians(phase + np.linspace(0, 90, 5)):
                row.append(
                    center
                    + axis * d
                    + u * (a * (width * 0.5 - r) + max(0.04, r - trim) * np.cos(t))
                    + v * (b * (height * 0.5 - r) + max(0.04, r - trim) * np.sin(t))
                )
        sections.append(np.asarray(row))
    parts = [grid(sections, wrap=True)]
    for row, normal in [(sections[0], -axis), (sections[-1], axis)]:
        f = np.array([[0, k, k + 1] for k in range(1, len(row) - 1)])
        if np.cross(row[1] - row[0], row[2] - row[0]) @ normal < 0:
            f = f[:, ::-1]
        parts.append((row, np.tile(normal, (len(row), 1)), f))
    return combine(parts)


def change(m, i, mesh, mat=None):
    """Rebuild the specified optical/trim primitive, leaving all pivots intact."""
    p = m.prim(i)
    new = m.encode(i, mesh, p["material"] if mat is None else mat)
    p.clear()
    p.update(new)


def ford(m):
    # The exposed front guard is bright formed steel on the 2024 Raptor R.
    # Preserve the measured rear intersection with the horizontal armor panel.
    silver = m.material("Raptor formed steel guard", [0.56, 0.60, 0.66], 0.48, 0.39, 0.12)
    z = np.linspace(-620, 620, 249)
    # Drawn ribs fade out near the return and fold into the undertray.
    bump = sum(np.exp(-(((z - k) / 28) ** 4)) for k in [-225, -112, 0, 112, 225])
    toe = np.clip((abs(z) - 500) / 120, 0, 1) ** 2
    corner = 34 * (z / 440) ** 2 + 15 * toe
    rows = []
    for x, y, a, stamp in [
        (2575, 442, 0, 0),
        (2600, 445, 0.16, 0.15),
        (2639, 453, 0.38, 0.53),
        (2672, 464, 0.58, 0.9),
        (2706, 481, 0.76, 1),
        (2732, 500, 0.94, 1),
        (2746, 517, 1, 1),
        (2749, 526, 1, 0.95),
        (2748, 535, 1, 0.9),
        (2743, 541, 1, 0.72),
        (2735, 544, 1, 0.53),
        (2719, 547, 1, 0),
        (2702, 563, 1, 0),
    ]:
        # Keep the orange recovery loops free of the rolled top lip.
        clearance = np.exp(-(((abs(z) - 431) / 85) ** 6))
        xx = x - a * corner - bump * stamp * 10
        yy = y + a * 26 * toe - stamp * bump * 8 - clearance * max(0, y - 522) * 0.91
        yy += a * 17 * (abs(z) / 620) ** 3
        xx -= 18 * a * (abs(z) / 620) ** 5
        rows.append(np.c_[xx, yy, z])

    # Return the underside toward the wheel wells, maintaining continuity
    # at the two side seams and the joint with the rear panel.
    def sweep(v):
        x, y, z = v.T
        return (
            np.clip((x - 2060) / 440, 0, 1)
            * np.clip((522 - y) / 68, 0, 1)
            * (np.abs(z) / 620) ** 4
            * 35
        )

    for row in rows:
        row[:, 1] += sweep(row)
    for i in [503, 667, 668]:
        v, n, f = m.read(i)
        rise = sweep(v)
        v[:, 1] += rise
        n[:, 2] -= n[:, 1] * (4 * rise / np.where(np.abs(v[:, 2]) > 1, v[:, 2], 1))
        m.update(i, geometry=(v, n, f))
    change(m, 504, grid(rows, [1, -0.3, 0]), silver)
    # Protect the upper lip with a dark return and leave five regularly
    # spaced stamped cut-outs in front of the central mounting rail.
    webs = []
    for mid in [-225, -112, 0, 112, 225]:
        t = np.linspace(-1, 1, 16)
        w = mid + t * 54
        inside = 558 - 20 * np.clip((1 - abs(t)) * 2.4, 0, 1)
        webs.append(
            grid(
                [
                    np.c_[2750 - 0.0002 * w * w + dx, inside + dy, w]
                    for dx, dy in [(-23, -2), (-2, -2), (0, 0.1), (0, 14), (-21, 15)]
                ],
                [1, 0, 0],
            )
        )
    m.add(516, "RaptorR_Front_SkidPlate_Crown", combine(webs), 50)
    fastener = m.material("Raptor bracket hardware", [0.098, 0.110, 0.126], 0.77, 0.27, 0.15)
    bezel = m.material("Raptor bumper insert", [0.028, 0.03, 0.033], 0.15, 0.42)
    graphite = m.material("Raptor textured bumper pads", [0.076, 0.078, 0.084], 0.19, 0.44)
    lens = m.material("Raptor bumper fog module", [0.16, 0.19, 0.218], 0.46, 0.133, 0.62)
    for i in [294, 295, 313, 317, 318]:
        m.prim(i)["material"] = graphite
    m.materials[30]["pbrMetallicRoughness"].update(
        baseColorFactor=[0.063, 0.065, 0.069, 1], roughnessFactor=0.35
    )
    brackets = []
    bolts = []
    for side in (-1, 1):
        # Plate mounting towers are present even without a license plate on lot 199085.
        z = side * 104
        brackets.append(box([2783, 618, z], X, 24, 61, 97, 5))
        for y in [654, 723]:
            brackets.append(box([2779, y, z], X, 20, 13, 65, 2.1))
        for offset in (-33, 33):
            brackets.append(box([2779, 687, z + offset], X, 20, 82, 11, 2))
        bolts.append(lathe([2797, 618, z], X, [(-5, 12), (1, 12), (3, 10), (4, 7), (4.5, 2)], 24))
        bolts.append(lathe([2790, 717, z], X, [(-5, 10), (0, 10), (2, 8), (2.6, 0.6)], 24))
        bolts.append(lathe([2771, 583, side * 198], X, [(-12, 7), (0.1, 7), (2, 5), (2, 0.4)], 20))
        # One separated lamp at either end of the sensor. The previous pair
        # shared the outer pocket and left the inner rectangular opening empty.
        sideTag = "L" if side < 0 else "R"
        surrounds = []
        flutes = []
        for slot, (x, y, off, tilt) in enumerate([(2590, 782, 734, 0.53), (2492, 794, 896, 0.81)]):
            axis = unit(np.array([1.0, 0, side * tilt]))
            left = np.cross(axis, Y)
            center = np.array([x, y, side * off])
            surrounds.append(box(center, axis, 11, 43, 69, 5.2))
            j = 306 + (0 if side < 0 else 2) + slot
            change(m, j, box(center + axis * 6.4, axis, 7, 30, 51, 3.3), lens)
            for u in [-17, -10, -3, 4, 11, 18]:
                flutes.append(box(center + axis * 10.15 + left * u, axis, 1.3, 20, 2.2, 0.3))
        m.add(496, "RaptorR_Front_Bumper_FogLightBezels_" + sideTag, combine(surrounds), bezel)
        m.add(496, "RaptorR_Front_Bumper_FogLightRibs_" + sideTag, combine(flutes), fastener)
        # Longitudinal anti-slip ribs, drain gaps and a raised outer rail.
        board = []
        for j in range(8):
            for k in range(7):
                board.append(
                    box([-954 + 273 * j, 539.25, side * (951 + k * 18)], Z, 8, 3.5, 254, 1.3)
                )
        m.add(496, "RaptorR_RunningBoard_Ribs_" + sideTag, combine(board), graphite)
    m.add(496, "RaptorR_Front_Bumper_LicenseBracket", combine(brackets), bezel)
    m.add(496, "RaptorR_Front_Bumper_LicenseFasteners", combine(bolts), fastener)
    # Fade the straight top edge of the flares into the arch crown. The
    # original abrupt return stood out beyond the fenders in front view.
    for i in [288, 289, 290, 291]:
        v, n, f = m.read(i)
        x, y, z = v.T
        high = np.exp(-(((y - 1163) / 58) ** 2))
        weight = np.clip((abs(z) - 1027) / 73, 0, 1)
        v[:, 2] -= np.sign(z) * high * weight * 17
        n[:, 1] += n[:, 2] * np.sign(z) * weight * high * (-34 * (y - 1163) / 58**2)
        m.update(i, geometry=(v, n, f))
    m.materials[29]["pbrMetallicRoughness"].update(
        baseColorFactor=[0.025, 0.027, 0.029, 1], roughnessFactor=0.39
    )
    for i in [326, 327, 334, *range(338, 348)]:
        m.materials[m.prim(i)["material"]]["pbrMetallicRoughness"].update(
            baseColorFactor=[0.046, 0.048, 0.052, 1]
        )
    # Head-on studio photography shows the DRL unpowered. Keep the existing
    # viewer's lit state but retain a broader neutral edge to each diffuser.
    for mat in m.materials:
        if mat["name"] == "Raptor amber light pipe":
            mat["emissiveFactor"] = [1, 0.64, 0.41]
            mat["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"] = 1.42
        elif mat["name"] == "Grained grille lettering":
            mat["pbrMetallicRoughness"].update(
                baseColorFactor=[0.081, 0.084, 0.09, 1], roughnessFactor=0.36
            )


def tesla(m):
    # Both the US auction profile and JAM20U show a shallower scallop across
    # the nose than the source shell. Roll it toward the hood without touching
    # the panel seam, corner duct, or the bumper-to-grille joint.
    def ease(x):
        t = np.clip(x, 0, 1)
        return t * t * (3 - 2 * t)

    def displacement(a):
        x, y, z = a.T
        weight = (
            ease((x - 2090) / 65)
            * ease((735 - abs(z)) / 152)
            * ease((y - 438) / 36)
            * ease((727 - y) / 59)
        )
        rise = weight * np.exp(-(((y - 533) / 82) ** 2))
        return np.c_[6.8 * rise, 12.5 * rise, np.zeros_like(x)]

    v, n, f = m.read(79)
    deriv = np.stack(
        [(displacement(v + e * 0.1) - displacement(v - e * 0.1)) * 5 for e in np.eye(3)], axis=2
    )
    normals = np.linalg.solve((np.eye(3) + deriv).transpose(0, 2, 1), n[..., None])[..., 0]
    # Model Y stores its colour stream using a generic Draco attribute.
    colors = m.decode(79).get_attribute_by_unique_id(1)["data"]
    assert colors.shape == v.shape and colors.dtype == np.uint8
    m.update(79, geometry=(v + displacement(v), unit(normals), f), color=colors)
    # The tow-eye outline belongs to the trim partition and must follow
    # the exact same displacement as its flush-painted cover.
    v, n, f = m.read(81)
    colors = m.decode(81).get_attribute_by_unique_id(
        m.prim(81)["extensions"]["KHR_draco_mesh_compression"]["attributes"]["COLOR_0"]
    )["data"]
    m.update(81, geometry=(v + displacement(v), n, f), color=colors)
    # Cross-sections measured on the six existing horizontal members. An
    # independent rolled leading edge permits highlights over the dark cavity.
    lip = m.material("Model Y graphite inlet front edge", [0.024, 0.027, 0.031], 0.26, 0.45)
    inner = m.material("Model Y inlet housing", [0.019, 0.021, 0.024], 0.06, 0.59)
    m.prim(82)["material"] = inner
    grids = []
    for y, span in zip([294, 313, 333, 352, 371, 389], [560, 546, 529, 510, 490, 470]):
        z = np.linspace(-span, span, 100)
        front = 2237 + 0.101 * (y - 294) - 0.000135 * z * z - 0.00000000046 * z**4
        profile = [
            (-9, -2.1),
            (1, -2.1),
            (3, -1.15),
            (3.2, 0.64),
            (2.6, 1.52),
            (1, 1.95),
            (-9, 1.95),
        ]
        grids.append(
            grid([np.c_[front + dx, np.full_like(z, y + dy), z] for dx, dy in profile], [1.0, 0, 0])
        )
    for z in np.arange(-3, 4) * 111:
        y = np.linspace(291, 395, 14)
        tz = z * (1 - 0.00044 * (y - 291))
        front = 2234 + 0.101 * (y - 294) - 0.000135 * tz * tz - 0.00000000046 * tz**4
        grids.append(
            grid(
                [
                    np.c_[front + dx, y, tz + dz]
                    for dx, dz in [(-8, -1.5), (1, -1.5), (2, -0.8), (2, 0.8), (1, 1.5), (-8, 1.5)]
                ],
                [1, 0, 0],
            )
        )
    m.add(193, "MY_Front_Grille_Leading_Edges", combine(grids), lip)
    # US Long Range lamps carry a corner module and amber side bar recessed
    # behind a smoked cover. Use two rectangular cells and stepped reflectors.
    nickel = m.material("Model Y corner reflector", [0.34, 0.38, 0.42], 0.83, 0.21, 0.23)
    smoke = m.material("Model Y corner baffle", [0.014, 0.016, 0.018], 0.32, 0.21, 0.26)
    chrome = m.material("Model Y fog lamp prism", [0.31, 0.34, 0.37], 0.72, 0.16, 0.51)
    for s, tag in [(-1, "L"), (1, "R")]:
        center = np.array([2021.0, 437.0, s * 831])
        axis = unit(np.array([1.0, 0.0, s * 0.29]))
        across = np.cross(axis, Y)
        rims = []
        inside = []
        for shift in (-13, 13):
            mid = center + shift * across + axis * 4.8
            for sign in (-1, 1):
                rims.append(box(mid + axis * 4.5 + across * sign * 11.6, axis, 10, 31, 1.6, 0.6))
                rims.append(box(mid + axis * 4.5 + Y * sign * 15, axis, 10, 1.9, 22, 0.55))
            for offset in range(4):
                u, t = np.meshgrid(np.linspace(-1, 1, 7), np.linspace(-1, 1, 7))
                surface = (
                    mid
                    + (u * 2.52 + (offset - 1.5) * 5.22)[..., None] * across
                    + t[..., None] * 13.8 * Y
                    + (1.6 + 1.6 * u * u + 2.6 * t * t)[..., None] * axis
                )
                inside.append(grid(surface, axis))
        m.add(193, "MY_Fog_Lamp_Housing_" + tag, box(center, axis, 11, 39, 58, 4), smoke)
        m.add(193, "MY_Fog_Lamp_Returns_" + tag, combine(rims), nickel)
        m.add(193, "MY_Fog_Lamp_Optics_" + tag, combine(inside), chrome)
    m.materials[24]["pbrMetallicRoughness"].update(
        baseColorFactor=[0.075, 0.103, 0.119, 0.20], roughnessFactor=0.061
    )
    m.materials[23]["pbrMetallicRoughness"].update(
        baseColorFactor=[0.54, 0.18, 0.015, 1], roughnessFactor=0.26
    )
    # Keep the metallic blue wheel-arch and shoulder reflections continuous.
    paint = m.materials[17]
    paint["pbrMetallicRoughness"].update(
        baseColorFactor=[0.0078, 0.047, 0.176, 1], metallicFactor=0.69, roughnessFactor=0.231
    )
    paint["extensions"]["KHR_materials_clearcoat"].update(
        clearcoatFactor=0.49, clearcoatRoughnessFactor=0.092
    )
    m.materials[28]["pbrMetallicRoughness"].update(baseColorFactor=[0.019, 0.038, 0.047, 0.46])


def fk8(m):
    # US Touring details 02, 07 and 08 of the Championship White 2020 car
    # show a deep round pocket with a rolled black rim. A smaller clear module
    # sits within the pocket, partly masked by the rim at oblique angles.
    trim = m.material("FK8 black fog collar", [0.018, 0.021, 0.025], 0.29, 0.21, 0.56)
    cup = m.material("FK8 fog tunnel", [0.022, 0.025, 0.031], 0.26, 0.27, 0.39)
    nickel = m.material("FK8 fog lamp chrome", [0.53, 0.56, 0.61], 0.84, 0.151, 0.46)
    facets = m.material("FK8 faceted fog lens", [0.53, 0.58, 0.64], 0.69, 0.13, 0.61)
    backing = m.material("FK8 fog panel graphite", [0.048, 0.052, 0.059], 0.06, 0.53)
    # Relieve the old blue ledge directly below each collar. Preserve the
    # lower skin slope and leave the perimeter of the intake duct untouched.
    for i in [41, 42, 43]:
        v, n, f = m.read(i)

        def relief(q):
            x, y, z = q.T
            w = (
                np.exp(-(((abs(z) - 721) / 97) ** 4))
                * np.exp(-(((y - 304) / 57) ** 4))
                * np.clip((x - 1930) / 70, 0, 1)
            )
            return -w * 14.75

        grad = np.stack(
            [(relief(v + e * 0.1) - relief(v - e * 0.1)) * 5 for e in np.eye(3)], axis=1
        )
        n = n - grad * (n[:, 1] / (1 + grad[:, 1]))[:, None]
        v[:, 1] += relief(v)
        m.update(i, geometry=(v, unit(n), f))
    for s, k in [(-1, 0), (1, 1)]:
        axis = unit(np.array([0.982, 0, 0.186 * s]))
        across = np.cross(axis, Y)
        center = np.array([2007.0, 365.0, s * 703])

        def ring(profile):
            return lathe(center, axis, profile, 96)

        # End the flat service cover before the rolled tunnel begins.
        v, n, f = m.read(44 + k)
        u = -0.5 * (v[:, 0] - 2100) + 0.8660254 * (abs(v[:, 2]) - 600)
        v -= np.clip((u + 40) / 110, 0, 1)[:, None] * np.array([-18, 0, s * 30])
        m.update(44 + k, geometry=(v, n, f))
        # Rework the inner edge of the large bumper panel. Keep every vertex
        # on the outer painted joint fixed while reseating the circular rim.
        v, n, f = m.read(46 + k)
        x, y, z = v.T
        u = -0.5 * (x - 2100) + 0.8660254 * (abs(z) - 600)
        rad = np.hypot((u - 146) / 56, (y - 369) / 54)
        w = np.clip((1.57 - rad) / 0.535, 0, 1)
        a = np.arctan2(y - 369, u - 146)
        newEdge = center + 57 * np.sin(a[:, None]) * Y + 57 * s * np.cos(a[:, None]) * across
        # The side closest to the grille is flush with the sloped inset.
        newEdge += (4 - 24 * np.cos(a[:, None])) * axis
        v[:, 1] += relief(v)
        q = v + w[:, None] * (newEdge - v)
        m.update(46 + k, geometry=(q, n, f), mat=backing)
        change(
            m,
            65 + k,
            ring(
                [
                    (-18, 60),
                    (-2, 61.8),
                    (28, 62.2),
                    (37, 62),
                    (42, 61.4),
                    (45, 60),
                    (46, 57),
                    (44, 55),
                    (36, 54.7),
                    (12, 51.9),
                    (-15, 46.6),
                    (-25, 40.5),
                ]
            ),
            cup,
        )
        change(
            m,
            [1220, 1225][k],
            ring(
                [
                    (27, 62.1),
                    (38, 63),
                    (43, 62.3),
                    (46.5, 60.9),
                    (47, 58.4),
                    (46, 56.6),
                    (44, 55.8),
                    (39, 55.3),
                ]
            ),
            trim,
        )
        # A second turned lip catches highlights at three-quarter angles.
        change(
            m,
            [1221, 1226][k],
            ring([(42, 62.4), (44.8, 62.2), (46.2, 61.25), (46.9, 60.1), (46.4, 59.7)]),
            trim,
        )
        change(
            m,
            63 + k,
            ring(
                [
                    (-29, 46),
                    (-16, 47),
                    (-12, 46.6),
                    (-10, 44),
                    (-9.8, 41),
                    (-10.4, 40),
                    (-16, 39),
                    (-23, 39),
                ]
            ),
            trim,
        )
        # Recess and enlarge the lamp itself around its optical axis. Keep the
        # clear lens, projector, reflector and light baffles independently editable.
        for j in [67, 69, 71]:
            i = j + k
            v, n, f = m.read(i)
            off = v - [2018, 369, 721 * s]
            v = center - 13 * axis + off * np.array([1.0, 1.065, 1.065]) - 3.8 * Y
            m.update(i, geometry=(v, n, f))
        reflect = []
        metal = []
        # Five concave silver reflector blades with rounded aluminium cutoffs.
        for j in range(-2, 3):
            u, v = np.meshgrid(np.linspace(-1, 1, 7), np.linspace(-1, 1, 9))
            # Offset the focal line of each cell and step the two halves.
            depth = (
                -14
                + 6 * u * u
                + 4 * v * v
                + 1.6 * np.cos(1.7 * j + 1.8 * v)
                + 1.2 * np.sin(3 * u + v)
            )
            pts = (
                center
                + (11.7 * j + 5.62 * u + 1.8 * v)[..., None] * across
                + 14.2 * v[..., None] * Y
                + depth[..., None] * axis
            )
            reflect.append(grid(pts, axis))
        for sign in (-1, 1):
            metal.append(box(center + Y * sign * 15.3 - axis * 8.6, axis, 6, 2.2, 60, 0.75))
        metal.append(ring([(-21, 39.6), (-9.5, 39.4), (-8.9, 38), (-9.4, 37.4), (-12.2, 36.6)]))
        tag = "L" if s < 0 else "R"
        m.add(315, "Civic_Front_Fog_Lamp_Cutoffs_" + tag, combine(metal), nickel)
        m.add(315, "Civic_Front_Fog_Lamp_Cells_" + tag, combine(reflect), facets)
        # An inward return on the painted shelf closes the gap to the
        # lower edge of the inset, including at a high viewing angle.
        z = np.linspace(557, 777, 52)
        x = np.interp(z, [557, 620, 684, 740, 777], [2140, 2111, 2076, 2040, 2014])
        y = 284 + 4 * np.exp(-(((z - 731) / 31) ** 2))
        ledge = grid(
            [
                np.c_[x + dx, y + dy, s * z]
                for dx, dy in [
                    (12, -11),
                    (10, -3),
                    (6, -0.5),
                    (1, 0),
                    (-38, 0.8),
                    (-87, 2),
                    (-103, 6),
                ]
            ],
            [0, 1, 0],
        )
        m.add(
            315, "Civic_Front_Bumper_Fog_Shelf_" + tag, ledge, 4, color=np.full_like(ledge[0], 212)
        )
        # Thin joint separating the top-slotted service panel from the tunnel.
        y = np.linspace(311, 428, 32)
        d = -9 - 0.00092 * (73 + 20) ** 2 - 0.00017 * (y - 410) ** 2
        origin = np.c_[2100 - 0.5 * 73 + 0.866 * d, y, s * (600 + 0.866 * 73 + 0.5 * d)]
        seam = grid(
            [
                origin + np.array([0.866, 0, s * 0.5]) * a + np.array([-0.5, 0, 0.866 * s]) * b
                for a, b in [(0, -0.8), (3, -0.6), (3, 0.6), (0, 0.8)]
            ],
            [1, 0, s * 0.5],
        )
        # Follow the revised edge with a thin strip and bridge the lower
        # flange to the rocker so no splitter texture shows through the gap.
        v, n, f = seam
        seam = (v - np.array([-18, 0, s * 30]), n, f)
        t = np.linspace(0, 1, 55)
        z = s * (581 + 207 * t)
        bottom = np.stack([2100 - 130 * t, 282 + 8 * t, z], -1)
        close = grid(
            [
                bottom + [dx, dy, 0]
                for dx, dy in [(0, 13), (-7, 1), (-9, -25), (24, -34), (51, -34)]
            ],
            [1, 0, 0],
        )
        m.add(315, "Civic_Front_Bumper_Fog_Joint_" + tag, combine([seam, close]), trim)


def build(car, src, dst):
    model = Model(src, *sources[car])
    {"ford": ford, "tesla": tesla, "fk8": fk8}[car](model)
    model.write(dst)


if __name__ == "__main__":
    build(*sys.argv[1:])
