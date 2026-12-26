"""Refine FK8 optical chambers, lower intake and floating front brake discs."""

import sys
import numpy as np
from scipy.interpolate import LinearNDInterpolator, CubicSpline
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from vehicle import Model, combine, grid, unit, lathe

SHA = "eb834fa5283c49e647c22ce73f5e6bca8151afcc88fb0216e430210d96507e82"


def rotors(m):
    # The 2020 floating front discs use non-directional pillar ventilation.
    # Preserve the measured plate spacing and outboard friction faces. Three
    # staggered rows are inferred. The rear rotors remain solid.
    for i, side in [(325, -1), (343, 1)]:
        v, n, f = m.read(i)
        edges = np.vstack((f[:, 0:2], f[:, 1:], f[:, ::2]))
        _, islands = connected_components(
            coo_matrix((np.ones(len(edges)), edges.T), shape=(len(v), len(v))), directed=False
        )
        keep = np.bincount(islands)[islands] > 8
        assert (~keep).sum() == 320
        k, ff = np.unique(f[keep[f].all(1)], return_inverse=True)
        col = m.decode(i).colors[k]
        plates = (v[k], n[k], ff.reshape(-1, 3))
        center = m.world[i][:3, 3].copy()
        center[2] = 832 * side
        posts = []
        for r, phase, length, width in [
            (117, 0, 8.5, 3.8),
            (139, 0.5, 9.3, 4.2),
            (162, 0, 10.4, 4.5),
        ]:
            for a in np.arange(40) * np.pi / 20 + phase * np.pi / 20:
                along = np.array([np.cos(a), np.sin(a), 0])
                across = np.array([-np.sin(a), np.cos(a), 0])
                u = np.linspace(0, 2 * np.pi, 12, endpoint=False)
                edge = length * np.cos(u)[:, None] * along + width * np.sin(u)[:, None] * across
                sections = [
                    center + r * along + edge * w + [0, 0, z]
                    for z, w in [(-8, 1.14), (-6.3, 1), (6.3, 1), (8, 1.14)]
                ]
                posts.append(grid(sections, wrap=True))
        new = combine(posts)
        color = np.vstack((col, np.full_like(new[0], 110)))
        m.update(i, geometry=combine([plates, new]), color=color)
    # Concentric machining in the GLB remains visible in offline tools too.
    y, x = np.mgrid[-1:1:512j, -1:1:512j]
    r = np.sqrt(x * x + y * y)
    tex = (
        235 + 8 * np.sin(380 * r) + 6 * np.sin(550 * r) + 4 * np.cos(103 * r) + 4 * np.sin(193 * r)
    )
    m.materials[85]["pbrMetallicRoughness"].update(
        baseColorTexture=m.texture("Machined iron", tex),
        baseColorFactor=[0.218, 0.219, 0.225, 1],
        roughnessFactor=0.39,
    )
    for i in [327, 345, 362, 379]:
        v, n, f = m.read(i)
        m.update(i, uv=0.5 + (v - m.world[i][:3, 3])[:, :2] / 354)


def fog(m, side, offset, nickel, smoke):
    # Turned collar is set into the original oblique bumper cavity.
    axis = unit(np.array([0.993, 0, side * 0.12]))
    center = np.array([2014, 369, 716 * side])
    root = m.parents[65 + offset]
    tag = "L" if side < 0 else "R"
    lip = lathe(
        center,
        axis,
        [(0, 45), (4, 45.4), (7, 44), (8, 43.2), (8.2, 41.7), (7.7, 40.5), (6, 40), (1, 39.8)],
        96,
    )
    m.add(root, "Civic_Front_Fog_Lamp_Trim_" + tag, lip, smoke)
    ring = lathe(
        center,
        axis,
        [(5.8, 40.6), (8.6, 40.25), (9, 39.9), (8.8, 39.3), (7.1, 38.8), (2, 38.7)],
        96,
    )
    rim = lathe(center, axis, [(4, 36.4), (6.2, 36.6), (7, 36.3), (6.3, 35.6), (1, 35.4)], 96)
    # Split reflector behind the shutter. The opening is larger than the
    # projection cell and retains a dark recess at three-quarter angles.
    baffles = []
    for y in [-12, 12]:
        z = np.linspace(-30, 30, 17)
        sections = np.stack(
            [
                center
                + axis * d
                + np.array([0, y + h, 0])
                + np.outer(z, np.array([-0.12, 0, side * 0.993]))
                for h, d in [(-0.76, 8), (-0.49, 10.8), (0.55, 10.8), (0.92, 7)]
            ]
        )
        baffles.append(grid(sections, axis))
    roll = lathe(
        center, axis, [(5.3, 44.1), (8.2, 43.9), (9.05, 43.4), (9.05, 42.6), (8.1, 42.4)], 96
    )
    m.add(root, "Civic_Front_Fog_Lamp_Collar_" + tag, combine([ring, rim, roll, *baffles]), nickel)
    for j in [67, 69, 71]:
        k = j + offset
        v, n, f = m.read(k)
        q = v - center
        v += 0.099 * (q - (q @ axis)[:, None] * axis)
        m.update(k, geometry=(v, n, f))


def lights(m, side, offset, nickel, smoke, crystal):
    root = m.parents[108 + offset]
    tag = "L" if side < 0 else "R"
    # Offset the prisms from the measured curved exterior lens in a cylindrical
    # chart. Reuse the eight original reflector positions and hood clearance.
    v, n, f = m.read(108 + offset)
    x, y, z = v.T
    a = 1400 * np.arctan2(np.abs(z), x - 500)
    r = np.hypot(x - 500, z)
    mask = (n[:, 1] > 0.25) & (n[:, 0] > 0.25) & (n[:, 2] * side > 0.2)
    outer = LinearNDInterpolator(np.c_[a[mask], y[mask]], r[mask])

    def chart(a, y, d):
        a, y, d = np.broadcast_arrays(a, y, d)
        r = outer(a, y) - d
        return np.stack((500 + r * np.cos(a / 1400), y, side * r * np.sin(a / 1400)), -1)

    top = CubicSpline(
        [389, 435, 500, 559, 616, 677, 728, 781], [668, 690, 707, 714, 725, 741, 747, 754]
    )
    mid = CubicSpline(
        [389, 435, 500, 559, 616, 677, 728, 781], [646, 651, 667, 675, 689, 704, 713, 727]
    )
    bot = CubicSpline(
        [390, 435, 500, 559, 616, 677, 728, 780], [617, 616, 618, 626, 639, 656, 671, 698]
    )
    outward = np.array([1.0, 0.4, side * 0.72])
    trim = []
    facets = []
    screens = []

    def keep(group, xyz):
        if np.isfinite(xyz).all():
            group.append(grid(xyz, outward))

    # Clear rectangular cells with a minute four-face crimp along the top row.
    for a0 in np.arange(418, 767, 22):
        u, t = np.meshgrid(np.linspace(0, 1, 7), np.linspace(0, 1, 6))
        a = a0 + 19.6 * u - 6 * t
        Y = mid(a) + 3.6 + (top(a) - mid(a) - 10) * t
        d = 1.1 + 1.6 * 16 * u * (1 - u) * t * (1 - t)
        keep(facets, chart(a, Y, d))
        for q in [0]:
            aa = a0 + 19.6 * q - 6 * t + np.linspace(-0.68, 0.68, 7)
            keep(trim, chart(aa, Y, 1.75 + 2.9 * np.abs(u - 0.5)))
    # Diamond-like ribs inside each reflective bowl. Leave areas of deep
    # shadow between the cells, especially under the horizontal light blade.
    for left, right in zip(
        [403, 428, 472, 521, 572, 622, 672, 722], [428, 472, 521, 572, 622, 672, 722, 764]
    ):
        for n in range(6):
            u, t = np.meshgrid(np.linspace(0, 1, 4), np.linspace(0, 1, 7))
            a = left + 1.4 + (right - left - 3) * (u + n) / 6 + 8 * (t - 0.5)
            Y = bot(a) + 3 + (mid(a) - bot(a) - 10) * t
            d = 4 + 1.3 * (1 - (2 * u - 1) ** 2) + 4.2 * np.sin(t * np.pi)
            keep(facets, chart(a, Y, d))
        u, t = np.meshgrid(np.linspace(0, 1, 10), np.linspace(0, 1, 4))
        a = left + 1 + (right - left - 2) * u
        keep(screens, chart(a, mid(a) - 6 - 4 * t, 2.1 + 2.2 * t))
        keep(trim, chart(a, mid(a) - 5 - 1.6 * t, 1.2 + 1.6 * (t - 0.5) ** 2))
        # Stepped lower reflector rim with a dark return. Its curve frames
        # individual bowls, preventing a single brushed band across the lamp.
        u, t = np.meshgrid(np.linspace(0, 1, 6), np.linspace(0, 1, 18))
        aa = right - 2.7 + u * 2.9 - 10 * (1 - t) ** 2
        yy = bot(aa) + 2 + t * (mid(aa) - bot(aa) - 9.8)
        keep(trim, chart(aa, yy, 1.3 + 2.6 * (2 * u - 1) ** 2))
        keep(screens, chart(aa - 3.1, yy, 1.9 + 1.6 * u))
        u, t = np.meshgrid(np.linspace(0, 1, 14), np.linspace(0, 1, 5))
        aa = left + 1 + (right - left - 13) * u
        yy = bot(aa) + 1.4 + t * 2.2
        keep(trim, chart(aa, yy, 1.7 + 0.9 * (2 * t - 1) ** 2))
    m.add(root, "Civic_Headlamp_Refractor_Grid_" + tag, combine(facets), crystal)
    m.add(root, "Civic_Headlamp_Separator_Foils_" + tag, combine(trim), nickel)
    m.add(root, "Civic_Headlamp_Optical_Shutters_" + tag, combine(screens), smoke)
    # Reduce the overbright reflection from the lower silvered bowls.
    for j in [104, 112]:
        i = j + offset
        v, n, f = m.read(i)
        a = 1400 * np.arctan2(np.abs(v[:, 2]), v[:, 0] - 500)
        lum = np.clip(0.48 + 0.30 * np.sin(1.6 * a) + 0.18 * n[:, 1], 0.12, 0.91)
        m.update(i, color=np.tile(np.round(lum * 255)[:, None], (1, 3)))


def grille(m):
    # A shallow black cooler guard between the diamond mesh and the lower
    # backing. It travels with the bumper, clear of the separate intercooler.
    slats = []
    for y in np.arange(236, 389, 12.5):
        z = np.linspace(-327, 327, 25)
        xyz = np.stack(
            [
                np.stack([2160 - 0.000035 * z * z + dx, np.full_like(z, y + dy), z], -1)
                for dx, dy in [(-3, -1.7), (2, -1), (2, 0.6), (1.2, 1.1), (-3, 1.2)]
            ]
        )
        slats.append(grid(xyz, [1, 0, 0]))
    mat = m.material("FK8 cooler guard", [0.049, 0.054, 0.060], 0.49, 0.42)
    m.add(m.parents[84], "Civic_Front_Grille_Lower_Cooling_Guard", combine(slats), mat)


def build(src, dst):
    m = Model(src, 18, SHA)
    nickel = m.material("FK8 optical trim", [0.64, 0.67, 0.73], 0.85, 0.159, 0.39)
    smoke = m.material("FK8 optical baffle", [0.015, 0.018, 0.022], 0.44, 0.245, 0.31)
    crystal = m.material("FK8 prismatic cells", [0.18, 0.203, 0.23, 0.29], 0.66, 0.102, 0.65)
    m.materials[19]["pbrMetallicRoughness"].update(baseColorFactor=[0.19, 0.24, 0.31, 0.095])
    m.materials[28]["pbrMetallicRoughness"].update(baseColorFactor=[0.055, 0.084, 0.093, 0.44])
    m.materials[32]["emissiveFactor"] = [0.054, 0.058, 0.064]
    for side, offset in [(-1, 0), (1, 1)]:
        lights(m, side, offset, nickel, smoke, crystal)
        fog(m, side, offset, nickel, smoke)
    grille(m)
    rotors(m)
    m.write(dst)


if __name__ == "__main__":
    build(*sys.argv[1:])
