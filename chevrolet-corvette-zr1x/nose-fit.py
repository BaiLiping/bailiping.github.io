"""Refine the ZR1X fascia against the 3LZ configurator and detail photographs.

Use the GLB at c710f37 and exterior-source.zip, unpacking the supplied
surface-revision modules in a temporary directory, before exporting.
"""

from pathlib import Path
import numpy as np
import sys, tempfile, zipfile
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix

BASE = "019cb1f384d3c60d93e9e6c8fdd5a6e5e72e9b7f15feb54dd8890477b1427d67"


def modules(archive):
    with tempfile.TemporaryDirectory() as work:
        with zipfile.ZipFile(archive) as zip:
            for file in ("studio_mesh.py", "fair.py"):
                Path(work, file).write_bytes(zip.read("exterior-source/surface-revision/source/" + file))
        sys.path.insert(0, work)
        import studio_mesh as sm
        from fair import smooth, warp

        sys.path.pop(0)
    sm.BASE = BASE
    return sm, smooth, warp


def edge_profile(car):
    # The 1500 px square-front frame shows a 19 px painted web at row
    # 505 on the right, compared with 28 px in the earlier render. Keep
    # the duct floor and the seam at the top still while tapering the web.
    name = "ZR1X_Front_Fascia"
    m = car.read(name, 0)

    def taper(v):
        x, y, z = 18 * v.T
        w = abs(z)
        on = (
            smooth(148, 205, y)
            * smooth(383, 352, y)
            * smooth(335, 395, w)
            * smooth(565, 533, w)
            * smooth(2090, 2140, x)
        )
        line = 414 + 0.642 * (y - 235)
        across = smooth(line - 1, line + 77, w)
        step = on * (17.6 - 26.8 * across)
        # Maintain positive wall thickness where the trim and the
        # underside of the stiffener meet on the opposite side.
        step *= 0.28 + 0.72 * smooth(2121, 2205, x)
        # Shift the outer aperture lip forward beside the carbon canard.
        rim = smooth(807, 867, w) * smooth(943, 889, w) * smooth(151, 204, y) * smooth(477, 344, y)
        dx = 22 * rim * smooth(1830, 1950, x)
        return np.c_[x - 0.10 * step + dx, y, z + step * np.sign(z)] / 18

    warp(m, taper)
    car.put(name, 0, m)
    # Reinforce the inner and outer corners with curved return skins.
    # All new webs are parented to the same detachable bumper.
    returns = []
    for sign in (-1, 1):
        y = np.linspace(180, 379, 45)[:, None]
        u = np.array([0, 0.09, 0.26, 0.4, 0.7, 0.98, 1])[None, :]
        t = np.clip((y - 173) / 205, 0, 1)
        lip = 383 + 131 * t - 6 * np.sin(t * np.pi)
        z = lip + u * 51
        x = 2344 - 202 * t + 8 * np.sin(t * np.pi) - 59 * u
        xyz = taper(np.c_[x.ravel(), np.broadcast_to(y, x.shape).ravel(), sign * z.ravel()] / 18).reshape(
            x.shape + (3,)
        )
        panel = sm.grid(*xyz.transpose(2, 0, 1), shade=0.39 - 0.18 * u, up=False)
        if panel.n[:, 0].mean() < 0:
            panel.reverse()
        returns.append(panel)
    car.put(name, None, sm.combine(*returns), 5)
    # Anchor the glossy lower trim to the revised heel.
    bridge = car.read(name, 1)
    x, y, z = bridge.v.T * 18
    plate = (x > 2100) & (y < 510)
    bridge.shade[plate] *= 0.79
    car.put(name, 1, bridge)
    car.materials[131]["pbrMetallicRoughness"].update(
        baseColorFactor=[0.065, 0.067, 0.071, 1], roughnessFactor=0.275, metallicFactor=0.27
    )


def grille(car):
    # Work across each section of the molded grille rib. Pair vertices on
    # the bright and dark sides of the rolled edge, preserving the depth
    # behind the edge and continuing the new section down the returns.
    name = "ZR1X_Front_Grille"
    face = car.read(name, 0)
    back = car.read(name, 3)
    p = face.v * 18
    labels = face.components()
    counts = np.bincount(labels)[labels]
    displacement = np.zeros_like(p)
    for i in np.unique(labels):
        ids = np.flatnonzero(labels == i)
        if len(ids) < 12:
            continue
        block = p[ids]
        pairs = cKDTree(block).query_pairs(7.5, output_type="ndarray")
        graph = coo_matrix((np.ones(len(pairs)), pairs.T), shape=(len(ids), len(ids)))
        n, c = connected_components(graph, directed=False)
        for j in range(n):
            index = ids[c == j]
            if len(index) != 6:
                continue
            section = p[index]
            # Offset perpendicular to the blade, including at the mitred corners.
            offset = section - section.mean(0)
            displacement[index] = offset * (0.35 if abs(section[0, 2]) > 500 else 0.24)
    distance, nearest = cKDTree(p).query(back.v * 18)
    # Each depth wall has two vertices joined to the rolled edge. Extend
    # the same offset to its rear rim by following the depth direction.
    back_labels = back.components()
    for i in np.unique(back_labels):
        group = np.where(back_labels == i)[0]
        # Retuck the sloping eight-point inner duct liners behind the
        # painted divider. The outer grille insert stays registered.
        if (
            len(group) == 8
            and np.max(np.abs(back.v[group, 2])) * 18 < 530
            and np.min(abs(back.v[group, 2])) * 18 > 390
        ):
            back.v[group, 0] -= 29 / 18
            continue
        edge = group[distance[group] < 0.15]
        if not len(edge):
            continue
        _, j = cKDTree(back.v[edge, 1:]).query(back.v[group, 1:])
        back.v[group] += displacement[nearest[edge[j]]] / 18
    face.v += displacement / 18
    face.shade = np.clip(face.shade * 1.08, 0, 1)
    back.shade = np.clip(back.shade * 1.12, 0, 1)
    car.put(name, 0, face)
    car.put(name, 3, back)
    spar = car.read(name, 2)
    cells = spar.components()
    n = np.bincount(cells)[cells]
    # Deepen the horizontal spar that spans the cooler opening.
    web = n == 2110
    x, y, z = spar.v.T * 18
    rise = np.clip((abs(z) - 506) / 337, 0, 1)
    factor = smooth(485, 575, abs(z)) * smooth(847, 812, abs(z)) * web
    spar.v[:, 1] += 0.58 * factor * (y - 369 - 41 * rise) / 18
    spar.shade = np.minimum(1, spar.shade * 1.16)
    car.put(name, 2, spar)
    # The small fasteners at either end of the gloss centre bridge have
    # dark countersunk washers with a steel inner lip.
    rings = []
    for sign in (-1, 1):
        t = np.linspace(0, 2 * np.pi, 37)[None, :]
        r, depth, shade = np.array(
            [
                [0.15, -3, 0.10],
                [3, -3, 0.14],
                [4.4, -1.2, 0.56],
                [5, 0, 0.81],
                [6, 0.24, 0.71],
                [6.7, 0.1, 0.36],
                [7.2, -1, 0.19],
                [7.5, -4, 0.12],
            ]
        ).T[:, :, None]
        z = r * np.cos(t)
        y = r * np.sin(t)
        q = sm.grid(
            (2257 - 0.36 * z + 0.05 * y + depth) / 18,
            (390 + y) / 18,
            sign * (422 + z) / 18,
            shade=shade,
            up=False,
        )
        if q.n[:, 0].mean() < 0:
            q.reverse()
        rings.append(q)
    car.put(name, None, sm.combine(*rings), 136)
    car.materials[136]["pbrMetallicRoughness"].update(roughnessFactor=0.22, metallicFactor=0.34)
    # Keep the radiators visually behind the molded screen.
    ribs = car.read("ZR1X_Front_Intake", 2)
    labels = ribs.components()
    ribs.shade[np.bincount(labels)[labels] == 1694] *= 0.79
    car.put("ZR1X_Front_Intake", 2, ribs)


def lens(car):
    # Sample the delivered convex lens instead of relying on the original
    # pre-fit centre. A thin polished retaining ring, double step and etched
    # radial grooves sit around each of the aspheric elements.
    for sign, side in [(-1, "L"), (1, "R")]:
        name = "ZR1X_Headlight_" + side
        m = car.read(name, 8)
        xyz = m.v * 18
        theta = np.linspace(0, 2 * np.pi, 81)[None, :]
        v = xyz.copy()
        center = (v.min(0) + v.max(0)) / 2
        y0, z0 = center[1], abs(center[2])
        a, b = (v[:, 2].max() - v[:, 2].min()) / 2, (v[:, 1].max() - v[:, 1].min()) / 2
        u = abs(v[:, 2]) - z0
        h = v[:, 1] - y0
        mid = abs(u / a) < 0.58
        mid &= abs(h / b) < 0.58
        x0, lateral, vertical, crown = np.linalg.lstsq(
            np.c_[np.ones(len(v)), u, h, (u / a) ** 2 + (h / b) ** 2][mid], v[mid, 0], rcond=None
        )[0]
        section = np.array(
            [
                [0.91, -2.1, 0.20],
                [0.916, 0.24, 0.31],
                [0.93, 1.1, 0.94],
                [0.947, 1.2, 0.98],
                [0.963, 0.78, 0.28],
                [0.98, 0.65, 0.17],
                [0.999, 1.4, 0.85],
                [1.025, 1.55, 0.88],
                [1.043, 0.8, 0.39],
                [1.05, -1.7, 0.12],
            ]
        )
        r, dx, shade = section.T[:, :, None]
        u = a * r * np.cos(theta)
        h = b * r * np.sin(theta)
        x = x0 + lateral * u + vertical * h + crown * r * r + dx
        rim = sm.grid(x / 18, (y0 + h) / 18, sign * (z0 + u) / 18, shade=shade, up=False)
        if rim.n[:, 0].mean() < 0:
            rim.reverse()
        car.put(name, None, rim, 44)
        # Expose the two rows of sawtooth light-guide facets at grazing angles.
        guides = car.read(name, 3)
        guides.shade = np.minimum(1, guides.shade * 1.14)
        car.put(name, 3, guides)
    car.materials[38]["pbrMetallicRoughness"].update(
        baseColorFactor=[0.36, 0.397, 0.419, 1], metallicFactor=0.38, roughnessFactor=0.20
    )
    car.materials[43]["pbrMetallicRoughness"].update(
        baseColorFactor=[0.045, 0.074, 0.11, 1], metallicFactor=0.61, roughnessFactor=0.092
    )
    car.materials[44]["pbrMetallicRoughness"].update(
        baseColorFactor=[0.53, 0.56, 0.58, 1], roughnessFactor=0.16
    )
    car.materials[45]["pbrMetallicRoughness"].update(baseColorFactor=[0.98, 0.987, 1, 1])


if __name__ == "__main__":
    sm, smooth, warp = modules(sys.argv[3])
    car = sm.Model(sys.argv[1])
    edge_profile(car)
    grille(car)
    lens(car)
    car.save(sys.argv[2])
