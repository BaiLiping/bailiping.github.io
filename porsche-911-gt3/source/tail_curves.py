"""Common shut lines for the two rear quarters, deck lip and light bar.

The measured curves use positive Y on the driver's side. The painted panels
and their edge returns share these datums, independent of tessellation.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from surface import vec

# Top of the smoked surround. The inner 703 mm of each half is under the lid.
# Beyond the outer lamp corner the same arc becomes the bumper parting line.
_Y = [0.0, 370.0, 610.0, 703.0, 810.0, 911.0]
_X = [-2175.0, -2126.0, -1995.0, -1884.0, -1669.0, -1387.0]
_Z = [805.0, 800.6, 790.8, 784.0, 766.0, 747.0]
_lamp = CubicSpline(_Y, np.c_[_X, _Z], bc_type=((1, [0.0, 0.0]), (1, [3.8, -0.25])))


# The last 208 mm of the seam extends toward the wheel. Both ends of
# this correction have zero slope so the center and wheel tangents stay fixed.
_corner = CubicSpline([703.0, 810.0, 911.0], [0.0, 1.0, 0.0], bc_type="clamped")


def lamp_edge(y):
    """Top of the lamp surround, y in mm measured from the car center."""
    y = np.asarray(y, float)
    coords = _lamp(np.abs(y))
    coords += _corner(np.maximum(np.abs(y), 703.0))[..., None] * [24.0, -1.5]
    return vec(coords[..., 0], y, coords[..., 1])


# Profile of the shut line coming off the aft end of the engine service cover.
deck_edge = CubicSpline(
    [0.0, 0.20, 0.42, 0.65, 0.84, 1.0],
    [
        [-1832.0, 479.0, 902.4],
        [-1829.0, 529.0, 888.0],
        [-1832.0, 584.0, 869.0],
        [-1843.0, 641.0, 846.0],
        [-1865.0, 684.0, 817.0],
        lamp_edge(703.0),
    ],
    bc_type=((1, [18.0, 250.0, -60.0]), (1, [-73.0, 48.0, -228.0])),
)


def clip(v, n, f, d):
    """Keep d >= 0. Split a crossing edge once, with its interpolated normal.

    The scalar field d is sampled per vertex. Vertices already on the cut
    retain their indices until the unused part of the mesh is discarded.
    """
    from surface import unit

    d = np.asarray(d)
    inside = d >= 0
    ranks = inside[f].sum(1)
    whole = f[ranks == 3]
    partial = f[(ranks > 0) & (ranks < 3)]
    edge, new, triangles = {}, [], []

    def crossing(a, b):
        if d[a] == 0:
            return a
        if d[b] == 0:
            return b
        key = min(a, b), max(a, b)
        if key not in edge:
            edge[key] = len(v) + len(new)
            new.append(key)
        return edge[key]

    for face in partial:
        ring = []
        for i, b in enumerate(face):
            a = face[i - 1]
            if inside[a] != inside[b]:
                ring.append(crossing(a, b))
            if inside[b]:
                ring.append(b)
        ring = list(dict.fromkeys(ring))
        for j in range(2, len(ring)):
            triangles.append((ring[0], ring[j - 1], ring[j]))
    if new:
        a, b = np.asarray(new).T
        w = (d[a] / (d[a] - d[b]))[:, None]
        v = np.vstack((v, v[a] + (v[b] - v[a]) * w))
        n = np.vstack((n, unit(n[a] + (n[b] - n[a]) * w)))
    if triangles:
        whole = np.vstack((whole, triangles))
    used, idx = np.unique(whole.ravel(), return_inverse=True)
    return v[used], n[used], idx.reshape(-1, 3)
