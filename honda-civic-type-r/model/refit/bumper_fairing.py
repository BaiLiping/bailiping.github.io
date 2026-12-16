"""Form a continuous rolled edge under each FK8 rear vent.

The sections follow the P24 outer edge and the 2020 Honda rear view. World
dimensions are in mm. Keep the lamp, diffuser, vent insert and hatch fixed.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from quarter_fairing import arch_normal

from rear import _unit, _ease
from tail import _islands


def _returns():
    # Paired edges in rear elevation. Each row is a section from the vent
    # rebate (X,Y,Z), through the fold to the return under the painted lip.
    # The wrapped end rolls forward and tucks behind the side wall.
    guide = np.array(
        [
            [-2205, 471, 362, -2212, 468, 363, -2210, 462, 363],
            [-2198, 474, 380, -2223, 452, 381, -2219, 441, 382],
            [-2186, 474, 410, -2232, 425, 411, -2222, 408, 411],
            [-2175, 469, 440, -2237, 400, 441, -2221, 376, 442],
            [-2164, 457, 469, -2238, 377, 472, -2218, 348, 472],
            [-2156, 440, 502, -2233, 357, 505, -2208, 325, 504],
            [-2146, 420, 536, -2226, 352, 541, -2197, 318, 536],
            [-2131, 410, 576, -2208, 352, 578, -2179, 317, 572],
            [-2106, 410, 626, -2180, 352, 629, -2150, 317, 621],
            [-2076, 410, 682, -2146, 352, 684, -2116, 317, 677],
            [-2035, 410, 735, -2110, 352, 738, -2078, 317, 729],
            [-1990, 410, 782, -2075, 352, 789, -2041, 317, 777],
            [-1954, 412, 815, -2042, 351, 828, -2008, 316, 818],
            [-1932, 413, 832, -2000, 349, 857, -1972, 315, 845],
            [-1907, 411, 848, -1946, 347, 871, -1928, 314, 852],
            [-1864, 412, 866, -1860, 343, 883, -1856, 317, 869],
        ],
        float,
    )
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(guide[:, 3:6], axis=0), axis=-1))]
    a, b, c = np.split(CubicSpline(d, guide, bc_type='natural')(np.linspace(0, d[-1], 141)), 3, axis=1)
    # A finite radius on either side of the fold keeps the highlight thin.
    # Build the two nearly planar faces and their tangent quadratic together.
    r = 6.9 * _ease(b[:, 2], 352, 394) + 1.55
    start = b + _unit(a - b) * r[:, None]
    end = b + _unit(c - b) * r[:, None]

    def layer(q):
        return q[None, :, None]

    u = layer(np.linspace(0, 1, 13))
    t = layer(np.linspace(0, 1, 15)[1:-1])
    v = layer(np.linspace(0, 1, 9))
    wall = a[:, None] * (1 - u) + start[:, None] * u
    fold = start[:, None] * (1 - t) ** 2 + 2 * t * (1 - t) * b[:, None] + end[:, None] * t * t
    underside = end[:, None] * (1 - v) + c[:, None] * v
    grid = np.concatenate((wall, fold, underside), axis=1)
    m, n = grid.shape[:2]
    # The slope of the rear edge changes gradually along the wrap. Preserve
    # that common section tangent right across the width of the rolled lip.
    row = np.gradient(grid, axis=0)
    dv = np.concatenate(
        (
            np.broadcast_to((start - a)[:, None], wall.shape),
            (b - start)[:, None] * (1 - t) + (end - b)[:, None] * t,
            np.broadcast_to((c - end)[:, None], underside.shape),
        ),
        axis=1,
    )
    norm = _unit(np.cross(dv, row))
    # Carry the outer return into the bumper cheek, just forward of the slit.
    x, y, z = grid.transpose(2, 0, 1)
    w = _ease(x, -2050, -1875) * _ease(y, 314, 343)
    lip = _unit(
        np.stack(
            (-0.59 + 0.31 * _ease(x, -2050, -1875), -0.04 + 0.13 * _ease(y, 342, 409), np.ones_like(x)),
            axis=-1,
        )
    )
    norm = _unit(norm + (lip - norm) * w[:, :, None])
    ids = np.arange(m * n).reshape(m, n)
    i = ids[:-1, :-1].ravel()
    f = np.vstack((np.c_[i, i + 1, i + n], np.c_[i + 1, i + 1 + n, i + n]))
    # The deep rebate sees less sky. Smooth falloff under the vent replaces
    # the alternating dark and bright patches left by the former flat strip.
    shade = np.r_[
        0.09 + 0.88 * (_ease(u.ravel(), 0, 1) ** 1.17), 0.97 - 0.12 * t.ravel(), 0.85 - 0.55 * v.ravel()
    ]
    ao = shade + (0.94 - shade) * _ease(x, -2030, -1904) * _ease(y, 321, 350)
    color = np.rint(255 * ao).astype('u1')
    pos = grid.reshape(-1, 3)
    norm = norm.reshape(-1, 3)
    color = np.repeat(color.reshape(-1, 1), 3, axis=1)
    # Close both ends with their own flat normals.
    for sign, ix in ((-1, 0), (1, -1)):
        ring = grid[ix]
        center = ring.mean(0)
        points = np.vstack((ring, center))
        normal = sign * _unit(row[ix].mean(0))
        cap = np.c_[np.full(n, n), np.arange(n), np.roll(np.arange(n), -1)]
        x, y, z = points[cap].transpose(1, 0, 2)
        flip = np.cross(y - x, z - x) @ normal < 0
        cap[flip] = cap[flip, ::-1]
        f = np.vstack((f, cap + len(pos)))
        pos = np.vstack((pos, points))
        norm = np.vstack((norm, np.tile(normal, (n + 1, 1))))
        color = np.vstack((color, np.full((n + 1, 3), 108, dtype='u1')))
    return pos, norm, color, f


def _shoulder(p, main, side):
    # The step runs horizontally over the vent and rolls smoothly into
    # the side of the cover. Give both adjacent patches the same tangent.
    x, y, z = p.v.T
    a, s = abs(z), np.sign(z)
    # Seat the inboard edge of the side panel below the common fold.
    # This bridges a triangular opening above each vent corner.
    edge = 763 - 0.1 * (y - 664)
    taper = _ease(y, 665, 654) * _ease(y, 635, 653)
    seam = side * _ease(y, 625, 652) * _ease(y, 780, 754) * _ease(a - edge, 28, 2)
    dx = (1.1 + 10 * taper) * seam
    x -= dx
    z -= s * 1.14 * dx
    a = abs(z)
    bend = _ease(a, 588, 894)
    bearing = np.radians(21 + 0.126 * (a - 535) + 19 * _ease(a, 645, 857))
    crest = 679.7 - 0.029 * (a - 583)
    grade = 0.05 + 0.09 * bend + (0.57 - 0.41 * bend) * _ease(y - crest, -9, 12)
    grade += 0.018 * _ease(y, 681, 780)
    guide = np.c_[-np.cos(bearing) * np.cos(grade), np.sin(grade), s * np.sin(bearing) * np.cos(grade)]
    w = _ease(a, 513, 569) * _ease(x, -1745, -1880) * _ease(y, 630, 668)
    # Do not let the broad shoulder affect the inward-facing return.
    w *= _ease(-p.n[:, 0], -0.15, 0.12)
    w *= _ease(p.n[:, 1], -0.54, -0.06)
    w *= main | side
    p.n = _unit(p.n + w[:, None] * (guide - p.n))
    rgb = p.colors.astype(float)
    t = w * _ease(y, 664, 693) * _ease(y, 781, 741) * _ease(rgb[:, 0], 140, 235)
    p.colors = np.rint(rgb + (255 - rgb) * (0.8 * t[:, None])).astype('u1')


def _subdivide(p, main, side, lip_only=False):
    """Split long edges crossing the two curved strips, sharing all new edge vertices."""
    x, y, z = p.v.T
    r = np.hypot(x + 1348, y - 320)
    arch = (r > 355) & (r < 493) & (x < -1560) & (y > 425) & side
    shoulder = (abs(z) > 472) & (y > 625) & (y < 785) & (x < -1880) & (side | main)
    selected = (arch & (r > 433) & (y > 532)) if lip_only else arch | shoulder
    tris = p.f
    edge = np.stack((tris, np.roll(tris, -1, 1)), axis=2).reshape(-1, 2)
    e, rev = np.unique(np.sort(edge, axis=1), axis=0, return_inverse=True)
    max_len = 3.0 if lip_only else 5.5
    split = np.any(selected[e], axis=1) & (np.linalg.norm(p.v[e[:, 0]] - p.v[e[:, 1]], axis=1) > max_len)
    new = e[split]
    # The affected patches are disconnected islands of the same primitive.
    which = (np.cumsum(split) + len(x) - 1)[rev.ravel()].reshape(-1, 3)
    flags = split[rev.ravel()].reshape(-1, 3)
    count = flags.sum(1)
    f = [tris[count == 0]]
    for num in (1, 2, 3):
        at = count == num
        # Rotate the triangle to put the unique split or unsplit edge first.
        offset = np.argmax(flags[at] == (num == 1), axis=1)
        perm = (offset[:, None] + np.arange(3)) % 3
        a, b, c = np.take_along_axis(tris[at], perm, axis=1).T
        u, v, w = np.take_along_axis(which[at], perm, axis=1).T
        if num == 1:
            f.extend((np.c_[a, u, c], np.c_[u, b, c]))
        elif num == 2:
            f.extend((np.c_[a, b, v], np.c_[a, v, w], np.c_[v, c, w]))
        else:
            f.extend((np.c_[a, u, w], np.c_[u, b, v], np.c_[w, v, c], np.c_[u, v, w]))
    p.f = np.vstack(f).astype('i')
    p.v = np.vstack((p.v, p.v[new].mean(1)))
    p.n = np.vstack((p.n, _unit(p.n[new].mean(1))))
    p.colors = np.vstack((p.colors, np.rint(p.colors[new].mean(1)).astype('u1')))
    return np.r_[main, main[new[:, 0]]], np.r_[side, side[new[:, 0]]]


def _arch(p, side):
    x, y, z = p.v.T
    r = np.hypot(x + 1348, y - 320)
    angle = np.degrees(np.arctan2(y - 320, x + 1348))
    # Continue the quarter's flare, rolling out of its lip before the slot.
    crest = 481 - 0.61 * (angle - 130)
    width = 16 + 9 * _ease(angle, 135, 157)
    w = side * _ease(angle, 166, 135) * _ease(r, crest + width, crest - width) * _ease(r, 361, 373)
    w *= _ease(np.sign(z) * p.n[:, 2], 0.1, 0.42)
    guide = arch_normal(p.v)
    p.n = _unit(p.n + w[:, None] * (guide - p.n))
    c = p.colors.astype(float)
    p.colors = np.rint(c + (255 - c) * (0.9 * w * _ease(c[:, 0], 138, 224))[:, None]).astype('u1')


def _lower_side(p):
    # Both painted patches meet on the outside of the pocket. Guide their
    # reflections through the same tangent and contact field along that edge.
    x, y, z = p.v.T
    normal = _unit(
        np.c_[-0.65 + 0.46 * _ease(x, -2010, -1800), -0.10 + 0.23 * _ease(y, 337, 404), np.sign(z)]
    )
    w = _ease(x, -2020, -1935) * _ease(x, -1800, -1848) * _ease(y, 439, 412) * _ease(y, 314, 343)
    w *= _ease(abs(z), 794, 824) * _ease(p.n[:, 2] * np.sign(z), 0.34, 0.62)
    p.n = _unit(p.n + (normal - p.n) * w[:, None])
    color = p.colors.astype(float)
    color += (234 - color) * w[:, None]
    # Continue the coloured lower band past the blade's tucked end toward
    # the wheel. The hem rolls below this face rather than across the skirt.
    s = np.sign(z)
    skirt = _ease(x, -1950, -1850) * _ease(y, 434, 387) * _ease(y, 315, 326)
    skirt *= _ease(p.n[:, 2] * s, 0.12, 0.43) * _ease(abs(z), 837, 865)
    side = _unit(np.c_[-0.36 + 0.24 * _ease(x, -1920, -1750), -0.10 + 0.175 * _ease(y, 318, 398), s])
    p.n = _unit(p.n + (side - p.n) * skirt[:, None])
    color += (228 - color) * skirt[:, None]
    p.colors = np.rint(color).astype('u1')


def _edge_normals(p):
    # Collapse microscopic sliver edges in the old lamp return before
    # Draco rounding. Preserve split normals on coincident positions.
    from scipy.spatial import cKDTree

    hem = np.flatnonzero((p.v[:, 1] > 795) & (abs(p.v[:, 0] + 1825) < 28))
    xyz, rev = np.unique(p.v[hem], axis=0, return_inverse=True)
    from scipy.sparse.csgraph import connected_components

    tree = cKDTree(xyz)
    graph = tree.sparse_distance_matrix(tree, 0.022, output_type='coo_matrix')
    _, labels = connected_components(graph, directed=False)
    first = np.unique(labels, return_index=True)[1]
    p.v[hem] = xyz[first[labels[rev.ravel()]]]
    a, b, c = p.v[p.f].transpose(1, 0, 2)
    p.f = p.f[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1.0e-6]
    # The painted hems fold away from the adjacent fair surface. At these
    # tight turns keep interpolated normals in the face's outer hemisphere.
    a, b, c = p.v[p.f].transpose(1, 0, 2)
    face = _unit(np.cross(b - a, c - a))
    for _ in range(18):
        projection = np.einsum('ij,ij->i', p.n[p.f].mean(1), face)
        bad = projection < 0.04
        if not bad.any():
            break
        delta = np.zeros_like(p.n)
        np.add.at(
            delta, p.f[bad].ravel(), np.repeat(face[bad] * (0.08 - projection[bad, None]), 3, axis=0)
        )
        p.n = _unit(p.n + delta)


def apply(car):
    p = next(p for p in car if p.name == 'Civic_Rear_Bumper')
    if not hasattr(p, 'colors'):
        import DracoPy
        from fk8 import DRACO

        ext = p.prim['extensions'][DRACO]
        data = DracoPy.decode(bytes(car.blobs[ext['bufferView']]))
        cid = ext['attributes']['COLOR_0']
        p.colors = next(a['data'] for a in data.attributes if a['unique_id'] == cid).copy()
    island = _islands(p)
    height = np.zeros(island.max() + 1)
    np.maximum.at(height, island, p.v[:, 1])
    lip = height[island] < 480
    main = island == island[np.argmin(abs(p.v[:, 2]))]
    side = ~(main | lip)
    keep = ~lip
    p.f = (np.cumsum(keep) - 1)[p.f[keep[p.f].all(1)]]
    p.v, p.n, p.colors = p.v[keep], p.n[keep], p.colors[keep]
    assert p.uv is None
    main, side = _subdivide(p, main[keep], side[keep])
    main, side = _subdivide(p, main, side, lip_only=True)
    _shoulder(p, main, side)
    _arch(p, side)
    v, n, color, f = _returns()
    for sign in (-1, 1):
        p.f = np.vstack((p.f, (f if sign > 0 else f[:, ::-1]) + len(p.v)))
        p.v = np.vstack((p.v, v * [1, 1, sign]))
        p.n = np.vstack((p.n, n * [1, 1, sign]))
        p.colors = np.vstack((p.colors, color))
    _lower_side(p)
    _edge_normals(p)
