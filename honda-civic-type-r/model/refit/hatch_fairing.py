"""Rebuild the FK8 tailgate pressing between the original perimeter and plate.

Full-size millimetres. See Honda's rear views 25–29 and the 2021 US blue
car, detail 32. The character line crosses the panel to the inner lamp corner.
Keep the six rows forming the original return at the glass and shut line.
"""
import numpy as np
from scipy.interpolate import CubicSpline, RBFInterpolator
from scipy.spatial import Delaunay, cKDTree
from matplotlib.path import Path

from rear import _unit, _deform
from sides import step
from surfacing import fair


def _perimeter(p):
    """Recover the closed edge loops independently of Draco's vertex order."""
    v, inv = np.unique(p.v, axis=0, return_inverse=True)
    f = inv.ravel()[p.f]
    edges = np.stack((f, np.roll(f, -1, axis=1)), 2).reshape(-1, 2)
    e, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    hem = np.unique(e[counts == 1])
    i, j = e.T
    # Propagate one ring at a time from the open edge of the hem.
    layers = np.full(len(v), -1)
    layers[hem] = 0
    for level in range(6):
        group = np.r_[i[layers[j] == level], j[layers[i] == level]]
        layers[group[layers[group] < 0]] = level + 1
    loop = e[(layers[e] == 6).all(1)]
    graph = {}
    for i, j in loop:
        graph.setdefault(i, []).append(j)
        graph.setdefault(j, []).append(i)
    assert len(graph) == 280 and all(len(q) == 2 for q in graph.values())
    start = min(graph, key=lambda i: abs(v[i, 2]) + abs(v[i, 1] - 630))
    order = [start, max(graph[start], key=lambda i: v[i, 2])]
    for _ in range(2, len(graph)):
        order.append(next(j for j in graph[order[-1]] if j != order[-2]))
    hem_faces = p.f[(layers[f] >= 0).all(1)]
    ids, index = np.unique(hem_faces, return_inverse=True)
    # The inward curl beside the lower window includes tightly folded
    # triangles. Give them separate corner normals where smoothing would
    # turn their shading inside out.
    faces = index.reshape(-1, 3)
    return v[order], _rolled_edges(p.v[ids], p.n[ids], faces)


def _rolled_edges(vertices, normals, faces):
    """Keep local crease normals on tight folds where interpolation would invert."""
    a, b, c = vertices[faces].transpose(1, 0, 2)
    face = _unit(np.cross(b - a, c - a))
    crease = np.sum(face * normals[faces].mean(1), axis=1) < 0.05
    offset = len(vertices)
    vertices = np.vstack((vertices, vertices[faces[crease].ravel()]))
    normals = np.vstack((normals, np.repeat(face[crease], 3, axis=0)))
    faces[crease] = np.arange(offset, len(vertices)).reshape(-1, 3)
    return vertices, normals, faces


def _arc(points):
    pts = np.asarray(points, float)
    dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    a = CubicSpline(dist, pts, bc_type=((1, [1.0, 0.0]), 'natural'))(np.linspace(0, dist[-1], 71))
    return np.vstack((a[:0:-1] * [-1, 1], a))


def _plane(z, y):
    # The embossed US plate stands on a shallow, almost planar mounting pad.
    return 2103.4 - 0.23385 * (y - 760) - 0.000036 * z * z


# Corner depth from the two lamp runs and lower window edge. Sample the
# stamping in height rather than following the noisy outer line inward.
_curve = CubicSpline(
    [770, 795, 825, 856, 882, 906, 926, 949, 971, 993, 1015, 1030],
    [95, 103, 115, 131, 143, 152, 156, 153, 142, 128, 119, 122],
)


def _outer(z, y, upper):
    a = abs(z)
    if upper:
        roll = 3 * np.logaddexp(0, (y - 940) / 3)
        center = 2154 - 0.15 * (y - 900) - 0.00092 * (y - 900) ** 2 - 0.47 * roll
        return center - _curve(y) * (a / 600) ** 3
    return (
        2138.75
        + 0.137 * (y - 627)
        - 0.000051 * a * a
        - 0.000000277 * a**3
        - 15 * step(a, 445, 585) * step(y, 685, 799)
    )


def _guide(grid, upper):
    # Shared section tangents keep the badge band and return smooth all
    # the way to the rolled hems, independent of edge sample spacing.
    x, y, z = grid.transpose(2, 0, 1)
    g = (abs(z) / 600) ** 3
    if upper:
        dy = 0.125 + 0.12 * g + 0.0008 * (y - 900) + (0.38 - 0.22 * g) * step(y, 931, 951)
        dz = z * abs(z) * (3 * (_curve(y) * 0.46 + 146 * 0.54) / 600**3)
    else:
        dy = -0.121 - 0.02 * step(abs(z), 200, 530)
        dz = z * (0.000125 + 0.00000088 * abs(z))
    return _unit(np.stack([-np.ones_like(x), dy, dz], 2))


def _loft(edge, profile, upper):
    """The pressing under each badge is one continuous crowned sheet."""
    outside = edge[np.arange(210, 69, -1) if upper else np.arange(-70, 71)]
    z0, y0 = outside[:, 2], outside[:, 1]
    z1, y1 = profile.T
    t = np.linspace(0, 1, 29)[None, :]
    z = z0[:, None] + (z1 - z0)[:, None] * t
    y = y0[:, None] + (y1 - y0)[:, None] * t
    error = -outside[:, 0] - _outer(z0, y0, upper)
    reach = _outer(z, y, upper) + error[:, None] * (1 - t) ** 2
    return np.stack([-reach, y, z], 2)


def _badge_panel(mesh, grid):
    # The upper lamp corners turn back on themselves in plan. A linearly
    # ruled grid would fold over itself here. Triangulate in rear elevation
    # instead, carrying the exact rolled boundaries and the crease endpoints.
    border = np.vstack([grid[:, 0], grid[-1, 1:], grid[-2::-1, -1], grid[0, -2:0:-1]])
    curve = border[:, [2, 1]]
    shape = Path(curve)
    z, y = np.meshgrid(
        np.arange(-648, 649, 6.0),
        np.r_[np.arange(780, 924, 4.0), np.arange(924, 956, 2.0), np.arange(956, 1025, 4.0)],
    )
    uv = np.c_[z.ravel(), y.ravel()]
    uv = uv[shape.contains_points(uv) & (cKDTree(curve).query(uv)[0] > 4.55)]
    z, y = uv.T
    margins = -border[:, 0] - _outer(curve[:, 0], curve[:, 1], True)
    correction = RBFInterpolator(curve, margins, smoothing=3)(uv)
    v = np.vstack([border, np.c_[-_outer(z, y, True) - correction, y, z]])
    uv = v[:, [2, 1]]
    f = Delaunay(uv).simplices
    f = f[shape.contains_points(uv[f].mean(1))]
    n = _guide(v[:, None, :], True)[:, 0]
    shade = 0.98 - 0.105 * np.exp(-cKDTree(grid[:, 0, 1:]).query(v[:, 1:])[0] / 13.0)
    mesh.append((v, n, f, shade))


def _depth_derivative(grid):
    # Sample the sweep longitudinally and along each section. The turned
    # edges carry their own normals, so reflections do not bleed across a fold.
    return np.gradient(grid, axis=0, edge_order=2), np.gradient(grid, axis=1, edge_order=2)


def _strip(mesh, grid, shade, upper, normal):
    rows, cols = grid.shape[:2]
    i = np.arange(rows * cols).reshape(rows, cols)[:-1, :-1].ravel()
    f = np.vstack((np.c_[i, i + cols, i + cols + 1], np.c_[i, i + cols + 1, i + 1]))
    if upper:
        f = f[:, ::-1]
    mesh.append(
        (grid.reshape(-1, 3), normal.reshape(-1, 3), f, np.broadcast_to(shade, (rows, cols)).reshape(-1))
    )


def _fold(mesh, surface, floor, upper):
    # A short round-over at the outer edge, straight walls, a rolled fillet
    # into the flat rear face. Keep the span tangent to both adjoining skins.
    a = surface[:, -1]
    z, y = floor.T
    b = np.c_[-_plane(z, y), y, z]
    span = b - a
    axis = _unit(np.gradient(a, axis=0))
    outer = _unit(surface[:, -1] - surface[:, -2])
    outer = _unit(outer - np.sum(outer * axis, 1)[:, None] * axis)
    axis = _unit(np.gradient(b, axis=0))
    plane = _unit(np.c_[-np.ones(len(z)), np.full(len(z), 0.23385), z * 0.000072])
    inner = _unit(np.cross(plane, axis)) * (-1 if upper else 1)
    length = np.linalg.norm(span, axis=1)[:, None]
    u = a + np.minimum(0.1 * length, 2.1 if upper else 3.2) * outer
    v = b - np.minimum(0.24 * length, 6.0 if upper else 5.2) * inner
    # Quadratic fillets joined by a flat bevel.
    d = v - u
    start = u + 0.21 * d
    end = v - 0.29 * d
    t = np.linspace(0, 1, 6)[None, :, None]

    def arc(p, q, r):
        return p[:, None] * (1 - t) ** 2 + 2 * q[:, None] * t * (1 - t) + r[:, None] * t**2

    grid = np.concatenate([arc(a, u, start), (u + 0.46 * d)[:, None], arc(end, v, b)], axis=1)
    # Both walls meet at the two points of the character line. The same
    # seam is used on either side to avoid an open wedge at the corners.
    for i in [0, -1]:
        t = np.array([0, 0.021, 0.048, 0.095, 0.152, 0.224, 0.466, 0.675, 0.771, 0.85, 0.914, 0.964, 1.0])
        grid[i] = a[i] + t[:, None] * span[i]
    a0, b0 = _depth_derivative(grid)
    normals = _unit(np.cross(a0, b0) * (-1 if upper else 1))
    normals[:, 0] = _guide(surface, upper)[:, -1]
    normals[:, -1] = plane
    shade = (
        [0.98, 0.93, 0.8, 0.69, 0.59, 0.56, 0.52, 0.52, 0.54, 0.56, 0.58, 0.59, 0.60]
        if upper
        else [1, 0.99, 0.97, 0.95, 0.94, 0.93, 0.92, 0.91, 0.90, 0.91, 0.92, 0.94, 0.96]
    )
    shade = np.tile(shade, (len(grid), 1))
    shade[[0, -1]] = np.linspace(0.97, 0.89, grid.shape[1])
    _strip(mesh, grid, shade, upper, normals)
    return b


def _pad(mesh, top, base):
    # Row ends collapse to one point at either crease. Use one triangle per
    # row interval at those tips, two everywhere else.
    t = np.linspace(0, 1, 25)[None, :, None]
    grid = base[:, None] + (top - base)[:, None] * t
    x, y, z = grid.transpose(2, 0, 1)
    x[:] = -_plane(z, y)
    n = _unit(np.stack([-np.ones_like(z), np.full_like(z, 0.23385), z * 0.000072], 2))
    shade = 1.0 - 0.40 * np.exp(-np.maximum(top[:, 1, None] - y, 0) / 38)
    rows, cols = grid.shape[:2]
    i = np.arange(rows * cols).reshape(rows, cols)[:-1, :-1]
    a = i[:-1].ravel()
    b = i[1:].ravel()
    f = np.vstack((np.c_[a, a + cols, a + cols + 1], np.c_[b, b + cols + 1, b + 1]))
    for k in (0, -1):
        grid[k] = base[k]
        shade[k] = 0.89
    mesh.append((grid.reshape(-1, 3), n.reshape(-1, 3), f, shade.reshape(-1)))


def _hardware(car):
    # The metal lettering arrived on a flat mounting plane. Match the
    # crown across the emblems so that the middle letters stay proud.
    by = {p.name.removeprefix('Civic_'): p for p in car}
    for key in ('Civic', 'TypeR', 'TypeR_Chrome', 'TypeR_Red'):
        part = by['Badge_Rear_' + key]

        def seat(v):
            x, y, z = v.T
            dx = 0.00068 * (abs(z) - 499) ** 2 - 1.09
            return np.c_[x + dx, y, z]

        _deform(part, seat)
    # The camera and release switch clip into the new top of the recess.
    for key in ('Hatch_Garnish', 'Hatch_Camera_Lens'):
        by[key].v[:, 1] += 10.6
    # Seat the inner flange behind the moulding near the glass elbows.
    seal = by['Hatch_Glass_Lower_Bond']
    a = abs(seal.v[:, 2])
    w = step(a, 404, 446) * step(a, 502, 482)
    seal.v[:, 1] -= 2.8 * w
    seal.v[:, 0] -= w * 3.1


def _lamp_caps(car):
    # Local section axes run across and normal to the sloping top of
    # the lens. Recess the black carrier and weatherstrip into the lamp.
    by = {p.name.removeprefix('Civic_'): p for p in car}
    for suffix, sign in [('L', -1), ('R', 1)]:

        def pull(v):
            x, y, z = v.T
            r = (abs(z) - 730) * 0.8 - (y - 996) * 0.6
            height = (y - 996) * 0.8 + (abs(z) - 730) * 0.6
            w = step(height, -42, -5) * step(x, -1910, -1860) * step(x, -1750, -1788)
            offset = 7 * w * step(r, 1, 29) * step(r, 102, 70)
            return np.c_[x, y - 0.8 * offset, z - 0.6 * sign * offset]

        _deform(by['Taillamp_Housing_' + suffix], pull)
        p = by['Taillamp_Quarter_Seal_Return_' + suffix]
        x, y, z = p.v.T
        dist = 11 * step(y, 960, 1010) * step(abs(z), 619, 669)
        y -= 0.8 * dist
        z -= sign * 0.6 * dist
        # The sides turn sharply down along the red guide. Keep that
        # edge while rolling the exposed upper lens in one direction.
        for key in ('Taillamp_Lens_', 'Taillamp_Housing_'):
            p = by[key + suffix]
            x, y, z = p.v.T
            r = (abs(z) - 730) * 0.8 - (y - 996) * 0.6
            directional = 0.8 * p.n[:, 1] + 0.6 * sign * p.n[:, 2]
            w = step(directional, 0.45, 0.83) * step(x, -1932, -1885) * step(y, 927, 964)
            w *= step(r, 102, 72) * step(p.n[:, 1], 0.18, 0.56)
            nx = -0.055 - 0.097 * step(x, -1880, -1680)
            ny = 0.824 - 0.123 * step(r, 13, 87)
            target = _unit(np.c_[nx, ny, sign * np.sqrt(1 - nx * nx - ny * ny)])
            p.n = _unit(p.n + (target - p.n) * w[:, None])


def _surround(car):
    # The strips alongside the rear glass turn outwards under the end
    # fences of the roof spoiler. Blend their crowns without rounding the
    # panel break against the fixed C pillars.
    for p in car:
        if p.name.startswith('Civic_Hatch_Side_Frame_'):
            x, y, z = p.v.T
            w = step(y, 1155, 1245) * step(p.n[:, 1], 0.46, 0.75)
            w *= step(abs(p.n[:, 0]), 0.65, 0.45)
            fair(p, 0.94 * w, 27, 0.42, 120)
            l = step(-x, 1220, 1400)
            a = abs(z) - 555 - 34 * l
            slope = 0.13 + 0.39 * step(a, -22, 40)
            target = _unit(np.c_[-0.16 - 0.17 * l, np.ones(len(x)), np.sign(z) * slope])
            p.n = _unit(p.n + (target - p.n) * (0.88 * w[:, None]))
        elif p.name == 'Civic_Rear_Diffuser_Band':
            # Above the three outlets, use a single rising section on
            # the piano-black insert. Keep the two vertical webs distinct.
            x, y, z = p.v.T
            w = step(abs(z), 254, 209) * step(-x, 2208, 2224) * step(y, 394, 416)
            w *= step(-p.n[:, 0], 0.28, 0.6) * step(p.n[:, 1], -0.1, 0.12)
            grade = 0.06 + 0.68 * step(y, 411, 469)
            target = _unit(np.c_[-np.ones(len(x)), grade, 0.00031 * z])
            p.n = _unit(p.n + (target - p.n) * w[:, None])


def apply(car):
    p = next(p for p in car if p.name == 'Civic_Hatch_Panel')
    edge, hem = _perimeter(p)
    lower = _arc(
        [
            (0, 654.5),
            (130, 655),
            (265, 656),
            (318, 657),
            (350, 660),
            (371, 666),
            (393, 680),
            (414, 703),
            (436, 739),
            (457, 779),
        ]
    )
    upper = _arc(
        [
            (0, 873),
            (141, 872),
            (221, 870),
            (273, 868),
            (302, 865),
            (324, 859),
            (349, 847),
            (397, 817),
            (457, 779),
        ]
    )
    floor_lower = _arc(
        [
            (0, 677),
            (145, 677),
            (281, 677.5),
            (323, 679),
            (349, 682),
            (372, 690),
            (393, 708),
            (412, 736),
            (433, 775),
        ]
    )
    floor_upper = _arc(
        [(0, 843), (137, 842), (234, 841), (286, 839), (317, 834), (354, 819), (396, 796), (433, 775)]
    )
    top = _loft(edge, upper, True)
    base = _loft(edge, lower, False)
    for k in [0, -1]:
        base[k] = top[k]
    mesh = [(*hem, 0.73 * np.ones(len(hem[0])))]
    _badge_panel(mesh, top)
    _strip(mesh, base, 0.98 - 0.045 * np.exp(-np.arange(base.shape[1]) / 2), False, _guide(base, False))
    up = _fold(mesh, top, floor_upper, True)
    low = _fold(mesh, base, floor_lower, False)
    _pad(mesh, up, low)
    offsets = np.cumsum([0] + [len(m[0]) for m in mesh])
    p.v = np.vstack([m[0] for m in mesh])
    p.n = np.vstack([m[1] for m in mesh])
    p.f = np.vstack([m[2] + start for m, start in zip(mesh, offsets)]).astype('i')
    light = np.concatenate([m[3] for m in mesh])
    p.colors = np.repeat(np.rint(255 * light)[:, None], 3, 1).astype('u1')
    p.position_bits = 19
    _hardware(car)
    _lamp_caps(car)
    _surround(car)
    for part in car:
        if part.name in (
            'Civic_Taillamp_Housing_L',
            'Civic_Taillamp_Housing_R',
            'Civic_Badge_Rear_TypeR_Chrome',
        ):
            assert part.uv is None and 'COLOR_0' not in part.prim['attributes']
            part.v, part.n, part.f = _rolled_edges(part.v, part.n, part.f)
        elif part.name == 'Civic_Rear_Diffuser_Band':
            # Strip coincident triangles left by the old rolled band.
            a, b, c = part.v[part.f].transpose(1, 0, 2)
            part.f = part.f[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1.0e-6]
