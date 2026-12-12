"""Front arches, lamp apertures and adjoining painted surfaces.

The fender is a cubic spline fitted in a local projection from above and
outboard. A single trimmed sheet runs from the bonnet all the way to the
rolled arch. The lamp rim is a constraint on this surface, not a decal.
"""
import numpy as np
from scipy.interpolate import BSpline, CubicSpline, RectBivariateSpline
from scipy.sparse import kron, vstack, diags, csr_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from surface import (
    unit,
    vec,
    ease,
    grid_faces,
    split_groups,
    curve,
    triangulate,
    X,
    Y,
    Z,
    SHELL,
    chord,
    normal_uv,
)
from bonnet import side, width, lid_normal

# First four harmonics of the 3D rim fitted to the visible lenses in the
# studio orbit. Phase zero is on the outboard side, pi/2 is on the lower arc.
lens_fit = np.array(
    [
        [1709.65, 690.17, 681.5],
        [-64.01, 127.20, 4.74],
        [152.2, 1.50, -116.36],
        [5.85, -0.33, -2.78],
        [-0.47, 6.52, 5.91],
        [-0.55, -0.52, -0.56],
        [0.32, -0.97, 0.07],
        [-0.22, -0.45, -0.12],
        [-0.34, -0.71, 0.38],
    ]
)
axis = unit(np.cross(lens_fit[2], lens_fit[1]))
theta = np.arange(128) * 2 * np.pi / 128


def lamp(t=theta, r=1.0, d=0.0):
    t, r, d = np.broadcast_arrays(t, r, d)
    return (
        vec(np.ones_like(t), *[fn(k * t) * r**k for k in range(1, 5) for fn in (np.cos, np.sin)])
        @ lens_fit
        + d[..., None] * axis
    )


# Continuous bumper-to-wing reveal from the bonnet corner to the front
# edge of the wheel arch. The smoked side repeater sits on this reveal.
join = curve(
    [
        [2092, 378, 536],
        [2060, 460, 538],
        [2018, 546, 541],
        [1974, 622, 544],
        [1933, 694, 547],
        [1873, 764, 550],
        [1793, 818, 555],
        [1708, 851, 559],
        [1624, 884, 563],
        [1560, 900, 565],
        [1516, 909.4, 565],
    ],
    [0, 0.117, 0.258, 0.375, 0.481, 0.597, 0.707, 0.8, 0.89, 0.954, 1.0],
)


def shoulder_normal(t):
    # The shut line runs across the same compound curvature on both panels.
    T = unit(join(t, 1))
    angle = (
        CubicSpline(
            [0, 0.26, 0.4, 0.59, 0.706, 0.805, 0.92, 1.0],
            [29.0, 32.0, 37.0, 50.0, 64.0, 78.5, 83.0, 84.0],
        )(t)
        * np.pi
        / 180.0
    )
    out = unit(np.cross(T, Z))
    return np.sin(angle)[..., None] * out + np.cos(angle)[..., None] * np.cross(out, T)


def trim_body(car):
    # Clip only the forward stations. Keep all glazing reveals, the original
    # floor at the footwells, the fuel door and its exact cut edge.
    v, n, f, m = car.get(SHELL)
    labels, order = split_groups(v, f)
    main = order[0]
    outer = labels == main
    # Retire the separate overlapping rolled strips on the front arches.
    rolled = [k for k in order if np.sum(labels == k) == 3204 and v[labels == k, 0].min() > 800.0]
    assert len(rolled) == 2
    f = f[~np.isin(labels[f[:, 0]], rolled)]
    distance = v[:, 0] - chord
    z = v[:, 2]
    dz = (694.6 - 343) / np.sqrt(1.0 - ((chord - 1228.5) / 414.0) ** 2)
    cut = (
        1228.5
        - 414.0 * np.sqrt(1.0 - np.clip((z - 343) / dz, 0.0, 1.0) ** 2)
        - 9.0 * ease(z, 343.0, 130.0)
    )
    flank = outer & (np.abs(v[:, 1]) > 799) & (v[:, 0] > 718) & (z < 695.0)
    distance = np.where(flank, np.maximum(distance, v[:, 0] - cut), distance)
    # The original shell also has a pair of flanges inside the front wheel
    # wells. Trim them to the new liners so no painted return crosses the
    # inside of the arch when looking rearward over a front tire.
    returns = [
        k
        for k in order
        if np.sum(labels == k) in (526, 412)
        and v[labels == k, 0].min() > 650.0
        and v[labels == k, 0].max() > 2090.0
    ]
    assert len(returns) == 2
    well = np.hypot(v[:, 0] - 1228.5, np.maximum(z - 343.0, 0.0))
    distance = np.where(np.isin(labels, returns), np.maximum(distance, 426.0 - well), distance)
    floor = outer & (v[:, 2] < 290) & (np.abs(v[:, 1]) < 574) & (v[:, 0] < 1670)
    distance = np.where(floor, v[:, 0] - 1585, distance)
    take = distance[f] < 0
    keep = f[take.all(1)]
    triangles = f[take.any(1) & ~take.all(1)]
    pieces = []
    points = []
    normals = []
    for a, b, c in triangles:
        poly = []
        for i, j in [(a, b), (b, c), (c, a)]:
            if distance[i] < 0:
                poly.append(i)
            if (distance[i] < 0) != (distance[j] < 0):
                t = distance[i] / (distance[i] - distance[j])
                p = (1 - t) * v[i] + t * v[j]
                u = unit((1 - t) * n[i] + t * n[j])
                poly.append(len(v) + len(points))
                points.append(p)
                normals.append(u)
        for k in range(1, len(poly) - 1):
            pieces.append([poly[0], poly[k], poly[k + 1]])
    p = np.vstack([v, points])
    N = np.vstack([n, normals])
    F = np.vstack([keep, pieces])
    # Eliminate zero-length edges, including clipped slivers smaller than
    # one position step in the retained body mesh.
    tri = p[F]
    F = F[np.linalg.norm(tri - np.roll(tri, 1, 1), axis=2).min(1) > 0.081]
    used, inv = np.unique(F, return_inverse=True)
    car.use(SHELL)
    car.layer(m, p[used], inv.reshape(-1, 3), N[used])
    # Extract the cross section, keeping separate inner returns out of the fit.
    ee = f[outer[f[:, 0]]][:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    a, b = ee[(distance[ee[:, 0]] < 0) & (distance[ee[:, 1]] >= 0) & (v[ee[:, 0], 1] > 770)].T
    t = distance[a, None] / (distance[a, None] - distance[b, None])
    p = (1 - t) * v[a] + t * v[b]
    front = (p[:, 0] > chord - 0.5) & (p[:, 2] >= 694.0)
    arc = ~front & (p[:, 0] > 770) & (p[:, 2] > 133.0)
    q = p[arc]
    car.rear_arc = q[q[:, 2].argsort()]
    # The upper cut continues inboard to the hinge-side edge of the hood.
    a, b = ee[
        (distance[ee[:, 0]] < 0)
        & (distance[ee[:, 1]] >= 0)
        & (v[ee[:, 0], 1] > 0)
        & (v[ee[:, 0], 2] > 680)
    ].T
    t = distance[a, None] / (distance[a, None] - distance[b, None])
    p = (1 - t) * v[a] + t * v[b]
    N = unit((1 - t) * n[a] + t * n[b])
    k = np.argsort(p[:, 1] - p[:, 2] * 0.74)
    k = k[(p[k, 0] >= chord - 0.5) & (p[k, 2] >= 694.0)]
    return p[k], N[k]


class Fairing:
    """Penalize uneven curvature between measured sections.

    Tensor-product cubics are regularized in both directions. The three
    orthogonal projections include the cut, the wing crown, the arch and
    the bumper return without a fold at a vertical tangent.
    """

    @staticmethod
    def uv(p):
        return p[..., :2] - (p[..., 2:3] - 700.0) * [0.52, 0.74]

    def __init__(self, stations, spacing=61.0):
        p = np.vstack([a for a, k in stations])
        weights = np.concatenate([np.broadcast_to(k, len(a)) for a, k in stations])
        uv = self.uv(p)
        starts = uv.min(0) - 105
        ends = uv.max(0) + 105
        tx, ty = [
            np.arange(l - 3 * spacing, h + 4 * spacing, spacing) for l, h in zip(starts, ends)
        ]
        A, B = [BSpline.design_matrix(u, t, 3) for u, t in zip(uv.T, (tx, ty))]
        n, m = A.shape[1], B.shape[1]
        r = np.arange(len(p))[:, None, None]
        i = A.indices.reshape(-1, 4, 1) * m + B.indices.reshape(-1, 1, 4)
        w = A.data.reshape(-1, 4, 1) * B.data.reshape(-1, 1, 4)
        W = csr_matrix(
            (
                (w * weights[:, None, None]).ravel(),
                (np.broadcast_to(r, w.shape).ravel(), i.ravel()),
            ),
            shape=(len(p), n * m),
        )
        rhs = W.T @ ((p[:, 2] - 700.0) * weights)

        def diff(n, k):
            c = [(1,), (-1, 1), (1, -2, 1), (-1, 3, -3, 1)][k]
            return diags(c, np.arange(k + 1), shape=(n - k, n))

        terms = [W]
        for k, scale in [(2, 0.35), (3, 1.12)]:
            for j in range(k + 1):
                terms.append(
                    scale * (1 if j in (0, k) else k ** 0.5) * kron(diff(n, j), diff(m, k - j))
                )
        R = vstack(terms, format="csr")
        c = spsolve(R.T @ R, rhs)
        self.spline = RectBivariateSpline._from_tck((tx, ty, c, 3, 3))

    def point(self, u, v):
        dz = self.spline.ev(u, v)
        return vec(u + 0.52 * dz, v + 0.74 * dz, 700 + dz)

    def evaluate(self, q):
        s, t = q.T
        return self.point(s, t), normal_uv(self.point, s, t)


def arc_height(x, front, rear, zt):
    # Elliptical sections meet with horizontal tangents over the axle.
    radius = np.where(x < 1228.5, chord - 1228.5, front[0] - 1228.5)
    dz = zt - 343.0
    rx = abs(radius) / np.sqrt(1.0 - ((np.where(x < 1228.5, rear, front[1]) - 343.0) / dz) ** 2)
    return 343.0 + dz * np.sqrt(np.maximum(0.001, 1.0 - ((x - 1228.5) / rx) ** 2))


def arch_top(x):
    y = CubicSpline(
        [1040, 1110, 1228, 1330, 1430, 1510, 1560], [910.232, 917, 920, 919, 915, 906, 900]
    )(x)
    return vec(x, y, arc_height(x, (1560.0, 565.0), 697.9243, 740.0))


def arch_bottom(x):
    y = CubicSpline([1040, 1090, 1228, 1360, 1460, 1516], [915.9, 921.8, 925, 923, 917, 909.4])(x)
    return vec(x, y, arc_height(x, (1516.0, 565.0), 656.65, 704.0))


def wing_edge(x):
    return side(x) + vec(0, 3.8, -0.4)


def back_curve(p, N):
    # The splice is inboard of the rolled arch. Preserve a little overlap
    # with the return on the last station of the retained skin.
    u = p[:, 1] - 0.74 * (p[:, 2] - 700.0)
    a = arch_top(np.array(chord))
    end = a[1] - 0.74 * (a[2] - 700)
    s = np.r_[u[u < end - 0.3], end]
    r = np.array([np.interp(s, u, t) for t in p.T]).T
    n = unit(np.array([np.interp(s, u, t) for t in N.T]).T)
    r[0] = wing_edge(chord)
    r[-1] = a
    return r, n


def clear_wing(p, N):
    back, normal = back_curve(p, N)
    side_line = wing_edge(np.linspace(chord, 2088.0, 150))
    # Keep the seam at the front of the fender just clear of the bonnet.
    panel = join(np.linspace(0, 0.954, 125))
    wheel = arch_top(np.linspace(1040, 1560, 100))
    rim = lamp(r=1.054, d=0.4)
    B = np.vstack([side_line, panel, wheel[-2:0:-1], back[::-1][:-1]])
    notes = np.array(
        [
            [1130, 702, 841],
            [1130, 800, 807],
            [1130, 865, 773],
            [1240, 686, 841],
            [1240, 772, 818],
            [1240, 852, 780],
            [1240, 896, 755],
            [1350, 673, 837],
            [1350, 745, 822],
            [1350, 835, 785],
            [1350, 891, 748],
            [1460, 658, 825],
            [1460, 716, 817],
            [1460, 805, 784],
            [1460, 873, 725],
            [1560, 623, 799],
            [1560, 817, 738],
            [1560, 860, 690],
            [1560, 891, 621],
            [1640, 563, 759],
            [1640, 848, 656],
            [1640, 877, 605],
            [1720, 535, 717],
            [1720, 841, 589],
            [1800, 518, 686],
            [1800, 794, 564],
            [1900, 491, 628],
            [1900, 645, 559],
            [1990, 440, 582],
        ],
        float,
    )
    # A shallow recess runs around the outer lens bead. The light opening
    # is cut in projection and rolled under the gasket in a separate band.
    tangent = unit(X - normal * normal[:, 0:1])
    t = np.linspace(0, 0.954, len(panel))
    h = unit(np.cross(shoulder_normal(t), join(t, 1)))
    controls = [
        (back, 2.8),
        (back + tangent * 22.0, 1.1),
        (side_line, 3.5),
        (panel, 3.5),
        (panel + h * 20.0, 1.2),
        (wheel, 2.8),
        (rim, 2.5),
        (notes, 1.1),
    ]
    # Keep the transition from the bonnet into the rolled fender smooth
    # while allowing the wing to rise to its own peak over the wheel.
    x = side_line[:, 0]
    slope = CubicSpline(
        [1040.0, 1140.0, 1260.0, 1400.0, 1525.0, 1610.0, 1710.0, 1800.0, 1940.0, 2088.0],
        [-0.113, -0.035, 0.035, 0.086, 0.117, 0.123, 0.052, -0.066, -0.166, -0.168],
    )(x)
    controls.append((side_line + vec(0.0, 19.0, slope * 19.0), 1.18))
    # From the door towards the lamp, the upper shoulder descends
    # steadily even as the wheel arch flares out beneath it.
    track = CubicSpline(
        [1040.0, 1120.0, 1220.0, 1320.0, 1410.0, 1500.0, 1570.0],
        [
            [795.0, 810.0],
            [795.0, 807.0],
            [792.0, 805.0],
            [785.0, 803.0],
            [772.0, 800.0],
            [756.0, 791.0],
            [733.0, 779.0],
        ],
    )
    u = np.linspace(1050.0, 1570.0, 54)
    controls.append((np.c_[u, track(u)], 0.8))
    patch = Fairing(controls)
    uv = patch.uv(B)
    # Resolve the changing crossfall in the first few centimeters outside
    # the shut line. Leave clearance at the lamp recess and bumper return.
    xx, dy = np.meshgrid(np.arange(1090.0, 2010.0, 6.0), np.arange(4.0, 66.0, 3.0))
    strip = wing_edge(xx.ravel()) + dy.reshape(-1, 1) * Y
    q, f, rings = triangulate(uv, [patch.uv(rim)], 6.6, [patch.uv(strip)])
    points, n = patch.evaluate(q)
    # Taper the boundary residuals over a few stations, instead of creating
    # a sliver of free space between the skin and the arch or shut line.
    p = patch.uv(B)
    dist, idx = cKDTree(p).query(q, k=4)
    w = 1 / (0.003 + dist**2)
    offsets = B - patch.point(*p.T)
    points += ease(dist[:, 0], 48, 0)[:, None] * np.einsum(
        "ij,ijk->ik", w / w.sum(1, keepdims=True), offsets[idx]
    )
    # Carry the lid tangent through the edge of the wing. A cubic section
    # meets the main fender with zero change in position and slope before
    # it reaches either the optical opening or the wheel-arch crown.
    uv_side = patch.uv(side_line)
    _, raw = patch.evaluate(uv_side)
    target = lid_normal(x, width(x))
    adjust = CubicSpline(x, raw[:, 1] / raw[:, 2] - target[:, 1] / target[:, 2])

    def relief(x, y):
        d = y - width(x) - 3.8
        fade = ease(x, 1050.0, 1210.0) * ease(x, 2038.0, 1960.0)
        return d * adjust(x) * fade * np.clip(1.0 - d / 68.0, 0.0, 1.001) ** 2

    x, y = points[:, :2].T
    dz = relief(x, y)
    dx = (relief(x + 0.01, y) - relief(x - 0.01, y)) / 0.02
    dy = (relief(x, y + 0.01) - relief(x, y - 0.01)) / 0.02
    points[:, 2] += dz
    n = unit(n - n[:, 2:] * vec(dx, dy, 0.0))
    # Match the tangent planes of the retained skin at the cut, and
    # carry the fender's curvature over the narrow bumper shut line.
    end = patch.uv(back)[:, 1]
    normal_at_cut = np.stack([np.interp(q[:, 1], end, t) for t in normal.T], axis=-1)
    w = ease(points[:, 0], chord + 134, chord + 2)[:, None]
    n = unit(n * (1 - w) + normal_at_cut * w)
    dist, idx = cKDTree(patch.uv(panel)).query(q, k=3)
    w = 1 / (0.2 + dist**2)
    t0 = np.sum(t[idx] * w, axis=1) / w.sum(1)
    w = ease(dist[:, 0], 50.0, 0.5)[:, None]
    n = unit(n * (1 - w) + shoulder_normal(t0) * w)
    return points, n, f, rings


def arch(car):
    # One rolled lip from the rocker all the way to the side marker. Pair
    # stations by angle so the flange retains its width over the whole arc.
    t = np.linspace(0, 1, 100)
    edge = arch_top(chord + 520 * t)
    rolled = arch_bottom(chord + 476 * t)
    q = car.rear_arc
    x, y, z = q.T
    dz = np.maximum(z - 343.0, 0.0)
    a = np.arctan2(dz, 1228.5 - x)
    top_angle = np.arctan2(edge[0, 2] - 343.0, 1228.5 - chord)
    ang = a * np.arctan2(rolled[0, 2] - 343.0, 1228.5 - chord) / top_angle
    radius = (1228.5 - chord) / np.sqrt(1.0 - ((rolled[0, 2] - 343.0) / 361.0) ** 2)
    xr = 1228.5 - radius * np.cos(ang) - 10.8 * ease(z, 343.0, 130.0)
    zr = np.minimum(z, 343.0) + 361.0 * np.sin(ang)
    yr = CubicSpline(
        [130, 165, 204, 258, 345, 430, 503, 554, 608, 657],
        [865.0, 877.0, 876.0, 876.0, 882.0, 889.0, 897.0, 903.0, 910.0, 915.95],
    )(zr)
    rolled = np.vstack([vec(xr, yr, zr), rolled])
    edge = np.vstack([q, edge])
    radial = unit((rolled - [1228.5, 0, 343]) * [1, 0, 1])
    radial[rolled[:, 2] < 343] = -X
    rows = []
    for k, bump in [(0, 0), (0.05, 0.4), (0.16, 1.1), (0.65, 1.2), (0.93, 0.65), (1.0, 0)]:
        rows.append((1 - k) * edge + k * rolled + bump * Y)
    for a, b in [(1.4, -1.0), (2.0, -3.7), (1.6, -7.2)]:
        rows.append(rolled - a * radial + b * Y)
    v = np.array(rows)
    from surface import normals

    f = grid_faces(*v.shape[:2])
    n = normals(v.reshape(-1, 3), f).reshape(v.shape)
    # The retained skin has an irregular cut. Smooth only in the circumferential
    # direction and retain the tight radii across the thickness of the lip.
    w = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(rolled, axis=0), axis=-1))]
    H = np.exp(-0.5 * ((w[:, None] - w[None, :]) / 10.5) ** 2)
    n = unit(H @ n)
    car.layer(car.paint, v, f, n, mirror=True)
    car.grid(
        car.seal, [v[-1], rolled - radial - 15.0 * Y, rolled - 6.0 * radial - 27.0 * Y], mirror=True
    )
    car.arch = rolled
    car.grid(
        car.paint, [v[:, 0], v[:, 0] + X * 0.2 - 3 * Z, v[:, 0] - 6 * X - 3.3 * Z], mirror=True
    )


def wing(car):
    p, N = trim_body(car)
    v, n, f, rings = clear_wing(p, N)
    car.use("GT3_Body_Shell_Forward_Fenders")
    car.layer(car.paint, v, f, n, mirror=True)
    # Back the joint with a painted return to cover sub-pixel differences
    # in the compression grids of the two independently named parts.
    b, Nb = back_curve(p, N)
    car.grid(
        car.paint, [b - X * 1.0 - 0.55 * Nb, b - 0.16 * Nb, b + X * 1.0 - 0.55 * Nb], mirror=True
    )
    k = len(rings[0])
    R = v[k : k + len(rings[1])]
    a0 = lamp(r=1.054, d=0.4)
    a1 = lamp(r=1.017, d=-0.2)
    a2 = lamp(r=1.009, d=-4.5)
    assert len(R) == len(a0)
    car.grid(car.paint, [R, 0.62 * R + 0.38 * a1, a1, a2, a2 - 11 * axis], loop=True, mirror=True)
    arch(car)
    # The flange and its black rubber seal are visible with the lid up.
    x = np.linspace(chord, 2088, 150)
    p = wing_edge(x)
    car.grid(
        car.paint,
        [
            p,
            p - 0.65 * Y - 0.38 * Z,
            p - 1.2 * Y - 1.8 * Z,
            p - 1.15 * Y - 7 * Z,
            p + 1.6 * Y - 20 * Z,
        ],
        mirror=True,
    )
    car.grid(
        car.black,
        [p + Y - 18 * Z, p - 3 * Y - 17 * Z, p - 19 * Y - 23 * Z, p - 18 * Y - 58 * Z],
        mirror=True,
    )
    c = join(np.linspace(0, 0.954, 125))
    car.grid(
        car.paint,
        [c, c + 0.4 * X - 0.5 * Z, c + 0.45 * X - 1.6 * Z, c - 3 * X - 6 * Z],
        mirror=True,
    )


def lamps(car):
    # Keep the separate lamp objects for selection, x-ray and picking. Both
    # convex covers, optical buckets and gaskets share one oblique footprint.
    def strip(name, section, closed=False):
        car.use("GT3_Headlight_" + name)
        mat = car.get(car.name)[3]
        rows = [lamp(r=r, d=d) for r, d in section]
        if closed:
            rows.append(rows[0])
        car.grid(mat, rows, loop=True, mirror=True)

    strip(
        "Headlight_OuterG",
        [(1.017, -8), (1.016, -0.9), (1.012, 0.15), (1.004, 0.6), (0.98, 0.5), (0.967, -8)],
        True,
    )
    strip(
        "Headlight_DarkCh",
        [(0.971, -4), (0.962, -1.6), (0.951, -1.6), (0.945, -2.3), (0.947, -6)],
        True,
    )
    strip(
        "Headlight_Black_",
        [
            (0.14, -106),
            (0.53, -104),
            (0.81, -81),
            (0.946, -43),
            (0.98, -14),
            (0.984, -1.8),
            (0.973, -0.6),
            (0.948, -2.2),
            (0.915, -8.5),
            (0.873, -18),
            (0.808, -32),
            (0.722, -47),
            (0.63, -58),
            (0.46, -68),
            (0.24, -72),
            (0.14, -72.6),
        ],
        False,
    )
    k = np.arange(len(theta))
    car.layer(
        car.mats["Headlight_Black_Bowl"],
        np.vstack([lamp(r=0.14, d=-72.6), lamp(0, 0.0, -72.9)]),
        np.c_[k, np.full(len(k), len(k)), np.roll(k, -1)],
        mirror=True,
    )
    bowl = car.g["materials"][car.mats["Headlight_Black_Bowl"]]
    bowl["extensions"]["KHR_materials_clearcoat"].update(
        clearcoatFactor=0.08, clearcoatRoughnessFactor=0.31
    )
    bowl["pbrMetallicRoughness"].update(
        baseColorFactor=[0.043, 0.046, 0.054, 1], metallicFactor=0.15, roughnessFactor=0.55
    )
    strip(
        "Headlight_Gunmet",
        [(0.855, -21), (0.844, -20), (0.831, -22), (0.826, -25), (0.827, -29)],
        True,
    )
    # A thin polished lip picks out the edge of the inner reflector.
    bead = car.coat("Headlight_Reflector_Rim", [0.42, 0.45, 0.48], 0.61, 0.21)
    car.grid(
        bead,
        [
            lamp(r=r, d=d)
            for r, d in [
                (0.855, -21.0),
                (0.853, -19.5),
                (0.846, -19.2),
                (0.840, -19.7),
                (0.838, -21.0),
            ]
        ],
        loop=True,
        mirror=True,
    )
    # Small annular shoulders around the reflector. These also catch the
    # overhead lights when the lamp is viewed almost edge-on.
    car.grid(
        car.mats["Headlight_DarkChrome"],
        [
            lamp(r=r, d=d)
            for r, d in [(0.926, -6.9), (0.921, -6.5), (0.917, -6.1), (0.912, -7.2), (0.907, -11.1)]
        ],
        loop=True,
        mirror=True,
    )
    # Rounded glass section. Interpolating each Fourier harmonic separately
    # makes the tangent continuous through the optical center.
    car.use("GT3_Headlight_Lens_Headlight_Clear_")
    mat = car.get(car.name)[3]
    R = np.r_[np.linspace(0.019, 0.932, 25), 0.965, 0.977, 0.986, 0.990]
    pts = lamp(theta[None, :], R[:, None], 33.2 * (1.0 - R[:, None] ** 2) + 1.2)
    smooth = unit(np.cross(np.roll(pts, -1, 1) - np.roll(pts, 1, 1), np.gradient(pts, axis=0)))
    f = grid_faces(*pts.shape[:2], True)
    p = pts.reshape(-1, 3)
    i = np.arange(len(theta))
    center = lamp(0, 0.0, 34.4)
    F = np.r_[f, np.stack([i, np.full_like(i, len(p)), np.roll(i, -1)], 1)]
    car.layer(mat, np.vstack([p, center]), F, np.vstack([smooth.reshape(-1, 3), axis]), mirror=True)
    car.grid(
        mat,
        [pts[-1], lamp(r=0.991, d=0.75), lamp(r=0.988, d=-1), lamp(r=0.98, d=-2.6)],
        loop=True,
        mirror=True,
    )
    drl(car)
    projector(car)


def wings(car):
    wing(car)
    lamps(car)
    side_marker(car)


def side_marker(car):
    # The repeater follows the horizontal reveal below the headlight.
    # Its sloped rear end lies flush with the rolled wheel-arch flange.
    car.use("GT3_SideMarker_Rear_Graphite")
    cover = car.coat("SideMarker_Smoke", [0.068, 0.076, 0.085], 0.32, 0.29)
    light = car.coat("SideMarker_Prism", [0.41, 0.45, 0.48], 0.32, 0.18)
    line = join(np.linspace(0.75, 1, 62))[::-1]
    outer = CubicSpline(line[:, 0], line[:, 1:])

    def lens(u, t, height):
        x0 = 1517.3 - 33.8 * t
        x1 = 1711.0 - 20 * t - 28 * t**2.5
        x = x0 + (x1 - x0) * u
        y, z = np.moveaxis(outer(x), -1, 0)
        z = z + (37.4 - 5.3 * u - 3.1 * u**6) * t
        y += 2.55 - (4.55 + 1.9 * u) * t - 3.4 * ease(x, 1525, 1480)
        return vec(x, y + height, z)

    u, v = np.meshgrid(np.linspace(0, 1, 47), np.linspace(0, 1, 12))
    p = lens(u, v, 0)
    car.grid(car.seal, p, flip=True, mirror=True)
    P = np.vstack([p[0, :-1], p[:-1, -1], p[-1, :0:-1], p[:0:-1, 0]])
    car.grid(car.seal, [P, P - Y * 1.6, P - Y * 7.5], loop=True, mirror=True)
    profile = [
        (0.066, 0.2),
        (0.094, 1.05),
        (0.19, 1.54),
        (0.43, 1.83),
        (0.78, 1.38),
        (0.89, 0.76),
        (0.924, 0.15),
    ]
    u = np.linspace(0.017, 0.966, 41)
    car.grid(cover, [lens(u, t, h) for t, h in profile], flip=True, mirror=True)
    # Rib in the smoked panel tapers toward the nose.
    u = np.linspace(0.065, 0.806, 31)
    car.grid(
        light,
        [
            lens(u, 0.53 + w * (1.0 - ease(u, 0.07, 0.87) * 0.98), h)
            for w, h in [(-0.119, 1.92), (-0.088, 2.38), (0.031, 2.55), (0.085, 2.28), (0.10, 1.87)]
        ],
        flip=True,
        mirror=True,
    )
    car.grid(
        car.seal,
        [lens(u, 0.23, 0.7), lens(u, 0.27, 1.93), lens(u, 0.30, 0.8)],
        flip=True,
        mirror=True,
    )


def drl(car):
    # A thin arced light pipe links the two short, wider emitters on each
    # side of the projector. Auxiliary fins stack behind the four ends.
    name = "GT3_Headlight_DRL_Headlight_DRL_Cr"
    mat = car.get(name)[3]
    car.use(name)
    for sign in (-1, 1):

        def ribbon(t, depth):
            k = 1 - np.sqrt(1.0 - 0.75 * t * t)
            p = vec(
                1705.0 - 66.3 * t - 5.3 * sign - (21.0 + 8.0 * sign) * k,
                688.8 + sign * (80.5 - 77.0 * k) + 1.3 * k,
                680.0 + 62.1 * t + 0.74 * sign + 13.0 * k,
            )
            p += vec(-depth, -0.112 * depth, 0.129 * depth)
            return p

        def emit(t, r, depth):
            p = ribbon(t, depth)
            tangent = unit(np.gradient(p, axis=0))
            right = unit(np.cross(tangent, X))
            out = np.cross(right, tangent)
            a = theta[::10, None]
            section = (
                right[None, :, :] * np.cos(a)[:, :, None] + out[None, :, :] * np.sin(a)[:, :, None]
            )
            q = p[:, None] + r[:, None, None] * section.transpose(1, 0, 2)
            car.grid(mat, q, loop=True, flip=True, mirror=True)

        s = np.linspace(-0.994, 0.994, 101)
        r = (1.97 + 3.32 * ease(abs(s), 0.60, 0.76)) * (1.0 - 0.95 * ease(abs(s), 0.89, 0.995))
        emit(s, r, 0.0)
        # From head on these narrow emitters align behind the main blade.
        # From an angle their spacing is visible through the cover.
        for end in (-1.0, 1.0):
            for depth in (12.0, 22.0):
                s = np.linspace(0.688, 0.965, 17)
                r = 1.52 * (0.098 + 0.902 * ease(s, 0.688, 0.744) * ease(s, 0.966, 0.917))
                emit(s * end, r, depth)


def projector(car):
    # The projector has a compact chamfered aperture facing forward. Place
    # its rear housing along X so the lower visor stays clear of the lens.
    a = theta[::2]
    base = np.array([1690.8, 689.2, 682.4])
    y = 37.6 * np.cos(a)
    z = 26.5 * np.sin(a)
    scale = (abs(y / 37.6) ** 2.64 + abs(z / 26.5) ** 2.64) ** (-1 / 2.64)

    def bezel(x, r):
        return base + vec(x, r * y * scale, r * z * scale)

    def sweep(part, spec, closed=True):
        name = "GT3_Headlight_" + part
        m = car.get(name)[3]
        car.use(name)
        rows = [bezel(*item) for item in spec]
        if closed:
            rows.append(rows[0])
        car.grid(m, rows, loop=True, mirror=True)

    sweep(
        "Headlight_Gunmet",
        [
            (-77.0, 1.29),
            (-58, 1.31),
            (-39, 1.19),
            (-23, 1.13),
            (-11.0, 1.09),
            (-3.0, 1.09),
            (0.65, 1.0),
            (-8, 0.93),
            (-59.0, 0.74),
        ],
    )
    sweep(
        "Headlight_Smoked",
        [(-9.0, 1.02), (0.9, 1.025), (2.3, 0.99), (2.6, 0.956), (1.2, 0.931), (-4, 0.913)],
    )
    sweep(
        "Matrix_Projector",
        [
            (-16.0, 0.91),
            (-0.7, 0.934),
            (1.3, 0.894),
            (3.4, 0.74),
            (5.4, 0.52),
            (6.9, 0.26),
            (7.3, 0.02),
        ],
        False,
    )
    k = np.arange(len(a))
    car.layer(
        car.mats["Matrix_Projector"],
        np.vstack([bezel(7.3, 0.02), base + 7.3 * X]),
        np.c_[k, np.roll(k, -1), np.full(len(k), len(k))],
        mirror=True,
    )
    # Curved optical facets inside the projector surround. They sit slightly
    # proud of the central lens and remain visible at grazing angles.
    metal = car.mats["Headlight_SmokedChrome"]
    for off in (0.70, -0.70, 2.44, -2.44):
        t = np.linspace(off - 0.215, off + 0.215, 16)
        radius = (abs(np.cos(t)) ** 2.64 + abs(np.sin(t)) ** 2.64) ** (-1 / 2.64)
        fan = vec(0.0, radius * 37.6 * np.cos(t), radius * 26.5 * np.sin(t))
        car.grid(
            metal,
            [
                base + fan * r + X * x
                for r, x in [(0.85, 1.0), (0.815, 3.8), (0.709, 5.25), (0.67, 4.35), (0.63, 3.4)]
            ],
            mirror=True,
        )
    face = car.g["materials"][car.mats["Matrix_Projector"]]
    face["pbrMetallicRoughness"].update(
        baseColorFactor=[0.068, 0.081, 0.099, 1], roughnessFactor=0.16
    )
    # Very narrow secondary glint from the bezel inside the projector.
    car.grid(
        car.mats["Headlight_DarkChrome"],
        [
            bezel(x, r)
            for x, r in [(2.1, 0.81), (3.1, 0.793), (3.65, 0.78), (3.33, 0.761), (2.92, 0.74)]
        ],
        loop=True,
        mirror=True,
    )
