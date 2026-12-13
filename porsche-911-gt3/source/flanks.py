"""Fair the 992.2 GT3 sides and fit the movable doors to the studio views.

World coordinates in millimetres. X forward, Y left, Z up.
"""
from copy import copy
from functools import lru_cache
import runpy

import DracoPy
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

from surface import (
    DETAIL,
    unit,
    vec,
    ease,
    grid_faces,
    split_groups,
    curve,
    triangulate,
    normals,
    X,
    Y,
    Z,
)
from tail_curves import clip
from flanks_profile import N, U, O, chart, depth, surface, normal, at_z, step, fold, side
import wings
import flanks_glass
import flanks_mirrors

__all__ = ["build", "shell", "side"]

FENDERS = "GT3_Body_Shell_Forward_Fenders"
M = np.array([1.0, -1.0, 1.0])


def _line(controls, spacing):
    fit = curve(controls)
    t = np.linspace(0.0, 1.0, 1001)
    w = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(fit(t), axis=0), axis=-1))]
    return fit(np.interp(np.linspace(0.0, w[-1], 1 + int(w[-1] / spacing)), w, t))


def _skin(q):
    return surface(*q.T), normal(*q.T)


def _datum(points):
    """Right-hand offset along the tangent plane of the skin."""
    p, n = _skin(points)
    outward = unit(np.cross(n, np.gradient(p, axis=0)))
    return vec(outward[:, 0], outward @ U)


@lru_cache(maxsize=1)
def _seam():
    # The edge of the aperture fitted in the side, front and rear obliques.
    # Work in the oblique projection at each end where Z turns nearly flat.
    guides = np.array(
        [
            [-568, 831],
            [-582, 794],
            [-586.7, 754],
            [-585.7, 717],
            [-579, 682],
            [-566, 642],
            [-548, 599],
            [-523, 540],
            [-497, 485],
            [-467, 435],
            [-428, 384],
            [-392, 347],
            [-354, 317],
            [-302, 291],
            [-245, 275],
            [-174, 265],
            [-95, 258],
            [25, 252.9],
            [170, 248],
            [332, 243.5],
            [492, 239.7],
            [608, 237.0],
            [664, 235.6],
        ]
    )
    aft = chart(at_z(*guides.T))
    aft = _line(np.vstack([[-537.9, 146.5], [-546.0, 122.0], [-557.0, 97.0], aft]), 5.9)
    guides = np.array(
        [
            [658, 792.5],
            [677, 755],
            [692.5, 708],
            [700, 667],
            [703, 619],
            [703, 574],
            [701, 518],
            [697, 450],
            [691, 386],
            [683, 319],
            [674, 258],
            [672, 242],
        ]
    )
    front = chart(at_z(*guides.T))
    front = _line(np.vstack([[606.5, 121.5], [625.0, 99.0], [642.0, 74.0], front]), 5.9)
    corner = chart(
        at_z(*np.array([[667.1, 235.5], [669.4, 235.9], [670.8, 237.2], [671.6, 239.1]]).T)
    )
    return np.vstack([aft, corner, front[::-1]])


def _jamb(width):
    line = _seam()
    return line + width * _datum(line)


def _cap():
    q = _jamb(-2.05)
    a = np.array(
        [
            [-460, 142],
            [-360, 138],
            [-190, 133],
            [0, 128.8],
            [200, 124.5],
            [410, 119.4],
            [534, 116.8],
            [576, 118.6],
        ]
    )
    return _line(np.vstack([q[0], a, q[-1]]), 7.5)


def _fuel():
    t = np.linspace(0.0, 2 * np.pi, 120, endpoint=False)
    return vec(910 + 104 * np.cos(t), -6 + 69 * np.sin(t) - 8 * np.cos(t))


@lru_cache(maxsize=1)
def _arc():
    """Common arc joining the rolled wheel opening and the pressed wing."""
    first = wings.arch_top(np.array(1040.0))
    theta = np.arccos((1228.5 - 1040.0) / 414.0)
    t = np.linspace(0.0, theta, 93)
    z = np.r_[
        np.linspace(145.0, 343.0, 34, endpoint=False),
        343.0 + (first[2] - 343.0) * np.sin(t) / np.sin(theta),
    ]
    x = 1228.5 - 414.0 * np.cos(np.r_[np.zeros(34), t])
    x -= 9.0 * ease(z, 343.0, 130.0)
    x -= 8.0 * step(z, 145.0, 235.0) * step(z, 520.0, 350.0)
    q = chart(at_z(x, z))
    q[:, 1] += (chart(first)[1] - q[-1, 1]) * step(x, 920.0, 1040.0)
    return q


def _borders(v, f, sign):
    edges = f[:, [0, 1, 1, 2, 2, 0]].astype(int).reshape(-1, 2)
    _, idx, c = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True, return_index=True)
    e = edges[idx[c == 1]]
    x, y, z = v.T
    mask = (x >= -680.02) & (y * sign >= 741.98) & (z >= 144.98)
    e = e[mask[e].all(axis=1)]
    if sign < 0:
        e = e[:, ::-1]
    next_id = dict(e)
    paths = []
    for a in set(e[:, 0]) - set(e[:, 1]):
        chain = [a]
        while a in next_id:
            a = next_id.pop(a)
            chain.append(a)
        paths.append(np.asarray(chain))
    if len(paths) == 3:
        one, two, three = sorted(paths, key=len)
        assert np.linalg.norm(v[one[-1]] - v[two[0]]) < 0.02
        paths = [three, np.r_[one[:-1], two]]
    assert len(paths) == 2 and not next_id
    return sorted(paths, key=len, reverse=True)


def _roundoff(v, n, paths, sign):
    """Carry the aperture endpoints into the original glazing and floor."""
    A, B = paths
    seam = _jamb(2.05)
    x, y, z = v.T
    # Match the quarter-panel normals through the sill. Only move points
    # on the waist, where the revised fold changes the width by up to 2.4 mm.
    edge = A[(np.abs(x[A] + 680.0) < 1.0e-5) & (z[A] < 837.0)]
    p = at_z(-680.0, z[edge])
    adjust = z[edge] > 409.0
    v[edge[adjust]] = p[adjust] * [1, sign, 1]
    n[edge] = normal(*chart(p).T) * [1, sign, 1]
    y = y * sign
    top = (x > -680.0) & (x < 1040.02) & (y > 676.0) & (z > 792.0) & (z < 940.0)
    j = np.flatnonzero(top)
    X0, U0 = chart(v[j] * [1, sign, 1]).T
    # Carry the leading seam up to the base of the windscreen, and the
    # other end to the rear corner of the movable door glass.
    dx = (seam[0, 0] - x[A[0]]) * step(X0, -680.0, -572.0) * step(X0, -405.0, -536.0)
    dx += (seam[-1, 0] - x[B[-1]]) * step(X0, 500.0, 605.0) * step(X0, 820.0, 647.0)
    v[j, 0] += dx * step(y[j], 704.0, 741.0) * step(z[j], 898.0, 868.0)
    X0 = v[j, 0]
    U0 += (
        (seam[0, 1] - chart(v[A[0]] * [1, sign, 1])[1])
        * step(X0, -630.0, -540.0)
        * step(X0, -380.0, -525.0)
    )
    p, nn = _skin(np.c_[X0, U0])
    w = (
        step(y[j], 700.0, 742.0)
        * step(z[j], 906.0 - step(X0, 0.0, 540.0) * 28.0, 886.0 - step(X0, 0.0, 540.0) * 30.0)
        * step(X0, -680.0, -624.0)
    )[:, None]
    # Preserve the nearly vertical outer surface of the A pillar. In this
    # area the original stations pass within millimetres of the dashboard.
    # Interpolate just the vertical residual from the relocated cut edge.
    jj = X0 > 505.0
    old = v[B, 2]
    bx = v[B, 0]
    bu = chart(v[B] * [1, sign, 1])[:, 1]
    bz = surface(bx, bu)[:, 2]
    relief = np.interp(X0[jj], bx[::-1], (bz - old)[::-1])
    p[jj] = v[j[jj]] * [1, sign, 1] + relief[:, None] * Z
    v[j] += w * (p * [1, sign, 1] - v[j])
    n[j] = unit(n[j] + w * (nn * [1, sign, 1] - n[j]))
    k = (x > -680.0) & (x < 806.0) & (y > 791.0) & (z <= 145.01)
    yy = at_z(x[k], 145.0)[:, 1]
    v[k, 1] += sign * (yy - y[k]) * step(z[k], 132.0, 145.0) * step(x[k], -680.0, -626.0)
    v[B] = surface(bx, bu) * [1, sign, 1]
    n[B] = normal(bx, bu) * [1, sign, 1]
    for j, q in ((A[0], seam[0]), (A[-1], _arc()[0]), (B[-1], seam[-1])):
        v[j] = surface(*q) * [1, sign, 1]
        n[j] = normal(*q) * [1, sign, 1]


def _fold_upper():
    x = np.arange(-664.0, 666.0, 8.0)
    _, h, width = fold(x)
    return [chart(at_z(x, h + width * t)) for t in [0.71, 0.81, 0.9, 0.95, 1.0, 1.05, 1.14, 1.3]]


def _shoulder(v, n, paths, sign):
    A, B = paths
    flip = np.array([1.0, sign, 1.0])
    a, b = chart(v[A] * flip), chart(v[B] * flip)
    wing = _arc()
    end = np.linspace(wing[-1], b[0], 42)
    contour = np.vstack([a, wing[1:], end[1:-1], b, _jamb(2.05)[-2:0:-1]])
    x = np.arange(-664.0, 739.0, 8.0)
    _, h, _ = fold(x)
    extra = [chart(at_z(x, h + dz)) for dz in [-10.0, -5.0, 0.0, 3.2, 6.0, 10.0, 15.0]]
    extra.extend(_fold_upper())
    q, faces, _ = triangulate(contour, [_fuel()] if sign < 0 else [], 8.2, extra)
    pts, nn = _skin(q)
    d, j = cKDTree(q).query(np.vstack([a, b]))
    assert np.max(d) < 1.0e-6
    keep = np.r_[A, B]
    # Weld the patch back into the retained shell. This leaves just one
    # position and one normal for each sample of the quarter-panel join.
    free = np.ones(len(pts), bool)
    free[j] = False
    ids = np.cumsum(free) - 1 + len(v)
    ids[j] = keep
    faces = ids[faces]
    return (
        np.vstack([v, pts[free] * flip]),
        np.vstack([n, nn[free] * flip]),
        faces[:, ::-1] if sign > 0 else faces,
    )


def shell(v, n, f):
    """Retain the front tub, roof and both rear quarters up to X=-680."""
    labels, order = split_groups(v, f)
    x, y, z = v.T
    d = np.maximum.reduce([-680.0 - x, 145.0 - z, 742.0 - np.abs(y)])
    main = labels[f[:, 0]] == order[0]
    others = clip(v, n, f[~main], d)
    v, n, f = clip(v, n, f[main], d)
    panels = []
    for sign in [1, -1]:
        paths = _borders(v, f, sign)
        _roundoff(v, n, paths, sign)
        v, n, faces = _shoulder(v, n, paths, sign)
        panels.append(faces)
    v, n = flanks_glass.reshape(v, n)
    pts, nn, other_faces = others
    pts, nn = flanks_glass.reshape(pts, nn)
    return _split_skirt(
        np.vstack((v, pts)), np.vstack((n, nn)), np.vstack([f, *panels, other_faces + len(v)])
    )


def _shut_height(x):
    return 235.3 - 0.0376 * (x - 670.0)


def _split_skirt(p, n, f):
    """Continue the lower door reveal to the wheel, through the rolled lip."""
    x, y, z = p.T
    gap = z - _shut_height(x)
    reach = (x > 670.0) & (x < 842.0) & (abs(y) > 805.0) & (abs(gap) < 19.0)
    cut = reach[f].any(axis=1)
    vertices = [p]
    axes = [n]
    faces = [f[~cut]]
    retained = {tuple(p[i]): i for i in np.unique(f[cut])}
    for s in [-1, 1]:
        t = s * gap - 1.85
        v, nn, ff = clip(p, n, f[cut], t)
        # Index the unchanged samples back into the adjoining triangles.
        ids = np.array([retained.get(tuple(pt), -1) for pt in v])
        add = ids < 0
        ids[add] = np.arange(add.sum()) + sum(map(len, vertices))
        faces.append(ids[ff])
        vertices.append(v[add])
        axes.append(nn[add])
    q = np.vstack(vertices)
    m = np.vstack(axes)
    g = np.vstack(faces)
    use, inv = np.unique(g.ravel(), return_inverse=True)
    return q[use], m[use], inv.reshape(-1, 3)


def _shut_return(car, sign):
    x = np.linspace(663.0, 802.0, 53)
    z = _shut_height(x)
    p = at_z(x, z)
    q = p[-1]
    end = np.array([833.2, 876.0, _shut_height(833.2)])
    a = np.array([0.05, 0.16, 0.65, 0.93, 1.0])[:, None]
    shoulder = (1.0 - a) * q + a * end + np.array([0.4, 1.1, 1.2, 0.65, 0])[:, None] * Y
    # The return wraps around the edge into the inner black liner.
    p = np.vstack(
        [p, shoulder, end + 1.4 * X - Y, end + 2.0 * X - 3.7 * Y, end + 1.6 * X - 7.2 * Y]
    )
    N = unit(np.cross(Z, np.gradient(p, axis=0)))
    for s in [-1, 1]:
        lip = p + s * 2.3 * Z
        rows = [
            lip + 0.3 * Z * s - 0.35 * N,
            lip - 0.5 * N - 0.55 * s * Z,
            lip - 2.8 * N - 0.8 * s * Z,
        ]
        _grid(car, car.paint, rows, sign, reverse=s < 0)
    _grid(
        car,
        car.seal,
        [
            p + 3.1 * Z - 3.0 * N,
            p + 1.3 * Z - 1.8 * N,
            p - 1.3 * Z - 1.8 * N,
            p - 3.1 * Z - 3.0 * N,
        ],
        sign,
    )


def _reposition_seal(car, side_name):
    """Clear the lower folded edge of the newly shaped door."""
    key = f"GT3_Door_Latch_{side_name}"
    car.use(key)
    for i in range(len(car.g["meshes"][car.nodes[key]["mesh"]]["primitives"])):
        p, n, f, m = car.get(key, i)
        if m == car.mats["Tire_Rubber"]:
            z = p[:, 2]
            lift = 15.0 * step(z, 410.0, 300.0)
            slope = 150.0 * (step(z + 0.05, 410.0, 300.0) - step(z - 0.05, 410.0, 300.0))
            n = unit(n / vec(1.0, 1.0, 1.0 + slope))
            p = p + lift[:, None] * Z
        car.layer(m, p, f, n)


def _door_card(car, side_name, sign, material):
    """Seat the upholstery inside the door behind its new return and glass.

    Preserve the original four-component tangent, UVs and RGBA16 vertex
    colours on both trim pieces when adjusting the sill and upper edge.
    """
    key = f"GT3_DoorCard_{side_name}_{material}"

    def form(p):
        x, y, z = p.T
        y = y * sign
        cap = material == "Interior_Black_L"
        top = cap * step(z, 805.0, 907.0)
        dx = -24.0 * top * step(x, 437.0, 585.0)
        dy = -9.0 * cap * step(z, 799.0, 887.0) * step(y, 705.0, 741.0)
        dz = -32.0 * top + 28.0 * step(z, 430.0, 334.0) * step(y, 707.0, 741.0) * step(
            x, 699.0, 569.0
        )
        return p + vec(dx, dy * sign, dz)

    _upholstery(car, key, form)


def _upholstery(car, key, form):
    """Move the trim in its local frame while preserving all vertex channels."""
    reader = copy(car)
    reader.part(car.parents[car.lookup[key]], key)
    p, n, f = reader.read(key)
    prim = car.g["meshes"][car.nodes[key]["mesh"]]["primitives"][0]
    ext = prim["extensions"]["KHR_draco_mesh_compression"]
    attrs = {a["unique_id"]: a["data"] for a in reader.decoded.attributes}
    tangent = attrs[ext["attributes"]["TANGENT"]].astype(float)
    color = attrs[ext["attributes"]["COLOR_0"]].astype(np.uint16)

    jac = np.stack([(form(p + 0.05 * a) - form(p - 0.05 * a)) * 10.0 for a in [X, Y, Z]], axis=1)
    assert np.all(np.linalg.det(jac) > 0.0)
    nn = unit(np.linalg.solve(jac, n[..., None])[..., 0])
    t = tangent[:, [0, 2, 1]] * [1.0, -1.0, 1.0]
    t = unit(np.einsum("ni,nij->nj", t, jac))
    tangent[:, :3] = t[:, [0, 2, 1]] * [1.0, 1.0, -1.0]
    # The source headliner has a few collapsed triangles along its seam.
    a, b, c = p[f].transpose(1, 0, 2)
    f = f[np.linalg.norm(np.cross(a - b, a - c), axis=1) > 1.0e-6]
    # Transform the displacement into this mesh's own local coordinate frame.
    blob = DracoPy.encode(
        np.ascontiguousarray(
            reader.decoded.points + (form(p) - p)[:, [0, 2, 1]] * [1.0, 1.0, -1.0] / car.units
        ),
        np.ascontiguousarray(f, dtype=np.uint32),
        normals=np.ascontiguousarray(nn[:, [0, 2, 1]] * [1.0, 1.0, -1.0]),
        tex_coord=np.ascontiguousarray(reader.decoded.tex_coord, dtype=float),
        generic_attributes={3: tangent, 4: color},
        quantization_bits=16,
        tex_coord_quantization_bits=16,
        normal_quantization_bits=11,
        compression_level=7,
    )
    mesh = DracoPy.decode(blob)
    assert len(mesh.faces) == len(f)
    car.g["accessors"][prim["indices"]]["count"] = len(mesh.faces) * 3
    ext["bufferView"] = len(car.g["bufferViews"])
    car.g["bufferViews"].append(dict(buffer=0, byteOffset=len(car.bin), byteLength=len(blob)))
    car.bin.extend(blob + b"\x00" * (-len(blob) % 4))
    ids = {x["attribute_type"]: x["unique_id"] for x in mesh.attributes}
    ext["attributes"] = dict(
        POSITION=ids[0], NORMAL=ids[1], TEXCOORD_0=ids[3], TANGENT=3, COLOR_0=4
    )
    for name, i in prim["attributes"].items():
        acc = car.g["accessors"][i]
        acc["count"] = len(mesh.points)
        if name == "POSITION":
            acc.update(min=mesh.points.min(0).tolist(), max=mesh.points.max(0).tolist())


def _grid(car, mat, rows, sign, loop=False, reverse=False):
    k = np.array([1.0, sign, 1.0])
    car.grid(mat, np.array(rows) * k, loop=loop, flip=(sign < 0) ^ reverse)


def _rim(controls, count):
    t = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(controls, axis=0), axis=-1) ** 0.7)]
    a = CubicSpline(t, controls, bc_type="periodic")(np.linspace(0.0, t[-1], count, endpoint=False))
    return chart(at_z(*a.T))


@lru_cache(maxsize=1)
def _recess():
    """Outer edge of the pressed pocket in the side-profile photo."""
    return _rim(
        [
            [-519, 715],
            [-517, 704],
            [-511, 691.4],
            [-501, 676.8],
            [-489, 666.8],
            [-475.5, 663.2],
            [-451.8, 661.6],
            [-410, 661.1],
            [-391, 661.3],
            [-380, 662.7],
            [-369, 667.2],
            [-353, 676.3],
            [-346, 678.2],
            [-298, 678.2],
            [-291, 679.2],
            [-287.8, 682.5],
            [-287.6, 688.5],
            [-291.7, 694.2],
            [-302, 702.5],
            [-318, 710.9],
            [-340, 717.2],
            [-367, 719.9],
            [-414, 722.3],
            [-486, 724],
            [-507, 723.6],
            [-516, 721.4],
            [-519, 715],
        ],
        192,
    )


def _closed_offset(q):
    return _datum(np.vstack([q[-1], q, q[0]]))[1:-1]


def _pocket(car, sign, q):
    """Press a continuous painted finger well into the original panel."""
    k = np.array([1.0, sign, 1.0])
    out = _closed_offset(q)
    out *= (1.0 + 0.39 * step(_skin(q)[0][:, 2], 688.0, 675.0))[:, None]

    def ring(inset, d):
        p, n = _skin(q - inset * out)
        return p - d * n

    rows = [
        ring(i, h)
        for i, h in [
            (0.0, 0.0),
            (0.62, 0.018),
            (1.22, 0.065),
            (1.7, 0.12),
            (1.98, 0.20),
            (2.19, 0.40),
            (2.36, 0.74),
            (2.55, 1.23),
            (2.7, 1.57),
            (2.9, 1.68),
        ]
    ]
    _grid(car, car.paint, rows, sign, loop=True, reverse=True)
    inside = q - 2.9 * out
    uv, f, rings = triangulate(inside, [], 1.65)
    p, n = _skin(uv)
    x, _, z = p.T
    # Fade into the rolled edge. Oversample the rim to avoid imprinting
    # individual control points into the reflection in this tight return.
    arc = np.linspace(0.0, 1.0, len(rings[0]) + 1)
    curve = CubicSpline(arc, np.vstack([rings[0], rings[0][0]]), bc_type="periodic")
    edge = cKDTree(curve(np.linspace(0.0, 1.0, len(rings[0]) * 20 + 1))).query(uv)[0]
    soft = step(edge, 0.0, 6.0)
    scoop = np.exp(-(((x + 467.0) / 24.0) ** 4))
    floor = 0.5 + 0.5 * np.tanh((z - 683.5 - 0.0034 * (x + 467.0) ** 2) / 7.1)
    depth = 1.68 + soft * (1.17 * scoop * floor + 10.2 * step(z, 686.0, 701.0))
    car.layer(car.paint, (p - depth[:, None] * n) * k, f, flip=sign > 0)


def _handle(car, side_name, sign):
    """Round the lever into its underside as the top tapers toward the nose."""
    k = np.array([1.0, sign, 1.0])
    rim = _rim(
        [
            [-515.6, 713.0],
            [-512.7, 702.5],
            [-506.0, 690.3],
            [-499.7, 686.8],
            [-472, 686.3],
            [-393, 684.6],
            [-333.5, 683.1],
            [-298.0, 682.8],
            [-292.5, 684.8],
            [-292.0, 688.3],
            [-301.6, 698.3],
            [-319.0, 707.9],
            [-345.0, 714.1],
            [-381.0, 716.9],
            [-466.0, 720.4],
            [-502.3, 720.4],
            [-511.7, 719.1],
            [-515.6, 713.0],
        ],
        178,
    )
    uv, f, rings = triangulate(rim, [], 1.8)

    def lever(q):
        p, n = _skin(q)
        x, _, z = p.T
        s = (z - 685.2 + 0.020 * (x + 415.0)) / 35.0
        tilt = 2.62 - 4.75 * step(x, -491.0, -312.0)
        d = (
            1.19
            + 1.51 * 4.0 * s * (1.0 - s)
            + tilt * (s - 0.5)
            - 1.14 * np.exp(-(((1.08 - s) / 0.194) ** 2))
        )
        return p + n * d[:, None]

    car.use("GT3_Door_Handle_" + side_name + "_Lugano_Blue_Q5G")
    face = lever(uv)
    car.layer(car.paint, face * k, f, flip=sign > 0)
    q = rings[0]
    p = face[: len(q)]
    out = _closed_offset(q)
    rows = [
        p,
        lever(q + 0.38 * out) - 0.11 * Y,
        lever(q + 0.64 * out) - 0.45 * Y,
        lever(q + 0.78 * out) - 1.0 * Y,
        lever(q + 0.72 * out) - 1.8 * Y,
        p - 3.45 * Y,
    ]
    _grid(car, car.paint, rows, sign, loop=True)
    car.use("GT3_Door_Handle_" + side_name + "_Black_Duct")
    inside = face - 7.2 * Y
    _grid(car, car.seal, [rows[-1], p - 5.0 * Y, p - 7.2 * Y], sign, loop=True)
    car.layer(car.seal, inside * k, f, flip=sign < 0)


def _belt(car, side_name, sign):
    p, _ = _skin(_cap())
    x = p[:, 0]
    # The window perimeter is retained. Close the narrow gap from its
    # lower edge to the new shoulder with a continuous cap and a rubber lip.
    glass = CubicSpline(
        [-540.0, -393.0, -194.0, 5.0, 190.0, 390.0, 535.0, 575.0, 610.0],
        [
            [730.0, 890.0],
            [741.0, 887.4],
            [748.2, 883.6],
            [751.5, 879.3],
            [752.2, 874.7],
            [753.9, 869.3],
            [748.7, 865.1],
            [745.2, 864.0],
            [736.0, 862.0],
        ],
    )(x)
    center = np.c_[x, glass]
    car.use(f"GT3_GT3_Door_UpperCap_{side_name}_{side_name}_Lugano_Blue_Q5G")
    # Roll the metal up to the underside of the quarter garnish. The glass
    # stops at X=568, before the front end of the door's folded flange.
    transition = step(x, 436.0, 547.0)[:, None]
    leading = CubicSpline(
        [430.0, 481.0, 523.0, 539.0, 547.0, 560.0, 580.0, 600.0, 605.0],
        [
            [747.0, 866.0],
            [744.0, 865.6],
            [742.0, 865.7],
            [741.0, 866.2],
            [740.0, 866.6],
            [738.9, 865.9],
            [737.5, 864.0],
            [736.3, 861.55],
            [735.0, 860.2],
        ],
        bc_type="natural",
    )(np.maximum(430.0, x))
    tip = np.c_[x, leading]
    high = center - 7.0 * Y - 5.0 * Z
    high += (tip - high) * transition
    back = center - 12.0 * Y - 7.0 * Z
    back += (tip - 6.5 * Y - 0.4 * Z - back) * transition
    start = p - 3.1 * Y + 0.65 * Z
    end = high + 1.45 * Y - 0.64 * Z
    rows = []
    for u in (0.0, 0.16, 0.33, 0.5, 0.68, 0.86, 1.0):
        v = 1.0 - u
        arch = p * v**3 + 3.0 * v * v * u * start + 3.0 * v * u * u * end + high * u**3
        original = (
            p - (1.6 * Y - 0.3 * Z) * (u / 0.33)
            if u <= 0.33
            else high + (p - 1.6 * Y + 0.3 * Z - high) * (v / 0.67)
        )
        rows.append(original + (arch - original) * transition)
    rows.extend([back, center - 12.0 * Y - 18.0 * Z])

    def fold_edge(mat, profile):
        # Close the leading face of the folded panel and seal on the open door.
        _grid(car, mat, profile, sign, reverse=True)
        end = np.array(profile)[:, -1]
        i = np.arange(len(end) - 2)
        faces = np.c_[i, i + 1, np.full_like(i, len(end) - 1)]
        car.layer(mat, end * [1.0, sign, 1.0], faces, flip=sign < 0)

    fold_edge(car.paint, rows)
    car.use(f"GT3_GT3_Door_Weatherstrip_{side_name}_{side_name}_Tire_Rubber")
    # Keep the end of the seal inside the lower, leading corner of the glass.
    h = center + 6.6 * Y - 6.2 * Z
    strip = np.array(
        [
            h - 3.0 * Z,
            h + Y,
            h - 0.3 * Y + 3.0 * Z,
            h - 4.0 * Y + 6.5 * Z,
            h - 6.6 * Y + 7.0 * Z,
            h - 10.5 * Y + 6.5 * Z,
            h - 13.0 * Y + 4.0 * Z,
            h - 15.0 * Y - 4.0 * Z,
        ]
    )
    t = step(x, 390.0, 510.0)[:, None]
    end = center + 1.15 * Y - 3.8 * Z
    narrow = np.array(
        [
            end - 5.2 * Z,
            end + 0.6 * Y - 1.5 * Z,
            end + 0.6 * Y + 1.0 * Z,
            end - 0.3 * Y + 3.5 * Z,
            end - 2.4 * Y + 4.3 * Z,
            end - 4.4 * Y + 3.7 * Z,
            end - 6.4 * Y + 1.5 * Z,
            end - 8.5 * Y - 4.7 * Z,
        ]
    )
    strip += (narrow - strip) * t
    strip -= step(x, 485.0, 558.0)[:, None] * (7.6 * Y + 0.2 * Z)
    # Curve the final lip up into the sloped channel under the A pillar.
    lip = step(x, 493.0, 543.0) * (3.25 - 1.6 * step(x, 544.0, 560.0))
    strip += lip[:, None] * (0.42 * Y + Z)
    # The inboard lip seats against the glass behind the garnish.
    gusset = step(x, 485.0, 525.0) * step(x, 555.0, 523.0)
    strip[5:7] += gusset[:, None] * (-7.3 * Y + 11.2 * Z)
    strip = strip[:, x <= 562.0]
    fold_edge(car.mats["Tire_Rubber"], strip)


def _door(car, side_name, sign):
    k = np.array([1.0, sign, 1.0])
    body = _jamb(2.05)
    line = _jamb(-2.05)
    ring = np.vstack([line, _cap()[-2:0:-1]])
    extra = _fold_upper()
    q, faces, rings = triangulate(ring, [_recess()], 8.8, extra)
    pts, nn = _skin(q)
    car.use(f"GT3_Door_Shell_{side_name}_Lugano_Blue_Q5G")
    car.layer(car.paint, pts * k, faces, nn * k, flip=sign > 0)
    _pocket(car, sign, rings[1])

    p, n = _skin(rings[0])
    out = _closed_offset(rings[0])
    h, m = _skin(rings[0] + out * 0.49)
    low = p - 9.0 * n
    inner = low.copy()
    inner[:, 1] = np.minimum(low[:, 1] - 2.0, 738.0)
    inner[:, 0] -= 30.0 * step(inner[:, 0], 540.0, 658.0)
    _grid(car, car.paint, [p, h - 0.22 * m, h - 1.2 * m, p - 4.0 * n, low, inner], sign, True)
    # The back of the folded panel is hidden by the card and the seals.
    q, faces, _ = triangulate(ring, [], 27.0)
    p, n = _skin(q)
    p -= 9.0 * n
    p[:, 1] = np.minimum(p[:, 1] - 2.0, 738.0)
    p[:, 0] -= 30.0 * step(p[:, 0], 540.0, 658.0)
    car.layer(car.paint, p * k, faces, flip=sign < 0)
    _handle(car, side_name, sign)
    _belt(car, side_name, sign)
    _reposition_seal(car, side_name)
    for trim in ("Interior_Black_L", "Cabin_MicroSuede"):
        _door_card(car, side_name, sign, trim)

    car.use(f"GT3_Door_Jamb_Bead_{side_name}")
    p, n = _skin(body)
    t, m = _skin(body - 0.4 * _datum(body))
    inside = p - 7.0 * n
    wall = inside.copy()
    wall[:, 1] = np.minimum(inside[:, 1] - 3.0, 714.0)
    _grid(car, car.paint, [p, t - 0.4 * m, t - 1.3 * m, inside, wall], sign, reverse=True)
    rows = []
    for a in [-4.8, 0.0, 4.8]:
        p, n = _skin(_jamb(a))
        rows.append(p - (2.1 + abs(a) * 0.37) * n)
    _grid(car, car.seal, rows, sign)
    _shut_return(car, sign)


def _fuel_panels(car):
    """Preserve the flap pivot, rolled edge and the well below the new cut."""
    crown = runpy.run_path(str(DETAIL / "porsche-openings/openings.py"))["crown"]

    def move(x, u, d):
        old = crown(x, u)[0]
        return (depth(x, u) - old) * step(d - old, -29.0, -11.0)

    for name in (
        "GT3_Fuel_Fender_Return",
        "GT3_GT3_Fuel_Filler_Well_Tire_Rubber",
        "GT3_Fuel_Flap_Lugano_Blue_Q5G",
        "GT3_Fuel_Flap_Aero_Matte_Black",
    ):
        car.use(name)
        for i in range(len(car.g["meshes"][car.nodes[name]["mesh"]]["primitives"])):
            p, n, f, m = car.get(name, i)
            p, n = p * M, n * M
            x, u = chart(p).T
            d = (p - O) @ N
            a = move(x, u, d)
            ax = 10.0 * (move(x + 0.05, u, d) - move(x - 0.05, u, d))
            au = 10.0 * (move(x, u + 0.05, d) - move(x, u - 0.05, d))
            ad = 10.0 * (move(x, u, d + 0.05) - move(x, u, d - 0.05))
            grad = ax[:, None] * X + au[:, None] * U + ad[:, None] * N
            # Inverse transpose of the local displacement gradient.
            n = unit(n - grad * ((n @ N) / (1.0 + ad))[:, None])
            if name.endswith("Lugano_Blue_Q5G"):
                top = np.abs(d - crown(x, u)[0]) < 0.08
                n[top] = normal(x[top], u[top])
            car.layer(m, (p + a[:, None] * N) * M, f, n * M)


def _blend(x, u):
    return step(x, 1400.0, 1070.0) * step(u, 151.0, 100.0)


def _wing(p, n=None):
    """Blend the old wing towards the fairing without moving the hood seam."""
    x, u = chart(p).T
    target = surface(x, u)
    w = _blend(x, u)[:, None]
    pts = p + w * (target - p)
    if n is None:
        return pts
    # Use derivatives of the displacement to keep the highlights smooth
    # along the whole transition instead of just mixing unit normals.
    wx = (_blend(x + 0.05, u) - _blend(x - 0.05, u)) * 10
    wu = (_blend(x, u + 0.05) - _blend(x, u - 0.05)) * 10
    grad = wx[:, None] * X + wu[:, None] * U
    nhat = normal(x, u)
    blend = (1.0 - w) * n / np.maximum((n @ N)[:, None], 0.2) + w * nhat / np.maximum(
        (nhat @ N)[:, None], 0.2
    )
    nn = unit(blend - grad * ((target - p) @ N)[:, None])
    return pts, nn


def _arch(car):
    # Corresponding stations on the two edges of the front wheel lip.
    # The lower end tucks into the black rocker, with a much straighter
    # return than the old nearly vertical extension to ground.
    pg = _arc()
    rear = surface(*pg.T)
    t = np.linspace(0.0, 1.0, 100)
    front = _wing(wings.arch_top(1040.0 + 520.0 * t))
    inner = wings.arch_bottom(1040.0 + 476.0 * t)
    a = np.arctan2(np.maximum(0.0, rear[:, 2] - 343.0), 1228.5 - rear[:, 0])
    radius = 392.0
    theta = np.arccos(188.5 / radius)
    a *= theta / a[-1]
    zr = np.minimum(rear[:, 2], 343.0) + np.sin(a) * (inner[0, 2] - 343.0) / np.sin(theta)
    xr = 1228.5 - radius * np.cos(a) - 4.5 * ease(zr, 343.0, 145.0)
    yr = CubicSpline(
        [145, 200, 300, 370, 470, 545, 608, 657], [873, 875, 879, 883, 891, 901, 910, 915.95]
    )(zr)
    arc = np.vstack([rear[:-1], front])
    rolled = np.vstack([vec(xr, yr, zr)[:-1], inner])
    radial = unit(vec(rolled[:, 0] - 1228.5, 0.0, np.maximum(rolled[:, 2] - 343.0, 0.0)))
    rows = []
    for k, bump in [(0, 0), (0.05, 0.4), (0.16, 1.1), (0.65, 1.2), (0.93, 0.65), (1.0, 0)]:
        rows.append((1 - k) * arc + k * rolled + bump * Y)
    for a, b in [(1.4, -1.0), (2.0, -3.7), (1.6, -7.2)]:
        rows.append(rolled - a * radial + b * Y)
    verts = np.array(rows)
    f = grid_faces(*verts.shape[:2])
    n = normals(verts.reshape(-1, 3), f).reshape(verts.shape)
    w = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(rolled, axis=0), axis=-1))]
    H = np.exp(-0.5 * ((w[:, None] - w[None, :]) / 11.5) ** 2)
    skin, axes, faces = _split_skirt(verts.reshape(-1, 3), unit(H @ n).reshape(-1, 3), f)
    car.layer(car.paint, skin, faces, axes, mirror=True)
    car.grid(
        car.seal,
        [verts[-1], rolled - radial - 15.0 * Y, rolled - 6.0 * radial - 27.0 * Y],
        mirror=True,
    )
    car.grid(
        car.paint,
        [verts[:, 0], verts[:, 0] - 5.0 * Z, verts[:, 0] - 5.0 * Z - 16.0 * Y],
        mirror=True,
    )


def _fenders(car):
    p, n, f, m = car.get(FENDERS)
    p, n = p.copy(), n.copy()
    groups, _ = split_groups(p, f)
    counts = np.bincount(groups)
    # Component sizes identify the lip, flange and its end caps in the
    # digest-checked input. Retain the hood boundary on each main wing.
    remove = np.isin(counts[groups], [1881, 171, 27])
    for sign in [1, -1]:
        k = np.array([1.0, sign, 1.0])
        ix = (p[:, 0] < 1400.0) & (p[:, 1] * sign > 0.0) & (counts[groups] == 10040)
        pts, nn = _wing(p[ix] * k, n[ix] * k)
        p[ix], n[ix] = pts * k, nn * k
    ids, inv = np.unique(f[~remove[f[:, 0]]], return_inverse=True)
    car.use(FENDERS)
    car.layer(m, p[ids], inv.reshape(-1, 3), n[ids])
    v, n, f, m = car.get(FENDERS, 2)
    car.layer(m, v, f, n)
    # Conceal the thin join between the two independent Draco position grids.
    x = np.full(68, 1040.0)
    u = np.linspace(_arc()[-1, 1], 103.0, len(x))
    p, n = _skin(np.c_[x, u])
    car.grid(car.paint, [p - 2 * X - 3.5 * n, p - 0.42 * n, p + 2 * X - 3.5 * n], mirror=True)
    _arch(car)


def _skirt(car):
    car.use("GT3_Side_Skirt_Aero_Matte_Black")
    x = np.linspace(-854.5, 834.0, 167)
    y, z, h = CubicSpline(
        [-855, -839, -800, -736, -680, -565, -360, -100, 245, 478, 638, 727, 793, 834],
        [
            [889.5, 180.0, 126.0],
            [887.2, 182.0, 126.5],
            [879.0, 182.0, 126.0],
            [863.0, 182.0, 124.0],
            [854.0, 182.0, 122.0],
            [846.0, 183.0, 119.0],
            [841.0, 182.0, 117.0],
            [840.0, 179.0, 116.0],
            [840.0, 173.0, 115.0],
            [843.0, 168.0, 115.0],
            [849.0, 164.0, 116.0],
            [860.0, 161.0, 116.0],
            [875.0, 159.0, 116.0],
            [878.0, 158.0, 116.0],
        ],
        bc_type="natural",
    )(x).T
    flare = step(x, -818.0, -653.0) * step(x, 825.0, 684.0)
    rise = z - h
    p = vec(x, y, z)
    rows = [
        p - 125.0 * Y - 6.0 * Z,
        p - 19.0 * Y - 2.0 * Z,
        p - 3.0 * Y,
        p + Y - 1.0 * Z,
        p + 2.0 * Y - 3.0 * Z,
    ]
    for t, b, d in [
        (0.15, 3.0, 0.0),
        (0.34, 4.0, 1.0),
        (0.55, 4.0, 11.0),
        (0.76, 3.0, 22.0),
        (0.87, 2.0, 23.0),
        (0.94, 1.0, 21.0),
        (0.985, -1.0, 10.0),
        (1.0, -5.0, 7.0),
        (1.0, -37.0, 0.0),
        (1.0, -125.0, 0.0),
    ]:
        rows.append(p - (rise * t)[:, None] * Z + (b + d * flare)[:, None] * Y)
    car.grid(car.black, rows, loop=False, mirror=True)
    rows = np.array(rows)
    for end in [0, -1]:
        rim = rows[:, end]
        center = np.mean(rim, axis=0) - Y * 8.0
        a = np.arange(len(rim))
        f = np.c_[a, np.roll(a, -1), np.full(len(a), len(a))]
        car.layer(car.black, np.vstack([rim, center]), f, mirror=True, flip=end == -1)


def build(car):
    _upholstery(car, "GT3_Dash_Cabin_MicroSuede", flanks_glass.dashboard)
    flanks_glass.build(car)
    flanks_mirrors.build(car)
    _fenders(car)
    _fuel_panels(car)
    _skirt(car)
    for side_name, sign in [("L", 1), ("R", -1)]:
        _door(car, side_name, sign)
