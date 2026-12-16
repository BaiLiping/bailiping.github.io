"""Fair the rear quarter pressings and the matching part of the filler door.

Coordinates are world millimetres. Keep the stamped breaks visible in
American Honda's profiles and in the matching Boost Blue walkaround.
"""
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial import cKDTree

from flanks import old_color
from sides import step, unit


def polar(v):
    x, y, z = v.T
    dx, dy = x + 1348.0, y - 320.0
    r = np.maximum(1.0, np.hypot(dx, dy))
    return r, np.degrees(np.arctan2(dy, dx)), dx / r, dy / r, np.sign(z)


def arch_normal(v):
    """Common rolling section through the quarter and bumper arch."""
    r, a, u, v, s = polar(v)
    shoulder = step(a, 15, 77)
    slope = PchipInterpolator(
        [355, 371, 383, 396, 410, 421, 432, 442, 455, 474, 495],
        [-0.15, -0.068, -0.037, -0.014, 0.023, 0.082, 0.182, 0.325, 0.474, 0.556, 0.586],
    )(np.clip(r, 355, 495))
    t = (0.53 + 0.47 * shoulder) * slope
    # The top of the flare sweeps out slightly toward the rear.
    along = 0.023 - 0.091 * step(a, 96, 137)
    return np.c_[u * t + along * v, v * t - along * u, s * np.sqrt(1 - t * t - along * along)]


def _breaks(points):
    """The two stamped folds, sampled at the original split vertices."""
    x, y, _ = points.T
    r, a, *_ = polar(points)
    rim = CubicSpline(
        [20, 62, 70, 76, 82, 88, 94, 100, 106, 110, 114, 118, 123, 128, 134],
        [
            460,
            461,
            467.7,
            471,
            473.7,
            474.6,
            474.2,
            473.9,
            475,
            477.2,
            480.3,
            483.5,
            485.2,
            482.2,
            473,
        ],
    )(np.clip(a, 20, 134))
    shoulder = PchipInterpolator(
        [
            400,
            600,
            700,
            745,
            770,
            820,
            862,
            920,
            990,
            1080,
            1135,
            1190,
            1240,
            1275,
            1325,
            1360,
            1400,
            1450,
            1510,
            1570,
            1610,
            1650,
            1800,
        ],
        [
            869,
            881.5,
            887,
            889.5,
            891,
            894,
            900.5,
            911,
            920,
            928,
            932,
            939,
            943.2,
            944.7,
            947.2,
            948.65,
            949.8,
            950.6,
            950.8,
            950.5,
            950.1,
            949.7,
            949,
        ],
    )(np.clip(-x, 400, 1800))
    return r - rim, y - shoulder


def _fair_geometry(p):
    """Fit the broad skin locally. Leave hem edges, returns and creases pinned."""
    v, rev = np.unique(p.v, axis=0, return_inverse=True)
    rev = rev.ravel()
    f = rev[p.f]
    edges = np.sort(np.vstack((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]])), axis=1)
    e, c = np.unique(edges, axis=0, return_counts=True)
    edge = np.unique(e[c == 1])
    z = v[:, 2]
    outward = np.zeros(len(v))
    np.maximum.at(outward, rev, np.sign(p.v[:, 2]) * p.n[:, 2])
    r = polar(v)[0]
    da, db = _breaks(v)
    # A shorter support along the flare avoids pulling the outer lip inward.
    d = np.minimum(abs(da), abs(db))
    if len(edge):
        d = np.minimum(d, cKDTree(v[edge]).query(v)[0])
    strength = step(d, 3, 28) * step(outward, 0.48, 0.74) * step(r, 377, 405)
    width = np.where(da < 0, 17.0, 42.0)
    shift = np.zeros(len(v))
    group = np.where(da < 0, -1, np.where(db < 0, 0, 1))
    for label in [-1, 0, 1]:
        src = np.flatnonzero((group == label) & (outward > 0.52))
        targets = np.flatnonzero((group == label) & (strength > 0))
        if not len(targets):
            continue
        tree = cKDTree(v[src])
        # Solve centered quadratic sections with Gaussian distance weights.
        for i in np.array_split(targets, len(targets) // 400 + 1):
            dist, j = tree.query(v[i], k=min(len(src), 180))
            j = src[j]
            dx, dy, _ = ((v[j] - v[i, None]) / width[i, None, None]).transpose(2, 0, 1)
            B = np.stack((np.ones_like(dx), dx, dy, dx**2, dx * dy, dy**2), axis=2)
            weight = np.exp(-0.5 * (dist / width[i, None]) ** 2)
            W = (B * weight[:, :, None]).transpose(0, 2, 1)
            normal = W @ B + np.eye(6) * 0.005
            rhs = W @ (abs(z[j]) - abs(z[i, None]))[:, :, None]
            shift[i] = np.linalg.solve(normal, rhs)[:, 0, 0]
    p.v[:, 2] += np.sign(p.v[:, 2]) * (strength * np.clip(shift, -2.6, 2.6))[rev]


def _resample_arch(p, color):
    """Add samples through the tight highlight on the rolled arch face."""
    assert p.uv is None
    r, a, *_ = polar(p.v)
    ring = (r > 396) & (r < 453) & (a > 32) & (a < 134)
    # Split the same edge on every incident triangle. Normals and colors
    # are independent where the original stamping has a crease.
    f = p.f
    edges = np.sort(np.stack((f, np.roll(f, -1, axis=1)), axis=2), axis=2)
    edge, rev = np.unique(edges.reshape(-1, 2), axis=0, return_inverse=True)
    i, j = edge.T
    keep = ring[i] & ring[j] & (np.linalg.norm(p.v[i] - p.v[j], axis=1) > 5.5)
    mids = np.where(keep, np.cumsum(keep) + len(p.v) - 1, -1)[rev].reshape(-1, 3)
    split = np.sum(mids >= 0, axis=1)
    runs = [f[split == 0]]
    for n in (1, 2, 3):
        q = f[split == n]
        m = mids[split == n]
        roll = np.argmax(m >= 0, axis=1) if n == 1 else np.argmax(m < 0, axis=1)
        order = (roll[:, None] + np.arange(3)) % 3
        a, b, c = np.take_along_axis(q, order, axis=1).T
        ab, bc, ca = np.take_along_axis(m, order, axis=1).T
        if n == 1:
            runs.extend((np.c_[a, ab, c], np.c_[ab, b, c]))
        elif n == 2:
            runs.extend((np.c_[a, b, bc], np.c_[a, bc, ca], np.c_[bc, c, ca]))
        else:
            runs.extend((np.c_[a, ab, ca], np.c_[ab, b, bc], np.c_[bc, c, ca], np.c_[ab, bc, ca]))
    p.f = np.vstack(runs)
    i, j = edge[keep].T
    p.v = np.vstack((p.v, (p.v[i] + p.v[j]) / 2))
    p.n = np.vstack((p.n, unit(p.n[i] + p.n[j])))
    return np.vstack((color, (color[i] + color[j]) / 2))


def _restore_fold(p, color):
    """Cut missing sections of the shoulder at the rear grips and on the right quarter.

    Where the filler would sit on a left-hand panel, the right-hand
    triangulation bridged the crease. Cut each crossing triangle into
    convex pieces along the same curve as the filler. Give each side
    its own normal and retain the original edge positions.
    """
    assert p.uv is None
    d = _breaks(p.v)[1]
    d[abs(d) < 0.15] = 0.0
    crossing = (d[p.f].min(1) < 0) & (d[p.f].max(1) > 0) & (p.v[p.f, 0].mean(1) < -744)
    ids = np.flatnonzero(crossing)
    attrs = np.c_[p.v, p.n, color]
    rows = list(attrs)
    faces = list(p.f[~crossing])
    split = {}
    for f in p.f[ids]:
        for side in (-1, 1):
            ring = []
            for i, j in zip(f, np.roll(f, -1)):
                if d[i] * side >= 0:
                    ring.append(i)
                if d[i] * d[j] < 0:
                    edge = min(i, j), max(i, j)
                    if edge not in split:
                        ratio = d[i] / (d[i] - d[j])
                        split[edge] = len(rows)
                        rows.append(attrs[i] + ratio * (attrs[j] - attrs[i]))
                    ring.append(split[edge])
            for i in range(1, len(ring) - 1):
                faces.append((ring[0], ring[i], ring[i + 1]))
    rows = np.asarray(rows)
    f = np.asarray(faces)
    _, db = _breaks(rows[:, :3])
    high = db[f].mean(1) > 0
    pair = np.c_[f.ravel(), np.repeat(high, 3)]
    use, index = np.unique(pair, axis=0, return_inverse=True)
    data = rows[use[:, 0]]
    p.v = data[:, :3].copy()
    p.n = unit(data[:, 3:6])
    p.f = index.reshape(-1, 3)
    return data[:, 6:], use[:, 1].astype(bool)


def _roof_joint(p, pillar, color):
    x, y, z = p.v.T
    # Match the tangent across the actual overlap under the roof rail,
    # including the sharply changing slope in its last 20 mm.
    idx = np.flatnonzero(pillar.v[:, 0] < -1108.5)
    idx = idx[np.argsort(abs(pillar.v[idx, 2]))]
    width = abs(pillar.v[idx, 2])
    arc = abs(z) - 0.16 * np.maximum(-x - 1109, 0.0)
    target = unit(np.stack([np.interp(arc, width, col[idx]) for col in pillar.n.T], 1))
    w = step(x, -1245, -1110) * step(y, 1190, 1248)
    w *= step(np.sign(z) * p.n[:, 2], -0.3, 0.2) * step(p.n[:, 1], 0.025, 0.3)
    w *= step(abs(p.n[:, 0]), 0.80, 0.42)
    p.n = unit(p.n + (target - p.n) * w[:, None])
    color += w[:, None] * (253 - color)
    # The return rolls underneath the rail at the corner of the glass.
    # Do not let the outer tangent point through a folded-under triangle.
    a, b, c = p.v[p.f].transpose(1, 0, 2)
    face = unit(np.cross(b - a, c - a))
    for _ in range(5):
        distance = (p.n[p.f].mean(1) * face).sum(1)
        wrong = distance < 0.03
        if not wrong.any():
            break
        offset = np.zeros_like(p.n)
        correction = face[wrong] * (0.08 - distance[wrong, None])
        np.add.at(offset, p.f[wrong].ravel(), np.repeat(correction, 3, axis=0))
        p.n = unit(p.n + offset)


def _surface(car, p, pillar):
    color = p.colors.astype(float) if hasattr(p, "colors") else old_color(car, p)
    door = p.name.startswith("Civic_Door_Shell_")
    new_fold = door or p.name == "Civic_Body_Shell_RearQuarter_R"
    if pillar is not None:
        color = _resample_arch(p, color)
    if new_fold:
        color, shoulder = _restore_fold(p, color)
    x, y, z = p.v.T
    _, a, _, _, s = polar(p.v)
    da, db = _breaks(p.v)
    nx, ny, nz = p.n.T
    facing = s * nz
    # The crease is stored as coincident vertices with split normals.
    # Classify its two sides from their incident faces.
    avg = np.bincount(p.f.ravel(), np.repeat(da[p.f].mean(1), 3), minlength=len(x))
    arch = np.where(abs(da) < 0.8, avg < 0, da < 0)
    upper = shoulder if new_fold else np.where(abs(db) < 0.62, ny > 0.407, db > 0)
    a0 = arch_normal(p.v)
    # Longitudinal crown across the wing. One continuous tangent also
    # crosses the filler door in its closed position.
    mid_x = 0.017 - 0.073 * step(-x, 1150, 1500) - 0.159 * step(-x, 1490, 1800)
    mid_y = 0.116 + 0.165 * step(y, 603, 934)
    middle = unit(np.c_[mid_x, mid_y, s * np.sqrt(1 - mid_x**2 - mid_y**2)])
    # Smooth roll from the shoulder up to the C pillar.
    top_x = (
        0.048
        - 0.086 * step(-x, 1180, 1470)
        - 0.182 * step(-x, 1420, 1730)
        - 0.095 * step(y, 1035, 1215)
    )
    top_y = (
        0.683
        - 0.061 * step(-x, 1265, 1680)
        - 0.116 * step(y, 1030, 1207)
        + 0.31 * step(y, 1215, 1338)
    )
    top = unit(np.c_[top_x, top_y, s * np.sqrt(np.maximum(0.001, 1 - top_x**2 - top_y**2))])
    high = upper.astype(float)
    shape = middle + (top - middle) * high[:, None]
    sweep = step(a, 87, 119)
    roll = step(da, 34 - 18 * sweep, -23 + 7 * sweep)
    w = step(a, 64, 76) * step(a, 132, 119)
    crest = w * arch + (1 - w) * roll
    shape = unit(shape + (a0 - shape) * crest[:, None])
    # Preserve the cut edges at the glass, bumper, door opening and lamps.
    m = step(facing, 0.36, 0.71) * step(ny, -0.47, -0.15) * step(abs(nx), 0.71, 0.41)
    m *= step(y, 425, 487)
    if door:
        m *= step(-x, 552, 740) * step(y, 480, 640)
    p.n = unit(p.n + (shape - p.n) * m[:, None])
    if pillar is not None:
        _roof_joint(p, pillar, color)
    t = m * step(color[:, 0], 165, 242)
    p.colors = np.rint(color + (255 - color) * (0.67 * t[:, None])).astype("u1")


def apply(car):
    by_name = {p.name: p for p in car}
    for p in car:
        if p.name in ("Civic_Door_Shell_RL", "Civic_Door_Shell_RR"):
            _surface(car, p, None)
        elif p.name.startswith("Civic_Body_Shell_RearQuarter_") or p.name == "Civic_Fuel_Flap":
            _fair_geometry(p)
            pillar = by_name.get("Civic_Body_Shell_Pillars_" + p.name[-1])
            _surface(car, p, pillar)
