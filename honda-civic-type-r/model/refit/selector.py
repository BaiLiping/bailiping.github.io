"""Synchronizers, forks and dry clutch for the FK8 transmission cutaway.

All dimensions here are visual estimates in full-size mm. Local Z increases
towards the engine. First and second lock to the countershaft, third through
sixth to the input shaft. Reverse uses a separate, single-sided collar.
"""
import numpy as np
from mechanics import add_mesh, add_pivot, remove_part, origin, node
from wheels import _join, _strip, _normals, _lathe

STEEL = 'Mat_Gear_Machined_Steel'
HARD = 'Mat_Gear_Hardened_Steel'
BRASS = 'Mat_Gear_Bronze_Synchro'
CHROME = 'Mat_Mirror_Chrome'
CAST = 'Mat_Transaxle_Cast_Aluminum'
TOWER = 'Pivot_Trans_ShiftForks'
COUNTER = 'Pivot_Spin_CounterShaft'
INPUT = 'Pivot_Spin_InputShaft'

# Group, shaft, Z, sleeve radius, rail centre, travel, number of dogs.
GROUPS = [
    ('12', COUNTER, -224.0, 30.0, (1412.0, 470.0), 5.85, 30),
    ('34', INPUT, -310.0, 26.0, (1440.0, 476.0), 5.85, 27),
    ('56', INPUT, -374.0, 28.0, (1468.0, 470.0), 5.85, 30),
    ('R', COUNTER, -276.75, 23.0, (1488.0, 459.0), 1.79, 24),
]


def _turn(profile, n=80):
    return _lathe(profile, n, closed=True)


def _translated(mesh, center):
    v, f = mesh
    return v + center, f


def _profile(points, teeth):
    # At every station use a matching keyed radial section. The sleeve's
    # internal slots have angular clearance relative to the external dogs.
    r, z, depth, opening = np.asarray(points).T
    t = np.array([-0.5, -0.315, -0.25, -0.2, 0, 0.2, 0.25, 0.315])
    theta = (np.arange(teeth)[:, None] + t).reshape(-1) * 2 * np.pi / teeth
    tooth = abs(t)[None, :] <= opening[:, None]
    radius = r[:, None] + depth[:, None] * np.tile(tooth, teeth)
    grid = np.stack(
        (radius * np.cos(theta), radius * np.sin(theta), np.broadcast_to(z[:, None], radius.shape)), 2
    )
    return _strip(grid, closed=True)


def _fork_sector(xy, z, r, low, high, section):
    t = np.deg2rad(np.linspace(low, high, max(6, int((high - low) / 3))))
    radius, dz = np.asarray(section, float).T[:, :, None]
    xyz = np.stack(
        [
            xy[0] + (r + radius) * np.cos(t),
            xy[1] + (r + radius) * np.sin(t),
            np.broadcast_to(z + dz, (len(radius), len(t))),
        ],
        2,
    )
    v, f = _strip(xyz, loop=False, closed=True)
    # Both caps follow the same convex polygon as the curved casting.
    j = np.arange(1, len(radius) - 1)
    ends = np.c_[j * 0, j, j + 1] * len(t)
    return v, np.vstack((f, ends[:, ::-1], ends + len(t) - 1))


def _arm(path, radius):
    # Rounded rod along an XY centreline, returned to the plane of the fork.
    path = np.asarray(path, float)
    direction = np.gradient(path, axis=0)
    normal = np.cross(direction, [0.0, 0.0, 1.0])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    a = np.linspace(0, 2 * np.pi, 16, endpoint=False)
    grid = path[:, None, :] + radius * (
        normal[:, None, :] * np.cos(a)[:, None] + np.array([0.0, 0.0, 1.0]) * np.sin(a)[:, None]
    )
    v, f = _strip(grid)
    j = np.arange(1, len(a) - 1)
    ends = np.c_[j * 0, j, j + 1]
    return v, np.vstack([f, ends, ends[:, ::-1] + len(v) - len(a)])


def _part(car, parent, name, material, *meshes):
    v, f = _join(*meshes)
    return add_mesh(car, parent, 'Civic_Trans_' + name, material, v, _normals(v, f), f)


def _retain(car, p, mask):
    if not mask.any():
        remove_part(car, p)
        return
    keep, indices = np.unique(p.f[mask], return_inverse=True)
    p.v, p.n, p.f = p.v[keep], p.n[keep], indices.reshape(-1, 3)
    if p.uv is not None:
        p.uv = p.uv[keep]


def _clutch(car):
    # The cover and starter gear stay with the crank. The friction lining,
    # driven centre and dampers rotate with the splined input shaft.
    release = 'Pivot_Clutch_Pressure'
    add_pivot(car, 'Pivot_Spin_Flywheel_Clutch', release, [1440, 415, -62])
    for p in list(car):
        if p.name != 'Civic_Trans_Flywheel_Clutch':
            continue
        z = p.v[p.f, 2].mean(1)
        if p.mat == HARD:
            cut = z < -55
            owner, name = release, 'Clutch_Pressure'
        elif p.mat in (STEEL, 'Mat_Clutch_Friction', 'Mat_Clutch_Spring_Red'):
            cut = (z < -43.2) & (z > -65)
            owner, name = INPUT, 'Clutch_Disc'
        else:
            continue
        if not cut.any():
            continue
        ids, f = np.unique(p.f[cut], return_inverse=True)
        v = p.v[ids].copy()
        delta = v[:, :2] - [1440.0, 415.0]
        radius = np.linalg.norm(delta, axis=1)
        # Clear the pressure cover and the input splines, including at release.
        adjusted = np.clip(radius, 13.63, 79.8)
        v[:, :2] += delta * (adjusted / radius - 1)[:, None]
        add_mesh(
            car,
            owner,
            'Civic_Trans_' + name,
            p.mat,
            v,
            p.n[ids],
            f.reshape(-1, 3),
            None if p.uv is None else p.uv[ids],
        )
        _retain(car, p, ~cut)


def _group(car, label, shaft, z, r, rail, travel, count):
    reverse = label == 'R'
    center = origin(car, shaft)
    center[2] = z
    sleeve = 'Pivot_Sleeve_' + label
    fork = 'Pivot_ShiftFork_' + label
    add_pivot(car, shaft, sleeve, center, dict(travelMm=travel))
    add_pivot(car, TOWER, fork, center, dict(travelMm=travel))

    def ring(owner, title, material, mesh):
        _part(car, owner, title, material, _translated(mesh, center))

    # Coaxial splined hub. For reverse the gap is narrower, so the hub
    # extends only towards the free side of the sleeve.
    lo, hi = (-3.88, 1.05) if reverse else (-6.5, 6.5)
    root = r - 6
    ring(
        shaft,
        'Synchronizer_Hub_' + label,
        HARD,
        _profile(
            [
                (13.58, hi, 0, 0),
                (root - 0.6, hi, 2, 0.2),
                (root, hi - 0.3, 2, 0.2),
                (root, lo + 0.3, 2, 0.2),
                (root - 0.6, lo, 2, 0.2),
                (13.58, lo, 0, 0),
            ],
            count,
        ),
    )
    # Groove carries the two bronze shoes. Rolled lips flank the groove.
    w, groove = (2.0, 0.76) if reverse else (6.2, 2.38)
    edge = 0.2 if reverse else 0.44
    bore = root + 0.32
    collar = [
        (bore + 0.5, w, 2, 0.25),
        (r - edge, w, 0, 0),
        (r, w - edge, 0, 0),
        (r, groove + edge, 0, 0),
        (r - edge, groove, 0, 0),
        (r - 1.6, groove, 0, 0),
        (r - 1.6, -groove, 0, 0),
        (r - edge, -groove, 0, 0),
        (r, -groove - edge, 0, 0),
        (r, -w + edge, 0, 0),
        (r - edge, -w, 0, 0),
        (bore + 0.5, -w, 2, 0.25),
        (bore, -w + edge, 2, 0.25),
        (bore, w - edge, 2, 0.25),
    ]
    ring(sleeve, 'Selector_Sleeve_' + label, STEEL, _profile(collar, count))
    for sign, gear in [(1, label[0])] + ([] if reverse else [(-1, label[1])]):
        owner = (
            'Pivot_Spin_Gear_OutRev'
            if reverse
            else ('Pivot_Spin_Gear_Out' if label == '12' else 'Pivot_Spin_Gear_In') + gear
        )
        near, far = (2.47, 4.17) if reverse else (9.08, 12.92)
        face = far - 0.22
        dog = _profile(
            [
                (13.66, far, 0, 0),
                (root, far, 2, 0.2),
                (root, face, 2, 0.2),
                (root, near + 0.31, 2, 0.2),
                (root - 0.3, near, 1.9, 0.2),
                (13.66, near, 0, 0),
            ],
            count,
        )
        blocker = _turn(
            [
                (13.73, near - 0.08),
                (root - 0.23, near - 0.08),
                (root - 0.36, near - 0.39),
                (root - 1, abs(hi) + 0.12),
                (13.73, abs(hi) + 0.12),
            ]
        )
        for suffix, material, (v, f) in [('Dogs', HARD, dog), ('Baulk_Ring', BRASS, blocker)]:
            if sign < 0:
                v = v * [1, 1, -1]
                f = f[:, ::-1]
            ring(owner, 'Selector_' + suffix + '_' + gear, material, (v, f))
    # Keep the fork on its own rail. Axial travel follows the selected
    # sleeve while the shaft, hub and sleeve spin inside the shoes.
    if label == '12':
        low, high = 99, 261
        arm = [rail, (1390, 442), (1382, 405), (1383, 362), (1396, 343)]
    elif label == 'R':
        low, high = -65, 78
        arm = [rail, (1495, 438), (1497, 398), (1487, 365), (1471, 344), (1455, 338)]
    else:
        low, high = 10, 170
        arm = [
            rail,
            (rail[0], 461),
            (center[0] + (rail[0] - center[0]) * 0.65, center[1] + r + 13),
            (center[0] + (rail[0] - center[0]) * 0.30, center[1] + r + 3.1),
        ]
    half = 1.63 if reverse else 3.9
    yoke = _fork_sector(
        center[:2],
        z,
        r,
        low,
        high,
        [
            (1.0, half - 0.6),
            (1.6, half),
            (5.6, half),
            (6.3, half - 0.65),
            (6.3, -half + 0.65),
            (5.6, -half),
            (1.6, -half),
            (1.0, -half + 0.6),
        ],
    )
    arm = _arm([(a, b, z) for a, b in arm], half * 0.94)
    boss = _translated(_turn([(4.3, 6), (7, 6), (8, 5), (8, -5), (7, -6), (4.3, -6)], 32), (*rail, z))
    _part(car, fork, 'ShiftFork_' + label, CAST, yoke, arm, boss)
    w = groove - 0.15
    pads = [
        _fork_sector(
            center[:2],
            z,
            r,
            t - 7,
            t + 7,
            [(-1.28, w - 0.13), (-1.1, w), (1.32, w), (1.32, -w), (-1.1, -w), (-1.28, -w + 0.13)],
        )
        for t in (low + 10, high - 10)
    ]
    _part(car, fork, 'ShiftFork_Shoes_' + label, BRASS, *pads)
    za, zb = (-302, -251) if reverse else (-403, -196)
    bar = _translated(
        _turn([(0.18, zb), (3.3, zb), (4.1, zb - 1), (4.1, za + 1), (3.3, za), (0.18, za)], 36),
        (*rail, 0),
    )
    _part(car, fork, 'ShiftFork_Rail_' + label, CHROME, bar)


def apply(car):
    from gearset import TEETH, STATIONS

    for p in list(car):
        if p.name == 'Civic_Trans_shift_cables_and_boots' and p.mat == 'Mechanical | alloy':
            # Raise the cable carrier clear of the selector rail bosses.
            y = p.v[:, 1]
            y += np.clip((522 - y) * 0.47, 0, 19.0)
        if p.name == 'Civic_Trans_ShiftForks_Tower':
            # Retain the upper control tower, cable boots and bellcrank.
            _retain(car, p, p.v[p.f, 1].min(1) > 493)
    _clutch(car)
    for group in GROUPS:
        _group(car, *group)
    info = node(car, 'Pivot_Trans_Gearset').setdefault('extras', {})
    info['teeth'] = TEETH
    info['stations'] = {str(i): list(row) for i, row in enumerate(STATIONS, 1)}
    info['stations'].update(R=[266, 14], final=[163, 18])
    info['selectors'] = {
        key: dict(travelMm=travel, dogs=count) for key, _, _, _, _, travel, count in GROUPS
    }
