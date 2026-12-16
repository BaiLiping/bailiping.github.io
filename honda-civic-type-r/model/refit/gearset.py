"""FK8 manual gearbox and differential, in world millimetres.

The integer tooth pairs are inferred from the US 2020 published ratios, not
factory tooth counts. The existing axes set the transverse modules. Tooth
widths, helix, lead relief, webs and carrier internals are visual estimates.
"""
from collections import defaultdict
from math import acos, atan2, cos, pi, sin, tan, radians, tau

import mapbox_earcut
import numpy as np

from mechanics import origin, add_mesh, remove_part
from sides import unit


TEETH = {
    "1": [16, 58],
    "2": [26, 55],
    "3": [34, 52],
    "4": [32, 36],
    "5": [45, 41],
    "6": [34, 25],
    "R": [33, 124],
    "idler": 50,
    "final": [18, 74],
}
STATIONS = [(203, 16), (245, 16), (289, 16), (331, 16), (354, 14), (394, 14)]
MACHINED = "Mat_Gear_Machined_Steel"
HARDENED = "Mat_Gear_Hardened_Steel"
BRONZE = "Mat_Gear_Bronze_Synchro"
FORGED = "Mat_Engine_Forged_Steel"
CHROME = "Mat_Mirror_Chrome"
PREFIX = "Civic_Trans_"
SPIN = "Pivot_Spin_"


def mate(a, na, phase, b, nb):
    """Align the first wheel's teeth with gaps on its mate at midface."""
    line = atan2(b[1] - a[1], b[0] - a[0])
    turns = (phase - line) * na / tau
    return (line + pi + (0.5 - turns) * tau / nb) % (tau / nb)


def involute(count, module):
    """One transverse pitch, starting and ending at the two root fillets."""
    pitch = 0.5 * count * module
    alpha = radians(20)
    base = pitch * cos(alpha)
    root = pitch - 1.21 * module
    tip = pitch + 0.95 * module
    # Positive backlash on each flank keeps the compressed, piecewise
    # linear helicoids clear even between the sampled transverse planes.
    relief = min(0.05, 0.037 * module)
    half = pi / (2 * count) + tan(alpha) - alpha - relief / pitch
    # A short root runout keeps the initial 18-tooth flank samples
    # distinct at the glTF quantization used for the countershaft.
    start = max(base + (0.02 * module if count == 18 else 0.0), root + 0.18 * module)
    t = np.linspace(np.sqrt(max(0, (start / base) ** 2 - 1)), np.sqrt((tip / base) ** 2 - 1), 7)
    a = half - t + np.arctan(t)
    rr = base * np.sqrt(1 + t * t)
    foot = min(0.91 * pi / count, a[0] + 0.14 * module / root)
    side_a = np.r_[foot, a[0] + 0.23 * (foot - a[0]), a]
    side_r = np.r_[root, root + 0.25 * (start - root), rr]
    # The tip land and the root land follow their respective circles.
    angles = np.r_[-pi / count, -side_a, 0.0, side_a[::-1]]
    radii = np.r_[root, side_r, tip, side_r[::-1]]
    assert np.all(np.diff(angles) > 0) and a[-1] > 0
    return (angles[None, :] + np.arange(count)[:, None] * (tau / count)).ravel(), np.tile(
        radii, count
    )


def profile(count, module, phase=0.0):
    a, r = involute(count, module)
    return r[:, None] * np.column_stack((np.cos(a + phase), np.sin(a + phase)))


def _normals(v, f):
    a, b, c = v[f].transpose(1, 0, 2)
    nn = unit(np.cross(b - a, c - a))
    n = np.zeros_like(v)
    for k in f.T:
        np.add.at(n, k, nn)
    return unit(n)


def _spans(count, levels, cyclic=False):
    a = np.arange(count * levels).reshape(levels, count)
    b = np.roll(a, -1, axis=1)
    c = np.roll(b, -1, axis=0)
    d = np.roll(a, -1, axis=0)
    stop = None if cyclic else -1
    i, j, k, l = [v[:stop].ravel() for v in (a, b, c, d)]
    return np.vstack((np.c_[i, j, k], np.c_[i, k, l]))


def _xy(center, r, angle):
    return center[:2] + np.column_stack((r * np.cos(angle), r * np.sin(angle)))


def _circle(center, r, n=60, angle=0.0):
    return _xy(center, r, np.arange(n) * (tau / n) + angle)


class Cluster:
    """All finishes on one rigidly spinning mesh node."""

    def __init__(self):
        self.items = defaultdict(list)

    def mesh(self, mat, v, f, n=None):
        v = np.asarray(v, float).reshape(-1, 3)
        f = np.asarray(f, int)
        if n is None:
            n = _normals(v, f)
        self.items[mat].append((v, f, n))

    def face(self, mat, z, sgn, rings):
        ends = np.cumsum([len(r) for r in rings], dtype=np.uint32)
        xy = np.vstack(rings)
        f = mapbox_earcut.triangulate_float64(xy, ends).reshape(-1, 3)
        if sgn < 0:
            f = f[:, ::-1]
        self.mesh(mat, np.c_[xy, np.full(len(xy), z)], f, np.tile([0.0, 0.0, sgn], (len(xy), 1)))

    def wall(self, mat, xy, z0, z1, inside=False):
        a, b = [np.c_[xy, np.full(len(xy), z)] for z in (z0, z1)]
        f = _spans(len(xy), 2)
        self.mesh(mat, np.vstack((a, b)), f[:, ::-1] if inside else f)

    def turn(self, mat, center, section, n=60):
        # The closed section runs up the outer wall and back on the bore.
        p = np.asarray(section, float)
        rows = [np.c_[_circle(center, r, n), np.full(n, z)] for z, r in p]
        for i in range(len(rows)):
            j = (i + 1) % len(rows)
            x, y = p[j] - p[i]
            angle = np.arange(n) * tau / n
            normal = unit(np.c_[x * np.cos(angle), x * np.sin(angle), np.full(n, -y)])
            self.mesh(mat, np.vstack((rows[i], rows[j])), _spans(n, 2), np.vstack((normal, normal)))

    def drum(self, mat, center, bore, r, lo, hi, bevel=0.35, n=60):
        b = min(bevel, (r - bore) * 0.34, (hi - lo) * 0.36)
        self.turn(
            mat,
            center,
            [
                (lo, r - b),
                (lo + b, r),
                (hi - b, r),
                (hi, r - b),
                (hi, bore + b),
                (hi - b, bore),
                (lo + b, bore),
                (lo, bore + b),
            ],
            n,
        )

    def spindle(self, mat, center, section, n=48):
        """Revolve an outside profile, capping both axial ends."""
        rows = [np.c_[_circle(center, r, n), np.full(n, z)] for z, r in section]
        for i in range(len(rows) - 1):
            self.mesh(mat, np.vstack((rows[i], rows[i + 1])), _spans(n, 2))
        for row, sgn in [(rows[0], -1), (rows[-1], 1)]:
            self.face(mat, row[0, 2], sgn, [row[:, :2].copy()])

    def gear(
        self,
        center,
        z,
        count,
        module,
        width,
        phase,
        beta,
        bore,
        mat=MACHINED,
        body=HARDENED,
        web=True,
        holes=6,
    ):
        """Loft opposed involutes with a common axial lead at the pitch point."""
        pitch = 0.5 * module * count
        alpha, r = involute(count, module)
        root = r.min()
        assert root > bore + 0.12, (count, root, bore)
        h = width / 2
        chamfer = min(0.32, 0.18 * module)
        stations = np.r_[-h, np.linspace(-h + chamfer, h - chamfer, 8 if beta else 2), h]
        twist = np.tan(np.deg2rad(beta)) / pitch
        rings = []
        for j, t in enumerate(stations):
            rad = r.copy()
            if j in (0, len(stations) - 1):
                rad -= chamfer * np.clip((rad - root) / module, 0, 1)
            rings.append(np.c_[_xy(center, rad, alpha + phase + t * twist), np.full(len(r), z + t)])
        self.mesh(mat, rings, _spans(len(r), len(stations)))
        # Retain a continuous toothed rim. Recessed webs have real openings
        # through both faces and a machined annular hub on the shaft.
        detailed = web and root - bore > 11
        land = root - min(4.3, 0.22 * (root - bore)) if detailed else bore
        ring = _circle(center, land, 96 if count > 48 else 60)
        for out, sgn in [(rings[0], -1), (rings[-1], 1)]:
            self.face(mat, z + sgn * h, sgn, [out[:, :2].copy(), ring])
        if not detailed:
            self.wall(body, ring, z - h, z + h, True)
            return
        hub = bore + min(5.2, 0.3 * (land - bore))
        lip = _circle(center, hub)
        cut = min((land - hub) * 0.305, 7.5)
        circle = (land + hub) * 0.5
        holes = holes if cut > 2 else 0
        windows = [
            _circle(_xy(center, circle, np.array([tau * i / holes]))[0], cut, 24)
            for i in range(holes)
        ]
        depth = width * 0.21
        for sign in (-1, 1):
            z1, z2 = sorted([z + sign * (h - depth), z + sign * h])
            self.wall(body, ring, z1, z2, True)
            self.wall(mat, lip, z1, z2)
            self.face(body, z + sign * (h - depth), sign, [ring, lip] + windows)
            self.face(mat, z + sign * h, sign, [lip, _circle(center, bore)])
        for hole in windows:
            self.wall(body, hole, z - h + depth, z + h - depth, True)
        self.wall(body, _circle(center, bore), z - h, z + h, True)

    def install(self, car, parent, name):
        for mat, items in self.items.items():
            off = np.cumsum([0] + [len(v) for v, f, n in items])
            v = np.vstack([item[0] for item in items])
            n = np.vstack([item[2] for item in items])
            f = np.vstack([item[1] + offset for item, offset in zip(items, off)])
            add_mesh(car, parent, PREFIX + name, mat, v, n, f)


def _journal(
    assembly, center, z, width, count, module, phase, beta, free=False, shaft=13.5, holes=6
):
    bore = 14.85 if free else shaft
    assembly.gear(center, z, count, module, width, phase, beta, bore, holes=holes)
    if free:
        assembly.drum(
            BRONZE, center, 13.63, 14.82, z - width / 2 + 0.24, z + width / 2 - 0.24, 0.16
        )


def _reverse(car, drive, driven, idler, groups):
    # Both meshes share a common base pitch. The slightly longer second
    # centre distance leaves an extra 0.047 mm of running clearance.
    ni, no = TEETH["R"]
    nj = TEETH["idler"]
    m = 2 * np.linalg.norm(drive - idler) / (ni + nj)
    pinion = 0.061
    middle = mate(drive, ni, pinion, idler, nj)
    output = mate(idler, nj, middle, driven, no)
    _journal(groups["InputShaft"], drive, -266, 14, ni, m, pinion, 0)
    _journal(groups["Gear_OutRev"], driven, -266, 13, no, m, output, 0, True)
    gear = groups["ReverseIdler"]
    gear.gear(idler, -266, nj, m, 14, middle, 0, 12.55)
    gear.drum(BRONZE, idler, 10.14, 12.5, -272.9, -259.1, 0.16)
    # A 20 mm spindle with flush ends between the two adjacent gear faces.
    seat = Cluster()
    seat.spindle(HARDENED, idler, [(-279, 9), (-278.6, 10), (-254.4, 10), (-254, 9)])
    seat.drum(MACHINED, idler, 10.1, 14.8, -276, -273.3, 0.24)
    seat.drum(MACHINED, idler, 10.1, 14.8, -258.7, -256, 0.24)
    seat.install(car, "Pivot_Trans_Gearset", "ShaftBearings")


def _differential(cluster, center):
    """Three matched pairs of parallel-axis pinions inside the open carrier.

    Straight driving is represented by carrying the side gears and both
    outputs at the same speed. There is no differential steering simulation.
    """
    ns, npin, m = 36, 18, 60.0 / 54
    orbit = (ns + npin) * m / 2
    phi = np.arcsin(npin / (ns + npin))
    beta = 26.0
    lead = tan(radians(beta)) / (m * npin / 2)
    # Each pinion meshes with one side gear and its paired pinion in the
    # centre band. Phase those three contacts at their actual axial planes.
    for i in range(3):
        q = tau * i / 3
        a, b, post = _xy(center, orbit, np.array([q - phi, q + phi, q + pi / 3]))
        first = mate(center, ns, 0, a, npin)
        second = mate(a, npin, first - 11 * lead, b, npin)
        last = mate(b, npin, second + 11 * lead, center, ns)
        if i == 0:
            end_phase = last
        else:
            assert abs(np.sin(0.5 * ns * (last - end_phase))) < 1.0e-6
        cluster.gear(a, -126.5, npin, m, 21, first - 4.5 * lead, beta, 3.8, BRONZE, HARDENED)
        cluster.gear(b, -139.5, npin, m, 21, second + 6.5 * lead, -beta, 3.8, BRONZE, HARDENED)
        for pin in (a, b):
            cluster.spindle(CHROME, pin, [(-151, 3.6), (-115, 3.6)], 28)
        cluster.spindle(FORGED, post, [(-151, 5.6), (-148, 4), (-118, 4), (-115, 5.6)], 28)
    cluster.gear(center, -122, ns, m, 10, 0, -beta, 17.4)
    cluster.gear(center, -144, ns, m, 10, end_phase, beta, 17.4)
    # Side sleeves carry the output stubs. The larger collars are the
    # journals of the two outer carrier bearings.
    for bore, a, b in [(12.15, -194, -135), (14.6, -131, -88)]:
        cluster.drum(MACHINED, center, bore, 17.3, a, b)
    for a, b in [(-186, -172), (-110, -96)]:
        cluster.drum(FORGED, center, 17.4, 21.8, a, b)
    cluster.drum(FORGED, center, 17.45, 52.0, -172, -151, 0.45, 96)
    cluster.drum(FORGED, center, 17.45, 42.0, -115, -110, 0.5, 96)


def _bearings(car, diff, idler):
    for p in list(car):
        if p.name != PREFIX + "ShaftBearings":
            continue
        if p.mat == HARDENED:
            remove_part(car, p)
            continue
        # The former retaining cap ran through the 3rd gear input teeth.
        if p.mat == CHROME:
            old_cap = np.linalg.norm(p.v[:, :2] - idler, axis=1) < 12
            keep = ~old_cap[p.f].any(1)
            idx, remap = np.unique(p.f[keep], return_inverse=True)
            p.f = remap.reshape(-1, 3)
            p.v, p.n = p.v[idx], p.n[idx]
            if p.uv is not None:
                p.uv = p.uv[idx]
        # The differential was raised with the axle in the body refit.
        # Move the omitted stationary bearing races, retainers and balls.
        xy = p.v[:, :2]
        centre = np.array([diff[0], 322.0])
        outer = np.linalg.norm(xy - centre, axis=1) < 36.5
        xy[outer] += diff - centre
        p.v[outer, 2] += np.where(p.v[outer, 2] < -145, -0.25, 0.25)
        if p.mat == MACHINED:
            for c in (origin(car, SPIN + "InputShaft")[:2], origin(car, SPIN + "CounterShaft")[:2]):
                d = xy - c
                r = np.linalg.norm(d, axis=1)
                m = r < 14.15
                xy[m] += 0.18 * d[m] / r[m, None]


def _axle(car, diff):
    """Route the left intermediate stub past the driven gears."""
    for p in car:
        if p.name != PREFIX + "CVAxle_L":
            continue
        x, y, z = p.v.T
        # Keep the outer joint, stub and wheel position. The original boot
        # and tripod occupied the same space as three driven wheels.
        if p.mat == MACHINED:
            stub = z > -240
            p.v[stub, :2] = diff + (p.v[stub, :2] - diff) * (12 / 15.5)
            z[stub & (z < -200)] -= 239
            z[~stub & (z > -400)] -= 210
        else:
            z[:] = np.interp(
                z,
                [-800, -605, -510, -450, -352, -262, -210],
                [-800, -605, -600, -567, -562, -501, -449],
            )


CAST = "Mat_Transaxle_Cast_Aluminum"
MILL = "Mat_Engine_Machined_Aluminum"
DARK = "Mat_Engine_Turbo_Cast"
RUBBER = "Mat_Engine_Rubber_Hose"


def _envelope(circles, n=96):
    # Convex cylindrical envelopes through the moving gear and fork sweeps.
    # Soft transitions between tangent arcs give rounded foundry corners.
    xy = np.array([v[:2] for v, r in circles])
    r = np.array([r for v, r in circles])
    t = np.arange(n) * tau / n
    normal = np.c_[np.cos(t), np.sin(t)]
    height = normal @ xy.T + r
    w = np.exp((height - height.max(axis=1, keepdims=True)) / 3.0)
    w /= w.sum(axis=1, keepdims=True)
    return w @ xy + ((w @ r)[:, None] + 1.6) * normal, normal


def _case_segment(casting, stations, flange=(), rails=True):
    outer = []
    inner = []
    normals = []
    values = []
    for z, clusters, pad in stations:
        ring, n = _envelope(clusters)
        cap = ring + n * (5.0 + pad)
        inner.append(np.c_[ring, np.full(len(ring), z)])
        outer.append(np.c_[cap, np.full(len(cap), z)])
        normals.append(n)
        values.append(z)
    f = _spans(len(ring), len(outer))
    casting.mesh(CAST, outer, f)
    casting.mesh(DARK, inner, f[:, ::-1])
    for end, sign in [(0, -1), (-1, 1)]:
        casting.mesh(
            MILL,
            [outer[end], inner[end]],
            _spans(len(ring), 2)[:, ::sign],
            np.tile([0.0, 0.0, sign], (len(ring) * 2, 1)),
        )
    # Longitudinal flutes and reinforced transverse bands are integral
    # to the casting. Leave the sealing faces and bosses clear.
    if rails:
        for index in range(0, len(ring), 8):
            line = np.array([row[index] for row in outer])
            normal = normals[0][index]
            a = np.arange(8) * tau / 8
            points = line[:, None, :] + 2.7 * np.stack((np.cos(a), np.sin(a), np.zeros_like(a)), 1)
            casting.mesh(CAST, points, _spans(8, len(line)))
            for row, sign in ((points[0], -1), (points[-1], 1)):
                casting.face(CAST, row[0, 2], sign, [row[:, :2].copy()])
    for index in flange:
        for j in range(3, len(ring), 8):
            center = outer[index][j, :2] - 5.5 * normals[index][j]
            z = values[index]
            casting.spindle(MILL, center, [(z - 1, 5), (z, 5.8), (z + 0.7, 5.8)], 20)
            casting.spindle(CHROME, center, [(z - 4.8, 3.8), (z - 4.3, 4.4), (z - 1, 4.4)], 6)
    return [t[:, :2] for t in (inner[0], inner[-1], outer[0], outer[-1])]


def _tower_base(outer):
    # The upper deck of the case supports the shift tower above the rails.
    q = np.arange(48) * tau / 48

    def corners(x):
        return np.sign(x) * abs(x) ** 0.28

    rings = []
    for y, scale in [(486, 0.87), (489, 0.92), (491, 0.98), (494, 1.0), (495, 0.95)]:
        rings.append(
            np.c_[
                1438 + 44 * scale * corners(np.cos(q)),
                np.full(len(q), y),
                -292 - 46 * scale * corners(np.sin(q)),
            ]
        )
    outer.mesh(CAST, rings, _spans(len(q), len(rings)))
    for i, sign in ((0, -1), (-1, 1)):
        k = np.arange(len(q))
        f = np.c_[k, np.roll(k, -1), np.full(len(q), len(k))]
        v = np.vstack((rings[i], rings[i].mean(0)))
        outer.mesh(MILL, v, f[:, ::sign], np.tile([0.0, sign, 0.0], (len(v), 1)))


def _end_plates(end, drive, counter):
    # Annular bosses, plugs and fasteners under the two end bearings.
    for center, diameter in [(drive, 55.0), (counter, 50.0)]:
        r = diameter * 0.5
        end.drum(CAST, center, r - 4, r, -443.5, -439.7, 0.64, 48)
        end.spindle(DARK, center, [(-441.7, r - 5), (-440, r - 4)], 48)
        end.spindle(MILL, center, [(-443.0, 10.0), (-442.4, 11.0), (-441.5, 11.0)], 32)
        end.spindle(CHROME, center, [(-446, 6.1), (-445.5, 6.8), (-443, 6.8)], 6)
        for loc in _circle(center, r + 3.1, 4, pi * 0.25):
            end.spindle(MILL, loc, [(-442, 4.7), (-440, 5.0)], 20)
            end.spindle(HARDENED, loc, [(-445, 3.3), (-444, 3.7), (-442, 3.7)], 6)


def _casting(car, drive, counter, diff):
    """Three housing sections plus two axial apertures for the CV stubs."""
    for p in list(car):
        if p.name == PREFIX + "Case_EndCover":
            remove_part(car, p)
        elif p.name == PREFIX + "Case_Outer":
            remove_part(car, p)
        elif p.name == PREFIX + "Case_Clutch":
            # Retain the release bearing, forged fork, slave and pipe.
            if p.mat in (MACHINED, FORGED):
                continue
            if p.mat in (MILL, RUBBER, DARK, CHROME):
                tri = p.v[p.f]
                mask = (tri[:, :, 1].min(1) > 484) & (tri[:, :, 2].max(1) < -93)
                if p.mat == MILL:
                    mask = (tri[:, :, 2].min(1) > -145) & (tri[:, :, 2].max(1) < -111)
                if mask.any():
                    ids, f = np.unique(p.f[mask], return_inverse=True)
                    p.f = f.reshape(-1, 3)
                    p.v, p.n = p.v[ids], p.n[ids]
                    p.uv = None
                    continue
            remove_part(car, p)
    # Bell and carrier. The narrower neck of the intermediate shaft exits
    # behind the clutch at a real opening rather than a solid casting cap.
    bell = Cluster()
    nose = _case_segment(
        bell,
        [
            (-92, [(drive, 98.8)], 0),
            (-34, [(drive, 98.8)], 0),
            (-30, [(drive, 98.8)], 4),
            (-20.1, [(drive, 98.8)], 4),
        ],
        [2],
    )
    rear = [(drive, 59), (counter, 70), (diff, 68.7)]
    case = _case_segment(
        bell,
        [
            (-184, rear, 6),
            (-177, rear, 0),
            (-150, [(drive, 69), (counter, 39), (diff, 68.7)], 0),
            (-135, [(drive, 79), (counter, 36), (diff, 57)], 0),
            (-109, [(drive, 91), (diff, 46)], 0),
            (-92, [(drive, 99.5), (diff, 42)], 0),
        ],
    )
    bell.face(CAST, -92, 1, [case[1], nose[0], _circle(diff, 18.5)])
    bell.drum(CAST, diff, 18.5, 23.0, -93, -85)
    bell.drum(RUBBER, diff, 15.2, 19.0, -84.9, -82.4)
    # Cast ear joining the hydraulic slave to the upper bellhousing.
    ear, _ = _envelope([([1483.0, 478.0], 10.0), ([1514.0, 523.0], 14.0)], 44)
    bell.wall(CAST, ear, -157.0, -144.0)
    for sign, z in [(-1, -157.0), (1, -144.0)]:
        bell.face(CAST, z, sign, [ear, _circle([1514.0, 523.0], 13.6, 32)])
    bell.spindle(CAST, [1492.0, 493.0], [(-170, 8.0), (-165, 13.0), (-122, 13.0), (-114, 10.0)], 28)
    bell.install(car, "Pivot_Trans_Case_Clutch", "Case_Clutch")
    # Include the swept space of each moving rail and its support yoke,
    # including the wider reverse fork on the front side of the gearbox.
    rails = [([1412.0, 470.0], 13), ([1440.0, 476.0], 13), ([1468.0, 470.0], 13)]
    front = rails + [([1488.0, 459.0], 14), ([1486.0, 375.0], 20)]
    wide = rear + front
    outer = Cluster()
    envelope = [(drive, 54), (counter, 52)] + rails
    small = _case_segment(
        outer,
        [
            (-417, envelope, 5),
            (-411, envelope, 0),
            (-393, envelope, 0),
            (-390, envelope, 3),
            (-387, envelope, 0),
            (-359, envelope, 0),
            (-356, envelope, 3),
            (-353, envelope, 0),
            (-318, envelope, 0),
        ],
    )
    main = [(drive, 54), (counter, 58), (diff, 22)] + front
    back = _case_segment(
        outer,
        [
            (-318, [(c, r + 3.0) for c, r in main], 0),
            (-302, main, 0),
            (-280, main, 0),
            (-276, main, 3),
            (-272, main, 0),
            (-247, main, 0),
            (-222, [(drive, 55), (counter, 69), (diff, 25)] + front, 0),
            (-214, [(drive, 55), (counter, 69), (diff, 30)] + front, 3),
            (-193, wide, 0),
            (-190, wide, 6),
            (-184, wide, 6),
        ],
        [9],
    )
    outer.face(CAST, -318, -1, [back[0], small[0], _circle(diff, 14.0)])
    outer.drum(CAST, diff, 14, 19, -323, -318)
    outer.drum(RUBBER, diff, 12.5, 16, -325, -323.1)
    _tower_base(outer)
    outer.install(car, "Pivot_Trans_Case_Outer", "Case_Outer")
    end = Cluster()
    dome = [(drive, 37), (counter, 34)]
    closed = _case_segment(
        end,
        [
            (-440, dome, 0),
            (-432, [(drive, 47), (counter, 44)], 0),
            (-425, envelope, 0),
            (-423, envelope, 5),
            (-417, envelope, 5),
        ],
        [3],
    )
    end.face(CAST, -440, -1, [closed[0]])
    _end_plates(end, drive, counter)
    end.install(car, "Pivot_Trans_Case_EndCover", "Case_EndCover")


def apply(car):
    names = [
        "InputShaft",
        "CounterShaft",
        "ReverseIdler",
        "FinalDrive_LSD",
        "Gear_Out1",
        "Gear_Out2",
        "Gear_OutRev",
        "Gear_In3",
        "Gear_In4",
        "Gear_In5",
        "Gear_In6",
    ]
    groups = {key: Cluster() for key in names}
    drive, counter, idler, diff = [origin(car, SPIN + key)[:2] for key in names[:4]]
    replace = {PREFIX + k for k in names}
    for p in list(car):
        if p.name in replace or (
            p.name.startswith(PREFIX + "Gear_") and p.name.endswith("_machined_lands")
        ):
            remove_part(car, p)
    _bearings(car, diff, idler)
    _axle(car, diff)
    stub = Cluster()
    stub.drum(HARDENED, diff, 11.9, 17.0, -455.0, -447.0)
    stub.install(car, SPIN + "Axle_L", "CVAxle_L")
    _casting(car, drive, counter, diff)
    inp = groups["InputShaft"]
    out = groups["CounterShaft"]
    inp.spindle(
        HARDENED,
        drive,
        [
            (-420, 8),
            (-419, 12),
            (-405, 12),
            (-404, 13.5),
            (-193, 13.5),
            (-191, 14),
            (-178, 14),
            (-175, 12.5),
            (-92, 12.5),
            (-88, 11.5),
            (-46, 11.5),
            (-44, 7.5),
            (-11.4, 7.5),
            (-11, 7),
        ],
    )
    for c in _circle(drive, 11.8, 12):
        inp.spindle(MACHINED, c, [(-86, 1), (-85.5, 1.35), (-48.5, 1.35), (-48, 1)], 8)
    out.spindle(
        HARDENED,
        counter,
        [
            (-420, 8),
            (-419, 12),
            (-405, 12),
            (-404, 13.5),
            (-194, 13.5),
            (-192, 13),
            (-176, 13),
            (-174, 12),
            (-152, 12),
            (-150, 10.5),
            (-136.5, 10.5),
            (-136, 10),
        ],
    )
    for i, (z, width) in enumerate(STATIONS, 1):
        na, nb = TEETH[str(i)]
        m = 2 * np.linalg.norm(drive - counter) / (na + nb)
        phase = 0.15 * i
        other = mate(drive, na, phase, counter, nb)
        a = inp if i < 3 else groups["Gear_In" + str(i)]
        b = out if i >= 3 else groups["Gear_Out" + str(i)]
        _journal(a, drive, -z, width, na, m, phase, -18, i >= 3)
        _journal(b, counter, -z, width, nb, m, other, 18, i < 3)
    _reverse(car, drive, counter, idler, groups)
    pin, ring = TEETH["final"]
    m = 2 * np.linalg.norm(counter - diff) / (pin + ring)
    _journal(out, counter, -163, 18, pin, m, 0.1, 16, shaft=12.0)
    phase = mate(counter, pin, 0.1, diff, ring)
    lsd = groups["FinalDrive_LSD"]
    lsd.gear(diff, -163, ring, m, 18, phase, -16, 52.0, web=False)
    _differential(lsd, diff)
    for name, obj in groups.items():
        obj.install(car, SPIN + name, name)
