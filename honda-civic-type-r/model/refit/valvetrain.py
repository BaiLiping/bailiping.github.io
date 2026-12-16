"""K20C1 valve train and silent chain in world millimetres, X forward and Y up.

Keep both cam phasers fixed, modelling the exhaust rockers locked together
on the centre lobe. The cam envelope comes from the roller motion below.
Hardware sections and timing angles are illustrative, not service data.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.spatial.transform import Rotation
from mapbox_earcut import triangulate_float64
from mechanics import add_mesh, add_pivot, remove_part, shift_pivot, node

PI = np.pi
TAU = 2 * PI
X = 1440.0
CHAIN_Z = 425.0
CAM_Y = 742.5
CRANK_Y = 415.0
CAM_X = 55.0
CYL = (351.0, 257.0, 163.0, 69.0)
FIRE = (0.0, 3 * PI, PI, 2 * PI)
HEAD = "Pivot_Engine_Head"
CRANK = "Pivot_Spin_Crankshaft"
CAM = "Pivot_Spin_Cam_"
CAST = "Mat_Engine_Cast_Aluminum"
AL = "Mat_Engine_Machined_Aluminum"
STEEL = "Mat_Engine_Forged_Steel"
GEAR = "Mat_Gear_Machined_Steel"
GOLD = "Mat_Engine_Copper_Bronze"
DARK = "Mat_Aero_Matte_Black"
BRIGHT = "Mat_Mirror_Chrome"
ZAX = (0, 0, 1)
YAX = (0, 1, 0)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def circle(n, r=1.0):
    a = TAU * np.arange(n) / n
    return r * np.c_[np.cos(a), np.sin(a)]


def plane(axis):
    k = unit(np.array(axis, float))
    d = np.eye(3)[np.argmin(abs(k))]
    u = unit(np.cross(d, k))
    return np.array([u, np.cross(k, u), k])


def rot(angle):
    return Rotation.from_rotvec([0, 0, angle]).as_matrix()


class Mesh:
    """Batch pieces of one finish into a primitive on the owning pivot."""

    def __init__(self):
        self.items = []

    def append(self, v, n, f, tint=1.0):
        self.items.append(
            (np.asarray(v), np.asarray(n), np.asarray(f, 'i'), np.broadcast_to(tint, (len(v), 3)))
        )

    def pack(self):
        v, n, f, c = zip(*self.items)
        offset = np.cumsum([0] + [len(a) for a in v])
        return np.vstack(v), np.vstack(n), np.vstack([a + b for a, b in zip(f, offset)]), np.vstack(c)

    def send(self, car, parent, name, mat, transform=None, colors=False):
        v, n, f, c = self.pack()
        if transform is not None:
            v, n = transform(v, n)
        tint = np.clip(np.rint(255 * c), 0, 255).astype('u1') if colors else None
        return add_mesh(car, parent, 'Civic_Eng_' + name, mat, v, n, f, colors=tint)

    def lathe(self, o, axis, profile, count=24, tint=1.0, flat=False):
        """Profile of (distance along the axis, radius), near end to far end."""
        basis = plane(axis)
        scale = circle(count)
        a = np.arange(count)
        b = np.roll(a, -1)
        for (z0, r0), (z1, r1) in zip(profile, profile[1:]):
            if r0 == r1 == 0:
                continue
            directions = unit(np.c_[scale * (z1 - z0), np.full(count, r0 - r1)])
            if flat:
                # Duplicate the corners of hex heads so wrench flats stay planar.
                v = np.c_[
                    np.tile(scale, (2, 1)) * np.repeat([r0, r1], count)[:, None],
                    np.repeat([z0, z1], count),
                ]
                vertices = v[np.c_[a, b, b + count, a + count]].reshape(-1, 3)
                normal = np.repeat(unit(directions + np.roll(directions, -1, 0)), 4, axis=0)
                f = (4 * a[:, None, None] + np.array([[0, 1, 2], [0, 2, 3]])).reshape(-1, 3)
                if r0 == 0:
                    f = f[1::2]
                if r1 == 0:
                    f = f[::2]
            elif r0 == 0 or r1 == 0:
                z, r = (z0, r0) if r0 else (z1, r1)
                vertices = np.vstack((np.c_[scale * r, np.full(count, z)], [0, 0, z0 if r0 == 0 else z1]))
                normal = np.vstack((directions, directions[0]))
                f = np.c_[a, b, np.full(count, count)]
                if not r0:
                    f = f[:, ::-1]
            else:
                vertices = np.vstack(
                    (np.c_[scale * r0, np.full(count, z0)], np.c_[scale * r1, np.full(count, z1)])
                )
                normal = np.tile(directions, (2, 1))
                f = np.vstack((np.c_[a, b, b + count], np.c_[a, b + count, a + count]))
            self.append(vertices @ basis + o, normal @ basis, f, tint)

    def shaft(self, a, b, r, count=20, bore=0.0, tint=1.0, flat=False):
        along = np.subtract(b, a)
        h = np.linalg.norm(along)
        prof = [(0, bore), (0, r), (h, r), (h, bore)]
        if bore:
            prof.append((0, bore))
        self.lathe(a, along, prof, count, tint, flat)

    def extrude(self, outline, z0, z1, holes=(), smooth=False, tint=1.0, frame=None):
        """Cut real openings in the deck, ears and cam lobes."""
        loops = []
        for i, path in enumerate([outline, *holes]):
            p = np.asarray(path, float)
            if (np.cross(p, np.roll(p, -1, axis=0)).sum() > 0) != (i == 0):
                p = p[::-1]
            loops.append(p)
        ends = np.cumsum([len(x) for x in loops]).astype('u4')
        poly = np.vstack(loops)
        caps = triangulate_float64(poly, ends).reshape(-1, 3)

        def emit(v, n, f):
            if frame is not None:
                v, n = v @ frame, n @ frame
            self.append(v, n, f, tint)

        for sign, z in [(-1, z0), (1, z1)]:
            emit(
                np.c_[poly, np.full(len(poly), z)], np.tile([0, 0, sign], (len(poly), 1)), caps[:, ::sign]
            )
        for path in loops:
            q = np.roll(path, -1, axis=0)
            norm = unit(np.c_[(q - path)[:, 1], (path - q)[:, 0], np.zeros(len(q))])
            if smooth:
                s = unit(norm + np.roll(norm, 1, axis=0))
                normals = np.stack((s, np.roll(s, -1, 0), np.roll(s, -1, 0), s), axis=1).reshape(-1, 3)
            else:
                normals = np.repeat(norm, 4, axis=0)
            v = np.c_[
                np.stack((path, q, q, path), 1).reshape(-1, 2), np.tile([z0, z0, z1, z1], len(path))
            ]
            f = (4 * np.arange(len(path))[:, None, None] + np.array([[0, 1, 2], [0, 2, 3]])).reshape(
                -1, 3
            )
            emit(v, normals, f)

    def box(self, lo, hi, bevel=1.0):
        x, y, z = lo
        X1, Y1, Z1 = hi
        b = min(bevel, (X1 - x) / 3, (Y1 - y) / 3)
        self.extrude(
            [
                [x + b, y],
                [X1 - b, y],
                [X1, y + b],
                [X1, Y1 - b],
                [X1 - b, Y1],
                [x + b, Y1],
                [x, Y1 - b],
                [x, y + b],
            ],
            z,
            Z1,
        )

    def tube(self, pts, r, count=9):
        tangent = unit(np.gradient(pts, axis=0))
        v = unit(np.cross(tangent, [0, 1, 0]))
        w = np.cross(tangent, v)
        u = circle(count)
        n = v[:, None] * u[None, :, 0, None] + w[:, None] * u[None, :, 1, None]
        vertices = pts[:, None] + r * n
        idx = np.arange(len(pts) * count).reshape(-1, count)
        a, b = idx[:-1].ravel(), np.roll(idx[:-1], -1, axis=1).ravel()
        f = np.vstack((np.c_[a, b, a + count], np.c_[a + count, b, b + count]))
        self.append(vertices.reshape(-1, 3), n.reshape(-1, 3), f)
        for i, sign in [(0, -1), (-1, 1)]:
            p = np.vstack((vertices[i], pts[i]))
            j = np.arange(count)
            faces = np.c_[j, np.roll(j, -1), np.full(count, count)]
            self.append(p, np.tile(sign * tangent[i], (count + 1, 1)), faces[:, ::sign])


def drive_layout():
    """The straight spans are external tangents of the pitch circles.

    Count pitches as chords on each wrap, and as Euclidean distances on
    straights. Solve a common pitch against both fixed cam centre distances.
    """
    # 14401-RPY-G01 (176 links) and 13620-5A2-A01 (23 primary teeth).
    # Fit the pitch to the assembled shaft positions in the car.
    # This is an inferred pitch, independent of any factory installation data.
    cam_teeth, crank_teeth, links = 46, 23, 176
    h = CAM_Y - CRANK_Y
    d = np.hypot(CAM_X, h)

    def solve(pitch):
        r, R = pitch / (2 * np.sin(PI / np.array([crank_teeth, cam_teeth])))
        beta = np.arctan2(CAM_X, h) + np.arcsin((R - r) / d)
        top = 2 * CAM_X / pitch
        side = np.sqrt(d * d - (R - r) ** 2) / pitch
        upper = (PI / 2 + beta) * cam_teeth / TAU
        lower = (PI - 2 * beta) * crank_teeth / TAU
        return r, R, beta, np.array([top, upper, side, lower, side, upper])

    pitch = brentq(lambda p: solve(p)[3].sum() - links, 4, 8)
    r, R, beta, spans = solve(pitch)
    v = np.array([np.cos(beta), -np.sin(beta)])
    A = np.array([X - CAM_X, CAM_Y])
    B = np.array([X + CAM_X, CAM_Y])
    C = np.array([X, CRANK_Y])
    layouts = [
        (A + [0, R], B + [0, R]),
        (B, R, PI / 2, cam_teeth),
        (B + R * v, C + r * v),
        (C, r, -beta, crank_teeth),
        (C + r * v * [-1, 1], A + R * v * [-1, 1]),
        (A, R, PI + beta, cam_teeth),
    ]
    sections = []
    start = 0.0
    for segment, length in zip(layouts, spans):
        obj = dict(start=float(start), length=float(length))
        if len(segment) == 2:
            obj.update(a=segment[0].tolist(), b=segment[1].tolist())
        else:
            c, radius, angle, k = segment
            obj.update(center=c.tolist(), radius=float(radius), angle=float(angle), teeth=k)
        start += length
        sections.append(obj)
    return dict(
        pitch=pitch,
        links=links,
        crankTeeth=crank_teeth,
        camTeeth=cam_teeth,
        z=CHAIN_Z,
        sections=sections,
        origin=[1440, 690, 210],
        valves=[],
    )


def pin(timing, i):
    v = i % timing['links']
    for section in reversed(timing['sections']):
        q = v - section['start']
        if q >= 0:
            break
    if 'a' in section:
        xy = section['a'] + np.subtract(section['b'], section['a']) * (q / section['length'])
    else:
        ang = section['angle'] - TAU * q / section['teeth']
        xy = section['center'] + section['radius'] * np.array([np.cos(ang), np.sin(ang)])
    return np.r_[xy, timing['z']]


def _chain(car, timing):
    # Alternating toothed leaves, outer guide plates and bright transverse
    # pins. The paired inner teeth straddle a sprocket tooth at each pitch.
    pitch = timing['pitch']
    packets = []
    for parity in (0, 1):
        m = Mesh()
        rows = (-2.33, 0, 2.33) if parity == 0 else (-1.16, 1.16)
        tooth = [
            [-1.45, 0.3],
            [-0.65, -3.15],
            [0.65, -3.15],
            [1.16, -0.92],
            [pitch - 1.16, -0.92],
            [pitch - 0.65, -3.15],
            [pitch + 0.65, -3.15],
            [pitch + 1.45, 0.3],
            [pitch + 1.0, 1.95],
            [-1.0, 1.95],
        ]
        for k in rows:
            m.extrude(tooth, k - 0.49, k + 0.49, tint=0.7)
        for side in (-1, 1):
            z = side * (4.04 + 1.12 * parity)
            angle = np.linspace(-PI / 2, PI / 2, 8)
            cap = 2.25 * np.c_[np.cos(angle), np.sin(angle)]
            m.extrude(np.vstack((cap + [pitch, 0], -cap)), z - 0.45, z + 0.45, tint=0.65 + 0.26 * parity)
        m.lathe(
            [0, 0, 0],
            ZAX,
            [
                (-6.3, 0),
                (-6.3, 1.15),
                (-6.04, 1.40),
                (-5.65, 1.40),
                (-5.65, 1.00),
                (5.65, 1.00),
                (5.65, 1.40),
                (6.04, 1.40),
                (6.3, 1.15),
                (6.3, 0),
            ],
            10,
        )
        packets.append(m)
    for i in range(timing['links']):
        a, b = pin(timing, i), pin(timing, i + 1)
        t = np.arctan2(*(b - a)[1::-1])
        suffix = f'{i:03}'
        group = 'Pivot_Engine_Chain_' + suffix
        add_pivot(car, HEAD, group, a)
        tr = lambda v, n: (a + v @ rot(t).T, n @ rot(t).T)
        material = GOLD if i in timing['marks'] else AL
        packets[i % 2].send(car, group, 'TimingChain_' + suffix, material, tr, colors=True)


def _sprockets(car, timing):
    timing['marks'] = []
    for entry, group, label in [
        (1, CAM + 'Exhaust', 'Camshaft_Exhaust_Phaser'),
        (3, CRANK, 'Crankshaft_Sprocket'),
        (5, CAM + 'Intake', 'Camshaft_Intake_Phaser'),
    ]:
        path = timing['sections'][entry]
        x, y = path['center']
        k, r = path['teeth'], path['radius']
        # A link's two tooth pockets line up with the two pin centres.
        offset = path['angle'] + TAU * (path['start'] - 0.5) / k
        # Relieve the flanks more on the tighter crank wrap so the leaves
        # can enter the straight span without striking the next tooth.
        relief = 0.027 if group == CRANK else 0.069
        flank = np.array([0.136, 0.184, 0.27, 0.32]) + relief
        angle = offset + TAU * (np.arange(k)[:, None] + np.r_[-flank[::-1], flank]) / k
        radius = r - np.array([3.95, 3.8, 1.91, 1.59, 1.59, 1.91, 3.8, 3.95])
        outline = np.c_[(np.cos(angle) * radius).ravel(), (np.sin(angle) * radius).ravel()] + [x, y]
        gear = Mesh()
        bore = 14.7 if group == CRANK else 10.1
        holes = [circle(36, bore) + [x, y]]
        if group != CRANK:
            for c in circle(6, 31.8):
                holes.append(circle(18, 3.35) + [x, y] + c)
        gear.extrude(outline, 421.8, 428.2, holes)
        gear.send(car, group, label, GEAR)
        housing, bolts = Mesh(), Mesh()
        if group == CRANK:
            housing.lathe(
                [x, y, 410],
                ZAX,
                [(0, 0), (0, 15.5), (9, 15.5), (10, 14.7), (31, 14.7), (33, 15.5), (49, 15.5), (49, 0)],
                48,
            )
            housing.send(car, group, label + '_Snout', STEEL)
        else:
            housing.lathe(
                [x, y, 428.2],
                ZAX,
                [
                    (0, 0),
                    (0, 28.2),
                    (1, 29.3),
                    (8, 29.3),
                    (9.5, 27.8),
                    (9.5, 16),
                    (11, 16),
                    (12, 14.5),
                    (12, 9),
                    (11, 8),
                    (11, 0),
                ],
                52,
            )
            housing.send(car, group, label + '_Drum', AL)
            for dx, dy in circle(5, 22):
                bolts.shaft([x + dx, y + dy, 437.7], [x + dx, y + dy, 440.7], 2.65, 6, flat=True)
            bolts.shaft([x, y, 439], [x, y, 444], 7.0, 6, flat=True)
            bolts.send(car, group, label + '_Bolts', STEEL)
        timing['marks'].append(round(path['start'] + path['length'] * 0.5))


def _guides(car, timing):
    pads, frame, bolts = Mesh(), Mesh(), Mesh()
    for i in (0, 2, 4):
        segment = timing['sections'][i]
        a, b = np.array(segment['a']), np.array(segment['b'])
        t = unit(b - a)
        n = np.array([-t[1], t[0]])
        p = a + t * (13 if i == 0 else 41)
        q = b - t * (13 if i == 0 else 41)

        def rail(m, z, d, e):
            m.extrude([p + n * d, q + n * d, q + n * e, p + n * e], 425 - z, 425 + z)

        rail(pads, 6.65, 2.65, 6.45)
        rail(frame, 4.4, 6.45, 12.0)
        for point in (p + 9.4 * n + 3 * t, q + 9.4 * n - 3 * t):
            bolts.shaft([*point, 408], [*point, 431], 2.4, 16)
            bolts.shaft([*point, 431], [*point, 433], 3.7, 6, flat=True)
        if i == 0:
            # Bridge the chain damper over the top of the bearing ladder.
            frame.box([1397, 767, 399], [1483, 794, 410])
            for px in (1407, 1473):
                frame.box([px - 6, 742, 398], [px + 6, 776, 410])
                frame.shaft([px, 792, 405], [px, 792, 419], 5.1, 18)
                bolts.shaft([px, 763, 410], [px, 763, 413], 4.7, 6, flat=True)
        if i == 2:
            joint = p * 0.69 + q * 0.31
            frame.shaft([*(joint + 12 * n), 425], [*(joint + 28 * n), 425], 5.4)
            pads.shaft([*(joint + 23 * n), 425], [*(joint + 46 * n), 425], 8.0)
            x, y = joint + 38 * n
            frame.box([x - 9, y - 14, 400], [x + 9, y + 14, 418])
            for dy in (-9, 9):
                bolts.shaft([x, y + dy, 418], [x, y + dy, 423], 4.0, 6, flat=True)
    pads.send(car, HEAD, 'TimingGuide_Slippers', DARK)
    frame.send(car, HEAD, 'TimingGuide_Rails', CAST)
    bolts.send(car, HEAD, 'TimingGuide_Bolts', GEAR)


# Rocker pivots are outboard of the lobes. Roller radius, pivot height
# and bank angle are chosen to clear the existing shroud and spark tubes.
PIVOT_H = 717.5
ARM = 25.0
ROLLER_R = 6.2
PAD_R = 4.2
SEAT_Y = 645.9
VALVE_X = 17.1
VALVE_ANGLE = np.radians(19.8)
PIVOT_X = CAM_X + ARM
PAD_H = 719.0
VALVE_LEN = (PAD_H - SEAT_Y) / np.cos(VALVE_ANGLE) - PAD_R
TIP_X = VALVE_X + (VALVE_LEN + PAD_R) * np.sin(VALVE_ANGLE)
SPRING_SEAT = 28.0
SPRING_H = VALVE_LEN - 7 - SPRING_SEAT
# Published full lobe heights. Exhaust uses one high centre profile and
# two shorter side profiles on a common locked follower assembly.
HEIGHTS = {'Intake': 34.172, 'Exhaust': 34.519, 'Low': 33.633}


def roller(angle):
    return np.stack(
        (
            ARM - ARM * np.cos(angle) - 5 * np.sin(angle),
            PIVOT_H - CAM_Y - ARM * np.sin(angle) + 5 * np.cos(angle),
        ),
        axis=-1,
    )


def sweep_for(height):
    floor = CAM_Y - PIVOT_H - 5 - ROLLER_R
    return brentq(lambda a: np.linalg.norm(roller(a)) - ROLLER_R + floor - height, 0.12, 0.43)


def rocker_angle(progress, peak, half, maximum):
    diff = (progress - peak + TAU) % (2 * TAU) - TAU
    return 0.5 * maximum * (1 + np.cos(PI * np.clip(diff / half, -1, 1)))


def travel(a):
    # Project the rounded follower pad's displacement along the stem.
    dx, dy = TIP_X - PIVOT_X, PAD_H - PIVOT_H
    return (dx * (1 - np.cos(a)) + dy * np.sin(a)) * np.sin(VALVE_ANGLE) + (
        dy * (1 - np.cos(a)) - dx * np.sin(a)
    ) * np.cos(VALVE_ANGLE)


def cam_profile(sign, peak, half, maximum, count=224):
    # In the rotating cam frame the roller centre traces an offset curve.
    # Subtract its radius along the local outward normal to obtain the
    # actual contact surface, including asymmetric rocker travel.
    q = TAU * np.arange(count) / count
    a = rocker_angle(2 * q, peak, half, maximum)
    x, y = roller(a).T
    path = np.c_[sign * x * np.cos(q) - y * np.sin(q), sign * x * np.sin(q) + y * np.cos(q)]
    tangent = np.roll(path, -1, axis=0) - np.roll(path, 1, axis=0)
    normal = unit(np.c_[tangent[:, 1], -tangent[:, 0]])
    return path - ROLLER_R * normal


def _timing(tag, cylinder):
    peak = (FIRE[cylinder] + (2.5 * PI if tag == 'Intake' else 1.5 * PI)) % (2 * TAU)
    half = np.radians(113.0 if tag == 'Intake' else 110.0)
    return peak, half, sweep_for(HEIGHTS[tag])


def _cams(car):
    for tag, sign in [('Intake', -1), ('Exhaust', 1)]:
        group = CAM + tag
        shift_pivot(car, group, [0, CAM_Y - 730, 0])
        x = X + sign * CAM_X
        steel, hubs, lobes = Mesh(), Mesh(), Mesh()
        steel.shaft([x, CAM_Y, -7], [x, CAM_Y, 428.2], 10.0, 36, 4.35)
        for z in [22.0, 116.0, 210.0, 304.0, 398.0]:
            hubs.shaft([x, CAM_Y, z - 9], [x, CAM_Y, z + 9], 11.95, 32, 10.0)
        for i, z in enumerate(CYL):
            peak, half, active = _timing(tag, i)
            stations = (-18.25, 18.25) if sign < 0 else (-18.25, 0.0, 18.25)
            for dz in stations:
                low = sign > 0 and dz != 0
                sweep = sweep_for(HEIGHTS['Low']) if low else active
                profile = cam_profile(sign, peak, half, sweep)
                width = 4.55 if low else 5.2
                lobes.extrude(
                    profile + [x, CAM_Y],
                    z + dz - width,
                    z + dz + width,
                    [circle(33, 10.05) + [x, CAM_Y]],
                    smooth=True,
                )
        steel.send(car, group, 'Camshaft_' + tag, STEEL)
        hubs.send(car, group, 'Camshaft_' + tag + '_Journals', AL)
        lobes.send(car, group, 'Camshaft_' + tag + '_Lobes', GEAR)


def _valves(car, timing):
    stationary = Mesh()
    guides, seats = Mesh(), Mesh()
    for tag, sign in [('Intake', -1), ('Exhaust', 1)]:
        d = np.array([sign * np.sin(VALVE_ANGLE), np.cos(VALVE_ANGLE), 0.0])
        head_r = 17.5 if sign < 0 else 14.5
        stem_r = 2.74 if sign < 0 else 2.735
        stationary.shaft([X + sign * PIVOT_X, PIVOT_H, 7], [X + sign * PIVOT_X, PIVOT_H, 409], 4.6, 24)
        for i, z in enumerate(CYL):
            profile = _timing(tag, i)
            initial = rocker_angle(0.0, *profile)
            lift = travel(initial)
            for suffix, dz in [('A', -18.25), ('B', 18.25)]:
                key = f'{tag}_{i+1}_{suffix}'
                pos = z + dz
                rest = np.array([X + sign * VALVE_X, SEAT_Y, pos])
                foot = rest - lift * d
                origin = np.array([X + sign * PIVOT_X, PIVOT_H, pos])
                info = dict(
                    key=key,
                    bank=sign,
                    peak=profile[0],
                    halfWidth=profile[1],
                    swing=profile[2],
                    axis=d.tolist(),
                    closed=rest.tolist(),
                    baseLift=lift,
                    baseSwing=initial,
                    rockerArm=[TIP_X - PIVOT_X, PAD_H - PIVOT_H],
                    springLength=SPRING_H,
                )
                timing['valves'].append(info)
                group = 'Pivot_Engine_Valve_' + key
                add_pivot(car, HEAD, group, foot)
                valve, cap = Mesh(), Mesh()
                valve.lathe(
                    foot,
                    d,
                    [
                        (0.6, 0),
                        (0.6, head_r * 0.51),
                        (0, head_r * 0.72),
                        (0, head_r - 0.6),
                        (0.63, head_r),
                        (1.4, head_r),
                        (2.9, head_r - 1.6),
                        (3.8, head_r * 0.55),
                        (5.6, 5.7),
                        (7.7, 3.8),
                        (10.5, stem_r),
                        (VALVE_LEN - 1.42, stem_r),
                        # The roller pad sweeps laterally over the valve tip.
                        (VALVE_LEN - 1.42, 5.25),
                        (VALVE_LEN - 0.25, 5.25),
                        (VALVE_LEN, 5.05),
                        (VALVE_LEN, 0),
                    ],
                    28,
                )
                cap.lathe(
                    foot,
                    d,
                    [
                        (VALVE_LEN - 7, stem_r),
                        (VALVE_LEN - 7, 11.9),
                        (VALVE_LEN - 4.9, 11.9),
                        (VALVE_LEN - 3.1, 7.8),
                        (VALVE_LEN - 3.1, 4.6),
                        (VALVE_LEN - 1.5, 4.6),
                        (VALVE_LEN - 1.5, stem_r),
                        (VALVE_LEN - 7, stem_r),
                    ],
                    22,
                )
                valve.send(car, group, 'Valve_' + key, GEAR)
                cap.send(car, group, 'Valve_Retainer_' + key, AL)
                # A hollow seat and guide leave a continuous path for the stem.
                guides.lathe(
                    rest,
                    d,
                    [
                        (21.0, 2.86),
                        (21.0, 5.2),
                        (25, 6.1),
                        (32, 6.1),
                        (32, 5.2),
                        (45, 5.2),
                        (46, 4.65),
                        (46, 2.86),
                        (21.0, 2.86),
                    ],
                    22,
                )
                seats.shaft(rest + 26 * d, rest + 28 * d, 12.0, 24, 6.2)
                seats.lathe(
                    rest,
                    d,
                    [
                        (1.5, head_r + 0.12),
                        (1.5, head_r + 0.72),
                        (4.5, head_r + 0.72),
                        (4.5, head_r - 1.9),
                        (3.5, head_r - 1.9),
                        (1.5, head_r + 0.12),
                    ],
                    32,
                )
                # A locally oriented pivot permits one-axis compression with
                # its base fixed on the head and the top following the retainer.
                base = rest + d * SPRING_SEAT
                group = 'Pivot_Engine_Spring_' + key
                pivot = add_pivot(car, HEAD, group, base)
                orientation = Rotation.from_rotvec([0, 0, -sign * VALVE_ANGLE])
                t = np.linspace(0, 1, 105)
                height = SPRING_H - lift
                coil = Mesh()
                pts = np.c_[
                    10.1 * np.cos(t * TAU * 5.45),
                    1.52 + (height - 3.04) * t,
                    10.1 * np.sin(t * TAU * 5.45),
                ]
                coil.tube(orientation.apply(pts) + base, 1.52, 8)
                spring = coil.send(car, group, 'ValveSpring_' + key, STEEL)
                spring.rotation = orientation.as_matrix()
                pivot['rotation'] = orientation.as_quat().tolist()
                group = 'Pivot_Engine_Follower_' + key
                add_pivot(car, HEAD, group, origin)
                arm, rollers = Mesh(), Mesh()
                tracks = [pos]
                if sign > 0 and suffix == 'A':
                    tracks.append(z)
                    arm.shaft(
                        [origin[0], origin[1], z - 18.25], [origin[0], origin[1], z + 18.25], 6.6, 18, 4.8
                    )
                for track in tracks:
                    rocker = [X + sign * PIVOT_X, PIVOT_H, track]
                    cam = [X + sign * CAM_X, 722.5, track]

                    def along(mesh, c, w, r, inner=0, count=20):
                        mesh.shaft(np.subtract(c, [0, 0, w]), np.add(c, [0, 0, w]), r, count, inner)

                    along(arm, rocker, 7.8, 7.6, 4.8)
                    # Allow 6 micrometres for faceting of the contact surface.
                    along(rollers, cam, 5.4, ROLLER_R - 0.006, 2.3, 64)
                    along(arm, cam, 8.4, 2.22)
                    for side in (-1, 1):
                        oy = track + 6.84 * side
                        a = np.array([X + sign * PIVOT_X, PIVOT_H, oy])
                        b = np.array([X + sign * CAM_X, 722.5, oy])
                        # Flat fork cheeks span the roller and heel bosses.
                        direction = unit((b - a)[:2])
                        normal = np.array([-direction[1], direction[0]])
                        end = np.array([X + sign * TIP_X, PAD_H]) if track == pos else b[:2]
                        heel = a[:2] + 4.9 * direction
                        hull = np.array(
                            [
                                heel + 5 * normal,
                                b[:2] + 3.6 * normal,
                                end,
                                b[:2] - 5.1 * normal,
                                heel - 5 * normal,
                            ]
                        )
                        arm.extrude(hull, oy - 1.18, oy + 1.18)
                    if track == pos:
                        shoe = [X + sign * TIP_X, PAD_H, track]
                        along(rollers, shoe, 7.9, PAD_R, 0, 26)
                turn = rot(sign * initial)
                move = lambda v, n: (origin + (v - origin) @ turn.T, n @ turn.T)
                arm.send(car, group, 'CamFollower_' + key, CAST, move)
                rollers.send(car, group, 'CamFollower_Roller_' + key, GEAR, move)
    guides.send(car, HEAD, 'CylinderHead_ValveGuides', GOLD)
    seats.send(car, HEAD, 'CylinderHead_ValveSeats', AL)
    stationary.send(car, HEAD, 'CylinderHead_RockerShafts', GEAR)


def _casting(car):
    # The lower deck is pierced for four 86 mm bores. Two inclined faces
    # inside each chamber meet the turned seats, leaving the full valve
    # throat open while the valve travels.
    deck, case, caps, bolts, plug, ports = Mesh(), Mesh(), Mesh(), Mesh(), Mesh(), Mesh()
    frame = np.array([[1.0, 0, 0], [0.0, 0, -1.0], [0, 1.0, 0]])
    deck.extrude(
        [[1345, -409], [1535, -409], [1535, -4], [1345, -4]],
        638,
        639.1,
        [circle(64, 43.0) + [X, -z] for z in CYL],
        frame=frame,
    )
    for z in CYL:
        plug.lathe(
            [X, 650, z],
            YAX,
            [
                (0, 0),
                (0, 1.3),
                (2, 1.3),
                (2, 3.8),
                (7, 3.8),
                (7, 5.7),
                (17, 5.7),
                (18, 8),
                (22, 8),
                (23, 5.4),
                (55, 5.4),
                (55, 0),
            ],
            18,
        )
        caps.shaft([X, 672, z], [X, 721, z], 10.7, 28, 8.2)
        plug.shaft([X, 670, z], [X, 675, z], 7.9, 6, flat=True)
        for side in (-1, 1):
            # Two inclined seats and a shallow annular throat per bank.
            d = np.array([np.sin(VALVE_ANGLE) * side, np.cos(VALVE_ANGLE), 0])
            axis = np.array([np.cos(VALVE_ANGLE) * side, -np.sin(VALVE_ANGLE), 0])
            center = np.array([X + side * VALVE_X, SEAT_Y, z])
            throat = 15.65 if side < 0 else 12.65
            seat_h = 4.5
            edge = -(VALVE_X + np.sin(VALVE_ANGLE) * seat_h) / np.cos(VALVE_ANGLE)
            basis = np.stack((axis, [0, 0, -side], d))
            plate = Mesh()
            plate.extrude(
                [[edge, -47], [29, -47], [29, 47], [edge, 47]],
                seat_h,
                seat_h + 5,
                [circle(40, throat) + [0, dz] for dz in (-18.25, 18.25)],
                frame=basis,
            )
            v, n, f, _ = plate.pack()
            case.append(v + center, n, f)
            for dz in (-18.25, 18.25):
                o = center + [0, 0, dz]
                ports.lathe(
                    o,
                    d,
                    [
                        (9.5, throat),
                        (9.5, throat + 1.6),
                        (14, throat + 1.1),
                        (14, throat - 0.5),
                        (9.5, throat),
                    ],
                    32,
                )
            x = X + side * 94.0
            ports.shaft([x - side * 2, 675, z], [x + side * 8, 675, z], 20.0, 24, 16.0)
    # Exhaust collector adapter and hydraulic spool at the intake end.
    case.box([1535, 643, 103], [1572, 701, 317], 8)
    ports.shaft([1570, 673, 210], [1584, 673, 210], 32.0, 32, 24.0)
    case.shaft([1356, 675, -31], [1356, 722, -31], 17.5, 26)
    plug.shaft([1356, 722, -31], [1356, 738, -31], 12.0, 22)
    case.box([1344, 674, -30], [1368, 698, 7])
    for side in (-1, 1):
        cx = X + side * CAM_X
        xo = X + side * 93.0
        # Side walls include four real circular port windows.
        plane_yz = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
        case.extrude(
            [[639, 4], [639, 411], [725, 411], [725, 4]],
            xo - 3,
            xo + 3,
            [circle(32, 16.0) + [675, z] for z in CYL],
            frame=plane_yz,
        )
        # Machine the guides into inclined spring platforms with open
        # stem holes. Position them concentrically with the turned bronze.
        pad = Mesh()
        tilt = -side * VALVE_ANGLE
        axis = rot(tilt)[:, 1]
        roots = np.array([X + side * VALVE_X, SEAT_Y, 0]) + 26 * axis
        pad.extrude(
            [[-14, -397], [14, -397], [14, -23], [-14, -23]],
            -5.0,
            0.0,
            [circle(20, 6.35) + [0, -z - dz] for z in CYL for dz in (-18.25, 18.25)],
            frame=frame,
        )
        v, n, f, _ = pad.pack()
        case.append(v @ rot(tilt).T + roots, n @ rot(tilt).T, f)
        for z in (22.0, 116.0, 210.0, 304.0, 398.0):
            a, b = sorted([roots[0], cx])
            case.box([a - 5, 655, z - 5], [b + 5, 677, z + 5])
        case.box([xo - 5, 724, 4], [xo + 5, 738, 411])
        caps.box([xo - 5, 738, 4], [xo + 5, 740.5, 411])
        for z in (22.0, 116.0, 210.0, 304.0, 398.0):
            caps.shaft([cx, CAM_Y, z - 8], [cx, CAM_Y, z + 8], 18.6, 40, 12.08)
            case.box([cx - 13, 661, z - 7], [cx + 13, 727, z + 7], 3.0)
            case.box([min(cx, xo), 694, z - 6], [max(cx, xo), 708, z + 6], 2.0)
            # Rocker shaft journal over the toothed timing end and each web.
            ox = X + side * PIVOT_X
            case.shaft([ox, PIVOT_H, z - 8], [ox, PIVOT_H, z + 8], 9.5, 22, 4.78)
            for dx in (-17.7, 17.7):
                bx = cx + dx
                caps.box([bx - 4.1, 722, z - 5], [bx + 4.1, 750, z + 5])
                bolts.shaft([bx, 750, z], [bx, 751, z], 5.3, 18)
                bolts.shaft([bx, 751, z], [bx, 755, z], 4.7, 6, flat=True)
            case.box([xo - 7, 643, z - 4], [xo + 7, 718, z + 4])
        # Blend the lower shelf into the outside faces, with room in the
        # centre for the seat inserts and moving valve discs.
        a, b = sorted([X + side * 43, X + side * 91])
        case.box([a, 639.1, 5], [b, 651, 410])
    # Timing end ribs support the bridge and fill the space between the
    # phasers without covering either exposed run of the chain.
    for sign in (-1, 1):
        for k in range(3):
            x = 1440 + sign * (21 + k * 26)
            case.box([x - 3, 644, 410], [x + 3, 709, 414])
        for h in (651, 700):
            bolts.shaft([1440 + sign * 44, h, 411], [1440 + sign * 44, h, 416], 5.4, 6, flat=True)
    case.box([1402, 697, 396], [1478, 748, 406])
    for z in [1.5, 407.0]:
        case.box([1345, 639, z - 3], [1535, 712, z + 3])
    for z in [22, 116, 210, 304, 398]:
        case.box([1351, 648, z - 4], [1529, 669, z + 4], 2)
        for x in (1363.0, 1517.0):
            bolts.shaft([x, 669, z], [x, 677, z], 6.9, 6, flat=True)
    deck.send(car, HEAD, 'CylinderHead_Deck', AL)
    case.send(car, HEAD, 'CylinderHead', CAST)
    caps.send(car, HEAD, 'CylinderHead_BearingLadder', AL)
    bolts.send(car, HEAD, 'CylinderHead_Fasteners', GEAR)
    plug.send(car, HEAD, 'CylinderHead_SparkPlugs', STEEL)
    ports.send(car, HEAD, 'CylinderHead_Ports', AL)


def _shroud(car):
    # The old cover and flange were solid slabs through both rotating cams.
    # Keep the original painted shroud and bolt heads, replacing only the
    # buried backing with an open skirt and a perimeter rail.
    from tail import _islands

    for p in car:
        if p.name != 'Civic_Eng_ValveCover' or p.mat not in (
            'Mechanical | tube',
            'Mechanical | darksteel',
        ):
            continue
        island = _islands(p)
        keep = island != island[p.v[:, 1].argmin()]
        p.f = (np.cumsum(keep) - 1)[p.f[keep[p.f].all(1)]]
        p.v, p.n = p.v[keep], p.n[keep]
    rail, side = Mesh(), Mesh()
    for x in (1345.0, 1535.0):
        rail.box([x - 8, 738, -23], [x + 8, 744, 414])
        side.box([x - 6, 744, -21], [x + 6, 792.5, 414])
    side.box([1344, 742, -22], [1536, 792.5, -14])
    rail.box([1340, 738, -24], [1540, 744, -13])
    # Loose clearance at the timing end leaves room for the guide bridge.
    side.box([1336, 767, -19], [1544, 782, 390])
    cover = 'Pivot_Engine_ValveCover'
    rail.send(car, cover, 'ValveCover_Gasket', DARK)
    side.send(car, cover, 'ValveCover_CamGallery', 'Mechanical | darksteel')


def apply(car):
    for p in list(car):
        if p.name in (
            'Civic_Eng_CylinderHead',
            'Civic_Eng_Camshaft_Exhaust',
            'Civic_Eng_Camshaft_Intake',
        ):
            remove_part(car, p)
    timing = drive_layout()
    _shroud(car)
    _casting(car)
    _cams(car)
    _valves(car, timing)
    _sprockets(car, timing)
    _chain(car, timing)
    _guides(car, timing)
    node(car, HEAD).setdefault('extras', {})['timing'] = timing
