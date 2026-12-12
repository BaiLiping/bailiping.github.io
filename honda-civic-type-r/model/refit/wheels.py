"""Rebuild FK8 running gear around the calibrated Honda studio wheel centers.

Dimensions in full-size mm. Local z is outboard on *both* sides. Keep the
steering and spin nodes separate so the calipers stay with the uprights.
"""
from copy import deepcopy

import numpy as np
from scipy.interpolate import PchipInterpolator


def _strip(points, loop=True, closed=False):
    """Connect successive rows, wrapping columns for a ring or tube."""
    rows, cols, _ = points.shape
    i, j = np.indices((rows if closed else rows - 1, cols if loop else cols - 1))
    u, v = (i + 1) % rows, (j + 1) % cols
    a, b, c, d = i*cols + j, u*cols + j, u*cols + v, i*cols + v
    faces = np.stack((a, b, c, a, c, d), -1).reshape(-1, 3)
    return points.reshape(-1, 3), faces


def _lathe(section, count=120, closed=False):
    r, z = np.asarray(section, float).T[:, :, None]
    theta = np.arange(count)*(2*np.pi/count)
    return _strip(np.stack((r*np.cos(theta), r*np.sin(theta), z+theta*0), -1), closed=closed)


def _turn(mesh, degrees, offset=(0, 0, 0)):
    points, faces = mesh
    angle = np.radians(degrees)
    c, s = np.cos(angle), np.sin(angle)
    return (points + offset) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]), faces


def _join(*meshes):
    offsets = np.cumsum([0]+[len(v) for v, f in meshes[:-1]])
    return (np.concatenate([v for v, f in meshes]),
            np.concatenate([f+o for o, (_, f) in zip(offsets, meshes)]).astype(np.int32))


def _normals(v, f):
    # Angle-weighted normals keep the wide planar faces free of bevel shading.
    n = np.zeros_like(v)
    a, b, c = v[f].transpose(1, 0, 2)
    cross = np.cross(b-a, c-a)
    area = np.linalg.norm(cross, axis=1)
    cross /= np.maximum(area[:, None], 1e-12)
    for k in range(3):
        angle = np.arctan2(area, ((b-a)*(c-a)).sum(axis=1))
        np.add.at(n, f[:, k], cross*angle[:, None])
        a, b, c = b, c, a
    return n/np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def _spokes():
    # Rectified side views 00 and 18, folded around each of the five lug axes.
    # Radius, angles from the lug axis to both sides of one branch, face depth.
    # The outer edge peels away from the adjacent branch at the small opening,
    # then the two arms part around the larger, rounded opening at r = 116.
    stations = np.array([
        [32, 0, 36, 90], [40, 0, 36, 90], [55, 0, 36, 91], [63, 0, 36, 92],
        [67, 0, 36, 93], [68, 0, 32, 93.4], [71, 0, 29, 94.6],
        [79, 0, 25.8, 98], [91, 0, 22.8, 103.5], [103, 0, 20.7, 107.5],
        [115, 0, 19.2, 109.5], [116, 0, 19.1, 109.7],
        [117, 3.2, 19, 110], [120, 6, 18.9, 110.6],
        [127, 8.6, 18.8, 112], [137, 10.7, 19.3, 113],
        [154, 12.9, 20.5, 114], [181, 14.2, 21.2, 114.2],
        [210, 14.3, 21, 112.6], [240, 14.4, 20.6, 110.3],
        [253, 14.3, 20.9, 109.7], [261.5, 14.1, 21.2, 110.4],
    ])
    r = np.sort(np.r_[stations[:, 0], [36, 50, 60, 75, 85, 97, 110, 123, 132, 145, 167, 195, 225]])
    lo, hi, z = PchipInterpolator(stations[:, 0], stations[:, 1:])(r).T
    # Roll both margins and return the spokes to clear the stationary caliper.
    half = np.pi*r*(hi-lo)/360
    margin = np.minimum(half*.78, 6.5)
    ease = np.column_stack((np.clip((r-116)/11, 0, 1), np.clip((r-67)/10, 0, 1)))
    thick = np.interp(r, [32, 55, 75, 100, 115, 145, 220, 262], [23, 24, 27, 21, 21, 23, 25, 30])
    profile = []
    for side in (-1, 1):
        m = ease[:, int(side > 0)]
        rim = [(0, 0), (half-margin*m, .8*m), (half-.48*margin*m, 1.5*m),
               (half-1.1*m, 3.3*m), (half, 6*m), (half-.5, thick-2),
               (half-2, thick), (0, thick)]
        samples = rim if side == 1 else rim[::-1]
        for x, depth in samples[:-1]:
            phi = np.radians((lo+hi)/2)+side*x/r
            profile.append(np.stack((r*np.cos(phi), r*np.sin(phi), z-depth), 1))
    # Joining margins at r < 67 and 116 are internal. Use a single shared
    # centerline on the face and omit zero-width cells of the return.
    points = np.stack(profile, axis=1)
    v, f = _strip(points)
    a, b, c = v[f].transpose(1, 0, 2)
    f = f[np.linalg.norm(np.cross(b-a, c-a), axis=1) > 1e-6]
    active, index = np.unique(f, return_inverse=True)
    return v[active], index.reshape(-1, 3)


def _rim():
    barrel = _lathe([
        (244, 83), (245, 92), (250, 96), (251, 97), (251, 102),
        (254, 104), (257, 105), (261, 109.5), (263, 110.4),
        (265, 110.6), (271, 110.6), (273, 110), (274, 108),
        (274, 105), (266, 101), (256, 96), (254, 92), (254, -96),
        (261, -102), (263, -106), (263, -108), (262, -109),
        (253, -109), (251, -107), (250, -104), (245, -90),
        (244, -86), (244, -72), (239, -65), (223, -54), (217, -48),
        (214, -42), (214, -22), (217, -15), (233, 3), (240, 16), (244, 22),
    ], 144, True)
    center = _lathe([
        (1, 90.2), (25, 90.2), (26.5, 90), (27, 89), (28, 89), (29, 90),
        (33, 90), (35, 89.8), (35, 66), (33, 65), (1, 65),
    ], 72, True)
    arm, faces = _spokes()
    pair = _join((arm, faces), (arm*[1, -1, 1], faces[:, ::-1]))
    return _join(barrel, center, *[_turn(pair, angle) for angle in range(-90, 270, 72)])


def _tyre():
    # A continuous carcass. Three longitudinal channels are cut into the
    # crown itself, with the lateral sipes following each rounded shoulder.
    half = [(254, 93), (259, 100), (269, 105), (274, 106), (276, 109),
            (278, 114), (280, 116), (282, 116.5), (284, 116.8),
            (293, 120.8), (299, 122.3), (302, 122.5), (306, 122.1),
            (311, 120.8), (316, 118.4), (320, 115), (323, 110),
            (325, 104), (326.7, 95), (327.5, 78), (327.5, 63)]
    profile = half+[(r, -z) for r, z in half[::-1]]
    for center in (-48, 0, 48):
        i = len(half)
        profile[i:i] = [(327.5, center+5), (326.8, center+4), (321, center+3),
                        (321, center-3), (326.8, center-4), (327.5, center-5)]
    tyre = _lathe(profile, 144, True)
    cuts = []
    for side in (1, -1):
        sweep = np.array(half[12:])[::-1] if side == -1 else np.array(half[12:])
        r, z = sweep.T
        s = (z-63)/59
        d = np.linspace(0, 2*np.pi, 60, endpoint=False)
        theta = d[:, None, None]+(.04*s*s)[None, :, None]+np.array([-.006, .006])
        r = (r+.43)[None, :, None]
        z = side*(z+.3)[None, :, None]
        strips = np.stack((r*np.cos(theta), r*np.sin(theta), np.broadcast_to(z, theta.shape)), axis=-1)
        cuts += [_strip(g, False) for g in strips]
    bead = _lathe([(282.4, 116.9), (283, 117.2), (284, 117.25), (285, 117.35)], 144)
    return tyre, _join(bead, *cuts)


def _hardware():
    nuts, seats = [], []
    for angle in range(-90, 270, 72):
        offset = (60, 0, 0)
        nut = _lathe([(1, 101), (6.2, 100), (9.5, 98), (12, 95), (12, 88), (10, 86)], 6)
        seat = _lathe([(10, 90), (16, 93), (17.5, 94.5), (19, 94), (20, 92), (20.5, 89)], 32)
        nuts.append(_turn(nut, angle, offset))
        seats.append(_turn(seat, angle, offset))
    stripe = _lathe([(265.55, 110.7), (265.8, 111.05), (270.2, 111.05), (270.45, 110.7)], 180)
    # The valve sits directly opposite the upper opening, between split spokes.
    stem = _lathe([(0.5, 225), (4.8, 225), (5.4, 226), (5.4, 235),
                   (4.7, 235.5), (4.7, 240), (7.5, 241), (8, 246)], 18)
    v, f = stem
    valve = np.column_stack((v[:, 0], -v[:, 2], 80+v[:, 1])), f[:, ::-1]
    return {'Lug_Nuts': _join(*nuts), 'Lug_Seats': _join(*seats), 'Rim_Pinstripe': stripe,
            'Valve': valve}


def _disc(front):
    radius, inner = (175, 107) if front else (152.5, 88)
    # On the front the two swept plates are actually separate. Both return
    # into the ventilation gap, with radial vanes visible around the edge.
    outer, rear = (48, 16) if front else (36, 25)
    def plate(hi, lo):
        return _lathe([(inner, hi-1), (inner+1, hi), (radius-1, hi), (radius, hi-1),
                       (radius, lo+1), (radius-1, lo), (inner+1, lo), (inner, lo+1)], 96, True)
    rings = []
    if front:
        rings += [plate(outer, 40), plate(24, rear)]
        vane = np.array([[[108, -2, 24], [108, 2, 24], [108, 2, 40], [108, -2, 40]],
                         [[172, -2, 24], [172, 2, 24], [172, 2, 40], [172, -2, 40]]], float)
        rings += [_turn(_strip(vane), a) for a in range(0, 360, 9)]
    else:
        rings += [plate(outer, rear)]
    # Machine line and rubbing bands are separate radial strips, not
    # coplanar decals. The center bell and perimeter chamfers remain visible.
    bands = np.linspace(inner+1.5, radius-1.5, 6)
    finishes = []
    for a, b in zip(bands, bands[1:]):
        finishes.append(_lathe([(a, outer+.25), (b-1, outer+.25)], 96))
    cuts = [_lathe([(b-1, outer+.25), (b, outer+.25)], 96) for b in bands[1:]]
    hat = [_lathe([(1, 65), (68, 65), (71, 64), (73, 62), (76, outer+2),
                   (78, outer), (inner+1, outer), (inner+1, outer-6),
                   (79, outer-6), (73, rear), (70, rear-2), (1, rear-2)], 80, True)]
    if front:
        bobbin = _lathe([(0.6, 53), (4, 53), (6, 51), (6, 47)], 12)
        cuts += [_turn(bobbin, a, (98, 0, 0)) for a in range(0, 360, 36)]
    return {'Rotor': _join(*rings), 'RotorHat': _join(*hat),
            'Rotor_Friction_Surface': _join(*finishes), 'Rotor_Concentric_Finish': _join(*cuts)}


def _install(p, mesh, hub, side, append=False):
    v, f = mesh
    xyz = v*[1, 1, side]+hub
    if side < 0:
        f = f[:, ::-1]
    n = _normals(xyz, f)
    if append:
        p.f = np.concatenate((p.f, f+len(p.v)))
        p.v = np.concatenate((p.v, xyz))
        p.n = np.concatenate((p.n, n))
    else:
        p.v, p.f, p.n = xyz, f.copy(), n
    # All newly generated shapes use solid-color materials.
    p.uv = None


def _caliper(front):
    # Section around the outside edge of each disc. The high outboard face
    # carries the piston housings. The throat leaves both swept faces clear.
    if front:
        angle = 22
        cross = [(112, 52), (112, 62), (115, 69), (121, 74), (127, 76),
                 (162, 76), (170, 75), (181, 70), (189, 62), (192, 52),
                 (192, 18), (189, 8), (179, 2), (121, 2), (118, 5),
                 (118, 13), (177, 13), (179, 15), (179, 48), (177, 51), (114, 51)]
        angles = [-45, -44, -42, -39, -35, -31, -27, -23, -18, -12, -6, 0,
                  6, 12, 18, 23, 27, 31, 35, 39, 42, 44, 45]
    else:
        angle = 127
        cross = [(100, 39), (100, 49), (104, 55), (112, 60), (118, 61),
                 (149, 61), (156, 59), (160, 51), (167, 47), (170, 43),
                 (170, 15), (164, 10), (151, 2), (100, 2), (96, 7),
                 (96, 21), (154, 21), (156, 23), (156, 37), (153, 39), (104, 39)]
        angles = [-29, -28, -26, -21, -17, -15, -12, -8, -4, 0, 4, 8, 12, 15, 17, 21, 26, 28, 29]
    radii, z = np.asarray(cross).T[:, :, None].astype(float)
    a = np.radians(angles)
    t = np.abs(a/a[-1])
    roll = np.interp(t, [0, .45, .57, .68, .90, .96, 1], [0, 0, 1, .6, .7, 1, 2.5])
    # Round off the end castings around the bridge, with a shallow scallop.
    r = radii + roll*np.where(radii < radii.max()-25, 3.2, -.8)
    depth = z - roll*np.where(z > z.max()-14, 3, 0)
    points = np.stack((r*np.cos(a), r*np.sin(a), depth), -1)
    v, f = _strip(points, False, True)
    # Close the ends across the two pad wings and the bridge. Pair adjacent
    # section margins rather than spanning the disc slot with a single fan.
    cap = np.array([[0,1,20], [1,2,20], [2,3,20], [3,4,20], [4,5,20],
                    [5,19,20], [5,6,19], [6,7,19], [7,8,19], [8,18,19],
                    [8,9,18], [9,10,18], [10,17,18], [10,11,17], [11,16,17],
                    [11,12,16], [12,13,16], [13,14,16], [14,15,16]])*len(angles)
    casting = _turn((v, np.vstack((f, cap[:, ::-1], cap+len(angles)-1))), angle)
    if front:
        boss = _lathe([(1, 78), (11, 78), (14, 77), (17, 74), (17, 67)], 20)
        screw = _lathe([(1, 79), (5, 79), (6.2, 78), (6.2, 75)], 6)
        anchors = [angle-32, angle+32]
        caliper = _join(casting, *[_turn(boss, a, (146, 0, 0)) for a in anchors])
        fittings = _join(*[_turn(screw, a, (146, 0, 0)) for a in anchors])
    else:
        barrel = _lathe([(1, 64), (20, 64), (23, 62), (25, 59), (25, 56)], 28)
        caliper = _join(casting, _turn(barrel, angle, (130, 0, 0)))
        boss = _lathe([(1, 63), (5, 63), (7, 61), (7, 52)], 10)
        fittings = _join(*[_turn(boss, a, (130, 0, 0)) for a in (angle-18, angle+18)])
    return caliper, fittings


def _brakes(meshes, tag, center, side, front):
    caliper, fittings = _caliper(front)
    _install(meshes['Civic_Brake_Caliper_'+tag], caliper, center, side)
    if front:
        _install(meshes['Civic_Brake_Caliper_Fasteners_'+tag], fittings, center, side)
        logo = meshes['Civic_Brake_Caliper_Logo_'+tag]
        u, v = logo.uv.T
        points = np.column_stack((144+side*(v-.5)*31, (u-.5)*99, np.full(len(u), 76.3)))
        logo.v = _turn((points, logo.f), 22)[0]*[1, 1, side]+center
    else:
        _install(meshes['Civic_Brake_Bracket_'+tag], fittings, center, side, append=True)
    # Thin pressed-steel splash plate, stationary with the steering knuckle.
    # The return overlaps the barrel drop center in projection but stays
    # axially separated from it, even while the wheel turns.
    r = 218 if front else 217
    shield = _lathe([(63, -13), (78, -13), (88, -8), (r-35, -8),
                     (r-30, -5), (r-24, -5), (r-19, -9), (r-10, -9),
                     (r-6, -8), (r-4, -6), (r, -5), (r, -8)], 80)
    _install(meshes['Civic_Brake_Knuckle_'+tag], shield, center, side, append=True)


def _wheelhouse(meshes, tag, center, side, front):
    # Close the missing inboard lining behind the suspension, continuing the
    # arch into the sill. Keep clear of the tread, including a steering sweep.
    name = 'Civic_Front_Wheelhouse_Liner_'+tag[1] if front else 'Civic_Wheelhouse_Liner_'+tag
    p = meshes[name]
    # The rear bumper corner sits higher than the sill. Stop the liner
    # at its inner return so that it does not stick out under the bumper.
    phi = np.radians(np.linspace(-16, 198 if front else 190, 85))
    r, z = np.array([(1, -237), (99, -237), (200, -243), (260, -239),
                     (311, -224), (337, -203), (350, -185), (356, -157),
                     (358, -137), (359, -51), (360, -14), (365, 3), (385, 7)]).T[:, :, None]
    shell = np.stack((r*np.cos(phi), r*np.sin(phi), z+0*phi), -1)
    # Lower return behind the control arm. Rise toward the overhang.
    x = np.linspace(-340, 340, 13)
    y0 = -155 + 65*np.clip(((x if front else -x)-95)/245, 0, 1)**2
    bottom = np.stack([np.column_stack((x, y0*t, np.full_like(x, -248 + t*8)))
                       for t in (0, .55, 1)])
    _install(p, _join(_strip(shell, False), _strip(bottom, False)), center, side, append=True)


def _finishes(parts):
    # Keep painted spokes distinct from rubber, and temper the rotor's
    # specular response where the discs are recessed in the wheel barrels.
    edits = {
        'Mat_FK8_Brushed_Rotor': ((.147, .149, .15), .53, .47),
        'Mat_FK8_Rotor_Machining': ((.126, .129, .13), .61, .44),
        'Mat_Brake_Rotor_Iron': ((.142, .145, .143), .6, .47),
        'Mat_Brake_Rotor_Hat': ((.074, .076, .081), .52, .48),
        'Mat_FK8_Lug_Nickel': ((.65, .66, .67), .66, .225),
        'Mat_FK8_Wheel_Red_Stripe': ((.54, .012, .015), .2, .28),
        'Mat_Wheel_Matte_Black': ((.022, .022, .024), .15, .235),
        'Mat_Tire_Rubber': ((.041, .041, .042), 0, .64),
        'Mat_FK8_Tyre_Sipes': ((.009, .009, .01), 0, .79),
        'Mat_Wheelhouse_Liner.001': ((.007, .007, .008), 0, .91),
        'Mat_Wheelhouse_Liner.002': ((.007, .007, .008), 0, .91),
    }
    # The old red material is shared with the engine and dashboard. Give
    # the brake its own finish, sampled from the caliper wordmark backdrop.
    palette = parts.doc['materials']
    enamel = deepcopy(next(m for m in palette if m['name'] == 'Mat_Brake_Caliper_Red'))
    enamel['name'] += '.001'
    enamel['pbrMetallicRoughness']['baseColorFactor'] = [.546, .0044, .007, 1]
    for p in parts:
        if p.mat == 'Mat_Brake_Caliper_Red' and p.name.startswith('Civic_Brake_Caliper_'):
            p.prim['material'] = len(palette)
            p.mat = enamel['name']
    palette.append(enamel)
    for i, mat in enumerate(palette):
        if mat['name'] in edits:
            rgb, metallic, roughness = edits[mat['name']]
            mat['pbrMetallicRoughness'].update(baseColorFactor=[*rgb, 1],
                                               metallicFactor=metallic, roughnessFactor=roughness)
        if mat['name'] == 'Mat_Suspension_Spring':
            for p in parts:
                if (p.name.startswith('Civic_Brake_Knuckle_') or p.name == 'Civic_Suspension_Arms'
                        or (p.name.startswith('Civic_Wheel_') and p.name.endswith('_Valve'))):
                    p.prim['material'] = i
                    p.mat = mat['name']


def apply(parts):
    _finishes(parts)
    nodes = {n['name']: n for n in parts.doc['nodes'] if 'name' in n}
    meshes = {p.name: p for p in parts}
    tyre, sipes = _tyre()
    common = {'Rim': _rim(), 'Tire': tyre, 'Tread_Shoulder': sipes, **_hardware()}
    # Tuck the front spring coils inboard of the tire shoulders.
    coils = meshes['Civic_Suspension_Springs']
    front_coils = (coils.v[:, 0] > 0) & (coils.v[:, 1] > 400)
    coils.v[front_coils, 2] -= 59*np.sign(coils.v[front_coils, 2])
    # Pull the old lower bulkhead flanges out of the steering envelope.
    # These are below the engine bay, directly behind the front tires.
    for p in parts:
        if p.name in ('Civic_Eng_BayWalls', 'Civic_Eng_CoreSupport'):
            x, y, _ = p.v.T
            x[(x < 1200) & (y < 260)] -= 100
    # The broad central floor pan was running through all four tires.
    pan = meshes['Civic_Undertray']
    x, y, z = pan.v.T
    edges = (abs(z) > 725) & (abs(x) > 1000)
    x[edges] = np.sign(x[edges])*1000
    for front in (True, False):
        wheels = {**common, **_disc(front)}
        for side in (-1, 1):
            tag = ('F' if front else 'R')+('L' if side < 0 else 'R')
            pivot = nodes['Pivot_Corner_'+tag]
            # Studio calibration from source-v3.zip / calib/cameras_rig.json.
            # Preserve the 2700 mm wheelbase, track widths and bilateral symmetry.
            hub = np.asarray(pivot['translation'])*18
            center = np.array([(1350 if front else -1350)+6.69,
                               321.01 if front else 309.66, hub[2]])
            pivot['translation'] = (center/18).tolist()
            for name, p in meshes.items():
                if name.startswith('Civic_Wheel_'+tag+'_') or (
                        name.startswith('Civic_Brake_') and name.endswith('_'+tag)):
                    p.origin = p.origin + (center-hub)
                    p.v = p.v + (center-hub)
            for name, mesh in wheels.items():
                _install(meshes['Civic_Wheel_'+tag+'_'+name], mesh, center, side)
            cap = meshes['Civic_Wheel_'+tag+'_CenterCap']
            cap.v[:, 2] = center[2]+side*90.65
            # The original planar badges faced inward on all four wheels.
            if cap.n[0, 2]*side < 0:
                cap.n *= -1
                cap.f = cap.f[:, ::-1]
            _brakes(meshes, tag, center, side, front)
            _wheelhouse(meshes, tag, center, side, front)
