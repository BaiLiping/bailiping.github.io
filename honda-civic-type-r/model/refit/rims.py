"""Refine the rolling assemblies. Full-size millimetres, outboard is +z locally.

Use Honda views 00 and 18 for the spoke clocking. The close-ups of the blue
2021 Touring (inventory, gallery details 41–44) show the sidewall, rolled rim
edge, hardware and polished caliper face. The groove depths are estimates.
"""
from functools import lru_cache

import mapbox_earcut
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from matplotlib.path import Path

from detail import add_part
from wheels import _install, _join, _lathe, _normals, _strip, _turn


# The front face of the tire follows the original 245 mm section. The shoulders
# tuck into the road surface and alternate the pitch of the lateral grooves.
WALL = [
    (254, 93),
    (259, 100),
    (269, 105),
    (274, 106),
    (276, 109),
    (278, 114),
    (280, 116),
    (282, 116.5),
    (284, 116.8),
    (293, 120.8),
    (299, 122.3),
    (302, 122.5),
    (306, 122.1),
    (311, 120.8),
    (316, 118.4),
    (320, 115),
    (323, 110),
    (325, 104),
    (326.7, 95),
    (327.5, 78),
]


def _sidewall(radius):
    return np.interp(radius, *np.asarray(WALL).T)


def _carcass():
    profile = WALL.copy()
    for z in [55, 0, -55]:
        profile.extend(
            [
                (327.5, z + 7),
                (327.15, z + 5),
                (321, z + 3.4),
                (321, z - 3.4),
                (327.15, z - 5),
                (327.5, z - 7),
            ]
        )
    profile.extend((r, -z) for r, z in WALL[::-1])
    radius, z = np.array(profile).T[:, :, None]
    count = 60
    fractions = np.array([-0.10, -0.063, -0.039, 0.039, 0.063, 0.10, 0.48])
    slots = np.arange(count)[:, None] + fractions
    phase = (slots + 0.062 * np.sin(2 * np.pi * slots / 3)).reshape(1, -1) * 2 * np.pi / count
    # Roll the contact edges. Each cut turns back just short of the sidewall.
    weight = np.array([0, 0.09, 1, 1, 0.09, 0, 0])
    outside = np.clip((abs(z) - 60) / 13, 0, 1)
    shoulder = np.clip((radius - 308) / 10, 0, 1) * outside
    cut = shoulder * np.tile(weight, count)[None, :]
    angle = phase + 0.034 * np.square(np.clip((abs(z) - 60) / 58, 0, 1))
    r = radius - 4.7 * cut
    depth = z - np.sign(z) * cut * np.clip((abs(z) - 99) / 14, 0, 1) * 2.5
    v, f = _strip(np.stack((r * np.cos(angle), r * np.sin(angle), depth), -1), closed=True)
    # Darken the bottoms of the open grooves, independently of wheel rotation.
    shade = np.interp(radius, [320.9, 321, 327.15, 327.5], [0.97, 0.20, 0.87, 1])
    shade = np.where(abs(z) < 63, shade, 1.0) * (1.0 - 0.77 * cut)
    shade *= np.interp(abs(z), [50, 90, 110, 117, 121], [0.49, 0.6, 0.69, 0.86, 1.0])
    return (v, f), np.repeat(np.rint(255 * shade.ravel())[:, None], 3, 1).astype('u1')


def _word(text, degrees, width, height, serif=False):
    """Wrap raised rubber lettering and its counters around the curved shoulder."""
    face = FontProperties(family='DejaVu Serif' if serif else 'DejaVu Sans', weight='bold')
    paths = TextPath((0, 0), text, size=17, prop=face).to_polygons()
    contours = [path[:-1] for path in paths if len(path) > 3]
    lo, hi = np.vstack(contours).min(0), np.vstack(contours).max(0)
    polygons = []
    for loop in contours:
        x, y = loop.T
        # The font outlines run clockwise, counters run anticlockwise.
        if (x * np.roll(y, -1) - y * np.roll(x, -1)).sum() >= 0:
            continue
        rings = [loop] + [p for p in contours if p is not loop and Path(loop).contains_point(p[0])]
        points = np.vstack(rings)
        faces = mapbox_earcut.triangulate_float64(
            points, np.cumsum(list(map(len, rings)), dtype=np.uint32)
        ).reshape(-1, 3)
        x, y = ((points - (lo + hi) * 0.5) * [width, height] / (hi - lo)).T
        radius = 297 + y
        theta = np.radians(degrees) - x / 297.0
        xy = np.column_stack((radius * np.cos(theta), radius * np.sin(theta)))
        z = _sidewall(radius)
        front = np.column_stack((xy, z + 0.68))
        back = np.column_stack((xy, z - 0.58))
        # A long stroke can cut through a curved sidewall. Split tall
        # triangles across the arc before placing the relief on the tire.
        face_points = front.copy()
        for _ in range(2):
            a, b, c = faces.T
            rows = np.ptp(radius[faces], axis=1) > 5
            if not np.any(rows):
                break
            a, b, c = a[rows], b[rows], c[rows]
            i, j, k = len(face_points) + np.arange(3 * len(a)).reshape(3, -1)
            lo_idx, hi_idx = np.r_[a, b, c], np.r_[b, c, a]
            mid = (face_points[lo_idx] + face_points[hi_idx]) * 0.5
            radius = np.r_[radius, (radius[lo_idx] + radius[hi_idx]) * 0.5]
            mid[:, 2] = _sidewall(radius[-len(mid) :]) + 0.68
            face_points = np.vstack((face_points, mid))
            faces = np.vstack(
                (faces[~rows], np.c_[a, i, k], np.c_[i, b, j], np.c_[k, j, c], np.c_[i, j, k])
            )
        polygons.append((face_points, faces))
        first = 0
        for ring in rings:
            last = first + len(ring)
            polygons.append(_strip(np.stack([front[first:last], back[first:last]])))
            first = last
    return _join(*polygons)


@lru_cache(maxsize=1)
def _relief():
    return _join(
        _word('Continental', 90, 124, 15, True),
        _word('SportContact 6', 3, 132, 11),
        _word('245/30 ZR20', 179, 99, 10),
        _word('Continental', 270, 124, 15, True),
    )


def _moulding():
    bands = []
    for r, w in [(283.5, 1.0), (285, 0.42), (307.5, 0.42), (309, 0.65)]:
        profile = [
            (r + u * w, _sidewall(r + u * w) + h)
            for u, h in [(-1.0, -0.26), (-0.75, 0.21), (0.0, 0.45), (0.75, 0.21), (1.0, -0.26)]
        ]
        bands.append(_lathe(profile, 168))
    # Fine radial fluting between the inscriptions.
    for offset in (45, 135, 225, 315):
        t = np.radians(np.linspace(offset - 26, offset + 26, 142))
        r = np.array([289.0, 304.0])[:, None]
        rib = np.arange(len(t)) % 2 * 0.40
        bands.append(
            _strip(np.stack((r * np.cos(t), r * np.sin(t), _sidewall(r) + rib + 0.05), -1), False)
        )
    return _join(*bands)


def _hardware():
    dome = _lathe(
        [(0.05, 105.3), (3, 105.2), (6.6, 104.5), (9.5, 102.6), (10.4, 101.1), (10.4, 99), (9.8, 98)], 24
    )
    hexagon = _lathe([(9.5, 100), (11.8, 99), (12.2, 98), (12.2, 93), (11.7, 92), (9.2, 91)], 6)
    ferrule = _lathe([(9.2, 93.4), (13.5, 93.4), (14.2, 92.4), (14.2, 90)], 28)
    seat = _lathe(
        [(10, 91.8), (14.5, 92), (16, 94.8), (17.7, 95.6), (19.8, 95.2), (21.5, 93), (22, 89), (20, 84)],
        40,
    )

    def five(mesh):
        return _join(*[_turn(mesh, a, (60, 0, 0)) for a in range(-90, 270, 72)])

    cap = _lathe(
        [(26.8, 89.7), (27, 90.6), (27.8, 91.5), (29.3, 91.6), (30.4, 91.2), (31, 90.3), (31.7, 89.2)], 72
    )
    return five(_join(dome, hexagon, ferrule)), _join(five(seat), cap)


def _front_brakes(meshes, tag, center, side):
    # The four-piston casting has a raised central web, with flared ears at
    # either end and a pair of hex fittings. The rotor spins independently.
    caliper = meshes['Civic_Brake_Caliper_' + tag]
    metal = meshes['Civic_Brake_Caliper_Fasteners_' + tag]
    logo = meshes['Civic_Brake_Caliper_Logo_' + tag]

    def plate(outline, height):
        xy = np.array(outline, dtype=float)
        centroid = xy.mean(0)
        profile = [(1.0, 67), (1.0, height - 1.6), (0.975, height - 0.4), (0.936, height), (0.88, height)]
        rings = [
            np.column_stack((centroid + (xy - centroid) * size, np.full(len(xy), h)))
            for size, h in profile
        ]
        v, f = _strip(np.stack(rings))
        cap = mapbox_earcut.triangulate_float64(xy, np.array([len(xy)], np.uint32))
        return _turn((v, np.vstack((f[:, ::-1], cap.reshape(-1, 3) + len(v) - len(xy)))), 22)

    outline = [
        (117, -42),
        (124, -57),
        (139, -62),
        (161, -55),
        (166, -42),
        (168, 39),
        (158, 56),
        (137, 62),
        (123, 54),
        (117, 41),
    ]
    casting = [plate(outline, 78.8)]
    fittings = []
    for sign in (-1, 1):
        wing = [
            (103, 58),
            (108, 48),
            (129, 42),
            (160, 51),
            (168, 63),
            (157, 80),
            (136, 97),
            (124, 95),
            (109, 87),
        ]
        casting.append(plate([(x, sign * y) for x, y in wing[::sign]], 79.4))
        collar = _lathe([(3, 79.7), (7, 79.7), (8.2, 80.8), (9, 80.8), (9.5, 79), (10, 77)], 20)
        stud = _lathe([(0.05, 84), (3.3, 84), (4.5, 83.5), (5.4, 82), (5.4, 79)], 6)
        for seg in (collar, stud):
            fittings.append(_turn(seg, 22, (137, sign * 75, 0)))
    _install(caliper, _join(*casting), center, side, append=True)
    _install(metal, _join(*fittings), center, side)
    metal.colors = np.full(metal.v.shape, 222, np.uint8)
    logo.v[:, 2] = center[2] + side * 79.12
    logo.colors = np.full(logo.v.shape, 255, np.uint8)

    # In the US wheel close-up each of the ten floating attachments has a
    # polished shoulder and socket distinct from the grey friction surface.
    bolt = _join(
        _lathe([(2, 54), (3.6, 54), (4, 53), (4, 51)], 6),
        _lathe([(2, 53.8), (2.8, 54.8), (5.6, 54.8), (7.6, 53.6), (8, 52), (8, 47)], 20),
    )
    bell = meshes['Civic_Wheel_' + tag + '_Rotor_Concentric_Finish']
    _install(
        bell, _join(*[_turn(bolt, a, (98, 0, 0)) for a in range(0, 360, 36)]), center, side, append=True
    )


def apply(car):
    meshes = {p.name: p for p in car}
    nodes = {n['name']: n for n in car.doc['nodes'] if 'name' in n}
    tyre, colors = _carcass()
    nuts, seats = _hardware()
    ribbing = _moulding()
    for tag in ('FL', 'FR', 'RL', 'RR'):
        prefix = 'Civic_Wheel_' + tag + '_'
        tire = meshes[prefix + 'Tire']
        hub = tire.origin
        side = -1 if tag.endswith('L') else 1
        for suffix, mesh in [
            ('Tire', tyre),
            ('Tread_Shoulder', ribbing),
            ('Lug_Nuts', nuts),
            ('Lug_Seats', seats),
        ]:
            _install(meshes[prefix + suffix], mesh, hub, side)
        if tag.startswith('F'):
            _front_brakes(meshes, tag, hub, side)
        tire.colors = colors
        points, faces = _relief()
        v = points * [side, 1, side] + hub
        add_part(car, tire, prefix + 'Tire_Sidewall', 'Mat_FK8_Tyre_Sipes', v, _normals(v, faces), faces)
        # Keep the settled stance in the exported asset as well as the viewer.
        # Apply the offset once to the complete upright, including the caliper.
        pivot = nodes['Pivot_Corner_' + tag]
        pivot['translation'][1] = 327.55 / 18
        pivot.setdefault('extras', {})['rollingRadiusMm'] = 327.5

    for material in car.doc['materials']:
        pbr = material['pbrMetallicRoughness']
        if material['name'] == 'Mat_Wheel_Matte_Black':
            pbr.update(
                baseColorFactor=[0.018, 0.018, 0.021, 1], roughnessFactor=0.205, metallicFactor=0.48
            )
            material['extensions']['KHR_materials_clearcoat'].update(
                clearcoatFactor=0.58, clearcoatRoughnessFactor=0.096
            )
        if material['name'] == 'Mat_FK8_Tyre_Sipes':
            pbr.update(baseColorFactor=[0.025, 0.025, 0.026, 1], roughnessFactor=0.66)
        if material['name'] == 'Mat_FK8_Lug_Nickel':
            pbr.update(baseColorFactor=[0.47, 0.48, 0.51, 1], roughnessFactor=0.185, metallicFactor=0.86)
