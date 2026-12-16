"""Measure gears and sample lower-engine clearances on the decoded GLB."""
from argparse import ArgumentParser
from pathlib import Path
from collections import defaultdict

import fcl
import numpy as np
from shapely.affinity import rotate
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize
import trimesh

from fk8 import load
from mechanics import origin, node

RATIOS = dict(zip('123456R', (3.625, 2.115, 1.529, 1.125, .911, .735, 3.758)), final=4.111)


def outline(mesh, z, center):
    """Count separate tooth tips around the outermost closed section."""
    lines = trimesh.intersections.mesh_plane(mesh, [0, 0, 1], [0, 0, z])
    xy = np.round(lines[:, :, :2], 5)
    loops = polygonize(LineString(pair) for pair in xy if np.any(pair[0] != pair[1]))
    polygon = max((Polygon(loop.exterior) for loop in loops), key=lambda p: p.area)
    radii = np.linalg.norm(np.asarray(polygon.exterior.coords)[:-1] - center, axis=1)
    tips = radii > radii.min() + .65 * np.ptp(radii)
    return polygon, int(np.sum(tips & ~np.roll(tips, 1)))


def check_transmission(car, parts):
    layout = node(car, 'Pivot_Trans_Gearset')['extras']
    teeth = layout['teeth']
    input_shaft, counter, idler = 'InputShaft', 'CounterShaft', 'ReverseIdler'
    pairs = [(g, input_shaft, 'Gear_Out' + g, *teeth[g]) for g in '12']
    pairs += [(g, 'Gear_In' + g, counter, *teeth[g]) for g in '3456']
    pairs += [
        ('R', input_shaft, idler, teeth['R'][0], teeth['idler']),
        ('R', idler, 'Gear_OutRev', teeth['idler'], teeth['R'][1]),
        ('final', counter, 'FinalDrive_LSD', *teeth['final']),
    ]
    meshes = {}
    for gear, driver, driven, n1, n2 in pairs:
        assert round(teeth[gear][1] / teeth[gear][0], 3) == RATIOS[gear], gear
        for name in (driver, driven):
            if name not in meshes:
                meshes[name] = trimesh.util.concatenate([
                    trimesh.Trimesh(p.v, p.f, process=False) for p in parts['Trans_' + name]
                ])
        axis1, axis2 = [origin(car, 'Pivot_Spin_' + name)[:2] for name in (driver, driven)]
        gap = np.inf
        for offset in (.13, -5.33, -2.61, 2.77, 5.08):
            z = -layout['stations'][gear][0] + offset
            first, a = outline(meshes[driver], z, axis1)
            second, b = outline(meshes[driven], z, axis2)
            assert (a, b) == (n1, n2), (gear, z, a, b)
            for phase in np.arange(60) / 60:
                p = rotate(first, 360 * phase / a, origin=tuple(axis1))
                q = rotate(second, -360 * phase / b, origin=tuple(axis2))
                assert p.intersection(q).area < 1e-4, (gear, z, phase)
                gap = min(gap, p.distance(q))
        print(f'{gear:5} {driver} {n1} → {driven} {n2}, minimum sampled gap {gap:.4f} mm')


def collider(primitives):
    mesh = fcl.BVHModel()
    ns = np.cumsum([0] + [len(p.v) for p in primitives])
    v = np.ascontiguousarray(np.vstack([p.v for p in primitives]), 'd')
    f = np.ascontiguousarray(np.vstack([p.f + i for p, i in zip(primitives, ns)]), 'i')
    mesh.beginModel(len(f), len(v))
    mesh.addSubModel(v, f)
    mesh.endModel()
    return fcl.CollisionObject(mesh)


def move(obj, center, lift, angle):
    s, c = np.sin(angle), np.cos(angle)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
    offset = center - rot @ center + np.array([0, lift, 0])
    obj.setTransform(fcl.Transform(rot, offset))


def check_engine(car, parts):
    crank = origin(car, 'Pivot_Spin_Crankshaft')
    wrists = [origin(car, f'Pivot_Piston_{i}') for i in range(1, 5)]
    stroke = wrists[0][1] - wrists[1][1]
    assert abs(stroke - 85.9) < .001
    throw = stroke / 2
    length = wrists[0][1] - crank[1] - throw
    steel = next(p for p in parts['Eng_Block_Core'] if p.mat == 'Mat_Engine_Forged_Steel')
    for center in wrists:
        # The short chamfers lie outside the running surface. Check both ends.
        for y in (493.4, 637.68):
            ring = steel.v[np.abs(steel.v[:, 1] - y) < .01]
            radii = np.linalg.norm((ring - center)[:, [0, 2]], axis=1)
            assert abs(2 * radii.min() - 86) < .01, (center, y, radii.min())
    names = ['Block_Core', 'OilPan', 'Crankshaft']
    for i in range(1, 5):
        names.extend([f'Piston_{i}', f'Conrod_{i}'])
    objs = {n: collider(parts['Eng_' + n]) for n in names}

    def clear(a, b):
        if fcl.collide(objs[a], objs[b], fcl.CollisionRequest(), fcl.CollisionResult()):
            raise AssertionError((degrees, a, b))

    for degrees in np.arange(0., 360., .5):
        theta = np.deg2rad(degrees)
        move(objs['Crankshaft'], crank, 0, theta)
        clear('Crankshaft', 'Block_Core')
        clear('Crankshaft', 'OilPan')
        for i, wrist in enumerate(wrists, 1):
            piston, rod = f'Piston_{i}', f'Conrod_{i}'
            r = throw if i in (1, 4) else -throw
            side = r * np.sin(theta)
            lift = crank[1] + r * np.cos(theta) + np.sqrt(length**2 - side**2) - wrist[1]
            move(objs[piston], wrist, lift, 0)
            move(objs[rod], wrist, lift, -np.arcsin(side / length))
            for fixed in ('Block_Core', 'Crankshaft', 'OilPan'):
                clear(rod, fixed)
                clear(piston, fixed)
            clear(rod, piston)
    print(f'Four 86.0 mm bores, {stroke:.1f} mm stroke. Lower assembly clear at 720 crank angles.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('glb', type=Path, nargs='?',
                        default=Path(__file__).resolve().parents[2] / 'honda_civic_type_r.glb')
    model = load(parser.parse_args().glb)
    groups = defaultdict(list)
    for part in model:
        groups[part.name.removeprefix('Civic_')].append(part)
    check_engine(model, groups)
    check_transmission(model, groups)
