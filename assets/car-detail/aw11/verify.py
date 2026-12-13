"""Check the two AW11 installations, pivot hierarchy and air paths in a built GLB.

python3 verify.py toyota_mr2_aw11_sc.glb [--decode]
The structural checks need only the standard library. The optional pass
through every compressed primitive also requires DracoPy and NumPy.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import struct


def check(value, problem):
    if not value:
        raise ValueError(problem)


def decode(blob, primitive, views, accessors):
    import DracoPy
    import numpy as np
    ext = primitive['extensions']['KHR_draco_mesh_compression']
    view = views[ext['bufferView']]
    start = view.get('byteOffset', 0)
    mesh = DracoPy.decode(blob[start:start + view['byteLength']])
    pos = accessors[primitive['attributes']['POSITION']]
    check(len(mesh.points) == pos['count'], 'Draco vertex count')
    check(mesh.faces.size == accessors[primitive['indices']]['count'], 'Draco index count')
    check(np.isfinite(mesh.points).all() and (mesh.faces < len(mesh.points)).all(), 'Bad mesh')
    for axis, op in [('min', np.min), ('max', np.max)]:
        check(np.allclose(op(mesh.points, axis=0), pos[axis], atol=.002), 'Incorrect bounds')
    for attr in mesh.attributes:
        check(np.isfinite(attr['data']).all(), 'Non-finite attribute')


def check_airflow(flow):
    """Check physical ports in car-space millimetres, independent of the builder."""
    for middle in [('supercharger', 'discharge'), ('bypass',)]:
        keys = ['filter', 'charge', 'throttle', *middle, 'intercooler', 'manifold']
        for key in keys:
            segment = flow.get(key, [])
            check(len(segment) > 1 and all(len(p) == 3 and all(map(math.isfinite, p)) for p in segment),
                  'Invalid centerline ' + key)
        for left, right in zip(keys, keys[1:]):
            check(flow[left][-1] == flow[right][0], 'Discontinuity between ' + left + ' and ' + right)

    # Continuity alone would also accept the old turbo -> cooler -> SC12 route.
    outlets = dict(filter=[-798, -22, 410], charge=[-1262, -43, 702], throttle=[-1242, -164, 563],
                   supercharger=[-1218, -294, 516], discharge=[-1150, 146, 733],
                   intercooler=[-1026, 410, 730], manifold=[-1136, -75, 613])
    for key, port in outlets.items():
        check(flow[key][-1] == port, 'Incorrect outlet for ' + key)
    check([-1285, -96, 516] in flow['discharge'], 'Missed the SC12 outlet')
    check([-1244, 129, 694] in flow['discharge'], 'Missed the intercooler inlet')
    # This port is on a sampled bend, between two waypoints.
    check(any(math.dist(p, [-1051, 138, 751.5]) < 2 for p in flow['bypass']),
          'Missed the bypass port on the inlet tank')
    for key, segment in flow.items():
        core = [y for x, y, z in segment if -1278 <= x <= -1022 and 165 <= y <= 375 and 687 <= z <= 779]
        if key == 'intercooler':
            check(core and core[0] < 180 and core[-1] > 360 and core == sorted(core),
                  'Air must traverse the core from the shared inlet to the cold tank')
        else:
            check(not core, 'Unexpected intercooler crossing in ' + key)


def verify(path, decoded=False):
    data = path.read_bytes()
    sig, version, total, length, kind = struct.unpack_from('<4sIII4s', data)
    check((sig, version, total, kind) == (b'glTF', 2, len(data), b'JSON'), 'Invalid GLB header')
    doc = json.loads(data[20:20 + length])
    binary = data[28 + length:]
    check(struct.unpack_from('<I4s', data, 20 + length) == (len(binary), b'BIN\0'), 'Binary chunk')
    check(all('uri' not in x for x in doc['images'] + doc['buffers']), 'Unpacked resource')
    check(doc['scene'] == 0 and len(doc['scenes']) == 2, 'Expected one installation and spares')
    primary, spare = doc['scenes']
    nodes = doc['nodes']
    names = {node['name']: node for node in nodes}
    check(len(names) == len(nodes), 'Duplicate node name')
    check(names['Pivot_Engine_Prop']['extras'].get('stayAngles'), 'Missing support movement')
    check(primary['nodes'] == [nodes.index(names['MR2_Interactive_Rig'])], 'Missing car rig')
    for idx in spare['nodes']:
        group = nodes[idx]
        mount = group['extras']['mount']
        check(mount in ('Pivot_Engine_4AGZE', 'Pivot_Exhaust_System'), mount)
        check(group['translation'] == names[mount]['translation'], 'Spare offset ' + mount)

    seen, visited_meshes = set(), set()
    counts, triangles = Counter(), Counter()
    required = {
        'common': ['Eng_4AGZE_CylinderHead', 'Eng_Supercharger_SC12', 'Eng_Clutch_Flywheel',
                   'Eng_Harness_FuelInjection', 'Eng_ValveCover', 'Transaxle_E51',
                   'Eng_Harness_Starter', 'Eng_IntakePlenum_CastRunners', 'Eng_Ignition_CoilLead'],
        'twin': ['Eng_Turbo_' + name for name in
                 ['Compressor', 'Turbine_', 'Impeller', 'TurbineWheel', 'Cartridge', 'Wastegate']]
                + ['Eng_Twin_' + name for name in
                   ['HotPipe', 'ColdPipe', 'IntercoolerCore', 'Crossover', 'PlenumBend',
                    'BypassReturn', 'InletPod', 'InletVaneMeter', 'MeterWire', 'OilFeed', 'OilReturn']]
                + ['Exh_Turbo_Downpipe', 'Exh_Turbo_Header'],
        'sc': ['Eng_Intake_AirMeter', 'Eng_Intercooler', 'Eng_Supercharger_Discharge', 'Exh_Header'],
    }
    for i in range(1, 5):
        required['common'].extend([f'Eng_Ignition_Lead{i}', f'Eng_Ignition_Boot{i}'])
    buckets = {k: [] for k in required}
    for scene in [primary, spare]:
        pending = scene['nodes'].copy()
        while pending:
            idx = pending.pop()
            node = nodes[idx]
            name = node['name']
            check(idx not in seen, 'Shared or cyclic node ' + name)
            seen.add(idx)
            pending.extend(node.get('children', []))
            if 'mesh' not in node:
                continue
            variant = node.get('extras', {}).get('powertrain', 'common')
            check((variant == 'sc') == (scene is spare), 'Unexpected scene for ' + name)
            check((variant == 'twin') == name.startswith(('MR2_Eng_Turbo_', 'MR2_Eng_Twin_', 'MR2_Exh_Turbo_')),
                  'Incorrect conversion tag ' + name)
            buckets[variant].append(name)
            visited_meshes.add(node['mesh'])
            for prim in doc['meshes'][node['mesh']]['primitives']:
                counts[variant] += 1
                triangles[variant] += doc['accessors'][prim['indices']]['count'] // 3
                if decoded:
                    decode(binary, prim, doc['bufferViews'], doc['accessors'])
    check(len(seen) == len(nodes) and len(visited_meshes) == len(doc['meshes']), 'Unreachable object')
    for variant, prefixes in required.items():
        for prefix in prefixes:
            check(any(k.startswith('MR2_' + prefix) for k in buckets[variant]), 'Missing ' + prefix)

    check_airflow(primary['extras']['airflow'])
    return dict(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data), batches=dict(counts),
                triangles=dict(triangles), decoded=decoded, embedded_images=len(doc['images']))


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('model', type=Path)
    args.add_argument('--decode', action='store_true')
    opt = args.parse_args()
    print(json.dumps(verify(opt.model, opt.decode), indent=2))
