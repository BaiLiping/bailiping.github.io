"""Refine the exterior of the rigged, shaded 2020 FK8. Coordinates are full-size mm."""
import argparse
from copy import deepcopy
from importlib import import_module
from pathlib import Path

import DracoPy
import numpy as np

from fk8 import DRACO, Part, load, save


def add_part(car, anchor, name, mat, v, n, f, uv=None, colors=None):
    """Attach a new mesh to the same parent and local coordinate frame as anchor."""
    doc = car.doc
    nodes = doc['nodes']
    if any(node.get('name') == name for node in nodes):
        raise ValueError(f'Duplicate part {name}')
    index = next(
        i
        for i, node in enumerate(nodes)
        if 'mesh' in node and any(p is anchor.prim for p in doc['meshes'][node['mesh']]['primitives'])
    )
    parent = next(node for node in nodes if index in node.get('children', []))
    node = {k: deepcopy(nodes[index][k]) for k in ('rotation', 'translation') if k in nodes[index]}
    material = next(i for i, m in enumerate(doc['materials']) if m['name'] == mat)
    ext = dict(bufferView=len(car.blobs), attributes={})
    prim = dict(attributes={}, extensions={DRACO: ext}, material=material)
    node.update(name=name, mesh=len(doc['meshes']))
    doc['meshes'].append(dict(name=name, primitives=[prim]))
    parent['children'].append(len(nodes))
    nodes.append(node)
    doc['bufferViews'].append(dict(buffer=0))
    car.blobs.append(b'')
    p = Part(
        name,
        mat,
        np.asarray(v, float),
        np.asarray(n, float),
        np.asarray(f, np.int32),
        None if uv is None else np.asarray(uv, float),
        anchor.rotation,
        anchor.origin,
        prim,
    )
    p.original = None
    if colors is not None:
        p.colors = np.asarray(colors, np.uint8)
    car.append(p)
    return p


def _cabin_light(car, selected):
    """Trace only the instrument panel and wheel, isolated from the body."""
    from embreex.rtcore_scene import EmbreeScene
    from embreex.mesh_construction import TriangleMesh
    from finish import occlusion

    scene = EmbreeScene()
    starts = np.cumsum([0] + [len(p.v) for p in selected])
    v = np.concatenate([p.v for p in selected]).astype('f')
    f = np.concatenate([p.f + start for p, start in zip(selected, starts)]).astype('i')
    geometry = TriangleMesh(scene, v, f)
    for p in selected:
        # Keep the contact field in the new Draco vertex order at export.
        if not hasattr(p, 'contact'):
            p.contact = len(car.blobs)
            car.doc['bufferViews'].append(dict(buffer=0, target=34962))
            car.blobs.append(b'')
        p.visibility = 0.76 * occlusion(scene, p, 32)


def refine(source, out, passes):
    car = load(source)
    for name in passes:
        print('Refining', name, flush=True)
        import_module(name).apply(car)
    # Keep the Draco bytes and separate contact streams of all unaffected meshes.
    # Draco reorders vertices, so an external visibility stream cannot be copied
    # onto a remeshed part. Exterior parts use embedded vertex colors instead.
    relight = []
    count = 0
    for p in car:
        if p.digest() == p.original and not hasattr(p, 'colors'):
            continue
        count += 1
        # The bumper is 1.8 m wide and also carries a narrow rolled hem.
        if p.name == 'Civic_Rear_Bumper':
            p.position_bits = 19
        attrs = p.prim['attributes']
        if '_CONTACT' in attrs:
            assert p.name.startswith(
                ('Civic_SteeringWheel', 'Civic_Dashboard', 'Civic_GaugeCluster', 'Civic_Climate')
            ), p.name
            p.contact = car.doc['accessors'][attrs['_CONTACT']]['bufferView']
        if hasattr(p, 'contact') or p.name.startswith(
            (
                'Civic_SteeringWheel',
                'Civic_Dashboard',
                'Civic_Climate',
                'Civic_Infotainment',
                'Civic_GaugeCluster',
            )
        ):
            relight.append(p)
        if 'COLOR_0' in attrs and not hasattr(p, 'colors'):
            blob = car.blobs[p.prim['extensions'][DRACO]['bufferView']]
            old = DracoPy.decode(bytes(blob))
            # Later glTF encoders can store COLOR_0 as a generic attribute.
            cid = p.prim['extensions'][DRACO]['attributes']['COLOR_0']
            color = next(a['data'] for a in old.attributes if a['unique_id'] == cid)
            if len(old.points) == len(p.v):
                p.colors = color.copy()
            else:
                from scipy.spatial import cKDTree

                points = (old.points @ p.rotation.T) * 18 + p.origin
                p.colors = color[cKDTree(points).query(p.v)[1]]
    if relight:
        _cabin_light(car, relight)
    print(f'Encoding {count} of {len(car)} parts', flush=True)
    save(car, out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument(
        '--passes',
        nargs='+',
        default=[
            'nose',
            'flanks',
            'tail',
            'cowl',
            'rims',
            'instruments',
            'steering',
            'hatch_fairing',
            'quarter_fairing',
            'bumper_fairing',
        ],
    )
    args = parser.parse_args()
    refine(args.source, args.out, args.passes)
