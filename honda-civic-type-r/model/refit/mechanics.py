"""Rig editing for the FK8. Part vertices and all arguments are world millimetres."""
import numpy as np
from fk8 import DRACO, Part


def node(car, name):
    return next(n for n in car.doc['nodes'] if n.get('name') == name)


def origin(car, name):
    """The powertrain is a tree of axis-aligned, translation-only nodes at rest."""
    nodes = car.doc['nodes']
    parent = {j: i for i, n in enumerate(nodes) for j in n.get('children', [])}
    i = next(i for i, n in enumerate(nodes) if n.get('name') == name)
    xyz = np.zeros(3)
    while i is not None:
        n = nodes[i]
        assert not any(key in n for key in ('rotation', 'scale', 'matrix')), name
        xyz += np.asarray(n.get('translation', [0, 0, 0])) * 18
        i = parent.get(i)
    return xyz


def _insert(car, parent_name, n):
    nodes = car.doc['nodes']
    if any(v.get('name') == n['name'] for v in nodes):
        raise ValueError('Duplicate node ' + n['name'])
    parent = node(car, parent_name)
    parent.setdefault('children', []).append(len(nodes))
    nodes.append(n)


def add_pivot(car, parent_name, name, xyz, extras=None):
    n = dict(name=name, translation=((np.asarray(xyz) - origin(car, parent_name)) / 18).tolist())
    if extras:
        n['extras'] = extras
    _insert(car, parent_name, n)
    return n


def add_mesh(car, parent_name, name, mat, v, n, f, uv=None, colors=None):
    """Append a primitive, allowing multiple finishes on one named object."""
    d = car.doc
    existing = next((x for x in d['nodes'] if x.get('name') == name), None)
    if existing is None:
        existing = dict(name=name, mesh=len(d['meshes']))
        _insert(car, parent_name, existing)
        d['meshes'].append(dict(name=name, primitives=[]))
    else:
        assert any(d['nodes'][j] is existing for j in node(car, parent_name)['children']), name
    material = next(i for i, m in enumerate(d['materials']) if m['name'] == mat)
    ext = dict(bufferView=len(car.blobs), attributes={})
    prim = dict(attributes={}, extensions={DRACO: ext}, material=material)
    d['meshes'][existing['mesh']]['primitives'].append(prim)
    d['bufferViews'].append(dict(buffer=0))
    car.blobs.append(b'')
    p = Part(
        name,
        mat,
        np.asarray(v, float),
        np.asarray(n, float),
        np.asarray(f, np.int32),
        None if uv is None else np.asarray(uv, float),
        np.eye(3),
        origin(car, name),
        prim,
    )
    p.original = None
    if colors is not None:
        p.colors = np.asarray(colors, np.uint8)
    car.append(p)
    return p


def remove_part(car, p):
    """Drop one primitive. Empty mesh nodes are pruned at export."""
    d = car.doc
    n = node(car, p.name)
    mesh = d['meshes'][n['mesh']]
    mesh['primitives'] = [x for x in mesh['primitives'] if x is not p.prim]
    del car[next(i for i, q in enumerate(car) if q is p)]
    if not mesh['primitives']:
        n['name'] = '__removed_' + str(n['mesh'])
        n['_discard'] = True


def shift_pivot(car, name, delta):
    delta = np.asarray(delta, float)
    n = node(car, name)
    n['translation'] = (np.asarray(n.get('translation', [0, 0, 0])) + delta / 18).tolist()
    changed = set()

    def visit(obj):
        changed.add(obj.get('name'))
        for i in obj.get('children', []):
            visit(car.doc['nodes'][i])

    visit(n)
    for p in car:
        if p.name in changed:
            p.v = p.v + delta
            p.origin = p.origin + delta
