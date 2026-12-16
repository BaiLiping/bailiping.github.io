"""Rebuild the FK8 powertrain in the December 16 body and cabin assembly."""
import argparse
from importlib import import_module
from pathlib import Path
import numpy as np
from fk8 import DRACO, load, save


def compact(car):
    """Discard obsolete meshes and binary streams without re-encoding surviving ones."""
    d = car.doc
    nodes = d['nodes']

    def remap(seq, indices):
        table = {i: j for j, i in enumerate(sorted(set(indices)))}
        return [seq[i] for i in table], table

    d['nodes'], index = remap(nodes, (i for i, n in enumerate(nodes) if not n.get('_discard')))
    for scene in d['scenes']:
        scene['nodes'] = [index[i] for i in scene['nodes']]
    for n in d['nodes']:
        if 'children' in n:
            children = [index[i] for i in n['children'] if i in index]
            if children:
                n['children'] = children
            else:
                n.pop('children')
    d['meshes'], index = remap(d['meshes'], (n['mesh'] for n in d['nodes'] if 'mesh' in n))
    for n in d['nodes']:
        if 'mesh' in n:
            n['mesh'] = index[n['mesh']]
    refs = list(d['images'])
    for p in car:
        refs.append(p.prim['extensions'][DRACO])
        for a in p.prim['attributes'].values():
            if 'bufferView' in d['accessors'][a]:
                refs.append(d['accessors'][a])
    ids = [ref['bufferView'] for ref in refs] + [p.contact for p in car if hasattr(p, 'contact')]
    d['bufferViews'], index = remap(d['bufferViews'], ids)
    car.blobs = [car.blobs[i] for i in index]
    for ref in {id(a): a for a in refs}.values():
        ref['bufferView'] = index[ref['bufferView']]
    for p in car:
        if hasattr(p, 'contact'):
            p.contact = index[p.contact]


def shade(car, group, samples):
    if not group:
        return
    if samples:
        from embreex.rtcore_scene import EmbreeScene
        from embreex.mesh_construction import TriangleMesh
        from finish import occlusion

        scene = EmbreeScene()
        starts = np.cumsum([0] + [len(p.v) for p in group])
        v = np.vstack([p.v for p in group]).astype('f')
        f = np.vstack([p.f + i for p, i in zip(group, starts)]).astype('i')
        geometry = TriangleMesh(scene, v, f)
    for p in group:
        attr = p.prim['attributes']
        if '_CONTACT' in attr:
            p.contact = car.doc['accessors'][attr['_CONTACT']]['bufferView']
        elif samples:
            p.contact = len(car.blobs)
            car.doc['bufferViews'].append(dict(buffer=0, target=34962))
            car.blobs.append(b'')
        if hasattr(p, 'contact'):
            p.visibility = occlusion(scene, p, samples) * 0.56 if samples else np.zeros(len(p.v))
        p.position_bits = 18


def build(src, dst, passes, samples):
    car = load(src)
    if any(n.get('name') == 'Pivot_Trans_Gearset' and 'teeth' in n.get('extras', {})
           for n in car.doc['nodes']):
        raise ValueError('This GLB already includes the powertrain. Use the body assembly listed in model/README.md.')
    for mod in passes:
        print('Rebuilding', mod, flush=True)
        import_module(mod).apply(car)
    changed = [p for p in car if p.digest() != p.original or hasattr(p, 'colors')]
    print('Encoding', len(changed), 'of', len(car), 'primitives', flush=True)
    for is_trans in (True, False):
        shade(car, [p for p in changed if p.name.startswith('Civic_Trans_') == is_trans], samples)
    compact(car)
    save(car, dst)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--passes', nargs='*', default=['shortblock', 'valvetrain', 'gearset', 'selector'])
    ap.add_argument('--samples', type=int, default=32)
    args = ap.parse_args()
    build(args.source, args.out, args.passes, args.samples)
