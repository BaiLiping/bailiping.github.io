"""Refine the December FK8 assembly in world millimetres, retaining its glTF rig."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import struct
import numpy as np
from scipy.spatial.transform import Rotation
import DracoPy

DRACO = "KHR_draco_mesh_compression"


@dataclass
class Part:
    name: str
    mat: str
    v: np.ndarray
    n: np.ndarray
    f: np.ndarray
    uv: np.ndarray | None
    rotation: np.ndarray
    origin: np.ndarray
    prim: dict

    def digest(self):
        h = hashlib.sha256()
        for data in (self.v, self.n, self.f, self.uv):
            if data is not None:
                h.update(np.ascontiguousarray(data))
        return h.digest()


class Assembly(list):
    """Primitives plus their unmodified glTF metadata and binary chunks."""


def load(path):
    raw = Path(path).read_bytes()
    magic, version, size, length, kind = struct.unpack_from('<4sIII4s', raw)
    assert (magic, version, size, kind) == (b'glTF', 2, len(raw), b'JSON')
    parts = Assembly()
    d = parts.doc = json.loads(raw[20:20+length])
    buf = memoryview(raw)[28+length:]
    parts.blobs = [buf[b.get('byteOffset', 0):][:b['byteLength']] for b in d['bufferViews']]

    def visit(index, parent):
        node = d['nodes'][index]
        local = np.eye(4)
        if 'rotation' in node:
            local[:3, :3] = Rotation.from_quat(node['rotation']).as_matrix()
        assert 'matrix' not in node and 'scale' not in node
        local[:3, 3] = node.get('translation', [0, 0, 0])
        world = parent @ local
        for child in node.get('children', []):
            visit(child, world)
        if 'mesh' not in node:
            return
        r = world[:3, :3]
        t = world[:3, 3] * 18
        for prim in d['meshes'][node['mesh']]['primitives']:
            mesh = DracoPy.decode(bytes(parts.blobs[prim['extensions'][DRACO]['bufferView']]))
            mat = d['materials'][prim['material']]['name']
            p = Part(node['name'], mat, (mesh.points @ r.T) * 18 + t, mesh.normals @ r.T,
                     mesh.faces.astype(np.int32), mesh.tex_coord, r, t, prim)
            p.original = p.digest()
            parts.append(p)
    for i in d['scenes'][d.get('scene', 0)]['nodes']:
        visit(i, np.eye(4))
    return parts


def encode(p):
    """Encode local coordinates once, keeping the original pivot and UV layout."""
    v = np.ascontiguousarray((p.v - p.origin) @ p.rotation / 18, dtype='d')
    n = np.ascontiguousarray(p.n @ p.rotation, dtype='d')
    f = np.ascontiguousarray(p.f, dtype='uint32')
    uv = None if p.uv is None else np.ascontiguousarray(p.uv, dtype='d')
    assert np.isfinite(v).all() and np.isfinite(n).all() and n.shape == v.shape, p.name
    assert f.ndim == 2 and f.shape[1] == 3 and f.max() < len(v), p.name
    assert uv is None or uv.shape == (len(v), 2), p.name
    colors = getattr(p, 'colors', None)
    if colors is not None:
        assert colors.dtype == np.uint8 and colors.shape == v.shape
    blob = DracoPy.encode(v, f, normals=n, tex_coord=uv, colors=colors,
                          quantization_bits=getattr(p, "position_bits", 16), normal_quantization_bits=13,
                          tex_coord_quantization_bits=15, compression_level=8)
    # Draco may merge coincident vertices or omit degenerate faces.
    mesh = DracoPy.decode(blob)
    semantic = ['POSITION', 'NORMAL', 'COLOR_0', 'TEXCOORD_0']
    ids = {semantic[a['attribute_type']]: a['unique_id'] for a in mesh.attributes}
    pos = mesh.points
    count = len(pos)
    accessors = {
        'POSITION': dict(componentType=5126, count=count, type='VEC3',
                         min=pos.min(0).tolist(), max=pos.max(0).tolist()),
        'NORMAL': dict(componentType=5126, count=count, type='VEC3'),
        'COLOR_0': dict(componentType=5121, count=count, type='VEC3', normalized=True),
        'TEXCOORD_0': dict(componentType=5126, count=count, type='VEC2'),
    }
    assert len(mesh.faces) and mesh.faces.max() < count and np.isfinite(mesh.normals).all(), p.name
    index = dict(componentType=5123 if count < 65536 else 5125,
                 count=mesh.faces.size, type='SCALAR')
    return blob, ids, {k: accessors[k] for k in ids}, index


def save(parts, path):
    d = parts.doc
    old = d['accessors']
    d['accessors'] = []
    # Some original primitives shared index accessor metadata. Rebuild the table
    # to avoid changing other primitives' counts when replacing topology.
    cache = {}

    def add(accessor):
        key = json.dumps(accessor, sort_keys=True)
        if key not in cache:
            cache[key] = len(d['accessors'])
            d['accessors'].append(accessor)
        return cache[key]

    for p in parts:
        prim = p.prim
        ext = prim['extensions'][DRACO]
        if p.digest() != p.original or hasattr(p, 'colors'):
            blob, ids, attributes, indices = encode(p)
            ext['attributes'] = ids
            parts.blobs[ext['bufferView']] = blob
            if hasattr(p, 'contact'):
                # The cabin contact stream is separate from Draco. A rebuild
                # changes both vertex count and ordering, even for a flat dial.
                count = attributes['POSITION']['count']
                from scipy.spatial import cKDTree
                mesh = DracoPy.decode(blob)
                world = (mesh.points @ p.rotation.T) * 18 + p.origin
                # Coincident vertices may carry different normals on a crease.
                before = np.column_stack((p.v, p.n))
                after = np.column_stack((world, mesh.normals @ p.rotation.T))
                distances, mapped = cKDTree(before).query(after)
                assert np.all(distances < .2), p.name
                parts.blobs[p.contact] = p.visibility[mapped].astype('<f4').tobytes()
                attributes['_CONTACT'] = dict(bufferView=p.contact, componentType=5126,
                                               count=count, type='SCALAR')
        else:
            attributes = {key: old[j] for key, j in prim['attributes'].items()}
            indices = old[prim['indices']]
        prim['attributes'] = {key: add(a) for key, a in attributes.items()}
        prim['indices'] = add(indices)
    buf = bytearray()
    for b, data in zip(d['bufferViews'], parts.blobs, strict=True):
        b.update(byteOffset=len(buf), byteLength=len(data))
        buf.extend(data)
        buf.extend(bytes(-len(buf) % 4))
    d['buffers'][0]['byteLength'] = len(buf)
    desc = json.dumps(d, separators=(',', ':'), allow_nan=False).encode()
    desc += b' ' * (-len(desc) % 4)
    header = struct.pack('<4sIII4s', b'glTF', 2, 28+len(buf)+len(desc), len(desc), b'JSON')
    Path(path).write_bytes(header + desc + struct.pack('<I4s', len(buf), b'BIN\0') + buf)
