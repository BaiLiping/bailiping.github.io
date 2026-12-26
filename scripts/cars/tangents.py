"""Supply explicit tangent frames to the normal-mapped Draco primitives.

Requires numpy and DracoPy. Use after the contact bake. This only appends
new accessor streams in decoder order, leaving all Draco data intact.
"""

import json
from pathlib import Path
import struct
import sys
import DracoPy
import numpy as np


def unit(rows):
    return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1.0e-12)


def tangent_frames(mesh, extension, uv_name):
    uv = mesh.get_attribute_by_unique_id(extension["attributes"][uv_name])["data"].astype(float)
    normal = unit(mesh.normals.astype(float))
    faces = mesh.faces.astype(int)
    # Triangle UV derivatives, weighted by the angle subtended at each corner.
    a, b, c = mesh.points[faces].astype(float).transpose(1, 0, 2)
    u, v, w = uv[faces].transpose(1, 0, 2)
    ds, dt = (v - u).T
    es, et = (w - u).T
    sign = np.sign(ds * et - dt * es)[:, None]
    t = sign * unit(et[:, None] * (b - a) - dt[:, None] * (c - a))
    bit = sign * unit(ds[:, None] * (c - a) - es[:, None] * (b - a))
    T, B = np.zeros_like(normal), np.zeros_like(normal)
    for i, (p, q, r) in enumerate(((a, b, c), (b, c, a), (c, a, b))):
        angle = np.arccos(np.clip((unit(q - p) * unit(r - p)).sum(axis=1), -1, 1))[:, None]
        np.add.at(T, faces[:, i], t * angle)
        np.add.at(B, faces[:, i], bit * angle)
    T -= (T * normal).sum(axis=1, keepdims=True) * normal
    empty = np.linalg.norm(T, axis=1) < 1.0e-7
    axes = np.eye(3)[np.argmin(np.abs(normal[empty]), axis=1)]
    T[empty] = np.cross(normal[empty], axes)
    T = unit(T)
    handedness = np.where((np.cross(normal, T) * B).sum(axis=1) < 0, -1, 1)
    assert np.allclose((T * T).sum(axis=1), 1) and np.allclose((T * normal).sum(axis=1), 0)
    return np.column_stack((T, handedness)).astype("<f4")


def apply(source, target):
    raw = Path(source).read_bytes()
    size = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20 : 20 + size])
    binary = bytearray(raw[28 + size :])
    added = 0
    for part in doc["meshes"]:
        for primitive in part["primitives"]:
            attributes = primitive["attributes"]
            texture = doc["materials"][primitive["material"]].get("normalTexture")
            if not texture or "TANGENT" in attributes:
                continue
            ext = primitive["extensions"]["KHR_draco_mesh_compression"]
            v = doc["bufferViews"][ext["bufferView"]]
            offset = v.get("byteOffset", 0)
            mesh = DracoPy.decode(bytes(binary[offset : offset + v["byteLength"]]))
            result = tangent_frames(mesh, ext, "TEXCOORD_" + str(texture.get("texCoord", 0)))
            assert len(result) == doc["accessors"][attributes["POSITION"]]["count"]
            attributes["TANGENT"] = len(doc["accessors"])
            doc["accessors"].append(
                dict(bufferView=len(doc["bufferViews"]), componentType=5126, count=len(result), type="VEC4")
            )
            doc["bufferViews"].append(
                dict(buffer=0, byteOffset=len(binary), byteLength=result.nbytes, target=34962)
            )
            binary.extend(result.tobytes())
            added += 1
    if added:
        doc["buffers"][0]["byteLength"] = len(binary)
        data = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode()
        data += b" " * (-len(data) % 4)
        raw = struct.pack("<4sIII4s", b"glTF", 2, 28 + len(data) + len(binary), len(data), b"JSON")
        raw += data + struct.pack("<I4s", len(binary), b"BIN\0") + binary
    Path(target).write_bytes(raw)
    print(source, added, "new tangent streams")


if __name__ == "__main__":
    apply(*sys.argv[1:])
