"""Add sealed edges and wheelhouse details to the current Raptor R asset.

Coordinates are full-size mm, X forward, Y driver side, Z up.
Use only the original compressed payload for the base parts, including motion
hardware. Each new detail belongs to the assembly on which it is installed.
"""
from pathlib import Path
from hashlib import sha256
from collections import defaultdict
import json
import struct
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
import DracoPy

BASE = "c75eefa6735b6e741a7e19091404dd453cca6f177005abd361991ce5e4532a6f"
DRACO = "KHR_draco_mesh_compression"
BODY = "Pivot_Body_Assembly"
FRAME = "Pivot_Chassis_Frame"
RAPID = 0
GLOSS = 1
GRILLE = 3
STEEL = 22
MATTE = 23
FLARE = 29
BUMPER = 30
SHADOW = 31
SKID = 50


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.0e-10)


def lerp(a, b, t):
    return a + (b - a) * t


def smooth(a, b, s):
    t = np.clip((s - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def point(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def grid(points, normal=None, shade=0.50):
    points = np.array(points, dtype=float)
    shape = points.shape[:2]
    v = points.reshape(-1, 3)
    ix = np.arange(len(v)).reshape(shape)
    i, j, k, l = [p.ravel() for p in (ix[:-1, :-1], ix[1:, :-1], ix[1:, 1:], ix[:-1, 1:])]
    f = np.vstack([np.c_[i, j, l], np.c_[l, j, k]])
    a, b, c = v[f].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    keep = np.linalg.norm(cross, axis=1) > 1.0e-5
    assert keep.any()
    f, cross = f[keep], cross[keep]
    n = np.zeros_like(v)
    for t in range(3):
        np.add.at(n, f[:, t], cross)
    n = normalize(n)
    if normal is not None and np.sum(n * np.array(normal)) < 0:
        n, f = -n, f[:, ::-1]
    visibility = np.broadcast_to(shade, shape).ravel()
    mask, inv = np.unique(f, return_inverse=True)
    assert np.min(np.linalg.norm(n[mask], axis=1)) > 0.98
    return v[mask], n[mask], inv.reshape(-1, 3), visibility[mask]


def reflect(g):
    v, n, f, s = g
    return v * [1, -1, 1], n * [1, -1, 1], f[:, ::-1], s


def join(batch):
    offsets = np.cumsum([0] + [len(q[0]) for q in batch[:-1]])
    return tuple(
        np.concatenate([(p[i] + k if i == 2 else p[i]) for p, k in zip(batch, offsets)])
        for i in range(4)
    )


def append(seq, item):
    seq.append(item)
    return len(seq) - 1


def pad(blob, byte=b"\0"):
    return blob + byte * ((-len(blob)) % 4)


def pack(g, buf):
    desc = pad(json.dumps(g, separators=(",", ":"), ensure_ascii=False).encode(), b" ")
    size = 28 + len(desc) + len(buf)
    return (
        struct.pack("<4sIII4s", b"glTF", 2, size, len(desc), b"JSON")
        + desc
        + struct.pack("<I4s", len(buf), b"BIN\0")
        + buf
    )


class Model:
    def __init__(self, src):
        data = Path(src).read_bytes()
        size = struct.unpack_from("<I", data, 12)[0]
        self.g = json.loads(data[20 : 20 + size])
        self.buf = bytearray(data[28 + size :])
        if sha256(data).hexdigest() != BASE:
            # The shipped asset can reproduce its own fitting pass. Old
            # geometry, rig and buffers are immutable, with additions at
            # the end. Remove only this known pass from the in-memory copy.
            if (
                len(self.g["nodes"]) != 697
                or self.g["nodes"][656]["name"] != "RaptorR_Front_Grille_HeaderSeal"
                or self.g["nodes"][-1]["name"] != "RaptorR_Body_CHMSL_CameraBase_R"
            ):
                raise ValueError(f"Use this release of the truck or base SHA-256 {BASE}.")
            for key, limit in [
                ("nodes", 656),
                ("meshes", 616),
                ("bufferViews", 1452),
                ("accessors", 4523),
            ]:
                del self.g[key][limit:]
            for node in self.g["nodes"]:
                if "children" in node:
                    node["children"] = [k for k in node["children"] if k < 656]
            self.g["buffers"][0]["byteLength"] = 9969064
            del self.buf[9969064:]
            if sha256(pack(self.g, self.buf)).hexdigest() != BASE:
                raise ValueError("The original Raptor R model is modified.")
        self.nodes = {n["name"]: n for n in self.g["nodes"]}
        self.parts = defaultdict(lambda: defaultdict(list))
        self.parents = {
            self.g["nodes"][child]["name"]: n["name"]
            for n in self.g["nodes"]
            for child in n.get("children", [])
        }

    def origin(self, name):
        out = np.zeros(3)
        while name:
            node = self.nodes[name]
            assert not any(key in node for key in ("rotation", "scale", "matrix"))
            out += node.get("translation", 0)
            name = self.parents.get(name)
        return out

    def mesh(self, name, number=0):
        m = self.g["meshes"][self.nodes[name]["mesh"]]["primitives"][number]
        k = m["extensions"][DRACO]
        loc = self.g["bufferViews"][k["bufferView"]]
        j = loc.get("byteOffset", 0)
        data = DracoPy.decode(bytes(self.buf[j : j + loc["byteLength"]]))
        v = (data.points + self.origin(name))[:, [0, 2, 1]] * [1000, -1000, 1000]
        normals = data.normals[:, [0, 2, 1]] * [1, -1, 1]
        return v, normals, data.faces.astype(int)

    def put(self, name, material, g, pivot=BODY, both=False):
        if both:
            self.parts[(pivot, name + "_L")][material].append(g)
            self.parts[(pivot, name + "_R")][material].append(reflect(g))
        else:
            self.parts[(pivot, name)][material].append(g)

    def primitive(self, part, material, origin):
        v, n, f, s = part
        pos = v[:, [0, 2, 1]] * [0.001, 0.001, -0.001] - origin
        nor = n[:, [0, 2, 1]] * [1, 1, -1]
        studio = np.c_[s, s + 0.24 * (1 - s)]
        assert np.isfinite(pos).all() and np.isfinite(nor).all()
        assert studio.min() >= 0 and studio.max() <= 1.00001
        blob = DracoPy.encode(
            np.ascontiguousarray(pos, dtype=float),
            np.ascontiguousarray(f, dtype="uint32"),
            normals=np.ascontiguousarray(nor, dtype=float),
            generic_attributes={7: studio.astype("float32")},
            quantization_bits=18,
            normal_quantization_bits=12,
            compression_level=8,
        )
        out = DracoPy.decode(blob)
        assert len(out.faces) == len(f) and np.isfinite(out.points).all()
        uid = {
            ["POSITION", "NORMAL", None, None, "_STUDIO_VISIBILITY"][a["attribute_type"]]: a[
                "unique_id"
            ]
            for a in out.attributes
        }
        assert set(uid) == {"POSITION", "NORMAL", "_STUDIO_VISIBILITY"}
        loc = append(
            self.g["bufferViews"], dict(buffer=0, byteOffset=len(self.buf), byteLength=len(blob))
        )
        self.buf.extend(pad(blob))
        descriptor = {DRACO: dict(bufferView=loc, attributes=uid)}
        acc = self.g["accessors"]
        attrs = {}
        for key in uid:
            meta = dict(
                componentType=5126,
                count=len(out.points),
                type="VEC2" if key == "_STUDIO_VISIBILITY" else "VEC3",
            )
            if key == "POSITION":
                meta.update(min=out.points.min(0).tolist(), max=out.points.max(0).tolist())
            attrs[key] = append(acc, meta)
        indices = append(
            acc,
            dict(
                type="SCALAR",
                count=len(f) * 3,
                componentType=5125 if len(out.points) >= 65535 else 5123,
            ),
        )
        return dict(
            attributes=attrs, indices=indices, material=material, mode=4, extensions=descriptor
        )

    def save(self, dest):
        for (parent, name), parts in self.parts.items():
            label = "RaptorR_" + name
            assert label not in self.nodes
            prim = [
                self.primitive(join(items), mat, self.origin(parent))
                for mat, items in parts.items()
            ]
            m = append(self.g["meshes"], dict(name=label, primitives=prim))
            i = append(self.g["nodes"], dict(name=label, mesh=m))
            self.nodes[parent]["children"].append(i)
            print(i, label, " ".join(str(sum(len(t[2]) for t in part)) for part in parts.values()))
        self.g["buffers"][0]["byteLength"] = len(self.buf)
        glb = pack(self.g, self.buf)
        Path(dest).write_bytes(glb)
        print(sha256(glb).hexdigest(), len(glb))
