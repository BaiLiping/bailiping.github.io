"""Append precisely located parts or revise a compressed primitive in a copy of a GLB.
X forward, Y up, Z passenger side. Coordinates in millimetres. Existing rigs are immutable.
"""

from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from hashlib import sha256
import struct, json, io
import DracoPy
from PIL import Image

DRACO = "KHR_draco_mesh_compression"


def append(seq, item):
    seq.append(item)
    return len(seq) - 1


def pad(b, fill=b"\0"):
    return b + fill * ((-len(b)) % 4)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-10)


def rgb(x):
    return [*x, 1] if len(x) == 3 else x


def grid(pts, outward=None, wrap=False):
    a = np.asarray(pts)
    n, m = a.shape[:2]
    ids = np.arange(m * n).reshape(n, m)
    if wrap:
        ids = np.c_[ids, ids[:, 0]]
    i, j, k, l = ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]
    f = np.stack([i, j, k, i, k, l], -1).reshape(-1, 3)
    du = (
        unit(np.roll(a, -1, axis=1) - np.roll(a, 1, axis=1))
        if wrap
        else unit(np.gradient(a, axis=1))
    )
    normal = unit(np.cross(du, unit(np.gradient(a, axis=0))))
    if outward is not None and np.mean(normal @ outward) < 0:
        normal = -normal
        f = f[:, ::-1]
    return a.reshape(-1, 3), normal.reshape(-1, 3), f


def combine(parts):
    v, n, f = zip(*parts)
    return (
        np.vstack(v),
        np.vstack(n),
        np.vstack([tri + start for tri, start in zip(f, np.cumsum([0] + [len(a) for a in v]))]),
    )


def lathe(center, axis, pr, N=64):
    center = np.asarray(center)
    w = unit(np.asarray(axis, float))
    u = unit(np.cross([0, 1, 0] if abs(w[1]) < 0.9 else [1, 0, 0], w))
    v = np.cross(w, u)
    a = np.arange(N) * 2 * np.pi / N
    b = np.cos(a[:, None]) * u + np.sin(a[:, None]) * v
    return grid([center + w * z + r * b for z, r in pr], wrap=True)


class Model:
    def __init__(self, path, scale, digest):
        raw = Path(path).read_bytes()
        assert sha256(raw).hexdigest() == digest, "Use the documented input GLB"
        length = struct.unpack_from("<I", raw, 12)[0]
        self.d = d = json.loads(raw[20 : 20 + length])
        self.buf = bytearray(raw[28 + length :])
        self.scale = scale
        self.nodes = d["nodes"]
        self.world = {}
        self.parents = {}

        def visit(i, p, a):
            n = self.nodes[i]
            t = np.eye(4)
            assert "matrix" not in n and "scale" not in n
            t[:3, 3] = np.array(n.get("translation", [0, 0, 0])) * scale
            if "rotation" in n:
                t[:3, :3] = Rotation.from_quat(n["rotation"]).as_matrix()
            self.world[i] = a @ t
            self.parents[i] = p
            for j in n.get("children", []):
                visit(j, i, self.world[i])

        for i in d["scenes"][d.get("scene", 0)]["nodes"]:
            visit(i, None, np.eye(4))
        self.materials = d["materials"]
        self.names = {n["name"]: i for i, n in enumerate(self.nodes)}

    def prim(self, i, j=0):
        return self.d["meshes"][self.nodes[i]["mesh"]]["primitives"][j]

    def decode(self, i, j=0):
        p = self.prim(i, j)
        view = self.d["bufferViews"][p["extensions"][DRACO]["bufferView"]]
        k = view.get("byteOffset", 0)
        return DracoPy.decode(bytes(self.buf[k : k + view["byteLength"]]))

    def read(self, i, j=0):
        m = self.decode(i, j)
        t = self.world[i]
        return m.points @ t[:3, :3].T * self.scale + t[:3, 3], m.normals @ t[:3, :3].T, m.faces

    def material(self, name, base, metal, rough, clear=0, emit=None):
        mat = {
            "name": name,
            "doubleSided": True,
            "pbrMetallicRoughness": dict(
                baseColorFactor=rgb(base), metallicFactor=metal, roughnessFactor=rough
            ),
        }
        if clear:
            mat["extensions"] = {
                "KHR_materials_clearcoat": {
                    "clearcoatFactor": clear,
                    "clearcoatRoughnessFactor": 0.08,
                }
            }
        if emit:
            mat["emissiveFactor"] = emit
        if len(base) == 4 and base[3] < 1:
            mat["alphaMode"] = "BLEND"
        return append(self.materials, mat)

    def blob(self, b):
        idx = append(
            self.d["bufferViews"], dict(buffer=0, byteOffset=len(self.buf), byteLength=len(b))
        )
        self.buf.extend(pad(b))
        return idx

    def texture(self, name, pixels):
        b = io.BytesIO()
        Image.fromarray(np.uint8(np.clip(pixels, 0, 255))).save(b, format="PNG", optimize=True)
        im = append(
            self.d["images"],
            dict(name=name, bufferView=self.blob(b.getvalue()), mimeType="image/png"),
        )
        return dict(index=append(self.d["textures"], dict(source=im)))

    def encode(self, frame, geometry, mat, uv=None, color=None, visibility=None):
        t = self.world[frame]
        v, n, f = geometry
        p = np.ascontiguousarray((v - t[:3, 3]) @ t[:3, :3] / self.scale, dtype="d")
        n = np.ascontiguousarray(unit(n) @ t[:3, :3], dtype="d")
        f = np.ascontiguousarray(f, dtype="uint32")
        assert (
            len(n) == len(p) and np.isfinite(p).all() and np.isfinite(n).all() and f.max() < len(p)
        )
        if uv is not None:
            uv = np.ascontiguousarray(uv, dtype="d")
        if color is not None:
            color = np.ascontiguousarray(color, dtype=np.uint8)
        generic = (
            None if visibility is None else {0: np.ascontiguousarray(visibility, dtype=np.float32)}
        )
        b = DracoPy.encode(
            p,
            f,
            normals=n,
            colors=color,
            tex_coord=uv,
            generic_attributes=generic,
            quantization_bits=16,
            normal_quantization_bits=13,
            tex_coord_quantization_bits=16,
            compression_level=8,
        )
        mesh = DracoPy.decode(b)
        assert (
            np.isfinite(mesh.points).all()
            and np.isfinite(mesh.normals).all()
            and mesh.faces.max() < len(mesh.points)
        )
        count = len(mesh.points)
        access = self.d["accessors"]
        tags = ["POSITION", "NORMAL", "COLOR_0", "TEXCOORD_0", "_STUDIO_VISIBILITY"]
        ids = {tags[a["attribute_type"]]: a["unique_id"] for a in mesh.attributes}
        attrs = {}
        for tag in ids:
            acc = dict(componentType=5126, count=count, type="VEC2" if tag in tags[3:] else "VEC3")
            if tag == "POSITION":
                acc.update(min=mesh.points.min(0).tolist(), max=mesh.points.max(0).tolist())
            if tag == "COLOR_0":
                acc.update(componentType=5121, normalized=True)
            attrs[tag] = append(access, acc)
        indices = append(
            access,
            dict(
                componentType=5125 if count >= 65535 else 5123, count=mesh.faces.size, type="SCALAR"
            ),
        )
        return dict(
            indices=indices,
            attributes=attrs,
            material=mat,
            extensions={DRACO: dict(bufferView=self.blob(b), attributes=ids)},
        )

    def add(self, parent, name, geometry, mat, **options):
        assert name not in self.names
        prim = self.encode(parent, geometry, mat, **options)
        mesh = append(self.d["meshes"], dict(name=name, primitives=[prim]))
        idx = append(self.nodes, dict(mesh=mesh, name=name))
        self.nodes[parent]["children"].append(idx)

    def update(self, i, **opts):
        p = self.prim(i)
        mesh = self.decode(i)
        if "TEXCOORD_0" in p["attributes"]:
            opts.setdefault("uv", mesh.tex_coord)
        if "COLOR_0" in p["attributes"]:
            opts.setdefault("color", mesh.colors)
        if "_STUDIO_VISIBILITY" in p["attributes"]:
            opts.setdefault(
                "visibility", next(x["data"] for x in mesh.attributes if x["attribute_type"] == 4)
            )
        ans = self.encode(
            i, opts.pop("geometry", self.read(i)), opts.pop("mat", p["material"]), **opts
        )
        p.clear()
        p.update(ans)

    def tangents(self):
        """Store tangent frames on normal-mapped parts in decoded vertex order.
        Use an ordinary glTF accessor so no Draco data need to be re-encoded.
        """
        cache = {}
        for i, node in enumerate(self.nodes):
            if "mesh" not in node:
                continue
            for j, p in enumerate(self.d["meshes"][node["mesh"]]["primitives"]):
                mat = self.materials[p["material"]]
                if "normalTexture" not in mat or "TANGENT" in p["attributes"]:
                    continue
                mesh = self.decode(i, j)
                f = mesh.faces
                pos = np.asarray(mesh.points, float)
                norm = unit(np.asarray(mesh.normals, float))
                uv = np.asarray(mesh.tex_coord, float)
                ab, ac = (pos[f[:, k]] - pos[f[:, 0]] for k in (1, 2))
                b, c = (uv[f[:, k]] - uv[f[:, 0]] for k in (1, 2))
                det = b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]
                orient = np.where(np.abs(det) < 1e-14, 0, np.sign(det))[:, None]
                U = unit((ab * c[:, 1, None] - ac * b[:, 1, None]) * orient)
                V = unit((ac * b[:, 0, None] - ab * c[:, 0, None]) * orient)
                T = np.zeros_like(pos)
                B = np.zeros_like(pos)
                for k in range(3):
                    np.add.at(T, f[:, k], U)
                    np.add.at(B, f[:, k], V)
                T -= norm * np.sum(norm * T, axis=1, keepdims=True)
                bad = np.linalg.norm(T, axis=1) < 1e-8
                T[bad] = np.cross(norm[bad], np.eye(3)[np.abs(norm[bad]).argmin(1)])
                T = unit(T)
                hand = np.where(np.sum(np.cross(norm, T) * B, axis=1) < 0, -1.0, 1.0)
                a = np.c_[T, hand].astype("<f4")
                assert np.max(np.abs(np.linalg.norm(a[:, :3], axis=1) - 1)) < 0.0001
                raw = a.tobytes()
                if raw not in cache:
                    idx = self.blob(raw)
                    self.d["bufferViews"][idx]["target"] = 34962
                    cache[raw] = append(
                        self.d["accessors"],
                        dict(bufferView=idx, componentType=5126, count=len(a), type="VEC4"),
                    )
                p["attributes"]["TANGENT"] = cache[raw]

    def write(self, dst):
        self.tangents()
        self.d["buffers"][0]["byteLength"] = len(self.buf)
        j = pad(json.dumps(self.d, ensure_ascii=False, separators=(",", ":")).encode(), b" ")
        out = (
            struct.pack("<4sIII4s", b"glTF", 2, len(j) + len(self.buf) + 28, len(j), b"JSON")
            + j
            + struct.pack("<I4s", len(self.buf), b"BIN\0")
            + self.buf
        )
        Path(dst).write_bytes(out)
        print(dst, len(out), sha256(out).hexdigest())
