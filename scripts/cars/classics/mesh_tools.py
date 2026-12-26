"""Mesh primitives for the two gallery GLBs. Axes follow glTF (+Y up)."""

from pathlib import Path
import json, struct
import numpy as np
import DracoPy
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def unit(a):
    a = np.asarray(a, dtype=float)
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def normals(positions, faces, weld=True):
    if weld:
        _, indices = np.unique(np.round(positions, 6), axis=0, return_inverse=True)
    else:
        indices = np.arange(len(positions))
    triangles = positions[faces]
    contributions = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    out = np.zeros((indices.max() + 1, 3))
    face_normals = unit(contributions)
    for i in range(3):
        e1 = triangles[:, (i + 1) % 3] - triangles[:, i]
        e2 = triangles[:, (i + 2) % 3] - triangles[:, i]
        angle = np.arctan2(np.linalg.norm(np.cross(e1, e2), axis=1), np.einsum("ij,ij->i", e1, e2))
        np.add.at(out, indices[faces[:, i]], face_normals * angle[:, None])
    return unit(out)[indices]


class Geometry:
    def __init__(self):
        self.positions, self.faces = [], []

    def patch(self, positions, faces, toward=None):
        p = np.asarray(positions, dtype=float).reshape(-1, 3)
        f = np.asarray(faces, dtype=int).reshape(-1, 3)
        if toward is not None:
            tri = p[f]
            n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            if np.dot(n.sum(0), toward) < 0:
                f = f[:, ::-1]
        self.faces.extend((f + len(self.positions)).tolist())
        self.positions.extend(p.tolist())

    def rings(self, rings, reverse=False, toward=None):
        """Join equal closed contours. Winding follows the first contour, then the loft."""
        grid = np.asarray(rings)
        h, w = grid.shape[:2]
        ids = np.arange(h * w).reshape(h, w)
        a, b = ids[:-1], np.roll(ids[:-1], -1, axis=1)
        c, d = np.roll(ids[1:], -1, axis=1), ids[1:]
        f = np.concatenate([np.stack([a, b, c], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
        self.patch(grid.reshape(-1, 3), f[:, ::-1] if reverse else f, toward)

    def tube(self, path, radius, sides=8, close=False):
        pts = np.array(path, dtype=float)
        if close:
            pts = np.vstack([pts, pts[0]])
        tangent = unit(np.gradient(pts, axis=0))
        if close:
            tangent[0] = tangent[-1] = unit(pts[1] - pts[-2])
        ref = np.eye(3)[np.argmin(abs(tangent[0]))]
        frames = []
        for t in tangent:
            ref = unit(ref - np.dot(ref, t) * t)
            frames.append([ref, np.cross(t, ref)])
        a = np.arange(sides) * 2 * np.pi / sides
        basis = np.stack([np.cos(a), np.sin(a)])
        rings = pts[:, None, :] + radius * np.einsum("ntd,tk->nkd", np.array(frames), basis)
        self.rings(rings)

    def arrays(self):
        p = np.array(self.positions)
        f = np.array(self.faces)
        return {"POSITION": p, "NORMAL": normals(p, f)}, f


class GLB:
    def __init__(self, filename):
        binary = Path(filename).read_bytes()
        self.doc = json.loads(binary[20 : 20 + struct.unpack_from("<I", binary, 12)[0]])
        self.bin = bytearray(binary[28 + struct.unpack_from("<I", binary, 12)[0] :])
        self.lookup = {n["name"]: i for i, n in enumerate(self.doc["nodes"])}
        self.materials = {m["name"]: i for i, m in enumerate(self.doc["materials"])}
        self.decoded = {}

    def mat(self, name, color, metal=0, rough=0.4):
        if name not in self.materials:
            self.materials[name] = len(self.doc["materials"])
            self.doc["materials"].append(
                {
                    "name": name,
                    "doubleSided": True,
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [*color, 1],
                        "metallicFactor": metal,
                        "roughnessFactor": rough,
                    },
                }
            )
        return name

    def part(self, name):
        return self.doc["nodes"][self.lookup[name]]

    def primitive(self, name):
        return self.doc["meshes"][self.part(name)["mesh"]]["primitives"][0]

    def get_accessor(self, i):
        a = self.doc["accessors"][i]
        v = self.doc["bufferViews"][a["bufferView"]]
        n = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        dt = np.dtype({5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]])
        offset = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.ndarray(
            (a["count"], n),
            dtype=dt,
            buffer=self.bin,
            offset=offset,
            strides=(v.get("byteStride", n * dt.itemsize), dt.itemsize),
        ).copy()

    def arrays(self, name):
        if name in self.decoded:
            return self.decoded[name]
        p = self.primitive(name)
        comp = p.get("extensions", {}).get("KHR_draco_mesh_compression")
        if comp:
            b = self.doc["bufferViews"][comp["bufferView"]]
            start = b.get("byteOffset", 0)
            mesh = DracoPy.decode(bytes(self.bin[start : start + b["byteLength"]]))
            attrs = {
                k: mesh.get_attribute_by_unique_id(i)["data"].copy() for k, i in comp["attributes"].items()
            }
            f = mesh.faces.copy()
        else:
            attrs = {k: self.get_accessor(i) for k, i in p["attributes"].items()}
            f = self.get_accessor(p["indices"]).reshape(-1, 3)
        self.decoded[name] = attrs, f
        return attrs, f

    def put_accessor(self, a, field):
        dims = 1 if a.ndim == 1 else a.shape[1]
        if field == "indices":
            code, dt = (5123, "<u2") if a.max() < 65536 else (5125, "<u4")
        else:
            code, dt = 5126, "<f4"
        data = np.ascontiguousarray(a, dtype=dt)
        self.bin.extend(bytes((-len(self.bin)) % 4))
        v = len(self.doc["bufferViews"])
        self.doc["bufferViews"].append(
            {
                "buffer": 0,
                "byteOffset": len(self.bin),
                "byteLength": data.nbytes,
                "target": 34963 if field == "indices" else 34962,
            }
        )
        self.bin.extend(data.tobytes())
        acc = {
            "bufferView": v,
            "componentType": code,
            "count": len(data),
            "type": {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4"}[dims],
        }
        if field == "POSITION":
            acc.update(min=data.min(0).tolist(), max=data.max(0).tolist())
        self.doc["accessors"].append(acc)
        return len(self.doc["accessors"]) - 1

    def write_arrays(self, attrs, f, mat):
        return {
            "attributes": {k: self.put_accessor(np.asarray(v), k) for k, v in attrs.items()},
            "indices": self.put_accessor(np.asarray(f).ravel(), "indices"),
            "material": self.materials[mat] if isinstance(mat, str) else mat,
        }

    def replace(self, name, attrs, f):
        p = self.primitive(name)
        mat = p["material"]
        self.doc["meshes"][self.part(name)["mesh"]]["primitives"] = [self.write_arrays(attrs, f, mat)]
        self.decoded[name] = (attrs, f)

    def add(self, name, parent, geometry, material, translation=None, clone=None):
        if clone is None:
            attrs, f = geometry.arrays()
            m = len(self.doc["meshes"])
            self.doc["meshes"].append({"name": name, "primitives": [self.write_arrays(attrs, f, material)]})
        else:
            m = self.part(clone)["mesh"]
        o = {"name": name, "mesh": m}
        if translation is not None:
            o["translation"] = np.array(translation, dtype=float).tolist()
        self.lookup[name] = len(self.doc["nodes"])
        self.part(parent).setdefault("children", []).append(self.lookup[name])
        self.doc["nodes"].append(o)

    def remove_geometry(self, name):
        # The assembly node and all existing pivot references retain their identity.
        self.part(name).pop("mesh", None)

    def remove_islands(self, name, predicate):
        a, f = self.arrays(name)
        pos = a["POSITION"]
        _, links = np.unique(pos.round(6), axis=0, return_inverse=True)
        graph = coo_matrix(
            (np.ones(3 * len(f)), (links[f.ravel()], links[np.roll(f, -1, axis=1).ravel()])),
            shape=(links.max() + 1, links.max() + 1),
        )
        _, groups = connected_components(graph, directed=False)
        groups = groups[links]
        keep = np.ones(len(pos), bool)
        for i in np.unique(groups):
            ix = groups == i
            if predicate(pos[ix]):
                keep[ix] = False
        if keep.all():
            raise ValueError("No matching geometry in " + name)
        if not keep.any():
            self.remove_geometry(name)
            return
        mapping = np.cumsum(keep) - 1
        self.replace(name, {k: v[keep] for k, v in a.items()}, mapping[f[keep[f].all(1)]])

    def compress_solids(self):
        """Draco-pack opaque geometry using the same decoder already deployed by the studios."""
        used = {n["mesh"] for n in self.doc["nodes"] if "mesh" in n}
        for idx in sorted(used):
            for p in self.doc["meshes"][idx]["primitives"]:
                if p.get("extensions") or set(p["attributes"]) != {"POSITION", "NORMAL"}:
                    continue
                at = p["attributes"]
                pos = self.get_accessor(at["POSITION"]).astype(float)
                norm = self.get_accessor(at["NORMAL"]).astype(float)
                norm[np.linalg.norm(norm, axis=1) < 0.25] = [0, 1, 0]
                faces = self.get_accessor(p["indices"]).reshape(-1, 3).astype(np.uint32)
                encoded = DracoPy.encode(
                    pos,
                    faces,
                    normals=norm,
                    compression_level=7,
                    quantization_bits=16,
                    normal_quantization_bits=13,
                )
                mesh = DracoPy.decode(encoded)
                n = len(mesh.points)
                self.bin.extend(bytes((-len(self.bin)) % 4))
                view = len(self.doc["bufferViews"])
                self.doc["bufferViews"].append(
                    {"buffer": 0, "byteOffset": len(self.bin), "byteLength": len(encoded)}
                )
                self.bin.extend(encoded)
                for field in at:
                    acc = {"componentType": 5126, "count": n, "type": "VEC3"}
                    if field == "POSITION":
                        acc.update(min=mesh.points.min(0).tolist(), max=mesh.points.max(0).tolist())
                    at[field] = len(self.doc["accessors"])
                    self.doc["accessors"].append(acc)
                p["indices"] = len(self.doc["accessors"])
                self.doc["accessors"].append(
                    {
                        "componentType": 5123 if n < 65536 else 5125,
                        "count": int(mesh.faces.size),
                        "type": "SCALAR",
                    }
                )
                attrs = {
                    ("POSITION" if x["attribute_type"] == 0 else "NORMAL"): x["unique_id"]
                    for x in mesh.attributes
                }
                p["extensions"] = {"KHR_draco_mesh_compression": {"bufferView": view, "attributes": attrs}}
        for arr in ["extensionsUsed", "extensionsRequired"]:
            if "KHR_draco_mesh_compression" not in self.doc.setdefault(arr, []):
                self.doc[arr].append("KHR_draco_mesh_compression")

    def save(self, path):
        self.compress_solids()
        # Compact replaced payloads, preserving untouched Draco data, textures and custom attributes.
        d = self.doc
        keep_m = sorted({n["mesh"] for n in d["nodes"] if "mesh" in n})
        mm = {v: i for i, v in enumerate(keep_m)}
        for n in d["nodes"]:
            if "mesh" in n:
                n["mesh"] = mm[n["mesh"]]
        d["meshes"] = [d["meshes"][i] for i in keep_m]
        prims = [p for m in d["meshes"] for p in m["primitives"]]
        used_a = sorted({i for p in prims for i in [*p["attributes"].values(), p["indices"]]})
        ma = {v: i for i, v in enumerate(used_a)}
        d["accessors"] = [d["accessors"][i] for i in used_a]
        for p in prims:
            p["indices"] = ma[p["indices"]]
            p["attributes"] = {k: ma[v] for k, v in p["attributes"].items()}
        refs = (
            [a for a in d["accessors"] if "bufferView" in a]
            + [im for im in d.get("images", []) if "bufferView" in im]
            + [
                p["extensions"]["KHR_draco_mesh_compression"]
                for p in prims
                if "KHR_draco_mesh_compression" in p.get("extensions", {})
            ]
        )
        views = sorted({x["bufferView"] for x in refs})
        mv = {v: i for i, v in enumerate(views)}
        blob = bytearray()
        for i in views:
            v = d["bufferViews"][i]
            start = v.get("byteOffset", 0)
            blob.extend(bytes((-len(blob)) % 4))
            v["byteOffset"] = len(blob)
            blob.extend(self.bin[start : start + v["byteLength"]])
        for rr in refs:
            rr["bufferView"] = mv[rr["bufferView"]]
        d["bufferViews"] = [d["bufferViews"][i] for i in views]
        d["buffers"][0]["byteLength"] = len(blob)
        blob.extend(bytes((-len(blob)) % 4))
        j = json.dumps(d, ensure_ascii=False, separators=(",", ":")).encode()
        j += b" " * ((-len(j)) % 4)
        Path(path).write_bytes(
            struct.pack("<4sIIII", b"glTF", 2, 28 + len(j) + len(blob), len(j), 0x4E4F534A)
            + j
            + struct.pack("<I4s", len(blob), b"BIN\0")
            + blob
        )


def deform(glb, name, transform):
    """Carry authored split normals through a smooth spatial deformation."""
    attrs, faces = glb.arrays(name)
    p = attrs["POSITION"].astype(float)
    scale = np.ptp(p, axis=0).max()
    eps = scale * 1e-5
    jac = np.stack([(transform(p + e) - transform(p - e)) / (2 * eps) for e in np.eye(3) * eps], axis=-1)
    attrs = dict(
        attrs,
        POSITION=transform(p),
        NORMAL=unit(np.linalg.solve(jac.transpose(0, 2, 1), attrs["NORMAL"][:, :, None])[:, :, 0]),
    )
    if "TANGENT" in attrs:
        old = attrs["TANGENT"]
        attrs["TANGENT"] = np.column_stack((unit(np.einsum("nij,nj->ni", jac, old[:, :3])), old[:, 3]))
    glb.replace(name, attrs, faces)
