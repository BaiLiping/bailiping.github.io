"""Bake per-assembly contact light into the CC850 GLB.
Based on assets/car-detail/bake-contact.py. The engine is shaded separately
from its removable intake to allow inspection of the wiring underneath it.
Run with Python, numpy, scipy, DracoPy and embreex.
"""
from pathlib import Path
import json
import re
import struct
import sys
import DracoPy
import numpy as np
from scipy.spatial.transform import Rotation
from embreex.rtcore_scene import EmbreeScene
from embreex.mesh_construction import TriangleMesh


def matrix(node):
    if "matrix" in node:
        return np.array(node["matrix"]).reshape(4, 4).T
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat(
        node.get("rotation", [0, 0, 0, 1])
    ).as_matrix() * node.get("scale", 1)
    m[:3, 3] = node.get("translation", 0)
    return m


def cluster(path):
    if "Interior_Cabin" in path:
        return "cabin"
    if "Pivot_V8_Engine" in path:
        return (
            "drive"
            if re.search(
                "V8_Intake|V8_Filler|V8_Turbo_feeds|V8_Turbo_clamps|Charge_|Boost_Sensor|Sensor_",
                path,
            )
            else "engine"
        )
    if "/LST_" in path:
        return "cast" if "/LST_Case" in path else "train"
    if re.search("Pivot_Drivetrain|Pivot_Exhaust|Hinge_", path):
        return "gears"
    if "Corner_" in path:
        return "wheel"
    if re.search(r"Pivot_Body_Assembly", path) and not re.search(
        "Lens|Windscreen|Glass|LED|Emblem|Door_Badge|Shield|Ghost_Shield|Brake_lamp|Mirror_Reflector|Wordmark|Letter",
        path,
    ):
        return "body"


def trace(vertices, normals, triangles, reach):
    scene = EmbreeScene()
    geometry = TriangleMesh(scene, vertices, triangles)
    normals /= np.maximum(1e-8, np.linalg.norm(normals, axis=1, keepdims=True))
    origins = vertices + normals * (0.009 * reach)
    visibility = np.zeros(len(vertices), dtype=np.float32)
    weights = np.zeros_like(visibility)
    # Equal-area Fibonacci directions on a sphere. Project on each vertex hemisphere.
    for i in range(64):
        z = (i + 0.5) / 32 - 1
        radius = np.sqrt(1 - z * z)
        angle = i * 2.39996323
        direction = np.array(
            [radius * np.cos(angle), radius * np.sin(angle), z], dtype=np.float32
        )
        w = np.einsum("ij,j->i", normals, direction)
        mask = w > 0
        dist = scene.run(
            origins[mask], direction.reshape(1, 3), dists=float(reach), query="DISTANCE"
        )
        weights[mask] += w[mask]
        visibility[mask] += w[mask] * (1 - dist / reach) ** 2
    occlusion = visibility / np.maximum(weights, 0.00001)
    # Gentle adjacency filter only along connected faces, never across seams.
    i, j, k = triangles.T
    count = np.bincount(triangles.ravel(), minlength=len(occlusion))
    total = sum(
        np.bincount(a, occlusion[b] + occlusion[c], minlength=len(count))
        for a, b, c in ((i, j, k), (j, k, i), (k, i, j))
    )
    return np.clip(0.77 * occlusion + 0.115 * total / np.maximum(count, 1), 0, 1)


def bake(src, dst):
    data = src.read_bytes()
    size = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20 : 20 + size])
    binary = bytearray(data[28 + size :])
    assert not any(
        "_CONTACT" in p["attributes"] for m in doc["meshes"] for p in m["primitives"]
    )
    sets = {}
    seen = set()

    def visit(index, parent, path):
        node = doc["nodes"][index]
        world = parent @ matrix(node)
        path += "/" + node.get("name", "")
        for child in node.get("children", []):
            visit(child, world, path)
        key = cluster(path)
        if not key or "mesh" not in node or node["mesh"] in seen:
            return
        seen.add(node["mesh"])
        for prim in doc["meshes"][node["mesh"]]["primitives"]:
            ext = prim.get("extensions", {}).get("KHR_draco_mesh_compression")
            if not ext or "NORMAL" not in prim["attributes"]:
                continue
            view = doc["bufferViews"][ext["bufferView"]]
            offset = view.get("byteOffset", 0)
            mesh = DracoPy.decode(bytes(binary[offset : offset + view["byteLength"]]))
            if mesh.normals is None or not len(mesh.faces):
                continue
            points = mesh.points @ world[:3, :3].T + world[:3, 3]
            normals = mesh.normals @ np.linalg.inv(world[:3, :3])
            assert doc["accessors"][prim["attributes"]["POSITION"]]["count"] == len(
                points
            )
            sets.setdefault(key, []).append((prim, points, normals, mesh.faces))

    for root in doc["scenes"][doc.get("scene", 0)]["nodes"]:
        visit(root, np.eye(4), "")
    extent = max(
        max(a["max"]) - min(a["min"])
        for a in doc["accessors"]
        if a["type"] == "VEC3" and "max" in a
    )
    units = 1 if extent < 12 else 1000 / 18
    for name, pieces in sets.items():
        starts = np.cumsum([0] + [len(v) for _, v, _, _ in pieces])
        faces = np.vstack(
            [part[3] + start for part, start in zip(pieces, starts)]
        ).astype(np.int32)
        positions = np.vstack([p[1] for p in pieces]).astype(np.float32)
        normals = np.vstack([p[2] for p in pieces]).astype(np.float32)
        reach = {
            "cabin": 0.088,
            "drive": 0.083,
            "engine": 0.096,
            "gears": 0.052,
            "train": 0.014,
            "cast": 0.037,
            "body": 0.115,
            "wheel": 0.070,
        }[name] * units
        contact = trace(positions, normals, faces, reach)
        if name == "body":
            # Avoid projecting the dark cavity through a two-sided sheet.
            contact = (
                np.minimum(contact, trace(positions, -normals, faces, reach)) * 0.95
            )
            # The cooler mouths have a deeper cavity than the 115 mm
            # short-range trace. Sample a second visibility radius on the
            # side returns, fading back to the short trace at the windows.
            x, y, z = (positions / units).T

            def feather(t):
                t = np.clip(t, 0, 1)
                return t * t * (3 - 2 * t)

            mask = (
                feather((abs(z) - 0.68) / 0.055)
                * feather((x + 1.03) / 0.12)
                * feather((0.36 - x) / 0.49)
                * feather((y - 0.118) / 0.09)
                * feather((0.765 - y) / 0.15)
            )
            long_reach = 0.38 * units
            distant = np.minimum(
                trace(positions, normals, faces, long_reach),
                trace(positions, -normals, faces, long_reach),
            )
            contact += mask * np.clip(distant - contact, 0, 0.52) * 1.24
        # Do not freeze the shadow of the stationary case on a rotating tooth.
        contact = np.clip(contact * (0.74 if name == "train" else 1.13), 0, 1)
        assert np.isfinite(contact).all()
        print(
            name,
            len(contact),
            "mean occlusion",
            round(float(contact.mean()), 3),
            flush=True,
        )
        for (prim, *_), lo, hi in zip(pieces, starts, starts[1:]):
            values = contact[lo:hi]
            if values.max() < 0.025:
                continue
            # FLOAT maintains 4-byte alignment for independent vertex streams.
            prim["attributes"]["_CONTACT"] = len(doc["accessors"])
            doc["accessors"].append(
                dict(
                    bufferView=len(doc["bufferViews"]),
                    componentType=5126,
                    count=len(values),
                    type="SCALAR",
                )
            )
            blob = values.astype("<f4").tobytes()
            doc["bufferViews"].append(
                dict(
                    buffer=0, byteOffset=len(binary), byteLength=len(blob), target=34962
                )
            )
            binary.extend(blob)
    doc["buffers"][0]["byteLength"] = len(binary)
    raw = json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode()
    raw += b" " * (-len(raw) % 4)
    header = struct.pack(
        "<4sIII4s", b"glTF", 2, 28 + len(raw) + len(binary), len(raw), b"JSON"
    )
    dst.write_bytes(header + raw + struct.pack("<I4s", len(binary), b"BIN\0") + binary)


if __name__ == "__main__":
    bake(*map(Path, sys.argv[1:]))
