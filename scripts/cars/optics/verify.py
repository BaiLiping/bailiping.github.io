"""Audit decoded compressed primitives, retained hierarchies and dimensions."""

from pathlib import Path
import numpy as np
from hashlib import sha256
from vehicle import Model
import struct, json, sys


def inspect(path):
    raw = Path(path).read_bytes()
    g = json.loads(raw[20 : 20 + struct.unpack_from("<I", raw, 12)[0]])
    return g, sha256(raw).hexdigest()


def audit(before, after):
    a, _ = inspect(before)
    b, digest = inspect(after)
    m = Model(after, 1000 if Path(after).name.startswith("ford") else 18, digest)
    for i, old in enumerate(a["nodes"]):
        new = b["nodes"][i]
        for k in ("name", "translation", "rotation", "scale", "extras", "mesh", "matrix"):
            assert new.get(k) == old.get(k), (i, k)
        assert old.get("children", []) == [
            x for x in new.get("children", []) if x < len(a["nodes"])
        ]
    triangles = 0
    for i, obj in enumerate(b["nodes"]):
        if "mesh" not in obj:
            continue
        for j, prim in enumerate(b["meshes"][obj["mesh"]]["primitives"]):
            data = m.decode(i, j)
            v = data.points
            n = data.normals
            f = data.faces
            assert np.isfinite(v).all() and np.isfinite(n).all() and f.max() < len(v)
            assert all(b["accessors"][ix]["count"] == len(v) for ix in prim["attributes"].values())
            assert f.size == b["accessors"][prim["indices"]]["count"]
            triangles += len(f)
    print(
        Path(after).name,
        digest,
        "nodes",
        len(b["nodes"]),
        "new",
        len(b["nodes"]) - len(a["nodes"]),
        "pivots",
        sum(o["name"].startswith("Pivot_") for o in b["nodes"]),
        "triangles",
        triangles,
        flush=True,
    )


if __name__ == "__main__":
    audit(*sys.argv[1:])
