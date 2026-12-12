"""Rebuild the front panels from the original orbit, keeping the vehicle rig.

Run after nose.py and before bake-contact.py. Coordinates are full-size mm,
X forward, Y driver side, Z up. The aperture and trim follow the same curves.
"""
from pathlib import Path
from copy import copy
import runpy
import sys
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree, Delaunay
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

DETAIL = Path(__file__).resolve().parents[2] / "assets/car-detail"
nose = runpy.run_path(str(DETAIL / "porsche-openings/nose.py"))
previous = runpy.run_path(str(DETAIL / "porsche-openings/gt3_front.py"))
MatModel = nose["Model"]
BODY = "Pivot_Body_Assembly"
LID = "Pivot_Front_Lid"
SHELL = "GT3_Body_Shell_Lugano_Blue_Q5G"
HOOD = "GT3_Front_Lid_Lugano_Blue_Q5G"
BASE = "c43324ac812b5ad0f8af21e3d5ed223d3e2c035e476cd93faafcd4e88b6c37be"
X, Y, Z = np.eye(3)
chord = 1040.0


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.0e-12)


def ease(x, lo=0.0, hi=1.0):
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def vec(*a):
    return np.stack(np.broadcast_arrays(*a), axis=-1)


def curve(data, t=None, kind=CubicSpline):
    """Chord-weighted interpolation of a measured open curve."""
    p = np.asarray(data, float)
    if t is None:
        t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=-1) ** 0.7)]
        t /= t[-1]
    return kind(t, p, axis=0)


def split_groups(v, f):
    e = f[:, [0, 1, 1, 2, 2, 0]].astype(int).reshape(-1, 2)
    _, l = connected_components(
        coo_matrix((np.ones(len(e)), e.T), shape=(len(v), len(v))), directed=False
    )
    return l, np.bincount(l).argsort()[::-1]


def normal_uv(F, u, v, eps=0.01):
    return unit(np.cross(F(u + eps, v) - F(u - eps, v), F(u, v + eps) - F(u, v - eps)))


def normals(v, f):
    a, b, c = v[f].transpose(1, 0, 2)
    n = unit(np.cross(b - a, c - a))
    w = np.zeros_like(v)
    for i in range(3):
        q, p, r = v[f[:, [i, (i + 1) % 3, (i + 2) % 3]]].transpose(1, 0, 2)
        angle = np.arccos(np.clip((unit(p - q) * unit(r - q)).sum(1), -1, 1))
        np.add.at(w, f[:, i], n * angle[:, None])
    return unit(w)


def grid_faces(rows, cols, loop=False):
    a = np.arange(rows * cols).reshape(rows, cols)
    i, j = a[:-1], np.roll(a[:-1], -1, axis=1)
    if not loop:
        i, j = i[:, :-1], j[:, :-1]
    return np.stack([i, j, i + cols, j, j + cols, i + cols], axis=-1).reshape(-1, 3)


def triangulate(boundary, holes, spacing, extra=()):
    """Fill a trimmed surface. Enforce every segment of its trim loops.

    Refine only missing constraints, then flood from the exterior and holes.
    Boundary samples come first, in curve order, for matching flanges.
    """
    rings = [np.asarray(b, float) for b in [boundary, *holes]]
    a, b = boundary.min(0)
    c, d = boundary.max(0)
    x, y = np.meshgrid(np.arange(a, c, spacing), np.arange(b, d, spacing))
    inside = np.c_[x.ravel(), y.ravel()]
    if extra:
        add = np.vstack(extra)
        keep = cKDTree(add).query(inside)[0] > 0.43 * spacing
        inside = np.vstack([inside[keep], add])
    for step in range(9):
        ring = np.vstack(rings)
        offset = np.cumsum([0] + [len(r) for r in rings])
        E = np.vstack(
            [
                np.c_[idx, np.roll(idx, -1)]
                for idx in [np.arange(a, b) for a, b in zip(offset, offset[1:])]
            ]
        )
        L, H = ring[E].transpose(1, 0, 2)
        clear = 0.55 * np.linalg.norm(L - H, axis=-1)
        near = cKDTree(ring).query(inside)[0] > 0.46 * spacing
        for js in cKDTree(inside).query_ball_point((L + H) * 0.5, clear):
            near[js] = False
        q = np.vstack((ring, inside[near]))
        mesh = Delaunay(q)
        f = mesh.simplices
        edges = np.sort(f[:, [[1, 2], [2, 0], [0, 1]]], axis=2)
        code = edges[:, :, 0].astype(np.int64) * len(q) + edges[:, :, 1]
        ids = E.min(1).astype(np.int64) * len(q) + E.max(1)
        missing = ~np.isin(ids, code)
        if not missing.any():
            break
        for j, (a, b) in enumerate(zip(offset, offset[1:])):
            k = np.where(missing[a:b])[0]
            rings[j] = np.insert(rings[j], k + 1, (L[k + a] + H[k + a]) * 0.5, axis=0)
    else:
        raise ValueError("Constrained edge recovery failed")
    nbr = mesh.neighbors
    allow = (nbr >= 0) & ~np.isin(code, ids)
    idx, side = np.where(allow)
    _, components = connected_components(
        coo_matrix((np.ones(len(idx)), (idx, nbr[idx, side])), shape=(len(f), len(f))),
        directed=False,
    )
    pt = f[np.unique(components, return_index=True)[1]]
    x, y = q[pt].mean(1).T
    a, b = L.T
    c, d = H.T
    valid = (
        (
            ((b > y[:, None]) != (d > y[:, None]))
            & (x[:, None] < (c - a) * (y[:, None] - b) / (d - b + 1e-20) + a)
        ).sum(1)
        % 2
    ) == 1
    f = f[valid[components]]
    use, inv = np.unique(f.ravel(), return_inverse=True)
    if not np.array_equal(use[: len(ring)], np.arange(len(ring))):
        raise ValueError("Detached point on trim line")
    return q[use], inv.reshape(-1, 3), rings


class Car(MatModel):
    def __init__(self, path):
        super().__init__(path, 18, BASE)
        self.lookup = {n["name"]: i for i, n in enumerate(self.g["nodes"])}
        self.parents = {j: p["name"] for p in self.g["nodes"] for j in p.get("children", [])}
        self.mats = {m["name"][4:]: i for i, m in enumerate(self.g["materials"])}
        self.paint = self.mats["Lugano_Blue_Q5G"]
        self.black = self.mats["Aero_Matte_Black"]
        self.seal = self.mats["Black_Duct"]
        self.cache = {}

    def part(self, parent, name):
        super().part(parent, name)
        if parent == LID:
            self.t = self.t + np.array(self.nodes[BODY]["translation"])

    def use(self, name, parent=BODY):
        if name in self.nodes:
            parent = self.parents[self.lookup[name]]
            if parent not in (BODY, LID):
                raise ValueError(parent)
            self.replacements[name] = True
        self.part(parent, name)

    def get(self, name, index=0):
        k = name, index
        if k not in self.cache:
            # Reading an original part must leave the current output pivot alone.
            reader = copy(self)
            reader.part(self.parents[self.lookup[name]], name)
            v, n, f = reader.read(name, index)
            prim = self.g["meshes"][self.nodes[name]["mesh"]]["primitives"][index]
            assert "COLOR_0" not in prim["attributes"] and "TANGENT" not in prim["attributes"]
            if "TEXCOORD_0" in prim["attributes"]:
                self.restore[name, prim["material"]] = dict(
                    uv=np.ascontiguousarray(reader.decoded.tex_coord, dtype=float)
                )
            self.cache[k] = (v, n, f.astype(int), prim["material"])
        return self.cache[k]

    def layer(self, mat, v, f, n=None, flip=False, mirror=False):
        v = np.asarray(v).reshape(-1, 3)
        f = np.asarray(f).reshape(-1, 3)
        if flip:
            f = f[:, ::-1]
        if n is None:
            n = normals(v, f)
        n = n.reshape(-1, 3)
        if mirror:
            m = np.array([1, -1, 1])
            self.put(mat, v * m, n * m, f[:, ::-1])
        self.put(mat, v, n, f)

    def grid(self, mat, rows, loop=False, **args):
        rows = np.array(rows)
        self.layer(mat, rows, grid_faces(*rows.shape[:2], loop), **args)

    def coat(self, name, rgb, metal=0.12, rough=0.42):
        self.g["materials"].append(
            dict(
                name="Mat_" + name,
                doubleSided=True,
                pbrMetallicRoughness=dict(
                    baseColorFactor=[*rgb, 1], metallicFactor=metal, roughnessFactor=rough
                ),
            )
        )
        self.mats[name] = len(self.g["materials"]) - 1
        return self.mats[name]

    def save(self, dst):
        for _, name in self.parts:
            if name in self.nodes:
                self.nodes[name].pop("translation", None)
        super().save(dst)
        nose["compact"](dst)


def build(src, dst):
    if src.resolve() == dst.resolve():
        raise ValueError("Keep the original pre-contact asset")
    from bonnet import bonnet
    from wings import wings
    from apron import apron
    from intakes import opening

    car = Car(src)
    bonnet(car)
    wings(car)
    apron(car)
    opening(car)
    car.save(dst)


if __name__ == "__main__":
    sys.modules["surface"] = sys.modules[__name__]
    build(*map(Path, sys.argv[1:]))
