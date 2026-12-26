"""Model-space edits for the three archived gallery assemblies. glTF +Y up."""

from query import Editor, Cast
from mesh_tools import Geometry, deform, unit, normals
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline, RectBivariateSpline
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent
SITE = Path.cwd() / "build"
FILES = {
    "acura": "acura-integra-gsr/integra.glb",
    "crv": "honda-crv-2003/honda-crv-2003.glb",
    "civic": "honda-civic-coupe-2005/civic.glb",
}


def smooth(t, a, b):
    t = np.clip((t - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def gauss(t, m, w):
    return np.exp(-(((t - m) / w) ** 2))


def eased(path, n=45):
    p = np.asarray(path)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return CubicSpline(arc, p)(np.linspace(0, arc[-1], n))


def pbr(g, n, rgb=None, rough=None, metal=None, alpha=None, coat=None):
    m = g.doc["materials"][g.materials[n]]
    p = m["pbrMetallicRoughness"]
    if rgb is not None:
        p["baseColorFactor"] = [*rgb, p.get("baseColorFactor", [1] * 4)[3]]
    if rough is not None:
        p["roughnessFactor"] = rough
    if metal is not None:
        p["metallicFactor"] = metal
    if alpha is not None:
        p["baseColorFactor"][3] = alpha
    if coat is not None:
        m.setdefault("extensions", {})["KHR_materials_clearcoat"] = {
            "clearcoatFactor": coat[0],
            "clearcoatRoughnessFactor": coat[1],
        }


def add(g, n, parent, geo, mat):
    assert len(geo.faces) > 0 and np.isfinite(geo.positions).all(), n
    off = -g.origin(parent)
    g.add(n, parent, geo, mat, off if np.any(off) else None)


def grid(geo, positions, toward):
    a = np.array(positions)
    h, w = a.shape[:2]
    idx = np.arange(w * h).reshape(h, w)[:-1, :-1].ravel()
    f = np.r_[np.column_stack([idx, idx + 1, idx + 1 + w]), np.column_stack([idx, idx + 1 + w, idx + w])]
    geo.patch(a.reshape(-1, 3), f, toward=toward)


def disc(geo, center, n, profile, res=40):
    n = unit(n)
    u = unit(np.cross(n, np.eye(3)[np.argmin(abs(n))]))
    v = np.cross(n, u)
    t = np.arange(res) * 2 * np.pi / res
    d = u * np.cos(t[:, None]) + v * np.sin(t[:, None])
    geo.rings([np.asarray(center) + n * h + r * d for h, r in profile])


def save(g, key):
    out = SITE / FILES[key]
    g.save(out.with_suffix(".tmp"))
    out.with_suffix(".tmp").replace(out)


def blend_normals(g, names, radius=0.022, angle=0.82, k=56, strength=0.75, selector=None):
    # Bilateral smoothing across panels sharing a highlight. Faces pointing in
    # opposite directions, and deliberate knife edges, are never mixed.
    parts = []
    P = []
    N = []
    for name in names:
        a, f = g.arrays(name)
        assert set(a) == {"POSITION", "NORMAL"}, name
        p = a["POSITION"] + g.origin(name)
        n = a["NORMAL"].astype(float)
        parts.append((name, len(p), a, f))
        P.append(p)
        N.append(n)
    p, n = np.vstack(P), np.vstack(N)
    tree = cKDTree(p)
    out = n.copy()
    for start in range(0, len(p), 3000):
        pts = p[start : start + 3000]
        old = n[start : start + 3000]
        d, i = tree.query(pts, k=k)
        near = n[i]
        alignment = np.einsum("ij,ikj->ik", old, near)
        weights = np.exp(-((d / radius) ** 2)) * smooth(alignment, angle, 0.995)
        target = unit(np.einsum("ik,ikj->ij", weights, near))
        t = strength if selector is None else strength * selector(pts)[:, None]
        out[start : start + len(pts)] = unit(old * (1 - t) + target * t)
    start = 0
    for name, size, a, f in parts:
        g.replace(name, dict(a, NORMAL=out[start : start + size]), f)
        start += size


def strip(geo, surface, uv, offset, radius, sides=8):
    path = []
    for u, v in uv:
        p = surface.p(u, v, offset)
        if np.isfinite(p).all():
            path.append(p)
        else:
            if len(path) > 1:
                geo.tube(path, radius, sides)
            path = []
    if len(path) > 1:
        geo.tube(path, radius, sides)
