"""Small geometry library for the AW11 detail pass, in real car millimetres.

Axes are the original Blender source convention. X points to the nose,
Y to the driver's left, and Z is up. The glTF conversion is done once on export.
"""
import math
from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline
import trimesh

X, Y, Z = np.eye(3)
ENGINE = 'Pivot_Engine_4AGZE'
BODY = 'Pivot_Body_Assembly'
BOX = 'Pivot_Transaxle_E51'


def unit(v):
    v = np.asarray(v, float)
    norm = np.linalg.norm(v)
    if norm < 1e-8:
        raise ValueError('zero-length direction')
    return v / norm


def basis(axis):
    """Orthonormal basis with the supplied direction as local Z."""
    z = unit(axis)
    x = unit(np.cross(np.eye(3)[np.argmin(np.abs(z))], z))
    return x, np.cross(z, x), z


def framed(mesh, center, right, up):
    """Take a locally centred mesh into a right/up/out-facing frame."""
    right = unit(right)
    normal = unit(np.cross(right, up))
    transform = np.eye(4)
    transform[:3, :3] = np.stack((right, np.cross(normal, right), normal), axis=1)
    transform[:3, 3] = center
    return mesh.apply_transform(transform)


def cylinder(p, q, r, n=24):
    return trimesh.creation.cylinder(radius=r, segment=[p, q], sections=n)


def ring(center, axis, r, t, n=32, m=8):
    mat = trimesh.geometry.align_vectors(Z, axis)
    mat[:3, 3] = center
    return trimesh.creation.torus(r, t, major_sections=n, minor_sections=m, transform=mat)


def lathe(center, axis, profile, n=32):
    """Revolve a list of (radius, axial position), with flat ends unless closed."""
    path = np.asarray(profile, float)
    if not np.allclose(path[0], path[-1]):
        if path[0, 0] > 0:
            path = np.vstack([[0., path[0, 1]], path])
        if path[-1, 0] > 0:
            path = np.vstack([path, [0., path[-1, 1]]])
    mat = trimesh.geometry.align_vectors(Z, axis)
    mat[:3, 3] = center
    obj = trimesh.creation.revolve(path, sections=n, transform=mat)
    if obj.volume < 0:
        obj.invert()
    return obj


@lru_cache(maxsize=256)
def _soft_box(dims, bevel, steps):
    """Spherically fillet every corner. The six face centres stay planar."""
    half = .5 * np.asarray(dims)
    r = min(bevel, min(half) * .999)
    core = half - r
    u = np.tan(np.linspace(0, np.pi / 4, steps + 1))
    grids = [np.r_[-h - r * u[::-1], h + r * u] for h in core]
    pts, tri = [], []
    for axis in range(3):
        a, b = (axis + 1) % 3, (axis + 2) % 3
        cols = len(grids[a])
        for sign in (-1, 1):
            face = np.zeros((cols, cols, 3))
            face[:, :, axis] = sign * half[axis]
            face[:, :, a], face[:, :, b] = np.meshgrid(grids[a], grids[b])
            j = np.arange(cols * cols).reshape(cols, cols)[:-1, :-1].ravel() + len(pts)*cols*cols
            f = np.vstack([np.c_[j, j+1, j+1+cols], np.c_[j, j+1+cols, j+cols]])
            tri.append(f if sign > 0 else f[:, ::-1])
            pts.append(face.reshape(-1, 3))
    pts = np.vstack(pts)
    base = np.clip(pts, -core, core)
    delta = pts - base
    return trimesh.Trimesh(base + delta * (r / np.linalg.norm(delta, axis=1, keepdims=True)),
                           np.vstack(tri))


def box(center, dims, bevel=0, steps=3):
    if min(dims) <= 0:
        raise ValueError(f'Empty box {dims}')
    if bevel > 0:
        return _soft_box(tuple(dims), bevel, steps).copy().apply_translation(center)
    return trimesh.creation.box(extents=dims).apply_translation(center)


def loft(rings, closed=False, caps=True):
    """Join like-sized section rings. Caps use fans for convex end sections."""
    v = np.asarray(rings, float)
    h, w, _ = v.shape
    if closed and np.allclose(v[0], v[-1]):
        v, h = v[:-1], h-1
    layers = np.arange(h*w).reshape(h, w)
    a = layers if closed else layers[:-1]
    b = np.roll(a, -1, 1)
    c, d = (b+w) % (h*w), (a+w) % (h*w)
    faces = [np.stack((a,b,c), axis=-1).reshape(-1,3), np.stack((a,c,d), axis=-1).reshape(-1,3)]
    vertices = v.reshape(-1, 3)
    if caps and not closed:
        for i in (0,-1):
            loop = layers[i] if i else layers[i][::-1]
            faces.append(np.c_[loop, np.roll(loop, -1), np.full(w, len(vertices))])
            vertices = np.vstack((vertices, v[i].mean(0)))
    mesh = trimesh.Trimesh(vertices, np.vstack(faces), process=False)
    if (caps or closed) and mesh.volume < 0:
        mesh.invert()
    return mesh


def sample_path(path, samples=6, minimum=0):
    p = np.asarray(path, float)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    curve = CubicSpline(arc, p, bc_type='natural')
    u = np.linspace(0., arc[-1], max(2, samples*(len(p)-1)+1, minimum))
    return curve(u), trimesh.unitize(curve(u,1)), u


def frames(tangents):
    """Parallel transport keeps the parting seam on the outside of a hose."""
    t = np.asarray(tangents)
    e = basis(t[0])[0]
    normals = []
    for direction in t:
        new = e - direction*(e @ direction)
        e = unit(new) if new@new > 1e-10 else basis(direction)[0]
        normals.append(e)
    return np.array(normals), np.cross(t, normals)


def pipe(points, tangents, radii, n=12, caps=True):
    u,v = frames(tangents)
    angles = np.arange(n) * math.tau / n
    section = np.cos(angles)[None,:,None]*u[:,None] + np.sin(angles)[None,:,None]*v[:,None]
    return loft(np.asarray(points)[:,None] + np.asarray(radii).reshape(-1,1,1)*section, caps=caps)


def tube(path, r, n=12, samples=6, ribs=0):
    """Natural cubic hose with optional rolled convolutions, including end faces."""
    p,t,u = sample_path(path, samples, int(ribs*4)+1)
    radii = r * (1 - .06*np.cos(math.tau*ribs*u/u[-1])) if ribs else r
    return pipe(p,t,radii,n)


def extrude(polygon, depth):
    """Extrude a shapely contour symmetrically about z=0, including cut-outs."""
    if polygon.geom_type == "MultiPolygon":
        return trimesh.util.concatenate([extrude(part,depth) for part in polygon.geoms if part.area > 1e-5])
    return trimesh.creation.extrude_polygon(polygon, height=depth, engine='earcut').apply_translation(-Z*depth/2)


def text3d(string, center, right, up, width, height, depth=.35, italic=0):
    """Solid lettering with through counters and exact bounding dimensions."""
    from matplotlib.textpath import TextPath
    from matplotlib.font_manager import FontProperties
    from shapely.geometry import Polygon
    path = TextPath((0,0), string, size=48, prop=FontProperties(family='DejaVu Sans', weight='bold'))
    shape = Polygon()
    for points in path.to_polygons():
        shape = shape.symmetric_difference(Polygon(points).buffer(0))
    contours = [shape] if shape.geom_type == 'Polygon' else list(shape.geoms)
    text = trimesh.util.concatenate([extrude(c.simplify(.065), depth) for c in contours if c.area > .01])
    text.apply_translation(-text.bounds.mean(0))
    text.apply_scale([width/text.extents[0], height/text.extents[1], 1])
    if italic:
        text.vertices[:,0] += italic*text.vertices[:,1]
    return framed(text, center, right, up)
