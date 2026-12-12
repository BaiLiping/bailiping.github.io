"""Soft contact shading for the closed assembly. Preserve the movable parts."""
import re
import numpy as np
from embreex.rtcore_scene import EmbreeScene
from embreex.mesh_construction import TriangleMesh
from scipy.sparse import csr_matrix


def occlusion(scene, p, samples):
    n = p.n.astype('f')
    n /= np.maximum(1e-8, np.linalg.norm(n, axis=1, keepdims=True))
    start = p.v.astype('f') + n * .72
    # Cosine-weighted hemisphere, with the same low-discrepancy disk at each
    # vertex. A short falloff keeps the effect local to the joints and recesses.
    guide = np.zeros_like(n)
    guide[np.arange(len(n)), np.argmin(abs(n), axis=1)] = 1.
    u = np.cross(n, guide)
    u /= np.maximum(1e-8, np.linalg.norm(u, axis=1, keepdims=True))
    v = np.cross(n, u)
    dark = np.zeros(len(n), 'f')
    for i in range(samples):
        r2 = (i + .5) / samples
        phi = i * 2.39996323
        ray = (u * np.cos(phi) + v * np.sin(phi)) * np.sqrt(r2) + n * np.sqrt(1 - r2)
        d = scene.run(start, np.ascontiguousarray(ray, dtype='f'), query='DISTANCE')
        dark += np.exp(-d / 108.)
    dark /= samples
    # Filter sampling noise along smooth patches, never across sharp folds.
    i, j = p.f.ravel(), np.roll(p.f, 1, axis=1).ravel()
    weight = np.maximum(0, (n[i] * n[j]).sum(1))**6 / (1 + np.sum((start[i] - start[j])**2, 1) / 160)
    adj = csr_matrix((weight, (i, j)), shape=(len(n), len(n)))
    adj = adj + adj.T
    degree = adj @ np.ones(len(n))
    for _ in range(3):
        dark = (dark * 2 + adj @ dark) / (2 + degree)
    return dark


def shade(parts, samples=48):
    scene = EmbreeScene()
    # Ignore the glass, lenses and transparent decals as occluders.
    opaque = [p for p in parts if parts.doc['materials'][p.prim['material']].get('alphaMode', 'OPAQUE') == 'OPAQUE']
    coords = np.ascontiguousarray(np.concatenate([p.v for p in opaque]), dtype='f')
    offsets = np.cumsum([0]+[len(p.v) for p in opaque])
    indices = np.concatenate([p.f + s for s, p in zip(offsets, opaque)]).astype('i')
    mesh = TriangleMesh(scene, coords, indices)
    for p in opaque:
        # Keep the engine, underbody and moving mechanicals independently lit.
        if re.search(r'_(Eng_|Trans_|Gear|Chassis|Suspension|Axle|Clutch|Drivetrain|Exhaust_(?!Tip))', p.name):
            continue
        if re.search(r'Badge|Emblem|Reflector|Chrome|LED|Lightguide|Marker|Optical|Pinstripe|Red_Line|Grille_Graphite', p.mat):
            continue
        # The tyre and rim rotate relative to the arches and brakes.
        if re.search(r'_Wheel_.._(Tire|Tread|Rim|Valve)', p.name):
            continue
        if re.search('Underhood|Inner|Jamb|Hinge|Frame_Inner|Cargo|Lift_|Support|Seatbelt', p.name):
            continue
        if re.search('Blue_B637P|Blue_Pocket', p.mat):
            strength = .82
        elif re.search('Wheelhouse|Duct|Aero_|Black_Trim|Rubber|Carbon|Fog_Satin|Rotor|Brake', p.mat):
            strength = .72
        else:
            continue
        # Even deep recesses retain some bounce light with panels open.
        if p.name == "Civic_Rear_LicensePlate":
            strength = .21
        light = np.clip(1 - strength * occlusion(scene, p, samples), 0, 1)
        light *= getattr(p, "shade", 1.)
        p.colors = np.repeat(np.rint(255*light).astype('u1')[:, None], 3, axis=1)


def apply(parts, samples=48):
    for mat in parts.doc['materials']:
        name = mat['name'].split('.')[0]
        pbr = mat['pbrMetallicRoughness']
        if name == 'Mat_Lens_Clear':
            mat.setdefault('extensions', {})['KHR_materials_clearcoat'] = {
                'clearcoatFactor': .90, 'clearcoatRoughnessFactor': .026}
        if name == 'Mat_Boost_Blue_B637P':
            # Keep the same base finish on every panel in standalone GLB viewers.
            pbr.update(baseColorFactor=[0, .235, .81, 1], metallicFactor=.48, roughnessFactor=.3)
            mat['extensions']['KHR_materials_clearcoat'].update(
                clearcoatFactor=.58, clearcoatRoughnessFactor=.06)
    if samples:
        shade(parts, samples)
