"""Paint, dark exterior trim and geometry-dependent studio reflections."""
import math
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def finishes():
    # Linear base colors. Brightness changes along the body should come from
    # the curved skin and reflected studio banks, including on the door hems.
    palette = {
        'Mat_Rapid_Red_Paint': ((.396, .008, .023), .43, .215),
        'Mat_FORD_Letter_Face': ((.041, .043, .046), .25, .35),
        'Mat_Bumper_Steel_Charcoal': ((.032, .034, .037), .39, .39),
        'Mat_Running_Board_CastBlack': ((.027, .028, .030), .32, .51),
        'Mat_Grille_Charcoal_Black': ((.009, .0095, .011), .12, .45),
    }
    for name, (color, metal, rough) in palette.items():
        mat = bpy.data.materials[name]
        bs = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
        base = bs.inputs['Base Color']
        if name == 'Mat_FORD_Letter_Face':
            # Solid charcoal lettering with only a subtle embossed grain.
            for link in list(base.links):
                mat.node_tree.links.remove(link)
            for node in mat.node_tree.nodes:
                if node.type == 'NORMAL_MAP':
                    node.inputs['Strength'].default_value = .07
        base.default_value = (*color, 1)
        mat.diffuse_color = (*color, 1)
        bs.inputs['Metallic'].default_value = metal
        bs.inputs['Roughness'].default_value = rough
        if name == 'Mat_Rapid_Red_Paint':
            bs.inputs['Coat Roughness'].default_value = .087


def exterior_visibility(objects, samples=40):
    """Cosine-weighted ambient visibility under flares and in recessed trim.

    The first channel includes the surrounding sheet metal. The second keeps
    only nearby contact shading, so opening doors and covers releases shadow.
    Wheels rotate, so they are excluded from this stationary receiver set.
    """
    receivers = []
    points, faces = [], []
    for ob in objects:
        if ob.type != 'MESH' or not len(ob.data.polygons):
            continue
        if ob.name.startswith(('RaptorR_Graphic_', 'RaptorR_Glass_', 'RaptorR_Headlight_Lens',
                               'RaptorR_RadioAntenna_', 'RaptorR_Tire_', 'RaptorR_Rim_')):
            continue
        mesh = ob.data
        matrix = ob.matrix_world
        start = len(points)
        pts = [matrix @ v.co for v in mesh.vertices]
        points.extend(pts)
        mesh.calc_loop_triangles()
        faces.extend(tuple(i + start for i in t.vertices) for t in mesh.loop_triangles)
        if mesh.attributes.get('_STUDIO_VISIBILITY') or not ob.name.startswith((
                'RaptorR_Body_', 'RaptorR_Bed_', 'RaptorR_Hood_', 'RaptorR_Front_', 'RaptorR_Door_',
                'RaptorR_Fender', 'RaptorR_Mirror_', 'RaptorR_Headlight', 'RaptorR_Taillight',
                'RaptorR_Rear_', 'RaptorR_Tailgate_', 'RaptorR_Wheelhouse_', 'RaptorR_RunningBoard',
                'RaptorR_Fuel_', 'RaptorR_Tonneau_', 'RaptorR_Exhaust_Tip_')):
            continue
        normal_matrix = matrix.to_3x3().inverted_safe().transposed()
        receivers.append((mesh, pts, [(normal_matrix @ v.normal).normalized() for v in mesh.vertices]))
    bvh = BVHTree.FromPolygons(points, faces, all_triangles=True)
    directions = []
    for k in range(samples):
        z = (2 * k + 1) / samples - 1
        az = math.pi * (3 - math.sqrt(5)) * k
        r = math.sqrt(1 - z * z)
        directions.append(Vector((r * math.cos(az), r * math.sin(az), z)))
    cast = bvh.ray_cast
    for mesh, pts, normals in receivers:
        if mesh.attributes.get('_STUDIO_VISIBILITY'):
            continue
        values = np.ones((len(pts), 2), np.float32)
        for i, (p, n) in enumerate(zip(pts, normals)):
            origin = p + .0013 * n
            weight = occlusion = contact = 0.
            for d in directions:
                w = n.dot(d)
                if w <= 0.02:
                    continue
                weight += w
                t = cast(origin, d, .32)[3]
                if t is not None:
                    occlusion += w * (1 - t / .32) ** 2
                    contact += w * max(0., 1 - t / .032) ** 2
            if weight:
                values[i] = (1 - .93 * occlusion / weight, 1 - .58 * contact / weight)
        # One short, distance-limited pass smooths quantization on dense
        # patches without spreading a narrow seam across a sparse panel.
        ids = np.empty(2 * len(mesh.edges), np.int32)
        mesh.edges.foreach_get('vertices', ids)
        i, j = ids[::2], ids[1::2]
        xyz = np.asarray(pts)
        w = np.exp(-np.sum((xyz[i] - xyz[j]) ** 2, axis=1) / .025 ** 2)
        w *= np.maximum(0, np.einsum('ij,ij->i', np.asarray(normals)[i], np.asarray(normals)[j])) ** 4
        smooth = 3 * values
        total = np.full(len(pts), 3.)
        for a, b in ((i, j), (j, i)):
            np.add.at(smooth, a, values[b] * w[:, None])
            np.add.at(total, a, w)
        values[:] = smooth / total[:, None]
        attr = mesh.attributes.new('_STUDIO_VISIBILITY', 'FLOAT2', 'POINT')
        attr.data.foreach_set('vector', values.ravel())
    return len(receivers)
