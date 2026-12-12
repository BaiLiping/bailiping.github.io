"""KO2 shoulder blocks and split-spoke forged wheels from Ford's side view.

The wheel close-up in frame-by-frame and Ford views 09–13 show six open
trapezoids, paired fasteners and dark scalloped spokes under the machined face.
Dimensions below are in millimeters in the spinning wheel's own coordinates.
The sidewall and cast details are inferred from the images.
"""
from math import cos, sin, tau, radians, hypot

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt


def _rotate(points, a):
    return [(x*cos(a) + z*sin(a), z*cos(a) - x*sin(a)) for x, z in points]


def _circle(r, n, x=0, z=0):
    return [(x + r*sin(i*tau/n), z + r*cos(i*tau/n)) for i in range(n)]


class _Shape:
    def __init__(self):
        self.v, self.faces, self.slots = [], [], []
        self.tread_uv = {}

    def layer(self, pts):
        offset = len(self.v)
        self.v.extend(pts)
        return list(range(offset, len(self.v)))

    def face(self, ids, slot=0):
        self.faces.append(ids)
        self.slots.append(slot)

    def bridge(self, a, b, slot):
        for i in range(len(a)):
            self.face([a[i-1], a[i], b[i], b[i-1]], slot)

    def turn(self, profile, n, slot=0, center=(0, 0), solid=False):
        """Revolve a section around the wheel axle or an individual lug."""
        rings = [self.layer((x, y, z) for x, z in _circle(r, n, *center)) for r, y in profile]
        for a, b in zip(rings, rings[1:]):
            self.bridge(a, b, slot)
        if solid:
            self.face(rings[0][::-1], slot)
            self.face(rings[-1], slot)
        else:
            self.bridge(rings[-1], rings[0], slot)

    def plate(self, outer, inner, back, front, slot=0):
        loops, verts = [], []
        for loop in [outer, *inner]:
            if sum(a*d-b*c for (a, b), (c, d) in zip(loop, loop[1:]+loop[:1])) < 0:
                loop = loop[::-1]
            loops.append(list(range(len(verts), len(verts)+len(loop))))
            verts.extend(Vector(pt) for pt in loop)
        points, _, triangles, _, _, ids = delaunay_2d_cdt(verts, [], loops, 1, 1e-5)
        triangles = [t for t, origin in zip(triangles, ids) if origin == [0]]
        layers = [self.layer((x, f(hypot(x, z)), z) for x, z in points) for f in (back, front)]
        edges = {}
        for face in triangles:
            for n, layer in enumerate(layers):
                self.face([layer[j] for j in face[::1 if n else -1]], slot)
            for i, j in zip(face, [*face[1:], face[0]]):
                if (j, i) in edges:
                    del edges[(j, i)]
                else:
                    edges[(i, j)] = True
        a, b = layers
        for i, j in edges:
            self.face([a[i], a[j], b[j], b[i]], slot)

    def mesh(self, name, materials, side, tire=False):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([(x*.001, y*side*.001, z*.001) for x, y, z in self.v], [], self.faces)
        for mat in materials:
            mesh.materials.append(mat)
        mesh.polygons.foreach_set('material_index', np.asarray(self.slots, dtype=np.int32))
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.normal_update()
        # Round the rim lip, spoke cutouts, lug sockets and cast edges in the
        # mesh so polished highlights survive even at grazing angles.
        if not tire:
            edges = [e for e in bm.edges if e.calc_face_angle(0) > .7 and e.calc_length() > .003 and e.link_faces[0].material_index == 1]
            bmesh.ops.bevel(bm, geom=edges, offset=.00078, segments=1,
                            clamp_overlap=True, affect='EDGES', harden_normals=False)
            bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1.e-6)
            bm.normal_update()
        for f in bm.faces:
            f.smooth = True
        for e in bm.edges:
            e.smooth = e.calc_face_angle(0) < (.50 if tire else .49)
        bm.to_mesh(mesh)
        bm.free()
        if tire:
            # From the outside, +X points left on the driver's side and
            # right on the passenger's side. Map both faces of the casing.
            uv = mesh.uv_layers.new(name='UVMap')
            for p in mesh.polygons:
                if p.material_index != 0:
                    if all(j in self.tread_uv for j in p.vertices):
                        for j in p.loop_indices:
                            uv.data[j].uv = self.tread_uv[mesh.loops[j].vertex_index]
                    continue
                sign = 1 if p.center.y > 0 else -1
                for j in p.loop_indices:
                    co = mesh.vertices[mesh.loops[j].vertex_index].co
                    uv.data[j].uv = (.5 - sign*co.x/.937, .5 + co.z/.937)
        mesh.update()
        return mesh


def _rim():
    rim = _Shape()
    # Barrel with rolled inner flange, tapered center well and front lip.
    rim.turn([(203, -118), (222, -118), (223, -114), (217, -107), (215, -92),
              (215, 72), (218, 91), (222, 113), (215, 115), (209, 113),
              (208, 76), (204, 34), (204, -82), (208, -102)], 96)
    rim.turn([(36, 40), (90, 40), (94, 49), (91, 56), (84, 58), (42, 58), (36, 54)], 72)
    # The dark cast web rolls forward from the six lug seats behind the
    # contrasting face. The split branches follow the openings at the rim.
    spoke = [(-36, 70), (-31, 94), (-25, 117), (-51, 166), (-70, 183),
             (-82, 195), (-46, 209), (-12, 144), (12, 144), (46, 209),
             (82, 195), (70, 183), (51, 166), (25, 117), (31, 94), (36, 70)]
    star = [(-36, 74), (-30, 79), (-20, 102), (-14, 122), (14, 122),
            (20, 102), (30, 79), (36, 74), (24, 68), (13, 88), (-13, 88), (-24, 68)]
    opening, windows = [], []
    for i in range(6):
        a = i*tau/6
        rim.plate(_rotate(spoke, a), [], lambda r: 29 + (r-70)*.32,
                  lambda r: 62 + (r-70)*.35)
        rim.plate(_rotate(star, a), [], lambda r: 50 + (r-70)*.35,
                  lambda r: 68 + (r-70)*.40)
        # 6 x 135 mm bright hex lug caps, each sitting in a black recess.
        lug = (67.5*sin(a), 67.5*cos(a))
        rim.turn([(13, 57), (21, 57), (20, 66), (18, 68), (15, 67)], 16, 0, lug)
        rim.turn([(14, 58), (14.5, 65), (13.5, 66), (13.5, 76), (11, 78)], 6, 2, lug, True)
        rim.turn([(11, 75), (11, 78), (9, 80), (5, 81)], 12, 2, lug, True)
        # The six-sided windows expose the barrel instead of a painted mask.
        windows.append(_rotate([(-13, 149), (-39, 196), (-27, 219), (0, 221),
                                (27, 219), (39, 196), (13, 149)], a))
        for s in (-1, 1):
            windows.append(_rotate([(s*43, 201), (s*36, 217), (s*58, 211)], a))
        opening.extend(_rotate([(-14, 117), (14, 117), (49, 179),
                                *[(187*sin(radians(d)), 187*cos(radians(d))) for d in range(17, 45, 3)],
                                (187*sin(radians(45)), 187*cos(radians(45)))], a))
        for d in (22.5, 37.5):
            pos = (204*sin(a+radians(d)), 204*cos(a+radians(d)))
            windows.append(_circle(11.9, 12, *pos))
            # Dark recessed screws and their machined countersinks.
            rim.turn([(8, 102), (13, 102), (13, 119), (10, 117), (8, 114)], 12, 0, pos)
            rim.turn([(4, 107), (8, 107), (8, 116), (7, 117), (4, 117)], 6, 0, pos)
    rim.plate(_circle(229, 120), [opening, *windows],
              lambda r: 101 - max(0, 187-r)*.30,
              lambda r: 121 - max(0, 187-r)*.31, 1)
    rim.turn([(224, 116), (232, 116), (232, 121), (230, 123), (225, 123)], 120, 1)
    return rim


def _tire():
    tire = _Shape()
    # Keep the 927 x 318 mm envelope and leave real relief at the shoulder.
    section = [(212, 106), (220, 118), (232, 133), (237, 134), (242, 133),
               (253, 140), (269, 148), (292, 155), (312, 158), (333, 159),
               (350, 158.7), (367, 156.7), (380, 153), (404, 146), (422, 139),
               (439, 129), (447, 116), (449, 71), (449, 0)]
    tire.turn(section + [(r, -y) for r, y in section[-2::-1]], 108)

    def block(phase, points):
        # Each station is (axial, radius, circumferential shift, half width).
        # Run chamfered strips around the round crown and down the shoulders.
        rows = []
        for k, (axial, r, shift, w) in enumerate(points):
            def vertex(u, h):
                a = phase + (shift + u)/423
                # Move the buried base in along the local shoulder normal.
                s = max(0, min(1, (abs(axial)-114)/36))
                x = axial - (1 if axial >= 0 else -1)*s*h
                # Offset the ends of the paired center chevrons to break
                # up longitudinal channels. Keep shoulders within the section.
                if abs(axial) <= 85:
                    x += 7*sin(a*count + .4)*min(1, (85-abs(axial))/19)
                depth = h*(1 - .7*s)
                return ((r-depth)*sin(a), x, (r-depth)*cos(a))
            rows.append(tire.layer([vertex(-w, 16), vertex(-w, 1.7), vertex(1.7-w, 0),
                                    vertex(w-1.7, 0), vertex(w, 1.7), vertex(w, 16)]))
            u = .04 + .92*k/(len(points)-1)
            tire.tread_uv[rows[-1][2]] = (u, .04)
            tire.tread_uv[rows[-1][3]] = (u, .96)
        for a, b in zip(rows, rows[1:]):
            tire.bridge(a, b, 1)
        tire.face(rows[0][::-1], 1)
        tire.face(rows[-1], 1)

    count = 42
    for i in range(count):
        a = i*tau/count + 21/423
        block(a, [(-24, 463, -6, 20), (-16, 463.3, -9, 26), (-5, 463.5, 3.3, 26),
                  (7, 463.5, 11, 26), (18, 463.3, 3, 26), (24, 463, 0, 17)])
        for s in (-1, 1):
            block(a + tau*.5/count, [(32*s, 463, 4, 18), (41*s, 462.9, 2, 26),
                                      (55*s, 462.5, -10, 26), (68*s, 462, -1, 27),
                                      (77*s, 461.5, 9, 25), (85*s, 461, 1, 18)])
            # Alternate the length of the projecting sidewall guards. Their
            # ends form the uneven zigzag just outside the molded lettering.
            long = i % 2 == 0
            block(a + tau*.13/count, [(89*s, 461, 0, 22), (103*s, 460, -5, 25),
                                       (120*s, 458, 1, 27), (131*s, 452, 8, 26),
                                       (141*s, 441, 7, 22), (148*s, 426, -4, 25),
                                       (153*s, 413, -8, 24), (156*s, 401, 2, 25),
                                       (158*s, 391 if long else 395, 8, 20),
                                       (158.6*s, 380 if long else 389, 2, 11)])
    return tire


def _rubber():
    side = bpy.data.materials['Mat_Underbody_KO2_Sidewall']
    tread = bpy.data.materials['Mat_Tire_KO2_Tread']
    for mat, albedo, rough in ((side, .042, .69), (tread, .049, .76)):
        bsdf = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
        mat.diffuse_color = (albedo*.99, albedo, albedo*1.03, 1)
        bsdf.inputs['Base Color'].default_value = mat.diffuse_color
        bsdf.inputs['Roughness'].default_value = rough
    # The baseline contains a grayscale embossing height field in its normal
    # slot. Differentiate it in UV space to make a proper tangent-space map.
    tex = next(n for n in side.node_tree.nodes if n.type == 'TEX_IMAGE')
    w, h = tex.image.size
    pixels = np.empty(w*h*4, np.float32)
    tex.image.pixels.foreach_get(pixels)
    height = pixels.reshape(h, w, 4)[:, :, 0]
    v, u = np.ogrid[:h, :w]
    radius = np.hypot((u+.5)/w-.5, (v+.5)/h-.5)
    # Remove the schematic stripes beyond the letters where there are now
    # sculpted shoulder lugs. Retain the fine molded texture between letters.
    height = .48 + (np.round(height*24)/24 - .48)*np.clip((.408-radius)*200, 0, 1)
    dy, dx = np.gradient(height*3.1)
    normal = np.stack([-dx, -dy, np.ones_like(dx)], -1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    pixels.reshape(h, w, 4)[:, :, :3] = normal*.5 + .5
    image = bpy.data.images.new('KO2_Molded_Sidewall_Normal', width=w, height=h, alpha=False)
    image.colorspace_settings.name = 'Non-Color'
    image.pixels.foreach_set(pixels)
    image.pack()
    tex.image = image
    next(n for n in side.node_tree.nodes if n.type == 'NORMAL_MAP').inputs['Strength'].default_value = .85
    # Narrow molded sipes follow the curved local coordinates of each lug.
    # A single small normal texture keeps the slit edges stable after zooming.
    y, x = np.mgrid[0:1:128j, 0:1:256j]
    groove = np.interp(x, [.06, .26, .34, .55, .63, .82], [.54, .54, .45, .45, .56, .53])
    depth = -5*np.exp(-((y-groove)/.019)**2) * np.clip((.85-x)*22, 0, 1)
    depth -= 3*np.exp(-((y-groove+.22)/.018)**2) * np.clip((x-.3)*15, 0, 1)
    depth -= 4*np.exp(-((x-.47)/.016)**2) * np.clip((y-.61)*18, 0, 1)
    dy, dx = np.gradient(depth)
    normal = np.stack([-dx, -dy, np.ones_like(dx)], -1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    pixels = np.ones((128, 256, 4), dtype=np.float32)
    pixels[:, :, :3] = normal*.5 + .5
    image = bpy.data.images.new('KO2_Sipes', width=256, height=128, alpha=False)
    image.colorspace_settings.name = 'Non-Color'
    image.pixels.foreach_set(pixels.ravel())
    image.pack()
    tree = tread.node_tree
    tex = tree.nodes.new('ShaderNodeTexImage')
    tex.image = image
    bump = tree.nodes.new('ShaderNodeNormalMap')
    bsdf = next(n for n in tree.nodes if n.type == 'BSDF_PRINCIPLED')
    tree.links.new(tex.outputs['Color'], bump.inputs['Color'])
    tree.links.new(bump.outputs['Normal'], bsdf.inputs['Normal'])
    return side, tread


def _wheel_shade(mesh, sign, part):
    """Local recess shading follows the wheel as it rotates and steers."""
    if mesh.attributes.get('_STUDIO_VISIBILITY'):
        return
    x, y, z = np.array([v.co[:] for v in mesh.vertices]).T
    if part == 'Rim':
        # The hub, back of the face and both ends of the barrel remain
        # concentric with the axle even when the suspension moves.
        light = np.interp(y*sign, [-.118, -.060, .040, .080, .115], [.7, .2, .28, .8, 1.])
    elif part == 'Tire':
        # Ambient light at the roots of the tread blocks falls off across
        # the 14 mm depth, and wraps around to the raised shoulder guards.
        base = np.interp(np.abs(y), [.116, .129, .139, .146, .153, .159],
                         [.447, .439, .422, .404, .380, .345])
        light = np.interp(np.hypot(x, z) - base, [.0, .003, .010], [.24, .56, 1.])
        light = np.maximum(light, np.interp(np.hypot(x, z), [.375, .405], [1., .32]))
    else:
        # The rotor and caliper sit behind the spoke openings. This factor
        # fades out automatically as the assembly separates for inspection.
        light = np.interp(sign*y, [-.16, -.09, -.04, .025], [.85, .42, .16, .15])
    attr = mesh.attributes.new('_STUDIO_VISIBILITY', 'FLOAT2', 'POINT')
    attr.data.foreach_set('vector', np.repeat(light.astype(np.float32), 2))


def apply():
    """Swap geometry on the four spinning wheels, retaining the original rig."""
    rubber = _rubber()
    dark = bpy.data.materials['Mat_Underbody_Rim_DarkGray'].copy()
    dark.name = 'Mat_Rim_Gloss_Black'
    machined = bpy.data.materials['Mat_Underbody_Rim_Machined'].copy()
    machined.name = 'Mat_Rim_Satin_Graphite'
    for mat, base, metal, roughness in ((dark, .011, .49, .30), (machined, .108, .75, .32)):
        bsdf = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
        mat.diffuse_color = (base, base*1.01, base*1.05, 1)
        bsdf.inputs['Base Color'].default_value = mat.diffuse_color
        bsdf.inputs['Metallic'].default_value = metal
        bsdf.inputs['Roughness'].default_value = roughness
        bsdf.inputs['Coat Weight'].default_value = .10
        bsdf.inputs['Coat Roughness'].default_value = .24
    alloy = [dark, machined, bpy.data.materials['Mat_Chrome_Hardware']]
    badge = bpy.data.materials['Mat_Underbody_Decal_Sheet'].copy()
    badge.name = 'Mat_WheelCap_Emboss'
    tree = badge.node_tree
    bsdf = next(n for n in tree.nodes if n.type == 'BSDF_PRINCIPLED')
    color = bsdf.inputs['Base Color']
    mix = tree.nodes.new('ShaderNodeMix')
    mix.data_type = 'RGBA'
    mix.blend_type = 'MULTIPLY'
    mix.inputs[0].default_value = 1
    mix.inputs[7].default_value = (.18, .18, .18, 1)
    tree.links.new(color.links[0].from_socket, mix.inputs[6])
    tree.links.new(mix.outputs[2], color)
    tire, rim = _tire(), _rim()
    for side, sign in [('L', 1), ('R', -1)]:
        casing = tire.mesh('RaptorR_Tire_KO2_' + side, rubber, sign, tire=True)
        wheel = rim.mesh('RaptorR_Rim_Forged_' + side, alloy, sign)
        _wheel_shade(casing, sign, 'Tire')
        _wheel_shade(wheel, sign, 'Rim')
        assert abs(max(hypot(v.co.x, v.co.z) for v in casing.vertices) - .4635) < 1e-5
        assert abs(max(abs(v.co.y) for v in casing.vertices) - .159) < 1e-5
        for axle in ('F', 'R'):
            code = axle + side
            for name, mesh in [('Tire', casing), ('Rim', wheel)]:
                obj = bpy.data.objects['RaptorR_' + name + '_' + code]
                assert obj.parent.name == 'Pivot_WheelSpin_' + code
                assert not obj.data.attributes.get('_STUDIO_VISIBILITY')
                obj.data = mesh
            cap = bpy.data.objects['RaptorR_WheelCap_' + code]
            cap.data.materials[0] = dark
            cap.data.materials[1] = machined
            cap.data.materials[2] = dark
            cap.data.materials[3] = badge
            for name in ('BrakeRotor', 'BrakeCaliper'):
                _wheel_shade(bpy.data.objects['RaptorR_' + name + '_' + code].data, sign, name)
