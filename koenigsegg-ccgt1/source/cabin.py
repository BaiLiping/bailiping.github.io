"""CCGT1 cockpit and centre-lock wheels. All stations in real millimetres."""
from kit import *


def palette():
    global rubber, stamp, ink, silver, alloy, caliper, ceramic, black, carbon, white, red, suede, glow, sun, green, glass, gun, bronze
    rubber = mat("Trofeo | rubber", "#242629", 0.015, 0.49)
    stamp = mat("Tyre | relief", "#6c6d71", 0.06, 0.54)
    ink = mat("Deep recess", "#07090c", 0.05, 0.48)
    silver = mat("Bright machining", "#e3e7ed", 0.87, 0.23)
    alloy = mat("Forged alloy | satin", "#bfc5ca", 0.72, 0.345)
    caliper = mat("Caliper enamel", "#edf0ee", 0.31, 0.27)
    ceramic = mat("Ceramic rotor", "#787b7c", 0.36, 0.45)
    black = mat("Console | black", "#15191c", 0.18, 0.32)
    carbon = mat("Carbon_twill_cockpit", "#292e33", 0.33, 0.27)
    white = mat("Ivory leather", "#eef0ec", 0.015, 0.48)
    red = mat("Harness | red", "#cf1425", 0.055, 0.46)
    suede = mat("Graphite Alcantara", "#1a1b1f", 0.035, 0.7)
    glow = mat("Dial print", "#f7faf7", 0, 0.45, glow=0.62)
    sun = mat("G meter | amber", "#f1a528", 0.15, 0.42, glow=0.27)
    green = mat("G meter | green", "#6bc653", 0.12, 0.38, glow=0.25)
    glass = mat("Dial enamel", "#050d12", 0.1, 0.19)
    gun = mat("Gunmetal", "#57585a", 0.66, 0.3)
    bronze = mat("KSS brushed metal", "#a69385", 0.72, 0.32)


# Grid strip with optional circular boundaries. Run parameter i down rows, j across.
def grid(p, n, m, rows, flip=False, loop=False, across=False, soft=True, caps=False):
    a, b = len(rows), len(rows[0])
    faces = []
    for i in range(a if loop else a - 1):
        for j in range(b if across else b - 1):
            k = (i + 1) % a
            l = (j + 1) % b
            faces.append((i * b + j, k * b + j, k * b + l, i * b + l))
    if caps:
        faces += [tuple(range(b)), tuple(range(a * b - 1, (a - 1) * b - 1, -1))]
    if flip:
        faces = [tuple(reversed(f)) for f in faces]
    return mesh(p, n, m, [v for row in rows for v in row], faces, soft)


# Small raised legends are built directly in the tangent plane of the part.
# Each glyph is a series of line segments on a 3x5 grid.
glyphs = {
    "0": "012587630",
    "1": "147 678 31",
    "2": "012543678",
    "3": "0125876 45",
    "4": "0345 28",
    "5": "210345876",
    "6": "2103678543",
    "7": "01247",
    "8": "012587630 35",
    "9": "6785210345",
    "A": "631258 35",
    "B": "601543 45876",
    "C": "2103678",
    "D": "6015876",
    "E": "2103678 34",
    "F": "602 34",
    "G": "210367854",
    "H": "06 28 35",
    "I": "02 17 68",
    "J": "02876",
    "K": "06 23 38",
    "L": "068",
    "M": "60428",
    "N": "6082",
    "O": "012587630",
    "P": "60253",
    "Q": "012587630 48",
    "R": "60253 48",
    "S": "210345876",
    "T": "02 17",
    "U": "0682",
    "V": "072",
    "W": "06482",
    "X": "08 26",
    "Y": "047 24",
    "Z": "0268",
    "+": "17 35",
    "-": "35",
    "/": "62",
    ".": "78",
    " ": "",
}


def legend(p, n, m, fn, t, h, bold=0.15, italic=0, spacing=0.91, flip=False):
    verts = []
    faces = []
    for i, ch in enumerate(t):
        for path in glyphs[ch].split():
            for a, b in zip(path, path[1:]):
                x1, y1 = int(a) % 3 * 0.32, 0.5 - int(a) // 3 * 0.5
                x2, y2 = int(b) % 3 * 0.32, 0.5 - int(b) // 3 * 0.5
                dx, dy = x2 - x1, y2 - y1
                scale = bold / (2 * sqrt(dx * dx + dy * dy))
                dx *= scale
                dy *= scale
                k = len(verts)
                for x, y in [
                    (x1 - dx + dy, y1 - dy - dx),
                    (x2 + dx + dy, y2 + dy - dx),
                    (x2 + dx - dy, y2 + dy + dx),
                    (x1 - dx - dy, y1 - dy + dx),
                ]:
                    verts.append(
                        fn(h * ((i - 0.5 * (len(t) - 1)) * spacing + x - 0.32 + italic * y), h * y)
                    )
                faces.append((k, k + 3, k + 2, k + 1) if flip else (k, k + 1, k + 2, k + 3))
    return mesh(p, n, m, verts, faces, False)


def wheel_finishes():
    """Generate the radial wear in the friction path and cap brushing once.
    Photographs guide the finish. Only procedural maps go into the GLB."""
    import numpy as np

    rng = np.random.default_rng(20260813)
    for name, size, finish in [
        ("Ceramic friction track", 384, "rotor"),
        ("Turned centre cap", 96, "cap"),
    ]:
        if bpy.data.materials.get(name):
            continue
        v, u = (np.mgrid[:size, :size] + 0.5) / size * 2 - 1
        radius = np.hypot(u, v)

        if finish == "rotor":
            # Broad cast flecks plus fine circular micro-scratches. No painted
            # perforations or fixed-direction specular highlights in this map.
            specks = rng.normal(size=radius.shape)
            patches = rng.normal(size=(size // 4, size // 4)).repeat(4, axis=0).repeat(4, axis=1)
            patches = (patches + np.roll(patches, 1, 0) + np.roll(patches, 1, 1)) / 3
            scratches = rng.normal(size=200)[(radius * 184).astype(int).clip(0, 199)]
            shade = (
                0.436
                + 0.043 * specks
                + 0.025 * patches
                + 0.022 * scratches
                + 0.019 * np.sin(radius * 217)
            )
            shade *= 0.64 + 0.36 * np.minimum(1, np.maximum(0, (radius - 0.55) / 0.12))
            shade *= 0.78 + 0.22 * np.minimum(1, np.maximum(0, (1 - radius) / 0.054))
            tint = [0.96, 0.98, 1.0]
            m = mat(name, "#ffffff", 0.32, 0.48)
        else:
            shade = 0.74 + 0.12 * np.cos(4 * np.arctan2(v, u)) + 0.034 * np.sin(radius * 103) + 0.022 * rng.normal(size=radius.shape)
            tint = [0.97, 0.99, 1]
            m = mat(name, "#ffffff", 0.62, 0.26)
        pixels = np.ones((*radius.shape, 4), dtype=np.float32)
        pixels[:, :, :3] = np.clip(shade[:, :, None] * tint, 0, 1)
        image = bpy.data.images.new(name, size, size, alpha=False)
        image.pixels.foreach_set(pixels.reshape(-1))
        image.update()
        image.pack()
        node = m.node_tree.nodes.new("ShaderNodeTexImage")
        node.image = image
        shader = m.node_tree.nodes.get("Principled BSDF")
        m.node_tree.links.new(node.outputs["Color"], shader.inputs["Base Color"])


def mapped_face(obj, radius):
    # Wheelspin and upright local origins both coincide with the axle.
    data = obj.data
    layer = data.uv_layers.new(name="SurfaceUV")
    for loop in data.loops:
        pos = data.vertices[loop.vertex_index].co
        layer.data[loop.index].uv = (0.5 + 500 * pos.x / radius, 0.5 + 500 * pos.z / radius)


def corner(front, s):
    wheel_finishes()
    corner = ("F" if front else "R") + ("R" if s > 0 else "L")
    x, r, z = (XF, RF, ZF) if front else (XR, RR, ZR)
    p = "Pivot_WheelSpin_" + corner
    b = "Pivot_Corner_" + corner
    half = 137.5 if front else 167.5
    rim = 254 if front else 266.7
    lip = 120.65 if front else 158.75
    scale = rim / 254

    # Positive depth is always toward the viewer of the outboard face.
    def pt(dx, dy, d):
        return x + s * dx, r + dy, s * (z + d)

    def pol(a, rad, d):
        return pt(rad * sin(a), rad * cos(a), d)

    def axis(p, n, m, r0, d1, d2, k=40):
        cyl(p, n + "__" + corner, m, pt(0, 0, d1), pt(0, 0, d2), r0, k)

    def lathe(p, n, m, profile, k=64):
        # Clockwise in (radius, depth), with outer wall travelling inwards.
        grid(
            p,
            n + "__" + corner,
            m,
            [[pol(2 * pi * i / k, rr, d) for rr, d in profile] for i in range(k)],
            False,
            True,
            True,
        )

    h = half
    # The Trofeo RS front view shows three asymmetrically placed rain
    # channels. Outboard is positive. Retain the wide semi-slick shoulder.
    tread = [
        (rim - 2, -lip),
        (rim - 2, lip),
        (rim + 8, lip + 2),
        (rim + 12, h - 6),
        (rim + 15, h - 3),
        (rim + 20, h - 3.5),
        (rim + 30, h - 1.6),
        (rim + 43, h),
        (rim + 56, h - 0.3),
        (r - 31, h - 1.8),
        (r - 22, h - 4.1),
        (r - 14, h - 8),
        (r - 8, h - 13),
        (r - 4, h - 20),
        (r - 1.3, h - 28),
        (r, h - 42),
    ]
    outer = tread[2:]
    for band, span in ((0.196, 3.8), (-0.145, 4.7), (-0.48, 5.1)):
        q = band * h
        tread.extend(
            [
                (r, q + span + 1),
                (r - 0.6, q + span),
                (r - 5.3, q + span - 1.8),
                (r - 5.3, q - span + 1.8),
                (r - 0.6, q - span),
                (r, q - span - 1),
            ]
        )
    tread.extend((a, -d) for a, d in reversed(outer))
    # Quarter-turn maps give eight outer crosses and fourteen finer inboard
    # slits per repeat. The three circumferential channels stay in the mesh.
    # Trace the staggered L cuts and fine chevrons from the open rear bay.
    import numpy as np

    name = "Trofeo | tread and shoulder"
    sole = bpy.data.materials.get(name)
    if sole is None:
        sole = mat(name, "#ffffff", 0.015, 0.49)
        rows, cols = 512, 1024
        axial, angle = np.mgrid[:rows, :cols]
        d = (1 - 2 * (axial + 0.5) / rows) * 167.5
        a = (angle + 0.5) * (tau * 367 / 4 / cols)
        cut = np.zeros_like(a)

        def sipe(repeats, path, width, depth):
            # Distance to a polyline in millimetres on the unwrapped tyre.
            period = tau * 367 / (4 * repeats)
            phase = (a + period * 0.36) % period - period * 0.36
            for (x0, y0), (x1, y1) in zip(path, path[1:]):
                dx, dy = x1 - x0, y1 - y0
                t = np.clip(((phase - x0) * dx + (d - y0) * dy) / (dx * dx + dy * dy), 0, 1)
                distance = np.hypot(phase - x0 - t * dx, d - y0 - t * dy)
                strength = np.clip((width * 0.5 + 0.55 - distance) / 1.1, 0, 1)
                np.maximum(cut, depth * strength, out=cut)

        sipe(8, [(0, 155), (2, 137), (4, 115), (5, 95), (6, 62)], 3.9, 2.4)
        sipe(8, [(-7, 81), (24, 78), (26, 76), (31, 38)], 2.85, 1.9)
        sipe(8, [(34, 28), (39, -4)], 1.55, 0.91)
        sipe(8, [(5, -31), (11, -57), (9, -64)], 1.55, 0.87)
        sipe(8, [(43, -30), (47, -58)], 1.45, 0.85)
        sipe(14, [(0, -156), (1.7, -137), (2, -115), (3.3, -96)], 3.35, 2.2)
        # Fine mould lines terminate at the edges of the rain channels.
        for center, w in [(32.83, 3.8), (-24.29, 4.7), (-80.4, 5.1)]:
            channel = np.clip((w + 0.4 - abs(d - center)) / 2, 0, 1)
            np.maximum(cut, 1.55 * channel, out=cut)

        # A pair of short tread-wear bars crosses each channel. Keep the
        # broad rubber quiet; the studio material already supplies micrograin.
        station = np.abs(a - 367 * 0.78)
        for centre, w in [(32.83, 3.8), (-24.29, 4.7), (-80.4, 5.1)]:
            bars = (np.abs(d - centre) < w + 1.7) & (np.abs(station - 1.6) < 0.75)
            cut[bars] *= 0.16
        tone = np.clip(0.15 - 0.044 * cut, 0.026, 0.175)
        # The tangent axes follow increasing azimuth and descending lateral
        # station respectively. Wrap derivatives at the repeated seam.
        du = (np.roll(cut, -1, 1) - np.roll(cut, 1, 1)) * cols / (pi * 367)
        dv = (np.roll(cut, -1, 0) - np.roll(cut, 1, 0)) * rows / 670
        normals = np.stack((du, dv, np.ones_like(du)), axis=2)
        normals /= np.linalg.norm(normals, axis=2, keepdims=True)
        for label, rgb in [
            ("Tread compound", tone[:, :, None] * np.array([0.95, 1.0, 1.074])),
            ("Tread relief", 0.5 + 0.5 * normals),
        ]:
            image = bpy.data.images.new(label, cols, rows, alpha=False)
            image.colorspace_settings.name = "Non-Color" if label == "Tread relief" else "sRGB"
            pixels = np.ones((rows, cols, 4), dtype=np.float32)
            pixels[:, :, :3] = rgb
            image.pixels.foreach_set(pixels.reshape(-1))
            image.update()
            image.pack()
            tex = sole.node_tree.nodes.new("ShaderNodeTexImage")
            tex.image = image
            shader = sole.node_tree.nodes.get("Principled BSDF")
            if label == "Tread relief":
                bump = sole.node_tree.nodes.new("ShaderNodeNormalMap")
                sole.node_tree.links.new(tex.outputs["Color"], bump.inputs["Color"])
                sole.node_tree.links.new(bump.outputs["Normal"], shader.inputs["Normal"])
            else:
                sole.node_tree.links.new(tex.outputs["Color"], shader.inputs["Base Color"])

    # Preserve the tyre section and facet count. Keep the UV seam at the
    # top of the wheel and leave the separate sidewall lettering untouched.
    count = 104
    casing = grid(
        p,
        "Tyre_Trofeo_RS_" + corner,
        sole,
        [[pol(tau * i / count, rr, dd) for rr, dd in tread] for i in range(count)],
        False,
        True,
        True,
    )
    layer = casing.data.uv_layers.new(name="TrofeoUV")
    for face in casing.data.polygons:
        row = face.index // len(tread)
        for index in face.loop_indices:
            i, j = divmod(casing.data.loops[index].vertex_index, len(tread))
            u = 4 * (i if i >= row else count) / count
            rr, dd = tread[j]
            if rr < r - 22:
                dd = copysign(h * 0.99, dd)
            layer.data[index].uv = (u, 0.5 - 0.5 * dd / h)

    # Moulded bead rings, alternating chequer relief, two-letter index and
    # secondary sidewall type. The lettering follows the crown in two axes.
    def sidewall(a, rr, d):
        return pol(a, rr, h + 0.52 + d - 0.0019 * (rr - rim - 45) ** 2)

    for radius, depth, thick in [
        (rim + 20, h - 3.1, 0.9),
        (rim + 23, h - 2.45, 0.82),
        (r - 31, h - 1.8, 0.66),
    ]:
        lathe(
            p,
            "Tyre_Trofeo_RS",
            rubber,
            [
                (radius - thick, depth - 0.5),
                (radius, depth + thick),
                (radius + thick, depth - 0.46),
            ],
            80,
        )
    label = 0 if front else -1.42
    for a0, a1 in [(-0.44, 0.22), (0.24, 0.47)]:
        grid(
            p,
            "Tyre_Label_ground__" + corner,
            ink,
            [
                [
                    sidewall(label + a0 + i * (a1 - a0) / 24 + 0.045 * j, rim + 29 + j * 29, 0)
                    for j in (0, 0.5, 1)
                ]
                for i in range(25)
            ],
        )
    for a, text, material, sz, wide, rr in [
        (label - 0.085, "TROFEO", stamp, 15, 1.53, 44),
        (label + 0.373, "RS", stamp, 14, 1.52, 44),
        (0.5 * pi, "P ZERO", ink, 18, 1.2, 46),
        (pi, "PIRELLI", ink, 14, 1.07, 46),
        (-1.57 if front else 0, "275/35 ZR20" if front else "335/30 ZR21", ink, 11, 1.03, 43),
        (-1.57 if front else 0, "OUTSIDE", ink, 6, 0.93, 57),
        (0.94, "P ZERO TROFEO RS", ink, 5.2, 0.92, 32),
        (2.31, "RADIAL TUBELESS", ink, 5, 0.9, 45),
        (-2.39, "TROFEO RS", ink, 5, 0.92, 36),
    ]:
        legend(
            p,
            "Tyre_Relief__" + text + corner,
            material,
            lambda u, v: sidewall(a + u * wide / (rim + rr), rim + rr + v, 0.62),
            text,
            sz,
            0.206 if sz > 8 else 0.164,
            0.28 if sz > 8 else 0.12,
            1.0,
        )
    for i in range(6):
        a = (0 if front else 1.53) - 0.55 - i * 0.109
        for sign in (-1, 1):
            grid(
                p,
                "Tyre_Label_ground__" + str(i) + corner,
                ink,
                [
                    [
                        sidewall(
                            a + u + 0.032 * j + (0 if sign == 1 else -0.05),
                            rim + 44 + sign * j * (15 - i * 0.65),
                            0.23,
                        )
                        for j in (0, 1)
                    ]
                    for u in (0, 0.075)
                ],
            )
    # Machined bead and stepped barrel. The rear gets the wide white insert.
    d = lip + 3
    lathe(
        p,
        "Rim_Barrel",
        gun,
        [
            (rim - 15, d - 10),
            (rim - 8, d - 3),
            (rim - 4, d - 4),
            (rim - 4, -lip),
            (rim - 14, -lip),
            (rim - 16, -lip + 15),
        ],
        64,
    )
    lathe(
        p,
        "Rim_Turned_edge",
        silver,
        [
            (rim - 16, d - 17),
            (rim - 11, d - 4),
            (rim - 7, d + 1),
            (rim - 4, d + 2),
            (rim + 0.6, d + 2.25),
            (rim + 1.8, d + 0.55),
            (rim + 3.9, d + 0.55),
            (rim + 4.9, d + 2.1),
            (rim + 7.3, d + 2),
            (rim + 9.0, d + 1.45),
            (rim + 10, d - 1),
            (rim + 10, d - 6),
            (rim - 3, d - 10),
        ],
        128,
    )
    lathe(p, "Rim_Register", gun, [
        (rim + 1.62, d + 0.66), (rim + 4.1, d + 0.66),
        (rim + 4.0, d - 0.42), (rim + 1.6, d - 0.42)
    ], 128)
    if front:
        lathe(
            p,
            "Rim_Drop_center",
            alloy,
            [
                (rim - 31, d - 14),
                (rim - 25, d - 8),
                (rim - 18, d - 6),
                (rim - 7, d - 5),
                (rim - 9, d - 15),
                (rim - 29, d - 22),
            ],
            72,
        )
    else:
        lathe(
            p,
            "Rim_Rear_aero_insert",
            caliper,
            [
                (rim - 81, d - 31),
                (rim - 79, d - 24),
                (rim - 74, d - 21),
                (rim - 30, d - 13),
                (rim - 9, d - 10),
                (rim - 6, d - 23),
                (rim - 74, d - 36),
            ],
            72,
        )

    # Continuous five-spoke forging. A constrained triangulation fills the face
    # around the ten through-cut windows. Both lips and walls are part of the
    # same surface, so there is no seam where adjacent spokes share the hub.
    def ported_plate(parent, name, material, loops, seeds, profile, height):
        from mathutils.geometry import delaunay_2d_cdt

        constraints, coords, ring_ids = [], [], []
        for i, loop in enumerate(loops):
            # Inset toward the surrounding material before rounding the edges.
            q = [Vector(v) for v in loop]
            if sum(v.x * w.y - v.y * w.x for v, w in zip(q, q[1:] + q[:1])) < 0:
                q.reverse()
            rim_ids = list(range(len(coords), len(coords) + len(q)))
            constraints.append(rim_ids)
            normals = []
            for j, v in enumerate(q):
                ab = (v - q[j - 1]).normalized()
                bc = (q[(j + 1) % len(q)] - v).normalized()
                delta = (ab + bc) / (1 + ab.dot(bc))
                normal = Vector((delta.y, -delta.x)) * (1 if i else -1)
                normals.append(normal)
                coords.append(v + normal * profile[0][0])
            ring_ids.append((q, normals))
        coords.extend(Vector(v) for v in seeds)
        points, _, triangles, vert_src, _, face_src = delaunay_2d_cdt(
            coords, [], constraints, 0, 0.00001
        )
        faces = []
        vertices = []
        lookup = {}
        for i, v in enumerate(points):
            high, low = height(v.x, v.y)
            vertices.extend([pt(v.x, v.y, high), pt(v.x, v.y, low)])
            for j in vert_src[i]:
                lookup[j] = i * 2
        for f, source in zip(triangles, face_src):
            if source == [0]:
                faces.append(tuple(2 * i for i in f))
                faces.append(tuple(2 * i + 1 for i in reversed(f)))
        cuts = []
        for i, (loop, normals) in enumerate(ring_ids):
            start = [lookup[j] for j in constraints[i]]
            previous = start
            for inward, drop in profile[1:] + [(None, 0)]:
                if inward is None:
                    new = [j + 1 for j in start]
                else:
                    new = []
                    for v, n in zip(loop, normals):
                        c = v + n * inward
                        hi, lo = height(c.x, c.y)
                        new.append(len(vertices))
                        vertices.append(pt(c.x, c.y, lo - drop if drop < 0 else hi - drop))
                if inward is not None and name.startswith("Spoke_") and inward in (2.55, 1.35, 0.46):
                    cuts.extend(range(len(faces), len(faces) + len(previous)))
                for j, a in enumerate(previous):
                    k = (j + 1) % len(previous)
                    f = (previous[k], a, new[j], new[k])
                    faces.append(f if not i else f[::-1])
                previous = new
        occupied = set(v for face in faces for v in face)
        lut = {idx: new for new, idx in enumerate(sorted(occupied))}
        obj = mesh(
            parent,
            name,
            material,
            [vertices[j] for j in sorted(occupied)],
            [[lut[j] for j in f] for f in faces],
            True,
        )

        if cuts:
            obj.data.materials.append(silver)
            for fi in cuts:
                obj.data.polygons[fi].material_index = 1

        # Leave the lapped disc faces planar while rounding the bore walls.
        if name.startswith("Brake_Rotor"):
            mapped_face(obj, disc)
            for face in obj.data.polygons:
                if len(face.vertices) == 3:
                    face.use_smooth = False

    def circle(radius, n, x0=0, y0=0):
        return [(x0 + radius * cos(tau * i / n), y0 + radius * sin(tau * i / n)) for i in range(n)]

    def bezier(points, n):
        return [
            tuple(
                (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t * t * c + t**3 * e
                for a, b, c, e in zip(*points)
            )
            for t in (i / n for i in range(n))
        ]

    def turned(points, a):
        return [
            ((cos(a) * u + sin(a) * v) * scale, (cos(a) * v - sin(a) * u) * scale)
            for u, v in points
        ]

    # Profile traced from the side-on studio reference, scaled by nominal wheel
    # radius. Rear wheels are indexed half a spoke away from the front pair.
    port = bezier([(0, 116), (65, 116), (87, 153), (123, 199)], 11)
    port += bezier([(123, 199), (130, 209), (126, 212), (118, 216)], 5)
    port += [(246.2 * sin(t * 0.5 / 9), 246.2 * cos(t * 0.5 / 9)) for t in range(9, 0, -1)]
    port += [(0, 246.2)] + [(-x, y) for x, y in reversed(port[1:])]
    aperture = bezier([(0, 51), (8, 51), (29, 67), (36, 74)], 5)
    aperture += bezier([(36, 74), (42, 80), (40, 87), (32, 90)], 5)
    aperture += bezier([(32, 90), (24, 94), (11, 95), (0, 95)], 5)
    aperture += [(0, 95)] + [(-x, y) for x, y in reversed(aperture[1:])]
    openings = [circle(255.5 * scale, 110), circle(39.8 * scale, 45)]
    seeds = []
    for i in range(5):
        a = (i * 2 + (0 if front else 1)) * pi / 5
        openings.extend([turned(port, a + pi / 5), turned(aperture, a)])
        seeds += turned([(u, v) for u in (-12, 0, 12) for v in range(107, 244, 10)], a)
        seeds += turned([(u, v) for u in (-26, 26) for v in range(105, 143, 10)], a)
        seeds += turned([(u, v) for u in (-7, 0, 7) for v in range(47, 113, 8)], a + pi / 5)
        seeds += turned([(0, 46), (10, 46), (-10, 46), (-21, 51), (21, 51)], a)

    def crown(u, v):
        rr = hypot(u, v) / scale
        normal = atan2(u, v) - (0 if front else pi / 5)
        across = sin(5 * normal / 2)
        arch = exp(-(((rr - 160) / 72) ** 2))
        hub = exp(-(((rr - 30) / 50) ** 2))
        tip = exp(-(((rr - 247) / 8) ** 2))
        z = d + 3.1 + 6.6 * arch - 31 * hub - 1.55 * tip - 1.6 * across**2 * arch
        return z, z - 17 - 8 * arch - 11 * hub

    # A machined bevel surrounds each window and the locking recess.
    # Preserve it in the export as a separate material on the same solid.
    ported_plate(
        p,
        "Spoke_Sculpted_alloy_" + corner,
        mat("Forged wheel face", "#b8bec5", 0.82, 0.245),
        openings,
        seeds,
        [(3.85, 0), (2.55, 0.08), (1.35, 0.51), (0.46, 1.16), (0, 2.65), (0, -1.7), (0.56, -0.44)],
        crown,
    )

    # Shallow relieved rectangles at the tips of the five forged spokes.
    for i in range(5):
        a = (2 * i + (0 if front else 1)) * pi / 5
        rows = []
        for f, rise in ((1.0, -0.45), (0.96, 0.65), (0.87, 0.9), (0.80, 0.26), (0.04, 0.24)):
            points = []
            for t in (tau * j / 32 for j in range(32)):
                dx = f * 13.5 * copysign(abs(cos(t))**0.48, cos(t))
                dy = 242 + f * 7.8 * copysign(abs(sin(t))**0.48, sin(t))
                u, v = turned([(dx, dy)], a)[0]
                points.append(pt(u, v, crown(u, v)[0] + rise))
            rows.append(points)
        grid(p, "Spoke_End_Machining__" + corner, silver, rows[:-1], False, False, True)
        grid(p, "Spoke_End_Recess__" + corner, gun, rows[-2:], False, False, True)

    # Stepped lock collar, twelve external drive lobes, annular retainers and
    # shallow conical centre. Machine-cut facets alternate across the cap.
    axis(p, "Centerlock_Recess", black, 44, d - 56, d - 22, 48)
    lathe(
        p,
        "Centerlock_Reveal",
        silver,
        [
            (38, d - 21),
            (41, d - 17),
            (44, d - 17),
            (46, d - 18),
            (46, d - 20),
            (43, d - 24),
            (38, d - 24),
        ],
        60,
    )
    lathe(
        p,
        "Centerlock_Collar",
        gun,
        [(28, d - 20), (29, d - 10), (31, d - 9), (40, d - 10), (41, d - 15), (41, d - 20)],
        48,
    )
    teeth = [(i * tau / 48, (39.8, 41.4, 41.4, 39.8)[i % 4]) for i in range(48)]
    grid(
        p,
        "Centerlock_Nut__" + corner,
        black,
        [
            [
                pol(t, q, z0)
                for q, z0 in [
                    (30, d - 15),
                    (30, d - 10),
                    (32, d - 7.5),
                    (rad - 0.8, d - 7.5),
                    (rad, d - 9),
                    (rad, d - 17),
                ]
            ]
            for t, rad in teeth
        ],
        False,
        True,
        True,
    )
    axis(p, "Centerlock_Cap", silver, 30, d - 11, d - 6, 40)
    cap = grid(
        p,
        "Centerlock_Turned_face__" + corner,
        bpy.data.materials["Turned centre cap"],
        [
            [pol(a, q, d - 2 - 0.109 * q + 1.4 * sin(2 * a) * (q / 30)) for q in (0.25, 29.9)]
            for a in (i * tau / 48 for i in range(48))
        ],
        False,
        True,
        False,
        True,
    )
    mapped_face(cap, 30)
    for i in range(12):
        a = i * pi / 6 + pi / 16
        cyl(
            p,
            "Centerlock_Pin__" + str(i) + corner,
            silver,
            pol(a, 36.5, d - 9),
            pol(a, 36.5, d - 6.2),
            1.65,
            7,
        )
    a = pi if front else pi * 0.39
    if not front:
        # The tyre valve is accessed through a recessed slot in the rear insert.
        grid(
            p,
            "Rim_Valve__channel" + corner,
            gun,
            [
                [pol(a + u, rr, d - 21 + (rr - (rim - 74)) * 0.18 + 0.75) for u in (-width, width)]
                for rr, width in [
                    (207, 0.02),
                    (210, 0.04),
                    (215, 0.052),
                    (224, 0.052),
                    (234, 0.052),
                    (246, 0.049),
                    (259, 0.048),
                ]
            ],
        )
    for radius, m, delta, end in [(9, black, -41, -21), (5.8, alloy, -21, -14), (4, ink, -14, -9)]:
        cyl(
            p,
            "Rim_Valve__" + corner,
            m,
            pol(a, 220 * scale, d + delta),
            pol(a, 220 * scale, d + end),
            radius,
            10,
        )

    # Separate annular friction plates, internal vanes and helical rows of
    # cross-drilled holes. The upright retains the hat and brake on explosion.
    disc = 204 if front else 195
    deep = 38 if front else 34
    depth = d - 84
    axis(b, "Brake_Hat", black, 108, depth - 48, depth + 23)
    lathe(
        b,
        "Brake_Hat",
        gun,
        [
            (49, depth + 24),
            (58, depth + 27),
            (92, depth + 27),
            (100, depth + 23),
            (104, depth + 10),
            (114, depth + 6),
            (114, depth - 12),
            (50, depth - 15),
        ],
    )
    axis(b, "Brake_Hub", gun, 47, depth + 22, depth + 47)
    axis(b, "Brake_Hub", silver, 34, depth + 46, depth + 56)
    axis(b, "Brake_Hub", ink, 25, depth + 55, depth + 57)
    for i in range(12):
        a = i * tau / 12
        cyl(
            b, "Brake_Hub__bolt" + corner, gun, pol(a, 78, depth + 25), pol(a, 78, depth + 32), 6, 6
        )
        cyl(
            b,
            "Brake_Hub__pin" + corner,
            black,
            pol(a, 78, depth + 31),
            pol(a, 78, depth + 32.3),
            3,
            6,
        )
    drill = [circle(disc, 84), circle(109, 56)]
    for i in range(24):
        for j in range(3):
            a = tau * i / 24 + j * 0.066
            rr = disc - 12 - j * 22
            drill.append(circle(2.65, 7, rr * sin(a), rr * cos(a)))
    ported_plate(
        b,
        "Brake_Rotor__" + corner,
        bpy.data.materials["Ceramic friction track"],
        drill,
        [],
        [(0.56, 0), (0, 0.62), (0, -0.55)],
        lambda u, v: (depth, depth - 11),
    )
    axis(b, "Brake_Hat", black, disc - 2, depth - deep + 10, depth - deep + 11, 72)
    lathe(
        b,
        "Brake_Rotor",
        ceramic,
        [
            (109, depth - deep),
            (109, depth - deep + 10),
            (disc - 1, depth - deep + 10),
            (disc, depth - deep + 9),
            (disc, depth - deep + 1),
            (disc - 1, depth - deep),
        ],
        80,
    )
    for i in range(34):
        a = tau * i / 34
        path = [(disc - 2, a), (disc - 23, a + 0.038), (disc - 53, a + 0.06), (113, a + 0.065)]
        grid(
            b,
            "Brake_Vanes__" + corner,
            ceramic,
            [
                [
                    pol(a + v, rr, depth + dz)
                    for v, dz in [
                        (-0.013, -deep + 9),
                        (-0.013, -10),
                        (0.013, -10),
                        (0.013, -deep + 9),
                    ]
                ]
                for rr, a in path
            ],
            False,
            False,
            True,
            False,
            True,
        )
    # Leading rear and trailing front calipers hug the disc.
    angle = s * (-1 if front else 1) * pi / 2 - s * (0.44 if front else -0.5)

    def arc(u, v, w):
        return pol(angle + u / 188, disc + v, depth + w)

    rows = []
    for a, width in [
        (-104, 0.23),
        (-100, 0.68),
        (-90, 0.95),
        (-77, 1),
        (-63, 1),
        (-45, 1.03),
        (-23, 1),
        (0, 0.99),
        (23, 1),
        (45, 1.03),
        (63, 1),
        (77, 1),
        (90, 0.95),
        (100, 0.68),
        (104, 0.23),
    ]:
        rows.append(
            [
                arc(a, (v + 15) * width - 15, w)
                for v, w in [
                    (-47, 8),
                    (-42, 23),
                    (-36, 28),
                    (2, 28),
                    (13, 22),
                    (17, 7),
                    (17, -47),
                    (9, -56),
                    (-38, -56),
                    (-46, -46),
                ]
            ]
        )
    grid(b, "Brake_Caliper__" + corner, caliper, rows, False, False, True, True, True)
    for sign in (-1, 1):
        for u, v in [(79, -13), (81, -27)]:
            cyl(
                b,
                "Brake_Hub__caliper_pin" + corner,
                gun,
                arc(sign * u, v, 22),
                arc(sign * u, v, 28),
                5,
                8,
            )
            cyl(
                b,
                "Brake_Hat__retainer" + corner,
                black,
                arc(sign * u, v, 28),
                arc(sign * u, v, 28.5),
                2.6,
                6,
            )
        tube(
            b,
            "Brake_Hub__braided_line" + corner,
            gun,
            [
                arc(sign * u, v, w)
                for u, v, w in [
                    (93, -26, 14),
                    (109, -24, 13),
                    (113, -10, 5),
                    (113, 6, -3),
                    (113, 6, -38),
                    (109, 2, -49),
                    (96, 0, -50),
                ]
            ],
            2.7,
            6,
        )
        tube(
            b,
            "Brake_Hub__bridge" + corner,
            alloy,
            [
                arc(sign * u, 8, w)
                for u, w in [(76, -41), (80, -54), (91, -56), (97, -45), (99, -6), (90, 13)]
            ],
            4,
            6,
        )
    for u in [-58, 0, 58] if front else [-36, 36]:
        cyl(
            b, "Brake_Caliper__piston" + corner, caliper, arc(u, -26, -57), arc(u, -26, -70), 24, 14
        )
    legend(
        b,
        "Brake_Wordmark__" + corner,
        black,
        lambda u, v: arc(-u, -v - 16, 29),
        "KOENIGSEGG",
        12,
        0.19,
        0.12,
        1.08,
    )


def build():
    palette()
    for f in (True, False):
        for s in (-1, 1):
            corner(f, s)
    cockpit()


C = "Pivot_Interior_Cabin"


def bulb(f, k=0.57):
    return copysign(abs(f) ** k, f)


def loft(n, m, stations, direction="up", power=0.57, N=24):
    """Padding and carbon shells with radiused, non-circular sections."""
    rows = []
    for x, y, z, half1, half2 in stations:
        row = []
        for i in range(N):
            t = i * tau / N
            a = half1 * bulb(cos(t), power)
            b = half2 * bulb(sin(t), power)
            if direction == "up":
                point = (x + b, y, z + a)
            if direction == "front":
                point = (x, y + a, z + b)
            if direction == "across":
                point = (x + a, y + b, z)
            row.append(point)
        rows.append(row)
    sweep(C, n, m, rows, N)


def strap(n, m, points):
    rows = []
    for x, y, z, w in points:
        rows.append(
            [
                (x + 2, y, z - w),
                (x + 3, y, z),
                (x + 2, y, z + w),
                (x - 2, y, z + w),
                (x - 2, y, z),
                (x - 2, y, z - w),
            ]
        )
    grid(C, n, m, rows, False, False, True, True, True)


def seats(s):
    """Asymmetric launch cabin. Driver harness, passenger three-point belt."""
    import numpy as np
    from exterior import interp, loop2, vals

    suffix = "L" if s < 0 else "R"
    z = 345 * s
    frame = mat("Bucket pearl shell", "#d7dbdc", 0.17, 0.37)
    welt = mat("Seat welt", "#232629", 0.035, 0.52)
    inset = mat("Seat recess", "#400a11", 0.08, 0.61)
    emboss = mat("Embossed shield", "#d1d4d0", 0, 0.66)
    # Tiled, inset topstitching in physical coordinates. Small shaded squares
    # reproduce the fine quilt while keeping the edge of every pad smooth.
    quilt = bpy.data.materials.get("Ivory leather quilting")
    if quilt is None:
        quilt = mat("Ivory leather quilting", "#ffffff", 0, 0.53)
        image = bpy.data.images.new("CCGT1 ivory seat quilting", 256, 256, alpha=False)
        y, x = (np.mgrid[:256, :256] + 0.5) / 64
        a = np.abs(np.sin(np.pi * x))
        b = np.abs(np.sin(np.pi * y))
        seam = np.minimum(a, b)
        relief = 1 - 0.059 * np.exp(-((seam / 0.225) ** 2)) + 0.012 * np.sin(np.pi * 2 * y) * a
        stitch = np.where(a < b, np.sin(6 * np.pi * y) ** 4, np.sin(6 * np.pi * x) ** 4)
        weight = np.exp(-((seam / 0.062) ** 2)) * (0.22 + 0.33 * stitch)
        data = np.ones((256, 256, 4), dtype=np.float32)
        data[:, :, :3] = relief[:, :, None] * [0.947, 0.955, 0.94] - weight[:, :, None] * [
            0.44,
            0.78,
            0.74,
        ]
        image.pixels.foreach_set(data.ravel())
        image.update()
        image.pack()
        node = quilt.node_tree.nodes.new("ShaderNodeTexImage")
        node.image = image
        shader = quilt.node_tree.nodes.get("Principled BSDF")
        quilt.node_tree.links.new(node.outputs["Color"], shader.inputs["Base Color"])

    def quilted(obj, base=False):
        data = obj.data
        uv = data.uv_layers.new(name="Needlework")
        for lp in data.loops:
            q = data.vertices[lp.vertex_index].co
            uv.data[lp.index].uv = ((q.y * 1000 + z) / 86, (q.x if base else q.z) * 1000 / 86)

    for d in (-1, 1):
        box(C, "Seat_Rail__" + suffix, gun, (-115, 194, z + d * 155), (478, 25, 24), 6)
    # The shell narrows above the shoulders. All pad interfaces follow
    # the rake and curvature of this surface rather than a vertical plane.
    stations = [
        (217, -328, 178, 42),
        (254, -318, 223, 46),
        (314, -323, 234, 50),
        (393, -336, 227, 48),
        (474, -360, 212, 46),
        (535, -381, 204, 44),
        (587, -400, 212, 43),
        (624, -411, 240, 41),
        (664, -424, 256, 40),
        (685, -431, 247, 39),
        (715, -439, 211, 38),
        (741, -446, 171, 38),
        (775, -453, 142, 36),
        (799, -461, 129, 35),
        (848, -465, 111, 35),
        (906, -471, 98, 33),
        (939, -472, 87, 31),
        (959, -475, 70, 26),
        (970, -477, 52, 21),
        (975, -478, 33, 16),
    ]

    def val(h, j):
        return interp([(row[0], row[j]) for row in stations], h)

    def back(u, h, d=0):
        rise = val(h, 3)
        return (val(h, 1) + rise + min(1, (u / 222) ** 2) * 24 + d, h, z + u)

    rows = []
    for h in vals(217, 975, 72):
        row = []
        for a, b in loop2(0, 0, 1, 1, 0.62, 44):
            u = a * val(h, 2)
            row.append(back(u, h, (b - 1) * val(h, 3)))
        rows.append(row)
    sweep(C, "Seat_Shell__" + suffix, frame, rows, 44)

    # Rounded horizontal sections, including shaped shoulder wings and
    # individual lumbar pads, traced in the launch overhead camera.
    def pad(name, table, depth, material=quilt, border=7.5):
        sections = []
        for i in range(len(table) - 1):
            sections += vals(table[i][0], table[i + 1][0], 3)[:-1]
        sections.append(table[-1][0])
        for trim, extra, finish in [(True, border, welt), (False, 0, material)]:
            if trim and not border:
                continue
            rings = []
            for h in sections:
                a = interp([(y, a) for y, a, b in table], h)
                b = interp([(y, b) for y, a, b in table], h)
                center = (a + b) * 0.5
                width = max(3, abs(a - b) * 0.5)
                y = h + extra * (2 * (h - sections[0]) / (sections[-1] - sections[0]) - 1)
                crown = 0.72 + 0.28 * min(1, width / 24)
                ring = []
                for q, v in loop2(0, 0, 1, 1, 0.62, 24):
                    u = center + q * (width + extra)
                    face = depth * crown - (4 if trim else 0)
                    ring.append(back(u, y, -0.5 * 8 + face * 0.5 + v * (face + 8) * 0.5))
                rings.append(ring)
            obj = sweep(C, name + ("_Welt__" if trim else "_Pad_") + suffix, finish, rings, 24)
            if finish == quilt:
                quilted(obj)

    for d in (-1, 1):

        def flank(name, seq, depth):
            pad(name, [(y, a * d, b * d) for y, a, b in seq], depth)

        flank(
            "Seat_Shoulder",
            [
                (457, 98, 109),
                (476, 71, 112),
                (497, 50, 112),
                (538, 47, 114),
                (573, 47, 119),
                (590, 47, 136),
                (600, 47, 176),
                (610, 47, 201),
                (638, 47, 224),
                (663, 47, 234),
                (680, 48, 229),
                (694, 53, 211),
                (701, 65, 194),
                (704, 80, 149),
            ],
            32,
        )
        flank(
            "Seat_Flank",
            [
                (310, 149, 173),
                (322, 135, 190),
                (369, 139, 186),
                (463, 137, 173),
                (544, 139, 171),
                (566, 142, 166),
                (570, 150, 159),
            ],
            27,
        )
        # Carbon tub, raised pale sides and a black leather return welt.
        sections = [
            (-233, 238, 167, 48, 64),
            (-223, 287, 177, 49, 78),
            (-219, 346, 180, 48, 74),
            (-240, 409, 182, 45, 68),
            (-269, 476, 184, 39, 62),
            (-313, 536, 192, 33, 53),
            (-344, 588, 199, 28, 40),
            (-368, 621, 224, 22, 32),
            (-388, 665, 237, 19, 25),
            (-405, 690, 222, 17, 17),
        ]
        for shift, m, n in [(0, welt, "Seat_Inner_return"), (10, frame, "Seat_Bolster")]:
            loft(
                n + "__" + suffix,
                m,
                [
                    (x - shift * 0.67, y, z + d * (l + shift), w, h + shift * 0.3)
                    for x, y, l, w, h in sections
                ],
                "up",
                0.76,
                28,
            )
        loft(
            "Seat_Seatpan_rim__" + suffix,
            frame,
            [
                (x, y, z + d * l, h, w)
                for x, y, l, w, h in [
                    (-278, 309, 164, 50, 48),
                    (-176, 310, 184, 78, 52),
                    (-75, 312, 194, 71, 49),
                    (39, 314, 192, 60, 46),
                    (95, 308, 187, 50, 34),
                    (119, 292, 174, 16, 24),
                ]
            ],
            "front",
        )
    pad(
        "Seat_Lumbar",
        [
            (292, -80, 80),
            (305, -123, 123),
            (337, -130, 130),
            (428, -115, 115),
            (445, -98, 98),
            (458, -84, 84),
            (476, -51, 51),
            (479, -34, 34),
        ],
        34,
    )
    pad(
        "Seat_Spine",
        [
            (492, -28, 28),
            (496, -34, 34),
            (548, -36, 36),
            (680, -38, 38),
            (699, -35, 35),
            (705, -22, 22),
        ],
        36,
        white,
        6,
    )
    for h in (547, 599, 651):
        rows = []
        for k, r in [(1.07, 33.2), (1, 37), (0.87, 38), (0.77, 37), (0.01, 36.3)]:
            rows.append([back(q, h + v, r) for q, v in loop2(0, 0, k * 18, k * 8.6, 0.68, 22)])
        grid(C, "Seat_Spine_slot__" + suffix, inset, rows, False, False, True)
        mesh(
            C,
            "Seat_Spine_recess__" + suffix,
            ink,
            [back(q, h + v, 37.4) for q, v in loop2(0, 0, 14, 5.4, 0.74, 20)],
            [tuple(range(20))],
        )
    pad(
        "Seat_Headrest",
        [
            (788, -34, 34),
            (798, -53, 53),
            (820, -69, 69),
            (845, -67, 67),
            (906, -54, 54),
            (926, -45, 45),
            (938, -32, 32),
            (941, -20, 20),
        ],
        46,
        white,
        13,
    )
    badge("Seat_Embossed", lambda u, v, r: back(-u, 859 + v, 46.6 + r), 17, white, emboss)
    # Raised harness collar with paired slotted guides and centre wordmark.
    box(C, "Seat_Collar__" + suffix, welt, back(0, 745, 10), (41, 65, 99), 10, (0, 0, 0.24))
    legend(
        C,
        "Seat_Badge__" + suffix,
        white,
        lambda u, v: back(9 - u, 745 + v, 33),
        "CCGT",
        11,
        0.22,
        0.21,
        1,
    )
    legend(
        C,
        "Seat_Badge_red__" + suffix,
        red,
        lambda u, v: back(-20 - u, 744 + v, 33),
        "1",
        13,
        0.24,
        0.21,
    )
    for d in (-1, 1):
        # Arched rails bridge the upper shell and the shoulder wings.
        for j in range(3):
            rails = [
                (39, 716, 745, 776),
                (72, 713, 744, 774),
                (104, 708, 737, 764),
                (134, 702, 729, 751),
                (154, 699, 722, 736),
                (169, 700, 713, 718),
                (173, 703, 707, 711),
            ]
            path = [back(u * d, ys[j], 24) for u, *ys in rails]
            tube(C, "Seat_Harness_guide__" + suffix, welt, path, 9 if j != 1 else 6, 10)
        # Seat-colour bases are visible through the two narrow slots.
        for j in (0, 1):
            grid(
                C,
                "Seat_Harness_base__" + suffix,
                gun,
                [
                    [back(u * d, ys[j] + (ys[j + 1] - ys[j]) * f, 13) for f in (0, 0.5, 1)]
                    for u, *ys in rails
                ],
                d > 0,
            )
        tube(
            C,
            "Seat_Harness_guide__" + suffix,
            welt,
            [back(u * d, h, 20) for u, h in [(172, 702), (161, 729), (147, 739)]],
            7,
            8,
        )
    # Seat pan with a soft front roll and a padded channel for the buckle.
    seat = [
        (-359, 233, z, 18, 139),
        (-334, 233, z, 37, 200),
        (-266, 230, z, 46, 242),
        (-30, 238, z, 58, 250),
        (92, 255, z, 54, 232),
        (114, 259, z, 35, 206),
        (121, 265, z, 23, 186),
    ]
    loft("Seat_Shell__" + suffix, carbon, seat, "front")
    base = [
        (-296, 282, 115, 22),
        (-256, 284, 156, 34),
        (-145, 288, 165, 32),
        (-74, 297, 165, 35),
        (2, 319, 165, 39),
        (62, 329, 158, 37),
        (100, 315, 144, 33),
        (116, 297, 134, 26),
    ]
    rings = [[(x, y + v, z + u) for v, u in loop2(0, 0, h, w, 0.55, 36)] for x, y, w, h in base]
    quilted(sweep(C, "Seat_Cushion_" + suffix, quilt, rings, 36), True)
    # Three-point outboard belts and satin sliders are present on both seats.
    box(C, "Harness_Wall_guide__" + suffix, welt, (-505, 857, z + 191 * s), (21, 42, 76), 9)
    box(C, "Harness_Opening__" + suffix, ink, (-494, 857, z + 191 * s), (4, 25, 57), 2)
    tube(
        C,
        "Harness_Loop__" + suffix,
        gun,
        [
            (-451, 832, z + 121 * s),
            (-426, 836, z + 169 * s),
            (-409, 815, z + 183 * s),
            (-408, 784, z + 199 * s),
            (-416, 763, z + 175 * s),
        ],
        8,
        8,
    )
    strap(
        "Harness_Outboard_belt__" + suffix,
        red,
        [
            (-504, 857, z + 191 * s, 18),
            (-452, 850, z + 177 * s, 19),
            (-410, 825, z + 161 * s, 19),
            (-378, 784, z + 158 * s, 19),
            (-349, 744, z + 161 * s, 19),
            (-319, 693, z + 166 * s, 19),
            (-279, 628, z + 170 * s, 19),
            (-240, 561, z + 173 * s, 19),
            (-192, 474, z + 182 * s, 19),
            (-157, 428, z + 189 * s, 18),
            (-136, 409, z + 203 * s, 19),
            (-115, 398, z + 218 * s, 19),
            (-103, 379, z + 246 * s, 19),
            (-99, 346, z + 263 * s, 19),
            (-103, 312, z + 262 * s, 20),
            (-115, 260, z + 252 * s, 20),
        ],
    )
    box(
        C,
        "Harness_Buckle__" + suffix,
        welt,
        (-229, 579, z + 180 * s),
        (15, 19, 52),
        4,
        (0, 0, 0.48),
    )
    box(
        C,
        "Harness_Tongue__" + suffix,
        silver,
        (-219, 560, z + 180 * s),
        (5, 30, 19),
        2,
        (0, 0, 0.48),
    )
    box(
        C,
        "Harness_Tongue_slot__" + suffix,
        ink,
        (-239, 567, z + 174 * s),
        (5, 16, 9),
        2,
        (0, 0, 0.48),
    )
    # Lap anchor at the outer rail and the buckle receptacle beside the tunnel.
    box(C, "Harness_Anchor__" + suffix, welt, (-120, 259, z + 244 * s), (52, 56, 52), 8)
    box(
        C,
        "Harness_Receptacle__" + suffix,
        black,
        (-181, 313, z - 243 * s),
        (33, 81, 36),
        6,
        (0, 0, -0.26),
    )
    box(
        C,
        "Harness_Release__" + suffix,
        red,
        (-170, 354, z - 243 * s),
        (21, 7, 28),
        2,
        (0, 0, -0.26),
    )
    if s > 0:
        return
    # Only the left seat has a racing harness on the launch car.
    for d in (-1, 1):
        u = 84 * d
        path = [
            (-504, 747, z + u, 21),
            (-414, 745, z + u, 22),
            (-391, 744, z + u, 23),
            (-374, 739, z + u, 23),
            (-365, 731, z + u, 23),
            (-352, 708, z + u, 24),
            (-328, 661, z + u * 0.96, 24),
            (-306, 580, z + u * 0.85, 25),
            (-286, 521, z + u * 0.81, 25),
            (-251, 413, z + u * 0.76, 25),
            (-240, 385, z + u * 0.76, 25),
            (-222, 352, z + u * 0.69, 24),
            (-208, 341, z + u * 0.58, 23),
            (-185, 336, z + u * 0.48, 22),
            (-155, 341, z + u * 0.32, 21),
            (-132, 341, z, 20),
        ]
        strap("Harness_Shoulder_belt__" + suffix, red, path)
        loft(
            "Harness_Shoulderpads__" + suffix,
            suede,
            [
                (x, y, z + d * offset, width, 8)
                for x, y, offset, width in [
                    (-277, 529, 69, 26),
                    (-279, 534, 70, 32),
                    (-299, 585, 72, 33),
                    (-323, 660, 79, 33),
                    (-337, 693, 83, 32),
                    (-340, 699, 84, 27),
                ]
            ],
            "up",
            0.34,
            16,
        )
        from rear import script

        def letters(a, b, depth):
            h = 614 - a
            xx = interp([(534, -279), (585, -299), (660, -323), (693, -337)], h)
            return (xx + 9.2 + depth, h, z + d * (76 - 0.09 * a) - b)

        script(C, "Harness_Lettering", letters, "Koenigsegg", 114, 0.68)
        for k in (-1, 1):
            tube(
                C,
                "Harness_Binding__" + suffix,
                welt,
                [letters(t, k * 28, -3) for t in vals(-72, 72, 16)],
                1.2,
                6,
            )
        for q in (474, 485):
            box(
                C,
                "Harness_Adjuster__" + suffix,
                silver,
                (-265 - (q - 474) * 0.33, q, z + 66 * d),
                (7, 6, 56),
                1,
                (0, 0, 0.3),
            )
        rows = []
        for x, y, u in [
            (-172, 266, 244),
            (-158, 360, 240),
            (-157, 389, 216),
            (-157, 401, 195),
            (-157, 398, 166),
            (-155, 385, 146),
            (-153, 360, 128),
            (-147, 339, 113),
            (-144, 333, 88),
            (-135, 334, 37),
            (-133, 338, 0),
        ]:
            rows.append(
                [
                    (x + a, y + b, z + d * u)
                    for a, b in [(-19, 0), (-18, 3), (18, 3), (19, 0), (18, -3), (-18, -3)]
                ]
            )
        grid(C, "Harness_Lap__" + suffix, red, rows, False, False, True, True, True)
    cyl(C, "Harness_Cam_lock__" + suffix, black, (-132, 327, z), (-132, 355, z), 32, 36)
    cyl(C, "Harness_Cam_lever__" + suffix, alloy, (-132, 355, z), (-132, 362, z), 26, 24)
    cyl(C, "Harness_Release__" + suffix, white, (-132, 361, z), (-132, 365, z), 24, 32)
    torus(C, "Harness_Cam_lever__" + suffix, silver, (-132, 360, z), 26, 1.5, "y", 36, 5)
    loft(
        "Harness_Buckle_sleeve__" + suffix,
        white,
        [
            (-117, 342, z, 10, 22),
            (-104, 346, z, 15, 28),
            (-67, 354, z, 17, 29),
            (-42, 361, z, 13, 28),
            (-35, 362, z, 8, 21),
        ],
        "front",
        0.55,
        20,
    )
    for d in (-1, 1):
        for x, y in [(-147, 337), (-161, 342)]:
            box(C, "Harness_Adjuster__" + suffix, silver, (x, y, z + d * 42), (44, 7, 7), 2)


def badge(n, fn, size, bg, fg):
    pts = [
        (0, 1),
        (0.67, 0.62),
        (0.56, -0.11),
        (0.34, -0.6),
        (0, -1),
        (-0.34, -0.6),
        (-0.56, -0.11),
        (-0.67, 0.62),
    ]
    mesh(
        C,
        n + "__shield",
        bg,
        [fn(a * size, b * size, 0.0) for a, b in reversed(pts)],
        [tuple(range(8))],
    )
    tube(
        C,
        n + "_Rim__shield",
        fg,
        [fn(a * size, b * size, 0.25) for a, b in pts],
        size * 0.028,
        5,
        True,
    )
    vertices = []
    polys = []
    for j in range(6):
        w = [0.54, 0.53, 0.49, 0.42, 0.34, 0.21][j]
        h = 0.49 - j * 0.23
        for i in [-1, 1]:
            k = len(vertices)
            vertices.extend(
                fn(a * size, b * size, 0.5)
                for a, b in [(0, h), (i * w * 0.5, h + 0.118), (i * w, h), (i * w * 0.5, h - 0.118)]
            )
            polys.append((k, k + 1, k + 2, k + 3) if i < 0 else (k, k + 3, k + 2, k + 1))
    mesh(C, n + "_Lozenges__shield", fg, vertices, polys)


def controls():
    # Coordinates u right, v up and d towards the driver in the tilted wheel plane.
    X, Y, Z = 145, 624, -345

    def wheel(u, v, d):
        return X + 0.24 * v - 0.9708 * d, Y + 0.9708 * v + 0.24 * d, Z + u

    # Flatten the bottom of the suede rim with a continuous-radius return.
    # This profile carries the red thread down both grips, matching the
    # position of the seam on the inside of the steering wheel.
    def ring(a, r=155, d=0):
        bottom = max(0, -cos(a)) ** 22
        return wheel(r * sin(a), r * cos(a) + bottom * 8, d)

    def grip(a):
        return 17 + 4.4 * abs(sin(a)) ** 16 + 2.6 * exp(-(((abs(a) - 1.12) / 0.12) ** 2))

    grid(
        C,
        "Steering_Rim",
        suede,
        [
            [
                ring(a, 155 + grip(a) * cos(t), grip(a) * sin(t))
                for t in (tau * j / 22 for j in range(22))
            ]
            for a in (i * tau / 144 for i in range(-72, 72))
        ],
        loop=True,
        across=True,
    )
    tube(C, "Steering_Upper_carbon", carbon, [ring(i * 0.033) for i in range(-17, 18)], 17.8, 16)

    def stitch(a, u):
        t = grip(a)
        return ring(a, 155 - sqrt(t * t - u * u) - 0.4, u)

    stitches = []
    thread = []
    for i in range(180):
        a = -pi + tau * i / 180
        if abs(a) < 0.55:
            continue
        slope = 1 if i % 2 else -1
        for sign in (-1, 1):
            k = len(stitches)
            for x1 in (-0.003, 0.003):
                for da, u in [(0, 2.4), (0.008, 4.2), (0.013, 6.3)]:
                    stitches.append(stitch(a + da * slope + x1, sign * u))
            thread.extend([(k, k + 3, k + 4, k + 1), (k + 1, k + 4, k + 5, k + 2)])
    mesh(C, "Steering_Stitching", red, stitches, thread)
    tube(
        C,
        "Steering_Red_seam",
        red,
        [stitch(pi + i * tau / 112, 0) for i in range(-46, 47)],
        0.63,
        5,
        False,
    )

    for d, e, r1, r2, m in [
        (-227, -131, 49, 44, carbon),
        (-131, -125, 45, 45, gun),
        (-125, -74, 44, 35, black),
        (-74, -49, 36, 32, carbon),
        (-49, -45, 33, 33, silver),
        (-45, 0, 31, 42, black),
    ]:
        cyl(C, "Steering_Column__section", m, wheel(0, 0, d), wheel(0, 0, e), r1, 40, r2)

    def crest(name, fn, size, bg, fg):
        def pt(x, y, d=0.026):
            return fn(size * x, size * y, size * d)

        edge = [(0, 1), (0.34, 0.86), (0.71, 0.59), (0.64, 0.11), (0.49, -0.36), (0.26, -0.73)]
        pts = edge + [(0, -1)] + [(-x, y) for x, y in edge[:0:-1]]
        mesh(
            C,
            name + "__field",
            bg,
            [pt(x, y, 0) for x, y in pts],
            [tuple(reversed(range(len(pts))))],
        )
        tube(C, name + "__rim", fg, [pt(x, y) for x, y in pts], size * 0.024, 6, True)
        tube(C, name + "__stem", fg, [pt(0, 0.59), pt(0, 0.89)], size * 0.015, 5)
        tube(
            C, name + "__crown", fg, [pt(-0.14, 0.68), pt(0, 0.73), pt(0.14, 0.68)], size * 0.019, 5
        )
        rows = [
            (0.59, 0.0),
            (0.46, 0.59),
            (0.32, 0.54),
            (0.18, 0.51),
            (0.04, 0.48),
            (-0.10, 0.44),
            (-0.24, 0.39),
            (-0.38, 0.33),
            (-0.52, 0.25),
            (-0.65, 0.16),
            (-0.79, 0.02),
        ]

        for s in (-1, 1):
            tube(C, name + "__edge", fg, [pt(s * x, v) for v, x in rows], size * 0.014, 5)
            for i in range(0, 9, 2):
                v, x = rows[i]
                w, q = rows[i + 1]
                u, z = rows[i + 2]
                mesh(
                    C,
                    name + "__lozenge",
                    fg,
                    [pt(s * x / 2, v), pt(s * q, w), pt(s * z / 2, u), pt(0, w)],
                    [(0, 1, 2, 3) if s < 0 else (3, 2, 1, 0)],
                )
        tube(C, name + "__stripe", fg, [pt(0, 0.59), pt(0, -0.8)], size * 0.011, 5)

    # Rolled horn pad and recessed bezel.
    def dial_profile(name, finish, profile):
        grid(
            C,
            name,
            finish,
            [
                [wheel(0.89 * r * cos(t), 0.89 * r * sin(t) - 9, d) for r, d in profile]
                for t in (tau * i / 60 for i in range(60))
            ],
            False,
            True,
            True,
        )

    dial_profile(
        "Steering_Airbag",
        gun,
        [
            (1, -16),
            (55, -16),
            (67, -12),
            (71, -4),
            (71, 27),
            (70, 37),
            (68, 41),
            (62, 46),
            (55, 44),
            (53, 18),
            (1, 17),
        ],
    )
    dial_profile(
        "Steering_Ivory_panel",
        white,
        [(0.05, 48), (26, 47.6), (47, 46.6), (56, 45.8), (58, 45), (59, 42), (57, 37), (0.05, 37)],
    )
    dial_profile(
        "Steering_Escutcheon__bead",
        silver,
        [(58, 43), (58.9, 45.4), (59.7, 45.7), (60.7, 45.3), (61.7, 43)],
    )
    crest(
        "Steering_Shield",
        lambda x, y, d: wheel(x, y - 9, 48.15 + d),
        32,
        white,
        mat("Horn pad embossing", "#a9afaf", 0.12, 0.51),
    )
    for s in (-1, 1):
        # Tend the trim into the inner radius at the top of each grip.
        a = 0.557 * s
        direction = (Vector(ring(a + 0.01)) - Vector(ring(a - 0.01))).normalized()
        torus(C, "Steering_Escutcheon__seam", gun, ring(a), 17.28, 0.6, direction, 18, 5)
        for t in range(16):
            ang = t * tau / 16
            u, v = 56 * s + 12.3 * sin(ang), -63 + 12.3 * cos(ang)
            cyl(C, "Steering_Knurl__flute", gun, wheel(u, v, 26.8), wheel(u, v, 32), 0.62, 5)
        cyl(
            C,
            "Steering_Key__selector",
            black,
            wheel(56 * s, -63, 33.05),
            wheel(56 * s, -63, 34.2),
            10.4,
            20,
        )
        legend(
            C,
            "Steering_Key_legend__mode",
            white,
            lambda u, v: wheel(56 * s + u, v - 63, 34.6),
            "M" if s == -1 else "S",
            6,
            0.16,
        )
        tube(
            C,
            "Steering_Escutcheon__arch",
            gun,
            [
                wheel((89 + 18 * bulb(cos(t), 0.4)) * s, 5 + 22 * bulb(sin(t), 0.44), 39)
                for t in (i * tau / 24 for i in range(24))
            ],
            1.3,
            5,
            True,
        )

        grid(
            C,
            "Steering_Spoke__blade",
            carbon,
            [
                [
                    wheel(s * u, v + h * bulb(cos(t), 0.51), d + w * bulb(sin(t), 0.51))
                    for t in (i * tau / 20 for i in range(20))
                ]
                for u, v, h, d, w in [
                    (46, -2, 33, 12, 25),
                    (66, -2, 32, 14, 24),
                    (103, -1, 26, 13, 23),
                    (113, -3, 23, 11, 21),
                    (122, -6, 19, 6, 16),
                    (132, -8, 16, 2, 12),
                    (147, -8, 19, 1, 11),
                ]
            ],
            across=True,
            caps=True,
        )
        for i in (-1, 1):
            for j in (-1, 1):
                u = 89 * s + 8.6 * j
                v = 5 + i * 10.4
                box(
                    C,
                    "Steering_Key__button",
                    black,
                    wheel(u, v, 35),
                    (9, 20, 16.9),
                    2.6,
                    (0, 0, -0.24),
                )
                if i == -1 and j == s:
                    cyl(
                        C,
                        "Steering_Key__thumb",
                        gun,
                        wheel(u - 5, v, 40),
                        wheel(u + 5, v, 40),
                        3.7,
                        14,
                    )
                    for x in range(-4, 5, 2):
                        cyl(
                            C,
                            "Steering_Key__rib",
                            silver,
                            wheel(u + x, v, 40),
                            wheel(u + x + 0.6, v, 40),
                            4,
                            14,
                        )
                elif i > 0 and s == -1:
                    tube(
                        C,
                        "Steering_Key_legend__arrow",
                        glow,
                        [wheel(u + j * x, v + y, 40.5) for x, y in [(-2, -2.5), (-2, 2.5), (3, 0)]],
                        0.65,
                        5,
                        True,
                    )

                elif s == -1:
                    for q in (-1, 0, 1):
                        tube(
                            C,
                            "Steering_Key_legend__menu",
                            glow,
                            [wheel(u + w, v + q * 2.7, 40.46) for w in (-3, 3)],
                            0.48,
                            5,
                        )
                else:
                    if i < 0:
                        symbol = [
                            (-3.3, -1),
                            (-3, 1),
                            (-1, 2.4),
                            (1, 2.4),
                            (3.3, 1),
                            (3, -1),
                            (0, -1),
                            (-2, 3),
                        ]
                    elif j > 0:
                        symbol = [
                            (-3, 2),
                            (-2, 3),
                            (-1, 2),
                            (-2, 1),
                            (-3, 2),
                            (-2, -3),
                            (3, 3),
                            (3, 0),
                            (1, -3),
                        ]
                    else:
                        symbol = [
                            (-3, 2),
                            (3, 2),
                            (0, 2),
                            (0, 4),
                            (0, 2),
                            (0, -2),
                            (-3, -2),
                            (3, -2),
                        ]
                    tube(
                        C,
                        "Steering_Key_legend__symbol",
                        glow,
                        [wheel(u + x, v + y, 40.46) for x, y in symbol],
                        0.46,
                        5,
                    )
        tube(
            C,
            "Steering_Rotary__stalk",
            gun,
            [wheel(s * x, y, z) for x, y, z in [(46, -23, 10), (53, -51, 9), (56, -63, 12)]],
            11,
            12,
        )
        cyl(
            C,
            "Steering_Rotary__" + str(s),
            red,
            wheel(56 * s, -63, 7),
            wheel(56 * s, -63, 26),
            14,
            20,
        )
        cyl(
            C,
            "Steering_Knurl__" + str(s),
            gun,
            wheel(56 * s, -63, 26),
            wheel(56 * s, -63, 33),
            12,
            20,
        )

        for a in (0, pi):
            tube(
                C,
                "Steering_Rotary__inlay",
                red,
                [
                    wheel(
                        56 * s + 10.2 * cos(a + 0.37 + t * 0.24),
                        -63 + 10.2 * sin(a + 0.37 + t * 0.24),
                        34.45,
                    )
                    for t in range(11)
                ],
                0.75,
                6,
            )

        # Twin forged rails form actual openings between the fingers.
        def paddle(v, i=0, d=0):
            return wheel(
                s * (123 - 0.002 * v * v + i * (10 - 0.001 * v * v)), v, -44 + d + 0.001 * v * v
            )

        for i in (-1, 1):
            tube(
                C,
                "Steering_Shift_paddle__rail",
                alloy,
                [paddle(v, i) for v in range(-46, 51, 4)],
                2.3,
                8,
            )
        for v in range(-46, 43, 8):
            tube(
                C, "Steering_Shift_paddle__bar", alloy, [paddle(v, i) for i in (-1, 0, 1)], 2.04, 8
            )
        tube(
            C,
            "Steering_Shift_paddle__arm",
            gun,
            [
                wheel(s * u, v, d)
                for u, v, d in [(34, -7, -75), (66, -15, -69), (114, -27, -46), (125, -32, -44)]
            ],
            [9, 9, 6, 5],
            9,
        )
        box(C, "Steering_Shift_paddle__tip", alloy, paddle(47), (5, 14, 19), 2, (0, 0, -0.24))
        legend(
            C,
            "Steering_Paddle_symbol__mark",
            ink,
            lambda x, y: wheel(s * 118.58 + x, 47 + y, -38.7),
            "+" if s > 0 else "-",
            7,
            0.42,
        )
        tube(
            C,
            "Steering_Stalk__arm",
            black,
            [
                wheel(s * u, v, d)
                for u, v, d in [(28, -10, -102), (121, 3, -99), (165, 19, -90), (196, 21, -89)]
            ],
            [9, 8, 12, 12],
            12,
        )
        for j in [163, 181, 194]:
            cyl(
                C,
                "Steering_Stalk_tip__band",
                alloy,
                wheel(j * s, 20, -89),
                wheel((j + 2) * s, 20, -89),
                12.5,
                20,
            )
        for j in range(3):
            u = s * (166 + j * 6.2)
            tube(
                C,
                "Steering_Stalk__print",
                white,
                [wheel(u + s * x, 20 + y, -76) for x, y in [(-2, -1), (-1, 2), (2, 0), (-2, -1)]],
                0.49,
                5,
            )

    # Three nested dials. Each mark is a local mesh on its own radial
    # track, so the print follows the instrument during inspection.
    def dial(u, v, d):
        return wheel(u, v + 56, d - 104)

    anodized = mat("Chronocluster | bead blasted titanium", "#aab5bf", 0.68, 0.37)
    bezel = mat("Chronocluster | turned rim", "#c5cfd7", 0.84, 0.22)
    shadow = mat("Chronocluster | recessed black anodised", "#0b1014", 0.16, 0.47)
    ceramicdial = mat("Chronocluster | charcoal face", "#152026", 0.24, 0.39)
    polished = mat("Chronocluster | polished black ceramic", "#0b1216", 0.37, 0.17)
    whiteled = mat("Chronocluster | dial numerals", "#f5fbff", 0.02, 0.52, glow=0.62)
    ember = mat("Chronocluster | red index", "#fc432e", 0.16, 0.31, glow=0.8)
    # Use Blender's built-in font. Cache vector outlines so the build does
    # not depend on OS fonts, external glyphs or texture samplers.
    fontcache = {}

    def glyph(char):
        if char in fontcache:
            return fontcache[char]
        font = bpy.data.curves.new("Dial type", "FONT")
        font.body = char
        font.resolution_u = 3
        font.fill_mode = "FRONT"
        ob = bpy.data.objects.new("Dial type", font)
        bpy.context.collection.objects.link(ob)
        deps = bpy.context.evaluated_depsgraph_get()
        data = bpy.data.meshes.new_from_object(ob.evaluated_get(deps))
        pts = [(q.co.x, q.co.y) for q in data.vertices]
        faces = [list(f.vertices) for f in data.polygons]
        bpy.data.objects.remove(ob, do_unlink=True)
        bpy.data.curves.remove(font)
        bpy.data.meshes.remove(data)
        x0 = min(p[0] for p in pts)
        x1 = max(p[0] for p in pts)
        fontcache[char] = ([(x - x0, y) for x, y in pts], faces, x1 - x0)
        return fontcache[char]

    def label(
        fn,
        txt,
        x,
        y,
        d,
        h,
        m=whiteled,
        angle=0,
        arc=None,
        tracking=0.15,
        italic=0,
        name="Chronocluster_Print__mark",
    ):
        pts = []
        faces = []
        chars = [glyph(t) if t != " " else ([], [], 0.46) for t in txt]
        scale = h / 0.69
        advance = -0.5 * (sum(q[2] for q in chars) + tracking * (len(chars) - 1))
        for verts, polys, w in chars:
            start = len(pts)
            for u, v in verts:
                xx = (advance + u + italic * v) * scale
                yy = (v - 0.35) * scale
                if arc:
                    a = angle + xx / arc
                    pt = fn(x + (arc + yy) * sin(a), y + (arc + yy) * cos(a), d)
                else:
                    pt = fn(
                        x + xx * cos(angle) + yy * sin(angle),
                        y - xx * sin(angle) + yy * cos(angle),
                        d,
                    )
                pts.append(pt)
            faces.extend([[idx + start for idx in f] for f in polys])
            advance += w + tracking
        mesh(C, name, m, pts, faces)

    def radial(fn, a, r, d):
        return fn(r * sin(a), r * cos(a), d)

    def turned(fn, name, m, profile, n=84):
        grid(
            C,
            "Chronocluster_" + name + "__part",
            m,
            [[radial(fn, j * tau / n, r, d) for r, d in profile] for j in range(n)],
            False,
            True,
            True,
        )

    def band(fn, name, m, r1, r2, d, a0, a1, n=3):
        grid(
            C,
            "Chronocluster_" + name + "__part",
            m,
            [[radial(fn, a0 + (a1 - a0) * j / n, r, d) for r in (r1, r2)] for j in range(n + 1)],
            soft=False,
        )

    def bead(fn, name, m, r, d, t):
        tube(
            C,
            "Chronocluster_" + name + "__part",
            m,
            [radial(fn, j * tau / 56, r, d) for j in range(56)],
            t,
            6,
            True,
        )

    def disc(fn, name, m, r, z0, z1):
        cyl(C, "Chronocluster_" + name + "__part", m, fn(0, 0, z0), fn(0, 0, z1), r, 56)

    # Central stalk, carrier and open triangular brace seen from both sides.
    cyl(C, "Chronocluster_Column", gun, dial(0, -62, -23), dial(0, -7, -23), 10, 20)
    box(C, "Chronocluster_Bridge", gun, dial(0, -4, -22), (34, 33, 117), 12, (0, 0, -0.24))
    box(C, "Chronocluster_Key_slot", shadow, dial(0, 0, -1), (10, 15, 51), 5, (0, 0, -0.24))
    for j in (-1, 1):
        tube(
            C,
            "Chronocluster_Slot_bead__rim",
            silver,
            [dial(5 * j, 0, 4.6), dial(19 * j, 0, 4.6)],
            0.24,
            5,
        )
    badge("Chronocluster_Key_shield", lambda x, y, d: dial(x, y, 4.9 + d), 4.3, ink, silver)
    # Centre pod to structural bridge.
    box(C, "Chronocluster_G_mount", gun, dial(0, 12, -22), (38, 28, 40), 10, (0, 0, -0.24))
    tube(
        C,
        "Chronocluster_Carry_arch",
        anodized,
        [dial(i, 72 - 0.00369 * i * i, -7) for i in range(-111, 112, 3)],
        2.3,
        10,
    )
    for s in (-1, 1):
        tube(
            C,
            "Chronocluster_Arch_root__arm",
            anodized,
            [dial(33 * s, 24, -8), dial(36 * s, 60, -8), dial(28 * s, 68, -8)],
            [4, 2.4, 2.3],
            8,
        )
        # Direction arrow stalks sit inside the milled openings.
        box(
            C,
            "Chronocluster_Arrow_key__switch",
            gun,
            dial(58 * s, 49, -18),
            (16, 14, 16),
            3.7,
            (0, 0, -0.24),
        )
        for j in range(3):
            u = s * (55 + j * 2.7)
            tube(
                C,
                "Chronocluster_Arrow__mark",
                whiteled,
                [dial(u, 51, -8.6), dial(u + 2 * s, 49, -8.6), dial(u, 47, -8.6)],
                0.32,
                5,
            )

        def face(u, v, d):
            return dial(u * 0.974 + s * 73, v * 0.974, d)

        # Fluted cups taper to a recessed three-port back plate.
        turned(
            face,
            "Casing",
            gun,
            [
                (1, -68),
                (29, -68),
                (32, -67),
                (34, -63),
                (37, -45),
                (41, -33),
                (45, -23),
                (47.5, -16),
                (47.5, -5),
                (45, -2),
                (31, -5),
                (1, -12),
            ],
        )
        turned(
            face,
            "Rear_medallion",
            anodized,
            [(29, -67), (30, -69), (29.7, -71), (26, -71), (25, -69)],
            48,
        )
        disc(face, "Rear_plate", shadow, 26, -67, -70)
        for j in range(3):
            a = tau * j / 3

            def port(u, v, d):
                return face(u + 13 * sin(a), v + 13 * cos(a), d)

            turned(
                port,
                "Vent_sleeve",
                black,
                [(7, -69), (9, -71), (8.2, -75), (7, -76), (6, -74), (6, -69)],
                24,
            )
            disc(port, "Vent_shadow", ink, 6, -70, -71)
            for angle in (a + 0.67, a + 1.12):
                cyl(
                    C,
                    "Chronocluster_Screws__cap",
                    silver,
                    radial(face, angle, 24, -70),
                    radial(face, angle, 24, -71.2),
                    1.2,
                    8,
                )
        label(
            lambda u, v, d: face(-u, v, d),
            "KOENIGSEGG ANALOG CHRONOCLUSTER III",
            0,
            0,
            -71.25,
            1.66,
            ink,
            arc=28,
            tracking=0.08,
        )
        label(
            lambda u, v, d: face(-u, v, d),
            "DESIGNED, DEVELOPED & MANUFACTURED IN ANGELHOLM",
            0,
            0,
            -71.24,
            1.52,
            ink,
            angle=pi,
            arc=28,
            tracking=0.09,
        )
        turned(
            face,
            "Bezel",
            anodized,
            [
                (43, -21),
                (47, -17),
                (48, -7),
                (47.7, 1),
                (46.8, 4.3),
                (45.7, 5.5),
                (44, 5.2),
                (43, 3),
                (43, -3),
            ],
        )
        bead(face, "Polished_ring", bezel, 45.4, 5.37, 0.53)
        turned(
            face,
            "Chapter_ring",
            shadow,
            [(44.3, 4.7), (43.6, 4.6), (42.7, 3.8), (40.6, 1.8), (40, -2), (43, -4)],
        )
        disc(face, "Primary_dial", ceramicdial, 41.8, -6, 1.25)
        disc(face, "Secondary_dial", shadow, 33.3, 1.24, 1.48)
        disc(face, "Central_dial", ceramicdial, 21.6, 1.47, 1.72)
        for rr in (21.5, 33.3, 40.5):
            bead(face, "Track", gun, rr, 1.73, 0.14)
        # On the right, RPM outside, then speed and boost. The left has
        # four auxiliary scales outside the power and oil-pressure tracks.
        for j in range(41):
            a = radians(-130 + 6.5 * j)
            band(face, "Rehaut", gun, 41.1, 43.2, 3.18, a - 0.011, a + 0.011)
            if (s > 0 and j % 5 == 2) or (s < 0 and j in [0, 8, 10, 18, 22, 30, 32, 40]):
                band(face, "Index", whiteled, 39.6, 40.7, 2.2, a - 0.02, a + 0.02)
            elif s > 0 or j not in (9, 19, 20, 21, 31):
                band(face, "Index", whiteled, 35.8, 40.7, 2.2, a - 0.019, a + 0.019)
        if s > 0:
            label(face, "RPM X1000", 0, 0, 2.45, 2.08, arc=32.8)
            for j in range(8):
                label(face, str(j + 1), 0, 0, 2.49, 2.85, angle=radians(-117 + 32.5 * j), arc=37.35)
            rings = [(12, 30, 28.95, 24.5, "SPEED", 22.3), (6, 0.5, 18.3, 11.1, "BOOST", 8.65)]
        else:
            for a, txt, first, last in [
                (-104, "LST TEMP", "C", "H"),
                (-39, "ENG TEMP", "C", "H"),
                (39, "OIL TEMP", "H", "C"),
                (104, "FUEL LEV", "F", "E"),
            ]:
                label(face, txt, 0, 0, 2.4, 2.0, angle=radians(a), arc=32.65)
                for side, t in [(-1, first), (1, last)]:
                    label(face, t, 0, 0, 2.48, 2.5, angle=radians(a + side * 25), arc=37.45)
            rings = [(16, 1, 28.95, 24.5, "POWER X100", 22.3), (9, 1, 18.3, 11.1, "OIL PRES", 8.65)]
        for track, (end, step, r, base, title, arc) in enumerate(rings):
            top = 111 if not track else 98
            label(face, title, 0, 0, 2.56, 1.78, arc=arc)
            for j in range(end + 1):
                a = radians(top * (2 * j / end - 1))
                num = j * step - (0.5 if s > 0 and track else 0)
                label(
                    face,
                    "%g" % num,
                    r * sin(a),
                    r * cos(a),
                    2.52,
                    2.33 if not track else 2.45,
                    tracking=0.09,
                )
                band(face, "Ticks", whiteled, base, r - 2.27, 2.42, a - 0.0049, a + 0.0049)
                if j < end:
                    b = a + radians(top / end)
                    band(face, "Ticks", whiteled, base, r + 1.3, 2.42, b - 0.005, b + 0.005)
        label(face, "bar", 11.7, 1.1, 2.53, 1.97)
        label(face, "km/h" if s > 0 else "hp", 26.3, -14.5, 2.53, 1.96)

        def lcd(u, v, d):
            return face(u, v - 22.8, d)

        disc(lcd, "LCD", ink, 17.1, 2.4, 3.31)
        bead(lcd, "LCD_surround", gun, 17, 3.25, 0.25)
        if s > 0:
            label(lcd, "P", 0, 10.6, 3.62, 3.5)
            label(lcd, "A U T O", 0, 6.6, 3.62, 1.88)
            label(lcd, "0", 0, -1.7, 3.62, 9.3)
            label(lcd, "km/h", 0, -8.3, 3.62, 1.85)
            label(lcd, "SPORT", 0, -13.1, 3.62, 1.9, italic=0.1)
            band(lcd, "Sport_arc", sun, 15.95, 16.3, 3.54, pi - 0.63, pi + 0.63, 22)
        else:
            crest(
                "Chronocluster_LCD_crest", lambda u, v, d: lcd(u, v, 3.63 + d), 9.2, ink, whiteled
            )
        # Counterweighted pointer, fine painted nose and central cap.
        for rr, tip, d in [(27.3, 5.1, 4.4), (18.7, 3.1, 5.53)]:
            angle = radians(-114 if rr > 20 else -106)
            tube(
                C,
                "Chronocluster_Needle__hand",
                gun,
                [radial(face, angle, r, d) for r in [-3.4, 2.9, rr]],
                [0.78, 1.22, 0.47],
                8,
            )
            tube(
                C,
                "Chronocluster_Needle_tip__hand",
                ember,
                [radial(face, angle, r, d + 0.31) for r in [rr - tip, rr]],
                [0.47, 0.38],
                7,
            )
        disc(face, "Spindle", gun, 3.78, 3, 7)
        disc(face, "Spindle_cap", black, 3.26, 7, 7.4)
        tube(
            C,
            "Chronocluster_Hand_crest__mark",
            whiteled,
            [
                face(u, v, 7.66)
                for u, v in [
                    (-1, -1.7),
                    (-0.32, 0.2),
                    (-1.2, 0.96),
                    (0.27, 1.18),
                    (1.2, -0.77),
                    (0.17, 0.14),
                    (-1, -1.7),
                ]
            ],
            0.20,
            5,
        )

    def gforce(u, v, d):
        return dial(0.938 * u, 0.938 * v + 41, d)

    turned(
        gforce,
        "G_meter_case",
        anodized,
        [
            (1, -55),
            (23, -55),
            (30, -46),
            (36, -22),
            (36, -8),
            (35, 1),
            (33, 4),
            (27, 5),
            (26, 4),
            (26, -21),
        ],
    )

    # Rear radial cage, bolted backplate, and three recessed apertures.
    turned(
        gforce,
        "G_meter_back",
        shadow,
        [(2, -53), (32, -39), (30, -45), (20, -62), (9, -62), (1, -61)],
    )
    bead(gforce, "G_back_rim", gun, 31, -43, 1.35)
    bead(gforce, "G_back_bead", bezel, 20.5, -63, 1.1)
    disc(gforce, "G_back_panel", black, 20, -60, -63)
    for j in range(8):
        a = tau * (j + 0.5) / 8
        tube(
            C,
            "Chronocluster_G_cage__rail",
            gun,
            [radial(gforce, a, r, d) for r, d in [(34, -23), (32, -40), (22, -61), (20, -63)]],
            [1.9, 1.5, 1.3, 1.4],
            7,
        )
        cyl(
            C,
            "Chronocluster_G_retainer__bolt",
            silver,
            radial(gforce, a, 32, -40),
            radial(gforce, a, 32, -43),
            1.45,
            8,
        )
    for j in range(3):
        a = tau * j / 3

        def gport(u, v, d):
            return gforce(u + 9.4 * sin(a), v + 9.4 * cos(a), d)

        disc(gport, "G_vent", ink, 5.6, -62, -63.5)
        turned(
            gport,
            "G_vent_lip",
            gun,
            [(5.5, -61), (6.4, -63.4), (5.7, -65.6), (5, -65.2), (5, -63)],
            24,
        )
    disc(gforce, "G_meter_ring", shadow, 26.5, -16, 3.4)
    turned(
        gforce,
        "G_meter_dome",
        polished,
        [(0.05, 9), (9, 8.35), (17, 6.6), (21, 5), (24, 3), (24, -1), (1, -1)],
    )
    bead(gforce, "G_meter_lip", bezel, 26.5, 4.4, 0.51)
    for s in (-1, 1):
        for j, matr in enumerate([green, sun, ember]):
            a = s * (pi / 2 - 0.157 * (j + 1))
            band(gforce, "G_meter_scale", matr, 21.9, 26.5, 6.0, a - 0.063, a + 0.063, 5)
            v = s * 5.7 * (j + 1)
            box(
                C,
                "Chronocluster_G_marker__stripe",
                matr,
                gforce(0, v, 9.5),
                (1.18, 2.82, 6.5),
                0.45,
                (0, 0, -0.24),
            )
        for j in range(4):
            a = s * (pi / 2 - 0.157 * j)
            label(
                gforce,
                ["0", "0.5", "1.0", "1.5"][j],
                30.35 * sin(a),
                30.35 * cos(a),
                5.87,
                2.7,
                black,
                tracking=0.04,
            )
        tube(
            C,
            "Chronocluster_Reference__rail",
            gun,
            [gforce(s * 4.05, v, 10.25) for v in [-20, -12, 0, 12, 20]],
            0.61,
            6,
        )
        tube(
            C,
            "Chronocluster_Balance__line",
            silver,
            [gforce(s * 4, 0, 10.15), gforce(s * 19, 0, 7.23)],
            0.4,
            6,
        )
    label(gforce, "G-FORCE", 0, -29, 5.93, 2.15, black, tracking=0.16)
    crest("Chronocluster_G_badge", lambda x, y, d: gforce(x, y, d + 10.2), 2.35, gun, silver)


def cockpit():
    for s in (-1, 1):
        seats(s)
    controls()
    fascia()


def fascia():
    import cabin_shell

    cabin_shell.build()
    centre_console()
    # Upholstered firewall closes the gap between the carbon tub and roof.
    loft(
        "Seat_Upper_bulkhead",
        suede,
        [
            (x, y, 0, w, h)
            for x, y, w, h in [
                (-538, 619, 639, 16),
                (-537, 703, 644, 20),
                (-537, 810, 620, 19),
                (-538, 961, 540, 17),
                (-541, 1014, 468, 16),
                (-541, 1031, 397, 13),
                (-541, 1033, 276, 12),
            ]
        ],
        "up",
        0.24,
        32,
    )
    for s in (-1, 1):
        loft(
            "Seat_Firewall_liner__" + str(s),
            white,
            [
                (-513, y, z * s, w, h)
                for y, z, w, h in [
                    (711, 359, 209, 8),
                    (763, 348, 221, 11),
                    (881, 339, 214, 11),
                    (989, 310, 185, 10),
                    (1021, 306, 124, 9),
                ]
            ],
            "up",
            0.43,
            24,
        )
        tube(
            C,
            "Seat_Bulkhead_piping__" + str(s),
            carbon,
            [
                (-504, y, z * s)
                for y, z in [(717, 149), (763, 127), (881, 125), (989, 125), (1021, 182)]
            ],
            4,
            6,
        )
    loft(
        "Seat_Firewall_insert",
        suede,
        [
            (-501, y, 0, w, h)
            for y, w, h in [
                (709, 135, 9),
                (764, 137, 12),
                (902, 137, 13),
                (997, 129, 11),
                (1027, 114, 9),
            ]
        ],
        "up",
        0.32,
        20,
    )


def centre_console():
    """Ghost Fibre cockpit, KSS. See factory launch footage 03:52–04:20."""
    from rear import script, rounded

    satin = mat("KSS | satin champagne", "#817870", 0.74, 0.36)
    brushed = mat("KSS | brushed edge", "#bfb6ad", 0.79, 0.29)
    darkmetal = mat("KSS | shadow chrome", "#44454a", 0.72, 0.29)
    trim = mat("Console | satin black", "#29292c", 0.45, 0.34)
    off = mat("Console | soft reflection", "#090b11", 0.20, 0.15)
    lit = mat("Console | warm light", "#fff3d4", 0.08, 0.27, 1, 1.15)
    ruby = mat("Console | red backlight", "#ec1831", 0.16, 0.26, 1, 1.75)
    scarlet = mat("Console | safety cover", "#c30827", 0.39, 0.21)
    alcantara = mat("KSS | Alcantara", "#323035", 0.05, 0.69)
    axis_x = Vector((1, 0, 0))
    axis_y = Vector((0, 1, 0))
    axis_z = Vector((0, 0, 1))

    def contour(w, h, power=0.35, count=40):
        return [
            (w * bulb(cos(tau * j / count), power), h * bulb(sin(tau * j / count), power))
            for j in range(count)
        ]

    def disc(name, m, c, axis, r, h, k=24):
        d = axis.normalized() * (h * 0.5)
        cyl(C, name, m, Vector(c) - d, Vector(c) + d, r, k)

    def loop(name, m, pts, r=1.3, segments=6):
        tube(C, name, m, pts, r, segments, True)

    # The carbon side rails sweep through one continuous section between
    # the side of the transmission tunnel and the sloped display surround.
    loft(
        "Console_Tunnel",
        carbon,
        [
            (x, y, 0, h, w)
            for x, y, h, w in [
                (-482, 262, 70, 94),
                (-406, 271, 84, 98),
                (-340, 269, 87, 98),
                (-210, 262, 83, 98),
                (-124, 254, 71, 99),
                (-79, 241, 59, 99),
                (-28, 244, 62, 99),
                (36, 253, 73, 100),
                (74, 260, 80, 100),
                (116, 265, 87, 101),
                (172, 275, 97, 102),
                (222, 284, 106, 108),
                (297, 320, 131, 110),
                (354, 355, 176, 115),
                (434, 374, 207, 122),
                (560, 343, 164, 119),
                (676, 271, 91, 111),
                (692, 269, 85, 110),
            ]
        ],
        "front",
        0.41,
        32,
    )
    rail_profile = [
        (-440, 369, 95),
        (-360, 375, 98),
        (-259, 376, 100),
        (-185, 379, 102),
        (-107, 383, 101),
        (-68, 384, 100),
        (-31, 386, 98),
        (23, 392, 99),
        (70, 394, 100),
        (118, 398, 102),
        (164, 406, 104),
        (189, 414, 106),
        (207, 427, 107),
        (223, 444, 109),
        (244, 474, 110),
        (271, 519, 111),
        (300, 568, 113),
        (326, 614, 115),
        (343, 645, 119),
        (354, 658, 122),
        (379, 663, 126),
        (429, 657, 127),
        (486, 639, 126),
    ]
    for s in (-1, 1):
        rows = []
        for x, y, w in rail_profile:
            floor = 204 + 80 * max(0, min(1, (x - 227) / 160))
            rows.append(
                [
                    (x, b, s * c)
                    for b, c in [
                        (floor, w - 25),
                        (floor, w - 1),
                        (floor + 18, w + 6),
                        (floor * 0.4 + y * 0.6, w + 10),
                        (y - 27, w + 9),
                        (y - 13, w + 7),
                        (y - 5, w + 5),
                        (y, w + 2),
                        (y + 1, w - 2),
                        (y, w - 7),
                        (y - 4, w - 10),
                        (y - 11, w - 11),
                        (y - 65, w - 13),
                        (floor + 8, w - 15),
                    ]
                ]
            )
        grid(C, "Console_Carbon_Side_Rail__", carbon, rows, s < 0, False, True, True, True)
        tube(
            C,
            "Console_Inner_Seal__",
            darkmetal,
            [(x, y - 2, (w - 8) * s) for x, y, w in rail_profile],
            1.2,
            6,
        )
    # Padded split armrest, narrow inset edge, and stitched sides.
    for s in (-1, 1):
        pts = [
            (-438, 388, 10, 26),
            (-417, 390, 21, 38),
            (-391, 392, 28, 43),
            (-326, 393, 30, 44),
            (-233, 394, 31, 44),
            (-191, 394, 30, 43),
            (-176, 394, 26, 41),
            (-169, 394, 18, 35),
            (-166, 393, 10, 26),
        ]
        loft(
            "Console_Armrest__",
            alcantara,
            [(x, y, 47 * s, h, w) for x, y, h, w in pts],
            "front",
            0.42,
            32,
        )
        tube(
            C,
            "Console_Armrest_Piping__",
            black,
            [(x, y + h * 0.94, s * (47 + 0.62 * w)) for x, y, h, w in pts],
            1.5,
            6,
        )
        for i in range(34):
            x = -390 + 6.1 * i
            h = 418 + 5 * sin(pi * i / 35)
            cyl(
                C,
                "Console_Armrest_Stitches__",
                gun,
                (x, h, s * 70),
                (x + 3.1, h + 0.12, s * 70),
                0.42,
                4,
            )
    loft(
        "Console_Armrest_Base",
        black,
        [
            (x, 364, 0, h, w)
            for x, h, w in [(-445, 6, 78), (-393, 18, 95), (-190, 19, 96), (-163, 15, 93)]
        ],
        "front",
        0.38,
        20,
    )

    # Lower upholstered armrest cradle.
    loft(
        "Console_Armrest_Cradle",
        carbon,
        [
            (-438, 347, 0, 24, 91),
            (-379, 346, 0, 24, 96),
            (-279, 345, 0, 29, 98),
            (-184, 341, 0, 34, 98),
            (-163, 339, 0, 32, 97),
        ],
        "front",
        0.46,
        24,
    )

    # Machined well with a deep cup recess and a separate recess for the fob.
    def tray(u, v, d=0):
        x = v - 55
        return Vector((x, 384 + 0.055 * (x + 55) + d, u))

    plate = [(u, v) for u, v in contour(92, 109, 0.29, 72)]
    opening = contour(39, 44, 0.89, 72)

    def annular_plate(name, m, mapper, outer, inner, thickness):
        rings = [
            [mapper(a, b, h) for a, b in ring]
            for ring, h in [
                (outer, -thickness),
                (outer, -1),
                (outer, 0),
                (inner, 0),
                (inner, -1),
                (inner, -thickness),
            ]
        ]
        sweep(C, name, m, rings, len(outer), caps=False)

    annular_plate("Console_Cup_Deck", darkmetal, tray, plate, opening, 12)
    sweep(
        C,
        "Console_Cup_Well",
        ink,
        [
            [tray(u * f, v * f, h) for u, v in opening]
            for f, h in [(1, -1), (1, -12), (0.92, -54), (0.87, -62), (0.01, -62)]
        ],
        72,
        caps=False,
    )
    loop("Console_Cup_Bead", satin, [tray(u, v, 0.3) for u, v in opening], 1)
    for s in (-1, 1):
        path = rounded([(s * u, v) for u, v in [(47, 45), (83, 27), (84, 91), (26, 96)]], 7)
        outline = [tray(u, v, 1.1) for u, v in path]
        mesh(C, "Console_Window_Key__", black, outline, [tuple(range(len(outline)))])
        loop("Console_Key_Edge__", gun, outline, 0.85)
        path = [
            tray((57 + u) * s, 70 + v, 1.7)
            for u, v in [(-6, -3), (5, -3), (6, 2), (-2, 3), (-6, 1)]
        ]
        loop("Console_Window_Symbol__", lit, path, 0.48, 5)
    # A shallow shield-shaped recess behind the cup holds the key.
    key = [(0, -95), (-37, -83), (-35, -62), (-22, -45), (0, -41), (22, -45), (35, -62), (37, -83)]
    fob = [tray(u, v, 2.1) for u, v in rounded(key, 7)]
    mesh(C, "Console_Key_Recess", black, fob, [tuple(range(len(fob)))])
    loop("Console_Fob_Reveal", ink, fob, 2.15)
    badge("Console_Fob", lambda u, v, d: tray(u, v - 68, 3 + d), 22, gun, silver)

    # Full-height glossy screen shows the factory startup state. Its shield
    # is intentionally the only graphic when the display is booting.
    tilt = 0.573
    ss, cc = sin(tilt), cos(tilt)
    axis = Vector((-cc, ss, 0))
    vertical = Vector((ss, cc, 0))

    def screen(u, v, d):
        return Vector((279, 541, 0)) + vertical * v + axis * d + axis_z * u

    def panel(n, m, fn, sections, power=0.25, count=48):
        rows = [[fn(u, v, d) for u, v in contour(w, h, power, count)] for d, w, h in sections]
        sweep(C, n, m, rows, count)

    panel(
        "Console_Touchscreen_mount",
        carbon,
        screen,
        [
            (-99, 90, 95),
            (-75, 106, 123),
            (-43, 110, 128),
            (-11, 106, 129),
            (-2, 102, 127),
            (1, 97, 124),
        ],
        0.24,
    )
    panel(
        "Console_Touchscreen_bezel",
        black,
        screen,
        [(-1, 95, 121), (2, 95, 121), (4, 93, 119)],
        0.205,
    )
    panel(
        "Console_Touchscreen", off, screen, [(4, 90, 117), (5.5, 90, 117), (6, 89, 116)], 0.13, 56
    )
    loop(
        "Console_Screen_Trim",
        darkmetal,
        [screen(u, v, 5) for u, v in contour(91, 118, 0.18, 56)],
        0.87,
    )

    def shield(fn, rx, ry):
        path = rounded(
            [
                (rx * u, ry * v)
                for u, v in [
                    (0, 1),
                    (0.98, 0.56),
                    (0.90, -0.04),
                    (0.68, -0.45),
                    (0.32, -0.83),
                    (0, -1),
                    (-0.32, -0.83),
                    (-0.68, -0.45),
                    (-0.9, -0.04),
                    (-0.98, 0.56),
                ]
            ],
            0.12 * rx,
        )
        return [fn(u, v) for u, v in path]

    loop("Console_Screen_Emblem", lit, shield(lambda u, v: screen(u, v + 8, 6.65), 25, 34), 0.75)
    for j in range(6):
        y = 26 - 7.4 * j
        w = [19, 20, 19, 16, 12, 7][j]
        for s in (-1, 1):
            mesh(
                C,
                "Console_Emblem_Diamonds__",
                lit,
                [
                    screen(s * u, y + v, 6.65)
                    for u, v in [(0, 0), (0.5 * w, 3.8), (w, 0), (0.5 * w, -3.8)]
                ],
                [(0, 1, 2, 3)],
            )

    # Covered ignition toggle and separate shield-marked starter, between
    # two polished guards. The stack is tilted slightly toward the occupants.
    N = Vector((-0.954, 0.3, 0)).normalized()
    V = Vector((0.3, 0.954, 0)).normalized()

    def console(u, v, d):
        return Vector((338, 677, 0)) + V * v + N * d + axis_z * u

    panel(
        "Console_Ignition_Binnacle",
        carbon,
        console,
        [(-111, 110, 39), (-58, 119, 43), (-22, 117, 43), (-11, 104, 42), (0, 91, 39)],
        0.52,
    )
    panel("Console_Ignition_Face", satin, console, [(-3, 87, 39), (5, 85, 39), (6.2, 78, 37)], 0.46)
    for side in (-1, 1):
        U = 31 * side
        panel(
            "Console_Ignition_Switch_Plate__",
            trim,
            lambda u, v, d: console(u + U, v, d),
            [(5, 23, 31), (8, 23, 31), (11, 22, 30), (12, 20, 29)],
            0.48,
        )
        legend(
            C,
            "Console_Ignition_Text__",
            lit,
            lambda u, v: console(U + u, v - 20, 12.6),
            "IGNITION" if side < 0 else "START",
            4.6,
            0.15,
            0,
            1.03,
        )
        pts = [
            console((71 + u) * side, v, d)
            for u, v, d in [
                (-1, -30, 3),
                (-1, -28, 17),
                (0, -23, 27),
                (1, -16, 30),
                (1, 15, 30),
                (0, 23, 27),
                (-1, 28, 17),
                (-1, 30, 3),
            ]
        ]
        tube(C, "Console_Ignition_Guard__", brushed, pts, 4.6, 12)
        for end in (-1, 1):
            disc("Console_Guard_Foot__", darkmetal, console(side * 70, end * 29, 5), N, 6.2, 6)
    for d, r, h, m in [
        (9, 18, 8, darkmetal),
        (14, 17, 5, brushed),
        (17, 16, 4, black),
        (19, 14.7, 3, scarlet),
    ]:
        disc("Console_Starter__", m, console(31, 5, d), N, r, h, 36)
    loop(
        "Console_Starter_Shield",
        lit,
        shield(lambda u, v: console(31 + u, 5 + v, 20.8), 4.3, 5.8),
        0.43,
    )
    disc("Console_Ignition_Base", gun, console(-31, 3, 15), N, 10, 9)
    disc("Console_Ignition_Collar", darkmetal, console(-31, 3, 21), N, 8, 7)
    cyl(C, "Console_Ignition_Toggle", brushed, console(-31, 3, 21), console(-31, 14, 34), 3, 14)
    cyl(C, "Console_Ignition_Pivot", darkmetal, console(-44, 22, 17), console(-18, 22, 17), 4.2, 16)
    # The red hinged lid covers the toggle in the starting position.
    sections = [(-11, 29, 8), (-7, 33, 9), (3, 36, 9.5), (16, 33, 10), (25, 23, 10)]
    grid(
        C,
        "Console_Ignition_Safety_Cover",
        scarlet,
        [
            [
                console(-31 + u * w, v, depth + d)
                for u, d in [
                    (-1, -12),
                    (-1, -1),
                    (-0.85, 1),
                    (0, 2),
                    (0.85, 1),
                    (1, -1),
                    (1, -12),
                    (0.86, -12),
                    (0.83, -2),
                    (-0.83, -2),
                    (-0.83, -12),
                ]
            ]
            for v, depth, w in sections
        ],
        False,
        False,
        True,
        True,
        True,
    )
    # A continuous moulded base joins the five louvres to the ignition
    # binnacle. Each eyebrow begins over the rim of the previous one.
    loft(
        "Console_Demist_Surround",
        carbon,
        [
            (x, y, 0, ry, rz)
            for x, y, ry, rz in [
                (348, 692, 12, 76),
                (351, 694, 17, 85),
                (357, 695, 22, 95),
                (367, 693, 31, 104),
                (389, 691, 33, 113),
                (430, 689, 33, 115),
                (460, 689, 29, 106),
                (495, 691, 23, 99),
                (516, 690, 22, 96),
                (548, 689, 20, 89),
            ]
        ],
        "front",
        0.49,
        40,
    )
    # Five shallow arch mouths with fine dark perforations across the top.
    for j in range(5):
        x = 366 + j * 32
        y = 722 - 1.65 * j
        w = 62 - j * 4

        def arch(u):
            return 15 * max(0, 1 - abs(u) ** 3) ** 0.5

        us = [sin((k / 24 - 0.5) * pi) for k in range(25)]
        grid(
            C,
            "Console_Demist_Louvre__",
            carbon,
            [
                [(x + v, y + arch(u) * d, u * w) for u in us]
                for v, d in [(-2, 0.95), (-1, 1.08), (3, 1.13), (14, 0.86), (31, 0.22), (39, 0)]
            ],
            True,
        )
        grid(
            C,
            "Console_Demist_Mouth__",
            ink,
            [[(x, y + arch(u) * t, u * w) for u in us] for t in (0, 1)],
            True,
        )
        for k in range(-10, 11):
            h = arch(k / 11)
            for q in (4, 10):
                if q + 2 < h:
                    loop(
                        "Console_Demist_Mesh__",
                        gun,
                        [
                            (
                                x - 0.35,
                                y + q + 2.55 * cos(tau * m / 6),
                                k * w / 11 + 2.65 * sin(tau * m / 6),
                            )
                            for m in range(6)
                        ],
                        0.38,
                        3,
                    )

            # Reinforce the side of each louvre where it returns into the top shell.
        for side in (-1, 1):
            grid(
                C,
                "Console_Demist_Return__",
                carbon,
                [[(x + t, y - 9, w * side * 0.94), (x + t, y, w * side)] for t in (0, 10, 26, 34)],
                side < 0,
            )

    # Keep the actual tunnel visible beneath a floating KSS selector.
    # The Y-shaped opening is a through-cut with a split aluminium guide.
    def kss(x, z, h=0):
        return Vector((x, 445 + 0.105 * (x - 145) + h, z))

    rim_shape = rounded(
        [
            (54, -32),
            (56, -38),
            (64, -43),
            (114, -47),
            (136, -53),
            (149, -62),
            (169, -83),
            (182, -88),
            (215, -84),
            (221, -77),
            (221, 77),
            (215, 84),
            (182, 88),
            (169, 83),
            (149, 62),
            (136, 53),
            (114, 47),
            (64, 43),
            (56, 38),
            (54, 32),
        ],
        10,
    )
    # Radial intersections keep bevels continuous along the indented sides.
    gate_shape = rounded(
        [(78, -20), (81, -24), (145, -31), (152, -28), (152, 28), (145, 31), (81, 24), (78, 20)], 6
    )

    def radius_at(path, a):
        ray = Vector((cos(a), sin(a)))
        for b, c in zip(path, path[1:] + path[:1]):
            side = Vector(c) - Vector(b)
            r = ray.x * side.y - ray.y * side.x
            if abs(r) < 1e-5:
                continue
            b0 = Vector(b) - Vector((117, 0))
            t = (b0.x * side.y - b0.y * side.x) / r
            u = (b0.x * ray.y - b0.y * ray.x) / r
            if t > 0 and -0.00001 <= u <= 1.00001:
                return t
        raise ValueError("KSS gate contour")

    angles = sorted(
        {round(atan2(z, x - 117) % tau, 6) for x, z in rim_shape + gate_shape}
        | {round(tau * j / 72, 6) for j in range(72)}
    )
    profiles = [
        (
            "KSS_Bridge",
            satin,
            [
                (0, -9, -26),
                (0, -5, -25),
                (0, -2, -21),
                (0, 0, -12),
                (0, -0.8, -6),
                (0, -3, -2),
                (0, -6, 0),
                (0.51, -1, 0),
                (1, 4, 0),
                (1, 2, -0.4),
            ],
        ),
        (
            "KSS_Gate_Bevel",
            brushed,
            [(1, 2, -0.4), (1, 0.75, -0.75), (1, 0, -2), (1, 0, -7), (1, 1, -9)],
        ),
        ("KSS_Gate_Inner", darkmetal, [(1, 1, -9), (1, 3, -22), (1, 5, -26), (0, -9, -26)]),
    ]
    radii = [(radius_at(rim_shape, a), radius_at(gate_shape, a)) for a in angles]
    for name, m, profile in profiles:
        rows = []
        for t, dr, h in profile:
            ring = []
            for a, (r0, r1) in zip(angles, radii):
                r = (1 - t) * r0 + t * r1 + dr
                ring.append(kss(117 + cos(a) * r, sin(a) * r, h))
            rows.append(ring)
        sweep(C, name, m, rows, len(angles), caps=False)
    for s in (-1, 1):
        tube(
            C,
            "KSS_Gate_Left_and_Right__",
            brushed,
            [kss(x, s * z, -2) for x, z in [(78, 10), (105, 10), (125, 11), (131, 13), (146, 29)]],
            2.2,
            8,
        )
        # Shaft support and guide hardware are visible below the raised bridge.
        box(C, "KSS_Base__", darkmetal, (148, 371, s * 47), (142, 29, 25), 7)
        cyl(C, "KSS_Hydraulic_Rod__", silver, (71, 393, s * 36), (192, 399, s * 37), 6, 14)
        for x in (94, 155, 183):
            disc("KSS_Bush__", gun, (x, 396, s * 37), axis_x, 10, 14, 18)
            disc("KSS_Clamp__", brushed, (x, 396, s * 37), axis_x, 10.8, 3, 18)
        for x in (74, 177):
            y = 407 + 0.105 * (x - 145)
            z = (45 if x == 74 else 67) * s
            disc("KSS_Mount__", darkmetal, (x, y - 3, z), axis_y, 11, 56)
            disc("KSS_Upper_Collar__", brushed, (x, y + 11, z), axis_y, 12, 5)
            disc("KSS_Lower_Collar__", satin, (x, y - 6, z), axis_y, 12, 4)
            box(C, "KSS_Mount_Ear__", gun, (x, y - 24, z), (35, 9, 38), 4)
            for d in (-1, 1):
                disc(
                    "KSS_Mount_Bolt__", silver, (x + 11 * d, y - 18, z + s * 11), axis_y, 3.8, 4, 6
                )
                disc(
                    "KSS_Mount_Socket__", ink, (x + 11 * d, y - 15.7, z + s * 11), axis_y, 2, 0.8, 6
                )
            disc("KSS_Mount_Foot__", silver, (x, y - 19, z), axis_y, 13, 4)
            disc("KSS_Mount_Stud__", satin, (x, y - 14, z), axis_y, 8, 7, 6)
            disc("KSS_Mount_Key__", ink, (x, y - 10, z), axis_y, 4, 2, 6)
        for x in (86, 160):
            tube(
                C,
                "KSS_Link__",
                silver,
                [(x, 372, s * 45), (x + 18, 393, s * 37), (x + 32, 411, s * 23)],
                3.3,
                8,
            )
        # Short lateral shift pivots, machined tie rods and roller supports
        # are visible through the opening and below the outer shoulders.
        for x in (100, 158):
            disc("KSS_Roller_lug__", darkmetal, (x, 403, s * 29), axis_z, 11, 16)
            disc("KSS_Roller_hub__", silver, (x, 403, s * 39), axis_z, 8, 5)
            disc("KSS_Roller_Cap__", gun, (x, 403, s * 42), axis_z, 4.2, 2, 6)
        for turn in range(6):
            disc("KSS_Damper_Ribs__", gun, (124 + turn * 4.3, 396, s * 37), axis_x, 9.3, 2, 14)
    box(C, "KSS_Pivot_base", ink, (117, 384, 0), (75, 25, 48), 8)
    disc("KSS_Balljoint", gun, (114, 406, 0), axis_z, 17, 48)
    for side in (-1, 1):
        disc("KSS_Deep_Hex__", silver, (114, 406, side * 27), axis_z, 8, 7, 6)

    # The lever rises almost straight to its narrow waisted grip. A small
    # engraved shield sits in the machined top between peripheral scallops.
    def shaft(y):
        return Vector((114 - 0.019 * (y - 408), y, 0))

    def lathe(name, m, profile, count=36):
        sweep(
            C,
            name,
            m,
            [
                [
                    shaft(y) + Vector((r * cos(tau * j / count), 0, -r * sin(tau * j / count)))
                    for j in range(count)
                ]
                for y, r in profile
            ],
            count,
        )

    lathe(
        "KSS_Shift_lever",
        satin,
        [
            (406, 7.3),
            (425, 7.4),
            (535, 7.4),
            (551, 7.7),
            (557, 8.2),
            (562, 9.5),
            (578, 17.1),
            (582, 18.3),
            (588, 18.3),
        ],
    )
    lathe(
        "KSS_Grip",
        alcantara,
        [(581, 17.3), (583, 18.5), (586, 18.75), (649, 18.75), (652, 18.1), (654, 17.2)],
    )
    lathe(
        "KSS_Shift_Cap",
        brushed,
        [(651, 17.4), (653, 18), (655, 17.7), (658, 14), (659.5, 12), (660, 11)],
    )
    for i in range(7):
        a = tau * i / 7
        ball(
            C,
            "KSS_Cap_Flutes__",
            darkmetal,
            shaft(655.3) + Vector((16.8 * cos(a), 0, 16.8 * sin(a))),
            (2, 1.65, 2),
            8,
            5,
        )
    badge("KSS_Cap_Emblem", lambda u, v, d: shaft(660.1) + Vector((v, d, u)), 8.7, alloy, gun)

    # Five rocker keys at the base of the screen include a hazard triangle
    # and four white closure icons. Their icons are individually raised.
    for i in range(-2, 3):
        z = i * 31.6
        box(C, "KSS_Rocker_Pocket__", gun, kss(201, z, 0.8), (25, 4, 30), 1.7, (0, 0, 0.105))
        box(C, "KSS_Buttons__", satin, kss(201, z, 3), (23, 5, 28), 2, (0, 0, 0.105))
        box(
            C,
            "KSS_Rocker_Recess__",
            darkmetal,
            kss(197, z, 5.6),
            (14, 1.5, 24),
            0.64,
            (0, 0, 0.105),
        )
        box(C, "KSS_Rocker_Lip__", silver, kss(209, z, 5.7), (5, 5, 23), 1.6, (0, 0, 0.105))
        if i == 0:
            loop(
                "KSS_Hazard_Symbol",
                ruby,
                [kss(x, u, 6.65) for x, u in [(193, -6), (202, 0), (193, 6)]],
                0.95,
            )
        elif abs(i) == 2:
            loop(
                "KSS_Window_Icon__",
                lit,
                [
                    kss(197 + v, z + u * (1 if i > 0 else -1), 6.62)
                    for u, v in [(-7, -3), (5, -3), (7, 1), (3, 3), (-7, 3)]
                ],
                0.58,
            )
        else:
            sign = 1 if i > 0 else -1
            tube(
                C,
                "KSS_Clam_Icon__",
                lit,
                [
                    kss(197 + v, z + u * sign, 6.62)
                    for u, v in [
                        (-8, -2),
                        (-8, 0),
                        (-3, 1),
                        (1, 3),
                        (4, 1),
                        (8, 0),
                        (8, -2),
                        (-8, -2),
                    ]
                ],
                0.51,
                5,
            )
            tube(
                C,
                "KSS_Clam_Icon__",
                lit,
                [kss(198, z + 4 * sign, 6.62), kss(201, z + 8 * sign, 6.62)],
                0.58,
                5,
            )
    script(C, "KSS_CCGT1", lambda u, v, d: kss(171 + v, u, d + 0.55), "CCGT1", 71, 0.55)
    for i, ch in enumerate("ASMR"):
        legend(
            C,
            "KSS_Mode_Light__" + ch,
            ruby if i == 0 else glow,
            lambda u, v: kss(66 + v, u + (i - 1.5) * 12, 0.9),
            ch,
            7.9,
            0.20,
            0,
            1.0,
        )
    # Knurled mode selector with segmented halo and black central recess.
    dial = Vector((46, 412, 0))
    sweep(
        C,
        "KSS_Dial",
        darkmetal,
        [
            [dial + Vector((w, r * cos(tau * j / 40), r * sin(tau * j / 40))) for j in range(40)]
            for w, r in [
                (-23, 15),
                (-22, 18),
                (-19, 20),
                (-9, 22),
                (1, 23),
                (8, 21),
                (11, 19),
                (23, 17),
            ]
        ],
        40,
    )
    disc("KSS_Dial_Bezel", gun, dial - 23 * axis_x, axis_x, 17, 2)
    disc("KSS_Dial_Face", off, dial - 24 * axis_x, axis_x, 14, 1)
    for j in range(20):
        a = tau * j / 20
        v = Vector((0, cos(a), sin(a)))
        cyl(C, "KSS_Dial_Flutes__", black, dial + v * 22.9, dial - axis_x * 17 + v * 20.8, 1.1, 7)
        disc("KSS_Selector_Index__", lit, dial - 24.65 * axis_x + v * 13, axis_x, 1, 0.65, 9)
    for position in (20, 22):
        torus(C, "KSS_Dial_Ring__", satin, dial - position * axis_x, 18, 0.65, "x", 36, 5)
