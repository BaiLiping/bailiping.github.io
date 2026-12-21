"""CCGT1 tail. Coordinates before the near-tail fit in exterior.build()."""
from exterior import *
from mathutils.geometry import tessellate_polygon

smoke = mat("Smoked_Polycarbonate", "#291a1e", 0.38, 0.14)
glassred = mat("Garnet_Optic", "#7d0610", 0.42, 0.155, 1, 0.092)
retro = mat("Retroreflector", "#991119", 0.46, 0.24, 1, 0.10)
alloy = mat("Inconel_Rim", "#bbbfc3", 0.74, 0.22)
printed = mat("Ghost_white_script", "#eceef2", 0.12, 0.29)
under = mat("Carbon_twill_undertray", "#141719", 0.94, 0.76)
ink = mat("Vermilion_script", "#d31119", 0.21, 0.28)
satin = mat("Carbon_twill_satin", "#2c3037", 0.42, 0.29)
diff = mat("Carbon_twill_diffuser", "#34383e", 0.46, 0.32)
hot = mat("Rear_Lightguide", "#ff685b", 0.08, 0.14, 1, 3.2)
surround = mat("Ghost_Fibre_return", "#d3dae2", 0.4, 0.28)
edgeglow = mat("Tail_LED_prism", "#ff0211", 0.15, 0.24, 1, 1.5)
wingmat = mat("Carbon_twill_wing", "#252932", 0.39, 0.27)
liner = mat("Diffuser_liner", "#101217", 0.83, 0.68)
barrel = mat("Lens_barrel", "#282a30", 0.46, 0.19)


def rounded(poly, r):
    # Local quadratic corner radii for the stamped lettering.
    out = []
    for i, b in enumerate(poly):
        a, b, c = map(Vector, (poly[i - 1], b, poly[(i + 1) % len(poly)]))
        u, v = a - b, c - b
        d = min(r, u.length * 0.41, v.length * 0.41)
        if d < 0.01:
            out.append(tuple(b))
            continue
        a = b + u.normalized() * d
        c = b + v.normalized() * d
        out.extend([tuple(a), tuple((a + 2 * b + c) * 0.25), tuple(c)])
    return out


# Vector outlines from the launch car's two markings. Lower-case bevelled letters
# have a 60-unit x-height. G and T share their top stroke on the endplate.
lettering = {
    "K": (
        72,
        [
            (0, 0),
            (26, 0),
            (26, 25),
            (43, 0),
            (73, 0),
            (47, 39),
            (72, 74),
            (44, 74),
            (26, 49),
            (26, 74),
            (0, 74),
        ],
    ),
    "o": (63, [(0, 0), (63, 0), (63, 60), (0, 60)], [(26, 14), (26, 46), (37, 46), (37, 14)]),
    "e": (
        63,
        [
            (0, 0),
            (63, 0),
            (63, 19),
            (37, 19),
            (37, 12),
            (26, 12),
            (26, 25),
            (63, 25),
            (63, 60),
            (0, 60),
        ],
        [(26, 36), (26, 47), (37, 47), (37, 36)],
    ),
    "n": (
        63,
        [
            (0, 0),
            (25, 0),
            (25, 40),
            (38, 45),
            (38, 0),
            (63, 0),
            (63, 60),
            (45, 60),
            (25, 53),
            (25, 60),
            (0, 60),
        ],
    ),
    "i": (25, [(0, 0), (25, 0), (25, 60), (0, 60)]),
    "g": (
        63,
        [(0, -18), (63, -18), (63, 60), (0, 60), (0, 0), (24, 0), (38, 5), (38, -5), (0, -5)],
        [(25, 15), (25, 46), (38, 46), (38, 19)],
    ),
    "s": (
        63,
        [
            (0, 0),
            (63, 0),
            (63, 36),
            (25, 36),
            (25, 48),
            (38, 48),
            (38, 41),
            (63, 41),
            (63, 60),
            (0, 60),
            (0, 24),
            (38, 24),
            (38, 12),
            (25, 12),
            (25, 19),
            (0, 19),
        ],
    ),
    "C": (
        84,
        [
            (0, 0),
            (84, 0),
            (84, 32),
            (56, 32),
            (56, 17),
            (28, 17),
            (28, 63),
            (56, 63),
            (56, 48),
            (84, 48),
            (84, 80),
            (0, 80),
        ],
    ),
    "G": (
        84,
        [
            (0, 0),
            (84, 0),
            (84, 49),
            (42, 49),
            (42, 35),
            (57, 35),
            (57, 17),
            (27, 17),
            (27, 63),
            (180, 63),
            (180, 80),
            (0, 80),
        ],
    ),
    "T": (81, [(27, 0), (54, 0), (54, 50), (27, 50)]),
    "1": (
        55,
        [
            (0, -57),
            (55, -57),
            (55, -40),
            (42, -40),
            (42, 80),
            (0, 80),
            (0, 64),
            (10, 64),
            (10, -40),
            (0, -40),
        ],
    ),
}


def script(parent, name, mapper, text, width, depth, flip=False):
    plate = text == "CCGT1"
    spacing = 14 if plate else 8
    extent = sum(lettering[ch][0] for ch in text) + (len(text) - 1) * spacing
    offset = -extent / 2
    for ch in text:
        advance, *paths = lettering[ch]
        r = 2 if ch in "KT1" else 8
        loops = [rounded(poly, r) for poly in paths]
        coords = [[Vector((x, y, 0)) for x, y in a] for a in loops]
        tris = tessellate_polygon(coords)
        layers = []
        indices = []
        for path in loops:
            start = len(layers)
            for x, y in path:
                y -= 11 if plate else 27
                x += offset + (0.285 if plate else 0.112) * y
                layers.append((width * x / extent, width * y / extent))
            k = len(layers) - start
            indices.extend((start + j, start + (j + 1) % k) for j in range(k))
        l = len(layers)
        verts = [mapper(x, y, d) for d in (0, depth) for x, y in layers]
        faces = [(a, b, b + l, a + l) for a, b in indices]
        for a, b, c in tris:
            xa, ya = layers[a]
            xb, yb = layers[b]
            xc, yc = layers[c]
            if (xb - xa) * (yc - ya) < (xc - xa) * (yb - ya):
                b, c = c, b
            faces += [(a, c, b), (a + l, b + l, c + l)]
        if flip:
            faces = [face[::-1] for face in faces]
        mesh(
            parent,
            name + ("__one" if ch == "1" else "__letter"),
            ink if ch == "1" else printed,
            verts,
            faces,
        )
        offset += advance + spacing


def wing():
    # Smooth pressure and suction faces. Rounded leading edge and turned-up trailing lip.
    def foil(z, t, bottom=0):
        camber = 1025 + 61 * t - 7 * sin(t * pi)
        tip = (abs(z) / 1029) ** 4
        thick = 15 * sqrt(t) + 43 * sin(t * pi) ** 0.65
        return (-1644 - 476 * t, camber + 2 * tip - bottom * thick, z * (1 - 0.036 * (1 - t)))

    ts = [0.5 - 0.5 * cos(i * pi / 40) for i in range(41)]
    zs = vals(-1021, 1021, 32)
    patch(W, "Wing_Airfoil", carbon, lambda z, t: foil(z, t), zs, ts, True)
    patch(W, "Wing_Underside", wingmat, lambda z, t: foil(z, t, 1), zs, ts)
    patch(W, "Wing_Trailing_Lip", edge, lambda z, w: foil(z, 1, w), zs, [0, 1], True)
    for r, m, n, span in ((8.5, edgeglow, "Wing_LED_Carrier", 1017), (4.8, hot, "Wing_LED", 995)):
        line(
            W,
            n,
            m,
            lambda z: Vector(foil(z, 1)) + Vector((-5.8 + (r - 5.5) * 1.76, -7, 0)),
            vals(-span, span, 36),
            r,
        )
    script(
        W,
        "Wing_Lettering",
        lambda u, v, d: Vector(foil(-u, 0.49 + v / 476)) + Vector((0, d + 1, 0)),
        "Koenigsegg",
        1588,
        1.3,
    )
    box(W, "Wing_Servo_Panel", satin, (-1740, 991, 0), (89, 9, 94), 4, (0, 0, -0.08))
    for s in (-1, 1):
        # The endplates are rounded slabs. Long edges run almost parallel to the chord.
        poly = rounded([(-2132, 981), (-1638, 982), (-1638, 1129), (-2132, 1131)], 16)
        slab(
            W,
            "Wing_Endplate__blade",
            carbon,
            [(x, y, (1014 - 0.074 * (x + 2132)) * s) for x, y in poly],
            (0, 0, s * 15),
        )
        tube(
            W,
            "Wing_Endplate_Seam__return",
            satin,
            [(x + 3, y, (1016 - 0.074 * (x + 2132)) * s) for x, y in poly],
            2.7,
            6,
            True,
        )
        script(
            W,
            "Wing_Emblem",
            lambda u, v, d: (-1883 + u * s, 1056 + v, s * (1029.2 + d - 0.074 * (249 + u * s))),
            "CCGT1",
            415,
            1.3,
        )
        # Wing rotates about (-1830, 985, 0) in physical millimetres. The whole
        # wing receives -107 mm on export, so the support bearing sits at -1723.
        z = s * 350
        bx = -1723
        sections = []
        for i in range(17):
            t = i / 16
            x = lerp(-1603, -1725, t) + 26 * sin(t * pi)
            half = lerp(101, 45, t) - 9 * sin(t * pi)
            w = lerp(20, 15, t)
            y = lerp(742, 985, t)
            sections.append([(a, y, s * (350 + b)) for a, b in loop2(x, 0, half, w, 0.87, 24)])
        sweep(W, "Wing_Pylon__mast", carbon, sections, 24)
        # The deck slopes toward the tail. Shoe and seal follow that slope.
        for n, m, base, dy, r in [
            ("Pylon_Shoe", paint, 782, 26, 1),
            ("Pylon_Seal", edge, 778, 9, 1.04),
        ]:
            sweep(
                W,
                "Wing_" + n + "__base",
                m,
                [
                    [
                        (x, base + h + 0.192 * (x + 1603), z + s * t)
                        for x, t in loop2(-1603, 0, 117 * r * k, 29 * r * k, 0.81, 32)
                    ]
                    for h, k in [(0, 1), (0.2 * dy, 1), (0.84 * dy, 0.94), (dy, 0.84)]
                ],
                32,
            )
        # Slotted yoke, clevis and axle ledges are distinct pieces at the pivot.
        cyl(W, "Wing_Pylon_Bearing__boss", satin, (bx, 985, z - 26), (bx, 985, z + 26), 14, 24)
        for side in (-1, 1):
            vz = z + side * 25
            slab(
                W,
                "Wing_Yoke__plate",
                satin,
                [
                    (x, y, vz)
                    for x, y in rounded(
                        [
                            (bx - 62, 1000),
                            (bx + 47, 1010),
                            (bx + 30, 985),
                            (bx + 15, 973),
                            (bx - 25, 973),
                        ],
                        10,
                    )
                ],
                (0, 0, side * 6),
            )
            cyl(W, "Wing_Pylon_Axle__pin", metal, (bx, 985, vz), (bx, 985, vz + side * 8), 13, 16)
            cyl(W, "Wing_Pylon_Bolt__hex", edge, (bx, 985, vz), (bx, 985, vz + side * 10), 7, 6)
            cyl(W, "Wing_Pylon_Link__strut", satin, (-1626, 806, z), (-1693, 980, vz), 5, 8)
        for x in (-1691, -1515):
            y = 808 + 0.192 * (x + 1603)
            cyl(W, "Wing_Pylon_Shoe_Bolts__bolt", metal, (x, y - 4, z), (x, y + 3, z), 5, 6)


def clam_lifts(s):
    # Twin telescoping supports. The cylinder swivels about the bolt on the
    # service panel and the polished rod follows the clamshell pin.
    base = Vector((-936, 642, s * 596))
    end = Vector((-1307, 784, s * 596))
    direction = (end - base).normalized()
    axis = Vector((0, 0, s))
    mount = mat("Clamshell_mount", "#626972", 0.73, 0.27)
    for parent, q, k in [(B, base, -1), (A, end, 1)]:
        box(parent, "Rear_Lift_Base__flange", satin, q + Vector((0, k * 19, 0)), (56, 7, 48), 3)
        for side in (-1, 1):
            box(
                parent,
                "Rear_Lift_Lug__fork",
                mount,
                q + axis * side * 11 + Vector((0, 5 * k, 0)),
                (23, 28, 5),
                2,
            )
            cyl(
                parent,
                "Rear_Lift_Base__fastener",
                metal,
                q + Vector((20 * side, k * 13, 0)),
                q + Vector((20 * side, k * 19, 0)),
                4,
                6,
            )
        cyl(parent, "Rear_Lift_Pin__shaft", metal, q - axis * 16, q + axis * 16, 6, 16)
        cyl(parent, "Rear_Lift_Pin__cap", edge, q - axis * 16, q - axis * 19, 5, 6)
        cyl(parent, "Rear_Lift_Socket__eye", edge, q - axis * 8, q + axis * 8, 10, 20)
    box(A, "Rear_Lift_Reinforcement__rib", carbon, (-1307, 816, s * 596), (136, 26, 54), 10)
    for d1, d2, r, m in [
        (5, 38, 7, satin),
        (26, 35, 10, mount),
        (35, 277, 9.5, edge),
        (262, 278, 10, satin),
        (278, 282, 9, metal),
        (282, 287, 8, edge),
    ]:
        cyl(B, "Rear_Lift_Cylinder__sleeve", m, base + d1 * direction, base + d2 * direction, r, 16)
    cyl(B, "Rear_Lift_Shaft__rod", alloy, end - direction * 326, end - direction * 20, 4.2, 16)
    cyl(B, "Rear_Lift_Shaft__socket", edge, end - direction * 26, end - direction * 4, 7, 16)
    # A carbon lining and rolled return follow the outer fender. Open clam
    # angles reveal this surface above the rear wheel and the damper.
    xs = vals(-1880, -967, 62)

    def inner(x, u):
        X, Y, Z = top(x, u, s)
        return X, Y - 10 - 19 * ease((0.725 - u) / 0.078), Z - s * 3

    patch(A, "Rear_Wheel_Liner", carbon, inner, xs, vals(0.653, 0.953, 32), s < 0)
    grid(
        A,
        "Rear_Wheel_Liner_Edge",
        satin,
        [[inner(x, 0.653), top(x, 0.653, s, -0.3)] for x in xs],
        s < 0,
    )
    line(A, "Rear_Wheel_Liner_Bead__edge", edge, lambda x: inner(x, 0.655), xs, 4.5)
    for z in (0.684, 0.934):
        line(A, "Rear_Wheel_Liner_Flange__lip", satin, lambda x: inner(x, z), xs, 3.8)


def tail():
    from tailpipe import diffuser, outlets

    for s in (-1, 1):
        clam_lifts(s)

        def apron(u, t):
            return bumper(u, t, s)

        # Fair the corner while keeping the lamp and diffuser seams fixed.
        # Use a constant lateral spacing for the curvature pass.
        pos = vals(0, 1, 108)
        rows = [[Vector(apron(u, t)) for t in vals(0, 1, 24)] for u in pos]
        # A continuous grid also gives the outer panel a continuous normal
        # through the return into the wheel opening.
        shoulder = vals(-2135, -1810, 17)
        rows.extend([[Vector(quarter(x, t, s)) for t in vals(0, 1, 24)] for x in shoulder[1:]])
        factors = pos + [1] * (len(shoulder) - 1)
        for _ in range(20):
            rows = [
                [
                    (
                        v
                        + 0.28
                        * ease((u - 0.71) / 0.103)
                        * (rows[i - 1][j] + rows[i + 1][j] - 2 * v)
                        + 0.08 * ease((u - 0.71) / 0.103) * (row[j - 1] + row[j + 1] - 2 * v)
                    )
                    if i and i + 1 < len(rows) and j and j + 1 < len(row)
                    else v
                    for j, v in enumerate(row)
                ]
                for i, (u, row) in enumerate(zip(factors, rows))
            ]
        grid(B, "Tail_Apron__paint", surround, rows, s > 0)
        line(
            B,
            "Rear_Clam_Join",
            edge,
            lambda x: Vector(quarter(x, 0, s)) + Vector((-0.5, 0, s)),
            shoulder,
            1.65,
        )
        line(B, "Tail_Apron_Seal__seal", edge, lambda u: apron(u, 1), pos, 1.35)
        line(B, "Tail_Apron_Seal__seal", edge, lambda x: quarter(x, 1, s), shoulder, 1.35)

        # The upper lip belongs to the moving lid. The dark recess and the
        # six lamps stay on the fixed body above the bumper.
        def lip(u, t):
            x, y, z = tail_edge(u)
            end = ease((z - 853) / 45)
            dx, dy = [
                (0, 0),
                (0.25, -1.7),
                (1.6, -3.3),
                (4, -4.5),
                (9, -5),
                (36, -3),
                (58, 2),
                (61, 15),
            ][t]
            return tail_point(x + dx * (1 - end), y + dy * (1 - end), s * z)

        patch(A, "Rear_Clam_Return", paint, lip, pos, list(range(8)), s < 0)

        def recess(u, t):
            z, cap, low = tail_section(u)
            x = lamp_x(z)
            shut = ease((z - 853) / 45)
            depth = interp([(0, 8), (0.1, 2), (0.85, 1), (1, 5)], t)
            return tail_point(
                lerp(x + depth, tail_edge(u)[0] + 0.8, shut), lerp(low - 1, cap + 3, t), s * z
            )

        patch(
            B, "Taillamp_Bridge__base", carbon, recess, pos, [0, 0.09, 0.16, 0.80, 0.92, 1], s < 0
        )
        # Return inside of the panel so the ledge also reads in the open view.
        grid(
            B,
            "Taillamp_Bridge__flange",
            carbon,
            [[recess(u, 1), top(-2052, u, s, -32), top(-2018, u, s, -89)] for u in pos],
            s < 0,
        )
        for i in range(3):
            zc = 609 + i * 112
            yc = 702 + i

            def lamp(a, b, d):
                return tail_point(lamp_x(a) + 0.34 * (b - yc) - d, b, s * a)

            def optic(n, m, profile):
                rows = []
                for rx, ry, d in profile:
                    row = [lamp(a, b, d) for a, b in loop2(zc, yc, rx, ry, 0.615, 48)]
                    rows.append(row + [row[0]])
                grid(B, "Taillamp_" + n + "__optic", m, rows, s > 0)

            optic(
                "Bucket",
                smoke,
                [
                    (51, 45, -37),
                    (56, 48, -7),
                    (55, 48, 4),
                    (54, 47, 10),
                    (51, 45, 13),
                    (48, 42, 13),
                    (47, 41, 7),
                    (0.1, 0.1, 3),
                ],
            )
            optic(
                "Prism",
                glassred,
                [
                    (51, 44, 7),
                    (51, 44, 13),
                    (49, 42, 17),
                    (46, 39, 19),
                    (42, 34, 19),
                    (38, 31, 16),
                    (35, 29, 12),
                    (34, 29, 8),
                ],
            )
            optic(
                "Lightguide",
                edgeglow,
                [
                    (48, 39, 16),
                    (48, 39, 20),
                    (46, 37, 22),
                    (43, 34, 22),
                    (41, 32, 20),
                    (41, 32, 16),
                ],
            )
            optic(
                "Emitter",
                hot,
                [(46.6, 37.6, 22.1), (45.9, 37, 22.9), (43.4, 34.4, 22.9), (42.7, 33.7, 22.1)],
            )
            optic(
                "Recess",
                barrel,
                [
                    (39, 32, 15),
                    (35, 28, 17),
                    (32, 26, 17),
                    (31, 25, 13),
                    (27, 21, 10),
                    (24, 18, 11),
                    (22, 18, 12),
                ],
            )
            optic("Halo", retro, [(26, 21, 13), (24, 20, 15), (22, 18, 14)])
            optic(
                "Projector",
                smoke,
                [(24, 20, 11), (22, 18, 14), (15, 12, 16), (7, 6, 17), (0.1, 0.1, 17)],
            )
            optic("Fresnel", barrel, [(19, 15, 16), (15, 12, 17.1), (8, 6, 17.6), (0.2, 0.2, 18)])
            # Inner refraction visible behind the scarlet light pipe.
            for k in (-1, 1):
                line(
                    B,
                    "Taillamp_Lens_Detail__glint",
                    glassred,
                    lambda t: lamp(zc + t, yc + k * (12.5 - 0.023 * t * t), 16.7),
                    vals(-11, 11, 8),
                    1.2,
                )
            line(
                B,
                "Taillamp_Reflector__arc",
                retro,
                lambda t: lamp(zc + t, yc + 13.5 - 0.02 * t * t, 17.9),
                vals(-10, 10, 7),
                1.35,
            )
            line(
                B,
                "Taillamp_Specular__edge",
                chrome,
                lambda t: lamp(zc + t, yc - 17 + 0.018 * t * t, 16.9),
                vals(-14, -10, 3),
                0.88,
            )
        # Wide shoulder scoops have a bevelled lip and a recessed black throat.
        outline = loop2(-1690, 0.761, 79, 0.093, 2 / 3.6, 64)

        def contour(t, d):
            return [
                top(-1690 + (x + 1690) * t, 0.761 + (u - 0.761) * t, s, d)
                for x, u in outline + [outline[0]]
            ]

        grid(
            A,
            "Rear_NACA__scoop",
            dark,
            [
                contour(t, d)
                for t, d in [
                    (1, 9),
                    (0.957, 7),
                    (0.92, 4),
                    (0.87, 3.8),
                    (0.74, 3.2),
                    (0.5, 2.8),
                    (0.002, 2.8),
                ]
            ],
            s > 0,
        )
        grid(
            A,
            "Rear_NACA_Lip__lip",
            paint,
            [
                contour(t, d)
                for t, d in [
                    (1.177, -1),
                    (1.15, 1.8),
                    (1.086, 5),
                    (1.04, 10.1),
                    (1, 12.2),
                    (0.991, 7),
                ]
            ],
            s < 0,
        )
        for k in range(3):
            line(
                A,
                "Rear_Cooling_Fins__rib",
                edge,
                lambda u: top(-1723 + 24 * k, u, s, 5),
                vals(0.689, 0.833, 12),
                2,
            )
        line(
            B,
            "Tail_Shoulder_Seal__trim",
            edge,
            lambda u: tail_point(
                tail_edge(u)[0] - 0.75, tail_section(u)[1] - 0.55, tail_section(u)[0] * s
            ),
            vals(0.959, 1, 16),
            1.25,
        )
        # Three small deck slots ahead of the trim bridge.
        for center in (0.0, 0.11):
            if not center and s < 0:
                continue

            def vent(x, u, d):
                return top(x, abs(u), s if u >= 0 else -s, d)

            inset(
                A,
                "Rear_Service_Inlet__slot",
                dark,
                loop2(-2094, center, 4.7, 0.039, 0.46, 28),
                vent,
                3,
                0.9,
                edge,
            )
        diffuser(s, apron)
        outlets(s)

    # Ribbed cavity under the raised centre of the clamshell.
    def outlet(z, t):
        u = abs(z) / 1006
        forward = 73 * (1 - (abs(z) / 179) ** 4) ** 0.36
        x = -1801 + t * forward
        return top(x, u, 1 if z > 0 else -1, 2 + 2 * sin(t * pi))

    patch(A, "Rear_Central_Duct", dark, outlet, vals(-178, 178, 64), vals(0, 1, 16))
    line(A, "Rear_Central_Roll", paint, lambda z: outlet(z, 0), vals(-178, 178, 50), 4)
    for i in range(-13, 14):
        line(
            A,
            "Rear_Central_Duct_Vanes__rib",
            carbon,
            lambda t: outlet(i * 12, t),
            vals(0.15, 0.83, 6),
            0.83,
        )
    # Small raised ghost on the deck below the roof feed.
    emblem = rounded(
        [
            (-36, 13),
            (-22, 10),
            (-13, 10),
            (-9, 20),
            (-3, 23),
            (5, 21),
            (16, 16),
            (24, 21),
            (31, 19),
            (37, 10),
            (37, -2),
            (35, -10),
            (31, 2),
            (27, 3),
            (24, -3),
            (17, 0),
            (13, 1),
            (13, -7),
            (18, -15),
            (30, -28),
            (15, -23),
            (-1, -13),
            (-12, -4),
            (-14, -10),
            (-22, -7),
            (-18, -16),
            (-27, -11),
            (-36, -1),
        ],
        3.3,
    )
    slab(
        A,
        "Rear_Ghost_Emblem",
        carbon,
        [top(-1454 + 1.52 * y, abs(x) / 1009, 1 if x > 0 else -1, 2.4) for x, y in emblem],
        (0, 2.7, 0),
    )
    script(
        B,
        "Taillamp_Wordmark",
        lambda u, v, d: tail_point(-2028 - d, 685 + v, u),
        "Koenigsegg",
        196,
        1.5,
    )
    box(B, "Diffuser_Plate_Plinth", satin, (-2144, 441, 0), (59, 130, 526), 20)
    box(B, "Diffuser_Rear_Plate", edge, (-2176, 437, 0), (11, 102, 509), 4)
    box(B, "Diffuser_Plate_Hood", carbon, (-2165, 526, 0), (48, 39, 311), 11)
    cyl(B, "Diffuser_Camera_Seal", liner, (-2191, 524, 0), (-2187, 524, 0), 12, 20)
    cyl(B, "Diffuser_Rear_Camera", barrel, (-2193, 524, 0), (-2189, 524, 0), 7, 16)
    torus(B, "Diffuser_Camera_Ring", metal, (-2191, 524, 0), 9, 1, "x", 22, 5)
    script(B, "Diffuser_Badge", lambda u, v, d: (-2163 - d, 329 + v, u), "CCGT1", 165, 2.4)
