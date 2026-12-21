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
hot = mat("Rear_Lightguide", "#ff332e", 0.08, 0.12, 1, 3.6)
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
        camber = 1067 + 19 * t - 6 * sin(t * pi)
        tip = (abs(z) / 1029) ** 4
        thick = 15 * sqrt(t) + 59 * sin(t * pi) ** 0.65
        return (-1644 - 476 * t, camber + 2 * tip - bottom * thick, z)

    ts = [0.5 - 0.5 * cos(i * pi / 40) for i in range(41)]
    zs = vals(-1021, 1021, 32)
    patch(W, "Wing_Airfoil", carbon, lambda z, t: foil(z, t), zs, ts, True)
    patch(W, "Wing_Underside", carbon, lambda z, t: foil(z, t, 1), zs, ts)
    patch(W, "Wing_Trailing_Lip", edge, lambda z, w: foil(z, 1, w), zs, [0, 1], True)
    for r, m, n, span in ((8.5, glassred, "Wing_LED_Carrier", 1017), (5.5, hot, "Wing_LED", 995)):
        line(
            W,
            n,
            m,
            lambda z: Vector(foil(z, 1)) + Vector((-6.5 + (r - 5.5) * 1.76, -7, 0)),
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
    box(W, "Wing_Servo_Panel", satin, (-1740, 1015, 0), (89, 9, 94), 4, (0, 0, -0.08))
    for s in (-1, 1):
        # The endplates are rounded slabs. Long edges run almost parallel to the chord.
        poly = rounded([(-2132, 981), (-1638, 982), (-1638, 1129), (-2132, 1131)], 16)
        slab(
            W, "Wing_Endplate__blade", carbon, [(x, y, 1014 * s) for x, y in poly], (0, 0, s * 13.5)
        )
        tube(
            W,
            "Wing_Endplate_Seam__return",
            satin,
            [(x + 3, y, 1016 * s) for x, y in poly],
            2.7,
            6,
            True,
        )
        script(
            W,
            "Wing_Emblem",
            lambda u, v, d: (-1883 + u * s, 1056 + v, s * (1027.7 + d)),
            "CCGT1",
            415,
            1.3,
        )
        # Wing rotates about (-1830, 1050, 0) in physical millimetres. The whole
        # wing receives -107 mm on export, so the support bearing sits at -1723.
        z = s * 350
        bx = -1723
        sections = []
        for i in range(17):
            t = i / 16
            x = lerp(-1531, -1725, t) + 26 * sin(t * pi)
            half = lerp(101, 58, t) - 9 * sin(t * pi)
            w = lerp(20, 15, t)
            y = lerp(778, 1049, t)
            sections.append([(a, y, s * (350 + b)) for a, b in loop2(x, 0, half, w, 0.87, 24)])
        sweep(W, "Wing_Pylon__mast", carbon, sections, 24)
        # The deck slopes toward the tail. Shoe and seal follow that slope.
        for n, m, base, dy, r in [
            ("Pylon_Shoe", paint, 800, 26, 1),
            ("Pylon_Seal", edge, 796, 9, 1.04),
        ]:
            sweep(
                W,
                "Wing_" + n + "__base",
                m,
                [
                    [
                        (x, base + h + 0.192 * (x + 1531), z + s * t)
                        for x, t in loop2(-1531, 0, 117 * r * k, 29 * r * k, 0.81, 32)
                    ]
                    for h, k in [(0, 1), (0.2 * dy, 1), (0.84 * dy, 0.94), (dy, 0.84)]
                ],
                32,
            )
        # Slotted yoke, clevis and axle ledges are distinct pieces at the pivot.
        cyl(W, "Wing_Pylon_Bearing__boss", satin, (bx, 1050, z - 26), (bx, 1050, z + 26), 14, 24)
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
                            (bx - 62, 1017),
                            (bx + 47, 1014),
                            (bx + 30, 1044),
                            (bx + 15, 1053),
                            (bx - 25, 1053),
                        ],
                        10,
                    )
                ],
                (0, 0, side * 6),
            )
            cyl(W, "Wing_Pylon_Axle__pin", metal, (bx, 1050, vz), (bx, 1050, vz + side * 8), 13, 16)
            cyl(W, "Wing_Pylon_Bolt__hex", edge, (bx, 1050, vz), (bx, 1050, vz + side * 10), 7, 6)
            cyl(W, "Wing_Pylon_Link__strut", satin, (-1554, 824, z), (-1678, 1011, vz), 5, 8)
        for x in (-1619, -1443):
            y = 826 + 0.192 * (x + 1531)
            cyl(W, "Wing_Pylon_Shoe_Bolts__bolt", metal, (x, y - 4, z), (x, y + 3, z), 5, 6)


def tail():
    for s in (-1, 1):
        # The shell meet runs from the centre of the deck to the rear shoulder.
        # Bring the painted bumper back out under the lamps with a distinct undercut.
        def apron(u, t):
            x, y, z = top(-2135, u, s)
            corner = ease((u - 0.801) / 0.199)
            blend = 1 - corner
            crease = interp(
                [
                    (0, 0),
                    (0.085, -5),
                    (0.17, -9),
                    (0.23, -22),
                    (0.285, -35),
                    (0.325, -37),
                    (0.38, -35),
                    (0.61, -24),
                    (0.89, -1),
                    (1, 12),
                ],
                t,
            )
            return (
                x + lerp(crease, 12 * t * t, corner),
                lerp(y, 478, t),
                z - s * (32 * t * t * corner - 5 * blend * ease((u - 0.58) / 0.25) * sin(t * pi)),
            )

        pos = vals(0, 0.95, 70) + [0.956, 0.963, 0.97, 0.977, 0.986, 0.993, 1]
        tv = [
            0,
            0.03,
            0.085,
            0.14,
            0.17,
            0.2,
            0.23,
            0.26,
            0.285,
            0.307,
            0.322,
            0.325,
            0.34,
            0.36,
            0.38,
            0.43,
            0.48,
            0.56,
            0.63,
            0.77,
            0.89,
            1,
        ]
        patch(B, "Tail_Apron__paint", paint, apron, pos, tv, s > 0)
        line(B, "Tail_Apron_Seal__seal", edge, lambda u: apron(u, 1), pos, 1.8)

        # Recessed carbon bridge with rounded ends. The lower edge follows the LED cups.
        def xrear(z):
            return -2155 + 150 * (z / 900) ** 4

        def deck(z):
            d = ease((z - 405) / 212)
            return 676 + 49 * d + 5 * ease((z - 683) / 130) - 37 * ease((z - 822) / 70)

        def underside(z):
            return (
                636
                - 10 * ease((z - 500) / 80)
                + 7 * ease((z - 614) / 199)
                + 20 * ease((z - 845) / 31)
            )

        def bridge(z):
            x = xrear(z)
            y = deck(z)
            low = underside(z)
            return [
                (x + dx, h, s * z)
                for dx, h in [
                    (41, low - 4),
                    (7, low),
                    (1, low + 2),
                    (0, low + 9),
                    (0, y - 7),
                    (1, y - 2),
                    (5, y),
                    (14, y + 1),
                    (42, y + 2),
                    (94, y + 6),
                    (139, y + 1),
                    (184, y - 24),
                    (201, y - 47),
                    (150, low - 1),
                    (41, low - 4),
                ]
            ]

        stations = vals(0, 857, 64)
        rows = [bridge(z) for z in stations]
        for j in range(1, 8):
            a = 0.5 * pi * j / 7
            t = cos(a)
            rows.append(
                [
                    (
                        xrear(857) + sin(a) * 39 + 23 + (x - xrear(857) - 23) * t,
                        681 + (y - 681) * t,
                        s * (857 + 20 * sin(a)),
                    )
                    for x, y, z in rows[64]
                ]
            )
        grid(B, "Taillamp_Bridge__base", carbon, rows, s < 0)
        for i in range(3):
            zc = 593 + i * 111
            yc = 676 + i * 4

            def lamp(a, b, d):
                # The cups turn forward near the outer shoulder.
                return (xrear(a) + 0.21 * (b - yc) - d, b, s * a)

            def optic(n, m, profile):
                rows = []
                for rx, ry, d in profile:
                    row = [lamp(a, b, d) for a, b in loop2(zc, yc, rx, ry, 0.647, 32)]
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
                stop,
                [
                    (48, 39, 16),
                    (48, 39, 20),
                    (46, 37, 22),
                    (43, 34, 22),
                    (41, 32, 20),
                    (41, 32, 16),
                ],
            )
            optic("Emitter", hot, [(46, 36, 22.4), (44, 34, 22.5)])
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
        outline = loop2(-1690, 0.761, 84, 0.094, 0.544, 42)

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
                for t, d in [(1, 5), (0.92, 3.8), (0.74, 3.2), (0.5, 2.8), (0.002, 2.8)]
            ],
            s > 0,
        )
        grid(
            A,
            "Rear_NACA_Lip__lip",
            paint,
            [contour(t, d) for t, d in [(1.15, 0.1), (1.063, 5), (1.01, 8.5), (1, 7), (0.99, 4)]],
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
        # Taper the perimeter seal into the clamshell seam at the outer shoulder.
        seam = [(-2020, 685, 856 * s), (-2000, 689, 863 * s), (-1973, 690, 866 * s)]
        seam.extend(
            Vector(top(-2090, u, s)) + Vector((-0.9, 0.6, 1.0 * s)) for u in vals(0.94, 1, 16)
        )
        seam.extend(
            Vector(wall(-2090, t, s)) + Vector((-0.5, 0.2, 1.1 * s)) for t in vals(0.1, 1, 12)
        )
        tube(B, "Tail_Shoulder_Seal__trim", edge, seam, 1.45)
        # Three small deck slots ahead of the trim bridge.
        for center in (0.0, 0.131):
            if not center and s < 0:
                continue

            def vent(x, u, d):
                return top(x, abs(u), s if u >= 0 else -s, d)

            inset(
                A,
                "Rear_Service_Inlet__slot",
                dark,
                loop2(-2021, center, 9.5, 0.049, 0.46, 24),
                vent,
                3,
                1.5,
                edge,
            )
        diffuser(s, apron)
        outlets(s)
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
        [top(-1766 + 1.52 * y, abs(x) / 1009, 1 if x > 0 else -1, 2.4) for x, y in emblem],
        (0, 2.7, 0),
    )
    script(B, "Taillamp_Wordmark", lambda u, v, d: (-2156 - d, 656 + v, u), "Koenigsegg", 208, 1.5)
    box(B, "Diffuser_Plate_Plinth", satin, (-2144, 427, 0), (59, 130, 526), 20)
    box(B, "Diffuser_Rear_Plate", edge, (-2176, 423, 0), (11, 102, 509), 4)
    box(B, "Diffuser_Plate_Hood", carbon, (-2165, 504, 0), (48, 39, 311), 11)
    cyl(B, "Diffuser_Camera_Seal", liner, (-2191, 502, 0), (-2187, 502, 0), 12, 20)
    cyl(B, "Diffuser_Rear_Camera", barrel, (-2193, 502, 0), (-2189, 502, 0), 7, 16)
    torus(B, "Diffuser_Camera_Ring", metal, (-2191, 502, 0), 9, 1, "x", 22, 5)
    script(B, "Diffuser_Badge", lambda u, v, d: (-2163 - d, 339 + v, u), "CCGT1", 165, 2.4)


def outlets(s):
    z = s * 575
    p = "Pivot_Exhaust_System"

    # Concentric tapered shroud and open tube, rolled lips, heat slots and fixing webs.
    def ring(name, m, profile, count=48):
        rows = [
            [(x, 277 + r * cos(a), z + r * sin(a)) for a in vals(0, tau, count)] for x, r in profile
        ]
        grid(p, "Exhaust_" + name + "__body", m, rows, True)

    ring(
        "Tip",
        barrel,
        [(-1983, 47), (-2020, 53), (-2080, 54), (-2122, 54), (-2126, 52), (-2126, 46), (-2122, 44)],
    )
    ring(
        "Outlet",
        carbon,
        [
            (-1960, 52),
            (-2010, 65),
            (-2028, 66),
            (-2116, 66),
            (-2120, 64.5),
            (-2120, 62),
            (-2112, 60),
            (-2028, 60),
        ],
    )
    ring("Bore", liner, [(-2124, 45), (-2088, 43), (-2084, 22), (-2084, 0.1)])
    ring("Rim", alloy, [(-2113, 66.5), (-2120, 66.5), (-2122, 65), (-2122, 62), (-2118, 61.5)])
    ring("Rim_Inner", metal, [(-2124, 54), (-2127, 53), (-2127, 51), (-2126, 49), (-2124, 49)])
    for i in range(6):
        a = tau * i / 6
        box(
            p,
            "Exhaust_Rim_Spokes__web",
            alloy,
            (-2117, 277 + 58 * cos(a), z + 58 * sin(a)),
            (9, 10, 5),
            1.5,
            (a, 0, 0),
        )
    # A heat-resistant sleeve damps the reflections from the downpipe.
    tube(
        p,
        "Exhaust_Heat_Shield__sleeve",
        liner,
        [
            (-1878, 369, 335 * s),
            (-1936, 346, 360 * s),
            (-1980, 311, 449 * s),
            (-2002, 292, 536 * s),
            (-2037, 277, 575 * s),
            (-2050, 277, 575 * s),
        ],
        [58, 57, 56, 55, 49, 47],
        16,
    )
    for x in (-2022, -2041):
        torus(p, "Exhaust_Outlet_Band__band", metal, (x, 277, z), 66, 1.35, "x", 36, 5)


def diffuser(s, apron):
    # Twin tunnels beneath a continuous curved carbon bumper. The strong lip at
    # the top of each tunnel curls forward into the opening.
    arch = [
        (0, 246),
        (102, 246),
        (120, 249),
        (144, 285),
        (178, 333),
        (226, 360),
        (285, 367),
        (494, 367),
        (574, 363),
        (630, 350),
        (677, 315),
        (714, 258),
        (745, 254),
        (793, 264),
        (835, 281),
        (864, 318),
    ]

    def valance(u, t):
        x, y, z = apron(u, 1)
        v = abs(z)
        q = v / 864
        h = interp(arch, v)
        d = interp(
            [
                (0, 0),
                (0.04, 1),
                (0.1, 2),
                (0.2, 14),
                (0.31, 26),
                (0.51, 31),
                (0.76, 35),
                (0.91, 35),
                (0.97, 31),
                (1, 21),
            ],
            t,
        )
        x -= d
        x += 89 * ease((q - 0.743) / 0.254) * t**1.25
        z += s * 14 * sin(t * pi) * q**2
        return (x, lerp(478, h, t), z)

    uu = vals(0, 0.945, 74) + [0.956, 0.965, 0.975, 0.983, 0.989, 0.995, 1]
    vv = [0, 0.04, 0.1, 0.2, 0.31, 0.51, 0.76, 0.91, 0.97, 1]
    patch(B, "Diffuser_Upper__valance", diff, valance, uu, vv, s > 0)

    # Rolled edge and faceted underside extend into the rear cavity.
    def lower(u, dx, dy):
        x, y, z = valance(u, 1)
        return x + dx, y + dy, z

    grid(
        B,
        "Diffuser_Tunnel__return",
        satin,
        [
            [lower(u, dx, dy) for dx, dy in [(0, 0), (12, -4), (39, -6), (86, -4), (143, -3)]]
            for u in uu
        ],
        s > 0,
    )
    grid(
        B,
        "Diffuser_Tunnel_Back__liner",
        liner,
        [[lower(u, 143, -3), (-1890, 170, s * abs(valance(u, 1)[2]))] for u in uu],
        s > 0,
    )
    # Tuck the side of the shroud inward behind the tail and shield the wheel well.
    grid(
        B,
        "Diffuser_Fender__return",
        satin,
        [
            [
                valance(1, t),
                (-1845, lerp(478, 278, t), s * (927 - 56 * t)),
                (-1807, lerp(478, 247, t), s * (948 - 35 * t)),
                (-1798, lerp(472, 243, t), s * (972 - 38 * t)),
            ]
            for t in vv
        ],
        s < 0,
    )
    # Return up to the underside of the overhanging rear bumper, tapering
    # towards the brake vent and leaving the tyre face visible.
    grid(
        B,
        "Diffuser_Fender_Seal__bead",
        carbon,
        [
            [
                valance(1, t),
                (-1890, lerp(478, 292, t), s * (908 - 38 * t)),
                (-1845, lerp(478, 305, t), s * (943 - 54 * t)),
                (-1805, lerp(478, 292, t), s * (973 - 52 * t)),
            ]
            for t in [0, 0.15, 0.25, 0.3, 0.45, 0.6, 0.7, 0.85, 1]
        ],
        s < 0,
    )

    # Air extraction slot near the bumper. The dark plenum and outer lip are separate.
    def vent(u, t):
        x, y, z = valance(u, t)
        return (x - 4, y, z)

    grid(
        B,
        "Diffuser_Airslot__mouth",
        liner,
        [
            [vent(u, 0.018), vent(u, 0.017 + 0.178 * ease((0.762 - u) / 0.079))]
            for u in vals(0.259, 0.762, 34)
        ],
        s > 0,
    )
    line(
        B,
        "Diffuser_Airslot_Edge__rib",
        satin,
        lambda u: vent(u, 0.017 + 0.178 * ease((0.762 - u) / 0.079)),
        vals(0.259, 0.762, 34),
        1.6,
    )

    # The outer combination grille follows a nearly vertical mounting face.
    def trim(z, y, d):
        u = clip(z / 925)
        t = clip((478 - y) / (478 - interp(arch, z)))
        x = valance(u, t)[0]
        return x - d - 9, y, s * z

    def rim(w, h, d):
        return [trim(z, y, d) for z, y in loop2(800, 354, w, h, 0.29, 28)]

    rows = [
        rim(w, h, d)
        for w, h, d in [(46, 88, 0), (43, 84, 7), (39, 81, 10), (36, 78, 10), (33, 75, 5)]
    ]
    grid(B, "Diffuser_Reflector_Surround__bezel", carbon, [a + [a[0]] for a in rows], s > 0)
    inset(
        B, "Diffuser_Reflector_Housing__cavity", liner, loop2(800, 354, 35, 76, 0.29, 28), trim, 6
    )
    for k in range(7):
        line(
            B,
            "Diffuser_Vertical_Vent__rib",
            satin,
            lambda z: trim(z, 297 + 19 * k, 9),
            vals(769, 797, 4),
            2,
        )
    inset(
        B,
        "Diffuser_Reflector__lens",
        retro,
        loop2(813, 354, 12, 69, 0.31, 28),
        trim,
        12,
        2.4,
        glassred,
        s < 0,
    )
    for k in range(17):
        line(
            B,
            "Diffuser_Reflector_Optics__flute",
            glassred,
            lambda z: trim(z, 292 + 7.7 * k, 12.7),
            [805, 821],
            0.68,
        )
    for u, t in [(0.451, 0.331), (0.92, 0.182)]:
        x, y, z = valance(u, t)
        cyl(B, "Diffuser_Sensor__socket", satin, (x - 7, y, z), (x + 5, y, z), 11, 14)
        torus(B, "Diffuser_Sensor_Ring__ring", metal, (x - 7, y, z), 10.5, 1.1, "x", 18, 5)
    # The centre opening is cut in beneath the model script.
    grid(
        B,
        "Diffuser_Centre_Mouth__inlet",
        liner,
        [
            [
                (-2159, 309, 122 * s),
                (-2159, 305, 129 * s),
                (-2158, 297, 129 * s),
                (-2156, 248, 112 * s),
            ],
            [(-2161, 309, 0), (-2161, 305, 0), (-2160, 297, 0), (-2158, 248, 0)],
        ],
        s > 0,
    )

    # Extruded underfloor section, rolled around both pipes. The outer wall
    # curves down to a short horizontal foot at the tip of each outer fence.
    def blade(z):
        return (
            220 - 24 * bell((z - 575) / 49) - 12 * ease((117 - z) / 38) - 14 * ease((z - 714) / 28)
        )

    zs = vals(0, 730, 75) + [734, 738, 741, 744]

    def tray(z, t):
        lip = blade(z)
        x = lerp(-1750, -2239, t)
        y = 105 + (0.39 * t + 0.61 * t * t) * (lip - 105)
        thick = 13 - 5 * ease((z - 468) / 79) * ease((656 - z) / 50)
        return (x, y, z * s), (x, y + thick, z * s)

    for k in (0, 1):
        patch(
            B,
            "Diffuser_Airfoil__face",
            under,
            lambda z, t: tray(z, t)[k],
            zs,
            vals(0, 1, 10),
            s * (1 - 2 * k) < 0,
        )
    grid(B, "Diffuser_Airfoil_Lip__weave", diff, [list(tray(z, 1)) for z in zs], s > 0)
    line(B, "Diffuser_Airfoil_Bead__edge", diff, lambda z: tray(z, 1)[1], zs, 1.5)
    for v, h in ((361, blade(361)), (744, blade(744))):
        slab(
            B,
            "Diffuser_Strake__fence",
            carbon,
            [
                (x, y, s * (v - 3))
                for x, y in [
                    (-2239, 100),
                    (-1730, 106),
                    (-1740, 118),
                    (-1870, 126),
                    (-1990, 156),
                    (-2100, 184),
                    (-2195, h - 10),
                    (-2239, h + 3),
                ]
            ],
            (0, 0, s * 7),
        )
        grid(
            B,
            "Diffuser_Strake_Fillet__lip",
            satin,
            [
                [
                    tray(v - 4, t)[0],
                    tray(v - 4, t)[1],
                    (tray(v - 4, t)[1][0], tray(v - 4, t)[1][1] - 8, s * (v + 4)),
                ]
                for t in vals(0, 1, 14)
            ],
            s < 0,
        )
        line(B, "Diffuser_Strake_Edge__fence", diff, lambda y: (-2239, y, s * v), [100, h + 2], 3.7)
    grid(
        B,
        "Diffuser_Shadow__panel",
        under,
        [[(-1887, 218, 0), (-1887, 218, s * 734)], [(-1887, 124, 0), (-1887, 124, s * 734)]],
        s > 0,
    )
    grid(
        B,
        "Diffuser_Outer_Shoe__lip",
        satin,
        [
            [(-2239, y, s * z), (-1789, y + 6, s * z)]
            for z, y in [(745, 121), (745, 109), (748, 103), (756, 100), (772, 100)]
        ],
        s < 0,
    )
    grid(
        B,
        "Diffuser_Undertray__shadow",
        under,
        [[(-1797, 106, s * u), (-1844, 477, s * u)] for u in vals(0, 869, 18)],
        s > 0,
    )
