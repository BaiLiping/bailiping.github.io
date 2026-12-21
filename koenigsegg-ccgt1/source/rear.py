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
    # The 136.20 s plan and the close-up have about 350 mm of blade
    # inside the longer endplates. Apply the 107 mm export offset once.
    # These stations therefore become -1804 and -2154 mm in world X.
    chord_length = 350.0
    lead = -1697.0

    def foil(z, t, bottom=0):
        x = lead - chord_length * t
        # A rounded nose and shallow pressure surface feed a turned-up
        # trailing strip. Keep the end of each rib inside the tapered plate.
        r = sqrt(max(0, t))
        rise = 11.2 * ease((t - 0.907) / 0.093)
        y = 1025 + 47 * t + 4.4 * r - 1.6 * t * t + rise
        thickness = 9.6 * t + 58 * sqrt(max(0, t * (1 - t))) * (1.73 - 0.71 * t)
        half = 1014 - 0.074 * (x + 2128.8) + 2.0
        return (x, y + 1.5 * (abs(z) / 1021) ** 4 - bottom * thickness, z * half / 1021)

    ts = [0.5 - 0.5 * cos(i * pi / 60) for i in range(61)]
    zs = vals(-1021, 1021, 58)
    patch(W, "Wing_Airfoil", carbon, lambda z, t: foil(z, t), zs, ts, True)
    patch(W, "Wing_Underside", wingmat, lambda z, t: foil(z, t, 1), zs, ts)
    patch(W, "Wing_Trailing_Lip", edge, lambda z, w: foil(z, 1, w), zs, [0, 1], True)
    # Thin return lip visible against the centre chevron of the weave.
    patch(
        W,
        "Wing_Aft_Extrusion",
        satin,
        lambda z, t: Vector(foil(z, t)) + Vector((0, 0.48, 0)),
        zs,
        [0.914, 0.922, 0.931, 0.945, 0.96, 0.98, 0.994, 1.0],
        True,
    )
    line(
        W, "Wing_Lip_Seam", edge, lambda z: Vector(foil(z, 0.914)) + Vector((0, 0.30, 0)), zs, 0.63
    )
    # Recess the strip under the return. The narrow upper visor screens
    # the light from directly above while leaving its rear face exposed.
    patch(
        W,
        "Wing_LED_Visor",
        carbon,
        lambda z, h: Vector(foil(z, 1)) + Vector((-h, 0.4 - 0.06 * h, 0)),
        zs,
        [0, 3, 5, 7, 9.5, 10.1],
        True,
    )
    for r, m, n, span in ((7.1, edgeglow, "Wing_LED_Carrier", 1017), (4.5, hot, "Wing_LED", 996)):
        line(
            W,
            n,
            m,
            lambda z: Vector(foil(z, 1)) + Vector((-5.1 + (r - 4.5) * 1.48, -8.0, 0)),
            vals(-span, span, 48),
            r,
        )

    # The close-up measures about 2090 px of lettering on a 2310 px
    # span. Profile vertices are stored in that view's pixel coordinates.
    # The repeated e and g characters share a single traced contour.
    outlines = {
        "K": [
            [
                (875, 665),
                (900, 442),
                (966, 442),
                (958, 532),
                (1048, 442),
                (1119, 442),
                (1018, 546),
                (1079, 665),
                (1003, 665),
                (954, 572),
                (942, 665),
            ]
        ],
        "o": [
            [
                (1134, 494),
                (1126, 503),
                (1119, 524),
                (1107, 627),
                (1107, 641),
                (1112, 654),
                (1127, 663),
                (1153, 665),
                (1248, 665),
                (1267, 661),
                (1277, 655),
                (1287, 641),
                (1292, 622),
                (1303, 528),
                (1303, 507),
                (1299, 497),
                (1293, 491),
                (1276, 485),
                (1163, 485),
                (1145, 488),
            ],
            [
                (1234, 513),
                (1236, 515),
                (1224, 616),
                (1221, 622),
                (1209, 631),
                (1175, 632),
                (1173, 627),
                (1187, 527),
                (1197, 516),
                (1202, 514),
            ],
        ],
        "e": [
            [
                (1357, 494),
                (1348, 504),
                (1342, 521),
                (1329, 625),
                (1329, 641),
                (1333, 652),
                (1340, 659),
                (1350, 663),
                (1382, 665),
                (1473, 665),
                (1490, 661),
                (1503, 652),
                (1512, 633),
                (1513, 614),
                (1448, 614),
                (1439, 627),
                (1428, 632),
                (1398, 632),
                (1396, 626),
                (1400, 594),
                (1404, 590),
                (1516, 591),
                (1518, 589),
                (1526, 523),
                (1525, 506),
                (1520, 496),
                (1509, 488),
                (1496, 485),
                (1390, 485),
                (1369, 488),
            ],
            [
                (1458, 514),
                (1455, 552),
                (1452, 559),
                (1407, 560),
                (1405, 558),
                (1409, 529),
                (1419, 517),
                (1430, 513),
            ],
        ],
        "n": [
            [
                (1569, 486),
                (1548, 665),
                (1614, 665),
                (1628, 549),
                (1631, 544),
                (1657, 524),
                (1671, 518),
                (1679, 518),
                (1681, 520),
                (1664, 665),
                (1731, 665),
                (1748, 524),
                (1747, 503),
                (1742, 494),
                (1731, 487),
                (1720, 485),
                (1685, 485),
                (1662, 493),
                (1635, 514),
                (1633, 512),
                (1634, 485),
            ]
        ],
        "i": [[(1789, 485), (1857, 485), (1837, 665), (1769, 665)]],
        "g": [
            [
                (2794, 492),
                (2785, 501),
                (2777, 524),
                (2764, 624),
                (2766, 645),
                (2769, 651),
                (2783, 662),
                (2798, 665),
                (2830, 665),
                (2845, 662),
                (2855, 657),
                (2877, 636),
                (2879, 643),
                (2874, 685),
                (2871, 692),
                (2864, 693),
                (2759, 692),
                (2755, 724),
                (2901, 724),
                (2922, 718),
                (2933, 708),
                (2940, 692),
                (2964, 485),
                (2817, 485),
            ],
            [
                (2891, 512),
                (2894, 514),
                (2883, 604),
                (2879, 611),
                (2860, 628),
                (2849, 632),
                (2835, 633),
                (2831, 630),
                (2844, 530),
                (2847, 524),
                (2859, 514),
            ],
        ],
        "s": [
            [
                (2127, 497),
                (2116, 513),
                (2109, 550),
                (2110, 570),
                (2117, 582),
                (2134, 591),
                (2218, 592),
                (2215, 616),
                (2208, 628),
                (2196, 632),
                (2168, 632),
                (2170, 614),
                (2103, 614),
                (2100, 641),
                (2104, 651),
                (2114, 660),
                (2130, 665),
                (2237, 665),
                (2259, 660),
                (2273, 651),
                (2281, 636),
                (2288, 587),
                (2286, 572),
                (2279, 565),
                (2262, 559),
                (2176, 559),
                (2178, 532),
                (2185, 519),
                (2197, 513),
                (2229, 513),
                (2226, 537),
                (2295, 537),
                (2298, 510),
                (2295, 497),
                (2285, 489),
                (2267, 485),
                (2152, 485),
                (2139, 489),
            ]
        ],
    }

    def lettering_surface(u, v, d):
        # The measured chord coordinates of the K are about -2090..-1900.
        z = (1920 - u) * 0.853
        t = (780 - v) / 411.0
        x, y, _ = foil(z, t)
        return x, y + 0.88 + d, z

    for glyph, shift in zip("Koenigsegg", (0, 0, 0, 0, 0, -887, 0, 993, -221, 0)):
        loops = [[(x + shift, y) for x, y in a] for a in outlines[glyph]]
        coords = [[Vector((x, y, 0)) for x, y in a] for a in loops]
        tris = tessellate_polygon(coords)
        corners = []
        edges = []
        for path in loops:
            k = len(corners)
            n = len(path)
            corners.extend(path)
            edges.extend((k + i, k + (i + 1) % n) for i in range(n))
        count = len(corners)
        verts = [lettering_surface(x, y, d) for d in (0, 0.48) for x, y in corners]
        fs = [(u, v, v + count, u + count) for u, v in edges]
        for a, b, c in tris:
            xa, ya = corners[a]
            xb, yb = corners[b]
            xc, yc = corners[c]
            if (xb - xa) * (yc - ya) - (xc - xa) * (yb - ya) > 0:
                b, c = c, b
            fs.extend([(a, c, b), (a + count, b + count, c + count)])
        mesh(W, "Wing_Lettering__letter", printed, verts, fs)
    box(W, "Wing_Servo_Panel", satin, (-1771, 995.5, 0), (89, 15, 94), 4, (0, 0, -0.08))
    for s in (-1, 1):
        # Return the endplate edge into both faces. Keep the 15 mm overall
        # thickness and the original chord, span, lettering and mounting plane.
        def rail(inset, depth):
            profile = rounded(
                [
                    (-2132 + inset, 981 + inset),
                    (-1638 - inset, 982 + inset),
                    (-1638 - inset, 1129 - inset),
                    (-2132 + inset, 1131 - inset),
                ],
                16 - inset,
            )
            if s < 0:
                profile.reverse()
            return [(x, y, s * (1014 - 0.074 * (x + 2128.8) + depth)) for x, y in profile]

        sweep(
            W,
            "Wing_Endplate__blade",
            carbon,
            [
                rail(i, h)
                for i, h in [
                    (3.2, 0),
                    (1.6, 0.4),
                    (0.45, 1.3),
                    (0, 3.2),
                    (0, 11.8),
                    (0.45, 13.7),
                    (1.6, 14.6),
                    (3.2, 15),
                ]
            ],
            12,
        )
        tube(W, "Wing_Endplate_Seam__return", satin, rail(1, 4), 0.72, 6, True)
        script(
            W,
            "Wing_Emblem",
            lambda u, v, d: (-1883 + u * s, 1056 + v, s * (1029.45 + d - 0.074 * (249 + u * s))),
            "CCGT1",
            415,
            1.3,
        )

        # The export moves all wing parts aft 107 mm. Fit the shoe directly
        # to the deck after its separate, nonuniform near-tail adjustment.
        def seat(x, z):
            # Invert the deck parameterisation for the stationary foot.
            lo, hi = -2135, -1440
            u = abs(z) / 990
            for _ in range(13):
                mid = (lo + hi) / 2
                X, Y, Z = top(mid, u, s)
                u *= abs(z / Z)
                if X + tail_shift(X, Y, Z) < x - 107:
                    lo = mid
                else:
                    hi = mid
            return Y

        z = s * 350
        bx = -1723

        # Inverse projection of the two edges in Koenigsegg view 02 gives
        # x=-1921..-1750 at the bearing and -1834..-1666 just above the shoe.
        # These are physical x coordinates after the export adjustment.
        def chord(t, xr, xf):
            return 0.5 * (xr + xf) + 0.5 * (xf - xr) * t

        def foil_section(t):
            row = []
            for u, v in loop2(0, 0, 1, 1, 0.73, 40):
                toe = chord(u, -1701, -1537)
                x = lerp(toe, chord(u, -1810, -1648), t) + 3 * sin(pi * t)
                # Airfoil section. A slightly fuller nose lets the trailing
                # edge blend into the seal without a ridge.
                lateral = z - s * v * 17.4 * (1 + 0.18 * u) * (1 - 0.085 * t)
                shoulder = 963 + 19 * (1 - u * u)
                y = lerp(seat(toe, lateral) + 4, shoulder, t)
                row.append((x, y, lateral))
            return row if s > 0 else row[::-1]

        sweep(W, "Wing_Pylon__mast", carbon, [foil_section(t) for t in vals(0, 1, 20)], 40)
        # A low plinth and a continuous flexible seal follow the deck curvature.
        for n, m, steps in [
            ("Seal", edge, [(-3, 110, 28), (1, 110, 28), (2, 107, 27)]),
            (
                "Shoe",
                paint,
                [(1, 108, 27), (2.5, 105, 26), (5, 100, 24), (9, 93, 22), (11, 89, 21)],
            ),
            ("Gasket", satin, [(10, 88, 20), (11.5, 86, 19.5), (12, 84, 19)]),
        ]:
            rows = []
            for h, ch, w in steps:
                row = []
                for u, v in loop2(0, 0, 1, 1, 0.75, 40):
                    x = -1619 - 0.53 * h + u * ch
                    lateral = z - s * v * w * (1 + 0.15 * u)
                    row.append((x, seat(x, lateral) + h, lateral))
                rows.append(row if s > 0 else row[::-1])
            sweep(W, "Wing_Pylon_" + n + "__base", m, rows, 40)
        # Fixed spindle and cheeks on either side. The cheeks ride with
        # the wing, leaving the stationary blade clear during braking.
        cyl(W, "Wing_Pylon_Bearing__boss", satin, (bx, 985, z - 22), (bx, 985, z + 22), 14, 28)
        for side in (-1, 1):
            vz = z + side * 18
            profile = rounded(
                [
                    (bx - 92, 998),
                    (bx + 19, 1013),
                    (bx + 49, 958),
                    (bx + 65, 954),
                    (bx + 10, 952),
                    (bx - 32, 953),
                    (bx - 85, 956),
                ],
                9,
            )
            if side > 0:
                profile.reverse()
            slab(
                W,
                "Wing_Yoke__plate",
                carbon,
                [(xx, yy, vz) for xx, yy in profile],
                (0, 0, side * 5),
            )
            for n, m, r, d, segments in [
                ("Axle", edge, 11, 6, 28),
                ("Washer", satin, 8.5, 7, 24),
                ("Bolt", metal, 5.5, 8, 12),
                ("Socket", dark, 2.7, 8.5, 6),
            ]:
                cyl(
                    W,
                    "Wing_Pylon_" + n + "__pin",
                    m,
                    (bx, 985, vz),
                    (bx, 985, vz + side * d),
                    r,
                    segments,
                )
            cyl(
                W,
                "Wing_Pylon_Link__strut",
                satin,
                (-1631, seat(-1631, z) + 10, z + side * 8),
                (bx, 985, z + side * 10),
                4.5,
                10,
            )
        for x in (-1717, -1528):
            y = seat(x, z)
            cyl(W, "Wing_Pylon_Shoe_Bolts__bolt", metal, (x, y + 1, z), (x, y + 6, z), 3.7, 8)


def clam_lifts(s):
    # Twin telescoping supports. The cylinder swivels about the bolt on the
    # service panel and the polished rod follows the clamshell pin.
    base = Vector((-936, 642, s * 596))
    end = Vector((-1307, 772, s * 596))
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

    # Contour the reinforcement to the underside of the raised channel.
    def pad(p, h):
        x, z = p
        return (x, lerp(790, top(x, z / dims(x)[2], s)[1] - 3, h), s * z)

    sweep(
        A,
        "Rear_Lift_Reinforcement__rib",
        carbon,
        [[pad(p, h) for p in loop2(-1307, 596, 65, 26, 0.36, 28)] for h in (0, 1)],
        28,
    )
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
            x = lamp_plane(z, lerp(low - 1, cap + 3, t))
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
            zc = 616 + i * 113
            yc = 722 + 4 * i

            def lamp(a, b, d):
                # Tuck the rear of the outer bucket under the rolled white
                # lip. Keep the red guide and the front face at full width.
                taper = ease((a - 856) / 31) * ease((b - 723) / 31) * ease((22 - d) / 17)
                return tail_point(lamp_plane(a, b) - d, b - 3 * taper, s * (a - 10 * taper))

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

        # Short black throat feeding a longer body-colour ramp. The sides
        # converge and disappear into the curved surface ahead of the lamps.
        def throat(v, q):
            x = -1423 - 25 * v**4 - (39 - 20 * v**4) * q
            return top(x, 0.749 + v * 0.097, s, 2 + 1.5 * sin(q * pi))

        patch(A, "Rear_NACA", dark, throat, vals(-1, 1, 44), vals(0, 1, 15), s < 0)
        line(A, "Rear_NACA_Lip", paint, lambda v: throat(v, 0), vals(-1, 1, 45), 2.6)
        for k in (-1, 1):
            line(A, "Rear_NACA_Return", satin, lambda q: throat(k, q), vals(0.01, 1, 14), 1.2)
        line(
            B,
            "Tail_Shoulder_Seal__trim",
            edge,
            lambda u: tail_point(
                tail_edge(u)[0] - 0.75, tail_section(u)[1] - 0.55, tail_section(u)[0] * s
            ),
            vals(0.976, 1, 16),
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
        u = abs(z) / 962
        forward = 127 * (1 - (abs(z) / 188) ** 4) ** 0.36
        x = -1760 + t * forward
        return top(x, u, 1 if z > 0 else -1, 3.2 + 2 * sin(t * pi))

    patch(A, "Rear_Central_Duct", dark, outlet, vals(-187, 187, 64), vals(0, 1, 16))
    line(A, "Rear_Central_Roll", paint, lambda z: outlet(z, 0), vals(-187, 187, 50), 4)
    for i in range(-13, 14):
        line(
            A,
            "Rear_Central_Duct_Vanes__rib",
            carbon,
            lambda t: outlet(i * 12, t),
            vals(0.15, 0.83, 6),
            0.83,
        )

    # Seat the deck emblem on the high side of the blended haunch.
    def emblem_point(x, y):
        X = -1398 + 1.52 * y
        return (
            X,
            max(roof(X, abs(x) / roof(X, 1, 1)[2], 1)[1], top(X, abs(x) / dims(X)[2], 1)[1]) + 2.4,
            x,
        )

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
        [emblem_point(x, y) for x, y in emblem],
        (0, 2.7, 0),
    )
    script(
        B,
        "Taillamp_Wordmark",
        lambda u, v, d: tail_point(-1986 - d, 701 + v, u),
        "Koenigsegg",
        196,
        1.5,
    )
    box(B, "Diffuser_Plate_Plinth", satin, (-2166, 475, 0), (59, 130, 526), 20)
    box(B, "Diffuser_Rear_Plate", edge, (-2198, 471, 0), (11, 102, 509), 4)
    box(B, "Diffuser_Plate_Hood", carbon, (-2186, 566, 0), (48, 39, 311), 11)
    cyl(B, "Diffuser_Camera_Seal", liner, (-2212, 564, 0), (-2208, 564, 0), 12, 20)
    cyl(B, "Diffuser_Rear_Camera", barrel, (-2214, 564, 0), (-2210, 564, 0), 7, 16)
    torus(B, "Diffuser_Camera_Ring", metal, (-2212, 564, 0), 9, 1, "x", 22, 5)
    script(B, "Diffuser_Badge", lambda u, v, d: (-2163 - d, 329 + v, u), "CCGT1", 165, 2.4)
