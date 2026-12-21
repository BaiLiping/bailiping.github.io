"""CCGT1 cockpit and centre-lock wheels. All stations in real millimetres."""
from kit import *


def palette():
    global rubber, stamp, ink, silver, alloy, caliper, ceramic, black, carbon, white, red, suede, glow, sun, green, glass, gun, bronze
    rubber = mat("Trofeo | rubber", "#1c1d21", 0.02, 0.58)
    stamp = mat("Tyre | relief", "#58595c", 0.12, 0.54)
    ink = mat("Deep recess", "#07090c", 0.05, 0.48)
    silver = mat("Bright machining", "#e3e7ed", 0.87, 0.23)
    alloy = mat("Forged alloy | satin", "#b9c0c6", 0.80, 0.31)
    caliper = mat("Caliper enamel", "#edf0ee", 0.31, 0.27)
    ceramic = mat("Ceramic rotor", "#777678", 0.54, 0.48)
    black = mat("Console | black", "#15191c", 0.18, 0.32)
    carbon = mat("Carbon | cockpit", "#292e33", 0.33, 0.27)
    white = mat("Ivory leather", "#eef0ec", 0.015, 0.48)
    red = mat("Harness | red", "#cf1425", 0.055, 0.46)
    suede = mat("Graphite Alcantara", "#27282d", 0.035, 0.7)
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


def corner(front, s):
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
    tread = [
        (rim - 2, -lip),
        (rim - 2, lip),
        (rim + 8, lip + 2),
        (rim + 16, h - 5),
        (rim + 30, h - 1),
        (rim + 48, h),
        (r - 30, h - 1),
        (r - 21, h - 3),
        (r - 11, h - 9),
        (r - 5, h - 16),
        (r - 2, h - 27),
        (r, h - 40),
    ]
    for band in [0.44, 0.08, -0.28, -0.55]:
        q = band * h
        tread.extend(
            [(r, q + 6), (r - 1, q + 4), (r - 6, q + 3), (r - 6, q - 3), (r - 1, q - 4), (r, q - 6)]
        )
    tread.extend((a, -d) for a, d in reversed(tread[2:12]))
    lathe(p, "Tyre_Trofeo_RS", rubber, tread, 88)
    # Shoulder sipes and sidewall markings.
    strips = []
    faces = []
    for i in range(52):
        a = 2 * pi * i / 52
        for sign in (-1, 1):
            outer = h - 25
            inner = 0.6 * h
            pts = [
                pol(a + u + v, R, d * sign)
                for v in [-0.005, 0.005]
                for u, d, R in [
                    (0, inner, r + 0.32),
                    (0.03, outer - 15, r + 0.32),
                    (0.055, outer, r - 1.6),
                    (0.07, h - 9, r - 10.4),
                ]
            ]
            k = len(strips)
            strips.extend(pts)
            for j in range(3):
                face = (k + j, k + j + 4, k + j + 5, k + j + 1)
                faces.append(face if sign < 0 else face[::-1])
    mesh(p, "Tyre_Shoulder_sipes__" + corner, ink, strips, faces)

    def sidewall(a, rr, d):
        return pol(a, rr, h + 1.25 + d)

    label = 0 if front else -1.42
    grid(
        p,
        "Tyre_Label_ground__" + corner,
        ink,
        [
            [sidewall(label - 0.47 + i * 0.94 / 30, r0, 0) for r0 in [rim + 30, rim + 59]]
            for i in range(31)
        ],
    )
    for a, text, material, sz in [
        (label, "TROFEO RS", stamp, 17),
        (0.5 * pi, "P ZERO", ink, 18),
        (pi, "PIRELLI", ink, 14),
        (-1.57 if front else 0, "275/35 ZR20" if front else "335/30 ZR21", ink, 12),
    ]:
        legend(
            p,
            "Tyre_Relief__" + text + corner,
            material,
            lambda u, v: sidewall(a + u / (rim + 44), rim + 44 + v, 0.7),
            text,
            sz,
            0.21,
            0.23,
            1.1,
        )
    for i in range(5):
        a = label - 0.55 - i * 0.116
        grid(
            p,
            "Tyre_Check__" + str(i) + corner,
            ink,
            [
                [sidewall(a + u + 0.032 * j, rim + 33 + j * 13, 0.2) for j in (0, 1)]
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
            (rim - 7, d + 2),
            (rim + 6, d + 2),
            (rim + 10, d - 1),
            (rim + 10, d - 6),
            (rim - 3, d - 10),
        ],
        80,
    )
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
    # Pair corresponding boundaries on the outer star and on its cutout.
    # The spoke crown caves in toward the central nut and flares at the rim.
    outside = [
        (0, 35),
        (13, 32.5),
        (20.6, 28.3),
        (29.4, 40.5),
        (41, 56.5),
        (55, 75.7),
        (68, 93.6),
        (59, 101),
        (49, 110),
        (40, 120),
        (33, 134),
        (28, 151),
        (25, 168),
        (23, 190),
        (22, 210),
        (22, 229),
        (24, 244),
        (21, 254),
        (13, 254.5),
        (0, 255),
    ]
    hole = [
        (0, 49),
        (4, 49.5),
        (8, 51),
        (14, 54.7),
        (19, 58.5),
        (23, 62),
        (28, 66.4),
        (33, 71),
        (37, 75),
        (39, 79),
        (39, 83),
        (37.5, 86),
        (34, 89),
        (30, 91),
        (25, 92.6),
        (20, 94),
        (15, 95),
        (10, 95.7),
        (5, 96),
        (0, 96),
    ]
    for k in range(2, 7):
        outside[k] = (outside[k][1] * tan(pi / 5), outside[k][1])
    vertices = []
    connection = []
    shared = {}
    outside = outside + [(-xx, yy) for xx, yy in reversed(outside[1:-1])]
    hole = hole + [(-xx, yy) for xx, yy in reversed(hole[1:-1])]
    for i in range(5):
        a = (i * 2 + (0 if front else 1)) * pi / 5

        def spoke(u, v, d0):
            return pt((cos(a) * u + sin(a) * v) * scale, (cos(a) * v - sin(a) * u) * scale, d0)

        rows = []
        for (u, v), (x0, y0) in zip(outside, hole):
            row = []
            for t, offset in [
                (0, -24),
                (0, -5),
                (0.05, -1),
                (0.17, 0.3),
                (0.48, 1),
                (0.78, 0.5),
                (0.94, -0.5),
                (1, -3),
                (1, -25),
                (0.4, -28),
            ]:
                xx = u + t * (x0 - u)
                yy = v + t * (y0 - v)
                rr = sqrt(xx * xx + yy * yy)
                height = (
                    d
                    + 1
                    - 28 * max(0, (109 - rr) / 65) ** 2
                    + 5 * math.exp(-(((rr - 124) / 62) ** 2))
                )
                if t == 0 and 28 <= v <= 94:
                    offset = 0 if offset > -10 else offset
                q = spoke(xx, yy, height + offset)
                key = tuple(round(c, 5) for c in q)
                if key not in shared:
                    shared[key] = len(vertices)
                    vertices.append(q)
                row.append(shared[key])
            rows.append(row)
        for j, row in enumerate(rows):
            nextrow = rows[(j + 1) % len(rows)]
            for k, idx in enumerate(row):
                if k == 0 and (2 <= j < 6 or len(rows) - 6 <= j < len(rows) - 2):
                    continue
                a2 = (k + 1) % len(row)
                connection.append((idx, nextrow[k], nextrow[a2], row[a2]))
        tube(
            p,
            "Spoke_Polished_edge__" + str(i) + corner,
            silver,
            [
                spoke(u, v, d + 3 + 5 * math.exp(-(((v - 124) / 62) ** 2)) - 2)
                for u, v in outside[6:33]
            ],
            1.7,
            5,
        )
    mesh(p, "Spoke_Sculpted_alloy__" + corner, alloy, vertices, connection, True)
    axis(p, "Centerlock_Recess", black, 46, d - 49, d - 17, 48)
    axis(p, "Centerlock_Collar", gun, 42, d - 18, d - 10, 32)
    axis(p, "Centerlock_Nut", ink, 34, d - 11, d - 8, 12)
    axis(p, "Centerlock_Cap", silver, 30, d - 9, d - 5, 40)
    # Shallow concentric turning facets on the cap.
    lathe(
        p,
        "Centerlock_Reveal",
        alloy,
        [(30, d - 8), (31, d - 6), (31, d - 4), (29.7, d - 3.5), (29, d - 6)],
        40,
    )
    grid(
        p,
        "Centerlock_Turned_face__" + corner,
        caliper,
        [
            [pol(i * tau / 20, q, d - 1.6 - 0.09 * q + 0.2 * sin(i * pi / 2)) for q in (1, 29)]
            for i in range(20)
        ],
        False,
        True,
        False,
        False,
    )
    for i in range(10):
        a = i * pi / 5
        cyl(
            p,
            "Centerlock_Pin__" + str(i) + corner,
            silver,
            pol(a, 38, d - 10),
            pol(a, 38, d - 7),
            1.85,
            6,
        )
    # The brake assembly remains on the upright when the wheel is lifted off.
    disc = 204 if front else 195
    deep = 38 if front else 34
    depth = d - 84
    axis(b, "Brake_Hat", gun, 113, depth - 48, depth + 39)
    axis(b, "Brake_Rotor", ceramic, disc, depth - deep, depth, 72)
    axis(b, "Brake_Hub", gun, 42, depth + 36, depth + 47)
    pts = []
    faces = []
    for i in range(32):
        for j in range(3):
            a = 2 * pi * i / 32 + j * 0.039
            rr = disc - 14 - j * 22
            k = len(pts)
            pts.extend(
                pol(a + 0.016 * cos(t), rr + 2.6 * sin(t), depth + 0.5)
                for t in (l * pi / 3 for l in range(6))
            )
            faces.append(tuple(range(k, k + 6)))
    mesh(b, "Brake_Rotor_perforations__" + corner, ink, pts, faces)
    # Leading rear and trailing front calipers hug the disc.
    angle = s * (-1 if front else 1) * pi / 2 - s * (0.44 if front else -0.5)

    def arc(u, v, w):
        return pol(angle + u / 188, disc + v, depth + w)

    rows = []
    for a, width in [
        (-104, 0.23),
        (-100, 0.68),
        (-90, 0.95),
        (-70, 1),
        (70, 1),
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
    legend(
        b,
        "Brake_Wordmark__" + corner,
        black,
        lambda u, v: arc(u, v - 16, 29),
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
    suffix = "L" if s < 0 else "R"
    z = 345 * s
    # One-piece carbon shell, moulded thigh supports and ivory centre pads.
    for d in (-1, 1):
        a = z + 155 * d
        box(C, "Seat_Rail__" + suffix, gun, (-115, 194, a), (478, 25, 24), 6)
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
    loft(
        "Seat_Shell__" + suffix,
        carbon,
        [
            (x, y, z, w, h)
            for x, y, w, h in [
                (-312, 216, 160, 40),
                (-310, 265, 231, 53),
                (-334, 339, 249, 61),
                (-375, 469, 220, 53),
                (-419, 598, 209, 46),
                (-437, 654, 242, 43),
                (-448, 704, 235, 41),
                (-462, 752, 172, 40),
                (-473, 790, 135, 37),
                (-479, 917, 131, 39),
                (-482, 957, 109, 32),
                (-483, 976, 84, 22),
            ]
        ],
    )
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
    loft(
        "Seat_Cushion__" + suffix,
        white,
        [(x, y, z, h, w) for x, y, w, h in base],
        "front",
        0.55,
        32,
    )
    back = [
        (-278, 289, 122, 24),
        (-284, 310, 134, 39),
        (-298, 361, 144, 44),
        (-330, 463, 140, 41),
        (-363, 545, 143, 39),
        (-372, 566, 147, 32),
        (-374, 582, 172, 32),
        (-385, 609, 187, 39),
        (-396, 668, 201, 37),
        (-403, 697, 185, 32),
        (-406, 713, 158, 24),
    ]
    loft(
        "Seat_Back_pad__" + suffix, white, [(x, y, z, w, h) for x, y, w, h in back], "up", 0.55, 32
    )
    for d in (-1, 1):

        def wall(mat, n, step):
            loft(
                n + "__" + suffix,
                mat,
                [
                    (x - step * 14, y, z + d * (l + step * 17), w, h + step * 19)
                    for x, y, l, w, h in [
                        (-232, 253, 175, 48, 69),
                        (-220, 302, 179, 52, 84),
                        (-218, 364, 182, 52, 77),
                        (-246, 445, 178, 42, 66),
                        (-287, 515, 176, 35, 55),
                        (-298, 574, 188, 39, 47),
                        (-319, 619, 203, 39, 43),
                        (-348, 677, 216, 32, 31),
                        (-375, 707, 211, 24, 26),
                        (-400, 716, 199, 15, 12),
                    ]
                ],
            )

        wall(carbon, "Seat_Shell", 1)
        wall(white, "Seat_Bolster", 0)
        loft(
            "Seat_Bolster__" + suffix,
            white,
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
    # Dotted quilt stitch laid along the cushion lofts.
    thread = mat("Contrasting thread", "#9d8b8b", 0, 0.6)
    for stations, axis in [(back, 0), (base, 1)]:

        def face(st, u):
            x, y, w, h = st
            margin = max(0.01, 1 - abs(u / w) ** (2 / 0.55)) ** (0.55 / 2) * h + 0.6
            return (x + margin * (1 - axis), y + margin * axis, z + u)

        verts = []
        polygons = []
        for a, b0 in zip(stations, stations[1:]):
            n = max(1, round(abs(b0[1 - axis] - a[1 - axis]) / 25))
            for i in range(n):
                e = [u + (v - u) * i / n for u, v in zip(a, b0)]
                f = [u + (v - u) * (i + 1) / n for u, v in zip(a, b0)]
                for j in range(-5, 6):
                    k = len(verts)
                    u = j * 22
                    verts.extend(
                        [face(e, u - 0.5), face(e, u + 0.5), face(f, u + 0.5), face(f, u - 0.5)]
                    )
                    polygons.append((k, k + 1, k + 2, k + 3))
                for j in range(-5, 5):
                    k = len(verts)
                    ee = e[:]
                    ee[1 - axis] += 1.05
                    verts.extend(
                        [
                            face(e, j * 22),
                            face(e, (j + 1) * 22),
                            face(ee, (j + 1) * 22),
                            face(ee, j * 22),
                        ]
                    )
                    polygons.append((k, k + 1, k + 2, k + 3))
        mesh(C, "Seat_Quilting__" + suffix, thread, verts, polygons)
    loft(
        "Seat_Headrest__" + suffix,
        white,
        [
            (-425, y, z, w, h)
            for y, w, h in [
                (770, 70, 20),
                (795, 88, 36),
                (823, 104, 50),
                (898, 108, 52),
                (941, 99, 47),
                (967, 77, 32),
                (973, 63, 18),
            ]
        ],
    )
    # Wide lower collar, slotted harness guides and upper shoulder belts.
    loft(
        "Seat_Collar__" + suffix,
        black,
        [
            (x, y, z, w, h)
            for x, y, w, h in [
                (-391, 685, 109, 19),
                (-397, 708, 183, 28),
                (-406, 735, 183, 28),
                (-418, 763, 125, 23),
                (-425, 779, 106, 13),
            ]
        ],
    )
    legend(
        C,
        "Seat_Badge__" + suffix,
        white,
        lambda u, v: (-369 - 0.25 * v, 730 + v, z + 9 - u),
        "CCGT",
        12,
        0.23,
        0.15,
        1,
    )
    legend(
        C,
        "Seat_Badge_red__" + suffix,
        red,
        lambda u, v: (-369 - 0.25 * v, 730 + v, z - 23 - u),
        "1",
        14,
        0.28,
        0.15,
    )
    for d in (-1, 1):
        box(
            C,
            "Seat_Harness_guide__" + suffix,
            ink,
            (-377, 733, z + 95 * d),
            (18, 34, 81),
            8,
            (0, 0, 0.24),
        )
        # Shoulder straps return through the seat slots to the rear bulkhead.
        u = d * 99
        path = [
            (-504, 747, z + u, 22),
            (-396, 745, z + u, 23),
            (-361, 740, z + u, 23),
            (-342, 696, z + u, 24),
            (-311, 579, z + u, 25),
            (-265, 442, z + u, 25),
            (-216, 347, z + u * 0.88, 25),
            (-176, 338, z + u * 0.30, 22),
            (-152, 338, z, 21),
        ]
        strap("Harness_Shoulder_belt__" + suffix, red, path)
        strap(
            "Harness_Shoulderpads__" + suffix,
            suede,
            [
                (x + 6, y, z + u, 32)
                for x, y in [(-338, 693), (-326, 661), (-305, 584), (-286, 527)]
            ],
        )
        legend(
            C,
            "Harness_Lettering__" + suffix,
            white,
            lambda a, b: (-300 + 0.267 * a, 610 - a, z + u - b),
            "KOENIGSEGG",
            11,
            0.19,
            0.09,
            1.1,
        )
        for q in (474, 485):
            box(
                C,
                "Harness_Adjuster__" + suffix,
                silver,
                (-269, q, z + u),
                (7, 6, 56),
                1,
                (0, 0, 0.3),
            )
        rows = []
        for x, y, u in [
            (-200, 258, 229),
            (-178, 365, 221),
            (-168, 393, 190),
            (-164, 388, 162),
            (-156, 342, 132),
            (-155, 331, 73),
            (-154, 331, 0),
        ]:
            rows.append(
                [
                    (x + a, y + b, z + d * u)
                    for a, b in [(-19, 0), (-18, 3), (18, 3), (19, 0), (18, -3), (-18, -3)]
                ]
            )
        grid(C, "Harness_Lap__" + suffix, red, rows, False, False, True, True, True)
    cyl(C, "Harness_Cam_lock__" + suffix, black, (-152, 327, z), (-152, 355, z), 32, 24)
    cyl(C, "Harness_Cam_lever__" + suffix, alloy, (-152, 355, z), (-152, 362, z), 26, 24)
    box(C, "Harness_Release__" + suffix, red, (-147, 362, z), (53, 7, 10), 3)
    # Outer conventional shoulder belt visible above the seats in frontal views.
    strap(
        "Harness_Outboard_belt__" + suffix,
        red,
        [
            (-515, 859, z + s * 195, 19),
            (-437, 851, z + s * 198, 21),
            (-376, 788, z + s * 212, 21),
            (-312, 619, z + s * 252, 21),
            (-161, 287, z + s * 274, 21),
        ],
    )
    box(
        C,
        "Harness_Buckle__" + suffix,
        alloy,
        (-349, 719, z + 225 * s),
        (14, 37, 53),
        5,
        (0, 0, 0.35),
    )
    box(
        C,
        "Harness_Buckle_slot__" + suffix,
        black,
        (-341, 722, z + 225 * s),
        (5, 22, 32),
        2,
        (0, 0, 0.35),
    )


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

    def ring(a, r=155, d=0):
        return wheel(r * sin(a), max(8 - r, r * cos(a)), d)

    tube(
        C,
        "Steering_Rim",
        suede,
        [ring(i * tau / 80) for i in range(80)],
        [17 + 4 * (abs(sin(tau * i / 80)) ** 16) for i in range(80)],
        12,
        True,
    )
    tube(C, "Steering_Upper_carbon", carbon, [ring(i * 0.034) for i in range(-16, 17)], 17.8, 12)
    tube(
        C,
        "Steering_Red_seam",
        red,
        [ring(i * tau / 72, 137.6, 4.2) for i in range(73)],
        1.3,
        5,
        True,
    )
    cyl(C, "Steering_Column", carbon, wheel(0, 0, -227), wheel(0, 0, 9), 58, 32, 48)
    cyl(C, "Steering_Airbag", black, wheel(0, 0, -13), wheel(0, 0, 43), 73, 40, 67)
    cyl(C, "Steering_Ivory_panel", white, wheel(0, 0, 43), wheel(0, 0, 48), 61, 40, 59)
    badge("Steering_Shield", lambda x, y, d: wheel(x, y, 48.5 + d), 29, white, alloy)
    for s in (-1, 1):
        tube(
            C,
            "Steering_Spoke__" + str(s),
            carbon,
            [
                wheel(s * u, v, d)
                for u, v, d in [(45, 3, 7), (84, 4, 0), (118, 10, -3), (145, 11, -4)]
            ],
            [39, 37, 24, 20],
            12,
        )
        for i in (-1, 1):
            box(
                C,
                "Steering_Key__" + str(s),
                black,
                wheel(89 * s, 5 + i * 11, 35),
                (9, 20, 32),
                4,
                (0, 0, -0.24),
            )
            legend(
                C,
                "Steering_Key_legend__" + str(s),
                white,
                lambda u, v: wheel(89 * s + u, 5 + i * 11 + v, 40.5),
                "+" if i > 0 else "-",
                7,
                0.15,
            )
        cyl(
            C,
            "Steering_Rotary__" + str(s),
            red,
            wheel(81 * s, -32, 7),
            wheel(81 * s, -32, 26),
            14,
            20,
        )
        cyl(
            C,
            "Steering_Knurl__" + str(s),
            gun,
            wheel(81 * s, -32, 26),
            wheel(81 * s, -32, 33),
            12,
            20,
        )
        tube(
            C,
            "Steering_Shift_paddle__" + str(s),
            alloy,
            [wheel(s * u, v, -48) for u, v in [(94, -53), (111, -23), (112, 24), (106, 60)]],
            [9, 13, 12, 8],
            8,
        )
        for i in range(7):
            box(
                C,
                "Steering_Paddle_slots__" + str(s),
                ink,
                wheel(s * 111, -15 + i * 8, -35),
                (2, 3.8, 14),
                0,
                (0, 0, -0.24),
            )
        legend(
            C,
            "Steering_Paddle_symbol__" + str(s),
            black,
            lambda u, v: wheel(s * 107 + u, v + 50, -37),
            "+" if s > 0 else "-",
            9,
            0.17,
        )
        tube(
            C,
            "Steering_Stalk__" + str(s),
            black,
            [wheel(s * u, v, -106) for u, v in [(40, -10), (121, -14), (165, -9), (192, -7)]],
            [9, 7, 12, 12],
            9,
        )
        cyl(
            C,
            "Steering_Stalk_tip__" + str(s),
            silver,
            wheel(192 * s, -7, -106),
            wheel(196 * s, -7, -106),
            12,
            12,
        )

    # Instrument nacelles, raised markers, twin needles and centre analogue G meter.
    def dial(u, v, d):
        return wheel(u, v + 62, d - 114)

    tube(
        C,
        "Chronocluster_Bridge",
        gun,
        [dial(i, 37 * (1 - (i / 99) ** 2) + 29, -14) for i in range(-98, 99, 7)],
        4,
        6,
    )
    box(C, "Chronocluster_Plinth", black, dial(0, -5, -25), (54, 62, 185), 14, (0, 0, -0.24))
    for s in (-1, 1):

        def face(u, v, d):
            return dial(u + s * 77, v, d)

        def tick(a, r, d):
            return face(r * sin(a), r * cos(a), d)

        cyl(
            C, "Chronocluster_Casing__" + str(s), carbon, face(0, 0, -68), face(0, 0, 0), 37, 40, 49
        )
        cyl(C, "Chronocluster_Dial__" + str(s), glass, face(0, 0, 0), face(0, 0, 4), 45, 48)
        tube(
            C,
            "Chronocluster_Bezel__" + str(s),
            silver,
            [tick(i * tau / 48, 46, 3) for i in range(48)],
            1.7,
            6,
            True,
        )
        vertices = []
        polys = []
        for i in range(41):
            a = (i - 20) * 0.115
            for r0, r1, delta in [
                (36 if i % 5 == 0 else 40, 43, 0.026),
                (23 if i % 5 == 0 else 26, 29, 0.009),
            ]:
                k = len(vertices)
                vertices.extend(
                    tick(a + q, r, 4.45)
                    for q, r in [(-delta, r0), (delta, r0), (delta, r1), (-delta, r1)]
                )
                polys.append((k, k + 1, k + 2, k + 3))
            if i % 5 == 0:
                legend(
                    C,
                    "Chronocluster_Unit_marks__" + str(s),
                    glow,
                    lambda u, v: face(u + 33 * sin(a), v + 33 * cos(a), 4.6),
                    str(i // 5),
                    3.7,
                    0.15,
                )
        mesh(C, "Chronocluster_Ticks__" + str(s), glow, vertices, polys)
        tube(
            C,
            "Chronocluster_Needle__" + str(s),
            red,
            [face(2, 1, 6), tick(-1.97, 32, 6)],
            [1.3, 0.52],
            6,
        )
        cyl(C, "Chronocluster_Center__" + str(s), silver, face(0, 0, 5), face(0, 0, 8), 2.6, 12)
        cyl(C, "Chronocluster_LCD__" + str(s), ink, face(0, -21, 5), face(0, -21, 7), 18.6, 28)
        if s > 0:
            legend(C, "Chronocluster_Speed", glow, lambda u, v: face(u, v - 22, 7.6), "0", 11, 0.14)
            legend(
                C,
                "Chronocluster_Kilometers",
                glow,
                lambda u, v: face(u, v - 31, 7.6),
                "KM/H",
                3,
                0.13,
            )
            legend(C, "Chronocluster_Park", glow, lambda u, v: face(u, v - 10, 7.6), "P", 5.5, 0.15)
        else:
            badge("Chronocluster_Shield", lambda u, v, d: face(u, v - 22, d + 7.6), 10, ink, glow)
    cyl(C, "Chronocluster_G_meter_case", alloy, dial(0, 40, -48), dial(0, 40, 2), 29, 36, 37)
    cyl(C, "Chronocluster_G_meter", ink, dial(0, 40, 2), dial(0, 40, 5), 27, 32)
    for j, m in enumerate([green, sun, red]):
        for i in (-1, 1):
            box(
                C,
                "Chronocluster_G_strip_" + str(j) + "__" + str(i),
                m,
                dial(0, 40 + i * (8 + 7 * j), 6),
                (2, 5.6, 9),
                0,
                (0, 0, -0.24),
            )
            box(
                C,
                "Chronocluster_G_scale_" + str(j) + "__" + str(i),
                m,
                dial(i * (25 - 1.6 * j), 45 + 5 * j, 6),
                (2, 4.3, 4),
                0,
                (0, 0, -0.24),
            )
    tube(C, "Chronocluster_Balance", silver, [dial(-21, 40, 7), dial(21, 40, 7)], 0.6, 6)
    legend(C, "Chronocluster_G_label", ink, lambda u, v: dial(u, v + 10, 4), "G FORCE", 3.3, 0.16)


def cockpit():
    for s in (-1, 1):
        seats(s)
    controls()
    fascia()


def fascia():
    # The passenger side is a single rolled suede panel above the exposed tub.
    # Raised intake eyebrows span the centre stack and the two outside vents.
    base = [
        (-706, 488, 569, 90, 58),
        (-669, 503, 575, 146, 91),
        (-603, 511, 583, 185, 108),
        (-495, 546, 593, 196, 110),
        (-325, 566, 599, 197, 108),
        (-149, 569, 596, 199, 112),
        (0, 563, 592, 204, 120),
        (159, 564, 593, 198, 115),
        (285, 565, 601, 194, 105),
        (492, 540, 601, 191, 100),
        (611, 512, 584, 172, 99),
        (680, 487, 580, 136, 82),
        (701, 471, 564, 96, 58),
    ]
    loft(
        "Dash_Suede_fascia",
        suede,
        [(x, y, z, rx, ry) for z, x, y, rx, ry in base],
        "across",
        0.68,
        32,
    )
    loft(
        "Dash_Upper_shelf",
        carbon,
        [(x + 6, y + 0.8 * ry, z, rx * 0.9, ry * 0.24) for z, x, y, rx, ry in base],
        "across",
        0.65,
        24,
    )
    tube(
        C, "Dash_Seam", gun, [(x - rx * 0.97, y - 0.37 * ry, z) for z, x, y, rx, ry in base], 1.7, 6
    )
    for s in (-1, 1):
        for i in range(6):
            z = s * (123 + 48 * i)
            loft(
                "Dash_Demister_ducts__" + str(i),
                black,
                [
                    (412, 681, z, 3, 14),
                    (465, 698, z, 15, 19),
                    (525, 709, z, 9, 20),
                    (633, 705, z, 5, 11),
                ],
                "front",
                0.63,
                12,
            )
        for cx, cy, cz, w in [(346, 651, 601, 103), (302, 672, 58, 87)]:
            z = s * cz
            loft(
                "Dash_Vent_shell__" + str(cz),
                carbon,
                [
                    (cx - 8, cy, z, 24, w * 0.45),
                    (cx, cy, z, 31, w * 0.55),
                    (cx + 56, cy + 4, z, 30, w * 0.62),
                    (cx + 156, cy - 5, z, 22, w * 0.53),
                ],
                "front",
            )
            loft(
                "Dash_Vent__" + str(cz),
                ink,
                [
                    (cx - 13, cy, z, 19, w * 0.4),
                    (cx - 9, cy, z, 23, w * 0.45),
                    (cx - 1, cy, z, 24, w * 0.46),
                ],
                "front",
                0.72,
                16,
            )
            for i in range(-2, 3):
                box(
                    C,
                    "Dash_Vent_slats__" + str(i),
                    gun,
                    (cx - 14, cy + i * 7, z),
                    (5, 1.8, w * (0.77 - 0.055 * abs(i))),
                )
            cyl(
                C, "Dash_Air_control__" + str(cz), silver, (cx - 12, cy, z), (cx - 21, cy, z), 9, 14
            )
            cyl(
                C,
                "Dash_Air_control_knob__" + str(cz),
                carbon,
                (cx - 21, cy, z),
                (cx - 23, cy, z),
                7.5,
                12,
            )
    legend(
        C,
        "Dash_Badge",
        silver,
        lambda u, v: (365.8 - u * 0.114, v + 605, u + 327),
        "CCGT",
        21,
        0.21,
        0.23,
        1.04,
    )
    legend(
        C,
        "Dash_Badge_red",
        red,
        lambda u, v: (359.6 - u * 0.114, v + 605, u + 382),
        "1",
        23,
        0.28,
        0.18,
    )
    # Centre tunnel flows upward to the tilted touchscreen.
    loft(
        "Console_Tunnel",
        carbon,
        [
            (x, y, 0, h, w)
            for x, y, h, w in [
                (-482, 262, 70, 95),
                (-377, 275, 93, 105),
                (-213, 289, 108, 109),
                (-70, 288, 104, 111),
                (77, 293, 114, 112),
                (180, 300, 128, 112),
                (275, 330, 160, 119),
                (349, 403, 228, 129),
                (430, 420, 258, 139),
                (529, 348, 179, 128),
                (689, 259, 76, 108),
            ]
        ],
        "front",
        0.44,
        28,
    )
    loft(
        "Console_Armrest",
        suede,
        [
            (x, y, 0, h, w)
            for x, y, h, w in [
                (-424, 399, 15, 73),
                (-367, 404, 32, 93),
                (-244, 411, 35, 100),
                (-132, 412, 30, 95),
                (-115, 411, 16, 76),
            ]
        ],
        "front",
        0.55,
        20,
    )
    tube(
        C,
        "Console_Armrest_piping",
        gun,
        [
            (-359, 433, -86),
            (-193, 435, -88),
            (-138, 429, -82),
            (-123, 425, -62),
            (-123, 425, 62),
            (-138, 429, 82),
            (-193, 435, 88),
            (-359, 433, 86),
        ],
        1.8,
        7,
    )
    box(C, "Console_Plate", gun, (-14, 395, 0), (190, 14, 177), 5)
    cyl(C, "Console_Cup_holder", ink, (-51, 394, 0), (-51, 403, 0), 44, 34)
    torus(C, "Console_Cup_ring", silver, (-51, 403, 0), 44, 1.9, "y", 36, 5)
    for s in (-1, 1):
        box(
            C,
            "Console_Switch__" + str(s),
            (bronze if s > 0 else black),
            (17, 406, s * 58),
            (85, 8, 33),
            3,
        )
        box(C, "Console_Key__" + str(s), white, (26, 410, s * 58), (13, 1.5, 10), 0)
    # Portrait infotainment display and white start-up emblem.
    angle = -0.49
    x0, y0 = 286, 553

    def screen(u, v, d):
        return (x0 + 0.4706 * v - 0.8823 * d, y0 + 0.8823 * v + 0.4706 * d, u)

    box(
        C, "Console_Touchscreen_mount", carbon, screen(0, 0, -36), (88, 259, 228), 21, (0, 0, angle)
    )
    box(C, "Console_Touchscreen_bezel", black, screen(0, 0, 11), (19, 240, 207), 9, (0, 0, angle))
    box(C, "Console_Touchscreen", glass, screen(0, 0, 21), (4, 225, 192), 2, (0, 0, angle))
    badge("Console_Shield", lambda u, v, d: screen(u, v + 13, d + 24), 42, ink, glow)
    legend(
        C,
        "Console_Display_name",
        glow,
        lambda u, v: screen(u, v - 48, 24.5),
        "KOENIGSEGG",
        6,
        0.22,
        0.13,
        1.18,
    )
    for i in range(5):
        box(
            C,
            "Console_Softkey__" + str(i),
            gun,
            screen((i - 2) * 37, -94, 24),
            (1, 25, 32),
            0,
            (0, 0, angle),
        )
        legend(
            C,
            "Console_Softkey_label__" + str(i),
            glow,
            lambda u, v: screen(u + (i - 2) * 37, v - 94, 25),
            ["-", "+", "O", "P", "A"][i],
            8,
            0.13,
        )
    # Red safety cover over the starter switch.
    cyl(C, "Console_Starter", red, (303, 676, 0), (286, 676, 0), 17, 20)
    tube(
        C,
        "Console_Starter_guard",
        red,
        [
            (299, 690, -11),
            (281, 700, -13),
            (263, 684, -14),
            (259, 672, -10),
            (259, 672, 10),
            (263, 684, 14),
            (281, 700, 13),
            (299, 690, 11),
        ],
        4,
        7,
    )
    # KSS shifter deck, slotted gate, knurled rotary and grip.
    loft(
        "KSS_Bridge",
        bronze,
        [
            (x, 421, 0, h, w)
            for x, h, w in [
                (68, 9, 53),
                (79, 17, 60),
                (139, 19, 64),
                (175, 20, 78),
                (203, 21, 99),
                (242, 20, 101),
            ]
        ],
        "front",
        0.54,
        16,
    )
    box(C, "KSS_Gate", ink, (131, 442, 0), (78, 5, 73), 2)
    for s in (-1, 1):
        tube(
            C,
            "KSS_Gate_channels__" + str(s),
            bronze,
            [(94, 445, s * 12), (147, 445, s * 13), (168, 445, s * 34)],
            2.3,
            6,
        )
    cyl(C, "KSS_Shift_lever", gun, (139, 440, 0), (118, 574, 0), 8, 16, 10)
    tube(
        C,
        "KSS_Grip",
        black,
        [(119, 570, 0), (116, 582, 0), (115, 589, 0), (108, 636, 0), (107, 643, 0), (107, 646, 0)],
        [9, 16, 17, 17, 15, 10],
        24,
    )
    cyl(C, "KSS_Dial", bronze, (78, 416, 0), (47, 416, 0), 25, 28, 21)
    cyl(C, "KSS_Dial_face", black, (47, 416, 0), (44, 416, 0), 18, 20)
    for j in range(16):
        t = tau * j / 16
        cyl(
            C,
            "KSS_Dial_fluting__" + str(j),
            gun,
            (74, 416 + 24 * cos(t), 24 * sin(t)),
            (52, 416 + 22 * cos(t), 22 * sin(t)),
            0.92,
            5,
        )
    for i in range(5):
        box(C, "KSS_Buttons__" + str(i), silver, (205, 443, i * 36 - 72), (19, 7, 30), 2)
    legend(C, "KSS_Label", white, lambda a, b: (184 + b, 444, a - 5), "CCGT", 8, 0.22, 0.2)
    legend(C, "KSS_One", red, lambda a, b: (184 + b, 444, a + 15), "1", 9, 0.25, 0.19)
    legend(C, "KSS_Modes", glow, lambda a, b: (85 + b, 440, a), "A S M R", 8, 0.16)
    for i, (z, w, h) in enumerate([(-519, 65, 123), (-365, 84, 108), (-265, 51, 139)]):
        box(C, "Pedal_Arm__" + str(i), carbon, (703, 375, z), (26, 214, 21), 5, (0, 0, -0.18))
        box(C, "Pedal_Aluminium__" + str(i), alloy, (672, 308, z), (15, h, w), 5, (0, 0, -0.26))
        for j in range(8):
            v = (j - 3.5) * h / 9
            box(
                C,
                "Pedal_Grip__" + str(i),
                black,
                (664 + 0.257 * v, 310 + 0.966 * v, z),
                (3, 6, w * 0.79),
                0,
                (0, 0, -0.26),
            )
    for s in (-1, 1):
        box(C, "Dash_Footwell_mat__" + str(s), suede, (440, 181, 366 * s), (575, 12, 437), 4)
        tube(
            C,
            "Dash_Footwell_border__" + str(s),
            white,
            [
                (215, 188, 155 * s),
                (633, 188, 155 * s),
                (657, 188, 179 * s),
                (657, 188, 548 * s),
                (636, 188, 570 * s),
                (215, 188, 570 * s),
            ],
            2.4,
            6,
        )
    # Swept dashboard cap follows the base of the curved windscreen.
    # Return lips close off the void between the vents and the hinge posts.
    shelf = []
    for i in range(-48, 49):
        a = i * pi / 96
        u = sin(a)
        end = 1210 - 567 * (1 - sqrt(1 - 0.992 * u * u)) - 130 * u * u
        shelf.append(
            [
                (414 - 84 * u**4, 655 - 52 * u**4, u * 708),
                (479 - 98 * u**4, 692 - 30 * u**4, u * 717),
                (541 - 104 * u**4, 703 + 10 * u**4, u * 738),
                (end * 0.5 + 280 - 86 * u**4, 706 + 10 * u * u + 23 * u**4, u * 748),
                (end, 713 + 27 * u * u + 35 * u**4, u * 744),
            ]
        )
    grid(C, "Dash_Scuttle", suede, shelf)
    tube(C, "Dash_Scuttle_seal", black, [row[-1] for row in shelf], 7, 7)
    for s in (-1, 1):
        loft(
            "Dash_End_caps__" + str(s),
            carbon,
            [
                (xx, yy, s * zz, d, h)
                for zz, xx, yy, d, h in [
                    (592, 487, 593, 99, 66),
                    (633, 466, 606, 106, 82),
                    (672, 455, 608, 118, 92),
                    (712, 449, 620, 148, 104),
                    (743, 445, 635, 157, 117),
                    (751, 445, 643, 154, 114),
                ]
            ],
            "across",
            0.7,
            24,
        )
        tube(
            C,
            "Dash_Side_seam__" + str(s),
            gun,
            [
                (x, y, s * z)
                for x, y, z in [
                    (362, 616, 635),
                    (339, 622, 672),
                    (300, 631, 712),
                    (290, 639, 743),
                    (292, 641, 751),
                ]
            ],
            2,
            5,
        )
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
                (-538, 961, 562, 17),
                (-541, 1014, 518, 16),
                (-541, 1041, 404, 13),
                (-541, 1043, 276, 12),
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
