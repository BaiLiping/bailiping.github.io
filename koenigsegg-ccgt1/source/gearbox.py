"""LST reconstruction using the gearing in Koenigsegg EP4191093B1, Figs. 3–5.

The axes and packaging are fitted to the CCGT1 study. Tooth counts for the
idler and final reduction, helix and pressure angles, clearances, actuator
routing and casing dimensions are illustrative. See gearbox-notes.md.
"""
from math import sin, cos, tan, atan2, acos, radians, sqrt, hypot, pi, tau, copysign
from collections import defaultdict

# Gearbox stations are measured forward of the differential in real mm.
# Cross-sections are defined in the Y/Z plane, X points toward the engine.
X0 = -1400
axes = {"Input": (307, 0), "Intermediate": (269, -88), "Output": (367, -84)}
# label, station, drive teeth, driven teeth, free gear, side of pack
pairs = [
    ("1A", 213, 30, 48, "Drive", 1),
    ("2A", 195, 20, 59, "Driven", -1),
    ("1B", 174, 34, 42, "Drive", -1),
    ("2B", 155, 32, 45, "Driven", -1),
    ("1C", 130, 39, 38, "Drive", 1),
    ("2C", 101, 46, 31, "Drive", 1),
    ("1D", 73, 26, 39, "Driven", 1),
]
bore = {"Input": 13.5, "Intermediate": 13.0, "Output": 12.5, "Reverse": 8.0}
C = "Pivot_Drivetrain_Chassis"


def gap(a, b):
    return hypot(a[0] - b[0], a[1] - b[1])


def bearing(a, b):
    return atan2(b[1] - a[1], b[0] - a[0])


# A 21-tooth idler touches both reverse wheels, but these never touch
# one another. Solve its axis as an intersection of two pitch circles.
def reverse_center():
    a, b = axes["Input"], axes["Intermediate"]
    d = gap(a, b)
    u = 2.4 * (26 + 21) / 2
    v = 2.4 * (39 + 21) / 2
    t = (d * d + u * u - v * v) / (2 * d)
    h = sqrt(u * u - t * t)
    k = bearing(a, b)
    return (a[0] + t * cos(k) + h * sin(k), a[1] + t * sin(k) - h * cos(k))


axes["Reverse"] = reverse_center()


def wheels(label):
    """Shaft, role, count, transverse module, tooth phase and helix hand."""
    _, station, n, m, *_ = next(p for p in pairs if p[0] == label)
    src, dst = ("Input", "Intermediate") if label.startswith("1") else ("Intermediate", "Output")
    a, b = axes[src], axes[dst]
    if label == "1D":
        k = axes["Reverse"]
        alpha = bearing(a, k)
        beta = bearing(k, b)
        mid = alpha + pi - pi / 21
        end = beta + pi - (pi - 21 * (beta - mid)) / m
        return [
            (src, "Drive", n, 2.4, alpha, 1),
            ("Reverse", "Idler", 21, 2.4, mid, -1),
            (dst, "Driven", m, 2.4, end, 1),
        ]
    module = 2 * gap(a, b) / (n + m)
    alpha = bearing(a, b)
    hand = 1 if label[1] == "B" else -1
    return [
        (src, "Drive", n, module, alpha, hand),
        (dst, "Driven", m, module, alpha + pi - pi / m, -hand),
    ]


def involute(count, module, bevel=False):
    """Polar flank samples measured from the centre of one tooth.

    The tooth thickness is reduced slightly on both flanks for rendering
    backlash. Mesh phase is measured at the middle of the face width.
    """
    pressure = radians(20)
    r = module * count * 0.5
    rb = r * cos(pressure)
    rf = r - 1.25 * module
    ra = r + module * (0.84 if bevel else 0.94)
    half = (pi / 2 - (0.155 if bevel else 0.055)) / count

    def flank(R):
        alpha = acos(min(1, rb / R))
        return half + tan(pressure) - pressure - tan(alpha) + alpha

    start = max(rb, rf + module * 0.22)
    flankpts = [(rf, flank(start) + 0.20 / count)]
    flankpts.extend(
        (q, flank(q)) for q in [start + (ra - start) * f for f in (0, 0.18, 0.4, 0.68, 1)]
    )
    return [(q, -a) for q, a in flankpts] + flankpts[::-1]


def tooth_profile(n, module, phase, hand, x, bevel=False):
    helix = hand * tan(radians(17)) * x / (n * module * 0.5)
    pts = involute(n, module, bevel)
    return [(r, a + phase + helix + j * tau / n) for j in range(n) for r, a in pts]


def bevel_profile(crown, scale):
    # Both pitch cones have a common apex. The back-cone profile is an
    # approximation for visualisation, with clearance at the toe and heel.
    n = 69 if crown else 20
    length = hypot(69, 20)
    phase = -pi / 69 if crown else pi / 2
    for radius, theta in tooth_profile(n, 2, phase, 0, 0, True):
        h = radius - n
        if crown:
            yield scale * (20 - 69 * h / length), scale * (69 + 20 * h / length), theta
        else:
            yield scale * (69 - 20 * h / length), scale * (20 + 69 * h / length), theta


class Rotor:
    """Collect mesh groups around one exact rotation centre.

    All local rotations are identity. Phase lives entirely in the vertices.
    Keep the mesh names unique and avoid the global build's batch suffix so
    the exporter preserves each local origin.
    """

    def __init__(self, shaft, station=0):
        self.shaft = shaft
        self.transverse = shaft == "Differential"
        self.center = (X0, 367, -84) if self.transverse else (X0 + station, *axes[shaft])
        self.parts = defaultdict(lambda: ([], [], []))

    def pt(self, x, r, a):
        if self.transverse:
            return (r * cos(a), r * sin(a), x)
        return (x, r * cos(a), r * sin(a))

    def sheet(self, name, m, rows, cyclic=True, loop=False, smooth=True):
        vs, fs, shading = self.parts[(name, m)]
        k = len(vs)
        l = len(rows)
        n = len(rows[0])
        for row in rows:
            vs.extend(row)
        for i in range(l if loop else l - 1):
            for j in range(n if cyclic else n - 1):
                u = (i + 1) % l
                v = (j + 1) % n
                fs.append((k + i * n + j, k + i * n + v, k + u * n + v, k + u * n + j))
                shading.append(smooth)

    def lathe(self, name, m, profile, n=36, smooth=False):
        self.sheet(
            name,
            m,
            [[self.pt(x, r, j * tau / n) for j in range(n)] for x, r in profile],
            loop=True,
            smooth=smooth,
        )

    def ring(self, name, m, x0, x1, ri, ro, n=32, bevel=0):
        if x1 < x0:
            x1, x0 = x0, x1
        b = bevel
        path = (
            [(x0, ro - b), (x0 + b, ro), (x1 - b, ro), (x1, ro - b)] if b else [(x0, ro), (x1, ro)]
        )
        self.lathe(name, m, path + [(x1, ri), (x0, ri)], n)

    def sector(self, name, m, x0, x1, ri, ro, a, w, n=3):
        if x1 < x0:
            x1, x0 = x0, x1
        rows = []
        for i in range(n + 1):
            t = a + w * (i / n - 0.5)
            rows.append([self.pt(x, r, t) for x, r in [(x0, ro), (x1, ro), (x1, ri), (x0, ri)]])
        self.sheet(name, m, rows, smooth=False)
        vs, fs, sh = self.parts[(name, m)]
        k = len(vs)
        fs.extend([tuple(range(k - 4 * n - 4, k - 4 * n)), tuple(reversed(range(k - 4, k)))])
        sh.extend([False, False])

    def pin(self, name, m, x0, x1, rc, a, r, n=10):
        if x1 < x0:
            x1, x0 = x0, x1

        def row(x, rad):
            offset = self.pt(0, rc, a)
            return [
                tuple(o + v for o, v in zip(offset, self.pt(x, rad, a + i * tau / n)))
                for i in range(n)
            ]

        self.sheet(name, m, [row(x0, 0.015), row(x0, r), row(x1, r), row(x1, 0.015)], smooth=False)

    def finish(self):
        for (name, m), (vs, fs, smooth) in self.parts.items():
            obj = mesh(C, "LST_" + name, m, vs, fs)
            obj.location = v(self.center)
            obj.data.polygons.foreach_set("use_smooth", smooth)


def wheel(rotor, label, role, n, mod, phase, hand, free):
    p = label + "_" + role + "_"
    radius = n * mod * 0.5
    rim = radius - 1.25 * mod
    hole = bore[rotor.shaft] + (2.2 if free or role == "Idler" else 0.04)
    # A true annular gear, preserving the bore and the two machined faces.
    rows = []
    for x in (-6, -2, 2, 6):
        pts = tooth_profile(n, mod, phase, hand, x)
        if x == -6:
            rows.append([rotor.pt(x, hole, a) for r, a in pts])
        rows.append([rotor.pt(x, r, a) for r, a in pts])
        if x == 6:
            rows.append([rotor.pt(x, hole, a) for r, a in pts])
    rotor.sheet(
        p + "Helical_" + str(n) + "T",
        alloy if role == "Drive" else steel,
        rows,
        loop=True,
        smooth=False,
    )
    # Dark relief and a bright machined land between the bore and roots.
    for s in (-1, 1):
        a, b = hole + 1.5, rim - 1.65
        if b > a + 1.5:
            rotor.ring(p + "Ground_web", gun, s * 6, s * 6.28, a, b, 40)
            rotor.ring(p + "Bright_land", satin, s * 6.27, s * 6.52, b - 0.95, b, 40)
        if b > a + 10:
            for j in range(6):
                angle = phase + tau * j / 6
                rotor.pin(
                    p + "Balance_bores",
                    black,
                    s * 6.28,
                    s * 6.42,
                    (a + b) * 0.5,
                    angle,
                    min(3.2, (b - a) * 0.16),
                )
    if free or role == "Idler":
        rotor.ring(p + "Needle_race", bronze, -6.45, 6.45, hole - 2.04, hole - 0.04, 28, 0.26)


def clutch(rotor, label, role, side, station):
    # EP4027032A1, figs 2/3: windowed basket mounted on the free gear, with
    # the alternating steel discs connected to a separate hub on the shaft.
    prefix = label + "_" + role + "_"
    hubname = rotor.shaft + "_" + label + "_"
    R = {"1A": 33, "1B": 37, "1C": 37, "1D": 36, "2A": 38, "2B": 38, "2C": 38}[label]
    r = bore[rotor.shaft]
    x = lambda q: q * side
    rotor.ring(prefix + "Clutch_basket", alloy, x(6.7), x(8.1), r + 4.4, R, 36, 0.25)
    rotor.ring(prefix + "Basket_neck", alloy, x(6.1), x(6.7), r + 5.5, R - 6, 32)
    rotor.ring(prefix + "Retainer", steel, x(18.9), x(20.3), R - 2.2, R, 36, 0.28)
    for k in range(12):
        rotor.sector(prefix + "Basket_fingers", steel, x(8), x(19), R - 2.0, R, tau * k / 12, 0.267)
    rotor.ring(hubname + "Clutch_hub", gun, x(8.15), x(20.65), r + 0.12, r + 4, 32, 0.4)
    for j in range(4):
        t = 8.37 + j * 2.35
        rotor.ring(prefix + "Friction_plates", bronze, x(t), x(t + 0.99), r + 4.6, R - 1.85, 32)
        rotor.ring(
            hubname + "Separator_plates", satin, x(t + 1.13), x(t + 2.18), r + 3.9, R - 2.6, 32
        )
    rotor.ring(hubname + "Pressure_piston", steel, x(17.91), x(20.55), r + 3.7, R - 3.1, 40, 0.44)
    rotor.ring(hubname + "Seal", black, x(20.54), x(20.78), R - 6.0, R - 4.8, 40)
    for j in range(10):
        rotor.pin(hubname + "Oil_ports", black, x(20.54), x(20.72), R - 8.6, j * tau / 10, 1.35, 8)


def gearset():
    for label, station, n, m, free, side in pairs:
        for shaft, role, count, mod, phase, hand in wheels(label):
            r = Rotor(shaft, station)
            wheel(r, label, role, count, mod, phase, hand, role == free)
            if role == free:
                clutch(r, label, role, side, station)
            r.finish()
    for shaft, start, end, seats in [
        ("Input", 56, 262, (57, 228)),
        ("Intermediate", 54, 239, (55, 226)),
        ("Output", 66, 236, (80, 222)),
        ("Reverse", 57, 94, (59, 85)),
    ]:
        r = Rotor(shaft)
        p = shaft + "_"
        rad = bore[shaft]
        r.ring(p + "Hollow_shaft", gun, start, end, rad * 0.48, rad, 32, 0.65)
        if shaft == "Input":
            # Engine hub pilot: 23 mm bore radius, 27 mm available engagement.
            r.ring(p + "Pilot", steel, 235.6, 262, rad + 0.04, 20, 36, 0.55)
            for i in range(18):
                r.sector(p + "Spline", satin, 236, 260, 19.7, 21.8, tau * i / 18, 0.155, 1)
        for x in seats:
            if shaft == "Input" and x > 210:
                continue
            r.ring("Bearing_" + shaft + "_Inner", satin, x, x + 7, rad + 0.22, rad + 2.1, 28, 0.21)
            r.ring("Bearing_" + shaft + "_Outer", steel, x, x + 7, rad + 6.6, rad + 8.8, 28, 0.29)
            for j in range(12):
                r.pin(
                    "Bearing_" + shaft + "_Rollers",
                    alloy,
                    x + 0.31,
                    x + 6.69,
                    rad + 4.35,
                    j * tau / 12,
                    2.13,
                    8,
                )
        r.finish()


def differential():
    for crown in (False, True):
        rotor = Rotor("Differential" if crown else "Output")
        name = "Differential_Crown_69T" if crown else "Final_Pinion_20T"
        rows = []
        for factor in (0.812, 1.0):
            pts = list(bevel_profile(crown, factor))
            inner = 56 if crown else 12.7
            outer = 65 if crown else 14.85
            # The crown is inside the converging tooth cones, and the pinion
            # opens in the opposite direction. Both terminate below the roots.
            if factor < 1:
                if crown:
                    rows.append([rotor.pt(24, 52.8, a) for x, r, a in pts])
                else:
                    rows.append([rotor.pt(56, inner, a) for x, r, a in pts])
            rows.append([rotor.pt(x, r, a) for x, r, a in pts])
            if factor == 1:
                if crown:
                    rows.append([rotor.pt(26, outer, a) for x, r, a in pts])
                else:
                    rows.append([rotor.pt(73, outer, a) for x, r, a in pts])
        if not crown:
            rows.append([rotor.pt(73, 12.6, a) for x, r, a in pts])
        rotor.sheet(name, alloy, rows, loop=True, smooth=False)
        rotor.finish()
    # Along Z, the bevel apex sits 84 mm to the left of the centreline.
    r = Rotor("Differential")
    p = "Differential_"
    r.ring(p + "Crown_web", steel, 26, 32, 31, 65, 56, 1.4)
    r.ring(p + "Crown_shoulder", gun, 24, 27, 42, 55, 48, 0.66)
    for j in range(12):
        r.pin(p + "Crown_bolts", satin, 20, 26, 44, j * tau / 12, 3.8, 6)
    r.lathe(
        p + "Carrier",
        alloy,
        [
            (30, 19),
            (30, 39),
            (33, 46),
            (39, 46),
            (48, 41),
            (107, 41),
            (122, 38),
            (137, 27),
            (137, 19),
        ],
        48,
    )
    for k in range(10):
        r.sector(p + "Ribs", steel, 47, 114, 40, 44, k * tau / 10, 0.16, 2)
    for s in (-1, 1):
        r.ring(p + "Output_stub", gun, 84 + s * 44, 84 + s * 135, 18.3, 25.5, 32, 1.2)
        r.ring(p + "CV_socket", alloy, 84 + s * 124, 84 + s * 136, 25.5, 46, 40, 1.3)
        for k in range(6):
            r.pin(
                p + "Flange_hardware", steel, 84 + s * 130, 84 + s * 136.5, 38, k * pi / 3, 4.7, 6
            )
    r.finish()


def build():
    global mesh, v, alloy, steel, gun, bronze, black, satin, cast, seal, oil
    from kit import mesh, v, mat

    alloy = mat("LST polished gear steel", "#a5b1bd", 0.76, 0.25)
    steel = mat("LST honed steel", "#778597", 0.79, 0.275)
    gun = mat("LST nitrided steel", "#435365", 0.76, 0.29)
    bronze = mat("LST sintered friction facing", "#c78747", 0.55, 0.37)
    satin = mat("LST machined land", "#dae2eb", 0.81, 0.20)
    black = mat("LST dark oxide", "#20252e", 0.55, 0.39)
    cast = mat("LST cast aluminum charcoal", "#343944", 0.54, 0.29)
    seal = mat("LST Viton seals", "#121419", 0.05, 0.51)
    oil = mat("LST valve lacquer", "#674638", 0.52, 0.38)
    gearset()
    differential()
    housing()


def housing():
    """Ribbed magnesium-coloured shell, split faces and hydraulic hardware.

    This follows the broad factory Jesko shape with two transverse parting
    flanges. The exact pockets and machining references are not published.
    """
    from kit import box, cyl, mat, torus
    gold = mat("LST yellow zinc hardware", "#b89454", 0.66, 0.35)

    def shell(x, a, offset=0):
        def power(q):
            return copysign(abs(q) ** 0.54, q)

        def blend(lo, hi):
            return max(0, min(1, (x - lo) / (hi - lo)))

        # Rear control block, differential shoulders, the raised upper
        # gear barrel, and a circular transition at the motor flange.
        A = blend(-94, -48)
        B = blend(0, 66)
        D = blend(228, 265)
        cy = 354 - 20 * A - 11 * B
        cz = -9 - 6 * A - 21 * B
        ry = 96 + 35 * A + 14 * B
        rz = 104 + 10 * A + 29 * B
        y = cy + (ry + offset) * power(cos(a))
        z = cz + (rz + offset) * power(sin(a))
        return (
            X0 + x,
            y * (1 - D) + (307 + (150 + offset) * cos(a)) * D,
            z * (1 - D) + (150 + offset) * sin(a) * D,
        )

    stations = [
        -96,
        -92,
        -76,
        -61,
        -44,
        -16,
        0,
        19,
        40,
        58,
        66,
        79,
        94,
        116,
        138,
        157,
        179,
        201,
        220,
        228,
        237,
        246,
        254,
        265,
        272,
    ]
    step = tau / 56
    shellmesh = Rotor("Input")
    shellmesh.center = (0, 0, 0)

    # Continuous wall with two clear windows to the axle bearings.
    def face(name, material, rows, cyclic=False, loop=False, smooth=True):
        shellmesh.sheet("Case_" + name, material, rows, cyclic, loop, smooth)

    def ring(x, t=0):
        return [shell(x, step * j, t) for j in range(56)]

    for off in (0, -5.5):
        for j, k in [(0, 9), (19, 37), (47, 56)]:
            face(
                "Wall", cast, [[shell(x, i * step, off) for i in range(j, k + 1)] for x in stations]
            )
        for h in (9, 37):
            for xs in (stations[:4], stations[9:]):
                face(
                    "Wall", cast, [[shell(x, i * step, off) for i in range(h, h + 11)] for x in xs]
                )
            side = 1 if h == 9 else -1
            arc = stations[3:10]
            loop = [shell(x, h * step, off) for x in arc[:-1]]
            loop += [shell(arc[-1], i * step, off) for i in range(h, h + 10)]
            loop += [shell(x, (h + 10) * step, off) for x in arc[::-1][:-1]]
            loop += [shell(arc[0], i * step, off) for i in range(h + 10, h, -1)]

            def shoulder(pt, t):
                x, y, z = pt
                a = atan2(y - 367, x - X0)
                final = side * (117 + off)
                return (
                    x * (1 - t) + (X0 + 49 * cos(a)) * t,
                    y * (1 - t) + (367 + 49 * sin(a)) * t,
                    z * (1 - t) + final * t,
                )

            face(
                "Bearing_fillet",
                cast,
                [[shoulder(pt, t) for pt in loop] for t in (0, 0.25, 0.5, 0.75, 1)],
                True,
            )
    # Two radial bosses are deliberately asymmetric, as in the top view.
    for s in (-1, 1):
        obj = Rotor("Differential")
        obj.center = (X0, 367, 0)

        def flange(label, m, profile):
            obj.lathe("Case_" + label, m, [(s * z, r) for z, r in profile], 48)

        flange(
            "Output_flange",
            steel,
            [
                (106, 47),
                (111, 63),
                (114, 67),
                (116, 71),
                (125, 73),
                (132, 69),
                (134, 54),
                (127, 48),
                (114, 48),
                (104, 32),
                (89, 31),
            ],
        )
        flange(
            "Bearing_insert",
            gun,
            [(115, 49), (137, 49), (139, 55), (145, 55), (145, 50), (140, 48)],
        )
        flange("Output_seal", seal, [(112, 26.8), (122, 26.8), (123, 43), (119, 44), (112, 40)])
        # Opposite end cover with triangular stiffening ribs.
        if s == 1:
            flange(
                "Differential_cover",
                alloy,
                [
                    (121, 72),
                    (126, 85),
                    (142, 86),
                    (147, 82),
                    (149, 63),
                    (153, 58),
                    (154, 52),
                    (145, 49),
                    (140, 68),
                ],
            )
            for j in range(16):
                a = j * tau / 16
                obj.sector("Case_Cover_spokes", satin, 144, 153, 56, 81, a, 0.038, 1)
        for j in range(12):
            a = tau * j / 12
            rad = 78 if s > 0 else 62
            z = 149 if s > 0 else 134
            obj.pin("Case_Output_bosses", alloy, s * (z - 21), s * z, rad, a, 7, 10)
            obj.pin("Case_Output_screws", gold, s * z, s * (z + 5), rad, a, 5, 10)
            obj.pin("Case_Output_socket", gun, s * (z + 5), s * (z + 5.2), rad, a, 3, 6)
        obj.finish()
    face(
        "Back_wall",
        cast,
        [
            ring(-96),
            [(X0 - 98, 354 + (y - 354) * 0.5, z * 0.5) for x, y, z in ring(-96)],
            [(X0 - 98, 354 + (y - 354) * 0.001, z * 0.001) for x, y, z in ring(-96)],
        ],
        True,
    )
    for dx in (86, 164, 258):
        # Raised mating lips with a narrow elastomer seam between halves.
        face(
            "Split_flange",
            cast,
            [
                ring(dx + t, r)
                for t, r in [(-8, -2), (-6, 4), (-5, 9), (-4, 10), (4, 10), (5, 9), (6, 4), (8, -2)]
            ],
            True,
        )
        face("Joint_gasket", gun, [ring(dx + t, 10.1) for t in (-0.68, 0.68)], True)
        for j in range(14):
            angle = step * (4 * j)
            x, y, z = shell(dx, angle, 9)
            sign = 1 if dx == 86 else -1
            cyl(C, "LST_Case_Bolt_boss__", cast, (x - 13, y, z), (x + 13, y, z), 7.4, 12)
            cyl(
                C,
                "LST_Case_Flange_bolt__",
                gold,
                (x + 13 * sign, y, z),
                (x + 18 * sign, y, z),
                5.65,
                10,
            )
            cyl(
                C,
                "LST_Case_Internal_hex__",
                gun,
                (x + 18 * sign, y, z),
                (x + 18.2 * sign, y, z),
                3.2,
                6,
            )
    for i in range(14):
        a = step * (4 * i)
        xs = [x for x in stations if x >= 58 or i not in (2, 3, 4, 5, 9, 10, 11, 12)]
        face(
            "Gusset",
            cast,
            [
                [
                    shell(x, a + t, d)
                    for t, d in [
                        (-0.041, -1),
                        (-0.029, 3),
                        (-0.012, 8),
                        (0.012, 8),
                        (0.029, 3),
                        (0.041, -1),
                    ]
                ]
                for x in xs
            ],
        )
    # Pilot clearance and the machined face align with the engine hub.
    face(
        "Bellhousing",
        alloy,
        [ring(271, -5), ring(272, 3), ring(275, 5), ring(275, -8), ring(273, -13), ring(270, -15)],
        True,
    )

    def annulus(label, m, profile):
        r = Rotor("Input")
        r.lathe("Case_" + label, m, profile, 64)
        r.finish()

    annulus(
        "Front_web",
        cast,
        [(244, 56), (244, 147), (252, 147), (254, 137), (252, 65), (259, 62), (259, 56)],
    )
    annulus("Input_seal", gun, [(240, 52), (258, 52), (263, 57), (263, 62), (242, 63)])
    for i in range(14):
        a = tau * i / 14
        cyl(
            C,
            "LST_Case_Bell_ribs__",
            alloy,
            (X0 + 255, 307 + 60 * cos(a), 60 * sin(a)),
            (X0 + 267, 307 + 144 * cos(a + 0.12), 144 * sin(a + 0.12)),
            4.9,
            8,
        )
        cyl(
            C,
            "LST_Case_Clamp_boss__",
            cast,
            (X0 + 254, 307 + 149 * cos(a), 149 * sin(a)),
            (X0 + 275, 307 + 149 * cos(a), 149 * sin(a)),
            8.7,
            10,
        )
        cyl(
            C,
            "LST_Case_Bolt_hole__",
            black,
            (X0 + 275, 307 + 149 * cos(a), 149 * sin(a)),
            (X0 + 275.3, 307 + 149 * cos(a), 149 * sin(a)),
            5,
            10,
        )
    # Rear-facing hydraulic valve cartridges in two banks. The count and
    # orientation are estimated from Koenigsegg's Jesko presentation model.
    for y in (297, 402):
        for z in (-88, -44, 0, 44, 88):
            for name, m, a, b, r in [
                ("Valve_socket", cast, -77, -102, 19),
                ("O_ring", seal, -102, -106, 16),
                ("Spool_band", satin, -106, -110, 16),
                ("Solenoid", alloy, -110, -153, 16.3),
                ("Valve_cap", gun, -153, -157, 15.2),
                ("Valve_plug", black, -157, -177, 12.4),
            ]:
                cyl(C, "LST_Case_" + name + "__", m, (X0 + a, y, z), (X0 + b, y, z), r, 16)
            box(C, "LST_Case_Latch__", black, (X0 - 137, y - 15, z), (20, 13, 16), 1.3)
            box(C, "LST_Case_Pin_socket__", seal, (X0 - 147, y - 16, z), (3, 7, 11))
            for s in (-1, 1):
                cyl(
                    C,
                    "LST_Case_Connector_pin__",
                    bronze,
                    (X0 - 149, y - 16, z + s * 3),
                    (X0 - 152, y - 16, z + s * 3),
                    1.2,
                    7,
                )
    box(C, "LST_Case_Filter_pan", gun, (X0 + 142, 172, -27), (193, 18, 142), 7)
    box(C, "LST_Case_Sump_plate", steel, (X0 + 142, 183, -27), (213, 8, 157), 3)
    for z in (-96, 42):
        for x in (43, 83, 123, 163, 203, 241):
            cyl(C, "LST_Case_Sump_bolts__", black, (X0 + x, 176, z), (X0 + x, 185, z), 5, 6)
    # Secondary flutes on each rear cartridge, terminal latch and a
    # ring of exposed machined metal between coil sleeve and plug.
    clips = mat("LST connector safety clip", "#b74419", 0.25, 0.36)
    for z in (-88, -44, 0, 44, 88):
        for y in (297, 402):
            for j in range(7):
                a = tau * j / 7
                dy, dz = 11.4 * cos(a), 11.4 * sin(a)
                cyl(
                    C,
                    "LST_Case_Plug_flutes__",
                    black,
                    (X0 - 173, y + dy, z + dz),
                    (X0 - 156, y + dy, z + dz),
                    2.6,
                    6,
                )
            torus(C, "LST_Case_Sleeve__", satin, (X0 - 153, y, z), 15.3, 1.26, "x", 22, 6)
            box(C, "LST_Case_CPA__", clips, (X0 - 142, y - 21.7, z), (5, 1.7, 11))
            cyl(C, "LST_Case_Valve_hex__", steel, (X0 - 110, y, z), (X0 - 101, y, z), 17.9, 6)
        cyl(C, "LST_Case_Sensor_hex__", satin, (X0 - 119, 347, z), (X0 - 97, 347, z), 14, 6)
        cyl(
            C, "LST_Case_Pressure_socket__", black, (X0 - 137, 347, z), (X0 - 119, 347, z), 11.4, 16
        )
        cyl(C, "LST_Case_Socket_inlay__", seal, (X0 - 137.5, 347, z), (X0 - 137, 347, z), 8.4, 14)
        for t in (-3, 3):
            cyl(
                C,
                "LST_Case_Socket_contact__",
                gold,
                (X0 - 138.6, 347, z + t),
                (X0 - 137, 347, z + t),
                0.89,
                6,
            )
    # Raised galleries run between the actuator manifold and split casting.
    for i in (-3, -2, -1, 0, 1, 2, 3):
        a = i * 0.138
        xs = [-90, -80, -55, -38, -18, 0, 24, 46, 74, 108, 143]
        face(
            "Gallery",
            cast,
            [
                [
                    shell(x, a + angle, h)
                    for angle, h in [
                        (-0.041, -1),
                        (-0.035, 3),
                        (-0.021, 5),
                        (0, 6),
                        (0.021, 5),
                        (0.035, 3),
                        (0.041, -1),
                    ]
                ]
                for x in xs
            ],
        )
    for dx, a in [(17, -0.35), (55, 0.35), (81, -0.24), (129, 0.21), (203, 0.3)]:
        x, y, z = shell(dx, a, 2)
        cyl(C, "LST_Case_Oil_boss__", cast, (x, y - 8, z), (x, y + 8, z), 9.2, 20)
        cyl(C, "LST_Case_Oil_plug__", gun, (x, y + 8, z), (x, y + 11, z), 7.3, 6)
        cyl(C, "LST_Case_Oil_port__", black, (x, y + 11, z), (x, y + 11.2, z), 4, 6)
    shellmesh.finish()
