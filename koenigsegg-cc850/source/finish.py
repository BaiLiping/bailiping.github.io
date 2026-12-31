"""CC850 air paths, rear lamps, active deck hardware and exhaust detailing."""
from joins import *

ink = mat("Duct lining", "#080b0f", 0.085, 0.5)
carbonLip = mat("Carbon_twill_valance", "#191e25", 0.44, 0.285)
weave = mat("Carbon_twill_fence", "#1d2228", 0.36, 0.32)
frame = mat("Milled graphite", "#454854", 0.66, 0.25)
screen = mat("Screen edge", "#30353c", 0.39, 0.33)
darkMetal = mat("Black ceramic", "#13171c", 0.52, 0.23)
bright = mat("Bright nickel", "#a8afb4", 0.81, 0.22)
vent = mat("Hardened foil", "#383f43", 0.49, 0.355)


def honey(p, n, m, point, rx, ry, r, inside):
    # Outer and inner hexagonal sleeves surround a real opening.
    vv = []
    ff = []
    for j in range(-ry, ry + 1):
        for i in range(-rx, rx + 1):
            u, v = r * sqrt(3) * (i + 0.5 * (j % 2)), 1.5 * r * j
            if not inside(u, v):
                continue
            base = len(vv)
            for radius, depth in [(r, 0.1), (0.792 * r, 0.44), (0.785 * r, -2.16)]:
                vv.extend(
                    point(
                        u + radius * sin(k * pi / 3),
                        v + radius * cos(k * pi / 3),
                        depth,
                    )
                    for k in range(6)
                )
            for k in range(12):
                a = base + k
                b = a - 5 if k % 6 == 5 else a + 1
                ff.append((a, b, b + 6, a + 6))
    mesh(p, n, m, vv, ff)


def inlet(s):
    # Angle of the intercooler and grille follows the cone of the side duct.
    def face(u, v, d):
        return -753 - 0.35 * v + 0.13 * u + d, 432 + v, s * (849 + u)

    honey(
        B,
        "Intake_Stone_Guard",
        screen,
        face,
        10,
        16,
        5.75,
        lambda u, v: (u / 73) ** 2 + (v / 132) ** 2 < 0.97,
    )
    line(
        B,
        "Intake_Stone_Guard_Bead",
        carbonLip,
        lambda a: face(73 * cos(a), 132 * sin(a), 0.8),
        vals(0, tau, 72),
        2.6,
    )
    for h in range(-2, 3):
        v = h * 44
        length = 73 * sqrt(1 - (v / 131) ** 2)
        line(
            B,
            "Intake_Retainer__",
            darkMetal,
            lambda u: face(u, v, 1.9),
            [-length, length],
            1.3,
        )
    # Closing panels behind the wheels prevent a view through to the other side.
    for suffix, x, r, direction in [("Front", XF, 350, 1)]:

        def arch(q, t):
            a = lerp(-0.6, 0.41, q)
            return (
                x + direction * ((r + 18) * cos(a) + 31 * ease((0.63 - q) / 0.45)),
                r + (r + 16) * sin(a),
                s * lerp(955, 635, t),
            )

        patch(B, suffix + "_Arch_Liner", ink, arch, vals(0, 1, 39), vals(0, 1, 9))
        x0 = x + direction * (r + 18)
        end = x + direction * (r + 82)
        grid(
            B,
            suffix + "_Wheelhouse_Flap",
            carbonLip,
            [
                [
                    (x0, 142, s * z),
                    (x0, 367, s * z),
                    (end, 435, s * z),
                    (end, 151, s * z),
                ]
                for z in (630, 740, 816, 866)
            ],
        )
    for x, dx in [(-976, 1), (893, -1)]:
        # Satin inner sill end, screw heads and return under the painted lip.
        box(B, "Sill_End__", ink, (x, 172, 846 * s), (36, 116, 153), 11)
        box(B, "Sill_Floor__", weave, (x + dx * 45, 120, 839 * s), (144, 22, 221), 7)
        for z in [831, 920]:
            cyl(
                B,
                "Sill_Captive_Screw__",
                bright,
                (x, 168, z * s),
                (x - dx * 20, 168, z * s),
                4.1,
                8,
            )


def returns(s, quarter):
    # Roll the painted edge into an uninterrupted inner perimeter. The backing
    # follows the bumper section, so the gap cannot open up at the transition.
    samples = vals(0, 1, 63)

    def flange(t):
        x, y, z = quarter(1, t)
        return [
            (x + dx, y, z - s * dz)
            for dx, dz in ((0, 0), (2, 0.6), (3.1, 2.4), (3.2, 6), (2.8, 14), (0, 23))
        ]

    grid(B, "Rear_Arch_Fillet", paint, [flange(t) for t in samples], s < 0)

    def liner(t, k):
        x, y, z = flange(t)[-1]
        return x + 6 * sin(pi * k) - 19 * k * k, y, lerp(z, s * 630, k)

    patch(B, "Rear_Arch_Liner", ink, liner, samples, vals(0, 1, 14), s < 0)
    line(B, "Rear_Arch_Gasket", carbonLip, lambda t: liner(t, 0.006), samples, 3.8)
    for k in (0.24, 0.58, 0.82):
        line(B, "Rear_Liner_Bead__", weave, lambda t: liner(t, k), samples, 2.9)
    for t in (0.15, 0.38, 0.65, 0.90):
        q = Vector(liner(t, 0.098))
        cyl(B, "Rear_Liner_Clip__", frame, q, q + Vector((3, 0, 0)), 5, 16)
    grid(
        B,
        "Rear_Arch_End",
        ink,
        [
            [
                liner(1, k),
                Vector(liner(1, k)) + Vector((-30, -21, -s * 8)),
                (-1846, 141, lerp(845, 618, k) * s),
            ]
            for k in vals(0, 1, 24)
        ],
    )
    # Under the return a dark transverse splash panel closes the wheelhouse.
    grid(
        B,
        "Rear_Arch_Shield",
        ink,
        [
            [
                liner(t, 0.99),
                (-1905, lerp(512, 121, t), s * 608),
                (-1988, lerp(503, 124, t), s * 622),
            ]
            for t in samples
        ],
    )
    # End faces on the two open moulded sill rails, including the body-colour
    # outer return and the darker backing between rail and liner.
    for x, dx in [(-1000, 1), (920, -1)]:

        def section(a, delta):
            z = 939 + 52 * ease((-x - 222) / 716) + 45 * ease((x - 393) / 425)
            return (
                x + dx * delta,
                135
                + 31 * copysign(abs(sin(a)) ** 0.61, sin(a))
                + 15 * bell((x + 627) / 179) * max(0, sin(a)),
                s * (z - 104 + 104 * copysign(abs(cos(a)) ** 0.65, cos(a))),
            )

        points = [section(a, 0) for a in vals(0, tau, 22)[:-1]]
        mesh(B, "Sill_End_Cap__", edge, points, [tuple(range(22))])
        tube(B, "Sill_End_Bead__", weave, points, 1.9, 8, True)
        ytop = 260 if x > 0 else 300

        def close(q, t):
            z = lerp(686, 939 if x > 0 else 973, q)
            return x + dx * (2 + 5 * t + 6 * q), lerp(146, ytop, t), s * (z + t * 8)

        patch(B, "Sill_Closure__", ink, close, vals(0, 1, 10), vals(0, 1, 7))
        for t in [0.37, 0.76]:
            line(
                B, "Sill_Rib__", weave, lambda q: close(q, t), vals(0.0, 0.99, 20), 1.9
            )

    # Match the lower splash guard to the actual tyre arc. The return folds
    # towards the diffuser floor instead of ending in an open, single sheet.
    def lower_rear(y, z):
        radius = 383.5
        inside = XR - sqrt(max(0, radius**2 - (y - RR) ** 2))
        return inside, y, s * z

    for y, z in ((150, 945), (224, 968)):
        a = lower_rear(y, z)
        cyl(
            B,
            "Rear_Lower_Clip__",
            frame,
            a,
            Vector(a) + Vector((0.5, 0, s * 2)),
            3.2,
            12,
        )

    def tuck(y, t):
        x, _, _ = lower_rear(y, 0)
        back = -1766 - 62 * ease((185 - y) / 69)
        z = 944 + 16 * ease((y - 124) / 95)
        return lerp(x, back, t), y, s * (z - 10 * t - 38 * t * t)

    patch(
        B, "Rear_Arch_Splash_Guard", ink, tuck, vals(116, 268, 31), vals(0, 1, 7), s < 0
    )
    grid(
        B,
        "Rear_Lower_Closeout",
        ink,
        [
            [tuck(y, 0), lower_rear(y, 747), lower_rear(y, 618)]
            for y in vals(116, 268, 28)
        ],
    )
    grid(
        B,
        "Rear_Valance_Heel",
        ink,
        [
            [tuck(y, 1), (-1822, y, s * 805), (-1896, y, s * 696)]
            for y in vals(116, 224, 28)
        ],
    )
    # Bridge the back face at the forward end of the sill and the front tub.
    for sign in (-1, 1):
        cx = XF

        def wheel_arc(y):
            return cx + sign * sqrt(375**2 - (y - RF) ** 2)

        def wing(y, t):
            x = wheel_arc(y)
            end = 1679 if sign > 0 else 919
            return lerp(x, end, t), y, s * (950 - 19 * t - 5 * t * t)

        patch(
            B,
            "Front_Arch_Lower_Return",
            ink,
            wing,
            vals(115, 284, 24),
            vals(0, 1, 8),
            s > 0,
        )
        grid(
            B,
            "Front_Tub_Skirt",
            ink,
            [[wing(y, 0), (wheel_arc(y), y, s * 617)] for y in vals(115, 284, 28)],
        )
    grid(
        B,
        "Rear_Front_Shield",
        ink,
        [
            [(-1000, y, s * 953), (-1054, y, s * 948), (-1057, y, s * 640)]
            for y in (119, 165, 204, 238)
        ],
    )
    grid(
        B,
        "Sill_Front_Skirt",
        ink,
        [
            [(885, y, s * 951), (941, y, s * 968), (961, y, s * 665)]
            for y in (113, 135, 155, 183)
        ],
    )


def rear_lights(s):
    glass = mat("Lamp_Lens_Tail", "#7e3036", 0.24, 0.088, 0.16)
    glint = mat("Ruby light well", "#ac1126", 0.32, 0.19, 1, 0.28)
    for i in range(3):
        zc, yc = 615 + i * 112, 717 + i * 4

        def lens(u, t, d):
            z = zc + u
            y = yc + t
            x = interp(
                [
                    (455, -1971),
                    (526, -1949),
                    (617, -1920),
                    (730, -1877),
                    (843, -1830),
                    (893, -1810),
                    (923, -1794),
                ],
                z,
            )
            return x + 0.815 * (y - 721) - d, y, s * z

        def contour(k, d):
            return [lens(u * k, v * k, d) for u, v in loop2(0, 0, 50, 42, 0.61, 64)]

        skin(
            B,
            "Taillamp_Clear_Cover__",
            glass,
            [contour(k, 26.8 - 4 * k**4) for k in vals(0.002, 0.99, 14)],
        )
        tube(B, "Taillamp_Polished_Return__", frame, contour(1, 21.2), 0.92, 7, True)
        tube(B, "Taillamp_Red_Bezel__", glint, contour(0.756, 18.3), 0.725, 7, True)
        for angle in vals(0, tau, 44)[:-1]:
            a = copysign(abs(cos(angle)) ** 0.61, cos(angle))
            b = copysign(abs(sin(angle)) ** 0.61, sin(angle))
            tube(
                B,
                "Taillamp_Prismatic_Edge__",
                glint,
                [lens(47.7 * a, 39.4 * b, 19), lens(50.5 * a, 42.4 * b, 15)],
                0.56,
                6,
            )
        for j in range(-4, 5):
            line(
                B,
                "Taillamp_Embedded_Rib__",
                frame,
                lambda z: lens(z, j * 3, 14),
                [-15, 15],
                0.29,
            )
        for u, t in [(-32, 14), (32, -14)]:
            pos = Vector(lens(u, t, 18))
            cyl(
                B, "Taillamp_Boss__", darkMetal, pos, pos + Vector((-1, 0, 0)), 2.55, 14
            )
            cyl(
                B,
                "Taillamp_Torx__",
                bright,
                pos + Vector((-1, 0, 0)),
                pos + Vector((-2, 0, 0)),
                1.52,
                6,
            )


def diffuser(s, bumper, quarter):
    """Two rolled carbon tunnels integrated into the lip around the central tip."""
    grid(
        B,
        "Rear_Valance_Return",
        paint,
        [
            [
                quarter(u, 1),
                Vector(quarter(u, 1)) + Vector((4, -3, -s * 6)),
                Vector(quarter(u, 1)) + Vector((18, 1, -s * 29)),
                Vector(quarter(u, 1)) + Vector((25, 19, -s * 108)),
            ]
            for u in vals(0, 1, 56)
        ],
        s < 0,
    )
    # Constant thickness along the rounded cutout all the way to the wheel.
    grid(
        B,
        "Diffuser_Gasket",
        ink,
        [
            [
                Vector(bumper(u, 1)) + Vector((a, b, s * c))
                for a, b, c in [
                    (0, 0.3, 0),
                    (2, -5, -1),
                    (15, -11, -4),
                    (58, -23, -10),
                    (118, -35, -16),
                ]
            ]
            for u in vals(0, 1, 100)
        ],
        s < 0,
    )

    def bezel(u, v, d):
        y = 321 + v - 72 * ease((u - 522) / 168)
        return -2046 + 58 * (u / 720) ** 2 - d, y, s * u

    honey(
        B,
        "Diffuser_Hex_Grid",
        screen,
        lambda u, v, d: bezel(408 + u, v, d),
        31,
        4,
        5.34,
        lambda u, v: abs(u) < 259 and abs(v) < 27,
    )
    patch(
        B,
        "Diffuser_Mesh_Return",
        ink,
        lambda u, v: bezel(u, v, -10),
        vals(127, 711, 53),
        [-36, 33],
        s < 0,
    )
    line(
        B,
        "Diffuser_Body_Roll",
        paint,
        lambda u: Vector(bumper(u, 0.97)) + Vector((-1.4, 0, 0)),
        vals(0.0, 0.97, 86),
        3.7,
    )

    def bow(u, t, d):
        width = 139 + u * 544
        top = (
            302
            - 69 * ease((u - 0.71) / 0.29)
            + 6 * sin(pi * u)
            - 10 * ease((0.13 - u) / 0.12)
        )
        q = -2106 + 46 * u * u
        return (
            lerp(q, -1781, t),
            top - 103 * t + 14 * sin(pi * t) + d,
            s * (width - 11 * t),
        )

    patch(
        B,
        "Diffuser_Rolled_Tray",
        carbonLip,
        lambda u, t: bow(u, t, 0),
        vals(0, 1, 76),
        vals(0, 1, 26),
        s > 0,
    )
    grid(
        B,
        "Diffuser_Brow",
        weave,
        [
            [
                Vector(bow(u, 0, 0)) + Vector((a, b, 0))
                for a, b in [
                    (4, 0.2),
                    (0, 0.2),
                    (-4, -2),
                    (-5.3, -5),
                    (-3.6, -9),
                    (2, -11),
                    (40, -16),
                ]
            ]
            for u in vals(0, 1, 83)
        ],
        s < 0,
    )
    line(
        B,
        "Diffuser_Leading_Bead",
        darkMetal,
        lambda u: Vector(bow(u, 0, -3)) + Vector((-5, 0, 0)),
        vals(0, 1, 80),
        1.25,
    )
    for outer in [False, True]:
        u = 1 if outer else 0

        def rim(t, h):
            x, y, z = bow(u, t, -7)
            k = sin(pi / 2 * h)
            return (
                x + 24 * h + 15 * h * h,
                lerp(y, 111 + 27 * t, k),
                z + s * ((27 * sin(h * pi) - 27 * h) if outer else -77 * h),
            )

        patch(
            B,
            "Diffuser_Endplate",
            carbonLip,
            rim,
            vals(0, 1, 19),
            vals(0, 1, 24),
            s > 0 if outer else s < 0,
        )
        line(
            B, "Diffuser_Endplate_Bead", weave, lambda t: rim(0, t), vals(0, 1, 32), 4.5
        )
    patch(
        B,
        "Diffuser_Undertray",
        carbonLip,
        lambda u, t: (
            lerp(-2080 + 55 * u * u, -1716, t),
            108 + 14 * t + 4 * u * u,
            s * (65 + u * 606),
        ),
        vals(0, 1, 58),
        vals(0, 1, 10),
        s > 0,
    )
    patch(
        B,
        "Diffuser_Back",
        ink,
        lambda z, v: (-1775, lerp(105, 302, v), s * z),
        vals(20, 758, 46),
        [0, 1],
    )
    patch(
        B,
        "Diffuser_Side_Shield",
        carbonLip,
        lambda u, t: (
            lerp(-2013, -1758, t),
            119 + u * 187 + 15 * t,
            s * (623 + 127 * t + 43 * u),
        ),
        vals(0, 1, 8),
        vals(0, 1, 19),
    )
    for j, (z, reach) in enumerate([(237, 349), (451, 321), (645, 273)]):
        X, Y, Z = bow((z - 139) / 544, 0, -4)
        section = [
            (0, Y - 9),
            (-5, Y - 15),
            (-10, Y - 37),
            (-4, 169),
            (10, 132),
            (31, 101),
            (44, 96),
            (92, 96),
            (reach, 112),
            (reach, 165),
            (152, Y - 45),
            (28, Y - 8),
        ]
        pts = [(X + u, v, s * (z + u * 0.026)) for u, v in section]
        slab(B, "Diffuser_Strake__", weave, pts, (0, 0, 6 * s))
        tube(
            B,
            "Diffuser_Strake_Leading_Edge__",
            carbonLip,
            [(x, y, a + 3 * s) for x, y, a in pts[:9]],
            3.5,
            8,
        )
        for dx in (42, 94, 152):
            cyl(
                B,
                "Diffuser_Pin__",
                frame,
                (X + dx, 120, s * (z - 1)),
                (X + dx, 120, s * (z + 8)),
                3.9,
                12,
            )
        for dx in [67, 187]:
            q = Vector(bow((z - 139) / 544, dx / 320, 0))
            cyl(B, "Diffuser_Fixing__", bright, q, q + Vector((0, 3, 0)), 3.9, 8)
    patch(
        B,
        "Diffuser_Centre_Shield",
        ink,
        lambda u, t: (-2015, lerp(103, 358, t), s * u * 161),
        [0, 1],
        [0, 1],
    )
    patch(
        B,
        "Diffuser_Carbon_Base",
        ink,
        lambda u, t: (lerp(-1850, -1748, t), 105 + 26 * t, s * (u * 787)),
        [0, 1],
        [0, 1],
    )
    grid(
        B,
        "Diffuser_Wheel_Return",
        weave,
        [
            [
                quarter(u, 1),
                Vector(quarter(u, 1)) + Vector((6, -9, -41 * s)),
                (-1787 + 24 * u, 145, s * (692 + 204 * u)),
                (-1787, 145, s * 625),
            ]
            for u in vals(0, 1, 36)
        ],
    )
    for u in [0.31, 0.79]:
        x, y, z = bumper(u, 0.31)
        cyl(B, "Rear_Sensor__", paint, (x + 3, y, z), (x - 2, y, z), 7.4, 24)
        torus(B, "Rear_Sensor_Ring__", edge, (x - 1.6, y, z), 7.5, 0.57, "x", 22, 6)


def exhaust():
    p = "Pivot_Exhaust_System"

    def mouth(x, k):
        return [
            (x, 254 + b * k, a * (1 + b * 0.0035) * k)
            for a, b in loop2(0, 0, 117, 64, 0.55, 94)
        ]

    skin(
        p,
        "Exhaust_Heat_Treatment",
        mat("Tempered Inconel", "#37495d", 0.87, 0.235),
        [
            mouth(x, k)
            for x, k in [(-2104, 1.184), (-2113, 1.195), (-2121, 1.151), (-2124, 1.108)]
        ],
    )
    tube(p, "Exhaust_Rolled_Bead", darkMetal, mouth(-2122, 1.014), 2.2, 9, True)
    skin(
        p,
        "Exhaust_Inner_Liner",
        darkMetal,
        [
            mouth(x, k)
            for x, k in [(-2116, 0.975), (-2114, 0.957), (-2092, 0.934), (-2088, 0.899)]
        ],
    )
    for k in [1.187, 0.962]:
        tube(p, "Exhaust_Thermal_Bead", frame, mouth(-2110, k), 1.2, 8, True)
    for s in (-1, 1):
        tube(
            p,
            "Exhaust_Sensor_Wire__",
            darkMetal,
            [(-1945, 307, 232 * s), (-1980, 310, 175 * s), (-1990, 301, 110 * s)],
            3.5,
            9,
        )
        for k in range(13):
            z = s * (20 + k * 7.9)
            cyl(
                p,
                "Exhaust_Perforation__",
                ink,
                (-2100, 304, z),
                (-2100, 306, z),
                1.43,
                9,
            )


def deck():
    # Black glass return and recessed vent slats, mounted to the clamshell.
    for s in (-1, 1):
        for z in vals(12, 122, 10):
            y = 1070 - 10 * (z / 143) ** 4
            box(A, "Roof_Inlet_Web__", frame, (-423, y - 10, s * z), (3, 21, 1.35), 0.5)
        for h in range(4):
            line(
                A,
                "Roof_Inlet_Blade__",
                darkMetal,
                lambda u: (-423, 1051 + h * 6 - 13 * u**4, s * 141 * u),
                vals(0.0, 1, 32),
                0.68,
            )
        cyl(
            W,
            "Wing_Joint_Pin__",
            bright,
            (-1811, 807, s * 309),
            (-1811, 807, s * 351),
            7,
            24,
        )
        for u in (308, 352):
            cyl(
                W,
                "Wing_Joint_Lock__",
                darkMetal,
                (-1811, 807, s * (u - 2)),
                (-1811, 807, s * (u + 2)),
                5,
                6,
            )
        # Recessed guide and sleeve stay on the deck as the blade rises.
        cyl(
            A,
            "Spoiler_Lift_Guide__",
            darkMetal,
            (-1811, 703, s * 330),
            (-1811, 777, s * 330),
            20,
            36,
        )
        torus(A, "Spoiler_Guide_Seal__", edge, (-1811, 778, s * 330), 15, 3, "y", 36, 8)
        for k in range(5):
            torus(
                A,
                "Spoiler_Bellows__",
                carbonLip,
                (-1811, 740 + k * 7, s * 330),
                19,
                2.1,
                "y",
                28,
                8,
            )
        for i in range(13):
            f = 0.365 + i * 0.032
            line(
                A,
                "Engine_Cover_Rib__",
                mat("Plenum rib", "#601510", 0.32, 0.38),
                lambda a: (
                    -518 - 563 * f,
                    1052 - 147 * f - 8 * f * f - 9 * a * a + 2.9,
                    s * a * (143 - 52 * f**2),
                ),
                vals(0.08, 0.72, 14),
                0.52,
            )
    # The hinge of the low central spoiler is intentionally approximate.
    line(
        A,
        "Engine_Window_Spine",
        carbonLip,
        lambda t: (-518 - 563 * t, 1056 - 147 * t - 8 * t * t, 0),
        vals(0.23, 0.89, 42),
        3.15,
    )


def build():
    for s in (-1, 1):
        inlet(s)
        rear_lights(s)
    exhaust()
    deck()
