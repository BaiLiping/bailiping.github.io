"""CCGT1 rear bay, using the installed DragTimes, Top Gear and Shmee150 views.
Geometry here stays with the frame. The V8 and its looms have separate mounts.
"""
from kit import *
from harness import curve
from exterior import grid, loop2, vals, lerp, patch
from rear import script
from cabin import legend

P = "Pivot_Drivetrain_Chassis"
X, Y, Z = (Vector(a) for a in ((1, 0, 0), (0, 1, 0), (0, 0, 1)))
satin = mat("Brace | machined titanium", "#c9beb0", 0.79, 0.31)
rim = mat("Brace | fresh cut", "#dfdfda", 0.84, 0.22)
inner = mat("Brace | milled pocket", "#938d84", 0.76, 0.39)
bright = mat("Triplex | polished aluminium", "#d0d5da", 0.87, 0.20)
ceramic = mat("Triplex | black spring steel", "#181b20", 0.63, 0.19)
gold = mat("Triplex | gold anodising", "#ee9c2a", 0.72, 0.22)
carbon = mat("Carbon_twill_bay", "#25282c", 0.48, 0.24)
hose = mat("EPDM lines", "#11151a", 0.08, 0.46)
black = mat("Heat exchanger matrix", "#14191e", 0.44, 0.55)
shadow = mat("Cooling duct | interior", "#090c11", 0.24, 0.7)
case = mat("Heat shield pressed alloy", "#6d7277", 0.56, 0.36)
loom = mat("Braided cable sleeve", "#252934", 0.18, 0.54)


def rod(name, m, a, b, r, steps=14, r2=None):
    return cyl(P, name + "__", m, a, b, r, steps, r2)


def disc(name, m, q, d, r, h, steps=18):
    d = Vector(d).normalized()
    q = Vector(q)
    return rod(name, m, q - d * h / 2, q + d * h / 2, r, steps)


def pin(q, d, r=6):
    q = Vector(q)
    d = Vector(d).normalized()
    for off, w, h, count, m in [
        (0, 1.35, 1.9, 14, inner),
        (1.6, 1.1, 2.1, 14, bright),
        (4, 0.93, 3.8, 12, rim),
        (6.1, 0.53, 0.9, 6, ceramic),
    ]:
        disc("Bay_Retainer", m, q + d * off, d, w * r, h, count)


def path(name, m, points, r, n=10):
    pts = curve(points, 5)
    tube(P, name + "__", m, pts, r, n)
    return pts


def member(name, origin, direction, up, sections, m=satin, segments=16):
    # Radiused cross-sections with a flared end, running along the rail.
    a = Vector(origin)
    u = Vector(direction).normalized()
    v = Vector(up).normalized()
    w = u.cross(v).normalized()
    v = w.cross(u)
    rings = [
        [a + u * t + v * y + w * z for y, z in loop2(0, 0, h, b, 0.38, segments)]
        for t, h, b in sections
    ]
    sweep(P, name + "__", m, rings, segments)


def window(name, pos, u, v, polygon, thickness, bevel=1.5):
    """Through-opening with stepped machined internal bevels."""
    q = Vector(pos)
    u = Vector(u)
    v = Vector(v)
    normal = u.cross(v).normalized()
    a, b = [sum(p[i] for p in polygon) / len(polygon) for i in range(2)]

    def ring(k, h):
        return [
            q + u * lerp(a, x, k) + v * lerp(b, y, k) + normal * h for x, y in polygon + polygon[:1]
        ]

    for m, sections in [
        (satin, [(1, 0), (1, thickness)]),
        (
            rim,
            [
                (1, thickness),
                (0.97, thickness + bevel),
                (0.87, thickness + bevel),
                (0.84, thickness),
            ],
        ),
        (inner, [(0.84, thickness), (0.84, 0), (0.87, -bevel), (1, 0)]),
    ]:
        grid(P, name + "__", m, [ring(k, h) for k, h in sections])


def shield(pos, d, n, scale):
    # The three little heraldic reliefs above the transmission.
    o = Vector(pos)
    u = Vector(d).normalized()
    normal = Vector(n).normalized()
    v = normal.cross(u)

    def pt(x, y, h):
        return o + (u * x + v * y + normal * h) * scale

    outline = [
        (-15, 8),
        (-12, 10),
        (0, 13),
        (12, 10),
        (15, 8),
        (13, 1),
        (8, -8),
        (0, -16),
        (-8, -8),
        (-13, 1),
    ]
    tube(P, "Brace_Insignia__edge", rim, [pt(a, b, 1.7) for a, b in outline], 1.2 * scale, 5, True)
    for i in range(4):
        h = 6 - 4 * i
        width = (12, 11, 8, 6)[i]
        tube(
            P,
            "Brace_Insignia__detail",
            inner,
            [pt(-width, h, 2), pt(0, h + 3, 2), pt(width, h, 2)],
            0.82 * scale,
            5,
        )
    mesh(
        P,
        "Brace_Insignia__plate",
        satin,
        [pt(x, y, 0.5) for x, y in outline],
        [tuple(range(len(outline)))],
    )


def transverse_damper():
    c = Vector((-1540, 583, 0))
    # Body and piston surface have multiple distinct diameters and locking collars.
    rings = [
        (-251, -222, 16, bright),
        (-222, -184, 31, bright),
        (-184, -116, 34, satin),
        (-116, -105, 37, bright),
        (-105, -75, 35, satin),
        (-75, -42, 27, bright),
        (-42, 14, 25, bright),
        (-20, 42, 42, satin),
        (42, 100, 34, ceramic),
        (95, 187, 24, bright),
        (179, 232, 26, inner),
        (218, 251, 33, satin),
    ]
    for a, b, r, m in rings:
        rod("Triplex_Centre", m, c + Z * a, c + Z * b, r, 32)
    for i in range(18):
        disc("Triplex_Adjuster", inner, c + Z * (-73 + 3 * i), Z, 27.8, 1, 24)
    for i in range(13):
        disc("Triplex_Bellows", ceramic, c + Z * (43 + i * 4.8), Z, 36 + (i % 2), 3.7, 24)
    for p, r in [
        (-219, 34),
        (-175, 36),
        (-118, 36),
        (-72, 30),
        (-24, 43),
        (30, 43),
        (105, 35),
        (209, 34),
        (216, 35),
    ]:
        torus(P, "Triplex_Locking_ring__", bright, c + p * Z, r, 2.2, "z", 28, 6)
    for k in range(6):
        normal = X * cos(k * pi / 3) + Y * sin(k * pi / 3)
        pin(c - 16 * Z + normal * 42, normal, 3)
    # The visible right-hand spring winds around the polished shaft.
    tube(
        P,
        "Triplex_Centre_Spring",
        ceramic,
        [
            c + Z * (97 + t * 116) + 39 * (Y * cos(t * 8 * pi) + X * sin(t * 8 * pi))
            for t in vals(0, 1, 102)
        ],
        5.4,
        9,
    )
    shield(c - X * 32 + Y * 15 - Z * 151, Z, (-0.8, 0.6, 0), 0.9)
    for s in (-1, 1):
        for i in range(3):
            loc = c + Z * s * (262 + i * 44)
            box(P, "Triplex_End_Web__", satin, loc, (22, 24, 6), 2, (s * 0.17, 0, 0))
        for h in [-1, 1]:
            member(
                "Triplex_Rocker_Link",
                c + Y * h * 11,
                Z * s,
                Y,
                [(216, 9, 13), (234, 6, 12), (275, 4, 10), (344, 4, 8), (395, 5, 7), (410, 8, 10)],
            )
        eye = c + Z * s * 410
        rod("Triplex_Pin", satin, eye - X * 21, eye + X * 22, 19, 24)
        torus(P, "Triplex_Bearing__", inner, eye - X * 22, 13, 3, "x", 22, 6)
        pin(eye - X * 26, -X, 9)
        for k in (0, -1):
            box(P, "Triplex_Clevis__", satin, eye + X * (17 + 29 * k) - Y * 32, (9, 71, 38), 4)
        pin(eye - X * 22 - Y * 49, -X, 7)
        # Gold gas reservoirs and their sheathed leads.
        a = Vector((-1579, 457, 130 * s))
        b = Vector((-1579, 497, 267 * s))
        d = (b - a).normalized()
        for t, r, h, m in [
            (0, 28, 21, satin),
            (0.08, 24, 8, inner),
            (0.23, 23.5, 2.6, ceramic),
            (0.79, 24, 3, ceramic),
            (0.89, 24, 3, bright),
            (0.97, 23, 9, gold),
            (1, 15, 4, inner),
        ]:
            disc("Damper_Reservoir", m, a.lerp(b, t), d, r, h, 24)
        for q in (a, a + Y * 17 - X * 8):
            disc("Damper_Cap", satin, q, X, 17, 45, 24)
            pin(q - X * 23, -X, 5)
        cable = path(
            "Damper_Wire",
            loom,
            [
                a - X * 24 + Y * 13,
                a - X * 23 + Y * 16 + Z * s * 47,
                a - X * 27 + Y * 26 + Z * s * 81,
                b - X * 18 + Y * 27 - Z * s * 36,
                b + X * 18 + Y * 35 - Z * s * 50,
                c + Z * s * 104 - X * 6 - Y * 46,
                c + Z * s * 62 - X * 12 - Y * 33,
            ],
            3.1,
        )
        for i in (0, 1, 2, 4, 5, 6):
            disc("Damper_Strain_Relief", hose, cable[i + 1], cable[i + 2] - cable[i], 5.7, 3.2, 12)
        for t in (0, 1):
            p = a.lerp(b, t)
            disc("Damper_Retainer", bright, p, d, 23.4, 3, 24)
        text = "OHLINS"
        legend(
            P,
            "Damper_Label__",
            ceramic,
            lambda u, v: a.lerp(b, 0.59)
            + d * v
            + Vector((-19, 13, 0))
            + Vector((0.47, 0.75, -0.21 * s)) * u,
            text,
            8,
            0.16,
            0,
            0.92,
        )
        for t in (0, 0.26, 0.56, 0.81):
            q = Vector((-1540, 437, 169 * s)).lerp(Vector((-1540, 505, s * 410)), t)
            disc("Damper_Seat", ceramic, q, (0, 68, s * 241), 42, 6)
        # Upper rocker support and two pressed side fins near the bellcrank.
        p = Vector((-1715, 486, s * 378))
        hub = Vector((-1582, 494, 423 * s))
        rod("Brace_Rocker_Strut", satin, p, hub, 12, 16)
        pin(hub - X * 10, -X)
        rod("Brace_Clevis", satin, eye - Y * 45, hub, 13, 16)
        for u in (-8, 8):
            pin(p + Vector((u, 17, 0)), Y, 4)
        plate = [(0, 0), (35, 73), (75, -18)]
        window("Brace_Rocker_Eye", hub - X * 30 - Y * 32, Y, X, plate, 6)
        if s > 0:
            rod("Damper_Control_Rod", satin, hub - X * 14 - Y * 22, (-1704, 503, 15), 7, 14)
            rod("Damper_Control_Arm", ceramic, (-1704, 503, 15), (-1542, 533, 8), 10, 14)
            for pt in (hub - X * 14 - Y * 22, Vector((-1704, 503, 15))):
                pin(pt, Y, 7)
    box(P, "Triplex_Sensor", ceramic, c + Y * 47, (52, 23, 72), 6)
    box(P, "Triplex_Sensor_Connector", black, c + Y * 62 + Z * 19, (28, 15, 18), 3)
    path(
        "Damper_Wire",
        loom,
        [
            c + Y * 63 + Z * 17,
            c + X * 71 + Y * 71 + Z * 93,
            c + X * 155 + Y * 97 + Z * 109,
            (-1257, 572, 98),
        ],
        3.5,
    )


def bridge():
    # Open triangular truss in front of the ventilated plate.
    origin = Vector((-1708, 497, 0))
    member(
        "Rear_Bridge",
        origin,
        Z,
        Y,
        [
            (-458, 9, 16),
            (-420, 16, 27),
            (-355, 17, 29),
            (-285, 13, 27),
            (-190, 16, 32),
            (0, 13, 25),
            (190, 16, 32),
            (285, 13, 27),
            (355, 17, 29),
            (420, 16, 27),
            (458, 9, 16),
        ],
    )
    face = Vector((0.965, 0.263, 0))
    normal = Z.cross(face).normalized()
    window(
        "Gearbox_Cradle",
        origin,
        Z,
        face,
        [(-188, 3), (-172, 25), (-12, 171), (0, 176), (12, 171), (172, 25), (188, 3)],
        21,
        3,
    )
    script(
        P,
        "Rear_Bridge_Emblem",
        lambda u, v, d: origin + Vector((-27 - d, 1 + v, u)),
        "Koenigsegg",
        114,
        1.0,
    )
    for s in (-1, 1):
        p = origin + Z * 157 * s
        # The two diagonal tubes meet below the third damper.
        cross = Vector((-1505, 531, 0))
        end = Vector((-1121, 578, -s * 283))
        rod("Bay_Cross_Brace", satin, p + Y * 18, cross, 20, 20)
        rod("Bay_Cross_Brace", satin, cross, end, 20, 20)
        rod("Bay_Cross_Ferrule", carbon, cross, cross.lerp(end, 0.13), 23, 18)
        rod("Bay_Cross_Ferrule", carbon, cross, cross.lerp(p, 0.17), 23, 18)
        disc("Bridge_Seat", satin, p + Y * 13, Y, 28, 17, 22)
        shield(p + Y * 24, Z, normal, 1.2)
        for dz in (-30, 30):
            pin(p + Z * dz + Y * 16, Y, 4)
        member(
            "Bridge_End_Flange",
            origin + Z * 350 * s,
            Z * s,
            Y,
            [(0, 10, 23), (24, 17, 34), (50, 20, 32), (78, 11, 21), (120, 6, 15)],
        )
        for k in (-1, 1):
            pin(origin + Z * 367 * s + Y * 17 + X * 14 * k, Y, 5)
        for z in [152, 360]:
            st = origin + Z * z * s
            rod("Bridge_Foot", satin, st, st - Y * 90 + X * 39, 17, 14)
            pin(st - X * 17, -X, 6)
        # Tie the cradle into the rear rails with a machined strut on each side.
        rod("Brace_Wishbone_Mount", satin, origin + Z * 443 * s, (-1799, 465, 540 * s), 14, 16)
        rod("Brace_Wishbone_Mount", satin, origin + Z * 372 * s, (-1540, 524, 410 * s), 12, 16)
        window(
            "Brace_Arm",
            origin + Z * 310 * s + Y * 12,
            Z * s,
            Y,
            [(0, 0), (115, -19), (23, 33)],
            7,
            2,
        )
    # Raised louvred heat guard over the actuator end.
    box(P, "Gearbox_Heat_Shield", case, (-1626, 412, 0), (85, 69, 298), 23)
    for j in range(8):
        y = 426 - 5 * j
        for i in range(11):
            z = -120 + 23 * i + 5 * (j % 2)
            # Slots wrap across the bend in the pressed surface.
            ang = 0.65 + 1.025 * j / 7
            center = Vector((-1645 - 25 * sin(ang), 424 + 24 * cos(ang), z))
            box(P, "Shield_Perforations__", shadow, center, (2.3, 4, 16), 1.1, (0, 0, pi / 2 - ang))
    for j in range(5):
        for i in range(11):
            box(
                P,
                "Shield_Perforations__",
                black,
                (-1612 - 7 * j, 447, -120 + 23 * i + 5 * (j % 2)),
                (4, 1.3, 16),
                0.6,
            )
    for s in (-1, 1):
        box(P, "Shield_Mount__", satin, (-1593, 401, 147 * s), (36, 20, 13), 5)
        pin((-1593, 412, s * 147), Y, 5)


def cooling():
    # Rectangular carbon bellmouth and heat exchanger immediately behind the brace.
    def ring(x, y, rx, rz):
        return [(x + u, y, v) for u, v in loop2(0, 0, rx, rz, 0.19, 80)]

    rings = [
        ring(-1845, 530, 88, 327),
        ring(-1845, 542, 86, 325),
        ring(-1845, 547, 80, 319),
        ring(-1845, 544, 75, 314),
        ring(-1845, 472, 64, 300),
    ]
    grid(P, "Bay_Cooler_Shroud", carbon, [row + row[:1] for row in rings])
    tube(P, "Cooler_Inlet_Lip", rim, rings[2], 2.1, 6, True)
    box(P, "Bay_Cooler_Core", shadow, (-1845, 453, 0), (141, 42, 606), 6)
    for i in range(-43, 44):
        rod("Cooler_Vanes", black, (-1906, 476, i * 6.8), (-1783, 476, i * 6.8), 1.7, 6)
    for i in [-2, -1, 0, 1, 2]:
        rod(
            "Cooler_Crossbars",
            ceramic,
            (-1845 + 26 * i, 477, -297),
            (-1845 + 26 * i, 477, 297),
            1.1,
            6,
        )
    for s in (-1, 1):
        # Curved lateral air guides terminate at the rear corner under the lamps.
        rows = []
        for x, y, z in [
            (-2030, 560, 333),
            (-1980, 534, 340),
            (-1932, 530, 350),
            (-1820, 471, 338),
            (-1680, 403, 312),
            (-1590, 387, 284),
        ]:
            rows.append(
                [
                    (x, 280, s * (z - 24)),
                    (x, y - 12, s * (z - 9)),
                    (x, y, s * z),
                    (x, y + 3, s * (z + 62)),
                    (x, y - 4, s * (z + 66)),
                    (x, 270, s * (z + 74)),
                ]
            )
        grid(P, "Bay_Air_Guide", carbon, rows)
        grid(
            P,
            "Bay_Inner_Arch",
            carbon,
            [
                [
                    (-1983, 572, s * 422),
                    (-1910, 510, s * 475),
                    (-1780, 399, s * 511),
                    (-1630, 304, s * 549),
                ],
                [
                    (-1918, 573, s * 705),
                    (-1844, 509, s * 682),
                    (-1730, 390, s * 632),
                    (-1633, 295, s * 576),
                ],
            ],
        )
        box(P, "Cooler_Thermostat__", case, (-1788, 459, s * 259), (40, 49, 41), 9)
        pin((-1788, 482, s * 259), Y, 6)
        path(
            "Cooler_Line",
            hose,
            [
                (-1880, 439, s * 280),
                (-1810, 441, s * 309),
                (-1751, 436, s * 322),
                (-1653, 382, s * 322),
                (-1530, 291, s * 291),
                (-1461, 265, s * 148),
            ],
            11,
        )
        # Side reservoirs, oil hoses and the shoulder access panel under the clamshell.
        center = Vector((-785, 610, 518 * s))
        for h, r, height, m in [
            (0, 45, 103, black),
            (49, 47, 10, ceramic),
            (60, 35, 15, inner),
            (73, 43, 16, ceramic),
            (83, 27, 6, satin),
        ]:
            disc("Bay_Catch_Tank", m, center + Y * h, Y, r, height, 28)
        box(P, "Bay_Access_Panel__", carbon, (-935, 590, s * 576), (167, 41, 178), 17)
        box(P, "Bay_Service_Lid__", satin, (-933, 615, s * 578), (141, 9, 147), 4)
        window(
            "Bay_Lid_Reinforcement",
            Vector((-974, 620, s * 578)),
            Z,
            X,
            [(-51, 0), (51, 0), (32, 53), (-32, 53)],
            6,
            1,
        )
        for j in (-1, 1):
            for k in (-1, 1):
                pin((-933 + j * 60, 620, s * 578 + 61 * k), Y, 4)
        line = path(
            "Return_Hose",
            hose,
            [
                (-617, 558, s * 419),
                (-656, 636, s * 445),
                (-688, 661, s * 521),
                (-752, 635, s * 557),
                (-790, 618, s * 540),
            ],
            22,
            16,
        )
        for i in (4, 8, 19):
            disc("Coolant_Clamp", bright, line[i], line[i + 1] - line[i - 1], 24, 9, 18)
        path(
            "Service_Hose",
            hose,
            [
                (-786, 594, s * 520),
                (-858, 576, s * 488),
                (-925, 559, s * 468),
                (-984, 526, s * 485),
                (-977, 443, s * 513),
                (-942, 304, s * 565),
                (-943, 200, s * 575),
            ],
            17,
            14,
        )
        # Shielded sensor wire sits on top of the hose.
        path(
            "Bay_Sensor_Lead",
            loom,
            [
                (-787, 647, s * 554),
                (-802, 644, s * 570),
                (-818, 632, s * 581),
                (-872, 625, s * 564),
                (-870, 614, s * 542),
            ],
            4,
        )
        for dx in [-10, 10]:
            box(P, "Bay_Hose_Clamp__", inner, (-939 + dx, 236, s * 571), (7, 32, 49), 3)
        box(P, "Bay_Sensor_Socket__", black, (-809, 635, s * 572), (29, 18, 16), 3)


def build():
    transverse_damper()
    bridge()
    cooling()
    solenoids()
    liners()
    surrounds()


def solenoids():
    # Harness seen crossing the rear cartridges on an installed Jesko LST.
    # Plug count follows the Koenigsegg presentation model. CCGT1 routing
    # inside the rear guard remains inferred.
    from harness import braided, jacket, locate

    wire = jacket()
    latch = mat("Connector lock | safety orange", "#c04115", 0.16, 0.41)
    bronze = mat("Plug terminal brass", "#d4a25a", 0.8, 0.26)
    for i, yy in enumerate([281, 386]):
        for j, z in enumerate((-88, -44, 0, 44, 88)):
            p = Vector((-1552, yy, z))
            box(P, "LST_Case_Plug_shell__", black, p - X * 2, (18, 13, 16), 2.6)
            box(P, "LST_Case_Valve_lock__", latch, p - X * 10 + Y * 2, (3.4, 8, 11), 1.1)
            for s in (-1, 1):
                start = p - X * 11 + Z * (3 * s)
                end = Vector((-1581, 344, z + (j - 2) * 1.5 + s * 2))
                disc("LST_Case_Plug_Boot", hose, start - X, X, 2.4, 7, 10)
                path(
                    "LST_Case_Valve_Lead",
                    hose,
                    [
                        start,
                        start - X * 7,
                        start - X * 13 + Y * (11 if i == 0 else -9),
                        end + Y * (-9 if i == 0 else 8),
                        end,
                    ],
                    1.45,
                    7,
                )
            disc("LST_Case_Loom_Tape", ceramic, (-1581, 344, z + (j - 2) * 1.5), Z, 7.3, 9, 12)
    points = [
        (-1581, 344, -98),
        (-1581, 344, -44),
        (-1581, 344, 35),
        (-1581, 344, 92),
        (-1576, 343, 112),
        (-1550, 335, 126),
        (-1526, 303, 133),
        (-1495, 262, 123),
        (-1462, 234, 96),
        (-1449, 224, 73),
    ]
    cord = braided("LST_Case_Valve_Harness", wire, points, 6.6, 10, P)
    for k in (0.015, 0.39, 0.61, 0.8):
        q, d = locate(cord, k)
        disc("LST_Case_Wiring_Clip", satin, q, d, 7.6, 5, 12)
    box(P, "LST_Case_Bulkhead_Socket", black, (-1448, 230, 74), (37, 36, 36), 6)
    box(P, "LST_Case_Keyway", latch, (-1448, 218, 87), (18, 4, 10), 1)
    rod("LST_Case_Terminal", inner, (-1448, 226, 69), (-1448, 265, 50), 15)


def liners():
    # Matte inner skins and scuff plates behind each side cooler isolate
    # the wheel from the accessories. Leave the carbon inlet shoulders open.
    for s in (-1, 1):
        grid(
            P,
            "Bay_Inner_Side",
            carbon,
            [
                [
                    (x, y, s * z)
                    for y, z in [
                        (194, 597),
                        (310, 634),
                        (508, 615),
                        (598, 609),
                        (622, 625),
                        (621, 674),
                        (606, 691),
                        (542, 696),
                    ]
                ]
                for x in vals(-1047, -572, 16)
            ],
        )
        grid(
            P,
            "Bay_Monocoque",
            carbon,
            [
                [
                    (x, y, s * z)
                    for y, z in [
                        (233, 566),
                        (373, 606),
                        (523, 598),
                        (615, 617),
                        (643, 661),
                        (645, 734),
                        (674, 763),
                    ]
                ]
                for x in vals(-935, -552, 14)
            ],
        )
        grid(
            P,
            "Bay_Hose_Tray",
            carbon,
            [
                [
                    (x, y, s * z)
                    for y, z in [(502, 433), (543, 446), (549, 481), (551, 561), (539, 618)]
                ]
                for x in vals(-993, -677, 9)
            ],
        )
        for k in range(3):
            pin((-740 - 110 * k, 623, 635 * s), Y, 4)
        grid(
            P,
            "Bay_Bulkhead",
            carbon,
            [
                [(x, y, s * z) for y, z in [(552, 216), (648, 237), (725, 242), (762, 225)]]
                for x in vals(-622, -554, 6)
            ],
        )
        grid(
            P,
            "Bay_Bulkhead_Trim",
            carbon,
            [
                [
                    (x, y, s * z)
                    for y, x in [(571, -620), (682, -621), (751, -584), (786, -523), (798, -505)]
                ]
                for z in vals(160, 644, 16)
            ],
        )
        box(P, "Bay_Wiring_Trim__", ceramic, (-612, 694, 435 * s), (25, 92, 155), 12, (0, 0, -0.17))
        for k in (-1, 1):
            pin((-622, 704, s * 435 + 61 * k), -X, 3.8)
        # Separate hydraulic reservoir terminal and paired hose ties.
        for k in range(2):
            c = Vector((-780 - 47 * k, 633, 578 * s))
            pin(c, Y, 4.7)
            disc("Catch_Tank_Union", satin, c - Y * 12, Y, 10, 19, 6)


def surrounds():
    # The crests of the wheel tubs are part of the outer clamshell. Only the
    # dark inner cheeks and their rolled shoulders stay when that panel lifts.
    for s in (-1, 1):
        for xdir in (-1, 1):
            x0 = -1400 + xdir * 345
            profiles = []
            for x in vals(x0, x0 + xdir * 151, 12):
                t = abs(x - x0) / 151
                w = 660 + 74 * t
                bottom = 260 + 75 * t
                profiles.append(
                    [
                        (x, bottom, 529 * s),
                        (x, 481 + 48 * t, 572 * s),
                        (x, 538 + 44 * t, 607 * s),
                        (x, 553 + 51 * t, w * s),
                        (x, 540 + 41 * t, (w + 8) * s),
                        (x, 496 + 34 * t, (w + 12) * s),
                    ]
                )
            grid(P, "Bay_Wheel_Shield", carbon, profiles)
        # Molded quarter duct connecting the outside intake to the side heat exchanger.
        sweep(
            P,
            "Bay_Quarter_Duct__",
            carbon,
            [
                [(x + dx, y + dy, s * z) for dx, dy in loop2(0, 0, a, b, 0.6, 28)]
                for x, y, z, a, b in [
                    (-689, 439, 759, 117, 131),
                    (-720, 426, 708, 141, 137),
                    (-766, 431, 665, 157, 122),
                    (-816, 407, 591, 165, 104),
                ]
            ],
            28,
        )
        box(P, "Bay_Heat_Exchanger__", black, (-786, 465, s * 623), (295, 213, 45), 12)
        for j in range(14):
            box(P, "Bay_Exchanger_Blades__", inner, (-911 + 19 * j, 568, s * 623), (4, 9, 38), 1)
        # Dark carbon floor follows the undertray to the ends of the gear case.
        grid(
            P,
            "Bay_Heat_Liner",
            black,
            [
                [
                    (-1268, 151, s * 149),
                    (-1430, 154, s * 121),
                    (-1710, 168, s * 162),
                    (-1890, 185, s * 170),
                ],
                [
                    (-1254, 267, s * 535),
                    (-1423, 235, s * 579),
                    (-1710, 284, s * 525),
                    (-1870, 322, s * 532),
                ],
            ],
        )
        # Carbon wall around the outboard service covers, alongside the intake.
        grid(
            P,
            "Bay_Housing_Wall",
            carbon,
            [
                [
                    (-551, 670, s * z),
                    (-580, 690, s * z),
                    (-866, 679, s * z),
                    (-947, 634, s * z),
                    (-965, 608, s * z),
                ]
                for z in (619, 641, 706, 760)
            ],
        )
        grid(
            P,
            "Bay_Housing_Closeout",
            carbon,
            [
                [
                    (-551, 670, s * 619),
                    (-580, 690, s * 619),
                    (-866, 679, s * 619),
                    (-947, 634, s * 619),
                    (-965, 608, s * 619),
                ],
                [
                    (-551, 521, s * 607),
                    (-580, 519, s * 607),
                    (-866, 538, s * 607),
                    (-947, 549, s * 607),
                    (-965, 541, s * 607),
                ],
            ],
        )
        # Locking cam and the wire link beneath the cross damper.
        o = Vector((-1547, 521, 0))
        rod("Rocker_Cam", ceramic, o, (-1674, 523, s * 77), 9)
        pin((-1674, 535, s * 77), Y, 5)
        # Turned spring seats and lockrings on the exposed outer ends.
        a = Vector((-1540, 437, s * 169))
        b = Vector((-1540, 505, s * 410))
        for k, r, h, m in [
            (0.69, 42, 6, ceramic),
            (0.75, 43, 9, ceramic),
            (0.81, 40, 9, bright),
            (0.85, 41, 9, ceramic),
            (0.92, 41, 7, ceramic),
        ]:
            disc("Damper_Lockring", m, a.lerp(b, k), b - a, r, h, 22)
        p = Vector((-1540, 557, s * 410))
        rod("Rocker_Upper", satin, p, (-1575, 483, s * 447), 12, 18)
        rod("Rocker_Web", satin, p, (-1590, 493, s * 433), 10, 18)
        # Sheathed clutch control line terminates at the gear case.
        path(
            "LST_Case_Service_Line",
            hose,
            [
                (-1447, 230, s * 72),
                (-1476, 233, s * 98),
                (-1501, 276, s * 128),
                (-1531, 329, s * 145),
                (-1542, 402, s * 117),
                (-1517, 413, s * 94),
            ],
            5,
            10,
        )
