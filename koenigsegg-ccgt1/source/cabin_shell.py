"""Interior surfaces of the Ghost Fibre car. Coordinates are physical millimetres."""
from cabin import *
from exterior import (
    wind,
    roof,
    roof_rail,
    glass_edge,
    lerp,
    interp,
    vals,
    clip,
    ease,
    bell,
    loop2,
    R,
    B,
)

# The passenger fascia is upholstered separately from the exposed carbon
# returns. Fit the two lids to the same curved skin as the dashboard.
nap = mat("Dash Alcantara", "#27292b", 0.012, 0.84)
welt = mat("Graphite piping", "#111418", 0.03, 0.57)
felt = mat("Footwell carpet", "#111215", 0.01, 0.87)
sideweave = mat("Carbon_twill_inner_cell", "#181d20", 0.35, 0.29)
satin = mat("Satin vent trim", "#7d8184", 0.59, 0.31)
polished = mat("Dial bezel rim", "#c5c6c7", 0.81, 0.20)
ceramic = mat("Switch ivory", "#e3e1d9", 0.06, 0.40)
perfs = mat("Speaker shadow", "#090a0d", 0.1, 0.64)


def wrap(parent, name, finish, outline, mapper, levels, reverse=False):
    return grid(
        parent,
        name,
        finish,
        [[mapper(a * k, b * k, d) for a, b in outline] for k, d in levels],
        reverse,
        across=True,
    )


def bezel(parent, name, finish, outline, mapper, depth, radius):
    tube(parent, name, finish, [mapper(a, b, depth) for a, b in outline], radius, 7, True)


def profile(z):
    side = abs(z)
    # Centre plane, front-to-back radius, vertical centre and vertical radius.
    x = 565 - 18 * ease((side - 240) / 290) - 55 * ease((side - 526) / 185)
    return (
        x,
        185 + 9 * ease((side - 118) / 180),
        586 + 11 * ease((side - 102) / 242) - 10 * ease((side - 475) / 188),
        115 - 9 * ease((side - 440) / 226),
    )


def front_skin(y, z, offset=0):
    x, depth, h, r = profile(z)
    t = min(0.999, abs((y - h) / r))
    return (x - depth * (1 - t**3.25) ** (1 / 3.25) - offset, y, z)


def top_skin(x, z, offset=0):
    center, d, h, r = profile(z)
    t = min(0.999, abs((x - center) / d))
    return (x, h + r * (1 - t**3.25) ** (1 / 3.25) + offset, z)


def dashboard():
    from rear import script

    stations = vals(-681, 681, 148)

    def row(z):
        x, d, h, r = profile(z)
        return [
            (x + d * bulb(cos(t), 2 / 3.25), h + r * bulb(sin(t), 2 / 3.25), z)
            for t in vals(0, tau, 68)[:-1]
        ]

    grid(C, "Dash_Suede_fascia", nap, [row(z) for z in stations], across=True, caps=True)
    # Curved rim to the actual wraparound windscreen, with an inset seal.
    shelf = []
    for a in vals(-pi / 2, pi / 2, 127):
        u = abs(sin(a))
        s = -1 if a < 0 else 1
        X, Y, Z = wind(u, 0, s)
        z = s * u * 679
        x = 520 - 158 * u**4
        h = top_skin(x, z)[1]
        shelf.append(
            [
                (lerp(x, X, t), lerp(h - 3, Y - 6, t) - 4 * sin(t * pi), lerp(z, Z, t))
                for t in vals(0, 1, 18)
            ]
        )
    grid(C, "Dash_Scuttle", nap, shelf)
    tube(C, "Dash_Scuttle_seal", welt, [r[-1] for r in shelf], 6, 9)
    # The upper rectangular airbag seam and lower storage panel are
    # separately rolled, with a narrow shadow under the perimeter.
    for name, w, h, fn in [
        ("Airbag", 124, 63, lambda u, v, d: top_skin(528 + v, u + 328, d)),
        ("Glovebox", 123, 54, lambda u, v, d: front_skin(568 + v, u + 328, d)),
    ]:
        outline = loop2(0, 0, w, h, 0.32, 84)
        wrap(
            C,
            "Dash_" + name + "_return",
            welt,
            outline,
            fn,
            [(1.02, -0.6), (1.014, 1.3), (0.985, 1.8), (0.95, 1.65)],
        )
        wrap(
            C,
            "Dash_" + name,
            nap,
            outline,
            fn,
            [
                (0.99, 1.7),
                (0.981, 3.8),
                (0.952, 4.75),
                (0.86, 5),
                (0.7, 5.4),
                (0.45, 5.6),
                (0.2, 5.8),
                (0.001, 5.8),
            ],
        )
    script(C, "Dash_Badge", lambda a, b, d: front_skin(596 + b, a + 391, 6 + d), "CCGT1", 85, 1.4)
    for s in (-1, 1):
        # The outer vent is the only dashboard outlet on each side.
        # The two pieces either side of the start controls are handles.
        z = s * 515
        cx = front_skin(652, z)[0] - 33
        cy = 652

        def face(a, b, d):
            return cx - d + 0.12 * b - 0.125 * s * a, cy + b, z + a

        outline = loop2(0, 0, 49, 26, 0.684, 64)
        wrap(
            C,
            "Dash_Vent_shell__side",
            carbon,
            outline,
            face,
            [(1.26, -132), (1.27, -89), (1.21, -47), (1.16, -21), (1.1, -5), (1.028, 0), (0.95, 1)],
        )
        wrap(
            C,
            "Dash_Vent_Bezel__side",
            satin,
            outline,
            face,
            [
                (1.016, 0.9),
                (1, 3.4),
                (0.976, 5),
                (0.923, 5),
                (0.886, 3.8),
                (0.87, -0.3),
                (0.842, -5),
            ],
        )
        wrap(C, "Dash_Vent_Recess__side", ink, outline, face, [(0.9, -4), (0.8, -5), (0.001, -6)])
        for k in range(-2, 3):
            y = k * 7.9
            half = 42 - 8 * (abs(k) / 2) ** 3
            tube(
                C,
                "Dash_Vent_slats__blade",
                satin,
                [face(u, y, 0.2) for u in vals(-half, half, 6)],
                1.26,
                8,
            )
        for u in (-23, -8, 8, 23):
            cyl(C, "Dash_Vent_slats__pivot", gun, face(u, -18, -0.9), face(u, 18, -0.9), 1.6, 10)
        for d, e, r, m in [
            (-2, 4, 9.7, black),
            (4, 10, 8.5, alloy),
            (10, 13, 7.8, gun),
            (13, 14, 6.6, satin),
        ]:
            cyl(C, "Dash_Air_control__knob", m, face(0, 0, d), face(0, 0, e), r, 32)
        # Carbon end cheeks carry the perforated speaker grilles.
        peaks = [
            (548, 360, 624, 78, 133),
            (565, 347, 629, 82, 162),
            (601, 322, 623, 88, 176),
            (646, 298, 620, 97, 180),
            (690, 291, 618, 108, 188),
            (723, 288, 616, 114, 180),
            (751, 297, 618, 114, 156),
        ]
        loft(
            "Dash_End_caps__carbon",
            carbon,
            [(xx + d, h, s * zz, d, r) for zz, xx, h, r, d in peaks],
            "across",
            0.58,
            44,
        )

        def speaker(a, b, d):
            return (
                291 - 0.23 * s * a + 0.060 * b + 0.0020 * a * a - d,
                614 + b + 0.26 * s * a,
                s * 661 + a,
            )

        outline = loop2(0, 0, 69, 55, 0.63, 52)
        wrap(
            C,
            "Dash_Speaker_Rim__trim",
            welt,
            outline,
            speaker,
            [(1, -32), (1.025, 7), (0.987, 10), (0.91, 9)],
        )
        wrap(
            C,
            "Dash_Speaker__face",
            gun,
            outline,
            speaker,
            [(0.955, 8.6), (0.865, 9.8), (0.72, 10.8), (0.001, 11.5)],
        )
        vs = []
        fs = []
        for i in range(-11, 12):
            for j in range(-15, 16):
                a = (j + 0.5 * (i % 2)) * 4.1
                b = i * 4
                if (abs(a / 62) ** 3.1 + abs(b / 48) ** 3.1) > 0.91:
                    continue
                k = len(vs)
                vs.extend(
                    speaker(a + 1.44 * cos(t), b + 1.44 * sin(t), 11.8)
                    for t in vals(0, tau, 6)[:-1]
                )
                fs.append(tuple(range(k, k + 6)))
        mesh(C, "Dash_Speaker_perforations__mesh", perfs, vs, fs)
        tube(
            C,
            "Dash_Speaker_Rib__rib",
            satin,
            [speaker(u, -9 + 0.002 * u**2, 12.5) for u in vals(-52, 56, 28)],
            1.7,
            7,
        )
        # Short shadowed defroster slots beside the windscreen, on the carbon shoulders.
        for i in range(5):
            z = s * (500 + 18 * i)
            wrap(
                C,
                "Dash_Demister__slot",
                welt,
                loop2(0, 0, 38, 5.3, 0.57, 24),
                lambda a, b, d: top_skin(594 + a - i * 7, z + b, d + 4),
                [(1, 0.4), (0.9, 2), (0.001, 1.8)],
            )


def footwells():
    # The toe board, tub and low knee bolsters enclose the front suspension.
    # Their heights stay below the visible exterior of the front clamshell.
    for s in (-1, 1):
        box(C, "Footwell_Sole__deck", felt, (368, 173, s * 375), (829, 16, 540), 6)
        # Swept kick panel. The upper edge turns away behind the speaker
        # and meets the stationary trim, keeping the pull handle clear.
        wall = []
        for t in vals(0, 1, 39):
            outer = 123 + 674 * t
            corner = ease((outer - 145) / 230)
            dz = 56 * ease((outer - 490) / 240)
            row = []
            for y, z in [
                (165, 494),
                (178, 547),
                (189, 568),
                (211, 590),
                (274, 608),
                (306, 620),
                (322, 634),
                (372, 624),
                (424, 620),
                (483, 634),
                (511, 652),
                (540, 681),
                (569, 705),
                (583, 718),
            ]:
                h = lerp(min(y, 277), y, corner)
                width = z - dz + 61 * ease((358 - outer) / 202) * ease((h - 167) / 135)
                row.append((outer, h, s * width))
            wall.append(row)
        grid(C, "Footwell_Outer__side", sideweave, wall)
        tube(C, "Footwell_Upper_Piping__", welt, [q[10] for q in wall], 2, 8)
        grid(
            C,
            "Footwell_Bulkhead__front",
            felt,
            [
                [
                    (x, y, z * s)
                    for x, y in [
                        (683, 173),
                        (756, 181),
                        (777, 205),
                        (798, 316),
                        (793, 439),
                        (742, 504),
                        (647, 527),
                    ]
                ]
                for z in vals(0, 670, 24)
            ],
        )
        grid(
            C,
            "Footwell_Tunnel__side",
            sideweave,
            [
                [
                    (x, y, s * (z + 18 * ease((x - 370) / 140)))
                    for y, z in [
                        (164, 188),
                        (176, 150),
                        (207, 111),
                        (293, 91),
                        (438, 79),
                        (524, 76),
                    ]
                ]
                for x in vals(396, 792, 24)
            ],
        )
        grid(
            C,
            "Dash_Knee_Bolster__return",
            welt,
            [
                [
                    (x, y, s * z)
                    for x, y in [
                        (331, 537),
                        (348, 498),
                        (376, 462),
                        (390, 454),
                        (497, 444),
                        (781, 446),
                        (801, 462),
                        (808, 541),
                    ]
                ]
                for z in vals(87, 664, 30)
            ],
        )
        box(C, "Footwell_Arch__cap", sideweave, (608, 450, s * 685), (364, 405, 115), 23)
        grid(
            C,
            "Footwell_Sill_Roll",
            sideweave,
            [
                [
                    (x, h, s * (z - 24 * ease((x - 200) / 154) - 43 * ease((-x-70)/295) * ease((z-632)/104)))
                    for z, h in [
                        (538, 172),
                        (579, 180),
                        (603, 200),
                        (620, 267),
                        (652, 299),
                        (720, 311),
                        (759, 292),
                    ]
                ]
                for x in vals(-420, 505, 32)
            ],
            s < 0,
        )

        # Lay a fitted, dark mat inside the tub with narrow contrast piping.
        def floor(x, z, d):
            t = ease((x - 575) / 190)
            return x, 183 + 45 * t + d, z * s

        outline = loop2(408, 355, 315, 200, 0.24, 104)
        grid(
            C,
            "Footwell_Carpet__mat",
            felt,
            [
                [floor(lerp(408, x, k), lerp(355, z, k), 2) for x, z in outline]
                for k in vals(0.002, 1, 14)
            ],
            s > 0,
            across=True,
        )
        tube(
            C,
            "Footwell_Mat_Binding__piping",
            mat("Footwell carpet edge", "#928d86", 0.02, 0.72),
            [floor(x, z, 2.4) for x, z in outline],
            1.7,
            7,
            True,
        )
        box(C, "Footwell_Heel_Plate__panel", suede, (345, 187, 361 * s), (207, 5, 344), 2)
        for i in range(10):
            cyl(
                C,
                "Footwell_Heel_strip__rib",
                felt,
                (273 + i * 16, 190, 224 * s),
                (273 + i * 16, 190, 499 * s),
                0.87,
                8,
            )
        for z in (186, 526):
            cyl(C, "Footwell_Carpet__fastener", gun, (196, 184, s * z), (196, 188, s * z), 5, 16)
    # Koenigsegg specifies a take-off clutch, even with the sequential lever.
    for i, (z, w, h) in enumerate([(-519, 67, 136), (-371, 94, 83), (-258, 46, 136)]):
        x, y = (665, 305) if i else (660, 298)
        cyl(C, "Pedal_Pivot__bearing", gun, (728, 439, z - 22), (728, 439, z + 22), 13, 20)
        tube(
            C,
            "Pedal_Arm__lever",
            black,
            [(728, 439, z), (727, 382, z), (707, 338, z), (x + 8, y, z)],
            10,
            10,
        )
        box(C, "Pedal_Aluminium__pad", alloy, (x, y, z), (14, h, w), 5, (0, 0, -0.28))
        for j in range(7):
            v = (j - 3) * h / 8.5
            box(
                C,
                "Pedal_Grip__rubber",
                black,
                (x - 7 + 0.276 * v, y + 0.96 * v, z),
                (4, 5, w - 10),
                1.6,
                (0, 0, -0.28),
            )
        for side in (-1, 1):
            t = h * 0.435 * side
            cyl(
                C,
                "Pedal_Fastener__rivet",
                gun,
                (x - 10 + 0.276 * t, y + 0.96 * t, z),
                (x - 6 + 0.276 * t, y + 0.96 * t, z),
                2.1,
                10,
            )
    # Recessed shelf under the glovebox.
    wrap(
        C,
        "Passenger_Tray",
        welt,
        loop2(0, 0, 180, 29, 0.39, 60),
        lambda a, b, d: (413 - d, 451 + b, 343 + a),
        [(1.03, -48), (1.01, 6), (0.949, 9), (0.84, 7), (0.8, -18)],
    )
    box(C, "Passenger_Tray_Lining", ink, (431, 451, 343), (6, 51, 324), 3)


def canopy():
    """Ivory inner roof, carbon rails and handles follow the moving exterior."""
    from nose import opening

    def inside(x, u, s, depth=16):
        X, Y, Z = roof(x, u, s)
        return X, Y - depth, Z

    # Cut the glass opening all the way through the fabric. The darker
    # edge is a curved structural return between lining and exterior.
    lining = mat("Ivory quilted headliner", "#e4e0d9", 0.02, 0.68)
    for s in (-1, 1):

        def panel_point(u, t):
            end = wind(u, 1, s)[0]
            return inside(lerp(-425, end, t), u, s, 19)

        panel = grid(
            R,
            "Headliner_Quilt",
            lining,
            [[panel_point(u, t) for t in vals(0, 1, 71)] for u in vals(0, 1, 62)],
            s > 0,
        )
        loop = glass_edge(1.115)
        opening(panel, [(x, 0, z) for x, z in loop] + [(x, 0, -z) for x, z in loop[::-1]], (0, 1))

        # Reuse the ivory stitching at the larger roof pitch, aligned to
        # the longitudinal and transverse axes of both removable panels.
        quilt = bpy.data.materials.get("Ivory leather quilting")
        if quilt:
            panel.data.materials[0] = quilt
            uv = panel.data.uv_layers.new(name="Lining")
            for loop_index in panel.data.loops:
                coord = panel.data.vertices[loop_index.vertex_index].co
                uv.data[loop_index.index].uv = (coord.x / 0.132, coord.y / 0.132)

        def aperture(k, hh):
            return [
                inside(max(-425, x), abs(z) / roof_rail(max(-425, x))[1], s, hh)
                for x, z in glass_edge(k)[1:]
            ]

        grid(
            R,
            "Headliner_Carbon_Reveal",
            carbon,
            [
                aperture(k, h)
                for k, h in [
                    (1.26, 16),
                    (1.21, 21),
                    (1.18, 23),
                    (1.145, 24),
                    (1.09, 24),
                    (1.036, 22),
                    (1.002, 17),
                    (0.986, 9),
                    (0.976, 3),
                ]
            ],
            s < 0,
        )
        tube(R, "Headliner_Aperture_edge", welt, aperture(1.03, 20), 2.7, 8)
        rail = [inside(x, 1, s, 19) for x in vals(-428, 250, 59)]
        tube(R, "Roof_Carbon_Cant_Rail", carbon, [(x, y, z - s * 18) for x, y, z in rail], 22, 16)
        tube(R, "Roof_Window_Seal", welt, [(x, y - 6, z - s * 2) for x, y, z in rail], 8.4, 10)
        tube(R, "Roof_Cant_Piping", welt, [(x, y - 17, z - s * 34) for x, y, z in rail], 2.2, 8)
        for x in (-343, 167):
            _, y, z = inside(x, 1, s, 25)
            box(R, "Roof_Latch_Housing__", sideweave, (x, y - 5, z - s * 24), (64, 22, 32), 7)
            box(R, "Roof_Latch_Plate__", gun, (x, y - 16, z - s * 24), (43, 7, 23), 3)
            for dx in (-15, 15):
                cyl(
                    R,
                    "Roof_Latch_Screws__",
                    satin,
                    (x + dx, y - 21, z - s * 24),
                    (x + dx, y - 17, z - s * 24),
                    3.1,
                    8,
                )
        # Door frames carry a separate inner trim around the quarter light.
        tube(
            B,
            "Cabin_Rear_Hoop",
            carbon,
            [
                (-447, 702, 734 * s),
                (-442, 779, 709 * s),
                (-438, 885, 612 * s),
                (-435, 946, 544 * s),
                (-441, 1002, 455 * s),
                (-448, 1032, 286 * s),
                (-450, 1025, 165 * s),
                (-445, 1011, 0),
            ],
            26,
            16,
        )
        grid(
            B,
            "Cabin_Rear_Fillet",
            sideweave,
            [
                [(-529, h, z * s), (-444, h, (z + 15) * s), (-420, h - 12, (z + 27) * s)]
                for h, z in [
                    (370, 681),
                    (590, 671),
                    (705, 673),
                    (777, 655),
                    (882, 581),
                    (955, 513),
                    (1002, 427),
                    (1028, 270),
                    (1025, 0),
                ]
            ],
            s < 0,
        )

        # Trim inboard of the broad carbon A pillar. Its lower extremity
        # blends into the speaker pods, just outboard of the suede fascia.
        def post(t):
            x, y, z = wind(1, t, s)
            return Vector((x - 17 - 12 * (1 - t), y - 6, z - s * 17))

        pts = [post(t) for t in vals(0, 1, 23)]
        tube(
            B,
            "Cabin_A_Pillar",
            carbon,
            pts,
            [24 + 18 * (1 - i / 23) ** 4 + 5 * (i / 23) ** 4 for i in range(24)],
            20,
        )
        flared = []
        for t in vals(0, 1, 19):
            y = lerp(671, 855, t)
            # Tangency with the main pillar starts above the waist.
            n = clip((y - 773) / 258)
            p = post(n)
            r = 1 - ease((y - 714) / 90)
            w = 12 + 84 * r
            z = abs(p.z) - 19 * r
            flared.append(
                [(x, y, z * s) for x, z in loop2(p.x + 41 * r, z, w, 11 + 48 * r, 0.75, 36)]
            )
        sweep(B, "Dash_Pillar_Return", carbon, flared, 36)
        # A broader escutcheon at each end, a tapered ivory grip, and two
        # recessed screws. A small gap separates the centre from its support.
        path = []
        for t, offset in [
            (0.22, 16),
            (0.24, 23),
            (0.29, 34),
            (0.4, 45),
            (0.61, 47),
            (0.76, 44),
            (0.88, 35),
            (0.935, 30),
            (0.958, 18),
        ]:
            path.append(post(t) + Vector((-offset, 0, -s * offset * 0.34)))
        tube(B, "Pillar_Grab_Handle", ceramic, path, [11, 16, 19, 18, 16, 18, 22, 22, 16], 20)
        for p in (path[1], path[-2]):
            axis = Vector((-1, 0, -0.36 * s)).normalized()
            cyl(B, "Pillar_Grip_Insert__", gun, p + axis * 16, p + axis * 23, 5.6, 22)
            cyl(B, "Pillar_Grip_Bolt__", ink, p + axis * 22, p + axis * 24, 3.8, 6)
        # Header runs under the windshield top edge. Keep these fittings
        # with the stationary frame when the removable roof is taken off.
        span = [Vector(wind(u, 1, s)) + Vector((-16, -18, -s * 5)) for u in vals(0, 1, 66)]
        tube(B, "Cabin_Windscreen_Header", carbon, span, 24, 18)
        tube(B, "Header_Screen_Welt", welt, [p + Vector((14, -9, 0)) for p in span], 5, 10)
        for t in (0.42, 0.8):
            p = Vector(wind(t, 1, s)) + Vector((-29, -18, 0))
            box(B, "Header_Striker__", black, p, (46, 31, 53), 6)
            cyl(
                B,
                "Header_Striker_Hinge__",
                gun,
                p + Vector((-23, -9, -18)),
                p + Vector((-23, -9, 18)),
                5,
                16,
            )
        grid(
            R,
            "Headliner_Header",
            carbon,
            [
                [
                    inside(wind(u, 1, s)[0] - d, u, s, h)
                    for d, h in [
                        (106, 15),
                        (95, 21),
                        (81, 24),
                        (65, 29),
                        (42, 28),
                        (24, 17),
                        (5, 8),
                    ]
                ]
                for u in vals(0, 1, 63)
            ],
            s > 0,
        )
        # Short folding visors, slightly upswept at their inner ends.
        visor = []
        for z, r in [(123, 5), (132, 18), (162, 37), (262, 37), (298, 30), (310, 9)]:
            x, y, _ = wind(z / 513, 1, s)
            visor.append([(a, b, z * s) for a, b in loop2(x - 68, y - 39, r, 8, 0.56, 22)])
        sweep(B, "Cabin_Visor", ceramic, visor, 22)
        box(B, "Visor_Slide__", welt, (500, 978, s * 222), (22, 7, 56), 3)
    header_rows = [
        [(x, y, z) for x, z in loop2(551, 0, dx, dz, 0.65, 36)]
        for y, dx, dz in [(1027, 61, 126), (991, 88, 139), (979, 75, 134), (973, 53, 117)]
    ]
    sweep(B, "Header_Map_Module", ink, header_rows, 36)
    for z in (-73, 73):
        box(B, "Header_Map_Lamp__", ceramic, (533, 973, z), (31, 4, 43), 1.9)
        box(B, "Header_Map_Lens__", white, (533, 971, z), (26, 3, 36), 1.4)
    for z in (-17, 17):
        box(B, "Header_Switch__", gun, (540, 971, z), (27, 5, 21), 2.4)


def build():
    canopy()
    dashboard()
    footwells()
