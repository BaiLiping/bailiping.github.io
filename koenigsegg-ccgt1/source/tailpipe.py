"""CCGT1 lower rear, in millimetres before the exterior tail correction.

The exhaust is carried on Pivot_Exhaust_System so that its tips leave the
downpipes during the exploded view. All the surrounding carbon tracks the body.
"""
from rear import *

weave = mat("Carbon_twill_valance", "#3b4149", 0.33, 0.33)
roll = mat("Carbon_twill_fence", "#41464d", 0.44, 0.345)
tunnel = mat("Diffuser_duct_shadow", "#090a0d", 0.87, 0.78)
plenum = mat("Diffuser_interior", "#050609", 0.84, 0.94)
slit = mat("Stove_black", "#06070a", 0.67, 0.67)
titanium = mat("Ceramic_tip", "#656a70", 0.72, 0.315)
steel_edge = mat("Rolled_exhaust_mouth", "#9a9da0", 0.79, 0.315)
prism = mat("Reflective_strip", "#971017", 0.33, 0.23, 1, 0.085)
sensor = mat("Proximity_sensor", "#35383c", 0.48, 0.3)
P = "Pivot_Exhaust_System"
TRACK = 566
HEIGHT = 277
RIM = 60


def outlets(s):
    """Double-walled tube with six real axial openings behind the face ring."""

    def radial(x, r, a):
        return (x, HEIGHT + r * cos(a), s * (TRACK + r * sin(a)))

    def annulus(name, m, profile, start=0, end=tau, n=56):
        grid(
            P,
            "Exhaust_" + name + "__tip",
            m,
            [[radial(x, r, a) for a in vals(start, end, n)] for x, r in profile],
            s > 0,
        )

    # The dark convoluted inlet fades into the centre of the output. The
    # almost-black liner keeps the external heat shield and inlet cap occluded.
    annulus(
        "Tip",
        barrel,
        [(-1976, 50), (-2010, 51), (-2084, 50), (-2102, 49), (-2109, 48), (-2113, 46), (-2114, 43)],
    )
    annulus("Bore", plenum, [(-2114, 43), (-2109, 41), (-2080, 39.5), (-2079, 38), (-2079, 0.1)])
    annulus(
        "Rim_Inner",
        steel_edge,
        [(-2105, 49), (-2112, 48), (-2115, 47), (-2116, 45), (-2115, 43), (-2114, 42)],
    )
    annulus(
        "Outlet",
        carbon,
        [(-1928, 50), (-1960, 56), (-2018, 58), (-2070, 57), (-2088, 55), (-2090, 52)],
    )
    annulus("Outlet_band", titanium, [(-2002, 59), (-2005, 60), (-2012, 60), (-2014, 58)])
    # Outer lip rolls forward over a ventilated split ring. Broad cut-outs
    # between the radial webs read as black windows even when seen from above.
    annulus(
        "Rim",
        titanium,
        [
            (-2086, 56),
            (-2089, 59),
            (-2093, 60),
            (-2105, 60),
            (-2108, 59),
            (-2109, 57),
            (-2109, 55),
            (-2105, 54),
            (-2090, 54),
        ],
    )
    annulus("Rim_Lip", steel_edge, [(-2107, 59.5), (-2109, 58), (-2109, 55), (-2107, 54)])
    # Close the annular gap with a recessed black ledge. A highlight runs
    # only along the curved external edge of the opening.
    annulus("Rim_Shadow", slit, [(-2091, 54), (-2091, 49)])
    annulus("Rim_Bead", alloy, [(-2109, 56.5), (-2110, 57.5), (-2109, 58.4)])
    annulus("Rim_Cavity", slit, [(-2090, 54), (-2093, 53), (-2092, 49)])
    for i in range(6):
        a = i * pi / 3
        annulus(
            "Rim_Web",
            barrel,
            [(-2010, 59), (-2021, 60), (-2094, 60), (-2107, 58), (-2110, 54), (-2111, 48)],
            a - 0.053,
            a + 0.053,
            3,
        )
        for t in (a - 0.053, a + 0.053):
            grid(
                P,
                "Exhaust_Rim_Rib__side",
                titanium,
                [
                    [radial(x, r, t) for r in (48, outer)]
                    for x, outer in [(-2011, 59), (-2096, 60), (-2109, 57)]
                ],
                t > a,
            )
        # Radial struts extend forward along the shroud to meet the rear collar.
        annulus(
            "Outlet_Channel",
            slit,
            [(-2030, 58.4), (-2034, 58.4), (-2068, 57.4), (-2088, 55.6)],
            a + 0.10,
            a + 0.92,
            8,
        )
    # Follow the carrier tube. It lies just in front of the visible tip and
    # stays with the main exhaust when the tips are lifted off.
    tube(
        P,
        "Exhaust_Heat_Shield__sleeve",
        plenum,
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


def diffuser(s, apron):
    """Arch and scalloped underwing meet with a small gap below each outlet."""
    # The arch edges peel downward into two curved vertical returns at the
    # exhaust exits, with an inset driver-assistance sensor on either flank.
    arch = [
        (0, 231),
        (95, 231),
        (109, 234),
        (121, 247),
        (145, 299),
        (179, 344),
        (207, 360),
        (255, 366),
        (430, 365),
        (517, 364),
        (563, 361),
        (604, 354),
        (644, 339),
        (677, 315),
        (699, 286),
        (714, 258),
        (723, 253),
        (744, 255),
        (788, 258),
        (824, 264),
        (846, 272),
        (862, 292),
        (890, 326),
        (912, 359),
    ]
    # Parameterise the full upper edge by physical width, preserving the
    # changing shoulder curvature on apron revisions.
    table = [(abs(z), x, y) for x, y, z in [apron(u, 1) for u in vals(0, 1, 125)]]
    span = table[-1][0]

    def upper(z):
        target = min(span, z)
        i = 0
        while i < len(table) - 2 and table[i + 1][0] < target:
            i += 1
        z1, x1, y1 = table[i]
        z2, x2, y2 = table[i + 1]
        f = (target - z1) / max(z2 - z1, 0.0001)
        return lerp(x1, x2, f), lerp(y1, y2, f)

    # Interpolate distinct X stations and slope smoothly around the external corner.
    def geometry(z, y):
        x0, y0 = upper(z)
        h = interp(
            [
                (230, -2127),
                (259, -2146),
                (307, -2153),
                (344, -2157),
                (383, -2157),
                (397, -2152),
                (411, -2155),
                (419, -2157),
                (432, -2158),
                (448, -2156),
                (456, -2146),
                (461, -2133),
                (471, -2124),
                (478, -2123),
            ],
            y,
        )
        # The curvature breaks immediately ahead of the side reflector pocket.
        depth = 38 * (z / span) ** 2 + 114 * (z / span) ** 5
        h += depth + ease((z - 715) / 158) * (7 + 25 * ease((410 - y) / 145))
        h += 18 * ease((z - 585) / 200) * ease((419 - y) / 14)
        h += 9 * ease((z - 233) / 305) * ease((407 - y) / 22)
        h += 31 * ease((z - 805) / 68) * ease((y - 280) / 71)
        return lerp(x0, h, ease((y0 - y) / 24))

    # A true cavity under the number plate. The small strakes at either side
    # taper in to the lip, keeping the passage dark along its entire depth.
    def centre_w(y):
        return interp(
            [(231, 103), (246, 111), (275, 122), (290, 126), (298, 125), (305, 118), (308, 107)], y
        )

    def val(z, y, d=0):
        return (geometry(z, y) + d, y, s * z)

    def mouth(z):
        return interp(
            [
                (0, 308),
                (102, 308),
                (110, 307),
                (118, 305),
                (124, 301),
                (126, 293),
                (130, 272),
                (134, 265),
            ],
            z,
        )

    # Use common height knots above the curved arch for the rolled shoulders.
    zs = sorted(
        set(
            vals(0, 738, 98)
            + [
                107,
                112,
                118,
                123,
                126,
                133,
                141,
                152,
                163,
                173,
                196,
                226,
                682,
                704,
                714,
                721,
                730,
                738,
            ]
        )
    )

    def outer_bottom(z):
        if z > 126:
            return interp(arch, z)
        return mouth(z)

    def fascia(z):
        y0 = upper(z)[1]
        hi = [
            val(z, y)
            for y in [y0, 475, 471, 466, 462, 459, 456, 451, 446, 436, 427, 422, 419, 416, 413]
        ]
        lo = [
            val(z, lerp(413, outer_bottom(z), t))
            for t in [0.03, 0.08, 0.14, 0.22, 0.33, 0.46, 0.58, 0.71, 0.83, 0.9, 0.95, 0.98, 1]
        ]
        return hi + lo

    grid(B, "Diffuser_Upper__shell", weave, [fascia(z) for z in zs if z <= 126], s > 0)
    grid(
        B,
        "Diffuser_Upper__shell",
        weave,
        [fascia(z) if z > 126 else fascia(126.001) for z in zs if z >= 126],
        s > 0,
    )
    # Bridge the small overhang around the curved lower central corners.
    inner = [(z, mouth(z)) for z in zs if z <= 126] + [
        (centre_w(y), y) for y in (286, 277, 264, 248, 237, 232)
    ]
    lower_rows = []
    for z, y in inner:
        p = val(z, y)
        lower_rows.append(
            [p, (p[0] + 5, y - 4, s * z), (p[0] + 20, y - 5, s * z), (-2011, y - 7, s * z)]
        )
    grid(B, "Diffuser_Centre_Mouth__lower", tunnel, lower_rows, s > 0)
    # Taper the outer sides of the centre duct to the two rolled returns.
    corner = inner[-7:]

    def post(z, y):
        end = interp([(231, 103), (246, 119), (258, 124), (267, 126), (293, 126)], y)
        return [val(lerp(z, end, t), y) for t in vals(0, 1, 6)]

    grid(B, "Diffuser_Centre_Flare__web", weave, [post(z, y) for z, y in corner], s < 0)
    grid(
        B,
        "Diffuser_Centre_Flare__web",
        weave,
        [[val(126, y), val(126.01, y, -0.8)] for z, y in corner[:4]],
        s < 0,
    )
    # Arch liner and the real return over the exhaust pipes. The transition at
    # the outer tip is curved around the shroud, leaving the rear tread clear.
    arc_z = sorted(
        set([z for z in zs if z >= 126] + [750, 770, 785, 801, 818, 832, 843, 852, 860, span])
    )

    def fold(z):
        h = interp(arch, z)
        x = geometry(z, h)
        return [
            (x + u, h + v, s * z)
            for u, v in [(0, 0), (4, -4), (11, -6), (25, -7), (49, -8), (85, -6)]
        ]

    grid(B, "Diffuser_Tunnel__return", satin, [fold(z) for z in arc_z], s > 0)

    # The top slot is deep black, with a narrow polished edge and eased ends.
    def slot(z, t):
        y = 476 - t * (21 - 19 * ease((z - 644) / 57))
        return val(z, y, -3)

    patch(B, "Diffuser_Airslot__mouth", plenum, slot, vals(230, 702, 46), vals(0, 1, 7), s > 0)
    line(B, "Diffuser_Airslot_Lip__rib", roll, lambda z: slot(z, 1), vals(230, 702, 52), 1.6)
    # Surround each slotted light by a recessed curved pocket in the bumper.
    zv = sorted(set(vals(738, span, 26) + [741, 745, 748, 753, 825, 830, 833, 837]))
    grid(B, "Diffuser_Upper_Corner__fascia", weave, [fascia(z)[:15] for z in zv], s > 0)
    # Hollow opening from y=272 to 409, z=748 to 834; cap it with a curved
    # moulded liner and retain the actual lamp assembly below the local skin.
    left = 748
    right = 834
    for arr in ([z for z in zv if z <= left], [z for z in zv if z >= right]):
        grid(
            B,
            "Diffuser_Quarter__skin",
            weave,
            [[val(z, y) for y in [413] + vals(409, 272, 18) + [interp(arch, z)]] for z in arr],
            s > 0,
        )
    zi = [z for z in zv if left <= z <= right]
    grid(
        B,
        "Diffuser_Reflector_Crown__return",
        weave,
        [[val(z, 413), val(z, 409)] for z in zi],
        s > 0,
    )
    grid(
        B,
        "Diffuser_Reflector_Shoulder__return",
        weave,
        [[val(z, 272), val(z, interp(arch, z))] for z in zi],
        s > 0,
    )

    # The vertical rear wall of the pocket is nearly square to the road.
    # It comes back toward the surface at the outboard edge.
    def surround(z, y, d):
        x = -1958 + 0.25 * (z - 802) + 0.014 * (350 - y)
        return (x - d, y, s * z)

    outline = (
        [(z, 409) for z in zi]
        + [(right, y) for y in vals(409, 272, 18)[1:]]
        + [(z, 272) for z in zi[-2::-1]]
        + [(left, y) for y in vals(272, 409, 18)[1:]]
    )
    rows = []
    for z, y in outline:
        top = Vector(val(z, y))
        # Soften the four inside corners of the machined recess.
        q = abs((y - 340.5) / 68.5) ** 8 * abs((z - 791) / 43) ** 8
        local = Vector(
            surround(798 + (z - 791) * (0.781 - 0.10 * q), 340 + (y - 340) * (0.976 - 0.06 * q), 0)
        )
        rows.append([top, top.lerp(local, 0.12) + Vector((-1, 0, 0)), top.lerp(local, 0.75), local])
    grid(B, "Diffuser_Reflector_Lip__pocket", satin, rows, s < 0)
    inset(
        B,
        "Diffuser_Reflector_Housing__cavity",
        plenum,
        loop2(798, 340, 36, 68, 0.22, 32),
        surround,
        1,
        1.8,
        liner,
        s < 0,
    )
    for j in range(8):
        line(
            B,
            "Diffuser_Vertical_Vent__rib",
            roll,
            lambda z: surround(z, 283 + 16 * j, 4),
            [768, 795],
            2.1,
        )
    inset(
        B,
        "Diffuser_Reflector_Seal__seal",
        slit,
        loop2(811, 340, 15, 67, 0.4, 32),
        surround,
        4,
        1.7,
        edge,
        s < 0,
    )
    inset(
        B,
        "Diffuser_Reflector__lens",
        prism,
        loop2(811, 340, 11, 62, 0.39, 32),
        surround,
        7,
        1.5,
        glassred,
        s < 0,
    )
    for i in range(24):
        line(
            B,
            "Diffuser_Reflector_Optics__flute",
            glassred,
            lambda z: surround(z, 283 + 5 * i, 7.6),
            [802, 820],
            0.56,
        )
    # An outer shoulder curves back to the wheel arch and tucks inward below
    # the marker. It follows the original sill station until the rear of the tyre.
    vv = [0, 0.03, 0.08, 0.15, 0.25, 0.35, 0.55, 0.72, 0.84, 0.97, 1]
    wallrows = []
    x1, _, z1 = wall(-1810, 1, s)
    end = x1 + 12 + tail_shift(x1 + 12, 478, z1)
    for t in vv:
        h = lerp(478, interp(arch, span), t)
        x, y, z = val(span, h)
        X = x + tail_shift(x, y, z)
        row = []
        for u in vals(0, 1, 18):
            # Match the lower shoulder surface in exterior.shell at t=0.
            length = lerp(X, end + 12 * t, u)
            width = lerp(abs(z), abs(z1) - 32 - 104 * ease(t), u)
            width += (10 + 8 * sin(pi * t)) * sin(pi * u)
            height = lerp(h, lerp(478, 282, t), u)
            row.append(tail_point(length, height, s * width))
        wallrows.append(row)
    grid(B, "Diffuser_Wheel_Return__cheek", satin, wallrows, s < 0)
    grid(
        B,
        "Diffuser_Wheel_Lower_Lip__corner",
        tunnel,
        [
            [a, (a[0], a[1] - 9, a[2] - s * 25), (a[0], a[1] - 6, a[2] - s * 120)]
            for a in wallrows[-1]
        ],
        s > 0,
    )
    for z, y in [(411, 437), (833, 442)]:
        c = Vector(val(z, y))
        normal = Vector((-1, 0, s * (geometry(z + 1, y) - geometry(z - 1, y)) * 0.5)).normalized()
        cyl(B, "Diffuser_Sensor__socket", sensor, c - normal * 3, c + normal * 2, 10.5, 20)
        torus(B, "Diffuser_Sensor_Ring__ring", satin, c + normal * 2, 10.5, 1.05, normal, 20, 5)
    underwing(s)


def underwing(s):
    # A thin continuous lip runs below the two pipes, turns through a radius
    # onto the vertical end fences and finishes on a small horizontal foot.
    def upper(z):
        d = abs(z - TRACK)
        y = 229
        if d < 58:
            y -= 23 * (1 - (d / 58) ** 2) ** 1.11
        return y

    def depth(z):
        return 17 - 9 * ease((z - 432) / 76) * ease((672 - z) / 67) + 13 * ease((106 - z) / 32)

    def back(z):
        return -2239 + 10 * ease((z - 623) / 129)

    stations = sorted(
        set(
            vals(0, 707, 100)
            + [TRACK + i for i in (-59, -56, -49, -40, -27, 0, 27, 40, 49, 56, 59)]
            + [708, 710]
        )
    )

    def tray(z, t):
        x = lerp(-1754, back(z), t)
        y = lerp(119.0, upper(z), t * (0.55 + 0.45 * t))
        h = lerp(16, depth(z), t * t)
        return (x, y, z * s), (x, y - h, z * s)

    for k, m in [(0, tunnel), (1, plenum)]:
        patch(
            B,
            "Diffuser_Ramp__deck",
            m,
            lambda z, t: tray(z, t)[k],
            stations,
            vals(0, 1, 16),
            s * (1 - 2 * k) > 0,
        )
    grid(B, "Diffuser_Lip__fascia", roll, [list(tray(z, 1)) for z in stations], s < 0)
    line(B, "Diffuser_Lip_Bead__edge", satin, lambda z: tray(z, 1)[0], stations, 1.3)
    # Centre reverse light recessed in the bottom of the small lip.
    box(B, "Diffuser_Centre_Marker__slot", barrel, (-2238, 208, 15 * s), (5, 9, 30), 1.75)
    for z in (4, 12, 20, 28):
        box(B, "Diffuser_Marker_Lens__prism", metal, (-2241, 208, z * s), (2, 5, 5), 0.8)

    # Endplates taper over the extension of the underfloor.
    def corner(t):
        (x, h, z), (_, h1, _) = tray(710, t)
        m = lerp(87, 64, t * t)
        r = lerp(5, 28, t * t)
        thickness = h - h1
        radius = r + thickness
        z1 = 710 + r
        y1 = h1 - r
        extent = y1 - m
        # The lower shoe is small when it starts near the flat portion.
        toe = min(10, max(1, extent * 0.2))
        rows = [((x, lerp(h1, h, j), z)) for j in (0, 1)]
        for a in vals(0, pi / 2, 10)[1:]:
            rows.append((x, h - radius * (1 - cos(a)), s * (710 + radius * sin(a))))
        rows += [(x, lerp(y1, m + toe, k), s * (z1 + thickness)) for k in (0.2, 0.45, 0.75, 1)]
        rows += [
            (x, m + toe - toe * sin(a), s * (z1 + thickness + toe * (1 - cos(a))))
            for a in vals(0, pi / 2, 6)[1:]
        ]
        rows += [
            (x, m, s * (z1 + thickness + toe + 13)),
            (x, m - 4, s * (z1 + thickness + toe + 13)),
        ]
        rows += [
            (
                x,
                m - 4 + (toe + 4) * (1 - sin(a)),
                s * (z1 + thickness + toe - (toe + thickness) * cos(a)),
            )
            for a in vals(pi / 2, 0, 6)
        ]
        rows += [(x, lerp(m + toe, y1, k), s * z1) for k in (0.25, 0.5, 0.75, 1)]
        rows += [
            (x, h1 - r * (1 - cos(a)), s * (710 + r * sin(a))) for a in vals(pi / 2, 0, 10)[1:]
        ]
        return rows

    profile = [corner(t) for t in vals(0.25, 1, 18)]
    grid(B, "Diffuser_Outer_Shoe__lip", under, profile, s < 0)
    mesh(B, "Diffuser_Outer_End__cap", roll, profile[-1][:-1], [list(range(len(profile[-1]) - 1))])
    line(B, "Diffuser_Outer_Fence__return", under, lambda t: corner(t)[13], vals(0.25, 1, 17), 1.65)
    # Centre fences are thinner than the endplates. The small tabs just inside
    # the edge are visible in the studio rear image.
    z = 359
    outer = [(-2239, 59), (-2203, 63), (-2090, 76), (-1910, 88), (-1770, 102)]
    face = outer + [(tray(z, t)[1][0], tray(z, t)[1][1] + 2) for t in vals(0.01, 1, 14)]
    slab(
        B,
        "Diffuser_Strake__fence",
        under,
        [(x, y, s * (z - 2.8)) for x, y in face],
        (0, 0, 5.6 * s),
    )
    line(B, "Diffuser_Strake_Bead__edge", roll, lambda y: (-2239, y, s * z), [59, 210], 3.1)
    slab(
        B,
        "Diffuser_Strake_Tab__lug",
        satin,
        [(-2105, y, s * v) for y, v in [(122, 362), (139, 396), (155, 396), (154, 362)]],
        (105, 0, 0),
    )

    # Shield the back of the tunnel. Set these ahead of the visible arch,
    # leaving a clear rounded opening for each tailpipe.
    def tunnel_point(z, y):
        return (-2129 + 100 * ease((z - 417) / 95) + 70 * ease((z - 560) / 134), y, s * z)

    patch(
        B,
        "Diffuser_Tunnel_Back__liner",
        tunnel,
        tunnel_point,
        vals(0, 713, 65),
        vals(180, 362, 7),
        s > 0,
    )
    # Recessed, swept housing clears the tube and follows the curved opening.
    patch(
        B,
        "Diffuser_Exhaust_Shroud__liner",
        liner,
        lambda a, t: (
            -2045 - 59 * t,
            277 + (84 - 11 * t) * cos(a),
            s * (566 + (87 - 14 * t) * sin(a)),
        ),
        vals(-1.88, 1.71, 38),
        vals(0, 1, 6),
        s > 0,
    )
    grid(
        B,
        "Diffuser_Centre_Mouth_Floor__floor",
        tunnel,
        [[(-2140, 234, s * w), (-2080, 216, s * w)] for w in (0, 110)],
        s > 0,
    )
    grid(
        B,
        "Diffuser_Tunnel_Side__wall",
        tunnel,
        [[(x, y, s * 717) for y in (135, 268)] for x in (-1845, -2030)],
        s > 0,
    )
    grid(
        B,
        "Diffuser_Undertray__shadow",
        plenum,
        [[(-1797, 106, s * u), (-1844, 477, s * u)] for u in vals(0, 714, 18)],
        s > 0,
    )
