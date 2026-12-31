"""CC850 front and rear surfaces fitted to the 2022 factory studio views."""
from joins import *
import optic as light_modules
from mathutils.bvhtree import BVHTree

black = mat("Air passage", "#090c10", 0.04, 0.62)
optic = mat("Projector glass", "#192d41", 0.63, 0.085)
bezel = mat("Anodised bezel", "#323943", 0.62, 0.24)
alloy = mat("Rim aluminium", "#b4bbc6", 0.78, 0.26)
shadow = mat("Grille satin", "#151a1e", 0.44, 0.37)


# The outer leading edge turns under the headlamp before reaching the wheel.
def seam(u):
    return 2165 - 62 * u**2 - 244 * u**6, 370 + 14 * u * u + 76 * u**5, 946 * u


def hood(x, u, s):
    if x <= 1336:
        if u < 0.774:
            w = wind(min(1, u / 0.774), 0, s)
            flare = ease((u - 0.736) / 0.038)
            start = lerp(w[0], 687, flare)
            k = clip((x - 820) / 516)
            X = lerp(start, 1336, k)
            b = top(X, u, s)
            return (
                X,
                lerp(lerp(w[1], top(start, u, s)[1], flare), b[1], ease(k * 1.17)),
                lerp(lerp(w[2], top(start, u, s)[2], flare), b[2], k),
            )
        X = lerp(shoulder_limit(749, u), 1336, (x - 820) / 516)
        X = lerp(X, x, ease((u - 0.8) / 0.2) * ease((x - 820) / 145))
        return top(X, u, s)
    t = (x - 1336) / (2165 - 1336)
    xe, ye, ze = seam(u)
    X = x - (2165 - xe) * clip((x - 1682) / 483) ** 1.39
    # Continuous curvature across the crown, with a higher crest over each tyre.
    k = clip((X - 1336) / (xe - 1336))
    _, h, z0 = top(1336, u, 1)
    z = lerp(z0, ze, ease((X - 1450) / max(100, xe - 1450)))
    crown = interp(
        [
            (0, 0),
            (0.14, 0.062),
            (0.36, 0.195),
            (0.59, 0.388),
            (0.8, 0.637),
            (0.95, 0.873),
            (0.986, 0.946),
            (1, 1),
        ],
        k,
    )
    y = lerp(h, ye, crown)
    y -= 17 * sin(k * pi) * (1 - ease((u - 0.43) / 0.23))
    y += 12 * bell((u - 0.635) / 0.105) * sin(pi * k)
    y -= 8 * bell((u - 0.48 - 0.12 * (1 - k)) / 0.036) * sin(pi * k)
    y -= 24 * bell((u - 0.462) / 0.099) * ease((X - 1338) / 109) * ease((1520 - X) / 56)
    return X, y, s * z


def shoulder(x, t, s):
    X, Y, Z = hood(x, 1, s)
    low = arch(x)
    a = (
        471 + 90 * ease((2115 - x) / 1030)
        if x <= XF
        else 550 - 90 * ease((X - XF) / 559)
    )
    y = lerp(Y, max(a, low), t)
    width = lerp(dims(x)[2], 946, ease((x - 1570) / 480))
    bulge = (width - abs(Z)) * sin(min(1, max(0, (Y - y) / 82)) * pi / 2)
    if x > 1510:
        q = ease((x - 1510) / 161)
        rim = 946 + 41 * (1 - ease((X - 1620) / 239))
        bulge = lerp(bulge, (rim - abs(Z)) * sin(t * pi / 2), q)
    return X, y, Z + s * bulge


def lights(s, ob):
    # Ray cast the optics onto the exact clamshell before cutting the opening.
    tree = BVHTree.FromPolygons(
        [v.co + origins[F] for v in ob.data.vertices],
        [tuple(f.vertices) for f in ob.data.polygons],
    )

    @lru_cache(None)
    def mount(x, z):
        hit = tree.ray_cast(Vector((x, -s * z, 1100)) * 0.001, Vector((0, 0, -1)))[0]
        if hit is None:
            raise ValueError((x, z))
        return 1000 * hit.z

    def lamp(u, t, d=0):
        z = 700 + 173 * u + 14 * t
        x = 1930 - 69 * u - 94 * t - 21 * u * u
        return x, mount(x, z) + d, s * z

    light_modules.headlamp(s, ob, lamp)


def lower_edge(u, t, s):
    # Sculpt the upper grille edge, rolled corner and lower chin together.
    X, Y, Z = seam(u)
    outside = ease((u - 0.429) / 0.155)
    end = 261 - 142 * outside + 27 * ease((u - 0.80) / 0.18)
    depth = interp(
        [(0, 0), (0.09, 3), (0.42, -3), (0.77, -8), (0.88, -12), (0.985, -2), (1, 6)], t
    )
    y = lerp(Y, end, t)
    x = (
        X
        + depth
        - 31 * (1 - outside) * t * t
        - 42 * ease((u - 0.414) / 0.085) * bell((u - 0.53) / 0.105) * t
    )
    z = Z + (8 * t - 21 * t * t) * u
    z += 18 * ease((u - 0.864) / 0.136) * (1 - u) * 7
    return x, y, s * z


def apron(s):
    us = sorted(set(vals(0, 1, 100) + vals(0.407, 0.592, 38)))
    bumper = patch(
        B,
        "Front_Bumper",
        paint,
        lambda u, t: lower_edge(u, t, s),
        us,
        vals(0, 1, 34),
        s < 0,
    )
    line(
        B,
        "Front_Lid_Seam",
        edge,
        lambda u: Vector(lower_edge(u, 0, s)) + Vector((1, 1, 0)),
        us,
        2.05,
    )
    grid(
        B,
        "Front_Apron_Roll",
        paint,
        [
            [
                lower_edge(u, 1, s),
                Vector(lower_edge(u, 1, s)) + Vector((-16, -5, 0)),
                Vector(lower_edge(u, 1, s)) + Vector((-75, -6, 0)),
            ]
            for u in us
        ],
        s < 0,
    )

    # The upper brake slots follow the transverse panel join.
    def slot(a, b, d):
        u = 0.676 + 0.13 * a * (0.96 + 0.04 * b) + 0.01 * b
        x, y, z = lower_edge(u, 0.106 - 0.084 * b, s)
        return x + d, y, z

    light_modules.scoop(bumper, slot, True)

    # Lateral sections join the nose to the forward wheel cut.
    def outline(x, t):
        X, Y, Z = shoulder(x, 1, s)
        a = ease((X - 1682) / 177)
        q = (X - 6 * t * t, lerp(Y, max(arch(x), 145), t), Z + s * (8 * t - 21 * t * t))
        p = lower_edge(1, t, s)
        # Round the corner in plan, preserving the line under the lamps.
        return (q[0] + a * (p[0] - 1859 + 6 * t * t), lerp(q[1], p[1], a), q[2])

    xs = sorted(set(vals(1636, 2165, 100) + vals(1677, 1705, 38)))
    patch(B, "Front_Cheek", paint, outline, xs, vals(0, 1, 18), s > 0)
    line(
        B,
        "Clam_Shutline",
        edge,
        lambda x: Vector(outline(x, 0)) + Vector((0, 0.85, s)),
        xs,
        1.8,
    )

    def lip(u, t):
        z = 981 * u
        q = 2177 - 43 * u**2 - 320 * u**6
        a = lerp(q, 1684 + 33 * u, t)
        return (
            a,
            101 + 6 * ease((u - 0.45) / 0.4) + 6 * t + 43 * ease((u - 0.937) / 0.063),
            s * z,
        )

    patch(B, "Splitter", carbon, lip, vals(0, 1, 95), vals(0, 1, 11), s > 0)
    line(B, "Splitter_Rolled_Edge", bezel, lambda u: lip(u, 0), vals(0, 1, 108), 4.8)
    grid(
        B,
        "Splitter_Lip",
        carbon,
        [
            [
                lip(u, 0),
                Vector(lip(u, 0)) + Vector((-1, -6, 0)),
                Vector(lip(u, 0)) + Vector((-58, -9, 0)),
            ]
            for u in vals(0, 1, 95)
        ],
    )
    patch(
        B,
        "Splitter_Fence",
        carbon,
        lambda t, k: (
            lerp(1710, 1900, t),
            110 + k * (28 + 59 * (1 - ease(t))),
            s * (985 - 15 * t - 12 * t * t - 4 * k),
        ),
        vals(0, 1, 40),
        vals(0, 1, 7),
        s < 0,
    )
    grid(
        B,
        "Wheelhouse_End_Return",
        carbon,
        [
            [
                outline(x, 1),
                Vector(outline(x, 1)) + Vector((4, -3, -s * 28)),
                (outline(x, 1)[0], 112, 890 * s),
            ]
            for x in xs
            if x >= 1704
        ],
        s > 0,
    )
    # Inlet tunnel goes back to the hexagonal screen.
    grid(
        B,
        "Grille_Throat",
        edge,
        [
            [lower_edge(u, 1, s), (2007, lower_edge(u, 1, s)[1] - 4, s * (946 * u))]
            for u in vals(0, 0.61, 56)
        ],
    )
    for i, u in enumerate([0.33, 0.89]):
        x, y, z = lower_edge(u, 0.25, s)
        cyl(B, "Parking_Sensor__", paint, (x - 3, y, z), (x + 1, y, z), 7.8, 24)
        torus(B, "Sensor_ring__", bezel, (x + 1, y, z), 7.3, 0.57, "x", 22, 5)


def front():
    for s in (-1, 1):
        xs = sorted(
            set(
                vals(820, 2165, 112)
                + vals(1336, 2165, 75)
                + [1300 + 382 * cos(pi * i / 72) for i in range(73)]
            )
        )
        us = sorted(
            set(
                vals(0, 1, 100)
                + [0.74, 0.756, 0.773, 0.774, 0.775, 0.98, 0.986, 0.995, 0.999]
            )
        )
        f = patch(F, "Front_Fender", paint, lambda x, u: hood(x, u, s), xs, us, s == 1)
        patch(
            F,
            "Front_Shoulder",
            paint,
            lambda x, t: shoulder(x, t, s),
            xs,
            vals(0, 1, 14),
            s == 1,
        )
        lights(s, f)
        apron(s)

        def vent(a, b, d):
            x = 1460 + 31 * b - 34 * a
            u = 0.456 + 0.074 * a
            X, Y, Z = hood(x, u, s)
            return X, Y + d, Z

        light_modules.scoop(f, vent, False)

    shield(
        lambda z, b, d: Vector(hood(2071 - b, abs(z) / 950, 1 if z > 0 else -1))
        + Vector((d, d + 1, 0)),
        F,
        "Ghost_Shield",
        1,
    )
    box(B, "Grille_Recess", black, (2000, 181, 0), (11, 172, 1110), 5)
    verts = []
    faces = []
    for j in range(-5, 6):
        for i in range(-37, 38):
            z = 15.6 * (i + 0.5 * (j % 2))
            y = 180 + 13.5 * j
            if abs(z) > 542 - 0.87 * (y - 106):
                continue
            base = len(verts)
            for x, r in [(2010, 9), (2011, 7.4), (2003, 7.4)]:
                verts.extend(
                    (x, y + r * cos(k * pi / 3), z + r * sin(k * pi / 3))
                    for k in range(6)
                )
            for k in range(12):
                a = base + k
                b = a + 1 if k % 6 < 5 else a - 5
                faces.append((a, b, b + 6, a + 6))
    mesh(B, "Grille_Honeycomb", bezel, verts, faces)
    for y, r, x in [(337, 8, 2168), (174, 32, 2055)]:
        cyl(B, "Front_Camera_Seat", carbon, (2007, y, 0), (x, y, 0), r, 36)
        ball(B, "Front_Camera_Glass", optic, (x, y, 0), (r * 0.34, r * 0.7, r * 0.7))


def sides():
    for s, tag in [(-1, "L"), (1, "R")]:
        outer_duct(s)
        patch(
            B,
            "Side_Skirt",
            paint,
            lambda x, t: side(x, t, s),
            vals(-940, 820, 142),
            vals(0.82, 1, 22),
            s > 0,
        )
        typeface(
            "Pivot_Door_" + tag,
            "Door_Badge",
            edge,
            "CC850",
            31,
            lambda u, v, d: Vector(side(552 + s * u, 0.079 - v / 545, s))
            + Vector((0, 0, (6 + d) * s)),
            0.04,
            0.21,
        )
        # Flush lower trim rises into the forward arch.
        patch(
            B,
            "Sill_Carbon_Inlay",
            carbon,
            lambda x, t: (
                x,
                106 + (16 + 78 * ease((x - 430) / 290)) * t,
                s * (969 + 13 * ease((x - 440) / 408) - 31 * t),
            ),
            vals(392, 910, 50),
            vals(0, 1, 6),
            s > 0,
        )
        grid(
            B,
            "Sill_Leading_Fillet",
            paint,
            [
                [
                    side(820, t, s),
                    (892, side(820, t, s)[1], s * (964 - 23 * t)),
                    (918, side(820, t, s)[1], s * (971 - 22 * t)),
                ]
                for t in vals(0.3, 1, 26)
            ],
            s < 0,
        )


def tail():
    # The upper fascia of the optical carrier continues into a single full-width
    # painted bumper. Interpolate through the actual perimeter of that panel.
    p = "Pivot_Exhaust_System"
    for s in (-1, 1):

        def bumper(u, t):
            z = 878 * u
            X = -2070 + 42 * u * u + 118 * u**5
            Y = 503 + 23 * ease((u - 0.39) / 0.56)
            q = ease((u - 0.63) / 0.32)
            x = X + interp(
                [
                    (0, 0),
                    (0.12, 0.4),
                    (0.29, 0.7),
                    (0.52, 2.1),
                    (0.76, 11),
                    (0.93, 25),
                    (1, 42),
                ],
                t,
            )
            y = lerp(Y, 361 - 140 * q + 3 * ease((u - 0.91) / 0.09), t)
            return x, y, s * (z - 22 * u * t * t + 6 * u * sin(t * pi))

        patch(B, "Rear_Bumper", paint, bumper, vals(0, 1, 88), vals(0, 1, 30), s < 0)

        def quarter(u, t):
            X, Y, Z = bumper(1, t)
            endY = 526 - 362 * t
            # The rear opening follows the tyre down to the centre line,
            # then turns inboard towards the edge of the carbon tray.
            arch_x = -1756 - 29 * ease(t / 0.45) + 25 * ease((t - 0.52) / 0.48)
            arch_z = 992 + 11 * sin(t * pi) - 18 * t**3
            return (
                lerp(X, arch_x, u) - 17 * sin(pi * u),
                lerp(Y, endY, u) + 28 * sin(pi * u) * t,
                lerp(Z, s * arch_z, u) + s * 19 * sin(pi * u),
            )

        patch(
            B,
            "Rear_Bumper_Return",
            paint,
            quarter,
            vals(0, 1, 22),
            vals(0, 1, 26),
            s < 0,
        )
        import finish

        finish.diffuser(s, bumper, quarter)
        finish.returns(s, quarter)
        tube(
            p,
            "Exhaust_Merge__",
            metal,
            [
                (-1740, 412, 310 * s),
                (-1830, 403, 293 * s),
                (-1905, 341, 221 * s),
                (-1972, 282, 133 * s),
                (-1978, 252, 53 * s),
            ],
            52,
            24,
        )

    def pipe(x, k):
        return [
            (x, 254 + b * k, a * (1 + b * 0.0035) * k)
            for a, b in loop2(0, 0, 117, 64, 0.55, 72)
        ]

    skin(
        p,
        "Exhaust_Outlet",
        bezel,
        [
            pipe(x, k)
            for x, k in [(-1930, 0.86), (-2054, 1.18), (-2113, 1.18), (-2125, 1.1)]
        ],
    )
    skin(
        p,
        "Exhaust_Rim",
        alloy,
        [
            pipe(x, k)
            for x, k in [(-2116, 1.151), (-2125, 1.102), (-2125, 1.04), (-2117, 0.99)]
        ],
    )
    skin(
        p,
        "Exhaust_Bore",
        black,
        [
            pipe(x, k)
            for x, k in [(-2123, 1.062), (-2116, 1), (-2091, 0.95), (-2088, 0.001)]
        ],
    )
    typeface(
        B,
        "Rear_Wordmark",
        edge,
        "Koenigsegg",
        23,
        lambda a, b, d: (-2076 - d, 611 + b, a),
        0.055,
        0.15,
    )

    # Low-profile active spoiler sits in the recess across the engine cover.
    def blade(u, t):
        x = -1949 + 212 * t + 29 * u**6
        return (
            x,
            748 + 55 * t + 9 * sin(t * pi) + 20 * u * u,
            552 * u * (1 - 0.05 * (1 - t)),
        )

    patch(W, "Wing_Blade", paint, blade, vals(-1, 1, 94), vals(0, 1, 25), True)
    patch(
        W,
        "Wing_Underside",
        carbon,
        lambda u, t: Vector(blade(u, t)) + Vector((0, -13, 0)),
        vals(-1, 1, 80),
        vals(0, 1, 12),
    )
    for t in (0, 1):
        grid(
            W,
            "Wing_Edge",
            edge,
            [
                [blade(u, t), Vector(blade(u, t)) + Vector((1, -14, 0))]
                for u in vals(-1, 1, 97)
            ],
        )
    for s in (-1, 1):
        line(W, "Wing_End", edge, lambda t: blade(s, t), vals(0, 1, 24), 2.3)
        cyl(
            W,
            "Wing_Pylon__",
            carbon,
            (-1811, 673, s * 330),
            (-1811, 818, s * 330),
            11,
            18,
        )
        ball(W, "Wing_Joint__", bezel, (-1811, 807, s * 330), (32, 13, 16))
    # The low scoop continues the glass strip. The rear engine window
    # exposes the longitudinal division between the two red air boxes.
    glazing = mat("Rear panel glass", "#162432", 0.47, 0.125)
    for s in (-1, 1):
        patch(
            A,
            "Intake_Cover",
            paint,
            lambda u, t: (
                -422 - 119 * t,
                1079 - 12 * t + 14 * sin(pi * t) - 13 * u**4,
                s * 159 * u,
            ),
            vals(0, 1, 18),
            vals(0, 1, 22),
            s > 0,
        )
        patch(
            A,
            "Roof_Inlet",
            black,
            lambda u, t: (-425, 1041 + 38 * t - 13 * u**4, s * 147 * u),
            vals(0, 1, 28),
            [0, 1],
        )

    def window(u, t, d=0):
        return (
            -518 - 563 * t,
            1052 - 147 * t - 8 * t * t - 9 * u * u + d,
            u * (143 - 52 * t**2),
        )

    patch(A, "Engine_Glass", glazing, window, vals(-1, 1, 48), vals(0, 1, 56), True)
    for s in (-1, 1):
        patch(
            A,
            "Engine_Cover_Insert",
            mat("Red plenum", "#9e2217", 0.36, 0.21),
            lambda u, t: window(u * s, t, 2.4),
            vals(0.04, 0.77, 12),
            vals(0.27, 0.88, 40),
            s > 0,
        )
        line(
            A,
            "Engine_Window_Edge",
            edge,
            lambda t: window(s, t, 2),
            vals(0, 1, 36),
            3.7,
        )
        for t in [0.0, 1.0]:
            line(
                A,
                "Engine_Window_Seal",
                edge,
                lambda u: window(s * u, t, 2),
                vals(0, 1, 17),
                3.3,
            )


def build():
    front()
    sides()
    tail()
