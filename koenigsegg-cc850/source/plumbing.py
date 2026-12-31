"""CC850 accessory-drive and turbo plumbing. Unseen routes use the V8 family as a guide."""
from engine_parts import *
from loom import jacket, crimp, at_x

wrap = mat("Heat blanket gold", "#a5824e", 0.72, 0.447)
wrap_edge = mat("Heat blanket seam", "#c5ac7e", 0.63, 0.43)
oxide = mat("Inconel oxide", "#745e55", 0.74, 0.35)
redline = mat("Lead lock", "#b32c17", 0.058, 0.42)
cast = mat("Sand cast housing", "#797974", 0.6, 0.416)


def union(name, anchor, d, r, body=silver):
    axis = normalized(d)
    for k, f, t, m, n in [
        (0, 1.34, 0.59, titanium, 24),
        (0.48, 1.31, 0.61, rubber, 20),
        (1.12, 1.57, 0.96, body, 6),
        (1.76, 1.21, 0.47, steel, 24),
        (2.12, 1.15, 0.42, ink, 18),
        (2.54, 1.26, 0.62, body, 20),
        (3.1, 1.14, 0.36, grey, 20),
    ]:
        ring(name, m, anchor + axis * r * k, axis, f * r, t * r, E, n)
    return anchor + axis * 3.1 * r


def terminal(name, q, n, r):
    n = normalized(n)
    for k, f, w, m, count in [
        (0, 1.33, 1.48, black, 20),
        (0.85, 1.41, 0.2, orange, 20),
        (1.36, 1.44, 0.78, grey, 12),
        (1.99, 1.24, 0.59, black, 16),
        (2.57, 0.94, 0.75, rubber, 18),
    ]:
        ring(name, m, q + n * k * r, n, r * f, w * r, E, count)
    for k in range(5):
        torus(
            E,
            name + "_Bellows__",
            rubber,
            q + n * (2.88 + 0.225 * k) * r,
            0.81 * r,
            0.13 * r,
            n,
            15,
            6,
        )
    return q + n * r * 3.93


def heat_jacket(s):
    # Insulation follows each header bend. A common flat cover would pass
    # straight through the staggered primaries. Keep both bands on each sweep.
    for j in range(4):
        x = -880 + (j - 1.5) * 104 + s * 11
        bends = [(x, 406, 286 * s), (x, 382, 335 * s), (x, 364, 366 * s)]
        bends += [
            [(x - 2, 338, 383 * s), (-1078, 307, 391 * s), (-1100, 291, 414 * s)],
            [(x - 2, 329, 406 * s), (x - 20, 296, 440 * s), (-995, 284, 446 * s)],
            [(x - 1, 345, 422 * s), (x - 5, 305, 469 * s), (x - 31, 271, 485 * s)],
            [(x + 11, 339, 421 * s), (x + 17, 304, 475 * s), (x + 3, 271, 510 * s)],
        ][j]
        route = curve(bends, 12)[7 : 45 + j * 2]
        radius = [
            26.84 + 0.7 * sin(1.94 * i) + 0.43 * sin(0.7 * i + j)
            for i in range(len(route))
        ]
        tube(E, "V8_Exhaust_Blanket__", wrap, route, radius, 24)
        seam = []
        tiepoint = []
        for i, c in enumerate(route):
            tangent = normalized(
                route[min(len(route) - 1, i + 1)] - route[max(0, i - 1)]
            )
            a = normalized(tangent.cross(X))
            u = normalized(tangent.cross(a))
            if a.dot(Z * s) < 0:
                a.negate()
            if u.dot(X) < 0:
                u.negate()
            base = c + (a * 0.85 + u * 0.526) * (radius[i] + 0.28)
            seam.append(base)
            tiepoint.append(base + (-1 if i % 2 else 1) * (a * 0.52 - u * 0.85) * 1.9)
        tube(E, "V8_Exhaust_Seal__", oxide, seam, 1.26, 7)
        tube(E, "V8_Exhaust_Lacing__", wrap_edge, tiepoint, 0.59, 6)
        for t in (0.056, 0.935):
            c, d = station(route, t)
            ring("V8_Exhaust_Band", satin, c, d, 28.28, 7, E, 24)
            for k in (-1, 1):
                torus(
                    E, "V8_Exhaust_Hem__", steel, c + d * k * 3.1, 28.37, 0.64, d, 24, 6
                )


def turbo(s):
    z = s * Z

    def p(x, y, w):
        return vec((x, y, w * s))

    # Crimped transmitter and a return with two articulated bends on the turbo.
    a = union("Turbo_Union", p(-1127, 474, 509), Y, 7.53)
    b = union("Turbo_Union", p(-742, 433, 327), z, 7.53)
    feed = jacket(
        "Turbo_Oil_Feed",
        [
            a,
            p(-1134, 518, 519),
            p(-1114, 541, 534),
            p(-1034, 548, 558),
            p(-944, 546, 565),
            p(-867, 536, 563),
            p(-825, 509, 441),
            p(-770, 445, 377),
            p(-743, 433, 363),
            b,
        ],
        6.9,
    )
    for t in [0.071, 0.284, 0.54, 0.87]:
        tie("Turbo_Oil_Cuff", feed, t, 7, 8, silver)
    a = union("Coolant_Tee", p(-1114, 456, 525), z, 8.1)
    b = union("Coolant_Tee", p(-736, 404, 279), z, 8.1)
    pipe(
        "Coolant_Hardline",
        [
            a,
            p(-1114, 456, 561),
            p(-1086, 452, 569),
            p(-1027, 483, 565),
            p(-933, 510, 550),
            p(-865, 473, 477),
            p(-816, 451, 374),
            p(-758, 422, 348),
            p(-734, 406, 328),
            b,
        ],
        7.1,
        titanium,
        segments=16,
    )
    # Pressure capsule and heat-protected sensor lead from the exhaust flange.
    q = union("V8_Exhaust_Thermocouple", p(-1191, 410, 523), (-1, 0.35, s), 6.2, zinc)
    c = terminal("Ignition_Thermo_Plug", p(-1171, 473, 311), Y, 6.45)
    sensor = jacket(
        "Ignition_Thermocouple",
        [
            q,
            p(-1220, 438, 552),
            p(-1221, 480, 529),
            p(-1211, 507, 513),
            p(-1194, 521, 464),
            p(-1180, 522, 377),
            p(-1173, 519, 322),
            c,
        ],
        3.24,
    )
    for t in [0.021, 0.064, 0.11, 0.158]:
        tie("Ignition_Thermal_Band", sensor, t, 3.8, 5, titanium)
    tag("Ignition_Thermo", sensor, 0.676, 3.5, 12)
    box(E, "Ignition_Thermo_Block__", black, p(-1166, 481, 305), (32, 24, 28), 5)
    jacket(
        "Ignition_Thermo_Link",
        [p(-1168, 483, 308), p(-1160, 485, 308), p(-1147, 493, 297)],
        5,
    )
    # Separate helical clips and a plated union on the wastegate actuator.
    elbow = union("Turbo_Union", p(-1123, 470, 542), (-0.32, 0.81, 0.45 * s), 5)
    boost = pipe(
        "Turbo_Actuator_Hose",
        [
            elbow,
            p(-1133, 509, 567),
            p(-1103, 526, 587),
            p(-1069, 522, 594),
            p(-1040, 487, 571),
            p(-1044, 449 if s < 0 else 375, 552),
            p(-1052, 472 if s < 0 else 328, 548),
        ],
        4.01,
        rubber,
    )
    for t in [0.02, 0.48, 0.89]:
        tie("Turbo_Hose_Band", boost, t, 4, 5.4, silver)
    sy = -s
    outlet = p(-1052, 402 + 83 * sy, 599)
    u = normalized((0.02, sy * 0.19, s))
    a, b = basis(u)
    for j in range(12):
        t = tau * j / 12
        q = outlet + u * 28 + (a * cos(t) + b * sin(t)) * 33.3
        ring("V8_Turbo_Hose_Ridge", black, q, u, 0.64, 9.4, E, 6)
    # Perforated dark sleeve and recessed lip at the disconnected compressor end.
    for k in range(3):
        torus(
            E,
            "V8_Turbo_Mouth_Seat__",
            grey,
            outlet + u * (37.66 + 0.16 * k),
            26 - 1.6 * k,
            0.49,
            u,
            40,
            5,
        )
    for j in range(34):
        t = tau * j / 34
        q = outlet + u * 38.1 + (a * cos(t) + b * sin(t)) * 26.4
        ring("V8_Turbo_Mouth_Port", ink, q, u, 1.39, 0.51, E, 9)


def rail(s):
    def p(x, y, w):
        return vec((x, y, w * s))

    z = Z * s
    # Ground reference and a low run from the bulkhead feed to the fuel rail.
    a = union("Fuel_Rail_Union", p(-663, 570, 114), X, 8.7)
    b = union("Fuel_Rail_Union", p(-697, 223, 227), z, 8.7)
    line1 = jacket(
        "V8_Fuel_supply",
        [
            a,
            p(-618, 574, 116),
            p(-604, 589, 154),
            p(-603, 591, 211),
            p(-616, 560, 270),
            p(-635, 470, 340),
            p(-646, 371, 355),
            p(-679, 261, 321),
            p(-695, 226, 279),
            b,
        ],
        7.75,
    )
    for t in [0.02, 0.138, 0.47, 0.77, 0.94]:
        tie("Fuel_Rail_Band", line1, t, 7.93, 6, titanium)
    tag("Fuel_Rail_ID", line1, 0.296, 7.8, 13)
    for x in (-1054, -926, -833, -706):
        for d in (-1, 1):
            torus(
                E,
                "Fuel_Rail_Seat__",
                zinc,
                p(x + d * 5.25, 571, 115),
                15.08,
                0.94,
                X,
                22,
                6,
            )
        c = p(x, 571, 115)
        ring("Fuel_Rail_Saddle", satin, c, X, 17, 9.4)
        foot = c - Y * 27 + z * 28
        cyl(E, "Fuel_Rail_Saddle_Leg__", titanium, foot, c + z * 12, 4.66, 11)
        stud("Fuel_Rail_Saddle", foot, Y, 3.15)
    for j in range(4):
        x = -880 + (j - 1.5) * 104 + 11 * s
        base = p(x, 523, 86)
        n = normalized((0, 0.94, -s * 0.34))
        # Delineate the bore, gasket seat and internal butterfly below the rail.
        for r, d, m in [
            (31.9, 18.3, titanium),
            (28.7, 18.71, ink),
            (26.53, 18.78, steel),
            (23.9, 18.86, black),
        ]:
            torus(E, "Runner_Seat__", m, base + n * d, r, 0.82, n, 42, 7)
        ring("Runner_Inner", ink, base + 19.2 * n, n, 23.2, 0.72, E, 46)
        q = base + 20 * n
        cyl(E, "Runner_Spindle__", titanium, q - X * 24, q + X * 24, 1.29, 12)
        for k in (-8, 8):
            stud("Runner_Spindle", q + X * k + n, n, 1.27, E, silver)
    for x in (-1088, -984, -880, -776, -672):
        for sign in (-1, 1):
            az = normalized((0, 1, s))
            im = normalized((0, -1, s))
            q = p(x, 261, 0) + az * 394 + im * (sign * 98)
            ring("V8_Cam_Socket", ink, q, az, 3.53, 0.58, E, 6)


def accessories(takeoff):
    # Moulded multi-way receptacle on the front power unit. The return passes
    # clear of the face of the alternator and the rotating belt.
    q = vec((-624, 394, -203))
    box(E, "Ignition_Power_Block", black, q, (22, 44, 52), 5.41)
    c = terminal("Ignition_Power_Plug", q + X * 9, X, 12)
    centre = vec((-572, 420, -247))
    for j in range(8):
        t = tau * j / 8
        delta = vec((0, cos(t), sin(t))) * 6.41
        pipe(
            "Ignition_Power_Tail",
            [
                c + delta,
                c + X * 12 + delta,
                vec((-559, 401, -224)) + delta,
                centre + delta * 0.54,
            ],
            1.53,
            wires[j],
            segments=8,
        )
    cable = jacket(
        "Ignition_Accessory_Loom",
        [
            centre,
            (-577, 434, -252),
            (-590, 495, -267),
            (-602, 565, -272),
            (-621, 609, -248),
            (-645, 622, -207),
            (-676, 629, -201),
            (-703, 630, -207),
            takeoff,
        ],
        7.69,
    )
    for t in [0.11, 0.47, 0.78]:
        tie("Ignition_Accessory_Band", cable, t, 8.1, 6.3, grey)
    tag("Ignition_Accessory", cable, 0.35, 7.7)
    for x, y, z in [(-593, 511, -274), (-630, 613, -239)]:
        cyl(E, "Ignition_Accessory_Clip__", titanium, (x, y, z), (x - 22, y, z), 4, 14)
        stud("Ignition_Accessory_Clip", (x, y, z), X, 4)
    for s in (-1, 1):
        rail(s)
        turbo(s)
        heat_jacket(s)
