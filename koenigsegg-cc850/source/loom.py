"""CC850 engine harness study. The breakouts and seals share measured spline stations.
Pin counts and colour codes are illustrative. No factory electrical diagram is implied.
"""
from engine_parts import *


def at_x(path, x):
    for a, b in zip(path, path[1:]):
        if abs(b.x - a.x) < 0.001:
            continue
        t = (x - a.x) / (b.x - a.x)
        if 0 <= t <= 1:
            return a.lerp(b, t), normalized(b - a)
    raise ValueError(f"No joint on cable at x={x}")


def jacket(name, points, r, p=E):
    # Arc-length UVs keep the weave attached around bends and during disassembly.
    path = curve(points, 7)
    sides = 16 if r >= 7 else 12
    fabric = bpy.data.materials["Engine loom | braided PET"]
    o = tube(p, name, fabric, path, r, sides)
    uv = o.data.uv_layers.new(name="Jacket")
    dist = [0.0]
    for a, b in zip(path, path[1:]):
        dist.append(dist[-1] + (b - a).length)
    for i, face in enumerate(o.data.polygons):
        if i >= (len(path) - 1) * sides:
            break
        row, col = divmod(i, sides)
        for k, (u, vv) in zip(face.loop_indices, ((0, 0), (1, 0), (1, 1), (0, 1))):
            uv.data[k].uv = (
                (col + u) * max(1, round(tau * r / 10)) / sides,
                dist[row + vv] / 10,
            )
    return path


def crimp(name, c, d, r, m, p=E):
    d = normalized(d)
    for shift, f, w, mt in [
        (-0.3, 1.22, 1.4, black),
        (0.35, 1.12, 0.8, m),
        (0.97, 1.02, 0.52, m),
        (1.54, 0.95, 0.55, m),
        (2, 0.72, 0.44, rubber),
    ]:
        ring(name + "_Gland", mt, c + d * shift * r, d, r * f, w * r, p, 14)


def ground(s):
    # Tinned ground braid between the head stud and the timing-case lug.
    z = Z * s
    n = normalized(Y + z)
    a = vec((-672, 466, 339 * s))
    b = vec((-632, 398, 239 * s))
    for point, axis in [(a, n), (b, X)]:
        ring("Ignition_Earth_Eye", copper, point, axis, 10, 3)
        stud("Ignition_Earth", point + axis * 1.6, axis, 5, E, titanium)
    route = curve(
        [
            a,
            (-648, 465, 349 * s),
            (-626, 458, 323 * s),
            (-618, 442, 298 * s),
            (-621, 410, 266 * s),
            b,
        ],
        11,
    )
    for i in range(-5, 6):
        tube(
            E,
            "Ignition_Earth_Braid__",
            silver if i % 2 else titanium,
            [
                q + X * (1.02 * i) + z * (0.6 * sin(0.95 * j + i * pi))
                for j, q in enumerate(route)
            ],
            0.61,
            6,
        )


def coil_module(s, j, c, takeoff):
    z = s * Z
    axis = normalized(Y + z)
    along = normalized(Y - z)

    # The boot sits in the original head bore. Keep the two-level moulding
    # tangent to the carbon cam cover and the short connector facing upward.
    def local(u, t, h):
        return c + u * X + t * along + h * axis

    def perimeter(scale, h):
        return [
            local(x * scale, t * scale, h) for x, t in loop2(0, 0, 21, 26, 0.42, 36)
        ]

    for h, r, w, m in [
        (1, 22.3, 21, rubber),
        (9, 24, 4, ink),
        (15, 21, 8, black),
        (21, 19, 6, grey),
    ]:
        ring("V8_Coil_Wrapper", m, local(0, 0, h), axis, r, w, E, 30)
    skin(
        E,
        "V8_Coil_Cassette__",
        black,
        [
            perimeter(k, h)
            for k, h in [
                (0.69, 16),
                (0.92, 17),
                (1, 19),
                (1, 30),
                (0.95, 33),
                (0.89, 34),
                (0.1, 34),
                (0.001, 34),
            ]
        ],
    )
    tube(E, "V8_Coil_Moulding__", rubber, perimeter(0.996, 25), 1.02, 7, True)
    # Moulded lugs, brass collars and keyed fasteners flank every coil.
    for sign in (-1, 1):
        q = local(sign * 23, -6, 19)
        ring("V8_Coil_Ear", black, q, axis, 7, 18)
        ring("V8_Coil_Spacer", zinc, q + axis * 8.6, axis, 5.6, 2.1)
        stud("V8_Coil_Fixing", q + axis * 9.5, axis, 3.54, E, zinc)
    # Recessed label with the same small shield as the engine cover. The
    # printed number identifies the physical socket in an inspection, not firing order.
    tagplate = loop2(0, -6, 14.7, 12, 0.51, 38)
    inset(
        E,
        "V8_Coil_Medallion__",
        ink,
        tagplate,
        lambda u, v, d: local(u, v, 34.33 + d),
        0,
        0.46,
        grey,
    )
    shield(lambda a, b, d: local(a, b - 6, 34.51 + d), E, "V8_Coil_Crest", 0.344)
    # Polyamide receptacle, polarising ribs and separate secondary lock.
    rotation = (s * pi / 4, 0, 0)

    def brick(label, mt, position, sz, bevel):
        return box(
            E, "Ignition_" + label + "__", mt, local(*position), sz, bevel, rotation
        )

    brick("Socket", grey, (0, 21, 31), (33, 23, 20), 3.4)
    brick("Socket_Ring", ink, (0, 30, 31), (35, 5, 21), 2.1)
    brick("Plug", black, (0, 40, 31), (32, 18, 19), 2.2)
    brick("Latch_Bridge", grey, (0, 35, 42), (14, 17, 3.4), 1.1)
    brick("Keeper", orange if j != 2 else blue, (0, 39.4, 44), (11, 6, 2.6), 0.63)
    for sign in (-1, 1):
        brick("Guide_Rail", ink, (sign * 13, 38, 41), (2.7, 18, 2.5), 0.7)
        brick("Lock_Tab", black, (sign * 16, 30, 33), (2, 8, 7), 0.45)
    for h in (-1, 1):
        brick("Flank_Rib", rubber, (h * 14.1, 22.4, 40.5), (1.2, 11, 1.6), 0.5)
    for k in range(3):
        brick("Grip_Rib", rubber, (0, 38 + k * 1.43, 45.55), (9, 0.59, 0.65), 0.21)
    # Each pin has a rubber seal. The short exposed tails follow a smooth
    # transition to one taped drop on the bank trunk.
    fork = local(3 if j != 3 else -3, 67, 37)
    for k in range(-1, 2):
        socket = local(k * 7.9, 48, 31)
        crimp("Ignition", socket, along, 2.74, orange if k == 0 else rubber)
        pipe(
            "Ignition_Conductor",
            [
                socket + along * 4.8,
                local(7.9 * k, 55, 31.2),
                local(k * 5.7, 58.4, 33.6),
                fork + X * (k * 2.7),
                fork + along * 3 + X * (k * 2.36),
            ],
            1.27,
            wires[[3, 0, 2, 1, 6][(k + 1 + j) % 5]],
            segments=9,
            samples=4,
        )
    branch = jacket(
        "Ignition_Drop",
        [
            fork,
            fork + along * 6 + Y * 2,
            fork.lerp(takeoff, 0.55) + Y * (6 + j) + X * (2 if j % 2 else -3),
            takeoff,
        ],
        4.74,
    )
    boot("Ignition_Strain_Relief", branch, 4.53, count=5)
    ring("Ignition_Branch_Boot", rubber, takeoff, X, 10.48, 20, E, 20)
    for delta in (-10, 10):
        ring("Ignition_Tie", grey, takeoff + X * delta, X, 10.37, 2.3, E, 18)
    # Each break-out has an short identification cuff.
    if j in (0, 2):
        tag("Ignition_Drop", branch, 0.64, 5.75, 6.45)
    assert (branch[-1] - takeoff).length < 0.001


def injector(s, j, x, path):
    z = s * Z
    plug = vec((x, 587, 126 * s))
    box(E, "Injector_Plug__", black, plug, (22, 19, 21), 3.25)
    box(E, "Injector_Seal__", grey, plug + Y * 6, (24.5, 3.45, 22.7), 1)
    box(E, "Injector_Latch__", red, plug + z * 11 + Y * 3, (12.5, 8, 3.2), 1)
    tube(
        E,
        "Injector_Spring_Wire__",
        titanium,
        [
            plug + vec((u, y, t * s))
            for u, y, t in [
                (-12, 7, -4),
                (-12, 4, 10),
                (-9, 2, 12),
                (9, 2, 12),
                (12, 4, 10),
                (12, 7, -4),
            ]
        ],
        0.82,
        7,
    )
    d = -1 if j == 3 else 1
    join, tan = at_x(path, x + 21 * d)
    toe = plug + Y * 10 + z * 3
    fork = toe + Y * 13 + z * 9 + X * (d * 5)
    for h in (-1, 1):
        pt = toe + X * h * 4.65
        crimp("Injector", pt, Y, 2.82, grey)
        pipe(
            "Injector_Conductor",
            [
                pt + Y * 4.21,
                pt + Y * 8 + z * 2,
                fork + X * (h * 2.26),
                fork + X * (h * 2.26 + d * 2) + Y * 0.7,
            ],
            1.26,
            wires[(2 * j + (h + 1) // 2) % len(wires)],
            segments=9,
            samples=5,
        )
    path = jacket(
        "Injector_Lead",
        [fork, fork + X * (d * 3), fork.lerp(join, 0.6) + Y * 3, join],
        4.06,
    )
    boot("Injector_Boot", path, 3.75, count=5)
    ring("Injector_Branch_Boot", rubber, join, tan, 7.88, 14)
    assert (path[-1] - join).length < 0.001


def block_connector(s, bank):
    # The existing forward feed terminates at the bulkhead. Its mating half
    # remains on the tub when the powertrain is separated.
    z = Z * s
    c = vec((-621, 577, 518 * s))
    for a, r, h, m in [
        (-8, 18, 5, ink),
        (-4, 19, 3, red),
        (-1, 19, 3, grey),
        (4, 18, 7, black),
        (9, 17, 5, titanium),
        (12, 14, 2, rubber),
    ]:
        ring("Ignition_Feed_Ring", m, c + X * a, X, r, h, E, 32)
    for j in range(28):
        t = tau * j / 28
        v = Y * cos(t) + z * sin(t)
        cyl(E, "Ignition_Feed_Knurl__", grey, c + v * 18, c + v * 18 + X * 7, 0.82, 7)
    for y0, cnt in [(-6, 4), (0, 5), (6, 4)]:
        for i in range(cnt):
            q = c + X * 13.4 + Y * y0 + z * (i - (cnt - 1) * 0.5) * 5.5
            ring("Ignition_Feed_Grommet", ink, q, X, 2.5, 1.6, E, 12)
            ring("Ignition_Feed_Contact", zinc, q + X * 1.4, X, 1.21, 1.6, E, 10)
    # Back of the multiple connector, cover ribs and split into the two banks.
    hub = vec((-666, 567, s * 341))
    for h in (-1, 1):
        for k in (-1, 1):
            stud(
                "Ignition_Junction",
                hub + X * (h * 31) + Y * 20 + z * (k * 26),
                Y,
                3,
                E,
                silver,
            )
    for i in range(8):
        point = hub + X * (i * 6.2 - 22) + z * 57 - Y * 16
        ring("Ignition_Junction_Gland", rubber, point, z, 2.8, 8, E, 12)
        pipe(
            "Ignition_Junction_Lead",
            [
                point + z * 3,
                point + z * 10,
                point.lerp(hub + z * 78, 0.64) - Y * 5,
                hub + z * 78 - Y * 14,
            ],
            1.29,
            wires[i],
            segments=8,
            samples=4,
        )
    tag("Ignition_Bank", bank, 0.11, 9.3, 14)
    tag("Ignition_Bank", bank, 0.909, 9.3, 11)
    q = hub + vec((2, 21, 0))
    box(E, "Ignition_Module_Plate__", ink, q, (43, 1.2, 22), 0.6)
    typeface(
        E,
        "Ignition_Module_ID__",
        white,
        ("L" if s < 0 else "R") + "   01 – 04",
        4.4,
        lambda u, v, d: q + vec((v, 1.5 + d, u)),
        0.02,
        0,
    )


def bank(s):
    z = Z * s

    def p(x, y, w):
        return vec((x, y, w * s))

    # Upper feed above the cam cover, with the aft end carried to the cam sensor.
    trunk = jacket(
        "Ignition_Loom",
        [
            p(-1147, 493, 297),
            p(-1156, 526, 289),
            p(-1147, 581, 248),
            p(-1126, 619, 215),
            p(-1098, 635, 210),
            p(-1030, 636, 214),
            p(-906, 636, 211),
            p(-790, 634, 212),
            p(-727, 626, 218),
            p(-691, 615, 245),
            p(-675, 599, 291),
            p(-673, 578, 308),
        ],
        9.15,
    )
    for x in (-1090, -975, -864, -776):
        c, n = at_x(trunk, x)
        for off, w, r, m in [
            (0, 13, 10.48, rubber),
            (0, 8, 10.93, titanium),
            (-6, 1.55, 11.02, ink),
            (6, 1.55, 11.02, ink),
        ]:
            ring("Ignition_P_Clip", m, c + n * off, n, r, w)
        toe = c - Y * 28 - z * 15
        tube(
            E,
            "Ignition_Stand__",
            titanium,
            [c - Y * 10, c - Y * 19 - z * 2, toe],
            3.72,
            10,
        )
        stud("Ignition_Stand", toe, Y, 3.6, E, silver)
    for t in [0.20, 0.385, 0.57, 0.79]:
        tie("Ignition_Wrap", trunk, t, 9.3, 4)
    inject = jacket(
        "Injector_Loom",
        [
            p(-1083, 596, 118),
            p(-1057, 601, 117),
            p(-952, 602, 117),
            p(-790, 601, 117),
            p(-687, 602, 119),
            p(-652, 621, 144),
            p(-632, 626, 202),
            p(-620, 604, 256),
            p(-629, 573, 310),
        ],
        6.6,
    )
    for t in [0.055, 0.23, 0.38, 0.55, 0.68, 0.91]:
        tie("Injector_Band", inject, t, 6.6, 4)
    tag("Injector_Loom", inject, 0.778, 6.7, 10)
    for j in range(4):
        x = -880 + (j - 1.5) * 104 + s * 11
        takeoff, _ = at_x(trunk, x + (-24 if j == 3 else 18))
        coil_module(s, j, p(x, 523, 262), takeoff)
        injector(s, j, x, inject)
    # Carry the sensor lead back along the cam end.
    root, n = at_x(trunk, -989 if s == -1 else -841)
    joint = root + vec((-32, 14, -3 * s))
    end = vec((-1127, 579, 180 * s))
    wire = pipe(
        "Cam_Signal_Run",
        [
            root,
            joint,
            (-1051, 645, 190 * s),
            (-1099, 642, 183 * s),
            (-1120, 624, 178 * s),
            end,
        ],
        3.72,
        black,
    )
    tie("Cam_Signal_Retainer", wire, 0.81, 4, 5, silver)
    crimp("Cam_Signal", end, Y, 5, blue)
    ring("Cam_Signal_Ferrule", satin, end - Y * 3, Y, 7.2, 10)
    block_connector(s, trunk)
    # The front accessory plug branches from the same woven trunk.
    if s < 0:
        q, d = at_x(trunk, -720)
        ring("Ignition_Accessory_Tee", rubber, q, d, 10.66, 18)
        return q
    ground(s)


def build():
    replaced = (
        "Ignition_Boot",
        "Ignition_Conductor",
        "Ignition_Plug",
        "Ignition_Socket",
        "Ignition_Tab",
        "Ignition_Loom",
        "Ignition_Retainer",
        "Ignition_Washer",
        "Ignition_Nut",
        "V8_Coil_packs",
        "V8_Coil_plugs",
        "Injector_Loom",
        "Injector_Plug",
        "Injector_Conductor",
        "Injector_Latch",
        "Injector_Lead",
    )
    remove = [
        o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith(replaced)
    ]
    bpy.data.batch_remove(ids=remove)
    for s in (-1, 1):
        stub = pipe(
            "Ignition_Coupler",
            [(-662, 552, 397 * s), (-662, 552, 408 * s), (-662, 552, 417 * s)],
            11.28,
            rubber,
        )
        boot("Ignition_Coupler_Rib", stub, 11.72, count=5)
    left = bank(-1)
    bank(1)
    return left
