"""Front bumper, cooler inlets, side lights and two-level chin spoiler.

The painted upper cover is swept from the hood/fender shut line to the
bumper shoulder. The lower sweep stops at the actual returns of the
cooling apertures. The corner cheeks and splitter have independent plans.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator
from surface import unit, vec, X, Y, Z, ease, curve, grid_faces, normal_uv, normals
from bonnet import height, leading
from wings import join, shoulder_normal

END = 1267.0
TURN = 796.0
# Shared station s follows the plan arc, increasing outboard and then
# rearward. The last point is the forward edge of the front wheel arch.
stations = [0, 115, 231, 348, 459, 540, 642, 727, 796, 852, 912, 992, 1092, 1174, 1267]
ridge = curve(
    [
        [2246, 0, 441],
        [2242, 115, 442],
        [2229, 230, 445],
        [2208, 345, 450],
        [2177, 450, 457],
        [2143, 520, 462],
        [2091, 605, 467],
        [2039, 674, 470],
        [2004, 731, 471],
        [1962, 771, 470],
        [1907, 807, 467],
        [1833, 843, 462],
        [1740, 877, 456],
        [1660, 895, 465],
        [1573, 911, 491],
    ],
    stations,
)
# The return below the shoulder rolls into the top slot of each inlet.
# The same stations also anchor the fluted side housings.
lip_reference = curve(
    [
        [2226, 0, 334],
        [2223, 110, 334],
        [2212, 226, 335],
        [2195, 334, 337],
        [2179, 411, 339],
        [2173, 437, 340],
        [2171, 444, 341],
        [2170, 448, 345],
        [2169, 451, 353],
        [2168, 454, 369],
        [2166, 458, 384],
        [2164, 464, 394],
        [2159, 472, 400],
        [2153, 484, 403],
        [2131, 516, 407],
        [2083, 600, 417],
        [2034, 672, 426],
        [2008, 711, 431],
        [1998, 727, 431],
        [1995, 735, 427],
        [1992, 744, 414],
        [1986, 749, 418],
        [1957, 782, 424],
        [1905, 817, 425],
        [1834, 854, 426],
        [1740, 885, 430],
        [1660, 901, 434],
        [1590, 912, 443],
    ],
    [
        0,
        110,
        220,
        330,
        405,
        434,
        443,
        449,
        454,
        460,
        466,
        474,
        484,
        499,
        535,
        636,
        723,
        769,
        783,
        790,
        796,
        802,
        852,
        912,
        992,
        1092,
        1174,
        1267,
    ],
    kind=PchipInterpolator,
)

# Sweep a smooth envelope first, then trim the inlet corner in surface
# coordinates. Propagating the small radius of the return through every
# row of the painted skin would leave a vertical kink above the air guide.
side_sweep = curve(
    [
        [2140, 514, 407],
        [2085, 603, 418],
        [2039, 673, 425],
        [1992, 743, 427],
        [1954, 782, 425],
        [1905, 817, 425],
        [1834, 854, 426],
        [1740, 885, 430],
        [1660, 901, 434],
        [1590, 912, 443],
    ],
    [535, 636, 723, 796, 852, 912, 992, 1092, 1174, 1267],
)


def Duct(s, order=0):
    if order:
        return (Duct(s + 0.005) - Duct(s - 0.005)) / 0.01
    s = np.asarray(s)
    a = np.maximum(s, 664.0)
    p = lip_reference(s)
    q = corner(a, np.ones_like(a))
    return p + (q - p) * ease(s, 665.0, 765.0)[..., None]


def top_seam(s):
    s = np.asarray(s)
    t = np.minimum(s, 420.0)
    # A smooth continuation of the bonnet's leading edge.
    y = 0.938 * t
    x = leading(y)
    p = vec(x, y, height(x, y)) + vec(4.0, 0.0, -2.0)
    j = join(np.clip((s - 403) / (END - 403), -0.025, 1.005))
    p += ease(t, 335, 403)[..., None] * vec(-4.0, 0.0, 2.0)
    return p + (j - p) * ease(s, 384, 420)[..., None]


def bezier(a, b, c, d, t):
    t = np.array(t)[..., None]
    return (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t * t * c + t**3 * d


def direction(s):
    t = ridge(s, 1)
    return unit(t[..., [1, 0, 2]] * [1, -1, 0])


def corner(s, t):
    # The character line turns back into the inlet and dies out on the
    # cheek. At the side the skin is one uninterrupted cubic from the
    # fender gap to the top of the wheel-air deflector.
    U = top_seam(s)
    E = side_sweep(s)
    n = shoulder_normal(np.clip((s - 403) / (END - 403), 0, 1))
    u = E - U
    tangent = u - n * (n * u).sum(-1, keepdims=True)
    b = U + 0.425 * tangent
    # Match the cheek's derivative, including the arch return, at E.
    v = (bottom(s) - E) * vec(0.15, 0.16, 0.29) + vec(9.1 * ease(s, 1120, 1267), 3.8, 0.0)
    c = E - v * (0.315 * u[..., 2] / v[..., 2])[..., None]
    end = lip_reference(s)[..., 2]
    # Arc length along the last part of the sweep changes at the turned
    # edge. Keep both sides of that trim on the same polynomial.
    alpha = (end - E[..., 2]) / (3.0 * (E[..., 2] - c[..., 2]))
    return bezier(U, b, c, E, t + alpha * t * t)


def corner_blend(F, s, t, upper):
    a = np.maximum(s, 664.0)
    ratio = 0.64 - 0.094 * ease(a, 1027, 1267)
    v = ratio * t if upper else ratio + (1.0 - ratio) * t
    p = corner(a, v)
    return F + (p - F) * ease(s, 610.0, 798.0)[..., None]


def crown(s, t):
    U = top_seam(s)
    n = direction(s)
    side = ease(s, 680, 1080)
    # The tangent approaching the transverse line turns down through a
    # small molded edge. It flattens into the cheek as it nears the arch.
    R = ridge(s)
    a = R - U
    dz = -a[..., 2]
    first = U + 0.39 * a * vec(1, 1, 0.71 + 0.36 * side)
    t0 = np.clip((s - 403) / (END - 403), 0.0, 1.0)
    start = shoulder_normal(t0)
    steer = first - U
    first -= np.sum(steer * start, axis=-1, keepdims=True) * start * ease(s, 270, 430)[..., None]
    last = R + vec(0, 0, dz * (0.27 + 0.11 * side)) - n * (3.0 + 7 * side)[..., None]
    p = bezier(U, first, last, R, t)
    return corner_blend(p, s, t, True)


def fascia(s, t):
    R = ridge(s)
    E = Duct(s)
    n = direction(s)
    side = ease(s, 412, 707)
    # Slight negative draft immediately under the ridge, then a short
    # straight return. Keep the central beam nearly vertical.
    a = R + (E - R) * vec(0.17, 0.17, 0.24) + n * (1.55 + 2.6 * side)[..., None]
    b = E + (R - E) * vec(0.24, 0.24, 0.31) + n * (2.5 + 3.6 * side)[..., None]
    return corner_blend(bezier(R, a, b, E, t), s, t, False)


def paired(net, s, t):
    u, v = np.meshgrid(s, t)
    return net(u, v)


def shell(car):
    s = np.linspace(0, END, 222)
    s = s[((s < 429.0) | (s > 503.0)) & ((s < 763.0) | (s > 807.0))]
    s = np.sort(np.r_[s, np.arange(430, 504, 2.0), np.arange(764, 807, 2.0)])
    upper = paired(
        crown, s, np.r_[np.linspace(0, 0.82, 18), 0.86, 0.90, 0.934, 0.957, 0.976, 0.989, 1.0]
    )
    lower = paired(fascia, s, np.r_[0, 0.01, 0.024, 0.044, 0.072, 0.11, np.linspace(0.16, 1, 16)])
    car.use("GT3_Body_Shell_Front_Apron")
    skin = np.vstack([upper, lower[1:]])
    # A shallow dart is molded into the outside corner, between the
    # bumper ridge and the upper louver. Two folds meet at its inboard
    # tip. The lower fold opens out into the lip of the cooling slot.
    z = skin[..., 2]

    def roll(x, r=2.3):
        return np.where(x > r, x, np.maximum(0.0, x + r) ** 2 / (4 * r))

    h = 454.0 + 0.105 * (s - 709.0) + 0.00018 * np.maximum(0.0, s - 912.0) ** 2
    low = 430.0 + 4.5 * ease(s, 845.0, 786.0) + 0.00099 * np.maximum(0.0, s - 867.0) ** 2
    low += roll(h - low - 0.395 * (s - 709.0), 8.0)
    low = h - roll(h - low, 5.0)
    z1 = np.minimum(h + 64.0, top_seam(s)[:, 2] - 1.0)
    depth = (roll(z - low) - roll(z - h)) * ease(z, np.maximum(z1, h + 1.0), h)
    angle = 0.58 + 0.81 * ease(s, 710.0, 1040.0)
    fade = ease(s, 682.0, 743.0) * ease(s, 1115.0, 844.0)
    skin -= vec(np.cos(angle), np.sin(angle), 0.0) * (0.303 * fade * depth)[..., None]
    f = grid_faces(*skin.shape[:2])[:, ::-1]
    N = normals(skin.reshape(-1, 3), f).reshape(skin.shape)
    w = ease(s, 326, 430)[:, None]
    t0 = np.clip((s - 403) / (END - 403), 0, 1)
    target = shoulder_normal(t0)
    N[0] = unit(N[0] * (1 - w) + target * w)
    N[:, 0, 1] = 0
    car.layer(car.paint, skin, f, unit(N), mirror=True)
    # Fold the bumper skin behind the visible panel gap. The center section
    # remains on the body as the luggage lid opens.
    p = upper[0]
    D = direction(s)
    car.grid(
        car.paint,
        [
            p,
            p - 0.68 * D - 0.36 * Z,
            p - 1.42 * D - 1.4 * Z,
            p - 2.2 * D - 5.0 * Z,
            p - 4.1 * D - 17.0 * Z,
        ],
        flip=True,
        mirror=True,
    )
    car.grid(
        car.black,
        [p - 3 * D - 5 * Z, p - 10 * D - 9 * Z, p - 15 * D - 33 * Z, p - 68 * D - 39 * Z],
        flip=True,
        mirror=True,
    )
    # Narrow black EPDM gasket between the painted fender and the apron.
    a = np.linspace(0, 1, 152)
    p = join(a)
    out = shoulder_normal(a)
    up = unit(np.cross(out, join(a, 1)))
    car.grid(
        car.seal,
        [
            p + up * h + out * d
            for h, d in [
                (-1.26, -1.0),
                (-0.97, 0.29),
                (-0.52, 0.46),
                (0.6, 0.46),
                (1.0, 0.27),
                (1.24, -1.0),
            ]
        ],
        mirror=True,
    )
    # Recessed seal retained on the fixed cover under the hinged lid.
    y = np.linspace(0.0, 376.0, 97)
    x = leading(y)
    p = vec(x, y, height(x, y))
    car.grid(
        car.seal,
        [p + X * w - Z * z for w, z in [(0.6, 3.0), (1.0, 0.53), (3.8, 1.7), (4.1, 4.2)]],
        mirror=True,
    )
    arch = np.r_[upper[:, -1], lower[1:, -1]]
    car.apron_arc = arch
    car.grid(
        car.paint,
        [
            arch,
            arch - X - 1.8 * Y,
            arch - 4 * X - 3 * Y,
            arch - 5 * X - 16 * Y,
            arch - 3 * X - 34 * Y,
        ],
        mirror=True,
    )
    # Rounded lip just inside the grille. Include the two tight inside
    # corners in the rolled reveal instead of bridging across the duct.
    a = s[s <= TURN]
    D = direction(a)
    p = Duct(a)
    B = -unit(np.cross(D, Duct(a, 1)))
    car.grid(
        car.paint,
        [
            p,
            p + 0.7 * B - 0.2 * D,
            p + 1.45 * B - 1.65 * D,
            p + 1.9 * B - 6 * D,
            p + 2 * B - 13 * D,
        ],
        mirror=True,
    )
    car.grid(car.seal, [p + 1.9 * B - 9 * D, p + 3 * B - 13 * D, p + 3 * B - 72 * D], mirror=True)
    # The original tow eye cover follows the new bumper exactly, including
    # the small amount of curvature close to the ridge.
    name = "GT3_GT3_Front_TowCap_Seam_Black_Duct"
    car.use(name)
    m = car.get(name)[3]
    a = np.linspace(0, 2 * np.pi, 81)
    y = 334 + 22 * np.cos(a)
    z = 414 + 22 * np.sin(a)
    s = y * 1.03
    t = (ridge(s)[:, 2] - z) / 106
    for _ in range(6):
        val = fascia(s, t)
        s += y - val[:, 1]
        t += (val[:, 2] - z) / (ridge(s)[:, 2] - Duct(s)[:, 2])
    q = fascia(s, t)
    q[:, 1] *= -1
    car.pipe(m, q + X * 0.07, 0.76, 8, 1)


# Separate lower cheeks. The outer lip of an inlet runs from the top of
# this patch to the splitter. Its rear edge shares the wheel-arch curve.
bottom = curve(
    [
        [1950, 772, 172],
        [1914, 806, 171],
        [1867, 842, 170],
        [1800, 870, 170],
        [1713, 891, 172],
        [1643, 901, 174],
        [1594, 902, 175],
    ],
    stations[8:],
)


def cheek(s, t):
    a = Duct(s)
    d = bottom(s)
    b = a + (d - a) * vec(0.15, 0.16, 0.29) + vec(0.0, 3.8, 0.0)
    c = d + (a - d) * vec(0.30, 0.26, 0.38) + vec(0.0, 4.7, 0.0)
    p = bezier(a, b, c, d, t)
    p[..., 0] += 8.7 * np.sin(t * np.pi) * ease(s, 1120, 1267)
    return p


def sides(car):
    s = np.linspace(TURN, END, 89)
    p = paired(cheek, s, np.linspace(0, 1, 52))
    car.use("GT3_Body_Shell_Front_Apron")
    car.grid(car.paint, p, flip=True, mirror=True)
    v = p[:, 0]
    car.grid(
        car.paint,
        [
            v,
            v - 1.6 * Y + 0.8 * X,
            v - 3 * Y + 0.2 * X,
            v - 4.2 * Y - 1.9 * X,
            v - 5 * Y - 6 * X,
            v - 6 * Y - 12 * X,
        ],
        mirror=True,
    )
    car.grid(
        car.seal,
        [v - 5 * Y - 10 * X, v - 7 * Y - 15 * X, v - 9 * Y - 31 * X, v - 10 * Y - 60 * X],
        mirror=True,
    )
    car.grid(
        car.paint,
        [p[-1], p[-1] - Z * 1.5, p[-1] - Z * 3.0 - Y * 3, p[-1] - 9 * Z - 12 * Y],
        mirror=True,
    )
    v = p[:, -1]
    car.apron_arc = np.vstack((car.apron_arc, v[1:], v[-1] - 46 * Z))
    car.grid(car.paint, [v, v - X * 2.1 - 1.2 * Y, v - X * 2.9 - Y * 8, v - 39 * Y], mirror=True)


def apron(car):
    shell(car)
    sides(car)
    splitter(car)
    spat(car)
    liner(car)


# The upper land tucks into the bottom of the mesh, then runs immediately
# beneath the inlet blade and finally shares the edge of the painted cheek.
deck = curve(
    [
        [2140, 0, 165],
        [2136, 114, 165],
        [2120, 230, 165],
        [2096, 345, 165],
        [2071, 451, 165],
        [2058, 526, 167],
        [2042, 622, 171],
        [1985, 704, 172],
        [1950, 772, 172],
        *bottom(stations[9:]).tolist(),
    ],
    stations,
)
plan = curve(
    [
        [2276, 0, 145],
        [2271, 115, 145],
        [2254, 229, 145],
        [2226, 343, 145],
        [2193, 452, 145],
        [2152, 537, 145],
        [2092, 633, 146],
        [2032, 718, 146],
        [1977, 785, 146],
        [1931, 823, 146],
        [1876, 856, 147],
        [1804, 883, 148],
        [1714, 903, 149],
        [1645, 912, 150],
        [1592, 913, 151],
    ],
    stations,
)
inner = curve(
    [
        [1555, 0, 127],
        [1558, 168, 127],
        [1567, 355, 127],
        [1582, 515, 127],
        [1600, 613, 127],
        [1613, 682, 127],
        [1608, 760, 127],
        [1581, 831, 127],
    ],
    [0, 260, 512, 760, 883, 1030, 1160, 1267],
)


def lip(s):
    # The carbon winglets sit lower than the central raised span.
    step = ease(s, 386, 445) * ease(s, 959, 580)
    return plan(s) - 11.8 * step[..., None] * Z


def upper_plate(s, t):
    a = deck(s)
    b = lip(s)
    t = np.asarray(t)[..., None]
    rise = 3.25 + 3.3 * ease(s, 435, 292) + 19.0 * ease(s, 485.0, 595.0) * ease(s, 759.0, 630.0)
    return a + (b - a) * t + Z * rise[..., None] * t * (1 - t)


def splitter(car):
    car.use("GT3_Front_Splitter_Aero_Matte_Black")
    mat = car.mats["Front_ChinLip"]
    s = np.linspace(0, END, 244)
    s = np.sort(np.r_[s[(s < 366.0) | (s > 470.0)], np.arange(368.0, 469.0, 3.0)])
    a = deck(s)
    b = lip(s)
    d = unit((b - a) * [1, 1, 0])
    # Small radiused leading edge, separate lower wall and a closed tray.
    above = paired(upper_plate, s, np.linspace(0, 0.965, 13))
    z = 117.8 - 8.8 * ease(s, 386, 445) * ease(s, 968, 580) + 2.5 * ease(s, 925, 1206)
    p = b.copy()
    p[:, 2] = z
    e = d * (5.2 + 3.1 * ease(s, 770, 1092))[:, None]
    upper = inner(s) + Z * 11
    v = inner(s)
    mid = v + (a - v) * vec(0.72, 0.72, 0.76)
    # Keep the underside outside of the wheel house and behind the face.
    q = np.stack(
        [
            upper,
            mid,
            *above,
            b,
            b + d * 1.65 - 1.3 * Z,
            b + d * 1.8 - 3.1 * Z,
            p - 0.55 * e + 3.8 * Z,
            p - 0.73 * e + 1.6 * Z,
            p - e + 0.3 * Z,
            p - 1.4 * e,
            p - 2.8 * e,
            v,
            v + 2 * Z,
        ]
    )
    car.grid(mat, q, flip=True, mirror=True)
    car.grid(mat, [q[-1], q[0]], flip=True, mirror=True)
    # Cap the ends with triangles in the local cross-section. The shallow
    # tail is tucked under the vertical wheel-air deflector.
    edge = q[:, -1]
    ring = np.arange(len(edge))
    faces = np.stack([ring, np.roll(ring, -1), np.full(len(edge), len(edge))], 1)
    car.layer(mat, np.vstack([edge, edge.mean(0)]), faces, mirror=True)

    # Follow the same ruled patch with the original extruded lettering.
    name = "GT3_Splitter_Badge_Gloss_Black_Trim"
    p, n, f, _ = car.get(name)
    x, y, z = p.T
    s = np.abs(y)
    for _ in range(3):
        t = (x - deck(s)[:, 0]) / (lip(s)[:, 0] - deck(s)[:, 0])
        q = upper_plate(s, t)
        s += np.abs(y) - q[:, 1]
    # The old face lies on a ramp. Remove that slope, preserving both
    # the thickness and the bevel of the raised characters.
    basis = vec(x - 2230, (y / 100.0) ** 2, 1.0)
    slope = np.linalg.lstsq(basis, z, rcond=None)[0]
    q[:, 2] += 0.64 + 0.85 * (z - basis @ slope)
    q[:, 1] = y
    n0 = -normal_uv(upper_plate, s, t, 0.002)
    n0[:, 1] *= np.sign(y)
    mask = np.abs(n[:, 2]) > 0.79
    normal = n.copy()
    normal[mask] = np.sign(n[mask, 2:3]) * n0[mask]
    car.use(name)
    emboss = car.coat("Front_Splitter_Emboss", [0.036, 0.039, 0.043], 0.085, 0.38)
    car.layer(emboss, q, f, normal)


def spat(car):
    car.use("GT3_Front_AirCurtain_Splitter_EndFence")
    frame = car.mats["Front_InletReturn"]
    face = car.mats["Front_ChinLip"]
    u, t = np.meshgrid(
        np.linspace(0, 1, 30),
        np.r_[0, 0.01, 0.026, 0.046, 0.078, 0.115, 0.16, np.linspace(0.20, 1, 27)],
    )
    # Curved leading corner, nearly vertical front wall, free-standing
    # return at the tire edge. The fence is a few mm proud of the skin.
    s0 = PchipInterpolator(
        [0.0, 0.01, 0.026, 0.046, 0.078, 0.14, 0.30, 0.55, 0.80, 1.0],
        [1180.0, 1162.0, 1154.0, 1149.0, 1144.0, 1138.0, 1124.0, 1112.0, 1104.0, 1101.0],
    )(t)
    s = s0 + (END - s0) * u
    out = -normal_uv(cheek, s, t, 0.001)
    base = cheek(s, t)
    edge = base + out * 2.9
    p = base + out * (4.15 + 1.5 * np.sin(np.pi * t) + 1.2 * np.sin(np.pi * u))[..., None]
    p[..., 0] -= 2.6 * ease(u, 0.83, 1.0)
    car.grid(face, p, flip=True, mirror=True)

    def border(a):
        return np.vstack([a[0, :-1], a[:-1, -1], a[-1, :0:-1], a[:0:-1, 0]])

    a, b, c = map(border, (base, edge, p))
    car.grid(frame, [c, b, 0.68 * a + 0.32 * b, a + (a - b) * 1.8], loop=True, mirror=True)
    # The aft edge of the fence returns into the front wheel well.
    row = p[:, -1]
    car.grid(
        frame,
        [row, row - X * 2 - 3.0 * Y, row - X * 2.3 - 9.0 * Y, row - X * 1.0 - 70 * Y],
        mirror=True,
    )


def liner(car):
    # The rear wheel housings and lower inboard walls are retained.
    # Return the two front liners from the new lip to the chassis.
    name = "GT3_Body_Shell_Wheelhouse_Liner"
    v, n, f, m = car.get(name)
    car.use(name)
    keep = f[(v[f[:, 0], 0] < 0) | (np.abs(v[f, 1]).max(1) < 560.0)]
    tri = v[keep]
    keep = keep[(np.linalg.norm(tri - np.roll(tri, 1, 1), axis=2) > 0.001).all(1)]
    use, inv = np.unique(keep, return_inverse=True)
    car.layer(m, v[use], inv.reshape(-1, 3), n[use])
    p = np.vstack([car.arch, car.apron_arc[1:]])
    dz = np.maximum(p[:, 2] - 343.0, 0.0)
    radial = unit(vec(p[:, 0] - 1228.5, 0.0, dz))
    a = p - 1.6 * radial - Y * 12.0
    b = p + 2.6 * radial - Y * 30.0
    c = p + 10.0 * radial - Y * 57.0
    back = p + radial * 26.0
    back[:, 1] = 545.0
    along = back + Y * 90.0
    car.grid(m, [a, b, c, 0.5 * (c + along), along, back + Y * 12.0, back], mirror=True, flip=True)
    # Close both lower corners just inside the tire's swept radius.
    for sign, offset in [(-1, 819.0), (1, 1611.0)]:
        z = np.linspace(119.0, 349.0, 25)
        x = 1228.5 + sign * np.sqrt(368.0**2 - (343.0 - z) ** 2)
        lip = vec(offset, 819.0, z)
        edge = vec(x, 805.0, z)
        car.grid(m, [lip, edge, edge - 167.0 * Y, edge - 266.0 * Y], mirror=True, flip=sign < 0)
    # Inner closing panel with clearance for the suspension and inner tire.
    q = back.copy()
    q[:, 2] = 125.0 + 0.218 * (back[:, 2] - 130.0)
    q[:, 0] = 1228.5 + (q[:, 0] - 1228.5) * 0.88
    q[:, 1] -= 11.0
    car.grid(m, [back, q], mirror=True)
