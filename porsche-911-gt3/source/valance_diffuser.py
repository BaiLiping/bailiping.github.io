"""Stepped GT3 rear diffuser and the separate, moving centre exhaust."""
import numpy as np
from scipy.interpolate import CubicSpline
from surface import X, Y, Z, ease, unit, vec, triangulate
import valance as v


# Section lines behind and ahead of the satin ledge. The first 690 mm
# describe its rear elevation. At the return it turns outwards into the
# smaller deflector that runs below the brake vent and the wheel arch.
_crease = CubicSpline(
    [
        0,
        150,
        300,
        450,
        525,
        552,
        570,
        590,
        641,
        663,
        678,
        693,
        713,
        771,
        863,
        954,
        1010,
        1180,
        1358,
    ],
    [
        [-2286.5, 0, 340],
        [-2283, 150, 340],
        [-2271, 298, 339],
        [-2252, 443, 338],
        [-2237, 513, 337],
        [-2230, 536, 336],
        [-2224, 551, 332],
        [-2216, 566, 321],
        [-2188, 598, 275],
        [-2172, 610, 263],
        [-2160, 619, 257],
        [-2145, 628, 254.5],
        [-2126, 646, 253.4],
        [-2079, 704, 250.0],
        [-2004, 784, 243.5],
        [-1918, 833, 236.5],
        [-1867, 851, 233],
        [-1766, 878, 227],
        [-1640, 890, 220],
    ],
    bc_type=((1, [0, 1, 0]), (1, [1, 0.04, -0.04])),
)
_root = CubicSpline(
    [0, 150, 300, 450, 540, 564, 588, 669, 688, 709, 774, 872, 954, 1010, 1170, 1358],
    [
        [-2235, 0, 352],
        [-2232, 149, 352],
        [-2221, 295, 351],
        [-2196, 433, 350],
        [-2167, 511, 348],
        [-2156, 528, 345],
        [-2140, 543, 328],
        [-2090, 604, 275],
        [-2078, 620, 269.8],
        [-2067, 636, 268.2],
        [-2033, 691, 266.4],
        [-1968, 762, 262.2],
        [-1902, 806, 256],
        [-1860, 832, 246],
        [-1765, 864, 240],
        [-1640, 886, 232],
    ],
    bc_type=((1, [0, 1, 0]), (1, [1, 0.05, -0.04])),
)


def _seat(a, r):
    p, n = v._project(a), v._face_normal(a)
    outward = unit(np.cross(n, np.gradient(p, axis=0)))
    outward[0] = -Z if not a[0, 0] else outward[0]
    return p + r * outward - (r + 3.4) * n


def _mix(a, b, t):
    return a + (b - a) * np.asarray(t)[..., None]


def _flange(car, s, step):
    inner, outer = v.lower_line()
    # The shelf and the painted arch share the same outward sweep at the sill.
    flare = v._arch_flare(258.0)
    seat = CubicSpline(
        np.r_[inner[:, 0], outer[:, 0], 1358.0],
        np.vstack([_seat(inner, 3.8), _seat(outer, 2.1), [-1640, 889 + flare, 255]]),
    )(s)
    # The marked rise over both pipes is a continuous piece of the lip.
    lift = (22.8 * (1 - ease(s, 90, 163)) + 1.65 * (1.0 - ease(s, 510, 645)))[:, None] * Z
    c, r = _crease(s) + lift, _root(s) + lift
    turn = (
        flare * ease(s, 997.0, 1342.0)
        - 3.1 * ease(s, 672.0, 908.0) * (1.0 - ease(s, 997.0, 1165.0))
    )[:, None] * Y
    c += turn
    r += turn
    # The tip of each shelf continues out past the narrow foot of the duct.
    course = ease(s, 663.0, 910.0) * (1.0 - ease(s, 910.0, 1227.0))
    c += course[:, None] * vec(-11.0, 26.0, -5.5)
    r += course[:, None] * vec(-7.3, 18.25, -0.365)
    heel = ease(s, 880.0, 1030.0) * (1.0 - ease(s, 1030.0, 1175.0))
    r += heel[:, None] * vec(-2.0, 8.0, 0.0)
    c += heel[:, None] * vec(-3.0, 3.2, -1.0)
    # The ridge of the small side deflector steps down to the near-
    # horizontal blade under the wheel arch at the foot of the outlet.
    arc = _mix(r, vec(r[:, 0], r[:, 1], 253.5), ease(s, 928.0, 1007.0))
    arc = _mix(arc, vec(r[:, 0], r[:, 1], c[:, 2] + 4.9), ease(s, 1018.0, 1037.0))
    r = _mix(arc, r, ease(s, 1180.0, 1300.0))
    cap = ease(s, 645.0, 683.0) * (1.0 - ease(s, 683.0, 701.0))
    c += cap[:, None] * vec(6.0, -4.1, 1.3)
    c -= 1.65 * (ease(s, 708.0, 851.0) * (1.0 - ease(s, 1063.0, 1185.0)))[:, None] * Z
    tangent = np.gradient(c, s, axis=0)
    tangent[0] = Y
    reach = unit(np.cross(Z, tangent))
    down = unit(np.cross(reach, tangent))
    ends = ease(s, 660, 730)
    down = unit(_mix(down, -Z, ends))
    direction = unit(c - r)
    toward = unit(r - seat)
    wall = car.coat("Diffuser_Upper_Face", [0.057, 0.061, 0.071], 0.03, 0.61)
    car.use("GT3_Rear_Diffuser_Aero_Matte_Black")
    car.grid(car.seal, [seat + 3.5 * Z - 4 * reach, seat - 1.6 * reach, seat], mirror=True)
    car.grid(
        wall,
        [
            seat,
            seat + 1.6 * toward,
            _mix(seat, r, 0.70),
            r - 2 * toward,
            r + 0.52 * direction - 0.48 * toward,
            r + 1.7 * direction,
        ],
        mirror=True,
    )
    car.use("GT3_Rear_Diffuser_Rear_Diffuser_Sa")
    # Narrow lip on the outboard shelf. Below its edge the moulding
    # rolls under. The double bead on the centre diffuser runs out under
    # the corner before the return turns towards the rear wheel.
    outside = ease(s, 683.0, 700.0)
    scale = (1.0 - 0.455 * outside)[:, None]
    d, a = down * scale, reach * scale
    profile = [
        r + 1.7 * direction,
        _mix(r, c, 0.35),
        _mix(r, c, 0.72),
        c - 3.5 * direction,
        c - 1.55 * scale * direction + 0.44 * d,
        c - 0.40 * scale * direction + 1.28 * d,
        c + 2.55 * d,
    ]
    # The outer edge of the venturi dives under the end of the blade,
    # leaving a wide unbroken shoulder below it.
    drop = ease(s, 624.0, 732.0) * (1.0 - ease(s, 787.0, 1208.0))
    drop += 0.41 * ease(s, 1005.0, 1105.0)
    arch = c + (15.0 + 16.5 * drop)[:, None] * down - (1.2 + 6.6 * drop)[:, None] * reach
    roll = ease(s, 689.0, 815.0) * (1.0 - ease(s, 1107.0, 1327.0))
    arch += roll[:, None] * (5.65 * down - 10.4 * reach)
    step0 = c + 2.55 * d
    last = _mix(c + 9.7 * d - 2.7 * a, arch, ease(s, 617.0, 717.0))
    fillet = ease(s, 626.0, 706.0)
    high = _mix(c + 7.7 * d, _mix(step0, last, 0.22) + 2.4 * a, fillet)
    middle = _mix(c + 8.8 * d - 0.33 * a, _mix(step0, last, 0.52) + 3.7 * a, fillet)
    low = _mix(c + 9.4 * d - 1.3 * a, _mix(step0, last, 0.82) + 1.55 * a, fillet)
    # Round off the end of the blade on the underside.
    u = roll[:, None]
    high += u * 2.6 * reach
    middle += u * 3.65 * reach
    low += u * 2.6 * reach
    car.grid(step, [*profile, high, middle, low, last], mirror=True)
    # Bake the falloff from the rolled edge into the shaded underside.
    colors = np.ones((11, len(s)))
    colors[0] += 0.11 * ends
    colors[1] += 0.107 * ends
    colors[2] += 0.04 * ends
    polish = outside * (1.0 - ease(s, 1084.0, 1228.0))
    colors[3] += 0.18 * polish
    colors[4] += 1.24 * polish
    colors[5] += 0.80 * polish
    colors[6] -= 0.07 * outside
    colors[7] -= 0.112 * outside
    colors[8] -= 0.23 * outside
    colors[9] -= 0.38 * outside
    colors[10] -= 0.52 * outside
    colors = np.rint(colors.reshape(-1, 1) * [79, 79, 79]).astype(np.uint8)
    car.restore[car.name, step] = {"color": np.vstack([colors, colors])}
    bead = car.coat("Diffuser_Rolled_Seam", [0.048, 0.051, 0.054], 0.32, 0.36)
    car.g["materials"][bead]["emissiveFactor"] = [0.018, 0.019, 0.020]
    end = _mix(c + 14.2 * d - 6.4 * a, last + 2.2 * down - 1.4 * reach, fillet)
    mid = [
        c + 10.7 * d - 2.7 * a,
        c + 11 * d - 1.4 * a,
        c + 11.7 * d - 0.5 * a,
        c + 12.6 * d - 0.62 * a,
        c + 13.8 * d - 2 * a,
    ]
    bead_profile = [_mix(x, _mix(last, end, (j + 1.0) / 6.0), fillet) for j, x in enumerate(mid)]
    endcap = np.stack([last, *bead_profile, end])
    stop = np.searchsorted(s, 692.0)
    car.grid(bead, endcap[:, : stop + 1], mirror=True)
    wheel_end = np.vstack([seat[-1], r[-1], c[-1], end[-1]])
    return endcap, reach, down, wheel_end


def _ramp(car, s, edge, reach, down):
    """Rounded underside of the venturi, with a higher side return."""
    lip = edge[-1]
    stop = np.searchsorted(s, 692.0)
    t = ease(s, 621, 710)
    shoulder = lip - 16 * reach + 6 * down + (19 - 6 * ease(s, 208, 460))[:, None] * X
    mouth = _mix(shoulder, lip + 2.7 * down, t)
    base = _mix(shoulder - 5 * reach + 5 * down, lip + vec(0.5, -3, -5), t)
    # Lower rolled edge below the narrow shadow gap of the upper step.
    # It runs out as the main ramp turns up to meet the side deflectors.
    ht = (1 - 0.79 * ease(s, 532, 658))[:, None]
    base = _mix(mouth + ht * (18 * down - 1.7 * reach), base, t)
    floor = CubicSpline(
        [132, 290, 453, 558, 640, 707, 771, 849, 971, 1140, 1358],
        [
            [-2080, 120, 171],
            [-2068, 282, 171],
            [-2050, 436, 171],
            [-2049, 524, 177],
            [-2054, 579, 195],
            [-2036, 615, 200],
            [-2008, 665, 201],
            [-1964, 723, 196],
            [-1884, 795, 189],
            [-1778, 839, 176],
            [-1640, 868, 162],
        ],
    )(s)
    # The mouth rolls forward fast enough to expose the full height of
    # each vane. The same section becomes the small deflector at the side.
    w = np.linspace(0, 1, 16)[:, None, None]
    roll = base + (floor - base) * (w * (0.61 + 0.39 * w) * (X + Y) + (1 - (1 - w) ** 1.68) * Z)
    roll += (w * (1 - w) * (1 - ease(s, 480, 645))[:, None]) * (82 * X - 35 * Z)
    keel = vec(
        -1598 - 42 * ease(s, 546, 716) - 25 * ease(s, 704, 840) * (1 - ease(s, 967, 1358)),
        floor[:, 1] - (20 + 80 * ease(s, 690, 975)) * (1 - ease(s, 1010, 1610)) * ease(s, 550, 795),
        153 + 6 * ease(s, 500, 700),
    )
    b = floor + _mix(vec(88, 0, -18), 0.28 * (keel - floor) - 1.4 * Z, t)
    c = _mix(keel - 108 * X, _mix(keel, floor, 0.27), t)
    tray = (
        (1 - w) ** 3 * floor + 3 * (1 - w) ** 2 * w * b + 3 * (1 - w) * w**2 * c + w**3 * keel
    )
    rows = np.concatenate([[lip, mouth], roll, tray[1:]])
    car.use("GT3_Rear_Diffuser_Black_Duct")
    car.grid(car.seal, [lip[: stop + 1], mouth[: stop + 1]], mirror=True)
    cheek = car.coat("Diffuser_Face_Roll", [0.082, 0.088, 0.094], 0.12, 0.52)

    def rolled(offset, depth):
        p = mouth + ht * (offset * down + depth * reach)
        return _mix(p, _mix(mouth, base, offset / 18.0), t)

    edging = [
        mouth,
        rolled(3.0, 1.4),
        rolled(5.0, 2.8),
        rolled(9.5, 3.2),
        rolled(14.5, 2.4),
        rolled(17, 1.3),
        base,
    ]
    car.grid(cheek, np.array(edging)[:, : stop + 1], mirror=True)
    # A single satin moulding replaces the seam underneath the side blade.
    shoulder = car.coat("Diffuser_Corner_Return", [0.024, 0.026, 0.028], 0.01, 0.76)
    car.g["materials"][shoulder]["extensions"] = {
        "KHR_materials_specular": dict(specularFactor=0.16)
    }
    car.grid(shoulder, np.concatenate([edge, np.array(edging)])[:, stop:], mirror=True)
    # The downward-facing ramp darkens smoothly under the overhang.
    ramp_mat = car.coat("Diffuser_Lower_Ramp", [0.034, 0.037, 0.041], 0.03, 0.66)
    car.grid(ramp_mat, rows[2:], mirror=True)
    xyz = rows[2:].reshape(-1, 3)
    level = 0.011 + 0.989 * ease(xyz[:, 2], 201, 302)
    level += (0.50 - 0.50 * level) * ease(xyz[:, 1], 550, 688)
    shade = np.rint(level[:, None] * [250, 252, 255]).astype(np.uint8)
    car.restore[car.name, ramp_mat] = {"color": np.vstack([shade, shade])}
    return np.concatenate([[lip], edging[:-1], rows[2:]])


def _well(car, s, ramp, edge):
    # Close the thin wheel-side lip against the wheel well liner.
    lower = ramp[-1]
    wall = np.vstack(
        [
            s[0],
            s[1],
            s[2],
            ramp[:, -1],
            lower[edge:-1][::-1],
            [-1639.0, 495.0, 163.0],
            v._curve([-1638.0, 495.0, 258.0], [-1639.0, 870.0, 258.0], n=24),
        ]
    )
    q, f, _ = triangulate(wall[:, 1:], [], 15.0)
    p = vec(-1639, *q.T)
    p[: len(wall)] = wall
    y, z = p[len(wall) :, 1:].T
    p[len(wall) :, 0] -= (
        18.0 * ease(y, 510.0, 626.0) * (1.0 - ease(y, 723.0, 828.0)) * (1.0 - ease(z, 201.0, 258.0))
    )
    car.grid(car.seal, [lower[edge:], lower[edge:] + 8 * Z], mirror=True)
    liner = car.coat("Rear_Valance_Well", [0.005, 0.0055, 0.0065], 0.0, 0.84)
    car.layer(liner, p, f, mirror=True, flip=True)
    # Concealed overlap with the rear edge of the chassis floor panel.
    rim = np.vstack([vec(-1598, np.linspace(0, 115, 13), 153), lower[lower[:, 1] < 589]])
    x, y, z = rim.T
    edge_y = 572 * y / y[-1]
    car.grid(
        car.black,
        [
            rim,
            vec(x + 16, y, z - 1.2),
            vec(-1532, edge_y, 132),
            vec(-1518, edge_y, 123),
            vec(-1509, edge_y, 119),
            vec(-1500, edge_y, 122),
        ],
        mirror=True,
    )


def _pipes(car):
    a = np.arange(84) * (2 * np.pi / 84)
    r = vec(0, np.cos(a), np.sin(a))

    def section(x, radius):
        return np.array([x, 60, 281]) + r * radius - 0.056 * r[:, 2, None] * radius * X

    mat = car.mats["Black_Tailpipe_Finish"]
    rim = car.mats["Exhaust_DarkChrome_Lip"]
    car.g["materials"][mat]["pbrMetallicRoughness"].update(
        baseColorFactor=[0.005, 0.006, 0.007, 1], metallicFactor=0.38, roughnessFactor=0.61
    )
    car.g["materials"][mat]["extensions"] = {"KHR_materials_specular": dict(specularFactor=0.13)}
    bore = car.mats["Tailpipe_Bore"]
    car.g["materials"][rim]["pbrMetallicRoughness"].update(
        baseColorFactor=[0.068, 0.070, 0.075, 1], roughnessFactor=0.25
    )
    car.g["materials"][bore]["pbrMetallicRoughness"].update(
        baseColorFactor=[0.040, 0.042, 0.044, 1]
    )
    car.use("GT3_Exhaust_Tip_Black_Tailpipe_F")
    car.grid(
        mat,
        [
            section(-2270.5, 46.3),
            section(-2252, 46.0),
            section(-2216, 45.7),
            section(-2155, 45.1),
            section(-2135, 44),
        ],
        loop=True,
        mirror=True,
    )
    # Rolled, hollow lip with a narrow polished edge and black return.
    bright = car.coat("Tailpipe_Rolled_Highlight", [0.28, 0.30, 0.31], 0.68, 0.36)
    car.g["materials"][bright]["emissiveFactor"] = [0.035, 0.036, 0.037]
    for metal, profile in (
        (rim, [(-2267.5, 41.3), (-2271.5, 41.3), (-2272.7, 41.5), (-2273.45, 42.4)]),
        (bright, [(-2273.45, 42.4), (-2273.95, 42.8), (-2274.0, 43.6), (-2273.70, 44.2)]),
        (
            rim,
            [
                (-2273.70, 44.2),
                (-2273.3, 44.55),
                (-2272.95, 44.75),
                (-2272.35, 45.55),
                (-2271.6, 46.1),
                (-2270.5, 46.3),
            ],
        ),
    ):
        car.grid(metal, [section(x, r) for x, r in profile], loop=True, mirror=True)
    car.use("GT3_Exhaust_Tip_Tailpipe_Bore")
    throat = car.coat("Tailpipe_Inner_Wall", [0.006, 0.007, 0.008], 0.12, 0.66)
    car.grid(throat, [section(-2248, 41.4), section(-2267.5, 41.3)], loop=True, mirror=True)
    profile = [
        (-2141, 1.8),
        (-2144, 12),
        (-2151, 24),
        (-2168, 29),
        (-2189, 31.0),
        (-2208, 31.7),
        (-2215, 32.1),
        (-2220, 33.4),
        (-2224, 36),
        (-2236, 39),
        (-2248, 41.4),
    ]
    tunnel = np.array([section(x, r) for x, r in profile])
    car.grid(bore, tunnel, loop=True, mirror=True)
    # The unlit end of the bore falls off gradually and catches
    # a little more reflected light on its lower wall.
    p = tunnel.reshape(-1, 3)
    value = 0.60 + 0.40 * ease(-p[:, 0], 2152, 2224)
    value *= 0.72 + 0.28 * ease(297 - p[:, 2], 0.0, 33.0)
    tint = np.rint(value[:, None] * [250, 252, 255]).astype(np.uint8)
    car.restore[car.name, bore] = {"color": np.vstack([tint, tint])}
    for sign in (-1, 1):
        car.disc(throat, [-2140, sign * 60, 281], X, 2.4, 3, 16, 0.2)


def _shield(car, lip, ramp):
    """Open exhaust recess under the bridge with a shallow heat deflector."""
    shield = car.mats["Rear_Heat_Shield"]
    car.g["materials"][shield]["pbrMetallicRoughness"].update(
        baseColorFactor=[0.026, 0.027, 0.030, 1.0], roughnessFactor=0.68
    )
    car.use("GT3_Rear_Diffuser_Rear_Heat_Shield")
    uv = np.array([[0, 217], [96, 217], [117, 230], [124, 260], [133, 347], [81, 355], [0, 355]])
    a = np.arange(64) * (np.pi / 32)
    ring = vec(60 + 48 * np.cos(a), 281 + 48 * np.sin(a))
    q, f, _ = triangulate(uv, [ring], 11)
    # Dished panel around both sockets. The upper flange rolls forward
    # to meet the lip with a narrow break above the outlet.
    dish = np.hypot(q[:, 0] - 60, q[:, 1] - 281)
    collar = 1.0 - ease(dish, 48, 66)
    car.layer(shield, vec(-2201 - collar * 12.0, *q.T), f, mirror=True, flip=True)
    crest = vec(-2194, lip[:, 1], 348 - 15 * ease(lip[:, 1], 98, 132))
    upper = [lip, lip + 24 * X - 1.4 * Z, lip + 41 * X, crest]
    car.grid(shield, upper, mirror=True)
    floor = len(ramp) - 16
    y = np.linspace(0, ramp[floor, 0, 1], 27)
    # Bridge is crowned beneath the tail pipes and curls up into the sides.
    z = 218 + 24 * (y / y[-1]) ** 8
    p = vec(-2226 + 54 * (y / 120) ** 8, y, z)
    rows = [
        vec(-2151, y, z + 2.5),
        p + 7 * X + 2 * Z,
        p + 3 * X + 1.9 * Z,
        p + 0.8 * X + 0.94 * Z,
        p,
        p - 4.3 * Z,
        p + 2.6 * X - 7.5 * Z,
        p + 5.3 * X - 8.6 * Z,
        p + 9 * X - 9 * Z,
        p + 13 * X - 10.4 * Z,
        p + 14 * X - 14 * Z,
        p + 13 * X - 18 * Z,
        p + 15 * X - 24 * Z,
        p + 22 * X - 29 * Z,
        p + 39 * X - 35 * Z,
        *[vec(x, y, h) for x, _, h in ramp[floor:, 0]],
    ]
    car.grid(shield, rows[:3], mirror=True)
    bridge = car.coat("Diffuser_Centre_Return", [0.061, 0.066, 0.071], 0.13, 0.49)
    car.grid(bridge, rows[2:9], mirror=True)
    car.grid(car.seal, rows[8:], mirror=True)
    side = ramp[:, 0]
    path = np.vstack([np.asarray(upper)[:, -1], np.asarray(rows)[:15, -1], side[floor:0:-1]])
    q, f, _ = triangulate(path[:, [0, 2]], [], 14.0)
    pos = vec(q[:, 0], y[-1], q[:, 1])
    # Interpolate the lateral position at any additional vertices created
    # by triangulation so the rolled bead closes against its side wall.
    xz = path[:, [0, 2]]
    seg = np.roll(xz, -1, axis=0) - xz
    r = q[:, None, :] - xz
    u = np.clip(np.sum(r * seg, axis=2) / np.sum(seg * seg, axis=1), 0.0, 1.0)
    dist = np.linalg.norm(r - u[..., None] * seg, axis=-1)
    i = dist.argmin(axis=1)
    t = u[np.arange(len(i)), i]
    on_edge = dist.min(axis=1) < 1.0e-6
    pos[on_edge, 1] = ((1.0 - t) * path[i, 1] + t * path[(i + 1) % len(path), 1])[on_edge]
    car.layer(shield, pos, f, mirror=True)
    car.use("GT3_Rear_Diffuser_Exhaust_DarkChro")
    trim = car.mats["Exhaust_DarkChrome_Lip"]
    for sign in (-1, 1):
        car.ring(car.seal, [-2213, sign * 60, 281], X, 52.3, 21, 3.9, 64)
        car.ring(car.black, [-2221, sign * 113, 250], X, 8.2, 12, 2.2, 24)
        car.disc(car.black, [-2205, sign * 113, 250], X, 10.5, 32, 20, 1.0)
    car.box(shield, [-2237, 0, 337], [34, 28, 21], 2.5)
    car.disc(shield, [-2242, 0, 330], X, 10, 30, 24, 0.8)
    car.ring(car.black, [-2257, 0, 330], X, 8, 4, 2, 24)
    car.disc(trim, [-2259, 0, 330], X, 5, 4, 6, 0.45)


def _fins(car, mat):
    car.use("GT3_Rear_Diffuser_Rear_Diffuser_Sa")
    for x, y, z in [(-2246, 145, 298), (-2234, 291, 298), (-2216, 437, 298)]:
        path = v._chain(
            v._curve([0, 0], [0.5, -5], [4, -15], n=3),
            v._curve([4, -15], [38, -98], n=8),
            v._curve([38, -98], [42, -108], [47, -112], [61, -114], n=7),
            v._curve([61, -114], [139, -129], [225, -148], [279, -154], n=10),
            v._curve([279, -154], [305, -157], [314, -149], [318, -131], n=7),
            v._curve([318, -131], [325, -103], [329, -85], n=4),
            v._curve([329, -85], [270, -85], n=5),
            v._curve([270, -85], [128, -80], [44, -67], [16, 7], n=16),
            v._curve([16, 7], [12, 14], [1, 8], [0, 0], n=6),
        )[:-1]
        q, f, rings = triangulate(path, [], 15.0)

        def point(q, offset):
            dx, dz = q.T
            # Each blade turns in towards the gearbox. A greater offset
            # on the outer pair exposes the tapered face from behind.
            toe = (0.163 * y - 2.0) * (1.0 - np.exp(-np.maximum(0.0, dx - 22.0) / 116.0))
            toe += (0.178 * y - 6.0) * ease(dx, 29, 177) * (1.0 - ease(dx, 182, 323))
            return vec(
                x + dx, y + offset - 0.025 * dz - toe, z + dz + 2.0 - 6.5 * ease(-dz, 83, 115)
            )

        for side in (-1, 1):
            car.layer(mat, point(q, side * 3.1), f, mirror=True, flip=side > 0)
        q = rings[0]
        outward = unit(np.roll(q, -1, axis=0) - np.roll(q, 1, axis=0))[:, [1, 0]] * [1, -1]
        rows = [
            point(q + b * outward, w)
            for w, b in ((-3.1, 0), (-2.7, 1), (-1.9, 1.5), (1.9, 1.5), (2.7, 1), (3.1, 0))
        ]
        car.grid(mat, rows, mirror=True, loop=True, flip=True)
        # Each fin has a short outboard return linking it to the ramp.
        bracket = (
            v._curve([18, -34], [43, -34], n=3),
            v._curve([43, -34], [132, -107], n=7),
            v._curve([132, -107], [76, -97], [44, -67], [18, -38], n=9),
            v._curve([18, -38], [18, -34], n=1),
        )
        gusset = v._chain(*bracket)[:-1]
        q, f, _ = triangulate(gusset, [], 8.0)
        car.layer(mat, point(q, 1), f, mirror=True)
        car.layer(car.black, point(q, 9), f, mirror=True, flip=True)
        # Do not average side normals across the acute end of the bracket.
        for segment in bracket:
            car.grid(car.black, [point(segment, 1), point(segment, 9)], mirror=True)


def diffuser(car):
    step = car.mats["Rear_Diffuser_Satin_Step"]
    car.g["materials"][step]["pbrMetallicRoughness"].update(
        baseColorFactor=[0.151, 0.158, 0.184, 1], roughnessFactor=0.57
    )
    car.g["materials"][step]["extensions"] = {"KHR_materials_specular": dict(specularFactor=0.32)}
    # Both sections use the station at the outboard end of the heat shield.
    shield = np.linspace(0, 132, 34)
    s = np.concatenate((shield, np.linspace(137, 1358, 244)))
    start = len(shield) - 1
    edge, reach, down, seat = _flange(car, s, step)
    ramp = _ramp(car, s[start:], edge[:, start:], reach[start:], down[start:])
    _well(car, seat, ramp, 123)
    _shield(car, edge[-1, : len(shield)], ramp)
    _pipes(car)
    fins = car.coat("Diffuser_Vane", [0.026, 0.028, 0.031], 0.06, 0.53)
    _fins(car, fins)
