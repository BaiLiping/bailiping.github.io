"""EM2 facelift refinements on top of the released rig, in metres."""

from common import *
from scipy.sparse.csgraph import dijkstra
from scipy.interpolate import PchipInterpolator

paint = "R513 Rallye Red clear coat"


def reform(g, n, fun):
    off = g.origin(n)
    assert set(g.arrays(n)[0]) == {"POSITION", "NORMAL"}
    deform(g, n, lambda p: fun(p + off) - off)


def sheetmetal(g):
    # The upper swage is a shallow change of slope through the handle.
    # Follow the same datum across both door cuts and the fuel aperture.
    topline = PchipInterpolator(
        [-2.124, -1.91, -1.61, -1.30, -0.91, -0.52, 0.39, 1.01, 1.36, 1.66, 2.06, 2.351],
        [0.626, 0.698, 0.777, 0.827, 0.867, 0.879, 0.925, 0.964, 0.991, 1.012, 1.022, 1.023],
    )

    def panel(p):
        x, y, z = p.T
        s = abs(z)
        h = topline(x) - (0.154 - 0.013 * smooth(x, -0.85, 0.95))
        r = np.hypot(abs(x) - 1.30937, np.maximum(0, y - 0.303) * 0.958)
        weight = smooth(x, -1.62, -1.38) * smooth(x, 2.03, 1.71) * smooth(s, 0.77, 0.81)
        # Damped under the key and at the mirror foot.
        hweight = 1 - 0.86 * gauss(x, 0.28, 0.15) * gauss(y, 0.78, 0.062)
        shoulder = (
            (0.0032 * gauss(y, h + 0.022, 0.041) - 0.0026 * gauss(y, h - 0.044, 0.079)) * weight * hweight
        )
        roll = 0.0026 * gauss(r, 0.359, 0.022) * smooth(y, 0.184, 0.314) * smooth(s, 0.763, 0.807)
        roll *= 1 - smooth(r, 0.390, 0.43)
        sill = (
            (0.0031 * gauss(y, 0.286 + 0.004 * x, 0.012) - 0.0018 * gauss(y, 0.323, 0.037))
            * smooth(x, -0.938, -0.812)
            * smooth(x, 0.942, 0.792)
            * smooth(s, 0.741, 0.779)
        )
        q = p.copy()
        q[:, 2] += np.sign(z) * (shoulder + roll + sill)
        return q

    # Fit one continuous quarter radius at each height. The horizontal
    # sections run from the center to the rear wheel opening. Their two
    # horizontal tangents hold the vertical side and the edge of the step.
    cx = 1.84
    z = np.linspace(0, 0.676, 90)
    end = np.column_stack([2.331 - 0.144 * z * z - 0.103 * z**4, z])
    t = np.linspace(0, 1, 71)[1:, None]
    corner = (
        (1 - t) ** 3 * end[-1]
        + 3 * t * (1 - t) ** 2 * [2.218, 0.781]
        + 3 * t * t * (1 - t) * [2.159, 0.805]
        + t**3 * [2.042, 0.813]
    )
    a = np.linspace(2.042, 1.687, 45)[1:]
    flank = np.column_stack([a, 0.813 + 0.068 * (2.042 - a) - 0.129 * (2.042 - a) ** 2])
    line = np.vstack([end, corner, flank])
    perp = unit(np.gradient(line, axis=0)[:, ::-1] * [1, -1])
    perp[0] = [1, 0]
    heights = [
        0.214,
        0.255,
        0.278,
        0.303,
        0.324,
        0.345,
        0.382,
        0.443,
        0.514,
        0.552,
        0.572,
        0.593,
        0.612,
        0.635,
        0.675,
    ]
    lip = CubicSpline(
        heights,
        [
            -0.11,
            -0.081,
            -0.062,
            -0.045,
            -0.043,
            -0.043,
            -0.018,
            -0.003,
            0.009,
            0.013,
            0.012,
            0.003,
            -0.029,
            -0.070,
            -0.085,
        ],
    )
    side = CubicSpline(
        heights,
        [
            -0.061,
            -0.026,
            -0.018,
            -0.011,
            -0.011,
            -0.016,
            -0.009,
            -0.002,
            0.005,
            0.009,
            0.010,
            0.009,
            0.006,
            0.003,
            0,
        ],
    )
    ylevels = np.linspace(0.21, 0.709, 122)
    angles = np.linspace(0, 1.80, 210)
    radii = []
    for h in ylevels:
        offset = lip(h) * perp[:, 0] ** 2 + side(h) * perp[:, 1] ** 2
        dx, dz = (line + offset[:, None] * perp - [cx, 0]).T
        radii.append(CubicSpline(np.arctan2(dz, dx), np.hypot(dx, dz))(angles))
    spline = RectBivariateSpline(ylevels, angles, np.array(radii))

    def apron(p):
        x, y, z = p.T
        s = abs(z)
        angle = np.arctan2(s, x - cx)
        d = np.hypot(s, x - cx)
        target = spline.ev(y, angle)
        fade = smooth(x, 1.700, 1.92) * smooth(y, 0.633, 0.586) * smooth(y, 0.249, 0.318)
        fade *= smooth(abs(d - target), 0.117, 0.067)
        q = panel(p)
        q[:, 0] += fade * (target - d) * np.cos(angle)
        q[:, 2] += np.sign(z) * fade * (target - d) * np.sin(angle)
        # A small corner lip at each extremity under the formed rear cover.
        q[:, 1] -= 0.020 * smooth(y, 0.331, 0.276) * smooth(x, 1.79, 2.095) * smooth(s, 0.535, 0.675)
        return q

    for n in (
        "Body · " + paint,
        "FenderLeft · " + paint,
        "FenderRight · " + paint,
        "Fuel lid and hem",
        "DoorLeft · " + paint,
        "DoorRight · " + paint,
        "DoorLeft · Weatherstrips",
        "DoorRight · Weatherstrips",
        "FrontBumper · " + paint,
        "FrontBumper · Weatherstrips",
    ):
        reform(g, n, panel)
    name = "RearBumper · " + paint
    a, f = g.arrays(name)
    p = a["POSITION"].astype(float)
    x, y, z = p.T
    s = abs(z)
    theta = np.arctan2(s, x - cx)
    d = np.hypot(s, x - cx)
    target = spline.ev(y, theta)
    dr = spline.ev(y, theta, dy=1) / np.maximum(target, 0.01)
    h = spline.ev(y, theta, dx=1)
    mask = (
        smooth(x, 1.700, 1.92)
        * smooth(y, 0.633, 0.586)
        * smooth(y, 0.249, 0.318)
        * smooth(abs(d - target), 0.117, 0.067)
    )
    nx, nz = np.cos(theta), np.sin(theta)
    rolled = unit(np.column_stack([nx + dr * nz, -h, (nz - dr * nx) * np.sign(z)]))
    final = unit(a["NORMAL"] * (1 - mask[:, None]) + rolled * mask[:, None])
    g.replace(name, dict(a, POSITION=apron(p), NORMAL=final), f)
    reform(g, "RearBumper · Weatherstrips", apron)

    # Ease the inner fender pressing away from the headlight recess.
    def pocket(p):
        x, y, z = p.T
        q = p.copy()
        mask = (
            smooth(x, -1.69, -1.79)
            * smooth(y, 0.536, 0.585)
            * smooth(y, 0.678, 0.641)
            * smooth(abs(z), 0.50, 0.598)
        )
        q[:, 0] += 0.019 * mask
        return q

    reform(g, "Body · Rallye Red inner panel finish", pocket)
    # Keep the contour discontinuity at the upper rolled edge.
    blend_normals(g, ["RearBumper · " + paint], 0.016, 0.87, 22, 0.55)
    # The outlet is a rolled steel tube with a dark bore, just inside
    # the right hand cutout. Keep the inlet attached to the original pipe.
    n = "Exhaust · Machined aluminum"
    a, f = g.arrays(n)

    def pipe(p):
        q = p.copy()
        q[:, 0] -= 0.014 * smooth(p[:, 0], 2.20, 2.29)
        return q

    reform(g, n, pipe)
    outlet = Geometry()
    liner = Geometry()
    o = [2.276, 0.264, -0.454]
    disc(
        outlet,
        o,
        [1, 0, 0],
        [
            (-0.021, 0.027),
            (-0.003, 0.0278),
            (0.0006, 0.027),
            (0.001, 0.0251),
            (-0.001, 0.0238),
            (-0.005, 0.0233),
        ],
        68,
    )
    disc(liner, o, [1, 0, 0], [(-0.003, 0.0236), (-0.017, 0.0236), (-0.018, 0.001)], 68)
    add(
        g,
        "Tailpipe rolled outlet",
        "Exhaust",
        outlet,
        g.mat("Satin exhaust ferrule", (0.26, 0.26, 0.24), 0.83, 0.24),
    )
    add(g, "Tailpipe bore", "Exhaust", liner, "Recess shadow")


def wheel(g):
    # Five-spoke EX. The spokes flare into the lip and have a broad, convex
    # crown. Apply the same angular map to the rim pocket and its inner wall.
    for axle in ("Front", "Rear"):
        for side, s in [("Left", 1), ("Right", -1)]:
            root = "Wheel" + axle + side
            phi = (0.10 if axle == "Front" else -0.59) * s - np.pi / 2

            def spoke(p):
                x, y, z = p.T
                r = np.hypot(x, y)
                t = np.arctan2(y, x)
                arc = (t - phi) * 5
                mask = smooth(r, 0.076, 0.114) * smooth(abs(z), 0.021, 0.055) * smooth(r, 0.198, 0.192)
                t = t - mask * np.sin(arc) * (0.030 + 0.062 * gauss(r, 0.188, 0.021))
                # Return the front faces into the pocket along each edge.
                h = 0.0029 * (0.13 - np.cos(arc)) - 0.0037 * np.abs(np.sin(arc)) ** 4
                return np.column_stack(
                    [r * np.cos(t), r * np.sin(t), z + s * mask * h * smooth(abs(z), 0.056, 0.087)]
                )

            for part in ("Cast alloy pocket returns", "Cast silver alloy finish", "Inner wheel barrel"):
                n = root + " · " + part
                deform(g, n, spoke)
    pbr(g, "Cast silver alloy finish", [0.58, 0.59, 0.60], 0.251, 0.74, coat=(0.19, 0.108))
    pbr(g, "Cast alloy pocket returns", [0.225, 0.235, 0.252], 0.31, 0.60)
    pbr(g, "Rear drum iron", [0.044, 0.04, 0.034], 0.67, 0.25)
    pbr(g, "Machined rotor friction face", [0.139, 0.137, 0.129], 0.393, 0.69)


def lampmap(g, n):
    # Recover the 61 x 25 parametric net from the shipped lens. Shortest
    # unweighted graph distances from an edge give the two station indices.
    from scipy.interpolate import RectBivariateSpline

    a, f = g.arrays(n)
    p = a["POSITION"].astype(float)
    norm = a["NORMAL"].astype(float)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    edges, c = np.unique(np.sort(e, axis=1), axis=0, return_counts=True)
    adj = {}
    for j, k in edges[c == 1]:
        adj.setdefault(j, []).append(k)
        adj.setdefault(k, []).append(j)
    idx = [np.argmin(abs(p[:, 2]))]
    while idx[-1] in adj:
        aa = adj.pop(idx[-1])
        idx.append(aa[0] if len(idx) == 1 or aa[0] != idx[-2] else aa[1])
    if p[idx[24], 1] < 0.628:
        idx.reverse()
    assert len(idx) == 169
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(p), len(p))).tocsr()

    def dist(src):
        return dijkstra(graph, indices=src, min_only=True, directed=False, unweighted=True).astype(int)

    u = dist(idx[:25])
    v = dist(idx[-61:])
    assert u.max() == 60 and v.max() == 24
    assert len(np.unique(u * 25 + v)) == len(p)
    order = np.argsort(u * 25 + v)
    grid = p[order].reshape(61, 25, 3)
    spl = [RectBivariateSpline(np.linspace(0, 1, 61), np.linspace(0, 1, 25), grid[:, :, i]) for i in range(3)]
    s = np.sign(p[0, 2])

    def point(u, v, depth):
        d = 0.223 + 1.013 * u**1.25
        return np.array([a.ev(u, v) for a in spl]) + depth * np.array(
            [np.cos(d), -0.44 + 0.14 * u, -s * np.sin(d)]
        )

    return point


def lights(g):
    chrome = g.mat("EM2 vapor deposited aluminum", (0.76, 0.79, 0.81), 0.855, 0.17)
    railmat = g.mat("EM2 precision lens molding", (0.44, 0.49, 0.53), 0.61, 0.132)
    socket = g.mat("H1 recessed bulb liner", (0.026, 0.028, 0.032), 0.64, 0.32)
    clear = g.mat("Satin prismatic diffuser", (0.44, 0.49, 0.52), 0.59, 0.195)
    for side, s in [("Left", 1), ("Right", -1)]:
        parent = "Headlamp" + side
        stem = parent + " · "
        lens = lampmap(g, stem + "Clear optical polycarbonate")
        housing = Geometry()
        beads = Geometry()
        bowl = Geometry()
        bulb = Geometry()
        well = Geometry()
        indicator = Geometry()
        ridge = Geometry()
        shutter = Geometry()

        def put(part, geo, mat, hard=False):
            n = stem + part
            a, f = geo.arrays()
            if hard:
                a["NORMAL"] = normals(a["POSITION"], f, weld=False)
            g.replace(n, a, f)
            g.primitive(n)["material"] = g.materials[mat]

        # Bridge across the gap between the cups with a formed backplate.
        # Each recess tapers down behind the center of the reflector.
        midpoints = [(0.202, 0.142, 0.352, 0.043), (0.542, 0.179, 0.394, 0.052)]

        def bed(u, v):
            recess = 0
            for mid, w, h, lean in midpoints:
                b = (v - 0.504) / h
                a = (u - mid + lean * b) / w
                rr = np.hypot(a, b)
                recess = max(recess, 0.033 * smooth(rr, 1.15, 0.35))
            return lens(u, v, 0.013 + recess + 0.0016 * np.cos(23 * u - 1.6 * v))

        grid(
            housing,
            [[bed(u, v) for v in np.linspace(0.018, 0.979, 33)] for u in np.linspace(0.011, 0.99, 71)],
            [-1, 0.32, s * 0.76],
        )
        for mid, w, h, lean in midpoints:

            def dish(a, b, d=0):
                r = np.hypot(a, b)
                a /= max(r, 1)
                b /= max(r, 1)
                return lens(mid + w * a - lean * b, 0.50 + h * b, 0.006 + 0.027 * (1 - a * a - b * b) + d)

            T = np.arange(96) * np.pi / 48
            for r, radius, dep in [(1, 0.0027, 0.0002), (0.971, 0.0015, -0.0012), (0.267, 0.0011, 0.001)]:
                beads.tube([dish(np.cos(t) * r, np.sin(t) * r, dep) for t in T], radius, 7, True)
            # Broad vertical louvers, with the short horizontal facets below
            # the filament. Keep the shoulder crisp across the chamber divider.
            U, V = (15, 5) if w > 0.19 else (11, 5)
            for i in range(U):
                for j in range(V):
                    u = 2 * i / U - 1
                    v = 2 * j / V - 1
                    if np.hypot(u + 1 / U, v + 1 / V) > 1.21:
                        continue
                    for lo, hi in [(0, 0.41), (0.41, 1)]:
                        q = []
                        for x, y in [(lo, 0), (hi, 0), (hi, 1), (lo, 1)]:
                            depth = (-0.00136 if x == 0.41 else 0.00019) + 0.00136 * (y - 0.5) * np.sin(
                                i * 1.67 + j * 3.1
                            )
                            q.append(dish(u + 2 * x / U, v + 2 * y / V, depth))
                        bowl.patch(q, [[0, 1, 2], [0, 2, 3]], toward=[-1, 0.24, s * 0.53])
            o = lens(mid, 0.504, 0.023)
            n = [-1, 0.18, s * 0.24]
            disc(well, o, n, [(-0.013, 0.009), (0.002, 0.0115), (0.002, 0.00005)])
            disc(beads, o, n, [(-0.002, 0.011), (0.003, 0.010), (0.003, 0.008), (0.001, 0.0075)])
            disc(
                bulb,
                o,
                n,
                [
                    (0.001, 0.0046),
                    (0.009, 0.0048),
                    (0.014, 0.0071),
                    (0.016, 0.0065),
                    (0.018, 0.003),
                    (0.019, 0.0001),
                ],
            )
            shutter.tube(
                [
                    dish(0, -0.8),
                    np.array(o) + [-0.011, -0.023, s * 0.002],
                    np.array(o) + [-0.014, -0.003, s * 0.003],
                ],
                0.00121,
                7,
            )
        for v in [0.085, 0.119, 0.869, 0.906, 0.945]:
            ridge.tube([lens(u, v, 0.004) for u in np.linspace(0.045, 0.954, 58)], 0.00125, 7)
        for v in np.linspace(0.14, 0.84, 7):
            beads.tube([lens(u, v, 0.0048) for u in np.linspace(0.872, 0.972, 14)], 0.00158, 8)

        def turn(u, v, d=0):
            a = 0.743 + 0.103 * u + 0.024 * np.sin(v * np.pi)
            b = 0.207 + 0.548 * v - 0.04 * u * (1 - v)
            return lens(a, b, 0.0067 + 0.0018 * u + d)

        for i in range(11):
            for j in range(9):
                q = [
                    turn((i + x) / 11, (j + y) / 9, d)
                    for x, y, d in [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0.42, 0.51, -0.0011)]
                ]
                indicator.patch(q, [[k, (k + 1) % 4, 4] for k in range(4)], toward=[-0.6, 0.31, s])
        for u in np.linspace(0.08, 0.94, 9):
            ridge.tube([turn(u, v, -0.0023) for v in np.linspace(0, 1, 19)], 0.00085, 6)
        put("Optical vacuum aluminium", bowl, chrome, True)
        put("Reflector bright folds", housing, clear)
        put("Chromed bezel", beads, "Chromed bezel")
        put("Amber indicator", indicator, "Amber indicator", True)
        put("Brake casting", well, socket)
        add(g, parent + " | halogen capsule caps", parent, bulb, chrome)
        add(g, parent + " | molded perimeter flutes", parent, ridge, railmat)
        add(g, parent + " | shield retaining clips", parent, shutter, chrome)
    pbr(g, "Clear optical polycarbonate", [0.28, 0.335, 0.366], 0.065, 0.044, 0.123, coat=(0.72, 0.046))
    pbr(g, "Amber indicator", [0.54, 0.12, 0.021], 0.25, 0.48, coat=(0.21, 0.12))
    pbr(g, "Deep garnet optical cavity", [0.19, 0.002, 0.004], 0.154, 0.30, coat=(0.74, 0.061))
    pbr(g, "Polished rear lens", [0.53, 0.014, 0.018], 0.063, 0.026, 0.23, coat=(0.88, 0.059))


def glazing(g):
    from crv import perimeter

    # Narrow black ceramic margins and the painted reveal in the EX roof.
    ceramic = g.mat("Fritted ceramic edge", (0.005, 0.007, 0.010), 0.19, 0.21)
    for parent in ["Windshield", "BackGlass", "Moonroof"]:
        name = (
            parent
            + " · "
            + ("Moonroof smoked safety glass" if parent == "Moonroof" else "Smoke blue-green glass")
        )
        pts, n = perimeter(g, name, 1, 1)
        inner = unit(pts.mean(0) - pts)
        depth = 0.030 if parent == "Moonroof" else 0.016
        ring = Geometry()
        ring.rings([pts + inner * d + n * 0.00044 for d in [-0.002, 0.001, depth]], toward=[0, 1, 0])
        add(g, parent + " | ceramic margin", parent, ring, ceramic)
        if parent == "Moonroof":
            lip = Geometry()
            lip.rings([pts - n * 0.002, pts - n * 0.013, pts - 0.018 * n + 0.026 * inner], toward=[0, 1, 0])
            add(g, "Moonroof | channel liner", parent, lip, "Weatherstrips")
    # The apron liner is charcoal plastic, visible through the gaps between
    # the tread crown and the outer hem. Leave the wheel and brakes independent.
    for side in (-1, 1):
        liner = Geometry()
        for axle in (-1.30937, 1.30937):
            coords = []
            for a in np.linspace(0.035, np.pi - 0.035, 92):
                r = 0.3485 if axle > 0 else 0.3497
                coords.append(
                    [
                        [axle + r * np.cos(a), 0.303 + r * 1.042 * np.sin(a), s * side]
                        for s in (0.61, 0.699, 0.805, 0.819)
                    ]
                )
            grid(liner, coords, [0, -1, 0])
        add(
            g,
            "Front and rear wheel arch splash shields " + ("L" if side > 0 else "R"),
            "Body",
            liner,
            g.mat("Textured wheelhouse shield", (0.009, 0.010, 0.012), 0, 0.87),
        )


def build():
    g = Editor("civic")
    sheetmetal(g)
    wheel(g)
    lights(g)
    glazing(g)
    pbr(g, paint, [0.465, 0.0086, 0.007], 0.207, 0.035, coat=(0.74, 0.096))
    pbr(g, "Smoke blue-green glass", [0.021, 0.042, 0.058], 0.069, 0.18, 0.658, coat=(0.48, 0.061))
    save(g, "civic")


if __name__ == "__main__":
    build()
