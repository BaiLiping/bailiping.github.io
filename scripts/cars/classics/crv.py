"""Rebuild RD7 lamp chambers, glazing trim, roof and rear carrier hardware."""

from common import *
from scipy.interpolate import PchipInterpolator

BP = "Pivot_Body_Assembly"
TP = "Pivot_Tailgate"
GP = "Pivot_RearGlass"
black = "Mat_Trim_Matte_Black"
chrome = "Mat_Mirror_Chrome"


def newpart(g, n, geo, mat=None):
    assert np.isfinite(geo.positions).all() and len(geo.faces) > 0, n
    a, f = geo.arrays()
    if n.endswith(("Flutes", "Amber_Lens", "Corner_Optics")):
        a["NORMAL"] = normals(a["POSITION"], f, weld=False)

    g.replace(n, a, f)
    if mat:
        g.primitive(n)["material"] = g.materials[mat]


def lights(g):
    lens = "CRV_Headlight_Lens_Headlight_Clear_"
    surface = Cast(g, lens)
    # A plated freeform bowl and parking reflector behind the same curved
    # polycarbonate cover. Chamber dimensions are in the native 18 mm units.
    facets = Geometry()
    bezel = Geometry()
    back = Geometry()
    shield = Geometry()
    socket = Geometry()
    amber = Geometry()
    reflex = Geometry()
    ribs = Geometry()
    trim = Geometry()
    turn = Geometry()

    def lens_point(s, z, y, d):
        x = surface(y, z * s)
        if not np.isfinite(x):
            raise ValueError((z, y))
        return np.array([x - d, y, s * z])

    lenspts, faces = g.arrays(lens)
    p = lenspts["POSITION"].copy()
    x, y, z = p.T
    r = np.hypot((abs(z) - 32.43) / 6.7, (y - 43.34) / 5.65)
    r2 = np.hypot((abs(z) - 23.70) / 2.0, (y - 39.45) / 1.9)
    # A continuous rolled background closes even at very oblique viewing angles.
    x -= (
        0.45
        + 3.1 * smooth(r, 1.10, 0.85)
        + 1.2 * smooth(r2, 1.05, 0.78)
        + 0.07 * np.sin(2.4 * abs(z) + 0.1 * y)
    )
    back.patch(p, faces)
    for s in (-1, 1):
        for cy, cz, rh, rw, depth, cols, rows in [
            (43.34, 32.43, 5.32, 6.42, 2.52, 25, 11),
            (39.45, 23.70, 1.49, 1.73, 1.04, 13, 7),
        ]:

            def dish(u, v, d=0):
                rad = np.hypot(u, v)
                u, v = u / max(1, rad), v / max(1, rad)
                return lens_point(s, cz + u * rw, cy + v * rh, 0.24 + depth * (1 - u * u - v * v) + d)

            # Fluted stamped segments, deliberately flat at the borders. Split each
            # cell at its vertical ridge to produce opposing specular highlights.
            for i in range(cols):
                for j in range(rows):
                    u0 = 2 * i / cols - 1
                    v0 = 2 * j / rows - 1
                    if np.hypot(u0 + 1 / cols, v0 + 1 / rows) > 1.105:
                        continue
                    for a, b in [(0, 0.46), (0.46, 1)]:
                        q = []
                        for h, k in [(a, 0), (b, 0), (b, 1), (a, 1)]:
                            u = u0 + 2 * h / cols
                            v = v0 + 2 * k / rows
                            d = (
                                (0.112 if h == 0.46 else 0)
                                + (0.105 * np.cos(i * 13.9 + j * 9.5)) * (k - 0.5)
                                + 0.047 * np.sin(9.4 * i + 1.6 * j) * h
                            )
                            q.append(dish(u, v, d))
                        if np.linalg.norm(np.cross(q[1] - q[0], q[2] - q[0])) > 1e-5:
                            facets.patch(q, [[0, 1, 2], [0, 2, 3]], toward=[1, 0.22, s * 0.4])
            t = np.arange(128) * 2 * np.pi / 128
            for r0, d, w in [(1.018, -0.015, 0.135), (0.982, -0.062, 0.062), (0.927, -0.018, 0.043)]:
                path = [
                    lens_point(s, cz + r0 * rw * np.cos(a), cy + r0 * rh * np.sin(a), 0.22 + d) for a in t
                ]
                bezel.tube(path, w if depth > 2 else w * 0.52, 8, True)
            center = lens_point(s, cz, cy, 1.21 if depth > 2 else 0.50)
            axis = np.array([1.0, 0.04, s * 0.08])
            size = 1 if depth > 2 else 0.32
            disc(
                socket,
                center,
                axis,
                [
                    (-1.66 * size, 0.84 * size),
                    (-0.49 * size, 1.18 * size),
                    (-0.18 * size, 1.21 * size),
                    (-0.09 * size, 0.15 * size),
                ],
            )
            disc(
                bezel,
                center,
                axis,
                [
                    (-0.29 * size, 1.16 * size),
                    (-0.06 * size, 1.11 * size),
                    (0.018 * size, 1.02 * size),
                    (0.018 * size, 0.83 * size),
                    (-0.17 * size, 0.73 * size),
                ],
            )
            disc(
                shield,
                center,
                axis,
                [
                    (h * size, r * size)
                    for h, r in [
                        (-0.68, 0.78),
                        (-0.025, 0.78),
                        (0.16, 0.70),
                        (0.31, 0.5),
                        (0.41, 0.25),
                        (0.44, 0.001),
                    ]
                ],
            )
        # Amber turn signal above the red-orange return. The second reflector
        # sweeps around the fender and is kept distinct from the main chamber.
        for marker, lo, hi, profile in [
            (
                False,
                46.13,
                52.07,
                [
                    (46.13, 39.7, 40.5),
                    (46.55, 38.69, 42.1),
                    (47.9, 37.18, 43.72),
                    (48.85, 35.6, 43.8),
                    (49.55, 35.31, 43.68),
                    (50.84, 35.58, 43.29),
                    (51.47, 36.64, 42.85),
                    (52.07, 39.35, 41.85),
                ],
            ),
            (
                True,
                38.54,
                46.79,
                [
                    (38.54, 41.72, 42.42),
                    (39.4, 40.24, 43.9),
                    (41.0, 39.66, 44.22),
                    (43.34, 39.62, 44.05),
                    (45.55, 39.47, 43.88),
                    (46.25, 40.98, 43.44),
                    (46.79, 42.38, 42.94),
                ],
            ),
        ]:
            a = np.array(profile)
            bounds = PchipInterpolator(a[:, 0], a[:, 1:], axis=0)

            def chamber(u, v, d=0):
                y = lo + (hi - lo) * v
                z0, z1 = bounds(y)
                return lens_point(s, z0 + u * (z1 - z0), y, 0.175 + d)

            path = (
                [chamber(u, 0) for u in np.linspace(0, 1, 18)[:-1]]
                + [chamber(1, v) for v in np.linspace(0, 1, 41)[:-1]]
                + [chamber(u, 1) for u in np.linspace(1, 0, 18)[:-1]]
                + [chamber(0, v) for v in np.linspace(1, 0, 41)[:-1]]
            )
            bezel.tube(path, 0.069, 7, True)
            U, V = (22, 36) if marker else (19, 10)
            for i in range(U):
                for j in range(V):
                    p = [
                        chamber((i + u) / U, (j + v) / V, d)
                        for u, v, d in [
                            (0, 0, 0.03),
                            (1, 0, 0.03),
                            (1, 1, 0.03),
                            (0, 1, 0.03),
                            (0.5, 0.5, -0.025 if marker else -0.082),
                        ]
                    ]
                    (reflex if marker else amber).patch(
                        p, [[k, (k + 1) % 4, 4] for k in range(4)], toward=[1, 0.15, s * 0.8]
                    )
            for u in np.linspace(0.035, 0.96, 24 if marker else 14):
                ribs.tube(
                    [chamber(u, v, -0.025) for v in np.linspace(0.10, 0.93, 21)],
                    0.024 if marker else 0.043,
                    6,
                )
        # Molded diffuser ridge under the H4 bulb.
        for i in range(27):
            z = 29 + 0.31 * i
            strip(
                turn,
                surface,
                [(y, z * s) for y in np.linspace(37.93, 38.43 + 0.58 * gauss(z, 33.0, 3.2), 7)],
                -0.22,
                0.048,
            )
        for z in np.linspace(28.7, 29.52, 4):
            strip(
                trim,
                surface,
                [(y, (z + 0.27 * (y - 48.5)) * s) for y in np.linspace(47.52, 49.29, 11)],
                -0.215,
                0.072,
            )
    newpart(
        g,
        "CRV_Headlight_Housing_Lamp_Prismatic_I",
        back,
        g.mat("RD7 formed reflector shroud", (0.44, 0.46, 0.49), 0.93, 0.185),
    )
    newpart(g, "CRV_Headlight_Reflector_Headlight_Reflec", bezel)
    newpart(
        g,
        "CRV_Headlight_Reflector_Flutes",
        facets,
        g.mat("RD7 aluminised H4 facets", (0.69, 0.70, 0.70), 0.96, 0.122),
    )
    newpart(
        g,
        "CRV_Headlight_Reflector_Lamp_Amber_Lens",
        amber,
        g.mat("RD7 signal prisms", (0.81, 0.133, 0.003), 0.42, 0.19),
    )
    newpart(
        g,
        "CRV_Headlight_Corner_Optics",
        reflex,
        g.mat("RD7 side reflector honeycomb", (0.57, 0.059, 0.002), 0.35, 0.245),
    )
    newpart(g, "CRV_Headlight_Bulb_Shields", shield, chrome)
    newpart(
        g,
        "CRV_Headlight_Bulb_Halogen_Bulb",
        socket,
        g.mat("RD7 shield shadow", (0.038, 0.044, 0.05), 0.6, 0.24),
    )
    newpart(g, "CRV_Headlight_Bulb_Headlight_Reflec", turn)
    add(
        g,
        "CRV_Headlight_Turn_Fluting",
        BP,
        ribs,
        g.mat("Amber clarifier ribs", (0.65, 0.09, 0.005), 0.39, 0.23),
    )
    add(g, "CRV_Headlight_Moulded_Ridges", BP, trim, chrome)


def perimeter(g, N, i, s):
    a, f = g.arrays(N)
    p = a["POSITION"] + g.origin(N)
    n = a["NORMAL"]
    f = f[(s * n[:, i][f] > 0.1).all(1)]
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    edges, c = np.unique(np.sort(e, axis=1), axis=0, return_counts=True)
    adj = {}
    for j, k in edges[c == 1]:
        adj.setdefault(j, []).append(k)
        adj.setdefault(k, []).append(j)
    paths = []
    while adj:
        idx = [next(iter(adj))]
        while idx[-1] in adj:
            aa = adj.pop(idx[-1])
            idx.append(aa[0] if len(idx) == 1 or aa[0] != idx[-2] else aa[1])
        paths.append(idx[:-1])
    idx = max(paths, key=len)
    return p[idx], n[idx]


def windows(g):
    frit = g.mat("Fired graphite perimeter", (0.005, 0.007, 0.013), 0.16, 0.19)
    for N, i, sgn, w in [
        ("CRV_Glass_Windshield_Automotive_Glass", 0, 1, 1.15),
        ("CRV_Glass_RearHatch_Privacy_Glass", 0, -1, 1.32),
    ]:
        pts, n = perimeter(g, N, i, sgn)
        tang = unit(np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0))
        inward = unit(np.cross(n, tang))
        if (inward * (pts.mean(0) - pts)).sum() < 0:
            inward = -inward
        dist = w * (1 + 0.62 * smooth(pts[:, 1], 67.0, 63.0) + 0.55 * smooth(pts[:, 1], 81.0, 86.0))
        edge = Geometry()
        edge.rings(
            [
                pts + inward * (dist * q)[:, None] + n * (0.019 + 0.018 * q)
                for q in (-0.11, 0.12, 0.43, 0.75, 1)
            ],
            toward=n.mean(0),
        )
        add(
            g,
            N.replace("_Automotive_Glass", "").replace("_Privacy_Glass", "") + "_Ceramic_Frit",
            g.parent(N),
            edge,
            frit,
        )
    # Recreate the thin fired traces following the curved flip-up glass.
    pane = "CRV_Glass_RearHatch_Privacy_Glass"
    surface = Cast(g, pane, 0, -1)
    heater = Geometry()
    buttons = Geometry()
    fasteners = Geometry()
    plate = Geometry()
    for y in np.linspace(67.72, 84.43, 13):
        z = 30.9 - (y - 67.72) * 0.265
        strip(
            heater,
            surface,
            [(y - 0.18 * (1 - (u / z) ** 2), u) for u in np.linspace(-z, z, 42)],
            -0.135,
            0.039,
            5,
        )
    for s in (-1, 1):
        strip(
            heater,
            surface,
            [(y, s * (30.9 - (y - 67.72) * 0.265)) for y in np.linspace(67.18, 84.77, 40)],
            -0.135,
            0.097,
            6,
        )
        c = surface.p(82.65, 24.5 * s, 0.014)
        disc(buttons, c, [-1, 0.42, 0.031 * s], [(-0.2, 0.51), (0.11, 0.51), (0.19, 0.42), (0.19, 0.001)], 24)
        disc(
            fasteners,
            c,
            [-1, 0.42, 0.031 * s],
            [(0.16, 0.34), (0.245, 0.31), (0.28, 0.11), (0.28, 0.001)],
            24,
        )
    center = surface.p(66.86, -4.58)
    for geo, dx, sy, sz in [(buttons, 0.091, 0.93, 1.83), (plate, 0.38, 0.54, 1.43)]:
        t = np.arange(40) * np.pi / 20
        sc = lambda a: np.sign(a) * abs(a) ** 0.37
        geo.rings(
            [
                center
                + np.column_stack(
                    [-dx - k + 0.37 * sy * r * sc(np.sin(t)), sy * r * sc(np.sin(t)), sz * r * sc(np.cos(t))]
                )
                for k, r in [(-0.3, 1), (0.12, 1), (0.23, 0.82), (0.23, 0.001)]
            ],
            toward=[-1, 0.37, 0],
        )
    add(
        g,
        "CRV_RearGlass_Demister_Grid",
        GP,
        heater,
        g.mat("Ceramic heater ink", (0.124, 0.058, 0.021), 0.27, 0.68),
    )
    add(g, "CRV_RearGlass_Hinge_Seals_And_Release", GP, buttons, black)
    add(
        g,
        "CRV_RearGlass_Hinge_Studs",
        GP,
        fasteners,
        g.mat("Galvanised hinge caps", (0.26, 0.26, 0.25), 0.61, 0.3),
    )
    add(g, "CRV_RearGlass_Release_Button", GP, plate, chrome)
    for s, tag in [(1, "R"), (-1, "L")]:
        n = "CRV_Glass_Door_R" + tag + "_Privacy_Glass"
        surf = Cast(g, n, 2, s)
        post = Geometry()
        coords = []
        for y in np.linspace(61.55, 86.56, 68):
            x = -49.6 + 0.062 * (y - 62.0)
            pp = [
                surf.p(x + r, y, d)
                for r, d in [
                    (-0.53, -0.01),
                    (-0.47, 0.125),
                    (-0.37, 0.19),
                    (0.37, 0.19),
                    (0.47, 0.125),
                    (0.53, -0.01),
                ]
            ]
            if np.isfinite(pp).all():
                coords.append(pp)
        grid(post, coords, [0, 0.2, s])
        add(g, "CRV_Door_Weatherstrip_R" + tag + "_Division_Post", g.parent(n), post, black)
        # Deep rolled channels at the roof edges. The earlier trim sat below
        # the painted roof, so the profile and rear mounting feet disappeared.
        q = Geometry()
        controls = np.array(
            [
                [-100.0, 89.41, 0.03],
                [-99.0, 89.84, 0.49],
                [-97.5, 90.13, 0.91],
                [-96, 90.4, 1],
                [-85, 91.46, 1],
                [-65, 92.0, 1],
                [-46, 91.92, 1],
                [-26, 91.49, 1],
                [-8, 90.82, 1],
                [3, 90.24, 1],
                [8, 89.81, 0.94],
                [10, 89.57, 0.70],
                [11.3, 89.30, 0.44],
                [12.15, 89.12, 0.02],
            ]
        )
        curve = PchipInterpolator(controls[:, 0], controls[:, 1:], axis=0)
        t = np.arange(24) * np.pi / 12
        rings = []
        # Snap the feet to the section height at the roof edge. The thin shoulder
        # drops into the shell so the channel has a continuous, closed underside.
        for x in np.linspace(-100, 12.15, 106):
            y, w = curve(x)
            z = 31.00 + 0.48 * smooth(x, -9, 16)
            sc = lambda a: np.sign(a) * abs(a) ** 0.72
            rings.append(
                np.column_stack(
                    [
                        np.full(len(t), x),
                        y - 0.28 + w * (sc(np.sin(t)) + 1) * 0.86,
                        s * (z + w * 1.52 * sc(np.cos(t))),
                    ]
                )
            )
        q.rings(rings, reverse=s > 0)
        add(g, "CRV_RoofRail_Upper_Channel_" + tag, BP, q, black)


def spare(g):
    # Lower the entire spare and carrier together. The original upper welt
    # obscured the H on the flip-up pane. Leave clearance at the bumper.
    for n in list(g.lookup):
        if n.startswith("CRV_Spare"):
            pos = g.part(n)["translation"]
            pos[1] -= 1.96
            pos[2] += 0.84
    pbr(g, "Mat_Spare_Cover_Edge", [0.067, 0.069, 0.075], 0.51)
    pbr(g, "Mat_Spare_Cover_Vinyl", rough=0.55)
    m = g.doc["materials"][g.materials["Mat_Spare_Cover_Vinyl"]]
    m["emissiveFactor"] = [0.012, 0.013, 0.014]
    rubber = Geometry()
    pull = Geometry()
    o = [-128.71, 31.72, 13.50]
    for s in (-1, 1):
        rubber.tube(
            eased([[-128.2, 32, 13.5], [-127.9, 31, 13.5 + 0.62 * s], [-127, 30.5, 13.5 + 1.6 * s]], 16), 0.14
        )
        disc(
            pull,
            np.array(o) + [0, 0, 0.49 * s],
            [-0.8, -0.4, 0],
            [(-0.35, 0.18), (0.05, 0.24), (0.08, 0.001)],
            20,
        )
    add(g, "CRV_SpareCover_Drawcord", TP, rubber, black)
    add(g, "CRV_SpareCover_Eyelets", TP, pull, chrome)


def build():
    g = Editor("crv")
    lights(g)
    windows(g)
    spare(g)
    pbr(g, "Mat_Cladding_Charcoal", [0.052, 0.057, 0.062], 0.465, 0.025, coat=(0.047, 0.25))
    pbr(g, "Mat_Body_Paint", [0.018, 0.060, 0.198], 0.231, 0.54, coat=(0.89, 0.081))
    save(g, "crv")


if __name__ == "__main__":
    build()
