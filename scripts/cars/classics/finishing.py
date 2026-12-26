"""Follow-up geometry on the Honda and Acura releases. All dimensions in the GLB coordinate systems."""

from common import Cast, Geometry, add, pbr, disc, grid, unit, normals, deform, gauss, smooth
from scipy.interpolate import RectBivariateSpline, PchipInterpolator
import numpy as np

TAU = 2 * np.pi


def power(x, q):
    return np.sign(x) * abs(x) ** q


def install(g, name, geo, mat, flat=False):
    """Replace a single-material part, retaining the object and all existing rig links."""
    assert len(geo.faces) > 0 and np.isfinite(geo.positions).all(), name
    p = np.asarray(geo.positions) - g.origin(name)
    f = np.asarray(geo.faces)
    if flat:
        # Keep a crease at each reflector facet, independent of the adjacent cell.
        p = p[f].reshape(-1, 3)
        f = np.arange(len(p)).reshape(-1, 3)
    good = np.linalg.norm(np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]]), axis=1) > 1.0e-12
    f = f[good]
    normal = normals(p, f, weld=not flat)
    g.replace(name, dict(POSITION=p, NORMAL=normal), f)
    g.primitive(name)["material"] = g.materials[mat]


def faceted(geo, pt, cols, rows, axis, depth):
    """A four-way reflex prism, including the crown on the lower cut."""
    for i in range(cols):
        for j in range(rows):
            u, v = i / cols, j / rows
            q = [pt(u + a / cols, v + b / rows, 0) for a, b in [(0, 0), (1, 0), (1, 1), (0, 1)]]
            if not np.isfinite(q).all():
                continue
            u += (0.47 + 0.053 * np.sin(0.4 * j)) / cols
            v += (0.52 + 0.079 * np.sin(0.57 * i)) / rows
            peak = pt(
                u,
                v,
                depth * (0.87 + 0.085 * np.sin(0.51 * i + 0.38 * j) + 0.045 * np.cos(1.02 * i - 0.66 * j)),
            )
            if np.isfinite(peak).all():
                geo.patch(q + [peak], [[i, (i + 1) % 4, 4] for i in range(4)], toward=axis)


def rect(u, v, r=0.22):
    a = 2 * u - 1
    b = 2 * v - 1
    # Round off just the corners of the broad rectangular optical field.
    x = power(a, 1)
    y = power(b, 1)
    w = max(0, (abs(a) - 1 + r) / r)
    h = max(0, (abs(b) - 1 + r) / r)
    return x * (1 - 0.067 * w * h * h), y * (1 - 0.112 * h * w * w)


def billet(g, n, depth):
    # Raise stamped hatch letters from their original outlines. Front and back
    # are joined only across boundary edges, including each letter's counters.
    a, f = g.arrays(n)
    p = a["POSITION"].astype(float) + g.origin(n)
    edges = np.vstack((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
    _, i, c = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True, return_index=True)
    ed = edges[i[c == 1]]
    if not len(ed):
        return
    geo = Geometry()
    d = np.array([depth, 0, 0])
    geo.patch(p + d, f, toward=[1, 0, 0])
    for a0, b in ed:
        geo.patch([p[a0] - d * 0.45, p[b] - d * 0.45, p[b] + d, p[a0] + d], [[0, 1, 2], [0, 2, 3]])
    install(g, n, geo, g.mat("Chrome hatch script", (0.68, 0.72, 0.76), 0.89, 0.18), True)


def acura(g):
    # DC2 three-door 33501-ST7-A11. Fit a separate pressure-formed shell over
    # the red and reverse Fresnel fields, following the original swept lens.
    base = "Body · Ruby tail lamp"
    skin = Cast(g, base)
    g.remove_islands("Body · Tail lens edge", lambda p: np.max(abs(p[:, 2])) < 0.33)
    # The license plate lettering shares the original mesh. Its UV tangent
    # stream is a separate, uncompressed accessor indexed in decoder order.
    name = "Body · Reverse light lens"
    a, f = g.arrays(name)
    tangent = g.primitive(name)["attributes"].get("TANGENT")
    if tangent is not None:
        a["TANGENT"] = g.get_accessor(tangent)
    g.remove_islands("Body · Reverse light lens", lambda p: p[:, 1].min() > 0.70)
    # Interpolate the actual combination lens. Avoid evaluating the
    # relatively expensive triangle query for every tiny prism corner.
    y = np.linspace(0.718, 0.814, 31)
    z = np.linspace(0.202, 0.739, 124)
    vals = np.array([[skin(i, j) for j in z] for i in y])
    for j in range(len(y)):
        ok = np.isfinite(vals[j])
        vals[j] = np.interp(z, z[ok], vals[j, ok])
    fn = RectBivariateSpline(y, z, vals)
    bed = Geometry()
    rings = Geometry()
    tri = Geometry()
    white = Geometry()
    seal = Geometry()
    shell = Geometry()
    fins = Geometry()
    inset = Geometry()
    sidefield = Geometry()
    for s in (-1, 1):
        for k, center, w, h, cols, rows in [
            (0, 0.268, 0.0528, 0.0348, 18, 12),
            (1, 0.444, 0.100, 0.0391, 35, 22),
            (2, 0.652, 0.061, 0.0395, 24, 20),
        ]:

            def pt(u, v, d):
                a, b = rect(u, v)
                x = center + w * a
                yy = 0.7661 + 0.0018 * k + h * b
                # Preserve the slight crown of the optics and the interrupted
                # horizontal band beside the reversing chamber.
                offset = 0.00491 + 0.00167 * (1 - b * b) + 0.00194 * (1 - a * a)
                return np.array([fn.ev(yy, x) + offset + d, yy, s * x])

            faceted(
                white if k == 0 else tri, pt, cols, rows, [1, 0, s * 0.3], 0.00065 if not k else 0.00123
            )
            t = np.arange(96) * TAU / 96
            disk = []
            for rad, d in [
                (0.001, 0.00212),
                (0.45, 0.00208),
                (0.81, 0.00199),
                (0.967, 0.00183),
                (1.016, 0.00154),
                (1.053, 0.00077),
                (1.074, -0.00015),
                (1.105, -0.0027),
            ]:
                disk.append(
                    [
                        pt(
                            0.5 + 0.5 * rad * power(np.cos(a), 0.468),
                            0.5 + 0.5 * rad * power(np.sin(a), 0.531),
                            d,
                        )
                        for a in t
                    ]
                )
            shell.rings(disk, toward=[1, 0, s * 0.2])
            bed.rings([disk[-1], disk[-2], disk[-3]], toward=[1, 0, s * 0.3])
            rings.tube(disk[-2], 0.00124, 8, True)
            seal.tube(disk[-1], 0.00065, 6, True)
            if k == 1:
                # The outer 30 percent of the centre lamp is an inset
                # retroreflecting patch with a much closer pitch.
                def small(u, v, d):
                    return pt(0.68 + 0.301 * u, 0.07 + 0.86 * v, d + 0.00115)

                faceted(inset, small, 19, 17, [1, 0, s * 0.33], 0.00083)
            for v in (0.235, 0.482, 0.724):
                fins.tube([pt(u, v, 0.00146) for u in np.linspace(0.035, 0.965, 40)], 0.00052, 6)
            if k == 0:
                # The narrow coaming is molded into the glass just inside
                # the reverse-light seal.
                shell.tube(disk[-4], 0.00118, 8, True)
                for u in np.arange(0.065, 0.95, 0.064):
                    fins.tube([pt(u, v, 0.00126) for v in np.linspace(0.064, 0.93, 21)], 0.00046, 6)
        for y0 in np.linspace(0.728, 0.804, 16):
            path = []
            for x0 in np.linspace(0.72, 0.811, 33):
                xx = skin(y0, s * x0)
                if np.isfinite(xx):
                    path.append([xx + 0.00055, y0, s * x0])
            if len(path) > 4:
                sidefield.tube(path, 0.00049, 5)
    red = g.mat("DC2 pressed cranberry lens", (0.86, 0.0009, 0.0028), 0.13, 0.195)
    reflex = g.mat("DC2 corner reflex prisms", (0.552, 0.0006, 0.002), 0.21, 0.175)
    clear = g.mat("DC2 silvered reverse prism", (0.842, 0.801, 0.781), 0.188, 0.264)
    ruby = g.mat("DC2 rolled ruby edge", (0.372, 0.0008, 0.0018), 0.094, 0.203)
    cover = g.mat("DC2 molded clear cover", (0.315, 0.331, 0.358), 0.035, 0.112)
    g.doc["materials"][g.materials[cover]]["alphaMode"] = "BLEND"
    pbr(g, cover, alpha=0.079, coat=(0.883, 0.062))
    for mat in (red, reflex, clear, ruby):
        pbr(g, mat, coat=(0.35, 0.12))
    pbr(g, "Wraparound rear lens", [0.52, 0.087, 0.10], 0.155, 0.145, coat=(0.72, 0.083))
    install(g, "Rear combination lamps · reflector cells", tri, red, True)
    install(g, "Reverse lenses · moulded flutes", white, clear, True)
    install(g, "Tail lamps · rounded reflector chambers", bed, ruby)
    install(g, "Tail lamps · chamber surrounds", rings, ruby)
    add(
        g,
        "Rear lamp chamber sealing beads",
        "Body",
        seal,
        g.mat("DC2 dark ruby welt", (0.139, 0.0005, 0.0018), 0.04, 0.24),
    )
    add(g, "Rear lamp curved optical windows", "Body", shell, cover)
    add(g, "Rear lamp lens reliefs", "Body", fins, cover)
    add(g, "Rear lamp side flutes", "Body", sidefield, ruby)
    add(g, "Rear lamp reflex side insert", "Body", inset, reflex)
    billet(g, "Liftback · Machined aluminum", 0.0021)


def crv(g):
    # The pre-facelift lamp has a white reversing window in its lower
    # red portion, and an amber turn chamber at the top of the pillar.
    body = "Pivot_Body_Assembly"
    gate = "Pivot_Tailgate"
    walls = Geometry()
    bright = Geometry()
    borders = Geometry()
    reflex = Geometry()
    edge = Geometry()
    mold = Geometry()
    rub = g.mat("RD7 red reflector face", (0.581, 0.002, 0.006), 0.26, 0.152)
    amb = g.mat("RD7 amber reflector face", (0.806, 0.205, 0.009), 0.32, 0.212)
    clear = g.mat("RD7 clear reflector face", (0.439, 0.532, 0.579), 0.532, 0.202)
    bright_mat = g.mat("RD7 tail return prisms", (0.403, 0.0015, 0.004), 0.437, 0.115)
    dark = g.mat("Lamp separation bead", (0.222, 0.001, 0.005), 0.217, 0.264)
    # Horizontal stations sampled at the lens boundary. Work inside the
    # rolled margin, including the part that curves around the rear quarter.
    sections = {
        "Red": [
            (46.85, 52.17, [(46.6, 36.64, 46.42), (52.35, 36.48, 46.28)], 26, 16),
            (58.90, 64.64, [(58.7, 36.0, 45.55), (61.0, 35.78, 45.06), (64.8, 35.14, 44.1)], 24, 17),
            (
                65.10,
                77.45,
                [(65.0, 35.05, 44.11), (69, 34.21, 42.78), (73, 33.36, 41.2), (77.69, 32.1, 38.85)],
                22,
                36,
            ),
        ],
        "Amber": [(78.19, 87.48, [(78, 32.0, 38.67), (82.0, 30.94, 36.78), (87.65, 29.24, 33.82)], 18, 20)],
        "Clear": [
            (52.92, 58.17, [(52.58, 36.49, 43.42), (55.5, 36.3, 43.18), (58.54, 36.07, 42.82)], 11, 13)
        ],
    }
    for kind, regions in sections.items():
        name = "CRV_Taillight_Tail_Outer_" + kind
        surface = Cast(g, name, 0, -1)
        prisms = Geometry()
        for lo, hi, profile, cols, rows in regions:
            curve = PchipInterpolator(np.array(profile)[:, 0], np.array(profile)[:, 1:], axis=0)
            for s in (-1, 1):

                def pt(u, v, d):
                    y = lo + (hi - lo) * v
                    a, b = curve(y)
                    a += 0.29
                    b -= 0.47
                    if kind == "Clear":
                        x, h = rect(u, v, 0.16)
                        u, v = (x + 1) * 0.5, (h + 1) * 0.5
                        y = lo + (hi - lo) * v
                        a += 0.415
                        b -= 0.094
                    z = a + u * (b - a)
                    q = surface.p(y, z * s, -0.174 + d)
                    return q

                # Choose a stronger relief on the turn and reversing lenses.
                faceted(prisms, pt, cols, rows, [-1, 0.3, s * 0.21], 0.071 if kind != "Clear" else 0.102)
                if kind == "Clear":
                    # The outside of the reversing optic wraps into a second
                    # red reflex stripe following the radius of the pillar.
                    stripe = Cast(g, "CRV_Taillight_Tail_Outer_Red", 0, -1)

                    def side_marker(u, v, d):
                        y = 52.82 + 5.33 * v
                        z = 43.53 - 0.58 * v + u * (2.18 + 0.09 * v)
                        return stripe.p(y, z * s, -0.129 + d)

                    faceted(reflex, side_marker, 9, 23, [-1, 0.19, s * 0.64], 0.074)
                    # A separate formed lip rounds the corners of the reverse window.
                    a = np.arange(102) * TAU / 102
                    for sc, d, r in [(1.025, 0.139, 0.083), (0.964, 0.133, 0.037)]:
                        coords = [
                            pt(
                                0.5 + 0.5 * sc * power(np.cos(t), 0.315),
                                0.5 + 0.5 * sc * power(np.sin(t), 0.35),
                                d,
                            )
                            for t in a
                        ]
                        (borders if sc > 1 else bright).tube(coords, r, 8, True)
                    for u in np.linspace(0.08, 0.92, 10):
                        bright.tube([pt(u, v, 0.159) for v in np.linspace(0.061, 0.94, 18)], 0.047, 7)
                if kind == "Amber":
                    for v in [0.728, 0.807, 0.877]:
                        edge.tube([pt(u, v, 0.094) for u in np.linspace(0.046, 0.89, 19)], 0.053, 7)
                    for u in np.linspace(0.064, 0.93, 14):
                        mold.tube([pt(u, v, 0.104) for v in np.linspace(0.055, 0.719, 16)], 0.032, 5)
                if kind == "Red":
                    # A separate outboard strip carries the side marker. A
                    # tightly ribbed square return is inset above the reversing light.
                    split = 0.639 if lo < 60 else 0.671

                    def panel(u, v, d):
                        return pt(0.023 + u * (split - 0.043), 0.047 + v * 0.906, d + 0.083)

                    faceted(reflex, panel, 19, rows, [-1, 0.32, s * 0.18], 0.078)
                    borders.tube([pt(split, v, 0.090) for v in np.linspace(0.04, 0.96, 24)], 0.033, 7)
                    for v in np.arange(0.122, 0.976, 0.184 if lo < 65 else 0.111):
                        walls.tube([pt(u, v, 0.132) for u in np.linspace(0.029, split, 22)], 0.041, 6)
                    for u in np.linspace(split + 0.026, 0.907, 6):
                        path = [pt(u, v, 0.107) for v in np.linspace(0.064, 0.94, 25)]
                        if np.isfinite(path).all():
                            walls.tube(path, 0.036, 6)
                if kind == "Red" and lo > 65:
                    # Preserve the diagonal shoulder as the body narrows.
                    frame = [
                        pt(
                            0.35 + 0.285 * power(np.cos(t), 0.71),
                            0.476 + 0.255 * power(np.sin(t), 0.71),
                            0.122,
                        )
                        for t in np.arange(72) * TAU / 72
                    ]
                    walls.tube(frame, 0.027, 7, True)
        install(
            g,
            "CRV_Taillight_" + kind + "_Prisms",
            prisms,
            {"Red": rub, "Amber": amb, "Clear": clear}[kind],
            True,
        )
    add(g, "CRV_Taillight_Red_Field", body, reflex, bright_mat)
    # Retain sharp edges between the densely molded return facets.
    n = "CRV_Taillight_Red_Field"
    p = np.asarray(reflex.positions)
    f = np.asarray(reflex.faces)
    p = p[f].reshape(-1, 3)
    f = np.arange(len(p)).reshape(-1, 3)
    g.replace(n, dict(POSITION=p, NORMAL=normals(p, f, weld=False)), f)
    add(
        g,
        "CRV_Taillight_Molded_Field_Edges",
        body,
        walls,
        g.mat("Ruby lens moldings", (0.435, 0.004, 0.006), 0.219, 0.205),
    )
    add(
        g,
        "CRV_Taillight_Amber_Upper_Stamping",
        body,
        edge,
        g.mat("Turn chamber shadow", (0.287, 0.046, 0.002), 0.28, 0.327),
    )
    add(g, "CRV_Taillight_Turn_Flutes", body, mold, amb)
    add(
        g,
        "CRV_Taillight_Reversing_Channels",
        body,
        bright,
        g.mat("Reversing lamp silver ribs", (0.193, 0.217, 0.254), 0.71, 0.213),
    )
    add(g, "CRV_Taillight_Chamber_Borders", body, borders, dark)
    pbr(g, "Mat_Tail_Outer_Red", [0.451, 0.002, 0.006], 0.057, 0.05, 0.403, coat=(0.82, 0.067))
    pbr(g, "Mat_Tail_Outer_Clear", [0.79, 0.851, 0.905], 0.09, 0.06, 0.22, coat=(0.93, 0.061))
    pbr(g, "Mat_Tail_Outer_Amber", [0.79, 0.174, 0.008], 0.084, 0.038, 0.391, coat=(0.86, 0.057))
    pbr(g, "Mat_Tail_Reverse_Clear", [0.24, 0.31, 0.34], 0.21, 0.38)
    pbr(g, "Mat_Tail_Ruby_Lens", [0.20, 0.001, 0.0035], 0.178, 0.36)
    # The spare has a stitched shoulder welt separating the vinyl face
    # from the heavier abrasion band. Add a secondary crimp around the face.
    surf = Cast(g, ["CRV_SpareCover_Spare_Cover_Edge", "CRV_SpareCover_Spare_Cover_Viny"], 0, -1)
    welt = Geometry()
    fold = Geometry()
    t = np.arange(169) * TAU / 169
    for radius, geo, width, d in [(16.47, welt, 0.103, 0.071), (16.88, fold, 0.059, 0.044)]:
        path = [surf.p(50.77 + radius * np.sin(a), 13.622 + radius * np.cos(a), d) for a in t]
        geo.tube(path, width, 8, True)
    add(
        g,
        "CRV_SpareCover_Inner_Welt",
        gate,
        welt,
        g.mat("Spare cover edge binding", (0.032, 0.034, 0.038), 0.08, 0.51),
    )
    add(
        g,
        "CRV_SpareCover_Inner_Fold",
        gate,
        fold,
        g.mat("Spare cover piping shadow", (0.009, 0.010, 0.011), 0.02, 0.65),
    )
    # Additional gather at the lower edge so the disk wraps onto the spare.
    for n in (
        "CRV_SpareCover_Spare_Cover_Viny",
        "CRV_SpareCover_Rolled_Piping",
        "CRV_SpareCover_Seam_Stitches",
        "CRV_SpareCover_Spare_Cover_Edge",
        "CRV_SpareCover_Inner_Welt",
        "CRV_SpareCover_Inner_Fold",
    ):

        def fold_edge(p):
            x, y, z = p.T
            h = y - 52.73
            w = z - 12.782
            angle = np.arctan2(h, w)
            r = np.hypot(w, h)
            mask = gauss(r, 17.4, 2.1) * smooth(x, -126, -129) * (0.53 + 0.47 * smooth(h, 4, -12))
            q = p.copy()
            q[:, 0] += mask * (
                0.151 * np.sin(17 * angle + 0.48 * w)
                + 0.114 * np.sin(29 * angle + 0.53 * r)
                + 0.211 * np.cos(11 * angle - 0.29 * r)
            )
            return q

        if n.endswith(("Inner_Welt", "Inner_Fold")):
            off = np.array(g.part(n)["translation"]) + g.origin(gate) + [0, 1.96, -0.84]
            deform(g, n, lambda p: fold_edge(p + off) - off)
        else:
            deform(g, n, fold_edge)
    # Pressed red bumper reflectors have a folded rounded return. The
    # actual amber, reverse and side markers remain separate above.
    reflector = Cast(g, "CRV_Bumper_Rear_Bumper_Reflector", 0, -1)
    cells = Geometry()
    for s in (-1, 1):

        def patch(u, v, d):
            z = 28.99 + (u - 0.5) * 8.87
            return reflector.p(26.346 + 2.146 * (v - 0.5), s * z, 0.032 + d)

        faceted(cells, patch, 36, 9, [-1, 0.032, s * 0.07], 0.058)
    if cells.faces:
        add(g, "CRV_Bumper_Rear_Reflex_Cells", body, cells, bright_mat)
    pbr(g, "Mat_Spare_Cover_Edge", [0.048, 0.050, 0.055], 0.485, 0.09, coat=(0.11, 0.22))
    pbr(g, "Mat_Spare_Cover_Vinyl", rough=0.448, coat=(0.094, 0.202))


def civic(g):
    paint = "R513 Rallye Red clear coat"
    for side, s in [("Left", 1), ("Right", -1)]:
        door = "Door" + side
        stem = door + " · "
        name = stem + paint
        # The EX has a body-colored, flush paddle on a narrow escutcheon.
        # Remove only its original islands. The actual door, return and
        # trim geometry continue to use the factory hinge.
        org = g.origin(name)

        def handle_part(p):
            x, y, z = (p + org).T
            return x.min() > 0.15 and x.max() < 0.42 and y.min() > 0.74 and y.max() < 0.845

        g.remove_islands(name, handle_part)
        g.remove_islands(stem + "Weatherstrips", handle_part)

        def pocket(p):
            q = p + org
            x, y, z = q.T
            w = x - 0.292
            h = y - 0.765 - 0.051 * w
            mask = smooth((abs(w / 0.066) ** 2.4 + abs(h / 0.025) ** 2.4) ** (1 / 2.4), 1.20, 0.54)
            # The stamped dish has a steep, rolled lower return into the
            # flat door. Press the panel itself in the handle footprint.
            blend = (
                smooth(abs(z), 0.782, 0.804)
                * smooth(x, 0.186, 0.219)
                * smooth(x, 0.39, 0.353)
                * smooth(y, 0.674, 0.706)
                * smooth(y, 0.806, 0.785)
            )
            target = 0.822 + 0.057 * (y - 0.74) - 0.0153 * mask
            q[:, 2] = s * (abs(z) * (1 - blend) + blend * target)
            return q - org

        a, f = g.arrays(name)
        p = a["POSITION"].astype(float)
        # Refine the dish without splitting the rest of the door. Split
        # only edges whose endpoints are both inside the broad work area.
        for _ in range(2):
            x, y, z = (p + org).T
            select = (x > 0.183) & (x < 0.402) & (y > 0.675) & (y < 0.83) & (abs(z) > 0.789)
            candidates = select[f].sum(1) >= 2
            f0 = f[~candidates]
            new = []
            edges = {}
            verts = []
            for tri in f[candidates]:
                polygon = []
                for u, v in zip(tri, np.roll(tri, -1)):
                    polygon.append(int(u))
                    if not select[u] or not select[v]:
                        continue
                    key = tuple(sorted([int(u), int(v)]))
                    if key not in edges:
                        edges[key] = len(p) + len(verts)
                        verts.append((p[u] + p[v]) * 0.5)
                    polygon.append(edges[key])
                if len(polygon) == 6:
                    a0, b0, c0, d0, e0, f1 = polygon
                    new.extend([[a0, b0, f1], [b0, c0, d0], [d0, e0, f1], [b0, d0, f1]])
                else:
                    mid = len(p) + len(verts)
                    verts.append(p[tri].mean(0))
                    new.extend([[q, w, mid] for q, w in zip(polygon, np.roll(polygon, -1))])
            p = np.vstack([p, verts])
            f = np.vstack([f0, new])
        pressed = pocket(p)
        n = normals(pressed, f, weld=False)
        authored = np.vstack([a["NORMAL"], n[len(a["NORMAL"]) :]])
        coincident = np.asarray((n * authored).sum(1) < 0)
        n[coincident] *= -1
        x, y, z = (p + org).T
        region = (x > 0.166) & (x < 0.423) & (y > 0.674) & (y < 0.83) & (abs(z) > 0.79)
        normal = authored.copy()

        # Use the derivative of the fitted cup on its visible front. An
        # area-weighted average would flatten the corners on this sparse grid.
        def cup(x, y):
            w = x - 0.292
            h = y - 0.765 - 0.051 * w
            return (
                0.822
                + 0.057 * (y - 0.74)
                - 0.0153 * smooth((abs(w / 0.066) ** 2.4 + abs(h / 0.025) ** 2.4) ** (1 / 2.4), 1.2, 0.54)
            )

        def sloped(x, y):
            e = 0.0007
            return unit(
                np.column_stack(
                    [
                        cup(x - e, y) - cup(x + e, y),
                        cup(x, y - e) - cup(x, y + e),
                        np.full(len(x), s * 2 * e),
                    ]
                )
            )

        mix = (
            smooth(x, 0.205, 0.226)
            * smooth(x, 0.379, 0.356)
            * smooth(y, 0.702, 0.728)
            * smooth(y, 0.8, 0.785)
        )[:, None]
        fitted = unit(n * (1 - mix) + sloped(x, y) * mix)
        normal[region] = fitted[region]
        g.replace(name, dict(a, POSITION=pressed, NORMAL=normal), f)
        # Backplate rounds off more sharply at the lock end. The paddle sits
        # proud along the bottom, forming a real grip underneath.
        bezel = Geometry()
        button = Geometry()
        gasket = Geometry()
        metal = Geometry()
        a = np.arange(100) * TAU / 100

        def paddle(w, h, r, d, x0=0.293, y0=0.791, hw=0.0875, hh=0.0175):
            x = x0 + r * hw * w + 0.0028 * h * (1 - w) * r
            y = y0 + r * hh * h + 0.033 * (x - x0) - 0.0018 * (w * r) ** 2
            z = 0.8348 + d + 0.00108 * (1 - (w * r) ** 2) - 0.00065 * h * r
            return np.array([x, y, s * z])

        w = power(np.cos(a), 0.324)
        h = power(np.sin(a), 0.371)

        def contour(r, d):
            return np.stack([paddle(u, v, r, d) for u, v in zip(w, h)])

        bezel.rings(
            [
                contour(r, d)
                for r, d in [
                    (1.012, -0.018),
                    (1.003, -0.008),
                    (0.981, -0.003),
                    (0.937, -0.0012),
                    (0.85, 0.0002),
                    (0.74, 0.00045),
                    (0.48, 0.00066),
                    (0.04, 0.0007),
                    (0.0001, 0.00072),
                ]
            ],
            toward=[0, 0, s],
        )
        gasket.tube(contour(1.0, -0.0061), 0.00121, 7, True)

        def lever(r, d):
            p = []
            for u, v in zip(w, h):
                hf = v if v > 0 else power(v, 0.465)
                p.append(paddle(u, hf, r, d - 0.00102 * hf * r, 0.284, 0.7871, 0.0555, 0.01285))
            return np.array(p)

        button.rings(
            [
                lever(r, d)
                for r, d in [
                    (1, -0.0056),
                    (0.998, 0.0006),
                    (0.979, 0.0025),
                    (0.941, 0.00355),
                    (0.8, 0.0043),
                    (0.48, 0.0045),
                    (0.21, 0.00456),
                    (0.035, 0.00457),
                    (0.0001, 0.00457),
                ]
            ],
            toward=[0, 0, s],
        )
        gasket.tube(lever(1.007, 0.00135), 0.00115, 7, True)
        # A molded lower lip projects down over the top of the recess.
        grid(
            button,
            [
                [
                    paddle(u, -0.974, 1, d, 0.284, 0.7871, 0.0555, 0.01285)
                    for d in (-0.014, -0.006, 0.0016, 0.0032)
                ]
                for u in np.linspace(-0.845, 0.823, 36)
            ],
            [0, -1, 0],
        )
        key = [0.3582, 0.7915, s * 0.8358]
        disc(
            gasket,
            key,
            [0, 0, s],
            [(-0.002, 0.0108), (0.0006, 0.01052), (0.00013, 0.0085), (-0.00016, 0.00003)],
        )
        disc(
            metal,
            key,
            [0, 0, s],
            [
                (-0.0011, 0.0101),
                (0.00067, 0.0097),
                (0.0027, 0.0087),
                (0.0023, 0.0075),
                (0.0018, 0.0072),
                (0.00174, 0.00001),
            ],
        )
        gasket.tube(
            [
                [key[0] + u, key[1] + v, s * 0.83771]
                for u, v in [(0.00029, -0.0051), (-0.00016, -0.0016), (0.0001, 0.0013), (0.00019, 0.0051)]
            ],
            0.00075,
        )
        add(g, door + " | molded release bezel", door, bezel, paint)
        add(g, door + " | flush release paddle", door, button, paint)
        install(g, stem + "Recess shadow", gasket, "Recess shadow")
        install(
            g,
            stem + "Chromed bezel",
            metal,
            g.mat("EM2 satin lock barrel", (0.62, 0.60, 0.58), 0.56, 0.248),
        )
        # A single painted loft replaces the spherical shell and separate
        # intersecting pedestal. Join it to the retained glass seal at the rear.
        mount = "Mirror" + side
        shell = Geometry()
        trim = Geometry()
        stations = np.array(
            [
                [-0.858, 0.786, 0.003, 0.869, 0.873],
                [-0.849, 0.787, 0.008, 0.871, 0.895],
                [-0.812, 0.790, 0.017, 0.873, 0.932],
                [-0.779, 0.796, 0.028, 0.879, 0.958],
                [-0.744, 0.814, 0.049, 0.886, 0.978],
                [-0.718, 0.84, 0.069, 0.898, 0.995],
                [-0.689, 0.861, 0.086, 0.91, 1.018],
                [-0.657, 0.872, 0.095, 0.908, 1.021],
                [-0.617, 0.875, 0.096, 0.91, 1.024],
                [-0.600, 0.875, 0.095, 0.911, 1.023],
                [-0.589, 0.875, 0.0934, 0.912, 1.0225],
                [-0.585, 0.875, 0.092, 0.912, 1.022],
            ]
        )
        curve = PchipInterpolator(stations[:, 0], stations[:, 1:], axis=0)
        t = np.arange(84) * TAU / 84

        def section(x):
            z0, r, low, hi = curve(x)
            fac = smooth(x, -0.771, -0.615)
            u = power(np.cos(t), 0.67)
            v = power(np.sin(t), 0.622)
            roll = (0.006 * u - 0.004 * u * u + 0.005 * u * v) * fac
            y = low + (hi - low) * (0.5 + 0.5 * v) + roll
            z = z0 + r * u + fac * 0.001 * v
            # Tighten the break between the rounded brow and the underside.
            z += (
                smooth(x, -0.814, -0.726)
                * smooth(x, -0.59, -0.615)
                * (0.0018 * gauss(v, -0.052, 0.241) - 0.0025 * smooth(v, -0.112, -0.69))
                * u
            )
            xx = x - fac * (0.024 * u + 0.008 * v)
            p = np.column_stack([xx, y, s * z])
            # Match the exact existing glass surround including its inside heel.
            w = power(np.cos(t), 0.73)
            h = power(np.sin(t), 0.66)
            rim = np.column_stack(
                [
                    x - (0.024 * w + 0.008 * h),
                    0.967 + 0.055 * h + 0.006 * w - 0.004 * w * w + 0.005 * w * h,
                    s * (0.875 + 0.092 * w + 0.001 * h),
                ]
            )
            k = smooth(x, -0.612, -0.585)
            return p * (1 - k) + rim * k

        shape = [section(x) for x in np.linspace(-0.858, -0.585, 80)]
        shell.rings(shape, reverse=s > 0)
        # Rebuild the seal at the foot in the underside of the actual loft.
        name = mount + " · Satin black trim"
        g.remove_islands(name, lambda p: p[:, 0].min() < -0.70)
        trim.tube([ring[69] for ring in shape[:42]], 0.00155, 7)
        add(g, mount + " | pedestal gasket", mount, trim, "Weatherstrips")
        # Close the inboard toe. The outer lip remains behind the glass seal.
        q = shape[0]
        shell.patch(
            np.vstack([q, q.mean(0)]),
            [[i, (i + 1) % len(q), len(q)] for i in range(len(q))],
            toward=[-1, 0, 0],
        )
        # Preserve the door-mounted triangular sail and original ankle gasket.
        name = mount + " · " + paint
        a, f = g.arrays(name)
        p = a["POSITION"]
        # Select the complete sail island, avoiding isolated slivers from the foot.
        from scipy.sparse.csgraph import connected_components
        from scipy.sparse import coo_matrix

        adj = coo_matrix((np.ones(f.size), (f.ravel(), np.roll(f, 1, 1).ravel())), shape=(len(p), len(p)))
        k, ids = connected_components(adj, directed=False)
        ix = next(i for i in range(k) if (ids == i).sum() > 96 and abs(p[ids == i, 2]).max() < 0.795)
        use = ids == ix
        mapping = np.cumsum(use) - 1
        shell.patch(p[use], mapping[f[use[f].all(1)]])
        install(g, name, shell, paint)
    # A red transmissive cover sits over the tail prisms, with less of the
    # gray diffuser showing than in the first assembly.
    pbr(g, "Deep garnet optical cavity", [0.203, 0.001, 0.005], 0.17, 0.37, coat=(0.7, 0.12))
    pbr(g, "Polished rear lens", [0.367, 0.0019, 0.0057], 0.047, 0.042, 0.343, coat=(0.89, 0.054))
    pbr(g, "Ruby lens concentrators", [0.435, 0.0018, 0.0051], 0.165, 0.41, coat=(0.63, 0.081))
