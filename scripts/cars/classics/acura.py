"""GS-R bumper and hatch reconstruction, working in metres on the December assembly."""

from common import *

A = "NH-592P · Flamenco Black Pearl"
B = "Rear bumper · NH-592P clear coat"
R = "Rear bumper cover"
F = "Front bumper cover"


def rear(g):
    # Use polar interpolation to wrap each profile continuously round the corner.
    # Coordinates come from the original mesh sections, readjusted against the
    # bright bumper ledge and uninterrupted quarter panel in the rear-left photo.
    rparts = [R] + ["Rear bumper corner " + s for s in "LR"] + ["Rear quarter · " + s for s in "LR"]
    center = np.array([1.66, 0])
    # A single physical plan curve translated along its normals gives the
    # radius roll. Separate displacement splines control the end and the side.
    a = np.linspace(0, 0.58, 72)
    end = np.column_stack([2.139 - 0.083 * a * a - 0.099 * a**4, a])
    t = np.linspace(0, 1, 86)[1:, None]
    corner = (
        (1 - t) ** 3 * end[-1]
        + 3 * t * (1 - t) ** 2 * [2.075, 0.715]
        + 3 * t * t * (1 - t) * [2.008, 0.779]
        + t**3 * [1.89, 0.797]
    )
    a = np.linspace(1.89, 1.598, 42)[1:]
    flank = np.column_stack([a, 0.797 + 0.153 * (1.89 - a) - 0.091 * (1.89 - a) ** 2])
    line = np.vstack([end, corner, flank])
    perp = unit(np.gradient(line, axis=0)[:, ::-1] * [1, -1])
    perp[0] = [1, 0]
    heights = [0.25, 0.33, 0.365, 0.413, 0.48, 0.54, 0.572, 0.592, 0.608, 0.617, 0.635, 0.65, 0.667, 0.70]
    lip = CubicSpline(
        heights,
        [-0.10, -0.037, -0.015, -0.004, 0, 0.0015, 0.004, 0.014, 0.026, 0.027, 0.019, 0.008, 0.001, -0.034],
    )
    side = CubicSpline(
        heights,
        [
            -0.035,
            -0.017,
            -0.010,
            -0.004,
            0.003,
            0.012,
            0.017,
            0.021,
            0.022,
            0.021,
            0.013,
            0.004,
            -0.007,
            -0.021,
        ],
    )
    ylevels = np.linspace(0.27, 0.72, 112)
    q = np.linspace(0, 1.61, 181)
    radii = []
    for h in ylevels:
        offset = lip(h) * perp[:, 0] ** 2 + side(h) * perp[:, 1] ** 2
        dx, dz = (line + offset[:, None] * perp - center).T
        radii.append(CubicSpline(np.arctan2(dz, dx), np.hypot(dx, dz))(q))
    spline = RectBivariateSpline(ylevels, q, np.array(radii))
    for name in rparts:
        a, f = g.arrays(name)
        p = a["POSITION"].astype(float)
        x, y, z = p.T
        s = abs(z)
        dx = x - center[0]
        ds = s - center[1]
        r = np.hypot(dx, ds)
        theta = np.arctan2(ds, dx)
        scale = smooth(x, 1.656, 1.815) * smooth(y, 0.300, 0.38) * smooth(y, 0.693, 0.653)
        scale *= smooth(s, 0.225, 0.262) + (1 - smooth(s, 0.225, 0.262)) * smooth(y, 0.542, 0.576)
        scale *= 1 - (1 - smooth(y, 0.373, 0.414)) * (1 - smooth(s, 0.557, 0.64))
        az = spline.ev(y, theta)
        nx = dx / np.maximum(r, 0.0001)
        nz = ds / np.maximum(r, 0.0001)
        scale *= smooth(np.abs(az - r), 0.095, 0.055)
        disp = (az - r) * scale
        new = p.copy()
        new[:, 0] += disp * nx
        new[:, 2] += disp * nz * np.sign(z)
        dr = spline.ev(y, theta, dy=1) / np.maximum(az, 0.01)
        height = spline.ev(y, theta, dx=1)
        target = unit(np.column_stack([nx + dr * nz, -height, (nz - dr * nx) * np.sign(z)]))
        norm = unit(a["NORMAL"] * (1 - scale[:, None]) + target * scale[:, None])
        g.replace(name, dict(a, POSITION=new, NORMAL=norm), f)
    blend_normals(
        g, rparts, 0.024, 0.72, 65, 0.48, lambda p: smooth(p[:, 0], 1.61, 1.78) * smooth(p[:, 1], 0.72, 0.64)
    )
    # Restore the model name to the right of the number plate and conform
    # the same raised letters, including their returns, to the new bumper.
    surface = Cast(g, rparts)
    n = "Rear bumper lower return"
    a, f = g.arrays(n)
    p = a["POSITION"].astype(float)
    mask = p[:, 1] > 0.6
    x, y, z = p[mask].T
    z = z * 0.61 - 0.533
    y = (y - 0.624) * 0.61 + 0.550
    xp = np.array([surface(i, j) for i, j in zip(y, z)])
    p[mask] = np.column_stack([xp + (x - 2.164) * 0.40 + 0.0012, y, z])
    assert np.isfinite(p).all()
    normal = a["NORMAL"].astype(float)
    normal[mask] = unit(normal[mask] + [0, -0.106, -0.179])
    g.replace(n, dict(a, POSITION=p, NORMAL=normal), f)
    n = "Right rear DOHC VTEC plaque"
    a, f = g.arrays(n)
    p = a["POSITION"].copy()
    p[:, 1] += 0.039
    for i in range(len(p)):
        x, y, z = p[i]
        p[i, 0] = surface(y, z) + 0.0015 + np.clip(x - surface(y - 0.039, z), -0.0008, 0.0011)
    assert np.isfinite(p).all()
    g.replace(n, dict(a, POSITION=p), f)
    # Recessed lock with polished barrel and a slot in the center trim panel.
    key = Geometry()
    gasket = Geometry()
    z = -0.117
    y = 0.718
    x = surface(y, z)
    o = [x, y, z]
    disc(gasket, o, [1, 0, 0], [(-0.002, 0.014), (0.002, 0.014), (0.003, 0.012), (0.003, 0.0001)])
    disc(
        key,
        o,
        [1, 0, 0],
        [
            (0.002, 0.0115),
            (0.004, 0.0115),
            (0.006, 0.009),
            (0.006, 0.0078),
            (0.0048, 0.007),
            (0.0048, 0.0001),
        ],
    )
    gasket.tube([[x + 0.00495, y + i, z] for i in (-0.0048, 0.0048)], 0.00125)
    add(g, "Hatch lock · nickel cylinder", "Body", key, "Chromed bezel")
    add(g, "Hatch lock · gasket and key slot", "Body", gasket, "Recess shadow")
    # Thin dark cut line between quarters and bumper at the top of the ledge.
    seam = Geometry()
    z = np.linspace(-0.793, 0.793, 320)
    strip(seam, surface, [(0.658 - 0.022 * smooth(abs(u), 0.645, 0.795), u) for u in z], 0.00035, 0.0021)
    add(g, "Cover to rear panel · recessed seam", "Body", seam, "Recess shadow")
    pbr(g, B, [0.010, 0.0095, 0.013], 0.235, 0.47, coat=(0.92, 0.1))


def front(g):
    # Ease the abrupt transition between the inner light pockets and the bridge.
    def bend(p):
        x, y, z = p.T
        s = abs(z)
        q = p.copy()
        taper = smooth(s, 0.373, 0.24) * smooth(y, 0.47, 0.495) * smooth(y, 0.652, 0.61)
        h = np.interp(
            y,
            [0.47, 0.495, 0.525, 0.55, 0.615, 0.64, 0.65],
            [-2.172, -2.1523, -2.153, -2.144, -2.117, -2.0925, -2.0833],
        )
        target = -2.153 + 0.32 * (y - 0.50) + 1.2 * (y - 0.5) ** 2 + 0.185 * s**2 + 0.128 * s**4
        mask = taper * smooth(abs(x - h - 0.19 * s * s), 0.026, 0.018)
        q[:, 0] += mask * (target - x)
        return q

    a, f = g.arrays(F)
    p = a["POSITION"].astype(float)
    q = bend(p)
    x, y, z = q.T
    w = smooth(abs(z), 0.365, 0.29) * smooth(y, 0.48, 0.495) * smooth(y, 0.643, 0.610)
    t = unit(np.column_stack([-np.ones(len(p)), 0.32 + 2.4 * (y - 0.50), 0.37 * z + 0.512 * z**3]))
    n = unit(a["NORMAL"] * (1 - w[:, None]) + t * w[:, None])
    g.replace(F, dict(a, POSITION=q, NORMAL=n), f)
    blend_normals(
        g,
        [
            F,
            "Nose bridge",
            "Front fender · L",
            "Front fender · R",
            "Rolled shoulder · L",
            "Rolled shoulder · R",
        ],
        0.024,
        0.69,
        70,
        0.79,
    )
    # Badge follows the bridge. Preserve the existing rear badges and plate.
    n = "Body · Chromed bezel"
    a, f = g.arrays(n)
    p = a["POSITION"].copy()
    p[:, 0] += 0.001
    g.replace(n, dict(a, POSITION=p), f)
    for side in "LR":
        s = 1 if side == "L" else -1
        body = Cast(g, [F, "Front fender · " + side, "Rolled shoulder · " + side, "Nose bridge"], 2, s)
        seam = Geometry()
        uv = eased(
            [
                [-1.85, 0.674],
                [-1.829, 0.639],
                [-1.807, 0.577],
                [-1.789, 0.550],
                [-1.76, 0.538],
                [-1.662, 0.517],
                [-1.549, 0.501],
            ],
            84,
        )
        strip(seam, body, uv, 0.0005, 0.0018)
        add(g, "Fascia to fender joint " + side, "Body", seam, "Recess shadow")


def details(g):
    # The December grille had the opening and slats but a solid backplate.
    # The thin horizontal tubes and folded fins follow the bowed core behind it.
    fins = Geometry()
    mesh = Geometry()
    shade = Geometry()

    def core(y, z, d):
        return [-2.08 + 0.288 * z * z - d, y, z]

    for y in np.linspace(0.252, 0.401, 19):
        half = 0.509 - (y - 0.251) * 0.38
        grid(
            fins,
            [
                [
                    core(y + k, z, d)
                    for k, d in [(-0.0014, 0.001), (-0.0008, 0.0032), (0.0006, 0.0032), (0.0014, 0.001)]
                ]
                for z in np.linspace(-half, half, 61)
            ],
            [-1, 0, 0],
        )
    for z in np.arange(-0.49, 0.491, 0.007):
        top = min(0.40, 0.25 + (0.505 - abs(z)) / 0.38)
        # Folded foil between the flat tubes. A shallow chevron limits aliasing.
        grid(
            mesh,
            [
                [
                    core(y, z + 0.0017 * np.sin((y - 0.251) * 378) + k, d)
                    for k, d in [(-0.0007, 0.0002), (0.0004, 0.0012), (0.0011, 0.0002)]
                ]
                for y in np.linspace(0.252, top, 27)
            ],
            [-1, 0, 0],
        )
    # A charcoal air guide hides the inside of the painted lower lip.
    grid(
        shade,
        [
            [core(0.251 - 0.005 * u, z, 0.004 + 0.103 * u) for u in np.linspace(0, 1, 7)]
            for z in np.linspace(-0.48, 0.48, 66)
        ],
        [0, 1, 0],
    )
    add(
        g,
        "A C condenser | flat tubes",
        "Body",
        fins,
        g.mat("A C aluminum core", (0.131, 0.128, 0.120), 0.57, 0.58),
    )
    add(
        g,
        "A C condenser | fin stock",
        "Body",
        mesh,
        g.mat("Condenser fins in shade", (0.056, 0.059, 0.059), 0.64, 0.64),
    )
    add(g, "Lower air guide", "Body", shade, g.mat("Molded plenum", (0.008, 0.009, 0.011), 0.07, 0.72))
    # Recessed centre of the GS-R castings. A slightly rolled edge separates
    # the six broad polished spokes from the darker inner pocket.
    pbr(g, "GS-R machined six-spoke face", [0.573, 0.582, 0.598], 0.235, 0.854, coat=(0.21, 0.097))
    for axle in ("Front", "Rear"):
        for side, s in [("Left", 1), ("Right", -1)]:
            parent = "Wheel" + axle + side

            def polish(p):
                x, y, z = p.T
                r = np.hypot(x, y)
                t = np.arctan2(y, x)
                v = (t - 0.012 - 0.109 * ((r / 0.198 - 0.37) / 0.527 - 0.45)) * 6
                m = smooth(r, 0.070, 0.104) * smooth(r, 0.185, 0.163) * smooth(abs(z), 0.056, 0.080)
                ang = t - 0.031 * m * np.sin(v)
                return np.column_stack([r * np.cos(ang), r * np.sin(ang), z - s * 0.002 * m * np.sin(v) ** 2])

            deform(g, parent + " · Cast face", polish)
            # Concentric wear tracks and the unpolished outer edge of the disc,
            # visible through each spoke pocket.
            swept = parent + " · Swept brake surface " + parent
            if swept not in g.lookup:
                continue
            p = g.arrays(swept)[0]["POSITION"]
            r = np.hypot(p[:, 0], p[:, 1])
            d = abs(p[:, 2]).max()
            o = g.origin(parent)
            track = Geometry()
            wear = Geometry()
            disc(
                track,
                o,
                [0, 0, s],
                [
                    (d - 0.0003, r.max() + 0.002),
                    (d + 0.00016, r.max() + 0.002),
                    (d + 0.00016, r.max() - 0.00046),
                ],
                92,
            )
            for rad in np.linspace(r.min() + 0.001, r.max() - 0.002, 12):
                disc(wear, o, [0, 0, s], [(d + 0.00012, rad + 0.00031), (d + 0.00012, rad - 0.00026)], 92)
            add(
                g,
                parent + " | cast iron edge",
                parent,
                track,
                g.mat("Oxidized disc edge", (0.061, 0.047, 0.034), 0.35, 0.72),
            )
            add(
                g,
                parent + " | pad wear",
                parent,
                wear,
                g.mat("Burnished iron tracks", (0.137, 0.122, 0.109), 0.61, 0.39),
            )
    # Restore the horizontal ribs visible on the two outer projectors.
    ribs = Geometry()
    for s, tag in [(1, "L"), (-1, "R")]:
        surface = Cast(g, "Outer Lens " + tag, 0, -1)
        for y in [0.536, 0.554, 0.572]:
            strip(ribs, surface, [(y, z * s) for z in np.linspace(0.566, 0.649, 21)], 0.00012, 0.00059, 6)
    add(
        g,
        "Outer projectors | cover flutes",
        "Body",
        ribs,
        g.mat("Pressed projector ribs", (0.39, 0.425, 0.443), 0.58, 0.148),
    )
    pbr(g, "Convex projector glass", [0.76, 0.91, 1], 0.083, 0.48)


def build():
    g = Editor("acura")
    rear(g)
    front(g)
    details(g)
    pbr(g, A, [0.010, 0.0095, 0.013], 0.222, 0.49, coat=(0.92, 0.096))
    pbr(g, "Smoke blue-green glass", [0.032, 0.063, 0.078], 0.048, 0.25, 0.45)
    pbr(g, "Reverse light lens", [0.88, 0.89, 0.82], 0.17, 0.23)
    save(g, "acura")


if __name__ == "__main__":
    build()
