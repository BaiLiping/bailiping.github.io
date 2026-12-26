"""Ford Raptor R. Refine stacked lamps, flared fender markers and grille finish."""

import sys
import numpy as np
from scipy.interpolate import LinearNDInterpolator, RectBivariateSpline
from vehicle import Model, combine, grid

SHA = "3521ddaa1d870d9fe4a4a5859bd24b79c6428864fc358fb9c3218f5d3308054d"


def build(src, dst):
    m = Model(src, 1000, SHA)
    # The old normal atlas produced a large dot pattern at the front inspection
    # distance. Tame the clearcoat hotspot, preserve the diagonal mould lines.
    face = m.materials[33]
    face.pop("normalTexture")
    y, x = np.mgrid[0:128, 0:128]
    lines = 244 + 11 * np.cos(2 * np.pi * (x - y) * 21 / 128)
    face["pbrMetallicRoughness"]["baseColorTexture"] = m.texture("Diagonal grille ribs", lines)
    face["extensions"]["KHR_materials_clearcoat"].update(
        clearcoatFactor=0.075, clearcoatRoughnessFactor=0.32
    )
    face["name"] = "Grained grille lettering"
    face["pbrMetallicRoughness"].update(
        baseColorFactor=[0.064, 0.066, 0.070, 1], roughnessFactor=0.47
    )
    grille = m.material("Raptor satin grille louvres", [0.032, 0.034, 0.036], 0.15, 0.42, 0.13)
    for i in [326, 327, 334, *range(338, 348)]:
        m.prim(i)["material"] = grille
    # Clear amber guides use a wide white-hot ribbon, softer edges, backed
    # by fine transverse prisms. The emission profile follows the bent upright.
    y, x = np.mgrid[0:96, 0:1024].astype(float)
    v = (y + 0.5) / 96
    u = (x + 0.5) / 1024
    soft = np.clip(np.minimum(v, 1 - v) * 4, 0, 1)
    flutes = (0.5 + 0.5 * np.cos(u * 2 * np.pi * 90)) ** 5
    body = (0.43 + 0.54 * soft + 0.03 * np.cos(2 * np.pi * v * 4)) * (0.96 - 0.10 * flutes)
    hot = np.exp(-(((v - 0.52) / 0.205) ** 2))
    tex = m.texture(
        "Amber diffuser · moulded ribs",
        np.stack([body, body * (0.79 + 0.18 * hot), body * (0.18 + 0.58 * hot)], -1) * 255,
    )
    lamp = m.material(
        "Raptor amber light pipe", [0.92, 0.56, 0.11], 0.06, 0.22, 0.52, [1, 0.54, 0.27]
    )
    m.materials[lamp].update(
        emissiveTexture=tex,
        extensions={
            **m.materials[lamp]["extensions"],
            "KHR_materials_emissive_strength": {"emissiveStrength": 2.2},
        },
    )
    m.materials[lamp]["pbrMetallicRoughness"]["baseColorTexture"] = tex
    for i in [322, 323, 324, 362, 363, 364, 365]:
        v, n, f = m.read(i)
        x, y, z = v.T
        if i in (362, 363):
            mid = np.interp(
                y,
                [955, 981, 1145, 1189, 1207, 1218, 1225, 1232, 1242],
                [864, 862, 853, 851, 852, 856, 862, 869, 875],
            )
            across = 0.5 + (np.abs(z) - mid) / 30
            along = (y - 954) / 285
        else:
            across = (y - y.min()) / np.ptp(y)
            along = (z - z.min()) / np.ptp(z)
            if i < 325:
                along *= 0.35
        m.update(i, uv=np.c_[along, np.clip(across, 0.005, 0.995)], mat=lamp)
    # Dual smoked projector chambers and silvered rounded lips. Derive their
    # curvature from the actual outer lens. Never move the weather seal.
    nickel = m.material("Raptor silvered optical rim", [0.38, 0.40, 0.43], 0.81, 0.24, 0.31)
    upper = m.material(
        "Raptor vapour coated upper reflector", [0.24, 0.26, 0.285], 0.57, 0.235, 0.22
    )
    front = m.material("Raptor anti-reflective glass", [0.032, 0.053, 0.085], 0.26, 0.105, 0.87)
    prism = m.material(
        "Raptor high beam collimator", [0.58, 0.62, 0.68], 0.39, 0.14, 0.56, [0.53, 0.54, 0.56]
    )
    strip = m.material("Raptor directional reflector", [0.25, 0.27, 0.29], 0.65, 0.23, 0.47)
    rib = m.material("Raptor moulded headlamp bridge", [0.06, 0.067, 0.072], 0.42, 0.3, 0.28)
    orange = m.material(
        "Raptor side reflex amber", [0.80, 0.145, 0.004], 0.15, 0.24, 0.62, [0.19, 0.038, 0.001]
    )
    shield = m.material(
        "Raptor smoke projector window", [0.20, 0.22, 0.24, 0.20], 0.35, 0.105, 0.36
    )
    for side, offset in [(-1, 0), (1, 1)]:
        letter = "L" if side < 0 else "R"
        verts = m.read(392 + offset)[0]
        verts = verts[np.abs(verts[:, 2]) < 893]
        X = LinearNDInterpolator(np.c_[np.abs(verts[:, 2]), verts[:, 1]], verts[:, 0])

        def section(z, y, d):
            z, y, d = np.broadcast_arrays(z, y, d)
            return np.stack([X(z, y) - d, y, z * side], -1)

        for i, mat in [
            (378, prism),
            (380, strip),
            (396, front),
            (398, front),
            (402, upper),
            (366, rib),
            (348, strip),
            (306, strip),
            (307, strip),
        ]:
            j = offset * 2 if i in (306, 307) else offset
            m.prim(i + j)["material"] = mat
        rings = []
        t = np.arange(80) * 2 * np.pi / 80
        for y in [1185, 1020]:
            # Narrow turned bezel enclosing the convex optical crown.
            for profile in [
                [(32.4, 26), (31.5, 23), (30.75, 22.2), (30, 22.1), (29.2, 22.8), (28.8, 25.3)],
                [(25.1, 20.2), (24.5, 19.1), (23.9, 19.5), (23.4, 20.2)],
            ]:
                rings.append(
                    grid(
                        [
                            section(787.92 + r * np.cos(t), y + 0.91 * r * np.sin(t), d)
                            for r, d in profile
                        ],
                        [1, 0, 0],
                        True,
                    )
                )
            # Rounded rectangular contour around each reflector cup.
            cu = np.sign(np.cos(t)) * abs(np.cos(t)) ** 0.35
            su = np.sign(np.sin(t)) * abs(np.sin(t)) ** 0.35
            rings.append(
                grid(
                    [
                        section(759.4 + (87 + w) * cu, y + (50 + w) * su, d)
                        for w, d in [(1.2, 16), (0.7, 12.9), (-0.85, 12.2), (-2, 14.4)]
                    ],
                    [1, 0, 0],
                    True,
                )
            )
        # Shoulder blades across the two black central lamp dividers.
        for h in [1069, 1131]:
            z = np.linspace(668, 798, 35)
            rings.append(
                grid(
                    [
                        section(z, h + (z - 668) * 0.018 + dy, d)
                        for dy, d in [(-1.5, 14), (-0.9, 9.1), (1, 9), (1.6, 14)]
                    ],
                    [1, 0, 0],
                )
            )
        # Six internal flutes distinguish the lower matrix from the upper eye.
        for center in np.linspace(770, 800, 6):
            yy = np.linspace(1017, 1030, 4)
            rings.append(
                grid(
                    [
                        section(center + w, yy, d)
                        for w, d in [(-1.7, 14), (-0.18, 12.1), (0.26, 12.1), (1.7, 14)]
                    ],
                    [1, 0, 0],
                )
            )
        # Lot 181611 shows the amber flank insert set just under the curved
        # polycarbonate shell, divided into two blocks by a silver crossbar.
        shell = m.read(392 + offset)[0]
        skin = shell[np.abs(shell[:, 2]) > 840]
        height = LinearNDInterpolator(skin[:, :2], np.abs(skin[:, 2]))

        def flank(x, y, d):
            x, y, d = np.broadcast_arrays(x, y, d)
            return np.stack([x, y, side * (height(x, y) - d)], -1)

        def inset(lo, hi):
            ys = np.linspace(lo, hi, 16)[:, None]
            x0 = np.interp(ys, [1072, 1092, 1127, 1179, 1202], [2333, 2321, 2300, 2271, 2267])
            x1 = np.interp(ys, [1072, 1127, 1202], [2349, 2350, 2340])
            return x0 + (x1 - x0) * np.linspace(0, 1, 25), ys

        outer = [0, 0, side]
        pieces = []
        for lo, hi in [(1073, 1138), (1144, 1201)]:
            x, y = inset(lo, hi)
            d = 4 + 0.38 * np.cos(np.arange(x.shape[1]) * np.pi)
            for k in range(x.shape[1] - 1):
                pieces.append(grid(flank(x[:, k : k + 2], y, d[k : k + 2]), outer))
        m.update(404 + offset, geometry=combine(pieces), mat=orange, visibility=None)
        x, y = inset(1138, 1144)
        rings.append(grid(flank(x, y, 3.8), outer))
        # The top return of the luminous guide wraps around the lens.
        x, y = np.meshgrid(np.linspace(2261, 2383, 24), np.linspace(1220, 1241, 9))
        tail = grid(flank(x, y, 3.75 - 0.86 * np.sin(np.pi * (y - 1220) / 21)), outer)
        m.add(
            m.parents[392 + offset],
            "RaptorR_Headlight_AmberDRL_Wrap_" + letter,
            tail,
            lamp,
            uv=np.c_[((x - 2261) / 290).ravel(), (0.02 + 0.96 * (y - 1220) / 21).ravel()],
        )
        # A lightly tinted screen spans each projector aperture. The web
        # viewer treats it as glass, so it remains clear from oblique views.
        shields = []
        for y in (1185, 1020):
            p = np.linspace(-1, 1, 18)
            u, v = np.meshgrid(p, p)
            z = 759.5 + 84 * u * (1 - 0.05 * v**8)
            yy = y + 48 * v * (1 - 0.08 * u**8)
            shields.append(grid(section(z, yy, 7 + 2 * u * u + 1.6 * v * v), [1, 0, 0]))
        m.add(
            m.parents[392 + offset],
            "RaptorR_Headlight_ProtectiveScreen_" + letter,
            combine(shields),
            shield,
        )
        m.add(
            m.parents[392 + offset],
            "RaptorR_Headlight_OpticalRims_" + letter,
            combine(rings),
            nickel,
        )
        # Reconstruct a regular UV chart from the twelve rows in the fender
        # marker. Reflector facets follow the stamped flare in both directions.
        v = m.read(348 + offset)[0]
        a = np.array([row[row[:, 0].argsort()] for row in np.split(v[v[:, 1].argsort()], 12)])
        fit = [
            RectBivariateSpline(np.linspace(0, 1, 12), np.linspace(0, 1, 13), p)
            for p in a.transpose(2, 0, 1)
        ]

        def lens(u, t, height):
            u, t, height = np.broadcast_arrays(u, t, height)
            return np.stack([f.ev(t, u) for f in fit], -1) + height[..., None] * np.array(
                [0.67, 0.24, 0.70 * side]
            )

        facets = []
        for i in range(10):
            for j in range(18):
                c = 0.05 + 0.09 * (i + 0.5)
                r = 0.05 + 0.05 * (j + 0.5)
                for q in range(4):
                    # Four offset slopes around a small truncated peak.
                    u = np.array([-1.0, 1])
                    w = np.ones_like(u)
                    co, si = np.cos(q * np.pi * 0.5), np.sin(q * np.pi * 0.5)
                    facets.append(
                        grid(
                            [
                                lens(
                                    c + 0.044 * k * (u * co - w * si),
                                    r + 0.024 * k * (u * si + w * co),
                                    d,
                                )
                                for k, d in [(1, 0.18), (0.22, 0.96)]
                            ],
                            [0.68, 0.22, 0.7 * side],
                        )
                    )
        m.add(
            m.parents[348 + offset],
            "RaptorR_Front_SideMarker_Prism_" + letter,
            combine(facets),
            nickel,
        )
    # Let the sidewalls and beadlock ring retain a little more bounced light.
    for i, base, rough in [(57, 0.059, 0.61), (58, 0.056, 0.69), (63, 0.17, 0.34)]:
        m.materials[i]["pbrMetallicRoughness"].update(
            baseColorFactor=[base, base * 1.013, base * 1.04, 1], roughnessFactor=rough
        )
    m.materials[57]["normalTexture"]["scale"] = 1.12
    # Low contrast rubber bloom over the original moulded lettering.
    y, x = np.mgrid[-1:1:512j, -1:1:512j]
    radius = np.sqrt(x * x + y * y)
    noise = np.random.default_rng(42).standard_normal(radius.shape)
    binder = 239 + 5 * np.sin(radius * 165) + 2 * np.sin(radius * 466) + noise * 8
    m.materials[57]["pbrMetallicRoughness"]["baseColorTexture"] = m.texture(
        "Sidewall mould lines", binder
    )
    m.write(dst)


if __name__ == "__main__":
    build(*sys.argv[1:])
