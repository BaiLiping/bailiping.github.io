"""Refine the 19-inch Model Y Gemini covers and all-season radial tyres.
All features are generated in millimetres and follow the four spin pivots.
"""

import sys
import numpy as np
from vehicle import Model, combine, grid, unit, lathe

SHA = "d4a461076592b5fe239c64a3e1022bd5a722acd89d71f8a7ad297fc06363214c"
# Centreline tools for a simple mould alphabet. No supplier, homologation,
# load or production code is attributed to the American-market tyres.
glyphs = {
    "A": ["08 42 88", "25 65"],
    "B": ["08 02 62 73 74 65 05", "65 76 77 68 08"],
    "D": ["08 02 52 73 77 58 08"],
    "E": ["72 02 08 78", "05 65"],
    "I": ["42 48"],
    "L": ["02 08 78"],
    "N": ["08 02 78 72"],
    "O": ["18 07 03 12 62 73 77 68 18"],
    "R": ["08 02 62 73 74 65 05", "45 78"],
    "S": ["73 62 12 03 04 15 65 76 77 68 18 07"],
    "T": ["02 82", "42 48"],
    "U": ["02 07 18 68 77 72"],
}


def tyre_relief():
    # A ribbed transition bridges the four slightly slanted mould bands.
    # Work in cylindrical charts to preserve relief over the sidewall's crown.
    parts = []
    tones = []

    def shell(r, angle, rise):
        depth = np.interp(
            r,
            [267, 272, 284, 286, 302, 313, 322, 323, 330],
            [121.1, 123.4, 125.82, 126.4, 127.92, 127.2, 125.06, 124.4, 121.1],
        )
        a = np.radians(angle)
        return np.stack(np.broadcast_arrays(np.sin(a) * r, np.cos(a) * r, depth + rise), -1)

    def surface(r, a, h, tone):
        pts = shell(r, a, h)
        mesh = grid(pts, [0, 0, 1])
        parts.append(mesh)
        tones.append(np.full(len(mesh[0]), tone))

    for angle, width in [(45, 10), (62, 20), (125, 26), (173, 21), (228, 11), (280, 17), (334, 12)]:
        for i in np.arange(angle, angle + width, 0.55):
            r = np.linspace(290, 318, 7)[:, None]
            a = i + 0.118 * (r - 302) + np.array([-0.235, 0, 0.235])
            surface(r, a, [0.04, 0.54, 0.04], 155)
    for center, txt, step, halfheight, shade in [
        (103, "ALL SEASON", 3.65, 7.9, 58),
        (209, "RADIAL", 3.6, 7.5, 232),
        (316, "TUBELESS", 3.12, 6.1, 200),
    ]:
        for k, ch in enumerate(txt):
            for stroke in glyphs.get(ch, []):
                x, y = np.array([[float(p[0]) - 3.5, 5 - float(p[1])] for p in stroke.split()]).T
                x = x * 1.52 + 0.44 * y
                y = y * halfheight / 3
                p = np.stack([x, y], 1)
                g = unit(np.gradient(p, axis=0))
                offsets = np.stack([g[:, 1], -g[:, 0]], 1)
                q = p[None] + np.array([-1.66, -1.23, 1.23, 1.66])[:, None, None] * offsets[None]
                angle = center + (k - (len(txt) - 1) * 0.5) * step + q[:, :, 0] * 0.188
                surface(304 + q[:, :, 1], angle, np.array([0.04, 0.79, 0.79, 0.04])[:, None], shade)
    # Mould vent nibs at the rim protector and small wear locator triangles.
    for a in np.arange(0, 360, 5):
        phase = np.linspace(0, 2 * np.pi, 8)
        surface(
            277 + np.cos(phase) * np.array([[0.78], [0.52], [0.08]]),
            a + np.sin(phase) * np.array([[0.16], [0.105], [0.02]]),
            np.array([[0], [0.5], [0.58]]),
            162,
        )
    for a in np.arange(0, 360, 60):
        r = np.array([325, 325.7, 329.4, 330])[:, None]
        surface(
            r,
            a + np.array([1.13, 0.91, 0.26, 0.06])[:, None] * [-1, 1],
            np.array([0.06, 0.7, 0.7, 0.05])[:, None],
            214,
        )
    return combine(parts), np.concatenate(tones)


def hub_material(m):
    # Radial brushing. Alternate the surface normal in the machining direction,
    # leaving the central embossed mark and rounded edge polished.
    y, x = np.mgrid[-1:1:384j, -1:1:384j]
    angle = np.arctan2(y, x)
    r = np.sqrt(x * x + y * y)
    wave = np.sin(r * 2 * np.pi * 71)
    u = wave * 0.044 + 0.041 * np.sin(4 * angle)
    n = unit(np.stack([u * np.cos(angle), u * np.sin(angle), np.ones_like(u)], -1))
    brightness = 234 + 16 * np.cos(4 * angle + 0.73) + 6 * np.sin(8 * angle) + 5 * wave
    mat = m.material("Gemini spun centre cap", [0.78, 0.82, 0.91], 0.40, 0.28, 0.17)
    m.materials[mat]["normalTexture"] = m.texture("Turned concentric grain", (n + 1) * 127.5)
    m.materials[mat]["pbrMetallicRoughness"]["baseColorTexture"] = m.texture(
        "Hub satin finish", brightness
    )
    return mat


def transform(part, side, phase, center):
    v, n, f = part
    s, c = np.sin(np.radians(phase)), np.cos(np.radians(phase))
    mat = np.array([[side * c, -s, 0], [side * s, c, 0], [0, 0, side]])
    return v @ mat + center, n @ mat, f


def lamps(m):
    # The reference's main light pipe has a hot broad core. The slim return
    # beneath the projector fades toward its edges. Reuse the measured two-band
    # UV profile, and keep the external polycarbonate cover unchanged.
    x = np.linspace(0, 1, 160)
    high = np.stack(
        [
            0.68 + 0.32 * np.sin(np.pi * x) ** 0.43,
            0.67 + 0.33 * np.sin(np.pi * x) ** 0.44,
            0.60 + 0.35 * np.sin(np.pi * x) ** 0.45,
        ],
        1,
    )
    low = (0.1 + 0.41 * np.sin(np.pi * x) ** 1.66)[:, None] * [1, 0.99, 0.96]
    tex = m.texture(
        "Pearl upper blade and low-beam return", np.repeat(np.stack([high, low]), 16, axis=0) * 255
    )
    m.materials[32]["emissiveTexture"] = tex
    m.materials[32]["extensions"]["KHR_materials_emissive_strength"]["emissiveStrength"] = 4.35
    lens = m.material("Model Y blue coated projector", [0.032, 0.053, 0.077], 0.43, 0.104, 0.72)
    nickel = m.material("Model Y projector aperture", [0.40, 0.45, 0.51], 0.82, 0.225, 0.21)
    for i, side in [(93, -1), (99, 1)]:
        # The lamp axis points slightly outboard. Turn the lens on the original
        # centre and axis and preserve the depth of the 44 mm opening.
        v, n, f = m.read(i)
        center = v.mean(0)
        axis = unit(np.array([0.97, -0.04, 0.24 * side]))
        r = np.linspace(0.03, 20.2, 21)
        curved = [(8.7 - 10.8 * (radius / 20.2) ** 2, radius) for radius in r]
        crown = lathe(center, axis, (curved + [(-3.1, 21), (-11.4, 22.2), (-15.3, 22.3)])[::-1], 72)
        m.update(i, geometry=crown, mat=lens)
        rims = [
            lathe(
                center,
                axis,
                [(-9.5, 26.8), (-4.6, 26.4), (-3.8, 25.9), (-3.7, 25.4), (-5, 24.7), (-8, 24.1)],
                72,
            ),
            lathe(
                center,
                axis,
                [(-8, 22.6), (-2.2, 21.8), (-1.6, 21.2), (-1.7, 20.7), (-3.2, 20.6)],
                72,
            ),
        ]
        # Keep the aperture ring with its existing housing in exploded views.
        name = m.nodes[i]["name"].replace("Projector_optics", "Projector_Rim")
        m.add(m.parents[i], name, combine(rims), nickel)


def build(src, dst):
    m = Model(src, 18, SHA)
    rubber = m.materials[52]
    mould = m.materials[51]
    rubber["pbrMetallicRoughness"].update(
        baseColorFactor=[0.039, 0.042, 0.049, 1], roughnessFactor=0.65
    )
    mould["pbrMetallicRoughness"].update(
        baseColorFactor=[0.087, 0.094, 0.108, 1], roughnessFactor=0.52
    )
    y, x = np.mgrid[-1:1:512j, -1:1:512j]
    radius = np.sqrt(x * x + y * y)
    rng = np.random.default_rng(42)
    noise = rng.standard_normal(radius.shape)
    bloom = 239 + 4 * np.sin(radius * 361) + 3 * np.sin(radius * 103) + noise * 8
    rubber["pbrMetallicRoughness"]["baseColorTexture"] = m.texture(
        "Tyre shoulder mould texture", bloom
    )
    mould["pbrMetallicRoughness"]["baseColorTexture"] = rubber["pbrMetallicRoughness"][
        "baseColorTexture"
    ]
    carbon = m.material("Gemini graphite vane", [0.143, 0.156, 0.198], 0.38, 0.208, 0.58)
    m.materials[50]["pbrMetallicRoughness"].update(
        baseColorFactor=[0.805, 0.842, 0.93, 1], metallicFactor=0.29, roughnessFactor=0.26
    )
    m.materials[50]["extensions"] = {
        "KHR_materials_clearcoat": {"clearcoatFactor": 0.35, "clearcoatRoughnessFactor": 0.15}
    }
    # Distinct graphite coating on the hidden casting. Do not recolour cabin trim.
    metal = m.material("Gemini wheel casting", [0.022, 0.025, 0.032], 0.44, 0.42, 0.055)
    relief, contrast = tyre_relief()
    cap = hub_material(m)
    for i, phase in zip([207, 222, 237, 252], [-23, -2, 6, -24]):
        center = m.world[i][:3, 3]
        side = int(np.sign(center[2]))
        assert m.nodes[i]["name"].startswith("Pivot_WheelSpin")
        # Preserve the cover's major part boundaries. A shallow ridge gives
        # each silver rib the long highlight visible from neighboring angles.
        m.prim(i - 9)["material"] = metal
        for j in [i - 7, i - 6]:
            v, n, f = m.read(j)
            local = v - center
            r = np.linalg.norm(local[:, :2], axis=1)
            col = np.array(m.decode(j).colors, dtype=float)
            alpha = np.degrees(np.arctan2(local[:, 0] * side, local[:, 1])) - phase
            pitch = 360 / 7
            if j == i - 7:
                m.prim(j)["material"] = carbon
                col = np.clip(1.11 * col, 0, 255)
                # Raised lip at the leading edge and glossy centre on each vane.
                theta = (alpha + 15) % pitch - 15
                xedge = np.interp(r, [80, 90, 134, 191, 250], [2, -0.6, -3.3, -4.45, -5.1])
                col[(theta - xedge < 1.6) & (theta - xedge > 0)] *= 1.24
            else:
                button = r < 28.5
                assert not np.any(button[f].any(1) != button[f].all(1))

                def subset(mask):
                    k, ff = np.unique(f[mask[f].all(1)], return_inverse=True)
                    return k, ff.reshape(-1, 3)

                # The T on the JAM20U close-up points toward the upper left.
                # Preserve the independent position of the seven cover vanes.
                k, fc = subset(button)
                vc = local[k] * [-1, -1, 1] + center
                nc = n[k] * [-1, -1, 1]
                cc = np.ones_like(vc) * 255
                mark = abs(local[k, 2]) > 103.45
                cc[mark] = 230
                name = "MY_Gemini_Cover_" + m.nodes[i]["name"][-2:] + "_Spun_Button"
                m.add(i, name, (vc, nc, fc), cap, uv=0.5 + local[k, :2] / 57, color=cc)
                k, ff = subset(~button)
                v, n, f, col = v[k], n[k], ff, col[k]
                radius = r[k]
                phi = alpha[k] % pitch
                start = np.interp(
                    radius,
                    [42, 53, 62, 81, 100, 115, 135, 160, 190, 218, 240, 256],
                    [28, 26, 24, 20.5, 16.6, 14.6, 12.8, 11.1, 9.5, 8.4, 7.8, 7.4],
                )
                arc = (phi - start) * np.pi / 180 * radius
                # Bright rolled bevel and a darker return that leads into
                # the graphite insert. Keep the narrow split against the trim.
                col[(arc > 1) & (arc < 13) & (radius > 52) & (radius < 254)] *= 1.19
                col[(radius < 56) & (radius > 30)] *= 1.06
                col[(radius > 82) & (radius < 255) & (arc < -4)] *= 0.82
            m.update(j, geometry=(v, n, f), color=np.clip(col, 0, 255))
        j = i - 3
        v, n, f = m.read(j)
        q = v - center
        r = np.linalg.norm(q[:, :2], axis=1)
        tone = np.where((r > 286.5) & (r < 321) & (abs(q[:, 2]) > 127.96), 255, 113)
        raised = transform(relief, side, phase, center)
        v, n, f = combine([(v, n, f), raised])
        colors = np.tile(np.r_[tone, contrast][:, None], (1, 3))
        m.update(j, geometry=(v, n, f), uv=0.5 + (v - center)[:, :2] / 720, color=colors)
        body = m.read(i - 2)[0]
        m.update(i - 2, uv=0.5 + (body - center)[:, :2] / 720)
    lamps(m)
    m.write(dst)


if __name__ == "__main__":
    build(*sys.argv[1:])
