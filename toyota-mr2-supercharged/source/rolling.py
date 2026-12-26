"""Rebuild the four AW11 road tires, fender returns, sill seals and markers.

Work in millimetres. Axle-local tire coordinates use the existing wheel-spin
nodes. The other parts are specified in body coordinates with Z up and X
towards the nose. See README.md for the input build and reference views.
"""

from pathlib import Path
import io
import sys
import numpy as np
from numpy import pi, sin, cos
from PIL import Image, ImageFont, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "assets/car-detail/american-cabin"))
from mesh import X, Y, Z, norm, add, padded

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "porsche-911-gt3/source"))
from tangent_mesh import NormalMapModel

BODY = "Pivot_Body_Assembly"
BASE = "20467a9d7de3061a71d0f2164c39782fe27f4c9444b8f2cfa0593e510723cac2"
R = 288.8


def rubber_maps():
    """Polar profile of the raised tooling and rim protector on the wheel shot."""
    size = 1536
    scale = size / (2 * R)
    h = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(h)

    def xy(angle, radius):
        return np.array([sin(angle), -cos(angle)]) * (radius * scale) + size / 2

    def mark(angle, radius, text, px, spacing=1.5, italic=False):
        font_file = "Arial Bold Italic.ttf" if italic else "Arial Bold.ttf"
        font_path = Path("/System/Library/Fonts/Supplemental") / font_file
        font = ImageFont.truetype(
            str(font_path) if font_path.exists() else "DejaVuSans-Bold.ttf", px
        )
        widths = [font.getlength(c) + spacing for c in text]
        theta = np.radians(angle) - sum(widths) / (2 * radius * scale)
        for c, w in zip(text, widths):
            theta += w / (2 * radius * scale)
            glyph = Image.new("L", (2 * px, 2 * px))
            ImageDraw.Draw(glyph).text((px, px), c, font=font, fill=192, anchor="mm")
            p = xy(theta, radius) - px
            stamp = glyph.rotate(-np.degrees(theta), Image.Resampling.BICUBIC)
            h.paste(stamp, tuple(np.rint(p).astype(int)), stamp)
            theta += w / (2 * radius * scale)

    def segment(angle, span, radius, fill, width):
        pts = [
            tuple(xy(a, radius))
            for a in np.linspace(
                np.radians(angle - span / 2), np.radians(angle + span / 2), max(6, int(span * 1.6))
            )
        ]
        draw.line(pts, fill, width)

    for radius, width in [
        (195.3, 3),
        (198.0, 2),
        (203.0, 2),
        (219.0, 2),
        (220.4, 2),
        (251.8, 2),
        (254.0, 3),
        (259.0, 2),
    ]:
        segment(180, 360, radius, 88, width)
    for t in (0, 180):
        mark(t - 18, 238, "MICHELIN", 65, 0.55, True)
        mark(t + 64, 237, "185/60 R 14", 39, 1)
        mark(t + 64, 250, "TREADWEAR   TRACTION   TEMPERATURE", 14, 1.3)
        mark(t + 101, 241, "Pilot Exalto A/S", 29, 1.1, True)
        mark(t + 124, 211, "RADIAL  X  TUBELESS", 17)
        mark(t - 9, 211, "185 / 60 R 14", 19)
        for a, w in [(64, 27), (-14, 38), (-60, 19)]:
            segment(t + a, w, 215, 104, 2)
            segment(t + a, w, 205, 104, 2)
        for col in range(7):
            for row in range(2):
                if (col + row) % 2 == 0:
                    segment(t - 66 + col * 2.7, 2.7, 231 + row * 10.4, 198, 28)
    height = np.array(h.filter(ImageFilter.GaussianBlur(0.94)), dtype=np.float32) / 255
    y, x = np.ogrid[:size, :size]
    radius = np.hypot(y - size / 2, x - size / 2) / scale
    band = np.exp(-(((radius - 238) / 17) ** 8))
    fine = np.exp(-(((radius - 210) / 9) ** 8))
    shoulder = np.exp(-(((radius - 263) / 9) ** 4))
    grey = 29 + 20 * band - 7 * fine + 8 * shoulder - height * 32
    grey += 1.2 * cos(radius * scale * 0.9) * fine
    dy, dx = np.gradient(height)
    n = norm(np.stack((-1.95 * dx, 1.95 * dy, np.ones_like(dy)), axis=-1))
    return Image.fromarray(np.uint8(grey)).convert("RGB"), Image.fromarray(
        np.uint8((n * 0.5 + 0.5) * 255)
    )


def material(m, name, rgb, metal, rough):
    return add(
        m.g["materials"],
        {
            "name": name,
            "doubleSided": True,
            "pbrMetallicRoughness": {
                "baseColorFactor": [*rgb, 1],
                "metallicFactor": metal,
                "roughnessFactor": rough,
            },
        },
    )


def maps(m):
    m.black = material(m, "Sill sealing rubber", [0.009, 0.01, 0.011], 0.02, 0.58)
    m.grey = material(m, "Wheelhouse fasteners", [0.13, 0.14, 0.15], 0.61, 0.39)
    m.prism = material(m, "Side marker optic gold", [0.97, 0.297, 0.004], 0.15, 0.22)
    m.stop = material(m, "Side marker amber return", [0.38, 0.064, 0.003], 0.08, 0.29)
    m.arch = material(m, "Wheelhouse rear return", [0.0016, 0.0019, 0.0021], 0.01, 0.92)
    for i, mat in enumerate(m.g["materials"]):
        if mat["name"] == "Mat_Tire_Sidewall":
            m.rubber = i
            pbr = mat["pbrMetallicRoughness"]
            pbr["roughnessFactor"] = 0.447
            mat["normalTexture"]["scale"] = 1.09
            for tex, image in zip([pbr["baseColorTexture"], mat["normalTexture"]], rubber_maps()):
                idx = m.g["textures"][tex["index"]]["source"]
                png = io.BytesIO()
                image.save(png, format="PNG", optimize=True)
                payload = png.getvalue()
                bi = m.g["images"][idx]["bufferView"]
                m.g["bufferViews"][bi].update(byteLength=len(payload), byteOffset=len(m.bin))
                m.bin.extend(padded(payload))
        if mat["name"] == "Mat_Wheel_Machined_Silver":
            mat["pbrMetallicRoughness"].update(
                metallicFactor=0.78, roughnessFactor=0.252, baseColorFactor=[0.795, 0.82, 0.824, 1]
            )
        if mat["name"] == "Mat_Wheel_Pocket_LeadIn":
            mat["pbrMetallicRoughness"].update(
                metallicFactor=0.41, roughnessFactor=0.395, baseColorFactor=[0.385, 0.385, 0.363, 1]
            )


def tire(m, corner):
    """20 mm sidewall shoulder roll, variable pitch and four deep water channels."""
    side = 1 if corner[1] == "L" else -1
    name = "MR2_Tire_" + corner + "_Tire_Sidewall"
    m.part("Pivot_WheelSpin_" + corner, name)
    m.replacements[name] = True
    # The previous mesh used absolute coordinates offset by its axle.
    # This one uses the centre of the hub as its origin.
    m.nodes[name].pop("translation")
    profile = []

    def pair(r, y, depth=0.0, sweep=0.0):
        profile.append([r, y, depth, sweep])

    # Wheel bead through the sidewall crown and two fine tooling ribs.
    for y, r in [
        (78.5, 174.8),
        (87, 187),
        (92, 195),
        (94, 200),
        (95.7, 205),
        (97.2, 215),
        (98.08, 222),
        (98.3, 232),
        (98.1, 239),
        (97.1, 246),
        (95.3, 252),
        (94.7, 254),
        (93.6, 257),
        (92.0, 260),
    ]:
        pair(r, y)
    # The oblique shoulder cuts extend from the side wall into the tread.
    for p in [
        (261.9, 91.1, 0.2, 0.4),
        (265.0, 89.7, 1.25, 0.39),
        (271.0, 86.7, 3.8, 0.33),
        (277.0, 82.1, 5.25, 0.24),
        (281.5, 77, 5.8, 0.15),
        (284.8, 69.0, 5.8, 0.055),
        (286.8, 60.0, 5.7, 0.0),
        (287.4, 54.0, 5.5, -0.05),
        (286.7, 53.2, 5.2, -0.05),
        (281.4, 52.0, 0.0, -0.05),
        (280.75, 50.7),
        (280.75, 45.1),
        (281.4, 44.1),
        (287.6, 42.5),
        (288.15, 41.6),
        (288.55, 24.0),
        (288.0, 23.0),
        (281.8, 21.5),
        (281.3, 20.0),
        (281.3, 12.9),
        (281.8, 11.8),
        (288.2, 10.5),
        (R, 9.5),
    ]:
        pair(*p)
    profile += [[r, -y, d, s] for r, y, d, s in profile[::-1]]
    r, y, depth, sweep = np.array(profile).T
    sizes = np.array([0.951, 1.072, 0.924, 1.046, 0.972, 1.081, 0.944, 1.01] * 8)
    phase = np.array([0.0, 0.335, 0.387, 0.463, 0.516, 0.82])
    cut = np.array([0.0, 0.08, 0.90, 1.0, 0.08, 0.0])
    pitches = np.cumsum(sizes) - sizes
    t = pitches[:, None, None] + sizes[:, None, None] * (phase[:, None] + sweep)
    t = (t * 2 * pi / sizes.sum()).reshape(-1, len(profile))
    rad = r - np.tile(cut, len(sizes))[:, None] * depth
    v = rad[..., None] * (cos(t)[..., None] * X + sin(t)[..., None] * Z) + y[:, None] * Y * side
    # Winding and normals follow profile, then angle. The variable pitch
    # is periodic at the UV seam. Both tread lips stay sharp.
    n = side * norm(
        np.cross(np.roll(v, 1, 1) - np.roll(v, -1, 1), np.roll(v, -1, 0) - np.roll(v, 1, 0))
    )
    a = np.arange(len(t) * len(profile)).reshape(t.shape)
    b = np.roll(a, 1, 1)
    c = np.roll(a, -1, 0)
    d = np.roll(b, -1, 0)
    f = np.stack([a, b, c, c, b, d], axis=2).reshape(-1, 3)[:, ::side]
    uv = 0.5 + v.reshape(-1, 3)[:, [0, 2]] * [-side, -1] / (2 * R)
    m.restore[name, m.rubber] = {"uv": np.ascontiguousarray(uv)}
    m.put(m.rubber, v, n, f)
    assert np.min(np.einsum("ij,ij->i", v[:, 36], n[:, 36])) > 200


def arches(m):
    m.part(BODY, "MR2_Wheelhouse_Liner_Front_Returns")
    # The red luggage-bay tower was showing through the open crown
    # behind the spring. The liner rolls into the top of the wheel tub.
    for side in (-1, 1):
        a = np.linspace(-1, 1, 34)
        for x, z, w in ((1141, 550, 179), (-1160, 568, 155)):
            rows = []
            for y, dh in [
                (550, -25),
                (601, -25),
                (626, -29),
                (641, -21),
                (646, 13),
                (643, 42),
                (633, 72),
                (605, 83),
            ]:
                rows.append(
                    np.column_stack([x + w * a, np.full_like(a, y * side), z + dh - 43 * a * a])
                )
            rows = np.array(rows)
            n = norm(np.cross(np.gradient(rows, axis=1), np.gradient(rows, axis=0)))
            j = np.arange(rows.shape[0] * len(a)).reshape(-1, len(a))[:-1, :-1].ravel()
            f = np.stack([j, j + 1, j + len(a), j + 1, j + len(a) + 1, j + len(a)], 1).reshape(
                -1, 3
            )
            m.put(m.arch, rows, n, f)
        for theta in (0.68, 1.08, 2.04, 2.47):
            p = np.array([1142 + 318 * cos(theta), 804 * side, 298 + 317 * sin(theta)])
            m.disc(m.black, p, Y * side, 5.6, 3.0, 12)
            m.disc(m.grey, p + side * Y * 2.0, Y * side, 3.45, 1.65, 6)
    m.part(BODY, "MR2_Side_Skirt_Upper_Seals")
    for s in (-1, 1):
        path = [
            (-818, 806, 395),
            (-763, 805, 387),
            (-700, 804, 367),
            (-610, 801, 336),
            (-518, 795, 302),
            (-487, 791, 284),
            (-469, 789, 269),
            (-441, 787, 262),
            (-275, 786, 260),
            (0, 786, 260),
            (389, 786, 260),
            (651, 786, 260),
            (695, 787, 264),
            (714, 789, 274),
            (731, 795, 302),
            (751, 800, 340),
            (778, 804, 375),
            (796, 805, 379),
            (811, 805, 379),
        ]
        m.pipe(m.black, np.array(path) * [1, s, 1], 2.1, 8, 3)


def markers(m):
    m.part(BODY, "MR2_SideMarker_Front_Prismatic_Core")
    for s in (-1, 1):
        centre = np.array([1582.5, s * (1057.878 - 0.1798584 * 1582.5 + 1.23), 427.87])
        u = norm(X - Y * s * 0.1798584)
        w = norm(Y * s + X * 0.1798584)
        # Recessed amber centre and a field of diamond-cut reflector cells.
        verts = []
        for i in range(-19, 20):
            for j in range(-4, 5):
                c = centre + u * (2.35 * i) + Z * (2.42 * j)
                cell = [c - 1.11 * u, c - 1.13 * Z, c + 1.11 * u, c + 1.13 * Z]
                center = c + (0.29 if (i + j) % 2 else 0.48) * w
                for a, b in zip(cell, cell[1:] + cell[:1]):
                    verts.append([a, b, center])
        v = np.asarray(verts)
        n = norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]))
        f = np.arange(len(v) * 3).reshape(-1, 3)
        mask = (abs((v[:, 2] - centre) @ u) < 11) & (abs(v[:, 2, 2] - centre[2]) < 4)
        for mat, keep in [(m.stop, mask), (m.prism, ~mask)]:
            m.put(mat, v[keep], np.repeat(n[keep], 3, axis=0), f[: keep.sum()])
        for dz in (-12, 12):
            m.pipe(m.prism, [centre + u * d + Z * dz for d in (-45.0, 0.0, 45.0)], 0.66, 8, 1)


if __name__ == "__main__":
    src, dst = sys.argv[1:]
    car = NormalMapModel(src, 18.0, BASE)
    maps(car)
    for q in ("FL", "FR", "RL", "RR"):
        tire(car, q)
    arches(car)
    markers(car)
    car.save(dst)
