"""Refit the two different 992.2 headlight packages and Turbo active air guides.

Final pass after the studio visibility bake. Takes the shipped, rigged GLB from
bcaa8fee9 and retains its hierarchy. Measurements are in mm, X forward, Y left,
Z up. Camera references are listed in the source readme.
"""

from pathlib import Path
import sys
import numpy as np
from numpy import sin, cos, pi

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "assets/car-detail/american-cabin"))
from mesh import norm, grid, X, Y, Z, add
from tangent_mesh import NormalMapModel

BODY = "Pivot_Body_Assembly"
DIGEST = {
    "gt3": "dcb8df25bfcee293c83a02d584aae1a8622bb53ed5faf4c2dc43e78b27f1131d",
    "turbo": "c78096171158bc99fda3659c9905e2904f2b8c57f7e36c89bc8688d8629a8d85",
}


def coating(m, name, rgb, metal, rough, gloss=0.0, light=0.0):
    mat = {
        "name": name,
        "doubleSided": True,
        "pbrMetallicRoughness": {
            "baseColorFactor": [*rgb, 1.0],
            "metallicFactor": metal,
            "roughnessFactor": rough,
        },
    }
    if gloss:
        mat["extensions"] = {
            "KHR_materials_clearcoat": {"clearcoatFactor": gloss, "clearcoatRoughnessFactor": 0.06}
        }
    if light:
        mat["emissiveFactor"] = [0.92 * light, 0.97 * light, light]
    return add(m.g["materials"], mat)


def finish(m):
    m.shadow = coating(m, "Headlight projector bore", [0.008, 0.009, 0.012], 0.11, 0.45)
    m.black = coating(m, "Headlight deep graphite bezel", [0.038, 0.041, 0.046], 0.38, 0.29, 0.12)
    m.rim = coating(m, "Headlight electrodeposited edge", [0.32, 0.34, 0.38], 0.73, 0.21, 0.23)
    m.bowl = coating(m, "Headlight satin reflector", [0.11, 0.127, 0.158], 0.66, 0.25, 0.35)
    m.glass = coating(m, "Headlight coated optic", [0.018, 0.025, 0.042], 0.3, 0.09, 0.96)
    m.facet = coating(m, "Headlight micro reflectors", [0.245, 0.284, 0.345], 0.76, 0.115, 0.74)
    m.guide = coating(m, "Headlight light guide return", [0.29, 0.34, 0.41], 0.17, 0.23, 0.33, 0.15)
    m.hood = coating(m, "Headlight deep shroud", [0.018, 0.021, 0.027], 0.22, 0.37)
    m.face = coating(m, "Headlight coated return", [0.03, 0.04, 0.055], 0.26, 0.25, 0.32)
    m.vane = coating(m, "Active flap charcoal", [0.027, 0.029, 0.033], 0.035, 0.52)
    m.vaneEdge = coating(m, "Active flap molded lip", [0.042, 0.045, 0.052], 0.075, 0.405)


def ribbon(m, material, rows, axis=None, flip=False):
    """Sweep a closed section. Keep separate hard shoulders at material breaks."""
    v = np.asarray(rows)
    tangents = np.roll(v, -1, 1) - np.roll(v, 1, 1)
    n = norm(np.cross(tangents, np.gradient(v, axis=0)))
    f = grid(*v.shape[:2])
    if flip:
        n, f = -n, f[:, ::-1]
    m.put(material, v, n, f)


def optic(m, x, y, z, half_w, half_h, side, gt3=False, upper=False):
    # Four small rounded rectangular Turbo light modules, one larger
    # projector behind a soft octagonal trim ring on each side of the GT3.
    c = np.array([x, y * side, z])
    u = Y * side
    v = Z - X * (0.08 if gt3 else 0.22)
    a = np.linspace(0, 2 * pi, 48, endpoint=False)[:, None]
    expo = 0.80 if gt3 else 0.62
    squircle = lambda q: np.sign(q) * abs(q) ** expo
    uv = squircle(cos(a)) * u * half_w + squircle(sin(a)) * v * half_h

    def loft(mat, profile):
        ribbon(m, mat, [c + uv * s + X * d for d, s in profile], flip=side < 0)

    loft(
        m.black if gt3 else m.hood,
        [(-50, 0.87), (-33, 1.055), (-9, 1.062), (-4, 1.055), (-2, 1.03), (-1.2, 0.98)],
    )
    loft(m.rim if gt3 else m.hood, [(-1.2, 0.98), (-0.65, 0.97), (-0.55, 0.944), (-1, 0.916)])
    loft(m.shadow, [(-1, 0.916), (-7, 0.875), (-13, 0.78), (-13, 0.015)])
    loft(
        m.bowl if gt3 else m.hood,
        [(-11, 0.80), (-7, 0.811), (-6.3, 0.8), (-6.25, 0.78), (-6.8, 0.765)],
    )
    # Crown the dark optical face. Curved normals carry the reflection
    # around the edge when viewed along the fender.
    loft(
        m.glass if gt3 else m.face,
        [(-7.3 + 4.15 * (1 - t * t), 0.78 * t) for t in np.linspace(1, 0.004, 12)],
    )
    if gt3:
        # A sapphire-blue centre with a brighter crescent on the low side
        # and a machined silver return at the back edge of the opening.
        pupil = c - 3.5 * X
        m.lathe(m.bowl, pupil, X, [(-1, 15), (1.6, 14.7), (1.7, 14.1), (0.8, 13.7)], 36)
        m.lathe(
            m.glass, pupil, X, [(1.1, 14), (1.95, 12.5), (2.6, 9.5), (3.0, 6), (3.25, 0.25)], 36
        )
        for dy in (-1, 1):
            # Two narrow polished returns running into the outer chrome bezel.
            pts = [
                c
                + u * dy * half_w * (0.849 - 0.057 * t * t)
                + v * t * half_h * 0.53
                + X * (-6.0 + 1.9 * t * t)
                for t in np.linspace(-1, 1, 9)
            ]
            m.pipe(m.rim, pts, 0.63, 8, 1)
    else:
        # Tilt the facets by row. Keep the four corners inside the curved lip.
        for j in range(-2, 3):
            for i in range(-4, 5):
                if upper or (abs(j) == 2 and abs(i) == 4):
                    continue
                h = i * 0.147
                t = j * 0.222
                centre = c + h * half_w * u + t * half_h * v + X * (-2.84 - 3.1 * (h * h + t * t))
                du = half_w * 0.067 * u + X * (0.33 * i + 0.165 * j)
                dv = half_h * 0.095 * v + X * (0.31 * j - 0.07 * i)
                corners = [centre - du - dv, centre + du - dv, centre + du + dv, centre - du + dv]
                front = norm(np.cross(du, dv)) * side
                mat = m.face if upper else (m.facet if j < 0 else m.face)
                m.put(
                    mat,
                    corners,
                    np.tile(front, (4, 1)),
                    np.array([[0, 1, 2], [0, 2, 3]])[:, ::side],
                )


def gt3(m):
    m.part(BODY, "GT3_Headlight_Matrix_Projector")
    m.replacements[m.name] = True
    for side in (-1, 1):
        optic(m, 1703, 689.15, 682.4, 35.9, 25.9, side, gt3=True)
    # The upper and lower running light pads are nearly invisible from
    # an oblique angle if the diffuser is too narrow. Retain the moulded
    # arc and thicken its four end pads in the plane of the light.
    m.part(BODY, "GT3_Headlight_DRL_Headlight_DRL_Cr")
    m.replacements[m.name] = True
    v, n, f = m.read(m.name)
    mat = m.g["meshes"][m.nodes[m.name]["mesh"]]["primitives"][0]["material"]
    sign = np.sign(v[:, 1])
    y = abs(v[:, 1])
    # Each side of the car has an inner and an outer arc. The two
    # independent trailing marks behind each end use the same deformation.
    inner = y < 688
    off = np.where(inner, -1.0, 1.0)
    z = v[:, 2] - np.where(inner, 685.5, 689.3)
    v[:, 1] += sign * off * (1.48 + np.minimum(1, abs(z) / 53) ** 2 * 1.35)
    v[:, 2] += np.clip(z / 56, -1, 1) * 1.25
    # Spread the paired hairlines in depth so they separate at the
    # three-quarter angle while coinciding with each pad head-on.
    dz = abs(v[:, 2] - 686.0)
    trail = v[:, 0] - (1695.5 - 1.066 * (v[:, 2] - 686) - 7 * off)
    v[:, 0] -= np.clip((-trail - 4) / 13, 0, 1) * np.clip((dz - 35) / 9, 0, 1) * 5.5
    m.put(mat, v, n, f)
    # Thin satin-black rails continue the light pipe back to the bowl.
    m.part(BODY, "GT3_Headlight_LightGuide_Returns")
    for s in (-1, 1):
        for outer in (-1, 1):
            t = np.linspace(-0.75, 0.75, 33)
            z = 687.2 + outer * 1.65 + 83.5 * sin(t)
            y = 688.8 + outer * 82 * cos(t)
            x = 1694 - (z - 687.2) * 1.052 - outer * 6.2
            m.pipe(m.black, np.column_stack([x - 9, s * y, z]), 5.5, 10, 1)
            m.pipe(m.bowl, np.column_stack([x - 8, s * (y + outer * 5.45), z]), 0.7, 7, 1)


def shutters(m, side, tag):
    """Profile across the five diagonal blades at eight heights.
    The wider trailing land masks the gaps obliquely without closing the
    view of the transverse cooler rows from directly in front.
    """
    m.part(BODY, "TSC_Active_Flap_" + tag)
    m.replacements[m.name] = True
    for x, y, z0, z1 in [
        (2102, 493, 237, 404),
        (2060, 557, 215, 410),
        (2016.6, 619, 214, 418),
        (1975.8, 681.5, 217, 419),
        (1936, 742, 227, 398),
    ]:
        rows = []
        for t in (0.0, 0.022, 0.052, 0.113, 0.215, 0.40, 0.65, 0.79, 0.90, 0.96, 0.985, 1.0):
            a = 1.0 - 0.24 * (2 * t - 1) ** 6
            c = [x - 12 * (2 * t - 1) ** 2, y - 2 * (2 * t - 1) ** 2, z0 + (z1 - z0) * t]
            section = np.array(
                [
                    [-38, -8],
                    [-36, -10.6],
                    [-20, -10.95],
                    [10, -10.85],
                    [30, -9],
                    [35, -7],
                    [37, -4],
                    [37, 4],
                    [35, 7],
                    [30, 9],
                    [10, 10.85],
                    [-20, 10.95],
                    [-36, 10.6],
                    [-38, 8],
                ]
            )
            rows.append(
                (
                    np.asarray(c)
                    + section @ np.array([[0.951 * a, -0.428 * a, 0.0], [0.415, 0.91, 0.0]])
                )
                * [1, side, 1]
            )
        ribbon(m, m.vane, rows, flip=side < 0)
        for ii in (-1, 0):
            p = rows[ii]
            f = np.array([[0, j, j + 1] for j in range(1, len(p) - 1)])
            m.put(
                m.vane,
                p,
                np.tile(Z if ii == -1 else -Z, (len(p), 1)),
                f[:, :: side if ii == -1 else -side],
            )
        # Return bead and the spindle passing through the duct floor.
        m.pipe(m.vaneEdge, np.array(rows)[:, 8, :], 0.68, 6, 1)
        for z, sz in [(z0, -1), (z1, 1)]:
            m.disc(m.black, np.array([x - 10, side * y, z + sz * 8.0]), Z, 5.25, 18, 12)


def turbo(m):
    for side, tag in [(1, "L"), (-1, "R")]:
        shutters(m, side, tag)
        for idx, y in enumerate((640.0, 731.0)):
            m.part(BODY, f"TSC_Headlight_Projector_{tag}_{idx}")
            m.replacements[m.name] = True
            optic(m, 1749, y, 631, 26.0, 16.8, side)
            optic(m, 1693, y, 688, 24.0, 14.0, side, upper=True)
        m.part(BODY, "TSC_Headlight_DRL_" + tag)
        m.replacements[m.name] = True
        v, n, f = m.read(m.name)
        mat = m.g["meshes"][m.nodes[m.name]["mesh"]]["primitives"][0]["material"]
        # Mirror the sweep around the spine. Upper strips turn upward
        # more steeply at each end, lower strips leave the spine level.
        outside = abs(abs(v[:, 1]) - 687.0)
        strip = outside > 13.0
        gain = np.clip((outside - 15) / 65, 0, 1)
        v[strip, 2] += np.where(
            v[strip, 2] < 681.0, 4.95 - 6.5 * gain[strip], 1.6 * gain[strip] ** 2
        )
        v[strip, 0] += 3.5
        v[strip, 1] += 3.9 * side
        m.put(mat, v, n, f)
        m.part(BODY, "TSC_Headlight_DRL_Depth_" + tag)
        # Longitudinal light guides show paired reflections obliquely.
        for pos in (-1, 1):
            for x, y, z, dx, dz in ((1789, 682, 591, 40, -11), (1649, 693, 735, 36, -9.6)):
                points = [
                    np.array([x + t * dx - 4, side * (y + pos * 4.85), z + t * dz - 1.6])
                    for t in (-1, -0.5, 0, 0.5, 1)
                ]
                m.pipe(m.guide, points, 0.68, 8, 1)


def canvas(m):
    """UV the raised roof around its crown, keeping the rear inset intact."""
    from PIL import Image
    from io import BytesIO
    from mesh import padded

    m.part("Pivot_Soft_Top", "TSC_Soft_Top_Fabric")
    m.replacements[m.name] = [0]
    v, n, f = m.read(m.name)
    mat = m.g["meshes"][m.nodes[m.name]["mesh"]]["primitives"][0]["material"]
    # Unroll the edge where the canvas turns down into the window seals.
    x, y, z = v.T
    drop = (
        np.interp(
            x,
            [-1510, -1200, -1000, -750, -500, -350, 0, 135],
            [1058, 1155, 1208, 1263, 1290, 1299, 1285, 1263],
        )
        - z
    )
    roll = np.clip((abs(y) - 380) / 160, 0, 1)
    transverse = y + np.sign(y) * np.maximum(0, drop - 16) * roll * 0.73
    along = x - 0.044 * np.maximum(0, -x - 750)
    uv = np.ascontiguousarray(np.array([along, transverse]).T / 69.0)
    m.restore[m.name, mat] = {"uv": uv}
    m.put(mat, v, n, f)
    # Continuous repeating two-up two-down basket weave at about 1 mm.
    yy, xx = np.mgrid[0:512, 0:512]
    a, b = (xx + 0.5) / 8, (yy + 0.5) / 8
    raised = ((np.floor(a) - np.floor(b)) % 4) < 2
    thread = np.where(raised, sin(pi * (a % 1)), sin(pi * (b % 1)))
    cross = np.where(raised, cos(pi * b), cos(pi * a))
    h = 0.76 * thread + 0.11 * cross + 0.05 * sin(2 * pi * (a + b))
    dy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * 0.5
    dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.5
    normal = norm(np.stack((-dx, dy, np.ones_like(h)), axis=2))

    def tile(pixels, label):
        png = BytesIO()
        Image.fromarray(pixels).convert("RGB").save(png, format="PNG")
        data = png.getvalue()
        idx = add(
            m.g["bufferViews"], {"buffer": 0, "byteLength": len(data), "byteOffset": len(m.bin)}
        )
        m.bin.extend(padded(data))
        image = add(m.g["images"], {"bufferView": idx, "mimeType": "image/png", "name": label})
        return add(m.g["textures"], {"source": image})

    top = m.g["materials"][mat]
    top["name"] = "Mat_SoftTop_Blue"
    # Keep a separate unwrapped material for the folded bundle and caps.
    # Their original coordinates and vertex shading are unchanged.
    from copy import deepcopy

    mat = add(m.g["materials"], deepcopy(top))
    top = m.g["materials"][mat]
    top["name"] = "Mat_SoftTop_Blue_Woven"
    top["pbrMetallicRoughness"]["baseColorTexture"] = {
        "index": tile(np.uint8(199 + 55 * h), "7V warp and weft")
    }
    top["normalTexture"] = {
        "index": tile(np.uint8(127.5 * (1 + normal)), "7V canvas normal"),
        "scale": 0.69,
    }
    parts = m.parts[m.parent, m.name]
    old = next(iter(parts))
    parts[mat] = parts.pop(old)
    m.restore[m.name, mat] = m.restore.pop((m.name, old))


def ceramic_brakes(m):
    """Split the GT3's solid drums into vented rotor edges and ceramic faces."""
    steel = coating(m, "PCCB machined edge", [0.28, 0.302, 0.325], 0.79, 0.31)
    graphite = coating(m, "PCCB bore walls", [0.023, 0.024, 0.027], 0.16, 0.65)
    inner = coating(m, "PCCB vane shadow", [0.045, 0.049, 0.054], 0.26, 0.50)
    ecoat = coating(m, "PCCB cast bridge", [0.96, 0.545, 0.004], 0.155, 0.27, 0.54)
    seam = coating(m, "PCCB bridge crease", [0.59, 0.281, 0.002], 0.09, 0.39)
    dark = coating(m, "PCCB valve boots", [0.019, 0.021, 0.022], 0.16, 0.45)
    mats = {q["name"]: i for i, q in enumerate(m.g["materials"])}
    m.g["materials"][mats["Mat_Wheel_Satin_Black"]]["pbrMetallicRoughness"].update(
        baseColorFactor=[0.079, 0.081, 0.09, 1], metallicFactor=0.48, roughnessFactor=0.282
    )
    for pos in ("FL", "FR", "RL", "RR"):
        front = pos[0] == "F"
        side = 1 if pos[1] == "L" else -1
        axis = Y * side
        m.part("Pivot_WheelSpin_" + pos, f"GT3_PCCB_Rotor_{pos}_PCCB_Ceramic_Rot")
        m.replacements[m.name] = True
        v, n, f = m.read(m.name)
        r = np.linalg.norm(v[:, [0, 2]], axis=1)
        radius = 205.0 if front else 195.0
        wall = np.ptp(v[f, 1], axis=1) > 2
        outer = (r[f].min(axis=1) > radius - 1) & wall
        drill = wall & ~outer
        # The hole walls are 32 mm deep. Dark ceramics inside the holes
        # avoid the white pinpricks of a uniformly lit, drilled face.
        for mat, mask in [(mats["Mat_PCCB_Ceramic_Rotor"], ~wall), (graphite, drill)]:
            use, indices = np.unique(f[mask].ravel(), return_inverse=True)
            m.put(mat, v[use], n[use], indices.reshape(-1, 3))
        depth = (v @ axis).max()
        centre = axis * depth
        # Ventilation slots between the friction rings, with 64 vanes
        # which sweep from the lower radius to the rotor circumference.
        m.lathe(
            steel,
            centre,
            axis,
            [(-32, radius), (-22, radius), (-21.7, radius - 0.6), (-21.7, radius - 6)],
            96,
        )
        m.lathe(inner, centre, axis, [(-21.7, radius - 6), (-10.3, radius - 6)], 96)
        m.lathe(
            steel,
            centre,
            axis,
            [
                (-10.3, radius - 6),
                (-10.3, radius - 0.6),
                (-10, radius),
                (-0.45, radius),
                (0.07, radius - 0.4),
                (0.07, radius - 2.03),
            ],
            96,
        )
        m.lathe(inner, centre, axis, [(-1, 108.6), (0.07, 108.6), (0.07, 112.3)], 96)
        for t in np.linspace(0, 2 * pi, 64, endpoint=False):
            u = X * cos(t) + Z * sin(t)
            w = Z * cos(t) - X * sin(t)
            p = centre + (radius - 0.75) * u
            profile = [p - u * 5.45 + w * (1.9 + d) for d in (-1.6, 1.6)] + [
                p + 1.65 * w,
                p - 1.65 * w,
            ]
            ribbon(m, inner, [profile - 22 * axis, profile - 10 * axis], flip=side < 0)
        # Recessed pins and rounded cast ribs follow the existing
        # bridge, retaining its embossed PORSCHE wordmark and fasteners.
        m.part("Pivot_Corner_" + pos, f"GT3_PCCB_Caliper_{pos}_Cast_Returns")
        c = m.nodes[f"GT3_PCCB_Caliper_{pos}_PCCB_Yellow_Cali"]
        # The casting is already in corner coordinates, without the
        # corner translation. The local radial plane passes through (0,0).
        p, _, _ = m.read(c["name"])
        p -= m.t[[0, 2, 1]] * [18, -18, 18]
        depth = (p @ axis).max()
        radius = 175.0 if front else 168.0
        s = -1 if front else 1
        crown = 42.0 if front else 55.0

        def point(r, t, h=0.0):
            a = t - pi / 18
            return r * (s * cos(a) * X + sin(a) * Z) + axis * (depth - crown * t * t + h)

        # New pieces are built in the corner's local frame.
        shift = m.t[[0, 2, 1]] * [18, -18, 18]
        span = 0.441 if front else 0.365
        for sign in (-1.0, 1.0):
            # A swaged rim beside the lettering strip; ribs wrap toward
            # the fasteners and seat under the end of the yellow bridge.
            path = [
                point(radius + sign * (14 + 5 * cos(4.5 * t)), t, 0.15) + shift
                for t in np.linspace(-span, span, 21)
            ]
            m.pipe(ecoat, path, 2.25, 8, 1)
            path = [
                point(radius + sign * (16 + 5 * cos(4.5 * t)), t, 0.25) + shift
                for t in np.linspace(-span, span, 21)
            ]
            m.pipe(seam, path, 1.03, 7, 1)
            # Rounded shoulder of the bolt boss and dark bleed nipple.
            t = sign * (0.471 if front else 0.406)
            q = point(radius, t) + shift
            m.ring(ecoat, q - 0.32 * axis, axis, 12.7, 3.8, 4.7, 22)
            m.ring(steel, q + 2.32 * axis, axis, 7.44, 1.2, 0.95, 18)
        for t in ((-0.345, 0, 0.345) if front else (-0.22, 0.22)):
            # Localized casting swells over each piston bore.
            a = np.linspace(-0.11, 0.11, 13)
            for dr in (-1, 1):
                arc = [
                    point(radius + dr * (22 + 4.4 * cos(dt * pi / 0.25)), t + dt, 0.02) + shift
                    for dt in a
                ]
                m.pipe(ecoat, arc, 2.36, 8, 1)
        q = point(radius + 9, 0.516 if front else 0.44) + shift
        m.disc(steel, q, axis, 5.2, 5.8, 6, 0.45)
        m.disc(dark, q + axis * 4.4, axis, 3.8, 5.5, 12, 0.84)


if __name__ == "__main__":
    kind, src, dst = sys.argv[1:]
    car = NormalMapModel(src, 18.0, DIGEST[kind])
    finish(car)
    {"gt3": gt3, "turbo": turbo}[kind](car)
    {"gt3": ceramic_brakes, "turbo": canvas}[kind](car)
    car.save(dst)
