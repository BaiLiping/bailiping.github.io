"""Rebuild the four C8 mesh assemblies and their procedural surface maps.
Requires Python 3, numpy, scipy, Pillow, DracoPy. Use the original GLB at
bcaa8fe and exterior-source.zip from the same directory as the public GLB.
"""

from pathlib import Path
import io, sys, zipfile, tempfile
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

BASE = "fd61c1b89942fda9d2b67e680b5dea68dfa3d505d00a629d44c5e5be8225d626"


def load_model(path, sources):
    with tempfile.TemporaryDirectory() as work:
        with zipfile.ZipFile(sources) as archive:
            script = archive.read("exterior-source/surface-revision/source/studio_mesh.py")
            Path(work, "studio_mesh.py").write_bytes(script)
        sys.path.insert(0, work)
        import studio_mesh

        sys.path.pop(0)
    studio_mesh.BASE = BASE
    return studio_mesh, studio_mesh.Model(path)


def store(index, pixels):
    blob = io.BytesIO()
    Image.fromarray(np.clip(np.rint(pixels), 0, 255).astype("uint8")).save(blob, format="PNG")
    desc = car.g["images"][index]
    car.blobs[desc["bufferView"]] = blob.getvalue()


def normal(height):
    du = np.roll(height, -1, 1) - np.roll(height, 1, 1)
    dv = np.roll(height, -1, 0) - np.roll(height, 1, 0)
    return 127.5 + 127.5 * sm.unit(np.stack((-du, dv, np.ones_like(du)), axis=2))


def surface_maps():
    # Physical dimensions use the median UV pitch of each trim material.
    rng = np.random.default_rng(2027)
    v, u = (np.mgrid[:512, :512] + 0.5) / 512
    grain = gaussian_filter(rng.normal(size=u.shape), 1.6, mode="wrap")
    skin = np.tanh(grain * 5) * 0.32 + rng.normal(0, 0.04, u.shape)
    store(0, normal(skin))
    # Perforated seat centre, 12 mm repeat and staggered rows.
    x = (u * 4 + 0.5 * np.floor(v * 4)) % 1 - 0.5
    y = (v * 4) % 1 - 0.5
    dist = np.hypot(x, y)
    pores = np.clip((dist - 0.108) * 41, 0, 1)
    edge = np.exp(-(((dist - 0.157) / 0.019) ** 2))
    leather = (4 + 18 * pores + 4 * edge + 4 * skin)[..., None] * [0.94, 0.99, 1.06]
    store(12, leather[::2, ::2])
    # Over two, under two. Rounded tows with fibres following the warp
    # and weft, matching a 2.5 mm yarn in the instrument panel.
    a, b = 32 * u, 32 * v
    alternate = (np.floor(a) - np.floor(b)) % 4 < 2
    across = np.where(alternate, a, b)
    along = np.where(alternate, b, a)
    bundle = np.maximum(0, np.sin(np.pi * (across % 1))) ** 0.55
    fibre = np.sin(across * 10 * np.pi) * 0.07 + rng.normal(0, 0.025, a.shape)
    edge = np.minimum(1, np.minimum(along % 1, 1 - along % 1) * 18)
    depth = bundle * (0.72 + 0.28 * edge) + fibre
    store(7, normal(depth * 0.88))
    for idx, albedo in [(8, 1), (13, 0.78)]:
        value = (15 + depth * np.where(alternate, 44, 16)) * albedo
        store(idx, value[..., None] * [0.96, 0.995, 1.05])

    # The 420 mm swept disc sits inside a 432 mm UV square. Each
    # concentric tool mark shares a radius with its tangent-space bump.
    y, x = ((np.mgrid[:768, :768] + 0.5) / 768 - 0.5) * 432
    r = np.hypot(x, y)
    streaks = np.interp(r, np.arange(0, 310, 0.4), rng.normal(size=775))
    fleck = rng.normal(size=x.shape)
    relief = 0.034 * streaks + 0.024 * fleck
    value = 116 + 6.7 * streaks + 7.5 * fleck + 2.8 * np.cos(r * 2.4)
    value *= 0.59 + 0.41 * np.clip(np.minimum(r - 118, 210 - r) / 24, 0, 1)
    store(4, normal(relief))
    store(5, value[..., None] * [1.01, 1.0, 0.985])


def rotor(code):
    name = "ZR1X_Rotor_CCB_" + code
    m = car.read(name, 0)
    # Centre the UVs on the axle instead of repeating each quadrant.
    m.uv = 0.5 + (m.v - car.origin(name))[:, :2] * [18 / 432, -18 / 432]
    attrs = car.prims(name)[0]["attributes"]
    # Preserve the tangent accessor and recompute it in decoded order.
    tangent = attrs.pop("TANGENT")
    car.put(name, 0, m)
    attrs["TANGENT"] = tangent
    import DracoPy

    view = car.prims(name)[0]["extensions"][sm.DRACO]["bufferView"]
    t = sm.tangent_frames(DracoPy.decode(car.blobs[view]))
    acc = car.g["accessors"][tangent]
    acc["count"] = len(t)
    car.blobs[acc["bufferView"]] = t.tobytes()


def wheel(code):
    name = "ZR1X_Wheel_Spokes_" + code
    m = car.read(name, 0)
    axis = np.array([18, 18, -18 if code[1] == "L" else 18])
    centre = car.origin(name)
    local = (m.v - centre) * axis
    scale, inset = (1, 0) if code[0] == "F" else (1.05, 35)
    x, y, z = local.T
    r = np.hypot(x, y) / scale
    # Retain the five original hub drillings and lock seats. Give the
    # secondary rails a stronger crown where they catch the main spokes.
    labels = m.components()
    lo = np.full(labels.max() + 1, np.inf)
    hi = np.zeros_like(lo)
    np.minimum.at(lo, labels, r)
    np.maximum.at(hi, labels, r)
    rail = ((lo > 68) & (hi > 245))[labels]
    web = ((lo < 42) & (hi > 245))[labels]
    # The two sets of forged arms share a continuous flange at the rim.
    f = np.clip((r - 93) / 85, 0, 1)
    z[rail] += 4.65 * (f * f * (3 - 2 * f))[rail]
    z[web] += 1.3 * np.clip((r[web] - 145) / 100, 0, 1)
    m.v = centre + local / axis
    # Better occlusion in the bore and on the inside of the web.
    m.shade *= np.where(r < 80, 0.61, 0.92)
    rim_name = "ZR1X_Wheel_Rim_" + code
    barrel = car.read(rim_name, 0)
    depth = ((barrel.v - centre) * axis)[:, 2] - inset
    barrel.shade *= 0.42 + 0.58 * np.clip((depth - 102) / 30, 0, 1)
    car.put(rim_name, 0, barrel)
    pieces = [m]
    for i in range(5):
        for side in (-1, 1):
            # Cast bridges close the small triangular windows at each
            # branch pair. Outer web, chamfer, rear wall and radial lip.
            profile = np.array(
                [
                    (243, 111),
                    (242, 118),
                    (242.6, 126),
                    (243.1, 129.2),
                    (244.5, 130.9),
                    (246.1, 131.6),
                    (251, 132.05),
                    (255, 132.2),
                    (258, 131.1),
                    (258, 112),
                    (252, 110),
                    (243, 111),
                ]
            )
            u = np.linspace(-1, 1, 18)[:, None]
            a = i * 2 * np.pi / 5 + side * np.deg2rad(14.89 + u * 7.70)
            radius = (
                profile[:, 0] - 6 - (2.1 * np.abs(u) ** 10) * np.clip((252 - profile[:, 0]) / 8, 0, 1)
            ) * scale
            width = profile[:, 1] + inset + 0.7 - 1.6 * u - 2.5 * u * u
            piece = sm.grid(
                radius * np.sin(a),
                radius * np.cos(a),
                width,
                shade=np.clip(0.54 + 0.42 * (width - inset - 110) / 22, 0.52, 0.95),
                up=False,
            )
            if np.mean(piece.n.reshape(18, -1, 3)[:, 6, 2]) < 0:
                piece.reverse()
            piece.v = centre + piece.v / axis
            piece.n *= np.sign(axis)
            if axis[2] < 0:
                piece.f = piece.f[:, ::-1]
            pieces.append(piece)
    car.put(name, 0, sm.combine(*pieces))


def controls():
    """Driver-facing controls from the 2000 px three-screen reference."""
    name = "ZR1X_Cabin_SteeringWheel"
    # Sample actual surfaces below the switches so the relief remains
    # seated on both raked spokes. Coordinates are physical millimetres.
    triangles = []
    for index in (4, 8):
        mesh = car.read(name, index)
        triangles.extend(mesh.v[mesh.f] * 18)
    pts = np.array(triangles)
    a, b, c = pts.transpose(1, 0, 2)
    cross = lambda x, y: x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]
    ab, ac = (b - a)[:, 1:], (c - a)[:, 1:]
    area = cross(ab, ac)

    def surface(z, y):
        diff = np.array([y, z]) - a[:, 1:]
        u, v = cross(diff, ac) / (area + 1e-14), cross(ab, diff) / (area + 1e-14)
        mask = (u >= 0) & (v >= 0) & (u + v <= 1)
        if not mask.any():
            raise ValueError(("outside switch pad", z, y))
        return (a[:, 0] + u * (b - a)[:, 0] + v * (c - a)[:, 0])[mask].min()

    # Each small part stays on the steering assembly during separation.
    parts = {}

    def piece(material, mesh):
        parts.setdefault(material, []).append(mesh)

    def stroke(points, radius, material):
        pts = np.asarray(points)
        v = sm.unit(np.gradient(pts, axis=0))
        n = sm.unit(np.cross(v, [1.0, 0.0, 0.0]))
        h = np.cross(v, n)
        t = np.linspace(0, 2 * np.pi, 8)[None, :, None]
        path = (pts[:, None, :] + radius * (n[:, None, :] * np.cos(t) + h[:, None, :] * np.sin(t))) / 18
        m = sm.grid(*path.transpose(2, 0, 1), up=False)
        if np.dot(m.n[0], n[0]) < 0:
            m.reverse()
        piece(material, m)

    # Legend strokes, seven-segment dimensions in mm.
    glyphs = dict(
        R="00 04 24 33 32 21 01/21 30",
        E="30 00 04 34/02 22",
        S="30 00 00/00 20 31 22 12 03 14 34",
        T="04 34/14 10",
        F="00 04 34/02 22",
        A="00 14 24 30/01 31",
        V="04 10 20 34",
    )
    for right in (False, True):
        # z offsets are positive to the driver's right.
        z0, y0 = (-275.0, 671.0) if right else (-493.0, 668.0)

        def mark(points, r=0.37, material=10, depth=0.4):
            path = []
            for x, y in points:
                z = z0 + x
                y += y0
                path.append([surface(z, y) - depth, y, z])
            stroke(path, r, material)

        def label(text, x, y):
            for j, char in enumerate(text):
                for path in glyphs[char].split("/"):
                    coords = [(x + (4.5 * j + int(a)) * 0.75, y + int(b) * 0.75) for a, b in path.split()]
                    mark(coords, 0.315)

        # Knurled thumb roller, tapered polished rings and moulded shoulders.
        z = np.array([-6.3, -5.7, -5.2, -4.65, -4.4, 4.4, 4.65, 5.2, 5.7, 6.3])[None, :]
        t = np.linspace(-np.pi / 2, np.pi / 2, 80)[:, None]
        x = surface(z0, y0)
        slope = (surface(z0, y0 + 2) - surface(z0, y0 - 2)) / 4
        knurl = (0.14 + 0.14 * np.cos(42 * t)) * (abs(z) < 4.5)
        radius = np.array([5, 6.1, 6.5, 6.5, 6.3, 6.3, 6.5, 6.5, 6.1, 5])[None, :] + knurl
        Y = radius * np.sin(t)
        X = x + Y * slope + 1.3 - radius * np.cos(t)
        wheel = sm.grid(X / 18, (Y + y0) / 18, (z + z0) / 18, up=False)
        if wheel.n[:, 0].mean() > 0:
            wheel.reverse()
        piece(1, wheel)
        for side in (-1, 1):
            stroke(np.c_[X[:, 2] - 0.12, Y[:, 2] + y0, np.full(len(t), z0 + 5.25 * side)], 0.5, 2)
        if right:
            for i in (-1, 1):
                mark([(12 * i, -2.8), (14 * i, 0), (12 * i, 2.8)], 0.45)
                mark([(-2.8, i * 18.3), (0, i * 19.8), (2.8, i * 18.3)], 0.4)
            # Direction pad, phone and voice keys.
            for y in [4.5, 15]:
                mark([(-41, y + 3), (-22, y - 1)], 0.44, 3)
            mark([(-39, 24), (-27, 18), (-23, 5), (-23, -2)], 0.36, 3)
            mark([(-36, 1), (-34, 3), (-30, 2), (-28, 0), (-29, -1), (-31, 0), (-34, 1), (-35, 0)])
            mark([(-35, 11), (-34, 13), (-33, 12), (-33, 10), (-34, 9), (-35, 11)])
            mark([(-31, 9), (-30, 11), (-31, 13)])
            mark([(-29, 8), (-27.5, 11), (-29, 14)])
            mark([(-16, 20), (-16, 23)])
        else:
            label("RES", -4.5, 17)
            label("SET", -4.5, -17)
            for x in (-13, 13):
                mark([(x + 3 * np.cos(t), 3 * np.sin(t)) for t in np.linspace(-0.5, 3.8, 12)], 0.43)
            mark([(13, 0), (16, 3)], 0.39)
            mark([(-16, 3), (-10, -2)])
            mark([(27, 5), (29, 5), (30, 8), (32, 8), (32, 5), (30, 5), (30, 4), (27, 4), (27, 5)])
            mark([(22, -2), (22, 18), (31, 25)], 0.49, 3)
    # The crossing flags have a thin bright border around the red insert.
    flag = car.read(name, 6)
    points = flag.v * 18
    order = np.argsort(np.arctan2(points[:, 1] - points[:, 1].mean(), points[:, 2] - points[:, 2].mean()))
    stroke(points[np.r_[order, order[0]]] - [0.29, 0, 0], 0.46, 2)

    def badge(dz, dy):
        return [449.17 + 0.325 * dy - 0.097 * dz - 0.52, 680 + dy, -384 + dz]

    stroke(
        [
            badge(*p)
            for p in (
                (7, 0),
                (9, 2),
                (10, 2),
                (10, 3),
                (12, 5),
                (12, 4),
                (15, 7),
                (15, 5),
                (12, 2),
                (12, 1),
                (10, -1),
                (10, 0),
                (7, -2),
                (7, 0),
            )
        ],
        0.36,
        2,
    )

    # A double row of real thread. Use the existing two airbag seam
    # centrelines so both loops also follow the depth of the leather.
    seam = car.read(name, 5)
    labels = seam.components()
    for start in [0, 5]:
        pts = seam.v[(labels >= start) & (labels < start + 5)] * 18
        center = pts.mean(axis=0)
        angle = np.arctan2(pts[:, 1] - center[1], pts[:, 2] - center[2]) % (np.pi * 2)
        # Average nearby corners of the old continuous piping.
        path = []
        for t in np.linspace(0, 2 * np.pi, 160, endpoint=False):
            delta = np.angle(np.exp(1j * (angle - t)))
            w = np.exp(-0.5 * (delta / 0.031) ** 2)
            path.append(np.average(pts, axis=0, weights=w))
        path = np.array(path)
        path[:, 0] -= 0.45
        for u, v in zip(path, np.roll(path, -1, axis=0)):
            stroke([0.88 * u + 0.12 * v, (u + v) / 2 - [0.11, 0, 0], 0.12 * u + 0.88 * v], 0.38, 84)
    # Cross-lace the leather grips at the inside radius. Each needle
    # position is on a triangle of the actual steering wheel leather.
    leather = car.read(name, 0)
    for side in (-1, 1):
        faces = leather.v[leather.f] * 18
        faces = faces[(faces[:, :, 2].mean(1) + 384) * side > 105]

        def grip_row(y):
            edges = np.concatenate((faces[:, :2], faces[:, 1:], faces[:, [2, 0]]))
            aa, bb = edges[:, 0], edges[:, 1]
            k = (aa[:, 1] < y) != (bb[:, 1] < y)
            section = aa[k] + (bb[k] - aa[k]) * ((y - aa[k, 1]) / (bb[k, 1] - aa[k, 1]))[:, None]
            centre = (section.max(0) + section.min(0)) / 2

            # Intersect a pair of radial rays with the cut.
            def needle(theta):
                ray = np.array([-np.cos(theta), 0, -side * np.sin(theta)])
                tangent = np.array([-ray[2], 0, ray[0]])
                # Contiguous endpoints are gathered directly per face.
                mask = (faces[:, :, 1].min(1) <= y) & (faces[:, :, 1].max(1) > y)
                f = faces[mask]
                g = np.roll(f, 1, 1)
                m = (f[:, :, 1] <= y) != (g[:, :, 1] <= y)
                f, g = f[m], g[m]
                u, v = (
                    (f + (g - f) * ((y - f[:, 1]) / (g[:, 1] - f[:, 1]))[:, None])
                    .reshape(-1, 2, 3)
                    .transpose(1, 0, 2)
                )
                t1, t2 = (u - centre) @ tangent, (v - centre) @ tangent
                keep = t1 * t2 <= 0
                t = t1[keep] / (t1[keep] - t2[keep] + 1e-8)
                depth = (u[keep] + t[:, None] * (v[keep] - u[keep]) - centre) @ ray
                return centre + ray * (depth.max() + 0.13)

            return needle(0.97), needle(1.17)

        for low, high in ((616, 635), (716, 791)):
            rows = [grip_row(y) for y in np.arange(low, high, 4.2)]
            for (p, q), (u, v) in zip(rows, rows[1:]):
                for i, j in [(p, v), (q, u)]:
                    stroke([i, (i + j) / 2 - [0.11, 0, side * 0.19], j], 0.30, 84)
    for material, meshes in parts.items():
        combined = sm.combine(*meshes)
        if material == 84 and seam.uv is not None:
            combined.uv = combined.v[:, 1:].copy()
        if material != 84:
            car.put(name, None, combined, material, colors=False)
            continue
        from scipy.spatial import cKDTree

        attrs = car.prims(name)[5]["attributes"]
        contact = attrs.pop("_CONTACT")
        car.put(name, 5, combined, material, colors=False)
        new = car.read(name, 5)
        attrs["_CONTACT"] = contact
        acc = car.g["accessors"][contact]
        old = np.frombuffer(car.blobs[acc["bufferView"]], dtype="<f4")
        acc["count"] = len(new.v)
        index = cKDTree(seam.v).query(new.v)[1]
        car.blobs[acc["bufferView"]] = old[index].tobytes()


def pillar_trim():
    """Soft-lined A-pillars between the door run and windscreen seal."""
    from scipy.interpolate import PchipInterpolator

    # From the jamb and windscreen stations. The upper end tucks into
    # the fixed header so lifting the central roof leaves the trim in place.
    sections = np.array(
        [
            # height, rear x, outer half-width, front x, inner half-width
            [797, 750, 803, 986, 755],
            [830, 761, 798, 936, 749],
            [865, 749, 776, 856, 732],
            [900, 699, 751, 799, 717],
            [935, 637, 735, 741, 702],
            [970, 572, 716, 681, 688],
            [1005, 503, 696, 621, 671],
            [1040, 427, 671, 552, 651],
            [1075, 350, 644, 485, 627],
            [1110, 269, 615, 410, 594],
            [1135, 251, 585, 370, 558],
            [1147, 247, 566, 352, 530],
        ]
    )
    height = np.linspace(797, 1147, 54)[:, None]
    x0, z0, x1, z1 = PchipInterpolator(sections[:, 0], sections[:, 1:], axis=0)(height).transpose(2, 0, 1)
    # Rolled edge, recessed seam, padded interior, narrow rubber lip.
    cross = np.array(
        [
            [0, 0, 0.39],
            [0.01, 8, 0.35],
            [0.028, 14, 0.30],
            [0.05, 14, 0.34],
            [0.066, 11, 0.24],
            [0.086, 13, 0.4],
            [0.10, 18, 0.61],
            [0.145, 21, 0.78],
            [0.22, 23, 0.85],
            [0.42, 25, 0.89],
            [0.67, 25, 0.91],
            [0.82, 24, 0.92],
            [0.90, 22, 0.86],
            [0.94, 19, 0.73],
            [0.963, 15, 0.53],
            [0.97, 12, 0.43],
            [0.99, 10, 0.37],
            [1, 6, 0.35],
            [1, 2, 0.26],
        ]
    )
    u, d, light = cross.T
    sides = []
    for side in (-1, 1):
        m = sm.grid(
            (x0 + u * (x1 - x0) - 0.25 * d) / 18,
            height / 18,
            side * (z0 + u * (z1 - z0) - d) / 18,
            shade=light,
            up=False,
        )
        if side * m.n[:, 2].mean() > 0:
            m.reverse()
        sides.append(m)
    car.put("ZR1X_Body_Windshield_Seal", None, sm.combine(*sides), 85)


if __name__ == "__main__":
    source = Path(sys.argv[1])
    sm, car = load_model(
        source, sys.argv[3] if len(sys.argv) > 3 else source.with_name("exterior-source.zip")
    )
    surface_maps()
    for code in ("FL", "FR", "RL", "RR"):
        rotor(code)
        wheel(code)
    # Keep specular relief on the dark paint and graphite caliper.
    flash = car.materials[19]
    flash["pbrMetallicRoughness"].update(
        baseColorFactor=[0.013, 0.014, 0.017, 1], metallicFactor=0.36, roughnessFactor=0.275
    )
    flash["extensions"]["KHR_materials_clearcoat"].update(clearcoatFactor=0.49, clearcoatRoughnessFactor=0.12)
    car.materials[67]["pbrMetallicRoughness"].update(
        baseColorFactor=[0.032, 0.034, 0.037, 1], metallicFactor=0.32, roughnessFactor=0.36
    )
    car.materials[63]["pbrMetallicRoughness"].update(
        baseColorFactor=[0.034, 0.035, 0.038, 1], roughnessFactor=0.57
    )
    controls()
    pillar_trim()
    car.materials[0]["pbrMetallicRoughness"].update(
        baseColorFactor=[0.013, 0.014, 0.016, 1], roughnessFactor=0.48
    )
    car.materials[67]["pbrMetallicRoughness"].update(baseColorFactor=[0.058, 0.061, 0.064, 1])
    car.save(sys.argv[2])
