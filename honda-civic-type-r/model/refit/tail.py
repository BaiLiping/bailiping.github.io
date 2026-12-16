"""Refine the FK8 rear shut lines, optics and bumper in full-size millimetres.

The lamp partitions and lower bumper follow Honda's 2020 GT rear and rear
three-quarter studio photos. The US turntable supplies the closed panel
positions. Hidden returns, moulding depths and lens relief are estimates.
"""
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator, LinearNDInterpolator
from detail import add_part
from scipy.ndimage import gaussian_filter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from rear import _ease, _unit, _deform


def _skin(p):
    """Project a trim profile onto the original outward-facing panel."""
    ok = p.n[:, 0] < -0.28
    return LinearNDInterpolator(p.v[ok, 1:], p.v[ok, 0])


def _trace(points, count=72):
    points = np.asarray(points, float)
    length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    return CubicSpline(length, points)(np.linspace(0, length[-1], count))


def _grid(car, anchor, name, mat, xyz, outward, light=None):
    """Join profile rows into a strip. Keep the two sides outward wound."""
    height, width = xyz.shape[:2]
    a = np.arange(height * width).reshape(height, width)[:-1, :-1].ravel()
    f = np.vstack((np.c_[a, a + width, a + 1], np.c_[a + 1, a + width, a + width + 1]))
    normal = np.cross(*np.gradient(xyz, axis=(0, 1)))
    if np.sum(normal @ np.asarray(outward)) < 0:
        f, normal = f[:, ::-1], -normal
    vertices = xyz.reshape(-1, 3)
    colors = None
    if light is not None:
        albedo = np.broadcast_to(light, (height, width))
        colors = np.repeat(np.rint(albedo.ravel() * 255).astype('u1')[:, None], 3, 1)
    return add_part(
        car, anchor, 'Civic_' + name, mat, vertices, _unit(normal.reshape(-1, 3)), f, colors=colors
    )


def _sill(car):
    # The last opening refit extended both sill sheets through the silver
    # reflector and out through the lens. Fold the jamb inside the housing,
    # including the triangular return running from the sill to its sidewall.
    for p in car:
        if p.name != 'Civic_Hatch_Sill_Return' or 'Blue_' not in p.mat:
            continue

        def fold(v):
            x, y, z = v.T
            edge = _ease(abs(z), 548, 660) * _ease(y, 705, 798)
            pull = _ease(-x, 1862, 1982)
            return np.c_[x + edge * pull * 40, y, z - np.sign(z) * edge * (28 + 26 * pull)]

        _deform(p, fold)


def _lamps(car, by):
    # Two narrow raised guides and a stippled reflector share a recessed
    # ruby carrier. The original black gaps broke both guides into segments.
    # Columns are y,z at the outer and inner edge of the C-shaped return.
    outer = [
        [1014, 677, 978, 664],
        [1001, 700, 968, 685],
        [991, 720, 958, 702],
        [978, 744, 948, 715],
        [964, 765, 936, 726],
        [951, 779, 927, 731],
        [937, 784, 914, 732],
        [906, 785, 893, 730],
        [876, 784, 871, 727],
        [850, 781, 855, 719],
        [829, 773, 844, 707],
        [815, 760, 833, 690],
        [804, 744, 824, 670],
        [795, 722, 818, 649],
        [788, 701, 813, 633],
        [781, 678, 807, 616],
        [776, 655, 803, 606],
    ]
    inner = [
        [1028, 561, 1065, 565],
        [1017, 597, 1053, 600],
        [1003, 630, 1040, 633],
        [993, 654, 1027, 661],
    ]
    ruby = 'Mat_FK8_Ruby_Optical_Ribs.001'
    for m in car.doc['materials']:
        if m['name'] == ruby:
            m['pbrMetallicRoughness'].update(
                baseColorFactor=[0.87, 0.009, 0.017, 1.0], metallicFactor=0.11, roughnessFactor=0.22
            )
            m.update(emissiveFactor=[0.038, 0.0003, 0.0006])
    lens = _skin(by['Taillamp_Lens_R'])
    tip = _skin(by['Hatch_Taillamp_R'])
    for sd, sign in [('L', -1), ('R', 1)]:

        def guide(parent, surface, stations, label, rows):
            sy, sz, ey, ez = _trace(stations, rows).T
            u = np.linspace(0, 1, 31)
            y = sy[:, None] * (1 - u) + ey[:, None] * u
            z = sz[:, None] * (1 - u) + ez[:, None] * u
            ridge = np.exp(-(((u - 0.24) / 0.095) ** 2)) + np.exp(-(((u - 0.76) / 0.095) ** 2))
            lip = np.maximum(0, (abs(u - 0.5) - 0.43) / 0.07) ** 2
            # Recessed serrations between the two polished light guides.
            stripe = np.sin(np.arange(rows) * np.pi / 2)[:, None]
            flute = np.exp(-(((u - 0.5) / 0.14) ** 4))
            depth = 2.85 - 1.3 * ridge + 4.4 * lip + 0.46 * stripe * flute
            shadow = 0.66 + 0.33 * ridge - 0.38 * lip + 0.135 * flute * stripe
            # Only the raised double bead reaches the joining edge.
            # Taper the rebate into the black housing at the parting plane.
            # Fair out the lens edge rolls before adding the optic relief.
            x = gaussian_filter(surface(y, z), sigma=0.82, mode='nearest') + depth
            x[0] += 0.35 * lip
            x[-1] += 0.35 * lip
            _grid(
                car,
                parent,
                label + sd,
                ruby,
                np.stack((x, y, sign * z), -1),
                [-1, 0, sign * 0.42],
                shadow,
            )

        lens_part = by['Taillamp_Lens_' + sd]
        guide(lens_part, lens, outer, 'Taillamp_Prisms_', 173)
        guide(by['Hatch_Taillamp_' + sd], tip, inner, 'Hatch_Taillamp_Prisms_', 53)

        # The short, vertically fluted silver edge along the inner wall of the
        # reversing light follows the subdivision visible in the rear still.
        h = np.linspace(0, 1, 52)[:, None]
        u = np.linspace(0, 1, 29)
        y = 808 + 154 * h + u * (7 - 13 * h)
        z = np.interp(y, [800, 840, 890, 920, 960, 980], [584, 602, 625, 637, 652, 658]) + 13 + 13 * u
        x = lens(y, z) + 2.5 - 0.72 * np.cos(u * 10 * np.pi) + 0.27 * np.cos(h * 18 * np.pi)
        _grid(
            car,
            lens_part,
            'Taillamp_Prismatic_Rim_' + sd,
            by['Taillamp_Chrome_' + sd].mat,
            np.stack((x, y, sign * z), -1),
            [-1, 0, sign * 0.5],
        )

        # With the sill returned to the jamb, the 3–5 mm shut line at
        # the inboard edge of the housing needs its own recessed seal.
        # Keep that seal fixed to the quarter when the hatch opens.
        section = [
            [-2068, 748, 558],
            [-2050, 790, 582],
            [-2020, 834, 601],
            [-1984, 880, 621],
            [-1969, 900, 628],
            [-1946, 930, 640],
            [-1930, 962, 652],
            [-1924, 980, 656],
            [-1919, 997, 664],
            [-1913, 1010, 670],
            [-1843, 1021, 684],
            [-1747, 1030, 689],
        ]
        seam = _trace(section, 100)
        offset = np.array([[25, -17], [16, -12], [8, -7], [5, -3], [4, 2], [6, 6], [12, 8], [19, 10]])
        xyz = seam[:, None, :] + np.c_[offset[:, 0], np.zeros(len(offset)), offset[:, 1]]
        xyz[:, :, 2] *= sign
        _grid(
            car,
            lens_part,
            'Taillamp_Quarter_Seal_Return_' + sd,
            'Mat_Black_Duct.003',
            xyz,
            [-1, 0, sign * 0.55],
        )
        edge = _trace(
            [
                [-1954, 781, 708],
                [-1927, 785, 738],
                [-1890, 789, 771],
                [-1867, 794, 792],
                [-1834, 803, 815],
                [-1810, 808, 828],
            ],
            52,
        )
        xyz = edge[:, None] + np.array([[8, -16, -6], [5, -8, -3], [4, 0, -2], [6, 9, -4], [9, 17, -8]])
        xyz[:, :, 2] *= sign
        _grid(
            car, lens_part, 'Taillamp_Quarter_Seal_Base_' + sd, 'Mat_Black_Duct.003', xyz, [-0.6, 0, sign]
        )

        # Move the pedestal flush with the upper lamp frame.
        p = by['Rear_Wing_Pylon_' + sd]
        p.v[:, 1] -= 6 * _ease(p.v[:, 1], 1110, 1042)


def _occlude(car, part, scale):
    """Preserve baked AO and retain short contact shadows under overhangs."""
    import DracoPy
    from fk8 import DRACO

    buffer = part.prim['extensions'][DRACO]
    data = DracoPy.decode(bytes(car.blobs[buffer['bufferView']]))
    attribute = buffer['attributes']['COLOR_0']
    colors = next(a['data'] for a in data.attributes if a['unique_id'] == attribute)
    part.colors = np.rint(colors * scale[:, None]).clip(0, 255).astype('u1')


def _lower_hatch(car, by):
    panel = by['Hatch_Panel']
    # The bottom hem coincided with the bumper across nearly its full width.
    # Lift the roll and back the gap with a continuous seal on the moving part.
    edge = PchipInterpolator(
        [0, 160, 310, 350, 390, 410, 430, 450, 470, 480, 490, 500, 510, 520, 530, 540, 550, 560],
        [
            620,
            620.7,
            619.6,
            619.3,
            620.7,
            622.7,
            625.5,
            629.7,
            636.6,
            641.6,
            649.4,
            659.4,
            671.4,
            685.3,
            700.4,
            715.3,
            731.0,
            751.5,
        ],
    )
    x_at = PchipInterpolator(
        [0, 140, 230, 300, 360, 410, 440, 470, 495, 525, 550, 560],
        [-2139, -2138, -2134, -2128, -2121, -2111, -2104, -2097, -2091, -2089, -2085, -2079],
    )

    def lift(v):
        x, y, z = v.T
        a = np.minimum(abs(z), 560)
        gap = _ease(y - edge(a), 29, 1) * _ease(abs(z), 554, 443)
        return np.c_[x, y + 5.25 * gap, z]

    _deform(panel, lift)
    # The upper brow casts a narrow shadow on the recessed plate panel.
    x, y, z = panel.v.T
    limit = 868 - 74 * _ease(abs(z), 260, 455)
    recessed = _ease(y - limit, -44, -10) * _ease(y - limit, 4, -3)
    _occlude(car, panel, 1 - 0.53 * recessed * _ease(abs(z), 438, 336))
    z = np.linspace(-556, 556, 251)[:, None]
    a = abs(z)
    y = edge(a)
    x = x_at(a)
    rise = 5.25 * _ease(a, 554, 443)
    depth = np.array([14, 8, 3, 2, 3, 5, 12])
    dy = np.array([-10, -5, -2, 0, 1, 3, 5])
    weight = np.array([0.0, 0, 0, 0.0, 0.3, 0.8, 1.0])
    xyz = np.stack(np.broadcast_arrays(x + depth, y + dy + rise * weight, z), -1)
    _grid(car, panel, 'Hatch_Seal_Lower', 'Mat_Black_Duct.002', xyz, [-1, 0, 0])

    # The lower glass had detached corners and a band of exposed filler.
    # Carry a continuous black ceramic edge from the panel to the glazing.
    # Match the lower pane to the curvature of the blue hatch instead
    # of letting it run through the corners of the painted flange.
    section = np.array(
        [
            [0, -2125, 968, -2101],
            [110, -2125, 968, -2101],
            [200, -2120, 968, -2101],
            [275, -2113, 968, -2101],
            [340, -2101, 968, -2101],
            [390, -2089, 968, -2099],
            [420, -2078, 970, -2098],
            [436, -2072, 974, -2096],
            [449, -2065, 980, -2090],
            [459, -2057, 988, -2082],
            [471, -2046, 999, -2070],
            [482, -2034, 1013, -2047],
            [490, -2026, 1017, -2024],
        ]
    )
    bed = PchipInterpolator(section[:, 0], section[:, 1:])

    def set_pane(v):
        x, y, z = v.T
        hem, base, old = bed(np.minimum(abs(z), 490)).T
        w = _ease(y - base, 58.0, 2.0)
        return np.c_[x + (hem - old + 6) * w, y, z]

    _deform(by['Hatch_Lower_Glass'], set_pane)
    # The old bond sheet cut through the outer moulding near both elbows.
    bond = by['Hatch_Glass_Bond']
    bond.v[:, 0] += 10 * _ease(abs(bond.v[:, 2]), 340, 434) * _ease(abs(bond.v[:, 2]), 525, 465)
    z = np.linspace(-490, 490, 211)[:, None]
    x, y, _ = [s[:, None] for s in bed(abs(z[:, 0])).T]
    dx = np.array([3, -1, -1.5, 0, 3, 5, 9, 15, 20])
    dy = np.array([-4, -1, 1, 3, 5, 6, 6.8, 7.5, 6])
    xyz = np.stack(np.broadcast_arrays(x + dx, y + dy, z), -1)
    _grid(car, panel, 'Hatch_Glass_Lower_Bond', 'Mat_Gloss_Black_Trim.003', xyz, [-1, 1, 0])

    # Give the TYPE script the same bright finish as CIVIC.
    p = by['Badge_Rear_TypeR']
    p.prim['material'] = by['Badge_Rear_Civic'].prim['material']


def _roof(car, by):
    # Both rear roof gutters ended up to 28 mm short of the quarter-panel
    # return. Extend the roof hem into the return and retain the moving
    # hatch frame on its original pivot. Preserve the crown and front span.
    overlap = PchipInterpolator(
        [1095, 1100, 1110, 1128, 1140, 1150, 1160, 1170, 1180, 1190, 1206],
        [0, 5.5, 6, 6.5, 10, 15, 20, 25, 30, 33, 32],
    )

    def extend(v):
        x, y, z = v.T
        width = overlap(np.clip(-x, 1095, 1206)) * _ease(abs(z), 440, 535)
        return np.c_[x, y - 0.046 * width, z + np.sign(z) * width]

    _deform(by['Body_Shell_Roof'], extend)
    for side, sign in [('L', -1), ('R', 1)]:

        def pillar(v):
            x, y, z = v.T
            w = _ease(-x, 1060, 1100)
            return np.c_[x - 9 * w, y - 1.6 * w, z]

        _deform(by['Body_Shell_Pillars_' + side], pillar)

        def hinge(v):
            x, y, z = v.T
            w = _ease(x, -1290, -1210)
            a = (abs(z) - 568) / 23.0
            return np.c_[x, y - 14 * np.exp(-a * a) * w, z]

        _deform(by['Hatch_Side_Frame_' + side], hinge)
        # Rolled metal on the old quarter-panel returns had inward
        # normals on the exposed upper lip, leaving a grey stripe.
        q = by['Body_Shell_RearQuarter_' + side]
        x, y, z = q.v.T
        w = _ease(x, -1230, -1208) * _ease(y, 1294, 1310) * _ease(-sign * q.n[:, 2], -0.16, 0.19)
        n = _unit(
            np.c_[-0.17 - 0.10 * _ease(-x, 1185, 1208), np.ones(len(x)), sign * np.full(len(x), 0.13)]
        )
        q.n = _unit(q.n + (n - q.n) * w[:, None])

        # Recessed gutter under the two bend lines, visible when lifted.
        row = _trace(
            [
                [-1080, 1325, 533],
                [-1130, 1319, 540],
                [-1170, 1314, 558],
                [-1205, 1306, 574],
                [-1220, 1298, 586],
                [-1240, 1279, 598],
                [-1280, 1251, 614],
                [-1330, 1225, 625],
            ],
            72,
        )
        across = np.array([-26, -21, -16, -12, 0, 8, 15])
        drop = np.array([-17, -9, -4, 0, 0, -6, -18])
        xyz = row[:, None] + np.stack((np.zeros_like(drop), drop, across), -1)
        xyz[:, :, 2] *= sign
        _grid(
            car,
            by['Body_Shell_Roof'],
            'Hatch_Jamb_Roof_' + side,
            'Mat_Black_Duct.002',
            xyz,
            [0, 1, sign * 0.5],
        )

    # The upper glazing used to pierce both small roof deflectors.
    def glazing(v):
        x, y, z = v.T
        w = _ease(x, -1450, -1355) * _ease(abs(z), 80, 304) * _ease(abs(z), 507, 390)
        return np.c_[x, y - 6.5 * w, z]

    _deform(by['Glass_Hatch'], glazing)


def _islands(p):
    vertices, ids = np.unique(p.v, axis=0, return_inverse=True)
    a, b, c = ids.ravel()[p.f].T
    edges = np.r_[a, b, c]
    graph = coo_matrix(
        (np.ones(len(edges)), (edges, np.r_[b, c, a])), shape=(len(vertices), len(vertices))
    )
    _, comp = connected_components(graph, directed=False)
    return comp[ids.ravel()]


def _vents(by):
    for sd, sign in [('L', -1), ('R', 1)]:
        p = by['Rear_Bumper_Vent_Frame_' + sd]
        # Split on geometric connectivity so the bevel and all split
        # normals travel with their own frame, lip or vertical return.
        comp = _islands(p)
        slot = comp == comp[np.argmax(abs(p.v[:, 2]))]
        deck = (comp != comp[np.argmax(p.v[:, 1])]) & ~slot

        # In the press photos, the lower lip reflects a cool highlight.
        # Roll its upper edge into the opening and seat its sides.
        def lip(v):
            x, y, z = v.T
            # Pitch the face up as one plane, without a diagonal crease
            # through the large central polygons.
            return np.c_[x + deck * ((y - 472) * 0.57 - 2), y, z]

        _deform(p, lip)
        # Keep the bevel distinct from the planar, swept centre face.
        front = deck & (p.n[:, 0] < -0.55) & (p.n[:, 1] > 0.07) & (p.n[:, 1] < 0.84)
        p.n[front] = _unit(np.array([-0.84, 0.54, sign * 0.40]))
        # Taper the vertical slit at both ends. Sink the square cut ends
        # into the painted pocket instead of leaving them suspended.
        x, y, z = p.v[slot].T
        end = _ease(y, 466, 434) + _ease(-x, 1953, 2004)
        p.v[slot, 2] -= sign * 5 * end

        def blade(v):
            x, y, z = v.T
            tip = _ease(y, 555, 648)
            a = abs(z)
            return np.c_[x + 8 * tip, y - 4 * tip, z + sign * (tip * (707 - a) * 0.54 + 3 * tip)]

        _deform(by['Rear_Bumper_Vent_Blade_' + sd], blade)
        # Small prismatic facets in the vertical reflector.
        reflector = by['Rear_Bumper_Vent_Reflector_' + sd]
        a = reflector.v[:, 1]
        reflector.n = _unit(reflector.n + np.outer(0.15 * np.sin(a * 2 * np.pi / 6.0), [0, 1, 0]))


def _bumper(car, by):
    # The tips at both ends of the top bumper return protruded over the
    # lamp by up to 18 mm. Fit the rolled ends below the lamp edge.
    def roll(v):
        x, y, z = v.T
        limit = np.interp(
            x, [-1905, -1880, -1860, -1840, -1820, -1805], [782, 793, 806, 820, 830, 834]
        ) + 0.46 * (810 - y)
        w = _ease(x, -1910, -1889) * _ease(x, -1804, -1821) * _ease(y, 780, 797)
        inset = np.maximum(0, abs(z) - limit) * 0.84 * w
        return np.c_[x, y - 0.35 * inset, z - np.sign(z) * inset]

    bumper = by['Rear_Bumper']
    _deform(bumper, roll)
    x, y, z = bumper.v.T
    a = abs(z)
    # Short ambient falloff under the two black extractor pockets.
    front = _ease(a, 435, 551) * _ease(a, 889, 764) * _ease(-x, 1900, 2010)
    fade = _ease(y, 344, 415) * _ease(y, 476, 425)
    _occlude(car, bumper, 1 - 0.54 * front * fade)


def _trim(car, by):
    # Set the inner frit and top return together under the upper glass.
    # This covers the two exposed tabs when the hatch is lifted.
    glass = by['Glass_Hatch']
    ok = glass.n[:, 1] > 0.1
    skin = LinearNDInterpolator(glass.v[ok][:, [0, 2]], glass.v[ok, 1])
    # Keep both longitudinal runners but replace the three disjoint
    # upstream patches with a single curved ceramic border.
    frit = by['Hatch_Glass_Frit']
    islands = _islands(frit)
    keep = np.isin(islands, np.unique(islands[frit.v[:, 0] < -1700]))
    f = frit.f[keep[frit.f].all(1)]
    frit.f = (np.cumsum(keep) - 1)[f]
    frit.v, frit.n = frit.v[keep], frit.n[keep]
    z = np.linspace(-558, 558, 151)[:, None]
    u = np.linspace(0, 1, 13)
    x = -1310 - u * (111 + 134 * (abs(z) / 558) ** 6)
    grid_z = np.broadcast_to(z, x.shape)
    # Begin on the inner header trim, then curve up to the pane.
    top = skin(np.minimum(x, -1350), np.clip(grid_z, -547, 547))
    y = top - 4 - 31 * _ease(x, -1350, -1310)
    _grid(
        car,
        glass,
        'Hatch_Trim_Glass_Header',
        'Mat_Black_Duct.002',
        np.stack((x, y, grid_z), -1),
        [0, -1, 0],
    )

    for side, sign in [('L', -1), ('R', 1)]:
        # Join the lower spoiler to the inner lamps. The old blade ended
        # 80 mm before each lamp leaving bare openings on the top surface.
        section = np.array(
            [
                [455, -1918, 1081, -2067, 1089],
                [466, -1914, 1084, -2065, 1090],
                [476, -1912, 1085, -2062, 1092],
                [490, -1911, 1084, -2058, 1093],
                [505, -1910, 1083, -2053, 1092],
                [525, -1908, 1081, -2046, 1090],
                [544, -1907, 1079, -2038, 1087],
                [551, -1906, 1076, -2030, 1083],
                [554, -1904, 1074, -2021, 1077],
                [554.5, -1903, 1063, -2007, 1057],
            ]
        )
        z0, fore, high, aft, low = _trace(section, 52).T
        u = np.linspace(0, 1, 29)
        x = fore[:, None] * (1 - u) + aft[:, None] * u
        y = high[:, None] * (1 - u) + low[:, None] * u + 2.6 * np.sin(np.pi * u)
        z = np.broadcast_to(sign * z0[:, None], x.shape)
        _grid(
            car,
            by['Hatch_Bar'],
            'Hatch_Crossbar_Cap_' + side,
            'Mat_Gloss_Black_Trim.003',
            np.stack((x, y, z), -1),
            [0, 1, sign * 0.3],
        )
        # Each ball seat must follow its own assembly while the rod pivots.
        # Turn a stepped socket from the ball centre to the flange underside.
        for anchor, part, flange, label in [
            (
                'Body_Shell_Cargo_Jamb',
                'Body_Shell_Lift_Support_',
                [-1370.0, 1174.0, sign * 566.0],
                'Body_Shell_Lift_Support_Socket_',
            ),
            (
                'Hatch_Side_Frame_' + side,
                'Hatch_Lift_Rod_',
                [-1740.0, 1122.0, sign * 617.0],
                'Hatch_Lift_Rod_Socket_',
            ),
        ]:
            center = by[part + side].origin
            d = flange - center
            axis = _unit(d)
            e1 = _unit(np.cross(axis, [1, 0, 0]))
            e2 = np.cross(axis, e1)
            t = np.linspace(0, 2 * np.pi, 25)
            radial = np.outer(np.cos(t), e1) + np.outer(np.sin(t), e2)
            profile = np.array(
                [
                    [-13, 0.55],
                    [-12, 5],
                    [-10, 10],
                    [-5, 13],
                    [0, 14],
                    [6, 13],
                    [11, 9],
                    [13, 7],
                    [17, 7],
                    [18, 10],
                    [21, 10],
                    [23, 7],
                ]
            )
            z0 = np.linalg.norm(d)
            profile = np.vstack((profile, [[z0 - 3, 9], [z0 - 2, 14], [z0, 15], [z0 + 3, 13]]))
            xyz = center + profile[:, 0, None, None] * axis + profile[:, 1, None, None] * radial
            _grid(car, by[anchor], label + side, 'Mat_Aero_Matte_Black', xyz, -axis)


def apply(car):
    by = {p.name.removeprefix('Civic_'): p for p in car}
    _roof(car, by)
    _vents(by)
    _bumper(car, by)
    _sill(car)
    _lamps(car, by)
    _lower_hatch(car, by)
    _trim(car, by)
