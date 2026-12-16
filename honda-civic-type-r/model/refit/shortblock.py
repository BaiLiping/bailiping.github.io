"""Model the FK8 rotating assembly, liners and lower castings in world mm.

American Honda's May 2020 Type R specifications list 86.0 mm bore and
85.9 mm stroke. Retain the original 94 mm cylinder pitch and 145 mm rods.
The pin diameters, clearances, internal castings and ring profiles are
illustrative. This model is for showing motion, not manufacturing.
"""
import numpy as np
from manifold3d import CrossSection, Manifold as M, OpType
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from mechanics import shift_pivot, origin

X, Y = 1440.0, 415.0
BORE, THROW, ROD = 43.0, 42.95, 145.0
STATIONS = (351, 257, 163, 69)
MAINS = (22, 116, 210, 304, 398)
CAST = 'Mat_Engine_Cast_Aluminum'
MILL = 'Mat_Engine_Machined_Aluminum'
STEEL = 'Mat_Engine_Forged_Steel'
BRONZE = 'Mat_Engine_Copper_Bronze'
CHROME = 'Mat_Mirror_Chrome'
JOURNAL = 'Mat_Gear_Machined_Steel'


def union(*items):
    return M.batch_boolean(items, OpType.Add)


def box(center, dims):
    return M.cube(dims, center=True).translate(center)


def cyl(center, radius, length, axis='z', n=64):
    rotation = {'z': (0, 0, 0), 'y': (-90, 0, 0), 'x': (0, 90, 0)}
    return M.cylinder(length, radius, quality=n, center=True).rotate(rotation[axis]).translate(center)


def turn(profile, n=96, vertical=False, sweep=360):
    """Turn a radial/axial profile around crank or bore centerline."""
    p = np.asarray(profile, float)
    if np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]) < 0:
        p = p[::-1]
    result = M.revolve(CrossSection(np.ascontiguousarray(p)), n, sweep)
    return result.rotate((-90, 0, 0)) if vertical else result


def tube(center, ri, ro, length, axis='z', n=72):
    return cyl(center, ro, length, axis, n) - cyl(center, ri, length + 2, axis, n)


def geometry(solid):
    assert not solid.is_empty() and solid.volume() > 0, str(solid.status())
    mesh = solid.calculate_normals(34.0).to_mesh64()
    return (
        mesh.vert_properties[:, :3].copy(),
        mesh.vert_properties[:, 3:6].copy(),
        mesh.tri_verts.astype(np.int32),
    )


def replace(p, solids, retain=None):
    arrays = [geometry(s) for s in solids]
    if retain is not None:
        arrays.append(retain)
    v, n, f = zip(*arrays)
    p.v, p.n = np.vstack(v), np.vstack(n)
    p.f = np.vstack(
        [faces + offset for faces, offset in zip(f, np.cumsum([0] + [len(q) for q in v]))]
    ).astype(np.int32)
    assert np.min(np.linalg.norm(p.n, axis=1)) > 0.99, p.name
    # The castings have no picture maps. Keep local procedural grain coordinates.
    p.uv = (p.v[:, :2] + p.v[:, 2:] * np.array([0.36, 0.63])) / 1000


def piston():
    """Wrist-pin coordinates. Genuine groove floors, dish and skirt cutouts."""
    # The underside recess clears the full arc of the rod's small end.
    land = [
        (0, 20.0),
        (18.2, 20.0),
        (20.5, 17),
        (25, 13.8),
        (39.2, 13.8),
        (42.5, 14.4),
        (42.68, 15.2),
        (42.68, 16.3),
        (40.1, 16.3),
        (40.1, 19.5),
        (42.68, 19.5),
        (42.68, 22.0),
        (40.1, 22.0),
        (40.1, 23.65),
        (42.68, 23.65),
        (42.68, 26.8),
        (40.1, 26.8),
        (40.1, 28.28),
        (42.6, 28.28),
        (42.6, 32.2),
        (41.85, 33.0),
        (33.5, 33.0),
        (29.7, 32.7),
        (27.5, 31.0),
        (26.2, 30.1),
        (22, 29.3),
        (12, 29.0),
        (0, 29.0),
    ]
    alloy = turn(land, 128, True)
    # Four shallow deflector pockets open onto the dished crown.
    for sign in (-1, 1):
        for side in (-1, 1):
            cutter = cyl((sign * 17, 34.3, side * 18), 12.8, 7.6, 'y', 40)
            alloy = alloy - cutter
    # Curved slipper skirts. The ±X thrust faces carry the load, with windows
    # at both ends of the pin. The cast-in ribs stop short of the pin bore.
    skirt = turn(
        [
            (37.3, -20.3),
            (37.9, -21.5),
            (41.2, -21.5),
            (42.25, -20.8),
            (42.61, -18),
            (42.78, -3.0),
            (42.71, 10.5),
            (42.5, 15),
            (37.3, 15),
        ],
        128,
        True,
    )
    skirt = skirt ^ box((0, -2, 0), (90, 42, 52))
    webs = [alloy, skirt]
    for side in (-1, 1):
        webs.append(cyl((0, 0, 21.5 * side), 16.1, 20))
        webs.append(box((0, 12, 21.5 * side), (26, 16, 19.6)))
        for sign in (-1, 1):
            webs.append(
                M.batch_hull(
                    [box((13 * sign, 1, 18 * side), (5, 18, 4)), box((34 * sign, 1, 17 * side), (4, 30, 4))]
                )
            )
    alloy = union(*webs) - cyl((0, 0, 0), 10.65, 78, n=80)

    # Stagger the ring end gaps. The two thin rails straddle the oil scraper.
    def ring(bottom, top, phase, ro=42.925):
        return turn(
            [
                (40.28, bottom),
                (ro - 0.12, bottom),
                (ro, bottom + 0.10),
                (ro, top - 0.10),
                (ro - 0.12, top),
                (40.28, top),
            ],
            128,
            True,
            359.05,
        ).rotate((0, phase, 0))

    steel = [ring(22.09, 23.56, 147), ring(17.31, 18.55, 277, 42.22)]
    chrome = [ring(26.89, 28.19, 24), ring(16.4, 17.26, 199), ring(18.64, 19.4, 345)]
    # A single hollow wrist pin runs through the two separate bosses and bush.
    chrome.append(turn([(6.5, -33), (10.1, -33), (10.5, -32.6), (10.5, 32.6), (10.1, 33), (6.5, 33)], 80))
    return {MILL: [alloy], STEEL: steel, CHROME: chrome}


def rod():
    """A drilled big end with a detachable cap, a tapered beam and bronze shells."""
    low = (0, -ROD, 0)
    body = [cyl(low, 30.8, 23), cyl((0, 0, 0), 15.5, 20.6)]
    for sign in (-1, 1):
        # Tapered flanges surround the recessed web. No rectangular strap
        # bridges either bearing bore.
        pads = [
            (sign * x, y, width, depth)
            for x, y, width, depth in [
                (8.5, -10, 5.6, 16.8),
                (7.7, -38, 4.6, 15.2),
                (8.3, -87, 5.7, 16.5),
                (12.5, -113, 6.1, 19.4),
                (16.4, -123, 6.7, 20.8),
            ]
        ]
        for a, b in zip(pads, pads[1:]):
            body.append(M.batch_hull([box((x, y, 0), (w, 2.4, d)) for x, y, w, d in (a, b)]))
        body.append(box((sign * 29.25, -ROD, 0), (12.8, 24, 16)))
    body.append(M.batch_hull([box((0, -9, 0), (17.4, 6, 6)), box((0, -112, 0), (25.8, 5, 7))]))
    body.append(M.batch_hull([box((0, -117, 0), (27, 11, 7)), box((0, -125, 0), (40, 3, 14))]))
    body = union(*body) - cyl(low, 24.3, 32, n=96) - cyl((0, 0, 0), 11.85, 30, n=80)
    # Separating line between the cap and rod. Bearing shells remain in place.
    body = body - box(low, (80, 0.22, 29))
    fasteners = []
    for sign in (-1, 1):
        x = sign * 30
        body = body - cyl((x, -ROD, 0), 3.7, 36, 'y', 24)
        fasteners += [
            cyl((x, -ROD, 0), 3.48, 25, 'y', 20),
            cyl((x, -ROD - 13, 0), 5.45, 1.9, 'y', 32),
            cyl((x, -ROD - 15.7, 0), 5.15, 3.8, 'y', 6),
        ]
    bronze = [tube(low, 22.615, 24.26, 22.8, n=96), tube((0, 0, 0), 10.60, 11.80, 20.35, n=80)]
    return {STEEL: [body], BRONZE: bronze, CHROME: fasteners}


def crank():
    """Five mains, four 42.95 mm throws and eight opposed balance weights."""
    webs = []
    journals = []
    flange = turn(
        [(8, -21), (41, -21), (42, -20), (42, -7), (41, -6), (28, -6), (27, -5), (27, 9.5), (8, 9.5)], 96
    )
    for phi in np.arange(8) * np.pi / 4:
        flange = flange - cyl((32 * np.cos(phi), 32 * np.sin(phi), -15), 4.3, 23, n=20)
    # Turned radii on the main journals lead into their bearing shoulders.
    for z in MAINS:
        journals.append(
            turn(
                [(0, -12.5), (27.65, -12.5), (27, -11.8), (27, 11.8), (27.65, 12.5), (0, 12.5)], 96
            ).translate((0, 0, z))
        )
    # The timing drive supplies the rest of the shaft, starting at z=410.
    journals[-1] = turn(
        [
            (0, 385.5),
            (27.65, 385.5),
            (27, 386.2),
            (27, 407),
            (26.5, 407.5),
            (15.5, 407.5),
            (15.5, 410),
            (0, 410),
        ],
        96,
    )
    cheek = M.batch_hull(
        [
            cyl((0, THROW, 0), 24.5, 21.6, n=64),
            cyl((0, 0, 0), 30.5, 21.6, n=64),
            cyl((0, -25, 0), 39.7, 21.6, n=64),
        ]
    )
    # Relieve the shoulders, leaving a continuous forged web and a crescent
    # of mass opposite the offset crankpin.
    for sign in (-1, 1):
        cheek = cheek - cyl((sign * 49, 28, 0), 20, 26, n=48)
    for z, phase in zip(STATIONS, (1, -1, -1, 1)):
        for side in (-1, 1):
            webs.append(cheek.rotate((0, 0, 90 * (1 - phase))).translate((0, 0, z + 23.7 * side)))
        pin = turn([(0, -12.9), (23, -12.9), (22.5, -12.4), (22.5, 12.4), (23, 12.9), (0, 12.9)], 96)
        pin = pin - cyl((0, 0, 0), 1.7, 52, 'x', 16)
        journals.append(pin.translate((0, phase * THROW, z)))
    return {STEEL: webs, JOURNAL: journals, MILL: [flange]}


def accessories(p):
    """Keep the original pump, alternator, compressor, filter and side mount.

    Rejoin coincident edges for the component lookup, keeping the split
    normals and unmodified detail faces when copying the accessory meshes.
    """
    pairs = cKDTree(p.v).query_pairs(0.07, output_type='ndarray')
    i = np.r_[p.f.ravel(), pairs[:, 0]]
    j = np.r_[np.roll(p.f, 1, 1).ravel(), pairs[:, 1]]
    count, idx = connected_components(
        coo_matrix((np.ones(len(i)), (i, j)), (len(p.v), len(p.v))), directed=False
    )
    keep = np.zeros(count, bool)
    v = p.v.copy()
    for k in range(count):
        sel = idx == k
        lo = v[sel].min(0)
        hi = v[sel].max(0)
        x, y, z = (lo + hi) / 2
        u, w, t = v[sel].T.copy()
        if z > 450:
            # Stand the mount on its new bracket beyond the chain cover.
            if t.min() < 430:
                t = 442 + (t - 422) * 52 / 72
        elif x < 1338 and y < 480 and z > 300:
            pass  # filter pad
        elif z >= 400 and x < 1365 and y > 485:
            u = np.where(u > 1340, 1340 + (u - 1340) * 0.47, u)
        elif z >= 432 and abs(x - X) < 12 and y > 450:
            pass  # idler pedestal
        elif x > 1502 and z >= 385 and y > 485 and hi[2] > 415:
            u = np.where(u < 1555, 1555 + (u - 1555) * 0.705, u)
            # Leave space for the chain tensioner immediately above the
            # alternator. Keep the pulley and shaft axis where they were.
            w = 545 + (w - 545) * 0.83
            t -= 40
        elif x > 1535 and z >= 353 and y < 412:
            # Recess the inner compressor housing beyond the sweep of the
            # rod bolt and counterweight in cylinder one.
            u = np.where(u < 1545, 1545 + (u - 1545) * 0.165, u)
        elif p.mat == BRONZE:
            u = np.where(u < 1555, 1555 + (u - 1555) * 0.705, u)
            # Leave space for the chain tensioner immediately above the
            # alternator. Keep the pulley and shaft axis where they were.
            w = 545 + (w - 545) * 0.83
            t -= 40
        else:
            continue
        v[sel] = np.c_[u, w, t]
        keep[k] = True
    if not keep.any():
        return None
    faces = p.f[keep[idx[p.f[:, 0]]]]
    used, f = np.unique(faces, return_inverse=True)
    return v[used], p.n[used], f.reshape(-1, 3)


def block():
    """Open through all four cylinders and all five wet-sump bearing bays."""
    # Machined iron liners with a 43 mm running radius. Each outer radius
    # stops short of the 47 mm half-pitch, leaving a continuous coolant slot.
    liner = turn(
        [
            (43.40, 493),
            (45.55, 493),
            (45.9, 493.4),
            (45.9, 633),
            (46.35, 633),
            (46.35, 637.65),
            (46.05, 638),
            (43.32, 638),
            (BORE, 637.68),
            (BORE, 493.4),
        ],
        128,
        True,
    )
    steel = [liner.translate((X, 0, z)) for z in STATIONS]
    # The former solid floor intersected every rod. Drill each water-jacket
    # floor through the complete liner seat, including its lower chamfer.
    base = box((X, 499, 209), (163, 12, 395))
    sides = []
    studs = []
    for z in STATIONS:
        base = base - cyl((X, 499, z), 45.95, 15, 'y', 128)
    for sign in (-1, 1):
        sides.append(box((X + sign * 77, 564.5, 204), (20, 141, 414)))
        for z in MAINS:
            # Vertical ribs outside the bores carry the head fasteners.
            sides.append(box((X + sign * 87, 552, z), (15, 138, 12)))
            studs.extend([cyl((X + sign * 77, 611, z), 4.8, 62, 'y', 24)])
    sides.extend([box((X, 564.5, 4), (150, 141, 19)), box((X, 564.5, 404), (150, 141, 14))])
    cast = union(base, *sides)
    cast = cast - union(*studs)
    rim = box((X, 636.5, 204), (175, 3, 419)) - box((X, 636.5, 205.5), (133, 5, 383))
    rim = rim - union(*studs)
    casting = [cast, cyl((1555, 545, 431.5), 12, 43, n=44)]
    machined = [rim]
    chrome = []
    for sign in (-1, 1):
        for z in MAINS:
            chrome.append(tube((X + sign * 77, 636, z), 4.95, 7.3, 3.8, 'y', 28))
    # The front of the skirt is cut away to show the crank when isolated.
    # Leave an uninterrupted rear wall and a rail below the front opening.
    casting.extend([box((1350, 435, 205), (14, 118, 410)), box((1527, 366, 205), (12, 13, 410))])
    # End walls clear the rotating flange and the shorter timing nose.
    for z in (4, 408):
        aperture = 46 if z == 4 else 30
        wall = box((X, 429, z), (166, 129, 6)) - cyl((X, Y, z), aperture, 11, n=88)
        if z > 400:
            for sign in (-1, 1):
                wall = wall - cyl((X + sign * 40, 451, z), 4.8, 12, n=24)
        casting.append(wall - cyl((1350.01, 327.5, z), 43, 24, n=80))
    flange = tube((X, Y, -11), 47.0, 123, 17.8, n=112)
    flange = flange + box((X, 511, -11), (215, 106, 17.8))
    # Clearance above the crank socket, including the input shaft pilot.
    flange = flange - cyl((X, Y, -11), 47, 22, n=112)
    for a in np.deg2rad(np.arange(-20, 211, 32)):
        c = (X + 114 * np.cos(a), Y + 114 * np.sin(a), -11)
        flange = (flange + cyl(c, 10.6, 17.8, n=28)) - cyl(c, 5.25, 24, n=28)
        machined.append(tube((c[0], c[1], -19.56), 5.25, 9.7, 0.65, n=28))
    # Clearance through the rear plate for the right intermediate shaft.
    shaft = cyl((1350.01, 327.5, -11), 17.5, 26, n=72)
    casting.append(flange - shaft)
    # A bridge routes the mount bracket around the timing chain.
    casting.extend(
        [
            box((1568, 623, 437), (19, 25, 111)),
            box((1544, 623, 386), (55, 23, 19)),
            box((1516, 623, 481), (107, 25, 19)),
        ]
    )
    # Main caps, saddles and oil grooves. The moving journals have their
    # own shoulders and end the required distance before each crank cheek.
    web = box((0, 47, 0), (166, 65, 17))
    saddle = union(cyl((0, 0, 0), 42, 17, n=72), web, box((0, 0, 0), (100, 54, 17))) - cyl(
        (0, 0, 0), 33.65, 19, n=80
    )
    saddle = saddle - box((0, 0, 0), (121, 0.32, 24))
    for sign in (-1, 1):
        saddle = saddle - cyl((sign * 42, 8, 0), 4.2, 90, 'y', 24)
    bearing = turn(
        [
            (27.16, -8.6),
            (33.55, -8.6),
            (33.55, 8.6),
            (27.16, 8.6),
            (27.16, 1.4),
            (27.86, 1.4),
            (27.86, -1.4),
            (27.16, -1.4),
        ],
        96,
    )
    for z in MAINS:
        casting.append(saddle.translate((X, Y, z)))
        steel.append(bearing.translate((X, Y, z)))
        for sign in (-1, 1):
            x = X + sign * 42
            chrome.extend(
                [
                    cyl((x, Y + 9, z), 4.05, 74, 'y', 20),
                    cyl((x, Y - 28, z), 6.9, 2, 'y', 24),
                    cyl((x, Y - 32, z), 6.3, 6, 'y', 6),
                ]
            )
    return {STEEL: steel, MILL: machined, CAST: casting, CHROME: chrome, BRONZE: []}


def pan():
    """Hollow oil sump with a large top opening and a low pickup screen."""
    # The narrow lower basin steps out above the intermediate shaft.
    profile = [(1396, 257), (1521, 257), (1528, 264), (1528, 351), (1367, 351), (1380, 338), (1396, 302)]
    inner = [(1401, 264), (1518, 264), (1522, 268), (1522, 365), (1359, 365), (1387, 338), (1401, 302)]
    sump = M.extrude(CrossSection(np.asarray(profile, float)), 403).translate((0, 0, 3))
    cavity = M.extrude(CrossSection(np.asarray(inner, float)), 389).translate((0, 0, 10))
    # A scallop cast into the sump clears the intermediate shaft, carrier
    # bearing and inner CV boot. Keep a 4 mm wall around the scallop.
    shaft = cyl((1350.01, 327.5, 210), 43, 450, n=96)
    cavity = cavity - cyl((1350.01, 327.5, 210), 47, 450, n=96)
    body = (sump - cavity) - shaft
    flange = (box((1446.0, 355, 206.5), (172, 8, 414)) - cavity) - shaft
    ribs = [box((1414 + 16 * i, 252, 205), (4.5, 10, 360)) for i in range(7)]
    plug = [cyl((1396, 275, 140), 11, 3, 'x', 32), cyl((1391.5, 275, 140), 8, 7, 'x', 6)]
    bolts = []
    for z in MAINS:
        bolts += [cyl((1526, 350, z), 5.6, 2, 'y', 24), cyl((1526, 346, z), 4.8, 6, 'y', 6)]
    # Route the pickup below the crank sweep, outside the counterweights
    # before turning up alongside the rear main saddle.
    pickup = [cyl((1455, 277, 218), 31, 14, 'y', 56), tube((1455, 269, 218), 26, 30, 3, 'y', 48)]
    for sign in (-1, 1):
        for offset in range(-20, 21, 5):
            length = 2 * np.sqrt(26**2 - offset**2)
            center = (1455 + offset, 268.1, 218) if sign > 0 else (1455, 268.1, 218 + offset)
            pickup.append(cyl(center, 0.66, length, 'z' if sign > 0 else 'x', 8))
    # Offset to the front of the pump pickup in the sump, well below BDC.
    points = [(1455, 283, 218), (1455, 308, 242), (1507, 313, 327), (1507, 337, 390)]
    for a, b in zip(points, points[1:]):
        pickup.append(M.batch_hull([M.sphere(7, 16).translate(a), M.sphere(7, 16).translate(b)]))
    return {CAST: [body, *ribs], MILL: [flange], STEEL: pickup, CHROME: bolts, BRONZE: plug}


def center_bearing():
    """Mount the RH shaft support outside the rear crankcase wall.

    The donor arm passed through the path of crank journal 2. The replacement
    carries the bearing from the outer face of the rear rail and shifts its
    races to the axis of the RH shaft in the assembled vehicle.
    """
    hub = (1350.01, 327.5, 250.0)
    shell = cyl(hub, 34, 27, n=88)
    mount = box((1336.4, 389.5, 250), (12.8, 25, 53))
    arm = M.batch_hull([box((1334, 352, 250), (15, 12, 22)), box((1336.4, 380, 250), (12.8, 10, 44))])
    cast = union(shell, arm, mount) - cyl(hub, 30.45, 30, n=88)
    hardware = []
    for z in (234.0, 266.0):
        cast = cast - cyl((1336, 389, z), 3.7, 23, 'x', 24)
        hardware += [
            cyl((1336.4, 389, z), 3.5, 12.7, 'x', 24),
            cyl((1329, 389, z), 6.4, 2, 'x', 32),
            cyl((1325.3, 389, z), 5.6, 5.4, 'x', 6),
        ]
    for angle in 2 * np.pi * np.arange(15) / 15:
        hardware.append(
            M.sphere(2.82, 16).translate(
                (hub[0] + 25.1 * np.cos(angle), hub[1] + 25.1 * np.sin(angle), hub[2])
            )
        )
    races = [tube(hub, 18.75, 22.2, 24, n=96), tube(hub, 28, 30.4, 24, n=96)]
    seals = [tube((hub[0], hub[1], z), 22.25, 27.95, 2.1, n=88) for z in (241, 259)]
    return {
        'Mat_Transaxle_Cast_Aluminum': [cast],
        'Mat_Gear_Machined_Steel': races,
        'Mat_Aero_Matte_Black': seals,
        CHROME: hardware,
    }


def accessory_belt():
    """Common tangents between the drums with reverse wrap on the idler.

    The working pitch line sits 1.8 mm beyond the driving faces. Offset
    both belt faces from the same tangents so the straight runs meet the
    arcs without a crease. The rib depth is illustrative.
    """
    centers = np.array([(1440, 415), (1545, 365), (1555, 545), (1455, 505), (1360, 525)], float)
    radii = np.array([56.8, 44.8, 28.8, -29.8, 40.8])
    direction = np.roll(centers, -1, axis=0) - centers
    length = np.linalg.norm(direction, axis=1)
    ux, uy = (direction / length[:, None]).T
    c = (radii - np.roll(radii, -1)) / length
    s = np.sqrt(1 - c * c)
    angles = np.arctan2(c * uy - s * ux, c * ux + s * uy)

    def loop(delta):
        paths = []
        for i, r in enumerate(radii):
            start = angles[i - 1]
            sweep = (angles[i] - start) % (np.sign(r) * 2 * np.pi)
            t = np.linspace(start, start + sweep, int(abs(sweep) * 18) + 2)
            paths.append(centers[i] + (r + delta) * np.c_[np.cos(t), np.sin(t)])
        return np.vstack(paths)

    outside = CrossSection(loop(1.65))
    rib = outside - CrossSection(loop(-1.63))
    strip = outside - CrossSection(loop(-0.92))
    belt = M.extrude(strip, 12.6).translate((0, 0, 463.7))
    return union(belt, *[M.extrude(rib, 1.66).translate((0, 0, 463.87 + 2.1 * i)) for i in range(6)])


def drums(car, groups):
    """Match the grooved faces to the six ribs and support the smooth back
    of the belt on the idler drum. Keep the donor bosses and fasteners."""
    for key, r in [('Crank', 55.0), ('Alt', 27.0), ('AC', 43.0), ('WP', 39.0), ('Idler', 28.0)]:
        mat = MILL if key == 'Alt' else STEEL
        p = groups['Pulley_' + key][mat]
        o = origin(car, 'Pivot_Spin_Pulley_' + key)
        rim = r + (1.45 if key == 'Idler' else 2.8)
        hw = 10 if key == 'Idler' else 11
        profile = [
            (0, -hw),
            (r * 0.62, -hw),
            (r * 0.70, -hw + 1),
            (r * 0.85, -hw + 1),
            (rim - 0.4, -hw),
            (rim, -hw + 0.4),
            (rim, -7.65),
            (r, -7.0),
        ]
        if key != 'Idler':
            for j in range(6):
                z = -6.3 + 2.1 * j
                profile.extend([(r, z), (r - 0.76, z + 0.27), (r - 0.76, z + 1.83), (r, z + 2.1)])
        profile.extend(
            [
                (r, 7.0),
                (rim, 7.65),
                (rim, hw - 0.4),
                (rim - 0.4, hw),
                (r * 0.84, hw),
                (r * 0.80, hw - 1.65),
                (r * 0.65, hw - 1.65),
                (r * 0.60, hw),
                (0, hw),
            ]
        )
        drum = turn(profile, 96)
        if key == 'Alt':
            drum = drum + cyl((0, 0, 12), 15.12, 4, n=64)
        replace(p, [drum.translate(o)])


def apply(car):
    groups = {}
    for p in car:
        if p.name.startswith('Civic_Eng_'):
            groups.setdefault(p.name[10:], {})[p.mat] = p

    def install(name, recipe, center):
        for mat, solids in recipe.items():
            replace(groups[name][mat], [s.translate(center) for s in solids])

    drums(car, groups)
    piston_parts, rod_parts = piston(), rod()
    for i, (z, sign) in enumerate(zip(STATIONS, (1, -1, -1, 1)), 1):
        pin = np.array([X, Y + ROD + sign * THROW, z])
        for kind, shapes in [('Piston', piston_parts), ('Conrod', rod_parts)]:
            group = f'{kind}_{i}'
            key = 'Pivot_' + group
            shift_pivot(car, key, pin - origin(car, key))
            install(group, shapes, pin)
    shift_pivot(car, 'Pivot_Spin_Crankshaft', np.array([X, Y, 210]) - origin(car, 'Pivot_Spin_Crankshaft'))
    install('Crankshaft', crank(), (X, Y, 0))
    install('OilPan', pan(), (0, 0, 0))
    for mat, solids in block().items():
        p = groups['Block_Core'][mat]
        replace(p, solids, accessories(p) if mat != STEEL else None)

    replace(groups['Block_Core']['Mat_Engine_Rubber_Hose'], [accessory_belt()])
    bearing = center_bearing()
    for p in car:
        if p.name == 'Civic_Trans_CenterBearing':
            replace(p, bearing[p.mat])
