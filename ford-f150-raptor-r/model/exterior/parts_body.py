"""Sheet metal: side panels, fender decks, greenhouse, roof, hood, bed and tailgate shells."""
import numpy as np, bpy
from geo import pchip, spline, resample
from mk import Surf, outline_panel, make_obj, grid_obj, mirror_y
import design as D

PAINT = 'Mat_Rapid_Red_Paint'
BLACK = 'Mat_Trim_Matte_Black'
GLOSS = 'Mat_Gloss_Black_Pillar'

SIDE = Surf('side', D.Y_SIDE)

def lr(ob, base):
    """name left object and make the mirrored right copy"""
    ob.name = base + '_L'; ob.data.name = base + '_L'
    r = mirror_y(ob, base + '_R')
    return ob, r

def poly_from(pts, n=None):
    P = np.asarray(pts, float)
    return P if n is None else resample(P, n, closed=True)

def deck_section(x):
    """Quarter-round wing shoulder and the gently sloping return to the hood."""
    zs = D.Z_SHOULDER(x)
    ys = D.Y_SIDE(x, zs)
    zg, yg = D.Z_DECK(x), D.Y_GAP(x) + .002
    a = np.linspace(0, np.pi/2, 14)
    y = ys - min(.060, .70*(ys-yg))*(1-np.cos(a))
    z = zs + (zg-zs-.012)*np.sin(a)
    y = np.r_[y, np.linspace(y[-1], yg, 10)[1:]]
    z = np.r_[z, np.linspace(z[-1], zg, 10)[1:]]
    return np.column_stack([np.full_like(y, x), y, z])


def side_panels(col):
    out = {}
    # ---- front fender, side part (below the shoulder roll) ----
    front_limit = D.X_HOOD_EDGE(.845)
    xs = np.linspace(front_limit, 1.194, 78)
    top = [(x, D.Z_SHOULDER(x)) for x in xs]
    fin = [p for p in D.FLARE_F_IN if p[0] > 1.29]
    # lamp cut-out: 8 mm clear of the lens' top and slanted rear edge (lens edge from parts_detail.LAMP_ZB)
    import parts_detail as PD
    ex = np.linspace(2.234, 2.421, 24); ez = PD.LAMP_ZB(ex)
    t = np.gradient(np.stack([ex, ez], 1), axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True)
    nrm = np.abs(np.stack([t[:, 1], -t[:, 0]], 1))   # unit normal of the slanted edge; offset rearward and down
    cut = [(x - 0.008 * n[0], z - 0.008 * n[1]) for (x, z), n in zip(np.stack([ex, ez], 1), nrm)]
    cut = [p for p in cut if p[1] < 1.290]
    outline = ([(1.194, 0.566)] + [(1.194, D.Z_SHOULDER(1.194))] + top[::-1][1:] +
               [(front_limit, 1.300), (2.224, 1.300)] + cut + [(2.430, 0.928), (2.436, 0.862), (2.300, 0.862), (2.262, 0.870)] +
               [(x + 0.012, z + 0.012) for (x, z) in reversed(fin) if x < 2.24] + [(1.30, 0.80), (1.30, 0.566)])
    ob = outline_panel('RaptorR_Body_Fender_F', outline, SIDE, h=0.022, mat=PAINT, collection=col)
    out['fender'] = lr(ob, 'RaptorR_Body_Fender')
    # ---- fender deck: swept roll-over from the shoulder to the hood gap ----
    P = np.array([deck_section(x) for x in np.linspace(1.194, front_limit, 92)])
    ob = grid_obj('RaptorR_Body_FenderDeck_F', P, mat=PAINT, collection=col)
    out['deck'] = lr(ob, 'RaptorR_Body_FenderDeck')
    # ---- doors ----
    out['door_f'] = lr(outline_panel('RaptorR_Door_F_Skin', D.FRONT_DOOR, SIDE, h=0.014, mat=PAINT, collection=col), 'RaptorR_Door_Skin_F')
    out['door_r'] = lr(outline_panel('RaptorR_Door_R_Skin', D.REAR_DOOR, SIDE, h=0.014, mat=PAINT, collection=col), 'RaptorR_Door_Skin_R')
    out['quarter'] = lr(outline_panel('RaptorR_Body_CabQuarter', D.CAB_QUARTER, SIDE, h=0.014, mat=PAINT, collection=col), 'RaptorR_Body_CabQuarter')
    # ---- bedside (side part up to the roll) ----
    rout = [p for p in D.FLARE_R_IN]
    z_roll = 1.405
    outline = ([(D.BED_FRONT_X, 0.566), (D.BED_FRONT_X, z_roll), (-2.955, z_roll), (-2.960, 1.330)] +
               [(-2.962, 1.312), (-2.728, 1.312), (-2.712, 1.290), (-2.728, 1.200), (-2.758, 1.130), (-2.798, 1.060),
                (-2.848, 0.990), (-2.888, 0.952), (-2.930, 0.935), (-2.958, 0.930), (-2.958, 0.845), (-2.610, 0.845),
                (-2.480, 0.760)] +
               [(x + np.interp(x, [-2.10, -1.60, -1.42], [-.012, .018, .095]), z + .012)
                for x, z in reversed(rout)] + [(-1.300, .566)])
    # (bedside outline: front edge, roll line, rear edge around the tail lamp, bottom, arch under the flare)
    # Only the driver side carries the fuel filler. Cutting the bedside also
    # exposes the recessed neck behind the animated flap.
    fuel_cutout = [(-1.375 + 0.084 * np.cos(a), 1.205 + 0.084 * np.sin(a))
                   for a in np.linspace(0, 2 * np.pi, 64, endpoint=False)]
    left = outline_panel('RaptorR_Body_BedSide_L', outline, SIDE, holes=[fuel_cutout],
                         h=0.022, mat=PAINT, collection=col)
    solid = outline_panel('BedsideTemplate', outline, SIDE, h=0.022, mat=PAINT, collection=col)
    right = mirror_y(solid, 'RaptorR_Body_BedSide_R')
    bpy.data.objects.remove(solid, do_unlink=True)
    out['bedside'] = (left, right)
    # ---- bed rail roll: from the side roll line over to the rail cap ----
    xs = np.linspace(D.BED_FRONT_X, -2.955, 80)
    rows = []
    for x in xs:
        ys = D.Y_SIDE(np.array([x]), np.array([z_roll]))[0]
        ang = np.linspace(0, np.pi / 2, 12)
        sec = [(ys - 0.045 * (1 - np.cos(a)), z_roll + (D.BED_RAIL_Z - 0.010 - z_roll) * np.sin(a)) for a in ang]
        y1, z1 = sec[-1]
        for t in np.linspace(0, 1, 6)[1:]:
            sec.append((y1 + (0.905 - y1) * t, z1))
        rows.append([(x, y, z) for (y, z) in sec])
    out['bedroll'] = lr(grid_obj('RaptorR_Body_BedRoll', np.array(rows), mat=PAINT, collection=col), 'RaptorR_Body_BedRoll')
    return out

def greenhouse(col):
    out = {}
    def Yg(x, z):
        t = np.clip((z - D.Z_BELT) / (D.Z_DRIP - D.Z_BELT), 0, 1.2)
        yb, yd = D.Y_BELT(x), D.Y_DRIP(x)
        return yb - (yb - yd) * t ** D.P_TUMBLE(x)
    GS = Surf('side', Yg)
    # Door headers, seals and glass share the same opening, including
    # the radiused aft corners and the F-150's stepped front belt line.
    # Build the weatherstrips as continuous sweeps. Selecting arbitrary
    # triangles by distance produces a sawtooth against the red paint.
    def rounded(points, radius):
        P = np.asarray(points, float)
        d = np.roll(P, -1, axis=0) - P
        k = np.minimum(.46, radius / np.linalg.norm(d, axis=1))
        v = d * k[:, None]
        t = np.linspace(0, 1, 8)[:, None, None]
        Q = P - np.roll(v, 1, axis=0)*(1-t)**2 + v*t**2
        return Q.transpose(1, 0, 2).reshape(-1, 2)

    def seal(name, loop, surface, width, lift, depth):
        from mk import perim, poly_area
        L = resample(loop, int(np.ceil(perim(loop) / .004)), closed=True)
        tangent = np.roll(L, -1, axis=0) - np.roll(L, 1, axis=0)
        out = np.column_stack((tangent[:, 1], -tangent[:, 0]))
        out *= np.sign(poly_area(L)) / np.linalg.norm(out, axis=1, keepdims=True)
        sections = []
        # Inner edge returns behind the pane. The outer lip turns into
        # the painted surround, catching a narrow rim of reflected light.
        for u, h in ((-.17, -depth), (-.17, lift-.003), (.02, lift),
                     (.73, lift), (.94, lift-.001), (1., lift-.004)):
            a, b = (L + u*width*out).T
            sections.append(surface.pos(a, b) + surface.nrm(a, b)*h)
        return grid_obj(name, np.stack(sections, 1), mat=GLOSS, collection=col, closed_u=True,
                        outward=(0, 1, 0) if surface.kind == 'side' else (-1, 0, 0))

    def frame_pair(ob, name):
        # The builder dispatches by the adjacent door and side codes.
        base, detail = name.rsplit('_', 1)
        ob.name = ob.data.name = base + '_L_' + detail
        return ob, mirror_y(ob, base + '_R_' + detail)

    def sill_strip(name, edge):
        # The lower skin flares farther outboard than the glass, especially
        # at the mirrors. Roll between them on a common longitudinal guide.
        x, z = resample(edge, max(14, int(np.ptp(np.array(edge)[:, 0]) / .009))).T
        a = SIDE.pos(x, z)
        b = GS.pos(x, z + .009) + .004*GS.nrm(x, z + .009)
        t = np.linspace(0, 1, 10)[None, :, None]
        P = a[:, None, :] + (b-a)[:, None, :] * (t*t*(2-t))
        P[:, :, 2] += .005 * np.sin(np.pi*t[0, :, 0])
        pair = frame_pair if name.startswith('RaptorR_Door') else lr
        return pair(grid_obj(name, P, mat=PAINT, collection=col, outward=(0, .35, 1)), name)

    front_edge = spline([(1.175, 1.380), (1.173, 1.452), (1.153, 1.510),
                         (1.087, 1.578), (.916, 1.704), (.743, 1.827),
                         (.620, 1.899), (.525, 1.933), (.425, 1.945)], 83)
    rear_edge = spline([(-1.007, 1.423), (-1.008, 1.64), (-1.002, 1.825),
                        (-.993, 1.885), (-.973, 1.921), (-.930, 1.941), (-.883, 1.945)], 56)
    for tag, opening, sill, edge, pillar in (
        ('F', D.FRONT_DLO, D.FRONT_SILL, front_edge,
         [(-.036, 1.421), (.078, 1.421), (.073, 1.911), (-.036, 1.911)]),
        ('R', D.REAR_DLO, D.REAR_SILL, rear_edge,
         [(-.044, 1.421), (-.18, 1.421), (-.174, 1.911), (-.044, 1.911)])):
        sill_strip('RaptorR_Door_Frame_' + tag + '_Ledge', sill)
        dlo = rounded(opening, .028)
        lower = [(x, z + .009) for x, z in sill]
        if tag == 'R':
            lower.reverse()
        outer = lower + list(edge[1:]) + [(lower[0][0], 1.945)]
        ob = outline_panel(f'RaptorR_Door_Frame_{tag}', outer, GS, holes=[dlo], h=.014, bnd=.005,
                           hem=.010, roll=.002, mat=PAINT, collection=col, offset=.004)
        out['frame_' + tag] = lr(ob, f'RaptorR_Door_Frame_{tag}')
        name = f'RaptorR_Door_Frame_{tag}_Seal'
        frame_pair(seal(name, dlo, GS, .012, .008, .008), name)
        name = f'RaptorR_Door_Frame_{tag}_Pillar'
        frame_pair(outline_panel(name, pillar, GS, h=.015, bnd=.005, hem=.005, roll=.001,
                         mat=GLOSS, collection=col, offset=.006), name)
        g = outline_panel(f'RaptorR_Glass_Door_{tag}', dlo, GS, h=.019, bnd=.005, hem=0,
                          mat='Mat_Automotive_Glass' if tag == 'F' else 'Mat_Privacy_Glass',
                          collection=col, offset=-.004)
        out['glass_' + tag] = lr(g, f'RaptorR_Glass_Door_{tag}')
    # Recess the seal behind the swept leading edge of the rear door frame.
    name = 'RaptorR_Body_Cab_BPillarSeal'
    lr(outline_panel(name, [(-.060,1.410),(-.020,1.410),(-.020,1.944),(-.060,1.944)],
                     GS, h=.015, hem=0, mat=BLACK, collection=col, offset=-.018), name)
    name = 'RaptorR_Door_Frame_F_Sail'
    sail = [(1.046, 1.344), (1.140, 1.350), (1.153, 1.428), (1.127, 1.498), (1.046, 1.559)]
    frame_pair(outline_panel(name, rounded(sail, .012), GS, h=.012, bnd=.004, hem=.009, roll=.002,
                     mat=GLOSS, collection=col, offset=.009), name)

    # C-pillar and upper edge of the cab corner behind the rear door.
    sill_strip('RaptorR_Body_Cab_QuarterLedge', [(-1.146, 1.414), (-1.012, 1.414)])
    cp_back = spline([(-1.146, 1.423), (-1.128, 1.60), (-1.110, 1.75),
                      (-1.097, 1.85), (-1.088, 1.915), (-1.082, 1.945)], 45)
    # Carry the 5 mm door gap around the curved corner, ending at the
    # roof rail. Shifting the whole edge aft collapses the gap at the top.
    dx, dz = np.gradient(rear_edge, axis=0).T
    reveal = rear_edge + .005*np.column_stack([-dz, dx])/np.hypot(dx, dz)[:, None]
    rail_z = cp_back[-1, 1]
    end = (np.interp(rail_z, reveal[:, 1], reveal[:, 0]), rail_z)
    cp = np.vstack([cp_back, end, reveal[reveal[:, 1] < rail_z][::-1]])
    out['cpillar'] = lr(outline_panel('RaptorR_Body_Cab_CPillar', cp, GS, h=.013, mat=PAINT,
                                     collection=col, hem_outer=False), 'RaptorR_Body_Cab_CPillar')

    # Roof ribs stay at fixed transverse stations as the roof narrows.
    # Keeping all rib shoulders on mesh rows avoids scalloped highlights.
    xr = np.linspace(D.ROOF_REAR_X, D.ROOF_FRONT_X, 112)
    ribs = np.arange(-5, 6) * .110
    stations = (ribs[:, None] + np.array([-.048, -.039, -.031, -.024, -.018, -.013,
                                         0, .013, .018, .024, .031, .039, .048])).ravel()
    shoulder = np.linspace(0, 1, 15)[1:]
    sides = .598 + (D.Y_DRIP(xr)[:, None] - .598) * shoulder
    Y = np.column_stack([-sides[:, ::-1], np.tile(stations, (len(xr), 1)), sides])
    X = np.broadcast_to(xr[:, None], Y.shape)
    end = np.minimum((X - D.ROOF_REAR_X - .05)/.12, (D.ROOF_FRONT_X - .06 - X)/.14)
    dist = np.abs(Y - np.clip(np.round(Y/.110), -5, 5)*.110)
    def ease(t):
        t = np.clip(t, 0, 1)
        return t*t*(3-2*t)
    Z = D.Z_ROOF(X, Y) + .0035 * ease(end) * ease((.039 - dist)/.026)
    P = np.stack((X, Y, Z), -1)
    out['roof'] = grid_obj('RaptorR_Body_Cab_RoofPanel', P, mat=PAINT, collection=col)

    # Windshield crown returns to the cowl and to a continuous roof header.
    S, T = np.meshgrid(np.linspace(-1, 1, 93), np.linspace(0, 1, 49))
    yb, yt = S * D.WS_HALF_BASE, S * D.WS_HALF_TOP
    pb = np.stack([D.WS_BASE_X(abs(yb)), yb, D.WS_BASE_Z(abs(yb))], -1)
    pt = np.stack([D.WS_TOP_X(abs(yt)), yt, D.WS_TOP_Z(abs(yt))], -1)
    bow = (.016 + .014*(1 - S*S)) * np.sin(np.pi*T)
    W = pb + (pt-pb)*T[..., None] + np.array([.79, 0, .62])*bow[..., None]
    out['windshield'] = grid_obj('RaptorR_Glass_Windshield', W, mat='Mat_Automotive_Glass',
                                  collection=col, outward=(1, 0, 1))

    def loft(a, b, control):
        t = np.linspace(0, 1, 12)[None, :, None]
        return (1-t)**2*a[:, None] + 2*t*(1-t)*control[:, None] + t*t*b[:, None]

    def bridge(name, a, b, control, direction, mirror=True):
        ob = grid_obj(name, loft(a, b, control), mat=PAINT, collection=col, outward=direction)
        return lr(ob, name) if mirror else ob

    top = W[-1]
    roof_front = np.stack((np.full(len(top), D.ROOF_FRONT_X), top[:, 1],
                           D.Z_ROOF(D.ROOF_FRONT_X, top[:, 1])), -1)
    header = loft(top, roof_front, (top+roof_front)/2 + [.005, 0, .009])
    grid_obj('RaptorR_Body_Cab_Header', header, mat=PAINT, collection=col, outward=(1, 0, 1))
    # A narrow ceramic border around the windshield. Follow the actual
    # curved pane so the strip stays flush even near the roof corners.
    for name, strip in [('Top', W[-2:]), ('Base', W[:2]), ('Side', W[1:-1, -2:])]:
        label = 'RaptorR_Body_Cab_ScreenSeal_' + name
        ob = grid_obj(label, strip + [.0006, 0, .0007], mat=GLOSS,
                      collection=col, outward=(1, 0, 1))
        if name == 'Side':
            lr(ob, label)

    # The A-pillar rolls continuously into the roof gutter. The inboard
    # guide follows the glass, then the header and the actual roof rail.
    def door_edge(xz):
        x, z = xz.T
        return GS.pos(x, z) + .004*GS.nrm(x, z) + [.005, 0, .002]

    x = np.linspace(-1.082, .430, 115)
    rail = np.stack([x, D.Y_DRIP(x), D.Z_ROOF(x, D.Y_DRIP(x))], 1)
    lip = GS.pos(x, np.full_like(x, 1.945)) + .004*GS.nrm(x, np.full_like(x, 1.945))
    lip[:, 2] += .002
    rail_roll = np.array([0, .004, .004])
    bridge('RaptorR_Body_Cab_RoofRail', rail, lip, (rail + lip)/2 + rail_roll, (0, 1, 1))
    xr = np.linspace(D.ROOF_FRONT_X, x[-1], 13)
    rail_end = np.stack([xr, D.Y_DRIP(xr), D.Z_ROOF(xr, D.Y_DRIP(xr))], 1)
    a = np.vstack([W[:, -1], header[-1, 1:], rail_end[1:]])
    b = door_edge(np.vstack([resample(front_edge[10:65], len(W))[:-1],
                              resample(front_edge[64:], len(a)-len(W)+1)]))
    b[-1] = lip[-1]
    roll = np.array([.013, .021, .010])
    fade = ease((np.arange(len(a)) - len(W) + 10) / (len(a)-len(W)+9))
    control = (a+b)/2 + roll + fade[:, None]*(rail_roll-roll)
    pillar = loft(a, b, control)
    name = 'RaptorR_Body_Cab_APillar'
    out['apillar'] = lr(grid_obj(name, pillar, mat=PAINT, collection=col, outward=(1, 1, 1)), name)

    # Rear face of the fender deck, up to the windshield and door seam.
    # The upper return meets the curved shoulder at the edge of the deck.
    from geo import coons
    deck = deck_section(1.194)
    base = resample(deck[13:][::-1], len(pillar[0]))
    ledge = loft(base, pillar[0], (base+pillar[0])/2 + [.004, .006, .002])
    name = 'RaptorR_Body_Cab_CowlCorner'
    lr(grid_obj(name, ledge, mat=PAINT, collection=col, outward=(1, 1, 1)), name)
    foot = door_edge(resample(front_edge[:11], 14))
    low = np.linspace(deck[0], foot[0], len(ledge[-1]))
    corner = coons(low, ledge[-1], deck[:14], foot)
    name = 'RaptorR_Body_Cab_CowlReturn'
    lr(grid_obj(name, corner, mat=PAINT, collection=col, outward=(-1, 1, 1)), name)

    # cab back wall with rear window opening
    def Xb(y, z): return -1.152 - 0.004 * (y / 0.9) ** 2 + 0.135 * np.clip(z - 1.45, 0, None) ** 1.15
    BS = Surf('front', Xb, sign=-1.0)
    back_outer = [(-0.940, 0.62), (0.940, 0.62), (0.940, 1.445), (0.910, 1.60), (0.832, 1.80), (0.745, 1.925),
                  (0.40, 1.932), (0.0, 1.930), (-0.40, 1.932), (-0.745, 1.925), (-0.832, 1.80), (-0.910, 1.60), (-0.940, 1.445)]
    # Ford rear views 19-25 show an uninterrupted privacy panel with a
    # small central sliding pane, bounded by the high mounted stop lamp.
    rw = rounded([(-.875, 1.456), (.875, 1.456), (.843, 1.604), (.770, 1.794),
                  (.707, 1.891), (.515, 1.897), (0, 1.899), (-.515, 1.897),
                  (-.707, 1.891), (-.770, 1.794), (-.843, 1.604)], .035)
    seal('RaptorR_Body_Cab_RearSeal', rw, BS, .012, .004, .008)
    slider = rounded([(-.193, 1.496), (.193, 1.496), (.193, 1.811), (-.193, 1.811)], .041)
    seal('RaptorR_Body_Cab_SliderSeal', slider, BS, .006, .001, .008)
    # Continue the back panel up to the roof, and curl its corners into
    # the C-posts. The adjacent pieces share all boundary sample positions.
    rear = P[0]
    back_line = np.array(back_outer[5:10])[::-1]
    wall = BS.pos(rear[:, 1], np.interp(rear[:, 1], *back_line.T))
    bridge('RaptorR_Body_Cab_RearHeader', wall, rear, (wall+rear)/2 - [.003,0,0],
           (-1, 0, 1), mirror=False)
    zz = np.linspace(1.423, 1.945, 56)
    cpost = GS.pos(np.interp(zz, *cp_back[:, ::-1].T), zz)
    wall_z = np.minimum(zz, 1.925)
    wall_side = BS.pos(np.interp(wall_z, *np.array(back_outer[1:6])[:, ::-1].T), wall_z)
    bridge('RaptorR_Body_Cab_BackCorner', cpost, wall_side,
           (cpost+wall_side)/2 + [-.006,.006,0], (-1, 1, 0))
    corner = np.linspace(wall_side[-1], cpost[-1], 16)
    corner_roof = np.linspace(P[0, -1], rail[0], len(corner))
    bridge('RaptorR_Body_Cab_RearCantrail', corner, corner_roof,
           (corner+corner_roof)/2 + [-.003,.003,0], (-1,1,1))
    # CHMSL / camera housing at the rear of the roof
    rows = []
    for t in np.linspace(-1, 1, 15):
        y = 0.205 * t
        zr = D.Z_ROOF(np.array([-1.00]), np.array([y]))[0]
        rows.append([(-1.098, y, 1.925), (-1.090, y * 0.98, 2.010), (-1.060, y * 0.96, 2.036), (-0.990, y * 0.95, 2.040), (-0.930, y * 0.95, zr + 0.002)])
    out['chmsl'] = grid_obj('RaptorR_Body_CHMSL_Housing', np.array(rows), mat='Mat_Gloss_Black_Pillar', collection=col)
    out['back'] = outline_panel('RaptorR_Body_Cab_RearWall', back_outer, BS, holes=[rw], h=0.025, mat=PAINT, collection=col, hem_outer=False)
    out['rearglass'] = outline_panel('RaptorR_Glass_RearCab', rw, Surf('front', lambda y, z: Xb(y, z) + 0.004, sign=-1.0), h=0.04,
                                     hem=0.0, hem_outer=False, mat='Mat_Privacy_Glass', collection=col)
    return out

def hood(col):
    out = {}
    HS = Surf('top', D.Z_HOOD)
    xs = np.linspace(D.HOOD_REAR_X, D.X_HOOD_EDGE(.845), 75)
    front = [(D.X_HOOD_EDGE(y), y) for y in np.linspace(-.845, .845, 161)]
    left = [(x, D.Y_GAP(x) - 0.003) for x in xs]
    right = [(x, -D.Y_GAP(x) + 0.003) for x in xs]
    outline = right[:-1] + front + left[-2::-1]
    out['hood'] = outline_panel('RaptorR_Hood_Panel', outline, HS, h=0.017, mat=PAINT, collection=col, hem=0.014)
    return out
