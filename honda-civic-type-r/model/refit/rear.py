"""Refit the FK8 tail against Honda's turntable in full-size millimetres.

The turntable sees successive tangencies of one continuous form. Apply the
same field to every layer of each lamp, shut line, quarter and bumper. This
keeps the lips registered even where the glass is only a few mm thick.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1.e-12)


def _ease(x, lo, hi):
    u = np.clip((x - lo)/(hi - lo), 0., 1.)
    return u*u*(3 - 2*u)


def _tail(v):
    x, y, z = v.T
    a, s = np.abs(z), np.sign(z)
    # The lower end blocks of the black spoiler and stop lamp projected
    # 9–13 px behind the side profile at the level of the lower glass.
    blade = (_ease(y, 966, 1045) * _ease(y, 1095, 1052)
             * _ease(x, -1830, -2070))
    # Rear three-quarter views at 20, 40 and 50 degrees distinguish the
    # broad shoulder from the actual corner of the C-shaped taillight.
    tip = (_ease(-x, 1615, 1860) * _ease(y, 540, 795)
           * _ease(y, 1095, 985) * _ease(a, 585, 770))
    lamp = tip * _ease(x, -2100, -1940)
    corner = _ease(x, -2060, -1860) * _ease(a, 755, 852)
    # The vent faces need more wrap, while the central shelf protrudes
    # in both side profiles. Keep the rear arch and pinstripe in place.
    waist = _ease(y, 326, 395) * _ease(y, 799, 619)
    pod = waist * _ease(a, 445, 712) * _ease(-x, 1850, 2040)
    beam = _ease(-x, 2095, 2230) * _ease(a, 590, 393)
    out = v.copy()
    out[:, 0] += (56*blade + 23*lamp - 30*pod
                  + 19*beam*_ease(y, 420, 524)*_ease(y, 719, 603))
    cheek = _ease(a, 760, 836) * _ease(-x, 1780, 1950) * _ease(y, 475, 618)*_ease(y, 778, 653)
    out[:, 2] += s * (-tip*(9 + 14*corner) + 6*pod - 16*cheek)
    out[:, 0] += 6 * lamp*_ease(y, 894, 970)
    out[:, 0] -= 18 * blade*_ease(a, 750, 639)*_ease(a, 483, 571)
    # Crest at the upper end of the bumper vent.
    out[:, 0] -= (10 * _ease(y, 620, 725)*_ease(y, 833, 738)
                  * _ease(-x, 1920, 2040) * _ease(a, 565, 698))
    return out


def _deform(p, fn):
    # Transport the imported split normals through the local inverse transpose.
    d = np.eye(3)*.1
    jac = np.stack([(fn(p.v + h) - fn(p.v - h))*5 for h in d], axis=1)
    p.n = _unit(np.linalg.solve(jac, p.n[..., None])[..., 0])
    p.v = fn(p.v)


def _jamb(v):
    # The retained cargo seal was cut for a deeper old tailgate. It crossed
    # the new license recess, both lamp tips and the top edge of the glass.
    out = v.copy()
    x, y, z = v.T
    out[:, 0] += _ease(-x, 1770, 2155) * 112
    out[:, 1] -= _ease(y, 900, 1085) * (37 + 25*_ease(-x, 1310, 1670))
    out[:, 2] -= np.sign(z) * _ease(np.abs(z), 500, 661) * 17
    return out


def _supports(parts, by):
    nodes = {n['name']:n for n in parts.doc['nodes']}
    for side in ('L', 'R'):
        body = by['Civic_Body_Shell_Lift_Support_' + side]
        rod = by['Civic_Hatch_Lift_Rod_' + side]
        # The old ball studs pierced the sloped backlight. Keep the working
        # length and the viewer's local +Y telescoping axis.
        for p, delta in [(rod, [65, -63, 0]), (body, [31, -15, 0])]:
            node = nodes[p.name]
            node['translation'] = (np.array(node['translation']) + np.array(delta)/18).tolist()
            p.origin += delta
            p.v += delta
        for p, mate in ((body, rod), (rod, body)):
            y = _unit(mate.origin - p.origin)
            q = _unit(np.r_[y[2], 0., -y[0], 1+y[1]])
            rot = Rotation.from_quat(q).as_matrix()
            transform = p.rotation @ rot.T
            p.v = (p.v - p.origin) @ transform + p.origin
            p.n = p.n @ transform
            p.rotation = rot
            nodes[p.name]['rotation'] = q.tolist()


def _add(p, v, n, f, reset=False):
    v, n, f = np.asarray(v), np.asarray(n), np.asarray(f, dtype=np.int32)
    if reset:
        p.v, p.n, p.f = v, n, f
    else:
        p.f = np.vstack((p.f, f + len(p.v)))
        p.v = np.vstack((p.v, v))
        p.n = np.vstack((p.n, n))
    if p.uv is not None:
        p.uv = p.v[:, 1:]/1000.


def _lathe(p, cx, cz, profile, segments, reset):
    """Turn a strip from outside to inside around the fore-aft axis."""
    depth, radius = np.array(profile).T
    dx, dr = _unit(np.diff(profile, axis=0)).T
    normal = _unit(np.stack((dr, -dx), 1))
    normal = _unit(np.vstack((normal[0], normal[:-1] + normal[1:], normal[-1])))
    t = np.arange(segments)*2*np.pi/segments
    radial = np.column_stack((np.zeros_like(t), np.cos(t), np.sin(t)))
    axis = np.array([1., 0, 0])
    pos = (np.array([cx, 271.3, cz]) + depth[:, None, None]*axis
           + radius[:, None, None]*radial)
    n = normal[:, 0, None, None]*axis + normal[:, 1, None, None]*radial
    a = np.arange(len(pos)*segments).reshape(-1, segments)[:-1].ravel()
    b = a + 1 - (a%segments == segments-1)*segments
    f = np.vstack((np.c_[a, a+segments, b], np.c_[b, a+segments, b+segments]))
    _add(p, pos.reshape(-1, 3), n.reshape(-1, 3), f, reset)


def _tips(by):
    # Rim centers and diameters from the rear and +/-30 degree triangulation
    # in the v3 bumper study. The old 36-sided tubes sat above the opening
    # and projected beyond the red stripe. Each outlet has a separate rolled
    # chrome edge, dark steel swage and recessed bore.
    for i, z in enumerate((-108.5, 0., 108.5)):
        x, r, throat = (-2193., 54.75, 30.) if z else (-2194.6, 42.8, 24.)
        t = np.linspace(0, np.pi, 13)
        rim = list(zip(3.3*(1-np.sin(t)), r-3.3 + 3.3*np.cos(t)))
        _lathe(by['Civic_Exhaust_Tips'], x, z,
               [(92, r-1.6), (86, r), (10, r)] + rim + [(11, r-6.6)], 88, i == 0)
        _lathe(by['Civic_Exhaust_Inner_Sleeves'], x, z,
               [(10.5, r-6.5), (22, r-6.8), (31, r-8.1), (44, throat+2),
                (49, throat+.3), (53, throat), (98, throat)], 72, i == 0)
        bore = by['Civic_Exhaust_Bores']
        # A fan avoids a ring of degenerate triangles at the rotational axis.
        t = np.arange(64) * (2*np.pi/64)
        points = np.column_stack((np.zeros(64), np.cos(t), np.sin(t))) * (throat+.5)
        v = np.vstack(([0., 0., 0.], points)) + [x+68, 271.3, z]
        idx = np.arange(1, 65)
        _add(bore, v, np.tile([-1., 0., 0.], (65, 1)),
             np.c_[idx*0, idx%64+1, idx], i == 0)
    muffler = by['Civic_Exhaust_Muffler']
    def seat(v):
        out = v.copy()
        t = _ease(-v[:, 0], 1900, 2160)
        out[:, 0] += 74*t
        out[:, 1] -= 59*t
        return out
    _deform(muffler, seat)


def apply(parts):
    by = {p.name:p for p in parts}
    _supports(parts, by)
    _tips(by)
    _plate(by['Civic_Rear_LicensePlate'], by['Civic_Rear_LicensePlate_Frame'])
    _lamp_prisms(by)
    _vent_details(by)
    _wing(by)
    _blade_return(by['Civic_Rear_Bumper'])
    for p in parts:
        if p.name.startswith(('Civic_Taillamp_', 'Civic_Hatch_', 'Civic_Rear_Bumper',
                              'Civic_Rear_Diffuser', 'Civic_Body_Shell_RearQuarter_')):
            if 'Lift_Rod' in p.name:
                continue
            if p.name in ('Civic_Hatch_Reveal', 'Civic_Hatch_Weatherstrip_Body'):
                _deform(p, _jamb)
            else:
                _deform(p, _tail)
        elif p.name.startswith(('Civic_Body_Shell_Cargo_',)):
            _deform(p, _jamb)
    _polish(by)
    _seals(by)


def _bead(p, pts, normal, width, rise, count=10):
    """Sweep a half-oval profile against a backing surface."""
    pts = np.array(pts)
    tangent = _unit(np.gradient(pts, axis=0))
    side = _unit(np.cross(tangent, normal))
    outward = _unit(np.cross(side, tangent))
    t = np.linspace(-np.pi/2, np.pi/2, count)[None, :, None]
    across = side[:, None]*np.sin(t)
    crown = outward[:, None]*np.cos(t)
    positions = pts[:, None] + width*across + rise*crown
    normals = _unit(across/width + crown/rise)
    idx = np.arange(len(pts)*count).reshape(-1, count)
    a = idx[:-1, :-1].ravel()
    f = np.vstack((np.c_[a, a+1, a+count], np.c_[a+1, a+count+1, a+count]))
    # Flat closing faces at the ends of each stroke.
    pts, n = positions.reshape(-1, 3), normals.reshape(-1, 3)
    for sign, end in ((-1, 0), (1, -1)):
        row = np.arange(count) + len(pts)
        pts = np.vstack((pts, positions[end]))
        n = np.vstack((n, np.tile(sign*tangent[end], (count, 1))))
        cap = np.c_[np.full(count-2, row[0]), row[1:-1], row[2:]]
        f = np.vstack((f, cap if sign > 0 else cap[:, ::-1]))
    a, b, c = pts[f].transpose(1, 0, 2)
    flip = (np.cross(b-a, c-a)*n[f].sum(1)).sum(1)<0
    f[flip] = f[flip, ::-1]
    _add(p, pts, n, f)


def _plate(plate, frame):
    # Honda's body-color demonstration plate (view-27), face tilted 13.16 deg.
    # Raised lettering on the original moving panel also follows repainting.
    glyphs = [
        [[(-13,-28),(-2,28),(2,28),(13,-28)], [(-9,-7),(9,-7)]],
        [[(-11,-28),(-11,28)], [(-11,28),(3,28),(9,26),(12,21),(12,9),(9,3),
          (2,1),(-11,1)], [(-10,1),(3,1),(10,-2),(13,-7),(13,-19),(10,-25),(4,-28),(-11,-28)]],
        [[(-9,20),(1,28),(1,-28)],[(-11,-28),(12,-28)]],
        [[(-12,16),(-12,21),(-8,26),(-2,28),(4,28),(10,25),(12,20),
          (12,12),(10,6),(-10,-19),(-12,-25),(-12,-28),(13,-28)]],
        [[(-11,19),(-9,24),(-4,28),(4,28),(10,25),(13,19),(13,11),(10,5),
          (3,1),(-3,1)],[(2,1),(9,-2),(13,-8),(13,-19),(10,-25),(4,-28),
          (-4,-28),(-10,-24),(-12,-18)]],
        [[(7,-28),(7,28),(5,28),(-13,-9),(-13,-11),(14,-11)]],
        [[(12,28),(-10,28),(-12,3),(-5,7),(4,7),(10,4),(12,-1),
          (12,-19),(10,-24),(4,-28),(-4,-28),(-10,-24),(-12,-18)]]
    ]
    n = _unit(np.array([-1., .23385, 0.]))
    up = np.array([n[1], -n[0], 0])
    center = np.array([.23385*764 - 2288.62, 764., 0.])
    # Seat the backing behind the stamped sheet, leaving a 2–3 mm black
    # edge instead of the broad raised black picture frame on the old plate.
    v = frame.v - center
    frame.v += (np.outer(v @ up, up)*-.075 + np.outer(v[:, 2], [0,0,-.035])
                - 3.8*n)
    # The four span triangles had inherited tilted corner normals from the
    # rolled rim, which gave the flat face an artificial reflective bulge.
    tris = plate.v[plate.f]
    cross = np.cross(tris[:, 1]-tris[:, 0], tris[:, 2]-tris[:, 0])
    plate.n[plate.f[(cross@n)>10000]] = n
    plate.n[plate.f[(cross@n)<-10000]] = -n
    for column, glyph in enumerate(glyphs):
        for stroke in glyph:
            x, y = np.array(stroke).T
            pts = center + y[:, None]*up + np.outer(x+36*(column-3), [0,0,1])
            _bead(plate, pts, n, 3.2, 2.4)


def _vent_details(by):
    bumper = by['Civic_Rear_Bumper']
    # The slot in P24 region 60 continues round the top of the bumper.
    # Interpolate the actual painted recess so the insert follows its bed.
    from scipy.interpolate import LinearNDInterpolator
    x, y, z = bumper.v.T
    mask = (z < -800) & (x > -2015) & (x < -1800) & (y > 389) & (y < 670)
    surface = LinearNDInterpolator(bumper.v[mask, :2], -z[mask])
    path = np.array([[-1865,437], [-1886,487], [-1907,538], [-1927,584],
                     [-1936,599], [-1946,611], [-1957,619], [-1968,623], [-1983,627]])
    stations = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    xy = np.stack([np.interp(np.linspace(0, stations[-1], 70), stations, col)
                   for col in path.T], axis=1)
    from scipy.ndimage import gaussian_filter1d
    width = gaussian_filter1d(surface(xy), 2, mode='nearest')
    for side, sign in [('L', -1), ('R', 1)]:
        frame = by['Civic_Rear_Bumper_Vent_Frame_' + side]
        _bead(frame, np.c_[xy, sign*(width+3.1)], [-.53, 0, sign*.85], 6.1, 3.1)
        blade = by['Civic_Rear_Bumper_Vent_Blade_' + side]
        def taper(v):
            out = v.copy()
            a = sign*v[:, 2]
            # Slim the painted L-shaped double return, keeping the inside tip.
            top = _ease(v[:, 1], 562, 627)
            out[:, 2] -= .53*top*(a - 711)*sign
            out[:, 1] -= .26*_ease(a, 502, 660)*_ease(v[:, 1], 584, 548)*(v[:, 1]-531)
            return out
        _deform(blade, taper)
    # The two rectangular backing sheets of the diffuser broke through
    # the blue returns below the vents. Tuck them behind the entire lip.
    band = by['Civic_Rear_Diffuser_Band']
    x, y, z = band.v.T
    grid = (np.abs(z)-260)*11/210
    sheet = ((np.abs(grid - np.rint(grid)) < .004) & (x > -2211) & (x < -2198)
             & (y > 394) & (y < 509))
    band.v[sheet, 0] += 49.


def _wing(by):
    for side in ('L', 'R'):
        pylon = by['Civic_Rear_Wing_Pylon_' + side]
        def base(v):
            out = v.copy()
            # Pylon feet land on the side frames just ahead of the lamp tips.
            # Keep the long, shallow facets at the forward edge planar.
            out[:, 0] += 43*_ease(-v[:, 0], 1880, 1960)*_ease(v[:, 1], 1110, 1032)
            return out
        _deform(pylon, base)
        boot = by['Civic_Rear_Wing_End_Boot_' + side]
        def fair(v):
            out = v.copy()
            out[:, 0] += 13*_ease(-v[:, 0], 2050, 2098)
            return out
        _deform(boot, fair)


def _blade_return(p):
    """Align the lower, outboard returns with the skin behind the arch.

    The side wall and lower painted blade are separate sheets in the
    bumper primitive. Keep the two sheets clear down to the rolled edge.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    v, ix = np.unique(p.v, axis=0, return_inverse=True)
    i, j, k = ix.ravel()[p.f].T
    edges = np.r_[i,j,k]
    adj = coo_matrix((np.ones(len(edges)), (edges, np.r_[j,k,i])),
                     shape=(len(v), len(v)))
    _, label = connected_components(adj, directed=False)
    label = label[ix.ravel()]
    wall, lip = np.zeros(len(label), bool), np.zeros(len(label), bool)
    for group in np.unique(label):
        idx = label == group
        a, b = p.v[idx].min(axis=0), p.v[idx].max(axis=0)
        if b[1] < 480 and a[1] < 320:
            lip |= idx
        elif a[1] < 320:
            wall |= idx

    def turn(v):
        x, y, z = v.T
        out = v.copy()
        lap = _ease(y, 420, 374)*_ease(-x, 1840, 1935)
        out[:, 2] += np.sign(z)*lap*(8*lip - 19*wall)
        out[:, 0] += lip*_ease(x, -1988, -1895)*15
        return out
    _deform(p, turn)
    # Photograph 27 shows the blue return progressively darkening under
    # each outlet, then a short highlight along the outer fold.
    x, y, z = p.v.T
    edge = 349 + 101*_ease(np.abs(z), 545, 382)
    upper = np.interp(np.abs(z), [358,435,560,860], [474,472,411,408])
    p.shade = np.ones(len(x))
    p.shade[lip] = (1 - .72*_ease(y, edge+4, upper-4) -
                    .43*_ease(y, edge+2, edge-19))[lip]


def _polish(by):
    """Smooth small reflection ripples while retaining folds and rolled hems."""
    from scipy.spatial import cKDTree

    def fair(p, weight, radius, sigma):
        ids = np.flatnonzero(weight > .01)
        v, n = p.v[ids], p.n[ids]
        d, j = cKDTree(v).query(v, k=min(54,len(ids)))
        angular = np.sum((n[:,None]-n[j])**2, axis=-1)
        w = np.exp(-.5*((d/radius)**2 + angular/sigma**2))
        avg = _unit(np.einsum('ij,ijk->ik', w, n[j]))
        p.n[ids] = _unit(n + (avg-n)*weight[ids, None])

    p = by['Civic_Rear_Bumper']
    x, y, z = p.v.T
    outer = _ease(np.abs(z), 490, 780)
    fair(p, .93*outer, 19, .45)
    fair(p, .90*outer*_ease(y, 507, 420), 17, .50)
    for side in ('L', 'R'):
        p = by['Civic_Body_Shell_RearQuarter_'+side]
        x, y, _ = p.v.T
        fair(p, .92*_ease(-x, 1510, 1650)*_ease(y, 586, 718), 18, .34)
    for name in ('Civic_Hatch_Panel', 'Civic_Rear_Diffuser_Band', 'Civic_Roof_Spoiler'):
        p = by[name]
        fair(p, np.full(len(p.v), .84), 12, .29)


def _seals(by):
    """Continue the recessed black returns behind the lamp and diffuser."""
    def ribbon(part, stations, side, height):
        line = np.asarray(stations, float)
        line[:, 2] *= side
        pts = np.vstack((line, line + [0, height, 0]))
        k = len(line)
        a = np.arange(k-1)
        f = np.vstack((np.c_[a,a+1,a+k], np.c_[a+k,a+1,a+k+1]))
        if side < 0:
            f = f[:, ::-1]
        normal = _unit(np.cross(np.gradient(line, axis=0)*side, [0,1,0]))
        _add(part, pts, np.vstack((normal, normal)), f)
    for side, sign in [('L', -1), ('R', 1)]:
        ribbon(by['Civic_Taillamp_Quarter_Seal_'+side],
               [(-1998,715,529), (-1993,720,587), (-1973,732,640),
                (-1941,739,695), (-1882,756,747), (-1805,778,776)], sign, 51)
        ribbon(by['Civic_Rear_Diffuser_Band'],
               [(-2195,317,359), (-2194,289,436), (-2188,286,501),
                (-2140,289,596), (-2066,285,703), (-1985,283,795),
                (-1921,280,837)], sign, 77)


def _lamp_prisms(by):
    """Mold the triangular side reflector and vertical vent reflector flutes."""
    for side, sign in [('L',-1), ('R',1)]:
        lamp = by['Civic_Taillamp_Reflector_'+side]
        # Very shallow vertical facets pick up different highlights as the
        # viewer moves. Keep them behind the existing clear outer cover.
        sidewall = lamp.v[:, 0] > -1900
        facet = np.cos(lamp.v[sidewall, 0]*2*np.pi/8.)
        lamp.n[sidewall] = _unit(lamp.n[sidewall] + np.outer(facet, [.34,.19,0]))
        lamp.colors = np.full(lamp.v.shape, 255, 'u1')
        lamp.colors[sidewall] = np.round(100 + 50*facet[:, None]).astype('u1')
        # Add a short stack of internal return flutes to the rear stop lamp.
        # Its blank smoked lens was almost black even seen from straight back.
        cells = by['Civic_Hatch_HighMount_StopLamp_LEDs']
        for z in sign*np.arange(10., 112., 14.):
            pts = [[-2118.5, 1059, z], [-2118.6, 1065, z], [-2118.5, 1076, z]]
            _bead(cells, pts, [-1,0,0], 4.5, .7, count=6)
        reflector = by['Civic_Rear_Bumper_Vent_Reflector_'+side]
        a = reflector.v[:, 1]
        reflector.n = _unit(reflector.n + np.outer(.19*np.cos(a*2*np.pi/12.), [0,1,0]))
