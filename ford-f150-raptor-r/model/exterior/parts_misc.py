"""Flares, wheel-well liners, mirrors, running boards, handles, fuel door, fender vents, hood extractor, cowl, wipers, decals."""
import numpy as np, bpy, bmesh
from geo import pchip, resample, spline
from mk import Surf, outline_panel, make_obj, grid_obj, mirror_y, extrude_profile, inside
from parts_front import rrect
import design as D

PAINT = 'Mat_Rapid_Red_Paint'

# The sheet metal cutouts (D.FLARE_*) sit behind the wide black moldings.
# Back-project the visible shoulders and lip edges independently in Ford
# frames 13/31. The three-quarter views constrain the rolled cross section.
FRONT_OUTER = [(1.175, .505), (1.182, .650), (1.214, .786), (1.276, .948), (1.342, 1.041),
               (1.430, 1.122), (1.554, 1.188), (1.699, 1.229), (1.839, 1.240), (1.975, 1.231),
               (2.072, 1.207), (2.158, 1.170), (2.229, 1.120), (2.290, 1.051),
               (2.322, .985), (2.379, .852)]
FRONT_INNER = [(1.291, .505), (1.310, .702), (1.339, .786), (1.374, .859), (1.433, .932),
               (1.507, .993), (1.600, 1.051), (1.701, 1.086), (1.824, 1.101),
               (1.935, 1.093), (2.036, 1.065), (2.128, 1.017), (2.202, .946), (2.264, .852)]
REAR_OUTER = [(-1.236, .560), (-1.250, .713), (-1.282, .830), (-1.339, .958), (-1.411, 1.057),
              (-1.506, 1.129), (-1.619, 1.190), (-1.741, 1.230), (-1.868, 1.246),
              (-2.015, 1.229), (-2.136, 1.192), (-2.243, 1.130), (-2.336, 1.051),
              (-2.411, .936), (-2.465, .813), (-2.491, .705)]
REAR_INNER = [(-1.354, .560), (-1.374, .717), (-1.416, .830), (-1.482, .928), (-1.566, 1.007),
              (-1.673, 1.058), (-1.760, 1.085), (-1.859, 1.095), (-1.968, 1.080),
              (-2.060, 1.052), (-2.159, 1.000), (-2.242, .937), (-2.300, .849), (-2.351, .705)]


def _flare_marker(col, front, surface):
    """Nest a bordered, smoked side lamp on the curved shoulder of each flare."""
    label = 'Front' if front else 'Rear'
    base = f'RaptorR_{label}_SideMarker'
    z0, z1 = (.861, .984) if front else (.818, .938)

    def lens(name, bounds, offset, mat):
        u0, u1, bottom, top = bounds
        # Intersect each rail of the sweep with the two horizontal lamp edges.
        # Following the actual molded surface keeps the lens tight at oblique angles.
        rails = []
        for u in np.linspace(u0, u1, 13):
            p = surface(u)[::-1]
            p = p[:1 + np.argmax(p[:, 2])]
            z = np.linspace(bottom, top, 12)
            x = np.interp(z, p[:, 2], p[:, 0])
            y = np.interp(z, p[:, 2], p[:, 1])
            rails.append(np.stack([x, y + offset, z], 1))
        ob = grid_obj(name + '_L', np.array(rails), mat=mat, collection=col, outward=(0, 1, 0))
        mirror_y(ob, name + '_R')

    lens(base + '_Socket', (.038, .502, z0, z1), .002, 'Mat_Eng_Smooth_BlackPlastic')
    lens(base + '_Rim', (.085, .458, z0+.010, z1-.010), .003, 'Mat_Exhaust_Tip_SatinBlack')
    lens(base, (.117, .421, z0+.014, z1-.014), .004,
         'Mat_Taillight_Clear_Accent' if front else 'Mat_Gloss_Black_Pillar')
    if not front:
        lens(base + '_Guide', (.157, .205, z0+.022, z1-.022), .005, 'Mat_Taillight_Clear_Accent')


def flare(col, name, outer, inner, hub_x, yout=D.FLARE_Y_OUT, yout_fn=None):
    """Molded arch with a shoulder, a crisp continuous highlight and a rolled return."""
    front = hub_x > 0
    satin = bpy.data.materials.get('Mat_Fender_Flare_Satin')
    if satin and satin.use_nodes:
        bs = satin.node_tree.nodes.get('Principled BSDF')
        bs.inputs['Base Color'].default_value = (.014, .015, .016, 1)
        bs.inputs['Roughness'].default_value = .445
        bs.inputs['Specular IOR Level'].default_value = .26
    outer, inner = (FRONT_OUTER, FRONT_INNER) if front else (REAR_OUTER, REAR_INNER)
    O, I = spline(outer, 152), spline(inner, 152)
    yb = D.Y_SIDE(O[:, 0], O[:, 1]) - .001
    yo = np.full(len(I), yout) if yout_fn is None else yout_fn(I[:, 0])
    # Begin the return behind the sheet, then bring the shoulder up to the
    # published 87-inch width. Ford's bright line is a break in curvature.
    section = pchip([0, .020, .07, .19, .39, .50, .535, .55, .565, .62, .85, .97, 1],
                    [0, .087, .228, .468, .800, .960, .996, 1, .999, .992, .947, .901, .840])

    def surface(t):
        edge = O + (I - O) * t
        return np.stack([edge[:, 0], yb + (yo - yb) * section(t), edge[:, 1]], 1)

    rings = [surface(t) for t in (0, .008, .02, .04, .07, .12, .19, .29, .39, .46, .50,
                                  .525, .535, .55, .565, .582, .62, .74, .85, .92, .97, .99, 1)]
    radial = I - [hub_x, D.HUB_Z + .068]
    radial /= np.linalg.norm(radial, axis=1, keepdims=True)
    for distance, depth in ((-.001, .004), (.001, .012), (.012, .050), (.030, .129)):
        xz = I + radial * distance
        rings.append(np.stack([xz[:, 0], yb + .84*(yo-yb) - depth, xz[:, 1]], 1))
    ob = grid_obj(name + '_L', np.stack(rings, 1), mat='Mat_Fender_Flare_Satin',
                  collection=col, outward=(0, 1, 0))
    _flare_marker(col, front, surface)
    return ob, mirror_y(ob, name + '_R')

def liner(col, name, inner, hub_x, y0=0.40, y1=1.06):
    I = spline(FRONT_INNER if hub_x > 0 else REAR_INNER, 112)
    cz = D.HUB_Z + 0.068
    rows = []
    for (xi, zi) in I:
        rx, rz = xi - hub_x, zi - cz; rl = np.hypot(rx, rz); rx /= rl; rz /= rl
        rows.append([(xi + rx * 0.02, y, zi + rz * 0.02) for y in np.linspace(min(y1, 1.018), y0, 8)])
    ob = grid_obj(name + '_L', np.array(rows), mat='Mat_Trim_Matte_Black', collection=col,
                  outward=lambda p: np.stack([hub_x - p[:, 0], np.zeros(len(p)), D.HUB_Z + 0.068 - p[:, 2]], 1))
    return ob, mirror_y(ob, name + '_R')

def mirrors(col):
    """Trapezoid glass, swept painted shell and two-piece arm, Ford frames 04, 07, 13 and 19."""
    parts = []
    black, rubber = 'Mat_Grille_Charcoal_Black', 'Mat_Eng_Smooth_BlackPlastic'
    angles = np.linspace(0, 2*np.pi, 96, endpoint=False)
    # Rounded glass with a clipped inboard bottom corner. The glass normal
    # points aft and inboard. The painted nose gradually loses this rake.
    c, s = np.cos(angles), np.sin(angles)
    u = np.sign(c) * abs(c)**.44
    v = np.sign(s) * abs(s)**.44
    inset = .059 * ((1-v)*.5)**1.5 * ((1-u)*.5)**2

    def ring(x, width, height, yaw, dz=0):
        y = 1.090 + (u * .125 + inset) * width
        z = 1.451 + v * .095 * height + dz
        return np.stack([x - yaw*(y-1.090), y, z], 1)

    def shell(name, rings, mat, flip):
        parts.append(grid_obj('RaptorR_Mirror_' + name + '_FL', np.array(rings), mat=mat,
                              collection=col, closed_v=True, outward=None, flip=flip))

    rear = ring(.897, 1, 1, .406)
    glass = ring(.899, .880, .821, .406)
    shell('GlassBezel', [rear, ring(.892, .997, .997, .406), ring(.889, .973, .973, .406),
                         ring(.889, .913, .865, .406), ring(.891, .888, .830, .406), glass], black, False)
    center = glass.mean(0)
    n = len(angles)
    parts.append(make_obj('RaptorR_Mirror_Glass_FL', np.vstack([glass, center]),
                          [(i, n, (i+1) % n) for i in range(n)], mat='Mat_Mirror_Chrome_Glass', collection=col))
    lip = ring(.904, 1.001, 1, .400)
    shell('HousingLower', [rear, lip], rubber, True)
    painted = [lip, ring(.908, 1.009, 1.003, .398), ring(.922, 1.012, 1, .384),
               ring(.944, 1.005, .989, .335), ring(.964, .988, .978, .264),
               ring(.985, .954, .967, .196), ring(1.002, .901, .950, .136)]
    shell('Cap', painted, PAINT, True)
    nose = [painted[-1], ring(1.018, .838, .914, .084), ring(1.028, .763, .854, .060),
            ring(1.035, .670, .734, .042), ring(1.038, .516, .544, .030),
            ring(1.040, .30, .32, .020), ring(1.041, 0, 0, 0)]
    shell('Nose', nose, PAINT, True)

    # The signal is vertical, wrapping around the outboard corner next to
    # the glass. Interpolate through the actual shell for each horizontal rib.
    def strip(name, rings, lo, hi, offset, mat):
        p = []
        for r in rings:
            outer = np.vstack([r[-24:], r[:25]])
            z = np.linspace(lo, hi, 16)
            x = np.interp(z, outer[:, 2], outer[:, 0])
            y = np.interp(z, outer[:, 2], outer[:, 1])
            p.append(np.stack([x, y+offset, z], 1))
        parts.append(grid_obj('RaptorR_Mirror_' + name + '_FL', np.array(p), mat=mat,
                              collection=col, outward=(0, 1, 0)))
    strip('TurnSignal', painted[:4], 1.375, 1.463, .0025, 'Mat_Taillight_Clear_Accent')
    for i, z in enumerate(np.linspace(1.390, 1.451, 5)):
        strip(f'SignalRib{i}', painted[1:4], z-.0025, z+.0025, .0035, 'Mat_Exhaust_Tip_SatinBlack')

    def bracket(name, shape, y, depth, bevel, mat=black):
        parts.append(extrude_profile('RaptorR_Mirror_' + name + '_FL', shape, 'y', depth,
                                     origin=(0, y, 0), mat=mat, bevel=bevel, segments=4, collection=col))
    bracket('Sail', [(.987, 1.337), (1.139, 1.348), (1.148, 1.412), (1.080, 1.503),
                     (1.027, 1.529), (.987, 1.500)], .905, .067, .009)
    bracket('Arm', [(.983, 1.373), (1.066, 1.383), (1.077, 1.464), (.985, 1.466)], .951, .145, .009)
    bracket('ArmJoint', rrect(.971, 1.072, 1.383, 1.464, .009), 1.096, .056, .005)
    bracket('PuddleLamp', rrect(.903, .990, 1.344, 1.381, .014), 1.110, .057, .010, rubber)
    bracket('SpotLens', rrect(.928, .964, 1.342, 1.349, .003), 1.124, .027, .002, 'Mat_Taillight_Clear_Accent')
    return {'L': parts, 'R': [mirror_y(p, p.name.replace('_FL', '_FR')) for p in parts]}

def running_boards(col):
    out = []
    for s, nm in ((1, 'L'), (-1, 'R')):
        rows = []
        for x in np.linspace(-1.12, 1.12, 40):
            taper = 1 - 0.6 * np.clip((abs(x) - 0.98) / 0.14, 0, 1)
            rows.append([(x, s * 0.90, 0.535), (x, s * (0.90 + 0.18 * taper), 0.538), (x, s * (0.90 + 0.19 * taper), 0.522),
                         (x, s * (0.90 + 0.175 * taper), 0.500), (x, s * 0.90, 0.498)])
        out.append(grid_obj(f'RaptorR_RunningBoard_{nm}', np.array(rows), mat='Mat_Running_Board_CastBlack', collection=col, flip=(s < 0)))
        # rocker panel molding (black) below the doors
        rows = []
        for x in np.linspace(-1.15, 1.17, 40):
            yb = D.Y_SIDE(np.array([x]), np.array([0.556]))[0]
            rows.append([(x, s * (yb - 0.004), 0.556), (x, s * (yb - 0.012), 0.530), (x, s * (yb - 0.06), 0.505)])
        out.append(grid_obj(f'RaptorR_Body_Cab_Rocker_{nm}', np.array(rows), mat='Mat_Trim_Matte_Black', collection=col, flip=(s < 0)))
    return out

def handles(col):
    """Body-color pulls, recessed thumb wells, key cylinder and entry sensors."""
    out = []
    pocket = bpy.data.materials.get(PAINT)
    if pocket:
        pocket = pocket.copy()
        pocket.name = 'Mat_Handle_Recess'
        bs = pocket.node_tree.nodes.get('Principled BSDF')
        bs.inputs['Base Color'].default_value = (.102, .002, .004, 1)
        bs.inputs['Roughness'].default_value = .38
        bs.inputs['Coat Weight'].default_value = .16

    for nm, (x0, x1) in (('F', (.026, .292)), ('R', (-.973, -.709))):
        mid = (x0 + x1) / 2
        half = (x1 - x0) / 2
        def pull(x, z):
            bow = np.clip(1 - ((x - mid) / half) ** 4, 0, 1)
            crown = np.clip(1 - ((z - 1.233) / .025) ** 2, 0, 1)
            return D.Y_SIDE(x, z) + .008 + .028 * bow + .004 * crown
        handle = outline_panel(f'RaptorR_Door_Handle_{nm}_L', rrect(x0, x1, 1.210, 1.256, .010),
                               Surf('side', pull), h=.006, bnd=.003, hem=.017, roll=.008,
                               mat=PAINT, collection=col)
        cup = outline_panel(f'RaptorR_Door_HandleCup_{nm}_L', rrect(mid-.063, mid+.063, 1.183, 1.282, .029),
                            Surf('side', lambda x, z: D.Y_SIDE(x, z)+.002), h=.007, bnd=.003,
                            hem=.003, roll=.003, mat=pocket, collection=col)
        for part in (handle, cup):
            out.append((part, mirror_y(part, part.name[:-1] + 'R')))
        if nm == 'F':
            key = [(x0+.035+.009*np.cos(t), 1.233+.009*np.sin(t)) for t in np.linspace(0, 2*np.pi, 28, endpoint=False)]
            outline_panel('RaptorR_Door_Handle_F_L_Lock', key, Surf('side', pull), offset=.001,
                          h=.003, bnd=.0015, hem=.002, roll=.001, mat='Mat_Chrome_Hardware', collection=col)
            sensor = outline_panel('RaptorR_Door_Handle_F_L_Sensor', rrect(x1-.062, x1-.044, 1.228, 1.238, .003),
                                   Surf('side', pull), offset=.001, h=.003, bnd=.0015, hem=.001,
                                   roll=.001, mat='Mat_Grille_Charcoal_Black', collection=col)
            mirror_y(sensor, 'RaptorR_Door_Handle_F_R_Sensor')
    return out

def fuel_door(col):
    ang = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    P = [(-1.375 + 0.080 * np.cos(a), 1.205 + 0.080 * np.sin(a)) for a in ang]
    S = Surf('side', lambda x, z: D.Y_SIDE(x, z) + 0.001)
    return outline_panel('RaptorR_Fuel_Door', P, S, h=0.015, hem=0.010, roll=0.003, mat=PAINT, collection=col)

def fender_vents(col):
    """Rear-facing extractor with a raised leading blade and a recessed, louvered throat."""
    parts = []
    def layer(label, path, height, mat, roll=.003):
        # The lip overlaps the roll at the top of the fender.
        def base(x, z):
            t = np.clip((z-D.Z_SHOULDER(x))/.060, 0, 1)
            return D.Y_SIDE(x, z) - .060*(1-np.sqrt(1-t*t)) + height
        ob = outline_panel('RaptorR_Fender_Vent_' + label + '_L', path, Surf('side', base),
                           h=.006, bnd=.0025, hem=height+.002, roll=roll, mat=mat, collection=col)
        parts.append((ob, mirror_y(ob, ob.name[:-1] + 'R')))

    bezel = [(1.224, 1.284), (1.317, 1.285), (1.345, 1.292), (1.454, 1.355),
             (1.481, 1.364), (1.574, 1.370), (1.618, 1.399), (1.607, 1.407),
             (1.386, 1.407), (1.351, 1.403), (1.328, 1.392), (1.216, 1.295)]
    layer('Bezel', bezel, .009, 'Mat_Grille_Charcoal_Black')
    layer('Throat', [(1.259, 1.297), (1.305, 1.299), (1.416, 1.393), (1.366, 1.393)],
          .010, 'Mat_Eng_Smooth_BlackPlastic')
    layer('Blade', [(1.312, 1.295), (1.341, 1.301), (1.456, 1.366), (1.568, 1.377),
                    (1.600, 1.398), (1.430, 1.398), (1.412, 1.389)], .022, 'Mat_Fender_Flare_Satin')
    layer('TrailingLip', [(1.228, 1.296), (1.258, 1.296), (1.365, 1.394), (1.338, 1.389)],
          .018, 'Mat_Fender_Flare_Satin')
    for i, z in enumerate(np.linspace(1.307, 1.382, 5)):
        x = 1.259 + 1.13*(z-1.297)
        layer(f'Louver{i}', [(x, z), (x+.055, z), (x+.060, z+.004), (x+.005, z+.004)],
              .014, 'Mat_Trim_Matte_Black', .001)
    return parts

def hood_extractor(col):
    """Raptor R power-dome heat extractor: four vented pods at the rear of the dome."""
    out = []
    for yc, w in ((-0.345, 0.150), (-0.115, 0.170), (0.115, 0.170), (0.345, 0.150)):
        xs = np.linspace(1.292, 1.640, 22); ys = np.linspace(yc - w / 2, yc + w / 2, 15)
        P = np.zeros((len(xs), len(ys), 3))
        for i, x in enumerate(xs):
            for j, y in enumerate(ys):
                zb = D.Z_HOOD(np.array([x]), np.array([y]))[0]
                ty = 1 - ((y - yc) / (w / 2)) ** 4
                tx = np.clip((x - 1.292) / 0.05, 0, 1) * np.clip((1.640 - x) / 0.22, 0, 1) ** 0.7
                P[i, j] = (x, y, zb + 0.003 + 0.010 * max(ty, 0) * tx)
        out.append(grid_obj('RaptorR_Hood_Extractor_Pod', P, mat='Mat_Hood_Extractor_SatinGray', collection=col))
        # rear-facing vent mouth (dark)
        rows = []
        for y in np.linspace(yc - w * 0.38, yc + w * 0.38, 9):
            zb = D.Z_HOOD(np.array([1.300]), np.array([y]))[0]
            rows.append([(1.296, y, zb + 0.004), (1.298, y, zb + 0.013)])
        out.append(grid_obj('RaptorR_Hood_Extractor_Vent', np.array(rows), mat='Mat_Grille_Charcoal_Black', collection=col))
    return out

def cowl_and_wipers(col):
    out = []
    rows = []
    # Recess the water channel beneath the rear hem of the hood. A flat
    # bridge to the glass crosses the swept path as the hood opens.
    for y in np.linspace(-.842, .842, 71):
        xb = D.WS_BASE_X(abs(y)); zb = D.WS_BASE_Z(abs(y))
        rows.append([(D.HOOD_REAR_X - .002, y, 1.438), (1.239, y, 1.438),
                     (xb + .005, y, 1.441), (xb, y, 1.449), (xb, y, zb)])
    out.append(grid_obj('RaptorR_Cowl_Grille', np.array(rows), mat='Mat_Trim_Matte_Black', collection=col))
    for (y0, y1) in ((-0.80, -0.05), (0.02, 0.62)):
        pts = []
        for t in np.linspace(0, 1, 12):
            y = y0 + (y1 - y0) * t; xb = D.WS_BASE_X(abs(y)) - 0.03 * t; zb = D.WS_BASE_Z(abs(y)) + 0.04 * t + 0.008
            pts.append((xb, y, zb))
        P = np.array([[p, p + np.array([-0.012, 0, 0.014])] for p in pts])
        out.append(grid_obj('RaptorR_Cowl_WiperBlade', P, mat='Mat_Trim_Matte_Black', collection=col))
    return out

def _vinyl(mat):
    """Match the charcoal print and muted orange under the studio's lights."""
    material = bpy.data.materials.get(mat)
    if not material or not material.use_nodes:
        return
    tree = material.node_tree
    bs = next(n for n in tree.nodes if n.type == 'BSDF_PRINCIPLED')
    tex = next(n for n in tree.nodes if n.type == 'TEX_IMAGE')
    tint = tree.nodes.new('ShaderNodeMix')
    tint.data_type = 'RGBA'
    tint.location = (-270, 340)
    tint.blend_type = 'MULTIPLY'
    tint.inputs[0].default_value = 1
    tint.inputs[7].default_value = (.26, .25, .26, 1)
    tree.links.new(tex.outputs['Color'], tint.inputs[6])
    tree.links.new(tint.outputs[2], bs.inputs['Base Color'])
    alpha = tree.nodes.new('ShaderNodeMath')
    alpha.location = (-270, 100)
    alpha.operation = 'MULTIPLY'
    alpha.inputs[1].default_value = .83
    tree.links.new(tex.outputs['Alpha'], alpha.inputs[0])
    tree.links.new(alpha.outputs[0], bs.inputs['Alpha'])
    bs.inputs['Specular IOR Level'].default_value = .18


def decal(col, name, mat, outline, side, uv):
    """Wrap the film to the body curvature with a paint reveal around lamps."""
    s = 1 if side == 'L' else -1
    surface = Surf('side', lambda x, z: s * (D.Y_SIDE(x, z) + .0013), sign=s)
    ob = outline_panel(name, outline, surface, h=.014, hem=0, mat=mat, collection=col)
    me = ob.data
    uvl = me.uv_layers.new(name='UVMap')
    for loop in me.loops:
        co = me.vertices[loop.vertex_index].co
        uvl.data[loop.index].uv = uv(co.x, co.z)
    return ob


def decals(col):
    # The upper script is almost upright. Use separate horizontal scales for
    # script and striped R, with the transition inside the unprinted gutter.
    def bedside(x, z):
        top = min(1., max(0., (z - 1.250) / .012))
        script = (-x - 1.707) / 1.091
        stripe = (-x - 1.781) / 1.123
        u = stripe + (script - stripe)*top
        if side == 'R':
            u = 1 - u
        u += .255*(z-1.324)*top + .155*(z-1.110)*(1-top)
        v = float(np.interp(z, [.844, 1.245, 1.265, 1.392], [.015, .761, .790, .997]))
        return min(.992, max(.008, u)), v

    # Trim the film before the angled lamp recess and along the full crown
    # of each arch. The passenger-side lettering stays readable from outside.
    bed = [(-1.760, 1.392), (-2.650, 1.392), (-2.650, 1.203), (-2.663, 1.161),
           (-2.713, 1.084), (-2.794, .985), (-2.841, .941), (-2.898, .923),
           (-2.938, .923), (-2.938, .851), (-2.449, .851)]
    rear = spline(REAR_OUTER, 200)
    bed.extend((x, z) for x, z in rear[::-1] if -2.449 < x < -1.760)
    front = spline(FRONT_OUTER, 200)
    fender = [(1.203, .790), (1.199, 1.241), (1.798, 1.241)]
    fender.extend((x, z) for x, z in front[::-1] if x < 1.798 and z > .790)

    out = []
    _vinyl('Mat_Graphic_Fender_Dash')
    for side in ('L', 'R'):
        mat = f'Mat_Graphic_Bedside_R_{side}'
        _vinyl(mat)
        out.append(decal(col, f'RaptorR_Graphic_Bedside_{side}', mat, bed, side, bedside))
        out.append(decal(col, f'RaptorR_Graphic_Fender_F{side}', 'Mat_Graphic_Fender_Dash',
                         fender, side, lambda x, z: (.975 - 1.59*(x-1.199), .024 + 2.12*(z-.790))))
    return out

def hood_decal(col):
    HS = Surf('top', lambda x, y: D.Z_HOOD(x, y) + 0.0015)
    P = [(1.645, -0.44), (2.40, -0.38), (2.40, 0.38), (1.645, 0.44)]
    ob = outline_panel('RaptorR_Graphic_Hood', P, HS, h=0.03, hem=0.0, hem_outer=False, mat='Mat_Graphic_Hood_PowerDome', collection=col)
    me = ob.data; uvl = me.uv_layers.new(name='UVMap')
    for poly in me.polygons:
        for li in poly.loop_indices:
            co = me.vertices[me.loops[li].vertex_index].co
            uvl.data[li].uv = (-1.129 * co.y + 0.504, 0.781 * co.x - 1.007)
    return ob
