"""Front fascia: grille, FORD letters, amber markers, headlamps with C-clamp DRL, upper cover, bumper, skid plate, tow hooks."""
import numpy as np, bpy
from geo import pchip, resample
from mk import Surf, outline_panel, make_obj, grid_obj, mirror_y, extrude_profile
import design as D

PAINT = 'Mat_Rapid_Red_Paint'
KY = 1.018   # front-view camera scale correction (official 2210/2438 mm widths)
def XF(y, z):
    """front face of the upper fascia (grille surround / lamp lenses), slightly bowed in plan"""
    # Match the leading hood contour and ease the outer corners forward
    # towards the lower cladding, as seen in the profile.
    roll = np.clip((np.abs(y) - 0.64) / 0.25, 0, 1)
    return D.X_HOOD_LIP(y) + (0.018 + 0.035 * roll**2) * np.clip((1.292 - z) / 0.342, 0, 1)
FS = lambda d=0.0: Surf('front', lambda y, z: XF(y, z) + d)

def sy(P, k=None):
    k = KY if k is None else k
    return [(p[0] * k, p[1]) for p in P]

def rrect(y0, y1, z0, z1, r, n=6):
    """rounded rectangle polygon (u=y, v=z)"""
    pts = []
    for (cy, cz, a0) in ((y1 - r, z0 + r, -np.pi / 2), (y1 - r, z1 - r, 0), (y0 + r, z1 - r, np.pi / 2), (y0 + r, z0 + r, np.pi)):
        for a in np.linspace(a0, a0 + np.pi / 2, n): pts.append((cy + r * np.cos(a), cz + r * np.sin(a)))
    return pts

def _both_sides(half):
    """Complete an outline running from the lower to the upper centreline."""
    return half + [(-y, z) for y, z in reversed(half)]


def grille(col):
    # Ford frame 04. Cross sections in metres, with the arch of the grille
    # carried through the bezels. The central spine separates two openings.
    out = {}
    face_mat = 'Mat_Grille_Charcoal_Black'
    shade = 'Mat_Eng_Crinkle_Black'
    surround = _both_sides([
        (0.580, 0.910), (0.599, 0.914), (0.653, 0.961), (0.657, 0.974),
        (0.657, 1.231), (0.592, 1.239), (0.554, 1.293)])
    upper = _both_sides([
        (0.495, 1.168), (0.522, 1.175), (0.561, 1.228), (0.520, 1.259),
        (0.359, 1.259), (0.322, 1.247)])
    lower = _both_sides([
        (0.269, 0.944), (0.319, 0.925), (0.525, 0.925), (0.578, 0.972),
        (0.529, 1.033), (0.506, 1.046)])
    out['frame'] = outline_panel('RaptorR_Front_Grille_Frame', surround, FS(-0.002),
                                 holes=[upper, lower], h=0.019, bnd=0.006, hem=0.046,
                                 roll=0.004, mat=face_mat, collection=col)
    out['back'] = outline_panel('RaptorR_Front_Grille_Backing', surround, FS(-0.075),
                                h=0.040, hem=0.0, mat=shade, collection=col)

    # Narrow horizontal webs with the vertical supports set back in shadow.
    xs = np.linspace(-0.568, 0.568, 185)
    bars = []
    for level in (0.994, 1.206):
        phase = np.cos(2 * np.pi * xs / 0.252)
        centerline = level - 0.009 * np.tanh(2.4 * phase)
        ribbon = list(zip(xs, centerline - 0.004)) + list(zip(xs[::-1], (centerline + 0.004)[::-1]))
        bars.append(outline_panel('RaptorR_Front_Grille_Bar', ribbon, FS(-0.016),
                                  h=0.012, bnd=0.004, hem=0.026, roll=0.002, mat=face_mat, collection=col))
    carrier = _both_sides([(0.544, 1.049), (0.570, 1.058), (0.573, 1.138),
                           (0.548, 1.155), (0.224, 1.155), (0.217, 1.161)])
    bars.append(outline_panel('RaptorR_Front_Grille_LetterCarrier', carrier, FS(0.003),
                              h=0.026, hem=0.020, roll=0.004, mat=shade, collection=col))
    out['bars'] = bars
    struts = []
    for y in np.linspace(-0.425, 0.425, 10):
        fin = rrect(y - 0.005, y + 0.005, 0.918, 1.273, 0.002)
        struts.append(outline_panel('RaptorR_Front_Grille_Strut', fin, FS(-0.046),
                                    h=0.015, hem=0.018, roll=0.002, mat=face_mat, collection=col))
    out['struts'] = struts

    # Letter contours from the frontal view. Each counter is open and the
    # bevel returns to the centre spine, including the notch under the R.
    letters = []
    def letter(y0, profile, counter=None):
        def place(poly):
            return [(y0 + u, 1.064 + v) for u, v in poly]
        holes = [] if counter is None else [place(counter)]
        letters.append(outline_panel('RaptorR_Front_Grille_FORD', place(profile), FS(0.018), holes=holes,
                                     h=0.014, bnd=0.003, hem=0.018, roll=0.003,
                                     mat='Mat_FORD_Letter_Face', collection=col))
    letter(-0.548, [(0, 0.008), (0.011, 0), (0.051, 0), (0.051, 0.022), (0.241, 0.022),
                    (0.245, 0.041), (0.051, 0.041), (0.051, 0.063), (0.245, 0.063),
                    (0.245, 0.084), (0.032, 0.084), (0, 0.065)])
    letter(-0.263, [(0, 0.021), (0.044, 0), (0.196, 0), (0.242, 0.021),
                    (0.242, 0.063), (0.196, 0.084), (0.044, 0.084), (0, 0.063)],
           rrect(0.041, 0.201, 0.022, 0.062, 0.003))
    letter(0.021, [(0, 0), (0.045, 0), (0.045, 0.022), (0.190, 0.022), (0.200, 0.017),
                   (0.200, 0), (0.245, 0), (0.245, 0.021), (0.221, 0.033), (0.245, 0.046),
                   (0.245, 0.063), (0.198, 0.084), (0, 0.084)],
           rrect(0.045, 0.197, 0.042, 0.063, 0.003))
    letter(0.302, [(0, 0), (0.236, 0), (0.245, 0.008), (0.245, 0.062),
                   (0.205, 0.084), (0, 0.084)],
           [(0.045, 0.022), (0.191, 0.022), (0.191, 0.054), (0.175, 0.062), (0.045, 0.062)])
    for ob in letters:
        me = ob.data
        uvl = me.uv_layers.new(name='UVMap')
        for li, loop in enumerate(me.loops):
            co = me.vertices[loop.vertex_index].co
            uvl.data[li].uv = (co.y * 15, co.z * 15)
    out['letters'] = letters
    housing = rrect(-0.030, 0.030, 0.975, 1.028, 0.009)
    out['camera'] = outline_panel('RaptorR_Front_Grille_CameraHousing', housing, FS(0.002),
                                  h=0.009, bnd=0.003, hem=0.023, roll=0.003, mat=face_mat, collection=col)
    camera_lens = [(0.010 * np.cos(a), 1.003 + 0.010 * np.sin(a))
                   for a in np.linspace(0, 2 * np.pi, 24, endpoint=False)]
    out['camera_lens'] = outline_panel('RaptorR_Front_Grille_CameraLens', camera_lens, FS(0.006),
                                       h=0.004, bnd=0.002, hem=0.005,
                                       mat='Mat_Gloss_Black_Pillar', collection=col)
    markers = []
    for yc in (-0.252, 0.0, 0.252):
        P = rrect(yc - 0.052, yc + 0.052, 1.268, 1.286, 0.005)
        markers.append(outline_panel('RaptorR_Front_AmberMarker', P, FS(0.003), h=0.012, bnd=0.003,
                                     hem=0.011, roll=0.003, mat='Mat_Amber_LED_DRL', collection=col))
    out['markers'] = markers
    rb = [(0.451, 0.982), (0.462, 0.982), (0.462, 0.991), (0.475, 0.991), (0.492, 0.976),
          (0.508, 0.975), (0.491, 0.992), (0.501, 0.996), (0.501, 1.004), (0.495, 1.009),
          (0.451, 1.009)]
    out['rbadge'] = outline_panel('RaptorR_Front_Grille_RBadge', rb, FS(-0.006),
                                  holes=[rrect(0.462, 0.489, 0.998, 1.003, 0.001)],
                                  h=0.005, bnd=0.0015, hem=0.012, roll=0.001,
                                  mat='Mat_Code_Orange_Accent', collection=col)
    return out


def headlamps(col):
    out = {}
    # lens outline in front view (u=y, v=z) for the left lamp (+y side)
    lens = [(0.565, 0.952), (0.860, 0.952), (0.895, 0.985), (0.905, 1.245), (0.885, 1.292), (0.565, 1.292)]
    # lens surface wraps the corner: deeper toward the outside
    def XL(y, z): return XF(y, z) + 0.004 - 0.060 * np.clip((np.abs(y) - 0.70) / 0.22, 0, 1) ** 1.6
    LS = Surf('front', XL)
    # plan curve of the lens: side face -> rounded corner -> front face (left lamp)
    from geo import spline
    fy = [0.578, 0.69, 0.79, 0.87]
    front_pts = [(float(XL(np.array([y]), np.array([1.12]))[0]), y) for y in fy]
    plan = spline([(2.232, 0.990), (2.330, 0.987), (2.420, 0.978), (2.500, 0.955), (2.536, 0.920)] + front_pts[::-1], 60)
    zt = lambda x: 1.292
    zb = pchip([2.232, 2.250, 2.280, 2.310, 2.345, 2.40, 2.70], [1.285, 1.215, 1.115, 1.030, 0.962, 0.952, 0.952])
    rows = []
    for (x, y) in plan:
        z0, z1 = float(zb(x)), zt(x)
        rows.append([(x, y, z) for z in np.linspace(z0, z1, 14)])
    P = np.array(rows)
    lensob = grid_obj('RaptorR_Headlight_Lens_L', P, mat='Mat_Headlight_Clear_Lens', collection=col)
    out['lens'] = (lensob, mirror_y(lensob, 'RaptorR_Headlight_Lens_R'))
    # dark inner housing following the same plan, 4 cm inboard
    rows = []
    for (x, y) in plan:
        z0, z1 = float(zb(x)) + 0.004, zt(x) - 0.004
        rows.append([(x - 0.035, y - 0.030 * (x < 2.55), z) for z in np.linspace(z0, z1, 10)])
    hsob = grid_obj('RaptorR_Headlight_Housing_Side_L', np.array(rows), mat='Mat_Gloss_Black_Pillar', collection=col)
    out['hside'] = (hsob, mirror_y(hsob, 'RaptorR_Headlight_Housing_Side_R'))
    # amber C-clamp continuing onto the side face (vertical leg sits at the corner)
    rows = []
    sidepts = [p for p in plan if p[0] < 2.56]
    for (x, y) in sidepts[-8:]:
        rows.append([(x - 0.006, y - 0.006, z) for z in np.linspace(1.263, 1.277, 3)])
    dsob = grid_obj('RaptorR_Headlight_AmberDRL_Side_L', np.array(rows), mat='Mat_Amber_LED_DRL', collection=col)
    out['dside'] = (dsob, mirror_y(dsob, 'RaptorR_Headlight_AmberDRL_Side_R'))
    # housing (black) behind the lens
    LH = Surf('front', lambda y, z: XL(y, z) - 0.050)
    hs = outline_panel('RaptorR_Headlight_Housing_L', sy(lens), LH, h=0.03, hem=0.0, hem_outer=False, mat='Mat_Gloss_Black_Pillar', collection=col)
    out['housing'] = (hs, mirror_y(hs, 'RaptorR_Headlight_Housing_R'))
    # DRL light guides, reflectors, projectors and blade: parts_detail.headlamp_internals
    return out

def upper_cover(col):
    """painted bumper top cover below the lamps / grille, wrapping the corners"""
    out = {}
    def XU(y, z): return XF(y, z) - 0.006 + 0.012 * np.clip((0.95 - z) / 0.08, 0, 1)
    poly = [(-0.98, 0.858), (0.98, 0.858), (0.985, 0.955), (0.905, 0.955), (0.895, 0.985), (0.860, 0.952), (0.565, 0.952),
            (0.565, 0.872), (-0.565, 0.872), (-0.565, 0.952), (-0.860, 0.952), (-0.895, 0.985), (-0.905, 0.955), (-0.985, 0.955)]
    out['cover'] = outline_panel('RaptorR_Body_Front_Valance', sy(poly), Surf('front', XU), h=0.02, hem=0.015, mat=PAINT, collection=col)
    # side wraps: painted strip from the lamp corner back to the fender/flare (left; mirrored)
    def Yw(x, z): return D.YP(np.asarray(x)) - 0.012 - 0.03 * np.clip((x - 2.50) / 0.10, 0, 1) ** 2
    wrap = [(2.330, 0.860), (2.560, 0.860), (2.600, 0.900), (2.600, 0.955), (2.335, 0.955)]
    w = outline_panel('RaptorR_Body_Front_Wrap_L', wrap, Surf('side', Yw), h=0.02, hem=0.012, mat=PAINT, collection=col)
    out['wrap'] = (w, mirror_y(w, 'RaptorR_Body_Front_Wrap_R'))
    return out

def bumper(col):
    out = {}
    steel = 'Mat_Bumper_Steel_Charcoal'
    shade = 'Mat_Eng_Crinkle_Black'
    trim = 'Mat_Grille_Charcoal_Black'
    # Front and three-quarter views show the bolt-on centre bar standing
    # proud of the end caps. Keep the beam back from the recovery loops.
    # The 40° and 50° silhouettes put the beam shoulders behind the
    # centre bar. Draw the fog recesses and upper pad back with the face.
    def setback(ay):
        inner = np.clip((ay - .32) / .40, 0, 1)
        outer = np.clip((.974 - ay) / .222, 0, 1)
        return .040 * inner**2 * (3 - 2*inner) * outer**2 * (3 - 2*outer)

    def XB(y, z):
        ay = np.abs(y)
        return (2.758 - setback(ay) - 0.184 * (ay / 0.85) ** 3.5 - 0.043 * np.clip((ay - 0.80) / 0.20, 0, 1) ** 2
                - 0.030 * np.clip((z - 0.78) / 0.09, 0, 1) - 0.035 * np.clip((0.70 - z) / 0.13, 0, 1) ** 1.3)

    def skin(offset):
        return Surf('front', lambda y, z: XB(y, z) + offset)

    def panel(name, outline, offset, mat, hem, roll, holes=(), bnd=0.005):
        return outline_panel('RaptorR_Front_Bumper_' + name, outline, skin(offset),
                             h=0.016, bnd=bnd, hem=hem, roll=roll, holes=holes, mat=mat, collection=col)

    face = _both_sides([
        (0.336, 0.559), (0.338, 0.608), (0.352, 0.620), (0.508, 0.620),
        (0.521, 0.608), (0.524, 0.559), (0.637, 0.565), (0.674, 0.592),
        (0.757, 0.609), (0.786, 0.670), (0.957, 0.715), (1.002, 0.738),
        (1.006, 0.858), (0.608, 0.859), (0.575, 0.849)])
    fogL = [(0.662, 0.802), (0.700, 0.748), (0.715, 0.741), (0.938, 0.763),
            (0.954, 0.773), (0.962, 0.824), (0.954, 0.835), (0.672, 0.819)]
    fogR = [(-y, z) for y, z in fogL][::-1]
    center = _both_sides([(0.236, 0.672), (0.245, 0.677), (0.270, 0.782), (0.266, 0.787)])
    out['face'] = outline_panel('RaptorR_Front_Bumper', face, skin(0), holes=[fogL, fogR, center], h=0.015,
                                bnd=0.005, hem=0.040, roll=0.006, mat=steel, collection=col)
    panel('HookLiner', rrect(-0.531, 0.531, 0.544, 0.629, 0.012), -0.061, shade, 0, 0)
    out['recess'] = panel('Recess', rrect(-0.283, 0.283, 0.653, 0.80, 0.021), -0.040, shade, 0, 0)
    out['slats'] = [panel('Slat', rrect(y - 0.015, y + 0.015, 0.670, 0.788, 0.005),
                          -0.008, trim, 0.032, 0.005) for y in (-0.105, 0.105)]

    # Two distinct stampings. The taller one returns down each side, while
    # the bottom section bridges the space between the tow hook pockets.
    brow = [(0.572, 0.572), (0.631, 0.572), (0.656, 0.591), (0.656, 0.717),
            (0.652, 0.739), (0.553, 0.823), (0.516, 0.838),
            (-0.516, 0.838), (-0.553, 0.823), (-0.652, 0.739),
            (-0.656, 0.717), (-0.656, 0.591), (-0.631, 0.572), (-0.572, 0.572),
            (-0.546, 0.587), (-0.542, 0.714), (-0.477, 0.780), (-0.450, 0.792),
            (0.450, 0.792), (0.477, 0.780), (0.542, 0.714), (0.546, 0.587)]
    panel('CenterBar', brow, 0.033, steel, 0.038, 0.011)
    bridge = _both_sides([(0.316, 0.566), (0.329, 0.578), (0.328, 0.639),
                          (0.304, 0.660), (0.293, 0.664)])
    panel('LowerBridge', bridge, 0.029, trim, 0.033, 0.008)
    pad = [(0.320, 0.640), (0.496, 0.640), (0.512, 0.652), (0.512, 0.696),
           (0.466, 0.750), (0.452, 0.755), (0.359, 0.755), (0.348, 0.743)]
    for sign in (-1, 1):
        panel('EndPad', [(sign * y, z) for y, z in pad], 0.011, steel, 0.015, 0.007)
        for yc, zc, radius, depth in ((0.284, 0.637, 0.011, 0.036),
                                       (0.405, 0.814, 0.007, 0.039),
                                       (0.455, 0.814, 0.007, 0.039)):
            bolt = [(sign * yc + radius * np.cos(t), zc + radius * np.sin(t))
                    for t in np.linspace(0, 2 * np.pi, 6, endpoint=False)]
            panel('Fastener', bolt, depth, 'Mat_Frame_Black_Steel', 0.008, 0.002, bnd=0.002)

    # The unlit outboard module has two small reflector cups. The inboard
    # position is capped and the parking sensor sits on the central rib.
    fogs = []
    for P, nm, sign in ((fogL, 'L', 1), (fogR, 'R', -1)):
        fogs.append(panel('FogPocket_' + nm, P, -0.035, shade, 0, 0))
        def module(a, b, low, high, r):
            return [(sign * y, z) for y, z in rrect(a, b, low, high, r)]
        fogs.append(panel('FogHousing_' + nm + '0', module(0.698, 0.778, 0.756, 0.810, 0.010),
                          -0.020, trim, 0.017, 0.005, bnd=0.003))
        fogs.append(panel('FogHousing_' + nm + '1', module(0.870, 0.938, 0.769, 0.821, 0.010),
                          -0.018, 'Mat_Gloss_Black_Pillar', 0.019, 0.004, bnd=0.003))
        for i, yc in enumerate((0.890, 0.918)):
            lens = module(yc - 0.010, yc + 0.010, 0.785, 0.804, 0.006)
            fogs.append(panel(f'FogLights_{nm}{i}', lens, -0.013, 'Mat_Headlight_DarkChrome',
                              0.006, 0.003, bnd=0.002))
        panel('SensorMount_' + nm, module(0.783, 0.860, 0.753, 0.824, 0.004), -0.020, steel, 0.017, 0.003)
        sen = [(sign * 0.821 + 0.010 * np.cos(t), 0.790 + 0.010 * np.sin(t))
               for t in np.linspace(0, 2 * np.pi, 18, endpoint=False)]
        fogs.append(panel('ParkSensor_' + nm, sen, -0.014, trim, 0.008, 0.002, bnd=0.002))
    out['fogs'] = fogs
    rows = []
    for y in np.linspace(-1.0, 1.0, 121):
        x0 = XB(y, 0.859)
        rows.append([(x0, y, 0.859), (x0 - 0.05, y, 0.863), (x0 - 0.205, y, 0.863)])
    out['top'] = grid_obj('RaptorR_Front_Bumper_TopPad', np.array(rows), mat='Mat_Trim_Matte_Black',
                          collection=col, outward=(0, 0, 1))

    # A dark leading guard in the low frontal views, with the exposed
    # silver undertray and broad, shallow ribs visible from underneath.
    guard, plate = [], []
    for y in np.linspace(-0.62, 0.62, 125):
        k = (y / 0.62) ** 2
        rib = np.exp(-((abs(y) - 0.170) / 0.027) ** 4) + np.exp(-((abs(y) - 0.485) / 0.027) ** 4)
        edge = (2.575, y, 0.442)
        inset = float(setback(abs(y)))
        guard.append([(2.720 - 0.050 * k - inset, y, 0.568), (2.758 - 0.050 * k - inset, y, 0.523),
                      (2.762 - 0.050 * k - inset, y, 0.512), (2.753 - 0.050 * k - inset, y, 0.501),
                      (2.700 - 0.040 * k - 0.6 * inset, y, 0.470), edge])
        plate.append([edge, (2.550, y, 0.437), (2.515, y, 0.435 + 0.008 * rib),
                      (2.30, y, 0.425 + 0.008 * rib), (2.220, y, 0.424), (2.000, y, 0.422)])
    grid_obj('RaptorR_Front_SkidPlate_Guard', np.array(guard), mat='Mat_Underbody_Skid_Black',
             collection=col, outward=(0.3, 0, -1))
    out['skid'] = grid_obj('RaptorR_Front_SkidPlate', np.array(plate), mat='Mat_Skid_Plate_Silver',
                           collection=col, outward=(0, 0, -1))

    # Flat, U-shaped frame-mounted recovery loops. Seen head-on the coloured
    # nose reads as a horizontal bar; the opening is visible from above.
    hooks = []
    for yc in (-0.425 * KY, 0.425 * KY):
        angles = np.linspace(-np.pi / 2, np.pi / 2, 24)
        def loop_edge(rx, ry):
            return [(2.665, yc - ry), *[(2.755 + rx * np.cos(t), yc + ry * np.sin(t))
                                          for t in angles], (2.665, yc + ry)]
        outline = loop_edge(0.048, 0.076) + loop_edge(0.019, 0.043)[::-1]
        hooks.append(extrude_profile('RaptorR_Front_TowHooks', outline, 'z', 0.030, origin=(0, 0, 0.540),
                                     mat='Mat_Code_Orange_Accent', bevel=0.006, segments=3, collection=col))
    out['hooks'] = hooks
    return out
