"""Second-pass details from close-up references (BaT 2024 Raptor R photos 012/015/017/022/031/046, Ford 360 renders):
taillamps with the folded double-Γ light pipes, bed rear closures, hood nose, Power Dome extractor, CHMSL, headlamp internals."""
import numpy as np, bpy
from geo import pchip, resample
from mk import Surf, outline_panel, make_obj, grid_obj, mirror_y, extrude_profile
from parts_front import rrect, XF, sy, KY
import design as D

PAINT = 'Mat_Rapid_Red_Paint'

def circle(cy, cz, r, n=28):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return [(cy + r * np.cos(t), cz + r * np.sin(t)) for t in a]

def gamma(c_u, z_t, w, r_i, arm_end, z_b, corner_at_min=True, n=8):
    """Γ-shaped light pipe in (u, z): arm along the top from arm_end to the corner at c_u, quarter round, leg down to z_b.
    corner_at_min: the corner is at the smaller u (side face, rear = -x) else at the larger u (rear face, outboard = +y)."""
    r_o = r_i + w; s = 1.0 if corner_at_min else -1.0
    C = (c_u + s * r_o, z_t - r_o)
    pts = [(arm_end, z_t)] + [(C[0] + s * r_o * np.cos(a), C[1] + r_o * np.sin(a)) for a in np.linspace(np.pi / 2, np.pi, n)]
    pts += [(c_u, z_b), (c_u + s * w, z_b)]
    pts += [(C[0] + s * r_i * np.cos(a), C[1] + r_i * np.sin(a)) for a in np.linspace(np.pi, np.pi / 2, n)]
    pts += [(arm_end, z_t - w)]
    return pts

# ------------------------------------------------------------------ taillamps
class LampWrap:
    """One continuous moulding, parameterized by distance along the plan
    section. The light guides follow the same bend as the lens, so there is
    no vertical join or double Γ at the corner in the rear three-quarter."""
    def __init__(self):
        profile = [(-2.986, .825), (-2.988, .850), (-2.990, .880), (-2.991, .900),
                   (-2.990, .916), (-2.987, .926), (-2.982, .935), (-2.974, .943),
                   (-2.963, .950)]
        profile += [(x, D.YP(x) + .002) for x in np.linspace(-2.950, -2.716, 18)]
        u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(profile, axis=0), axis=1))]
        x, y = zip(*profile)
        self.x, self.y = pchip(u, x), pchip(u, y)

    def pos(self, u, z):
        return np.stack((self.x(u), self.y(u), z), axis=-1)

    def nrm(self, u, z):
        dx = self.x(u + .0002) - self.x(u - .0002)
        dy = self.y(u + .0002) - self.y(u - .0002)
        return np.stack((-dy, dx, np.zeros_like(u)), axis=-1) / np.hypot(dx, dy)[:, None]


def taillamps(col):
    # Ford rear and rear-quarter views, and the 2024 bedside close-up.
    # u=0 is the tailgate shut line. u=.10 is on the bend, .39 the side tip.
    out, lens = [], LampWrap()
    def panel(nm, poly, mat, d=.0022, depth=.003, roll=.001, h=.007):
        ob = outline_panel('RaptorR_Taillight_' + nm + '_L', poly, lens,
                           h=h, bnd=.0028, hem=depth, roll=roll, offset=d,
                           mat=mat, collection=col)
        out.append((ob, mirror_y(ob, ob.name[:-2] + '_R')))

    # The unlit backing is nearly black. Only the two pipes and top strip
    # are luminous, leaving the smoked reverse/reflector compartments visible.
    dark = 'Mat_Taillight_Smoked_Ruby'
    if not bpy.data.materials.get(dark):
        mat = bpy.data.materials.new(dark)
        mat.use_nodes = True
        bs = mat.node_tree.nodes.get('Principled BSDF')
        bs.inputs['Base Color'].default_value = (.032, .0028, .004, 1)
        bs.inputs['Roughness'].default_value = .172
        bs.inputs['Coat Weight'].default_value = .82
        bs.inputs['Coat Roughness'].default_value = .09
    black = 'Mat_Gloss_Black_Pillar'
    chrome = 'Mat_Headlight_DarkChrome'
    clear = 'Mat_Taillight_Clear_Accent'
    red = 'Mat_Taillight_Red_Lens'
    shell = [(.002, .948), (.006, .938), (.163, .938), (.182, .941), (.211, .956),
             (.252, .993), (.304, 1.063), (.344, 1.133), (.375, 1.201),
             (.389, 1.286), (.387, 1.296), (.375, 1.305), (.007, 1.305), (.002, 1.300)]
    panel('Lens', shell, dark, 0, .020, .004, h=.009)
    panel('Side', [(.166, 1.053), (.275, 1.053), (.340, 1.156),
                   (.338, 1.166), (.166, 1.166)], black, d=.0014)

    # Narrow smoked top strip over a red diffuser. The main guide turns
    # outward and down as a broad blade, with a much narrower inner return.
    panel('Blade_RTop', rrect(.012, .378, 1.257, 1.297, .011), chrome)
    panel('Blade_STop', rrect(.031, .365, 1.267, 1.289, .007),
          'Mat_Taillight_Ruby_Deep', d=.0047)
    panel('Reverse', [(.018, .956), (.039, .956), (.039, 1.157), (.137, 1.243),
                      (.139, 1.251), (.018, 1.251)], chrome)
    panel('Blade_RGammaI', [(.038, 1.168), (.118, 1.247), (.032, 1.247), (.032, 1.177)],
          chrome, d=.0044)
    panel('Blade_SGammaO', [(.046, 1.043), (.050, 1.039), (.130, 1.039),
                             (.133, 1.045), (.133, 1.120), (.137, 1.144),
                             (.145, 1.160), (.173, 1.185), (.197, 1.199),
                             (.217, 1.204), (.349, 1.204), (.356, 1.238),
                             (.347, 1.242), (.207, 1.242), (.181, 1.239),
                             (.151, 1.231), (.116, 1.214), (.046, 1.155)],
          red, d=.0050, depth=.005, roll=.002)
    panel('Blade_SGammaI', gamma(.151, 1.188, .024, .039, .334, 1.043), red,
          d=.0048, depth=.004, roll=.0018)
    panel('Blade_RGammaO', [(.048, 1.160), (.118, 1.218), (.150, 1.234),
                             (.142, 1.223), (.098, 1.167), (.096, 1.153), (.048, 1.153)],
          'Mat_Taillight_Amber_Blade', d=.0067)
    panel('Reflex', rrect(.046, .181, .953, 1.033, .010), black)
    panel('ReverseSide', rrect(.070, .179, 1.020, 1.031, .005), clear, d=.0043)
    panel('ReflexSide', [(.182, 1.130), (.299, 1.130), (.307, 1.150),
                         (.191, 1.150), (.182, 1.144)], chrome, d=.0040)
    # Serrations in the reverse reflector and the small lower marker windows.
    verts, faces = [], []
    for z in np.r_[np.arange(.957, 1.036, .015), np.arange(1.043, 1.239, .006)]:
        k = len(verts)
        h = .007 if z < 1.04 else .002
        verts.extend([(-2.991, .846, z), (-2.992, .856, z), (-2.992, .856, z+h),
                      (-2.991, .846, z+h)])
        faces.append((k, k+3, k+2, k+1))
    bars = make_obj('RaptorR_Taillight_Optics_L', verts, faces, mat=clear,
                    smooth=False, collection=col)
    out.append((bars, mirror_y(bars, 'RaptorR_Taillight_Optics_R')))
    return out

def bed_rear_closure(col):
    """C-shaped painted return. Keep the lamp's outside bend completely
    open, including its side guides, instead of a thin red post through it."""
    from parts_rear import XT
    def XRF(y,z):
        w = np.clip((y-.841)/.11,0,1)
        return XT(.812+0*y,z) - .009 + .012*w*w
    outer = [(.821,.815),(.939,.815),(.947,.845),(.949,.930),(.946,.935),
             (.824,.935),(.824,1.308),(.940,1.308),(.942,1.319),(.936,1.369),
             (.929,1.405),(.926,1.423),(.920,1.435),(.911,1.444),(.901,1.449),
             (.887,1.452),(.821,1.452)]
    ob = outline_panel('RaptorR_Body_BedPillar_Rear_L',outer,Surf('front',XRF,sign=-1),
                       h=.006,bnd=.0025,hem=.018,roll=.0025,mat=PAINT,collection=col)
    # Dark backing in the shut line and behind the outer lens edge.
    trim = outline_panel('RaptorR_Taillight_Liner_L',rrect(.820,.939,.921,1.323,.008),
                         Surf('front',lambda y,z:-2.956+0*y,sign=-1),h=.012,
                         hem=.020,roll=.002,mat='Mat_Grille_Charcoal_Black',collection=col)
    mirror_y(trim,'RaptorR_Taillight_Liner_R')
    return ob, mirror_y(ob, 'RaptorR_Body_BedPillar_Rear_R')

# ------------------------------------------------------------------ hood nose (front lip down to the grille top)
def hood_nose(col):
    y = np.linspace(-.845, .845, 193)
    x = D.X_HOOD_EDGE(y)
    z = D.Z_HOOD(x, y)
    slope = (D.Z_HOOD(x+.0005, y) - D.Z_HOOD(x-.0005, y)) / .001
    lip = D.X_HOOD_LIP(y)
    hem = np.full_like(y, 1.305)
    # A tangent-continuous roll across the full width of the leading edge.
    # The final radius turns under the lip without a sharp specular break.
    rows = []
    for t in np.linspace(0, 1, 17):
        u = 1-t
        xx = u**3*x + 3*u*u*t*(x+.030) + (3*u*t*t+t**3)*lip
        zz = u**3*z + 3*u*u*t*(z+.030*slope) + 3*u*t*t*(hem+.013) + t**3*(hem+.003)
        rows.append(np.stack([xx, y, zz], 1))
    for angle in np.linspace(0, np.pi / 2, 5)[1:]:
        rows.append(np.stack([lip-.003*(1-np.cos(angle)), y, hem+.003*(1-np.sin(angle))], 1))
    rows.append(np.stack([lip-.015, y, hem], 1))
    rows = np.stack(rows, 1)
    return grid_obj('RaptorR_Hood_Nose', np.array(rows), mat=PAINT, collection=col,
                    outward=lambda p: np.stack([np.ones(len(p)), np.zeros(len(p)), 0.6 * np.ones(len(p))], 1))

# ------------------------------------------------------------------ Power Dome heat extractor (photo 017)
def hood_extractor(col):
    # Both visible widths and the fore/aft location are constrained by the
    # 2024 side and high-front reference photos. The unit sits over the hood
    # crown. The fixed cowl and the painted Power Dome remain separate.
    out = []
    rear, nose, half_width = 1.594, 1.962, 0.505
    stations = np.linspace(0, 1, 68)
    lateral = np.linspace(-half_width, half_width, 201)
    T, Y = np.meshgrid(stations, lateral, indexing='ij')
    def smooth(x):
        v = np.clip(x, 0, 1)
        return v * v * (3 - 2 * v)
    def tray(t, y):
        # Round the two forward corners of the moulding in plan.
        corner = smooth((np.abs(y) - .438) / .067)
        x = rear + (nose - rear) * t - .035 * corner * t ** 5
        base = D.Z_HOOD(x, y)
        # The moulded tray bridges the dome shoulder out to the side badges.
        deck = D.Z_HOOD(x, np.clip(y, -.392, .392))
        roll = smooth((half_width - np.abs(y)) / .022)
        rim = .004 + .008 * np.sin(np.pi * t) + .009 * smooth((.99 - t) / .15)
        support = base + (deck - base) * roll + rim
        relief = np.zeros_like(y)
        for yc in (-.276, 0., .276):
            offset = np.abs(y - yc)
            # Forward-facing scoops with a raised left/right rim and recess.
            side = smooth((.092 - offset) / .024)
            toe = smooth((.85 - t) / .16)
            shoulder = smooth(t / .12) * toe
            peak = np.clip(1.568 - support, .018, .059)
            cup = smooth((.054 - offset) / .015) * smooth((t - .30) / .18) * smooth((.81 - t) / .16)
            relief = np.maximum(relief, shoulder * side * peak * (1 - .80 * cup))
        return x, support + relief
    X, Z = tray(T, Y)
    P = np.stack([X, Y, Z], axis=-1)
    material = 'Mat_Hood_Extractor_SatinGray'
    out.append(grid_obj('RaptorR_Hood_Extractor', P, mat=material, collection=col, outward=(0, 0, 1)))
    rim = np.concatenate((P[0], P[1:, -1], P[-1, -2::-1], P[-2:0:-1, 0]))
    foot = rim.copy()
    foot[:, 2] = D.Z_HOOD(foot[:, 0], foot[:, 1]) - .002
    out.append(grid_obj('RaptorR_Hood_Extractor_Skirt', np.stack([rim, foot], axis=1),
                        mat=material, collection=col, closed_u=True, outward=lambda p:
                        np.column_stack((p[:, 0] - (rear + nose) / 2, p[:, 1], np.zeros(len(p))))))
    for yc in (-.276, 0., .276):
        for dy in (-.028, -.009, .009, .028):
            y = yc + dy
            x, z = tray(.70, np.array(y))
            out.append(box_at('RaptorR_Hood_Extractor_Slot', float(x), y, float(z) + .001,
                              .013, .012, .002, 'Mat_Grille_Charcoal_Black', col))
    for side in (-1, 1):
        y = side * .455
        x, z = tray(.46, np.array(y))
        out.append(box_at('RaptorR_Hood_Extractor_Badge', float(x), y, float(z) + .003,
                          .079, .016, .004, 'Mat_Gloss_Black_Pillar', col))
    return out

def box_at(name, x, y, z, lx, ly, lz, mat, col):
    P = [(y - ly / 2, z - lz / 2), (y + ly / 2, z - lz / 2), (y + ly / 2, z + lz / 2), (y - ly / 2, z + lz / 2)]
    return extrude_profile(name, P, 'x', lx, origin=(x - lx / 2, 0, 0), mat=mat, collection=col)

# ------------------------------------------------------------------ CHMSL with cargo lamps and camera (photo 046)
def chmsl(col):
    out = []
    rows = []
    for t in np.linspace(-1, 1, 21):
        y = 0.152 * np.sign(t) * abs(t) ** 0.8
        zr = float(D.Z_ROOF(np.array([-1.000]), np.array([y]))[0])
        rows.append([(-1.101, y * 0.985, 1.934), (-1.099, y, 1.992), (-1.084, y * 0.985, 2.020), (-1.050, y * 0.97, 2.031),
                     (-1.000, y * 0.95, zr + 0.001)])
    out.append(grid_obj('RaptorR_Body_CHMSL_Housing', np.array(rows), mat='Mat_Taillight_Clear_Accent', collection=col,
                        outward=lambda p: np.stack([-np.ones(len(p)), np.zeros(len(p)), 0.4 * np.ones(len(p))], 1)))
    RS = Surf('front', lambda y, z: -1.1035 + 0 * y, sign=-1.0)
    for s in (1, -1):
        out.append(outline_panel('RaptorR_Body_CHMSL_Red', rrect(min(s * 0.088, s * 0.140), max(s * 0.088, s * 0.140), 1.960, 1.982, 0.005),
                                 RS, h=0.01, bnd=0.003, hem=0.003, roll=0.001, mat='Mat_CHMSL_Clear_Red', collection=col))
        out.append(outline_panel('RaptorR_Body_CHMSL_Cargo', rrect(min(s * 0.030, s * 0.078), max(s * 0.030, s * 0.078), 1.958, 1.984, 0.004),
                                 RS, h=0.01, bnd=0.003, hem=0.003, roll=0.001, mat='Mat_LED_Headlight_White', collection=col))
    out.append(outline_panel('RaptorR_Body_CHMSL_Camera', circle(0.0, 1.966, 0.011, 20), RS, h=0.01, bnd=0.002, hem=0.003, roll=0.001,
                             mat='Mat_Gloss_Black_Pillar', collection=col))
    return out

# ------------------------------------------------------------------ headlamp internals (photo 012, Ford frames 04/07)
def headlamp_internals(col):
    out = []
    def XL(y, z): return XF(y, z) + 0.004 - 0.060 * np.clip((np.abs(y) - 0.70) / 0.22, 0, 1) ** 1.6
    S = lambda d: Surf('front', lambda y, z: XL(y, z) - d)
    pieces = []
    # thin amber C-clamp DRL: top bar and outboard leg (≈14 mm light guides)
    pieces.append(('RaptorR_Headlight_AmberDRL_Top_L', rrect(0.578, 0.884, 1.263, 1.277, 0.006), 0.010, 'Mat_Amber_LED_DRL', 0.004))
    pieces.append(('RaptorR_Headlight_AmberDRL_Leg_L', [(0.847, 0.990), (0.861, 0.990), (0.868, 1.255), (0.854, 1.255)], 0.010,
                   'Mat_Amber_LED_DRL', 0.004))
    # reflector bowls (dark chrome) around the two projector modules
    pieces.append(('RaptorR_Headlight_Reflector_Upper_L', rrect(0.596, 0.834, 1.128, 1.242, 0.014), 0.034, 'Mat_Headlight_DarkChrome', 0.012))
    pieces.append(('RaptorR_Headlight_Reflector_Lower_L', rrect(0.596, 0.834, 0.972, 1.068, 0.014), 0.034, 'Mat_Headlight_DarkChrome', 0.012))
    # projector lenses and LED emitters
    pieces.append(('RaptorR_Headlight_Projector_Upper_L', circle(0.770, 1.184, 0.034), 0.024, 'Mat_Headlight_Projector_Lens', 0.008))
    pieces.append(('RaptorR_Headlight_Projector_Lower_L', circle(0.770, 1.020, 0.032), 0.024, 'Mat_Headlight_Projector_Lens', 0.008))
    pieces.append(('RaptorR_Headlight_LEDStrip_Upper_L', rrect(0.628, 0.712, 1.168, 1.196, 0.006), 0.026, 'Mat_LED_Headlight_White', 0.004))
    pieces.append(('RaptorR_Headlight_LEDStrip_Lower_L', rrect(0.640, 0.708, 1.004, 1.034, 0.006), 0.026, 'Mat_LED_Headlight_White', 0.004))
    # horizontal blade continuing the grille's middle bar through the lamp
    pieces.append(('RaptorR_Headlight_Blade_L', [(0.566, 1.076), (0.806, 1.084), (0.814, 1.104), (0.566, 1.110)], 0.014,
                   'Mat_Headlight_DarkChrome', 0.010))
    for name, P, d, mat, hem in pieces:
        ob = outline_panel(name, sy(P), S(d), h=0.012, bnd=0.003, hem=hem, roll=0.003, mat=mat, collection=col)
        out.append((ob, mirror_y(ob, name[:-2] + '_R')))
    return out

# ------------------------------------------------------------------ headlamp v3 (Ford frames 04-13 + BaT 012/015)
# The side lens turns into the fender pocket. The bottom projects a little
# farther forward, following the lower edge seen in Ford's profile.
def XLENS(y, z):
    return XF(y, z) - 0.003


LAMP_ZT = 1.292
LAMP_ZB = pchip([2.232, 2.236, 2.246, 2.300, 2.355, 2.395, 2.470, 2.800],
                [1.290, 1.271, 1.202, 1.118, 1.010, 0.950, 0.950, 0.952])
Y_DEEP = 0.858


def tube(name, pts, r, mat, col, n=10):
    P = np.asarray(pts, float); rows = []
    T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
    up = np.array([0.0, 1.0, 0.0])
    for p, t in zip(P, T):
        a = np.cross(t, up); a = a / (np.linalg.norm(a) + 1e-9) if np.linalg.norm(a) > 1e-6 else np.array([1.0, 0, 0])
        b = np.cross(t, a)
        rows.append([p + r * (np.cos(th) * a + np.sin(th) * b) for th in np.linspace(0, 2 * np.pi, n, endpoint=False)])
    def away(q):
        d = np.linalg.norm(q[:, None, :] - P[None, :, :], axis=2)
        return q - P[np.argmin(d, axis=1)]
    return grid_obj(name, np.array(rows), mat=mat, collection=col, closed_v=True, outward=away)

def radio_antenna(col):
    """Passenger-fender radio whip measured in Ford's 36 studio views."""
    deck = bpy.data.objects['RaptorR_Body_FenderDeck_R']
    # The model's hood seam lies farther out than the photo fit. Keep the
    # grommet on the fixed fender, clear of the hood throughout its sweep.
    hit, point, deck_normal, _ = deck.ray_cast((1.392, -0.861, 3.0), (0.0, 0.0, -1.0))
    if not hit:
        raise ValueError('Passenger fender surface missing at antenna mount')
    root = np.array(point)
    tip = np.array([1.347, -0.806, 2.211])
    length = np.linalg.norm(tip - root)
    axis = (tip - root) / length

    # Distances along the mast are measured from the painted deck. The start
    # of the soft grommet follows its slope, and the wire has a rounded tip.
    angle = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    def turned_part(name, profile, material, wind_rib=False):
        rings = []
        for distance, radius in profile:
            normal = np.asarray(deck_normal) if distance < 0.003 else axis
            u = np.cross([0, 1, 0], normal)
            u /= np.linalg.norm(u)
            v = np.cross(normal, u)
            r = radius
            if wind_rib:
                # The exposed shaft has a fine spiral along its dark finish.
                fade = np.clip(min(distance - 0.171, length - 0.012 - distance) / 0.010, 0, 1)
                phase = angle - 2 * np.pi * (distance - 0.171) / 0.044
                r = radius + 0.00048 * fade * ((1 + np.cos(phase)) * 0.5) ** 7
            radial = np.outer(np.cos(angle), u) + np.outer(np.sin(angle), v)
            rings.append(root + distance * axis + radial * np.broadcast_to(r, angle.shape)[:, None])
        sides = len(angle)
        faces = [tuple(reversed(range(sides)))]
        for row in range(len(rings) - 1):
            for i in range(sides):
                j = (i + 1) % sides
                a, b = row * sides, (row + 1) * sides
                faces.append((a + i, a + j, b + j, b + i))
        faces.append(tuple(range((len(rings) - 1) * sides, len(rings) * sides)))
        return make_obj(name, np.concatenate(rings), faces, mat=material, collection=col)

    boot = [(-0.0012, 0.0105), (0.0005, 0.0114), (0.0023, 0.0112),
            (0.0050, 0.0082), (0.013, 0.0075), (0.019, 0.0067),
            (0.149, 0.0061), (0.162, 0.0053), (0.170, 0.0028)]
    turned_part('RaptorR_RadioAntenna_Base', boot, 'Mat_Trim_Matte_Black')
    stations = np.linspace(0.1695, length - 0.009, 161)
    shaft = list(zip(stations, np.linspace(0.00215, 0.00155, len(stations))))
    shaft += [(length - 0.008, 0.0024), (length - 0.005, 0.0028),
              (length - 0.002, 0.0027), (length - 0.0006, 0.0017), (length, 0.0003)]
    turned_part('RaptorR_RadioAntenna_Mast', shaft, 'Mat_Grille_Charcoal_Black', wind_rib=True)

def headlamps_v3(col):
    out = []
    # Sample each section independently. This lets the lamp follow both
    # the curved upper brow and the diagonal cut in the forward fender.
    xedge = np.linspace(2.232, 2.395, 128)
    zedge = LAMP_ZB(xedge)
    rows = []
    for z in np.r_[np.linspace(0.950, 1.230, 29, endpoint=False), np.linspace(1.230, LAMP_ZT, 16)]:
        inner = np.interp(z, (1.235, 1.245, 1.292), (0.662, 0.600, 0.561))
        y = np.linspace(inner, 0.892, 68)
        x = XLENS(y, z)
        rear = np.interp(z, zedge[::-1], xedge[::-1])
        t = np.linspace(0, 1, 21)[1:]
        side_x = x[-1] + t * (rear - x[-1])
        side_y = 0.892 + 0.015 * (1 - (1 - t) ** 2)
        row = np.column_stack((np.r_[x, side_x], np.r_[y, side_y], np.full(len(x)+len(t), z)))
        rows.append(row)
    shell = np.asarray(rows)
    out.append(grid_obj('RaptorR_Headlight_Lens_L', shell, mat='Mat_Headlight_Clear_Lens', collection=col))
    # Close the back, ceiling, and sill of the dark outboard cavity.
    for name, section in (('Side', shell[:, -1]), ('Top', shell[-1, 62:]), ('Floor', shell[0, 62:])):
        near = section - [0.006, 0.006, 0]
        if name != 'Side':
            near[:, 2] += -0.003 if name == 'Top' else 0.003
        deep = near.copy()
        deep[:, 1] = Y_DEEP
        out.append(grid_obj('RaptorR_Headlight_Housing_' + name + '_L', np.stack([near, deep]),
                            mat='Mat_Gloss_Black_Pillar', collection=col))
    refl = [(2.258, 1.182), (2.275, 1.200), (2.328, 1.203),
            (2.328, 1.163), (2.312, 1.126), (2.292, 1.134)]
    out.append(outline_panel('RaptorR_Headlight_SideAmber_L', refl,
                             Surf('side', lambda x, z: Y_DEEP + 0.012 + 0 * x), h=0.009, bnd=0.004,
                             hem=0.006, roll=0.002, mat='Mat_Amber_Side_Reflector', collection=col))
    # front back-wall (behind the front lens face) with the grille-side bezel
    lens_front = [(0.565, 0.952), (0.860, 0.952), (0.878, 0.985), (0.878, 1.245), (0.875, 1.292), (0.565, 1.292)]
    out.append(outline_panel('RaptorR_Headlight_Housing_L', sy(lens_front), Surf('front', lambda y, z: XLENS(y, z) - 0.050), h=0.03,
                             hem=0.0, hem_outer=False, mat='Mat_Gloss_Black_Pillar', collection=col))
    # The top light and curved upright have separate smoked bezels,
    # silver returns and narrower amber cores (Ford frames 04 and 07).
    S = lambda depth: Surf('front', lambda y, z: XLENS(y, z) - depth)
    top = [(0.587, 1.282), (0.863, 1.282), (0.872, 1.278), (0.877, 1.260),
           (0.612, 1.260), (0.599, 1.265)]
    upright = [(0.856, 0.965), (0.844, 1.164), (0.844, 1.200), (0.849, 1.223),
               (0.855, 1.235), (0.867, 1.241), (0.880, 1.241), (0.881, 1.222),
               (0.873, 1.218), (0.867, 1.208), (0.865, 1.185), (0.879, 0.964),
               (0.873, 0.957), (0.859, 0.957)]
    for tag, outline in (('Top', top), ('Leg', upright)):
        contour = np.asarray(outline)
        midpoint = (contour.min(axis=0) + contour.max(axis=0)) / 2
        extent = np.ptp(contour, axis=0)
        for label, width, depth, material in (
                ('DiffuserBezel', 0.021, 0.019, 'Mat_Gloss_Black_Pillar'),
                ('DiffuserEdge', 0.010, 0.012, 'Mat_Headlight_DarkChrome'),
                ('AmberDRL', 0, 0.007, 'Mat_Amber_LED_DRL')):
            shape = midpoint + (contour - midpoint) * (1 + width / extent)
            out.append(outline_panel(f'RaptorR_Headlight_{label}_{tag}_L', shape, S(depth),
                                     h=0.007, bnd=0.0025, hem=0.008, roll=0.002,
                                     mat=material, collection=col))
    # The upper and lower reflector chambers have smoked faces. Leave
    # the small metal reflector behind the glass of each projector exposed.
    angles = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    for tag, z0 in (('Upper', 1.185), ('Lower', 1.020)):
        yc = 0.774
        profiles = []
        for width, height, exponent, depth, center_y in (
                (0.087, 0.051, 0.34, 0.014, 0.746),
                (0.082, 0.047, 0.40, 0.018, 0.746),
                (0.063, 0.035, 0.57, 0.040, 0.752),
                (0.034, 0.030, 0.93, 0.038, yc),
                (0.029, 0.026, 1.00, 0.023, yc)):
            y = center_y + width * np.sign(np.cos(angles)) * abs(np.cos(angles)) ** exponent
            z = z0 + height * np.sign(np.sin(angles)) * abs(np.sin(angles)) ** exponent
            y *= KY
            profiles.append(np.column_stack((XLENS(y, z) - depth, y, z)))
        out.append(grid_obj(f'RaptorR_Headlight_Reflector_{tag}_L', np.array(profiles),
                            mat='Mat_Frame_Black_Steel' if tag == 'Upper' else 'Mat_Eng_Smooth_BlackPlastic',
                            collection=col, closed_v=True, outward=(1, 0, 0)))
        profiles = []
        for radius, depth in ((0.029, 0.024), (0.025, 0.020), (0.017, 0.017), (0.003, 0.015)):
            y = yc * KY + radius * np.cos(angles)
            z = z0 + radius * 0.91 * np.sin(angles)
            profiles.append(np.column_stack((XLENS(y, z) - depth, y, z)))
        out.append(grid_obj(f'RaptorR_Headlight_Projector_{tag}_L', np.array(profiles),
                            mat='Mat_Gloss_Black_Pillar', collection=col, closed_v=True, outward=(1, 0, 0)))
        emitter = circle(yc * KY, z0, 0.004) if tag == 'Upper' else rrect(0.769, 0.804, 1.015, 1.032, 0.005)
        out.append(outline_panel(f'RaptorR_Headlight_Emitter_{tag}_L', emitter, S(0.014),
                                 h=0.004, bnd=0.002, hem=0.003, mat='Mat_Headlight_DarkChrome', collection=col))

    # The centre spine continues into each lamp as a raised blade across
    # a substantially wider, split-level black moulding.
    pieces = [
        ('BladeBase', [(0.660, 1.061), (0.785, 1.061), (0.796, 1.069), (0.775, 1.090),
                       (0.775, 1.113), (0.802, 1.134), (0.784, 1.143), (0.660, 1.143)],
         0.016, 'Mat_Eng_Crinkle_Black', 0.034),
        ('Blade', rrect(0.660, 0.766, 1.088, 1.115, 0.006), 0.008, 'Mat_Frame_Black_Steel', 0.011),
        ('InnerBezel', [(0.651, 0.956), (0.661, 0.956), (0.661, 1.246), (0.651, 1.246)],
         0.012, 'Mat_Grille_Charcoal_Black', 0.040),
        ('OuterBezel', [(0.788, 0.948), (0.802, 0.935), (0.869, 0.935), (0.881, 0.951),
                        (0.877, 0.968), (0.790, 0.967)], 0.023, 'Mat_Gloss_Black_Pillar', 0.024)]
    for name, P, depth, mat, hem in pieces:
        out.append(outline_panel(f'RaptorR_Headlight_{name}_L', sy(P), S(depth), h=0.009,
                                 bnd=0.003, hem=hem, roll=0.003, mat=mat, collection=col))
    return [(o, mirror_y(o, o.name[:-2] + '_R')) for o in out]

# ------------------------------------------------------------------ tailgate FORD block letters (BaT 008, plate-scaled)
def tailgate_letters(col, XT):
    # Trace the chamfered glyphs on the tailgate separately from the grille.
    # Pixel coordinates in the square-on rear crop, cladding spans 124..993.
    letters = [
        ([(230,166),(247,154),(389,154),(389,166),(259,166),(259,172),
          (384,172),(384,184),(259,184),(259,198),(230,198)], []),
        ([(398,166),(415,154),(538,154),(555,166),(555,186),(538,198),
          (415,198),(398,186)], [[(424,169),(428,166),(525,166),(529,169),
                                  (529,183),(525,186),(428,186),(424,183)]]),
        ([(565,154),(701,154),(719,166),(719,174),(711,180),(719,186),
          (719,198),(694,198),(694,187),(688,184),(588,184),(588,198),(565,198)],
         [[(588,166),(690,166),(694,169),(690,173),(588,173)]]),
        ([(731,154),(863,154),(887,168),(887,198),(731,198)],
         [[(757,166),(852,166),(861,173),(861,186),(757,186)]])]
    def map_loop(poly):
        return [((558.5-u)*1.620/869, 1.263-(v-98)*.283/142) for u, v in poly]
    out = []
    for outer, holes in letters:
        out.append(outline_panel('RaptorR_Tailgate_FORD', map_loop(outer),
                                 Surf('front', lambda y,z: XT(y,z)-.028, sign=-1),
                                 holes=[map_loop(h) for h in holes], h=.012, bnd=.0028,
                                 hem=.015, roll=.0035, mat='Mat_Grille_Charcoal_Black', collection=col))
    # The lower groove runs between the two badges.
    for y0, y1, z, depth in ((-.747,.747,1.210,.012), (-.516,.572,1.015,.012)):
        out.append(outline_panel('RaptorR_Tailgate_Applique_Line', rrect(y0,y1,z-.0018,z+.0018,.0016),
                                 Surf('front', lambda y,z: XT(y,z)-depth, sign=-1), h=.012, bnd=.004,
                                 hem=.002, roll=.0006, mat='Mat_Grille_Charcoal_Black', collection=col))
    return out

# ------------------------------------------------------------------ body-colour cover under the lamps/grille, one smooth wrap
def front_cover(col):
    # The valance follows the grille's low central edge then turns up
    # beneath each lamp. Sample the corners at the changes in the seam.
    end = D.Y_SIDE(2.430, 0.915)
    lateral = np.linspace(0.877, 0, 146)
    side = [(2.430, end), (2.433, end - 0.017), (2.430, 0.922), (2.424, 0.904)]
    pts = np.vstack([side, np.column_stack((XLENS(lateral, 0.943), lateral))])
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    knots = [0.0, 0.580, 0.599, 0.653, 0.666, 0.798, 0.835, 0.880, 0.935]
    s = np.unique(np.r_[np.linspace(0, d[-1], 128), np.interp(knots, pts[::-1, 1], d[::-1])])
    P = np.stack([np.interp(s, d, pts[:, 0]), np.interp(s, d, pts[:, 1])], 1)
    T = np.gradient(P, s, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    N = np.stack([-T[:, 1], T[:, 0]], 1)
    w = np.clip(s / 0.10, 0, 1)
    ztop = np.interp(P[:, 1], knots, [0.904, 0.904, 0.907, 0.946, 0.947, 0.947, 0.937, 0.937, 0.947])
    rows = []
    for i, (p, n) in enumerate(zip(P, N)):
        row = []
        # Rounded upper return, convex belt, then rolled edge to the pad.
        for t, bulge in ((0, -0.003), (0.05, 0.002), (0.14, 0.006), (0.40, 0.009),
                         (0.65, 0.009), (0.87, 0.006), (0.96, 0.003), (1, -0.001), (1, -0.016)):
            z = 0.865 + t * (ztop[i] - 0.865)
            q = p + n * bulge * w[i]
            row.append((q[0], q[1], z))
        rows.append(row)
    # P runs from the outer corner to the centre, so mirror from the centre
    # out. Joining the outer ends would span the recess with a long triangle.
    R = np.asarray(rows)
    full = np.concatenate([R, R[-2::-1] * np.array([1, -1, 1])], axis=0)
    outline_panel('RaptorR_Front_Grille_LowerSeal', rrect(-0.677, 0.677, 0.861, 0.962, 0.012),
                  Surf('front', lambda y, z: XF(y, z) - 0.053), h=0.024, hem=0,
                  mat='Mat_Eng_Crinkle_Black', collection=col)
    return grid_obj('RaptorR_Body_Front_Valance', full, mat=PAINT, collection=col,
                    outward=lambda p: np.stack([p[:, 0] - 1.8, p[:, 1], np.zeros(len(p))], 1))

# ------------------------------------------------------------------ inner wheel-well aprons (hide the engine bay / bed void)
def wheel_aprons(col):
    from geo import spline
    out = []
    for tag, inner, zlo, ztop in (('F', D.FLARE_F_IN, 0.50, 0.965), ('Rr', D.FLARE_R_IN, 0.60, 1.20)):
        I = spline(inner, 60)
        hub_x = D.WB2 if tag == 'F' else -D.WB2
        cz = D.HUB_Z + 0.068
        arch = []
        for (xi, zi) in I:
            rx, rz = xi - hub_x, zi - cz; rl = np.hypot(rx, rz)
            arch.append((xi + rx / rl * 0.03, min(zi + rz / rl * 0.03, ztop)))
        arch = [p for p in arch if p[1] >= zlo]
        poly = arch + [(arch[-1][0], zlo), (arch[0][0], zlo)]
        ob = outline_panel(f'RaptorR_Wheelhouse_{tag}_Apron_L', poly, Surf('side', lambda x, z: 0.400 + 0 * x), h=0.03, bnd=0.01,
                           hem=0.0, hem_outer=False, mat='Mat_Trim_Matte_Black', collection=col)
        out.append((ob, mirror_y(ob, f'RaptorR_Wheelhouse_{tag}_Apron_R')))
    return out

# ------------------------------------------------------------------ fender nose over the lamp's outer top corner
def fender_nose(col):
    # The painted return carries the cut edge of the fender into the lamp
    # pocket. Leave a dark gasket line between the stamping and the lens.
    side = []
    xs = np.linspace(2.234, 2.421, 24)
    edge = np.column_stack((xs, LAMP_ZB(xs)))
    tangent = np.gradient(edge, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    for (x, z), (tx, tz) in zip(edge, tangent):
        x0, z0 = x + 0.008 * tz, z - 0.008 * tx
        y0 = D.Y_SIDE(x0, z0)
        row = []
        for t in np.linspace(0, 1, 16):
            u = np.sin(t * np.pi / 2)
            v = 1 - np.cos(t * np.pi / 2)
            row.append((x0 - 0.015 * tz * u, y0 + (0.915 - y0) * v, z0 + 0.015 * tx * u))
        side.append(row)
    lip = grid_obj('RaptorR_Fender_LampReturn_L', np.array(side), mat=PAINT,
                   collection=col, outward=(1, 0.7, 0.6))
    mirror_y(lip, 'RaptorR_Fender_LampReturn_R')
    # Upper return and flange just below the shoulder.
    top = []
    x0 = float(D.X_HOOD_EDGE(0.845))
    for x in np.linspace(2.225, x0, 36):
        y = D.Y_SIDE(x, 1.300)
        end = np.interp(x, (2.225, 2.33, x0), (0.915, 0.911, 0.890))
        top.append([(x, y, 1.302), (x, y - 0.002, 1.299), (x, y - 0.006, 1.297),
                    (x, end, 1.297)])
    lip = grid_obj('RaptorR_Fender_LampReturn_Top_L', np.array(top), mat=PAINT,
                   collection=col, outward=(0, 0.25, -1))
    mirror_y(lip, 'RaptorR_Fender_LampReturn_Top_R')
    # Continue the fender deck with its existing shoulder tangent. Roll over
    # the leading edge and finish above the lens without a projecting tooth.
    rows = []
    zg = float(D.Z_DECK(x0))
    yg = float(D.Y_GAP(x0)) + 0.002
    zs = float(D.Z_SHOULDER(x0))
    ys = float(D.Y_SIDE(x0, zs))
    section = [(ys - min(0.060, 0.70 * (ys - yg)) * (1 - np.cos(a)), zs + (zg - zs - .012) * np.sin(a))
               for a in np.linspace(0, np.pi / 2, 14)]
    y1, z1 = section[-1]
    section.extend((y1 + (yg - y1) * t, z1 + (zg - z1) * t) for t in np.linspace(0, 1, 10)[1:])
    for t in np.linspace(0, 1, 15):
        row = []
        for y, z in section:
            f = np.clip((y - yg) / (ys - yg), 0, 1)
            x = x0 + (0.052 - 0.053 * f) * np.sin(t * np.pi / 2)
            y -= f * 0.017 * t
            z += (1.307 - 0.009 * f - z) * (1 - np.cos(t * np.pi / 2))
            row.append((x, y, z))
        rows.append(row)
    ob = grid_obj('RaptorR_Body_FenderNose_L', np.array(rows), mat=PAINT, collection=col)
    return ob, mirror_y(ob, 'RaptorR_Body_FenderNose_R')

# ------------------------------------------------------------------ roof clearance lamps and C-pillar appliques (Ford frames 19-25)
def roof_markers(col):
    out = []
    for s, n in ((1, 'L'), (-1, 'R')):
        rows = []
        for x in np.linspace(-1.050, -0.955, 9):
            t = (x + 1.050) / 0.095
            h = 0.020 * (1 - np.clip((t - 0.55) / 0.45, 0, 1) ** 1.5)
            row = []
            for v in np.linspace(-1, 1, 9):
                y = s * 0.480 + 0.026 * v
                z0 = float(D.Z_ROOF(np.array([x]), np.array([y]))[0])
                row.append((x, y, z0 - 0.002 + h * (1 - abs(v) ** 6)))
            rows.append(row)
        out.append(grid_obj(f'RaptorR_Body_RoofMarker_{n}', np.array(rows), mat='Mat_Gloss_Black_Pillar', collection=col, outward=(0, 0, 1)))
    return out

def cpillar_appliques(col):
    def Xb(y, z): return -1.152 - 0.004 * (y / 0.9) ** 2 + 0.135 * np.clip(z - 1.45, 0, None) ** 1.15
    edge = pchip([1.445, 1.60, 1.80, 1.925], [0.940, 0.910, 0.832, 0.745])
    zs = np.linspace(1.452, 1.918, 24)
    outer = [(float(edge(z)) - 0.002, z) for z in zs]
    inner = [(float(edge(z)) - 0.040, z) for z in zs[::-1]]
    ob = outline_panel('RaptorR_Body_Cab_CPillarTrim_L', outer + inner, Surf('front', lambda y, z: Xb(y, z) - 0.003, sign=-1.0), h=0.01,
                       bnd=0.004, hem=0.006, roll=0.003, mat='Mat_Gloss_Black_Pillar', collection=col)
    return ob, mirror_y(ob, 'RaptorR_Body_Cab_CPillarTrim_R')
