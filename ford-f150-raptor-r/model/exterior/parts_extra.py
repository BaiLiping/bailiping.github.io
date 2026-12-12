"""Closures' inner faces, tonneau cover, bed details, fuel pocket, plate, badges, markers, rear bumper wings."""
import numpy as np, bpy
from geo import pchip, resample, spline
from mk import Surf, outline_panel, make_obj, grid_obj, mirror_y, extrude_profile, perim
from parts_front import rrect
import design as D

PAINT = 'Mat_Rapid_Red_Paint'

def box(name, x0, x1, y0, y1, z0, z1, mat, col, bevel=0.0):
    P = [(y0, z0), (y1, z0), (y1, z1), (y0, z1)]
    return extrude_profile(name, P, 'x', x1 - x0, origin=(x0, 0, 0), mat=mat, bevel=bevel, collection=col)

def door_shell(col, name, outline, depth=0.024, inner_mat=PAINT):
    """closing faces of a door: band from the skin edge inward by `depth`, plus inner sheet"""
    O = resample(np.asarray(outline, float), max(40, int(perim(outline) / 0.01)), closed=True)
    ring_out = []; ring_in = []
    for (x, z) in O:
        yo = D.Y_SIDE(np.array([x]), np.array([z]))[0] - 0.012
        ring_out.append((x, yo, z)); ring_in.append((x, yo - depth, z))
    P = np.array([ring_out, ring_in]).transpose(1, 0, 2)
    band = grid_obj(name + '_Edge', P, mat=inner_mat, collection=col, closed_u=True,
                    outward=lambda p: np.stack([p[:, 0] - O[:, 0].mean(), np.zeros(len(p)), p[:, 2] - O[:, 1].mean()], 1))
    return band, None

def tonneau(col):
    out = {}
    zt = D.BED_RAIL_Z + 0.004      # cover top flush with the rail caps
    leaves = (('Header', -1.205, -1.398), ('Front', -1.401, -1.995), ('Middle', -1.998, -2.478), ('Rear', -2.481, -2.938))
    for nm, xa, xb in leaves:
        x0, x1 = min(xa, xb), max(xa, xb)
        out[nm] = [
            box(f'RaptorR_Tonneau_{nm}_Frame', x0, x1, -0.836, 0.836, zt - 0.026, zt - 0.004, 'Mat_Grille_Charcoal_Black', col),
            box(f'RaptorR_Tonneau_{nm}_Panel', x0 + 0.030, x1 - 0.030, -0.808, 0.808, zt - 0.004, zt, 'Mat_Tonneau_Powder_Coat', col),
            box(f'RaptorR_Tonneau_{nm}_FrontEdge', x1 - 0.030, x1, -0.818, 0.818, zt - 0.004, zt + 0.0005, 'Mat_Trim_Matte_Black', col),
            box(f'RaptorR_Tonneau_{nm}_RearEdge', x0, x0 + 0.030, -0.818, 0.818, zt - 0.004, zt + 0.0005, 'Mat_Trim_Matte_Black', col),
            box(f'RaptorR_Tonneau_{nm}_SideSeal_L', x0 + 0.002, x1 - 0.002, 0.808, 0.822, zt - 0.004, zt, 'Mat_Trim_Matte_Black', col),
            box(f'RaptorR_Tonneau_{nm}_SideSeal_R', x0 + 0.002, x1 - 0.002, -0.822, -0.808, zt - 0.004, zt, 'Mat_Trim_Matte_Black', col)]
    for s, n in ((1, 'L'), (-1, 'R')):
        out['guide' + n] = box(f'RaptorR_Tonneau_Guide_{n}', -2.945, -1.205, min(s * 0.838, s * 0.862), max(s * 0.838, s * 0.862),
                               zt - 0.030, zt - 0.003, 'Mat_Grille_Charcoal_Black', col)
    out['pivots'] = {'Pivot_Tonneau_Middle': (-1.9965, 0.0, zt + 0.023), 'Pivot_Tonneau_Rear': (-2.4795, 0.0, zt + 0.003)}
    return out

def bed_details(col):
    out = []
    for s, n in ((1, 'L'), (-1, 'R')):
        for x in (-1.285, -2.840):
            out.append(box(f'RaptorR_Bed_StakeCap_{n}', x - 0.029, x + 0.029, min(s * 0.86, s * 0.905), max(s * 0.86, s * 0.905),
                           D.BED_RAIL_Z + 0.002, D.BED_RAIL_Z + 0.006, 'Mat_Grille_Charcoal_Black', col))
        out.append(box(f'RaptorR_Bed_CargoLight_{n}', -1.300, -1.270, min(s * 0.818, s * 0.827), max(s * 0.818, s * 0.827), 1.36, 1.42,
                       'Mat_LED_Headlight_White', col))
        for x in (-1.32, -2.80):
            out.append(box(f'RaptorR_Bed_TieDown_{n}', x - 0.03, x + 0.03, min(s * 0.808, s * 0.826), max(s * 0.808, s * 0.826), 1.05, 1.10,
                           'Mat_Chrome_Hardware', col, bevel=0.006))
    return out

def fuel_pocket(col):
    ang = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    rows = []
    for d, r in ((0.000, 0.082), (0.010, 0.080), (0.045, 0.072), (0.050, 0.0)):
        rows.append([(-1.375 + r * np.cos(a), D.Y_SIDE(np.array([-1.375]), np.array([1.205]))[0] - 0.002 - d, 1.205 + r * np.sin(a)) for a in ang])
    P = np.array(rows).transpose(1, 0, 2)
    pocket = grid_obj('RaptorR_Fuel_Pocket', P, mat='Mat_Trim_Matte_Black', collection=col, closed_u=True, outward=(0, 1, 0))
    neck = []
    for d, r in ((0.038, 0.034), (0.046, 0.034), (0.046, 0.020)):
        neck.append([(-1.375 + r * np.cos(a), D.Y_SIDE(np.array([-1.375]), np.array([1.205]))[0] - 0.002 - d, 1.205 + r * np.sin(a)) for a in ang])
    nk = grid_obj('RaptorR_Fuel_CaplessNeck', np.array(neck).transpose(1, 0, 2), mat='Mat_Grille_Charcoal_Black', collection=col, closed_u=True, outward=(0, 1, 0))
    return pocket, nk

def plate(col):
    # The 305 x 152 mm plate sits on spacers in front of the pocket back.
    P = rrect(-.1525, .1525, .601, .753, .006)
    ob = outline_panel('RaptorR_Rear_LicensePlate', P,
                       Surf('front',lambda y,z:-3.012 + 0*y,sign=-1),h=.03,bnd=.003,
                       hem=0,mat='Mat_License_Plate_MN',collection=col)
    me = ob.data
    uvl = me.uv_layers.new(name='UVMap')
    for loop in me.loops:
        co = me.vertices[loop.vertex_index].co
        uvl.data[loop.index].uv = ((.1525-co.y)/.305,(co.z-.601)/.152)
    extrude_profile('RaptorR_Rear_Bumper_PlateFrame',rrect(-.157,.157,.597,.757,.008),
                    'x',.014,origin=(-3.011,0,0),mat='Mat_Frame_Black_Steel',bevel=.002,collection=col)
    return ob

def badges(col):
    """Raised F-150 and RAPTOR badges with a separate orange R. Coordinates
    in the wordmarks run left to right as seen from behind the truck."""
    from parts_rear import TS
    out = []
    # Outline and counters in local letter coordinates.
    glyphs = {
        'F': ([(0,0),(3,0),(3,4),(9,4),(9,6.5),(3,6.5),(3,7.5),(10,7.5),(10,10),(0,10)], []),
        '-': ([(0,4),(8,4),(8,6),(0,6)], []),
        '1': ([(1,7),(4,7),(4,0),(8,0),(8,10),(4,10),(1,9)], []),
        '5': ([(0,0),(8,0),(10,2),(10,5),(8,6.5),(3,6.5),(3,7.5),(10,7.5),
               (10,10),(0,10),(0,4),(7,4),(7,2.4),(0,2.4)], []),
        '0': ([(0,2),(2,0),(8,0),(10,2),(10,8),(8,10),(2,10),(0,8)],
              [[(3,2.5),(7,2.5),(7,7.5),(3,7.5)]]),
        'R': ([(0,0),(3,0),(3,3.8),(5,3.8),(11,-2),(8,4),(10,5.5),(10,8.5),
               (8.5,10),(0,10)], [[(3,6),(7,6),(7,8),(3,8)]]),
        'A': ([(0,0),(2.8,0),(3.5,2),(6.5,2),(7.2,0),(10,0),(6.6,10),(3.4,10)],
              [[(4,4),(6,4),(5,7.5)]]),
        'P': ([(0,0),(3,0),(3,3.8),(8,3.8),(10,5.5),(10,8.5),(8.5,10),(0,10)],
              [[(3,6),(7,6),(7,8),(3,8)]]),
        'T': ([(0,7.5),(3.5,7.5),(3.5,0),(6.5,0),(6.5,7.5),(10,7.5),(10,10),(0,10)], [])
    }
    glyphs['O'] = glyphs['0']
    for word, label, y0, width, height in (('F-150','F150',.759,.167,.022),
                                            ('RAPTOR','RAPTOR',-.535,.177,.024),
                                            ('R','CodeOrangeR',-.721,.046,.032)):
        mat = 'Mat_Code_Orange_Accent' if word=='R' else 'Mat_Gloss_Black_Pillar'
        letters = []
        for i, char in enumerate(word):
            def points(poly):
                return [(y0 - width*(i*11.4+u)/(len(word)*11.4-1.4), 1.016+height*(v-5)/10)
                        for u,v in poly]
            outline, holes = glyphs[char]
            letters.append(outline_panel('RaptorR_Tailgate_Badge_'+label,points(outline),
                                          TS(.016),holes=[points(h) for h in holes],h=.004,
                                          bnd=.0012,hem=.007,roll=.0008,mat=mat,collection=col))
        # One selectable mesh for each complete badge.
        if len(letters)>1:
            with bpy.context.temp_override(active_object=letters[0],object=letters[0],
                                           selected_editable_objects=letters):
                bpy.ops.object.join()
        out.append(letters[0])
    return out

def rear_bumper_wings(col):
    """Roll the bumper corners onto the chamfered side caps below the lamps."""
    out = []
    for s, n in ((1,'L'),(-1,'R')):
        rows = []
        for x in np.linspace(-2.968,-2.500,38):
            t = (x+2.968)/.468
            yb = D.Y_SIDE(x,.750)+.014 + .005*np.clip(1-t/.22,0,1)**2
            z0 = .644+.048*t**1.5
            z1 = .847-.039*np.clip((t-.725)/.275,0,1)**2 - .023*np.clip(1-t/.08,0,1)**2
            section = [(yb-.036,z0-.010),(yb-.024,z0-.007),(yb-.014,z0-.002),
                       (yb-.006,z0+.010),(yb-.003,z0+.022),(yb,z0+.033),
                       (yb+.003,z1-.048),(yb+.002,z1-.038),(yb-.002,z1-.028),
                       (yb-.003,z1-.010),(yb-.005,z1-.002),(yb-.058,z1)]
            rows.append([(x,s*y,z) for y,z in section])
        out.append(grid_obj('RaptorR_Rear_Bumper_Wing_'+n,np.array(rows),
                            mat='Mat_Bumper_Steel_Charcoal',collection=col,outward=(0,s,0)))
    return out

def hood_underside(col):
    HS = Surf('top', lambda x, y: D.Z_HOOD(x, y) - 0.028, sign=-1.0)
    xs = np.linspace(D.HOOD_REAR_X + .06, D.X_HOOD_EDGE(.78) - .03, 40)
    front = [(D.X_HOOD_EDGE(y) - .03, y) for y in np.linspace(-.78, .78, 64)]
    outline = [(x, -.78) for x in xs[:-1]] + front + [(x, .78) for x in xs[-2::-1]]
    return outline_panel('RaptorR_Hood_InsulatorPad', outline, HS, h=0.06, hem=0.0, hem_outer=False, mat='Mat_Eng_Battery_Blanket', collection=col)
