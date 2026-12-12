"""Rear: tailgate (outer, applique, FORD letters, handle, cap), taillamps, stepped bumper, exhaust tips, hitch, bed box."""
import numpy as np
from geo import resample
from mk import Surf, outline_panel, grid_obj, extrude_profile
from parts_front import rrect
import design as D

PAINT = 'Mat_Rapid_Red_Paint'
TG_Z0, TG_Z1 = 0.812, 1.452
def _smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)

def XT(y, z):
    """Crowned skin with the upper ledge stepping down towards the lamps,
    and the shallower return pressing across the bottom of the tailgate."""
    w = _smooth((np.abs(y) - .490) / .145)
    ledge = 1.326 - .024*w
    upper = _smooth((z - 1.267) / (ledge - 1.267))
    lower = _smooth((.927 - z) / .022) * _smooth((z - .813) / .034)
    return (-2.968 + .010 * (y / .82)**2 + .020*upper
            - .021*_smooth((z - ledge) / .034)
            + .011*_smooth((z - 1.425) / .027)
            - (.005 + .009*w) * lower)

TS = lambda d=0.0: Surf('front', lambda y, z: XT(y, z) - d, sign=-1.0)

def tailgate(col):
    out = {}
    tg = rrect(-.812, .812, TG_Z0, TG_Z1, .011)
    handle = rrect(-.214, .214, 1.348, 1.421, .015)
    out['outer'] = outline_panel('RaptorR_Tailgate_Outer', tg, TS(), holes=[handle], h=.014,
                                 bnd=.005, hem=.020, roll=.004, mat=PAINT, collection=col)
    # Body-colour top handle and circular camera in the recess, frame 22.
    out['bezel'] = outline_panel('RaptorR_Tailgate_HandleBezel', handle, TS(-.012), h=.009, hem=0,
                                 mat='Mat_Grille_Charcoal_Black', collection=col)
    out['handle'] = outline_panel('RaptorR_Tailgate_Handle', rrect(-.211,.211,1.364,1.419,.013),
                                  TS(.002), h=.008, hem=.017, roll=.003, mat=PAINT, collection=col)
    for key, name, y, z, r, d, mat in (
            ('cameraRing', 'CameraRing', -.140, 1.381, .020, .006, 'Mat_Frame_Black_Steel'),
            ('camera', 'Camera', -.140, 1.381, .013, .008, 'Mat_Gloss_Black_Pillar'),
            ('cameraEye', 'CameraEye', -.140, 1.381, .006, .009, 'Mat_Headlight_DarkChrome')):
        ring = [(y + r*np.cos(a), z + r*np.sin(a)) for a in np.linspace(0, 2*np.pi, 40, endpoint=False)]
        out[key] = outline_panel('RaptorR_Tailgate_' + name, ring, TS(d), h=.006, bnd=.0017,
                                 hem=.005, roll=.001, mat=mat, collection=col)
    out['release'] = outline_panel('RaptorR_Tailgate_Release', rrect(-.030,.030,1.397,1.414,.006),
                                   TS(.004), h=.007, hem=.004, roll=.001,
                                   mat='Mat_Trim_Matte_Black', collection=col)
    # Satin cladding with stepped moulded upper and lower fillets.
    def applique(y, z):
        x = XT(y, z) - .009
        w = 1 - _smooth((np.abs(y) - .746) / .059)
        return x - w * (.005 * _smooth((1.191 - z) / .014) * _smooth((z - 1.042) / .009)
                        + .0018 * _smooth((1.214 - z) / .007))
    out['applique'] = outline_panel('RaptorR_Tailgate_Applique', rrect(-.810,.810,.980,1.263,.007),
                                    Surf('front', applique, sign=-1), h=.010, bnd=.004,
                                    hem=.013, roll=.003, mat='Mat_Tailgate_Applique_Satin', collection=col)
    # The upper protective cap rolls over the outer edge and meets the cover.
    rows = []
    for y in np.linspace(-.81, .81, 49):
        x0 = XT(y, TG_Z1)
        rows.append([(x0-.014, y, 1.425), (x0-.013, y, 1.448), (x0-.011, y, 1.454),
                     (x0-.006, y, 1.458), (x0+.006, y, 1.460), (x0+.075, y, 1.460),
                     (x0+.078, y, 1.454), (x0+.078, y, 1.438)])
    out['cap'] = grid_obj('RaptorR_Tailgate_TopCap', np.array(rows), mat='Mat_Trim_Matte_Black',
                          collection=col, outward=(0,0,1))
    # Keep the bed face independent of the exterior pressings. The raised
    # channels become longitudinal ribs of the loading surface when lowered.
    def inner_x(y, z):
        rib = _smooth((np.cos(y * np.pi / .065) - .09) / .74)
        fade = _smooth((z - .904) / .044) * _smooth((1.400 - z) / .044)
        # Roll the hinge-side edge under the liner so the lowered panel
        # clears the corrugated floor for the last few degrees of travel.
        heel = .021 * _smooth((.852 - z) / .037)
        return -2.894 - heel + .007 * rib * fade * (1 - _smooth((np.abs(y)-.722)/.026))
    ys, zs = np.linspace(-.810,.810,153), np.linspace(TG_Z0,1.452,65)
    y, z = np.meshgrid(ys, zs, indexing='ij')
    out['inner'] = grid_obj('RaptorR_Tailgate_Inner', np.stack((inner_x(y,z), y, z), axis=-1),
                            mat='Mat_Spray_Bedliner', collection=col, outward=(1,0,0))
    for s in (1, -1):
        rows = [[(XT(.812,z)+.012, s*.812, z), (inner_x(.81,z), s*.81, z)] for z in zs]
        out['edge' + str(s)] = grid_obj('RaptorR_Tailgate_Edge', np.array(rows),
                                         mat='Mat_Trim_Matte_Black', collection=col, outward=(0,s,0))
    rows = [[(XT(y,TG_Z0)+.012, y, TG_Z0), (inner_x(y,TG_Z0), y, TG_Z0)] for y in ys]
    out['bottom'] = grid_obj('RaptorR_Tailgate_Sill', np.array(rows), mat='Mat_Trim_Matte_Black',
                             collection=col, outward=(0,0,-1))
    return out

def rear_bumper(col):
    """Trapezoidal plate pocket with two sloped shoulders, tread inserts and
    a steel lower return above the 2024 Raptor's twin exhausts."""
    out = {}
    steel, step = 'Mat_Bumper_Steel_Charcoal', 'Mat_Trim_Matte_Black'
    black = 'Mat_Grille_Charcoal_Black'
    def XRB(y, z):
        a = np.abs(y)
        lower = .036 * _smooth((.606 - z) / .064)
        upper = .038 * _smooth((z - .737) / .038)
        corner = .014*a**3 + .110 * np.clip((a - .82) / .135, 0, 1)**2
        # The lower trough emerges into the bottom of the plate surround.
        deep = .006 * _smooth((a - .200) / .085)
        return -3.075 + lower + upper + corner + deep

    half = [(0,.545),(.522,.545),(.551,.551),(.606,.618),(.628,.630),(.667,.636),
            (.909,.642),(.947,.649),(.954,.658),(.956,.783),(.948,.806),(.936,.810),
            (.834,.810),(.819,.803),(.800,.780),(.787,.777),(0,.777)]
    face = half + [(-y,z) for y,z in half[-2:0:-1]]
    pocket = [(-.200,.589),(.200,.589),(.217,.593),(.229,.609),(.293,.749),
              (.293,.757),(.283,.764),(-.283,.764),(-.293,.757),(-.293,.749),
              (-.229,.609),(-.217,.593)]
    out['face'] = outline_panel('RaptorR_Rear_Bumper', face, Surf('front', XRB, sign=-1),
                                holes=[pocket], h=.014, bnd=.004, hem=.043, hem_holes=False,
                                roll=.005, mat=steel, collection=col)
    # Form the returns explicitly. A hem along the normal of the curved
    # bumper would project into the plate opening near the lower corners.
    loop = resample(pocket, 270, closed=True)
    y, z = loop.T
    lip = XRB(y,z)
    rows = np.stack([np.stack((lip + t*(-2.999-lip), y*(1-.055*t),
                               .677+(z-.677)*(1-.041*t)), axis=-1)
                     for t in (0,.05,.95,1)], axis=1)
    out['well_lip'] = grid_obj('RaptorR_Rear_Bumper_Recess', rows, closed_u=True, mat=step, collection=col,
                               outward=lambda p: np.stack([np.zeros(len(p)),-p[:,1],.677-p[:,2]], axis=-1))
    out['platewell'] = outline_panel('RaptorR_Rear_Bumper_PlateWell', pocket,
                                     Surf('front', lambda y,z: -2.999 + 0*y, sign=-1),
                                     h=.015, hem=0, mat=black, collection=col)

    # Narrow band of steel under each moulded tread. The angled inner edges
    # pick up the two vertical plate lights in the Ford rear view.
    shoulder = [(.246,.596),(.304,.725),(.322,.739),(.810,.739),(.841,.752),
                (.911,.753),(.916,.765),(.840,.764),(.806,.754),(.320,.754),
                (.300,.745),(.292,.733),(.234,.596)]
    for s, nm in ((1,'L'),(-1,'R')):
        def accent(label, poly, d, mat):
            return outline_panel('RaptorR_Rear_Bumper_' + label + '_' + nm,
                                 [(s*y,z) for y,z in poly],
                                 Surf('front', lambda y,z: XRB(y,z)-d, sign=-1),
                                 h=.009, bnd=.003, hem=.007, roll=.0018, mat=mat, collection=col)
        out['lip' + nm] = accent('Shoulder', shoulder, .004, step)
        out['light' + nm] = accent('PlateLight', [(.261,.660),(.266,.658),(.282,.694),(.277,.696)],
                                   .0048, 'Mat_Taillight_Clear_Accent')
        for d,r,mat,label in ((.002,.015,black,'SensorRing'),(.003,.010,steel,'Sensor')):
            circle = [(.881+r*np.cos(a),.700+r*np.sin(a)) for a in np.linspace(0,2*np.pi,32,endpoint=False)]
            accent(label, circle, d, mat)
        # Recessed socket and plug cover next to the number plate.
        z0 = .612 if s==1 else .691
        out['socket'+nm] = extrude_profile('RaptorR_Rear_Bumper_Socket_' + nm,
                               rrect(s*.192-.026,s*.192+.026,z0,.746,.011), 'x', .024,
                               origin=(-3.021,0,0), mat=step, bevel=.003, collection=col)
        out['cover'+nm] = extrude_profile('RaptorR_Rear_Bumper_PlugCap_' + nm,
                               rrect(s*.192-.022,s*.192+.022,.694,.741,.019), 'x', .006,
                               origin=(-3.025,0,0), mat=black, bevel=.002, collection=col)

    # The tread tapers in plan at the outer corners. Build the raised cleats
    # into the same mesh so this adds no draw calls per rib.
    rows = []
    for y in np.linspace(-.800,.800,481):
        x0 = XRB(y,.777)
        w = _smooth((abs(y)-.300)/.045) * _smooth((.796-abs(y))/.026)
        rib = .0045*w*_smooth((np.cos(y*np.pi/.016)+.36)/.72)
        rows.append([(x0,y,.775), (x0+.006,y,.780), (x0+.012,y,.782+rib),
                     (x0+.046,y,.782+rib), (x0+.053,y,.779), (-2.835,y,.777)])
    out['step'] = grid_obj('RaptorR_Rear_Bumper_StepPad_C',np.array(rows),mat=step,
                           collection=col,outward=(0,0,1))
    for s, nm in ((1,'L'),(-1,'R')):
        rows = []
        for y in np.linspace(.799,.954,36):
            z = .778+.032*_smooth((y-.799)/.032)
            x0 = XRB(y,z)
            rows.append([(x0,s*y,z), (x0+.010,s*y,z+.004), (-2.860,s*y,z+.003)])
        out['corner'+nm] = grid_obj('RaptorR_Rear_Bumper_StepPad_'+nm,np.array(rows),
                                     mat=step,collection=col,outward=(0,0,1))
    # Two horizontal recovery loops below the cut-outs, inboard of the tips.
    # Their short mounting blocks turn up into the bumper reinforcement.
    for sign, side in ((1,'L'),(-1,'R')):
        yc = sign * .523
        path = [(-2.836, yc-.075), (-2.953,yc-.075)]
        path += [(-2.953-.036*np.sin(a), yc-.039-.036*np.cos(a))
                 for a in np.linspace(0,np.pi/2,10)[1:]]
        path += [(-2.953-.036*np.cos(a), yc+.039+.036*np.sin(a))
                 for a in np.linspace(0,np.pi/2,10)]
        path.append((-2.836, yc+.075))
        path = np.asarray(path)
        # Bisect the tangents even at the ends of the long straight rails.
        t = np.diff(path,axis=0)
        t /= np.linalg.norm(t,axis=1,keepdims=True)
        tangent = np.vstack((t[0], t[:-1]+t[1:], t[-1]))
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        a = np.linspace(0,2*np.pi,18,endpoint=False)
        ring = .017*np.cos(a)
        rows = np.array([np.stack((x-ty*ring, y+tx*ring, .560+.017*np.sin(a)),axis=1)
                         for (x,y),(tx,ty) in zip(path,tangent)])
        out['loop'+side] = grid_obj('RaptorR_Rear_Bumper_TowLoop_'+side, rows,
                                    closed_v=True, flip=True, mat='Mat_Frame_Black_Steel',
                                    collection=col, outward=None)
        out['mount'+side] = extrude_profile('RaptorR_Rear_Bumper_TowMount_'+side,
                                 rrect(yc-.097,yc+.097,.537,.667,.012),'x',.092,
                                 origin=(-2.852,0,0),mat=black,bevel=.004,collection=col)
    # Keep the original frame receiver's lowest point and departure angle.
    # A boxed bore and square lip give it depth from below the bumper.
    lip = rrect(-.032,.032,.518,.582,.005)
    bore = rrect(-.0254,.0254,.5246,.5754,.003)
    out['hitch'] = outline_panel('RaptorR_Rear_Hitch', lip,
                                Surf('front',lambda y,z:-3.070 + 0*y,sign=-1), holes=[bore],
                                h=.004, bnd=.002, hem=.089, roll=.001, mat='Mat_Frame_Black_Steel',collection=col)
    out['hitch_bore'] = extrude_profile('RaptorR_Rear_Hitch_Bore',lip,'x',.213,
                                       origin=(-2.983,0,0),mat='Mat_Underbody_Exhaust_Soot',
                                       bevel=.003,collection=col)
    return out

def bed_box(col):
    """inner bed: floor, front wall, side walls with wheel tubs, rail caps"""
    out = {}
    x0, x1 = D.BED_REAR_X + 0.075, D.BED_FRONT_X - 0.050
    zf, zt = D.BED_FLOOR_Z, D.BED_RAIL_Z
    # floor with corrugations
    xs = np.linspace(x0, x1, 40); ys = np.linspace(-0.828, 0.828, 61)
    P = np.zeros((len(xs), len(ys), 3))
    for i, x in enumerate(xs):
        P[i, :, 0] = x; P[i, :, 1] = ys
        P[i, :, 2] = zf + 0.010 * (np.cos(ys / 0.828 * np.pi * 7) > 0.2)
    out['floor'] = grid_obj('RaptorR_Bed_Floor', P, mat='Mat_Spray_Bedliner', collection=col, outward=(0, 0, 1))
    # side walls (inner) with wheel tubs
    for s, nm in ((1, 'L'), (-1, 'R')):
        zs = np.linspace(zf, zt - 0.02, 14); xs = np.linspace(x0, x1, 50)
        P = np.zeros((len(xs), len(zs), 3))
        for i, x in enumerate(xs):
            for j, z in enumerate(zs):
                yw = 0.828 + 0.010 * (z - zf) / (zt - zf)
                # wheel tub: bulge inward around rear axle below 1.12 m
                dx = (x + D.WB2) / 0.62; dz = (z - zf) / 0.24
                tub = max(0.0, 1 - dx * dx) * max(0.0, 1 - max(0.0, dz - 0.8) * 4)
                yw -= 0.185 * min(1.0, tub * 1.6)
                P[i, j] = (x, s * yw, z)
        out['wall' + nm] = grid_obj(f'RaptorR_Bed_InnerWall_{nm}', P, mat='Mat_Spray_Bedliner', collection=col, outward=(0, -s, 0))
        # rail cap (black) over the bedside top
        rows = []
        for x in np.linspace(D.BED_FRONT_X - 0.004, D.BED_REAR_X + 0.004, 60):
            rows.append([(x, s * 0.824, zt - 0.012), (x, s * 0.840, zt), (x, s * 0.905, zt + 0.003), (x, s * 0.930, zt - 0.004)])
        out['cap' + nm] = grid_obj(f'RaptorR_Bed_RailCap_{nm}', np.array(rows), mat='Mat_Trim_Matte_Black', collection=col, flip=(s < 0))
    # front wall
    ys = np.linspace(-0.828, 0.828, 30); zs = np.linspace(zf, zt - 0.01, 14)
    P = np.array([[(x1, y, z) for z in zs] for y in ys])
    out['front'] = grid_obj('RaptorR_Bed_Bulkhead', P, mat='Mat_Spray_Bedliner', collection=col, outward=(-1, 0, 0))
    return out
