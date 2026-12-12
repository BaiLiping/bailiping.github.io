"""AW11 4A-GZE accessory drive and supercharger, in car millimetres.

The reference poses use the Farthing US rebuild and JDM Westcoast's belt-on
4A-GZE. See the 1988 MR2 Repair Manual EM-55, SC-5, SC-9 and CH-6. Coordinates
are photographic fits. Small hidden sections and hardware are approximate.
"""
import math

import numpy as np
from shapely.geometry import Polygon, Point, LineString
from shapely.ops import unary_union

from shapes import BODY, X, Y, Z, box, cylinder, extrude, framed, lathe, loft, ring, text3d, tube, unit

# The timing end faces the passenger side. Looking at it, X is right and Z is up.
OUT = -Y
CRANK = (-1019, 418)
WATER = (-1091, 532)
BLOWER = (-1217, 510)
ALTERNATOR = (-829, 576)
COMPRESSOR = (-823, 379)
SC_IDLER = (-1141, 424)
AC_IDLER = (-937, 527)
SC_TRACK = -430
AC_TRACK = -454
TAU = math.tau


def _axle(xz, y):
    return np.array([xz[0], y, xz[1]], float)


def _ray(a):
    return math.cos(a)*X + math.sin(a)*Z


def _face(shape, y, depth):
    """Extrude a front elevation in X/Z about the stated transverse position."""
    return framed(extrude(shape, depth), y*Y, X, Z)


def _link(points, radius, y, depth):
    return _face(LineString(points).buffer(radius, resolution=5), y, depth)


def _soft(poly, r):
    # Round both convex and concave corners while preserving the drawn contour.
    return poly.buffer(-r, resolution=4).buffer(2*r, resolution=4).buffer(-r, resolution=4)


def _add(g, tag):
    return lambda mat, mesh: g.part('MR2_Eng_' + tag, mat, mesh)


def _bolt(add, p, r=5, h=4, mat='steel', axis=OUT, washer=True):
    p = np.asarray(p, float)
    if washer:
        add(mat, cylinder(p-axis*.6, p+axis*1.1, 1.28*r, 14))
    add(mat, lathe(p, axis, [(r,-.25),(r,h-.117*r),(.883*r,h)],6))


def _rim(add, mat, p, axis, r, wall, length, n=40):
    """Hollow sleeve, centered axially so both lips remain visible."""
    a = .5*length
    add(mat, lathe(p, axis, [(r-wall,-a),(r,-a),(r,a),(r-wall,a),(r-wall,-a)], n))


def _timing(g):
    add = _add(g, 'TimingCover_CamDrive')
    cover = g.material('camHousing','#43464a',.074,.44)
    recess = g.material('camInset','#2b2e31',.065,.51)
    # The upper moulding crowns gently over the twin cam pulleys. Two through
    # bolts lie high in its corners, above a deeply recessed fluted panel.
    top = [
        (-1144,744),(-1142,752),(-1136,757),(-1098,763),(-1069,765),
        (-1020,766),(-970,765),(-939,762),(-902,757),(-895,751),(-893,743),
        (-893,652),(-898,645),(-909,640),(-976,637),(-1079,637),
        (-1126,641),(-1139,647),(-1144,656)
    ]
    contour = _soft(Polygon(top), 6)
    # A two-step parting flange sits proud of the back gasket.
    add(recess, _face(contour.buffer(.9), -373.35, 7.3))
    add(cover, _face(contour.buffer(1.7), -380, 6))
    add('black', _face(contour.buffer(.2), -384, 3))
    # Section offsets keep the cover edges rounded in a profile view. The
    # middle molding blends into the lower timing guard behind the two belts.
    outline = np.asarray(contour.exterior.coords)[:-1]
    center = np.array([-1019.,702.])
    def section(y, sx, sz):
        x,z = ((outline-center)*[sx,sz]+center).T
        return np.c_[x,np.full(len(x),y),z]
    add(cover, loft([section(*v) for v in [
        (-384,.999,.996),(-388,1,1),(-408,.994,.997),
        (-412,.987,.978),(-414,.96,.948),(-415,.946,.924)
    ]]))
    # Front elevation is asymmetric: the two bolt seats push the inset to the
    # right. The horizontal ribs stop at the edge of the small printed tablet.
    panel = _soft(Polygon([(-1118,654),(-901,654),(-901,731),(-1118,731)]), 9)
    add('black', _face(panel.buffer(2), -415.2, 1.7))
    add(recess, _face(panel,-416.0,1.3))
    for j in range(15):
        z = 659.8 + 4.68*j
        trim = 3.2 if j in (0,14) else .3
        spans = [(-1117+trim,-902-trim)]
        if 681 < z < 708:
            spans = [(-1117,-1000),(-913,-902)]
        for a,b in spans:
            add(cover, box(((a+b)/2,-417.2,z),(b-a,2.4,2.15),.75,1))
    add(cover, box((-956.5,-417.2,694.5),(88,3.8,26.8),1.6,2))
    add('black', box((-956.5,-419,694.5),(84.6,.9,23.5),.38,1))
    add('white', text3d('4A-GZE',(-956.5,-419.59,694.5),X,Z,75.2,16.9,.45,.055))
    for x in (-1132,-906):
        p = _axle((x,747),-415)
        add('black', lathe(p,OUT,[(10,-3),(10,0),(9,2),(8.2,2),(8.2,0)],20))
        _bolt(add,p,5.75,4.7)
    middle = Polygon([
        (-1135,643),(-905,643),(-914,606),(-909,590),
        (-917,555),(-937,541),(-946,487),(-965,441),
        (-974,393),(-992,380),(-1047,380),(-1063,403),
        (-1063,484),(-1084,515),(-1098,551),(-1120,592)
    ])
    lower = _soft(middle,7)
    lower = lower.difference(Point(*WATER).buffer(34.85,resolution=10))
    lower = lower.difference(Point(*CRANK).buffer(21.3,resolution=8))
    # A second relief follows the back of the oil pump at the crank.
    add(cover, _face(lower,-398.5,23))
    back = lower.difference(Point(*CRANK).buffer(75,resolution=14))
    add(cover, _face(back,-378.7,17.4))
    # Mold seams, the tapered stiffened area under the engine mount and
    # the small inspection plug at the split between the two lower shells.
    for shift in (-4,1.2):
        add('black',_link([(-1117,591+shift),(-1083,591+shift),(-1073,589+shift),
                           (-982,589+shift),(-967,591+shift),(-912,591+shift)],1.9,-410.5,4))
    bridge = _soft(Polygon([(-1088,636),(-949,636),(-987,548),(-1034,548)]),4)
    add(recess,_face(bridge,-410,3.2))
    add(cover,_face(bridge.buffer(-4),-412,2.2))
    for x,z in [(-1118,591),(-913,591),(-1050,613),(-950,492),(-1056,482)]:
        p = _axle((x,z),-413)
        add('black', cylinder(p+Y*6,p,8,18))
        _bolt(add,p,5,4.2)
    add('black', cylinder((-1028,-409,514),(-1028,-414,514),10,20))
    add('steel', cylinder((-1028,-413,514),(-1028,-415,514),2.6,10))

    # Mount tab with three actual bores, visible on the unbelted rebuild.
    mount = _add(g,'Accessory_EngineMount')
    # The ignition coil on the adjacent bracket limits the width of this arm.
    x_offset = X * 10
    arm = _soft(Polygon([(-1030,-411),(-983,-411),(-981,-455),
                         (-986,-472),(-1024,-472),(-1033,-459)]),4)
    for x,y,r in [(-1017,-459,5.7),(-992,-459,5.7),(-1007,-439,4.1)]:
        arm = arm.difference(Point(x,y).buffer(r,resolution=5))
    mount('iron',extrude(arm,13).apply_translation(Z*611+x_offset))
    mount('steel',extrude(arm.buffer(-.85),1.6).apply_translation(Z*617.8+x_offset))
    mount('iron',_face(_soft(Polygon([(-1031,616),(-982,616),(-990,585),(-1014,585)]),4),-421,23).apply_translation(x_offset))
    _bolt(mount,(-987,-432.7,593),6,4)
    q = np.array([-1007.,-459.,566.])
    mount('steel',cylinder(q,q+Z*53,4.2,14))
    _bolt(mount,q,7.3,6.6,axis=-Z)
    # The thread is modeled where the long bolt clears the underside.
    for h in np.arange(2,27,1.65):
        mount('steel',lathe(q,Z,[(4.,h),(4.65,h+.6),(4.,h+1.23)],12))
    mount('steel',cylinder(q+Z*48,q+Z*53,7.4,18))
    mount('iron',cylinder(q+Z*53,q+Z*54.2,4.7,14))


def _belt_mesh(stations, y, width, thickness=4.2):
    """Sweep a flat belt over exact common tangents. A negative-radius
    station bears on the flat back of the belt, reversing that local wrap.
    All circles are in the same X/Z plane. The centerline is half a belt
    thickness away from each contact surface.
    """
    centers = np.array([point for point,_ in stations],float)
    radii = np.array([r for _,r in stations],float)
    sign = np.sign(radii)
    radii += sign*thickness/2
    delta = np.roll(centers,-1,axis=0)-centers
    distances = np.linalg.norm(delta,axis=1)
    along = delta/distances[:,None]
    proj = (radii-np.roll(radii,-1))/distances
    if np.max(np.abs(proj)) >= 1:
        raise ValueError('Insufficient clearance between belt stations')
    normals = along*proj[:,None] + np.c_[-along[:,1],along[:,0]]*np.sqrt(1-proj[:,None]**2)
    theta = np.arctan2(normals[:,1], normals[:,0])
    wraps = (-sign*(theta-np.roll(theta,1))) % TAU
    w, h = width/2, thickness/2
    # The belt body has two small chamfers on its outside and five V ribs on
    # the inner face. This makes the cross-section read when viewing end-on.
    xsec = [(-w,h-.6),(-w+.6,h),(w-.6,h),(w,h-.6),(w,-h+.55)]
    for j in range(5):
        b = w-j*width/5
        xsec += [(b-.77,-h),(b-width/5+.77,-h),(b-width/5,-h+.55)]
    rings = []
    for i,(center,r,arc) in enumerate(zip(centers,radii,wraps)):
        count = max(4,math.ceil(arc*11))
        for a in np.linspace(theta[i-1],theta[i-1]-sign[i]*arc,count+1):
            normal = _ray(a)
            c = _axle(center,y) + r*normal
            rings.append([c+Y*u+normal*v for u,v in xsec])
    return loft(rings,closed=True)


def _belt_stamp(g):
    # Three rows of worn white type repeat across the outside of the five-rib
    # belt on donor photo 11. The arc follows the actual lower crank track.
    from PIL import Image, ImageDraw
    from markings import typeface
    art=Image.new('RGB',(960,160),'#202125')
    draw=ImageDraw.Draw(art)
    for y in (41,80,119):
        for x in (21,492):
            draw.polygon([(x,y+8),(x+9,y-9),(x+18,y+8)],fill='#9c9b96')
            draw.text((x+22,y),'MITSUBOSHI',font=typeface(26),anchor='lm',fill='#acaaa5')
            draw.text((x+196,y),'5PK1030',font=typeface(31),anchor='lm',fill='#b9b9b5')
            draw.text((x+364,y),'5PK',font=typeface(24),anchor='lm',fill='#898b8b')
    p = _axle(CRANK,AC_TRACK)
    sections=[]
    uv=[]
    for f in np.linspace(0,1,39):
        v=_ray(math.pi+.67-1.34*f)
        sections.append([p+69.3*v+8*Y,p+69.3*v-8*Y,p+68.89*v-8*Y,p+68.89*v+8*Y])
        uv.extend([(f,0),(f,1),(f,1),(f,0)])
    m=loft(sections)
    uv.extend([(0.,.5),(1.,.5)])
    # Keep the normal of the rubber backing, including across both long edges.
    rad=m.vertices-p
    rad[:,1]=0.
    m.vertex_normals = rad/np.linalg.norm(rad,axis=1)[:,None]
    g.print_surface('MR2_Eng_Accessory_Belt_ACMarking',art,m,uv,roughness=.61)


def _tracks(g):
    # The 5PK950 blower belt and the 5PK1030 air-conditioned accessory belt
    # yield 950.02 mm and 1030.01 mm here, measured on the analytic curves.
    add = _add(g,'Accessory_Belts')
    add('rubber',_belt_mesh([(BLOWER,61.35),(WATER,54.5),(CRANK,72.5),
                             (SC_IDLER,-41.5)],SC_TRACK,17.6))
    add('rubber',_belt_mesh([(CRANK,65),(AC_IDLER,-43),(ALTERNATOR,30),
                             (COMPRESSOR,66.3)],AC_TRACK,17.6))


def _grooved(add,center,y,r,width,mat='iron',teeth=4,n=48):
    """Rolled edge, multi-rib land and shoulder around a separate pulley web."""
    w=width/2
    profile=[(r-5.5,-w-1.6),(r-.4,-w-1.6),(r+1.15,-w-.65),(r,-w)]
    for i in range(teeth):
        v=-w+i*width/teeth
        profile.extend([(r-1.0,v+.5*width/teeth),(r,v+width/teeth)])
    profile.extend([(r+1.15,w+.65),(r-.4,w+1.6),(r-5.5,w+1.6),profile[0]])
    add(mat,lathe(_axle(center,y),OUT,profile,n))


def _drives(g):
    # The double-step crank damper has separate lands on the two belt planes.
    add = _add(g,'Accessory_Crank')
    _grooved(add,CRANK,SC_TRACK,72.5,18,'iron',5,56)
    _grooved(add,CRANK,AC_TRACK,65,18,'iron',5,56)
    p = _axle(CRANK,-418)
    add('iron', lathe(p,OUT,[(55,-2),(69,-2),(69,22),(70,23),(70,25),(63,25),
                                 (62,43),(60,45),(55,45),(53,44),(53,18),(55,17),(55,-2)],56))
    add('black', lathe(p,OUT,[(48,1),(55,1),(55,43),(51,43),(51,19),(48,16),(48,1)],48))
    add('iron',lathe(p,OUT,[(18,-14),(22,-12),(22,18),(16,21)],32))
    # Open web in the center of the harmonic balancer, with two pin holes in
    # opposing arms. The hub and outer wall are separate from this stamped web.
    web = [Point(*CRANK).buffer(21,resolution=8)]
    for i in range(4):
        t = math.pi/4+i*math.pi/2
        a, b = math.cos(t),math.sin(t)
        x,z=CRANK
        spoke=Polygon([(x+r*a-v*b,z+r*b+v*a) for r,v in [(11,-10),(52,-8),(54,8.5),(11,10)]])
        if i%2==0:
            spoke=spoke.difference(Point(x+33*a,z+33*b).buffer(3.1,resolution=4))
        web.append(spoke)
    add('iron',_face(unary_union(web).simplify(.05),-431,12))
    add('black',cylinder(p+Y*8,p+OUT*4,51,48))
    _bolt(add,p+OUT*20,11,11)
    add('iron',cylinder((-1041,-404,490),(-1041,-416,490),4.0,12))
    add('steel',cylinder((-1041,-414,490),(-1041,-441,490),1.8,10))

    pump = _add(g,'Accessory_WaterPump')
    p = _axle(WATER,SC_TRACK)
    _grooved(pump,WATER,SC_TRACK,54.5,18,'steel',5)
    # CO-6. A webbed bearing neck on a swept two-port housing. Its outer
    # edge carries the lug for the guide tube and sits behind the guard.
    ears=[(-1122,536),(-1109,505),(-1068,547),(-1054,513),(-1024,503)]
    back=unary_union([Point(*WATER).buffer(24.4,resolution=9),
              Polygon([(-1124,540),(-1109,503),(-1080,505),(-1052,517),
                       (-1023,500),(-1032,525),(-1054,540),(-1062,553),
                       (-1098,555)])]+[Point(*q).buffer(8.35,resolution=5) for q in ears])
    back=back.buffer(4.5,resolution=3).buffer(-4.5,resolution=3).simplify(.24)
    pump('iron',_face(back,-363.9,1.9))
    pump('cast',_face(back.buffer(-.55,resolution=3),-366.5,5.6))
    pump('cast',lathe(p,OUT,[(23.6,-64),(24.5,-62),(30,-59),
                 (31.7,-56),(31.7,-50),(30,-45),(24,-35),(20,-30),
                 (18.2,-17),(17.6,-14)],36))
    for angle in np.linspace(.09,TAU+.09,8,endpoint=False):
        pump('cast',_vane(p,angle,[
             (29.3,-57,0,3.8,2.4),(31.4,-50,.01,2.8,2.1),
             (26.2,-39,.02,2.6,2.2),(20.5,-28,.03,2.1,2.1),
             (18.3,-18,.04,2.,1.8)]))
    _rim(pump,'iron',p+Y*17.8,OUT,20.8,3.9,4.0,28)
    for x,z in ears[:2]:
        foot=_axle((x,z),-366)
        pump('cast',cylinder(foot,foot+OUT*10,7.8,18))
        _bolt(pump,foot+OUT*9.5,5.45,4.5)
    pump('alloy',lathe(p,OUT,[(19,-18),(20,-12),(26,-10),(50,-10),(50,10),
                               (43,10),(40,11),(37,15),(35,15.7),(14,15.7),
                               (13,18),(10,19)],48))
    pump('iron',cylinder(p+OUT*17,p+OUT*21,8.5,24))
    for i in range(4):
        q = p+27*_ray(.58+math.pi*i/2)+OUT*15.3
        _bolt(pump,q,5.2,5.1)

    add = _add(g,'Accessory_Idlers')
    for center,track,r in ((SC_IDLER,SC_TRACK,41.5),(AC_IDLER,AC_TRACK,43)):
        p = _axle(center,track)
        add('iron',lathe(p,OUT,[(12,-52),(12,-23),(16,-20),(16,-10)],20))
        face_mat='iron' if center==SC_IDLER else 'steel'
        add(face_mat,lathe(p,OUT,[(13,-12),(r-4,-12),(r,-10),(r,10),
                                (r-1,11),(r-4,11),(r-5.5,8),(r-6,5),(r-8,4),
                                (r-9.5,5),(r-12,7),(20,7),(17,5),(15,5),(13,8)],40))
        add('steel',lathe(p,OUT,[(r-2,9),(r,9),(r+.1,10),(r-.6,11.4),(r-2,11.4),(r-2,9)],40))
        add('black',lathe(p,OUT,[(14,6),(18,6),(18.1,7.6),(14,7.6),(14,6)],28))
        add('iron',lathe(p,OUT,[(10,5),(21,5),(19,7),(14,8),(12,11),(10,11),(10,5)],24))
        _bolt(add,p+OUT*8.6,8.3,6.6)
    # The slotted tensioner stay anchors the alternator on the right. The
    # companion stay behind the left idler picks up the blower cradle.
    for x,z,sign,y in [(*AC_IDLER,1,-434),(*SC_IDLER,-1,-393)]:
        shape=Polygon([(x-20*sign,z-32),(x+72*sign,z-27),(x+87*sign,z-17),
                       (x+83*sign,z+20),(x+35*sign,z+39),(x+30*sign,z+54),
                       (x-20*sign,z+54)])
        if sign>0:
            shape=Polygon([(-957,494),(-860,490),(-850,498),(-854,509),
                           (-885,529),(-891,571),(-956,574)])
            flange=Polygon([(-929,492),(-865,490),(-851,496),(-854,507),
                             (-883,529),(-888,548),(-908,550)])
            add('iron',_face(_soft(flange,5),y-6.1,3.5))
            add('iron',cylinder((-861,y-8,499),(-861,-388,499),6.2,16))
        cut=LineString([(x,z-16),(x,z+39)]).buffer(5.5,resolution=6)
        add('iron',_face(_soft(shape,6).difference(cut),y,12))
        if sign>0:
            _bolt(add,(-861,y-7.7,499),7)
        else:
            _bolt(add,(-1213,y-6,408),7)
        add('steel',cylinder((x,y,z-55),(x,y,z+47),3.7,12))
        _bolt(add,(x,y,z-54),6,6,axis=-Z)
        for h in (30,32,34,36,38,40,42,44):
            add('iron',lathe((x,y,z+h),Z,[(3.5,-1),(4.3,0),(3.5,1)],12))


def _vane(p, angle, sections):
    """Rounded, swept bridge across a cooling passage in the cast end-frame.

    Each section follows a lathe generatrix (radius, offset, angular sweep)
    with independent width along the rim and thickness on the casting.
    """
    rings = []
    rz = np.array([s[:2] for s in sections])
    normals = np.gradient(rz,axis=0)
    normals = np.column_stack((-normals[:,1],normals[:,0]))/np.linalg.norm(normals,axis=1)[:,None]
    for (r,t,sweep,w,d),(nr,nt) in zip(sections,normals):
        a = angle+sweep
        u,v = _ray(a),_ray(a+math.pi/2)
        c = p+r*u+t*OUT
        q = nr*u+nt*OUT
        rings.append([c+v*i*w+q*j*d for i,j in [
            (-.66,1),(.66,1),(1,.68),(1,-.68),(.66,-1),(-.66,-1),(-1,-.68),(-1,.68)
        ]])
    return loft(rings)


def _alternator(g):
    add = _add(g,'Alternator_Denso')
    p = _axle(ALTERNATOR,-430)
    # Dark stator plates between two open cages. The two rows of vent slots
    # are through gaps, with the copper winding heads visible behind them.
    add('iron',lathe(p,OUT,[(48,-108),(54,-103),(56,-84),(61,-72),(61,-49),
                           (57,-44),(54,-35),(48,-26),(43,-20),(29,-12),(22,-7)],48))
    add('cast',lathe(p,OUT,[(24,-18),(26,-17),(29,-10),(30,-2),(28,0),
                            (22,1),(18,1),(17,6),(15,7)],36))
    for angle in np.linspace(0,TAU,24,endpoint=False):
        for off in (-.034,.034):
            # Two narrow windings in each slot pack. Their ends turn back
            # into the laminated core at the housing seam.
            a=angle+off
            path=[p+57*_ray(a)-OUT*57,p+57.5*_ray(a-.012)-OUT*45,
                  p+55*_ray(a-.025)-OUT*35,p+51*_ray(a-.055)-OUT*26,
                  p+39*_ray(a-.08)-OUT*19,p+27*_ray(a-.12)-OUT*17]
            add('copper',tube(path,1.8,n=6,samples=2))
    # Driven end frame seen from the pulley. Hollow lands connect the rows
    # of thin die-cast ribs across the conical and cylindrical portions.
    add('alloy',lathe(p,OUT,[(38,-8),(41,-11),(53,-14),(54,-11),(51,-7),
                             (46,-4),(39,-4),(38,-8)],52))
    add('alloy',lathe(p,OUT,[(57,-56),(65,-56),(66,-53),(66,-47),
                             (63,-44),(57,-44),(57,-56)],52))
    for a in np.linspace(0,TAU,26,endpoint=False):
        add('alloy',_vane(p,a,[(27,-4,0,2.45,3),(30,-3,.014,2.45,2.8),
                                (35,-4,.033,2.25,2.65),(39,-6,.04,2.8,3.3),
                                (43,-8,.04,2.8,3.6)]))
    for a in np.linspace(0,TAU,40,endpoint=False):
        add('alloy',_vane(p,a,[(48,-10,0,3.45,3.3),(55,-14,.005,2.95,3.2),
                                (61,-19,.016,2.72,3.1),(64,-25,.02,2.65,2.6),
                                (64,-36,.02,2.65,2.7),(64,-44,.025,3.35,3.2),
                                (62,-49,.026,3,3.2)]))
    # A narrow bead follows the end of the oblong side vents.
    add('alloy',lathe(p,OUT,[(58,-19),(61,-19),(62.2,-17.5),(60,-15.5),
                              (57,-13.6),(54,-14),(58,-19)],52))
    # Rear end frame, pressed end cap and the shoulder for its cover plate.
    add('cast',lathe(p,OUT,[(52,-107),(57,-101),(60,-97),(63,-94),(64,-90),
                            (59,-86),(56,-86),(56,-74),(61,-74),(64,-71),
                            (64,-68),(60,-66)],44))
    for a in np.linspace(0,TAU,28,endpoint=False):
        add('cast',_vane(p,a,[(61,-92,0,3.2,2.7),(62,-88,.005,2.8,2.4),
                               (62,-77,.013,2.6,2.5),(62,-72,.01,3.2,3.2)]))
    add('alloy',lathe(p,OUT,[(28,-131),(40,-129),(46,-126),(53,-123),(54,-119),
                             (54,-109),(55,-106),(55,-103),(49,-100)],40))
    add('cast',box((-839,-302,579),(51,13,38),5,2))
    add('steel',cylinder((-833,-297,574),(-833,-291,574),14,24))
    for i in range(3):
        q=p+39*_ray(.15+i*TAU/3)+Y*127
        _bolt(add,q,4.1,4,axis=Y)
    for i in range(4):
        a = .34+i*TAU/4
        d = _ray(a)
        # Through ears and clamping bolts spanning the two frame halves.
        q = p+61*d
        add('cast',cylinder(q+Y*95,q+Y*15,6.6,12))
        add('alloy',cylinder(q+Y*26,q+Y*8,7.3,12))
        add('alloy',cylinder(p+44*d+Y*8,q+Y*15,6.2,12))
        add('alloy',_vane(p,a,[(30,-1,-.04,2.1,2.1),(42,-4,-.01,2.9,3.4),
                                (50,-7,0,3.3,3.7),(56,-12,.01,4.4,3.3)]))
        _bolt(add,q+Y*8,4.4,4.2)
    for a in (1.735,4.31):
        v=_ray(a)
        foot=p+v*(75 if a<3 else 82)
        # A tall top ear and a lower pivot flank the pulley.
        verts = []
        for h,w in ((38,19),(61,15),(77,10),(84,5)):
            verts.append([p+h*v+u*_ray(a+math.pi/2)+Y*k
                          for u,k in [(w,10),(.82*w,5),(-.83*w,5),(-w,10),
                                      (-w,34),(-.75*w,39),(.75*w,39),(w,34)]])
        add('alloy',loft(verts))
        add('cast',cylinder(foot+Y*42,foot-OUT*3,11.3,24))
        if a<3:
            _bolt(add,foot-OUT*3,6.5,6.3)
            for da in (-.11,.11):
                add('alloy',_vane(p,a+da,[(44,-5,0,2.8,2.2),
                                         (56,-6,0,2.5,2.3),(68,-8,0,1.9,3.1)]))
        else:
            add('cast',cylinder(foot+Y*37,foot+Y*5,12,20))
    # The end frame is solid where it widens towards the pivot and through
    # bolts. Short triangular webs blend into the edge of each vent bank.
    for a in (1.735,4.31,.34,3.482):
        for sense in (-1,1):
            add('alloy',_vane(p,a+.095*sense,[(40,-6,.12*sense,3.9,2.4),
                 (50,-10,.08*sense,5.,3.7),(61,-17,.02*sense,5.4,4),
                 (64,-31,0,4.6,3),(64,-43,0,4.,3)]))
    # Curved adjustment bracket and front mounting ear extend to the block.
    arm=LineString([(-907,608),(-883,639),(-855,653),(-841,650)])
    slot=LineString([(-879,641),(-855,653)])
    stay=arm.buffer(10,resolution=6).difference(slot.buffer(4,resolution=5))
    add('iron',_face(stay,-387,10))
    add('iron',cylinder((-841,-411,650),(-841,-381,650),8.6,16))
    add('iron',_link([(-902,546),(-899,581),(-904,612)],10.2,-371,36))
    add('cast',_link([(-923,496),(-913,506),(-861,500)],11.8,-369,40.5))
    add('iron',cylinder((-924,-360,487),(-924,-330,487),9.2,16))
    for x,z in [(-902,581),(-910,506)]:
        _bolt(add,(x,-388,z),5.4,5.1)
    p = _axle(ALTERNATOR,AC_TRACK)
    _grooved(add,ALTERNATOR,AC_TRACK,30,18,'iron',5,40)
    add('black',lathe(p,OUT,[(15,-22),(16,-19),(16,-11),(25,-11),(25,9),(22.5,10),
                             (21,8),(21,-3),(12,-4),(12,4)],36))
    _bolt(add,p+OUT*3,10.6,7.6)
    add('iron',cylinder(p+OUT*10,p+OUT*11.7,5.4,18))

    # Screw terminal with insulating sleeve and blade connector. The plug on
    # the harness is separate on the rebuilt bare motor.
    foot=np.array([-815.,-371.,635.])
    axis=unit([-.30,-.31,.895])
    add('black',lathe(foot,axis,[(9,-7),(12,1),(12,7),(9,9)],20))
    add('green',lathe(foot,axis,[(8.4,7),(10,9),(10.1,21),(11.3,23),(11.3,26),
                                 (8.5,26),(8.2,24),(8.2,13),(0,13)],24))
    for sign in (-1,1):
        a=foot+axis*11+sign*3.1*X
        add('steel',cylinder(a,a+axis*11.3,1.4,8))
    add('green',box(foot+axis*18+X*9,(4,9,10),1.,1))
    lug=np.array([-797.,-336.,617.])
    axis=unit([.4,.42,.8])
    add('black',lathe(lug,axis,[(8,-10),(10,-7),(10,4),(8,7),(7,8)],16))
    add('steel',cylinder(lug+axis*8,lug+axis*20,3.8,12))
    _bolt(add,lug+axis*8,5.5,5,axis=axis)
    add('blue',lathe(lug+axis*13,axis,[(7,-1),(7,1),(6.1,2),(6.1,8),(4.5,10)],16))
    # The charging cable joins the bulkhead trunk above the alternator.
    # The green field terminal has a separate connection in the wiring loom.
    lead = _add(g,'Accessory_Leads')
    lead('black',tube([lug+axis*20,(-783,-324,645),(-774,-328,658),
                      (-758,-329,671),(-740,-329,687)],3.25,n=11,samples=6))


def _compressor(g):
    add = _add(g,'Accessory_Compressor')
    p = _axle(COMPRESSOR,AC_TRACK)
    _grooved(add,COMPRESSOR,AC_TRACK,66.3,18,'iron',5)
    add('black',lathe(p,OUT,[(28,-31),(34,-29),(39,-21),(54,-19),(61,-15),(61,7),
                             (58,10),(54,10),(52,8),(52,5),(18,5),(15,8)],48))
    add('iron',lathe(p,OUT,[(51,5),(52,7),(51,9),(48,10),(43,10),(41,9),(38,9),
                            (35,11),(31,12),(17,12),(14,14),(12,15)],48))
    for r,h in ((16,12),(35,10.8),(49,9.85)):
        add('black',ring(p+OUT*h,OUT,r,.76,36,6))
    _bolt(add,p+OUT*14,7,5,mat='iron')
    add('steel',cylinder(p+OUT*18,p+OUT*20,3,14))
    for i in range(4):
        q=p+48.7*_ray(math.pi*i/2)+OUT*9
        add('steel',cylinder(q,q+OUT*2,3.8,12))
    # Marking pad on the clutch is small but visible below the alternator.
    tag = p + _ray(.83)*26 + OUT*12.3
    add('steel',framed(box((0,0,0),(16,7,1.35),.52,1),tag,_ray(-.74),_ray(.83)))
    for i in range(-2,3):
        q = tag + _ray(-.74)*i*2.7 + OUT*.73
        add('black',framed(box((0,0,0),(1.2,4.55,.29)),q,_ray(-.74),_ray(.83)))
    # Main case, short rear head and four external tie-bolt towers.
    add('cast',lathe(p,OUT,[(38,-199),(47,-193),(55,-183),(58,-169),
                            (58,-154),(61,-152),(61,-149),(58,-146),
                            (58,-79),(61,-77),(61,-73),(58,-71),
                            (58,-51),(55,-43),(39,-34),(37,-23),(24,-21)],42))
    # AC-18 and AC-20 show the five through-fastener lands of the
    # 4A-GZE compressor. Their ends seat in the rear head, with the
    # bolt heads facing the clutch on the other side.
    rear=p+Y*199
    add('cast',lathe(rear,Y,[(55.,-22),(57.1,-21),(57.1,-19.5),
                 (56.1,-18.5),(54.6,-17.1),(50.,-11.2),(43,-4.3),
                 (36.8,-1.7),(33.,.35),(27.,.8)],40))
    _rim(add,'alloy',rear-20.35*Y,Y,57.4,2.,1.4,40)
    _rim(add,'cast',rear+.92*Y,Y,24,3.8,2.4,32)
    for i in range(5):
        d=_ray(.50+TAU*i/5.)
        q=rear+d*44.5
        add('cast',lathe(q,Y,[(11.5,-14),(9.5,-8.2),(8.2,-4.4),
                                (7.5,-3.3),(6.1,-3.3),(5.4,-4.2)],18))
        add('alloy',cylinder(q-4.45*Y,q-3.85*Y,4.6,14))
        add('cast',_vane(rear,.50+TAU*i/5.,[(21,-.78,0,2.1,1.3),
            (28,-.35,.01,2.5,1.45),(36,1.9,.015,2.9,1.7),(41,5.,.01,2.9,1.7)]))
    for v in (-72,-149):
        add('alloy',lathe(p+Y*(-v),OUT,[(59,-1),(60,-1),(61,0),(61,1),(59,1),(59,-1)],40))
    for i in range(4):
        d=_ray(.77+i*math.pi/2)
        q=p+d*55
        add('cast',cylinder(q+Y*172,q+Y*49,8,14))
        add('alloy',cylinder(q+Y*147,q+Y*81,8.5,14))
        _bolt(add,q+Y*49,5,5)
        _bolt(add,q+Y*172,5,4,axis=Y)
    # Cast top mount and the split through its sloped nose. The triangular
    # braces land against the exhaust-side pads of the low block.
    pad = _soft(Polygon([(-917,431),(-916,449),(-887,458),(-839,476),
                          (-811,475),(-805,462),(-807,430),(-854,425)]),6)
    # Thin end cheeks on either side of the open saddle. The underside is
    # cored out so daylight is visible above the compressor barrel.
    beam=_soft(Polygon([(-914,440),(-889,450),(-836,468),(-811,467),
                         (-813,475),(-841,475),(-895,457),(-917,449)]),2.5)
    add('cast',_face(beam,-338,113))
    for x,z in [(-889,453),(-841,469),(-817,470)]:
        add('cast',cylinder((x,-386,z),(x,-289,z),5.5,16))
    add('alloy',_link([(-909,448),(-852,456),(-813,457)],3.3,-401,4.6))
    for y in (-389,-288):
        cored=pad.difference(LineString([(-864,442),(-842,451)]).buffer(6.6,resolution=5))
        add('cast',_face(cored,y,20))
        cheek = Polygon([(-919,362),(-917,454),(-885,459),(-858,430),
                         (-870,408),(-888,385)])
        inner=LineString([(-900,409),(-889,425)]).buffer(7.5,resolution=5)
        add('cast',_face(_soft(cheek,6).difference(inner),y,19))
        for x,z in [(-910,388),(-903,443),(-867,423)]:
            q = np.array([x,y-12,z])
            add('alloy',cylinder(q+Y*22,q,10,16))
            _bolt(add,q,5.8,4.8)
        for x,z in [(-896,454),(-820,473)]:
            add('cast',cylinder((x,y,z-15),(x,y,z+1),8.3,16))
            _bolt(add,(x,y,z+.5),6,6,axis=Z)
        add('cast',_link([(-893,395),(-872,432)],3.8,y-9.5,5))
    add('cast',box((-905,-338,399),(19,130,44),6,2))
    add('cast',cylinder((-866,-387,414),(-865,-282,414),10,16))
    for a in np.linspace(.14,TAU-.14,8,endpoint=False):
        q=p+58*_ray(a)
        add('cast',cylinder(q+Y*75,q+Y*149,2.4,10))
    wrap=g.material('compressorSleeve','#afa88d',.17,.54)
    # The discharge and suction lines leave two individual compressor pads.
    # Their metal elbows clear the timing-end strut support before the insulated
    # hoses turn inboard, leaving the hot header and downpipes well behind.
    for i,(y,z) in enumerate([(-372,417),(-304,414)]):
        q = np.array([-771.,y,z])
        add('cast',box(q-X*7,(33,37,35),5,2))
        add('alloy',box(q+X*9,(7,36,30),2.9,2))
        _bolt(add,q+X*12+Y*10,4.4,4.6,axis=X)
        a = q+X*11-Y*5
        if not i:
            b = np.array([-734.,-339.,367.])
            path = [a,a+X*10,(-738,-373,415),(-734,-364,409),
                    (-734,-346,395),(-734,-340,381),b]
            c = np.array([-739.,-199.,274.])
            insulated = [b-Z*19,(-734,-335,324),(-734,-323,300),
                         (-734,-299,282),(-736,-259,274),c]
            bend = [c+Y*31,(-739,-154,274),(-736,-144,274),
                    (-728,-138,274),(-716,-137,274)]
        else:
            b = np.array([-746.,-286.,369.])
            path = [a,a+X*6,(-746,-307,407),(-744,-301,399),
                    (-744,-290,385),b]
            c = np.array([-758.,-188.,309.])
            insulated = [b-Z*19,(-751,-282,333),(-758,-269,316),
                         (-758,-246,309),(-758,-221,309),c]
            bend = [c+Y*31,(-758,-129,309),(-752,-110,309),
                    (-740,-98,309),(-729,-94,309),(-716,-93,309)]
        bore = 7.2-i*.6
        # The two detachable refrigerant hoses are a separate batch. In a
        # bench view the compressor retains its two ports and hold-downs.
        add('alloy',lathe(a,X,[(bore+2.,-.8),(bore+2.,2.8),(bore+1.,3.8),
             (bore-.2,3.8),(bore-.6,3.1),(bore-.6,-.8),(bore+2.,-.8)],22))
        add('iron',cylinder(a+1.23*X,a+1.88*X,bore-.44,22))
        line = _add(g,'Accessory_ACLines')
        line('alloy',tube(path,bore,16,5))
        line('steel',lathe(b,-Z,[(10,-5),(11,-4),(11,6),(10,8),(10,15),
                                 (13.8,16),(13.8,21)],18))
        line(wrap,tube(insulated,12-i,14,6,ribs=47-i*16))
        line('iron',ring(b-Z*19.5,Z,13.8,.85,20,5))
        line('alloy',lathe(c,Y,[(12,-5),(13,-4),(13,14),(11,16),
                                (11,21),(8,23)],18))
        line('steel',lathe(c+Y*20,Y,[(12,-1),(14,1),(14,11),(12,13)],6))
        # A visible hollow tip remains when the bulkhead seal is hidden.
        end=np.array(bend[-1])
        line('alloy',tube(bend[:-1]+[end-3.5*X],bore,16,5))
        line('alloy',lathe(end,X,[(bore,-4),(bore,-.73),(bore-.4,-.14),
                         (bore-1.6,-.14),(bore-1.9,-.6),(bore-1.9,-4),(bore,-4)],20))
        line('iron',cylinder(end-3.7*X,end-3.15*X,bore-1.74,16))
        # The seals belong to the firewall and remain behind when the
        # powertrain is pulled away from the aperture in the exploded view.
        seal=np.array([-716.1,bend[-1][1],bend[-1][2]])
        g.part('MR2_Eng_Accessory_ACGrommets','rubber',
               lathe(seal,-X,[(bore,-.55),(18,-.55),(19,.4),(19,3.8),(17,5.6),
                             (14.,6),(12.3,9),(10.5,10),(bore,10),(bore,-.55)],32),BODY)
    # Retaining clamp at the inner line, with a folded foot on the case.
    p = np.array([-747.,-286.,356.])
    _rim(line,'steel',p,Z,11.6,1.9,6.6,18)
    line('steel',box((-765,-286,355),(19,9,4),1.2,1))
    add('cast',box((-776,-286,357),(10,11,22),1.8,2))
    _bolt(add,(-773,-286,357),3.7,3.9,axis=Z)
    # Small two-pin connector on the short electromagnetic clutch lead.
    add('black',tube([(-790,-437,345),(-780,-427,343),(-773,-412,338),
                      (-770,-397,336),(-773,-383,331)],3.3,10,5))
    add('black',box((-778,-379,332),(16,13,12),2,1))
    add('alloy',box((-784,-376,335),(11,16,8),1.6,1))
    add('compressorSleeve',box((-773,-370,332),(14,14,12),2,2))
    add('black',box((-773,-363,332),(10,1.7,9),.67,1))
    for sign in (-1,1):
        add('steel',cylinder((-773+2.2*sign,-367,332),(-773+2.2*sign,-361,332),1,8))
    # Cable from the small plug to the main harness along the forward face
    # of the engine, with a folded clip between it and the alternator frame.
    lead = _add(g,'Accessory_Leads')
    lead('black',box((-773,-356,332),(13.8,12.7,11.8),1.3,1))
    lead('black',box((-773,-357,338.7),(7.,12.,2.8),1.2,1))
    path = [(-773,-352,332),(-771,-345,334),(-764,-344,341),
            (-757,-348,372),(-757,-345,401),(-755,-340,431),
            (-747,-339,458),(-745,-339,504),(-745,-337,555),
            (-743,-337,612),(-740,-341,687)]
    lead('black',tube(path,3.55,n=10,samples=6,ribs=58))
    p = np.array([-744.,-337.,584.])
    _rim(add,'steel',p,Z,4.35,1.3,6.1,14)
    add('steel',box(p-X*13.4,(20.8,2.4,6.1),1.1,1))
    add('iron',cylinder(p-X*26.,p-X*21.,5.6,14))


def _clutch(g):
    """The electromagnetic drive has two concentric stamped cross-shaped
    cups. The rim, stationary field winding and hub sit on separate lands."""
    add = _add(g,'Supercharger_Clutch')
    enamel=g.material('clutchPaint','#36383b',.52,.45)
    p = _axle(BLOWER, SC_TRACK)
    _grooved(add,BLOWER,SC_TRACK,61.35,18,'iron',5,56)
    add('iron',lathe(p,OUT,[(21,-47),(25,-43),(26,-31),(31,-29),(34,-24),
                             (39,-21),(41,-17),(42,-12),(38,-11)],40))
    add(enamel,lathe(p,OUT,[(14,-19),(44,-19),(50,-16),(55,-13),(57,-10),
                               (57,8),(60,10),(60,11),(59,12),(54,12),(49,10),
                               (49,8),(43,7),(14,7),(14,-19)],56))
    add('iron',lathe(p,OUT,[(52,6),(53,8),(52,9),(47,9),(46,9.5),(19,9.5),
                             (18,9),(15,10),(13,14),(12,15)],48))
    add(enamel,cylinder(p+OUT*9,p+OUT*10.4,50,48))
    a = -.168
    x,z = BLOWER
    def cross(r,w,corner):
        pts = []
        for i in range(4):
            t = a + i*math.pi/2
            c,s = math.cos(t),math.sin(t)
            pts.extend((x+u*c-v*s, z+u*s+v*c) for u,v in [(r,-w),(r,w),(w,w)])
        return _soft(Polygon(pts),corner).simplify(.045)
    outer, inner = cross(48.2,18.3,4.0), cross(46,16.1,3.8)
    add(enamel, _face(outer, -442, 4))
    add('iron',_face(outer.difference(inner),-448,12))
    add(enamel,_face(outer.buffer(-.35).difference(inner.buffer(.32)),-448.5,11.4))
    # Four small inturned flanges border the rubber cushions between cups.
    inner = cross(43,12.9,3.3)
    add('iron',_face(inner,-445,5))
    add(enamel,_face(inner.buffer(-.5),-448,3))
    add('iron',_face(inner.difference(inner.buffer(-1.5)),-451,8))
    add(enamel,_face(inner.buffer(-.35).difference(inner.buffer(-1.24)),-451,8.35))
    for j in range(4):
        t = a+math.pi*j/2
        q = p+46.35*_ray(t+.76)+OUT*10
        add('steel',lathe(q,OUT,[(3.2,-1),(3.2,1.15),(2.65,1.65)],12))
        for sign in (-1,1):
            b = p + _ray(t)*30 + _ray(t+math.pi/2)*16.5*sign + OUT*17.6
            add(enamel,cylinder(b,b+OUT*3,2.1,10))
        for r in (21.5,34):
            b = p + _ray(t)*r + OUT*19
            add(enamel,lathe(b,OUT,[(2.8,-1),(2.8,1),(2,.97),(1.6,.6)],12))
    add(enamel,lathe(p,OUT,[(15,17),(14,20),(11,22),(10,22),(9,20)],28))
    _bolt(add,p+OUT*20.8,8.15,7.3)
    add('iron',lathe(p,OUT,[(4.9,27),(4.9,28.7),(4.3,29.3),(2.3,29.3),(1.6,28.1)],20))


def _blower_case(g):
    add = _add(g,'Supercharger_SC12')
    # The upper and lower lobes of the aluminum casting are slightly offset.
    # A scalloped end cover, transverse ribs, and axial webs follow this outline.
    upper = (-1228,548.5)
    section = unary_union([Point(*BLOWER).buffer(42,resolution=10),
                           Point(*upper).buffer(36,resolution=10)]).convex_hull
    c = np.array([-1222.5,529.25])
    base = np.asarray(section.exterior.coords)[:-1]
    normal = np.gradient(np.vstack([base[-1],base,base[0]]),axis=0)[1:-1]
    normal = np.c_[-normal[:,1],normal[:,0]] / np.linalg.norm(normal,axis=1)[:,None]
    if np.sum((base-c)*normal)<0:
        normal *= -1
    def rings(profile):
        return loft([np.c_[base[:,0]+step*normal[:,0], np.full(len(base),y),
                           base[:,1]+step*normal[:,1]] for y,step in profile])
    add('cast',rings([(-384,-3),(-378,0),(-217,0),(-210,-4)]))
    for y in (-373,-345,-319,-293,-267,-241,-220):
        h = 6.3 if y in (-373,-220) else 4.7
        w = 5.2 if y in (-373,-220) else 3.4
        add('cast',rings([(y-w,-.6),(y-w*.61,h-.8),(y-w*.29,h),
                          (y+w*.29,h),(y+w*.61,h-.8),(y+w,-.6)]))
    # The raised lattice has rounded corners and a small recessed SC12 mark.
    for i in range(16):
        d = np.array([math.cos(TAU*i/16),math.sin(TAU*i/16)])
        line = LineString([c,c+d*90])
        q=np.array(line.intersection(section.exterior).coords)[0]
        u = unit(q - (np.array(upper) if q[1]>548.5 else np.array(BLOWER)
                       if q[1]<506 else np.array([-1222.5,q[1]])))
        n = _ray(math.atan2(u[1],u[0]))
        right = np.cross(n,Y)
        b=np.array([q[0],-296,q[1]]) + n*1.1
        add('cast',framed(box((0,0,0),(6,153,7.8),1.85,1),b,right,Y))
    pad=np.array([-1264.8,-357.5,571.2])
    add('cast',box(pad+X*6.2,(13,25,11),1.85,2))
    add('alloy',text3d('SC12',pad-X*.48,-Y,Z,19.5,6.6,.8))
    # Joint between rotor case and rear gear housing, with its perimeter bolts.
    add('iron',rings([(-217,3.4),(-214,3.1)]))
    add('alloy',rings([(-214.2,3.6),(-207,3.8),(-204,2.6)]))
    add('cast',rings([(-205,.1),(-198,-3),(-177,-4),(-169,-8),(-165,-15)]))
    for rotor in (upper,BLOWER):
        p=_axle(rotor,-171)
        add('cast',lathe(p,Y,[(28,-5),(27,2),(22,7),(15,9)],32))
    for q in [(-1248,561),(-1217,581),(-1186,554),(-1178,513),
              (-1190,479),(-1221,469),(-1247,490),(-1260,534)]:
        p = _axle(q,-205)
        add('cast',cylinder(p-Y*17,p+Y*7,8.4,14))
        _bolt(add,p+Y*6,5.3,5.1,axis=Y)
    # Front three-bolt bearing plate and pressed bearing cap.
    p = _axle(upper,-387)
    plate = _soft(Polygon([(-1256,535),(-1236,578),(-1217,578),
                           (-1191,542),(-1202,532),(-1249,528)]),7)
    add('iron',_face(plate,-383,3))
    add('alloy',_face(plate.buffer(-.7),-387,6))
    add('cast',lathe(p,OUT,[(21,-1),(20,4),(18,6),(17,11),(15,13),(10,16),(5,17)],32))
    for q in [(-1247,539),(-1226,569),(-1202,542)]:
        _bolt(add,_axle(q,-389),4.8,4.8)
    for x,z in [(-1254,519),(-1247,486),(-1178,520),(-1192,478)]:
        p = _axle((x,z),-383)
        add('cast',cylinder(p+Y*23,p+OUT*10,8.1,16))
        _bolt(add,p+OUT*9,5.3,6)
    # Pivots, lower slotted cradle and front/back stays to the crankcase.
    for y in (-364,-239):
        for outline,axis in [
            ([(-1204,490),(-1192,466),(-1200,434),(-1226,431),
              (-1233,478)],(-1213,443)),
            ([(-1200,568),(-1174,569),(-1158,557),(-1160,539),
              (-1205,537)],(-1172,555))]:
            add('cast',_face(_soft(Polygon(outline),6),y,20))
            p = _axle(axis,y)
            add('alloy',cylinder(p+Y*11,p+OUT*12,12,24))
            _bolt(add,p+OUT*12,7,5)
            add('iron',cylinder(p+Y*10,p+Y*32,7.5,16))
        add('iron',_link([(-1213,443),(-1192,428),(-1147,427),(-1115,443)],13.5,y+22,17))
        add('cast',_link([(-1172,555),(-1152,555),(-1124,551)],10,y+22,16))
        _bolt(add,(-1136,y+14,553),5,5)
        _bolt(add,(-1133,y+13,436),6,5)
    add('cast',_link([(-1213,443),(-1213,406)],12,-373,22))
    add('steel',cylinder((-1213,-399,408),(-1213,-355,408),7.2,16))
    # Rear drain plug, angled oil-level tube and the small yellow wing grip.
    p = np.array([-1228.,-184.,474.])
    add('cast',cylinder(p+Z*8,p-Z*9,10.7,16))
    _bolt(add,p-Z*9,7.3,6,axis=-Z)
    p = np.array([-1247.,-201.,549.])
    a = unit([-.817,.435,.433])
    add('cast',lathe(p,a,[(12,-9),(13,4),(10,8),(9,12)],20))
    add('zinc',lathe(p,a,[(8,11),(8,15),(6,17),(5,40),(7,42),(7,47)],20))
    add('yellow',lathe(p,a,[(7,46),(8,48),(7,52),(4,53)],18))
    add('yellow',framed(box((0,0,0),(23,4,10),1.9,2),p+a*56,Y,a))


def _blower_air(g):
    """Short cast ducts and the bypass connecting the two sides of the blower."""
    add = _add(g,'Supercharger_SC12')
    # The long lower duct runs across the outboard side, the shorter
    # sand-cast neck on the block side wraps around the gear housing.
    outlet = _add(g,'Supercharger_SC12_Outlet')
    for sign,x,cy in [(-1,-1273,-301),(1,-1170,-280)]:
        near, far = cy-67,cy+67
        contour = Polygon([(near,493),(near,539),(near+12,548),(far-12,548),
                           (far,537),(far,493),(far-14,483),(near+11,483)])
        bolts = [(near+12,554),(far-13,554),(near+12,479),
                 (cy,479),(far-13,479)]
        flange = unary_union([contour]+[Point(*b).buffer(10.3,resolution=5) for b in bolts])
        flange = _soft(flange,3.8).simplify(.22)
        def plate(outline,offset,depth):
            return framed(extrude(outline,depth),X*(x+sign*offset),Y,Z)
        if sign < 0:
            # The removed discharge duct reveals a pair of rectangular air
            # ports divided by a narrow web. Keep their recess, sealing face
            # and two locating studs on the casing in the bench view.
            ports=[]
            for center in (cy-27.8,cy+27.8):
                hole=Polygon([(center-17,502),(center+17,502),
                              (center+17,530),(center-17,530)])
                ports.append(hole.buffer(7.7,resolution=4))
            cut=unary_union(ports)
            holes=unary_union([Point(*b).buffer(3.3,resolution=3) for b in bolts])
            land=flange.difference(cut).difference(holes)
            add('cast',plate(flange,-15.75,19.5))
            add('iron',plate(cut.buffer(.4),-6.02,1.1))
            add('cast',plate(land,-3.15,6.6))
            add('alloy',plate(land.buffer(-.6,resolution=2),.34,.76))
            for i,(y,z) in enumerate(bolts):
                q=np.array([x,y,z])
                add('iron',cylinder(q+X*6.8,q+X*5.4,3.8,12))
                if i in (0,3):
                    add('steel',lathe(q,-X,[(2.75,-7),(3.1,-.4),(3.1,10.6),
                                             (2.8,11.3),(2.3,11.5)],12))
            cap=outlet
        else:
            add('cast',plate(flange,-7,14))
            cap=add
        cap('iron',plate(flange.buffer(-.85),.92,1.35))
        cap('alloy',plate(flange,4.6,6.6))
        for y,z in bolts:
            _bolt(cap,(x+sign*7.7,y,z),5.4,5.6,axis=sign*X)
    add('cast',box((-1164,-274,517),(32,133,54),7,2))
    add('cast',tube([(-1157,-240,518),(-1157,-196,520),(-1160,-164,524),
                     (-1162,-145,516),(-1186,-134,520),(-1211,-134,526),
                     (-1231,-144,537),(-1243,-162,560),(-1244,-165,580)],22,26,4))
    p = np.array([-1244.,-165.,592.])
    add('cast',lathe(p,Z,[(22,-35),(25,-27),(26,-13),(29,-9),(29,-1.45)],32))
    shape = _soft(Polygon([(-34,-29),(34,-29),(34,29),(-34,29)]),7)
    add('alloy',extrude(shape,7).apply_translation(p-5*Z))
    for sign in (-1,1):
        for side in (-1,1):
            _bolt(add,p+sign*X*27+side*Y*22-Z*8.15,4.8,5.6,axis=-Z)
    # The outlet swells into its port flange and tapers into the rubber
    # intercooler elbow. A fine casting ridge follows the two split lines.
    p = np.array([-1285.,-92.,516.])
    # From the flange to the gear cover this duct has a flattened inboard
    # wall. Ease it back to round before it meets the discharge hose.
    angle=np.linspace(0, TAU, 36, endpoint=False)
    sections=[]
    for r,y,inboard in [(5,-279,5),(15,-277,8),(23,-272,8),(28,-265,8),
                         (31,-257,8),(31,-188,8),(30,-156,8),(29,-104,8),
                         (29,-88,9),(29,-74,15),(29,-58,24),(29,-42,29),
                         (29,-15,29),(30,-12,30),(30,-8,30),(29,-7,29),(29,-.6,29),
                         (28.6,0,28.6),(25.7,0,25.7),(25,-.6,25),
                         (25,-40,25),(24,-53,20),(21,-69,10),(19,-84,3)]:
        x=r*np.cos(angle)-(r-inboard)*(.5+.5*np.cos(angle))**2
        sections.append(p+np.c_[x,np.full(len(angle),y),r*np.sin(angle)])
    outlet('cast',loft(sections))
    outlet('cast',box((-1284,-301,516),(19,124,56),8.6,3))
    outlet('alloy',tube([p-X*30-Y*254,p-X*31-Y*209,p-X*30-Y*154,
                       p-X*29-Y*92,p-X*29-Y*24],.95,8,4))
    outlet('cast',cylinder(p+Z*29-Y*213,p+Z*29-Y*24,.92,8))
    # A short reinforced rubber sleeve, equipped with two screw bands, joins
    # the tapped outlet boss and the diaphragm valve stem.
    p = np.array([-1293.,-239.,538.])
    a = unit([.26,.085,.96])
    outlet('cast',lathe(p,a,[(19,-8),(18,7),(15,12),(15,37),(16,39),(19,53)],24))
    outlet('black',lathe(p,a,[(16,12),(17.2,13),(17.2,38),(16.4,40)],24))
    for offset in (17,35):
        q = p+offset*a
        _rim(outlet,'steel',q,a,18.3,1.35,5.5,26)
        outlet('steel',cylinder(q-X*18-Y*6,q-X*18+Y*6,2.25,10))
        _bolt(outlet,q-X*18-Y*6,2.45,3.2,axis=-Y,washer=False)
    add('cast',tube([p+a*48,(-1273,-234,595),(-1260,-218,584),
                     (-1252,-195,571),(-1251,-167,562)],17,20,5))
    # Rolled edge of the vacuum can and its shallow circular depression.
    p = np.array([-1263.,-235.,596.])
    a = unit([-.72,-.33,.67])
    add('cast',lathe(p,a,[(15,-8),(19,3),(20,13),(23,19),(25,23),(24,30)],32))
    add('zinc',lathe(p,a,[(24,22),(27,27),(29,32),(30,37),(30,42),
                           (29.3,46),(26.5,49),(21,50),(20,52),(18.5,55),
                           (17.5,56),(13,56),(12.3,55.3),(8,55.3)],40))
    add('steel',lathe(p,a,[(28,31),(30,30),(32,31),(32,34),
                            (31,35.8),(28,35.8),(28,31)],40))
    add('steel',ring(p+a*49.7,a,25,.75,32,5))
    d = -unit(np.cross(a,Z))
    q = p+a*42.5+d*27.3
    add('zinc',lathe(q,d,[(2.8,-4),(2.8,11),(3.3,11.9),(3.3,14),(2.6,15)],12))
    add('black',tube([q+d*11,q+d*20,(-1269,-297,619),(-1263,-309,615),
                      (-1265,-316,607),(-1268,-305,599),(-1269,-282,595),
                      (-1264,-271,590),(-1262,-271,577)],3.65,10,5))
    add('zinc',cylinder((-1262,-271,551),(-1262,-271,580),3.7,12))
    add('steel',ring((-1262,-271,580),Z,3.9,.75,12,5))


def _blower_fittings(g):
    add = _add(g,'Supercharger_SC12')
    # Formed vent transfer pipe, two clipped returns and its sheet-metal stay.
    add('zinc',tube([(-1274,-379,534),(-1274,-379,551),(-1272,-378,563),
                     (-1266,-377,574),(-1254,-382,579),(-1215,-382,581),
                     (-1197,-380,582),(-1182,-374,580)],3.25,12,4))
    add('zinc',tube([(-1223,-382,581),(-1223,-381,588),(-1224,-376,594),
                     (-1224,-369,596),(-1224,-345,596)],3,10,4))
    for a,b in [((-1272,-378,490),(-1274,-379,543)),
                ((-1185,-369,564),(-1182,-374,580))]:
        a,b = np.array(a),np.array(b)
        if a[0]<-1240:
            add('cast',cylinder(a+X*37,a-X*2,5.8,14))
            add('black',tube([a+X*8,a-X*1,a+Z*8-X*4,
                              a+Z*24-X*4,b-Z*10,b],6.1,12,5))
            for q in (b-Z*5,a+Z*9-X*4):
                _rim(add,'steel',q,Z,6.95,1.05,3,14)
                for side in (-1,1):
                    end=q-Y*10+X*side*1.9
                    add('steel',cylinder(end+Y*4,end,.77,7))
        else:
            add('black',tube([a-Z*4,a-Y*6,b+X*4-Z*6,b,b-X*6],5,10,4))
            _rim(add,'steel',b-X*4,X,5.6,.95,3,14)
    # Folded support for the cream two-pin magnetic-clutch connector.
    add('zinc',_link([(-1220,571),(-1233,571),(-1263,557),(-1271,554)],6,-393,3.2))
    add('zinc',box((-1233,-387.6,574),(25,11,11),1,1))
    _bolt(add,(-1231,-394,574),3.5,4)
    plug = np.array([-1275.,-388.,550.])
    add('ivory',box(plug,(19,15,12.5),2,2))
    add('ivory',box(plug+X*9,(5,16.3,13.2),1.2,1))
    add('ivory',box(plug-Y*.4+Z*6.8,(13,6.8,3),.9,1))
    add('iron',box(plug-X*9.35,(2,11.2,9.1),.85,1))
    for sign in (-1,1):
        q = plug - X*10 + Z*2.7*sign
        add('ivory',cylinder(q-X*3,q+X*1,2.65,12))
        add('zinc',cylinder(q-X*5,q-X*2,1.9,10))
        add('red' if sign==1 else 'black',tube([q-X*3,q-X*9,
             (-1290,-373,542+sign*2),(-1288,-369,537+sign*2),
             (-1283,-368,535+sign*1.5)],1.35,8,4))
    add('black',tube([(-1284,-368,536),(-1279,-385,530),(-1264,-393,527),
                      (-1250,-400,528),(-1241,-408,525)],3.15,10,5))
    # The VSV bracket is bolted to the discharge casting. It comes away with
    # the outlet, while the vacuum diaphragm stays on the inlet neck.
    add = _add(g,'Supercharger_SC12_Outlet')
    plate=np.array([-1293.,-314.,555.])
    add('zinc',box(plate,(32,58,4),1.6,1))
    add('zinc',box(plate+X*11-Z*5,(6,58,14),1.8,1))
    for offset in (-21,21):
        _bolt(add,plate+Y*offset+Z*2+X*9,4,4,axis=Z)
    p=plate+Z*12-X*3
    add('iron',lathe(p,OUT,[(8,-22),(10,-21),(11,-16),(11,12),
                             (10,15),(8,17),(5,17),(5,25)],20))
    _rim(add,'zinc',p,OUT,11.9,1.2,14,20)
    add('blue',box(p+Y*4+Z*11,(14,17,17),2.3,2))
    add('blue',box(p+Y*4+Z*19,(15,18,4),1.4,1))
    add('black',box(p+Y*4+Z*21,(11,13,1.4),.6,1))
    add('zinc',cylinder(p+Y*21,p+Y*30,3.1,12))
    add('black',tube([p+Y*25,(-1296,-272,567),(-1292,-261,581),
                      (-1280,-262,591),(-1260,-269,599),(-1246,-282,600),
                      (-1232,-310,596),(-1224,-332,596),(-1224,-348,596)],3.85,10,4))
    add('black',tube([p+OUT*24,(-1296,-350,567),(-1294,-365,563),
                      (-1280,-377,553),(-1272,-378,548)],3.7,10,4))


def build(g):
    _timing(g)
    _tracks(g)
    _belt_stamp(g)
    _drives(g)
    _alternator(g)
    _compressor(g)
    _clutch(g)
    _blower_case(g)
    _blower_air(g)
    _blower_fittings(g)
