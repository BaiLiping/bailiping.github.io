"""AW11 Supercharged flywheel and 225 mm clutch on the 4A-GZE engine pivot.

Toyota RM CL-12 to CL-15 gives the damper and cover arrangement. The pressings,
fasteners and finishes follow the application-specific Exedy replacement. All
sections are dimensioned from the crank line with positive Y toward the E51.
"""
from shapes import *
from fittings import bolt, spring
from shapely.geometry import Point, Polygon, box as rect

C = np.array([-1019., 0., 418.])
PREFIX = 'MR2_Eng_Clutch_'
TAU = math.tau


def _radial(angle):
    return X*math.cos(angle) + Z*math.sin(angle)


def _p(r, angle, y):
    return C + _radial(angle)*r + Y*y


def _spin(out, key, material, profile, n=96):
    return out(key, material, lathe(C, Y, [*profile, profile[0]], n))


def _plate(plane, angle, y, depth):
    return framed(extrude(plane, depth), C+Y*y, _radial(angle), _radial(angle+TAU/4))


def _toothed(count, steps, stations):
    """Continuous closed sleeve. A station scales the tooth height or cuts a land."""
    f, r = np.array(steps).T
    a = TAU/count*(np.arange(count)[:, None]+f).ravel()
    tooth = np.tile(r, count)[:, None]
    d = np.column_stack((np.cos(a), np.zeros_like(a), np.sin(a)))
    return loft([C+Y*y+d*(base+height*tooth) for y, base, height in stations], closed=True)


def _flywheel(g, out):
    # The 13453-10010 starter ring seats on the turned flywheel shoulder.
    # A short axial chamfer on both faces keeps the tooth flanks distinct.
    out('Flywheel_RingGear_106T', 'fwRing',
        _toothed(106, [(-.36,0),(-.28,.075),(-.224,.60),(-.135,1.),
                       (.135,1.),(.224,.60),(.28,.075),(.36,0)],
                 [(24.6,118.4,0),(24.6,129.8,5.),(25.22,129.9,5.6),
                  (32.78,129.9,5.6),(33.4,129.8,5.),(33.4,118.4,0)]))
    # Eight crank bolts sit in a recessed centre dish. The raised ground
    # annulus is continuous behind the friction facings.
    _spin(out,'Flywheel_Casting','fwIron',[
        (13.5,23.12),(46.,23.12),(48.,23.7),(95.,23.7),(97.,23.0),
        (117.5,23.0),(118.54,24.45),(118.54,33.52),(121.,33.65),
        (121.45,34.2),(121.45,35.6),(120.95,36.1),(115.,36.1),
        (113.7,37.7),(113.7,40.5),(70.,40.5),(69.,39.5),
        (68.5,37.7),(66.9,36.7),(49.,36.7),(46.,35.5),(43.,30.6),
        (41.,29.9),(14.6,29.9),(13.5,28.8)],144)
    _spin(out,'Flywheel_Face','fwGround',[(69.8,40.35),(113.7,40.35),
            (113.7,40.7),(113.3,41.1),(112.6,41.1),(112.3,40.8),(111.9,41.1),
            (74.7,41.1),(74.45,40.79),(74.1,41.1),(70.4,41.1),(69.8,40.8)],128)
    _spin(out,'Flywheel_Pilot','steel',[(9.,23.25),(13.65,23.25),
            (13.65,29.86),(13.1,30.42),(9.5,30.42),(9.,29.8)],40)
    for i in range(8):
        p = _p(31.3, TAU*(i+.35)/8, 29.82)
        bolt(g,PREFIX+'Flywheel_CrankBolts',p,Y,7.75,'iron','steel')
    # Six short cast lands between the drive straps. Every other one also
    # locates the stamped lid on a dowel as depicted in CL-12.
    for i in range(6):
        a = i*TAU/6
        left = -21. if i%2 else -8.5
        plane = rect(114.9,left,124.3,8.5).buffer(1.7,resolution=3)
        plane = plane.intersection(Point(0,0).buffer(125.12,resolution=54))
        tapped = Point(119.8,0.).buffer(3.51,resolution=4)
        out('Flywheel_Lands','fwIron',_plate(plane.difference(tapped),a,40.,8.05))
        if i%2:
            p = _p(118.9,a-.124,43.58)
            out('Flywheel_Locators','steel',lathe(p,Y,[
                (3.3,0),(3.3,4.92),(2.72,5.58)],18))


def _disc(g, out):
    # Riveted, slotted facings either side of the spring-steel carrier.
    # The outer 225 mm dimension follows the AW11 supercharged application,
    # distinct from the naturally aspirated 4A-GE disc.
    for i in range(24):
        a = i*TAU/24
        # The radial kerf leans slightly along the circumference.
        rings = []
        for r, skew in [(75.,0.),(88.,.012),(100.,.023),(112.5,.034)]:
            rings.append([_p(r,a+skew+b,y) for y,seq in (
                (45.59,np.linspace(-.126,.126,4)),(48.5,np.linspace(.126,-.126,4))) for b in seq])
        # Alternate recessed brass rivets and unfilled access holes.
        # The two faces are staggered, as on a conventional sprung disc.
        tip = _p(96.,a+.016,45.8)
        hole = cylinder(tip-7.*Y,tip+6.*Y,3.54,10)
        right = loft(rings).difference(hole,engine='manifold')
        out('Disc_Lining','fwLining',right)
        out('Disc_Lining','fwLining',right.copy().apply_translation(-4.52*Y))
        p = tip-.8*Y if i%2 else tip-.3*Y
        n = -Y if i%2 else Y
        out('Disc_Rivets','zinc',lathe(p,n,[
            (2.12,-.64),(3.3,-.64),(3.3,1.56),(2.93,2.1),(1.6,2.1),
            (1.45,1.96),(1.45,.72)],12))
    # Six sprung windows in the outer retainer, matching the original Toyota
    # drawing. Current service discs also exist with four longer springs.
    frame = Point(0.,0.).buffer(66.,resolution=22).difference(Point(0.,0.).buffer(23.,resolution=14))
    carrier = Point(0.,0.).buffer(111.75,resolution=26).difference(
            Point(0.,0.).buffer(23.,resolution=14))
    for i in range(6):
        a = TAU*(i+.5)/6
        d, t = _radial(a), _radial(a+TAU/4)
        window = rect(42.35,-11.9,54.65,11.9).buffer(1.9,resolution=3)
        cut = Polygon([(u*d+v*t)[[0,2]] for u,v in window.exterior.coords])
        frame = frame.difference(cut)
        carrier = carrier.difference(cut.buffer(.46,resolution=5))
        p = _p(48.5,a,47.8)
        spring(g,PREFIX+'Disc_DamperSprings',p-12.45*t,p+12.45*t,5.95,1.72,6.6,
               'steel',res=12)
        for side in (-1,1):
            q = p+side*13.4*t
            out('Disc_DamperSeats','fwSpring',cylinder(q-t*.56,q+t*.56,7.1,12))
        p = _p(53.8,a-TAU/12,53.42)
        out('Disc_DamperRivets','zinc',lathe(p,Y,[(4.,-.6),(4.,.54),
            (3.45,1.14),(1.8,1.14),(1.35,.76)],14))
    out('Disc_Carrier','fwSpring',_plate(carrier,0,44.82,1.72))
    out('Disc_DamperCage','fwBronze',_plate(frame,0,49.55,8.1))
    _spin(out,'Disc_Hub','fwBronze',[(19.,39.6),(25.,39.6),(25.,52.9),
            (32.2,53.32),(32.2,54.95),(29.2,56.15),(19.,56.15)],64)
    # 21-spline female hub. The through opening stays visible when detached.
    out('Disc_21Spline','fwGround',_toothed(21, [(-.34,0),(-.235,.16),(-.174,1.),
            (.174,1.),(.235,.16),(.34,0)],[(38.7,13.43,1.47),(78.7,13.43,1.47),
            (78.7,19.2,0),(77.95,20.,0),(38.7,20.,0)]))
    _spin(out,'Disc_Hub','fwSpring',[(19.88,55.8),(24.65,55.8),(24.65,57.),
            (23.3,58.4),(21.2,58.4),(20.6,61.),(19.88,61.)],64)


def _diaphragm(out):
    # The fingers are swept from the conical spring to the worn release
    # track. Wide keyhole roots interrupt the narrow stamped radial slots.
    _spin(out,'Cover_Diaphragm','fwSpring',[(70.7,65.8),(93.2,58.56),
            (94.4,58.76),(94.8,60.9),(71.25,68.45),(70.7,68.45)],105)
    _spin(out,'Cover_Fulcrum','steel',[(80.,64.95),(81.8,64.55),
            (84.,65.22),(84.,70.3),(80.,70.3)],96)
    for i in range(15):
        a = TAU*(i+.5)/15
        rings = []
        for r,y,gap in [(25.85,90.88,1.45),(26.42,91.4,1.14),(31.,90.56,1.12),
                        (34.,89.34,1.12),(54.6,76.94,1.1),(63.,71.6,1.13),
                        (64.,71.03,1.48),(64.8,70.65,3.8),(66.1,70.,5.35),
                        (69.64,68.72,5.35),(71.6,68.18,4.12),(73.,67.3,2.4)]:
            half = TAU/30-gap/r
            rings.append([_p(r,a+b,y+h) for h,seq in (
                (-2.43,np.linspace(-half,half,4)),(0,np.linspace(half,-half,4))) for b in seq])
        out('Cover_Fingers','fwSpring',loft(rings))
        # A bright, narrow contact band on the dark phosphate fingers.
        out('Cover_Contact','fwGround',loft([
            [_p(r,a+b,y+h) for h,seq in ((-.23,np.linspace(-.154,.154,4)),
                      (.062,np.linspace(.154,-.154,4))) for b in seq]
            for r,y in [(26.8,91.34),(30.75,90.61)]]))


def _cover(g, out):
    # A separate turned pressure annulus carries the diaphragm's outer edge.
    _spin(out,'Cover_PressurePlate','fwIron',[(74.6,48.46),(112.25,48.46),
            (112.25,54.65),(111.,56.3),(99.,56.3),(96.,57.6),(95.1,59.),
            (91.,59.),(89.76,57.6),(76.,57.6),(74.6,56.25)],112)
    _diaphragm(out)

    # Roll the rim, waist and outer swage into one pressed shell. The small
    # square openings reveal the edge of the iron ring and strap underneath.
    skin = [(113.76,46.),(116.48,46.),(116.48,51.4),(116.31,55.7),
            (114.2,59.5),(107.74,69.8),(105.4,72.7),(102.8,74.55),
            (100.85,75.02),(97.9,75.02),(96.,74.68),(91.,73.33),
            (83.,72.55),(76.,72.36),(74.2,72.88),(72.66,73.5),
            (71.82,73.24),(71.65,71.22),(74.,69.92),(83.,69.74),
            (91.6,70.48),(99.,72.05),(102.05,71.72),(104.36,69.9),
            (111.66,58.4),(113.62,55.86),(113.68,53.84)]
    # Pressed reliefs keep the mounting screws and rivets accessible.
    # The shoulders return to the original profile between mounting points.
    angles = np.arange(180)*TAU/180
    d = np.column_stack((np.cos(angles),np.zeros_like(angles),np.sin(angles)))
    bolt_relief = np.exp(-2.*(1.-np.cos(6*angles))**2/.18)
    strap_relief = np.exp(-2.*(1.-np.cos(6*(angles-.35)))**2/.24)
    def lip(r,y):
        lower = min(1.,max(0.,(r-90.)/20.))
        degree = min(1.,max(0.,(y-56.)/5.))
        # Thin the underside of the stamping locally near the pressure ring.
        screw = (2.91 if r>114. else .71)*(1.-degree)+degree*3.1
        radius = r - lower*(screw*bolt_relief+3.65*degree*strap_relief)
        return C+Y*y+d*radius[:,None]
    cover = loft([lip(r,y) for r,y in skin],closed=True)
    windows = []
    for i in range(3):
        a = TAU*(i+.32)/3
        d,t = _radial(a),_radial(a+TAU/4)
        windows.append(framed(box([0.,0.,0.],[16.,17.9,22.],1.6,2),
                            _p(106.75,a,69.),d,t))
    out('Cover_Pressing','fwCover',cover.difference(windows,engine='manifold'))
    # Short rolled return tabs hold the diaphragm against the fulcrum.
    for i in range(15):
        a = TAU*(i+.5)/15
        def tab(section):
            return loft([[_p(r,a+b,y) for r,y in section] for b in (-.080,0,.080)])
        out('Cover_Tangs','fwCover',tab([(67.75,68.1),(70.3,67.1),
            (74.7,70.64),(74.7,72.75),(72.3,73.38),(68.73,71.64)]))

    for i in range(6):
        a = i*TAU/6
        # The small outboard flats are punched for the mounting screws and
        # dowels. Each screw stands clear of both the gear and the bell.
        edge = -21. if i%2 else -9.1
        plane = rect(114.56,edge,124.2,8.8).buffer(1.75,resolution=3)
        plane = plane.intersection(Point(0,0).buffer(125.3,resolution=54))
        plane = plane.difference(Point(119.8,0.).buffer(4.,resolution=5))
        if i%2:
            plane = plane.difference(Point(118.9*math.cos(.124),
                                     -118.9*math.sin(.124)).buffer(3.47,resolution=5))
        out('Cover_Seats','fwCover',_plate(plane,a,45.23,2.64))
        p = _p(119.8,a,46.47)
        out('Cover_Screws','iron',cylinder(p-5.8*Y,p+.34*Y,3.81,16))
        bolt(g,PREFIX+'Cover_Screws',p,Y,4.49,'iron','zinc')
        if i==1:
            # One subdued alignment witness across the cover/land join.
            n,t = _radial(a+.035),_radial(a+.035+TAU/4)
            for y,r,h in [(40.55,125.09,4.84),(45.15,125.27,2.38)]:
                out('Cover_Matchmark','fwMark',framed(box([0.,0.,0.],
                    [1.73,h,.28],.08,1),C+n*r+Y*y,t,Y))
        # Riveted strap anchors are staggered between the six mounting feet.
        b = a+.35
        p = _p(110.88,b,67.18)
        d,t = _radial(b), _radial(b+TAU/4)
        pad = rect(103.2,-6.45,114.38,6.45).buffer(2.12,resolution=4)
        out('Cover_Anchors','fwCover',_plate(pad,b,66.18,2.6))
        out('Cover_Anchors','fwCover',framed(box([0.,0.,0.],[5.2,15.2,12.16],1.12,2),
                                                 p-1.42*d-7.3*Y,d,t))
        if i%2:
            out('Cover_Anchors','steel',lathe(p,Y,[(6.02,0),(6.02,.86),
                    (5.75,1.42),(4.87,1.42),(4.45,1.12)],22))
            out('Cover_Rivets','iron',lathe(p,Y,[(4.72,1.06),(4.72,2.05),
                    (3.97,2.88),(2.22,2.88),(1.45,2.28)],20))
        else:
            out('Cover_Rivets','iron',lathe(p,Y,[(4.3,.28),(4.3,1.67),
                    (3.57,2.2),(2.2,2.2),(1.5,1.65)],16))


def build(g):
    g.material('fwCover','#bdb8ae',.72,.44)
    g.material('fwRing','#85817b',.72,.44)
    g.material('fwSpring','#515057',.69,.44)
    g.material('fwGround','#c3c0b9',.82,.33)
    g.material('fwLining','#615a52',.09,.79)
    g.material('fwBronze','#956449',.65,.49)
    g.material('fwMark','#bca452',.18,.72)
    g.material('fwIron','#756f68',.62,.56)
    def out(key, mat, mesh):
        return g.part(PREFIX+key,mat,mesh,pivot=ENGINE)
    _flywheel(g,out)
    _disc(g,out)
    _cover(g,out)
