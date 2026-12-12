"""Twin-cam covers, plug plate and early AFM/distributor ignition.

The second Super Red five-speed (photo 121) resolves the five paths that
overlap in the target car's 189/194/195/196 views. The cable colours, clip and
oil cap are taken from the target car. The covered cap's underside is inferred.
"""
from shapes import *
import markings

CYL = [-303.,-213.,-123.,-33.]
VALVE = 'MR2_Eng_ValveCover_'
IGN = 'MR2_Eng_Ignition_'


def cut(body,*tools):
    return trimesh.boolean.difference([body,*tools],engine='manifold')


def cover(g, x, near):
    side = 'Intake' if near else 'Exhaust'
    name = VALVE+side
    add = lambda mat,m: g.part(name,mat,m)
    # Thin return lip, dark cork joint and a continuous, radiused aluminium casting.
    add('rubber',box((x,-171,682.5),(87,397,3.8),1.6))
    add('covers',box((x,-171,687),(88,398,7.6),3.7))
    casting = box((x,-171,716),(74,396,60),5.,5)
    holes = []
    for y in (-300,-30):
        for sign in (-1,1):
            # Each stud sits below the crown, in a half-round milled pocket.
            a = x+sign*27.4
            holes.extend([lathe((a,y,725),Z,[(10.,0),(11.3,.5),(11.8,1.5),(11.8,19.5),
                                                (12.1,20.2),(13,21),(13,29)],32),
                          box((a+sign*13,y,739.5),(26.,23.6,29),1.2)])
            p = np.array([a,y,725])
            g.part(VALVE+'Fasteners','iron',lathe(p,Z,[(8.4,0),(8.6,1),(8.1,2.4)]))
            g.part(VALVE+'Fasteners','steel',lathe(p,Z,[(7.9,2.3),(8.3,2.7),(8.3,3.9),(7.7,4.2)]))
            g.part(VALVE+'Fasteners','chrome',lathe(p,Z,[(6.1,4.1),(6.75,4.8),(6.75,9.3),(5.5,10)],6))
            g.part(VALVE+'Fasteners','chrome',lathe(p,Z,[(5.35,9.8),(5.1,11.9),(4.5,13.2),
                                         (3.3,14.4),(2.,15),(0,15.28)],24))
    # Cut the legend into the metal. The enamel sits just below the chamfered lip.
    legends = [('TOYOTA',-1090,-157,133,19.5,'enamel',0)] if near else [
        ('TWIN CAM 16',-932,-174,176,14,'enamel',.12),
        ('SUPER CHARGER',-956,-173,211,14,'redLetter',.12)]
    for word,cx,cy,w,h,mat,ital in legends:
        glyph = text3d(word,(cx,cy,746),-Y,X,w,h,1.2,italic=ital)
        holes.append(glyph)
        inset = glyph.copy().apply_translation(-.78*Z)
        g.part(name+'Script',mat,inset)
    if near:
        holes.append(cylinder((-1092,-264,737),(-1092,-264,750),4.3,32))
        add('covers',lathe((-1092,-264,745),Z,
                            [(4.3,0),(13,0),(12.8,1.1),(12.3,2.4),(11.,3.1),(4.8,3.1),(4.3,2.4),(4.3,0)],40))
        add('iron',cylinder((-1092,-264,736.9),(-1092,-264,737.5),4.29,30))
        for z in range(740,748,2):
            add('alloy',ring((-1092,-264,z),Z,4.22,.44,28,5))
    add('covers',cut(casting,*holes))


def filler(g):
    from shapely.geometry import Polygon
    key = VALVE+'OilCap'
    p = np.array([-1093.,-336.,746.])
    g.part(key,'covers',lathe(p,Z,[(26,-1),(25.5,2),(22.8,5),(21,8.5),(20,13)],48))
    g.part(key,'rubber',cylinder(p+11*Z,p+14*Z,22,44))
    # Eight grip pads with tangent flanks, moulded return and a recessed centre.
    outline = []
    for i in range(8):
        for angle,r in ((-22.5,24.2),(-14,24.2),(-11.4,27.7),(-10,28.2),
                        (0,28.4),(10,28.2),(11.4,27.7),(14,24.2)):
            theta = np.deg2rad(i*45.+angle)
            outline.append(np.array([r*np.cos(theta),r*np.sin(theta),0]))
    obj = loft([p+off*Z+s*1.075*np.array(outline) for s,off in
                [(.954,12.6),(.99,13.1),(1,14.1),(1,26.),(.99,27.4),(.954,27.93)]])
    g.part(key,'cap',obj)
    g.part(key,'cap',lathe(p,Z,[(19,27.72),(25.3,27.72),(25.1,28.25),(24.5,28.8),
                          (19.9,28.8),(19,28.5),(19,27.72)],64))
    g.part(key,'insert',cylinder(p+27.9*Z,p+28.12*Z,19.4,64))
    # Raised checker moulding in the cap's coin. Keep the oil-can symbol clear.
    for sign in [-1,1]:
        a = unit([1,sign,0])
        for h in np.arange(-18.5,19,1.15):
            b = h*np.cross(Z,a)+p+28.14*Z
            end = np.sqrt(19.2**2-h**2)
            g.part(key,'insert',cylinder(b-a*end,b+a*end,.16,5))
    markings.oil(g,p+28.61*Z)


def bridge(g):
    """The black pressed valley cover sits below both cast rails."""
    name = VALVE+'PlugValley'
    g.part(name,'black',box((-1019,-171,691),(84,398,21),5))
    g.part(name,'valley',box((-1019,-171,701.3),(76,395,3.9),1.55))
    for sign in [-1,1]:
        g.part(name,'black',box((-1019+sign*34,-171,703.3),(3.8,392,3),1.35))
        for y in (-354,-168,14):
            p = np.array([-1019+sign*19.,y,703.])
            g.part(name,'iron',lathe(p,Z,[(6,0),(6,.8),(5.7,1.3)]))
            g.part(name,'zinc',lathe(p,Z,[(5.1,1.2),(5.6,1.6),(5.6,5),(4.9,5.6)],6))
    for y in CYL:
        g.part(name,'black',box((-1019,y,703.4),(51,53,2.9),1.4))
        g.part(name,'valley',box((-1019,y,704.4),(49.6,51,2.),.9))
        g.part(name,'rubber',lathe((-1019,y,705.),Z,[(22,0),(21,1.3),(18,1.5)]))


def boot(g,i):
    """Keyed right-angle moulding, retaining ribs, side line and stepped socket."""
    p = np.array([-1019,CYL[i],706.1])
    v = unit([(0.6,.33,.32,.10)[i],-1,.0])
    h = np.cross(Z,v)
    name = IGN+'Boot'+str(i+1)
    put = lambda m: g.part(name,'boot',m)
    put(lathe(p,Z,[(20,-.3),(20.3,.4),(20.2,1.9),(19.8,2.5),(12.2,3.7),(10.2,4.6),
                        (10.,16.),(8.7,18.7),(7.,20.2)],36))
    for z in [7.6,10.6]:
        put(lathe(p+Z*z,Z,[(10,-.75),(10.9,-.35),(10.9,.45),(10,.87)],28))
    # Taper the blind end and soften the parting line over the crown.
    hull = []
    for z,k in [(13,.74),(18,.96),(21,1.),(24,.95),(26,.80),(27.5,.57),(28,.12)]:
        row=[]
        for a in np.linspace(0,math.tau,28,endpoint=False):
            ca,sa = np.cos(a),np.sin(a)
            row.append(p+Z*z+k*(v*(ca*12-1.6)+h*(sa*(8.8+2.6*ca))))
        hull.append(row)
    put(loft(hull))
    put(tube([p-h*9+Z*19,p-h*8.7+Z*23,p-h*6+Z*26,p+Z*28,
              p+h*6+Z*26,p+h*8.7+Z*23,p+h*9+Z*19],.28,7,3))
    put(cylinder(p-v*20+Z*2,p-v*8+Z*3.1,.38,6))
    d = unit(v+Z*(.12 if i!=0 else .19))
    a = p+Z*18.
    put(lathe(a,d,[(8.7,3),(8.7,10),(8.2,11),(7.35,12.1),(7.35,17),(7.85,17.4),
                   (7.85,18.6),(6.5,20.4),(5.5,21),(5.5,24),(5.9,24.1),(5.9,25.3),
                   (5.45,25.7),(4.9,26.4)],24))
    return [a+d*23.,a+d*31.]


def distributor(g):
    key = IGN+'Distributor'
    add = lambda mat,m: g.part(key,mat,m)
    p = np.array([-891.,-292.,685.])
    add('cast',lathe(p,X,[(30,-20),(35,-10),(35,1),(31,5),(31,18),(43,22),(45,32),(43,44)]))
    add('steel',cylinder(p+37*X,p+41*X,45,36))
    add('plastic',lathe(p,X,[(41,41),(46,44),(46,52),(44,54),(42,71),(39,75),
                              (25,79),(16,81),(12,84)],40))
    for s in (-1,1):
        for i in range(2):
            q=p+Y*43*s+Z*(-8+16*i)
            add('cast',cylinder(q+X*26,q+X*50,8))
            add('steel',lathe(q+X*49,X,[(6,0),(6,2),(5,5)],6))
    # Five towers inside the dust shield. Two staggered rows leave room to
    # plug in the central coil feed without crushing the four cylinder leads.
    for i,(x,y) in enumerate([(-820,-253),(-804,-274),(-818,-292),(-804,-312),(-821,-333)]):
        b = np.array([x,y,737.])
        add('plastic',lathe(b,Z,[(11,-48),(12,-23),(11,-13),(9,-9),(9,-3)],20))
        add('boot',lathe(b,Z,[(10,-8),(10.7,-6),(10.7,-4),(9.5,-2),(9.5,8),
                              (9.1,9.5),(8.1,11),(6.,11.6)],20))
    # A thin vaulted shield with a folded rim. The leads are visible from the back.
    yz = [(-351,710),(-354,747),(-350,763),(-342,772),(-318,781),(-280,781),(-247,778),
          (-237,774),(-232,765),(-231,733),(-232,713)]
    sec = yz+[(y+np.sign(-292-y)*2.1,z-2.6) for y,z in yz[::-1]]
    add('shield',loft([[(x,y,z) for y,z in sec] for x in (-848,-841,-802,-789)],caps=False))
    for x in [-848,-792]:
        add('shield',tube([(x,y,z) for y,z in yz],1.85,n=10,samples=3))
    for y in [-346,-237]:
        add('black',box((-818,y,714),(39,8,31),2.5))
        add('steel',lathe((-823,y,715),np.sign(y+290)*Y,[(6,0),(6,4),(5.,7)],6))
    for y in [-325,-263]:
        add('green',box((-848,y,655),(17,13,28),3))
        add('black',box((-848,y,670),(17,16,8),1.2))


def wires(g):
    # Tangents leave each plug at a different angle. At the opposite end the
    # last six millimetres of every lead enter a socket under the hood.
    paths = [
        [(-988,-340,746),(-957,-338,756),(-930,-339,761),(-899,-344,763),
         (-855,-341,762),(-833,-334,760),(-822,-333,754),(-821,-333,745)],
        [(-997,-267,741),(-980,-300,750),(-957,-312,754),(-924,-312,757),
         (-895,-307,762),(-851,-306,765),(-820,-310,760),(-806,-312,754),(-804,-312,744)],
        [(-993,-192,750),(-976,-236,767),(-955,-269,770),(-923,-289,772),
         (-885,-289,775),(-847,-277,767),(-816,-274,759),(-805,-274,753),(-804,-274,745)],
        [(-1008,-95,741),(-985,-155,751),(-972,-196,755),(-948,-243,761),
         (-924,-269,760),(-889,-265,761),(-852,-256,759),(-830,-253,756),
         (-821,-253,753),(-820,-253,745)],
    ]
    for i,path in enumerate(paths):
        markings.jacket(g,'Lead'+str(i+1),boot(g,i)+path,4.05,i+1)
    # HT coil lead passes above leads 1 and 2, then over the timing cover.
    key = IGN+'CoilLead'
    line = [(-818,-292,744),(-819,-292,753),(-832,-296,759),(-856,-292,762),
            (-891,-285,763),(-919,-289,762),(-942,-306,771),(-954,-333,771),
            (-959,-365,773),(-956,-402,774),(-957,-435,771),(-971,-459,757),
            (-1002,-470,733),(-1024,-467,719),(-1044,-465,709)]
    g.part(key,'lead',tube(line,4.05,18,8))
    # Two looped ears of the off-white crossover separator.
    for centre,direction in [((-956,-338,757),[1,-.03,.22]),((-955.5,-338,771),[.25,1,-.02])]:
        axis=unit(direction)
        g.part(key,'ivory',lathe(centre,axis,[(4,-3.9),(5.7,-3.9),(6.1,-3.2),(6.1,3.2),
                                                 (5.7,3.9),(4,3.9),(4,-3.9)],22))
    g.part(key,'ivory',box((-956,-338,764),(7.7,8.,9.4),1.5))
    # Green right-angle terminal on the coil sits under the coolant filler.
    g.part(key,'green',tube([(-1030,-466,716),(-1044,-465,709),(-1054,-465,700),
                             (-1054,-465,679)],8.7,18,5))
    g.part(key,'green',lathe((-1054,-465,679),Z,[(11,-9),(11,6),(10,10),(9,14)]))
    g.part(IGN+'Coil','iron',lathe((-1054,-465,592),Z,
                         [(23,0),(27,1),(28,5),(28,57),(29,58),(29,62),(26,65)]))
    g.part(IGN+'Coil','plastic',lathe((-1054,-465,656),Z,[(26,-1),(27,5),(17,10),(10,14),(10,21)]))
    g.part(IGN+'Coil','zinc',cylinder((-1054,-465,615),(-1054,-465,630),29,36))
    g.part(IGN+'Coil','zinc',box((-1054,-499,622),(53,30,15),1))


def build(g):
    g.material('covers','#b8b8b6',.59,.396)
    g.material('valley','#2c292b',.18,.54)
    g.material('redLetter','#f23d28',.15,.31)
    g.material('enamel','#19171a',.19,.28)
    g.material('boot','#f23c27',.0,.42)
    g.material('lead','#f03527',.0,.38)
    g.material('shield','#444346',.72,.47)
    g.material('cap','#211f22',.04,.36)
    g.material('insert','#878385',.15,.42)
    cover(g,-1093,True)
    cover(g,-945,False)
    bridge(g)
    filler(g)
    markings.notice(g)
    distributor(g)
    wires(g)
