"""Transverse early 4A-GZE cylinder block, cam carrier, lubrication and pan.

BaT 49633 frame 166 shows the pressed two-depth pan, two pairs of stiffening
ribs, plug, oil return, lip fasteners and header clearance. The block is seen
only in part. Its blind faces and interfaces are reconstructed, not a cutaway.
"""
from shapes import *
from fittings import bolt,clip,coatings
from foundry import Foundry
from shapely.geometry import Polygon, LineString
from camshafts import CYL
from induction import PORT_CENTERS

BLOCK='MR2_Eng_4AGZE_Block'
HEAD='MR2_Eng_4AGZE_CylinderHead'
SUMP='MR2_Eng_4AGZE_OilPan'
FILTER='MR2_Eng_4AGZE_OilFilter'
# Pulley axis at the existing E51 input and accessory crank centre.
AXIS=np.array([-1019.,-365.,418.])


def _machined_pad(add,point,d,r=10.4,drill=4.5):
    """Raised cast seat with a dark counterbore at the outboard face."""
    p=np.asarray(point,float)
    add('blockIron',lathe(p,d,[(r+2.6,-14),(r+2,-7),(r,-2),(r,-.35),
                        (r-.8,.46),(drill+1,.46),(drill,-.84),(drill,-3)],20))
    add('blockRim',lathe(p,d,[(drill,-1.7),(drill+.95,.11),(drill+1.6,.6),
                        (r-.88,.6),(r,-.46),(drill,-1.7)],20))
    add('black',cylinder(p-3.85*d,p-.9*d,drill,16))


def crankcase(g):
    key=BLOCK
    add=lambda mat,m:g.part(key,mat,m)
    # Richard White, Club4AG, US supercharged AW11 photographs 3 and 9.
    # Three pressed core plugs on each face. On the exhaust side the second
    # cylinder is the oil filter land. Seven webs flank the inlet galleries.
    c=Foundry((-1142,-380,322),(-896,35,566),step=1.98)
    c.box((-1019,-174,452),(146,372,181),11)
    c.box((-1019,-174,350),(174,377,22),5)
    c.box((-1019,-175,540),(164,380,25),5)
    c.box((-1019,-178,403),(162,370,78),15,blend=11.)
    c.box((-1019,3,382),(188,28,79),9,blend=7.)
    c.box((-1019,-354,449),(164,20,190),7,blend=5.)
    for sign in (-1,1):
        side=-1019+sign*75
        # The gallery is a stepped horizontal land, and the heavy longitudinal
        # stiffener sits just above the pressed pan flange.
        c.line((side,-350,415),(side,1,415),10.,9.,blend=4.)
        c.box((side+sign*6,-173,373),(22,367,14),4.,blend=4.)
        c.box((side+sign*5,-173,384),(19,367,11),4.,blend=4.)
        c.box((side+sign*4,-175,509),(15,365,8),3.,blend=3.)
        for y in (-348,-258,-168,-78,9):
            c.box((side,y,446),(25,12,194),4.,blend=4.)
            c.box((side+sign*6,y,370),(22,16,58),5.,blend=4.)
        plugs=CYL[1:] if sign<0 else (CYL[0],CYL[2],CYL[3])
        for y in plugs:
            if sign<0:
                c.box((side,y,433),(26,10,132),4.,blend=5.)
            else:
                c.box((side,y,489),(15,48,68),6.,blend=4.)
            c.line((side-sign*8,y,500),(side+sign*14,y,500),26.,22.5,blend=3.)
    # Thick centre gallery with a relief step and the circular filter landing.
    c.box((-936,-168,472),(22,30,146),8,blend=4.)
    c.line((-960,-223,463),(-929,-223,463),40.,34.,blend=5.)
    c.box((-938,-224,465),(15,70,69),14,blend=5.)
    # Alternator and compressor attachment pads on the timing-end cylinder.
    c.box((-934,-313,403),(24,83,83),8.,blend=5.)
    c.line((-947,-342,489),(-924,-342,489),16.,13.,blend=4.)
    # The outer iron skin is scalloped behind the blower and has no later
    # small-port oil drain. Two diagonal webs reach the lower cradle bolts.
    for y in (-342,-217):
        c.line((-1090,y,436),(-1112,y,436),15.,12.,blend=5.)
        c.line((-1097,y,436),(-1101,y+18,390),7.8,5.6,blend=4.)
        c.line((-1090,y,542),(-1111,y,542),13.,10.,blend=4.)
    c.line((-1093,-340,480),(-1098,-340,529),13.,10.,blend=5.)
    c.box((-1100,-338,507),(18,35,63),7.,blend=5.)
    c.box((-1106,-129,424),(17,64,16),6,blend=6.)
    c.box((-1097,-47,405),(20,57,38),7.,blend=6.)
    c.line((-1097,-96,487),(-1097,-78,415),7.,7.,blend=4.)
    # Exit bosses blend into their respective webs. Their exposed faces are
    # turned separately so the thin machined shoulders remain sharp.
    pads=[(-1,-264,502),(-1,-169,458),(-1,-76,458),(-1,-73,498),
          (-1,-81,402),(-1,-170,402),(-1,-264,401),(-1,-349,435),
          (-1,-333,354),(-1,-257,354),(-1,-169,354),(-1,-82,353),
          (1,-264,504),(1,-169,487),(1,-78,528),(1,-40,528),
          (1,-15,448),(1,-68,414),(1,-172,408),(1,-173,355),
          (1,-258,355),(1,-345,354)]
    for sign,y,z in pads:
        x=-1019+sign*75
        c.line((x-sign*9,y,z),(x+sign*14,y,z),14.,10.,blend=3.6)
    # Allow for the right inner CV cup where the end flange flares out.
    c.line((-1160.,-50.,350.),(-1160.,29.,350.),54.8,cut=True)
    c.cut(c.pos[2]-339.30)
    add('blockIron',c.cast(24700,1.51))
    add('blockRim',box((-1019,-174,553),(166,385,5.9),1.85,2))
    add('black',box((-1019,-174,556.7),(169,388,2.4),1.1,2))
    for sign,y,z in pads:
        _machined_pad(add,(-1019+sign*92.5,y,z),sign*X,9.7,4.35)
    for sign,ys in [(-1,CYL[1:]),(1,[CYL[0],CYL[2],CYL[3]])]:
        d=sign*X
        for y in ys:
            q=np.array([-1019+sign*89,y,500.])
            add('blockRim',lathe(q,d,[(21,-4.5),(22,-1.4),(21.3,.7),(20,1.6),
                        (18.2,1.6),(17.65,.8),(17.65,-4.5),(21,-4.5)],28))
            add('iron',lathe(q,d,[(17.9,-1.5),(17.85,1.32),(17.22,1.83),
                        (16.14,1.41),(15.1,.4),(13.5,.1),(10,.03)],32))
    # A shallow raised foundry panel on the exhaust-side oil gallery.
    add('blockIron',box((-925.9,-168,518),(4.1,24.5,28),1.8,2))
    add('blockRim',text3d('4A',(-923.54,-168,518),Y,Z,17.,10.4,1.28))
    # Water jacket drain on the exhaust face beneath the rear plugs.
    p=np.array([-928.,-60.,438.])
    add('blockIron',cylinder(p-X*24,p,12.4,20))
    add('zinc',lathe(p,X,[(9,-1),(10,0),(10,3),(8,5),(6,11),(6,15)],18))
    add('gold',cylinder(p+X*11,p+X*18,7.8,6))
    v=unit([.36,.18,-1])
    add('zinc',lathe(p+X*8,v,[(4.,0),(4.,10),(5.,11),(5,13),(3.8,14),(3.8,19)],14))
    add('black',cylinder(p+X*8+v*18,p+X*8+v*19.3,2.45,12))
    rear_face(g)
    oil_pump(g)
    compressor_stays(g)
    blower_stays(g)


def rear_face(g):
    from shapely.geometry import Point,box as rect
    add=lambda mat,m:g.part(BLOCK,mat,m)
    # Two thin stepped shield plates cover the backs of the existing flywheel
    # and clutch. Keep reliefs around the starter and right-hand CV joint.
    p=np.array([-1019.,0.,418.])
    def face(shape,y,depth):
        return framed(extrude(shape,depth),p+Y*y,X,Z)
    cut=Point(-141.,-68.).buffer(53.,resolution=10).union(
        Point(-135.,70.).buffer(37.8,resolution=10))
    shield=Point(0,0).buffer(144.7,resolution=20).difference(cut)
    shield=shield.intersection(rect(-149,-149,149,136.7))
    stations=[]
    for angle in (-93,-67,-28,11,45,82,122,139):
        a=math.radians(angle)
        stations.append((140*math.cos(a),140*math.sin(a)))
    for b in stations:
        shield=shield.union(Point(*b).buffer(10.3,resolution=5))
    shield=shield.intersection(rect(-149,-149,149,136.7)).difference(cut)
    add('blockRim',face(shield,20.78,1.78))
    lower=shield.intersection(rect(-148,-149,148,-83.)).buffer(-2.2,resolution=4)
    add('iron',face(lower,19.65,1.08))
    rib=LineString([(r*math.cos(a),r*math.sin(a))
                    for r,a in [(134,math.radians(t)) for t in range(-123,-39,5)]])
    add('blockRim',face(rib.buffer(2.4,resolution=4),18.6,2.9))
    # Raised bell-mount ears beside the skirt. The sealing plane matches the
    # E51 casting and its clutch cover without moving the gearbox or clutch.
    for sign in (-1,1):
        shape=Polygon([(sign*x,z) for x,z in [(68,45),(93,39),(101,21),
                (127,-10),(133,-28),(126,-55),(96,-69),(68,-63)]])
        shape=shape.buffer(3.8,resolution=5).difference(cut)
        add('blockIron',face(shape,10,20.4))
        for z,tip in [(-49,115),(13,100)]:
            foot=Polygon([(sign*x,y) for x,y in [(73,-48),(85,-48),(tip,6),(tip,13),(78,11)]])
            if sign<0 and z<0:
                continue
            add('blockIron',extrude(foot.buffer(2.8,resolution=4),8).apply_translation(p+Z*z))
    for x,z in stations:
        if z>130:continue
        r=9.8 if z<-80 else 11.6
        land=Point(x,z).buffer(r,resolution=5).difference(cut)
        if land.area<36:continue
        add('blockRim',face(land,16.9,6.8))
        add('iron',face(land.buffer(-1.9,resolution=3),11.55,4.8))
    # Cast rear oil seal retainer and bolt circle. The modeled clutch starts
    # at Y=23. Its recessed flywheel datum is retained.
    add('blockRim',lathe(p,Y,[(60,11),(74,15),(77,18),(75,21),(59,21.8),(56,22.15)],44))
    add('iron',lathe(p,Y,[(41,21.4),(45,21.7),(46,23.1),(26,23.25),(22,23.15)],36))


def oil_pump(g):
    """The lower timing-end casting follows LU-5 and the crank seal."""
    from shapely.geometry import Point
    from shapely.ops import unary_union
    add=lambda mat,m:g.part(BLOCK,mat,m)
    def face(shape,y,depth):
        return framed(extrude(shape,depth),AXIS-Y*y,X,Z)
    ears=[(-76,-63),(-62,-20),(-43,44),(-7,60),(45,44),(58,7),(72,-26),(72,-61)]
    base=Polygon([(-81,-72),(-75,-30),(-53,38),(-34,49),(-17,58),(14,54),
                (50,36),(60,-6),(77,-29),(79,-70)])
    base=unary_union([base]+[Point(*p).buffer(10.3,resolution=5) for p in ears])
    base=base.buffer(3.7,resolution=4).buffer(-3.7,resolution=4).simplify(.22)
    add('iron',face(base,1.1,4.7))
    add('cast',face(base.buffer(-.85,resolution=4),7.2,9.4))
    # Raised bearing cover, relief valve land and webs at the oil seal.
    add('cast',lathe(AXIS,-Y,[(59,10),(53,13),(42,15),(32,16),(28,19)],36))
    add('blockRim',lathe(AXIS,-Y,[(27.8,17),(29.,20),(25,21),(22,21.4)],30))
    add('iron',cylinder(AXIS-14*Y,AXIS-39.5*Y,18,28))
    for x,z in ears:
        q=AXIS+X*x+Z*z
        add('cast',cylinder(q-8*Y,q-13*Y,8.35,14))
        add('cast',face(LineString([(x,z),(x*.56,z*.56)]).buffer(2.7,resolution=3),12.2,3.8))
        bolt(g,BLOCK,q-12.5*Y,-Y,5.2)
    q=np.array([-989.,-378.,354.])
    add('cast',lathe(q,Z,[(10,-7),(11,-4),(11,19),(10.2,29),(9,34)],18))
    add('zinc',cylinder(q-Z*9,q-Z*5,10,6))


def compressor_stays(g):
    """Crankcase-side ribs and tapped seats below the alternator."""
    add=lambda mat,m:g.part(BLOCK,mat,m)
    for y in (-288,-355):
        # The compressor carries the outer cheek. This tongue passes beneath
        # its back edge and ends on the concave crankcase wall.
        shape=Polygon([(-943,356),(-927,356),(-923,371),(-923,450),
                       (-927,463),(-944,455),(-937,412)])
        add('blockRim',framed(extrude(shape.buffer(2.,resolution=3),13.),(0,y,0),X,Z))
        for z in (370,438):
            p=np.array([-923.,float(y),float(z)])
            add('blockIron',cylinder(p-X*17,p+X*3.1,10.2,20))
            add('blockRim',cylinder(p-X*5,p+X*4.3,8.45,18))
            if y<-340:
                bolt(g,BLOCK,p+X*4.15,X,6.2,'iron')
    for z in (385,422):
        add('blockRim',box((-920.6,-322,z),(11.4,64,5.7),2.6,2))
    add('blockRim',box((-931.,-343,473.),(12,21,26),3.6,2))
    add('blockRim',cylinder((-924.,-361.,487.),(-924.,-349.,487.),11.,20))


def blower_stays(g):
    """Webbed bosses beneath the blower cradle and its upper stays."""
    add=lambda mat,m:g.part(BLOCK,mat,m)
    for y in (-342,-217):
        for z,x in [(436,-1133),(551,-1136)]:
            p=np.array([x,y+8,z])
            add('blockIron',lathe(p,Y,[(10.,0),(11.3,1.5),(13.,8.5),
                                     (14.2,15),(14.6,18)],18))
            add('blockRim',cylinder(p-Y*.4,p+Y*1.6,10.8,18))
            add('blockIron',lathe(p+Y*10,X,[(9.,0),(11.6,5),(12.2,19),(14.,43)],18))
        # Angled triangular foot joins the pressed lower stay to the skirt.
        web=Polygon([(-1095,373),(-1107,378),(-1136,429),(-1132,438),(-1096,438)])
        add('blockIron',framed(extrude(web.buffer(3.2,resolution=4),9.),(0,y+17,0),X,Z))


def head(g):
    key=HEAD
    add=lambda mat,m:g.part(key,mat,m)
    c=Foundry((-1160,-383,538),(-873,48,695),step=2.12)
    c.box((-1019,-171,571),(208,395,26),7.)
    c.box((-1019,-171,611),(218,393,77),9,blend=5.)
    c.box((-1019,-171,652),(230,395,54),10,blend=6.)
    for x in (-1093,-945):
        c.box((x,-171,674),(91,399,12),4,blend=3.)
        c.line((x,-369,650),(x,27,650),32.5)
    for y in (-354,-258,-168,-78,11):
        c.box((-1019,y,629),(239,16,80),5.,blend=5.)
    for y in CYL:
        c.line((-950,y,606),(-895,y,610),35,30.,blend=5.)
        c.line((-1100,y,611),(-1136,y,611),30,26.,blend=5.)
    c.box((-901,-172,605),(14,342,59),6.,blend=4.)
    c.box((-1131,-170,600),(16,352,67),6.,blend=4.)
    # Machine the intake face flat against the gasket. The four ports
    # taper into the casting. The hidden valve seats are outside this model.
    x,y,z=c.pos
    c.box((-1125,-168,611),(25,354,89),6.,blend=2.7)
    c.cut(np.maximum(x+1131.45,z-652))
    f=np.clip((x+1131.)/51,0.,1.)
    for cy,axis in zip(PORT_CENTERS,CYL):
        wall=np.hypot(np.maximum(0.,np.abs(y-cy-(axis-cy)*f)-17.5+11.5*f),z-608.+8.*f)
        c.cut(np.maximum(x+1075.,wall-15.+2.*f))
    add('headCast',c.cast(15900,1.25))
    add('alloy',box((-1019,-171,561),(207,397,6.6),2.6,2))
    for x in (-907,-1125):
        for z,r in [(570,2.),(652,2.7),(667,1.5)]:
            add('headCast',box((x,-171,z),(11,381,2*r),r*.85,2))
    # Four small ribs under the paired valve-cover rails and outlet plate.
    for y in (-351,-253,-167,-78,14):
        # The matching inlet-side hardware belongs to the manifold.
        q=np.array([-905,y,650])
        add('cast',cylinder(q-8*X,q+8*X,9.1,18))
        bolt(g,key,q+7.5*X,X,5.8)
    _gearbox_end(g)


def _gearbox_end(g):
    """The small heater takeoff on the back of the head. The radiator
    outlet is separate. Compare the 4A-GZE diagram EM-55, EM-64 and AW11 photo 6638.
    Dimensions and the hidden fasteners are estimates.
    """
    add=lambda mat,m:g.part(HEAD,mat,m)
    # The casting is closed at the cam centres. Narrow draft ribs run down
    # the outer end of the water jacket from the top rail.
    def face(points,w,y,depth):
        outline=LineString(points).buffer(w,resolution=4)
        return framed(extrude(outline,depth),(0,y,0),X,Z)
    for sign in (-1,1):
        for x,z,d in [(81,589,21),(100,613,6)]:
            foot=-1019+sign*x
            add('headCast',face([(foot,673),(foot,651),(foot+sign*d,z)],2.,25.7,6.45))
        # Two recessed, turned plugs and raised rims low on the casting.
        q=np.array([-1019.+sign*65.,25.,583.])
        add('headCast',lathe(q,Y,[(12.6,-4),(12.3,1.3),(11.8,3.8),
                      (10.4,4.7),(8.6,4.7),(8.1,3.2),(8.1,.1)],26))
        add('iron',cylinder(q+.05*Y,q+2.9*Y,8.35,22))
        plug=lathe(q,Y,[(7.9,1.5),(7.7,3.8),(7.1,4.1),(5.5,4.1),
                                (5.,3.8),(4.9,3.1)],24)
        recess=cylinder(q+.6*Y,q+5.*Y,3.65,6)
        add('steel',trimesh.boolean.difference([plug,recess],engine='manifold'))
        add('iron',cylinder(q+2.6*Y,q+2.95*Y,3.71,6))
    # A narrow cast plinth picks up the asymmetric two-bolt flange.
    base=np.array([-1019.,25.,607.5])
    pad=Polygon([(-16,-28),(16,-28),(16,28),(-16,28)]).buffer(9.,resolution=6)
    add('headCast',framed(extrude(pad,8.8),base,X,Z))
    for sign in (-1,1):
        add('headCast',face([(-1019+sign*37,675),(-1019+sign*37,639),
                            (-1019+sign*24,600)],2.3,25.9,6.8))
    # 11182-16010 shows the rounded rectangular gasket and the two
    # opposite corner seats. Leave a dark line between the machined faces.
    for y,thick,width,height,r,mat in [(29.4,1.2,45.4,68.6,9.3,'alloy'),
                (30.55,1.53,46.2,69.3,9.85,'iron'),(32.75,3.75,45.8,68.9,9.45,'cast')]:
        corners=[(sx*(width*.5-r),sz*(height*.5-r)) for sx,sz in
                    [(-1,-1),(1,-1),(1,1),(-1,1)]]
        poly=Polygon(corners).buffer(r,resolution=6)
        add(mat,framed(extrude(poly,thick),(-1019.,y,607.5),X,Z))
    # Cast common throat. A gradual taper reaches the swaged heater stub.
    # The sensor bosses on the exhaust side share a vertical land.
    body=Foundry((-1047,28,569),(-988,86,648),step=.86)
    body.box((-1019.,37.,607.5),(42.,8.,65.),3.8)
    body.box((-1018.,45.,607.5),(34.,25.,47.),7.,blend=4.)
    body.box((-1004.,50.,606.5),(15.,20.,45.),5.,blend=3.)
    body.line((-1020.,39.,608.),(-1020.,73.,608.),21.,12.7,blend=4.)
    body.line((-1001.,51.,621.),(-1020.,68.,613.),9.,6.2,blend=3.)
    body.line((-1000.,52.,592.),(-1020.,66.,603.),8.,5.6,blend=3.)
    for z,r in [(621,11.3),(592,9.5)]:
        body.line((-1013.,52.,z),(-994.,52.,z),r+1.6,r,blend=2.6)
    seats=[(-1031.,631.5),(-1007.,583.5)]
    for x,z in seats:
        body.line((x,33.,z),(x,41.5,z),10.5,8.7,blend=3.1)
        body.line((x,41.,z),(x,84.,z),7.85,8.3,cut=True)
    body.line((-1038.,38.,592.),(-1034.,51.,596.),2.6,2.25,blend=1.5,rounded=True)
    body.line((-1034.,51.,596.),(-1032.,65.,606.),2.25,1.94,blend=1.5,rounded=True)
    add('cast',body.cast(3950,.74))
    for x,z in seats:
        q=np.array([x,41.,z])
        add('alloy',cylinder(q-2.*Y,q+.42*Y,7.63,24))
        bolt(g,HEAD,q+.27*Y,Y,5.6,'steel','zinc')
    # The tip remains visibly open when the heater hose is detached.
    p=np.array([-1020.,71.,608.])
    add('cast',lathe(p,Y,[(12.7,-5),(13.2,-2.3),(13.,1.4),(12.,3.6),
                           (10.2,3.6),(10.,2.9)],32))
    add('steel',lathe(p,Y,[(8.8,.4),(9.05,1.8),(9.05,4.6),(8.8,5.3),
                 (8.8,22.4),(9.,23.4),(9.73,24.3),(9.78,26.),(9.3,26.8),
                 (8.7,27.75),(8.6,29.),(8.15,29.4),(7.4,29.4),
                 (7.2,29.1),(7.2,12.),(7.5,11.),(7.5,.4),(8.8,.4)],36))
    add('iron',lathe(p,Y,[(6.85,4.2),(7.65,4.2),(7.48,15.4),
                           (7.,15.4),(6.85,4.2)],32))
    add('black',cylinder(p+Y*2.7,p+Y*4.85,7.65,26))
    _temperature_senders(g)


def _temperature_senders(g):
    """Upper coolant sensor and smaller lower gauge terminal on the rear
    casting. Exposed connectors mate with the separate WaterOutlet loom.
    """
    add=lambda mat,m:g.part(HEAD,mat,m)
    for z,r in [(621,10.45),(592,8.3)]:
        p=np.array([-994.,52.,z])
        add('alloy',lathe(p,X,[(r+1.,-2),(r+1.15,-.4),(r+.8,.6),(r,.85)],24))
        add('copper',lathe(p,X,[(r,.6),(r,1.8),(r-.6,2.1)],24))
        add('gold',lathe(p,X,[(r-.9,1.8),(r,2.4),(r,7.3),(r-1.1,8.25)],6))
        add('zinc',lathe(p,X,[(r*.77,8.1),(r*.8,8.5),(r*.8,9.2),(r*.71,9.9)],20))
    # The rolled socket has a dark seal, two key rails, and a pair of small
    # brass terminals visible at the bottom of the recessed mouth.
    p=np.array([-973.,52.,621.])
    add('green',lathe(p,X,[(6.3,-11.6),(7.,-10.9),(7.65,-9.6),(7.65,-8.)],22))
    shell=box(p-X*4.63,(10.,16.8,15.1),2.6,3)
    mouth=box(p-X*3.1,(9.8,13.55,11.8),1.85,3)
    add('green',trimesh.boolean.difference([shell,mouth],engine='manifold'))
    add('plastic',box(p-X*7.9,(1.03,13.7,11.95),.46,1))
    for side in (-1,1):
        add('gold',box(p+Y*(3.25*side)-X*4.7,(6.4,1.05,3.),.35,1))
        add('green',box(p+Y*(8.4*side)-X*5.2,(7.3,1.9,3.3),.66,1))
    add('green',box(p+Z*7.62-X*4.7,(3.5,6.7,2.6),.85,2))
    q=np.array([-975.,52.,592.])
    add('plastic',lathe(q,X,[(5.6,-9.7),(5.8,-8.5),(4.5,-7.2),
                              (3.4,-7.2),(3.4,-6.8)],20))
    add('gold',lathe(q,X,[(2.4,-7.4),(2.5,-6.4),(1.72,-5.7),
                          (1.72,-2.),(3.35,-1.7),(3.43,-.45),(2.86,0)],18))


def pan(g):
    key=SUMP
    add=lambda mat,m:g.part(key,mat,m)
    # Toyota LU-11 shows a rounded front end and a pair of steps near the
    # flywheel, with 21 fastener positions. The pressed ridges all stop short
    # of the washer seats. Lot 49633 view 166 gives their shape from below.
    front=[(-942,-331),(-941,-285),(-941,-235),(-942,-184),(-944,-133),
           (-946,-82),(-946,-33)]
    tail=[(-954,-6),(-993,3),(-1045,3),(-1084,-6)]
    rear=[(-1094,-33),(-1095,-82),(-1097,-133),(-1098,-184),(-1098,-235),
          (-1097,-285),(-1096,-331)]
    nose=[(-1069,-357),(-1019,-361),(-969,-357)]
    points=front+tail+rear+nose
    centres=Polygon(points)
    rim=centres.buffer(-19,resolution=6).buffer(19,resolution=6)
    outer=rim.buffer(9.4,resolution=5).simplify(.24)
    for z,b,t,mat in [(338.55,-.3,2.4,'blockRim'),(336.6,.15,1.9,'rubber'),
                      (334.9,.45,1.9,'blockRim'),(332.6,.35,3.8,'panBlack')]:
        add(mat,extrude(outer.buffer(b,resolution=2).simplify(.16),t).apply_translation(Z*z))
    # Narrow rolled edge. Form it as a closed path to prevent coincident caps.
    path=np.array(outer.buffer(-1.25,resolution=3).simplify(.22).exterior.coords)[:-1]
    tangent=np.roll(path,-1,axis=0)-np.roll(path,1,axis=0)
    side=trimesh.unitize(np.c_[tangent[:,1],-tangent[:,0],np.zeros(len(path))])
    line=np.c_[path,np.full(len(path),331.1)]
    add('panBlack',loft([p+np.array([Z*math.cos(t)*1.41+v*math.sin(t)*1.27
                      for t in np.arange(8)*math.pi/4]) for p,v in zip(line,side)],closed=True))
    for j,(x,y) in enumerate(points):
        # Studs flank the oil return. The elbow itself is seated in the pan.
        p=np.array([x,y,330.7])
        add('panBlack',lathe(p,-Z,[(8.8,-1.7),(8.2,.3),(7.65,1.18),(6.9,1.9)],16))
        bolt(g,key,p-1.6*Z,-Z,5.25,'zinc' if j<4 or j>16 else 'steel','iron')
        if j in (2,14):add('iron',cylinder(p-6.4*Z,p-10.2*Z,3.1,10))
        a=np.array([x,y,330.46])
        b=np.r_[points[(j+1)%len(points)],330.46]
        d=unit(b-a)
        n=np.cross(Z,d)
        mid=.5*(a+b)
        if j in (6,9,16,19):mid+=2.65*n
        else:mid+=.2*n
        a+=10.5*d
        b-=10.5*d
        # The half-round pressings rise smoothly at their two closed ends.
        add('panBlack',tube([a+Z*2.35,a+d*3+.4*Z,mid,b-3*d+.4*Z,b+2.35*Z],2.42,8,2))
    # The long well is drawn with soft corners and a broad shoulder above
    # the drain. Two complete stiffening ribs span each of the two depths.
    c=Foundry((-1117,-379,204),(-917,32,356),1.48)
    c.box((-1019,-180,315),(139,345,40),15)
    c.box((-1019,-262,286),(147,176,96),24,blend=11.)
    c.box((-1019,-259,265),(140,170,61),21,blend=9.)
    c.box((-1020,-258,311),(143,186,45),16.,blend=12.)
    for y in (-302,-223):
        c.box((-1021,y,243),(130,15.2,34),7.4,blend=5.8)
        c.box((-1019,y,276),(154,14,66),6.9,blend=6.)
    for y in (-105,-77):
        c.box((-1022,y,303),(130,14,25),6.8,blend=4.)
    c.line((-984,-258,231),(-984,-258,246),16.,23.,blend=7.)
    # Stop the pan at the rim instead of carrying the well into the block.
    c.cut(331.7-c.pos[2])
    add('panBlack',c.cast(11200,1.42))
    drain=np.array([-984.,-258.,231.])
    add('black',lathe(drain,-Z,[(15.6,-4.3),(15.1,.4),(13.5,2.4),(12.,3.2)],28))
    add('steel',lathe(drain,-Z,[(10.,2.8),(11.3,3.4),(11.,4.5),(10.1,4.9)],24))
    bolt(g,key,drain-4.9*Z,-Z,8.15,'steel','zinc')


def _filter_can(g,c,v):
    """Fluted shell and rolled seam of the service filter in LU-13."""
    key=FILTER
    add=lambda mat,m:g.part(key,mat,m)
    side=unit(np.cross(Z,v))
    up=np.cross(v,side)
    curve=[]
    angles=np.arange(70)*math.tau/70
    for t,r,fluting in [(36,34,0),(37,38,0),(39,38.6,0),(42,38.6,0),
            (44.2,36.8,0),(82,36.75,0),(87,36.75,.18),(90,36.7,1.7),
            (102,36.7,1.9),(106,36.2,1.6),(109.5,34.65,.72),
            (112.4,31.7,0),(113.8,28.5,0),(114.4,24,0),(114.52,11,0)]:
        radius=r-fluting*(.5+.5*np.cos(angles*14))
        curve.append(c+v*t+radius[:,None]*(np.cos(angles)[:,None]*up+
                                        np.sin(angles)[:,None]*side))
    add('filter',loft(curve))
    add('steel',ring(c+39.2*v,v,38.35,.67,44,6))
    add('filter',ring(c+42.15*v,v,38.05,.72,44,6))
    add('filter',lathe(c+114*v,v,[(7,-.3),(8.6,.25),(9,.6),(8.6,1.05),
                                  (7.5,1.16),(6.6,.62),(6.3,.52)],30))
    # Small circumferential service marking. The photographed filter is
    # white, with a tiny strip of print. No unverified part number is used.
    from markings import Image,ImageDraw,typeface,fine_print
    art=Image.new('RGB',(800,320),'#e2e4de')
    ink='#394044'
    d=ImageDraw.Draw(art)
    d.text((40,72),'OIL FILTER',font=typeface(75),fill=ink,anchor='lm')
    d.rectangle((39,120,762,129),fill=ink)
    fine_print(d,ink,39,155,713,5,24)
    sections=[]
    uv=[]
    for f in np.linspace(0,1,41):
        a=(f-.5)*2.25-2.1
        e=unit(up*np.cos(a)+side*np.sin(a))
        sections.append([c+v*83+e*36.89,c+v*50+e*36.89,
                        c+v*50+e*36.64,c+v*83+e*36.64])
        uv.extend([(1-f,0),(1-f,1),(1-f,1),(1-f,0)])
    m=loft(sections)
    uv.extend([(0.,.5),(1.,.5)])
    normal=m.vertices-c
    normal-=np.outer(normal@v,v)
    m.vertex_normals=trimesh.unitize(normal)
    g.print_surface(key+'Mark',art,m,uv,metallic=.27,roughness=.39)


def lubrication(g):
    from shapely.geometry import Point
    from shapely.ops import unary_union
    key=FILTER
    add=lambda mat,m:g.part(key,mat,m)
    c=np.array([-929.,-224.,462.])
    v=unit([1.,.04,-.11])
    side=unit(np.cross(Z,v))
    up=np.cross(v,side)
    # Two four-ear castings and a stepped pressure-valve boss (LU-13/14).
    ring_shape=Point(0,0).buffer(33.9,resolution=10)
    stud_pts=[(26,26),(25,-26),(-26,-25),(-26,26)]
    flange=unary_union([ring_shape]+[Point(*q).buffer(8.7,resolution=4) for q in stud_pts])
    flange=flange.buffer(8,resolution=4).buffer(-8,resolution=4).simplify(.14)
    def plate(offset,depth,mat='cast'):
        add(mat,framed(extrude(flange,depth),c+v*offset,side,up))
    plate(1,6.6)
    add('cast',lathe(c,v,[(28,2),(30,4),(30,8),(32,13),(32,15)],32))
    plate(11.9,5.4)
    plate(14.86,1.2,'iron')
    plate(17.2,4.4,'alloy')
    add('cast',lathe(c,v,[(32,19),(31,22),(30.4,27),(32.4,29),(34.7,31),(35.2,34)],34))
    add('zinc',lathe(c,v,[(35.,33.6),(35.9,34.8),(36.,35.6),(35.5,36.1)],36))
    add('rubber',cylinder(c+v*35.8,c+v*37.,34.,32))
    for i,(y,z) in enumerate(stud_pts):
        q=c+y*side+z*up
        add('cast',cylinder(q+3*v,q+20*v,7.15,16))
        bolt(g,key,q+v*19.86,v,5.25,'zinc')
        if i%2==0:add('steel',cylinder(q+v*25.8,q+v*29.,3.1,10))
    for a in range(6):
        d=side*np.cos(a*math.tau/6)+up*np.sin(a*math.tau/6)
        add('cast',cylinder(c+d*31+17*v,c+d*30+31*v,2.35,10))
    _filter_can(g,c,v)
    # The regulator points downward toward a banjo fitting on the exhaust side.
    valve=np.array([-916.,-221.,417.])
    add('cast',lathe(valve,-Z,[(14,-26),(14,-13),(13,-5),(12,4),
                    (11,14),(12,15),(12,20),(11,21)],24))
    add('zinc',cylinder(valve-Z*19,valve-Z*25.2,10.,6))
    add('cast',cylinder(valve-X*5,valve+X*11,11.1,22))
    add('steel',lathe(valve,X,[(9,9),(11,11),(11,18),(9,20)],22))
    bolt(g,key,valve+X*19.4,X,7.4,'zinc')
    add('alloy',tube([(-901,-221,417),(-901,-233,417),(-900,-244,413),
                     (-895,-247,406),(-880,-247,397),(-874,-247,390),
                     (-872,-247,373)],5.55,14,5))
    add('steel',lathe((-872,-247,378),-Z,[(5.5,-4),(6.,-1),(6.3,1),(5.5,2),(5.45,7)],16))
    # The silver sump union is separate from the supply pipe. The return
    # crosses underneath the filter, leaving the pan lip and fasteners exposed.
    bottom=np.array([-948.,-178.,309.])
    add('panBlack',lathe(bottom,X,[(14.,-5),(15.,-2),(14.,1),(10,4)],20))
    add('alloy',lathe(bottom,X,[(9.,2),(11.,4),(11.,11),(10.4,14),(9.,15)],22))
    bolt(g,key,bottom+X*14.5,X,7.25,'steel')
    add('alloy',tube([bottom+10*X,(-937,-188,308),(-934,-195,307),
                      (-925,-199,304),(-905,-207,299)],6.55,15,5))
    add('steel',lathe((-914,-203,301),unit([1.,-.39,-.24]),
                    [(6.6,-5),(7.4,-3),(7.4,0),(6.65,1),(6.55,11)],16))
    # Bored ends on the two barbed hard-line stubs. The oil hoses cover
    # both lips in the installed view.
    for q,d,r in [(np.array([-872.,-247.,371.]),-Z,5.45),
                  (np.array([-905.,-207.,299.]),unit([1.,-.39,-.24]),6.55)]:
        add('steel',lathe(q,d,[(r,-.86),(r+.25,1.9),(r-.14,2.8),
                      (r-1.4,2.8),(r-1.74,2.4),(r-1.74,-.86),(r,-.86)],18))
        add('iron',cylinder(q-.45*d,q+.65*d,r-1.65,14))
    dipstick(g)


def dipstick(g):
    key=FILTER
    add=lambda mat,m:g.part(key,mat,m)
    # Oil-pump guide, retaining ear and folded yellow strip of the engine
    # dipstick. The wing on the blower is a separate fluid-level indicator.
    a=np.array([-1178.,-409.,640.])
    start=np.array([-1079.,-378.,367.])
    d=unit([-.43,-.11,.9])
    add('cast',lathe(start,d,[(8.4,-8),(9.3,3),(8.6,8),(7.5,11),(7.5,18)],18))
    add('iron',lathe(start,d,[(6.7,15),(7,18),(6.,21),(5.6,26)],16))
    add('iron',tube([start+d*15,(-1094,-382,399),(-1116,-380,438),
                      (-1137,-382,484),(-1159,-388,540),(-1172,-404,587),a],4.6,14,6))
    u=unit([-.24,-.11,1.])
    add('zinc',lathe(a,u,[(4.7,-23),(5.1,-19),(5.2,-6),(6.4,-2),(6.1,0)],18))
    add('iron',lathe(a,u,[(5.9,-2),(6.6,-1),(6.1,1.1),(5.7,1.3)],18))
    add('yellow',lathe(a,u,[(4.6,-1.6),(5.2,.9),(5.2,3.9),(3.1,5),(2.8,7.5)],18))
    across=unit(np.cross(u,[-1.,-.34,-.1]))
    normal=unit(np.cross(across,u))
    t=np.linspace(-math.pi*.88, math.pi*.88,42)
    ctr=a+u*19.15
    trace=[a+u*3.0-across*.92,a+u*6.4-across*1.35]
    trace.extend(ctr+across*np.sin(angle)*9.4+u*np.cos(angle)*9.4 for angle in t)
    trace.extend([a+u*6.4+across*1.35,a+u*3+across*.92])
    sections=[]
    for p,t in zip(trace,np.gradient(trace,axis=0)):
        v=unit(np.cross(normal,t))
        sections.append([p+normal*w+v*r for w,r in [(-2.2,-.68),(-2.8,-.4),(-2.8,.4),
                        (-2.2,.68),(2.2,.68),(2.8,.4),(2.8,-.4),(2.2,-.68)]])
    add('yellow',loft(sections))
    p=np.array([-1159.,-388.,540.])
    v=unit([-.34,-.17,.92])
    add('zinc',lathe(p,v,[(4.3,-4),(5.6,-4),(5.6,4),(4.3,4),(4.3,-4)],16))
    # A bent sheet ear seats on the outermost threaded water-pump boss.
    lug=LineString([(-1154,540),(-1145,541),(-1134,542)]).buffer(4.5,resolution=4)
    add('zinc',framed(extrude(lug,2.4),(0,-387.9,0),X,Z))
    add('cast',cylinder((-1134,-387.2,542),(-1134,-360,542),7.4,16))
    bolt(g,key,(-1134,-388.9,542),-Y,4.9)
    add('cast',cylinder((-1134,-361.,542),(-1101,-361.,542),7.9,18))


def oil_cooler(g):
    """LU-13 and LU-15. An oil jacket surrounds the coolant pipe at the tunnel."""
    key='MR2_Eng_4AGZE_OilCooler'
    add=lambda mat,m:g.part(key,mat,m)
    fixed='Pivot_Drivetrain_Chassis'
    crank=lambda mat,m:g.part(key+'Jacket',mat,m,fixed)
    # The shielded line and its clamp are the gold corrugation at the top
    # of 49633 image 166. Its exact route under the forward guard is inferred.
    P=(-716.,-126.,227.)
    R=(-716.,-78.,225.)
    paths=[
      [(-872,-247,379),(-872,-247,360),(-865,-249,340),(-850,-249,317),
       (-832,-248,294),(-806,-234,266),(-784,-208,246),(-774,-183,237),
       (-767,-153,231),(-753,-132,228),(-739,-126,227),P],
      [(-912,-204,301),(-893,-213,295),(-869,-219,281),(-845,-218,260),
       (-824,-208,242),(-808,-193,231),(-799,-155,222),(-793,-119,220),
       (-782,-92,222),(-764,-80,225),(-737,-78,225),R]]
    for i,path in enumerate(paths):
        add('rubber',tube(path,8.35,14,4))
        v=unit(np.subtract(path[1],path[0]))
        p=np.array(path[0])
        clip(g,key,p+v*7,v,8.5,X,w=6.9)
        if i:
            shield=[p+v*13]+path[1:6]
            add('coolerWrap',tube(shield,10.05,16,9,ribs=28))
            add('band',lathe(shield[-1],unit(np.subtract(path[5],path[4])),
                  [(9.6,-2),(10.5,-1),(10.5,2),(9.3,3),(8.2,3),(8.2,-2),(9.6,-2)],20))
        end=np.array(path[-1])
        clip(g,key,end-X*15,X,8.5,Y,w=6.9)
        g.part(key+'Grommet','rubber',lathe(end,-X,[(7.9,-1.8),(13.7,-1.8),(14.6,1.),
                         (14.6,3.8),(12.3,5.1),(8.6,5.8),(7.9,5.8),(7.9,-1.8)],22),BODY)
    # The two collars sit over the existing passenger-side pipe between the
    # rear upturn and engine-bay crossover. The sleeve follows that bend.
    center=np.array([-645.,-66.,258.])
    axis=unit([-.209,1.,.207])
    crank('cast',lathe(center,axis,[(14.8,-84),(17.,-84),(17.2,-81),
            (17.2,-77),(18.2,-73),(21.2,-67),(22,-61),(22,61),(21.2,67),
            (18.2,73),(17.2,77),(17.2,81),(17,84),(14.8,84),
            (15.9,70),(16.4,64),(16.4,-64),(15.9,-70),(14.8,-84)],32))
    for sign in (-1,1):
        p=center+axis*60*sign
        crank('band',lathe(p,axis,[(21.6,-3.3),(22.8,-3.3),(22.8,3.3),
                              (21.6,3.3),(21.6,-3.3)],28))
        b=center+axis*82*sign
        crank('rubber',lathe(b,axis*sign,[(13.5,-5),(17.6,-5),(18.2,-4),
                            (18.2,9),(16.7,11),(13.5,11),(13.5,-5)],22))
    for path,q in [(paths[0],center-axis*45),(paths[1],center-axis*11)]:
        p=np.array(path[-1])
        n=unit([-.9,-.08,-.42])
        tip=q+n*31.8
        crank('cast',lathe(q,n,[(9.,17),(10.,20),(9.8,23.),(7.,26.),(7.,33.)],18))
        crank('zinc',cylinder(q+n*26,tip,8.75,6))
        crank('steel',tube([p-X*9,p+X*11,tip+n*11,tip],5.8,12,4))


def build(g):
    coatings(g)
    g.material('blockIron','#525554',.43,.57)
    g.material('blockRim','#65635e',.67,.43)
    g.material('headCast','#999a97',.67,.51)
    g.material('panBlack','#34363a',.36,.29)
    g.material('filter','#e2e4de',.27,.39)
    crankcase(g)
    head(g)
    pan(g)
    lubrication(g)
    g.material('coolerWrap','#b39561',.45,.49)
    oil_cooler(g)
