"""Early bigport AFM, throttle linkage and return from the AW11 intercooler.

Follow BaT 31 frames 190, 191 and 194 and the unobstructed view in BaT 60
frame 120. Ends beneath the intercooler and firewall are interpreted using the
detached IMS engine (views 8 to 10) and the FI schematic in the 1988 manual.
"""
from shapes import *
from fittings import coatings, bolt, worm, coupling, clip, spring
from foundry import Foundry
from shapely.geometry import Polygon, Point, LineString

FRESH = 'MR2_Eng_Intake_AirMeter'
CAST = 'MR2_Eng_Intake_ThrottleElbow'
THROTTLE = 'MR2_Eng_Intake_ThrottleBody'
LINK = 'MR2_Eng_ThrottleCable_Linkage'
ACT = 'MR2_Eng_ThrottleCable_Actuator'
SHEATHS = 'MR2_Eng_ThrottleCable_Sheaths'
VAC = 'MR2_Eng_Vacuum_'
IN = 'MR2_Eng_IntakePlenum_'
RAIL = IN + 'FuelRail'
PORT_CENTERS = (-293.,-218.,-118.,-43.)


def inlet(g):
    key=FRESH
    # Fresh air enters from below the intercooler. The corrugated section
    # joins the vane meter at the change in angle behind the gearbox.
    p=np.array([-1262.,-43.,702.])
    v=unit([.31425,1,-.11212])
    path,tangent,dist=sample_path([(-1205,114,582),(-1206.4,73.63,581.97),(-1210.86,50.06,594.24),
                          (-1216.65,39.28,617.83),(-1222.77,38.89,647.85),
                          (-1232.51,30.04,678.23),(-1242.19,12.8,694.11),
                          tuple(p+v*48),tuple(p+v*39),tuple(p+v*27),tuple(p+v*15)],8)
    taper=np.interp(dist[-1]-dist,[0,3,21,24,27,42],[26.,27.5,27.5,29.3,30.85,31.4])
    g.part(key,'rubber',pipe(path,tangent,taper,36))
    g.part(key,'hRubber',lathe((-1205,112,582),Y,
           [(30,-54),(35,-52)]+[(r,-51+6*j+off) for j in range(8)
             for r,off in [(35,0),(32,1),(32,2),(36,3.8),(36,5)]]+[(34,-2),(34,11)],32))
    worm(g,key,(-1205,116,582),Y,34,-X)
    g.part(key,'cast',box((-1206,190,576),(93,132,95),9))
    g.part(key,'iron',lathe((-1205,144,582),Y,[(35,-35),(35,-22),(39,-19),(41,18)],32))
    for y in (135,236):
        g.part(key,'cast',box((-1206,y,583),(106,12,100),4,2))
        for x in (-1249,-1163):
            bolt(g,key,(x,y,631),Z)
    g.part(key,'plastic',box((-1206,190,630),(101,109,18),7,3))
    g.part(key,'iron',box((-1206,190,639),(84,102,3),1.2,2))
    g.part(key,'black',box((-1151,194,595),(29,64,28),3,2))
    # The rear bulkhead connection is occluded on the car.
    g.part(key,'rubber',tube([(-1205,235,579),(-1207,283,579),(-1222,318,573),
                           (-1260,328,566),(-1314,330,561),(-1355,331,560)],35,28,5))
    worm(g,key,(-1206,266,579),Y,35,X)
    g.part(key,'rubber',lathe((-1340,331,560),-X,[(35,-30),(36,0),(44,2),(47,7),(47,13),(43,17)],36))
    # Negative-pressure snorkel with the distinctive pale die-cast elbow
    # discernible beneath the black charge return.
    c=Foundry((-1309,-215,642),(-1186,-21,752),1.36)
    c.line((-1244,-165,654),(-1244,-165,677),32,31.4)
    path=[(-1244,-165,678),(-1244,-163,683),(-1247,-155,694),
          (-1253,-141,700),(-1260,-123,702)]
    for a,b in zip(path,path[1:]): c.line(a,b,31.4,rounded=True)
    c.line((-1260,-123,702),(-1263.4,-81,703.3),31.4,31.45,blend=1,rounded=True)
    c.line((-1263.4,-81,703.3),p-v*14,31.45,31.6,rounded=True,blend=1)
    c.line(p-v*15,p+v*2,31.5,31.7,blend=1)
    # Square the cut at the bead and preserve the bend on the inlet side.
    c.cut(1.65-sum((q-q0)*u for q,q0,u in zip(c.pos,p,v)))
    c.line((-1244,-152,696),(-1197,-152,704),10,8.2,blend=8)
    c.line((-1244,-148,686),(-1290,-148,693),9,7.2,blend=6)
    c.line((-1244,-149,710),(-1244,-160,738),7.3,6.6,blend=5)
    # A machined throat follows the first bend into the casting. Give the
    # wall a return edge so it stays visible with the AFM hose removed.
    c.line((-1260,-115,702),(-1263.2,-79,703.25),24.,25.4,cut=True,rounded=True)
    c.line((-1263.2,-79,703.25),p-v*14,25.4,25.6,cut=True,rounded=True)
    c.line(p-v*15,p+v*14,25.6,26.5,cut=True)
    g.part(CAST,'alCasting',c.cast(8600,1.65))
    # A thin casting seam, core circles, bead, and broad reinforced inlet lip.
    g.part(CAST,'alCasting',tube([(-1264,-50,734.2),(-1264,-79,734.55),(-1262,-104,733.3),
                 (-1252,-144,731.4),(-1244,-170,719.4),(-1244,-191,695)],.62,8,7))
    for a in [(-1263.8,-74,734.5),(-1259.,-123.,733.2)]:
        g.part(CAST,'cast',ring(a,Z,2.4,.31,16,5))
    g.part(CAST,'cast',lathe(p,v,[(31.7,-11),(32.4,-9),(33,-6),(33,-5),
                   (31,-4),(30,12.8),(29.5,14),(26.5,14),(25.7,13.3),(25.7,-11),(31.7,-11)],56))
    boot='MR2_Eng_Intake_Boot'
    g.part(boot,'coupler',lathe(p,v,[(31,-5),(34,-4.5),(35,-3),(35,14),
                   (35.8,20),(35.5,26),(33.5,30),(32,33),(31.3,38.5),(30.8,39),
                   (28.4,39),(27.5,38),(27.5,14.4),(29.7,13.6),(30.6,-4.2),(31,-5)],56))
    worm(g,boot,p+v*7,v,35,unit([.56,0,.84]))
    # Real connection to the breather spigot in the intake-side cam cover.
    g.part(VAC+'CamBreather','zinc',tube([(-1208,-152,702),(-1190,-152,706),(-1184,-155,712),
                              (-1178,-168,720),(-1172,-177,725),(-1150,-185,726)],6.35,22,6))
    g.part(VAC+'CamBreather','hose',tube([(-1181,-161,716),(-1174,-178,725),
                                      (-1159,-184,726),(-1145,-185,726),(-1128,-185,726)],9.45,22,6))
    g.part(VAC+'CamBreather','rubber',cylinder((-1134,-185,726),(-1129,-185,726),11.,28))
    # Two small-bore negative pressure takeoffs.
    for a,d in [((-1244,-158,733),unit([0,-1.,.66])),((-1283,-148,692),unit([-1.,0,.18]))]:
        g.part(CAST,'zinc',lathe(a,d,[(5.6,-4),(6.,5),(4.,6),(4.,18)],16))
        g.part(CAST,'zinc',cylinder(a+d*2,a+d*7,6.6,6))
        clip(g,CAST,np.array(a)+d*14,d,5.2,Y if abs(d@Y)<.7 else X,w=3.5)
    g.part(VAC+'IdleUp','hose',tube([(-1244,-166,738),(-1244,-192,744),(-1246,-212,740),
                   (-1251,-225,715),(-1243,-228,690),(-1212,-221,652),(-1197,-215,630)],5.25,14,6))
    g.part(VAC+'Bypass','hose',tube([(-1292,-148,694),(-1325,-148,701),(-1334,-144,696),
                   (-1338,-113,677),(-1337,-78,634),(-1323,-78,602),(-1276,-101,597),
                   (-1253,-136,613)],5.05,14,7))


def throttle(g):
    # Machined flange outlines. Unit centre is shared with the SC12 port casting.
    p=np.array([-1244.,-165.,592.])
    key=THROTTLE
    def add(mat,m): return g.part(key,mat,m)
    for h in (0,59):
        add('iron',box(p+Z*(h-.2),(68.4,58.4,2.6),1.2,2))
        add('cast',box(p+Z*(h+4),(69.4,60,8.2),3.7,3))
        for a,b in [(27,22),(27,-22),(-27,-22),(-27,22)]:
            q = p+Z*(h+7.7)+a*X+b*Y
            add('cast',cylinder(q-Z*7,q+Z*2,8.2,22))
            bolt(g,key,q+Z*1.6,Z,5.1)
    add('cast',lathe(p,Z,[(30,6),(27.5,12),(27.5,19),(30,23),(30,40),(27.5,44),
                                (27.5,51),(31,58),(31,60)],36))
    a=p+Z*32
    add('alCasting',lathe(a,Y,[(11,-40),(12,-38),(13,-26),(16,-19),(16,19),
                                 (13,24),(12,38),(11,43)],28))
    add('alCasting',box(p-X*25+Z*29,(39,39,44),7.1))
    add('black',box(p-X*45+Z*33,(14,40,44),4.,2))
    add('alCasting',cylinder(a-X*40,a-X*57,12.5,24))
    # Two differently keyed plugs at throttle sensor and idle-up valve.
    add('seaGlass',box(a-X*54-Z*2,(18.,37.,36.),5.6))
    add('seaGlass',box(a-X*54+Y*12-Z*1,(27.,15.,42.),3.8))
    add('seaGlass',box(a-X*54-Y*14-Z*2,(23.,17.,32.),3))
    add('plastic',box(a-X*54-Y*24-Z*2,(19.,5.,29.),2.))
    add('plastic',box(a-Y*42+X*3,(36,19,30),6))
    add('iron',box(a-Y*36+X*3,(45,6,36),2.3))
    for s in (-1,1):
        bolt(g,key,a-Y*39+X*(3+16*s)+Z*11*s,-Y,r=4.)
    # Lever and dual return spring on the flywheel side.
    add('zinc',cylinder(a+Y*28,a+Y*78,5,18))
    add('zinc',cylinder(a+Y*42,a+Y*45,15,28))
    spring(g,key,a+Y*46,a+Y*65,11.8,1.33,6.4)
    add('iron',cylinder(a+Y*66,a+Y*69,16.5))
    bolt(g,key,a+Y*70,Y,6)
    # An extended shaft takes the crank out from behind the charge neck.
    add('zinc',cylinder(a+Y*68,a+Y*144,5.1,21))
    add('iron',lathe(a,Y,[(7.2,76),(7.7,78),(7.7,121),(7.2,124)],21))
    add('zinc',cylinder(a+Y*123,a+Y*128,11.4,22))
    add('zinc',framed(extrude(LineString([(0,0),(18,28)]).buffer(6.7,resolution=6),3.8),a+Y*129,X,Z))
    add('steel',cylinder(a+18*X+Z*28+Y*124,a+18*X+Z*28+Y*140,4.9,16))
    bolt(g,key,a+131*Y,Y,5.5)


def linkage(g):
    key=LINK
    def add(mat,m): return g.part(key,mat,m)
    # Ribbed throttle-cable bridge on the two cam-cover feet. The second rib
    # follows the asymmetric relief needed for the fourth spark plug.
    footprint=[(-948,-43),(-979,-43),(-995,-14),(-1040,-14),(-1063,-43),(-1128,-43),
               (-1147,-9),(-1147,15),(-1136,19),(-1079,19),(-1054,10),(-988,10),
               (-971,19),(-948,19)]
    face=Polygon(footprint).buffer(4,resolution=6).buffer(-8,resolution=6).buffer(5,resolution=6)
    add('alCasting',extrude(face,5.6).apply_translation([0,0,749.8]))
    for y in (4,-8):
        add('alCasting',box((-1035,y,754),(172,3.8,8.5),1.6,2))
    for x in (-968,-1090):
        for y in (-29,9):
            add('cast',cylinder((x,y,744),(x,y,754),10.,22))
            bolt(g,key,(x,y,754),Z,r=6.3,material='steel')
    # The cable pivots about Y, with a boss on each cheek of the bracket.
    p=np.array([-1112.,-17.,757.])
    profile=[(-1088,752),(-1115,764),(-1132,761),(-1148,735),
             (-1185,676),(-1194,657),(-1190,645),(-1176,645),(-1176,662),
             (-1144,711),(-1132,746),(-1129,748),(-1088,748)]
    for y in (-15,6):
        cheek=framed(extrude(Polygon(profile).buffer(1.3,resolution=4),3.7),(0,y,0),X,Z)
        # Jog the lower cheek inboard of the fuel rail end plug.
        cheek.vertices[:,1]+=np.clip((734.-cheek.vertices[:,2])/38.,0.,1.)*(14 if y<0 else 6)
        add('zinc',cheek)
        add('zinc',cylinder((-1112,y+2,757),(-1112,y-2,757),10.4,22))
        add('iron',cylinder((-1112,y+3,757),(-1112,y-3,757),7.,22))
    # Return quadrant includes its spacer tube, paired washers and rolled stop.
    add('cadmium',cylinder(p-Y*26,p+Y*32,6.1))
    add('zinc',lathe(p,Y,[(7,-24),(7.7,-22),(10,-20),(10,-15),(6.1,-13),(6.1,14),
                           (10,15),(10.2,17),(6.8,18),(6.8,25),(8,25),(8,28)],28))
    bolt(g,key,p+29*Y,Y,r=5.)
    bolt(g,key,p-24*Y,-Y,r=5.)
    spring(g,key,p-Y*12,p+Y*4,9.3,1.05,7.,'cadmium')
    add('zinc',framed(extrude(Polygon([(-1106,753),(-1117,762),(-1133,758),
                  (-1144,738),(-1154,730),(-1150,720),(-1136,721),(-1133,748),(-1112,749)])
                  .buffer(1.25,resolution=5),5.),(0,-29,0),X,Z))
    add('zinc',box((-1139,-15,733),(11,34,11),1.6))
    add('plastic',box((-1138,-12,739),(11,19,4.4),1.1))
    add('cadmium',framed(box((0,0,0),(23,11,7),1.2),(-1120,-28,765),X,Y))
    bolt(g,key,(-1120,-28,768),Z,r=4.8)
    shaft=np.array([-1148.,-23.,729.])
    add('zinc',cylinder(shaft-Y*12,shaft+Y*23,6,20))
    add('iron',cylinder(shaft-Y*10,shaft-Y*6,7,18))
    add('steel',cylinder(shaft-Y*13,shaft-Y*10,4.5,12))
    # Exposed threaded link and spring to the throttle shaft behind the meter.
    a=shaft+Y*8
    b=np.array([-1226.,-30.,652.])
    v=unit(b-a)
    add('zinc',cylinder(a,b,2.1,14))
    for base,d in ((a,v),(b,-v)):
        add('cadmium',lathe(base,d,[(5.5,-4.),(6.,-2.),(6.,6.),(4.2,9.),(4.2,30.)],16))
        add('cadmium',cylinder(base+28*d,base+32*d,5.6,6))
    add('alCasting',box((-1188,-10,648),(21,54,10),3.4))
    bolt(g,key,(-1186,6,652),Z)
    a=np.array([-1148.,-27.,728.])
    b=np.array([-1195.,-28.,689.])
    u=unit(b-a)
    start,end=spring(g,key,a+10*u,b-11*u,5.1,.84,25.,'cadmium',res=12)
    add('zinc',tube([a,a+Y*3+Z*2,start-u*4,start],.95,9,4))
    add('zinc',tube([end,end+u*5,b,b-Y*3-Z*3],.95,9,4))
    add('zinc',framed(extrude(LineString([(-1189,644),(-1190,678),(-1195,689)]).buffer(5.4),3.),
                         (0,-28,0),X,Z))
    add('steel',cylinder(b-Y*5,b+Y*5,3.2,14))
    # Two cable sheaths approach the bridge over the forward cover.
    for i in [0,1]:
        y=-19.+i*17
        a=np.array([-983.,y,764.])
        add('zinc',lathe(a,X,[(4.,-10),(4.5,-4),(4.5,15),(5.5,16),(5.5,23),(5.,27)],20))
        add('zinc',cylinder(a-X*2,a+X*3,7.4,6))
        add('steel',cylinder(a+X*11,a+X*15,7.4,6))
        add('zinc',box(a+X*7-Z*4,(4.5,16,19),1.7))
        g.part(SHEATHS,'steel',tube([a-6*X,(-1030,y,764),(-1095,y,763),(-1112,y,755)],1.35,9,3))
        g.part(SHEATHS,'rubber',tube([a+X*20,(-929,y,764),(-891,y-5,770),(-856,y-6,778),
                          (-829,-23+i*10,787)],4.85,15,7))
        g.part(SHEATHS,'hRubber',lathe(a,X,[(5.5,17),(5.9,19),(5.9,27),(5.2,31)],18))
    g.part(SHEATHS,'black',box((-831,-18,787),(22,28,12),4,2))
    # Diaphragm and two plated bands on the firewall side.
    key=ACT
    c=np.array([-834.,126.,755.])
    add('black',lathe(c,Y,[(15,-63),(30,-60),(36,-55),(38,-45),(38,42),(35,50),(20,54),(13,56)],40))
    add('cadmium',lathe(c,Y,[(13,-72),(21,-69),(33,-61),(37,-57),(39,-55),(39,-24),(40,-23),
                      (40,-20),(38,-18),(38,-26),(36,-26),(36,-55),(13,-72)],40))
    add('zinc',ring(c-Y*57,Y,37,1.5,32,8))
    add('zinc',cylinder(c+Y*16,c+Y*21,39.2,42))
    add('cadmium',cylinder(c+Y*38,c+Y*43,39.2,42))
    add('black',box(c+X*26-Z*27,(53,54,10),2.2,2))
    add('zinc',box(c+X*37,(9,60,54),2.1,2))
    add('iron',lathe(c,-Y,[(14,64),(14,74),(7,78),(7,92)],22))
    add('rubber',lathe(c,-Y,[(8,85),(9,92),(6,111),(4.5,117)],22))
    add('plastic',tube([(-834,15,755),(-834,4,756),(-836,-13,762),
                        (-838,-23,775),(-834,-23,787)],3.65,14,7))
    add('red',cylinder((-834,5,756),(-835,-1,757),4.05,14))
    add('hose',tube([(-832,-13,787),(-808,5,789),(-772,13,778),(-730,7,760)],4.6,14,5))


def manifold(g):
    key=IN+'CastRunners'
    # Early large-port head, without the NA model's T-VIS divider. The
    # 17177-16012 seal and Jenvey MTY02 drawing establish the four 65 × 30
    # rounded windows and their 75 / 100 / 75 mm centre distances. The
    # casting tapers to the injector centrelines deeper inside the plenum.
    from shapely.ops import unary_union
    c=Foundry((-1228,-370,565),(-1115,29,676),1.43)
    c.box((-1186,-174,612),(57,365,65),21.)
    c.line((-1195,-75,646),(-1189,-75,622),31.4,32.4,blend=11.)
    x,y,z=c.pos
    u=np.clip((-1142.-x)/40.,0.,1.)
    ports=PORT_CENTERS
    slots=[]
    passages=[]
    for cy,axis in zip(ports,[-303.,-213.,-123.,-33.]):
        center=cy+u*(axis-cy)
        # Obround near the gasket, closer to round at the other end.
        wall=np.hypot(np.maximum(0.,np.abs(y-center)-17.5+11.5*u),z-608.-u*5.)
        c.solid(np.maximum(np.maximum(x+1142.,-x-1182.),wall-20.-2.4*u),blend=4.5)
        c.line((-1155,axis,637),(-1142,cy,615),10.2,12.,blend=3)
        passages.append(np.maximum(np.maximum(x+1138.,-x-1183.),wall-15.-2.*u))
        slots.append(LineString([(cy-17.5,608.),(cy+17.5,608.)]).buffer(15.,resolution=12))
    c.box((-1186,-174,612),(45,351,53),17.,cut=True)
    for tunnel in passages:c.cut(tunnel)
    c.line((-1195,-75,639),(-1189,-75,622),22.7,23.7,cut=True)
    g.part(key,'cast',c.cast(14400,1.3))
    # Scalloped flange, nine drilled ears, gasket and sealing beads.
    ears=[(cy,577.) for cy in ports]+[(cy,642.) for cy in (-338,-257,-168,-79,2)]
    flange=unary_union([slot.buffer(5.1,resolution=6) for slot in slots]+[
        LineString([(a,608.),(a,b)]).buffer(8.7,resolution=8) for a,b in ears]+[
        Polygon([(-346,642),(-322,613),(-316,619),(-335,647)]),
        Polygon([(10,642),(-14,613),(-20,619),(-1,647)]),
        LineString([(-258,616),(-78,616)]).buffer(8.4,resolution=6)])
    flange=flange.buffer(8.,resolution=7).buffer(-8.,resolution=7).simplify(.12)
    holes=unary_union([Point(cy,cz).buffer(4.15,resolution=6) for cy,cz in ears])
    voids=unary_union(slots+[holes])
    def face(shape,offset,depth,mat):
        g.part(key,mat,framed(extrude(shape,depth),(offset,0,0),Y,Z))
    face(flange.difference(voids),-1139.1,13.8,'alCasting')
    face(flange.buffer(-.85,resolution=6).difference(voids),-1132.,1.4,'iron')
    for slot in slots:
        face(slot.buffer(1.34,resolution=4).difference(slot),-1131.19,.41,'steel')
    for cy,cz in ears:
        center=np.array([-1146.,cy,cz])
        if cz<600:
            g.part(key,'cast',lathe(center,-X,[(7.9,-1),(7.7,3),(7.,5.2),(4.17,5.2),
                                      (4.17,-1),(7.9,-1)],22))
            bolt(g,key,center-X*5.,-X,5.1)
        else:
            bolt(g,key,center,-X,5.05)
    # Fuel delivery pipe, two rail supports and four individually plugged injectors.
    key=RAIL
    # Relief in the rear wall for the neck. Each boss seats to the
    # uninterrupted bore along the head side of the fuel rail.
    cross=[(-11,-5),(-10,-8),(-7,-11),(7,-11),(10,-8),(11,-5),(11,6),(10,9),(7,11),
           (-7,11),(-10,9),(-11,6)]
    stations=[(-333,1.),(-159,1.),(-125,1.),(-115,.98),(-102,.64),(-90,.39),
              (-62,.39),(-49,.64),(-39,.85),(-30,1.),(-16,1.)]
    walls=[[(-1153+(x-11)*scale,y,660+z) for x,z in cross] for y,scale in stations]
    g.part(key,'alloy',loft(walls))
    g.part(key,'alloy',loft([[(-1153-22*scale+x,y,660.+z) for x,z in
                    [(-1.,-4.),(1.,-4.),(1.,4.),(-1.,4.)]] for y,scale in stations]))
    for y in (-329,-17):
        g.part(key,'zinc',cylinder((-1164,y-8,660),(-1164,y+8,660),12.8,6))
    for y in (-279,-168,-31):
        g.part(key,'alCasting',box((-1166,y,649),(19 if y==-31 else 25,20,43),4.,2))
        bolt(g,key,(-1165,y,670),Z,6.2)
    for y in (-303,-213,-123,-33):
        a=np.array([-1142.,y,613.])
        v=unit([-22,0,47])
        g.part(key,'iron',lathe(a,v,[(11,5),(12,9),(10,13),(7.,15),(8.,30),(10.,33),(11,41)],20))
        g.part(key,'injector',lathe(a,v,[(8,13),(9,15),(9.7,23),(10,26),(10,31)],20))
        # Brick-red opposed connector with two recessed brass posts.
        socket=np.array([-1147.,y,661.])
        g.part(key,'injector',tube([a+v*22,(-1149,y,647),socket],7.9,14,4))
        shell=box(socket,(15,18,18),3.,2)
        bore=box(socket+Z*6,(11.5,14.4,15),2.3,2)
        shell=trimesh.boolean.difference([shell,bore],engine='manifold')
        g.part(key,'injector',shell)
        for side in (-1,1):
            g.part(key,'gold',box(socket+Y*3.1*side+Z*3,(2.3,1.3,10)))
    # Pressure regulator with a pressed lower diaphragm and a bent return tube.
    a=np.array([-1184.,-323.,662.])
    g.part(key,'cast',box(a+X*9-Z*10,(37,27,19),5,2))
    g.part(key,'cadmium',lathe(a,Z,[(9,-28),(10,-14),(13,-9),(14,-3),(17,-1),(17,1),(14,3),
                         (13.7,16),(10,19),(8.,21),(8.,26),(6.,29),(4.3,30),(4.3,39)],26))
    g.part(key,'iron',ring(a+2.*Z,Z,14.9,1.05,24,6))
    g.part(key,'zinc',cylinder(a+Z*23,a+Z*28,9.1,6))
    g.part(key,'zinc',tube([(-1164,-332,660),(-1165,-350,660),(-1178,-355,656),
                 (-1200,-354,647),(-1208,-347,632),(-1208,-337,619)],4.5,14,6))
    g.part(VAC+'Regulator','hose',tube([(-1184,-323,695),(-1184,-323,705),(-1183,-302,712),
                (-1192,-269,701),(-1198,-244,675),(-1196,-241,644)],4.5,15,6))
    g.part(key,'zinc',cylinder((-1196,-241,637),(-1196,-241,655),5.4,16))


def build(g):
    coatings(g)
    g.material("seaGlass","#b6d2c1",.0,.38)
    g.material("hRubber","#24262a",.0,.4)
    g.material("alCasting","#a9abac",.69,.49)
    g.material("cadmium","#bdad7b",.73,.41)
    g.material("injector","#90533c",.09,.46)
    inlet(g)
    throttle(g)
    linkage(g)
    manifold(g)
