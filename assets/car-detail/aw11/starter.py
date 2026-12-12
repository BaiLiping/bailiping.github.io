"""Intake-side reduction starter and feed at the E51 mating plane.

The axial and end views of Denso 280-0115, catalogue p. 567, and Toyota
ST-3/ST-4 establish the offset armature, vented mounting face and two
external connections. The donor AW11 IMG_6629 shows the motor below the
switch with the white identification strip facing the luggage compartment.
The hidden bolt seats, cable bends and gear profile are visual estimates.
"""
from shapely.geometry import Point, LineString
from shapely.ops import unary_union
from loom_parts import *
from fittings import bolt
import markings

P=np.array([-1154.,0.,488.])
K=H+'Starter'
ARM=P-X*2.7-Z*51.5

# The installed position in Toyota ST-3 puts the longer fixing ear below
# the drive. The two holes on the gearbox casting use these same axes.
MOUNT_EYES = (P-X*24.4-Z*44.2, P-X*1.6+Z*43.8)


def drive(g):
    def add(mat,mesh):g.part(K,mat,mesh)
    def plate(poly,back,front):
        return framed(extrude(poly,front-back),P+Y*(front+back)*.5,X,-Z)
    # Both ears are integral to the die casting. The set-back web between
    # a bore and the large centre ring gives a triangular pocket at each ear.
    face=Point(0.,0.).buffer(34.85,resolution=24)
    recess=Point(0.,0.).buffer(31.3,resolution=24)
    eyes=[Point(p[0]-P[0],P[2]-p[2]) for p in MOUNT_EYES]
    union=unary_union([face]+[p.buffer(9.7,resolution=7) for p in eyes]).convex_hull
    pocket=union.buffer(-3.,resolution=5).difference(face.buffer(-1.5))
    for eye in eyes:pocket=pocket.difference(eye.buffer(7.7,resolution=6))
    pocket=pocket.buffer(-1.,resolution=4).buffer(1.,resolution=4)
    bores=unary_union([p.buffer(4.9,resolution=6) for p in eyes])
    add('alStar',plate(union.difference(bores),4.0,9.3))
    ribs=union.difference(bores).difference(pocket).difference(recess)
    add('alStar',plate(ribs,9.,15.4))
    for pt in eyes:
        c=P+X*pt.x-Z*pt.y
        add('alloy',lathe(c,Y,[(7.9,15.2),(7.7,15.7),(4.9,15.7),(4.9,15.2),(7.9,15.2)],24))
    # Concentric lip, annular boss and seven well-separated radial ribs.
    add('alStar',lathe(P,Y,[(32.5,8.5),(35.,9.2),(35.2,15.5),(34.6,18.1),
                     (32.6,18.1),(32.2,17.7),(31.1,14.4),(30.4,8.5),(32.5,8.5)],56))
    add('alStar',lathe(P,Y,[(11.,9),(20.3,9),(17.6,16.3),(16.9,18.5),(14.6,18.5),
                            (14.2,17.8),(13.75,9.6),(11.,9)],46))
    for j in range(7):
        a=(j+.29)*math.tau/7
        r=X*math.cos(a)+Z*math.sin(a)
        t=np.cross(Y,r)
        add('alStar',loft([np.array([P+r*rad+t*side+y*Y for side,y in
                           ((-1.6,8.7),(1.6,8.7),(.78,h),(-.78,h))])
                           for rad,h in [(16.,17.),(26.,15.7),(32.8,14.7)]]))
    for h in (-1,1):
        p=P+X*26.2*h+Z*2.1*h
        add('alStar',cylinder(p+Y*8,p+Y*16,6.6,18))
        add('iron',cylinder(p+Y*16,p+Y*16.5,4.7,20))
        add('steel',cylinder(p+Y*16.3,p+Y*17.65,4.2,16))
        add('black',box(p+Y*17.63,(6.4,.28,.8)))
    add('iron',lathe(P,Y,[(11.9,9),(13.9,12),(13.75,18.5),(12.3,20),(9.1,20),(8.7,30)],48))
    add('graphite',lathe(P,Y,[(14.1,15),(14.8,17),(14.2,18.5),(12.45,18.5),(12.45,15),(14.1,15)],40))
    # The stationary pinion sits just inside the flywheel envelope.
    step=math.tau/9
    shape=[(r*math.cos(step*(j+s)),r*math.sin(step*(j+s)))
           for j in range(9) for s,r in ((-.48,9.3),(-.34,9.3),(-.28,9.76),(-.225,11.93),
                                          (-.135,13.8),(.135,13.8),(.225,11.93),(.28,9.76),(.34,9.3))]
    rings=[[P+Y*y+(X*x+Z*z)*f for x,z in shape] for y,f in
           [(19.4,.943),(20.2,1.),(30.65,1.),(31.65,.91)]]
    add('starterPinion',loft(rings))
    add('steel',lathe(P,Y,[(8.4,31.2),(9.5,31.8),(9.3,32.6),(8.6,32.9),(8.6,35.9),
                             (8.05,36.7),(6.1,36.7),(5.85,36.1),(2.8,36.1),(2.5,35.6)],36))
    add('iron',cylinder(P+Y*35.4,P+Y*36.2,2.4,18))


def motor(g):
    def add(mat,m):g.part(K,mat,m)
    # Switch barrel, retaining plate, cast gear housing and offset motor.
    add('starterZn',lathe(P,Y,[(19,-99),(25,-97),(26.5,-95.5),(26.5,-34),
                                (26.9,-30),(26.2,-28),(24,-25)],40))
    add('terminal',lathe(P,Y,[(14,-103),(20,-103),(24,-100),(25,-97),(25,-96)],30))
    add('alStar',lathe(P,Y,[(27.5,-32),(28,-30),(28,-19),(29,-12),(33,0),(34.2,5)],44))
    add('alloy',ring(P-Y*30,Y,27.7,.58,36,6))
    add('alStar',framed(box((0,0,0),(45,60,21),8,3),P-Z*26-Y*21,X,Z))
    add('alStar',lathe(ARM,Y,[(24,-38.5),(25.5,-36.4),(25.5,-28),(25.9,-26),
                         (24.3,-13),(22.5,-9),(17,-8.2),(16.6,-5.7)],36))
    # Twin cast stays on either side of the intermediate bearing.
    for sign in (-1,1):
        side=sign*X
        add('alStar',loft([np.array([P+Z*z+side*x+y*Y for x,y in
                 ((span-4,-23),(span+1,-23),(span+1,fore),(span-4,fore))])
                 for z,span,fore in ((-59,20,-10.6),(-39,24,-6),(-22,25.9,3),(-7,26,4.6))]))
        q=P+side*25-Z*10
        add('alStar',cylinder(q-Y*32,q+Y*5,4.3,14))
    add('alStar',lathe(ARM,Y,[(17.,-11),(15,-5),(11,-1.7),(10,.6)],26))
    add('alloy',lathe(ARM,Y,[(9,.5),(8.7,1.1),(7.6,1.2),(7.6,1.4)],26))
    add('iron',lathe(ARM,Y,[(23.4,-95),(25.,-93),(25.3,-91),(25.3,-39.8),(24.8,-38),(23.4,-37)],48))
    for off in (-93.5,-38.45):
        add('graphite',ring(ARM+Y*off,Y,24.5,.9,36,6))
    add('alStar',lathe(ARM,Y,[(11.,-114.),(18.,-112.),(22.,-108.),(24.,-103),
                               (24.8,-99),(25.,-94.4),(24.3,-93.)],36))
    add('alStar',lathe(ARM,-Y,[(9,113),(9.2,114),(8.4,117.6),(6.5,118)],24))
    for a in range(6):
        out=X*math.cos(a*math.tau/6)+Z*math.sin(a*math.tau/6)
        c=ARM+out*16.8-Y*111
        add('alStar',framed(box((0,0,0),(5.1,12.,5.8),1.2,2),c,np.cross(out,Y),out))
    for h in (-1,1):
        q=ARM+unit(np.array([1.,0.,.39]))*h*27.
        add('alStar',cylinder(q-Y*107,q-Y*92,4.3,16))
        add('alStar',cylinder(q-Y*46,q-Y*21,4.8,16))
        add('zinc',cylinder(q-Y*108,q-Y*23,2.25,12))
        bolt(g,K,q-Y*106,-Y,4.5)
    # Subtle curved motor-end label. No guessed part or serial number.
    from PIL import Image,ImageDraw
    art=Image.new('RGB',(480,228),'#ddd9cb')
    draw=ImageDraw.Draw(art)
    draw.rectangle((7,7,473,221),outline='#757570',width=4)
    draw.text((21,35),'12 V',font=markings.typeface(36),fill='#383837',anchor='lm')
    draw.text((445,36),'1.4 kW',font=markings.typeface(36),fill='#454542',anchor='rm')
    markings.fine_print(draw,'#767770',22,81,431,3,22)
    rng=np.random.default_rng(108)
    for x in range(24,449,7):
        draw.rectangle((x,160,x+rng.integers(1,5),202),fill='#434540')
    coords=[]
    for t in np.linspace(-.40,.40,19):
        coords.extend([ARM-Y*y+25.46*(-X*math.cos(t)-Z*math.sin(t)) for y in (47.,84.)])
    a=np.arange(0,36,2)
    indices=np.vstack((np.c_[a,a+2,a+1],np.c_[a+1,a+2,a+3]))
    mesh=trimesh.Trimesh(coords,indices,process=False)
    if np.mean(mesh.face_normals[:,0])>0:mesh.invert()
    g.print_surface(K+'Label',art,mesh,[(u,v) for v in np.linspace(0,1,19) for u in (0.,1.)])


def terminals(g):
    def add(mat,m):g.part(K,mat,m)
    # Short field winding loop on the endplate.
    a=ARM-Z*3-Y*92-X*18
    add('rubber',lathe(a,-X,[(6.3,0),(6.9,7),(6.6,13),(5.8,14)],18))
    # A sweeping bend at the crimp keeps the thick insulation round.
    add('rubber',tube([a-X*10.4,a-X*14.8+Z*.8,a-X*18.6+Z*3.1,
                 a-X*21.35+Z*8.46,a-X*21.7+Z*15.4,a-X*17.82+Z*28.,
                 (-1184.,-87.,476.),(-1182.3,-84.,483.)],4.9,16,5))
    q=P-X*21-Y*84-Z*4
    add('terminal',lathe(q,-X,[(9,-3),(10,1),(10,5),(8.7,8)],24))
    bolt(g,K,q-X*7,-X,r=5.5,material='copper')
    # Feed stud, nut, crimp lug and boot. Its small neighbour is separate.
    v=unit([.78,0,.625])
    q=P+v*21-Y*76
    add('terminal',lathe(q,v,[(9.5,-1),(10.1,1),(10.3,6.6),(9.3,7.8)],22))
    add('copper',lathe(q,v,[(7.9,7.1),(8.8,8.7),(8.6,10.6),(6.,11.1)],24))
    add('copper',cylinder(q+v*10,q+v*19.7,4.1,18))
    add('zinc',cylinder(q+v*10.6,q+v*16,7.4,6))
    q=P+X*21-Y*81-Z*9.5
    add('terminal',box(q,(15.,22.,14.),2.3,2))
    add('black',box(q-Y*7,(15.8,10.,15.),1.8,1))
    add('copper',box(q-Y*11,(7.,7.,1.4)))
    key=H+'PowerFeed'
    end=plug(g,key,q-Y*10,-Y,Z,12.5,11,11,mat='terminal')
    cores(g,key,[end,(-1133,-107,479),(-1130,-108,493),(-1129,-104,510)],X,('wireOchre',),r=2.)
    conduit(g,key,[(-1129,-104,510),(-1131,-101,524),(-1135,-92,534),
                    (-1143,-82,539),(-1150,-79,540)],3.3,mat='rubber')
    q=P+v*21-Y*76
    g.part(key,'rubber',lathe(q,v,[(9.,7.),(10.3,9.),(10.5,18),(9.8,21),(8.5,22.)],24))
    path=[(-1111,194,595),(-1108,159,596),(-1114,107,582),(-1141,77,573),
          (-1156,69,564),(-1176,42,548),(-1191,9,533),(-1194,-29,529),
          (-1189,-63,533),(-1174,-76,540),(-1149,-79,540),(-1131,-77,532),
          (-1125,-76,518),tuple(q+v*15)]
    conduit(g,key,path,7.4,tape=15.,n=14)
    tie(g,key,path[-4],unit([1.,0.,-.25]),7.5,Z)


def build(g):
    g.material('graphite','#383537',.27,.68)
    g.material('alStar','#949490',.72,.51)
    g.material('starterZn','#afa984',.73,.4)
    g.material('starterPinion','#5c5952',.84,.39)
    drive(g)
    motor(g)
    terminals(g)
