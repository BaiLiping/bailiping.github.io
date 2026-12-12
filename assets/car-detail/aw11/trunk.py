"""Right luggage-well power aerial relay and removable-liner wiring.

Reference bat31-161 supplies both plugs, loom curvature and the visible stamped
steel. Four bare part photographs relay-85914-0..3 show the actual casing,
six embossed lines, slide-in mount and keyed socket. The MR2 wiring sheet
establishes nine circuits. Concealed bends and the motor case are inferred. All dimensions below are full-size millimetres.
"""
from PIL import Image
from shapely.geometry import Point, Polygon, box as rectangle

from shapes import (np, trimesh, BODY, X, Y, Z, unit, framed, box, cylinder, ring,
                    lathe, tube, text3d, loft, sample_path, pipe, frames, extrude)


def build(g):
    prefix = "MR2_Trunk_HarnessRelay_"

    def part(group, material, mesh):
        return g.part(prefix + group, material, mesh, pivot=BODY)

    blue = g.material('aerial_resin', '#205889', .06, .33)
    stamp = g.material('aerial_stamp', '#719abb', .21, .29)
    ivory = g.material('aerial_nylon', '#ece1a2', .03, .41)
    sky = g.material('aerial_blue_wire', '#159cde', 0., .42)
    brown = g.material('aerial_brown_wire', '#b96b33', 0., .49)
    pink = g.material('aerial_pink_wire', '#ed867e', 0., .43)
    wrap = g.material('aerial_tape', '#202126', .04, .36)
    jacket = g.material('aerial_jacket', '#35363a', .04, .37)

    def mesh_at(name, material, center, size, r=0, steps=1):
        return part(name, material, box(center, size, r, steps))

    def fitting(center, axis, radius=4.0):
        """Stacked backing washer, zinc-plated hex nut and exposed stud."""
        q = np.array(center)
        part("Hardware", "steel", cylinder(q-.45*axis, q+.8*axis, radius*1.52, 18))
        part("Hardware", "gold", cylinder(q+.7*axis, q+1.4*axis, radius*1.28, 16))
        part("Hardware", "gold", cylinder(q+1.3*axis, q+4.4*axis, radius, 6))
        part("Hardware", "steel", cylinder(q+4.3*axis, q+4.9*axis, radius*.54, 12))

    # The original lining has a flat front flap ending at z=807..812.
    # This return closes the opening from above. Its name keeps it tied to
    # the removable front flap in the viewer. Keep the passive hinge clear.
    flap_rings=[]
    for x, rise, left in [(-1463.5,0,-345),(-1462,2,-345),(-1459,3,-345),
                          (-1435,17,-345),(-1432,19,-347),(-1428,21,-368),
                          (-1424,23,-373),(-1410,27,-374),(-1406,28,-361),
                          (-1396,28,-356),(-1385,28,-356)]:
        def flap_z(y):
            return 807. + (-345-y)*5/159 + rise
        flap_rings.append([(x,left,flap_z(left)),(x,-505,flap_z(-505)),
                           (x,-505,flap_z(-505)-4),(x,left,flap_z(left)-4)])
    flap = trimesh.boolean.difference([loft(flap_rings),
        cylinder((-1403.1,-489.8,792),(-1401.1,-491.5,847),7.2,26)])
    # Match the original 160 mm tile, mean value and fibre contrast.
    grain = np.random.default_rng(161).normal(27,4.1,(128,128))
    g.print_surface("MR2_Trunk_ServiceCarpet_AerialFlap",
                    Image.fromarray(np.rint(grain).astype('uint8')).convert('RGB'),
                    flap, flap.vertices[:,:2]/160., pivot=BODY, roughness=.94)

    # A rounded return slopes from the hinge down to the mounting flange.
    # Curvature across the sheet catches a grazing highlight on the swage.
    bulk = [(-137,798), (-198,802), (-282,814), (-311,818),
            (-323,814), (-329,807), (-337,795), (-350,776),
            (-354,770), (-364,755), (-376,737), (-381,727),
            (-385,714), (-388,703), (-393,694), (-408,678),
            (-416,670), (-423,655), (-426,632), (-428,609)]
    rings = []
    stations = np.unique([*(y for y,_ in bulk), *np.arange(-356,-245,4)])[::-1]
    heights = np.interp(stations, *np.asarray(bulk[::-1]).T)
    for y, high in zip(stations,heights):
        x = -1454.6 + .00022*max(0, y+320)**2
        section = [(-1428,y,high),(-1432,y,high),(-1442,y,high),
                   (-1446,y,high-.48),(x+5,y,high-1.6),(x+1.6,y,high-5),
                   (x,y,high-10),(x-.8,y,high-17),(x-1.5,y,high-31),
                   (x-.7,y,high-43)]
        # A long shallow reinforcing bead fades into the lower face.
        position = np.clip((-252-y)/94,0,1)
        for t in np.linspace(0,1,29):
            z = (high-51)*(1-t) + 488*t
            swell = np.exp(-((z-548-153*position)/19)**2)*np.sin(position*np.pi)
            face = x+.5+t*3.9-4.9*swell-10*max(0,(594-z)/106)**2
            section.append((face,y,z))
        rings.append([*section,(-1428,y,488)])
    panel = loft(rings)
    # Pierce the two alignment holes normal to the sloping flange.
    normal = unit([0,-1.49,1])
    holes = [np.array([-1436.,-329.,807.]),np.array([-1436.,-354.,770.])]
    cuts = [cylinder(q-12*normal,q+4*normal,2.38,20) for q in holes]
    part("Pressing","paint",trimesh.boolean.difference([panel,*cuts]))
    for q in holes:
        part("Pressing","paint",lathe(q,normal,[(2.29,-1.1),(3.43,-1.1),
            (3.38,-.16),(3.18,.15),(2.72,.24),(2.39,.16),(2.29,-.15),(2.29,-1.1)],24))
        part("Hardware","black",cylinder(q-6*normal,q-4.8*normal,2.48,16))

    # Inner wheel housing, scalloped upper landing and folded mounting tab.
    mesh_at("Pressing","paint",(-1379,-392,683),(12,285,306),5,2)
    mesh_at("Pressing","paint",(-1420,-526,702),(87,15,254),6,2)
    ear = Polygon([(-1395,-425),(-1418,-425),(-1424,-418),(-1424.7,-405),
                   (-1426,-401),(-1425,-383),(-1402,-378),(-1395,-387)])
    ear = ear.union(Point(-1423,-394).buffer(7.5,8)).union(Point(-1419,-410).buffer(5.8,8))
    ear = ear.buffer(2.,4).buffer(-2.,4).difference(Point(-1423,-394).buffer(2.6,6))
    part("Pressing","paint",extrude(ear,2.2).apply_translation([0,0,691.4]))
    part("Pressing","paint",ring((-1423,-394,692.3),Z,3.8,.58,24,7))
    mesh_at("Pressing","paint",(-1423.5,-410,684),(6,24,15),2,2)
    mesh_at("Pressing","paint",(-1398,-398,680),(8,40,22),1.9,2)
    for a,b in [((-1385,-316,799),(-1385,-514,775)),
                ((-1386,-383,616),(-1386,-493,603))]:
        part("Pressing", "paint", cylinder(a,b,4,14))

    # The block sits at a slight angle on its pressed steel cradle. R faces
    # the nine-way connector, U the top of the case and N the printed face.
    origin = np.array([-1421.40, -449.81, 728.22])
    R = unit([-.236198, -.969248, -.069061])
    N = unit(np.cross(R,[.039046, -.080482, .995991]))
    U = np.cross(N,R)

    def relay(u,v,d):
        return origin + R*u + U*v + N*d

    def slab(name, material, at, size, radius=.45, steps=1):
        mesh = framed(box((0,0,0), size, radius, steps), relay(*at), R, U)
        return part(name,material,mesh)

    # The end cap sits in a narrow recess inside the blue sleeve. Two snap
    # tabs along each long edge hold it against the outer lip.
    slab("ControlUnit",blue,(-.59,0,0),(49.82,59.5,26.1),1.27,3)
    outer=rectangle(-28.36,-11.66,28.36,11.66).buffer(1.39,6)
    lip=outer.difference(outer.buffer(-1.04,4))
    part("ControlUnit",blue,framed(extrude(lip,2.52),relay(24.24,0,0),U,N))
    slab("ControlUnit",blue,(24.66,0,0),(1.0,56.67,23.28),.36,2)
    for d in (-11.91,11.91):
        for v in (-20.1,20.1):
            slab("ControlUnit",blue,(25.03,v,d),(1.04,5.04,1.27),.31)
    slab("ControlUnit",blue,(0,0,-4.1),(50.66,59.66,.32),.14)
    slab("Hardware","black",(0,0,-17.35),(48,57,3.8),1.0,2)

    # Six rows molded into a slightly raised die pad. The subdued lighter
    # resin catches the highlights seen on the installed part.
    slab("ControlUnit",blue,(1.2,.7,13.07),(14.84,21.94,.09),.043)
    for label, y, width, height in [
        ("ANTENNA CONTROL",-4.46,17.14,1.61),("TOYOTA",-2.23,10.43,1.71),
        ("8 5 9 1 4 - 1 4 0 2 0",.12,17.21,1.76),
        ("1 6 5 0 0 0 - 0 4 2 1",2.32,17.18,1.63),
        ("1 2 V",4.56,5.27,1.64),("DENSO  JAPAN",6.64,15.46,1.35)]:
        part("ControlUnit",stamp,text3d(label,relay(y,.7,13.18),U,-R,width,height,.16))

    # Back of the module. Each steel foot engages a pair of retaining
    # channels. Its outboard eye takes the single hex mounting screw.
    for sign in (-1,1):
        for v in (-6.89,6.89):
            slab("ControlUnit",blue,(sign*15.3,v,-13.93),(19.9,2.4,2.07),.51)
        part("ControlUnit",blue,cylinder(relay(sign*10,0,-13.),relay(sign*10,0,-14.91),2.82,18))
    part("Hardware","steel",framed(extrude(
        rectangle(-30,-6,-4,6).difference(Point(-10,0).buffer(2.84,6)),1.44),
        relay(0,0,-13.86),R,U))
    slab("Hardware","steel",(-29.5,4.76,-16.32),(1.26,2.85,4.8),.54)
    plate = Polygon([(4,-6),(25,-6),(33,-6.8),(37,-6.8),(41.1,-4.8),
                     (42,0),(41.1,4.8),(37,6.8),(31,6.8),(25,6),(4,6)])
    plate = plate.difference(Point(10,0).buffer(2.84,6)).difference(Point(36.4,0).buffer(2.34,6))
    part("Hardware","steel",framed(extrude(plate,1.44),relay(0,0,-13.86),R,U))
    slab("Hardware","black",(-25.5,3,-17.33),(6,51,2),1)
    slab("Hardware","black",(30.2,3,-16.1),(17.2,30,3.31),1.1)
    fitting(relay(36.4,0,-13.12),N,3.52)
    stud = np.array([-1430.5,-414.,690.])
    tilt = unit([-1,0,.62])
    up = np.cross(tilt,-Y)
    part("Hardware","steel",framed(box((0,0,0),(21,13,2.1),.94),
                                    stud-tilt-1.7*Y,-Y,up))
    return_bend = [(-1432.8,684.3),(-1426.2,695.7),(-1411,694),
                   (-1402.3,701.3),(-1400.9,690),(-1411,684.3)]
    part("Hardware","steel",framed(extrude(Polygon(return_bend),2.05),-426*Y,X,Z))
    fitting(stud,tilt,4.1)
    mesh_at("Hardware","black",(-1393,-455,688),(22,74,45),3.7,2)
    # Lower lug on the outboard side, flanked by the motor wires.
    slab("Hardware","black",(24,-19,-14.5),(19,29,2.8),1.)
    fitting(relay(30,-27,-12.9),N,2.6)

    # The motor body and spool are mostly hidden behind the module. Its mast
    # and tie can be seen through the gap between the case and the right seal.
    part("Drive","plastic",lathe((-1395,-451,729),Z,
         [(9,-29),(9.8,-25),(10,-18),(10,28),(11.3,29),(11.3,32),
          (10.9,33),(10,34),(9.5,36),(5.5,37),(5.4,38.5),(4.5,39.5)],24))
    part("Drive","plastic",lathe((-1396,-476,705),-X,
         [(19,-10),(21,-8),(22,6),(22.5,7),(22.5,10),(20,12),(9,14)],26))
    mast = np.array([-1407.,-486.,707.])
    axis = unit([.04,-.035,1])
    part("Hardware","alloy",lathe(mast,axis,[(5.8,0),(6.1,2),(6.1,68),
         (6.6,68.5),(6.6,72),(6.1,72.5),(6.1,132)],24))
    part("Hardware","black",lathe(mast,axis,[(8,0),(8.2,1.6),(8.2,11),
         (7,14),(7,17),(7.7,17.3),(7.7,19),(6.2,19.5)],20))
    mesh_at("Drive","rubber",(-1391,-496,799),(13,30,67),5,2)
    mesh_at("Drive","plastic",(-1392,-442,818),(14,99,25),6,2)
    mesh_at("Drive","rubber",(-1398,-410,815),(14,32,29),4.8,2)
    for y in (-399,-405,-420):
        mesh_at("Drive","rubber",(-1398.5,y,815),(14.6,1.8,29.3),.87,2)
    part("Drive","rubber",lathe((-1404,-475,797),Z,
         [(2.1,0),(2.4,.6),(3.4,1.5),(3.8,3),(3.8,15),(4.1,16),
          (4.1,17.4),(4.8,18),(4.8,21),(3.8,22),(3.8,27)],20))
    # Nylon tie follows both circular profiles, including the flat tangencies.
    from_tube = Point(-1404.1,-488.5).buffer(6.11,9)
    from_cable = Point(-1415.8,-490.).buffer(3.84,8)
    belt = from_tube.union(from_cable).convex_hull
    part("AntennaPlug",ivory,extrude(belt.buffer(.68,4).difference(belt),2.7)
            .apply_translation([0,0,779]))
    mesh_at("AntennaPlug",ivory,(-1407,-495.5,779),(4.3,4.2,4.1),.56)
    mesh_at("AntennaPlug",ivory,(-1406.5,-499,779),(1.2,5.5,2.4),.42)

    # Socket flange, keyed nylon insert and its spring tab. Split pin rows
    # preserve the dark cavity around each visible brass ferrule.
    # The end-on photograph puts the socket 1.8 mm behind the case midplane.
    # An offset key between the two rear rows stops the plug reversing.
    slab("AntennaPlug",ivory,(28.48,.3,-1.81),(6.92,27.5,12.6),1.,2)
    slab("AntennaPlug",ivory,(31.45,.3,-1.81),(1.51,27.9,13.12),.52)
    slab("AntennaPlug",ivory,(35.2,.3,-1.81),(7.7,24.8,11.57),.63,2)
    slab("AntennaPlug",ivory,(35.1,.3,4.7),(7.6,6.6,1.96),.53)
    slab("AntennaPlug",ivory,(38.7,.3,5.95),(2,6.8,2.21),.56)
    for d in (-5.56,-1.76,2.15):
        slab("AntennaPlug",ivory,(35.5,12.81,d),(6.9,1.05,1.08),.34)
    for v in (-9.99,10.78):
        slab("AntennaPlug",ivory,(35.65,v,4.31),(6.4,.93,1.59),.31)
    for v in (-11.68,-6.1,-1.86,1.86,5.13,11.96):
        slab("AntennaPlug",ivory,(39.15,v,-1.5),(.96,.75,9.7),.28)
    slab("AntennaPlug",ivory,(39.18,0,-1.45),(1.05,24.18,1.16),.31)

    def harness(path, radius, material="hose", count=12, samples=4, ribs=0):
        part("Loom",material,tube(path,radius,n=count,samples=samples,ribs=ribs))

    def wire(path, color, radius=.8, stripe=None, marks=False):
        # Tracers turn with the conductor instead of floating above its jacket.
        p,t,arc = sample_path(path,4)
        part("Leads",color,pipe(p,t,[radius],9))
        if stripe:
            side,other=frames(t)
            camera = unit([-1,.01,1])
            guide = side*(side[0]@camera) + other*(other[0]@camera)
            guide = trimesh.unitize(guide)
            part("Leads",stripe,pipe(p+guide*radius*.91,t,[radius*.21],5))
        if marks:
            for i in [3,5,9,13,16]:
                if i < len(arc)-1:
                    part("Leads",marks,cylinder(p[i]-.5*t[i],p[i]+.5*t[i],radius*1.035,9))

    # Two short exposed wire fans. The visible wire colors are based on the
    # photograph. Their concealed paths and cavities are illustrative.
    wire_colors = [("red","green"),(sky,None),("black",None),("yellow",None),
                   (brown,"black"), ("green",None),("white","red"),("black","white"),(sky,"yellow")]
    port_v = [7.2,3.21,-4.05,-8.13,9.23,5.25,.62,-6.39,-10.07]
    for j,(color,stripe) in enumerate(wire_colors):
        row=j>=4
        v=port_v[j]
        d=1.38 if not row else -4.46
        port=relay(39,v,d)
        part("Hardware","black",cylinder(port-.1*R,port+.5*R,1.54,10))
        part("Hardware","gold",cylinder(port+.35*R,port+.85*R,1.22,10))
        bundlex= -1431.3+2.3*row
        bundlez= 733.7+.35*v
        wire([port+.6*R, port+4.4*R, [bundlex-1.6,-495.5,bundlez-2.6],
              [bundlex,-498,bundlez], [bundlex+.8,-499,740+.13*v]], color,.91,stripe)
    harness([(-1431,-497.7,733.8),(-1430,-499.2,740.2),(-1426,-500.7,747),
             (-1421,-500.6,755)],4.85,"rubber",16)
    harness([(-1431,-497.7,733.8),(-1430.6,-498.9,737.8)],4.97,wrap,16)
    for j,(color,stripe) in enumerate(wire_colors):
        i=(j%5)-2
        dx=float(j>=5)*2.1-1.
        exit1=np.array([-1422+dx,-500.1-i*1.5,753])
        pass1=np.array([-1419+dx,-499.2-i*1.8,759.3])
        if j<6:
            end=np.array([-1415+dx,-492-i*1.25,768.4])
            via=np.array([-1416+dx,-496-i*1.8,764])
        else:
            via=np.array([-1413+dx,-499-i*1.7,756])
            end=np.array([-1407+dx,-498-i*1.6,746])
        wire([exit1,pass1,via,end],color,.88,stripe)
    harness([(-1407,-498,746),(-1402,-496,736),(-1397,-489,724)],3.4,"plastic")

    # A six-pole in-line connector just below the hinge. Its gently raked
    # latch and raised retention rails are visible above the ivory plug.
    origin2=np.array([-1410.,-411.,790.])
    L=unit([-.08,-1.,-.224])
    D=unit(np.cross(L,Z))
    V=np.cross(D,L)

    def splice(x,y,z):
        return origin2+L*x+V*y+D*z

    def insert(x,y,z,size,r=.6):
        part("AntennaPlug",ivory,framed(box((0,0,0),size,r,1),splice(x,y,z),L,V))

    insert(-4.05,0,0,(10.65,10.9,9.55),.91)
    insert(4.85,0,0,(10.4,9.8,8.55))
    insert(-.6,0,0,(1.9,11.55,10.25))
    insert(4.,0,4.8,(11.5,4.9,.94),.25)
    insert(8.,0,5.8,(1.86,5.4,1.65),.23)
    for v in (-3.81,3.81):
        insert(4.6,v,4.2,(8.62,1.2,1.22),.28)
    for d in (-2.85,2.85):
        insert(-5.4,5.48,d,(7.7,1.,1.14),.3)

    # Main loom runs through a stepped grommet at the inner panel, under the
    # hinge, then forks to this connector and down the pressed return.
    branch=np.array([-1405.,-383.,788.])
    part("Loom","rubber",lathe((-1381,-363,798),-X,
         [(9,0),(10,1),(10,4),(12,5),(12,7),(8.3,9),(8.3,13),(6.5,16)],18))
    harness([(-1395,-363,798),(-1400,-365,796),(-1404,-372,793),branch],
            4.93,"rubber",14,ribs=11)
    harness([(-1402,-371,793),(-1404,-376,791),branch,(-1406,-386,784)],5.45,wrap,14)
    for i,(mat,trace) in enumerate([(sky,"yellow"),("black","red"),("white","black"),
                                    ("red",None),("green",None),(sky,None)]):
        h=3.1-3.1*(i%3)
        d=1.94 if i<3 else -1.94
        start,end=splice(-9.45,h,d),splice(10.03,h,d)
        for pin,a in [(start,-L),(end,L)]:
            part("Hardware","black",cylinder(pin-.18*a,pin+.36*a,1.28,9))
            part("Hardware","gold",cylinder(pin+.28*a,pin+.61*a,1.02,9))
        wire([branch+[0,2.8,h*.64],(-1405.5-d,-390,790+h*.8),
              start-3.7*L,start-.31*L],mat,.86,trace,marks=brown if i==0 else False)
        wire([end+L*.4,end+L*1.7,(-1411.4-d*.55,-425.,787.8+h*.45),
              (-1411.1-d*.49,-429.,788.1+h*.42)],mat,.80,trace)

    harness([(-1410.8,-423,787.3),(-1411,-434,789.4),(-1412,-450,793),
             (-1413.5,-466,791.5),(-1415,-483,786),(-1415.5,-489,782.4),
             (-1416.,-491,775),(-1416.,-492,767.1)],3.83,jacket,16,6)
    harness([(-1411,-423.1,787.3),(-1411,-427,788.)],4.06,wrap,14)
    harness([(-1416,-491.3,774),(-1416,-492,767.1)],3.91,wrap,14)

    # Parallel ribbed sheath, taped fork and six color-coded free conductors.
    harness([branch,(-1404,-389,777),(-1404.5,-396.5,761),
             (-1406,-400,747),(-1409,-404,735)],4.12,"plastic",12,4,30)
    harness([(-1408,-403.5,738),(-1410,-407,728),(-1410,-415,713),
             (-1407,-417,703),(-1405,-425,690),(-1402,-436,687),(-1395,-458,684)],4.76,wrap,14)
    for i,(color,stripe) in enumerate([(brown,None),("red","black"),(pink,None),
                                      (sky,"yellow"),("white","black"),("black",None)]):
        h=i-2
        wire([branch+[0,2,-1],[-1409.,-386-h*1.77,777],
              [-1410.6-1.6*np.cos(i*1.8),-389-h*2.35-.8*min(0,h),759+h],
              [-1412.5+.91*np.sin(i*1.65),-396-h*2,742+h],
              [-1414.,-405-h*1.96,730+h],[-1410.,-410,722]],
              color,.9,stripe,marks=sky if i==0 else False)
    harness([(-1410,-410,722),(-1418,-413,725),(-1421,-417,746),
             (-1418,-422,759),(-1415,-430,768),(-1414,-449,771),
             (-1411,-464,779),(-1405,-474,791),(-1404,-475,804)],1.9,wrap,12)
    harness([(-1407.4,-403,739),(-1409.5,-405,732)],4.95,"rubber",14)
    harness([(-1410.4,-414,715),(-1408.5,-416.7,708)],5.04,"rubber",14)

    # The drain elbow narrows into a white line below the retained liner.
    harness([(-1409,-479,717),(-1417,-489,719),(-1428,-499,720),(-1439,-501,701),
             (-1447,-502,680),(-1449,-504,637),(-1449,-516,623)],3.57,jacket,14)
    harness([(-1395,-462,696),(-1413,-458,690),(-1430,-459,680),
             (-1440,-469,673),(-1445,-485,671)],3.0,jacket)
    part("Leads","white",tube([(-1444,-482,671),(-1449,-494,668),
             (-1451,-508,655),(-1446,-521,643)],2.55,12))
    part("Loom",jacket,lathe((-1444.9,-484.8,671),unit([-.38,-1,-.28]),
             [(3.02,-4.5),(3.41,-4.2),(3.41,-3.3),(3.22,-2.8),
              (3.24,2.65),(3.16,3.12),(2.8,3.41)],16))
    # Two short leads from the bottom of the motor curl into the jacket.
    for i,col in enumerate(("white","green")):
        wire([relay(28+i*2,-20,-15),(-1429,-487-i,701),(-1432,-489-i,697),
              (-1434,-492-i,694-i),(-1435,-496,692)],col,.87)
    harness([(-1434,-492,694),(-1435,-496,692),(-1436,-507,689),
             (-1437,-519,687)],2.46,jacket)
    mesh_at("Hardware","black",(-1417,-457,659),(55,81,12),5.,2)
    mesh_at("Hardware","black",(-1435,-455,628),(38,84,59),6.,2)
    mesh_at("Hardware","black",(-1445,-453,654),(11,69,11),4.,2)
