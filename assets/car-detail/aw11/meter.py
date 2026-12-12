"""Fresh air side of the AW11 twincharger study, dimensions in millimetres.

The mushroom is a period-inspired component. The AFM outline, terminal, rib
pattern and identity plate follow the photographed 4A-GZE vane meter. The
installation, reduced envelope and bracket positions are reconstructed to
fit this car's engine, firewall, gearbox, shift linkage and battery tray.
"""
from shapes import *
from fittings import bolt, coupling, worm
from loom_parts import materials, conduit, boot, tie, plug
from markings import place, typeface
from PIL import Image, ImageDraw
from shapely.geometry import LineString, Polygon, Point, box as rectangle
from scipy.spatial import ConvexHull, cKDTree

KEY = 'MR2_Eng_Twin_Inlet'
WIRE = 'MR2_Eng_Twin_MeterWire'
# Shared turbo shaft centre. +Y heads upstream towards the pod.
AXIS = np.array([-798., 0., 410.])


def _outlet(g):
    key = KEY+'Bellows'
    # The first clamp sits behind the rolled compressor lip. Keep the bore
    # open all the way through the joint and allow for the lip on each pipe.
    wall = [(34.1,19.5), (37.,19.5), (38.4,20.2), (38.65,21.5),
            (38.4,23.2), (38.4,35.6), (39.5,38.), (39.5,42.), (37.5,46.)]
    for i in range(4):
        y = 47.5 + 11.6*i
        wall.extend([(37.3,y), (38.,y+1.6), (41.45,y+3.45), (42.2,y+5.25),
                     (42.2,y+6.6), (41.3,y+8.1), (38.,y+10.)])
    wall += [(37.3,94.), (39.,97.), (39.3,99.5), (38.45,103.), (38.45,115.5),
             (38.75,117.), (38.45,118.4), (37.3,119.), (34.,119.),
             (33.95,102.), (35.2,100.5), (35.2,95.6), (33.6,94.),
             (33.1,46.), (34.15,44.1), (35.4,41.7), (35.4,38.2),
             (34.,36.4), (33.72,35.3), (33.72,21.), wall[0]]
    g.part(key,'rubber',lathe(AXIS,Y,wall,56))
    for y,normal in [(29.1,-X+.41*Z),(109.3,-X+.72*Z)]:
        worm(g,key+'Clamps',AXIS+y*Y,Y,38.4,normal)


def _shaped_casting(shape, bottom, top, radius, count=72):
    """Turn a sand-cast plan into a rounded block, preserving its section."""
    rings = []
    for z,b in [(bottom,-radius-1.), (bottom,-radius),(bottom+.27*radius,-.34*radius),
                (bottom+radius,0.),(top-radius,0.),(top-.27*radius,-.34*radius),
                (top,-radius),(top,-radius-1.)]:
        curve = shape.buffer(b,resolution=8).exterior
        # Align loops to one fixed direction from an interior point. This
        # keeps the short chamfers from twisting at sharp corners.
        c = np.array(shape.centroid.coords[0])
        layer = []
        for t in np.arange(count)*(math.tau/count):
            line = LineString([c,c+300*np.array([math.cos(t),math.sin(t)])])
            q = curve.intersection(line)
            if q.geom_type=='MultiPoint':
                q = min(q.geoms,key=lambda p:p.distance(Point(c)))
            layer.append([q.x,q.y,z])
        rings.append(layer)
    return loft(rings)


def _bracket(g,y,d):
    """Folded end web, return, captive grommet and gearbox-side spacer."""
    key = KEY+'Support'
    mat = 'meterMount'
    front = d @ Y < 0
    z = -12. if front else 11.
    yo = y + 3.52*d[1]
    strap = Polygon([(-80,z+11.5),(-40,36),(-29,36),(-26,30),
                     (-26,-30),(-29,-36),(-40,-36),(-80,z-11.5)])
    strap = strap.buffer(-2.2).buffer(2.2,resolution=3)
    strap = strap.difference(Point(0,0).buffer(38.45,resolution=12))
    strap = strap.difference(Point(-57,z*.48).buffer(7.5,resolution=6))
    g.part(key,mat,framed(extrude(strap,2.5),AXIS+yo*Y,X,Z))
    # Form the ninety degree bend instead of intersecting two sheets.
    bend = []
    for t in np.linspace(-.05,math.pi*.5+.05,10):
        p = AXIS+[-79.,yo-5*d[1],z]
        v = math.cos(t)*d-math.sin(t)*X
        bend.append([p+u*v+h*Z for u,h in ((3.75,-11.6),(6.25,-11.6),
                                            (6.25,11.6),(3.75,11.6))])
    g.part(key,mat,loft(bend))
    target_y = 137.8 if front else 251.
    delta = abs(yo-target_y)
    flange = rectangle(-8.,4.7,8.,delta).buffer(3.6,resolution=4)
    flange = flange.union(Point(0.,delta).buffer(11.6,resolution=9))
    flange = flange.intersection(rectangle(-15.,4.55,15.,delta+15.))
    g.part(key,mat,framed(extrude(flange,2.5),AXIS+[-84.,yo,z],Z,-d))
    q = AXIS+[-84.,target_y,z]
    g.part(key,'rubber',lathe(q,X,[(9.8,-4.7),(10.2,-4.),(10.2,-2.),
                 (9.5,-1.),(9.5,1.),(10.2,1.8),(10.2,4.),(9.6,4.7)],26))
    bolt(g,key,q+4.4*X,X,5.75,'zinc','iron')
    # The first pad ends against the bellhousing. The second meets the
    # existing side boss on the gear case, on-axis with its fastener.
    end = 19.49 if front else 16.96
    g.part(key,'iron',lathe(q,-X,[(8.8,4.4),(8.8,5.65),(7.1,6.1),
                 (6.95,end-1.6),(6.8,end-.41),(5.7,end)],26))


def _underside(shelf):
    """Provide samples inside the waffle pockets for the vertex AO pass.

    A cap triangulated only between the edge points would interpolate the
    dark rim shadow over the entire face, including every pocket floor.
    """
    from scipy.spatial import Delaunay
    part = extrude(shelf,1.55).apply_translation(-36.84*Z)
    cap = np.asarray(part.face_normals)[:,2] < -.999
    rim = np.unique(part.faces[cap])
    grid = np.mgrid[-40.:75.:6.5,132.:265.:6.5].reshape(2,-1).T
    inside = shelf.buffer(-1.6)
    points = np.array([p for p in grid if inside.contains(Point(p))])
    xy = np.vstack((part.vertices[rim,:2],points))
    faces = Delaunay(xy).simplices[:,::-1]
    faces = np.array([f for f in faces if shelf.covers(Point(xy[f].mean(axis=0)))])
    lookup = np.r_[rim,len(part.vertices)+np.arange(len(points))]
    vertices = np.vstack((part.vertices,np.c_[points,np.full(len(points),part.bounds[0,2])]))
    return trimesh.Trimesh(vertices,np.vstack((part.faces[~cap],lookup[faces])),process=False)


def _afm(g):
    key = KEY+'VaneMeter'
    def add(mat,mesh):
        g.part(key,mat,mesh.apply_translation(AXIS))
    # The swept chamber bulges to one side to accommodate the moving vane.
    outline = [(-36,130.3),(34,130.3),(37,150),(43,160),(56,170),(67,185),
               (73.5,202),(74.,220),(67,226),(60,227),(53,245),
               (39,257),(35,265),(-36,265),(-39,236),(-41,177)]
    plan = Polygon(outline).buffer(-6).buffer(6,resolution=6)
    body = _shaped_casting(plan,-36.,36.5,5.,104)
    # A real through-bore, including the machined radii at both ends.
    cutter = cylinder((0,100,0),(0,295,0),30.,56)
    add('cast',trimesh.boolean.difference([body,cutter],engine='manifold'))
    add('alloy',lathe([0,0,0],Y,[(30.,95.4),(33.5,95.4),(34.95,96.8),
        (34.95,99.8),(34.,101.4),(34.,121.),(35.,123.),(36.8,124.5),
        (37.3,126.),(37.3,131.),(30.,131.),(30.,95.4)],56))
    add('alloy',lathe([0,0,0],Y,[(30.,262.),(37.4,262.),(37.4,270.),
        (36.8,271.),(34.,273.),(34.,300.),(34.85,302.),(34.85,304.5),
        (34.,305.5),(30.75,305.5),(30.,304.),(30.,262.)],56))
    # Intake gate, pivot and stop seen down the round mouth.
    add('iron',cylinder((26.5,225,-21),(26.5,225,21),3.2,18))
    add('alloy',framed(cylinder(-Z*.7,Z*.7,28.9,48),[-.5,221.6,0],X+.13*Y,Z))
    # Casting seam, sloping flange, transverse stiffeners and the bypass boss.
    for y,d in [(129.,-Y),(266.,Y)]:
        # The outlet is relieved over the coolant tube. The body bolts
        # also trap the folded, rubber-bushed support at each end.
        ears = [(-34.,-28.),(-34.,28.),(34.,-28.)]
        if d @ Y > 0:ears.append((34.,28.))
        face = Point(0,0).buffer(37.8,resolution=14)
        for x,z in ears:
            face = face.union(Point(x,z).buffer(8.7,resolution=6))
            bolt(g,key,AXIS+[x,y,z]+d*(4.7 if x<0 else 2.2),d,4.5)
        face = face.convex_hull.difference(Point(0,0).buffer(30,resolution=14))
        add('alloy',framed(extrude(face,4.6),[0,y,0],X,Z))
        _bracket(g,y,d)
    add('cast',box((-40.,194.,-11.),(10.,101.,31.),3.,2))
    add('cast',box((-40.5,195.,-24.),(10.2,108.,5.),1.8,2))
    for y in (159.,190.,221.,250.):
        add('cast',framed(extrude(Polygon([(-44.,-15.),(-44.,5.),(-37.,32.),
               (-33.,33.),(-33.,-15.)]),2.4),[0,y,0],X,Z))
    screw = np.array([-41.4,154.,1.9])
    add('cast',lathe(screw,Z,[(7.6,-18),(8.2,4),(7.7,30),(7.25,37.2),
                        (6.6,37.8),(5.5,37.8),(5.4,29.),(0.,29.)],26))
    add('iron',cylinder(screw+25.*Z,screw+31.*Z,5.25,24))
    add('gold',cylinder(screw+30.*Z,screw+35.6*Z,4.32,22))
    add('iron',framed(box([0,0,0],(7.7,1.1,.3)),screw+35.6*Z,X+.4*Y,Y))
    # Cast-in waffle stiffeners under the air vane and a thin lid seam.
    shelf = plan.buffer(-2.,resolution=4)
    add('iron',extrude(shelf,1.3).apply_translation(-35.6*Z))
    add('cast',_underside(shelf))
    rows = np.arange(129.,265.,19.5)
    cols = np.arange(-43.,74.,19.5)
    ribs = shelf
    for x in cols:
        for y in rows:
            window = rectangle(x+3.1,y+3.1,x+16.4,y+16.4).buffer(2.2,resolution=3)
            ribs = ribs.difference(window)
    for x in cols:
        for y in rows:
            if shelf.contains(Point(x,y)):
                ribs = ribs.union(Point(x,y).buffer(2.45,resolution=4))
    ribs = ribs.union(shelf.difference(shelf.buffer(-1.9)))
    add('cast',extrude(ribs,2.4).apply_translation(-38.6*Z))
    for y in (155.,190.,235.):
        add('cast',lathe([-30,y,-37.4],-Z,[(6.4,0),(6.1,2.6),(5.9,3.2)],16))
    for x,y in [(-31,137),(-34,204),(-30,257),(30,137),(35,161),(49,172),
                (67,199),(67,218),(50,239),(31,257)]:
        add('cast',cylinder((x,y,-36),(x,y,-39.8),4.4,14))
        add('steel',lathe([x,y,-39.7],-Z,[(2.9,0),(2.9,.85),(2.15,1.5)],12))
        for dim in ((.7,3.5,.22),(3.5,.7,.22)):
            add('iron',box([x,y,-41.2],dim))
    # D-shaped potentiometer housing and the raised sealing bead of the lid.
    def cover(s):
        return rectangle(-21+s,188+s,22,260-s).union(
            Point(22,224).buffer(36-s,resolution=10)).buffer(-3.).buffer(3.)
    for m,s,z1,z2,r in [('cast',-2.,33.,49.7,2.6),('alloy',-.5,48.,51.,1.),
                         ('rubber',1.,50.,52.2,.7),('plastic',3.,51.9,52.8,.37)]:
        add(m,_shaped_casting(cover(s),z1,z2,r))
    add('plastic',box((19.,224.,52.81),(.48,65.,.26),.11,1))
    # Preserve the maker identification only. There is no claim of a
    # specific donor part number on the modified car.
    p = AXIS+[6.,172.8,36.5]
    g.part(key,'alloy',box(p,(24.7,14.4,.74),.34,2))
    art = Image.new('RGB',(320,182),'#c4c6c7')
    d = ImageDraw.Draw(art)
    d.rectangle((0,0,319,76),fill='#30343a')
    d.text((160,39),'T O Y O T A',font=typeface(47),anchor='mm',fill='#eeeeeb')
    d.text((160,103),'AIR FLOW METER',font=typeface(28),anchor='mm',fill='#272829')
    d.text((160,154),'DENSO   JAPAN',font=typeface(25),anchor='mm',fill='#292c2d')
    for x in (11,265):d.rectangle((x,146,x+44,162),fill='#303238')
    place(g,key[4:]+'Tag',art,p+.446*Z,X,Y,24.,13.7,metal=.26)
    for x in (-4.,4.):
        chevron = Polygon([(x-3,146),(x,140),(x+3,146),(x+1,146),
                           (x+1,151),(x-1,151),(x-1,146)])
        add('cast',extrude(chevron,1.).apply_translation(36.4*Z))


def _tails(g,connector,route):
    """Fan the seven tails into a hexagonal bundle at the conduit opening."""
    q = route[0]
    axis = unit(route[1]-q)
    path = np.array([connector+X*1.35,connector-5.7*X,
                     [-872.5,231.7,454.5],[-879.,240.,455.5],q,q+4.*axis])
    centers,tangents,s = sample_path(path,5)
    side = []
    across = Y
    for d in tangents:
        across = unit(across-(d@across)*d)
        side.append(across)
    side = np.array(side)
    up = np.cross(side,tangents)
    t = np.clip((s-3.)/(s[-1]-8.),0.,1.)
    blend = (t*t*(3.-2.*t))[:,None]
    lay = [(-1.,0),(-.5,.866),(-.5,-.866),(0.,0),(.5,-.866),(.5,.866),(1.,0)]
    colors = ('wireBlue','wireIvory','wireRed','wireOchre','wireGreen','wireBlue','wireIvory')
    for i,((dy,dz),mat) in enumerate(zip(lay,colors)):
        curve = centers+(i-3)*4.5*side*(1.-blend)+4.25*blend*(dy*side+dz*up)
        directions = trimesh.unitize(np.gradient(curve,axis=0))
        g.part(WIRE,mat,pipe(curve,directions,1.31,14))
        g.part(WIRE,'rubber',lathe(curve[0],directions[0],
                   [(2.17,-.7),(2.17,2.7),(1.85,3.3),(1.59,3.8)],14))


def _harness(g):
    key = WIRE
    # Seven-place horizontal connector. Flanged socket screws flank the
    # moulded latch. The short exposed leads turn above the transaxle case.
    p = AXIS+[-24.,227.,44.7]
    def add(mat,part):
        g.part(key,mat,part)
    add('iron',box(p,(4.8,61.,16.8),2.3,2))
    add('black',box(p-X*6.6,(11.5,42.,13.),1.8,2))
    add('rubber',box(p-X*12.,(3.4,43.,15.),1.4,2))
    for sign in (-1,1):
        q = p+25.8*sign*Y
        add('zinc',lathe(q,-X,[(3.,2.),(3.3,2.6),(3.3,3.8),(2.8,4.7)],14))
        for dim in ((.25,4.,.88),(.25,.88,4.)):
            add('iron',box(q-4.7*X,dim))
        add('terminal',box(p-7*X+9.*sign*Y+6.6*Z,(9.8,2.4,2.7),.67,1))
    a = plug(g,key,p-12.6*X,-X,Z,43.,14.9,22.5)
    # The far end meets the main loom beside the battery. The midsection
    # curves around the outside of the selector and the tray's folded edge.
    route = np.array([[-881.,246.,458.],[-887.,260.,476.],[-894.,264.,495.],
                      [-913.,262.,514.],[-922.,251.,529.],[-918.,236.,546.],
                      [-912.,217.,563.],[-915.,197.,585.],[-922.,199.,599.],
                      [-929.,214.,610.]])
    _tails(g,a,route)
    conduit(g,key,route,7.7,pitch=5.1,n=13)
    for i,sgn in [(0,1),(-1,-1)]:
        boot(g,key,route[i],unit(route[i+sgn]-route[i]),7.75,height=12.)
    # Follow the existing harness on both sides of the splice. The lower
    # run clears the curved hot-side crossover and the lip of the tray.
    joint = [(-921.5,215.7,623.5),(-924.5,215.,617.3),route[-1],
             (-934.3,213.2,603.7),(-941.6,212.6,597.2)]
    conduit(g,key,joint,8.65,tape=9.,n=14)
    tie(g,key,route[4],unit(route[5]-route[3]),7.7,-X)


def _foam(g,base):
    """UVs use arc distance from the pole, so the foam has no meridian seam."""
    mesh = trimesh.creation.icosphere(subdivisions=4,radius=70.85)
    mesh = mesh.slice_plane(-1.75*Y,Y)
    u = trimesh.unitize(mesh.vertices)
    r = np.linalg.norm(u[:,[0,2]],axis=1)
    scale = np.arccos(np.clip(u[:,1],-1,1))/np.maximum(r,1e-8)
    uv = .5+u[:,[0,2]]*scale[:,None]*.308
    # Deterministic two-scale open cells. The broad shadows are applied by
    # the scene's AO pass to the actual geometry behind the perforated net.
    rng = np.random.default_rng(411)
    n = 448
    px = np.indices((n,n)).reshape(2,-1).T
    dist = cKDTree(rng.uniform(0,n,(22200,2))).query(px,k=2)[0]
    walls = np.exp(-.6*(dist[:,1]-dist[:,0])**2)
    grain = .43+.68*walls+.23*rng.standard_normal(len(px))
    tint = np.array([34.,144.,75.])[None,:]
    rgb = np.clip(np.array([4.,24.,16.])+tint*grain[:,None],0,255)
    art = Image.fromarray(rgb.reshape(n,n,3).astype('uint8')).quantize(32)
    g.print_surface(KEY+'Foam',art,mesh.apply_translation(base),uv,roughness=.91)


def _mesh():
    """Sheet cage with open, waisted cells, folded towards the foam.

    Form a triangular geodesic net first. Its dual gives near-even hexagonal
    cells without squashing the last row of holes at the rim or the crown.
    """
    ico = trimesh.creation.icosphere(subdivisions=0)
    freq = 6
    cloud = np.array([i*a+j*b+(freq-i-j)*c for a,b,c in ico.triangles
                      for i in range(freq+1) for j in range(freq+1-i)])
    sites = np.unique(trimesh.unitize(cloud).round(8),axis=0)
    faces = ConvexHull(sites).simplices
    corners = trimesh.unitize(sites[faces].sum(axis=1))
    vertices, panels = [], []
    for i,s in enumerate(sites):
        if s[1] < -.19:continue
        u,v,_ = basis(s)
        poly = corners[np.any(faces==i,axis=1)]
        poly = poly[np.argsort(np.arctan2(poly@v,poly@u))]
        t = np.array([0.,.31,.50,.69])[:,None]
        edge = trimesh.unitize(((1.-t)*poly[:,None,:]+t*np.roll(poly,-1,axis=0)[:,None,:]).reshape(-1,3))
        waist = np.tile([.066,.059,.186,.059],len(poly))[:,None]
        inner = trimesh.unitize((1.-waist)*edge+waist*s)
        lip = trimesh.unitize(inner+.019*(s-inner))
        # The edge normals blend along the sheet. A tight roll along the
        # inner edge catches the light before the return goes into the foam.
        sections = [72.02*edge,72.02*inner,71.86*lip,70.54*lip]
        n = len(edge)
        inds = np.arange(n)+len(vertices)
        vertices.extend(np.vstack(sections))
        for j in range(len(sections)-1):
            a = inds+n*j
            b = np.roll(a,-1)
            panels.extend((np.c_[a,b,b+n],np.c_[a,b+n,a+n]))
    cage = trimesh.Trimesh(vertices,np.vstack(panels),process=True)
    return cage.slice_plane(-.55*Y,Y)


def _mushroom(g):
    key = KEY+'Pod'
    coupling(g,KEY+'Sleeve',AXIS+284*Y,AXIS+335*Y,38.55,
             -X+1.35*Z,-X+1.15*Z,bore=33.96)
    def turn(mat,profile,n=56):
        g.part(key,mat,lathe(AXIS,Y,profile,n))
    # A flared duct under the backing plate, rim, red bead and embedded cage.
    turn('plastic',[(33.,313.),(34.85,314.5),(34.85,317.),(34.,319.),
        (34.,336.7),(36.,338.),(43.,342.),(63.,345.5),(70.,346.6),
        (72.4,347.2),(73.1,348.),(73.1,350.2),(63.,351.),(50.,351.),
        (42.,349.5),(36.,346.),(32.,340.),(30.75,334.),(30.75,313.),(33.,313.)],72)
    turn('alloy',[(67.,347.8),(73.2,347.8),(73.95,348.55),(73.95,351.35),
        (73.5,351.85),(69.55,351.85),(69.55,350.),(67.,347.8)],80)
    turn('red',[(69.,351.55),(73.35,351.55),(73.75,352.1),(73.75,354.9),
        (73.1,355.6),(70.,355.6),(69.,351.55)],80)
    turn('black',[(45.,343.),(62.,345.),(62.,346.),(46.,344.),(45.,343.)])
    for ang in np.arange(3)*(math.tau/3.):
        q = AXIS+344.9*Y+55.*(X*math.cos(ang)+Z*math.sin(ang))
        bolt(g,key,q,-Y,3.8,'steel','iron')
    base = AXIS+354.25*Y
    _foam(g,base)
    g.part(key,'podScreen',_mesh().apply_translation(base))
    # Knurled centre button with recessed steel fastener and thin red bezel.
    turn('plastic',[(9.,420.8),(11.,424.),(11.,426.),(10.5,426.7),
                     (10.45,432.4),(9.9,433.2)],48)
    for t in np.arange(28)*(math.tau/28.):
        v = math.sin(t)*X+math.cos(t)*Z
        g.part(key,'plastic',cylinder(AXIS+10.41*v+426.5*Y,
                                     AXIS+10.41*v+432.3*Y,.51,6))
    turn('red',[(7.,432.7),(9.95,432.7),(9.8,433.75),(9.3,434.1),
                (7.4,434.1),(7.,432.7)],44)
    turn('steel',[(7.35,433.1),(7.63,434.05),(7.2,434.5)],36)
    turn('alloy',[(4.6,434.1),(4.9,435.15),(4.45,436.35)],6)
    turn('iron',[(2.92,436.3),(2.67,436.51)],6)


def build(g):
    materials(g)
    g.material('meterMount','#545659',.73,.46)
    g.material('podScreen','#b9bec2',.83,.38)
    _outlet(g)
    _afm(g)
    _harness(g)
    _mushroom(g)
