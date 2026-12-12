"""Installed 1988 MR2 Supercharged header and under-trunk exhaust.

BaT 49633 images 162–166, 180 and 181 locate the cooler-side S bends, spring
joint, stamped replacement catalyst and silencer. TRD's 1990 catalog p. 16
lists 128-591 for the supercharged car. The concealed four primary bends and
oxygen sensor mount are inferred. Both chrome tip meshes keep their old pivot.
"""
from shapes import *
from fittings import bolt, spring
from shapely.geometry import Polygon, LineString, Point

EX='Pivot_Exhaust_System'
HEADER='MR2_Exh_Header_'
MID='MR2_Exh_Pipe_'
SILENCER='MR2_Exh_Muffler_'
JOINT=np.array([-1209.,-70.,228.])


def _bead(p,d,r,width,seed=0,n=52):
    """Continuous circumferential weld, with modest changes in crown and pitch."""
    u,v,d=basis(d)
    a=np.linspace(0,math.tau,n,endpoint=False)
    t=np.linspace(0,math.tau,7,endpoint=False)
    phase=a*13+1.6*seed
    radial=np.cos(a)[:,None]*u+np.sin(a)[:,None]*v
    offset=(r+width*(.075*np.sin(a*7+seed)+.035*np.cos(a*3+seed)))
    center=p+offset[:,None]*radial+width*(.12*np.cos(phase)+.11*np.sin(a*5+seed))[:,None]*d
    profile=np.cos(t)[None,:,None]*radial[:,None,:]+1.2*np.sin(t)[None,:,None]*d
    scale=width*(1+.085*np.sin(phase)+.055*np.cos(a*5-seed))
    return loft(center[:,None,:]+scale[:,None,None]*profile,closed=True)


def _merge(c,axis,length,spacing,r,out,lip=False):
    """One manifold surface from two parallel inlets to a round outlet.

    The inner arcs meet along the same short edge, forming a saddle. Only
    the outer arcs continue into the pressed transition, without any buried
    inner tube caps, overlapped cones or coincident dividing faces.
    """
    u=Y
    d=unit(axis)
    v=unit(np.cross(d,u))
    sweep=np.linspace(-2*math.pi/3,2*math.pi/3,25)
    end=np.linspace(2*math.pi/3,4*math.pi/3,13)
    # 36 samples around each inlet. The common edge has 12 segments.
    x=spacing+r*np.cos(sweep)
    y=r*np.sin(sweep)
    neck=np.c_[x-x[0]*(np.abs(sweep)/sweep[-1])**6,y]
    chord=np.c_[np.zeros(13),np.linspace(y[-1],y[0],13)]
    toe=np.vstack((neck[:-1],chord[:-1]))
    a=np.r_[sweep[:-1],end[:-1]]
    mouth=np.c_[spacing+r*np.cos(a),r*np.sin(a)]
    def ring_at(points,along,s):
        return c+d*along+points[:,0,None]*(s*u)+points[:,1,None]*v
    def loops(points,along):
        return np.vstack([ring_at(points[:-1],along,1),ring_at(points[:0:-1],along,-1)])
    def cap(points):
        center=points.mean(0)
        return trimesh.Trimesh(np.vstack([points,center]),
                               [[j,(j+1)%len(points),len(points)] for j in range(len(points))],process=False)
    pieces=[]
    for s in (-1,1):
        rings=[ring_at(mouth*(1-f)+toe*f,length*t,s)
               for t,f in ((-.008,0.),(.027,.03),(.084,.27),(.144,.69),(.2,1.))]
        pieces.extend((cap(rings[0]),loft(rings,caps=False)))
    cross=[loops(neck,length*.2)]
    b=np.linspace(-math.pi/2,math.pi/2,25)
    # The small saddle fades while the flats curl round into the outlet.
    for t,f,w,h in [(.25,.25,.96,.08),(.32,.54,.88,.18),(.44,.80,.69,.32),
                    (.63,.95,.37,.57),(.81,1.,.10,.88),(.91,1.,.015,1.),(1.,1.,0.,1.)]:
        half=out+(spacing+r-out)*w
        ellipse=np.c_[half*np.cos(b),(r+(out-r)*h)*np.sin(b)]
        cross.append(loops(neck*(1-f)+ellipse*f,length*t))
    # Turn the lip inward and recess its dark throat. Each primary pair
    # remains a complete open-looking tube when isolated from its secondary.
    if lip:
        for off,radius in [(.0,out-1.6),(-.6,out-1.86),(-length*.38,out-1.95)]:
            cross.append(loops(np.c_[radius*np.cos(b),radius*np.sin(b)],length+off))
    pieces.extend((loft(cross,caps=False),cap(cross[-1])))
    obj=trimesh.util.concatenate(pieces)
    obj.merge_vertices()
    obj.fix_normals()
    assert obj.is_volume and obj.body_count==1 and obj.euler_number==2
    return obj


def _run(path,rad,first,last,samples=6,n=32):
    """Mandrel bend with square-cut joints normal to the two landing axes."""
    p=np.asarray(path,float)
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    spline=CubicSpline(arc,p,bc_type=((1,unit(first)),(1,unit(last))))
    t=np.linspace(0.,arc[-1],samples*(len(path)-1)+1)
    return pipe(spline(t),trimesh.unitize(spline(t,1)),rad,n)


def _plate(outline,depth,r=.87):
    """Rounded steel edge and small chamfers on each punched bolt hole."""
    from shapely.geometry.polygon import orient
    contour=orient(outline,sign=1.)
    sides=[]
    borders=[]
    for ring in [contour.exterior,*contour.interiors]:
        points=np.asarray(ring.coords)[:-1]
        delta=trimesh.unitize(np.roll(points,-1,axis=0)-points)
        inward=trimesh.unitize(delta+np.roll(delta,1,axis=0))[:,::-1]*[-1.,1.]
        radius=r if not sides else .36
        lip=points+radius*inward
        borders.append(lip)
        end=depth*.5
        rings=[np.c_[points+inward*(radius*f),np.full(len(points),h)]
               for h,f in [(-end,1.),(-end+.28*radius,.29),(-end+radius,0.),
                           (end-radius,0.),(end-.28*radius,.29),(end,1.)]]
        sides.append(loft(rings,caps=False))
    flat=Polygon(borders[0],borders[1:])
    verts,tris=trimesh.creation.triangulate_polygon(flat,engine='earcut')
    for s in (-1,1):
        sides.append(trimesh.Trimesh(np.c_[verts,np.full(len(verts),s*depth*.5)],
                                     tris if s>0 else tris[:,::-1]))
    m=trimesh.util.concatenate(sides)
    m.merge_vertices()
    m.fix_normals()
    assert m.is_volume
    return m


def header(g):
    key=HEADER+'FourToTwo'
    def add(mat,m):g.part(key,mat,m,EX)
    # Toyota EM-61 shows three bolts and two nuts on the head flange.
    # No. 1 angles in towards No. 2 to clear the alternator case.
    fasteners=[(-291,584),(-250,631),(-166,584),(-80,631),(-20,584)]
    flange=[(-316,587),(-308,579),(-283,579),(-255,592),(-204,586),
            (-171,579),(-108,586),(-68,592),(-32,579),(-18,579),(-10,586),
            (-10,615),(-20,627),(-77,636),(-129,632),(-163,621),
            (-211,632),(-252,636),(-295,629),(-312,614)]
    outline=Polygon(flange).buffer(3,resolution=6)
    for y,z in fasteners:
        outline=outline.difference(Point(y,z).buffer(4.5,resolution=4))
    for x,w,mat in [(-895.,2.6,'iron'),(-888.9,10.,'collector')]:
        add(mat,framed(extrude(outline,w),[x,0,0],Y,Z))
    for i,(y,z) in enumerate(fasteners):
        base=np.array([-884.,y,z])
        bolt(g,key,base,X,6.1,'zinc','iron',EX)
        if i in (0,4):
            add('iron',lathe(base,X,[(4.,-10.4),(4.,9.2),(3.1,10.1)],14))
    primaries=[
        [(-884.4,-276,610),(-854,-272,607),(-821,-261,594),(-789,-239,564),
         (-769,-219,520),(-762,-199,465),(-770,-181,417),(-780,-174,390),(-785,-173,374.7)],
        [(-884.4,-206,610),(-855,-201,607),(-832,-193,582),(-825,-184,534),
         (-830,-170,484),(-838,-150,439),(-842,-135,397),(-842,-132,374.7)],
        [(-884.4,-123,610),(-855,-123,608),(-832,-119,585),(-825,-111,532),
         (-830,-100,480),(-838,-95,434),(-842,-94,397),(-842,-94,374.7)],
        [(-884.4,-39,610),(-856,-39,609),(-820,-50,597),(-790,-67,568),
         (-769,-91,522),(-762,-110,466),(-770,-126,416),(-780,-134,390),(-785,-135,374.7)]]
    for i,path in enumerate(primaries):
        d=unit((-13,0,-41)) if i in (0,3) else -Z
        add('headerOxide',_run(path,17.35,X,d,5,28))
        add('weld',_bead(np.array(path[0])+X*.8,X,17.7,1.9,i,36))
    for i,(cx,cy,dx) in enumerate([(-785,-154,-13),(-842,-113,0)]):
        c=np.array([cx,cy,375.])
        axis=unit((dx,0,-41))
        length=np.hypot(dx,41.)
        add('collector',_merge(c,axis,length,19.,17.35,18.75,lip=True))
        add('graphite',cylinder(c+.61*axis*length,c+.65*axis*length,16.98,36))
        for s in (-1,1):
            add('weld',_bead(c+19*s*Y,axis,17.5,1.26,i+s,36))
        add('weld',_bead(c+axis*length,axis,18.67,1.36,i,40))
    key=HEADER+'Secondaries'
    # Centre lines fitted to 163 and 166. The lower leg crosses in front
    # of the other leg in projection while staying clear of it in 3D.
    secondaries=[
        [(-797.9,-154,334.3),(-805,-153,305),(-823,-142,270),(-854,-118,239),
         (-897,-91,225),(-943,-80,214),(-975,-59,208),(-1006,-23,206.8),
         (-1035,-7.8,206.1),(-1052,-8.2,206.1),(-1073,-19.4,206.9),
         (-1091.8,-47.7,209.8),(-1108.6,-73,216.5),(-1132.2,-87.1,225),
         (-1150,-89.9,227.8),(-1160.3,-90,228)],
        [(-842,-113,334.3),(-845,-113,308),(-857,-112,289),(-882,-110,277),
         (-918,-106,268),(-945,-104,260.5),(-978,-81,259.3),(-1012.7,-44.1,260.),
         (-1046.6,-27.9,261.),(-1079.8,-19.3,259.7),(-1099,-23,254.),
         (-1122.2,-39.5,239.6),(-1149.7,-49.6,228.5),(-1160.3,-50,228)]]
    for i,path in enumerate(secondaries):
        first=unit((-13,0,-41)) if not i else -Z
        add('headerTint' if not i else 'headerOxide',_run(path,18.75,first,-X,6,36))
    c=JOINT+49*X
    add('collector',_merge(c,-X,42.7,20.,18.75,24.5))
    for s in (-1,1):
        add('weld',_bead(c+20*s*Y,X,18.8,1.23,s,60))
    add('weld',_bead(JOINT+7.7*X,X,24.6,1.92,1,56))

    # Sliding two-ear flange and graphite donut, one spring-loaded bolt
    # on each side. The ears are clocked so the LH spring clears the Y.
    key=MID+'Flange'
    p=JOINT
    across=37*Y+21.5*Z
    joint=LineString([(-37,-21.5),(37,21.5)]).buffer(12.8,resolution=8).union(
        Point(0,0).buffer(31.3,resolution=12)).convex_hull
    for s in (-1,1):
        joint=joint.difference(Point(37*s,21.5*s).buffer(5.1,resolution=5))
    add('iron',cylinder(p+X*6.9,p-X*15,23.7,36))
    for x in (4.,-11):
        add('flange',framed(_plate(joint,6.),p+X*x,Y,Z))
    add('graphite',lathe(p,X,[(25,-8.5),(28,-7.8),(29.1,-6),(28.,-.4),(26.,1.4)],36))
    add('weld',_bead(p-14.7*X,X,23.6,1.8,1,44))
    for s in (-1,1):
        a=p+across*s
        add('iron',lathe(a,X,[(3.7,-23.8),(4.8,-22.6),(4.8,29.3)],18))
        for x in (7.4,27.8):
            add('flange',lathe(a+x*X,X,[(10.,-.8),(11.,-.3),(11.,.6),(10.,1.1)],26))
        bolt(g,key,a+28.5*X,X,8.2,'iron','flange',EX)
        bolt(g,key,a-14*X,-X,7.6,'iron','flange',EX)
        spring(g,key,a+8.9*X,a+26.1*X,8.55,1.68,4.1,'flange',sides=8,res=17,pivot=EX)


def oxygen(g):
    """TRD catalog p. 16 shows a sensor fitting on the early MR2 header.
    The seat and retaining tab sit on the doorward side of the first Y.
    """
    key=HEADER+'FourToTwo_OxygenSensor'
    def add(mat,m):g.part(key,mat,m,EX)
    p=np.array([-790.,-187.,356.])
    d=unit((.32,-1.,.32))
    add('weld',_bead(p,d,11.8,1.35,0,30))
    add('collector',lathe(p,d,[(10.,-9.),(12.,-7.),(12.,5.),(11.,6.)],26))
    add('zinc',lathe(p,d,[(10.,5.8),(11.,6.5),(11.,7.5),(10.,8.1)],24))
    add('iron',lathe(p,d,[(10.,8),(12.,9),(12.,19),(10.,20)],6))
    add('steel',lathe(p,d,[(9.,19.),(9.5,20.),(9.5,22.),(8.,23.),(8.,29.),
                (7.,30.),(7.,38.),(7.5,39.),(7.5,42.),(7.,43.)],20))
    add('rubber',lathe(p,d,[(6.3,42.),(6.7,44.),(5.5,50.),(4.,54.),(3.2,58.)],18))
    end=p+57*d
    add('graphite',tube([end,end+11*d,(-767,-270,398),(-755,-267,440),
                         (-749,-253,490),(-741,-249,532),(-766,-239,572),
                         (-813,-228,604),(-856,-243,624)],2.3,10,5))
    add('rubber',box((-859,-242,626),(16,11,9),1.8,2))
    add('iron',box((-873,-243,626),(16,14,2),.9,1))
    add('iron',box((-881,-244,630),(2,15,10),.9,1))


def _skin_rings(p,stations,n=48):
    """Sections of the two stamped catalyst halves, circular at both necks."""
    rings=[]
    a=np.linspace(0,math.tau,n,endpoint=False)
    for y,rx,rz,k in stations:
        def curve(q):return np.sign(q)*np.abs(q)**k
        rings.append(p+y*Y+rx*curve(np.cos(a))[:,None]*X+rz*curve(np.sin(a))[:,None]*Z)
    return loft(rings)


def _identification(g,key,p):
    # Three rows of narrow laser-etched characters visible on the front half
    # of the replacement converter in the high-resolution close-up 165.
    for i,(text,w) in enumerate([('D280-43',31.5),('512004',27.),('12/10',21.5)]):
        m=text3d(text,p+Y*(193.-12.1*i)+X*31.,-X,Y,w,9.3,.24)
        # Follow the exported 48-sided cross section including facet planes.
        angle=np.linspace(0,math.pi/2,13)
        x=np.abs((m.vertices[:,0]-p[0])/65.)
        m.vertices[:,2]-=np.interp(x,np.sin(angle)**.8,46.*np.cos(angle)**.8)+.035
        for glyph in m.split():
            g.part(key,'catalystEtch',glyph,EX)


def _panel(rings):
    """Seal both ends of a curved stamped sheet along its own thickness."""
    n=len(rings[0])//2
    m=loft(rings,caps=False)
    faces=[]
    for offset in (0,len(m.vertices)-2*n):
        for i in range(n-1):
            a=offset+i
            b=offset+2*n-i-1
            faces += [[a,a+1,b],[b,a+1,b-1]]
    m.faces=np.vstack([m.faces,faces])
    m.fix_normals()
    assert m.is_volume
    return m


def converter(g):
    key=MID+'Catalyst'
    def add(mat,m):g.part(key,mat,m,EX)
    path=[(-1222,-70,228),(-1287,-73,230),(-1347,-75,235),(-1410,-66,250),
          (-1478,-48,266),(-1526,-23,273),(-1551,6,275),(-1559,34,275),(-1559,57,275)]
    add('downpipe',_run(path,23.5,-X,Y,6,32))
    p=np.array([-1559.,49.,275.])
    # The donor has a replacement pressed converter, with a folded equatorial
    # seam, smooth forward half and four shallow stampings toward the muffler.
    stations=[(2,23.5,23.5,1.),(11,24.5,24.5,1.),(15,26.,26.,1.),
              (20,32,31,.91),(31,51,39,.84),(40,62,44,.81),
              (47,65,46,.80),(209,65,46,.80),(216,62,44,.81),
              (225,51,39,.84),(236,32,31,.91),(241,26,26,1.),
              (245,24.5,24.5,1.),(255,24,24,1.)]
    add('catalystShell',_skin_rings(p,stations))
    _identification(g,key,p)
    for off in (6.,250.):
        add('weld',_bead(p+off*Y,Y,24.2,1.75,off,40))
    add('flange',lathe(p,Y,[(22,-12),(25,-11),(26,-8),(26,4),(25,7)],28))
    add('weld',_bead(p-10.5*Y,Y,24.3,1.3,0,36))
    # Crimped seam folds out from the two shells instead of a bolted rail.
    for s in (-1,1):
        for k in (-1,1):
            rings=[]
            for y,x,z,e in stations[2:-2]:
                over=min(10,max(2,(x-24)*.46))
                a=p+Y*y+s*x*X+k*Z*.9
                rings.append([a+X*s*i+Z*k*j for i,j in [(-2,-.81),(over-1,-.81),(over,-.34),
                 (over,.31),(over-1,.78),(-2,.78)]])
            add('catalystSeam',loft(rings))
    # Small shallow steps pressed into the shield, visible in plate 162.
    angles=np.linspace(0.,2.15,20)
    rings=[]
    for y,rx,rz,h in [(25,43,35,.6),(33,56,41,1.3),(42,64,45,2),(48,65,46,2),
        (50,65,46,1.6),(52,65,46,3.8),(55,65,46,5.1),(88,65,46,5.1),
        (91,65,46,2.1),(94,65,46,2.1),(97,65,46,5.1),(129,65,46,5.1),
        (132,65,46,2.1),(135,65,46,2.1),(138,65,46,5.1),(171,65,46,5.1),
        (174,65,46,2.1),(177,65,46,2.1),(180,65,46,5.1),(206,65,46,5.1),
        (209,65,46,2.),(214,64,45,2.),(223,56,41,1.3),(231,43,35,.6)]:
        def surf(t):
            return [p+Y*y-X*(rx+t)*np.sin(a)**.8-Z*(rz+t)*np.sign(np.cos(a))*np.abs(np.cos(a))**.8
                    for a in angles]
        rings.append(surf(h)+surf(h-1.6)[::-1])
    add('heatShield',_panel(rings))
    # Short oxidised stub and two distinct flanges and gaskets at the
    # detachable crossover. The bolts point through both ears.
    a=p+Y*332.
    add('downpipe',lathe(p,Y,[(23,250),(24,254),(23.5,260),(23.5,318),(25,325),(25,340)],32))
    face=LineString([(-32.,23.),(32.,-23.)]).buffer(12.5,resolution=7).union(
          Point(0.,0.).buffer(31.,resolution=10)).convex_hull
    for s in (-1,1):
        face=face.difference(Point(32*s,-23*s).buffer(4.5,resolution=5))
    for off,mat in [(-4.4,'downpipe'),(4.4,'silencer')]:
        add(mat,framed(_plate(face,6.6),a+off*Y,X,Z))
    add('graphite',lathe(a,Y,[(30,-1.5),(30.8,-1.),(30.8,1.),(30,1.5)],30))
    add('weld',_bead(a-8.*Y,Y,24.4,1.7,2,36))
    for s in (-1,1):
        q=a+s*(32*X-23*Z)
        add('iron',lathe(q,Y,[(3.7,-18.),(4.2,-17.),(4.2,12.)],16))
        for d in (-Y,Y):
            bolt(g,key,q+7.5*d,d,6.9,'iron','flange',EX)

    # Stamped under-trunk shield. Raised centre ribs and rolled outer edges.
    key=MID+'HeatShield'
    for k in range(2):
        section=[]
        for y in (-392,-380,-255,-248,-230,-112,-95,67,84,219,236,362,376,392):
            h=10 if abs(y)>370 else 0
            x0=-1470.
            points=[(x0,436+h),(-1495,381+h),(-1530,365+h),(-1562,359+h),
                      (-1594,367+h),(-1630,402+h),(-1665,438+h)]
            top=[(x,y,z) for x,z in points]
            section.append(top+[(x,y,z+1.6) for x,y,z in reversed(top)])
        if k==0: add('heatShield',_panel(section))
        else:
            for i in [3,6,9,11]:
                add('heatRib',tube(np.array(section[i][:7])-[0.,0.,1.4],3.2,10,5))
    for y in (-312,0,309):
        q=np.array([-1654.,y,431.])
        add('heatShield',box(q+8.25*Z,(25,31,28.5),4,2))
        bolt(g,key,q-4*Z,-Z,6.6,'zinc','iron',EX)


def boxes(g):
    key=SILENCER+'CrossOver'
    def add(mat,m):g.part(key,mat,m,EX)
    # The long return passes just inboard of the luggage floor's left wall.
    path=[(-1559,387.8,275),(-1559,417,275),(-1567,455,275),(-1595,488,275),
          (-1635,502,274),(-1678,494,271),(-1711,462,269),(-1722,425,268),(-1722,391,268)]
    add('silencer',_run(path,24,Y,-Y,7,32))
    add('weld',_bead((-1559,389,275),Y,24.,1.7,3,40))
    add('weld',_bead((-1722,398,268),Y,24.,1.95,1,44))
    # Folded support visible above the curved pipe in plate 181.
    bracket=np.array([-1739.,485.,269.])
    add('heatRib',box(bracket,(2.3,53,24),1.,1))
    add('heatRib',box(bracket+21*X+25.7*Y,(44,2.4,24),1.,1))
    add('weld',cylinder(bracket-24*Y-10*Z,bracket-24*Y+10*Z,2.,10))
    add('weld',cylinder(bracket+43*X+25*Y-10*Z,bracket+43*X+25*Y+10*Z,2.,10))
    bolt(g,key,bracket+11*Y-1*X,-X,5.6,'silencer','heatRib',EX)
    # Two short interconnecting tubes and two spot-welded bridge strips
    # are visible through the slot between the rolled silencers in 164.
    center=np.array([-1722.,0.,268.])
    for h in (-20.,21.):
        add('iron',cylinder(center-28*Y+h*Z,center+28*Y+h*Z,18.,24))
    for s in (-1,1):
        a=center+s*X*49.
        bridge=box(a,(3.4,51,70),1.4,2)
        add('heatRib',bridge)
        for t in (-1,1):
            add('weld',cylinder(a-1.6*Y+22*t*Z+s*1.1*X,a+1.6*Y+22*t*Z+s*1.1*X,2.1,10))

    key=SILENCER+'RolledShells'
    for s in (-1,1):
        d=Y*s
        # The shallow oval rolled section clears the rear valance return.
        def shell(m):
            m.vertices[:]=center+(m.vertices-center)*np.array([.92,1.,1.04])
            return m
        profile=[(38,20),(64,20),(70,21),(73,24),(74.,28),(74,386),
                 (73,390),(70,392),(64,393),(61,392),(57,391),
                 (45,391),(42,394),(34,395),(28,395)]
        add('silencer',shell(lathe(center,d,profile,64)))
        for offset in (23.,389.):
            a=center+d*offset
            add('heatRib',shell(lathe(a,d,[(72.2,-4.5),(75.,-4.1),(76.4,-3.3),
                 (77.,-2.2),(77.,2.2),(76.4,3.3),(75.,4.1),(72.,4.35)],60)))
        # Bright rolled bead, dark end-cap seal, double-layer lap seam.
        add('weld',shell(_bead(center+d*392.,d,61.,1.2,s,56)))
        seam=center-X*64.8+Z*24.4
        add('heatRib',cylinder(seam+d*26,seam+d*386,1.15,10))
        add('silencer',cylinder(seam-X*1.1+d*26,seam-X*1.1+d*386,1.,10))
        # Pinched-over hanger tabs and stop heads retain each elastomer ring.
        base=center+d*348
        add('heatRib',box(base+Z*77,(34,24,4.4),1.8,2))
        add('iron',_run([base+Z*74,base+Z*85,base+Z*94+d*4,
                         base+Z*97+d*16,base+Z*97+d*57],5.3,Z,d,4,16))
        add('rubber',ring(base+Z*119+d*38,d,23.,8.,30,10))
        add('iron',_run([base+Z*141+d*19,base+Z*141+d*45,
                         base+Z*146+d*57,base+Z*157+d*62,base+Z*179+d*62],5.3,d,Z,4,16))
        for h,o,sign in [(97,56,1),(141,19,-1)]:
            add('iron',lathe(base+Z*h+d*o,d*sign,[(5.5,-1.),(7.,0.),(7.,2.),(5.5,3.)],18))
        mount=base+Z*181.+d*62.
        add('iron',box(mount,(42,26,6.8),2.1,2))
        for offset in (-14.,14.):
            bolt(g,key,mount+offset*X-3.1*Z,-Z,4.15,'heatRib','iron',EX)

    # Preserve the chrome tail ends of the original model and meet their
    # flared seats. The outer pipe drops below the right-hand floor return.
    key=SILENCER+'Outlets'
    paths=[
        [(-1747,-390,266),(-1747,-419,265),(-1752,-446,263),
         (-1773,-471,259),(-1800,-482,257.2),(-1831,-483.36,257.2),(-1872,-483.36,257.2)],
        [(-1697,-390,266),(-1697,-438,264),(-1697,-490,247),
         (-1702,-531,237),(-1727,-563,236),(-1762,-574.36,237),
         (-1807,-574.36,244),(-1844,-574.36,254),(-1872,-574.36,257.2)]]
    for i,(path,y) in enumerate(zip(paths,(-483.36,-574.36))):
        x=path[0][0]
        add('silencer',_run(path,19.5,-Y,-X,7,30))
        add('weld',_bead((x,-394,266),Y,20.,2.1,i,42))
        p=np.array([-1880.,y,257.2])
        add('silencer',lathe(p,-X,[(18.,-18),(20.5,-16),(23.9,-14.5),(29.,-9.),
                                    (33.4,-3.),(35.,-.7),(35.2,1.5)],36))
        add('weld',_bead(p+16.5*X,X,19.7,1.7,i,40))

def build(g):
    for name,color,metallic,rough in [
        ('catalystShell','#977959',.69,.55),('catalystEtch','#a5957d',.41,.63),
        ('catalystSeam','#75614e',.68,.64),
        ('headerTint','#828991',.75,.49),('headerOxide','#8a8179',.71,.48),
        ('collector','#716b66',.73,.54),('weld','#6d6155',.65,.53),
        ('downpipe','#705d54',.55,.61),('flange','#615750',.64,.52),
        ('graphite','#383537',.27,.68),('silencer','#c4c6c3',.69,.49),
        ('heatShield','#bab8ac',.72,.51),('heatRib','#c8c9c0',.79,.4)]:
        g.material(name,color,metallic,rough)
    header(g)
    oxygen(g)
    converter(g)
    boxes(g)
