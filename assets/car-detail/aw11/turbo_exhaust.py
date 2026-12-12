"""Offset four-runner manifold and the turbine-to-catalyst connection.

The HKS 4A-GE casting photo (Rollaclub, 2007) locates the paired runners and
machined pad. The modified New Zealand AW11 shows a low turbine, quick-clamp
downpipe, heat-stained weld and a dimpled shield. Fit, bends and the sensor
route are estimates for this twincharged installation, in real millimetres.
"""
from shapes import *
from fittings import bolt
from foundry import Foundry
from exhaust import EX, JOINT, _bead, _plate
from shapely.geometry import Polygon, Point, LineString, box as rect
from shapely.ops import unary_union

HEADER = 'MR2_Exh_Turbo_Header'
DOWN = 'MR2_Exh_Turbo_Downpipe'
INLET = np.array([-765., -129., 500.])
OUTLET = np.array([-798., -164., 410.])
SCREWS = [(-291.,584.),(-250.,631.),(-166.,584.),(-80.,631.),(-20.,584.)]
PORTS = np.array([-276.,-206.,-123.,-39.])
BRANCHES = [
    [(-887.,-276.,610.),(-853.,-275.,608.),(-820.,-264.,594.),(-797.,-245.,577.),
     (-780.,-216.,563.),(-769.,-183.,555.),(-763.,-154.,554.),(-762.,-132.,554.)],
    [(-887.,-206.,610.),(-857.,-206.,607.),(-837.,-202.,591.),(-826.,-187.,573.),
     (-806.,-167.,558.),(-787.,-150.,552.),(-767.,-133.,548.)],
    [(-887.,-123.,610.),(-852.,-123.,608.),(-831.,-123.,595.),(-813.,-123.,573.),
     (-791.,-122.,557.),(-770.,-122.,548.)],
    [(-887.,-39.,610.),(-848.,-39.,608.),(-821.,-41.,593.),(-798.,-54.,574.),
     (-779.,-77.,558.),(-768.,-100.,550.),(-766.,-122.,548.)]]
PIPE = [(-798.,-174.4,410.),(-797.,-187.,408.4),(-793.,-201.,400.),(-788.,-211.,386.),
        (-788.,-215.,369.),(-795.,-210.,341.),(-805.,-194.,310.),(-822.,-169.,278.),
        (-854.,-135.,249.),(-903.,-105.,222.),(-948.,-80.,222.),(-981.,-51.,225.),
        (-1018.,-24.,226.),(-1052.,-17.,228.),(-1083.,-25.,228.),(-1111.,-48.,228.),
        (-1142.,-66.,228.),(-1170.,-70.,228.),(-1202.2,-70.,228.)]


def _clean_edges(mesh):
    """Collapse subpixel slivers before 17-bit Draco position quantization."""
    edges = mesh.edges_unique[mesh.edges_unique_length < .011]
    if not len(edges):
        return mesh
    parent = np.arange(len(mesh.vertices))
    for a,b in edges:
        parent[parent==parent[b]] = parent[a]
    clean = trimesh.Trimesh(mesh.vertices,parent[mesh.faces],process=False)
    clean.update_faces(clean.nondegenerate_faces())
    clean.remove_unreferenced_vertices()
    assert clean.is_volume and clean.euler_number==mesh.euler_number
    return clean


def _curve(path, first, last):
    pts = np.asarray(path,float)
    arc = np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
    spline = CubicSpline(arc,pts,bc_type=((1,unit(first)),(1,unit(last))))
    return spline, arc[-1]


def _casting():
    """Blend the four outer bends and core prints separately to keep a bore."""
    lo, hi, step = (-893,-308,492), (-727,-5,650), 1.38
    outer = Foundry(lo,hi,step)
    core = Foundry(lo,hi,step)

    def swept(centres, radii):
        # Restrict each local segment to its support neighbourhood. The
        # inner mould also enters the half-round bosses at the head face.
        field = np.full_like(outer.distance, 1000.)
        for a,b,r,s in zip(centres,centres[1:],radii,radii[1:]):
            pad = max(r,s)+14.
            start = np.maximum(0,np.floor((np.minimum(a,b)-pad-lo)/step)).astype(int)
            end = np.ceil((np.maximum(a,b)+pad-lo)/step).astype(int)
            idx = tuple(slice(i,j) for i,j in zip(start,end))
            p = [axis.ravel()[sl]-np.float32(v) for axis,sl,v in zip(outer.pos,idx,a)]
            delta = np.meshgrid(*p,indexing='ij',sparse=True)
            direction = (b-a).astype('f')
            t = np.clip(sum(v*w for v,w in zip(delta,direction))/(direction@direction),0.,1.)
            distance = np.sqrt(sum((v-t*w)**2 for v,w in zip(delta,direction)))-r-(s-r)*t
            np.minimum(field[idx],distance,out=field[idx])
        return field

    for branch in BRANCHES:
        spline,length = _curve(branch,X,np.subtract(branch[-1],branch[-2]))
        t = np.linspace(0,length,math.ceil(length/4.2))
        points = spline(t)
        radii = np.interp(t/length,[0,.12,.25,.64,.96],[22.75,20.72,20.35,21.21,23.18])
        outer.solid(swept(points,radii),blend=10.4)
        core.solid(swept(points,np.minimum(16.25,radii-4.9)),blend=5.8)
    outer.box(INLET+Z*31.,[50.7,51.7,53.8],10.75,8.5)
    core.box(INLET+Z*27.8,[43.08,44.08,56.],7.28,7.5)
    x,y,z = outer.pos
    # Plane the lands after the four ports have become one collector.
    outer.cut(x+886.44)
    outer.cut(z-510.55)
    # Four nut pockets follow the stud positions at the turbine seat.
    for u in (-25.,25.):
        for v in (-27.,27.):
            p = INLET+u*X+v*Y
            outer.line(p+8.*Z,p+21.05*Z,8.05,rounded=True,cut=True)
    outer.cut(core.distance)
    mesh = _clean_edges(outer.cast(samples=33400,soften=1.09))
    assert mesh.body_count==1 and mesh.is_volume
    return mesh


def _stud(g,key,point,normal,span):
    """Thread end, washer, hex nut and the short projecting pilot."""
    add = lambda mat,m: g.part(key,mat,m,EX)
    a = unit(normal)
    p = np.asarray(point)
    add('iron',lathe(p,a,[(3.36,-span),(3.93,-span+.62),
                           (3.93,9.3),(3.43,10.06)],18))
    add('hotFastener',lathe(p,a,[(4.,-.13),(7.22,-.13),(7.38,.22),
            (7.38,1.04),(7.,1.35),(4.,1.35),(4.,-.13)],20))
    add('hotNut',lathe(p,a,[(3.74,1.24),(6.16,1.24),(7.17,1.93),
              (7.17,6.32),(6.34,7.08),(3.82,7.08),(3.74,1.24)],6))
    for h in (7.45,8.54):
        add('hotFastener',ring(p+a*h,a,3.98,.17,16,5))


def _head(g):
    key = HEADER+'_Head'
    add = lambda mat,m: g.part(key,mat,m,EX)
    # Toyota EM-61 shows three cap screws and two studs at the end pads.
    perimeter = [(-316,587),(-308,579),(-283,579),(-255,592),(-204,586),
            (-171,579),(-108,586),(-68,592),(-32,579),(-18,579),(-10,586),
            (-10,615),(-20,627),(-77,636),(-129,632),(-163,621),
            (-211,632),(-252,636),(-295,629),(-312,614)]
    plate = Polygon(perimeter).buffer(3,resolution=4)
    for y,z in SCREWS:
        plate = plate.difference(Point(y,z).buffer(4.5,resolution=4))
    for y in PORTS:
        plate = plate.difference(Point(y,610.).buffer(16.26,resolution=7))
    add('graphite',framed(extrude(plate,2.6),[-895.,0,0],Y,Z))
    add('hotCasting',framed(_plate(plate,10.,.79),[-888.9,0,0],Y,Z))
    for i,(y,z) in enumerate(SCREWS):
        p = np.array([-884.,y,z])
        if i in (0,4):
            _stud(g,key,p,X,12.36)
        else:
            add('iron',cylinder(p-X*12.36,p+X*1.76,3.95,14))
            bolt(g,key,p,X,5.92,'hotFastener','iron',EX)
    key = HEADER+'_CastRunners'
    body = _casting()
    add('hotCasting',body)
    _casting_seam(g,body)
    _shield(g)


def _casting_seam(g,body):
    """Short mould witness running round the swept outside of the runners."""
    from trimesh.ray.ray_pyembree import RayMeshIntersector
    intersector = RayMeshIntersector(body)
    for branch,side in [(BRANCHES[0],1.),(BRANCHES[-1],-1.)]:
        spline,length = _curve(branch,X,np.subtract(branch[-1],branch[-2]))
        t = np.linspace(8.,length-18.,58)
        n = trimesh.unitize(np.cross(spline(t,1),Z))*side
        hit,idx,_ = intersector.intersects_location(spline(t)+n*35.,-n,multiple_hits=False)
        if len(hit)!=len(t):
            raise ValueError('Casting witness left the outside wall')
        points = hit[np.argsort(idx)]-.28*n
        g.part(HEADER+'_CastRunners','hotCasting',
               pipe(points,trimesh.unitize(np.gradient(points,axis=0)),.72,7),EX)


def _shield(g):
    """Two-point dimpled foil over the outer pair, underneath the sleeved lead."""
    key = HEADER+'_Deflector'
    add = lambda mat,m: g.part(key,mat,m,EX)
    profile = [(-856.,0.,634.1),(-839.,0.,634.),(-822.,0.,628.),
               (-804.,0.,619.),(-785.,0.,605.),(-767.,0.,585.)]
    curve,length = _curve(profile,X,unit([1.,0.,-1.42]))
    rows,cols = 60,32
    s = np.linspace(0.,length,rows+1)
    t = np.linspace(-252.,-193.,cols+1)
    def place(s,y):
        normal = unit(np.cross(curve(s,1),Y))
        return curve(s)+y*Y,normal
    rings = []
    for i,station in enumerate(s):
        p,n = place(station,0.)
        j = np.arange(cols+1)
        edge = np.minimum(np.minimum(i,rows-i),np.minimum(j,cols-j))
        fade = np.clip((edge-1.)/2.,0.,1.)
        # Stagger the peaks to pick up a glancing highlight across the sheet.
        pattern = .73*fade*np.cos(i*math.pi/2)*np.cos(j*math.pi/2)
        pinch = 5.2*np.maximum(0.,1.-min(i,rows-i)/4.)**2
        y = t + pinch*np.linspace(1.,-1.,cols+1)
        top = p+y[:,None]*Y+pattern[:,None]*n
        bottom = top-(1.14+.42*(edge==0))[:,None]*n
        rings.append(np.vstack([top,bottom[::-1]]))
    add('turbineShield',loft(rings))
    for j in (0,cols):
        points = np.array([r[j] for r in rings])-.52*Z
        add('turbineBand',pipe(points,trimesh.unitize(np.gradient(points,axis=0)),1.12,8))
    # Stand-offs are welded to the casting. The heads bear on the upper foil.
    for s,y,depth in [(13.4,-206.,10.6),(81.,-219.,24.6)]:
        p,n = place(s,y)
        add('hotCasting',lathe(p,n,[(7.78,-depth),(7.22,-depth+2.6),
               (6.84,-2.14),(5.8,-1.03)],18))
        add('iron',cylinder(p-5.*n,p+1.67*n,3.54,16))
        bolt(g,key,p+.32*n,n,5.04,'hotFastener','hotFlange',EX)


def _inlet(g):
    key = HEADER+'_TurbineSeat'
    add = lambda mat,m: g.part(key,mat,m,EX)
    flange = rect(-25.5,-27.5,25.5,27.5).buffer(11.,resolution=6)
    opening = rect(-14.5,-15.,14.5,15.).buffer(7.,resolution=6)
    flange = flange.difference(opening)
    for x in (-25.,25.):
        for y in (-27.,27.):
            p = INLET+X*x+Y*y
            flange = flange.difference(Point(x,y).buffer(4.65,resolution=4))
            _stud(g,key,p+11.9*Z,Z,21.85)
    add('hotSeal',framed(extrude(flange,1.32),INLET+.61*Z,X,Y))
    add('hotCasting',framed(_plate(flange,10.84,1.1),INLET+6.53*Z,X,Y))


def _outlet(g):
    key = DOWN+'_TurbineSeat'
    add = lambda mat,m: g.part(key,mat,m,EX)
    lobes = [Point(0.,0.).buffer(33.5,resolution=12)]
    holes = [Point(0.,0.).buffer(25.,resolution=12)]
    for deg in (90.,210.,330.):
        a = math.radians(deg)
        x,z = 37*math.cos(a),37*math.sin(a)
        lobes.append(Point(x,z).buffer(10.,resolution=5))
        holes.append(Point(x,z).buffer(4.25,resolution=4))
        _stud(g,key,OUTLET+X*x+Z*z-10.43*Y,-Y,19.36)
    face = unary_union(lobes).convex_hull.difference(unary_union(holes))
    add('hotSeal',framed(extrude(face,1.14),OUTLET-.54*Y,X,Z))
    add('hotFlange',framed(_plate(face,9.5,.9),OUTLET-5.77*Y,X,Z))


def _pipe(g):
    key = DOWN+'_Bend'
    add = lambda mat,m: g.part(key,mat,m,EX)
    spline,length = _curve(PIPE,-Y,-X)
    t = np.linspace(0.,length,129)
    pts = spline(t)
    tangent = trimesh.unitize(spline(t,1))
    u,v = frames(tangent)
    angles = np.arange(36)*math.tau/36
    ring_dir = np.cos(angles)[None,:,None]*u[:,None]+np.sin(angles)[None,:,None]*v[:,None]
    radius = np.interp(t,[0.,30.,90.,length-84.,length-34.,length],[27.65,27.5,28.,28.,24.6,24.5])
    def section(k,diameter):
        return pts[k,None]+diameter[k,None,None]*ring_dir[k]
    inner = radius-np.interp(t,[0.,41.,90.,length],[2.65,2.36,1.72,1.84])
    shell = loft(section(slice(None),radius-.22))
    seat,axis = _sensor(g,spline,shell)
    tip_hole = cylinder(seat-axis*13.4,seat+axis*11.2,8.45,24)
    # Continuous open tubing, with heat-stained circumferential joints.
    # Return the two walls over short buried lands beneath each bead.
    cuts = [0,10,57,99,len(t)-1]
    colors = ('hotFlange','hotPipe','turbineHeat','hotPipe')
    for i,(lo,hi) in enumerate(zip(cuts,cuts[1:])):
        k = slice(lo,hi+1)
        outer = section(k,radius)
        bore = section(k,inner)
        if i:
            outer[0] -= tangent[lo]*.15
            bore[0] -= tangent[lo]*.15
            add('weld',_bead(pts[lo],tangent[lo],radius[lo]+.17,1.12,i,48))
        segment = loft(np.concatenate([outer,bore[::-1]]),closed=True)
        if i==1:
            segment = _clean_edges(segment.difference(tip_hole,engine='manifold'))
        add(colors[i],segment)
    _joint(g,spline)
    add('weld',_bead(JOINT+7.86*X,X,24.63,1.86,1,52))
    add('weld',_bead(OUTLET-11.05*Y,Y,27.86,1.17,2,52))


def _joint(g,spline):
    """Two turned lips, their retaining strap and the tangential T-bolt."""
    key = DOWN+'_QuickClamp'
    add = lambda mat,m: g.part(key,mat,m,EX)
    s = 199.
    p = spline(s)
    normal = unit(spline(s,1))
    u = unit(np.cross(normal,Z))
    v = np.cross(normal,u)
    u,v = -v,u
    for side in (-1,1):
        a = side*normal
        add('turbineHeat',lathe(p,a,[(27.22,.16),(32.6,.16),(32.6,2.4),
                 (30.92,5.08),(30.,5.72),(29.2,11.86),(28.52,12.76),
                 (26.77,12.76),(27.22,.16)],44))
        # A blue-brown transition on both sides of the raised weld.
        add('turbineBlue',lathe(p,a,[(26.72,12.51),(28.76,12.51),
                    (28.67,15.95),(28.32,16.33),(26.86,16.33),(26.72,12.51)],48))
        add('weld',_bead(p+a*12.54,a,28.96,1.42,side,48))
    add('hotSeal',lathe(p,normal,[(27.75,-.26),(31.55,-.26),(31.55,.26),
                                         (27.75,.26),(27.75,-.26)],40))
    profile = [(31.93,-3.16),(30.43,-6.82),(31.76,-7.4),(33.75,-3.78),
               (34.08,-2.),(34.08,2.),(33.75,3.78),(31.76,7.4),(30.43,6.82),(31.93,3.16)]
    arc = np.linspace(.215,math.tau-.215,56)
    # Triangulate the two concave cut edges of the folded V section.
    def sweep(a,points):
        n = math.cos(a)*u+math.sin(a)*v
        return [p+n*r+normal*h for r,h in points]
    bands = [loft([sweep(a,profile) for a in arc],caps=False)]
    pts,faces = trimesh.creation.triangulate_polygon(Polygon(profile),engine='earcut')
    for a in (arc[0],arc[-1]):
        bands.append(trimesh.Trimesh(sweep(a,pts),faces,process=False))
    band = trimesh.util.concatenate(bands)
    band.merge_vertices()
    band.fix_normals()
    add('turbineBand',band)
    # Folded ends turn out around the two trunnions.
    for side in (-1,1):
        t = side*v
        q = p+u*38.63+t*9.1
        add('turbineBand',framed(box([0.,0.,0.],[8.65,3.15,12.46],1.22,2),
                                  p+u*34.74+t*8.98,u,v))
        add('hotFastener',lathe(q,normal,[(3.7,-7.95),(4.38,-7.62),
                 (4.38,7.62),(3.7,7.95)],20))
    q = p+u*38.63
    add('hotFastener',cylinder(q-14.*v,q+22.64*v,2.45,14))
    add('iron',lathe(q,-v,[(4.4,12.21),(4.81,12.86),(4.81,15.32),(4.26,16.04)],6))
    add('turbineBand',lathe(q,v,[(4.85,12.34),(5.38,12.74),(5.38,13.42),
                                       (4.8,13.78)],18))
    add('hotNut',lathe(q,v,[(4.75,13.51),(5.,14.12),(5.,18.52),(4.12,19.12)],6))
    for h in (19.69,20.65,21.61):
        add('steel',ring(q+h*v,v,2.43,.21,14,5))


def _sensor(g,spline,shell):
    """A two-bolt, four-lead heated probe based on the 234-4051 service part."""
    key = DOWN+'_OxygenSensor'
    add = lambda mat,m: g.part(key,mat,m,EX)
    s = 87.
    center,t = spline(s),unit(spline(s,1))
    d = unit([.66,.745,.13])
    u = unit(t-d*(t@d))
    v = unit(np.cross(d,u))
    p = center+d*31.15
    plate = unary_union([Point(0.,0.).buffer(13.9,resolution=8)]+[
            Point(side*20.,0.).buffer(8.35,resolution=5) for side in (-1,1)]).convex_hull
    plate = plate.difference(Point(0,0).buffer(8.32,resolution=6))
    for side in (-1,1):
        q = p+side*u*20.
        plate = plate.difference(Point(20.*side,0).buffer(4.21,resolution=4))
        _stud(g,key,q+10.56*d,d,8.17)
    # The cast saddle follows the curve of the tube on the inside. The
    # actual probe extends through the open bore into the downpipe.
    saddle = framed(_plate(plate,16.24,.78),p-2.99*d,u,v)
    add('hotFlange',saddle.difference(shell,engine='manifold'))
    add('hotSeal',framed(extrude(plate,.97),p+5.51*d,u,v))
    add('hotFastener',framed(_plate(plate,4.84,.58),p+8.23*d,u,v))
    add('iron',lathe(p,d,[(4.2,-19.23),(5.13,-18.54),(5.34,-5.7),
                 (6.84,-5.43),(7.22,-3.8),(7.48,5.96),(8.56,6.4),
                 (8.54,10.96),(9.05,11.2),(9.1,13.17),(7.56,13.82)],24))
    add('turbineHeat',lathe(p,d,[(7.35,13.73),(7.52,14.4),(7.52,20.4),
                 (6.2,21.2),(6.16,28.46),(6.55,28.76),(6.55,35.6),
                 (6.02,36.64),(5.9,39.14)],24))
    add('steel',lathe(p,d,[(5.82,38.93),(6.46,39.32),(6.46,40.31),
                 (5.82,40.83),(5.82,43.32),(5.22,43.94),(4.6,44.22),
                 (4.58,50.58),(3.36,51.25)],24))
    for h,r in [(32.3,6.44),(37.9,6.07),(44.8,4.6),(47.86,4.62)]:
        add('turbineBand',ring(p+d*h,d,r,.49,20,6))
    # Crimped boot and the short exposed section of the four wires.
    a = p+51.15*d
    add('graphite',lathe(a,d,[(3.8,-1.),(4.19,.4),(4.1,1.9),(3.64,2.67)],16))
    b = a+d*9.4+Z*2.35
    for i,mat in enumerate(('blue','white','graphite','graphite')):
        j = i*math.tau/4
        f = 1.42*(u*math.cos(j)+v*math.sin(j))
        add(mat,tube([a+f,a+5*d+f,b+f,b+f+Z*3.],1.02,8,4))
    _lead(g,b,d)
    return p,d


def _lead(g,b,d):
    key = DOWN+'_OxygenLead'
    add = lambda mat,m: g.part(key,mat,m,EX)
    path = [b,b+3.46*d+3.2*Z,(-726.,-141.,383.),(-726.,-158.,421.),
            (-729.,-192.,466.),(-732.,-214.,501.),(-741.,-233.,546.),
            (-762.,-238.,595.),(-790.,-237.,628.),(-821.,-237.,644.),
            (-839.,-238.,645.),(-850.,-239.,647.)]
    wrap = tube(path,3.56,n=12,samples=6,ribs=58)
    add('turbineWeave',wrap)
    # One rubber-lined steel clip ties the sleeve to the edge of the foil.
    centres = wrap.vertices[:-2].reshape(-1,12,3).mean(axis=1)
    i = np.argmin(np.abs(centres[:,2]-602.9))
    c = centres[i]
    axis = unit(centres[i+1]-centres[i-1])
    cross = unit(np.cross(Y,axis))
    add('graphite',lathe(c,axis,[(3.12,-6.5),(4.51,-6.5),(5.19,-5.75),
                    (5.19,5.75),(4.51,6.5),(3.12,6.5),(3.12,-6.5)],20))
    add('turbineBand',lathe(c,axis,[(4.87,-4.58),(5.69,-4.58),(5.83,-4.07),
                    (5.83,4.07),(5.69,4.58),(4.87,4.58),(4.87,-4.58)],20))
    add('turbineBand',framed(box([0.,0.,0.],[8.65,13.7,1.79],.63,2),
                                  c-cross*9.5+Y*4.86,axis,Y))
    add('turbineBand',framed(box([0.,0.,0.],[8.65,2.1,5.3],.53,2),
                                  c-cross*7.15,axis,Y))
    q = c-cross*9.21+Y*8.46
    add('hotFastener',lathe(q,cross,[(2.4,-3.15),(2.4,.48),
                            (3.4,.84),(3.4,1.35),(2.3,1.91)],16))
    add('graphite',lathe(b,unit(path[1]-b),[(3.51,-.85),(4.01,-.54),
                  (4.01,4.7),(3.85,5.98),(3.53,6.4)],18))
    p = np.array([-862.,-239.,647.])
    add('graphite',lathe(p,X,[(4.73,11.96),(5.46,12.88),(5.33,15.47),
                 (4.34,16.03),(4.13,18.42),(3.92,19.1)],20))
    add('ivory',box(p,[25.,16.,14.],2.42,3))
    add('ivory',box(p-X*8.2,[4.96,17.92,15.68],2.01,2))
    add('graphite',box(p-X*12.56,[1.34,12.96,10.28],.47,2))
    for y in (-2.96,2.96):
        for z in (-2.4,2.4):
            q = p+Y*y+Z*z
            add('hotFastener',box(q-X*13.19,[.94,1.3,1.75],.3,1))
    add('ivory',box(p+Z*8.03,[14.8,6.97,3.42],.89,2))
    add('hotFastener',box(p-Z*7.68,[16.,14.,2.46],.8,1))
    add('hotFastener',box(p-Z*8.73-12.5*X,[13.7,12.,2.4],.74,1))
    add('hotFastener',box(p-Z*13.84-19.32*X,[6.7,13.,12.36],.94,1))

    # The four-pin mate exits above the bracket, runs behind the distributor
    # and joins the transverse bulkhead loom at the original car datum.
    add('graphite',box(p-17.86*X,[10.7,15.46,12.41],1.6,2))
    add('graphite',box(p-17.24*X+Z*6.3,[7.1,5.73,2.11],.73,2))
    root = np.array([-891.,-229.,656.])
    for i,mat in enumerate(('blue','white','graphite','graphite')):
        off = ((i%2)-.5)*Y*3.1+((i//2)-.5)*Z*2.7
        add(mat,tube([p-X*22+off,p-X*25.8+off+1.6*Z,
                      root+off-3.3*Z,root+off+1.1*Z],1.1,8,4))
    return_run = [root,(-886.,-221.,665.),(-866.,-213.,672.),
                  (-832.,-209.,679.),(-797.,-208.,685.),
                  (-768.,-211.,686.),(-739.,-225.,689.)]
    add('graphite',tube(return_run,3.65,12,6))
    for j in (1,3,5):
        d = unit(np.subtract(return_run[j+1],return_run[j-1]))
        add('graphite',lathe(return_run[j],d,[(3.8,-3.5),(4.21,-3.17),
                                     (4.21,3.17),(3.8,3.5)],14))


def build(g):
    for name,color,metallic,rough in [
        ('hotCasting','#79685b',.58,.65),('hotFastener','#a79c8c',.75,.46),
        ('hotNut','#776553',.65,.49),('hotSeal','#524636',.63,.65),
        ('hotFlange','#776961',.67,.54),('hotPipe','#8b7864',.71,.48),
        ('turbineHeat','#95816e',.78,.51),('turbineBlue','#686b73',.82,.47),
        ('turbineBand','#b8aba0',.79,.36),('turbineWeave','#5c5851',.08,.88),
        ('turbineShield','#b9b3a5',.7,.54),
        ('graphite','#383537',.27,.68),('weld','#6d6155',.65,.53)]:
        g.material(name,color,metallic,rough)
    _head(g)
    _inlet(g)
    _outlet(g)
    _pipe(g)
