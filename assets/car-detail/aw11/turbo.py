"""Low-slung period twincharger hardware for the 4A-GZE.

The air and exhaust mouths are shared full-car datums. Internal scroll tapers,
flange patterns, actuating gear and the wheel profiles are visual estimates.
See README.md for the related AW11 installation and period HKS references.
"""
from shapes import *
from foundry import Foundry
from shapely.geometry import Point, LineString, box as rectangle
from shapely.ops import unary_union

# Position on the shaft axis at y=0. Only X and Z in the functions below are
# relative so all axial stations can be read directly against the engine.
ORIGIN = np.array([-798., 0., 410.])
HOT, COLD = -129., -22.
OIL = np.array([0.,-76.,0.])
CAN = np.array([-43.,0.,-95.])
MOUTH = np.array([47.,COLD,104.])


def _part(g, label):
    def put(mat, m):
        return g.part('MR2_Eng_Turbo_'+label, mat, m.apply_translation(ORIGIN), pivot=ENGINE)
    return put


def _polar(a, r=1):
    return r * np.array([math.cos(a),0,math.sin(a)])


def _ellipse(x, y, rx, ry):
    return (np.sqrt((x/rx)**2+(y/ry)**2)-1)*np.minimum(rx,ry)


def _rect(x, y, w, h, r):
    u,v = np.abs(x)-w+r, np.abs(y)-h+r
    return np.hypot(np.maximum(u,0),np.maximum(v,0)) + np.minimum(np.maximum(u,v),0) - r


def _ease(t):
    t = np.clip(t,0.,1.)
    return (3.-2.*t)*t*t


def _annulus(point, d, outside, bore, depth, bevel=.3, n=28):
    b = min(bevel, depth*.44, (outside-bore)*.32)
    return lathe(point,d,[(bore,0),(outside-b,0),(outside,b),(outside,depth-b),
                          (outside-b,depth),(bore+b,depth),(bore,depth-b),(bore,0)],n)


def _stud(put, p, d, r=6., metal='steel', washer=True):
    """Plated bolt, captive washer and lightly chamfered head."""
    p = np.asarray(p)
    if washer:
        put(metal,lathe(p,d,[(1.18*r,-.12),(1.2*r,.2),(1.2*r,1.05),(1.12*r,1.35)],16))
        p = p+1.23*d
    put(metal,lathe(p,d,[(r*.88,-.24),(r,-.025),(r,.59*r),(r*.88,.69*r),
            (r*.826,.71*r),(r*.52,.71*r),(r*.465,.65*r)],6))


def _scroll(cold):
    """Continuous volute with an asymmetric throat and a machined wheel well."""
    yc = COLD if cold else HOT
    end = 16 if cold else -94
    c = Foundry((-80,yc-35,-80),(80,end,90),step=1.13)
    x,y,z = c.pos
    radius = np.hypot(x,z)
    # A growing elliptical section over one revolution ends tangent to the
    # vertical tube. An independent smaller tongue runs under the discharge.
    t = np.mod(np.arctan2(z,x)/math.tau, 1.)
    k = _ease(t)**.64
    mid = 43.+6.2*k if cold else 37.8+2.55*k
    width = 10.9+13.15*k if cold else 11.6+12.4*k
    depth = 14.3+10.2*k if cold else 14.5+9.9*k
    s = _ellipse(radius-mid,y-yc,width,depth)
    a = _ease(z/68.)
    if cold:
        throat = _ellipse(x-(49.2-2.2*a),y-yc,24.05-.05*a,24.5-.5*a)
    else:
        circle = _ellipse(x-(40.35-7.35*a),y-yc,24.+1.2*a,24.4+1.3*a)
        flat = _rect(x-(40.35-7.35*a),y-yc,25.25,25.7,12.)
        throat = circle+(flat-circle)*_ease((z-29.)/51.)
    # Preserve tangency at z=0. Soften the fillet where the smaller branch of
    # the spiral runs into the full-height nozzle on its inside corner.
    fillet = .01 + 5.2*_ease(z/22.)
    stem = np.maximum(throat,-z)
    blend = np.minimum(s,stem) - .25*fillet*np.clip(1.-np.abs(s-stem)/fillet,0.,1.)**2
    c.solid(np.where(z>0,blend,s))
    # Continue the passage around the scroll so a detached boot or flange
    # reveals a hollow curved path instead of a circular or rectangular cap.
    cavity = _ellipse(radius-mid,y-yc,width-4.1,depth-4.6)
    if cold:
        inner = _ellipse(x-(49.2-2.2*a),y-yc,19.95-.05*a,19.9)
    else:
        circle = _ellipse(x-(40.35-7.35*a),y-yc,19.9+1.6*a,19.8+2.2*a)
        flat = _rect(x-(40.35-7.35*a),y-yc,21.5,22.,7.)
        inner = circle+(flat-circle)*_ease((z-29.)/51.)
    inner = np.maximum(inner,-z)
    path = np.minimum(cavity,inner)-.25*fillet*np.clip(1.-np.abs(cavity-inner)/fillet,0.,1.)**2
    passage = np.where(z>0,path,cavity)
    if cold:
        c.line((0,-48,0),(0,-31,0),48.5,46.,blend=4.)
        c.line((0,-40,0),(0,-9,0),46.,39.4,blend=7.)
        c.line((0,-19,0),(0,11.8,0),40.9,34.,blend=6.)
        # Raised pressure tapping offset to clear the compressor inlet boot.
        c.line((49,-7,47),(49,3.55,47),10.,8.17,blend=3.)
        # Thickened webs around the six clamp taps on the back of the bowl.
        for a in range(214,574,120):
            for b in (a,a+52):
                p = _polar(math.radians(b),44.)
                c.line(p-48*Y,p-31*Y,7.65,5.5,blend=2.8)
        c.cut(y+47.)
        c.cut(78.-z)
        # Shape the diffuser clearance against the complete six-plus-six wheel.
        bore = np.interp(y,[-21.,-8.3,-7.,-4.,0.,6.,11.,14.],
                          [36.35,36.35,33.8,29.3,26.8,25.35,24.96,24.96])
        c.cut(np.maximum(radius-bore,-20.4-y))
        c.cut(passage)
        c.cut(np.maximum(radius-41.,np.maximum(-18.9-y,y+9.7)))
    else:
        c.line((0,-156,0),(0,-135,0),32.,37.,blend=5.)
        c.line((0,-149,0),(0,-103,0),35.,43.,blend=4.)
        c.line((0,-117,0),(0,-103,0),39.,44.,blend=4.)
        c.line((-12,-138,-47),(-41,-138,-47),11.,8.7,blend=4.)
        # Radiused shoulders land on the two exhaust flanges.
        shoulder = _rect(x-33,y+129,28.,28.4,15.7)
        c.solid(np.maximum(shoulder,np.abs(z-81.1)-3.),blend=3.8)
        for bx in (8,58):
            for by in (-156,-102):
                c.line((bx,by,72.),(bx,by,83.),5.12,5.12,cut=True)
        c.line((0,-157.,0),(0,-149.,0),33.5,32.2,blend=2.3)
        for a in (90,210,330):
            q = _polar(math.radians(a),37.)
            c.line(q-156.*Y,q-145.*Y,8.,6.15,blend=3.7)
            # Leave a cast web between the blind thread and the gas path.
            c.line(q-160.*Y,q-151.42*Y,3.98,3.42,cut=True)
        c.cut(y+155.55)
        c.cut(-103.55-y)
        c.cut(80.6-z)
        bore = np.interp(y,[-157.,-151.,-145.,-140.,-137.,-134.],
                           [25.05,25.05,25.3,26.5,29.5,31.8])
        c.cut(np.maximum(radius-bore,y+120.5))
        c.cut(passage)
        c.cut(np.maximum(radius-35.6,np.maximum(-133.4-y,y+123.4)))
    m = c.cast(15300 if cold else 14800,.76)
    return m


def _parting(m, yc, start, end_z, r):
    """Trace the parting bead on the actual outside of the casting."""
    theta = np.linspace(math.radians(start),math.tau,74)
    dirs = np.vstack([[_polar(a) for a in theta],np.tile(X,(16,1))])
    origins = 104*dirs + Y*yc
    origins[-16:,2] = np.linspace(3,end_z,16)
    hit,i,_ = m.ray.intersects_location(origins,-dirs,multiple_hits=False)
    assert len(i)==len(origins)
    pts = hit[np.argsort(i)] - .32*r*dirs
    tangent = trimesh.unitize(np.gradient(pts,axis=0))
    return pipe(pts,tangent,r,n=7)


def _cover(g):
    put = _part(g,'Compressor')
    m = _scroll(True)
    put('turboCast',_parting(m,COLD,76,76.4,.69))
    put('turboCast',m)
    # Lathed bell and rolled retaining lips. The mouths have physical bores.
    put('turboAlloy',lathe([0,0,0],Y,[(24.93,10.),(34.15,10.),(34.3,11.5),
        (34.15,13.4),(33.75,14.2),(33.75,36.4),(34.05,37.4),(34.95,38.35),
        (35.18,39.4),(35.18,41.25),(34.7,42.4),(34.,43.1),(34.,44.2),
        (33.25,45.),(30.1,45.),(29.35,44.4),(28.4,41.2),(26.2,31.4),
        (25.15,23.1),(24.93,17.6),(24.93,10.)],64))
    put('turboAlloy',lathe(MOUTH,Z,[(19.9,-28.),(24.05,-28.),(24.2,-26.),
        (23.95,-24.4),(23.95,-8.),(24.2,-7.2),(25.05,-6.45),(25.3,-5.65),
        (25.3,-4.45),(25.05,-3.6),(24.,-2.4),(24.,-.7),(23.3,0.),
        (20.6,0.),(19.9,-.65),(19.9,-28.)],44))
    put('turboAlloy',ring([0,15.,0],Y,33.83,.34,56,6))
    put('turboAlloy',ring(MOUTH-22.*Z,Z,23.96,.29,44,6))
    put('turboCast',lathe([49,3.06,47],Y,[(8.17,-.29),(8.27,.17),(7.94,.98)],24))


def _turbine(g):
    put = _part(g,'Turbine')
    m = _scroll(False)
    put('turboOxide',_parting(m,HOT,89,79,.78))
    put('turboOxide',m)
    # Inlet plate and matching three-ear discharge. Fasteners on the manifold
    # and downpipe stay with the exhaust system when the engine is removed.
    inlet = rectangle(-25.5,-27.5,25.5,27.5).buffer(11,resolution=6)
    window = rectangle(-14.5,-15,14.5,15).buffer(7,resolution=5)
    for i in (-1,1):
        for j in (-1,1):
            inlet = inlet.difference(Point(25*i,27*j).buffer(4.65,resolution=5))
    inlet = inlet.difference(window)
    for mat,h,z,b in [('turboOxide',9.2,84.6,0.),('turboFlange',.92,89.54,-.48)]:
        put(mat,extrude(inlet.buffer(b,resolution=3),h).apply_translation([33,HOT,z]))
    studs = [tuple(_polar(math.radians(a),37.)[[0,2]]) for a in (90,210,330)]
    plate = unary_union([Point(0,0).buffer(33.5,resolution=12)]+[
                                  Point(*v).buffer(10,resolution=5) for v in studs]).convex_hull
    for v in studs:
        plate = plate.difference(Point(*v).buffer(4.25,resolution=5))
    plate = plate.difference(Point(0,0).buffer(25.,resolution=12))
    for mat,h,y,b in [('turboOxide',8.2,-159.1,0.),('turboFlange',.92,-163.54,-.42)]:
        put(mat,framed(extrude(plate.buffer(b,resolution=3),h),[0,y,0],X,Z))


def _wheel(g, cold):
    """Twisted main and splitter surfaces over curved hub and shroud lines."""
    put = _part(g, 'Impeller' if cold else 'TurbineWheel')
    metal = 'turboBlade' if cold else 'turboWheelSteel'
    # q measures span between the nose/root and the shroud. t follows the
    # meridional contour from the inlet edge to the outermost blade radius.
    def hub(t):
        if cold:
            return 6.+28.96*t**2.12,14.5-29.5*t*(2.-t)
        return 6.8+23.4*t**2,-151.+23.5*t*(2.-t)
    def shroud(t):
        if cold:
            return 24.13+10.85*t**2.45,13.-21.2*t*(2.-t)
        return 23.8+6.46*t**2.6,-152.+18.*t*(2.-t)
    profile = [hub(t) for t in np.linspace(0,1,16)]
    if cold:
        profile += [(34.98,-17.4),(34.43,-18.05),(15.,-18.7),(11.3,-19.05),(9.,-19.51)]
    else:
        profile += [(30.2,-125.6),(29.8,-125.2),(12.,-124.6),(8.2,-122.1)]
    put(metal,lathe([0,0,0],Y,profile,52))
    def vane(theta,short):
        rings = []
        # The return skin tapers towards the shroud. The root overlaps the
        # hub very slightly to avoid an open seam after mesh compression.
        start = .305 if short else 0.
        for u in np.linspace(0.,1.,10 if short else 14):
            ringpts = []
            span = (-.022,.05,.14,.25,.36,.48,.60,.71,.81,.9,.962,.991) if cold else (
                    -.022,.08,.23,.39,.56,.73,.87,.96,.991)
            for q,side in ([(q,-1.) for q in span]+[(1.,0.)]+[(q,1.) for q in span[::-1]]):
                t = start+(1.-start)*(u+.06*max(0.,q)*(1.-q)*(1.-u))
                ri,yi = hub(t)
                rs,ys = shroud(t)
                r = ri+q*(rs-ri)
                y = yi+q*(ys-yi)
                if cold:
                    twist = -.82*t - .12*t*(1.-t)+.67*(q-.52)*(1.-t)**1.64
                else:
                    twist = .94*t - .72*(q-.52)*(1.-t)**1.32
                thick = (.51-.22*q if cold else .75-.29*q)
                if not u:thick *= .71
                if q>.98:thick *= .64
                ringpts.append(_polar(theta+twist+side*thick/r,r)+y*Y)
            rings.append(ringpts)
        # Stitch each pair of edges across the thickness. A fan cap would
        # fill the concave leading edge with a visible flat wedge.
        obj = loft(rings,caps=False)
        w = len(rings[0])
        cap = []
        for j in range(len(span)):
            cap.append([j+1,j,w-1-j])
            if j<len(span)-1:
                cap.append([j+1,w-1-j,w-2-j])
        cap = np.asarray(cap)
        obj.faces = np.vstack((obj.faces,cap,cap[:,::-1]+(len(rings)-1)*w))
        if obj.volume<0:obj.invert()
        put(metal,obj)
    for i in range(12 if cold else 11):
        vane(.19+math.tau*i/(12 if cold else 11),cold and bool(i%2))
    if cold:
        put(metal,lathe([0,0,0],Y,[(5.93,14.3),(5.93,15.95),(5.6,16.3)],32))
        put('turboIron',lathe([0,0,0],Y,[(5.4,16.14),(5.64,16.35),
                (5.64,17.15),(5.3,17.55)],32))
        put('turboIron',lathe([0,0,0],Y,[(5.19,17.48),(5.38,17.8),(5.38,22.),
                (4.72,22.7),(3.48,22.7),(3.2,22.4)],6))
        put('steel',lathe([0,0,0],Y,[(3.18,22.1),(3.18,23.56),(2.87,23.9),
                (1.1,23.9),(.45,23.32)],24))
    else:
        put(metal,lathe([0,0,0],Y,[(6.8,-150.6),(6.3,-152.4),
                (4.85,-153.5),(2.7,-154.1),(1.18,-154.15),(.55,-153.6)],28))


def _clamps(put, cold):
    """Three pairs of curved retainers hold each scroll against the centre."""
    y, d, radius = (-53.,-Y,44.) if cold else (-98.8,Y,38.2)
    for i in range(3):
        start = (214 if cold else 201)+i*120
        angles = np.radians(np.linspace(start,start+52,14))
        arc = np.array([_polar(theta,radius) for theta in angles])
        edge = LineString(arc[:,[0,2]])
        # The lower compressor strap is part of the pressed actuator support.
        if not (cold and i==0):
            plate = edge.buffer(5.8,resolution=5)
            put('turboFlange' if not cold else 'steel',
                framed(extrude(plate,2.38),Y*y+d*1.14,X,Z))
        lock = edge.buffer(4.47,resolution=5)
        put('turboCadmium',framed(extrude(lock,.72),y*Y+2.6*d,X,Z))
        for p in (arc[0],arc[-1]):
            _stud(put,p+y*Y+2.89*d,d,r=5.13,metal='zinc' if cold else 'steel')


def _bearing(g):
    """Cast oil-cooled cartridge, scroll support flanges and feed fittings."""
    put = _part(g,'Cartridge')
    # The hidden shaft also supports the two wheels behind the seal plates.
    put('turboIron',cylinder([0,-124.,0],[0,-17.4,0],3.24,24))
    put('turboIron',lathe([0,0,0],Y,[(43.4,-104.05),(45.1,-103.7),
        (45.35,-103.1),(45.35,-101.48),(44.93,-101.12),(41.,-101.)],52))
    put('turboFlange',lathe([0,0,0],Y,[(43.,-101.36),(44.6,-101.1),
        (44.6,-99.36),(43.96,-98.8),(32.4,-98.8),(31.4,-97.8),
        (30.4,-95.7),(29.2,-95.2)],52))
    put('turboIron',lathe([0,0,0],Y,[(45.5,-48.3),(48.25,-48.15),
        (48.25,-46.86),(47.96,-46.43)],52))
    put('turboAlloy',lathe([0,0,0],Y,[(29.9,-57.1),(31.,-56.8),
        (31.7,-54.4),(33.7,-53.05),(49.55,-53.05),(50.3,-52.36),
        (50.3,-48.82),(49.57,-48.03)],56))
    put('steel',ring([0,-51.8,0],Y,50.16,.33,52,6))
    _clamps(put,True)
    _clamps(put,False)

    c = Foundry((-34,-104,-39),(34,-48,38),step=.86)
    c.line((0,-98.2,0),(0,-54.,0),23.2,24.3)
    c.line((0,-97.,0),(0,-87.,0),28.9,22.64,blend=3.)
    c.line((0,-64.,0),(0,-55.,0),22.8,29.4,blend=3.)
    c.box((0,-76,22.5),(44.9,19.5,20.2),5.,blend=4.)
    c.box((0,-76,-21.5),(50.2,24.,24.),5.,blend=4.)
    c.box((0,-76,0),(41.,21.,51.),6.,blend=4.)
    for sign in (-1,1):
        c.line((18.*sign,-76,0),(26.*sign,-76,0),12.8,10.15,blend=3.)
        c.line((19.6*sign,-76,-23.),(19.6*sign,-76,23.),4.,3.,blend=2.2)
    put('turboBearingCast',c.cast(4870,.94))
    for sign in (-1,1):
        # Cored side bosses are sealed rather than fitted with water lines.
        q = OIL+sign*25.75*X
        put('turboBearingCast',lathe(q,sign*X,[(10.4,-.54),(10.21,.03),(9.75,.65)],20))
        put('turboFlange',_annulus(q+sign*.5*X,sign*X,8.42,5.86,1.36,n=20))
        put('turboIron',lathe(q,sign*X,[(5.93,.36),(5.93,1.15),
                         (5.46,1.63),(2.7,1.63),(2.35,1.35)],16))

    # Machined upper land with the oil feed adaptor and crush washer. The
    # lower return uses a two-hole steel plate with a beaded hose spigot.
    for sign,h,w,r in ((1,32.45,14.4,8.22),(-1,33.3,18.3,8.08)):
        span = LineString([(-w,0),(w,0)]).buffer(r,resolution=6)
        center = Point(0,0).buffer(10. if sign>0 else 12.35,resolution=8)
        land = center.union(span).convex_hull
        q = OIL+h*sign*Z
        put('turboIron',extrude(land,.97).apply_translation(q+.37*sign*Z))
        put('turboFlange' if sign>0 else 'steel',
            extrude(land.buffer(-.44,resolution=4),3.7).apply_translation(q+2.62*sign*Z))
        for x in (-w,w):
            _stud(put,q+4.38*sign*Z+X*x,sign*Z,4.75,'zinc')
    put('copper',_annulus(OIL+36.79*Z,Z,8.56,3.8,1.24,n=24))
    put('turboCadmium',lathe(OIL,Z,[(6.85,37.88),(7.94,38.38),
                            (7.94,42.49),(7.04,43.04)],6))
    put('turboCadmium',lathe(OIL,Z,[(4.9,42.93),(4.9,43.96),(4.,44.72),
        (4.,48.),(4.34,48.31),(4.34,49.51),(4.,49.9),(4.,50.67),
        (3.66,51.),(2.6,51.),(2.35,50.67),(2.35,42.93),(4.9,42.93)],20))
    put('steel',lathe(OIL,-Z,[(11.94,37.58),(11.94,38.9),(10.89,40.23),
        (9.94,41.68),(9.94,54.16),(10.1,54.84),(10.85,55.58),
        (10.85,57.04),(10.,57.86),(10.,60.48),(9.51,61.),(8.35,61.),
        (7.95,60.52),(7.95,37.58),(11.94,37.58)],26))
    put('turboFlange',ring(OIL-38.05*Z,Z,11.86,.75,24,7))


def _thread(put, p, d, radius, pitch, turns):
    """Short exposed end of the threaded adjuster on the control rod."""
    a,b,d = basis(d)
    rings = []
    for t in np.linspace(0.,turns,14*turns+1):
        n = math.cos(math.tau*t)*a+math.sin(math.tau*t)*b
        q = p+pitch*t*d
        rings.append([q+n*(radius+dr)+d*pitch*dz for dr,dz in (
            (-.14,-.38),(.21,-.135),(.21,.135),(-.14,.38))])
    put('steel',loft(rings))


def _support(put):
    """The lower curved retainer continues into the folded actuator bracket."""
    arc = np.array([_polar(math.radians(a),44.) for a in np.linspace(214,266,16)])
    tab = LineString(arc[:,[0,2]]).buffer(5.96,resolution=6)
    feet = LineString([(-57.,-95.),(-29.,-95.)]).buffer(8.9,resolution=6)
    plate = tab.union(feet).convex_hull.difference(Point(0,0).buffer(38.1,resolution=24))
    hole = LineString([(-29.,-57.),(-36.5,-73.5)]).buffer(6.54,resolution=6)
    plate = plate.difference(hole).difference(Point(-43.,-95.).buffer(7.84,resolution=6))
    put('steel',framed(extrude(plate,2.38),-54.14*Y,X,Z))
    lip = hole.buffer(1.81,resolution=4).difference(hole.buffer(.19,resolution=4))
    put('steel',framed(extrude(lip,1.3),-55.81*Y,X,Z))
    # Two short turned edges on the pressed bracket stiffen the long spans.
    for a,b in [((-43.24,-32.),(-62.4,-88.)),((-4.83,-55.76),(-21.09,-89.1))]:
        flange = LineString([a,b]).buffer(1.08,resolution=3)
        put('steel',framed(extrude(flange,5.25),-57.27*Y,X,Z))
    for sign in (-1,1):
        p = CAN-55.28*Y+sign*14.*X
        _stud(put,p,-Y,5.64,'turboCadmium')
        put('steel',lathe(p,-Y,[(2.82,5.2),(2.82,7.87),(2.4,8.38)],14))


def _lever(put):
    # The valve spindle exits a boss in the lower turbine scroll. Descending
    # dog-leg arm and pinned eye remain clear of the three-stud downpipe.
    p = np.array([-41.,-138.,-47.])
    put('turboFlange',lathe(p,-X,[(8.14,-1.),(8.6,-.15),(8.6,1.48),
                                (8.05,1.95),(6.22,1.95),(6.22,4.76)],24))
    centers = [(-138.,-47.),(-134.8,-68.),(-136.,-95.)]
    arm = LineString(centers).buffer(5.45,resolution=5)
    arm = arm.union(Point(*centers[0]).buffer(8.43,resolution=6))
    arm = arm.union(Point(*centers[-1]).buffer(6.88,resolution=6))
    arm = arm.buffer(1.18,resolution=3).buffer(-1.18,resolution=3)
    put('turboFlange',framed(extrude(arm,3.8),-47.5*X,Y,Z))
    put('steel',lathe(p,-X,[(5.53,8.15),(5.53,9.81),(5.1,10.48),(2.1,10.48),
                            (1.76,10.12)],18))
    put('turboFlange',ring(p-10.32*X,X,4.1,.38,16,6))
    q = np.array([-43.,-136.,-95.])
    eye = LineString([(0,0),(8.58,0)]).buffer(6.08,resolution=6)
    put('steel',framed(extrude(eye,4.65),q,Y,Z))
    put('turboIron',lathe(q,-X,[(3.19,-3.36),(3.19,6.12),(4.46,6.22),
                               (4.46,7.38),(4.04,7.87)],18))
    put('steel',lathe(q,-X,[(3.76,7.71),(3.76,8.44),(3.27,8.92),
                             (1.35,8.92),(.96,8.37)],18))
    put('steel',_annulus(q+2.18*X,X,5.35,2.95,1.12,.24,18))
    put('turboIron',cylinder(q+X*3.,q+X*5.96,2.71,16))
    # Split retaining clip with two independent projecting eyes.
    outer = Point(0,0).buffer(4.65,resolution=6)
    clip = outer.difference(Point(0,0).buffer(2.55,resolution=6))
    clip = clip.difference(rectangle(-6.,-.86,0,.86))
    for z in (-1.84,1.84):
        dot = Point(-4.25,z)
        clip = clip.union(dot.buffer(1.42,resolution=4)).difference(dot.buffer(.61,resolution=3))
    put('turboIron',framed(extrude(clip,.97),q+3.89*X,Y,Z))


def _actuator(g):
    """Plated diaphragm can beneath the compressor, adjustable rod and line."""
    put = _part(g,'Wastegate')
    _support(put)
    # Two spun halves capture a diaphragm under a folded annular seam.
    put('steel',lathe(CAN,Y,[(18.,-53.2),(19.65,-53.02),(20.23,-52.36),
            (20.23,-50.35),(19.65,-49.9)],32))
    put('turboCadmium',lathe(CAN,Y,[(19.3,-50.06),(20.79,-49.42),
        (23.81,-46.61),(24.65,-45.14),(24.91,-43.95),(24.91,-25.15),
        (25.3,-24.39),(27.68,-23.85),(28.13,-23.22),(28.13,-22.05),
        (27.7,-21.55)],38))
    put('turboIron',lathe(CAN,Y,[(27.3,-21.94),(27.36,-20.47)],36))
    put('turboCadmium',lathe(CAN,Y,[(27.5,-20.6),(28.04,-20.06),
        (28.04,-19.35),(27.7,-18.96),(25.41,-18.53),(25.05,-17.84),
        (25.05,-3.96),(24.89,-3.07),(24.11,-2.16),(23.46,-1.62),
        (23.95,-.78),(24.04,.05),(23.63,.8),(22.55,1.32),
        (13.22,1.32),(12.48,.93),(11.3,-1.4),(10.7,-1.95),
        (7.51,-1.95),(7.13,-1.45),(6.74,-.45)],38))
    put('steel',ring(CAN-20.95*Y,Y,27.23,.57,38,7))
    put('steel',lathe(CAN,Y,[(6.73,-.84),(6.7,-.02),(6.15,.42),(3.16,.5)],26))
    # Rod guide, dust seal and the threaded length between two smooth shanks.
    put('steel',lathe(CAN,-Y,[(7.35,52.3),(7.58,53.42),(6.36,54.46),
       (6.36,58.4),(6.74,58.95),(6.74,60.22),(6.17,60.74)],20))
    put('rubber',_annulus(CAN-60.61*Y,-Y,5.48,2.88,1.73,n=20))
    put('steel',lathe(CAN,-Y,[(3.05,59.),(3.05,85.64),(2.68,86.2),(2.68,101.)],18))
    _thread(put,CAN-86.63*Y,-Y,2.68,.97,9)
    put('turboCadmium',lathe(CAN,-Y,[(4.89,95.03),(5.71,95.5),
                (5.71,99.81),(4.95,100.22)],6))
    put('steel',lathe(CAN,-Y,[(4.13,100.04),(4.78,100.56),(4.78,121.09),
            (4.48,121.99),(3.96,122.61),(3.96,128.35)],18))
    _lever(put)

    # Offset side nipple and elbow on the scroll. Short spring clips wrap
    # around each end of the pressure hose and enter the fitting slightly.
    put('turboCadmium',lathe(CAN-10.72*Y,X,[(6.04,23.89),(6.04,25.39),
        (5.37,26.06),(3.42,26.61),(3.21,27.07),(3.21,39.6)],20))
    # The pressure port on the T04B cover sits just below the discharge
    # sleeve. A compact banjo turns the small hose away from the water pipe.
    tap = np.array([49.,8.55,47.])
    put('turboCadmium',lathe(tap,Y,[(6.72,-4.82),(6.72,-4.02),
            (6.28,-3.96),(6.83,-3.35),(6.83,3.31),(6.4,3.97),(6.4,4.51)],20))
    put('steel',lathe(tap,Y,[(4.94,4.26),(5.47,4.67),(5.47,6.1),
            (4.84,6.36),(1.6,6.36),(1.4,6.23)],6))
    put('turboCadmium',lathe(tap,-Z,[(3.38,5.45),(3.4,9.4),(3.16,9.68),
                                        (3.16,16.)],16))
    path = [(49,8.55,36),(49,8.55,29),(49.1,9.74,16),(49.55,11.86,-6),
            (46,14.,-31),(40.1,15.4,-54),(31.,10.,-74),(21.,-.2,-89),
            (7,-9.6,-94.62),(-2.8,-10.72,-95),(-9.5,-10.72,-95)]
    put('hose',tube(path,4.37,12,5))
    for p,d,n in ((tap-14.4*Z,-Z,X),(np.array([-6.1,-10.72,-95]),X,-Z)):
        put('steel',_annulus(p-1.42*d,d,4.93,4.24,2.84,.22,20))
        side = np.cross(d,n)
        for sign in (-1,1):
            a = p+4.38*n+sign*1.35*side
            put('steel',cylinder(a,a+n*2.85+side*.4*sign,.87,8))


def build(g):
    g.material('turboCast','#bdbdb7',.65,.48)
    g.material('turboAlloy','#d3d2c9',.79,.32)
    g.material('turboOxide','#6d594e',.53,.61)
    g.material('turboFlange','#8e7e71',.67,.43)
    g.material('turboBlade','#d0d5d9',.87,.285)
    g.material('turboWheelSteel','#685e59',.68,.51)
    g.material('turboIron','#504a46',.69,.55)
    g.material('turboBearingCast','#524b44',.57,.58)
    g.material('turboCadmium','#b7ab8b',.79,.36)
    _cover(g)
    _turbine(g)
    _bearing(g)
    _actuator(g)
    _wheel(g,True)
    _wheel(g,False)
