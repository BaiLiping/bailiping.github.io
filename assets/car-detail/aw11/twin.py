"""AW11 with a turbo feeding the SC12 and a single cooler after both stages.

The owner's description establishes the turbo feeding the supercharger.
Period HKS installations inform the casting, bypass, exposed tube stack,
welded tanks and clamp colours. Hidden plumbing was routed in this specific
model's free space. These millimetre datums are for rendering and the viewer
air-path illustration, not fabrication dimensions.
"""
from shapes import *
from fittings import coatings, bolt, coupling, worm, clip
from foundry import Foundry
from shapely.geometry import LineString, Polygon, Point, box as rect

PREFIX = 'MR2_Eng_Twin_'
HX, BOOST, AIR, CROSS = [PREFIX+k for k in ('Intercooler','HotPipe','ColdPipe','Crossover')]
ELBOW, ABV = PREFIX+'PlenumBend', PREFIX+'Bypass'
COMPRESSOR = (-798,-22,410)
THROAT = np.array([-1262.,-43.,702.])
THROAT_AXIS = unit([.31425,1,-.11212])
# The first stage feeds the throttle directly. Its outlet runs alongside
# the inboard tank, clear of the meter loom and the bypass return.
HOT = [(-751,-22,514),(-751,-22,563),(-753.74,-10.83,595.05),(-772.59,6.05,624.24),
       (-802.3,22.28,644.18),(-837.21,37.4,657.8),(-874.82,51.87,667.79),
       (-914.67,66.38,675.64),(-957.92,81.05,681.61),(-1005.62,94.25,684.82),
       (-1055.56,102.39,685.37),(-1103.74,100.04,685.11),(-1147.96,89.23,685.78),
       (-1187.41,72.72,687.68),(-1220.84,49.38,691.04),THROAT+THROAT_AXIS*63,
       THROAT+THROAT_AXIS*42]
# The SC12 outlet rises into the inboard tank from below. A second port on
# this same tank accepts bypass air. Neither route can bypass the core.
RISE = [(-1285,-96,516),(-1285,-60,516),(-1286.12,-.54,516.37),(-1284.2,55.58,525.09),
        (-1273.32,99.97,552.89),(-1259.59,124.16,594.94),(-1250.74,131.16,635.45),
        (-1244,129,670),(-1244,129,694)]
VALVE = np.array([-1031.,67.,751.])
VALVE_AXIS = unit([-1.,-.04,.025])
VALVE_OUT = VALVE + VALVE_AXIS*20
BYPASS_PORT = np.array([-1051.,138.,751.5])
BRANCH = [(-1242,-164,563),(-1242,-132,563),(-1242.65,-108.62,570.72),
          (-1243.27,-74.38,570.19),(-1243.4,-33.35,571.61),(-1239.38,5.22,580.57),
          (-1225.15,36.34,599.84),(-1199.19,52.7,623.09),(-1164.12,56.41,643.76),
          (-1114.01,52.4,665.3),(-1081,52.2,680.2),(-1058,58,704),(-1052,65,735)]
# The outboard tank feeds the blue coupling on the cast plenum elbow.
COLD = [(-1026,410,730),(-996,410,730),(-971.37,395.26,732.77),(-957.64,361.96,740.02),
        (-958.39,311.79,753.35),(-962.07,254.72,767.51),(-964,197,776),(-965,147,777.5)]
START, END = np.array(COLD[-1],float), np.array([-976.,85.,787.])
TOP = [END-17*unit(END-START),END,(-991.,37.,797.),(-1003,4,802),(-1019,-30,803),(-1042,-57,804),
       (-1066,-70,803),(-1095,-74,802),(-1117,-75,800),(-1137,-75,794),
       (-1153,-75,780),(-1163,-75,761),(-1170,-75,742)]
NECK = [(-1188,-75,693),(-1193,-75,677),(-1195,-75,661),(-1195,-75,639)]


def wall(path,rad,thickness=2.1,samples=6,n=40,flare=None):
    """Fold back the full lip on both ends of a drawn aluminium pipe."""
    p,t,u=sample_path(path,samples)
    e,f=frames(t)
    a=np.linspace(0,math.tau,n,endpoint=False)
    circles=e[:,None]*np.cos(a)[None,:,None]+f[:,None]*np.sin(a)[None,:,None]
    radius = np.full(len(p),rad)
    if flare:
        exit_radius, length, land = flare
        x = np.clip((u-u[-1]+length+land)/length,0,1)
        radius += (exit_radius-rad)*x*x*(3-2*x)
    outside = p[:,None]+radius[:,None,None]*circles
    ix=np.unique(np.r_[np.arange(0,len(p),2),len(p)-1])[::-1]
    inside = p[ix,None]+(radius[ix,None,None]-thickness)*circles[ix]
    return loft(np.concatenate((outside,inside)),closed=True)


def sleeve(g,key,a,b,r,color,front,back,bore):
    """Reinforced silicone with rolled beads and two visible fabric plies."""
    a,b=np.array(a),np.array(b)
    length=np.linalg.norm(b-a)
    d=unit(b-a)
    half=length*.5
    profile=[(r-1.1,0),(r-.2,.36),(r+.25,1.05),(r+.25,1.9),(r,2.4),(r,17),
             (r+.51,19),(r+.71,half),(r+.51,length-19),(r,length-17),(r,length-2.6),
             (r+.25,length-1.8),(r+.25,length-1.),(r-.2,length-.32),(r-1.2,length),
             (bore+.6,length),(bore,length-.62),(bore,.65),(bore+.58,0),(r-1.1,0)]
    g.part(key,color,lathe(a,d,profile,64))
    for base,direction,normal in [(a,d,front),(b,-d,back)]:
        worm(g,key+'Clamp',base+direction*10,direction,r,normal,11.8)
        for t in (bore+1.,r-1.65):
            g.part(key,'fabricCord',ring(base+direction*.06,d,t,.25,56,5))
    # Shallow mould rings visible only between the bands.
    for h in [19.9,22.2,length-22.2,length-19.9]:
        g.part(key,color,ring(a+h*d,d,r+.56,.29,52,5))


def stack(g,key,path,d,normal,r=1.5,pitch=2.6):
    """TIG ripples along a seam, with a rounded crown and feathered toes."""
    p=np.asarray(path)
    loop=np.allclose(p[0],p[-1])
    along=trimesh.unitize(np.gradient(p,axis=0))
    if loop:
        directions=trimesh.unitize(np.diff(p,axis=0))
        along[:-1]=trimesh.unitize(directions+np.roll(directions,1,axis=0))
        along[-1]=along[0]
    u=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    n=max(4,round(u[-1]/pitch))
    x=np.linspace(0,u[-1],3*n+1)
    def mix(a):return np.array([np.interp(x,u,row) for row in a.T]).T
    t=trimesh.unitize(mix(along))
    q=mix(p)
    up=np.asarray(normal)
    side=trimesh.unitize(np.cross(up,t))*d
    angle=np.linspace(0,math.tau,7,endpoint=False)
    k=np.cos(angle)
    f=np.sin(angle)
    h=(1.+.118*np.cos(math.tau*x*n/u[-1]))[:,None,None]*r
    place=q[:,None,:]+t[:,None,:]*(r*.5*k[None,:,None]**2)
    rings=place+h*(side[:,None,:]*k[None,:,None]+up[None,None,:]*.81*f[None,:,None])
    g.part(key,'tig',loft(rings,closed=loop))


def weld(g,key,path,j,r,thickness=.81):
    """Subtle rolled seam at a joint between two mandrel bends."""
    p,t,u=sample_path(path,8)
    i=np.argmin(np.linalg.norm(p-path[j],axis=1))
    g.part(key,'tig',ring(p[i],t[i],r-.2,thickness,48,7))


def cooler(g):
    # The upper and lower faces are open through the real corrugations. The
    # raised bars are individual flat-sided tubes with chamfered outer edges.
    x0,x1=-1270.,-1030.
    y0,y1=165.,375.
    lo,hi=687.,779.
    centers=np.linspace(x0,x1,15)
    for i,x in enumerate(centers):
        w=6.8 if i in (0,14) else 5.2
        g.part(HX+'Core','hxTube',box((x,270,733),(w,212,92),1.55,2))
        if i==14:break
        xlo=x+3.01
        xhi=centers[i+1]-3.01
        # Folds form strips under the polished bars. Stagger the peaks on
        # adjacent courses as on a stack of brazed offset fins.
        count=145
        y=np.linspace(y0-.4,y1+.4,count)
        x=np.where((np.arange(count)+i)%2,xlo,xhi)
        sheet=LineString(np.c_[x,y]).buffer(.107,cap_style=2,join_style=2,mitre_limit=6)
        g.part(HX+'Core','hxFoil',extrude(sheet,hi-lo-4).apply_translation(Z*733))
    for x in [x0-6,x1+6]:
        g.part(HX+'Core','hxAlloy',box((x,270,733),(7.,216.,93.),1.8,2))
        g.part(HX+'Core','hxTube',box((x,270,779.6),(3.8,204.,1.7),.73,2))
    for y,sgn in [(y0,-1),(y1,1)]:
        g.part(HX+'Head','hxAlloy',box((-1150,y,733),(264,6.,95.),2.3))
        # The wide inlet is aft. The opposite tank exits toward the cabin.
        a=np.array([-1150+sgn*130,y+sgn*2,733.])
        along=-X*sgn
        across=Y*sgn
        span=np.array([0,2,6,12,25,48,73,125,179,232,248,255,259,260])
        width=np.array([53,60,65,69,70,70,67,56,43,29,25,22,17,12])
        if sgn>0:
            width[:4]=[66,68,69,70]
        else:
            # Taper from the large SC12 spigot towards the bypass port.
            width[6:10]=[66,41,32,25]
        def section(v,w,z,bevel):
            pts=[]
            for x,h,theta in [(w-bevel,z-bevel,0),(bevel,z-bevel,1),
                               (bevel,-z+bevel,2),(w-bevel,-z+bevel,3)]:
                for angle in np.linspace(0,math.pi/2,4)+theta*math.pi/2:
                    pts.append(a+along*v+across*(x+bevel*math.cos(angle))+Z*(h+bevel*math.sin(angle)))
            return pts
        sections=[]
        for x,w in zip(span,width):
            radius=min(5.,w*.41)
            taper=3.*max(0.,1.-min(260-x,x)/4.)
            sections.append(section(x,w,46.-taper,radius))
        g.part(HX+'Tank','hxAlloy',loft(sections))
        top=[a+along*x+across*(w-1.6)+Z*(45.4-2*max(0.,1.-min(260-x,x)/4.))
             for x,w in zip(span,width)]
        for dz in (0.,-90.6):
            stack(g,HX+'Beads',[p+dz*Z for p in top],1,Z,r=2.12,pitch=2.48)
        stack(g,HX+'Beads',[a+along*x+across*.9+Z*46.1 for x in [1.,258.]],1,Z,1.91)
        # Thicker triangular gusset above the port and front machine screws.
        plan=Polygon([(3,2),(3,47),(13,60),(34,62),(61,56),(105,2)]).buffer(-6).buffer(6,resolution=7)
        vertices=np.array(plan.exterior.coords)
        frame=a+Z*46.4
        g.part(HX+'Head','hxPlate',framed(extrude(plan,2.3),frame,along,across))
        stack(g,HX+'Beads',[frame+along*x+across*h+Z*.88 for x,h in vertices],1,Z,1.63,2.12)
        for x,h in [(12,11),(18,48),(86,10)]:
            p=frame+along*x+across*h+Z*1.1
            g.part(HX+'Head','alloy',lathe(p,Z,[(5.6,-.05),(5.4,.51),(4.9,1.13),(3.8,1.15)],24))
            g.part(HX+'Head','iron',cylinder(p+Z,p+Z*1.24,2.32,6))
    # Spigots at the SC12 riser and cold return. The smaller side port
    # follows the local slope of the inlet tank's tapered wall.
    for p,d,r in [(np.array(RISE[-1])-Z*7,-Z,26.8),(np.array(COLD[0])+X*6,X,26.8)]:
        g.part(HX+'Tank','hxTube',lathe(p,d,[(r+3,-6),(r+3,1),(r+1,4),(r+1,11),
                         (r,12),(r-2,12),(r-2,-6),(r+3,-6)],48))
        g.part(HX+'Beads','tig',ring(p+d*.3,d,r+3.1,1.6,56,8))
    g.part(HX+'Beads','tig',ring(BYPASS_PORT,unit([-.13,1,0]),19.1,1.8,48,8))


def pipes(g):
    g.part(BOOST,'chargeAl',wall(HOT,24.,samples=9,n=48,flare=(30.,43.,21.)))
    for j in (3,6,9,12):
        weld(g,BOOST,HOT,j,24.)
    sleeve(g,BOOST,[-751.,-22.,493.],[-751.,-22.,549.],28.65,'blueBoot',-X,-X+.55*Y,23.91)
    p,d=THROAT,THROAT_AXIS
    g.part(BOOST,'orangeBoot',lathe(p,d,[(29.9,13),(29.9,44),(27.5,44),(27.5,13),(29.9,13)],52))
    sleeve(g,BOOST,p-d*4,p+d*63,35.35,'orangeBoot',unit([.43,0,.91]),unit([.29,0,.95]),29.81)
    g.part(CROSS,'chargeAl',wall(RISE,26.8,n=42))
    coupling(g,CROSS,(-1285,-114,516),(-1285,-47,516),31.5,-X,-X,bore=26.6)
    for j in (3,6):weld(g,CROSS,RISE,j,26.8)
    g.part(AIR,'chargeAl',wall(COLD,26.8,n=52))
    for j in (3,5):weld(g,AIR,COLD,j,26.8)
    n=unit(END-START)
    g.part(AIR,'blueBoot',lathe(START,n,[(26.64,20),(26.64,49),(25.44,49),(25.44,20),(26.64,20)],48))
    g.part(AIR,'chargeAl',lathe(START,n,[(26.65,-14),(26.87,-9),(26.8,13),(27.83,15),
            (27.83,17),(26.8,19),(26.8,22),(24.5,22),(24.5,-14),(26.65,-14)],52))
    sleeve(g,AIR,START,END,32.2,'blueBoot',-X-.2*Z,-X+.12*Z,26.57)


def plaque(g):
    """Raised angular letters in the framed pad on top of the plenum elbow."""
    from shapely.ops import unary_union
    o=np.array([-1005.5,-1.,830.6])
    right=unit([-.405,-1.,.049])
    up=unit([1.,-.405,-.024])
    n=unit(np.cross(right,up))
    def pad(mat,shape,depth,h):
        g.part(ELBOW,mat,framed(extrude(shape.simplify(.036),depth),o+h*n,right,up))
    outline=rect(-36.,-11.9,36.,11.9).buffer(2.6,resolution=8)
    pad('airCast',outline.buffer(-.6),10.,-5.)
    pad('airCast',outline,2.4,.2)
    pad('hxTube',outline.difference(outline.buffer(-1.32)),.97,1.79)
    pad('abv',outline.buffer(-1.29),.23,1.47)
    h=unary_union([rect(-33,-9.6,-28,9.6),rect(-19,-9.6,-14,9.6),rect(-30,-2.1,-17,2.1)])
    k=unary_union([rect(-10.8,-9.6,-5.7,9.6),
        Polygon([(-7,-3.3),(-4,-3.3),(10.7,9.6),(3.4,9.6),(-6.1,1.8)]),
        Polygon([(-5,-1.9),(3.3,-9.6),(11.1,-9.6),(.6,.9),(-.5,1.8)])])
    s=Polygon([(33.7,9.6),(16.3,9.6),(12.3,5.8),(12.3,1.5),(16.,-2.1),(28.1,-2.1),
               (28.1,-5.4),(12.3,-5.4),(12.3,-9.6),(29.3,-9.6),(33.7,-5.4),
               (33.7,-1.8),(30.,2.2),(17.65,2.2),(17.65,5.45),(33.7,5.45)])
    for glyph in (h,k,s):
        from shapely.affinity import skew
        contour=skew(glyph,xs=11,origin=(0,0)).buffer(.41).buffer(-.27)
        pad('airCast',contour,1.24,2.02)
        pad('alloy',contour.buffer(-.24),.32,2.73)


def elbow(g):
    # Small blind lug on the timing-belt end, raised top below the lid ribs.
    p,t,u=sample_path(TOP,7)
    g.part(ELBOW,'airCast',wall(TOP,28.46,3.55,n=54))
    normal=trimesh.unitize(Z-t*t[:,2,None])
    for h in (-1,1):
        trace=p+np.cross(t,normal)*28.3*h
        g.part(ELBOW,'airCast',pipe(trace,trimesh.unitize(np.gradient(trace,axis=0)),.72,7))
    q=np.array([-1037,-50,808])
    d=unit([.48,-.77,.66])
    for toward in (-X,-Y):
        g.part(ELBOW,'airCast',framed(box((0,0,0),(24.,7.,13.),1.81),
                              q+d*30.+toward*4.,[.77,.48,0],d))
    g.part(ELBOW,'airCast',lathe(q,d,[(11.,19),(10.2,28),(8.2,34),(8.2,38),
                                       (7.4,39),(3.4,39),(3.2,29),(11.,19)],28))
    g.part(ELBOW,'iron',cylinder(q+d*28,q+d*32,3.25,18))
    plaque(g)
    a,b=np.array(TOP[-2]),np.array(NECK[0])
    n=unit(b-a)
    g.part(ELBOW,'airCast',lathe(a,n,[(28.3,-4),(30,-3),(31,-.8),(31,1),(29,3),
                       (27.7,8),(27.7,17),(25.5,17),(25.5,-4),(28.3,-4)],52))
    coupling(g,ELBOW,a,b,32.2,unit([-.52,-.88,.18]),unit([-.26,-.95,.25]),bore=27.12)
    g.part(ELBOW,'hose',lathe(a,n,[(27.22,15),(27.22,60),(25.7,60),(25.7,15),(27.22,15)],44))
    q,t,u=sample_path([b-n*12]+NECK,7)
    g.part(ELBOW,'cast',pipe(q,t,27.8+np.clip((u-17.)/18.,0,1)*2.5,48))


def bypass(g):
    # The diaphragm valve taps the blower inlet just below the throttle.
    # Its delivery stub enters the hot tank, separate from the cold elbow.
    p,d=VALVE,VALVE_AXIS
    r=unit(np.cross(d,Z))
    s=np.cross(r,d)
    def turn(mat,profile,n=48):g.part(ABV,mat,lathe(p,d,profile,n))
    turn('airCast',[(11,0),(17,2),(22.6,6),(22.6,27),(22,43),(23,52),(25,57),(25,66),
                      (26.25,67),(26.25,71),(27,75)])
    for h in [35.,71.]:
        turn('abv',[(25,h-2),(26,h-.6),(26,h+1.4),(25,h+2.2)])
    turn('airCast',[(24.,38.3),(26,40),(26,43.5),(25,45.)])
    turn('iron',[(24,43.3),(25.4,44),(25.4,45.21),(24,45.5)])
    turn('abv',[(26,74),(29,75),(30,77),(30,79),(32.4,80),(32.4,84),
                 (30.,86),(29.7,99),(28.7,101),(23.,102.7),(19.8,107),(15.,108.6)])
    turn('iron',[(31,82),(32.7,82.1),(32.7,83.5),(31,83.6)])
    turn('alloy',[(28.5,77.7),(31.1,78.5),(32.5,79.7),(32.5,81.2),(31,81.5)])
    turn('cast',[(19,105),(19,108),(18,109.5),(12.5,110),(11.6,115.5),(10,117)])
    turn('zinc',[(9,115.9),(9.8,116.8),(9.8,122.4),(8.85,123)],6)
    turn('iron',[(5.,122),(5.,126),(4.5,127)])
    c=p+d*126.85
    g.part(ABV,'black',framed(box((0,0,0),(1.6,7.8,.46)),c,s,r))
    for j in range(4):
        a=(j+.5)*math.pi*.5
        b=r*math.cos(a)+s*math.sin(a)
        for h,rad in [(43.,26),(81.,31.)]:
            o=p+d*h+b*rad
            g.part(ABV,'airCast',cylinder(o-4*d,o+3.8*d,5.7,20))
            bolt(g,ABV,o+3.63*d,d,3.77,material='steel')
    g.part(ABV+'Return','airCast',wall(BRANCH,17.5,2.3,n=32))
    g.part(ABV,'cast',lathe(BRANCH[-1],Z,[(19.8,-24),(19.8,-20),(18,-18),(18,0),(20,5)],40))
    g.part(ABV,'airCast',lathe(VALVE_OUT,Y,[(18.5,6),(18.5,26),(19.1,29),
                              (19.1,33),(18.7,34),(18.7,77),(16,77),(16,6),(18.5,6)],40))
    coupling(g,ABV+'Return',(-1242.6,-115,569),(-1243.4,-59,571),21.25,-X,-X,bore=17.31)
    for j in (5,8):weld(g,ABV+'Return',BRANCH,j,17.5)
    # A small red signal line curls above the diaphragm into a takeoff at
    # the manifold neck. Keep the two stubs, crush washers and clips visible.
    a=p+67*d+s*22.
    b=np.array([-1199.,-52.,686.])
    h=unit([-.25,1.,.51])
    for base,direction in [(a,s),(b,h)]:
        g.part(ABV,'zinc',lathe(base,direction,[(5.1,-4),(5.4,4),(5.2,6),
                      (3.4,7),(3.4,15),(3.87,16),(3.87,18),(3.1,20)],22))
        g.part(ABV,'gold',lathe(base,direction,[(5.9,4),(6.,4.4),(6.,8.5),(5.3,9.)],6))
        clip(g,ABV,base+direction*14.,direction,4.41,across=-X,w=3.6)
    path=[a+s*10,a+s*20,(-1102,65,812),(-1123,67,817),(-1143,66,796),
          (-1162,56,762),(-1177,48,734),(-1198.55,20,718),
          (-1197,-3.73,710),b+h*23,b+h*10]
    g.part(ABV,'abvSignal',tube(path,4.43,14,7))


def mounts(g):
    """Folded shelves and three-point gussets on rubber isolators."""
    key=HX+'Mount'
    def add(mat,m):g.part(key,mat,m)
    for x,y in [(-1310.,170.),(-1310.,351.),(-999.,158.),(-999.,349.)]:
        q=np.array([x,y,687.])
        side=-1 if x<-1200 else 1
        # Flat weld-on pad with a returned lip on the tank.
        edge=-1281. if side<0 else -1019.
        base=LineString([(x,y),(edge+8*side,y)]).buffer(15.7,resolution=8)
        hole=Point(x,y).buffer(9.4,resolution=8)
        add('hxAlloy',extrude(base.difference(hole),4.6).apply_translation(Z*690.2))
        add('hxAlloy',box((edge,y,698.9),(5.4,29.,22.5),2.3))
        stack(g,key,[(edge+side*2.,y+dy,710.) for dy in (-13.,13.)],side,Z,r=1.44,pitch=2.1)
        # Top cap, compressible shoulder, lower pad and central through bolt.
        add('rubber',lathe(q,Z,[(14.1,-13),(15.,-12.5),(15.,-1.6),(14.,.8),
                      (9.,1.4),(9.,5.6),(13.7,5.7),(14.6,6.6),(14.6,10.6),(13.9,11.6)],32))
        add('steel',lathe(q,Z,[(14.9,11.3),(14.9,12.6),(13.,14),(11.,14.1)],30))
        bolt(g,key,q+Z*14.,Z,6.7)
        add('zinc',lathe(q,-Z,[(7.9,16),(8.2,17),(8.2,22),(7.7,22.9),(4.,23),(4.,26)],6))
        if side<0:
            add('iron',box((-1318.,y,672.),(67.,38.,4.1),1.85))
            add('iron',box((-1350.,y,649.),(4.5,38.,50.),2.))
            for s in (-1,1):
                rib=Polygon([(-1349.,637),(-1293.,671),(-1349.,671)]).buffer(1.,resolution=4)
                add('iron',framed(extrude(rib,2.1),[0,y+s*15.8,0],X,Z))
            bolt(g,key,(-1348.,y,636.),X,6.6)
            continue
        # Two-channel stand-off with rolled-over edges and a pair of pierced
        # windows. Set back from the relay loom and vertical charge tube.
        lower,c= (525.,-1044.) if y<250 else (494.,-1035.)
        add('iron',box(((c-984)*.5,y,672.),(-c-978.,34.,4.1),1.85))
        web=rect(y-14.,lower,y+14.,672.).buffer(1.6,resolution=4)
        for i in [lower+42.,618.]:
            web=web.difference(LineString([(y,i-14),(y,i+14)]).buffer(7.7,resolution=7))
        add('iron',framed(extrude(web,3.8),(c,0,0),Y,Z))
        for s in (-1,1):
            rib=Polygon([(c-2.,lower),(c+12,lower),(c+12,638.),(-986.,670.),(c-2.,670.)])
            add('iron',framed(extrude(rib.buffer(.94,resolution=3),2.2),[0,y+s*14.9,0],X,Z))
        add('iron',box((c+(-4. if y<250 else 6.),y,lower+1.6),(39.,31.,4.),1.8))
        foot=np.array([c+(-10.9 if y<250 else 11.),y,lower])
        add('cast',lathe(foot,-Z,[(9.,0.),(10.,1.),(10.,6.),(9.3,7.),
                 (8.5,8.),(8.5,27.5 if y<250 else 8.6)],28))
        bolt(g,key,foot+3.45*Z,Z,r=5.8)


def build(g):
    coatings(g)
    for k,c,m,r in [
            ('hxTube','#cdc9bf',.78,.41),('hxAlloy','#b4b1a9',.73,.46),
            ('hxFoil','#757778',.58,.51),('hxPlate','#c9c8c0',.79,.44),
            ('tig','#bbb9b0',.74,.41),('chargeAl','#c2c3c0',.77,.33),
            ('orangeBoot','#b63923',.015,.44),('blueBoot','#255894',.03,.41),
            ('fabricCord','#e0cba5',.04,.61),('airCast','#a7a69f',.62,.51),
            ('abv','#999996',.72,.46),('abvSignal','#be2720',.041,.41)]:
        g.material(k,c,m,r)
    cooler(g)
    mounts(g)
    pipes(g)
    elbow(g)
    bypass(g)


def airflow():
    """Centre lines for the two illustrative flow states in the 3D viewer.

    Include short internal passages through the blower and the heat exchanger.
    These are the projected path of a representative stream through each
    component, not a bypass controller model or a flow simulation.
    """
    filter_run=[(-798,405,410),(-798,304,410),(-798,175,410),(-798,37,410),COMPRESSOR]
    volute=[COMPRESSOR,(-765,-22,426),(-751,-22,458),HOT[0]]
    throttle=[THROAT,(-1262,-106,703),(-1252,-147,699),(-1244,-165,677),
              (-1244,-165,625),BRANCH[0]]
    inlet=[BRANCH[0],(-1225,-143,530),(-1186,-134,520),(-1162,-145,516),
           (-1157,-197,520),(-1157,-274,518),(-1218,-294,516)]
    outlet=[inlet[-1],(-1270,-300,516),(-1292,-282,516),(-1296,-220,516),
            (-1285,-137,516),RISE[0]]
    # Both modes enter the same hot tank. Follow one flat tube across the
    # fin pack, then the outboard tank and the blue-coupled return.
    merge=(-1150,146,733)
    hot_tank=[RISE[-1],(-1244,129,719),(-1228,133,733),(-1183,138,733),merge]
    valve=[BRANCH[-1],VALVE_OUT,(-1051,100,752),BYPASS_PORT,
           (-1059,148,745),(-1091,150,733),merge]
    core=[merge,(-1150,165,733),(-1150,270,733),(-1150,375,733)]
    cold_tank=[core[-1],(-1148,386,733),(-1138,394,733),(-1080,410,732),COLD[0]]
    plenum=TOP[1:]+NECK+[(-1185,-75,610),(-1136,-75,613)]

    def path(*runs):
        # Sample each physical tube with its own spline, including both
        # endpoints, so adjacent internal passages cannot warp its bends.
        points=[]
        for line in runs:
            pts=np.round(sample_path(line,7)[0],2).tolist()
            if points:
                assert points[-1]==pts[0]
                pts=pts[1:]
            points.extend(pts)
        return points
    return dict(filter=path(filter_run),
                charge=path(volute,HOT,[HOT[-1],THROAT]),
                throttle=path(throttle), supercharger=path(inlet),
                discharge=path(outlet,RISE,hot_tank), bypass=path(BRANCH,valve),
                intercooler=path(core,cold_tank), manifold=path(COLD,[START,END],plenum))
