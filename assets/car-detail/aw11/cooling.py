"""Remote pressure neck, expansion reservoir, and return hoses.

The red reference car's photos 192 to 194 resolve the cap, latch ears, vent
clips and overflow loop. Rear and hidden hardline connections are approximate.
"""
from shapes import *
from fittings import coatings,clip,bolt
from markings import Image,ImageDraw,ImageFont,typeface,fine_print
from shapely.geometry import LineString,Polygon

KEY='MR2_Eng_Coolant_'
CAP=np.array([-1155.,-418.,815.])
BOTTLE=np.array([-1284.,-371.,720.])


def cap(g):
    key=KEY+'PressureCap'
    add=lambda mat,m:g.part(key,mat,m)
    p=CAP
    d=unit([-.22,.13,1.])
    side=unit(np.cross(X,d))
    across=np.cross(d,side)
    add('black',lathe(p,d,[(16,-52),(16,-29),(20,-23),(20,-14),(18,-10),(17,-8),(16,-7)],34))
    add('steel',lathe(p,d,[(21,-15),(21.5,-13),(21.5,-11),(22,-10),(22,-8)],40))
    add('zinc',lathe(p,d,[(22,-9),(23,-8),(23,-5),(22,-3)],42))
    for scale,w,h in [(.952,4,-5.7),(.98,3.8,-3.6),(1.,2.,-2),(.975,1.7,-.9)]:
        a=LineString([(-26,0),(26,0)]).buffer(6.6*scale,resolution=8)
        b=LineString([(-1,0),(1,0)]).buffer(22.*scale,resolution=14)
        face=a.union(b).buffer(4.,resolution=6).buffer(-4.,resolution=6)
        add('steel',framed(extrude(face,w),p+h*d,side,across))
    add('band',ring(p-.24*d,d,20.78,.42,48,6))
    add('steel',text3d('0.9',p+side*27+d*.12,side,across,7.,3.4,.46))
    add('steel',text3d('ND',p-side*27+d*.12,side,across,6.6,3.8,.46))
    art=Image.new('RGB',(480,480),'#f8ab03')
    draw=ImageDraw.Draw(art)
    black,gold='#211b1e','#ffb816'
    draw.ellipse((18,18,462,462),fill=black)
    draw.rectangle((0,144,480,335),fill=gold)
    draw.text((240,388),'CAUTION',fill=gold,font=typeface(49),anchor='mm')
    jp=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc',63)
    draw.text((240,94),'危  険',fill=gold,font=jp,anchor='mm')
    draw.text((240,288),'DO NOT OPEN WHEN HOT',fill=black,font=typeface(28),anchor='mm')
    fine_print(draw,'#754a15',55,177,359,3,23)
    circle=np.arange(56)*math.tau/56
    uv=np.c_[np.cos(circle),np.sin(circle)]
    vertices=p+d*.1+20.1*(uv[:,0,None]*side+uv[:,1,None]*across)
    obj=loft([vertices,vertices+d*.12])
    tex=np.vstack([uv,uv,[[0.,0.],[0.,0.]]])*[.5,-.5]+.5
    g.print_surface(key+'Label',art,obj,tex,metallic=.11,roughness=.38)


def reservoir(g):
    key=KEY+'OverflowTank'
    add=lambda mat,m:g.part(key,mat,m)
    # Taper below the left shoulder to clear the magnetic clutch harness.
    profile=[(-1336,-306),(-1327,-299),(-1270,-300),(-1228,-346),(-1221,-411),
             (-1243,-451),(-1303,-468),(-1338,-456)]
    curve=Polygon(profile).buffer(-13.,resolution=5).buffer(13.,resolution=5)
    pts=np.array(curve.exterior.coords)[:-1]
    center=np.array([-1285.,-383.])
    def section(x,y,z,scale):
        return np.c_[(pts-center)*scale+[x,y],np.full(len(pts),z)]
    profile=[(-1335,-430,536,.29),(-1335,-430,542,.33),(-1333,-419,563,.35),
             (-1332,-409,591,.40),(-1326,-401,617,.48),(-1313,-394,643,.66),
             (-1294,-387,662,.91),(-1288,-384,679,.98),(-1285,-383,693,1.),
             (-1285,-383,701,.983),(-1285,-383,707,.92),(-1285,-383,711,.81),
             (-1285,-383,714,.51),(-1284,-376,716,.29)]
    add('tankBody',loft([section(*v) for v in profile]))
    add('tankRim',loft([section(-1285,-383,z,s) for z,s in [(690,1.),(691,1.018),
                              (692,1.021),(693,1.019),(694,1)]]))
    p=BOTTLE
    # Molded tab pair, finger tab, lipped cap and two-sided top union.
    for sign in (-1,1):
        a=p+Y*41*sign-X*6
        dims=box(a-Z*4,(4.5,19,25),2.1,2)
        hole=cylinder(a-X*6,a+X*6,2.4,16)
        add('tankRim',trimesh.boolean.difference([dims,hole],engine='manifold'))
    add('tankRim',lathe(p,Z,[(22,-15),(21,-6),(19,-4),(18.8,1),(20,2),(20,4)],36))
    add('tankRubber',lathe(p,Z,[(21,1),(22.3,1.9),(22.5,5),(21,7),(19,7.5),(16,7.5)],36))
    add('tankCap',lathe(p,Z,[(22,4),(22.5,5.6),(22,7),(20.8,8),(20,8.5),(17.1,9.3),
                              (16.6,9.3),(14.6,9.5),(11,11),(7,13),(6,15),(5,18)],40))
    add('tankRim',box(p-X*20+Z*5.,(16,14,4),1.85,2))
    add('tankRim',cylinder(p-X*27+Z*3,p-X*27+Z*7,7.,18))
    add('tankRim',lathe(p+Z*16,Y,[(4,-27),(5,-24),(5,-9),(6,-8),(7,-4),
                                     (7,4),(6,8),(5,9),(5,24),(4,27)],20))
    # Retaining cradle and side bolts seated on the bulkhead.
    add('black',box((-1349,-396,597),(13,72,187),6,2))
    add('iron',box((-1336,-429,534),(42,63,7),3.,2))
    for y in (-348,-444):
        add('black',box((-1350,y,629),(12,42,18),4,2))
        bolt(g,key,(-1345,y,629),X,5.5)
    # The overflow tail disappears into the right-hand recess, where it vents.
    add('coolantHose',tube([p-14*Y+16*Z,(-1284,-401,736),(-1287,-427,736),
             (-1294,-453,734),(-1303,-468.6,724),(-1319.4,-472.4,689),(-1326,-467,599),
             (-1326,-467,530)],6.5,15,7))
    add('rubber',lathe((-1326,-467,532),-Z,[(5,0),(6,0),(6,5),(5,5),(5,0)],16))
    add('black',box((-1338,-467,595),(29,5,9),2.2,1))


def braided(g,key,path,r,pitch=5.,n=28,light=False):
    """Wrap a counter-wound reinforcement pattern around a bent rubber hose.
    The two sets of cords are periodic at the UV seam. End faces live inside
    the metal unions. The yarn highlight is integral to the outer compound.
    """
    p,t,u=sample_path(path,9)
    right,up=frames(t)
    angle=np.linspace(0,math.tau,n+1)
    radial=right[:,None]*np.cos(angle)[None,:,None]+up[:,None]*np.sin(angle)[None,:,None]
    verts=p[:,None]+r*radial
    k=np.arange(len(p)*(n+1)).reshape(-1,n+1)[:-1,:-1].ravel()
    f=np.vstack((np.c_[k,k+1,k+n+2],np.c_[k,k+n+2,k+n+1]))
    obj=trimesh.Trimesh(verts.reshape(-1,3),f,process=False)
    if np.mean(np.sum(obj.vertex_normals*radial.reshape(-1,3),axis=1))<0:obj.invert()
    obj.vertex_normals=radial.reshape(-1,3)
    turns=round(math.tau*r/pitch)
    uv=np.stack(np.meshgrid(u/(pitch*4),angle/math.tau*turns/4,indexing='ij'),axis=2).reshape(-1,2)
    x,y=np.meshgrid(np.arange(256)/64,np.arange(256)/64)
    a=np.cos((x-y)*math.tau); b=np.cos((x+y)*math.tau)
    weave=(a+b)*.32+.25*a*b+.24*np.sin(y*math.tau*7)
    noise=np.random.default_rng(692).normal(size=(256,256))*.21
    rgba=(np.array([60.,59.,63.]) if light else np.array([43.,43.,48.]))+(15.*(weave+noise))[:,:,None]
    art=Image.fromarray(np.uint8(np.clip(rgba,0,255)))
    g.print_surface(key,art,obj,uv,metallic=.015,roughness=.54)


def hoses(g):
    key=KEY+'Filler'
    add=lambda mat,m:g.part(key,mat,m)
    d=unit([-.22,.13,1.])
    # Tee underneath the cap, two beaded lands and the small recovery spigot.
    p=CAP-43*d
    axis=unit([.9,-.28,.05])
    add('coolantHose',lathe(p,axis,[(14,-42),(16,-40),(16,-36),(15,-34),(15,-30),
              (17,-28),(18,-24),(18,28),(17,34),(15,38),(15,57),(16,59),(16,63),(14,65)],30))
    q=p-31*axis
    braided(g,key+'Return',[q,q-axis*11,(-1209.7,-399.4,753.7),(-1213.3,-393.9,737.1),
                    (-1205.9,-389.4,713.7),(-1198.1,-386.4,688.1),(-1201.1,-385.8,671.7),
                    (-1210.1,-386.,652.1),(-1217,-382,625)],18.5,pitch=7.,n=28)
    # Taper the return between the timing cover and the end intake ear.
    path,tangent,dist=sample_path([(-1215.6,-383,632),(-1212.6,-381,621),(-1204,-379,613),
                    (-1193,-377,610),(-1166,-373,610),(-1149,-364,610),(-1126,-358,611)],6)
    add('cast',pipe(path,tangent,np.interp(dist[-1]-dist,[0,16,41],[10.45,12.,13.9]),24))
    clip(g,key,(-1215.5,-383.5,633.),unit([-.2,.15,-1.]),18.4,X,w=8.)
    clip(g,key,q-7*axis,axis,18.55,unit([1.,-.1,1]),w=11.)
    # Offset into the heater circuit underneath the upper body lip.
    q=p+43*axis
    braided(g,key+'Forward',[q,q+axis*12,(-1070.7,-451.3,773),(-1040.2,-463.4,770.6),(-988,-486,768),
                    (-878,-480,725),(-809,-474,713),(-781,-471,698),
                    (-766,-462,650),(-759,-455,576),(-750,-440,496)],17.75,pitch=5.8)
    clip(g,key,q+axis*9,axis,17.8,Z,w=12.)
    add('zinc',lathe((-751,-440,495),-Z,[(14,-25),(17,-19),(17,0),(19,5),(21,8)],24))
    add('iron',tube([(-750,-440,499),(-747,-439,478),(-739,-440,456),
                      (-727,-441,447),(-714,-441,447)],14.,18,5))
    add('black',box((-719,-441,447),(10,46,46),6,2))
    q=CAP-d*19.
    v=unit([-.81,.57,-.025])
    add('black',lathe(q,v,[(6,13),(6,20),(5.,28),(5.,42)],18))
    key=KEY+'Recovery'
    path=[q+v*29,q+v*51,(-1230,-366,766),(-1250,-348,756),
                (-1262,-343,744),(-1272,-344,739),(-1283,-354,736),BOTTLE+Z*16+12*Y]
    add('coolantHose',tube(path,6.6,18,6))
    # Wire spring clips, doubled back ears.
    for q,a in [(q+v*43,v),(np.array([-1280.,-351,737.]),unit([-.45,-1,-.28]))]:
        e=unit(Z-a*a[2])
        f=unit(np.cross(e,a))
        add('iron',ring(q,a,6.75,.73,22,6))
        for sign in (-1,1):
            t=q+e*6.6+f*sign*2
            add('iron',tube([t,t+e*5-f*sign*2,t+e*9-f*sign*4,
                         t+e*9.5-f*sign*5,t+e*7-f*sign*6],.66,6,3))
    # The smaller wrapped line crosses the cap assembly independently. Position
    # follows the exposed red engine in photo 120 and the braid in photo 193.
    key=KEY+'CrossHose'
    path=[(-687,-442,774),(-752,-437,777),(-826,-432,787),(-903,-425,794),
           (-972,-414,797),(-1034,-407,794),(-1109,-383,790),(-1157,-338,749),
           (-1210,-311,716),(-1268,-278,727),(-1317,-272,722),(-1334,-260,719),
           (-1341,-235,705),(-1341,-215,689),(-1342,-213,658)]
    braided(g,key+'Braid',path,8.35,pitch=3.9,n=18,light=True)
    clip(g,key,(-753,-437,777),X,8.35,Z,'ivory',w=7)
    add('zinc',lathe(path[0],X,[(7,-12),(8,-8),(8,4),(12,6),(15,9)],18))
    add('black',lathe(path[-1],-Z,[(9,-12),(11,-8),(11,-2),(7,1)],18))
    add('rubber',tube([path[-1],(-1344,-211,644),(-1355,-203,626),(-1366,-202,619)],7.,14,4))
    # Clamp to the stamped lip with a single cadmium-plated bolt.
    q=np.array([-1321.,-271.,722.])
    add('black',lathe(q,unit([-.91,.24,-.1]),[(8,-6),(10,-6),(10,7),(8,7),(8,-6)],22))
    add('iron',box((-1339,-270,714),(39,15,5),2,1))
    add('iron',box((-1353,-270,728),(6,20,35),2.6,2))
    bolt(g,key,(-1350,-270,735),X,6.4)
    add('rubber',box((-1330,-271,717),(13.,15.,12.),2,2))
    from loom_parts import tie
    tie(g,key,(-1072,-396,793),unit([-1,.4,-.33]),8.3,-X)


def thermostat(g):
    key=KEY+'WaterLines'
    add=lambda mat,m:g.part(key,mat,m)
    # Twin hard lines continue far below the floor. Their shared upper bend
    # enters from just ahead of the cabin lining and clears the release arm.
    a=np.array([-929.,101.,599.])
    for y,track in [(45,[(-766,36,477),(-839,32,545),(-886,53,581),(-924,83,598)]),
                  (110,[(-766,133,493),(-800,143,535),(-843,145,563),(-884,132,581),(-920,114,595)])]:
        p=np.array([-674.,y,360.])
        path=[p,p+Z*27,(-683,y,407),(-702,y,418),(-722,y,431)]+track
        add('radiatorHose',tube(path,18.3,22,6))
        clip(g,key,p+5*Z,Z,18.4,X,w=9.)
        v=unit([-.89,0,.51])
        add('black',lathe((-716,y,427),v,[(18,-6),(25,-4),(26,0),(24,5),(18,7)],26))
        clip(g,key,np.array(track[-1])-unit(np.subtract(track[-1],track[-2]))*15,
                    unit(np.subtract(track[-1],track[-2])),18.4,Z,w=9.)
    add('cast',box(a,(57,68,42),16,3))
    add('iron',box(a-12*X,(6,74,49),2.5,2))
    # Gearbox-end union. The heater takeoff is considerably smaller than
    # either main coolant line. The precise bend under the loom is inferred.
    # Leave room for the two sender plugs directly behind the outlet.
    add('cast',lathe(a,X,[(18.,-27.4),(21.2,-24.4),(23.,-21.),
                          (23.6,-18.5),(24.,-16.5),(24.,2.8),(21.2,9.)],30))
    neck=np.array([-962.,122.,603.])
    add('cast',lathe(neck,-X,[(14.1,-28.),(15.85,-23.4),(15.5,-11.),
                           (14.1,-4.4),(13.8,-1.),(12.8,.4)],26))
    add('alloy',lathe(neck,-X,[(12.6,-2.),(13.6,-.6),(13.6,.6),
                         (12.8,1.3),(10.,1.7),(9.,3.5),(8.9,19.5)],26))
    # A swept quadrant keeps the hose round at the tightest corner, with
    # straight sections over the beads on both ends.
    t=np.linspace(0.,math.pi/2,24)
    curve=np.c_[-996.-24.*np.cos(t),98.+24.*np.sin(t),
                608.-5.*np.sin(t)**2]
    p=np.vstack([[(-1020.,77.,608.),(-1020.,91.,608.)],curve,
                 [(-990.,122.,603.),(-967.,122.,603.)]])
    d=np.vstack([[Y,Y],np.c_[24.*np.sin(t),24.*np.cos(t),-5.*np.sin(2*t)],[X,X]])
    add('radiatorHose',pipe(p,trimesh.unitize(d),11.45,22))
    for p,d,n in [((-1020.,85.6,608.),Y,Z),((-975.2,122.,603.),X,Z)]:
        clip(g,key,p,d,11.52,n,w=6.9)
    for k in (-1,1):
        bolt(g,key,a+12*Z+Y*28*k,Z,6.3)
    add('zinc',cylinder(a+20*Z,a+31*Z,8.2,6))
    add('black',lathe(a+29*Z,Z,[(6,0),(6,11),(4,16)],18))


def build(g):
    from loom_parts import materials
    materials(g)
    for k,color,metallic,roughness in [
        ('tankBody','#efe6ae',.01,.44),('tankRim','#eee0a1',.01,.39),
        ('tankRubber','#b3ac92',.02,.58),('tankCap','#eee9d5',.01,.34),
        ('coolantHose','#262529',.04,.39),('radiatorHose','#303035',.025,.55)]:
        g.material(k,color,metallic,roughness)
    cap(g)
    reservoir(g)
    hoses(g)
    thermostat(g)
