"""Denso intercooler, two separate flow paths and four bolted mounts.

Reference frames 190, 191 and 194, with the uncluttered #58 138 and 139
for port geometry and the eighteen full stamped ribs between the tank edges.
"""
from shapes import *
from fittings import coatings, bolt, coupling, worm

COOL = 'MR2_Eng_Intercooler_'
PIPES = 'MR2_Eng_Intake_'
HOT = 'MR2_Eng_Supercharger_Discharge'
LO,HI = 110.,459.
MID = .5*(LO+HI)


def screen(g):
    """Expanded diamond guard above a visibly deeper, longitudinal tube pack.
    Narrow strips are diagonal, with their two rows at different fold heights.
    """
    xlo,xhi,ylo,yhi = -1253.,-966.,125.,444.
    width, length = yhi-ylo, xhi-xlo
    dx,dy=5.53,7.4
    strips=[]
    for sign in (-1,1):
        t = unit((dx,sign*dy,0))
        b = np.cross(t,Z)
        for k in range(-60,45):
            # Clip both ends at the folded return of the guard.
            j0=max(0.,-k)
            j1=min(length/dx,width/dy-k)
            if j1<=j0:continue
            def pos(j):
                y=dy*(j+k)
                return np.array([xlo+dx*j,ylo+y if sign==1 else yhi-y,772.25+.15*sign])
            stations=np.linspace(j0,j1,max(2,round((j1-j0)*2.)+1))
            p=np.array([pos(j) for j in stations])
            odd=np.arange(len(p))%2
            # The edge of the expanded sheet catches the top light on alternate folds.
            rings=np.array([p+e*b+(h+sign*(odd-.5)*.51)[:,None]*Z
                               for e,h in [(-.32,0),(.21,-.35),(.34,0),(-.21,.35)]]).transpose(1,0,2)
            strips.append(loft(rings))
    g.part(COOL+'DiamondGuard','screen',trimesh.util.concatenate(strips))
    # The long ribs under the grille are visible through real openings.
    g.part(COOL+'Core','core',box((-1110,MID,725),(310,329,72),3))
    for y in np.linspace(135,434,19):
        g.part(COOL+'Core','fins',box((-1110,y,761.5),(297,4.1,5),.7,1))
        for k in (-6.6,-4.7,4.7,6.6):
            g.part(COOL+'Core','finTip',box((-1110,y+k,761),(288,.78,3)))
    for i in np.arange(0,285,3.8):
        g.part(COOL+'Core','finTip',box((-1252+i,MID,760),(1,319,2.9)))


def header(g):
    # Recessed plate and raised, radiused rectangular lip, inset from the outer rim.
    x0,x1=-1267,-925
    def rounded_border(x0,x1,y0,y1,z,depth,w,corner):
        from shapely.geometry import box as rect
        a=rect(x0+corner,y0+corner,x1-corner,y1-corner).buffer(corner,resolution=8)
        return extrude(a.difference(a.buffer(-w)),depth).apply_translation([0,0,z])
    name=COOL+'Shroud'
    for s in (-1,1):
        side=MID+s*169
        g.part(name,'icCast',box((-1089,side,747),(329,11,69),3.7))
    g.part(name,'icCast',box((-946,MID,740.5),(48,348,82),7,4))
    g.part(name,'icCast',box((-1258,MID,774),(16,346,15),3))
    g.part(name,'icCast',rounded_border(x0,x1,LO,HI,779.3,4.6,13.,7.))
    g.part(name,'alloy',rounded_border(-1254,-965,123,446,775.8,6.8,1.7,3.5))
    g.part(name,'icShade',rounded_border(-1264,-927,113,456,781.65,.23,1.1,4.1))
    # Raised nameplate fitted inside the shallow molded recess.
    g.part(name,'icShade',box((-949,MID,781.35),(27,289,1.2),.5,2))
    g.part(name,'plate',box((-949,MID,782),(23.4,282,.95),.42,2))
    g.part(name,'icInk',text3d('INTERCOOLER',(-949,MID,782.68),-Y,X,156,12.,.48,italic=.04))
    # Tank and shallow stamped bands face the luggage compartment.
    section=[(36,-34),(-1,-34),(-16,-32),(-27,-27),(-35,-15),(-37,-6),(-37,5),
             (-34,17),(-28,25),(-17,32),(-6,35),(22,35),(28,33),(36,22)]
    def shape(y,b):
        return [(-1270+x*b,y,740+z*b) for x,z in section]
    def cross(y0,y1):
        return [shape(y0,.963),shape(y0+1,1.),shape(y1-1,1.),shape(y1,.963)]
    g.part(name,'icCast',loft(cross(110,459)))
    for y in np.linspace(114.,455.,20):
        g.part(name,'icCast',loft([shape(y+u,b) for u,b in
                            [(-2.2,.996),(-1.6,1.041),(-.63,1.072),(.63,1.072),(1.6,1.041),(2.2,.996)]]))
    for y in (112,457):
        g.part(name,'icShade',loft([shape(y-.52,1.004),shape(y+.52,1.004)]))
    for x,s in [(-1326.,1),(-932.,-1)]:
        for y in (185,384):
            name=COOL+'Mounts'
            g.part(name,'iron',box((x+33*s,y,680),(108,35,7.),3.2))
            g.part(name,'black',box((x+14*s,y,690),(61,39,6.),2.9))
            g.part(name,'rubber',lathe((x,y,681),Z,[(14,0),(18,3),(18,14),(16,16)],24))
            g.part(name,'zinc',cylinder((x,y,696),(x,y,699),14.9,24))
            bolt(g,name,(x,y,698),Z,r=7.6,material='steel')
            g.part(name,'iron',box((x+66*s,y,690),(16,37,43),3.))


def plumbing(g):
    coatings(g)
    g.material('tubeCoat','#35363d',.5,.4)
    g.material('seam','#42434a',.43,.41)
    g.material('underHose','#2b292a',.08,.40)
    # From the blower outlet on the rear of the engine, up to the aft tank.
    # This is not the cast fresh-air inlet alongside the throttle.
    route=[(-1285,-96,516),(-1285,-62,516),(-1290,-12,516),(-1290,25,534),
           (-1290,43,568),(-1296,48,621),(-1292,49,672),(-1284,57,710),
           (-1271,66,729),(-1270,89,737),(-1270,130,737)]
    g.part(HOT,'tubeCoat',tube(route,27,34,8))
    coupling(g,HOT,(-1285,-114,516),(-1285,-47,516),31.5,-X,-X)
    g.part(HOT,'black',lathe((-1270,110,737),Y,[(28,-10),(30,-9),(30,-7),(29,-6),(29,10)],40))
    # The upper return pipe sits above the throttle lever. It has a moulded
    # centre seam, an arrow at the turn and a small spring retainer on top.
    key=PIPES+'ChargeElbow'
    # The cast neck stays with the intercooler. Looking into the dismounted
    # rubber sleeve one can see the internal bead and the smaller pipe bore.
    a,b=np.array([-996.,95,751]),np.array([-1005.,31,791])
    d=unit(b-a)
    g.part(COOL+'Shroud','icCast',lathe(a,d,[(30,-22),(31,-18),(28,-7),(27.3,1),
               (27,16),(27.6,18),(27.6,19),(26.6,21),(23,21),(23,-22),(30,-22)],56))
    coupling(g,key,a,b,32.4,unit([-.76,0,-.46]),unit([-.91,0,.16]),bore=26.2)
    g.part(key,'underHose',lathe(a,d,[(26.5,26),(26.5,55),(26.,55),(26.,26),(26.5,26)],54))
    # A long-radius bend around the two throttle cable adjusters. The near
    # leg is tipped back to clear the edge of the inlet cam cover.
    path=[tuple(b-d*13),tuple(b),(-1012,3,801),(-1023,-30,803),
          (-1042,-57,804),(-1066,-70,803),(-1095,-74,802),(-1117,-75,800),
          (-1137,-75,794),(-1153,-75,780),(-1163,-75,761),(-1170,-75,742)]
    p,t,u = sample_path(path,9)
    # Continuous wall around both compound bends and a rolled return at the mouth.
    e,f=frames(t)
    angle=np.linspace(0,math.tau,56,endpoint=False)
    circles=e[:,None]*np.cos(angle)[None,:,None]+f[:,None]*np.sin(angle)[None,:,None]
    outside = p[:,None]+28.4*circles
    inside = p[::2,None]+25.6*circles[::2]
    if len(p)%2==0:inside=np.concatenate((inside,p[-1:,None]+25.6*circles[-1:]))
    g.part(key,'tubeCoat',loft(np.concatenate((outside,inside[::-1])),closed=True))
    g.part(key,'tubeCoat',lathe(p[0],t[0],[(27,-1.7),(28,-1.45),(28.7,.1),(28.5,1.8),
                      (27,3),(25.7,3),(25.3,1.2),(25.6,-1.7),(27,-1.7)],48))
    # A parting seam on the outside of the bend, tapered as it enters the boot.
    normal=trimesh.unitize(Z-t*t[:,2,None])
    ridge=p+28.31*normal
    g.part(key,'seam',pipe(ridge,trimesh.unitize(np.gradient(ridge,axis=0)),.48,7))
    j=np.argmin(np.linalg.norm(p-[-1013.,0.,801.],axis=1))
    straight=t[j]
    cen=p[j]+normal[j]*28.75
    across=np.cross(straight,normal[j])
    def boss(mat,q,dim,h):
        g.part(key,mat,framed(box((0,0,0),dim,h),q,across,straight))
    boss('tubeCoat',cen,(14.8,18.,4.7),1.85)
    boss('slot',cen+2*normal[j],(7.5,14,2.7),1.1)
    boss('steel',cen+3.45*normal[j],(6.,4.7,1.24),.4)
    for sign in (-1,1):
        q=p+normal*28.3+np.cross(t,normal)*11.1*sign
        g.part(key,'seam',tube([q[j]+normal[j]*(-1.9),q[j+3]+normal[j]*(-1.9),
                             q[j+6]+normal[j]*(-1.9)],.67,8,2))
    # Rubber reducer between the black elbow and the manifold neck.
    a,b=np.array([-1163.,-75,761.]),np.array([-1188.,-75,693.])
    n=unit(b-a)
    g.part(key,'tubeCoat',lathe(a,n,[(28.3,-4),(30,-3),(32,-.8),(32,1),(29,3),(27,8)],60))
    coupling(g,key,a,b,32.2,unit([-.52,-.88,.18]),unit([-.26,-.95,.25]))
    path=[b-n*12,b,(-1193,-75,677),(-1195,-75,661),(-1195,-75,639)]
    q,t,u=sample_path(path,7)
    g.part(key,'cast',pipe(q,t,27.8+np.clip((u-17.)/18.,0,1)*2.5,48))


def build(g):
    for k,c,m,r in [
        ('icCast','#a7a5a3',.655,.44),('icShade','#4b4c4a',.72,.47),
        ('icInk','#24242a',.22,.48),('plate','#cfced9',.44,.36),
        ('screen','#90908e',.70,.47),('core','#1e2022',.21,.62),
        ('fins','#4c5052',.5,.4),('finTip','#38383a',.34,.57)]:
        g.material(k,c,m,r)
    header(g)
    screen(g)
    plumbing(g)
