"""Rebuild one interior. Input is a body-faired GLB before the contact bake.

Run "python3 build.py panels.glb cabin.glb". The original scene is retained
including all articulations and texture data. See README.md for references.
"""
from mesh import *

parent='Pivot_Interior_Cabin'
def part(g,name):
    g.part(parent,name)

def retain(g,idx,mat,mask,reverse=False):
    """Preserve complete connected pieces of a multi-part primitive."""
    v,n,f=g.read(g.name,idx)
    keep=mask(*v.T)
    assert np.array_equal(keep[f].all(1),keep[f].any(1)),g.name
    ix,fi=np.unique(f[keep[f].all(1)],return_inverse=True)
    options={}
    for attr in g.decoded.attributes:
        data=attr['data'][ix]
        if attr['attribute_type']==3:
            if reverse:data[:,0]=1-data[:,0]
            options['uv']=np.ascontiguousarray(data,dtype=float)
        if attr['attribute_type']==2:options['color']=np.ascontiguousarray(data)
        if attr['attribute_type']==4:options['generic']={0:np.ascontiguousarray(data,dtype='float32')}
    g.restore[g.name,mat]=options
    g.put(mat,v[ix],n[ix],fi)

def panel(g,mat,c,dims,r,U=X,V=Y):
    """Molded part with chamfered corners in the local U,V,normal frame."""
    u=norm(U); w=norm(np.cross(u,V)); v=np.cross(w,u)
    M=np.stack((u,v,w))
    batch=g.parts[g.parent,g.name][mat]
    first=len(batch)
    g.box(mat,[0,0,0],dims,r)
    for i in range(first,len(batch)):
        verts,normals,faces=batch[i]
        batch[i]=(verts@M+c,normals@M,faces)

def receiver(g,location,tilt,side,red,lower=65,ratio=1.):
    """Inboard socket, web stalk, side-release pad and an open tongue slot."""
    c=a(location)
    w=norm(Z+tilt*X); u=np.cross(Y,w); v=Y
    # Retain the original red plastic finish as an independent primitive.
    def pad(mat,x,y,z,l,b,h,r):
        panel(g,mat,c+ratio*(x*u+side*y*v+z*w),ratio*a((l,b,h)),r*ratio,u,v)
    pad(red,0,-6.9,-1,42,12,10,2.4)
    for j in range(3):
        pad(red,0,-9+2.2*j,4.25,24,.88,.8,.29)
    pad('buckle',0,0,-29,54,32,38,5)
    pad('polymer',0,0,-45,47,30,9,3.8)
    pad('edge',0,0,-50,37,23,11,3.2)
    if lower>55:
        pad('rubber',0,0,-(lower+50)*.5,26,17,lower-50,3)
    pad('socket',0,0,-10,49,29,6,2)
    # A thin rim encloses the mouth. The slots are modeled with dark floors.
    pad('buckle',0,-14.5,-5,48,3,14,1.3)
    pad('buckle',0,12,-5.2,46,8,13,2.1)
    pad('polymer',0,.8,-5.5,35,3.4,13,1.3)
    for d in (-1,1):
        pad('buckle',24*d,0,-5,6,30,14,2)
        pad('buckle',17.5*d,6,-6,9,10,13,1.5)

def route(g,points,widths,stop=None,front=X,width=47):
    """Sweep a folded web with rounded edge binding and true arc-length UVs.

    Width vectors describe the rotation over the shoulder and at the lower
    attachment. The web has two broad faces, corner radii and a shallow crown.
    """
    pts=a(points,dtype=float)
    dist=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
    curve=CubicSpline(dist,pts,bc_type='natural')
    intervals=np.minimum(np.maximum(5,np.ceil(np.diff(dist)/20).astype(int)),22)
    s=np.r_[np.concatenate([np.linspace(d,e,i,endpoint=False) for d,e,i in zip(dist,dist[1:],intervals)]),dist[-1]]
    w=a(widths,dtype=float)
    if w.ndim==1:w=np.tile(w,(len(pts),1))
    w=CubicSpline(dist,w,bc_type='natural')(s)
    tangent=norm(curve(s,1))
    thick=norm(np.cross(tangent,w))
    across=np.cross(thick,tangent)
    W=width/2
    # Positive winding about the longitudinal tangent.
    section=a([(W,0),(W-.25,.68),(W-1,.88),(W-3,.9),(0,1.26),
               (-W+3,.9),(-W+1,.88),(-W+.25,.68),(-W,0),
               (-W+.25,-.68),(-W+1,-.88),(0,-.96),(W-1,-.88),(W-.25,-.68)])
    x,y=section.T
    t=curve(s)
    vv=t[:,None,:]+x[None,:,None]*across[:,None,:]+y[None,:,None]*thick[:,None,:]
    along=norm(np.gradient(vv,s,axis=0))
    nn=norm(np.cross(norm(np.roll(vv,-1,1)-vv)+norm(vv-np.roll(vv,1,1)),along))
    g.put('webbing',vv,nn,grid(len(s),len(section),True))
    uv=np.stack(np.broadcast_arrays(.5+x[None,:]/width,s[:,None]/38.),2)
    g.uv.setdefault(g.name,[]).append(uv.reshape(-1,2))
    if stop is not None:
        i=np.abs(s-dist[stop]).argmin()
        latch(g,t[i],tangent[i],thick[i]*np.sign(front@thick[i]))

def latch(g,c,down,face):
    """Sliding latch plate with a pass-through slot and pierced metal tongue."""
    w=down; v=face; u=np.cross(v,w)
    def pad(mat,x,y,z,l,b,h,r):
        panel(g,mat,c+x*u+y*v+z*w,(l,b,h),r,u,v)
    pad('polymer',0,5,0,60,8,12,3)
    pad('buckle',0,-5,0,59,6,15,2.6)
    for d in (-1,1):
        pad('buckle',d*27,0,0,6,15,16,2.7)
    pad('edge',0,6.1,8,40,9,8,2.4)
    pad('bright',0,7,13,27,3,9,1.2)
    for d in (-1,1):
        pad('bright',d*8.6,7,24,5.6,3,17,1)
    pad('bright',0,7,34,21,3,6,1.1)
    g.disc('buckle',c+18*w+v*.9,v,5.1,3.2,16,.5)

def pillar(g,origin,u,v,tone='polymer',travel=95):
    """Height adjuster and rounded upper return slot."""
    c=a(origin)
    u=norm(u); v=norm(v); w=norm(np.cross(u,v))
    def pad(mat,x,y,z,l,b,h,r):
        panel(g,mat,c+x*u+y*v+z*w,(l,b,h),r,u,v)
    pad(tone,0,-25,0,84,38,travel+39,10)
    pad('edge',0,-5,0,63,5,travel+8,2)
    pad(tone,0,-1,0,58,8,travel,3.8)
    pad('buckle',0,5,8,69,13,41,6)
    pad('socket',0,13,1,56,4,10,1.8)
    pad('polymer',0,16,-7,68,11,10,4)
    for s in (-1,1):
        pad('polymer',30*s,15,0,9,12,20,3.6)
    for z in [15,19,23]:
        pad('edge',0,12,z,26,2,1.4,.5)

def foot(g,origin,u,v):
    """Lower web loop, corrugated stalk and exposed pivot hardware."""
    c=a(origin)
    u=norm(u);v=norm(v);w=norm(np.cross(u,v))
    panel(g,'buckle',c-39*w,(56,20,86),5,u,v)
    for i in range(7):
        panel(g,'polymer',c-(13+i*8)*w,(59,24,5),2,u,v)
    panel(g,'edge',c-76*w,(49,22,32),6,u,v)
    g.disc('fastener',c-76*w+13*v,v,10,5,18)
    g.disc('buckle',c-76*w+16*v,v,6,4,6)


def move_release(g,original,red):
    # The named aggregates already contain a red primitive. Replace it
    # without changing the UVs or textures of any upholstery primitives.
    g.parts[parent,original][red].extend(g.parts[parent,g.name].pop(red))

def ford(g):
    # The console decal was horizontally reversed relative to the very
    # same UV artwork on the two seatbacks. Keep all existing shading data.
    part(g,'RaptorR_Int_CenterConsole')
    g.replacements[g.name]=[11]
    retain(g,11,112,lambda x,y,z:x==x,reverse=True)
    red=114
    belts='RaptorR_Int_Seatbelts'
    g.replacements[belts]=True
    for side,tag in [(1,'L'),(-1,'R')]:
        # Original front sockets were almost completely buried in the bolster.
        seat='RaptorR_Int_Seat_F'+tag
        part(g,seat)
        g.replacements[seat]=[4,6]
        retain(g,4,23,lambda x,y,z:abs(y)>350)
        part(g,'RaptorR_Int_Seat_FrontSockets')
        receiver(g,(-39,234*side,1112),.42,side,red,143)
        move_release(g,seat,red)
        # Recaro shoulder belt, attached to the fixed upper pillar. The
        # lower anchor and its pleated sleeve sit outside the cushion.
        part(g,belts)
        y=side
        pillar(g,(-54,776*y,1710),-X*y,-Y*y)
        route(g,[(-54,770*y,1711),(-54,759*y,1710),(-57,750*y,1701),
                 (-66,748*y,1679),(-96,752*y,1556),(-137,768*y,1335),
                 (-160,778*y,1167),(-160,783*y,1030),(-155,787*y,923),
                 (-154,788*y,876)],X,5,Y*y)
        foot(g,(-154,788*y,888),X*y,Y*y)
        panel(g,'buckle',(-153,773*y,813),(66,47,38),6)
        g.box('edge',(-154,747*y,814),(52,59,30),6)
        part(g,'RaptorR_Int_Pillars_Returns')
        # Wrap the inside of the painted C pillar, leaving the body pressing
        # and the outer door aperture untouched.
        lining(g,117,side,[(-1044,856,1407,161,53),(-1044,850,1490,168,62),
                           (-1040,816,1610,172,68),(-1034,785,1720,169,66),
                           (-1030,752,1805,163,66),(-1023,716,1897,156,56)])
        part(g,belts)
        # Rear shoulder webbing leaves the C pillar behind the headrest.
        # The return turns forward over the outer bolster and falls into
        # the narrow gap between the cushion and door card.
        pillar(g,(-947,773*y,1762),-Y,X,travel=44)
        route(g,[(-951,773*y,1763),(-931,773*y,1762),
                 (-922,773*y,1745),(-919,773*y,1693),(-917,774*y,1619),
                 (-907,780*y,1390),(-894,786*y,1270),(-875,794*y,1112),
                 (-865,798*y,1063),(-870,800*y,1025)],Y,6)
        g.box('buckle',(-869,797*y,1052),(49,58,22),6)
        # Sewn perimeter of the three rear restraints.
        part(g,'RaptorR_Int_Seat_RearSeams')
        for d in (-1,1):
            y0=y*545+d*87
            g.pipe('stitch',[(-988,y0,1688),(-973,y0,1718),(-973,y0,1794),
                             (-979,y0,1820),(-1006,y0,1838),(-1055,y0,1838)],1.9,7)
        g.pipe('edge',[(-951,y*326,1576),(-948,y*367,1520),
                       (-946,y*530,1513),(-948,y*717,1520),
                       (-951,y*763,1576)],2.3,7)
    seat='RaptorR_Int_Seat_Rear'
    part(g,seat)
    g.replacements[seat]=[6,7]
    retain(g,6,23,lambda x,y,z:z>1100)
    part(g,'RaptorR_Int_Seat_RearSockets')
    # Facing the rear from the dashboard, the double buckle is on the left.
    for y in (-254,-210,237):
        receiver(g,(-850,y,1084),.27,1 if y<0 else -1,red,85,.93)
        panel(g,23,(-850,y,1040),(74,41,20),5)
    move_release(g,seat,red)
    part(g,belts)
    # The center belt emerges from the seatback rather than the roof.
    g.box('buckle',(-1011,236,1674),(77,92,34),8)
    g.box('edge',(-990,236,1690),(39,64,7),2)
    g.box('polymer',(-978,236,1685),(12,68,16),4)
    route(g,[(-993,236,1688),(-980,236,1693),(-965,236,1687),
             (-957,236,1669),(-949,236,1605),(-921,233,1346),
             (-895,231,1180),(-883,231,1097),(-897,231,1051)],Y,6)
    # Fill the opening between the rear cushions and seatbacks with the
    # recessed leather return. It follows the original 60/40 seat split.
    part(g,'RaptorR_Int_Seat_RearSeams')
    for y0,y1 in [(-829,-184),(-168,829)]:
        g.box(6,(-914,(y0+y1)/2,1047),(83,y1-y0,81),26)
    # Cockpit-facing seams on the foldaway center armrest and pull tab.
    part(g,'RaptorR_Int_Seat_RearSeams')
    for s in (-1,1):
        g.pipe('edge',[(-962,143*s,1549),(-940,145*s,1449),
                       (-926,145*s,1357),(-900,145*s,1195),(-894,145*s,1170)],2.1,7)
    g.box('buckle',(-962,0,1576),(23,52,16),4)
    g.pipe('polymer',[(-954,-18,1576),(-929,-16,1573),(-925,0,1570),
                       (-929,16,1573),(-954,18,1576)],3,9)

def contour(g,name,idx,axis=0):
    """Sample seam coordinates against the actual triangulated upholstery."""
    v,n,f=g.read(name,idx)
    perm=[k for k in range(3) if k!=axis]+[axis]
    tri=v[f][:,:,perm]
    e,j=(tri[:,1]-tri[:,0]).T,(tri[:,2]-tri[:,0]).T
    det=e[0]*j[1]-e[1]*j[0]
    valid=abs(det)>1.e-8
    det=np.where(valid,det,1)
    def line(p,q,depth=0):
        points=[]
        for x,y in zip(*np.broadcast_arrays(p,q)):
            a0,b0=x-tri[:,0,0],y-tri[:,0,1]
            u=(a0*j[1]-b0*j[0])/det;w=(b0*e[0]-a0*e[1])/det
            heights=tri[:,0,2]+u*e[2]+w*j[2]
            mask=valid&(u>=0)&(w>=0)&(u+w<=1)
            assert mask.any(),(name,float(x),float(y))
            point=[x,y]
            point.insert(axis,heights[mask].max()+depth)
            points.append(point)
        return a(points)
    return line

def corvette(g):
    # Rear window surround between the original glass and roof liner.
    part(g,'ZR1X_Cabin_Bulkhead_Surround')
    pts=[]
    for y in np.linspace(-579,579,41):
        u=(y/579)**2
        z=1108-38*u
        x=-396+19*u
        t=np.arange(20)*pi/10
        pts.append(np.stack((x+83*np.sign(cos(t))*abs(cos(t))**.45,
                             y+0*t,z-52*np.sign(sin(t))*abs(sin(t))**.45),axis=1))
    v=a(pts)
    n=norm(np.cross(np.roll(v,-1,1)-np.roll(v,1,1),np.gradient(v,axis=0)))
    g.put(85,v,n,grid(len(pts),20,True))
    for side in (-1,1):
        lining(g,85,side,[(-407,685,533,114,115),(-412,671,707,116,132),
                          (-416,637,820,113,132),(-412,602,926,112,117),
                          (-408,560,1017,118,101),(-400,529,1092,123,92)])

    for s,tag,x0 in [(1,'L',0),(-1,'R',-182)]:
        shell='ZR1X_Cabin_SeatShell_'+tag
        part(g,shell)
        g.replacements[shell]=[0,5,6]
        retain(g,0,1,lambda x,y,z:(x<x0+105)|(abs(y)>210)|(z<302))
        # This upper roller replaces the coarse Alcantara placeholder.
        g.disc(85,(x0-85,s*578,906),Y,9,65,24)
        part(g,'ZR1X_Cabin_SeatBelts')
        receiver(g,(x0+154,s*176,496),.27,s,4,126,.95)
        move_release(g,shell,4)
        # GT2 shoulder guides sit at the top outer corner of each seat.
        # The passenger seat is mounted 182 mm behind the driver seat.
        c=a((x0-85,s*577,906))
        g.box('buckle',c-17*Z-36*s*Y,(37,49,48),10)
        g.pipe('polymer',[c-42*s*Y-10*Z,c-39*s*Y+19*Z,c-31*s*Y+26*Z,
                          c+20*s*Y+26*Z,c+34*s*Y+18*Z,c+32*s*Y-4*Z,
                          c+23*s*Y-9*Z,c-28*s*Y-11*Z],4.6,10,5)
        g.pipe('stitch',[c-37*s*Y+19*Z+4*X,c-31*s*Y+27*Z+4*X,
                         c+16*s*Y+27*Z+4*X,c+32*s*Y+18*Z+4*X,
                         c+35*s*Y+2*Z+4*X],1,6)
        g.disc('fastener',c+s*32*Y,Y,8,7,18)
        g.disc('edge',c+s*36*Y,Y,5,2,12)
        # Carry the web to a slot in the rear trim, then over the seat,
        # turning from the front-facing shoulder to the outer sill anchor.
        g.box('buckle',(-459,589*s,891),(39,96,55),10)
        g.box('polymer',(-438,589*s,892),(13,84,38),5)
        g.box('socket',(-430,589*s,892),(6,60,8),2)
        route(g,[(-448,589*s,892),(-425,589*s,892),(-387,589*s,896),
                 (x0-138,s*582,916),tuple(c+11*Z),(x0-67,s*580,909),
                 (x0-51,s*585,876),(x0-29,s*592,812),(x0+10,s*606,728),
                 (x0+53,s*618,648),(x0+76,s*635,562),(x0+81,s*643,475),
                 (x0+71,s*642,398),(x0+64,s*637,355),(x0+55,s*634,327)],
              [Y*s]*6+[Y*s-X*k for k in (.04,.21,.4,.7,1.35,1.9,3,4,5)],
              9,norm(X+Y*s))
        foot(g,(x0+56,s*634,347),X*s,Y*s)
        g.box('edge',(x0+61,s*604,304),(77,72,48),8)
        g.box('polymer',(x0+59,s*601,318),(71,75,31),6)
        # Chevron stitching and horizontal panel joins on the perforated
        # insert. These follow the cushion, including the exploded offset.
        # Black lining in the shoulder pass-through and molded headrest base.
        panel(g,85,(x0-148,s*383,854),(42,303,116),21)
        panel(g,1,(x0-119,s*383,886),(55,187,45),12)
        part(g,'ZR1X_Cabin_SeatCushionSeams')
        insert='ZR1X_Cabin_SeatCushion_'+tag
        line=contour(g,insert,0)
        t=np.linspace(-1,1,27)
        for z,r in [(501,2.1),(540,1.9),(590,.78),(620,.78),(650,.78),
                    (680,.78),(710,.78),(740,.78),(770,.78)]:
            p=line(s*(383+120*t),z-37*abs(t),.28)
            g.pipe('buckle' if r>1 else 'stitch',p,r,6,1)
        # Double welt around the open upper shell.
        for d in (-1,1):
            g.pipe('polymer',[(x0+x,s*(383+d*y),z) for x,y,z in
                 [(-95,3,804),(-88,91,797),(-83,137,813),(-83,144,854),
                  (-80,131,881),(-90,98,901)]],4.6,9)

def lining(g,mat,side,stations):
    # Station order X, Y, Z, width across the pillar and molded thickness.
    t=np.arange(24)*pi/12
    def rounded(x):return np.sign(x)*abs(x)**.42
    vv=[]
    for x,y,z,width,depth in stations:
        vv.append(np.stack((x+.5*width*rounded(cos(t)),
                           side*y+.5*depth*rounded(sin(t)),z+0*t),axis=1))
    vv=a(vv)
    n=norm(np.cross(np.roll(vv,-1,1)-np.roll(vv,1,1),np.gradient(vv,axis=0)))
    g.put(mat,vv,n,grid(len(stations),len(t),True))

def tesla(g):
    red=36
    part(g,'MY_Seat_Rear_Bench_Satin_black_trim')
    g.replacements[g.name]=True
    retain(g,0,3,lambda x,y,z:z>870)
    for s,tag in [(1,'L'),(-1,'R')]:
        prefix='MY_Seat_Front_'+tag+'_'
        part(g,prefix+'Backrest_Satin_black_trim')
        g.replacements[g.name]=True
        retain(g,0,3,lambda x,y,z:abs(y)>400)
        cap=prefix+'Backrest_Ruby_reflector'
        g.replacements[cap]=True
        part(g,'MY_Seat_Front_Receivers')
        receiver(g,(-198,178*s,667),.44,s,red,116,.87)
        move_release(g,cap,red)

        # The B-pillar adjuster nests against the original light headliner.
        # The fixed door-side sleeve stays on the driver's outer seat frame.
        part(g,'MY_Seat_Front_Belts')
        lining(g,3,s,[(-253,742,348,98,57),(-259,741,615,102,58),
                      (-266,744,921,104,55),(-284,733,1035,111,55),
                      (-299,728,1072,116,52)])
        lining(g,16,s,[(-299,728,1071,116,51),(-308,722,1120,119,49),
                       (-316,714,1185,116,44),(-329,696,1254,113,42),
                       (-344,671,1310,109,40),(-352,640,1385,109,39),
                       (-364,610,1455,119,40),(-371,588,1493,122,42)])
        pillar(g,(-333,652*s,1282),-s*X-.18*s*Z,-Y*s-.38*Z,tone=16,travel=81)
        route(g,[(-337,s*679,1291),(-331,s*636,1275),
                 (-326,s*631,1264),(-322,s*632,1223),
                 (-304,s*634,1061),(-270,s*634,879),(-241,s*640,748),
                 (-231,s*645,688),(-222,s*645,642),(-210,s*642,604)],
              X,5,Y*s)
        foot(g,(-211,s*642,610),X*s,Y*s)
        g.box(3,(-214,623*s,544),(72,49,42),7)
        g.box('buckle',(-223,s*637,625),(63,23,36),6)
        g.disc('buckle',(-214,s*651,565),Y,12,10,14)
        # Rear outboard positions. Fold over an inclined return on each
        # side panel, then cross the raised outside edge of the rear bolster.
        part(g,'MY_Seat_Rear_Belts')
        panel(g,3,(-1288,668*s,1121),(92,67,140),15,X,Y)
        panel(g,3,(-1248,664*s,1154),(53,76,45),12,X,Y)
        panel(g,'edge',(-1221,663*s,1155),(7,64,16),3)
        route(g,[(-1233,s*664,1154),(-1211,s*664,1155),
                 (-1194,s*664,1136),(-1161,s*663,1067),
                 (-1091,s*667,952),(-1030,s*671,835),
                 (-989,s*670,742),(-945,s*649,656),
                 (-923,s*629,605),(-935,s*624,553)],Y,5)
        panel(g,'buckle',(-931,632*s,595),(47,65,21),5)
        # Fill the open channel under the split between each pair of
        # cushions with the upholstered hinge return, keeping the old edges.
        part(g,'MY_Seat_Rear_CushionWelt')
        g.box(41,(-907,235*s,529),(480,103,84),28)
        top=contour(g,'MY_Seat_Rear_Cushion_Black_seat_upholstery',0,2)
        line=top(-777,np.linspace(305,592,21)*s,.3)
        g.pipe('edge',line,1.8,7,1)
        g.pipe('stitch',line+6*X,.73,6,1)
        # Broad horizontal cushion break and turned front-seat shoulder seams.
        part(g,'MY_Seat_Front_CushionWelt')
        top=contour(g,prefix+'Cushion_Black_seat_upholstery',0,2)
        xx=np.linspace(-174,112,25)
        for pos in (218,527):
            line=top(xx,s*(pos+.0003*(xx+51)**2),.6)
            g.pipe('polymer',line,2,7,1)
            g.pipe('stitch',line+3.8*Y*s,.7,6,1)
        front=top(60,np.linspace(217,532,23)*s,.5)
        g.pipe('edge',front,1.5,7,1)
        g.pipe('stitch',front+4*X,.7,6,1)
        part(g,'MY_Seat_Front_BackrestWelt')
        surface=contour(g,prefix+'Backrest_Black_seat_upholstery',0)
        t=np.linspace(0,1,25)
        z=np.linspace(632,923,25)
        for d in (-1,1):
            line=surface(s*(373+d*(127+94*t)),887+141*t,.35)
            g.pipe('edge',line,1.8,7,1)
            g.pipe('stitch',surface(s*(373+d*(127+94*t)),892+141*t,.6),.85,6,1)
            lateral=373+d*(182-8*t)
            g.pipe('edge',surface(s*lateral,z,.3),1.6,7,1)
            for k in (-3.5,3.5):
                g.pipe('stitch',surface(s*(lateral+k),z,.44),.76,6,1)
        part(g,'MY_Seat_Rear_BackrestWelt')
        surface=contour(g,'MY_Seat_Rear_Bench_Black_seat_upholstery',0)
        for d in (-1,1):
            line=surface(s*(475+d*(111+63*t)),843+71*t,.4)
            g.pipe('edge',line,1.6,7,1)
            g.pipe('stitch',line+3*Z,.74,6,1)
        # Flush folding-seat release covers outside each rear headrest.
        g.box(3,(-1231,s*648,1114),(72,77,14),6)
        g.box(41,(-1235,s*648,1120),(53,65,9),4)
        g.box('edge',(-1213,s*648,1124),(7,39,4),2)

    # The five-seat US and Swedish references both show a nested armrest
    # (up on the US vehicle) and a center belt emerging beside it.
    part(g,'MY_Seat_Rear_Belts')
    g.box('polymer',(-1213,260,1089),(78,69,60),7)
    g.box('edge',(-1207,260,1117),(49,58,8),3)
    route(g,[(-1215,260,1116),(-1197,260,1121),(-1179,260,1116),
             (-1169,260,1082),(-1144,269,1000),(-1103,266,867),
             (-1065,256,747),(-1045,253,674),(-1030,251,619),(-1045,252,576)],
          Y,7)
    part(g,'MY_Seat_Rear_Receivers')
    for y in (-267,-228,236):
        receiver(g,(-1011,y,606),.12,-1 if y>0 else 1,red,72,.85)
    cap='MY_Seat_Rear_Bench_Ruby_reflector'
    g.replacements[cap]=True
    move_release(g,cap,red)
    part(g,'MY_Seat_Rear_CushionWelt')
    for y,b in [(-248,83),(236,50)]:
        g.box('edge',(-1015,y,574),(78,b,29),6)
        g.box(66,(-1015,y,549),(123,b+13,42),13)
    # Padded folding armrest, lowered center restraint and hinge crease.
    part(g,'MY_Seat_Rear_Bench_Armrest')
    g.box(41,(-1214,228,1049),(49,89,101),20)
    g.box(41,(-1121,0,594),(91,602,71),15)
    u=Y;v=norm(Z-.318*X)
    panel(g,41,(-1124,0,809),(341,344,31),13,u,v)
    panel(g,66,(-1118,0,809),(324,336,37),17,u,v)
    panel(g,66,(-1194,0,1032),(351,157,39),17,u,v)
    for s in (-1,1):
        p=a((-1100,s*147,810))
        g.pipe('stitch',[p+143*v,p+88*v,p,p-87*v,p-149*v],1.3,7,2)
    g.pipe('edge',[(-1048,-138,632),(-1041,0,632),(-1048,138,632)],2,7)
    # Stow the existing adjustable center headrest flush with the bench.
    # Preserve the three original meshes with their UVs and vertex colors.
    for suffix in ('Black_seat_upholstery','Brushed_alloy','Inset_seam_shadow'):
        part(g,'MY_Seat_Rear_Bench_'+suffix)
        g.replacements[g.name]=True
        prim=g.g['meshes'][g.nodes[g.name]['mesh']]['primitives'][0]
        mat=prim['material']
        retain(g,0,mat,lambda x,y,z:x==x)
        verts,normals,faces=g.parts[parent,g.name][mat][0]
        select=(np.abs(verts[:,1])<120)&(verts[:,2]>1020)
        if suffix=='Black_seat_upholstery':
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components
            _,key=np.unique(np.round(verts,2),axis=0,return_inverse=True)
            edges=key[np.vstack((faces[:,:2],faces[:,1:],faces[:,::2]))]
            graph=coo_matrix((np.ones(len(edges)),edges.T),shape=(key.max()+1,)*2)
            _,group=connected_components(graph,directed=False)
            top_vertex=np.argmax(np.where(select,verts[:,2],-np.inf))
            select=group[key]==group[key[top_vertex]]
        assert select.any() and np.array_equal(select[faces].any(1),select[faces].all(1))
        verts[select]+=a((-2,0,-95))

sources={
    '79df4d57bab30fd9aab41061d28a44c9a36fff726ec96ff895850f0b512b18bf':(corvette,18),
    '192c2e6d3a54de9a55fa29cd74d7027ad2c9ca70d5b8285bd1be933da2e4531a':(ford,1000),
    'e94c8fdd61d89eb1d629b647353c017229dce98e2c162ba822cdb7eda560dedf':(tesla,18)
}

if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit('Usage: python3 build.py panels.glb cabin.glb')
    src,dest=sys.argv[1:]
    digest=sha256(Path(src).read_bytes()).hexdigest()
    if digest not in sources:
        raise SystemExit('Expected the output of fair-panels.py on a supported mechanical build. Got SHA-256 '+digest)
    build,scale=sources[digest]
    g=Model(src,scale,digest)
    build(g)
    g.save(dest)
