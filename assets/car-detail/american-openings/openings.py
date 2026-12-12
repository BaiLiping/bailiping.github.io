"""Rebuild moving closures after the seat pass and before the contact bake."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'american-cabin'))
from build import Model, Path, palette, sha256, panel, np, X,Y,Z, norm, a, sin, cos, pi, grid
from scipy.interpolate import PchipInterpolator
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix

body='Pivot_Body_Assembly'
palette.update({
    'hinge':('43454a',.10,.44), 'liner':('24262a',.04,.55), 'gasket':('17191c',.06,.7),
    'collar':('535459',.31,.4),'valve':('a4a7a9',.64,.34),'mouth':('101113',.01,.8),
    'decal':('dedfd9',.01,.6),'hazard':('ffc948',.01,.6),'mark':('982d26',.01,.54)})
class Closures(Model):
    def replace(self,parent,name):
        self.part(parent,name)
        self.replacements[name]=True
        self.nodes[name].pop('translation',None)
    def material_id(self,key):
        if isinstance(key,int):return key
        i=super().material_id(key)
        self.g['materials'][i]['name']='Closure '+key
        return i
    def repivot(self,parent,new):
        """Move an axis without changing any rest coordinates."""
        n=self.nodes[parent]
        old=a(n['translation'])
        p=a(new)[[0,2,1]]*[1,1,-1]/self.units
        n['translation']=p.tolist()
        for i in n['children']:
            child=self.g['nodes'][i]
            if self.replacements.get(child['name']) is True: continue
            child['translation']=(a(child.get('translation',[0,0,0]))+old-p).tolist()
    def modify(self,parent,name,fn):
        """Deform or trim only selected pieces and preserve the original attributes."""
        self.part(parent,name)
        mesh=self.g['meshes'][self.nodes[name]['mesh']]
        self.replacements[name]=True
        for index,primitive in enumerate(mesh['primitives']):
            v,n,f=self.read(name,index)
            v,keep=fn(v,n,f,index)
            assert np.array_equal(keep[f].all(1),keep[f].any(1)),name
            ix,fi=np.unique(f[keep[f].all(1)],return_inverse=True)
            mat=primitive['material']
            options={}
            for attr in self.decoded.attributes:
                t=attr['attribute_type']
                data=attr['data'][ix]
                if t==3:options['uv']=np.ascontiguousarray(data,dtype=float)
                if t==2:options['color']=np.ascontiguousarray(np.rint(255*data),dtype='uint8') if data.dtype.kind=='f' else data
                if t==4:
                    assert data.shape[1]==2
                    options['generic']={0:np.ascontiguousarray(data,dtype='float32')}
            self.restore[name,mat]=options
            self.put(mat,v[ix],n[ix],fi)
        self.nodes[name].pop('translation',None)

def components(v,f):
    _,key=np.unique(np.round(v,1),axis=0,return_inverse=True)
    edges=key[np.vstack((f[:,:2],f[:,1:],f[:,::2]))]
    graph=coo_matrix((np.ones(len(edges)),edges.T),shape=(key.max()+1,)*2)
    return connected_components(graph,directed=False)[1][key]

def loft(g,mat,v,flip=False,cap=False):
    """Sweep a closed section between a series of control stations."""
    v=a(v)
    n=norm(np.cross(np.roll(v,-1,1)-np.roll(v,1,1),np.gradient(v,axis=0)))
    f=grid(len(v),v.shape[1],cap)
    g.put(mat,v,-n if flip else n,f[:,::-1] if flip else f)

def pin(g,mat,c,axis,r,h):
    g.disc(mat,c,axis,r,h,18,.52)
    g.disc('mouth',c+axis*h*.49,axis,r*.51,.6,6,.1)

def oval(g,mat,center,U,V,W,profile,aspect=1.,sides=72):
    # Profile steps inward from the exposed lip to the rear of the well.
    ang=np.arange(sides)[:,None]*2*pi/sides
    rim=U*cos(ang)+W*sin(ang)*aspect
    for (r0,d0),(r1,d1) in zip(profile,profile[1:]):
        if not r1:
            v=center+rim*r0+V*d0
            f=a([(i,(i+1)%sides,sides) for i in range(sides)])
            g.put(mat,np.vstack([v,center+V*d1]),np.tile(V,(sides+1,1)),f[:,::-1])
            continue
        vv=a([center+rim*r0+V*d0,center+rim*r1+V*d1])
        loft(g,mat,vv,True)
def filler(g,chev):
    if chev:
        # Projected circular fuel door on the sloping C8 rear fender.
        C=a((-703.25,942.,830.))
        U=X;V=norm(Y+.50*Z);W=norm(Z-.50*Y)
        well='ZR1X_Body_Filler_Well'; flap='Pivot_Fuel_Flap'; k=.73
        ratio=1.114
        # The old pipe ended forward of the quarter-panel opening.
        def realign(v,n,f,index):
            if index<2:
                mask=(v[:,2]>684)
                v[mask,0]-=66
                v[mask,1]-=49
                v[mask,2]-=19
            return v,np.ones(len(v),bool)
        g.modify('Pivot_Drivetrain_Chassis','ZR1X_Chassis_FuelTank_L',realign)
    else:
        C=a((-1375.,1011.,1205.))
        U=X;V=Y;W=Z
        well='RaptorR_Fuel_Pocket'; flap='Pivot_Fuel_Door'; k=1.
        ratio=1.
    def p(x,y,z):
        return C+k*(x*U+y*V+z*W)
    def pad(mat,x,y,z,l,b,h,r):
        panel(g,mat,p(x,y,z),k*a((l,b,h)),r*k,U,V)
    g.replace(body,well)
    # Keep a clear reveal under the leading edge and turn back into a
    # recessed basin. The hose connection is behind this rear wall.
    oval(g,'gasket',C,U,V,W,[(83*k,-6),(80*k,-4),(77*k,-5),(75*k,-10),
         (74*k,-13),(71*k,-14)],ratio)
    oval(g,'liner',C,U,V,W,[(71*k,-14),(68*k,-24),(66*k,-55*k-11),
         (62*k,-62*k-11),(53*k,-65*k-11),(0,-65*k-11)],ratio)
    for angle in [pi*.25,pi*.76,pi*1.25,pi*1.75]:
        pin(g,'hinge',p(73*cos(angle),-16,73*sin(angle)*ratio),V,3.8*k,4*k)
    # A drain and the spring stop opposite the hinge.
    pad('mouth',-10,-33,-65*ratio,22,12,4,1.9)
    g.disc('hinge',p(-57,-37,0),V,7*k,41*k,20)
    g.disc('gasket',p(-57,-16,0),V,5*k,9*k,20)
    # Molded hinge base sunk into the leading wall and exposed pin.
    pad('liner',59,-40,1,18,53,61,6)
    for s in (-1,1):
        pad('hinge',66,-18,s*22,23,21,10,3.8)
        pin(g,'collar',p(68,-12,28*s),s*W,5*k,2.1*k)
    g.disc('gasket',p(68,-11,0),W,6*k,50*k,24)
    if not chev:g.replace(body,'RaptorR_Fuel_CaplessNeck')
    # Capless spring shutter, cast inlet rim, surrounds and guide lugs.
    q=p(-8,-44 if chev else -42,-6)
    N=V if chev else norm(V+.37*W)
    T=norm(np.cross(U,N))
    r=.88 if chev else 1.
    def turn(mat,profile):
        g.lathe(mat,q,N,[(x*r,y*r) for x,y in profile],52)
    turn('hinge',[(-45,40),(-29,39),(-22,36),(-5,35),(-1,34),(0,32),(0,27)])
    turn('mouth',[(0,27),(-1,25),(-8,23),(-14,22)])
    turn('collar',[(-2,31),(1,30),(1.6,28),(1.6,24),(1,23),(-6,21)])
    turn('valve',[(1.4,28),(1.65,27.7),(1.65,26.8),(1.4,26.4)])
    turn('gasket',[(-4,22),(-7,21),(-8,17),(-15,16)])
    g.disc('mouth',q-14*r*N,N,22*r,5*r,44)
    g.disc('valve',q-11*r*N,N,14.6*r,3*r,44)
    g.disc('collar',q-9.4*r*N,N,10*r,.8*r,40)
    for s in (-1,1):
        panel(g,'hinge',q+18.2*s*r*U-4.9*r*N,(5*r,8*r,8*r),1.25,U,N)
        g.disc('collar',q+20*s*r*U+23*r*T-2*r*N,N,2*r,3*r,16)
    panel(g,'hinge',q-17*r*T-6*r*N,(13,7,5),1.4,U,N)
    g.disc('collar',q-17*r*T-2.2*r*N,U,1.7,14,16,.3)
    # The moving back plate and the forward hinge go with the flap.
    g.repivot(flap,p(76,-4,0))
    g.part(flap,'ZR1X_Fuel_Flap_Return' if chev else 'RaptorR_Fuel_Door_Return')
    pad('liner',-3,-13.5,0,86,8,90,4)
    pad('hinge',-5,-16,0,74,7,73,3)
    pad('liner',23,-19,0,24,10,48,4)
    for s in (-1,1):
        pad('gasket',-34,-21,31*s,18,5,4,1.1)
    pad('hinge',54,-18,0,48,11,36,3.5)
    pad('hinge',72,-11,0,9,18,35,3.5)
    g.disc('liner',p(69,-12,0),W,6*k,38*k,18)
    # Printed safety label with the crossed-out fuel-can symbol and nozzle.
    pad('decal',-13,-20,1,36,1.1,40,1.2)
    pad('hazard',-13,-20.7,17,35,.48,7,.2)
    def mark(mat,points,R=.8):
        g.pipe(mat,[p(x,-21.5,z) for x,z in points],R*k,7,1)
    mark('liner',[(-23,-10),(-23,6),(-14,6),(-11,1),(-11,-10),(-23,-10)])
    mark('liner',[(-21,2),(-15,2),(-15,-1),(-21,-1),(-21,2)])
    mark('liner',[(-11,-6),(-8,-6),(-8,4),(-5,7)])
    mark('mark',[(-26,-13),(0,10)],1.35)
    mark('liner',[(-23,15),(-20,19),(-17,15),(-23,15)])
    for z in [16,18]:mark('liner',[(-12,z),(-1,z)],.54)
    # Hinge pins and wear pads on the reverse side.
    for s in (-1,1):
        pin(g,'collar',p(29,-24,14*s),-V,3*k,3*k)

def charge(g):
    # US 2023 Model Y. Socket coordinates follow the taillight rake.
    C=a((-2013.,742.,1019.))
    U=norm(X+.372*Y+.0245*Z)
    V=norm(np.cross(Z,U))
    W=norm(np.cross(U,V))
    def p(x,y,z):
        return C+x*U+y*V+z*W
    def pad(mat,x,y,z,l,b,h,r):
        panel(g,mat,p(x,y,z),(l,b,h),r,U,V)
    lid='Pivot_Charge_Port'
    anchor='MY_Charge_Inlet_'
    # Retain the single perimeter ring. Replace the five flat contact dots.
    def keep_lip(v,n,f,index):
        group=components(v,f)
        return v,group==group[v[:,0].argmax()]
    g.modify(body,anchor+'Satin_black_trim',keep_lip)
    g.replace(body,anchor+'Gemini_alloy_graphite')
    for x,z,r in [(10.5,6,6),(-10.5,6,6),(0,-10,4.6),(10.2,-7.3,1.96),(-10.2,-7.3,1.96)]:
        q=p(x,3.8,z)
        g.lathe(22,q,V,[(-4,r),(0,r),(.5,r*.95),(.5,r*.8),(0,r*.73),(-3,r*.73)],26)
    g.part(body,anchor+'Contact_Insert')
    # Slightly flattened socket base and recessed insulating separators.
    q=p(0,2,0)
    oval(g,'liner',q,U,V,W,[(26.5,-8),(26.5,0),(25.4,1.4),(23,1.5),(21,0),(21,-2),(0,-2)])
    for x,z,r in [(10.5,6,6),(-10.5,6,6),(0,-10,4.6),(10.2,-7.3,1.96),(-10.2,-7.3,1.96)]:
        q=p(x,3.8,z)
        g.lathe('gasket',q,V,[(-4,r*1.52),(-1,r*1.52),(.42,r*1.24),(.42,r),(-3,r)],26)
        g.disc('mouth',q-1.6*V,V,r*.84,1,24)
        g.disc('collar',q-.54*V,V,r*.48,1.12,18)
        g.disc('valve',q+.06*V,V,r*.23,.3,18)
    pad('mouth',0,1.25,-8.1,34,1.7,10,1.4)
    for x in (-19,19):
        pad('liner',x,3,6,4,3,13,1.6)
    # Molded housing and hinge are on the forward end only.
    g.replace(body,anchor+'Hardware_Satin_black_trim')
    pad(3,68,-20,53,35,13,32,5)
    pad(3,68,-15,57,31,9,25,3)
    g.replace(body,anchor+'Hardware_Gemini_alloy_graphite')
    g.disc(22,p(68,-14.5,67),U,3.7,33,18)
    # The original hinge rotated the door through the housing. The
    # offset axis lifts the cover above the rim before it turns outward.
    g.repivot(lid,a((-2038.1,716.3,1086.1))-8*V+26*W)
    g.replace(lid,'MY_Charge_Port_Flap_Satin_black_trim')
    pad(3,68,-5,32,29,12,15,3.2)
    g.replace(lid,'MY_Charge_Port_Flap_Wheel_hardware')
    g.disc(3,p(68,-8,32),U,6,26,20)
    g.part(body,'MY_Charge_Inlet_Arm')
    def gl(xyz):
        return (xyz[[0,2,1]]*[1,1,-1]/g.units).tolist()
    a0=p(68,-14,56)
    b0=p(68,-8,32)
    panel(g,3,(a0+b0)/2,(26,np.linalg.norm(b0-a0),7),2,U,b0-a0)
    g.nodes[body].setdefault('extras',{})['chargeSupport']=[gl(a0),gl(b0),gl(U*g.units)]
    # The outer ruby lens stops at the back shell, which is solid black.
    g.part(lid,'MY_Charge_Port_Flap_Inner_Panel')
    # Wrap the exposed margins so the ruby optic ends inside the black
    # rear carrier. Use the actual lens triangulation and its open edge.
    v,n,f=g.read('MY_Charge_Port_Flap_Mat_Taillamp_Ruby_Lens')
    lower=v-10*V
    g.put(3,lower,-n,f[:,::-1])
    edges=np.vstack((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]))
    _,i,count=np.unique(np.sort(edges,axis=1),axis=0,return_index=True,return_counts=True)
    for i,j in edges[i[count==1]]:
        vv=a([v[i]-.7*V,v[j]-.7*V,lower[j],lower[i]])
        nn=norm(np.cross(vv[1]-vv[0],vv[2]-vv[0]))
        if np.linalg.norm(nn)>.98:
            g.put(3,vv,[nn]*4,[(0,1,2),(0,2,3)])
    pad(3,-18,2,0,133,4,58,4)
    for z in (-18,17):
        pad('liner',-22,-.8,z,107,3.8,3.5,1.5)
    # Status badge on the housing.
    g.replace(body,anchor+'Charge_status_lens')
    for side in (-1,1):
        g.pipe(21,[p(67+side*x,-9,19+z) for x,z in [(0,2),(4,2),(6,1)]],.85,8)
        g.pipe(21,[p(67+side*x,-9,19+z) for x,z in [(0,4),(4,4),(6,3)]],.56,8)
    panel(g,21,p(67,-9,17),(1.6,2.,9.),.7,U,V)

def rounded_stack(g,mat,stations,sign=1,r=9,axis='x'):
    """Build a rolled door hem or other pressing from horizontal sections.

    Each row specifies height, aft, forward, inside and outside limits.
    """
    t=PchipInterpolator(a(stations)[:,0],a(stations)[:,1:],axis=0)
    z=np.unique(np.r_[a(stations)[:,0],np.arange(stations[0][0]+8,stations[-1][0],28)])
    vv=[]
    for h,(x0,x1,y0,y1) in zip(z,t(z)):
        rs=min(r,(y1-y0)*.46,(x1-x0)*.46)
        points=[]
        for i,(x,y) in enumerate(((x1-rs,y1-rs),(x0+rs,y1-rs),(x0+rs,y0+rs),(x1-rs,y0+rs))):
            for ang in np.linspace(i*pi/2,(i+1)*pi/2,5):
                points.append([x+rs*cos(ang),sign*(y+rs*sin(ang)),h])
        vv.append(points)
    vv=a(vv)
    if axis=='y':
        vv=vv[:,:,[1,0,2]]
        sign=-sign
    loft(g,mat,vv,sign<0,True)

def door_jamb(g,tag,base,hinge,paint,skin,hinges,seal,strike,sill):
    side=1 if tag.endswith('L') else -1
    pivot='Pivot_Door_'+tag
    # The hinge runs through the two concealed knuckles. The leading
    # edge of the door tucks behind the fixed lip as it swings out.
    x,y,z=hinge
    x-={'MY':53,'RaptorR':59,'ZR1X':24}[base]
    y-={'MY':76,'RaptorR':61,'ZR1X':24}[base]
    hinge=(x,y,z)
    newp=(x,y*side,z)
    g.repivot(pivot,newp)
    def p(x,y,z):
        return a([x,side*y,z])
    name=base+'_Door_Shell_Return_'+tag
    g.part(pivot,name)
    rounded_stack(g,paint,skin,side,9)
    # Inner compression seal on the moving panel.
    g.pipe('gasket',[p(*row) for row in seal],5,9,3)
    # Latch throat on the trailing edge, fork and fasteners.
    u,v,h=strike
    g.box('liner',p(u,v,h),(13,42,66),4)
    g.box('mouth',p(u-6,v,h+1),(6,34,19),2)
    for dz in (-21,21):pin(g,'valve',p(u-6,v,h+dz),-X,4,4)
    for dz in (-12,12):g.box('collar',p(u-8,v-2,h+dz),(5,23,4),1.2)
    # Sill, painted strike pillar and check plate. The contact geometry
    # sits behind the original door skin when the panel returns to rest.
    g.part(body,base+'_Body_Jamb_'+tag)
    left,right,yo,yi,bottom,top=sill
    g.box(paint,p((left+right)/2,(yo+yi)/2,bottom),(right-left,yo-yi,31),10)
    g.box('gasket',p((left+right)/2,yi+11,bottom+17),(right-left-52,16,13),5)
    width=min(right-left-82,620)
    g.box('liner',p((left+right)/2,(yo+yi)/2+4,bottom+16),(width,(yo-yi)*.6,8),3.7)
    for y in (-7,0,7):
        g.box('collar',p((left+right)/2,(yo+yi)/2+4+y,bottom+20),(width-68,2,1.7),.7)
    g.box('hinge',p(u-24,v,h),(9,45,68),3.6)
    g.pipe('valve',[p(u-25,v,h+d) for d in (-19,-13)]+[p(u-1,v,h-10),p(u+2,v,h),p(u-1,v,h+10),p(u-25,v,h+16)],3.8,10)
    for dz in (-24,24):pin(g,'fastener',p(u-19,v,h+dz),X,4,5)
    x,y,_=hinge
    for z in hinges:
        # Fixed knuckles above and below the moving hinge leaf.
        g.part(body,base+'_Body_Jamb_'+tag)
        g.box(paint,p(x+13,y-44,z),(18,77,73),4.8)
        g.disc('collar',p(x,y,z),Z,7,82,18)
        for t in (-1,1):
            g.box('hinge',p(x+5,y-9,z+t*24),(29,36,14),4)
            pin(g,'valve',p(x+6,y-59,z+t*19),-X,5,10)
        g.part(pivot,name)
        g.disc('hinge',p(x,y,z),Z,12,30,18)
        g.box('hinge',p(x-24,y-6,z),(48,18,24),4)
        g.box(paint,p(x-47,y-25,z),(13,51,46),4)
        pin(g,'collar',p(x-40,y-39,z),X,6,6)
    g.part(body,base+'_Body_Jamb_'+tag)
    g.box('liner',p(x+32,y-62,(top+bottom)/2),(72,76,top-bottom+9),13)
    for z in (hinges[0]+69,hinges[-1]-69):
        g.disc('gasket',p(x-4,y-64,z),X,16,12,20)
        g.disc('hinge',p(x-10,y-64,z),X,9,3,18)

def doors(g,car):
    for tag,s in [('L',1),('R',-1)]:
        if car=='chev':
            # On the C8 the rear bottom corner climbs up the intake.
            # Pull the straight trim sheet inside this turned edge.
            def reshape(v,n,f,index):
                x,y,z=v.T
                h=[242,264,344,412,492,563,708,823,900]
                low=np.interp(z,h,[260,112,-200,-283,-315,-307,-269,-250,-236])
                high=np.interp(z,h,[803,819,830,838,833,821,804,757,502])
                old=np.interp(z,h,[-404,-404,-380,-359,-330,-310,-280,-273,-262])
                upper=np.interp(z,h,[878,878,873,869,862,854,841,840,840])
                y-=s*68
                x[:]=low+(high-low)*(x-old)/(upper-old)
                return v,np.ones(len(v),bool)
            g.modify('Pivot_Door_'+tag,'ZR1X_Door_Card_'+tag,reshape)
            # The frit was originally part of the door shell. Keep it
            # with the glass when the frameless pane indexes down.
            pivot='Pivot_Door_'+tag
            name='ZR1X_Door_Shell_'+tag
            g.part(pivot,name)
            v,n,f=g.read(name,2)
            colors=g.decoded.colors
            groups=components(v,f)
            edge=groups==groups[v[:,2].argmax()]
            g.replacements[name]=[2]
            for piece,selection in [(name,~edge),('ZR1X_Glass_Door_Edge_'+tag,edge)]:
                g.part(pivot,piece)
                ix,fi=np.unique(f[selection[f].all(1)],return_inverse=True)
                color=colors[ix] if colors.dtype.kind=='u' else np.rint(255*colors[ix]).astype('uint8')
                g.restore[piece,7]={'color':color}
                # A partially retained primitive stays in the source node's
                # former local frame while new parts use the revised pivot.
                if piece==name:
                    original=a((930,s*840,640))
                    next_origin=a((893,s*898,640))
                    g.put(7,v[ix]+next_origin-original,n[ix],fi)
                else:
                    g.put(7,v[ix],n[ix],fi)
            door_jamb(g,tag,'ZR1X',(917,922,640),1,[
              (230,312,812,826,917),(264,55,833,811,908),(322,-154,851,805,909),
              (395,-284,858,776,893),(470,-342,862,767,848),(532,-340,862,759,821),
              (595,-332,859,754,829),(696,-322,849,764,871),(764,-309,823,745,862),
              (805,-298,789,716,824),(819,-297,745,711,803),(852,-260,81,692,798)],
              (415,671),[(-284,742,806),(-317,782,681),(-339,768,520),(-297,782,410),
              (-125,806,320),(88,818,261),(497,819,240),(781,820,245),(820,811,288),
              (856,768,454),(853,756,611),(826,753,745)],(-338,785,558),(-308,882,861,639,211,748))
            g.part(body,'ZR1X_Body_Jamb_'+tag)
            rounded_stack(g,1,[(199,-429,140,664,820),(280,-429,-56,660,815),
                    (386,-433,-315,663,794),(535,-430,-360,668,798),(755,-439,-369,664,819),
                    (850,-439,-374,655,792)],s,14)
            # Pull cup, pocket and interior support under the control pod.
            g.part('Pivot_Door_'+tag,'ZR1X_Door_Shell_Return_'+tag)
            g.box(1,(472,s*710,641),(508,122,107),22)
            panel(g,1,(373,s*729,601),(382,97,57),15,X-.23*Z,Y)
            g.box(1,(482,s*742,445),(550,99,102),21)
            g.box('mouth',(463,s*738,497),(429,68,9),4)
            g.box(1,(401,s*739,348),(409,103,109),17)
        if car=='ford':
            for row in ('F','R'):
                front=row=='F'
                side=row+tag
                if not front:
                    def fit(v,n,f,index):
                        v[:,0]=-930+(v[:,0]+1065)*.86
                        return v,np.ones(len(v),bool)
                    for name in g.nodes['Pivot_Door_'+side]['children']:
                        name=g.g['nodes'][name]['name']
                        if name.startswith('RaptorR_DoorCard_'):g.modify('Pivot_Door_'+side,name,fit)
                x0,x1=(1,1108) if front else (-967,-117)
                door_jamb(g,side,'RaptorR',(1172 if front else -29,983,980),0,[
                   (575,x0+24,x1-19,927,958),(600,x0+5,x1-4,908,966),
                   (650,x0,x1,912,970),(772,x0,x1,927,972),
                   (881,x0,x1,929,961),(1072,x0,x1,927,969),
                   (1235,x0,x1,926,975),(1325,x0,x1,918,973),
                   (1360,x0+7,x1-7,912,960),(1387,x0+22,x1-(169 if front else 42),909,945)],
                   (743,1233),[(x0+9,916,1359),(x0+1,925,1203),(x0,927,962),(x0+5,916,675),
                    (x0+49,916,603),(x0+149,916,596),(x1-133,916,596),(x1-31,916,602),
                    (x1,916,687),(x1,928,954),(x1,926,1224),(x1-(147 if front else 9),916,1350)],
                   (x0,945,1124),(x0-23,x1+52,943,807,574,1381))
            g.part(body,'RaptorR_Body_Jamb_F'+tag)
            rounded_stack(g,0,[(559,-113,-24,802,950),(701,-108,-27,806,943),
                   (1110,-91,-26,824,941),(1424,-92,-23,819,924),
                   (1670,-102,-21,801,843),(1920,-107,-19,717,752)],s,8)
            rounded_stack(g,0,[(565,-1104,-997,790,981),(801,-1104,-991,817,979),
                    (1203,-1104,-990,823,981),(1428,-1109,-990,815,949)],s,11)
            for x in (-89,-19):
                g.pipe('gasket',[(x,s*y,z) for y,z in [(861,582),(873,900),(866,1340),(843,1500),(757,1790),(727,1925)]],7,10)
        if car=='tesla':
            for row in ('F','R'):
                front=row=='F'
                side=row+tag
                pivot='Pivot_Door_'+side
                # Shape the lower rear corner of the trim around the wheel tub.
                def fit(v,n,f,index):
                    x,y,z=v.T
                    if front:
                        x[:]=-194+(x+289)*.885
                    else:
                        low=np.interp(z,[302,455,542,620,741,841,1100],[-909,-955,-984,-1024,-1124,-1195,-1222])
                        x[:]=-363+(x+310)*(-363-low)/966
                    return v,np.ones(len(v),bool)
                for idx in g.nodes[pivot]['children']:
                    name=g.g['nodes'][idx]['name']
                    if name.startswith('MY_Door_Card_') and name.endswith('Charcoal_upholstery'):g.modify(pivot,name,fit)
                if front:
                    stations=[(263,-162,821,785,841),(323,-195,842,755,850),
                     (482,-210,854,755,870),(746,-209,854,754,871),
                     (884,-206,851,754,823),(988,-215,839,744,791),(1039,-211,764,722,763)]
                    seal=[(-211,740,1010),(-210,751,778),(-210,755,488),(-190,758,329),
                          (-118,780,278),(0,781,274),(680,781,274),(805,781,280),
                          (842,755,336),(854,752,675),(850,745,903),(830,749,1009)]
                else:
                    stations=[(273,-913,-366,779,851),(322,-938,-345,754,858),
                      (466,-968,-341,755,873),(559,-1006,-338,755,859),
                      (631,-1062,-339,753,869),(750,-1179,-338,753,873),
                      (844,-1225,-339,754,856),(956,-1254,-342,752,809),
                      (1034,-1259,-350,745,792),(1081,-1244,-393,721,767)]
                    seal=[(-1248,739,1051),(-1242,747,914),(-1219,756,817),(-1146,756,719),
                          (-1028,756,589),(-962,753,446),(-927,760,327),(-907,771,291),
                          (-792,774,280),(-470,774,280),(-382,770,286),(-346,754,324),
                          (-339,753,566),(-339,753,827),(-352,747,1010)]
                door_jamb(g,side,'MY',(922 if front else -242,896,780),17,stations,
                          (484,848),seal,(-207 if front else -1180,806,759),
                          (-244 if front else -956,882 if front else -296,837,677,266,991))
            g.part(body,'MY_Body_Jamb_F'+tag)
            rounded_stack(g,17,[(256,-326,-230,742,864),(490,-323,-226,738,858),
                     (764,-322,-231,744,852),(1030,-346,-246,752,776)],s,9)
            rounded_stack(g,3,[(259,-1250,-965,662,841),(387,-1250,-982,676,842),
                     (561,-1249,-1035,669,844),(673,-1253,-1121,676,839),
                     (761,-1281,-1202,672,812),(963,-1350,-1286,673,797),
                     (1061,-1372,-1282,665,779)],s,8)
            g.pipe('gasket',[(-1306,s*691,1037),(-1252,s*727,856),(-1160,s*744,713),
                    (-1048,s*745,583),(-979,s*748,414),(-963,s*742,283)],6,10)

def liftgate(g):
    lid='Pivot_Liftgate'
    def fit(v,n,f,index):
        x,y,z=v.T
        y*=np.interp(z,[600,774,994,1100,1221],[.70,.734,.79,.84,.83])
        x-=np.interp(z,[600,740,964,1115,1210],[93,80,74,109,153])
        return v,np.ones(len(v),bool)
    g.nodes['MY_Liftgate_Interior_Trim_Satin_black_trim']['translation']=[-85/18,0,0]
    for name in ['MY_Liftgate_Interior_Trim_Charcoal_upholstery']:
        g.modify(lid,name,fit)
    g.part(lid,'MY_Liftgate_Shell_Return')
    # Join the inner molded panel to the turned lower hem below the glazing.
    rounded_stack(g,17,[(617,-438,438,-2340,-2210),(644,-453,453,-2357,-2207),
             (738,-476,476,-2299,-2182),(863,-494,494,-2274,-2159),
             (937,-494,494,-2275,-2136),(973,-446,446,-2287,-2131),
             (1033,-435,435,-2297,-2112),(1100,-490,490,-2256,-2100),
             (1145,-471,471,-2229,-2097),(1183,-422,422,-2196,-2110),(1204,-375,375,-2170,-2129)],1,21,'y')
    # Molded pull cup, emergency latch, release button and rubber stops.
    g.part(lid,'MY_Liftgate_Interior_Trim_Details')
    g.box('liner',(-2290,0,622),(108,116,25),7)
    g.box('mouth',(-2294,0,610),(61,32,8),3)
    for y in (-40,40):pin(g,'fastener',a((-2289,y,610)),-Z,5,4)
    for y in (-310,310):
        g.disc('gasket',(-2263,y,612),Z,13,16,24)
        g.disc('collar',(-2263,y,604),Z,10,5,24)
    g.box('liner',(-2242,-211,624),(61,56,17),5)
    g.box('hinge',(-2242,-211,615),(44,40,5),2)
    g.box('decal',(-2242,-211,612),(12,3,1),.4)
    for s in (-1,1):
        g.pipe('liner',[(-2243,s*437,656),(-2210,s*447,717),(-2172,s*474,869),
             (-2165,s*481,963),(-2116,s*504,1072),(-2116,s*514,1181)],8,9)
        g.pipe('liner',[(-2159,s*479,1139),(-2116,s*491,1175),
                   (-1881,s*518,1280),(-1627,s*539,1381),(-1397,s*536,1423)],16,12)
        g.pipe('liner',[(-1392,s*532,1425),(-1398,s*427,1437),
                   (-1397,s*218,1445),(-1396,0,1449)],19,12)
    g.part(body,'MY_Body_Liftgate_Jamb')
    # Weatherstrip and scuff plate follow the cargo sill through the roof rails.
    g.box('liner',(-2211,0,623),(164,888,41),12)
    for x in (-2268,-2251,-2234):
        g.box('hinge',(x,0,644),(7,827,4),1.6)
    g.box('mouth',(-2256,0,646),(74,138,10),4)
    g.pipe('valve',[(-2257,-24,648),(-2257,-21,666),(-2257,0,669),
                    (-2257,21,666),(-2257,24,648)],4,10)
    for s in (-1,1):
        g.pipe('gasket',[(-2268,0,657),(-2263,s*342,657),(-2217,s*457,669),
                    (-2177,s*497,728),(-2154,s*516,869),(-2128,s*521,1019),
                    (-1971,s*529,1174),(-1740,s*541,1290),(-1432,s*533,1396),
                    (-1377,s*394,1410),(-1370,0,1424)],10,11,5)
        rounded_stack(g,17,[(628,-2276,-2178,443,535),(682,-2222,-2142,475,555),
                 (812,-2182,-2115,497,556),(1006,-2148,-2071,499,559),
                 (1123,-2054,-1970,520,576)],s,14)

def truck_bed(g):
    g.part(body,'RaptorR_Bed_Threshold')
    g.box('liner',(-2899,0,891),(63,1632,30),7)
    for y in (-768,768):
        g.disc('hinge',(-2935,y,870),Y,26,125,24)
        g.disc('collar',(-2935,y,870),Y,18,136,18)
    # Fluted bed liner, inboard tie-downs and the face of the gate.
    for y in range(-500,501,76):
        g.box('liner',(-2045,y,918),(1550,41,9),4)
        g.box('hinge',(-2045,y,922),(1544,35,3.8),1.8)
    for s in (-1,1):
        for x in (-1360,-2760):
            g.box('liner',(x,s*822,989),(77,24,67),6)
            g.pipe('collar',[(x-24,s*810,985),(x-22,s*794,989),(x,s*793,993),
                       (x+22,s*794,989),(x+24,s*810,985)],4,8)
    g.part('Pivot_Tailgate','RaptorR_Tailgate_Inner_Stamping')
    g.box('liner',(-2887,0,1150),(17,1477,488),8)
    g.box('hinge',(-2879,0,1150),(7,1418,446),3.3)
    g.box('liner',(-2875,0,1150),(6,775,412),2.1)
    g.box('hinge',(-2872,0,1150),(5,744,393),2.4)
    for s in (-1,1):
        for k in range(5):
            g.box('liner',(-2873,s*539,980+31*k),(9,192,14),4)
        g.box('liner',(-2874,s*537,1268),(7,235,118),3)
        g.box('hinge',(-2871,s*537,1268),(4,207,96),1.7)
        for y in (28,356,677):
            for z in (941,1358):pin(g,'fastener',a((-2871,s*y,z)),X,5,4)
        for z in (952,1316):
            g.box('liner',(-2922,s*809,z),(49,19,49),7)
            pin(g,'valve',a((-2922,s*819,z)),s*Y,9,10)
        g.box('hinge',(-2933,s*811,1236),(48,5,51),2)
        g.box('mouth',(-2930,s*814,1244),(34,4,16),2)

def supports(g,car):
    # Fixed eye on the body and ball joint on the moving cover in millimeters.
    # The tubes overlap at rest and slide along their common axis in the viewer.
    specs={
      'ford':[('Pivot_Hood',(1992,759,1361),(1548,759,1432),12)],
      'tesla':[('Pivot_Front_Lid',(1700,575,892),(1377,575,992),9),
               ('Pivot_Liftgate',(-2050,522,1086),(-1683,522,1332),13)],
      'chev':[('Pivot_Front_Hood',(1330,720,707),(1145,720,760),8),
              ('Pivot_Rear_Hatch',(-1228,483,929),(-744,483,1043),10)]}
    meta=[]
    def xyz(point):
        return (a(point)[[0,2,1]]*[1,1,-1]/g.units).tolist()
    for side,tag in [(1,'L'),(-1,'R')]:
        for pivot,start,end,r in specs[car]:
            A=a(start)*[1,side,1]
            B=a(end)*[1,side,1]
            axis=norm(B-A); L=np.linalg.norm(B-A)
            name=pivot.replace('Pivot_','')+'_Support_'+tag
            g.part(body,'Body_'+name+'_Cylinder')
            g.lathe('liner',A,axis,[(0,r*.6),(8,r*.8),(17,r*.8),(19,r),(L*.8-6,r),
                        (L*.8-5,r+.8),(L*.8,r+.8),(L*.8+2,r-.8),(L*.8+2,r*.46)],20)
            g.part(body,'Body_'+name+'_Rod')
            g.disc('valve',B-axis*(L*.4),axis,r*.43,L*.80,16)
            for k,root,c in ((0,body,A),(1,pivot,B)):
                g.part(root,'Body_'+name+('_Top' if k else '_Foot'))
                g.box('liner',c+Z*(7 if k else -5),(42,23,23),6)
                g.disc('hinge',c,Y,13,31,16)
                pin(g,'valve',c-side*16*Y,-side*Y,6.1,5.5)
            meta.append({'pivot':pivot,'stem':'Body_'+name,'base':xyz(A),'end':xyz(B)})
        if car=='ford':
            A=a((-2871,side*815,1317)); B=a((-2937,side*815,1317))
            name='RaptorR_Tailgate_Cable_'+tag
            g.part(body,name)
            g.pipe('liner',np.linspace(A,B,33),5.2,9,1)
            for k,root,c in ((0,body,A),(1,'Pivot_Tailgate',B)):
                g.part(root,name+('_Eye' if k else '_Anchor'))
                g.box('liner',c,(35,21,59),6)
                pin(g,'valve',c-side*13*Y,-side*Y,10,9)
            meta.append({'pivot':'Pivot_Tailgate','cable':name,'base':xyz(A),'end':xyz(B)})
    g.nodes[body].setdefault('extras',{})['closureHardware']=meta
