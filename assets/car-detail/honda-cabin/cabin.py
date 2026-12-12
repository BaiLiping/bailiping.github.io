"""Photographic interior corrections for the US EM2, DC2 and FK8.

Run after fair-panels.py and before bake-contact.py:
   python3 assets/car-detail/honda-cabin/cabin.py INPUT_DIR OUTPUT_DIR

Inputs are smoothed civic.glb, integra.glb and honda_civic_type_r.glb, in
the layout used by d3f2288. See README.md for photo references. Use the
requirements for honda-mechanics.py. All coordinates in mm, nose at -X,
up +Y and driver on +Z. This is a visual reconstruction only.
"""
from pathlib import Path
import runpy
import sys
import numpy as np
from PIL import Image
from scipy.interpolate import CubicSpline
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

tools=runpy.run_path(str(Path(__file__).resolve().parents[1]/'honda-mechanics.py'))
Detail,DracoPy,unit,X,Y,Z,sides=[tools[k] for k in ('Detail','DracoPy','unit','X','Y','Z','sides')]
A=np.asarray
pi=np.pi

class Cabin(Detail):
    def __init__(self,path):
        super().__init__(path)
        self.key=path.stem
        self.source_views=len(self.doc['bufferViews'])
        self.mats.update({m.get('name'):i for i,m in enumerate(self.doc['materials'])})
        self.interior='Pivot_Interior_Cabin' if self.key.startswith('honda') else 'Interior'
        assert not any('_CONTACT' in p['attributes'] for m in self.doc['meshes'] for p in m['primitives'])
        self.mats.update(dict(black={'civic':1,'integra':44,'honda_civic_type_r':2}[self.key],
                           seat={'civic':34,'integra':86,'honda_civic_type_r':107}[self.key],
                           lid={'civic':34,'integra':90,'honda_civic_type_r':54}[self.key],
                           trim={'civic':5,'integra':44,'honda_civic_type_r':104}[self.key],
                           carpet={'civic':52,'integra':92,'honda_civic_type_r':107}[self.key]))
        self.create_material('Reinforced vinyl',(.024,.027,.031),.04,.47)
        self.mats['vinyl']=self.mats['Reinforced vinyl']
        self.create_material('Welt',(.013,.014,.017),0,.76)
        self.create_material('Button',(.67,.012,.014),.018,.38)
        self.create_material('Webbing trim',{'civic':(.105,.102,.117),'integra':(.042,.041,.053),'honda_civic_type_r':(.46,.011,.021)}[self.key],0,.73)
        # Repeating warp and twill with narrow bound selvedges. Webbing is
        # modelled in section on both sides, including the small edge radii.
        r,c=np.mgrid[:128,:256]
        lum=185+24*np.cos((c*2+r)*pi/5)+13*np.cos(c*pi/2)+8*np.cos(r*pi/2)
        edge=np.minimum(c,255-c)
        lum+=np.where(edge<18,16*np.cos(c*pi*.72)-9,0)+np.where((edge>18)&(edge<24),-24,0)
        img=Image.fromarray(np.uint8(lum)).convert('RGB')
        self.create_material('Woven belt',{'civic':(.244,.237,.268),'integra':(.102,.093,.132),'honda_civic_type_r':(.995,.025,.052)}[self.key],0,.78,img)

    def create_material(self,name,colour,metal,rough,texture=None):
        i=super().create_material(name,colour,metal,rough,texture)
        self.doc['materials'][i]['name']='Cabin | '+name
        return i

    def mesh(self,mat,verts,faces,normals=None,uv=None):
        v=A(verts,float).reshape((-1,3))
        surface=self.doc['materials'][self.mats[mat]] if mat in self.mats else {}
        if uv is None and ('baseColorTexture' in surface.get('pbrMetallicRoughness',{}) or 'normalTexture' in surface):
            uv=np.c_[v[:,0]+.64*v[:,1],v[:,2]+.2*v[:,1]]/175.
        super().mesh(mat,v,faces,normals,None if uv is None else A(uv,float).reshape(-1,2))

    def remove_components(self,parent,name,discard,deform=None):
        # The source merged unrelated trim by material. Filter disconnected
        # islands, keeping the original normals, UVs and vertex order on the
        # retained islands. Match using the centre of each island's bounds.
        self.part(parent,name,name)
        n=self.nodes[self.replace[name]]
        origin=self.groups[parent][1]+A(n.get('translation',[0,0,0]))
        prim,=self.doc['meshes'][n['mesh']]['primitives']
        ext=prim['extensions']['KHR_draco_mesh_compression']
        view=self.doc['bufferViews'][ext['bufferView']]
        off=view.get('byteOffset',0)
        old=DracoPy.decode(bytes(self.buf[off:off+view['byteLength']]))
        v=(old.points+origin)*self.scale
        self.mats[name]=prim['material']
        if deform:
            self.mesh(name,deform(v),old.faces,old.normals*np.sign(self.scale),old.tex_coord)
            return
        _,u=np.unique(v.round(2),axis=0,return_inverse=True)
        ij=u.ravel()[old.faces[:,[0,1,1,2,2,0]].reshape(-1,2)].T
        count,labels=connected_components(coo_matrix((np.ones(len(ij[0])),ij)),directed=False)
        groups=labels[u.ravel()]
        retain=np.ones(len(v),bool)
        for g in range(count):
            ids=groups==g
            pts=v[ids]
            if discard(*((pts.min(0)+pts.max(0))/2)):retain[ids]=False
        assert retain.any() and not retain.all(),name
        faces=(np.cumsum(retain)-1)[old.faces[retain[old.faces[:,0]]]]
        self.mesh(name,v[retain],faces,old.normals[retain]*np.sign(self.scale),
                  None if old.tex_coord is None else old.tex_coord[retain])

    def pack(self):
        # Bake tangent frames on newly added grain-textured leather after
        # Draco vertex reordering. Leave the input's streams untouched.
        for mesh in self.doc['meshes']:
            for p in mesh['primitives']:
                view=p.get('extensions',{}).get('KHR_draco_mesh_compression',{}).get('bufferView',-1)
                if view<self.source_views or 'normalTexture' not in self.doc['materials'][p['material']]:
                    continue
                v=self.doc['bufferViews'][view]
                o=v['byteOffset']
                md=DracoPy.decode(bytes(self.buf[o:o+v['byteLength']]))
                i,j,k=md.faces.T
                x,n,uv=map(lambda a:A(a,float),(md.points,md.normals,md.tex_coord))
                a,b=x[j]-x[i],x[k]-x[i]
                u,w=uv[j]-uv[i],uv[k]-uv[i]
                sign=np.sign(u[:,0]*w[:,1]-u[:,1]*w[:,0])[:,None]
                t=sign*(a*w[:,1,None]-b*u[:,1,None])
                h=sign*(b*u[:,0,None]-a*w[:,0,None])
                tx=np.zeros_like(n);ty=np.zeros_like(n)
                for inds in [i,j,k]:
                    np.add.at(tx,inds,t);np.add.at(ty,inds,h)
                n=unit(n)
                tangent=tx-n*(tx*n).sum(1)[:,None]
                bad=np.linalg.norm(tangent,axis=1)<1e-10
                tangent[bad]=np.cross(n[bad],np.eye(3)[np.argmin(abs(n[bad]),axis=1)])
                tangent=unit(tangent)
                handed=np.where((np.cross(n,tangent)*ty).sum(1)<0,-1.,1.)
                stream=self.blob(np.c_[tangent,handed].astype('<f4').tobytes())
                self.doc['bufferViews'][stream]['target']=34962
                p['attributes']['TANGENT']=len(self.doc['accessors'])
                self.doc['accessors'].append(dict(bufferView=stream,componentType=5126,count=len(x),type='VEC4'))
        super().pack()

    def solid(self,mat,c,t,u,rows,steps=4,caps=True):
        # Rounded sections normal to t. Rows contain station, full width,
        # full depth, corner radius and optional lateral/vertical displacement.
        c,t=A(c),unit(A(t))
        u=unit(u-t*(u@t))
        v=np.cross(t,u)
        rings=[]
        for z,w,h,r,*offset in rows:
            a,b=(offset+[0,0])[:2]
            x,y=rounded(w,h,r,steps)
            rings.append(c+t*z+(a+x[:,None])*u+(b+y[:,None])*v)
        self.loft(mat,rings)
        if caps:
            for side,ring in [(-1,rings[0]),(1,rings[-1])]:
                self.mesh(mat,[ring.mean(0),*ring],[(0,1+j,1+(j+side)%len(ring)) for j in range(len(ring))],
                          np.tile(side*t,(len(ring)+1,1)))

    def pad(self,mat,c,t,u,w,h,L,r,b=None):
        b=min(L*.35,r*.55,w*.2,h*.2) if b is None else b
        z=L*.5
        self.solid(mat,c,t,u,[(-z,w-2*b,h-2*b,r-b),(-z+.33*b,w-.5*b,h-.5*b,r-.22*b),
                                (-z+b,w,h,r),(z-b,w,h,r),(z-.33*b,w-.5*b,h-.5*b,r-.22*b),
                                (z,w-2*b,h-2*b,r-b)],3)

    def patch(self,mat,p,orientation):
        a,b=p.shape[:2]
        i=np.arange(a*b).reshape(a,b)[:-1,:-1].ravel()
        f=np.vstack([np.c_[i,i+b,i+b+1],np.c_[i,i+b+1,i+1]])
        ctr=(len(f)//4)
        l,m,n=p.reshape(-1,3)[f[ctr]]
        if np.cross(m-l,n-l)@orientation<0:f=f[:,::-1]
        self.mesh(mat,p,f)

def rounded(w,h,r,steps):
    r=np.clip(r,.17,min(w,h)*.498)
    a=np.concatenate([np.linspace(0,pi/2,steps+1)+j*pi/2 for j in range(4)])
    signs=np.repeat([[1,1],[-1,1],[-1,-1],[1,-1]],steps+1,axis=0)
    return (signs*([w/2-r,h/2-r])+r*np.c_[np.cos(a),np.sin(a)]).T

def belt(d,points,widths,w=46):
    # The width vector follows the visible roll from the guide down to the
    # floor or cushion. Each station is perpendicular to the local path.
    pts=A(points,float)
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
    spline=CubicSpline(arc,pts,bc_type='natural')
    s=np.unique(np.r_[arc,np.arange(0,arc[-1],18.)])
    ctr=spline(s)
    t=unit(spline(s,1))
    u=A(widths)
    if u.ndim>1:u=CubicSpline(arc,u,bc_type='natural')(s)
    v=unit(np.cross(t,u));u=unit(np.cross(v,t))
    section=np.array([[.50,0],[.495,.68],[.46,.85],[.38,.75],[.18,.97],[0,1.08],
        [-.18,.97],[-.38,.75],[-.46,.85],[-.495,.68],[-.5,0],[-.495,-.68],
        [-.46,-.85],[-.38,-.75],[-.18,-.56],[0,-.52],[.18,-.56],[.38,-.75],[.46,-.85],[.495,-.68]])
    p=ctr[:,None,:]+section[None,:,0,None]*w*u[:,None,:]+section[None,:,1,None]*v[:,None,:]
    j=np.arange(p.size//3).reshape(len(s),-1)
    k=np.roll(j,-1,axis=1)
    f=np.vstack([np.stack([j[:-1],k[:-1],k[1:]],axis=2),np.stack([j[:-1],k[1:],j[1:]],axis=2)])
    uv=np.zeros((len(s),len(section),2))
    uv[:,:,0]=section[:,0]+.5;uv[:,:,1]=s[:,None]/23
    d.mesh('Woven belt',p,f,uv=uv)
    def frame(progress):
        x=progress*arc[-1]
        i=np.argmin(abs(s-x))
        return spline(x),t[i],u[i],v[i]
    return frame

def slot(d,c,t,u,w,h,opening,mat='vinyl',sw=6):
    # Through-opening for the webbing or tongue, with a folded inner lip.
    z=sw*.5
    a,b=opening
    r=min(h*.42,4.2)
    d.solid(mat,c,t,u,[(-z+.8,w,h,r),(z-.8,w,h,r),(z,w-1.6,h-1.6,r-.7),
                      (z,a+1,b+1,2.1),(z-.6,a,b,1.5),(-z+.6,a,b,1.5),
                      (-z,a+1,b+1,2.1),(-z,w-1.6,h-1.6,r-.7),(-z+.8,w,h,r)],caps=False)

def tongue(d,frame,at,side=1):
    p,t,u,n=frame(at)
    n=n*side
    # A black-coated slider remains over the strap. The steel blade is
    # offset away from it and has a punched rectangular lock aperture.
    slot(d,p,t,u,60,11,(49.5,3.8),sw=11)
    d.pad('vinyl',p+6*n+4*t,t,u,48,4.6,15,2)
    d.pad('edge',p+7.25*n+13*t,n,u,29,9,2.35,2.9)
    slot(d,p+7.25*n+27*t,n,u,23,24,(12.5,11.5),'edge',sw=2.45)
    d.pin('black',p+t*14-n*1.1,p+t*14-n*2.6,4)
    d.pin('black',p+t*14+n*1.1,p+t*14+n*2.5,4)

def socket(d,p,t,u,anchor,front=True):
    # p is the centre of the release face. The slot stays separate from the
    # bright press button, even in a steep overhead console view.
    p=A(p,float);t=unit(A(t)); u=unit(u-t*(u@t));v=np.cross(t,u)
    h=60 if front else 52
    d.solid('vinyl',p,t,u,[(-h,37,22,6),(-h+5,45,28,8),(-h+16,50,31,7),
       (-16,52,32,5),(-4,52,32,5),(-1,51,31,5),(0,49,29,5),(0,44,24,3),
       (-1,43,23,3),(-7,43,23,3)])
    d.pad('shadow',p-t*4.4,t,u,43,23,3,3)
    d.pad('darksteel',p-v*7.7-t*.8,t,u,39,7.4,2.2,2)
    d.pad('shadow',p-v*7.7+t*.2,t,u,31,4.6,.7,1.8)
    d.pad('Button',p+v*4.6+t*.4,t,u,41,13.4,6.6,3)
    d.pad('oxide',p+v*4.6+t*3.69,t,u,33,1.35,.27,.54)
    a=A(anchor);e=p-t*(h-5);g=unit(e-a);L=np.linalg.norm(e-a)
    d.pad('Welt',(e+a)/2,g,u,34,19,L+8,6)
    if front:
        for i in np.arange(6,min(75,L-4),5.4):
            d.pad('vinyl',e-g*i,g,u,36,22,3.2,8)
        d.pad('black',a+g*7,g,u,39,26,26,6)
    else:
        d.pad('vinyl',e-g*3,g,u,36,20,10,5)

def guide(d,p,s,t,u,reach=25):
    outward=Z*s;p=A(p)
    d.pad('black',p+outward*(reach-4)+Y*19,outward,X,59,64,16,19)
    d.solid('vinyl',p+Y*18,-outward,X,[
      (-reach,54,60,20),(-reach+7,53,60,20),(-6,46,46,17),(-2,43,38,16),(2,40,34,14)])
    d.pin('black',p+Y*25-outward,p+Y*25-outward*4,11)
    slot(d,p,t,u,64,12,(50,4),'black',sw=10)

def front_web(d,s,path,widths,progress,reach=25):
    fn=belt(d,path,widths)
    p,t,u,n=fn(.025)
    guide(d,p,s,t,u,reach)
    tongue(d,fn,progress,1 if fn(progress)[3]@Z*s<0 else -1)
    p,t,u,n=fn(1.)
    d.pad('vinyl',p-20*t,t,u,52,10,53,4)
    d.pin('darksteel',p-3*t-7*n,p-3*t+7*n,14)
    d.pin('steel',p-3*t-9*n,p-3*t+9*n,8.5,6)
    return fn


def headrest(d,s):
    # EM2 has a through-opening, with cloth wrapping the entire inner return.
    z=s*372
    c=np.array([694,1026,z])
    q=unit(np.array([1,-.225,0]))
    d.solid('seat',c,q,-Z,[(-41,137,69,26),(-56,151,87,32),(-59,184,125,34),
        (-53,216,153,41),(-35,229,169,44),(-6,233,174,48),(22,231,173,46),
        (48,217,163,40),(62,189,131,38),(61,159,92,28),(42,137,72,25),
        (18,132,67,22),(-13,132,66,21),(-41,137,69,26)],8,False)
    u,v=rounded(233,174,48,7)
    ring=c-q*6-u[:,None]*Z+v[:,None]*np.cross(q,-Z)
    d.hose([*ring,ring[0]],1.35,'Welt',count=6)
    for k in (-65,65):
        p=A([679,928,z+k])
        d.pin('vinyl',p-4*Y,p+7*Y,15)
        d.pin('edge',p+4*Y,p+24*Y+5*X,7.3)

def handbrake(d,dc2):
    # Sculpted storage box, handbrake clearance and padded lid. On the Civic
    # the leading edge is notched on the passenger side of the lever.
    if dc2:
        d.solid('black',[0,0,0],Y,Z,[(326,169,264,25,0,372),(425,178,278,27,0,369),
            (491,167,229,27,0,400),(519,162,200,26,0,414),(526,154,192,25,0,414)])
        d.solid('lid',[0,0,0],X,-Z,[
            (284,125,23,11,0,545),(288,142,36,16,0,547),(305,159,53,22,0,547),
            (352,170,64,26,0,555),(450,164,68,31,0,561),(503,146,61,24,0,552),(511,130,38,16,0,551)])
        for k in [-1,1]:
            d.hose([[289,542,k*68],[311,547,k*79],[366,550,k*85],[453,558,k*82],[501,550,k*73]],1.9,'Welt')
            d.solid('vinyl',[0,0,k*64],X,-Z,[
             (-30,31,25,10,0,429),(31,39,46,16,0,435),(141,40,58,14,0,444),(199,46,83,19,0,454),
             (245,48,129,20,0,469),(307,48,174,21,0,458),(407,37,177,16,0,447)])
            for j in (0,1):
                p=A([218+49*j,510+25*j,k*65])
                d.pad('black',p,unit(Y-X*.52),Z,26,46,5,4)
        d.pad('shadow',[66,425,0],Y,Z,107,177,10,16)
        d.pad('vinyl',[66,430,0],Y,Z,93,154,3,14)
        a=A([277,435,0]);b=A([76,533,0])
    else:
        d.solid('vinyl',[0,0,0],Y,Z,[(310,156,304,24,0,349),(382,178,323,25,0,349),
             (467,165,301,19,0,360),(508,160,302,17,0,359),(514,155,296,18,0,359)])
        d.pad('Welt',[359,516,0],Y,Z,157,293,8,19)
        d.solid('lid',[0,0,0],X,-Z,[
            (178,66,20,9,-38,552),(184,89,44,20,-38,550),(202,100,60,21,-36,550),
            (231,106,65,21,-34,551),(255,114,66,21,-30,553),(266,143,69,21,-14,554),
            (281,168,71,22,0,555),(365,172,78,26,0,558),(468,165,79,31,0,558),
            (506,160,66,26,0,552),(517,141,49,21,0,550)])
        d.hose([[185,550,82],[202,550,86.5],[230,551,87.6],[283,555,84.6],[365,558,86.6],[468,558,83],[506,552,80.4]],1.25,'Welt')
        d.hose([[183,547,-4],[215,551,-14],[251,552,-25],[269,552,-66],[296,553,-85],
                [393,558,-86],[499,553,-80]],1.25,'Welt')
        d.pad('black',[190,523,40],X,-Z,49,11,14,4)
        a=A([250,427,-49]);b=A([36,538,-54])
    t=unit(b-a)
    d.turn('Welt',b,t,[(14,-229),(21,-215),(19,-162),(14,-138),(15,-130),(14,-119),(14,-7)],20)
    d.turn('vinyl',b,t,[(13,-129),(15,-127),(16,-107),(17,-19),(16,-5),(14,-2),(7,-2),(6,-6)],26)
    d.pin('shadow',b-t*6,b-2*t,9)
    d.pin('edge',b-4*t,b+12*t,5.9,22)
    d.hose([b-118*t+15.2*Y,b-80*t+17.6*Y,b-45*t+17.7*Y,b-14*t+17.6*Y],.95,'Welt',count=6)

def em2_bench(d):
    def luggage(v):
        # Keep the trunk carpet on the cargo side of the sloping backrest.
        height=np.clip((v[:,1]-431)/494,0,1)
        edge=1226+205*height+34*height**2
        v[:,0]=np.maximum(v[:,0],edge)
        return v
    d.remove_components('LuggageLiner','LuggageLiner · Charcoal needle-pile carpet',None,luggage)
    # Use the actual split back profile rather than a straight flat strip.
    def back(t,k):
        z=k*(654-41*t*t)
        b=np.exp(-((abs(z)-554)/83)**2)+.65*np.exp(-(z/124)**4)
        x=1186+205*t+34*t*t-49*b*np.sin(pi*t)**.8-13*np.sin(pi*t)
        x+=9*np.exp(-((t-.60)/.045)**2)*np.exp(-((abs(z)-360)/180)**4)
        return A([x-19-19*np.sin(pi*t)*abs(k),431+494*t-38*abs(k)**4*t*t,z])
    d.remove_components('RearBench','RearBench · Satin black trim',lambda x,y,z:1140<x<1190 and y<448)
    d.part('RearBench','Three rear shoulder belts','RearBench · Gray seat belt webbing')
    for s in (-1,1,0):
        points=[back(t,s*(.87+.034*t) if s else .225+.133*t) for t in np.linspace(.012,.98,19)]
        points.append(back(1,s*.904 if s else .358)+Y*4)
        lip=points[-1]+X*26+Y*12
        if s:lip+=Y*13+Z*25*s
        points+=[lip,lip+X*35-Y*3,lip+X*55-Y*25]
        points=[points[0]-Y*22-X*17,points[0]-Y*2-X*15,*points]
        fn=belt(d,points[::-1],Z)
        tongue(d,fn,.875,1)
        p=points[-2]
        slot(d,p,unit(X-Y*.45),Z,62,12,(49,5),'black',sw=10)
        d.pad('vinyl',p-Y*9,Y,Z,71,37,14,5)
    d.part('RearBench','Cushion returns and rear shelf')
    d.pad('seat',[1194,412,0],Y,Z,1230,76,62,20)
    d.pad('carpet',[732,326,0],X,Z,1260,142,58,25)
    d.pad('trim',[1557,922,0],Y,Z,1228,253,42,21)
    for s in (-1,1):
        d.pad('trim',[1270,672,s*648],Z,X,338,487,70,26)
    d.part('RearBench','Three rear belt receivers','RearBench · Buckle release red')
    for k in (1,-1):
        socket(d,[1116,438,k*215],unit(-X+.18*Y+.32*k*Z),Z,[1185,399,k*176],False)
        p=A([1191,460,k*521])
        d.pin('vinyl',p+9*X,p-7*X,7)
    socket(d,[1110,455,-106],unit(-X+.25*Y+.29*Z),Z,[1186,411,-154],False)

def em2(d):
    for s,k in [(1,'SeatLeft'),(-1,'SeatRight')]:
        d.remove_components(k,k+' · Dark gray woven upholstery',lambda x,y,z:y>933)
        d.remove_components(k,k+' · Satin black trim',lambda x,y,z:y>935 or abs(z)<180)
        d.remove_components(k,k+' · Weatherstrips',lambda x,y,z:y>335)
        d.part(k,k+' belt receiver and bellows',k+' · Buckle release red')
        socket(d,[242,504,134*s],unit(Y-.58*X),X,[331,330,146*s])
        d.part(k,k+' open cloth head restraint and tracks')
        headrest(d,s)
        d.solid('vinyl',[0,0,566*s],X,-Z,[(216,24,42,10,0,345),(285,42,66,16,0,351),
          (365,43,82,18,0,360),(452,48,94,20,0,387),(486,34,81,14,0,393)])
        d.pin('black',[377,380,580*s],[377,380,597*s],29)
        d.pad('vinyl',[307,375,599*s],unit(Y-.13*X),X,142,28,21,12)
        for z in [s*(372-147),s*(372+147)]:d.pad('black',[362,293,z],X,Z,43,46,102,10)
        if s<0:
            # Front passenger seat-back map pocket.
            d.solid('seat',[0,0,-372],Y,Z,[(424,274,31,13,0,519),(469,302,40,16,0,541),
               (620,321,57,20,0,604),(645,316,61,24,0,617)])
            d.pad('Welt',[628,646,-372],Y,Z,284,30,3,13)
            d.hose([[645,642,-515],[651,637,-371],[644,642,-225]],3.8,'seat')
    d.part('Interior','Pillar guides and parked front webbing')
    d.solid('carpet',[0,0,0],X,-Z,[
        (404,1169,44,18,0,294),(445,1220,66,23,0,302),
        (527,1290,74,23,0,309),(665,1310,77,24,0,307),(814,1304,81,27,0,319)])
    d.solid('carpet',[0,0,0],X,-Z,[
        (448,209,94,34,0,352),(496,283,117,43,0,356),
        (609,322,127,45,0,353),(727,334,116,43,0,353),(781,299,98,42,0,350)])
    for s in (-1,1):
        d.solid('trim',[0,0,0],Y,Z,[(277,55,112,20,s*720,569),(767,53,92,20,s*717,561),
         (909,51,84,18,s*722,551),(1091,50,80,18,s*680,528),(1254,52,77,20,s*632,505),
         (1295,44,70,19,s*612,498)])
        front_web(d,s,[[521,1125,s*636],[519,1087,s*639],[509,952,s*648],
             [493,815,s*647],[463,661,s*641],[406,480,s*637],[324,289,s*633]],
             [X,X,X,X,X,X+.18*s*Z,X+.45*s*Z],.526,30)
        # Upper quarter-panel return and moulded armrest behind the door.
        d.solid('trim',[0,0,0],X,-Z,[(565,45,92,21,-710*s,880),(624,62,106,22,-708*s,890),
              (875,76,108,25,-685*s,899),(1115,80,111,25,-660*s,910),(1286,84,94,20,-636*s,916),
              (1398,75,60,17,-622*s,918)])
        d.solid('vinyl',[0,0,0],X,-Z,[(623,48,31,13,-642*s,548),(650,79,55,16,-645*s,552),
            (735,92,66,25,-630*s,567),(900,87,70,26,-609*s,580),(1078,85,66,21,-603*s,586),
            (1168,44,50,17,-605*s,583)])
        d.solid('trim',[0,0,0],Y,Z,[(933,70,325,27,s*657,1330),(975,68,315,26,s*647,1320),
             (1072,60,243,21,s*628,1218),(1185,55,200,23,s*600,1068),(1293,54,149,22,s*561,908)])
        d.pad('carpet',[999,453,s*652],Z,X,396,287,72,29)
    em2_bench(d)
    d.remove_components('Console','Console · Weatherstrips',lambda x,y,z:x>0)
    d.part('Console','Padded notched armrest and raised lever','Console · Dark gray woven upholstery')
    handbrake(d,False)
    d.solid('vinyl',[0,0,0],X,-Z,[(-139,181,70,11,0,359),(79,179,73,13,0,357),
            (124,184,85,11,0,361),(192,184,120,14,0,375),(231,175,120,14,0,381)])
    d.pad('Welt',[-46,395,0],Y,Z,145,151,3,14)
    d.pad('black',[-49,397,0],Y,Z,136,140,4,11)
    d.pad('vinyl',[-2,400,0],Y,Z,71,8,4,3)
    d.part('Dashboard','Moulded rubber pedal tread and footrest')
    for z,w,h in [(490,62,51),(370,71,52),(273,41,87),(597,70,166)]:
        c=A([-561 if z<550 else -586,349 if z<550 else 350,z])
        t=unit(X+Y*.50)
        v=np.cross(t,Z)
        d.pad('black',c,t,Z,w,h,22,8)
        d.pad('vinyl',c+t*11,t,Z,w-6,h-6,5,6)
        for y in np.arange(-h*.33,h*.4,9):
            d.pad('Welt',c+t*14+v*y,t,Z,w-14,4.2,2,1.3)
        if z<550:d.pin('darksteel',c-17*t,[-649,438,z],9,10)


def dc2_rear(d):
    # The GS-R coupe has two distinct rear positions. A central leather
    # divider wraps the open tray. The bolster on each seat continues out
    # to the lower quarter card and the side-mounted rear retractor cover.
    d.part('Interior','GS-R split folding rear seat and leather inserts')
    d.pad('carpet',[627,246,0],Y,Z,1368,590,68,33)
    d.pad('carpet',[875,321,0],Y,Z,1230,352,121,41)
    for s in (-1,1):
        z=s*355
        d.solid('seat',[0,0,z],X,-Z,[
          (744,373,61,28,0,412),(752,422,108,48,0,418),(782,476,136,54,0,424),
          (833,495,149,58,0,425),(872,503,141,52,0,421),(1038,506,115,43,0,402),
          (1148,495,103,43,0,396),(1232,469,95,36,0,397)])
        d.solid('seat',[0,0,z],Y,Z,[
          (398,493,91,36,0,1192),(433,526,140,51,0,1195),(470,526,157,48,0,1203),
          (564,523,147,48,0,1220),(677,520,141,38,0,1244),(789,509,144,35,0,1267),
          (831,485,146,47,0,1276),(857,439,124,44,0,1282),(865,360,87,36,0,1282)])
        def back(t,k):
            a=abs(k)
            x=1116+81*t-28*np.sin(pi*t)-11*a**3+6*np.exp(-((t-.5)/.041)**2)
            y=476+285*t+2*np.sin(t*pi)-a**5*8*(2*t-1)
            return A([x,y,z+161*k])
        def cushion(t,k):
            h=np.interp(t,[0,.25,.58,1],[497,485,468,457])
            return A([853+279*t,h+14*abs(k)**3-3*np.sin(pi*t),z+157*k])
        for fn,normal in [(back,-X),(cushion,Y)]:
            d.patch('seat',A([[fn(t,k)for k in np.linspace(-1,1,25)]for t in np.linspace(0,1,29)]),normal)
            for k in (-1,1):
                line=A([fn(t,k) for t in np.linspace(0,1,14)])
                d.hose(line+normal*.65,2.4,'Welt',count=6)
                d.hose(line+normal*1.35-k*4*Z,.8,'vinyl',count=5)
                # Round returns to the surround, with no free panel edges.
                d.patch('seat',A([line,line-40*normal+24*k*Z]),Z*k)
            for t in [0,1]:
                line=A([fn(t,k) for k in np.linspace(-1,1,21)])
                d.hose(line+normal*.65,2.3,'Welt',count=6)
                d.patch('seat',A([line,line-42*normal+(2*t-1)*16*(Y if fn is back else X)]),
                        (2*t-1)*(Y if fn is back else X))
        d.hose([back(.5,k)-X for k in np.linspace(-1,1,12)],1.9,'Welt',count=7)
        d.solid('seat',[0,0,0],Y,Z,[
          (429,168,113,35,s*86,1197),(674,184,147,38,s*96,1224),
          (804,191,133,33,s*101,1262),(851,174,113,42,s*103,1262)])
        d.solid('seat',[0,0,0],X,-Z,[(757,70,113,27,-s*110,412),
            (798,82,160,29,-s*114,428),(1007,88,137,28,-s*112,425),(1143,84,108,28,-s*109,414)])
        d.hose([[760,455,s*137],[800,501,s*144],[929,499,s*145],[1089,476,s*146]],1.8,'Welt')
    d.solid('vinyl',[938,0,0],Y,Z,[(334,195,349,23),(453,188,356,28),(476,188,354,31),
        (481,182,350,28),(481,153,318,27),(476,146,310,25),(434,141,306,22),(427,131,295,21)])
    d.pad('Welt',[938,430,0],Y,Z,132,296,6,21)

def dc2(d):
    d.remove_components('Interior','Interior · Ebony leather',lambda x,y,z:x>700 or 330<x<455 and y<555)
    d.remove_components('Interior','Interior · Satin black trim',lambda x,y,z:x>900)
    d.remove_components('Interior','Interior · Weatherstrips',lambda x,y,z:x>0)
    d.part('Interior','Leather armrest, console well and lever')
    handbrake(d,True)
    dc2_rear(d)
    d.part('Interior','Quarter cards with speaker grilles, storage and armrests')
    for s in [-1,1]:
        d.solid('trim',[0,0,0],X,-Z,[
         (509,55,529,27,-s*710,564),(581,91,592,37,-s*709,572),
         (764,122,594,44,-s*702,575),(936,123,562,44,-s*701,596),
         (1136,101,477,37,-s*685,641),(1314,73,340,28,-s*648,720)])
        d.solid('seat',[0,0,0],X,-Z,[
         (546,59,93,26,-s*676,816),(641,89,116,43,-s*675,824),(1088,81,120,31,-s*656,832),
         (1321,62,99,26,-s*635,839)])
        d.solid('vinyl',[0,0,0],X,-Z,[
         (648,63,61,19,-s*638,536),(697,90,90,39,-s*630,549),(878,89,92,32,-s*619,562),
         (1080,97,96,31,-s*605,574),(1154,63,80,23,-s*601,582)])
        p=A([953,698,621*s])
        d.pad('black',p,-s*Z,X,283,136,25,48)
        d.pad('shadow',p-s*Z*13,-s*Z,X,267,125,5,45)
        for h in range(-52,57,8):
            w=246-53*(h/56.)**4
            d.pad('vinyl',p-s*Z*16.5+Y*h,X,Y,4,5,w,1.8)
        d.solid('trim',[0,0,0],Y,Z,[(837,61,113,27,685*s,590),(976,63,89,22,663*s,579),
           (1099,57,80,20,639*s,563),(1227,48,59,22,595*s,531)])
        d.solid('trim',[0,0,0],Y,Z,[(860,80,295,31,s*649,1330),(919,82,262,24,s*647,1291),
               (1055,65,191,21,s*606,1179),(1177,66,154,22,s*569,1049)])
    # Keep the existing webbing node for inspection and move its attachment
    # from the exterior group to the quarter trim in the cabin assembly.
    name='Front and rear seat belt webbing'
    i=next(i for i,n in enumerate(d.nodes) if n['name']==name)
    d.nodes[d.groups['Body'][0]]['children'].remove(i)
    d.nodes[d.groups['Interior'][0]]['children'].append(i)
    d.part('Interior','Front and rear seat belt webbing',name)
    for s in [-1,1]:
        front_web(d,s,[[555,1108,s*610],[553,1076,s*615],[540,986,s*620],[521,801,s*627],
            [491,635,s*622],[449,448,s*617],[388,283,s*613]], [X,X,X,X,X,X-.13*s*Z,X-.4*s*Z],.438,31)
        p=A([1205,934,s*576])
        path=[p+Y*22,p,p-X*11-Y*41,[1148,756,s*578],[1108,617,s*578],
              [1063,510,s*572],[1056,482,s*569],[1067,450,s*567]]
        fn=belt(d,path,[Z,Z,Z,Z,Z,Z,Z+.13*X,Z+.18*X])
        c,t,u,n=fn(.048)
        d.pad('vinyl',c+s*26*Z+Y*21,Z,X,75,80,62,26)
        d.pad('trim',c+s*10*Z+Y*22,-X,Z,74,57,54,21)
        slot(d,c,t,u,62,13,(50,4),'black',sw=10)
        tongue(d,fn,.856,1)
    d.part('Interior','Front and rear belt receivers','Front seat belt receivers')
    for s in [-1,1]:
        socket(d,[217,495,s*140],unit(Y-.48*X),X,[301,326,s*147])
        socket(d,[1057,487,s*184],unit(-X+.64*Y+.38*s*Z),Z,[1135,438,s*160],False)
        for k in [-1,1]:
            z=372*s+146*k
            d.pad('black',[99,275,z],X,Y,32,31,420,9)
            d.pad('darksteel',[98,293,z],X,Y,18,24,395,5)
        # Lower seat hinge cover and reclining lever.
        d.solid('vinyl',[0,0,s*568],X,-Z,[
            (105,21,30,8,0,320),(142,34,47,14,0,326),(274,43,78,17,0,343),
            (306,49,92,21,0,366),(337,39,73,18,0,366)])
        d.pin('black',[294,365,589*s],[294,365,602*s],22)
        d.pad('vinyl',[250,352,604*s],unit(X+.18*Y),Y,23,14,101,6)

def fk8_bucket(d,s):
    root=d.interior
    z=s*375
    name='Civic_Seat_'+('FL' if s>0 else 'FR')
    d.mats['sport']=d.mats['Mat_TypeR_Red_Alcantara']
    d.mats['suede']=d.mats['Mat_Interior_Black_Suede']
    # The red seat cushion rolls over the nose and dips towards the
    # backrest, with a pair of flaring, dark inserts in the face.
    d.part(root,name+'_Red',name+'_Red')
    def cover(t,k):
        x=-447+t*505+33*abs(k)**3*(1-2*t)
        w=216+5*np.sin(pi*t)-12*t*t
        h=466-51*t+77*abs(k)**3*(.47+.59*np.exp(-((t-.35)/.31)**2))
        h-=64*max(0,1-t/.135)**2
        h-=5*np.exp(-((t-.155)/.017)**2)+4*np.exp(-((t-.526)/.013)**2)
        return A([x,h,z+k*w])
    ts=np.linspace(0,1,69);ks=np.linspace(-1,1,33)
    d.patch('sport',A([[cover(t,k)for k in ks]for t in ts]),Y)
    d.patch('sport',A([[cover(0,k)+[15*t,-72*t,0] for k in ks] for t in np.linspace(0,1,9)]),-X)
    d.solid('suede',[0,0,z],Y,Z,[(288,382,431,42,0,-169),(311,409,493,58,0,-175),(344,421,488,58,0,-178),
                                (373,416,461,48,0,-176),(392,396,427,46,0,-175)])
    for k in (-1,1):
        def band(t,u):
            begin=.24+.174*(1-t)+.115*np.exp(-((t-.125)/.18)**2)
            end=.674+.048*np.cos(pi*t)-.18*np.exp(-((t-.126)/.115)**2)
            return cover(t,k*(begin+u*(end-begin)))+1.5*Y
        bt=np.linspace(.131,.905,56)
        d.patch('suede',A([[band(t,u) for u in np.linspace(0,1,10)]for t in bt]),Y)
        for u in (0,1):d.hose([band(t,u) for t in bt[::3]],1.08,'Welt',count=6)
        def skirt(t,u):
            p=cover(t,k)
            h=p[1]-317
            return p+[-7*u,-h*u,k*(15*np.sin(pi*u)**.58-14*u**5)]
        d.patch('suede',A([[skirt(t,u) for u in np.linspace(0,1,17)]for t in ts]),k*Z)
        for u in (.215,.257):
            d.hose([skirt(t,u)+k*.8*Z for t in ts[::3]],.85,'Webbing trim',count=6)
        for t in (0,1):
            d.patch('suede',A([[skirt(t,u),skirt(t,u)-29*k*Z]for u in np.linspace(0,1,17)]),(2*t-1)*X)
        d.hose([cover(t,.974*k)+1.4*Y for t in ts[::3]],1.18,'Webbing trim',count=6)
    d.part(root,name+'_Trim',name+'_Trim')
    for k in (-1,1):
        # Curving bolsters roll over a lower molded slider.
        d.solid('vinyl',[0,0,z],X,-Z,[
          (-397,27,42,13,-k*180,300),(-361,61,79,22,-k*184,312),
          (-313,67,85,23,-k*185,315),(-144,74,96,23,-k*183,322),
          (-18,73,93,26,-k*182,324),(64,74,95,29,-k*187,331),
          (93,59,68,21,-k*188,335)])
        d.pad('black',[-141,265,z+k*153],X,Y,39,48,485,8)
        d.pad('darksteel',[-121,285,z+k*153],X,Y,18,37,469,6)
        for x in (-372,115):
            p=A([x,250,z+k*154])
            d.pad('black',p,Y,X,85,66,21,8)
            d.pin('darksteel',p+Y*9,p+Y*15,11,6)
    p=A([-92,333,z+s*222])
    d.pad('black',p,s*Z,X,187,39,17,18)
    d.pad('vinyl',p+s*11*Z-Y*3,s*Z,X,153,23,10,9)
    if s>0:
        d.pad('black',[-224,335,z+s*224],Z,X,143,41,20,20)
        d.pad('vinyl',[-233,334,z+s*234],Z,X,107,30,11,13)
    # Back of the molded bucket has a continuous dark skin behind each
    # recessed shoulder opening. Leave the existing front bezel in place.
    for k in (-1,1):
        p=A([227,935,z+118*k])
        d.pad('suede',p,unit(X-.26*Y),Z,125,99,15,37)
    d.solid('suede',[0,0,z],Y,Z,[(426,327,55,18,0,45),(560,357,64,26,0,91),
        (679,359,54,24,0,135),(838,343,42,18,0,182),(936,329,46,20,0,209),
        (970,291,39,18,0,223),(1013,206,35,16,0,231),(1137,195,34,16,0,262),
        (1194,170,23,10,0,282)])

def fk8_rear(d):
    root=d.interior
    # A continuous base closes the gap below the floating rear cushions.
    d.part(root,'Civic_Seat_Rear','Civic_Seat_Rear')
    d.solid('seat',[0,0,0],Y,Z,[(229,1182,449,70,0,814),(276,1215,486,63,0,805),
            (326,1238,485,55,0,795),(388,1222,465,52,0,799),(401,1166,445,49,0,808)])
    d.pad('seat',[963,430,0],Y,Z,1170,159,104,38)
    d.solid('seat',[0,0,0],Y,Z,[(423,280,148,34,0,964),(681,308,148,35,0,1017),
            (940,304,139,32,0,1094),(986,292,125,32,0,1101)])
    for s in (-1,1):
        z=s*365
        d.solid('seat',[0,0,z],X,-Z,[(543,338,62,29,0,395),(553,407,112,43,0,402),
              (591,453,133,52,0,403),(650,467,127,54,0,404),(769,469,97,46,0,402),
              (884,471,86,38,0,405),(959,449,90,35,0,409)])
        d.solid('seat',[0,0,z],Y,Z,[(411,473,150,52,0,957),(475,489,162,49,0,965),
             (615,495,159,52,0,990),(751,483,157,49,0,1036),(913,457,151,46,0,1081),
             (965,443,134,45,0,1108),(988,394,102,40,0,1115)])
        # Panel lines are sampled directly on the lofted seat surfaces.
        def base(t,k):
            x=575+290*t
            h=np.interp(x,[553,591,650,769,884],[458,469.5,467.5,450.5,448])
            return A([x,h+5*abs(k)**3,z+169*k])
        def back(t,k):
            y=485+455*t
            x=np.interp(y,[475,615,751,913,965],[884,910.5,957.5,1005.5,1041])
            return A([x-6*abs(k)**3,y,z+168*k])
        for fn,normal in [(base,Y),(back,-X)]:
            for k in (-1,1):
                line=A([fn(t,k)for t in np.linspace(0,1,25)])
                d.hose(line+1.6*normal,1.8,'Welt',count=6)
                d.patch('seat',A([line,line+16*k*Z-normal*19]),k*Z)
            d.patch('seat',A([[fn(t,k)for k in np.linspace(-1,1,21)]for t in np.linspace(0,1,29)])+normal*.6,normal)
        d.hose([base(.49+.063*k*k,k)+Y*2 for k in np.linspace(-1,1,16)],1.9,'Welt',count=6)
        d.hose([back(.60-.034*k*k,k)-X*2 for k in np.linspace(-1,1,16)],1.9,'Welt',count=6)
        d.solid('seat',[0,0,z],Y,Z,[(989,168,75,30,0,1102),(995,207,109,40,0,1101),
            (1016,226,123,42,0,1101),(1096,216,127,45,0,1102),
            (1138,184,105,47,0,1112),(1146,152,80,34,0,1116)])
    d.part(root,'Civic_Seat_Rear_Stitch','Civic_Seat_Rear_Stitch')
    for s in (-1,1):
        d.hose([[565,394,s*558],[611,402,s*594],[688,401,s*597],[775,405,s*599],[858,405,s*600]],1.25,'Webbing trim',count=6)
    # Recessed cupholders and sloping tray.
    d.part(root,'Civic_Seat_Rear_Cupholder','Civic_Seat_Rear_Cupholder')
    d.solid('vinyl',[749,0,0],Y,Z,[(397,268,374,32),(445,256,389,39),
            (457,238,377,33),(460,227,368,27),(459,203,342,17),(455,198,337,17),
            (414,191,326,16),(410,185,322,13)])
    d.pad('Welt',[862,418,0],Y,Z,173,116,8,16)
    d.solid('vinyl',[695,0,0],Y,Z,[(409,171,210,25),(455,180,211,25),(464,157,201,23)],caps=False)
    d.part(root,'Civic_Seat_Rear_Cupholder_Wells','Civic_Seat_Rear_Cupholder_Wells')
    for x in [645,745]:
        d.solid('vinyl',[x,0,0],Y,Z,[(451,154,101,21),(462,153,102,21),(465,147,98,19),
            (465,97,92,37),(462,88,84,36),(419,79,79,34),(416,77,77,35)],caps=False)
        d.pin('shadow',[x,411,0],[x,418,0],38,32)
    d.pad('black',[695,457,0],Y,Z,42,33,10,12)
    d.part(root,'Civic_Seat_Rear_Hardware','Civic_Seat_Rear_Hardware')
    for s in (-1,1):
        socket(d,[848,493,s*172],unit(-X+.82*Y),Z,[929,423,s*171],False)
        for k in (-1,1):
            d.pin('darksteel',[1113,965,s*363+54*k],[1113,1014,s*363+54*k],7)
        # Rear shoulder webbing parks alongside the outer bolster.
        d.solid('seat',[0,0,0],Y,Z,[(382,106,161,39,s*628,1026),(633,131,197,47,s*631,1050),
            (881,127,171,44,s*626,1116),(1016,109,147,38,s*621,1148)])
        p=A([1040,984,581*s])
        d.pad('vinyl',p+X*35+22*Y,-X,Z,97,66,58,13)
        slot(d,p,unit(-Y-X*.26),Z,69,14,(51,5),sw=11)
        d.pin('black',[898,496,s*530],[891,496,s*530],8)
    d.part(root,'Civic_Interior_Seatbelts','Civic_Interior_Seatbelts')
    for s in (-1,1):
        fn=belt(d,[[1057,1010,580*s],[1040,984,581*s],[1007,905,586*s],[967,777,586*s],
              [917,626,591*s],[871,508,589*s],[863,461,588*s],[874,423,584*s]],Z)
        tongue(d,fn,.856,1)
        front_web(d,s,[[269,1158,s*634],[265,1117,s*639],[252,947,s*657],[205,803,s*661],
             [153,629,s*654],[103,458,s*641],[74,272,s*625]],
             [X,X,X,X,X,X+.18*Z*s,X+.4*Z*s],.435,31)
        socket(d,[-112,547,s*136],unit(Y-.49*X),X,[1,315,s*128])
        d.solid('trim',[0,0,0],Y,Z,[(256,78,143,25,s*772,255),
           (614,101,142,27,s*779,255),(890,92,107,23,s*757,278),
           (1051,65,84,21,s*707,285),(1159,57,88,20,s*677,292),
           (1300,52,91,20,s*620,309)])
        d.pad('vinyl',[74,257,621*s],Y,Z,82,113,28,12)
        d.pad('vinyl',[277,1148,664*s],Z,X,67,139,28,21)

def fk8(d):
    for s in (-1,1):fk8_bucket(d,s)
    fk8_rear(d)
    d.part(d.interior,'Civic_Interior_Mats')
    for s in (-1,1):
        d.pad('vinyl',[-50,277,s*762],Y,Z,126,1600,87,37)
        d.solid('trim',[0,0,0],Y,Z,[
           (252,203,516,57,s*689,876),(348,182,564,49,s*689,890),
           (501,145,421,49,s*686,952),(772,138,369,46,s*682,1039),
           (927,142,310,39,s*673,1095),(1013,119,255,37,s*667,1138)])
        d.solid('seat',[0,0,0],Y,Z,[
            (360,101,304,33,s*603,904),(446,94,147,31,s*599,958),
            (660,103,158,38,s*600,1024),(881,95,148,34,s*602,1091),
            (984,72,111,27,s*599,1118)])
        p=A([[-751,243,163],[-799,244,249],[-805,244,622],[-761,244,682],
             [-354,244,683],[-299,244,610],[-299,244,195],[-360,244,160]])
        p[:,2]*=s
        d.pad('carpet',[-544,241,419*s],Y,Z,519,496,6,46)
        d.hose(np.vstack([p,p[0]]),2.6,'Webbing trim',count=6)
        d.pad('carpet',[377,243,419*s],Y,Z,507,418,10,44)
        x,z=rounded(503,414,43,5)
        edge=A([377,248,419*s])+x[:,None]*Z+z[:,None]*X
        d.hose(np.vstack([edge,edge[0]]),2.5,'Webbing trim',count=6)

if __name__=='__main__':
    source,dest=map(Path,sys.argv[1:3])
    if source.resolve()==dest.resolve():raise ValueError('Use separate input and output roots')
    for key,build in [('civic',em2),('integra',dc2),('honda_civic_type_r',fk8)]:
        if len(sys.argv)>3 and key not in sys.argv[3:]:continue
        d=Cabin(source/(key+'.glb'))
        build(d)
        d.write(dest/(key+'.glb'))
        print(key,len(d.nodes),len(d.buf))
