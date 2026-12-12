"""Refit moving Porsche panels, liners and aperture hardware before contact shading.
Usage: python3 openings.py INPUT.glb OUTPUT.glb
All dimensions are in full-size millimetres. X forward, Y driver, Z up.
"""
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator, RectBivariateSpline
from scipy.spatial import Delaunay, cKDTree
import hashlib, runpy, sys
import DracoPy
shared=runpy.run_path(str(Path(__file__).resolve().parents[1]/'porsche-cabin/restraints.py'))
Cabin,Detail,unit,section,basis,rounded,X,Y,Z,smooth=[shared[k] for k in ('Cabin','Detail','unit','section','basis','rounded','X','Y','Z','smooth')]
BODY='Pivot_Body_Assembly'
FRONT='Pivot_Front_Lid'
CAP='Pivot_Fuel_Cap'
FLAP='Pivot_Fuel_Flap'
CABIN='Pivot_Interior_Cabin'
inputs={'gt3':'8ba967bf4bae1eaa43677fdd5df6600aba81c29599161eeb4a5789840e7a7685',
        'turbo':'ce6c284ec053fdc52685147d938f0cb294354154faa076abc6f0a0b9e71b9f94'}

def gl(v):
    return (np.asarray(v)[[0,2,1]]*[1,1,-1]/18).tolist()

class Openings(Cabin):
    def __init__(self,path):
        Detail.__init__(self,path)
        self.lookup={n['name']:i for i,n in enumerate(self.nodes)}
        self.materials={m['name']:i for i,m in enumerate(self.doc['materials'])}
        self.turbo='TSC_Fuel_Flap' in self.lookup
        self.prefix='TSC_' if self.turbo else 'GT3_'
        if hashlib.sha256(path.read_bytes()).hexdigest()!=inputs['turbo' if self.turbo else 'gt3']:
            raise ValueError('Use the Porsche cabin model before contact shading.')
        self.scale=np.repeat(18.,3)
        self.side=1
        self.tints=dict(black='Satin_Black_Aero' if self.turbo else 'Aero_Matte_Black',
            paint='Gentian_Blue_Metallic' if self.turbo else 'Lugano_Blue_Q5G', rubber='Tire_Rubber',
            trim='Cabin_Trim_Dark' if self.turbo else 'Cabin_Soft_Touch_Fittings',
            edge='Cabin_Brushed_Aluminum' if self.turbo else 'Cabin_Satin_Aluminium_Fittings',
            alloy='Service_Bolt',steel='Service_Shaft',dark='Service_Boot',wire='Service_Loom',
            red='Cabin_Red_Accent' if self.turbo else 'Engine_Red_Accent')
        # A separate untextured carpet slot avoids reusing the tangents
        # and baked colors of the existing interior UV islands.
        self.materials['Mat_carpet']=len(self.doc['materials'])
        self.doc['materials'].append(dict(name='Mat_carpet',doubleSided=True,
            pbrMetallicRoughness=dict(baseColorFactor=[.021,.022,.025,1],metallicFactor=.0,roughnessFactor=.93)))
        self.rig=dict()
        self.node(BODY).setdefault('extras',{})['openingRig']=self.rig

    def node(self,key):return self.nodes[self.lookup[key]]
    def primitives(self,key):return self.doc['meshes'][self.node(key)['mesh']]['primitives']
    def mark(self,parent,name,old=False):
        self.part(parent,self.prefix+name,self.prefix+name if old else None)
    def pivot_at(self,key,at):
        # Move the hinge line, preserving every existing closed vertex.
        i,loc=self.groups[key]
        delta=np.array(gl(at))-loc
        for child in self.nodes[i]['children']:
            n=self.nodes[child]
            n['translation']=(np.array(n.get('translation',[0.,0.,0.]))-delta).tolist()
        self.nodes[i]['translation']=(np.array(self.nodes[i]['translation'])+delta).tolist()
        self.groups[key]=(i,np.array(gl(at)))
    def move(self,key,src,dst):
        i=self.lookup[key]
        self.node(src)['children'].remove(i)
        self.node(dst)['children'].append(i)
    def screw(self,base,n,r=5.1):
        p=np.array(base)
        self.pin('dark',p-n,p+n*1.1,r+1.6,20)
        self.pin('alloy',p+n,p+n*2.7,r,20)
        self.pin('black',p+n*2.66,p+n*2.9,r*.58,6)

def fuel(d):
    t=d.turbo
    if t:
        c=np.array([906.733,-820.803,762.162])
        n=unit([0.,-.815,.58])
    else:c,n=gt3_shoulder(d)
    a=np.cross(n,X)
    hinge=c+X*(93 if t else 97)+n*(4 if t else 27.5)
    d.pivot_at(FLAP,hinge)
    d.pivot_at(CAP,c)
    pivot=d.node(FLAP).setdefault('extras',{})
    pivot['hingeAxis']=(np.array(gl(a))*18).tolist()
    pivot['openAngle']=np.pi*.5
    depth=10 if t else 32
    # The bottle neck belongs to the fender, not the rotating cap.
    if t:
        d.move('TSC_Fuel_Filler_Neck',CAP,BODY)
        d.move('TSC_Fuel_Cap_Tether',CAP,BODY)
    h=c-n*(14 if t else 7)
    d.mark(BODY,'Fuel_Filler_Neck' if t else 'GT3_Fuel_Filler_Neck_Bolt_Hardware_St',True)
    d.turn('rubber',h,n,[(39,-29),(39,-4),(37,-1),(33,0),(30,1),(24,1)],64)
    d.turn('alloy',h,n,[(31,-9),(31,1),(32,2),(32,4),(30,5),(26,5),(24,4),(24,2),(25,1),(25,-7)],64)
    if not t:d.mark(BODY,'GT3_Fuel_Filler_Throat_Aero_Matte_Black',True)
    d.turn('steel',h,n,[(24.6,2),(23,1),(21,-.5),(21,-8),(20,-10),(17,-11)],56)
    d.turn('black',h,n,[(22,-.1),(21,-1),(20,-8),(19,-10)],56)
    if not t:d.mark(BODY,'GT3_Fuel_Filler_Valve_Tire_Rubber',True)
    d.pin('dark',h-13*n,h-9*n,20,48)
    d.pin('wire',h-9*n,h-8*n,17,48)
    d.pin('black',h+12*a-7.7*n-10*X,h+12*a-7.7*n+10*X,1.8)
    d.mark(BODY,'Fuel_Filler_Hardware')
    lock=c-X*74-a*2+n*(3 if t else 15)
    d.pin('dark',lock-25*n,lock+5*n,8.5,26)
    d.pin('steel',lock+5*n,lock+8*n,6)
    d.pin('black',lock+7.8*n,lock+8.8*n,4,8)
    for k in (-1,1):
        d.screw(hinge-X*(24 if t else 26)-n*(23 if t else 29)+k*17*a,n,4.)
    d.pad('black',hinge-8*X,X,a,[(-29,27,42,6),(-16,29,44,8),(-7,24,40,6),(-3,19,37,5)])
    d.pin('dark',hinge-19*a,hinge+19*a,5,20)
    d.pin('steel',hinge-20*a,hinge+20*a,2.7,16)

    # A U-shaped carrier sits against the inside of the painted flap.
    d.mark(FLAP,'Fuel_Flap_Arm' if t else 'Fuel_Flap_Link',t)
    for k in (-1,1):
        p=hinge+k*12*a
        d.pin('black',p-4*a,p+4*a,7.3,18)
        d.solid('black',[section(p+X*x+n*z,a,n,8,w,1.95)
                 for x,z,w in [(-52,-6,9),(-30,-8,12),(-20,-8,14),(-10,-5,13),(0,0,9)]])
    d.pad('dark',hinge-37*X,X,a,[(-12,33,30,5),(-8,37,34,6),(-5,35,32,5),(6,30,32,4)])
    dock=c+n*depth
    d.mark(FLAP,'Fuel_Flap_CapHolder')
    d.pad('black',dock,X,a,[(-4,56,51,12),(-2,61,55,13),(1,60,54,13)])
    d.pad('black',dock+X*26,X,a,[(-11,34,22,6),(-4,37,31,7),(0,36,29,6)])
    d.ring('dark',dock-10*n,X,a,49,49,23,40,40,19,7,1)
    for k in (-1,1):d.screw(dock-24*k*X-6*n,-n,2.9)

    # The grip, dust seal and threaded insert each follow the removable cap.
    capname='Fuel_Cap' if t else 'Fuel_Cap_Aero_Matte_Black'
    d.mark(CAP,capname,True)
    grip='edge' if t else 'black'
    d.pin('black',c-16*n,c-4*n,19,40)
    for z in (-14,-11,-8):d.pin('steel',c+n*z,c+n*(z+1.3),20.1,38)
    d.pin('rubber',c-7*n,c-3*n,29.3,48)
    d.pin('dark',c-6*n,c+4*n,32.5,52)
    d.turn('black',c,n,[(30,-6),(33,-5),(34,-3),(34,3),(32,6),(26,6)],56)
    d.pin(grip,c+4*n,c+6.6*n,28,52)
    for angle in np.linspace(0,2*np.pi,34,endpoint=False):
        q=c+33.7*(X*np.cos(angle)+a*np.sin(angle))
        d.pin('black',q-2.6*n,q+2.7*n,.84,7)
    if t:d.mark(CAP,'Fuel_Cap_Rim',True)
    d.turn(grip,c,n,[(31,2),(32,3),(32,5),(30,7),(27,7),(26,6)],60)
    d.mark(CAP,'Fuel_Cap_Bar' if t else 'Fuel_Cap_Tire_Rubber',True)
    d.pad(grip,c,X,a,[(5,59,16,6),(9,60,15,5),(13,56,12,4)])
    if t:d.mark(CAP,'Fuel_Cap_Pad',True)
    d.pad('dark',c,X,a,[(12.6,48,8,2),(13.5,47,7,2)])
    for i in range(-9,10):
        p=c+n*13.6+X*i*2.3
        d.pin('black',p-a*2.6,p+a*2.6,.38,6)

    # The same tether is a baked tube in the static model. The viewer
    # bends it between these two fastening eyes during removal and parking.
    eye=hinge-27*X-12*n-13*a
    ear=c+19*X-27*a
    d.pin('dark',ear-4*n,ear+n*3,4.7,14)
    d.mark(BODY,'Fuel_Cap_Tether',t)
    d.hose([eye,eye-11*X-13*a,ear+13*X-10*a,ear],1.7,'rubber',count=8)
    d.rig['fuel']=dict(cap=gl(c),axis=gl(n*18),eye=gl(eye),ear=gl(ear-c),
        # Dock the threaded end on the open flap, outside face rearward.
        parked=gl(hinge+n*(hinge[0]-c[0])-X*(22+np.dot(hinge-dock,n))),
        height=gl(a*18),hinge=gl(hinge),openAngle=np.pi/2)
    d.node(CAP).setdefault('extras',{}).update(liftOffset=gl(94*n),
                    parkOffset=(np.array(d.rig['fuel']['parked'])-gl(c)).tolist())

def recut(d,name,warp,updateNormals=False):
    # Re-encode only the affected GT3 primitive, keeping its original
    # texture coordinates, tangent frame and 16-bit vertex colors.
    prim,=d.primitives(name)
    ext=prim['extensions']['KHR_draco_mesh_compression']
    view=d.doc['bufferViews'][ext['bufferView']]
    i=view.get('byteOffset',0)
    data=DracoPy.decode(bytes(d.buf[i:i+view['byteLength']]))
    v=data.points[:,[0,2,1]]*[18.,-18.,18.]
    normals=data.normals.astype(float)
    if updateNormals:
        v,f,N=warp(v,data.faces,normals[:,[0,2,1]]*[1,-1,1])
        normals=np.ascontiguousarray(N[:,[0,2,1]]*[1,1,-1])
    else:v,f=warp(v,data.faces)
    kwargs=dict(normals=normals,quantization_bits=19,normal_quantization_bits=14,
                compression_level=8)
    if data.tex_coord is not None:kwargs['tex_coord']=data.tex_coord.astype(float)
    if data.colors is not None:
        aux={ext['attributes']['COLOR_0']:data.colors.astype(np.uint16)}
        if 'TANGENT' in ext['attributes']:
            tid=ext['attributes']['TANGENT']
            aux[tid]=next(a['data'] for a in data.attributes if a['unique_id']==tid).astype(float)
        kwargs['generic_attributes']=aux
    blob=DracoPy.encode(np.ascontiguousarray(v[:,[0,2,1]]*[1/18,1/18,-1/18]),f,**kwargs)
    check=DracoPy.decode(blob)
    ext['bufferView']=d.blob(blob)
    for k,j in prim['attributes'].items():
        acc=d.doc['accessors'][j]
        acc['count']=len(check.points)
        if k in ('POSITION','NORMAL','TEXCOORD_0'):
            code={'POSITION':0,'NORMAL':1,'TEXCOORD_0':3}[k]
            ext['attributes'][k]=next(a['unique_id'] for a in check.attributes if a['attribute_type']==code)
        if k=='POSITION':
            acc.update(min=check.points.min(0).tolist(),max=check.points.max(0).tolist())
    d.doc['accessors'][prim['indices']]['count']=check.faces.size

# Right and left fenders share the same fair meridians. X runs forward,
# U follows the upward slope of the panel and D its outward normal.
surface=RectBivariateSpline(
    [-145,-125,-105,-85,-65,-45,-25,0,30,60,90,120,145],
    [660,720,800,870,920,980,1040,1090,1140,1190,1250,1310,1370],[
    [-76,-74,-62,-44,-29,-11,  7, 18, 30, 34, 30, 25, 16],
    [-67,-61,-49,-33,-19,  0, 17, 29, 38, 42, 38, 33, 25],
    [-55,-47,-36,-21, -6, 12, 27, 38, 45, 50, 48, 40, 35],
    [-40,-33,-22, -7,  7, 21, 34, 43, 50, 53, 50, 44, 37],
    [-24,-19, -8,  4, 14, 26, 36, 43, 48, 49, 43, 33, 21],
    [-10, -6,  2, 10, 17, 26, 34, 40, 43, 42, 32, 19,  7],
    [  3,  5,  8, 13, 18, 24, 30, 34, 35, 32, 21,  9, -1],
    [ 17, 16, 13, 15, 18, 22, 24, 24, 23, 19,  8, -2,-11],
    [ 26, 24, 19, 16, 15, 14, 12, 10,  6,  0, -9,-17,-25],
    [ 22, 20, 15, 10,  7,  3, -1, -6,-12,-20,-27,-35,-42],
    [  8,  6,  2, -4, -9,-15,-22,-28,-34,-40,-47,-55,-62],
    [-16,-21,-25,-28,-32,-40,-47,-51,-55,-62,-71,-78,-85],
    [-39,-47,-51,-50,-55,-61,-66,-66,-70,-81,-93,-99,-107]],s=45)
def crown(x,u):
    lower=np.interp(x,[660,820,910,978,1050,1110,1180,1240,1310],
                       [-112,-117,-121,-119,-97,-89,-78,-74,-75])
    return surface.ev(u,x),lower,128.-smooth((x-935)/340)*60.

def annulus(B,R):
    # Discard interior samples too close to either contour, to retain a
    # conforming Delaunay boundary at the original painted skin.
    x,u=np.meshgrid(np.arange(760.,1110.,5.),np.arange(-130.,120.,5.))
    samples=np.stack([x.ravel(),u.ravel()],axis=1)
    def inside(p,loop):
        a,b=loop.T
        k=np.roll(a,1)
        j=np.roll(b,1)
        x,y=p[:,[0]],p[:,[1]]
        return (((b>y)!=(j>y)) & (x < (k-a)*(y-b)/(j-b+1e-14)+a)).sum(1)%2==1
    samples=samples[inside(samples,B)&~inside(samples,R)]
    p=np.vstack([B,R])
    samples=samples[cKDTree(p).query(samples)[0]>4.]
    edges=np.vstack([np.c_[i,np.roll(i,-1)] for i in [np.arange(len(B)),np.arange(len(R))+len(B)]])
    L,H=p[edges].transpose(1,0,2)
    mid=(L+H)*.5
    use=np.all(np.linalg.norm(mid-samples[:,None,:],axis=2)**2>np.sum((L-mid)**2,axis=1),axis=1)
    p=np.vstack([p,samples[use]])
    f=Delaunay(p).simplices
    c=p[f].mean(axis=1)
    f=f[inside(c,B)&~inside(c,R)]
    e=f[:,[0,1,1,2,2,0]].reshape(-1,2)
    E,k=np.unique(np.sort(e,axis=1),axis=0,return_counts=True)
    A=set(map(tuple,np.sort(edges,axis=1)))
    G=set(map(tuple,E[k==1]))
    assert A==G
    return p,f

def loop(E):
    chain=dict(E)
    a=next(iter(chain))
    order=[a]
    while chain[order[-1]]!=a:
        assert len(order)<len(E)
        order.append(chain[order[-1]])
    assert len(order)==len(E)
    return order

def gt3_shoulder(d):
    # Local projection through the two shoulders. One meridian spline
    # spans the painted shell, cut edge and moveable flap. The earlier
    # crease through the filler was present on both front fenders.
    c=np.array([910.,-827.,765.])
    n=np.array([0.,-.8,.6])
    a=np.cross(n,X)
    def angular(x,u):
        h=crown(x,u)[0]
        dx=(crown(x+.1,u)[0]-crown(x-.1,u)[0])*5
        du=(crown(x,u+.1)[0]-crown(x,u-.1)[0])*5
        return (c+(x-910)[:,None]*X+u[:,None]*a+h[:,None]*n,unit(n-dx[:,None]*X-du[:,None]*a))
    phi=np.linspace(0,np.pi*2,120,endpoint=False)
    def outline(r,k=1.):
        return np.c_[910+(104+r)*np.cos(phi)*k,-6+((69+r)*np.sin(phi)-8*np.cos(phi))*k]
    def ring(r,z=0.,scale=1.):
        p,N=angular(*outline(r,scale).T)
        return p+z*n,N
    def patch(v,f,normals):
        q=v.copy()
        q[:,1]=-abs(v[:,1])
        x=q[:,0]; h=(q-c)@a; r=(q-c)@n
        # The former pressed well was exported together with the body.
        # The checked input stores the separate arch bead before vertex
        # 8800. Leave its bevel in place when replacing the outer skin.
        low=np.maximum(-134.,-132.+.36*(x-977.))
        mask=(v[:,1]<0)&(x>758)&(x<1110)&(h>low)&(h<122)&(r>-128)
        rm=mask[f].all(1)&(f.min(axis=1)>8800)
        # Also remove the original broad faces bridging both footwells.
        t=v[f]
        mid=t.mean(1)
        bridge=(np.ptp(t[:,:,1],axis=1)>900)&(abs(mid[:,0])<750)&(mid[:,2]<400)
        assert bridge.sum()>75
        edges=f[rm][:,[0,1,1,2,2,0]].reshape(-1,2)
        f=f[~rm&~bridge]
        _,idx,k=np.unique(np.sort(edges,axis=1),axis=0,return_counts=True,return_index=True)
        edges=edges[idx[k==1]]
        border=loop(edges[np.isin(edges,np.unique(f)).all(1)])
        assert len(border)==127
        sector=(x>660)&(x<1320)&(h>-136)&(h<137)&(r>-82)
        i=np.where(sector)[0]
        x0,u=x[i],h[i]
        p,normal=angular(x0,u)
        dep,base,top=crown(x0,u)
        w=smooth((x0-664)/130)*smooth((1320-x0)/134)*smooth((u-base)/20)*smooth((top-u)/45)
        w*=smooth((r[i]-dep+54)/19)
        w=w[:,None]
        sign=np.ones_like(p);sign[:,1]=-np.sign(v[i,1])
        v[i]+=w*(p*sign-v[i])
        normals[i]=unit(normals[i]*(1-w)+normal*sign*w)
        B=np.c_[x[border],h[border]]
        uv,faces=annulus(B,outline(0))
        data,N=angular(*uv.T)
        # Match the adjoining skin exactly, including normals. Retain the
        # arch flare on the lower border of the replacement patch.
        m=len(B)
        near=cKDTree(B).query(uv[m:],k=4)
        weight=smooth((22-near[0])/21)
        weight/=np.maximum(weight.sum(1,keepdims=True),1)
        data[m:]+=(weight[:,:,None]*(v[border]-data[:m])[near[1]]).sum(1)
        N[m:]=unit(N[m:]+(weight[:,:,None]*(normals[border]-N[:m])[near[1]]).sum(1))
        mapping=np.r_[border,np.arange(len(v),len(v)+len(data)-m)]
        return np.vstack([v,data[m:]]),np.vstack([f,mapping[faces]]).astype(np.uint32),np.vstack([normals,N[m:]])
    recut(d,'GT3_Body_Shell_Lugano_Blue_Q5G',patch,True)
    # A thin rolled return and black surround define a uniform reveal.
    d.mark(BODY,'Fuel_Fender_Return')
    d.loft('paint',[ring(r,z)[0] for r,z in [(-.02,-4),(-.39,-1.7),(-.24,-.37),(0,0)]])
    d.mark(BODY,'GT3_Fuel_Filler_Well_Tire_Rubber',True)
    floor=c-a*6-44*n
    mouth=ring(-7,-8)[0]
    base=floor+(.9*(outline(-16)[:,0]-910))[:,None]*X+(.9*(outline(-16)[:,1]+6))[:,None]*a
    d.loft('rubber',[ring(4,-3)[0],ring(-2,-3)[0],ring(-6,-5)[0],mouth,
                     .2*mouth+.8*base,base])
    d.end('dark',base,1)
    d.mark(FLAP,'Fuel_Flap_Lugano_Blue_Q5G',True)
    surface=[ring(-3.4,0,k) for k in np.linspace(1.,.04,21)]
    d.loft('paint',[p for p,N in surface],[N for p,N in surface])
    d.end('paint',surface[-1][0],1)
    d.loft('paint',[ring(r,z)[0] for r,z in [(-4,-5.7),(-2.87,-1.8),(-3,-.4),(-3.4,0)]])
    d.mark(FLAP,'Fuel_Flap_Aero_Matte_Black',True)
    liner=[ring(-4.6,-5,k)[0] for k in np.linspace(.05,1.,14)]
    d.loft('black',liner)
    d.end('black',liner[0],-1)
    for k in (.49,.87):
        p=ring(-6,-5.4,k)[0]
        d.hose([*p,p[0]],2.2,'dark',count=8)
    return c-a*6-24*n,n


def gt3_floor(d):
    d.mark(CABIN,'DoorSill_FloorCarpet')
    d.pad('carpet',np.array([-18.,0,205.]),X,Y,[(-29,1380,1456,124),(-9,1384,1460,128),
        (0,1374,1447,131),(7,1350,1410,126)])
    d.mark(BODY,'DoorSill_Plate_Wheel_Satin_Blac',True)
    for j in (-1,1):
        p=np.array([35.,742.*j,234.])
        d.pad('trim',p,X,Y,[(-14,924,98,22),(-4,915,94,23),(2,904,88,22)])
        for k in (-1,1):
            t=p+k*Y*35+Z*2
            d.pin('steel',t-X*416,t+X*416,1.3,8)

def door(d,side):
    t=d.turbo
    grp='Pivot_Door_'+side
    sign=d.side
    hinge=np.array([686.,800.,548.] if t else [669.,785.,548.])
    # A swept virtual hinge behind the shutline clears the outer fender.
    # The physical check link runs between the mounting eyes further inboard.
    d.pivot_at(grp,[713,878*sign,548] if t else [673,861*sign,548])
    d.node(grp).setdefault('extras',{})['openAngle']=sign*(-1.09 if t else -1.11)
    if t:
        # The exposed returns were using a wheel-well shader. Keep the
        # exterior paint on the folded edge, with a separate dark seal.
        d.primitives('TSC_Door_Shell_'+side)[1]['material']=d.material('paint')
        for part in ('Front','Return','Sill'):
            d.primitives('TSC_Door_Jamb_'+part+'_'+side)[0]['material']=d.material('paint')
    else:
        # The bottom rear corner of the rectangular door card extended
        # beyond the painted door. Fold it inward along the curved shutline.
        def fit(v,f):
            x,y,z=v.T
            z+=47*smooth((390-z)/142)*smooth((-x-112)/308)*smooth((783-abs(y))/15)
            left=np.interp(z,[224,247,299,363,451,550,690],[-174,-243,-324,-383,-440,-475,-499])
            weight=smooth((783-abs(y))/15.)
            x+=np.maximum(left-x,0)*weight
            return v,f
        for key in list(d.lookup):
            if key.startswith('GT3_DoorCard_'+side+'_') and any(w in key for w in ('MicroSuede','Interior_Black','Stitch_Blu')):
                recut(d,key,fit)
        d.mark(BODY,'DoorSill_Return_'+side)
        ring=[]
        for x in np.linspace(-481,655,47):
            outer=np.interp(x,[-481,-412,-319,-190,0,320,601,655],[369,314,281,253,237,221,218,216])
            rise=smooth((-x-287)/194)+smooth((x-505)/132)
            h=227+rise*(outer-228)
            ring.append([[x,y,z] for y,z in [(625,175),(816,175),(818,outer-6),
               (815,outer+1),(801,outer-4),(792,h),(710,h),(685,h-10),(634,209)]])
        d.solid('paint',ring)
        d.mark(CABIN,'DoorSill_Carpet_'+side)
        d.pad('carpet',np.array([6.,652.,209.]),X,Y,
            [(-12,1140,126,37),(4,1134,123,40),(19,1100,115,41),(24,1040,90,40)])
    # The jamb follows the actual broadening shoulder and pinches into
    # the sill. The striker is on the body, the rotary latch on the door.
    a=1 if t else 0
    profile=np.array([[-557,758,873],[-555,790,797],[-550,794,713],[-531,791,628],
                      [-492,788,518],[-444,783,424],[-392,782,357],[-332,783,305],
                      [-248,786,271],[-122,790,249],[34,793,241],[334,794,232],
                      [510,795,230],[590,795,249],[623,792,283],[638,786,367],
                      [640,780,533],[633,770,688],[605,741,787],[565,711,851]],float)
    profile[:,2]+=a*18*smooth((620-profile[:,2])/271)
    profile[:,0]+=a*18*np.sign(profile[:,0])
    d.mark(BODY,'Door_Jamb_Seal_'+side)
    d.hose(profile,6.1,'rubber',count=10)
    d.hose(profile+[0,-7,-1],3.7,'black',count=8)
    d.mark(BODY,'Door_Jamb_Lock_'+side)
    p=np.array([-540.-9*a,758.,583.])
    d.pad('paint',p,Y,Z,[(-46,124,159,26),(-19,119,146,26),(-4,104,121,26)])
    d.pad('steel',p,Y,Z,[(-6,45,75,13),(0,44,74,13),(2,41,71,13)])
    for k in (-1,1):d.screw(p+Z*k*24+2*X,X,5.5)
    d.hose([p+Y*15,p+Y*15+X*21,p+X*26+Y*11,p+X*26-Y*11,p+X*21-Y*15,p-Y*15],4.6,'alloy',count=12)
    d.mark(grp,'Door_Latch_'+side)
    q=np.array([-546.-6*a,783.,586.])
    d.pad('black',q,Y,-Z,[(-13,50,37,8),(-1,46,33,7),(4,41,29,6)])
    d.pad('dark',q,Y,-Z,[(4,36,19,5),(5,32,14,4)])
    d.pin('steel',q-X*5+Y*5-Z*6,q+X*6+Y*5+Z*6,5.6)
    for k in (-1,1):d.screw(q+Z*k*39+X*k*9,-X,5.6)
    # Inner perimeter seal follows the moving outer lip.
    d.hose(profile[1:11]+[-5,10,7],3.8,'rubber',count=9)
    # Two fixed knuckles with the moving ear captured between them.
    for z in [383.,713.]:
        p=hinge.copy();p[2]=z
        d.mark(BODY,'DoorHinge_Post_'+side+'_'+str(int(z)))
        d.pad('paint',p+X*23-12*Y,Y,Z,[(-13,64,76,15),(9,76,92,16),(23,76,88,15)])
        for j in (-1,1):
            c=p+j*Z*20
            d.pin('black',c-8*Z,c+8*Z,12,22)
            d.pad('steel',c+12*X,X,Y,[(-7,29,21,6),(7,29,21,6)])
        d.pin('alloy',p-31*Z,p+31*Z,5.8)
        d.mark(grp,'DoorHinge_Leaf_'+side+'_'+str(int(z)))
        d.pin('steel',p-Z*11,p+Z*11,12.7)
        d.pad('paint',p-X*21-Y*2,X,Y,[(-10,44,21,7),(10,44,21,7)])
    d.mark(grp,'Door_Reflector_'+side)
    q=np.array([-199.,703.,318.] if t else [-191.,711.,311.])
    d.pad('black',q,X,Z,[(-19,89,20,7),(2,86,19,7)])
    d.pad('red',q,X,Z,[(1,78,13,6),(4,75,12,5)])

def link(d,lid,tag,base,tip,r=9.,piston=5.,fraction=.66):
    # A two-part telescoping stay. Both eye centers are exact attachment
    # positions in the closed model. The viewer conserves the barrel length.
    a,b=np.array(base,float),np.array(tip,float)
    body='LiftSupport_'+tag+'_Body'
    rod='LiftSupport_'+tag+'_Rod'
    d.mark(BODY,body)
    d.pin('dark',a,a+(b-a)*fraction,r,16)
    d.mark(BODY,rod)
    d.pin('steel' if 'Hinge' in tag else 'alloy',a+(b-a)*(fraction-.015),b,piston,16)
    for p,g,label in [(a,BODY,'Lower'),(b,lid,'Upper')]:
        d.mark(g,'LiftSupport_'+tag+'_'+label)
        d.pin('black',p-12*Y,p+12*Y,r+4,20)
        d.screw(p+12*Y,Y,r*.7)
        d.screw(p-12*Y,-Y,r*.7)
    d.rig.setdefault('supports',[]).append(dict(
        lid=lid,base=gl(a),tip=gl(b),body=d.prefix+body,rod=d.prefix+rod,fraction=fraction))

def front(d):
    from scipy.interpolate import LinearNDInterpolator,NearestNDInterpolator
    t=d.turbo
    pivot=np.array([713.,0.,846.] if t else [681.,0.,902.])
    d.pivot_at(FRONT,pivot)
    # The upper cowl cut follows the curved rear edge of the luggage lid.
    # Measure the actual painted skin for the rib heights on each model.
    key=d.prefix+('Front_Lid' if t else 'Front_Lid_Lugano_Blue_Q5G')
    ext=d.primitives(key)[0]['extensions']['KHR_draco_mesh_compression']
    v=d.doc['bufferViews'][ext['bufferView']]
    i=v.get('byteOffset',0)
    q=DracoPy.decode(bytes(d.buf[i:i+v['byteLength']])).points[:,[0,2,1]]*[18.,-18.,18.]
    if t:
        # Turbo triangles were exported relative to the old hinge.
        q+=np.array([798,0,838])
    surface=LinearNDInterpolator(q[:,:2],q[:,2])
    near=NearestNDInterpolator(q[:,:2],q[:,2])
    # Regularized measurements across the upper skin. This avoids
    # pulling the luggage tub up and down along the hood's folded underside.
    if not t:
        profile=RectBivariateSpline([700,905,1020,1110,1340,1550,1720,1890,1990,2130],
           [0,210,315,410,510,604,710],
           [[840,850,860,870,876,878,859],[842,850,865,869,869,857,850],
            [838,840,842,846,853,847,836],[806,811,812,821,843,845,830],
            [744,744,749,768,822,838,829],[693,689,695,720,790,812,822],
            [648,644,649,665,711,735,750],[606,580,580,596,634,676,697],
            [577,530,530,552,570,600,632],[527,503,495,500,531,566,599]])
    def height(x,y):
        if not t:return profile.ev(x,abs(y))
        z=surface(x,y)
        return np.where(np.isfinite(z),z,near(x,y))
    def skin(ring,dz):
        x,y=ring.T
        return np.column_stack((x,y,height(x,y)-dz))
    def rim(x,y,w,b,r,k=10):
        # Add seam stations along the long sections, especially where the
        # luggage lid rolls onto the tops of the fenders.
        v=rounded(w,b,r,k)+[x,y]
        return np.concatenate([np.linspace(p,s,max(1,int(np.linalg.norm(p-s)/21)),endpoint=False)
                               for p,s in zip(v,np.roll(v,-1,axis=0))])
    if not t:
        # Project rings out from the radiused carpet lip to the original
        # shutline and replace the broad funnel with a shallower plenum.
        perimeter,_=d.geometry('GT3_Frunk_Tire_Rubber')
        center=np.array([1414.,0.])
        xy=perimeter[:,:2]-center
        a=np.arctan2(xy[:,1],xy[:,0])
        radius=np.linalg.norm(xy,axis=1)
        inner=rim(*center,726,774,126)-center
        angle=np.arctan2(inner[:,1],inner[:,0])
        outer=np.array([max(radius[abs(np.angle(np.exp(1j*(a-u))))<.042],default=532) for u in angle])
        from scipy.ndimage import gaussian_filter1d
        outer=gaussian_filter1d(outer,1.3,mode='wrap')
        out=inner*outer[:,None]/np.linalg.norm(inner,axis=1)[:,None]
        d.mark(BODY,'Frunk_Aero_Matte_Black',True)
        liner=[]
        for t0 in np.linspace(0,1,16):
            p=inner*t0+out*(1-t0)+center
            liner.append(skin(p,26+7*np.sin(np.pi*t0)))
        d.loft('trim',liner)
        d.mark(BODY,'Frunk_Interior_RaceTex',True)
        contour=skin(inner+center,26)
        rings=[]
        for scale,depth in [(1.003,0),(.985,.04),(.974,.08),(.955,.71),(.943,.9),(.886,.99),(.795,1)]:
            p=contour.copy()
            p[:,:2]=center+inner*scale
            p[:,2]=(1-depth)*contour[:,2]+depth*313
            rings.append(p)
        d.loft('carpet',rings)
        d.end('carpet',rings[-1],1)
        # Seal the rear cowl against its continuation behind the wiper panel.
        d.mark(BODY,'Frunk_Cowl')
        p=np.array([1031.,0.,693.])
        d.pad('black',p,X,Y,[(-259,61,695,22),(82,64,742,26),(106,56,711,23)])
        d.mark(BODY,'Frunk_Cover_Grilles')
        for side in (-1,1):
            p=np.array([1994.,side*209.,507.])
            u=unit(X-.37*Z)
            d.pad('dark',p,u,Y,[(-19,111,225,17),(0,110,225,17)])
            for j in np.linspace(-90,90,25):
                d.pin('wire',p+Y*j-u*44,p+Y*j+u*44,1.7,7)
        # The GT3 lid has a molded black underside with ribs and two
        # separate air outlets. Keep the actual outlet openings in this skin.
        d.mark(FRONT,'Front_Lid_Inner')
        _,part=d.geometry(key)
        d.mesh('black',q-5.0*Z,part.faces[:,::-1])
    else:
        # A continuous curved return avoids the old cut-grid sawteeth.
        d.mark(FRONT,'Front_Lid_Inner',True)
        y=np.linspace(-652,652,151)
        rear=PchipInterpolator(np.arange(0,701,50),[1006,1003,997,988,975,959,943,920,
                      896,869,839,809,775,740,711])(abs(y))+34
        nose=PchipInterpolator(np.arange(0,701,50),[2160,2159,2157,2153,2147,2139,2128,
                      2111,2047,1874,1703,1512,1307,1068,834])(abs(y))-52
        nose-=52*smooth((abs(y)-578)/76)
        gx=np.linspace(rear,nose,63)
        gy=np.broadcast_to(y,gx.shape)
        gz=height(gx,gy)-7
        idx=np.arange(gx.size).reshape(gx.shape)
        u,v,w,b=idx[:-1,:-1],idx[1:,:-1],idx[1:,1:],idx[:-1,1:]
        f=np.vstack([np.stack(k,axis=2) for k in [(u,b,w),(w,v,u)]])
        d.mesh('black',np.stack([gx,gy,gz],axis=2),f)
        inner=rim(1610,0,465,708,113)
        contour=skin(inner,76)
    d.mark(BODY,'Frunk_Weatherstrip')
    for delta,r,mat in [(0,9,'rubber'),(-9,6.7,'black')]:
        line=contour+Z*delta
        d.hose([*line,line[0]],r,mat,count=10)
    # Center screen and service cover behind the luggage compartment.
    d.mark(BODY,'Frunk_Cowl_Screen')
    for j in range(6):
        x=(1108 if t else 1009)+j*9
        y=np.linspace(-270,270,24)
        z=height(np.full_like(y,x),y)-(41 if t else 24)
        d.hose(np.stack([np.full_like(y,x),y,z],axis=1),2.3,'wire',count=7)
    # The center latch and the moving catch share one longitudinal plane.
    x=1994 if not t else 1970
    z=float(height(x,0))-(16 if t else 0)
    c=np.array([x,0.,z-53.])
    d.mark(BODY,'Frunk_Latch')
    d.pad('black',c,X,Y,[(-27,116,123,15),(3,115,122,16),(7,102,111,16)])
    d.pad('dark',c,X,Y,[(7,73,28,8),(9,70,25,7)])
    for k in (-1,1):d.screw(c+41*k*Y+7*Z,Z,4.6)
    d.pin('steel',c+X*19-Z*8,c+X*19+Y*56+Z*16,5.3)
    d.pin('red',c+X*25+Y*51+Z*14,c+X*67+Y*51+Z*3,6.8)
    d.mark(FRONT,'Front_Lid_Catch')
    d.pad('steel',c,X,Y,[(30,71,47,9),(34,80,51,13),(38,80,51,13)])
    d.hose([c+X*22+Z*35,c+X*22+Z*8,c+X*16+Z*3,c-X*16+Z*3,c-X*22+Z*8,c-X*22+Z*35],5,'alloy')
    # Eight molded pockets and longitudinal stiffeners in the lid.
    d.mark(FRONT,'Front_Lid_Ribs')
    for x,w in [(1214,201),(1580,307)]:
        for y in (-295,-96,96,295):
            rings=[]
            for inset,depth in [(0,7),(4,16),(13,22),(25,23),(33,19),(38,9)]:
                rings.append(skin(rounded(w-2*inset,155-2*inset,56-inset,10)+[x,y],depth))
            d.loft('trim',rings)
    for j in (-1,1):
        p=np.array([771.,j*640,819.])
        d.mark(BODY,'Frunk_Hinge_'+str(j))
        d.pad('black',p-Y*j*11,X,Z,[(-14,61,37,8),(14,63,38,10)])
        d.pin('steel',p-Y*22,p+Y*22,10)
        d.mark(FRONT,'Front_Lid_Hinge_'+str(j))
        d.pin('alloy',p-23*Y,p+23*Y,6)
        d.hose([p,p+X*32-Z*6,p+X*95-Y*j*26-Z*12,p+X*159-Y*j*55-Z*7],9,'steel')
        link(d,FRONT,'FrunkHinge_'+str(j),[749,j*640,806],[803,j*640,813],9.5,8,.36)
        d.mark(BODY,'Frunk_Plenum_'+str(j))
        center=np.array([996.,555.*j,804. if t else 818.])
        d.pad('black',center,X,Y,[(-127,198,115,45),(-25,209,127,45),(-1,187,115,38)])
        d.pad('trim',center,X,Y,[(-2,171,103,34),(5,151,94,32)])
        if j==1:
            d.pin('dark',center+X*54-Y*35-Z*7,center+X*54-Y*35+Z*7,23,27)
            d.pin('paint',center+X*54-Y*35+Z*6,center+X*54-Y*35+Z*12,21,29)
        # The warning triangle case mounts under the rear edge of the bin.
        if not t and j==1:
            d.mark(BODY,'Frunk_Warning_Case')
            box=np.array([1087.,0.,679.])
            d.pad('black',box,Y,Z,[(-41,431,67,13),(0,431,64,12)])
            d.pad('red',box,Y,Z,[(0,403,42,6),(7,403,42,6),(12,396,37,5)])
        link(d,FRONT,'Frunk_'+('L' if j==1 else 'R'),[1214,536*j,767 if t else 760],
             [929,536*j,839 if t else 836],8,4.5,.69)

def rear(d):
    if d.turbo:
        # The original hinge was almost 220 mm ahead of the grille,
        # separating the entire moving assembly from the rear deck.
        lid='Pivot_Rear_Lid'
        p=np.array([-1616.,0.,994.])
        d.pivot_at(lid,p)
        d.mark(BODY,'Rear_Service_Hinge')
        for j in (-1,1):
            q=np.array([-1684.,410*j,908.])
            d.pad('paint',q,X,Z,[(-14,64,54,10),(14,64,54,10)])
            d.pin('black',q-20*Y,q+20*Y,11)
            d.pin('alloy',q-23*Y,q+23*Y,6)
            d.pad('paint',q-44*Z,X,Z,[(-32,53,81,12),(32,53,81,12)])
        d.mark(BODY,'Rear_Service_Channel')
        d.pad('black',np.array([-1655.,0.,883.]),X,Z,[(-459,42,89,18),(-440,50,91,16),
                                                       (440,50,91,16),(459,42,89,18)])
        d.mark(lid,'Rear_Lid_Hinge')
        for j in (-1,1):
            q=np.array([-1684.,410*j,908.])
            d.hose([q,q-X*35-Z*15,q-X*69-Z*26,q-X*99-Z*29],8.3,'steel')
        for j in (-1,1):
            link(d,lid,'RearHinge_'+str(j),[-1666,410*j,894],[-1718,410*j,893],9.5,8,.36)
            link(d,lid,'Rear_'+('L' if j==1 else 'R'),[-1725,j*444,810],[-1851,j*444,890],6,3,.68)
        d.mark(lid,'Rear_Lid_Catch')
        c=np.array([-1916.,0.,908.])
        d.hose([c+Y*25,c+Y*23-31*Z,c-23*Y-31*Z,c-25*Y],4.6,'alloy')
    else:
        lid='Pivot_Service_Flap'
        p=np.array([-1853.,152.,914.])
        d.pivot_at(lid,p)
        axis=unit(X+.248*Z)
        d.rig['serviceAxis']=gl(axis*18)
        for k in (-1,1):
            q=p+56*k*axis-25*Z+7*Y
            d.mark(BODY,'Service_Hinge_Base_'+str(k))
            d.pin('black',q-axis*14,q+axis*14,7)
            d.pin('steel',q-axis*18,q+axis*18,3.8)
            d.mark(lid,'Service_Flap_Hinge_'+str(k))
            d.pad('dark',q+Y*20,axis,Y,[(-6,24,44,6),(3,23,44,6)])
            d.screw(q+Y*32-6*Z,-Z,3.7)

def build(src,dst):
    d=Openings(src)
    fuel(d)
    if not d.turbo:gt3_floor(d)
    for side in ('L','R'):
        d.side=1 if side=='L' else -1
        door(d,side)
    d.side=1
    for j in (-1,1):
        key='L' if j==1 else 'R'
        x=693 if d.turbo else 671
        link(d,'Pivot_Door_'+key,'DoorCheck_'+key,[x+12,766*j,563],[x-47,783*j,563],7,5,.64)
    front(d)
    rear(d)
    d.write(dst)
    print(dst.name,len(d.replace),'replaced meshes',hashlib.sha256(dst.read_bytes()).hexdigest())

if __name__=='__main__':
    source,dest=map(Path,sys.argv[1:])
    if source.resolve()==dest.resolve():raise ValueError('Use separate output paths.')
    if source.is_file():build(source,dest)
    else:
        for name in ('porsche.glb','porsche_911_gt3_992_2.glb'):
            build(source/name,dest/name)
