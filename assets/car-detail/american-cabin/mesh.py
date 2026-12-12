"""Batch builder for the vehicle interiors.

Coordinates in the part files are millimetres. X forward, Y driver left, Z up.
Keep every existing pivot and use the exact bundled Draco data for unchanged parts.
"""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import struct
import json
import sys
import numpy as np
from numpy import pi, sin, cos
from scipy.interpolate import CubicSpline
import DracoPy

X,Y,Z=np.eye(3)
a=np.asarray
draco='KHR_draco_mesh_compression'
# sRGB, metallic factor, roughness
palette={
    'webbing': ('383b41',.03,.69), 'buckle':('27282a',.03,.41),
    'polymer':('37383c',.06,.39), 'edge':('18191c',.02,.58),
    'socket':('0f1012',.01,.70), 'bright':('c3c4c6',.81,.28),
    'fastener':('74767a',.63,.32), 'stitch':('58595e',.02,.67),
    'rubber':('28292a',.05,.59)
}
def norm(v):
    return v / np.maximum(1e-12,np.linalg.norm(v,axis=-1,keepdims=True))

def padded(b,char=b'\x00'):
    return b+char*((-len(b))%4)

def frame(axis):
    axis=norm(a(axis,dtype=float))
    u=norm(np.cross(axis,Y if abs(axis[1])<.9 else Z))
    return u,np.cross(axis,u),axis

def grid(n,m,cap=False):
    """Faces on n open stations, m closed perimeter vertices per station."""
    i=np.arange((n-1)*m).reshape(-1,m).ravel()
    j=np.roll(i.reshape(-1,m),-1,axis=1).ravel()
    f=np.vstack((np.stack((i,j,i+m),1),np.stack((j,j+m,i+m),1)))
    if cap:
        k=np.arange(1,m-1)
        ends=np.stack((k*0,k+1,k),1)
        f=np.vstack((f,ends,ends[:,::-1]+(n-1)*m))
    return f

def add(lst,x):
    lst.append(x)
    return len(lst)-1

class Model:
    def __init__(self,src,scale,digest):
        b=Path(src).read_bytes()
        assert sha256(b).hexdigest()==digest, 'This pass expects the documented pre-contact GLB.'
        n=struct.unpack_from('<I',b,12)[0]
        self.g=json.loads(b[20:n+20])
        self.bin=bytearray(b[n+28:])
        self.units=scale
        self.nodes={n['name']:n for n in self.g['nodes']}
        self.parts=defaultdict(lambda:defaultdict(list))
        self.material={}
        self.uv={}
        self.restore={}
        self.metrics={}
        self.replacements={}
    def part(self,parent,name):
        self.parent,self.name=parent,name
        pivot=self.nodes[parent]
        assert not any(key in pivot for key in ('matrix','scale','rotation'))
        self.t=a(pivot.get('translation',[0,0,0]))
    def read(self,name,index=0):
        mesh=self.g['meshes'][self.nodes[name]['mesh']]
        p=mesh['primitives'][index]
        v=self.g['bufferViews'][p['extensions'][draco]['bufferView']]
        k=v.get('byteOffset',0)
        data=DracoPy.decode(bytes(self.bin[k:k+v['byteLength']]))
        self.decoded=data
        points=(data.points+self.t+a(self.nodes[name].get('translation',[0,0,0])))[:,[0,2,1]]*[self.units,-self.units,self.units]
        return points, data.normals[:,[0,2,1]]*[1,-1,1],data.faces
    def put(self,mat,v,n,f):
        v,n,f=a(v,dtype=float).reshape(-1,3),a(n,dtype=float).reshape(-1,3),a(f,dtype=int).reshape(-1,3)
        assert v.shape==n.shape and np.isfinite(v).all() and np.isfinite(n).all()
        assert f.max()<len(v) and f.min()>=0 and np.linalg.norm(n,axis=1).min()>.95
        self.parts[self.parent,self.name][mat].append((v,n,f))
    def lathe(self,mat,center,axis,profile,sides=22,cap=False):
        """Revolve an axial, radial profile. Independent rings allow turned shoulders."""
        u,v,w=frame(axis)
        theta=np.arange(sides)[:,None]*2*pi/sides
        r=cos(theta)*u+sin(theta)*v
        for (z0,r0),(z1,r1) in zip(profile,profile[1:]):
            rings=a([center+w*z0+r*r0,center+w*z1+r*r1])
            n=norm((z1-z0)*r-(r1-r0)*w)
            self.put(mat,rings,[n,n],grid(2,sides))
        if cap:
            for d,(z,radius) in [(-1,profile[0]),(1,profile[-1])]:
                pts=center+w*z+r*radius
                k=np.arange(1,sides-1)
                self.put(mat,pts,np.tile(d*w,(sides,1)),np.stack((k*0,k,k+1),1)[:,::d])
    def disc(self,mat,c,axis,r,width,sides=20,edge=.65):
        b=min(edge,width*.24,r*.20)
        profile=[(-width/2,r),(width/2,r)]
        if b:
            profile=[(-width/2,r-b),(-width/2+b,r),(width/2-b,r),(width/2,r-b)]
        self.lathe(mat,c,axis,profile,sides,True)
    def ring(self,mat,c,axis,r,width,wall=2,sides=32):
        h=width/2
        e=min(wall*.38,h*.47)
        self.lathe(mat,c,axis,[(-h,r-wall),(-h,r-e),(-h+e,r),(h-e,r),(h,r-e),(h,r-wall),(-h,r-wall)],sides)
    def bolt(self,c,axis=Z,r=5.5):
        d=norm(a(axis))
        self.disc('fastener',c+d*r*.1,d,r*1.35,r*.45,12,.28)
        self.disc('bright',c+d*r*.59,d,r,r*.75,6,.45)
        self.disc('socket',c+d*r*.97,d,r*.51,r*.055,6,0)
    def box(self,mat,c,dims,edge=2):
        """Rounded edges. The corners use a spherical octant around the inset box."""
        c=a(c)
        half=a(dims)*.5
        b=min(edge,half.min()*.85)
        for k in range(3):
            for side in (-1,1):
                u=np.eye(3)[(k+1)%3]
                v=np.eye(3)[(k+2)%3]*side
                w=np.eye(3)[k]*side
                s,t=np.meshgrid([-1,-1+b/(half@abs(u)),1-b/(half@abs(u)),1],
                                [-1,-1+b/(half@abs(v)),1-b/(half@abs(v)),1])
                p=(w+s[:,:,None]*u+t[:,:,None]*v)*half
                core=np.clip(p,-half+b,half-b)
                n=norm(p-core)
                i=np.arange(16).reshape(4,4)[:-1,:-1].ravel()
                f=np.stack((i,i+1,i+4,i+1,i+5,i+4),1).reshape(-1,3)
                self.put(mat,c+core+n*b,n,f)
    def pipe(self,mat,points,r,sides=10,steps=4):
        """Curved route with transported frames."""
        points=a(points,dtype=float)
        t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))]
        curve=CubicSpline(t,points,bc_type='natural')
        samples=t if steps==1 else np.unique(np.r_[t,np.linspace(0,t[-1],steps*(len(t)-1)+1)])
        radius=np.full(len(samples),r,dtype=float)
        centers=curve(samples)
        dirs=norm(curve(samples,1))
        start=frame(dirs[0])[0]
        u=[]
        for d in dirs:
            start=norm(start-d*(start@d))
            u.append(start)
        u=a(u)
        v=np.cross(dirs,u)
        theta=2*pi*np.arange(sides)[:,None]/sides
        n=cos(theta)*u[:,None,:]+sin(theta)*v[:,None,:]
        pos=centers[:,None,:]+radius[:,None,None]*n
        self.put(mat,pos,n,grid(len(samples),sides,True))
    def material_id(self,key):
        if isinstance(key,int):return key
        if key not in self.material:
            rgb,m,r=palette[key]
            color=(a(list(bytes.fromhex(rgb)))/255.)**2.2
            self.material[key]=add(self.g['materials'],{
                'name':'Seatbelt '+key,
                'pbrMetallicRoughness':{'baseColorFactor':[*(round(x,5) for x in color),1],
                    'metallicFactor':m,'roughnessFactor':r}})
            if key=='webbing':
                self.g['materials'][-1]['pbrMetallicRoughness']['baseColorTexture']={'index':self.weave_map()}
        return self.material[key]

    def weave_map(self):
        # A periodic 2-over / 2-under twill including two tight selvedges.
        # The artwork is generated here and embedded as an ordinary glTF texture.
        import zlib
        def chunk(name,b):
            return struct.pack('>I',len(b))+name+b+struct.pack('>I',zlib.crc32(name+b))
        n=256
        y,x=np.mgrid[0:n,0:n]+.5
        a=x*60/n
        b=y*48/n
        stripe=np.minimum(x,n-x)
        cross=((np.floor(a)-np.floor(b))%4)<2
        h=np.where(cross,sin((a%1)*pi),sin((b%1)*pi))
        value=(.69+.29*h)*np.where(stripe<8,.80,np.where(stripe<12,1.08,1.))
        value=np.clip(value*255,0,255).astype('uint8')
        data=b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',n,n,8,0,0,0,0))
        data+=chunk(b'IDAT',zlib.compress(b''.join(b'\x00'+row.tobytes() for row in value),9))+chunk(b'IEND',b'')
        idx=add(self.g['bufferViews'],{'buffer':0,'byteLength':len(data),'byteOffset':len(self.bin)})
        self.bin.extend(padded(data))
        im=add(self.g.setdefault('images',[]),{'bufferView':idx,'mimeType':'image/png','name':'Charcoal twill'})
        return add(self.g.setdefault('textures',[]),{'source':im})
    def pack(self,mat,batch):
        v,n,f=[],[],[]
        k=0
        for points,normal,faces in batch:
            v.append(points)
            n.append(normal)
            f.append(faces+k)
            k+=len(points)
        v=np.vstack(v)[:,[0,2,1]]*[1,1,-1]/self.units-self.t
        n=np.vstack(n)[:,[0,2,1]]*[1,1,-1]
        f=np.vstack(f).astype(np.uint32)
        options=self.restore.get((self.name,mat),{})
        uv=np.ascontiguousarray(np.vstack(self.uv[self.name])) if mat=='webbing' else options.get('uv')
        if uv is not None:assert uv.shape==(len(v),2)
        blob=DracoPy.encode(np.ascontiguousarray(v),f,normals=np.ascontiguousarray(n),
            tex_coord=uv,colors=options.get('color'),
            generic_attributes=options.get('generic'),tex_coord_quantization_bits=16,quantization_bits=16,normal_quantization_bits=11,compression_level=7)
        data=DracoPy.decode(blob)
        pos=data.points
        assert np.isfinite(pos).all() and len(data.normals)==len(pos)
        assert data.faces.max()<len(pos) and len(data.faces)==len(f), (self.name,mat,len(data.faces),len(f))
        attrs={['POSITION','NORMAL','COLOR_0','TEXCOORD_0','_STUDIO_VISIBILITY'][v['attribute_type']]:v['unique_id'] for v in data.attributes}
        idx=add(self.g['bufferViews'],{'buffer':0,'byteLength':len(blob),'byteOffset':len(self.bin)})
        self.bin.extend(padded(blob))
        acc=self.g['accessors']
        p=add(acc,dict(componentType=5126,count=len(pos),type='VEC3',min=pos.min(0).tolist(),max=pos.max(0).tolist()))
        nn=add(acc,dict(componentType=5126,count=len(pos),type='VEC3'))
        ff=add(acc,dict(componentType=5125 if len(pos)>65534 else 5123,count=len(f)*3,type='SCALAR'))
        attributes={'POSITION':p,'NORMAL':nn}
        if uv is not None:
            attributes['TEXCOORD_0']=add(acc,dict(componentType=5126,count=len(pos),type='VEC2'))
        if 'color' in options:
            attributes['COLOR_0']=add(acc,dict(componentType=5121,count=len(pos),type='VEC3',normalized=True))
        if 'generic' in options:
            attributes['_STUDIO_VISIBILITY']=add(acc,dict(componentType=5126,count=len(pos),type='VEC2'))
        return {'attributes':attributes,'indices':ff,'material':self.material_id(mat),
                'extensions':{draco:{'bufferView':idx,'attributes':attrs}},'mode':4}
    def save(self,dst):
        g=self.g
        for (parent,name),parts in self.parts.items():
            self.part(parent,name)
            primitives=[self.pack(mat,batch) for mat,batch in parts.items()]
            # Model Y uses one object per material for the part animation.
            if name.startswith('MY_') and len(primitives)>1:
                for i,prim in enumerate(primitives[1:],1):
                    extra=name+'_Detail_'+str(i)
                    index=add(g['meshes'],{'name':extra,'primitives':[prim]})
                    node={'mesh':index,'name':extra}
                    self.nodes[parent]['children'].append(add(g['nodes'],node))
                primitives=primitives[:1]
            if name in self.nodes:
                assert name in self.replacements
                mesh=g['meshes'][self.nodes[name]['mesh']]
                if self.replacements[name] is True:
                    mesh['primitives']=primitives
                else:
                    indices=self.replacements[name]
                    assert len(indices)==len(primitives)
                    for i,p in zip(indices,primitives):
                        mesh['primitives'][i]=p
            else:
                index=add(g['meshes'],{'name':name,'primitives':primitives})
                node={'mesh':index,'name':name}
                if name.startswith('ZR1X_'):
                    node['extras']={'explodeOffset':[0.,10. if 'Cushion' in name else 0.,0.]}
                self.nodes[parent]['children'].append(add(g['nodes'],node))
            self.metrics[name]=dict(pivot=parent,draws=len(parts),triangles=sum(len(f) for batch in parts.values() for _,_,f in batch))
        g['buffers'][0]['byteLength']=len(self.bin)
        data=padded(json.dumps(g,separators=(',',':'),ensure_ascii=False).encode(),b' ')
        b=struct.pack('<4sIII4s',b'glTF',2,28+len(data)+len(self.bin),len(data),b'JSON')+data+struct.pack('<I4s',len(self.bin),b'BIN\0')+self.bin
        Path(dst).write_bytes(b)
        print(dst,len(b),sha256(b).hexdigest())
        print('New or replaced parts:',len(self.parts),sum(x['draws'] for x in self.metrics.values()),'draw calls',
              sum(x['triangles'] for x in self.metrics.values()),'triangles')
