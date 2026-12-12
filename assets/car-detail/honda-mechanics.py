"""Rebuild the four Honda/Acura mechanical detail layers on the d7c3cb9 GLBs.

    python3 assets/car-detail/honda-mechanics.py INPUT_SITE OUTPUT_SITE

Use separate site roots. INPUT_SITE is a checkout of d7c3cb9, not the current
working tree. Requires numpy, scipy, DracoPy 2.2, Pillow and DejaVu Sans/Serif.
Work in mm, nose at -X, up +Y, driver at +Z. Convert into each pivot's local
coordinates when writing. Only the new primitives are Draco-encoded.

Reference keys in the corresponding car galleries and source archives:
* FK8 auction fk8-engine-bay. Replace the donor engine dress parts, including
  the carbon intake lid absent from this car, and match the alloy inlet bend.
* EM2 high resolution mechanics 01, 04, 07, 30, 32, 34-38. The SLW shafts and
  shift hardware are an illustrative cutaway. Tooth counts and spacing are
  display approximations inside the existing transmission shell.
* K24A1 photos 23, 24, 43 and 44, and Honda RD7 4WD housing exploded diagram
  G01461974 for the transfer case, solenoid cover and fastener arrangement.
  See https://lemon.dogeware.me/images25/G01461974/
* DC2 engine photo by rmwcali, Bring a Trailer lot 263334 and Acura's
  countershaft, mainshaft and shift-fork plates in the gallery. Preserve the
  schematic shaft centres and ratios. Ancillary cable paths, hidden runs,
  textures, casting depths and individual fasteners are inferred.
"""
from collections import defaultdict
from pathlib import Path
import io
import json
import math
import struct
import sys
import DracoPy
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import CubicSpline
from scipy.spatial import Delaunay

X,Y,Z=np.eye(3)
pi=np.pi

# Linear reflectances. A few contrasting processes on one metal make it
# possible to read the machined lands separately from their castings.
finishes={
 'alloy':(.30,.305,.29,.73,.47),
 'edge':(.55,.55,.51,.82,.29),
 'zinc':(.44,.40,.30,.79,.34),
 'darksteel':(.095,.106,.114,.71,.37),
 'steel':(.23,.248,.256,.86,.27),
 'brass':(.52,.295,.088,.73,.37),
 'shadow':(.004,.005,.006,.02,.93),
 'tube':(.017,.020,.023,.02,.61),
 'loom':(.028,.030,.033,.02,.49),
 'clip':(.049,.052,.059,.03,.43),
 'blue':(.019,.071,.13,.06,.42),
 'oxide':(.49,.028,.041,.08,.54),
 'red':(.51,.022,.028,.10,.38),
 'ivory':(.65,.624,.49,.01,.58),
 'white':(.74,.749,.74,.03,.47),
 'mark':(.704,.354,.033,.06,.48),
}

def unit(v):
    return v / np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-10)

def sides(n):
    return np.arange(n)*2*pi/n

class Detail:
    def __init__(self, path):
        b=path.read_bytes()
        n=struct.unpack_from('<I',b,12)[0]
        self.doc=json.loads(b[20:20+n])
        self.buf=bytearray(b[28+n:28+n+self.doc['buffers'][0]['byteLength']])
        self.scale=np.array([-18,18,-18] if path.name.startswith('honda') else [1000]*3)
        self.nodes=self.doc['nodes']
        self.groups={}
        def register(i,parent):
            node=self.nodes[i]
            loc=parent+np.array(node.get('translation',[0,0,0]))
            if node.get('children'):
                if any(k in node for k in ('rotation','scale','matrix')):return
                self.groups[node['name']]=(i,loc)
                for child in node['children']:register(child,loc)
        for i in self.doc['scenes'][self.doc.get('scene',0)]['nodes']:register(i,np.zeros(3))
        self.stock=defaultdict(list)
        self.mats={}
        self.replace={}

    def pivot(self,name,parent):
        i,loc=self.groups[parent]
        self.nodes[i]['children'].append(len(self.nodes))
        self.groups[name]=(len(self.nodes),np.zeros(3))
        self.nodes.append(dict(name=name,translation=(-loc).tolist(),children=[]))

    def part(self,parent,label,replace=None):
        self.parent,self.label=parent,label
        if replace:
            self.replace[label]=next(i for i in self.nodes[self.groups[parent][0]]['children']
                                     if self.nodes[i]['name']==replace)

    def mesh(self,mat,verts,faces,normals=None,uv=None):
        v=np.asarray(verts,float).reshape(-1,3)
        f=np.asarray(faces,np.uint32).reshape(-1,3)
        if normals is None:
            e=v[f[:,1]]-v[f[:,0]]
            area=np.cross(e,v[f[:,2]]-v[f[:,0]])
            normals=np.zeros_like(v)
            for i in range(3):np.add.at(normals,f[:,i],area)
        n=unit(np.asarray(normals,float).reshape(-1,3))
        assert np.min(np.linalg.norm(n,axis=1))>.99, self.label
        self.stock[self.parent,self.label,mat].append((v,f,n,uv))

    def blob(self,b):
        self.buf.extend(b'\0'*(-len(self.buf)%4))
        index=len(self.doc['bufferViews'])
        self.doc['bufferViews'].append(dict(buffer=0,byteOffset=len(self.buf),byteLength=len(b)))
        self.buf.extend(b)
        return index

    def material(self,name):
        if name not in self.mats:
            r,g,b,metal,rough=finishes[name]
            return self.create_material(name,[r,g,b],metal,rough)
        return self.mats[name]

    def create_material(self,name,colour,metal,rough,texture=None):
        pbr=dict(baseColorFactor=[*colour,1],metallicFactor=metal,roughnessFactor=rough)
        if texture is not None:
            output=io.BytesIO()
            texture.save(output,'PNG',optimize=True)
            index=len(self.doc['images'])
            self.doc['images'].append(dict(name=name,bufferView=self.blob(output.getvalue()),mimeType='image/png'))
            pbr['baseColorTexture']=dict(index=len(self.doc['textures']))
            self.doc['textures'].append(dict(source=index))
        self.mats[name]=len(self.doc['materials'])
        self.doc['materials'].append(dict(name='Mechanical | '+name,pbrMetallicRoughness=pbr))
        return self.mats[name]

    def write(self,path):
        parts=defaultdict(list)
        for (parent,name,mat),batches in self.stock.items():
            pos,faces,normals,tex=zip(*batches)
            ix=np.cumsum([0]+[len(v) for v in pos[:-1]])
            _,pivot=self.groups[parent]
            pos=np.concatenate(pos)/self.scale-pivot
            normal=np.concatenate(normals)*np.sign(self.scale)
            faces=np.concatenate([f+o for f,o in zip(faces,ix)]).astype(np.uint32)
            kwargs=dict(normals=normal,quantization_bits=16,normal_quantization_bits=12,compression_level=8)
            if tex[0] is not None:kwargs['tex_coord']=np.concatenate(tex)
            encoded=DracoPy.encode(pos,faces,**kwargs)
            decoded=DracoPy.decode(encoded)
            d=dict(bufferView=self.blob(encoded),attributes={})
            access=self.doc['accessors']
            primitive=dict(material=self.material(mat),attributes={},indices=len(access),
                           extensions={'KHR_draco_mesh_compression':d})
            access.append(dict(componentType=5123 if len(decoded.points)<65535 else 5125,
                               type='SCALAR',count=decoded.faces.size))
            for key,code,shape in [('POSITION',0,'VEC3'),('NORMAL',1,'VEC3'),('TEXCOORD_0',3,'VEC2')]:
                if code==3 and tex[0] is None:continue
                attr=next(a for a in decoded.attributes if a['attribute_type']==code)
                d['attributes'][key]=attr['unique_id']
                primitive['attributes'][key]=len(access)
                acc=dict(componentType=5126,count=len(decoded.points),type=shape)
                if code==0:
                    acc.update(min=decoded.points.min(0).tolist(),max=decoded.points.max(0).tolist())
                access.append(acc)
            parts[parent,name].append(primitive)
        for (parent,name),primitives in parts.items():
            if name in self.replace:
                old=self.nodes[self.replace[name]]
                old.pop('translation',None)
                self.doc['meshes'][old['mesh']]['primitives']=primitives
                old.setdefault('extras',{})['partLabel']=name
            else:
                index=len(self.doc['meshes'])
                self.doc['meshes'].append(dict(name=name,primitives=primitives))
                self.nodes[self.groups[parent][0]]['children'].append(len(self.nodes))
                self.nodes.append(dict(name=name,mesh=index,extras=dict(partLabel=name)))
        self.pack()
        self.doc['buffers'][0]['byteLength']=len(self.buf)
        self.buf.extend(b'\0'*(-len(self.buf)%4))
        head=json.dumps(self.doc,separators=(',',':'),ensure_ascii=False).encode()
        head+=b' '*(-len(head)%4)
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(struct.pack('<4sIIII',b'glTF',2,28+len(head)+len(self.buf),len(head),0x4e4f534a)+head+
                         struct.pack('<II',len(self.buf),0x004e4942)+self.buf)

    def pack(self):
        # Drop the superseded Draco streams and their accessors. Keep all
        # named materials, even if an old engine decal is no longer applied.
        if not self.replace:return
        assert not self.doc.get('skins') and not self.doc.get('animations')
        def compact(key,refs):
            keep=sorted(set(obj[k] for obj,k in refs))
            renumber={v:i for i,v in enumerate(keep)}
            for obj,k in refs:obj[k]=renumber[obj[k]]
            self.doc[key]=[self.doc[key][i] for i in keep]
        primitives=[p for m in self.doc['meshes'] for p in m['primitives']]
        compact('accessors',[(p,'indices') for p in primitives]+
                [(p['attributes'],k) for p in primitives for k in p['attributes']])
        compact('bufferViews',[(p['extensions']['KHR_draco_mesh_compression'],'bufferView') for p in primitives if 'extensions' in p]+
                [(im,'bufferView') for im in self.doc['images'] if 'bufferView' in im]+
                [(a,'bufferView') for a in self.doc['accessors'] if 'bufferView' in a])
        buf=bytearray()
        for v in self.doc['bufferViews']:
            start=v.get('byteOffset',0)
            buf.extend(b'\0'*(-len(buf)%4))
            v['byteOffset']=len(buf)
            buf.extend(self.buf[start:start+v['byteLength']])
        self.buf=buf

    def loft(self,mat,rings,normals=None):
        v=np.asarray(rings)
        a=np.arange(len(v)*len(v[0])).reshape(len(v),-1)
        b=np.roll(a,-1,axis=1)
        f=np.vstack([np.stack((a[:-1],b[:-1],b[1:]),axis=2),
                     np.stack((a[:-1],b[1:],a[1:]),axis=2)])
        self.mesh(mat,v,f,normals)

    def turn(self,mat,c,axis,rz,count=32):
        # Radius and axial station, ordered from the inboard face outwards.
        t=unit(np.asarray(axis,float))
        u=unit(np.cross(t,np.eye(3)[np.argmin(abs(t))]))
        rad=np.cos(sides(count))[:,None]*u+np.sin(sides(count))[:,None]*np.cross(t,u)
        self.loft(mat,[c+rad*r+t*z for r,z in rz])

    def pin(self,mat,a,b,r,n=18):
        t=np.subtract(b,a,dtype=float)
        L=np.linalg.norm(t)
        t/=L
        u=unit(np.cross(t,np.eye(3)[np.argmin(abs(t))]))
        rad=np.cos(sides(n))[:,None]*u+np.sin(sides(n))[:,None]*np.cross(t,u)
        edge=min(.65,r*.11,L*.25)
        rings=[a+rad*(r-edge),a+t*edge+rad*r,b-t*edge+rad*r,b+rad*(r-edge)]
        self.loft(mat,rings)
        for side,center,ring in [(-1,a,rings[0]),(1,b,rings[-1])]:
            self.mesh(mat,[center,*ring],[(0,1+i,1+(i+side)%n) for i in range(n)])

    def fastener(self,c,r=6,t=Y):
        c=np.array(c,float)
        self.pin('darksteel',c-t*.8,c+t*1.1,r*1.43)
        self.pin('zinc',c+t*.9,c+t*2.0,r*1.28)
        self.pin('zinc',c+t*1.8,c+t*(2+.69*r),r,6)
        self.pin('steel',c+t*(1.9+.69*r),c+t*(2.15+.69*r),r*.60,12)

    def box(self,mat,c,size,r=2):
        half=np.asarray(size)*.5
        r=min(r,half.min()*.9)
        core=half-r
        for sign in (-1,1):
            for k in range(3):
                # Sample the boundary of a box expanded by a spherical fillet.
                u,v,h=np.roll(np.eye(3),-k,axis=0)
                axes=np.array([u,v,sign*h])
                def steps(x):return np.array([-x,-x+r*.5,-x+r,x-r,x-r*.5,x])
                m,n=np.meshgrid(steps(half@u),sign*steps(half@v))
                grid=np.stack((m,n,np.full_like(m,half@h)),axis=2)@axes
                p=np.clip(grid,-core,core)
                normals=unit(grid-p)
                points=p+r*normals
                a=np.arange(36).reshape(6,6)[:-1,:-1].ravel()
                faces=np.concatenate([np.stack(t,axis=1) for t in ((a,a+1,a+7),(a,a+7,a+6))])
                self.mesh(mat,points+c,faces,normals)

    def hose(self,pts,r,mat='tube',clamps=(),wraps=(),count=12):
        # Chord-length cubic path and transported section, with the ribs and
        # bands following the path rather than a world-space cylinder.
        pts=np.asarray(pts,float)
        arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
        curve=CubicSpline(arc,pts,bc_type='natural')
        sta=np.linspace(0,arc[-1],max(3,len(pts)*5))
        tangent=unit(curve(sta,1))
        n=np.eye(3)[np.argmin(abs(tangent[0]))]
        frames=[]
        for t in tangent:
            n=unit(n-t*np.dot(n,t))
            frames.append(np.cos(sides(count))[:,None]*n+np.sin(sides(count))[:,None]*np.cross(t,n))
        self.loft(mat,curve(sta)[:,None,:]+np.array(frames)*r,frames)
        for q in clamps:
            p=curve(q*arc[-1]);t=unit(curve(q*arc[-1],1))
            self.turn('edge',p,t,[(r*.88,-5),(r+1,-5),(r+1.6,-4),(r+1.6,4),(r+1,5),(r*.88,5)],20)
            u=unit(Y-t*t[1]) if abs(t[1])<.95 else unit(X-t*t[0])
            self.pin('zinc',p+r*u-t*6,p+r*u+t*6,3.8,8)
        for a,b in wraps:
            for d in np.arange(a*arc[-1],b*arc[-1],max(4,r*.61)):
                t=unit(curve(d,1))
                self.turn('loom',curve(d),t,[(r*.92,-1.7),(r+1.1,-.8),(r+1.1,.8),(r*.92,1.7)],12)

    def print_plate(self,c,w,h,text,colour='#e9e9e9',ink='#262626',serif=False):
        if text not in self.mats:
            im=Image.new('RGB',(512,round(512*h/w)),colour)
            draw=ImageDraw.Draw(im)
            font=ImageFont.truetype('DejaVu'+('Serif' if serif else 'Sans')+'-Bold.ttf',100)
            x,y,r,b=draw.textbbox((0,0),text,font=font)
            label=Image.new('RGB',(r-x+2,b-y+2),colour)
            ImageDraw.Draw(label).text((1-x,1-y),text,font=font,fill=ink)
            im.paste(label.resize((round(im.width*.87),round(im.height*.70)),Image.Resampling.LANCZOS),
                     (round(im.width*.065),round(im.height*.15)))
            self.create_material(text,[1,1,1],.19,.47,im)
        uvs=np.array([[0,0],[1,0],[1,1],[0,1]],float)
        self.mesh(text,[c+Z*(u-.5)*w+X*(.5-v)*h for u,v in uvs],[(0,2,1),(0,3,2)],uv=uvs)

def gear(d,xy,z,pitch,teeth,hand,phase=0,width=18):
    """Helical pairs use opposite leads, equal linear pitch and a common pitch point."""
    module=2*pitch/teeth
    c=np.array([*xy,z])
    # Round the root, roll up to a narrower tip and break both tip corners.
    flank=np.array([[-.50,-1.06],[-.38,-1.06],[-.326,-.78],[-.25,0],[-.164,.80],
                    [-.13,.91],[.13,.91],[.164,.80],[.25,0],[.326,-.78],[.38,-1.06]])
    theta=(np.arange(teeth)[:,None]+flank[:,0]).ravel()*2*pi/teeth+phase
    full=pitch+np.tile(flank[:,1],teeth)*module
    w=width/2
    rings=[]
    for h,rad in [(-w,9),(-w,pitch-module*1.6),(-w,full-.9),(-w+.95,full),
                  (0,full),(w-.95,full),(w,full-.9),(w,pitch-module*1.6),(w,9)]:
        a=theta+.31*h*hand/pitch
        rings.append(c+np.column_stack((rad*np.cos(a),rad*np.sin(a),np.full(len(a),h))))
    d.loft('steel',rings)
    if pitch>30:
        for s in (-1,1):
            d.turn('edge',c,s*Z,[(14,w-.4),(15,w+1),(17,w+1),(18,w+.5),
                                 (pitch*.71,w+.55),(pitch*.76,w+.7),(pitch*.77,w-.5)])
            d.turn('darksteel',c,s*Z,[(19,w+.3),(20,w+.78),(20.8,w+.78),(21,w+.3)])
            for a in sides(7):
                p=c+s*Z*(w+.55)+(X*math.cos(a)+Y*math.sin(a))*pitch*.58
                d.pin('darksteel',p-s*Z*.2,p+s*Z*.38,pitch*.061,12)

def bearing(d,c,r):
    c=np.array(c,float)
    for i,rad in enumerate((r*.55,r)):
        d.turn('edge',c,Z,[(rad-3,-6),(rad,-6),(rad+1,-4),(rad+1,4),(rad,6),
                            (rad-3,6),(rad-4,5),(rad-4,-4),(rad-3,-6)],44)
    d.turn('darksteel',c,Z,[(r*.54,-2),(r*.91,-2),(r*.91,2),(r*.54,2)],40)
    for a in sides(11):
        p=c+(r*.76-1.6)*(X*np.cos(a)+Y*np.sin(a))
        d.turn('steel',p,Z,[(r*.18*np.cos(t),r*.18*np.sin(t)) for t in np.linspace(-1.51,1.51,9)],12)

def synchro(d,c,r):
    for sign in (-1,1):
        d.turn('brass',c,sign*Z,[(r*.64,7),(r*.98,7),(r,9),(r,11),(r*.87,12),
                                 (r*.76,12),(r*.64,11)],44)
    d.turn('darksteel',c,Z,[(12,-7),(r,-7),(r+2,-6),(r+2,-3),(r-1,-2),
                            (r-1,2),(r+2,3),(r+2,6),(r,7),(12,7)],44)
    for a in sides(28):
        p=np.array(c)+(r-.4)*(X*np.cos(a)+Y*np.sin(a))
        d.pin('zinc',p-Z*12,p+Z*12,1.6,6)

def em2_gearset(d):
    d.pivot('TransaxleGearset','Powertrain')
    d.part('TransaxleGearset','SLW main and countershaft')
    main=np.array([-1417.,423.])
    counter=np.array([-1340.,414.])
    diff=np.array([-1282.,361.])
    for xy in (main,counter):
        p=np.r_[xy,-298]
        d.pin('darksteel',p-Z*157,p+Z*152,11.8,36)
        for k in (-445,-192):bearing(d,[*xy,k],21)
        d.pin('edge',p-Z*164,p-Z*155,15.5,6)
    d.part('TransaxleGearset','Five helical gear pairs')
    for i,(z,n1,n2) in enumerate([(-212,13,45),(-267,20,37),(-296,24,31),(-347,29,28),(-408,32,24)]):
        distance=np.linalg.norm(counter-main)
        theta=math.atan2(*(counter-main)[::-1])
        a=distance*n1/(n1+n2)
        gear(d,main,z,a,n1,1,theta)
        gear(d,counter,z,distance-a,n2,-1,theta+pi+pi/n2)
    d.part('TransaxleGearset','SLW synchronizers and selector rails')
    for j,(xy,z) in enumerate([(counter,-240),(main,-322),(main,-379)]):
        synchro(d,np.r_[xy,z],25)
        d.hose([[xy[0]+28*np.cos(t),xy[1]+28*np.sin(t),z] for t in np.linspace(.08,pi-.08,13)],2.3,'edge')
        x=-1350-j*21
        d.pin('steel',[x,493,-417],[x,493,-192],5)
        d.pin('alloy',[xy[0],xy[1]+28,z],[x,493,z],5.5)
        d.pin('edge',[x,493,z-7],[x,493,z+7],9)
    d.part('TransaxleGearset','SLW final drive and differential')
    a=np.linalg.norm(diff-counter)
    phase=math.atan2(*(diff-counter)[::-1])
    gear(d,counter,-175,a*14/74,14,1,phase,width=19)
    gear(d,diff,-175,a*60/74,60,-1,phase+pi+pi/60,width=19)
    d.pin('alloy',np.r_[diff,-198],np.r_[diff,-119],34,40)
    for sign in (-1,1):
        p=np.r_[diff,-175]+Z*sign*12
        for t in sides(8):d.fastener(p+42*(X*np.cos(t)+Y*np.sin(t))-Z*sign*3,4,sign*Z)
    bearing(d,[*diff,-194],29)

def em2(d):
    em2_gearset(d)
    d.part('Transaxle','SLW selector arms and cable boots')
    d.box('alloy',[-1374,552,-252],[106,47,112],10)
    for i in range(2):
        p=np.array([-1410+53*i,578,-277+i*65])
        d.pin('darksteel',p-10*Y,p+17*Y,15)
        d.pin('edge',p+15*Y,p+15*Y-38*Z,9)
        q=p+15*Y-38*Z
        d.fastener(q+8*Y)
        d.pin('steel',q,q+45*X,4)
        d.hose([q+X*42,q+X*78,q+X*124],8,'tube',(.07,.88),[(.12,.84)])
        d.hose([q+X*122,q+X*157,q+X*196-Y*51,q+X*250-Y*80],6)
        d.box('alloy',q+X*120-Y*22,[10,59,28])
        d.pin('alloy',q+X*120-Y*44,q+X*62-Y*62,10)
    d.part('IgnitionCover','D17 coil sockets and shoulder bolts')
    for z in [21,109,197,285]:
        d.pin('clip',[-1520,730,z],[-1520,739,z],26,28)
        d.fastener([-1514,730,z-36],7)
        d.box('loom',[-1544,734,z],[22,9,24],3)
    d.part('Engine','D17 coolant return and injector harness')
    d.hose([[-1284,661,-106],[-1260,693,-77],[-1248,693,91],[-1248,700,252],[-1280,659,329]],
           8,'tube',(.14,.81),[(.22,.72)])
    for z in (21,109,197,285):
        d.hose([[-1248,696,z-27],[-1260,709,z-10],[-1282,700,z],[-1300,687,z]],3,'loom')
        d.box('clip',[-1295,692,z],[21,17,18])
        d.box('blue',[-1297,701,z],[8,3,11],1)
    d.hose([[-1522,616,-107],[-1573,614,-137],[-1650,585,-163],[-1720,541,-193]],
           16,'tube',(.12,.85))
    d.part('Battery','Battery clamps and warning strip')
    d.print_plate([-1655,634.6,-538],65,15,'DANGER','#dfdddd','#8f1914')
    d.print_plate([-1726,634.7,-496],43,15,'12 V','#313439','#e4dfce')
    for x,z in [(-1649,-471),(-1708,-564)]:
        d.pin('edge',[x,633,z],[x,644,z],14)
        d.box('zinc',[x-9,641,z],[34,8,15])
        d.fastener([x-17,645,z],5)
    d.part('Body','D17 hydraulic modulator and formed lines')
    d.box('alloy',[-1415,624,567],[135,92,91],8)
    d.box('tube',[-1418,620,622],[120,90,42],7)
    d.pin('darksteel',[-1411,614,525],[-1411,614,455],40,28)
    for i in range(4):
        p=np.array([-1458+i*26,670,558+(i%2)*18])
        d.fastener(p,7)
        d.hose([p+5*Y,p+Y*28,p+[10,39,35],[-1348,687-i*9,641+i*6],
                [-1207,636-i*8,663],[-1045,627-i*9,631],[-959,643-i*7,430]],3,'zinc')
    d.hose([[-1455,630,641],[-1520,621,647],[-1555,561,616],[-1585,438,514]],11,'tube',(),[(0,.87)])
    d.part('Body','Cowl recess and insulated bulkhead')
    d.box('shadow',[-934,481,0],[56,441,1340],14)
    d.box('tube',[-943,687,0],[49,45,1150],10)
    for z in (-470,-320,-100,180,295):
        d.pin('darksteel',[-958,582,z],[-978,582,z],30)
        d.hose([[-976,582,z],[-1020,595,z],[-1050,680,z-24],[-1098,676,z-50]],10,'tube',(),[(.15,.88)])
    d.part('Body','Power steering pressure line and unions')
    d.hose([[-1077,714,133],[-1110,728,267],[-1171,705,365],[-1374,692,412],[-1468,663,413]],
           15,'tube',(.13,.74,.96))
    d.hose([[-1468,663,413],[-1517,660,411],[-1541,662,386],[-1576,652,382],
            [-1591,564,396],[-1638,548,413]],9,'edge',(.5,))
    d.pin('alloy',[-1637,529,417],[-1637,529,348],43,30)
    d.pin('darksteel',[-1637,529,415],[-1637,529,432],41,30)
    d.fastener([-1637,529,432],10,Z)
    for p in ([-1487,662,413],[-1574,649,383]):
        d.pin('zinc',p-9*X,p+9*X,15,6)
    d.hose([[-1572,566,544],[-1620,572,505],[-1646,572,475],[-1643,549,406]],10,'tube',(.24,.87))
    for z in (-575,575):
        p=np.array([-1254,734,z])
        d.fastener(p,10)
        for a in sides(3):d.fastener(p+62*(X*np.cos(a)+Z*np.sin(a))-12*Y,7)
    for z in (-255,210):d.fastener([-1802,651,z],7)
    d.part('Body','Lower bay shields and tower closures')
    d.box('shadow',[-1341,259,0],[943,12,1050],4)
    for sign in (-1,1):
        d.box('tube',[-1330,417,sign*481],[720,304,16],8)
        d.box('shadow',[-1315,418,sign*505],[768,119,92],11)
        d.hose([[-1030,717,sign*500],[-1187,667,sign*450],[-1322,657,sign*459],
                [-1418,663,sign*456],[-1525,621,sign*415],[-1648,509,sign*433]],10,'tube',(.3,.57),[(.05,.46)])
    d.part('Transaxle','End plate bearing caps')
    for x,y,r in [(-1417,440,29),(-1346,399,39)]:
        c=np.array([x,y,-490])
        d.pin('darksteel',c+Z,c-3*Z,r+4,28)
        d.pin('alloy',c-2*Z,c-10*Z,r,28)
        d.fastener(c-10*Z,7,-Z)
    d.pin('edge',[-1517,521,-271],[-1517,521,-278],36,30)
    d.pin('darksteel',[-1517,521,-278],[-1517,521,-281],19,30)
    for s in (-1,1):d.fastener([-1517+s*26,521,-278],5,-Z)
    d.hose([[-1535,568,-236],[-1536,580,-261],[-1528,588,-277],[-1489,596,-300],[-1433,572,-304]],6,'tube',(),[(.28,.75)])
    d.part('Body','Alternator and body earth plugs')
    for s in (-1,1):
        p=np.array([-1247,680,478*s])
        d.box('clip',p,[63,33,40],6)
        d.box('darksteel',p+15*Y,[31,6,36],2)
        d.hose([p+27*X,p+63*X+8*Y,p+147*X+28*Y-71*s*Z,p+196*X-Y*25-117*s*Z],
               9,'tube',(.12,),[(.20,.95)])
        d.hose([p-27*X,p-79*X+8*Y,p-189*X-25*Y-30*s*Z,p-247*X-119*Y-72*s*Z],
               7,'tube',(.47,),[(.02,.41),(.56,.98)])

def crv(d):
    # These two stock batches specified UV set -1 and supplied no UVs.
    # Preserve their exact finishes and existing Draco streams. Add only the
    # missing UVs as glTF attributes in the decoded vertex order.
    for index,key in [(22,'normalTexture'),(36,'baseColorTexture')]:
        material=d.doc['materials'][index]
        tex=(material if index==22 else material['pbrMetallicRoughness'])[key]
        assert tex.pop('texCoord') == -1
        for mesh in d.doc['meshes']:
            for prim in mesh['primitives']:
                if prim['material']!=index:continue
                ext=prim['extensions']['KHR_draco_mesh_compression']
                view=d.doc['bufferViews'][ext['bufferView']]
                start=view.get('byteOffset',0)
                dec=DracoPy.decode(bytes(d.buf[start:start+view['byteLength']]))
                p=dec.points*d.scale
                if index==36:
                    # Three repeats per 540 mm of door cloth in the material.
                    uv=p[:,:2]/540
                else:
                    # Oblique projection for the small castings with a 45 mm repeat.
                    uv=np.column_stack([p[:,0]+.37*p[:,2],p[:,1]-.59*p[:,2]])/45
                idx=d.blob(uv.astype('<f4').tobytes())
                d.doc['bufferViews'][idx]['target']=34962
                prim['attributes']['TEXCOORD_0']=len(d.doc['accessors'])
                d.doc['accessors'].append(dict(bufferView=idx,componentType=5126,count=len(uv),type='VEC2'))
                if index==22:
                    grad_u=np.array([-1.,0.,-.37])
                    grad_v=np.array([0.,1.,.59])
                    tangent=unit(np.cross(grad_v,dec.normals))
                    orient=np.where(tangent@grad_u<0,-1.,1.)
                    tangent=np.column_stack([tangent*orient[:,None],orient])
                    idx=d.blob(tangent.astype('<f4').tobytes())
                    d.doc['bufferViews'][idx]['target']=34962
                    prim['attributes']['TANGENT']=len(d.doc['accessors'])
                    d.doc['accessors'].append(dict(bufferView=idx,componentType=5126,count=len(uv),type='VEC4'))
    # The OE 4WD housing has a large converter flange, a taper towards the
    # left end cover and a separate transfer extension pointing aft.
    d.part('Pivot_Drivetrain_Chassis','CRV_Transaxle_4AT_housing','CRV_Transaxle_Engine_Cast_Alum')
    theta=sides(68)
    station=[(66,-1415,511,154,166),(80,-1416,511,162,165),(111,-1416,504,157,157),
             (154,-1410,487,140,146),(193,-1393,470,140,146),(247,-1388,469,135,137),
             (286,-1388,471,130,131),(322,-1384,470,119,124),(345,-1387,475,109,113)]
    def section(row,extra=0):
        z,x,y,rx,ry=row
        taper=(1+.08*np.cos(theta*3+.25)-.05*np.cos(theta*2)+
               .3*np.exp(-((theta-5.46)/.51)**2))
        return np.stack((x+np.cos(theta)*(rx*taper+extra),
                         y+np.sin(theta)*(ry*taper+extra),
                         np.full_like(theta,z)),axis=1)
    rings=[section(row) for row in station]
    d.loft('alloy',rings)
    for i,sign in [(0,-1),(-1,1)]:
        c=np.r_[station[i][1:3],station[i][0]]
        v=rings[i]
        d.mesh('alloy',[c,*v],[(0,j+1,(j+sign)%len(v)+1) for j in range(len(v))])
    for i in (0,3,6,8):
        s=section(station[i],8)
        d.loft('alloy',[s-6*Z,s+5*Z])
        d.loft('edge',[s-2*Z,s+Z])
        d.loft('alloy',[s+5*Z,section(station[i],-7)+5*Z])
        d.loft('alloy',[section(station[i],-7)-6*Z,s-6*Z])
        for p in s[::5 if i<4 else 8]:
            d.pin('alloy',p-13*Z,p+9*Z,10)
            d.fastener(p+9*Z,7,Z)
    for k in range(0,len(theta),5):
        d.hose([s[k] for s in rings],5.9,'alloy')
    for x,y,r in [(-1439,494,51),(-1355,423,34),(-1350,526,27)]:
        p=np.array([x,y,345])
        d.pin('steel',p-Z*6,p+Z*3,r+3,28)
        d.pin('alloy',p+2*Z,p+12*Z,r,28)
        d.turn('edge',p,Z,[(r*.78,11),(r*.85,14),(r*.95,14),(r,12)])
        d.fastener(p+Z*12,8,Z)
    # Converter and output flange faces are exposed when the engine rises.
    p=np.array([-1416,511,66])
    d.turn('darksteel',p,-Z,[(134,-1),(135,2),(135,4),(130,6),(90,6),(39,7),(30,14),(8,14)],56)
    d.pin('edge',p+Z,p-19*Z,25,32)
    for a in sides(8):d.fastener(p+110*(X*np.cos(a)+Y*np.sin(a))-Z*6,7,-Z)
    d.part('Pivot_Drivetrain_Chassis','CRV_Transaxle_transfer_extension')
    p=np.array([-1303,337,0])
    d.turn('alloy',p,Z,[(25,-110),(48,-102),(65,-56),(86,-18),(102,30),(109,104),
                         (98,149),(78,174),(45,187),(30,187)],40)
    for sign in (-1,1):
        a,b=(101,148) if sign<0 else (176,210)
        d.pin('alloy',p+Z*sign*(a-23),p+Z*sign*b,44,28)
        d.pin('steel',p+Z*sign*b,p+Z*sign*(b+5),32,24)
        d.pin('tube',p+Z*sign*(b+3),p+Z*sign*(b+33),26,24)
    p=p+5*Y
    d.turn('alloy',p,X,[(55,33),(72,69),(65,78),(42,100),(39,116),(32,118)],36)
    d.pin('steel',p+X*112,p+X*139,41,30)
    for a in sides(6):
        vec=Y*np.cos(a)+Z*np.sin(a)
        d.fastener(p+X*139+vec*33,6,X)
        d.pin('alloy',p+X*70+vec*67,p+X*99+vec*43,6)
    d.part('Pivot_Drivetrain_Chassis','CRV_Transaxle_solenoids_and_ATF_lines')
    d.box('darksteel',[-1381,601,243],[100,11,101],4)
    d.box('alloy',[-1381,618,243],[98,34,98],7)
    for i in (-1,1):
        p=np.array([-1380,639,243+i*19])
        d.pin('steel',p-54*X,p+41*X,17,28)
        d.pin('edge',p-55*X,p-50*X,18,28)
        d.pin('tube',p+38*X,p+50*X,17)
        d.box('clip',p+58*X,[26,23,26],5)
        for x in (-1420,-1342):d.fastener([x,636,243+i*41],6)
        d.hose([p+67*X,p+105*X,p+132*X-38*Y,p+113*X-96*Y-i*31*Z,p+73*X-114*Y-58*Z],5,
               'tube',(),[(.13,.77)])
        d.hose([[-1518,490,207+i*14],[-1548,482,211+i*14],[-1556,471,262+i*12],
                [-1547,435,320+i*14],[-1510,420,336+i*14],[-1471,428,334+i*14]],5,'zinc',(.12,.79))
        p=np.array([-1471,428,334+i*14])
        d.pin('darksteel',p+4*X,p+41*X,9,6)
        d.pin('zinc',p-3*X,p+11*X,8,6)
    d.part('Pivot_Engine_K24A1','CRV_Eng_PowerSteering_pressure_hose')
    d.hose([[-1251,869,-301],[-1299,925,-328],[-1353,952,-367],[-1425,954,-408],
            [-1520,916,-432],[-1602,851,-436],[-1646,826,-418]],15,'tube',(.18,.86))
    d.pin('zinc',[-1647,827,-418],[-1658,806,-417],17,6)
    d.fastener([-1647,832,-418],9)
    d.hose([[-1384,898,81],[-1361,914,122],[-1354,910,151],[-1358,881,180]],17,'tube',(.24,.76))
    d.hose([[-1455,881,74],[-1491,897,117],[-1555,886,119],[-1640,832,91],[-1705,731,89]],
           9,'tube',(.2,.88),[(.31,.79)])
    d.box('blue',[-1549,890,119],[34,21,24],4)
    d.part('Pivot_Engine_K24A1','CRV_Eng_Intake_runner_lip')
    # Four semicircular reveals where the molded cover drops onto the runners.
    for z in (-304,-206,-106,-8):
        d.hose([[-1721,746+39*np.sin(a),z+48*np.cos(a)] for a in np.linspace(0,pi,9)],3.8,'clip')
    for z in (-244,-59):d.fastener([-1575,869,z],7)
    for z in (-256,-44):d.fastener([-1379,925,z],6)
    d.part('Pivot_Body_Assembly','CRV_Eng_Harness_corrugated_loom')
    d.hose([[-1454,836,467],[-1500,879,426],[-1588,855,417],[-1643,822,386],[-1672,799,268]],
           9,'tube',(.16,.76),[(.25,.68)])
    d.hose([[-1292,854,402],[-1265,904,389],[-1228,912,294],[-1248,919,189],[-1298,901,84]],
           9,'tube',(.1,.75),[(.19,.67)])
    d.box('shadow',[-1444,329,0],[826,14,1062],4)
    d.box('tube',[-1042,648,0],[48,481,1031],18)

def fk8_cover(d):
    # This car's cover is a single red sweep into the right-hand finned
    # extension. The four mounting wells and both service wells are drawn
    # into the molded shell. Use the existing valve-cover pivot for removal.
    d.part('Pivot_Engine_ValveCover','FK8 oil filler and sculpted engine cover','Civic_Eng_ValveCover')
    d.box('darksteel',[-1440,766,-202],[219,53,445],16)
    d.box('tube',[-1440,739,-202],[212,13,456],5)
    d.box('tube',[-1440,793,-128],[202,32,548],9)
    s=np.linspace(-438,196,171)
    t=np.linspace(0,1,71)
    u,v=np.meshgrid(s,t)
    # The front edge sweeps back around the breather connections.
    def smooth(a):
        f=np.clip(a,0,1)
        return f*f*(3-2*f)
    front=-1564+112*smooth((u+78)/154)+24*smooth((u-136)/60)
    x=front+v*(-1306-front)
    y=829-4*((u+145)/320)**2-6*((x+1427)/147)**2
    for px,pz,r in [(-1478,-321,44),(-1432,-157,31),(-1327,-407,12),(-1327,-55,12),(-1410,-5,12),(-1526,-371,12)]:
        rr=np.sqrt((x-px)**2+(u-pz)**2)
        y-=18*smooth((r-rr)/(r*.4))
        y+=1.3*np.exp(-((r-rr)/2.8)**2)
    y-=3*smooth((np.maximum(abs(x+1434)-116,abs(u+121)-306))/11)
    # Draw the asymmetric black insert directly on the molded panel.
    im=Image.new('RGB',(1268,516),'#b51c27')
    dr=ImageDraw.Draw(im)
    dr.polygon([(351,516),(381,475),(418,452),(512,423),(626,392),(756,352),
                (833,309),(880,263),(893,210),(893,92),(880,39),(843,0),
                (1268,0),(1268,516)],fill='#32353b')
    dr.polygon([(0,71),(788,77),(798,88),(798,112),(786,124),(0,212)],fill='#282d32')
    font=ImageFont.truetype('DejaVuSerif-Bold.ttf',68)
    mark=Image.new('L',(400,110),0)
    ImageDraw.Draw(mark).text((0,-8),'HONDA',fill=255,font=font)
    im.paste('#eaebdf',(50,92,428,154),mark.crop(mark.getbbox()).resize((378,62)))
    noises=np.random.default_rng(550).normal(0,3.8,(516,1268,1))
    im=Image.fromarray(np.uint8(np.clip(np.asarray(im,dtype=float)+noises,0,255)))
    d.create_material('FK8 red engine shroud',[1,1,1],.13,.45,im)
    grid=np.stack((x,y,u),axis=2)
    a=np.arange(u.size).reshape(u.shape)[:-1,:-1].ravel()
    step=len(s)
    faces=np.concatenate([np.stack(f,axis=1) for f in ((a,a+1,a+step),(a+1,a+step+1,a+step))])
    uv=np.column_stack(((u.ravel()+438)/634,(-1306-x.ravel())/258))
    d.mesh('FK8 red engine shroud',grid,faces,uv=uv)
    for line,mat in [(grid[0],'red'),(grid[-1,::-1],'clip'),(grid[::-1,0],'red'),(grid[:,-1],'clip')]:
        pts=np.vstack([line,line-[0,21,0]])
        n=len(line)
        faces=[f for j in range(n-1) for f in ((j,j+n,j+1),(j+1,j+n,j+n+1))]
        if mat=='red' and np.ptp(line[:,2])>200:
            red=[tri for tri in faces if pts[tri[0],2]<-266]
            black=[tri for tri in faces if pts[tri[0],2]>=-266]
            for colour,trips in [('red',red),('clip',black)]:
                idx,f=np.unique(np.array(trips).reshape(-1),return_inverse=True)
                d.mesh(colour,pts[idx],f)
        else:
            d.mesh(mat,pts,faces)
    # Molded cap, pull loop and sight recess.
    d.pin('shadow',[-1478,796,-321],[-1478,811,-321],28,32)
    d.pin('tube',[-1478,811,-321],[-1478,815,-321],26,40)
    d.box('clip',[-1478,819,-321],[11,8,42],3)
    d.box('shadow',[-1432,809,-157],[29,7,32],3)
    d.box('red',[-1432,814,-157],[12,7,25],3)
    for x,z in [(-1327,-407),(-1327,-55),(-1410,-5),(-1526,-371)]:
        d.pin('darksteel',[x,802,z],[x,810,z],6)
    d.part('Pivot_Engine_ValveCover','FK8 vent ribs and breather','Civic_Eng_TimingCover')
    for i in range(5):
        d.hose([[-1336-i*20,826,16],[-1336-i*20,831,39],[-1336-i*20,831,57],
                [-1341-i*20,826,83]],5,'clip')
    d.box('tube',[-1378,794,100],[113,37,158],12)
    d.hose([[-1451,770,91],[-1490,780,116],[-1492,784,155],[-1536,751,167],
            [-1562,724,163]],10,'tube',(.3,.84))
    d.hose([[-1462,761,6],[-1509,788,54],[-1520,784,123],[-1553,756,139],[-1561,667,75]],
           6,'tube',(.18,.75),[(.23,.7)])

def fk8(d):
    fk8_cover(d)
    # The donor elbow began at the box that has been removed. Route its
    # replacement into the existing impeller inlet, keeping the airbox.
    old=next(n for n in d.nodes if n['name']=='Civic_Eng_Intake')
    ribs=d.doc['meshes'][old['mesh']]['primitives']
    ribs[:]=[p for p in ribs if d.doc['materials'][p['material']]['name']!='Mat_Engine_Cast_Aluminum']
    d.part('Pivot_Engine_Intake','FK8 alloy compressor inlet and clamps','Civic_Eng_IntakeCover')
    d.hose([[-1660,724,-39],[-1660,736,-77],[-1660,741,-219],
            [-1663,732,-307],[-1690,702,-366],[-1729,636,-395],[-1735,605,-373],[-1735,605,-321]],46,'alloy',(),(),44)
    d.hose([[-1655,731,-51],[-1656,727,-5],[-1660,723,53],[-1664,721,123]],56,'tube',(.12,.87),(),40)
    d.hose([[-1666,718,108],[-1667,721,215],[-1661,724,323]],53,'tube',(.11,.88),(),40)
    for z in range(155,272,18):
        d.turn('loom',[-1666,721,z],Z,[(51,-8),(54,-6),(57,-3),(57,3),(54,6),(51,8)],36)
    for z in [-38,107,285]:
        d.turn('edge',[-1659,724,z],Z,[(48,-7),(60,-7),(61,-6),(61,6),(60,7),(48,7)],36)
        d.pin('zinc',[-1660,785,z],[-1631,784,z],5.5)
        d.fastener([-1631,784,z],5,X)
    d.box('edge',[-1662,787,-134],[38,16,146],4)
    d.print_plate([-1662,795.8,-134],134,23,'EARTH DREAMS','#bdbfbe','#45474b')
    for z in [-193,-75]:
        d.pin('alloy',[-1652,763,z],[-1652,800,z],8)
        d.fastener([-1652,799,z],5)
    d.hose([[-1687,687,-291],[-1700,701,-199],[-1701,699,-74],[-1695,696,-33]],
           4,'edge',(.12,.84))
    d.part('Pivot_Engine_Intake','Civic_Eng_Airbox_intake_mouth')
    # A rimmed, open scoop on top of the original intake duct.
    z0=424
    def rim(y,dx,dz):
        a=sides(48)
        xx=np.cos(a)
        zz=-np.sin(a)
        return np.stack([-1835+.8*dx*np.sign(xx)*abs(xx)**.35,
                         np.full(48,y-17),
                         z0+dz*np.sign(zz)*abs(zz)**.35],axis=1)
    d.loft('loom',[rim(720,126,104),rim(774,126,104),rim(778,124,102),rim(778,115,92),
                   rim(772,114,91),rim(739,112,89)])
    d.box('shadow',[-1835,720,z0],[185,6,190],3)
    d.box('clip',[-1830,742,z0],[15,40,192],5)
    d.box('tube',[-1620,770,460],[230,36,212],16)
    d.box('loom',[-1620,782,460],[213,22,195],11)
    for x in (-1695,-1543):
        for z in (354,563):
            d.box('darksteel',[x,775,z],[26,33,16])
            d.pin('zinc',[x-9,793,z],[x+9,793,z],2.5)
    d.part('Pivot_Engine_Auxiliaries','Civic_Eng_Battery_straps_feed_and_body_ground')
    d.box('clip',[-1381,750,454],[210,14,171],6)
    d.box('darksteel',[-1381,763,479],[221,14,18])
    d.print_plate([-1364,757.5,508],48,19,'12 V','#999997','#181919')
    d.box('oxide',[-1440,769,431],[63,16,57],5)
    d.box('red',[-1440,779,431],[32,5,45])
    d.box('oxide',[-1440,782,431],[6,2,16])
    d.box('oxide',[-1440,782,431],[16,2,6])
    for x in (-1279,-1482):d.fastener([x,770,479],6)
    d.hose([[-1454,762,415],[-1499,768,397],[-1510,791,324],[-1477,790,246],
            [-1417,770,230],[-1381,674,263]],9,'tube',(.33,.87),[(.06,.31),(.49,.76)])
    d.hose([[-1317,760,444],[-1300,788,503],[-1348,793,559],[-1471,771,588],
            [-1533,741,609]],10,'tube',(.15,.80),[(.26,.69)])
    d.box('loom',[-1524,748,630],[226,19,152],9)
    d.box('tube',[-1524,757,630],[206,6,139],3)
    d.part('Pivot_Engine_Auxiliaries','Civic_Eng_Coolant_reservoir_vent')
    d.hose([[-1399,795,-500],[-1426,803,-556],[-1483,794,-599],
            [-1540,733,-610],[-1654,702,-603]],7,'tube',(.12,.87))
    d.hose([[-1364,696,-572],[-1460,696,-560],[-1562,695,-529],
            [-1605,726,-475],[-1573,754,-417]],11,'tube',(.16,.71))
    d.hose([[-1273,726,-632],[-1431,744,-652],[-1646,681,-629],[-1779,666,-568],
            [-1833,691,-447]],9,'edge',(.24,.84))
    d.box('ivory',[-1380,760,-520],[185,9,151],4)
    d.part('Pivot_Body_Assembly','Civic_Eng_BayWalls_closeout_and_bulkhead')
    d.box('shadow',[-1080,597,0],[44,475,1266],12)
    d.box('tube',[-1110,819,0],[58,59,1100],12)
    d.hose([[-1100,759,-529],[-1131,832,-402],[-1141,848,-189],[-1138,839,140],
            [-1133,825,351],[-1126,773,544]],13,'tube',(.17,.57,.79),[(.22,.44)])
    d.box('shadow',[-1490,263,0],[894,14,1290],5)
    for sign in (-1,1):
        d.box('tube',[-1480,551,sign*701],[769,391,33],11)
        d.box('tube',[-1786,686,sign*558],[161,66,270],11)
        for a in sides(3):
            p=np.array([-1231+59*np.sin(a),830,sign*628+57*np.cos(a)])
            d.fastener(p,8)
    d.part('Pivot_Trans_ShiftForks','Civic_Trans_shift_cables_and_boots')
    for i in range(2):
        p=np.array([-1440+55*i,548,228+47*i])
        d.pin('darksteel',p-40*Y,p,12)
        d.fastener(p,7)
        d.pin('steel',p-7*Y,p+47*X-7*Y,5)
        d.hose([p+39*X-7*Y,p+91*X-8*Y,p+155*X-28*Y],8,'tube',(.12,.74),[(.21,.69)])
        d.box('alloy',p+X*108-39*Y,[15,72,25])
        d.pin('alloy',p+X*108-Y*61,p-X*25-Y*64,8)
    d.part('Pivot_Engine_Intake','Civic_Eng_Intake_vacuum_hardline')
    d.hose([[-1629,734,-356],[-1620,759,-311],[-1616,779,-222],[-1617,781,-92],
            [-1633,780,-8],[-1650,761,4]],3,'edge')
    d.hose([[-1652,763,338],[-1621,770,279],[-1597,783,219],[-1550,781,207],
            [-1530,774,135],[-1556,752,63]],6,'tube',(.13,.74),[(.21,.68)])
    d.box('clip',[-1592,781,215],[37,25,24],4)
    d.hose([[-1656,773,137],[-1646,802,143],[-1592,800,159],[-1561,778,157],
            [-1558,727,141]],8,'tube',(.19,.62))
    d.pin('darksteel',[-1656,759,137],[-1650,793,142],12)
    d.part('Pivot_Engine_Head','Civic_Eng_CylinderHead_harness')
    d.hose([[-1535,728,-365],[-1553,764,-305],[-1557,763,-198],[-1554,760,-120],
            [-1550,758,-42],[-1536,733,0]],10,'tube',(.17,.79),[(.26,.71)])
    for z in (-351,-257,-163,-69):
        d.box('tube',[-1564,741,z],[38,54,51],6)
        d.fastener([-1570,768,z],5)
    d.part('Pivot_Body_Assembly','Civic_Eng_BayWalls_inner_aprons')
    for s in (-1,1):
        d.box('tube',[-1525,663,585*s],[530,80,224],24)
        d.hose([[-1162,802,598*s],[-1310,775,675*s],[-1468,750,679*s],
                [-1697,730,673*s],[-1751,701,574*s]],11,'tube',(.16,.71),[(.23,.54)])
    d.part('Pivot_Engine_Auxiliaries','Civic_Eng_Auxiliaries_brake_reservoir')
    d.pin('ivory',[-1223,763,303],[-1223,834,303],32,34)
    d.pin('tube',[-1223,831,303],[-1223,844,303],34,40)
    d.hose([[-1217,767,298],[-1260,729,294],[-1270,692,326],[-1234,679,359]],6,'tube',(.17,))
    # Fasteners and annular wear lands travel with the original spin pivots.
    for i,(z,r,width) in enumerate([(203,66,18),(245,57,18),(289,34,18),(331,40,18),(354,44,16),(394,48,16)],1):
        owner='Pivot_Spin_Gear_'+('Out' if i<3 else 'In')+str(i)
        d.part(owner,'Civic_Trans_Gear_'+str(i)+'_machined_lands')
        c=np.array([-1428.87,333.86,z] if i<3 else [-1440,415,z])
        for sign in (-1,1):
            t=Z*sign
            p=c+t*(width/2)
            d.turn('steel',p,t,[(r*.59,-1),(r*.62,.25),(r*.67,.65),(r*.75,.65),(r*.77,-1)],48)
            d.turn('darksteel',p,t,[(r*.68,.55),(r*.71,.72),(r*.72,.55)],48)
    d.part('Pivot_Spin_FinalDrive_LSD','Civic_Trans_FinalDrive_retaining_bolts')
    for a in sides(10):
        p=np.array([-1350,327,173])+49*(X*np.cos(a)+Y*np.sin(a))
        d.fastener(p,4.7,Z)
    d.part('Pivot_Engine_Auxiliaries','Civic_Eng_Auxiliaries_vent_hose_connectors')
    d.hose([[-1654,702,-603],[-1688,679,-604],[-1751,667,-619],[-1808,648,-521]],7,'tube',(.56,))
    d.box('clip',[-1653,700,-605],[28,19,22])
    d.pin('darksteel',[-1563,753,-422],[-1528,753,-426],17)
    d.hose([[-1181,720,-309],[-1248,830,-192],[-1267,838,-78],[-1283,837,59],
            [-1321,800,230],[-1396,735,284]],11,'tube',(.17,.61),[(.25,.55),(.78,.97)])
    d.hose([[-1455,682,208],[-1483,721,212],[-1452,741,250],[-1391,731,279],
            [-1328,711,352]],14,'tube',(.23,.66))
    d.box('darksteel',[-1489,705,235],[49,58,51],5)
    d.box('clip',[-1489,739,235],[36,17,29],5)
    d.fastener([-1488,747,238],5)
    d.part('Pivot_Body_Assembly','Civic_Eng_Radiator_Sight_Shield_return')
    d.box('tube',[-1850,721,182],[97,36,227],15)
    for z in (101,250):
        d.pin('shadow',[-1850,736,z],[-1850,740,z],14)
        d.pin('clip',[-1850,739,z],[-1850,742,z],10)

def integra(d):
    # The earlier five pairs had only open outer tooth strips. Rebuild the
    # pair bodies with face lands, roots and hubs while preserving the original
    # cutaway centres and ratios. Teeth are sized for this schematic scale.
    main=np.array([-1414.,440.])
    counter=np.array([-1307.,425.])
    diff=np.array([-1240.,300.])
    gap=np.linalg.norm(counter-main)
    phi=math.atan2(*(counter-main)[::-1])
    for i,(ratio,z,teeth) in enumerate([(3.230,-320,13),(1.900,-368,20),(1.360,-426,25),
                                       (1.034,-473,29),(.787,-527,33)],1):
        name='Forward gear pair '+str(i)
        d.part('Transmission',name,name)
        pitch=gap/(ratio+1)
        n=round(teeth*ratio)
        gear(d,main,z,pitch,teeth,1,phi,19)
        gear(d,counter,z,gap-pitch,n,-1,phi+pi+pi/n,19)
    d.part('Transmission','Final drive and differential','Final drive and differential')
    a=np.linalg.norm(diff-counter)
    phase=math.atan2(*(diff-counter)[::-1])
    gear(d,counter,-287,a/5.4,13,1,phase,width=17)
    gear(d,diff,-287,a-a/5.4,57,-1,phase+pi+pi/57,width=17)
    d.turn('darksteel',np.r_[diff,-287],Z,[(19,-68),(34,-68),(35,-66),(35,-46),(43,-38),
                                         (52,-33),(56,-12),(59,-8),(59,8),(53,13),(41,19),
                                         (34,23),(33,33),(21,33),(17,30),(17,-64),(19,-68)],52)
    bearing(d,[*diff,-351],33)
    bearing(d,[*diff,-253],33)
    for sign in (-1,1):
        p=np.r_[diff,-287]+sign*Z*8.5
        for t in sides(10):
            d.fastener(p+71*(X*np.cos(t)+Y*np.sin(t)),5,sign*Z)
    d.part('Transmission','Bearing races and retainer nuts')
    for xy in (main,counter):
        for z,sign in [(-555,-1),(-258,1)]:
            p=np.r_[xy,z]
            bearing(d,p,27)
            d.pin('darksteel',p+sign*Z*6,p+sign*Z*8,22,32)
            d.pin('edge',p+sign*Z*8,p+sign*Z*18,18,6)
            d.pin('steel',p+sign*Z*18,p+sign*Z*21,12,24)
        for z in (-504,-391,-346):
            d.turn('steel',np.r_[xy,z],Z,[(13,-8),(15,-7),(16,-4),(16,5),(15,7),(13,8)])
    d.part('Transmission','Synchronizer dog teeth and selector rail stops')
    for xy,z,x in [(counter,-345,-1313),(main,-451,-1401),(main,-503,-1422)]:
        c=np.r_[xy,z]
        for t in sides(32):
            u=X*np.cos(t)+Y*np.sin(t)
            p=c+u*32.5
            d.pin('zinc',p-Z*12,p+Z*12,1.9,6)
        for sign in (-1,1):
            d.turn('steel',c,Z*sign,[(31.5,2),(34,3),(34,7),(32,8)],44)
        d.pin('alloy',[x,519,z-8],[x,519,z+8],10)
        d.fastener([x,528,z],4)
        d.pin('darksteel',[x,519,-552],[x,519,-541],7,18)
    d.part('Powertrain','B18C1 fuel rail, injector plugs and branch harness')
    d.hose([[-1191,671,-271],[-1208,706,-205],[-1212,719,-96],[-1217,718,66],
            [-1206,715,231],[-1187,699,304],[-1131,659,332]],9,'tube',(.15,.83),
           [(.025,.11),(.19,.42),(.55,.78)])
    d.hose([[-1209,651,-262],[-1239,696,-193],[-1247,704,-52],[-1249,704,111],
            [-1246,701,249],[-1236,683,295]],6,'edge',(.16,.88))
    for z in (-150,-15,120,255):
        d.box('tube',[-1232,700,z],[30,30,27],4)
        d.box('clip',[-1222,717,z],[21,12,21],2)
        d.box('zinc',[-1224,724,z],[7,2,18],.65)
        d.hose([[-1217,719,z],[-1200,727,z-10],[-1199,719,z-27],[-1212,710,z-39]],3,'loom')
        d.pin('darksteel',[-1250,687,z],[-1250,713,z],10)
    d.part('Powertrain','B18C1 distributor and ignition lead boots')
    d.pin('alloy',[-1381,637,-202],[-1381,637,-261],53,32)
    d.pin('tube',[-1381,637,-257],[-1381,637,-297],49,32)
    for j in range(4):
        t=j*pi/2
        p=np.array([-1381,637,-295])+31*(X*np.cos(t)+Y*np.sin(t))
        d.pin('loom',p+Z*4,p-Z*23,10)
        d.hose([p-20*Z,p-43*Z+7*Y,[-1400+j*8,705+j*7,-290-j*5],
                [-1417+j*8,714,-243],[-1417+j*8,720,-192]],5,'tube')
    d.box('clip',[-1409,709,-252],[42,18,13],3)
    d.part('Powertrain','B18C1 throttle return spring and control cable')
    p=np.array([-1137,676,-209])
    d.pin('steel',p-Y*18,p+Y*22,19,24)
    d.turn('zinc',p,Y,[(16,9),(24,10),(25,12),(21,13),(21,17),(25,18),(24,20),(14,20)])
    d.fastener(p+22*Y,7)
    d.hose([p+np.array([17*np.cos(t),-5+t*.34,17*np.sin(t)]) for t in np.linspace(0,12*pi,97)],
           1.15,'darksteel',count=7)
    d.hose([p+X*22+Y*14,[-1116,704,-145],[-1110,715,25],[-1088,701,223],
            [-1041,682,308],[-982,660,378]],4,'tube',(.22,.79))
    d.box('zinc',[-1120,696,-119],[20,42,10])
    d.fastener([-1120,718,-119],5)
    d.part('Powertrain','B18C1 intake bellows clamps and breather')
    for q in [[-1221,638,-257],[-1378,610,-299]]:
        d.turn('edge',q,X,[(39,-5),(44,-5),(46,-4),(46,4),(43,5),(38,5)],40)
        d.pin('zinc',q+Y*45-9*Z,q+Y*45+9*Z,4)
    d.hose([[-1263,655,-276],[-1298,708,-275],[-1319,716,-235],[-1311,711,-196]],
           8,'tube',(.22,.79))
    d.part('Powertrain','B18C1 oil filler insert and shield fasteners')
    d.print_plate([-1331,758,-138],39,16,'OIL','#191a1c','#cdbf91')
    for z in (-75,77,224):d.fastener([-1622,623,z],8)
    d.part('Body','Brake booster hose and braided engine earth')
    d.hose([[-1109,654,248],[-1050,689,278],[-1011,714,251],[-960,700,269],
            [-911,655,316]],9,'tube',(.16,.74),[(.29,.64)])
    d.hose([[-1330,684,331],[-1275,700,396],[-1248,697,456],[-1269,690,512],
            [-1348,641,533]],6,'darksteel',(.10,.89),[(.24,.72)])
    d.hose([[-1462,623,511],[-1520,594,526],[-1611,583,542],[-1738,559,488],
            [-1826,591,382]],8,'tube',(.16,.8),[(.23,.67)])
    d.box('clip',[-1642,577,534],[29,14,24])
    d.part('Body','Airbox lid catches and radiator top hose')
    for x in (-1424,-1596):
        for z in (-577,-311):
            d.box('darksteel',[x,640,z],[24,49,16])
            d.pin('edge',[x-9,663,z],[x+9,663,z],2.7)
            d.pin('zinc',[x,664,z],[x,649,z+12*(-1 if z<-444 else 1)],2.3)
    d.hose([[-1530,563,-203],[-1567,576,-246],[-1666,577,-262],[-1778,587,-214],
            [-1826,561,-172]],17,'tube',(.16,.81))
    d.hose([[-1570,488,259],[-1659,509,345],[-1737,497,363],[-1807,519,353]],15,'tube',(.09,.84))
    d.part('Body','Radiator cap and latch release')
    d.print_plate([-1872,662,-270],26,14,'HOT','#c41d26','#eeeeeb')
    d.hose([[-1882,640,2],[-1904,636,104],[-1874,626,306],[-1828,612,523],
            [-1744,590,567]],5,'tube',(.13,.74))
    d.part('Transmission','Splined input and oil seal')
    c=np.array([-1414.,440.,-223.])
    d.pin('darksteel',c-Z*13,c+Z*37,11.3,36)
    for a in sides(17):
        q=c+11.7*(X*np.cos(a)+Y*np.sin(a))
        d.pin('steel',q-Z*12,q+Z*21,1.3,6)
    d.turn('edge',c,Z,[(11,33),(11.8,34),(11.8,36),(10,37),(6,37),(5,36)])
    d.pin('shadow',c+Z*35,c+Z*36.2,5)
    d.pin('edge',[-1307,425,-261],[-1307,425,-239],13,26)
    d.fastener([-1307,425,-239],9,Z)
    for x in (-1313,-1401,-1422):
        d.pin('zinc',[x,519,-322],[x,519,-312],5.5)
cars={
 'integra':('acura-integra-gsr',integra),
 'honda_civic_type_r':('honda-civic-type-r',fk8),
 'honda-crv-2003':('honda-crv-2003',crv),
 'civic':('honda-civic-coupe-2005',em2),
}
if __name__=='__main__':
    source,dest=map(Path,sys.argv[1:3])
    if source.resolve()==dest.resolve():raise ValueError('Use separate input and output roots')
    for key,(folder,fn) in cars.items():
        if len(sys.argv)>3 and key not in sys.argv[3:]:continue
        rel=Path(folder)/(key+'.glb')
        d=Detail(source/rel)
        fn(d)
        d.write(dest/rel)
        print(rel,len(d.nodes),len(d.buf))
