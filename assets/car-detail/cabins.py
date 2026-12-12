"""Interior details for the 1988 MR2 and 2003 CR-V. Run between fair-panels and bake-contact.

python3 assets/car-detail/cabins.py panels.glb cabin.glb
Model space below is in millimetres, X forward, Y left, Z up.
Use honda-mechanics.py for primitive generation, glTF packing and Draco encoding.
The door openings, console edges and trim bounds come from the finished exterior.
Photographs guide the visible surfaces. Covered fittings and hidden paths are inferred.
"""
from pathlib import Path
import math
import runpy
import sys
import numpy as np
from PIL import Image
from scipy.interpolate import CubicSpline


base = runpy.run_path(str(Path(__file__).with_name('honda-mechanics.py')))
Detail, unit, sides = (base[k] for k in ('Detail','unit','sides'))
X,Y,Z = np.eye(3)
PIVOT = 'Pivot_Interior_Cabin'


def rounded(w,h,r,steps=6):
    r = min(w*.49,h*.49,r)
    q = np.stack((np.cos(sides(steps*4)),np.sin(sides(steps*4))),axis=1)
    return r*q+np.repeat([[1,1],[-1,1],[-1,-1],[1,-1]],steps,axis=0)*[w/2-r,h/2-r]


class Cabin(Detail):
    def __init__(self,path):
        super().__init__(path)
        self.scale = np.ones(3)*18
        self.pose = np.eye(3)
        self.center = np.zeros(3)
        self.crv = any(n['name'].startswith('CRV_') for n in self.nodes)
        self.mats.update(dict(vinyl=39 if self.crv else 36,dark=37 if self.crv else 36,
                              fabric=65 if self.crv else 71,steel=59 if self.crv else 70))
        if self.crv:self.mats.update(red=60,roof=62)
        for key,val,metal,rough in [
            ('recess',(.005,.0055,.006),0,.87),('resin',(.014,.015,.017),0,.43),
            ('binding',(.026,.028,.03),0,.83),('thread',(.076,.077,.081),0,.81),
            ('satin',(.42,.43,.45),.73,.27),('pad',(.025,.027,.029),0,.58)]:
            self.create_material(key,val,metal,rough)

    def pack(self):
        super().pack()
        if not self.crv:return
        # Match the indirect lighting on the original pillar trim and
        # headliner. Store closed-door and open-door visibility separately.
        for mesh in self.doc['meshes']:
            if not mesh.get('name','').startswith(('CRV_SeatBelt_', 'CRV_Int_Headliner_Handles')):continue
            for part in mesh['primitives']:
                if part['material']!=self.mats['roof']:continue
                attrs=part['attributes']
                count=self.doc['accessors'][attrs['POSITION']]['count']
                values=np.broadcast_to(np.array([.078,.194],dtype='<f4'),(count,2))
                attrs['_STUDIO_VISIBILITY']=len(self.doc['accessors'])
                self.doc['accessors'].append(dict(bufferView=self.blob(values.tobytes()),componentType=5126,count=count,type='VEC2'))

    def start(self,name,rename=None):
        self.part(PIVOT,rename or name,name if any(n['name']==name for n in self.nodes) else None)
        if rename:
            node=self.nodes[self.replace[rename]]
            node['name']=rename
            self.doc['meshes'][node['mesh']]['name']=rename

    def mesh(self,mat,verts,faces,normals=None,uv=None):
        def rotate(v):
            a=np.asarray(v,dtype=float).reshape(-1,3)@self.pose.T
            return a[:,[0,2,1]]*[1,1,-1]
        world=rotate(verts)+self.center[[0,2,1]]*[1,1,-1]
        if mat=='cloth':
            # In-plane axes follow the direction of the upholstery on each pad.
            v=np.asarray(verts).reshape(-1,3)
            uv=np.ascontiguousarray(np.column_stack((v[:,1],v[:,0]+v[:,2]))/327,dtype=float)
        super().mesh(mat,world,faces,None if normals is None else rotate(normals),uv)

    def frame(self,point=(0,0,0),x=X,z=Z):
        self.center=np.asarray(point,float)
        z=unit(np.array(z,float))
        y=unit(np.cross(z,x))
        self.pose=np.column_stack([np.cross(y,z),y,z])
        assert np.linalg.det(self.pose)>.999

    def soft(self,mat,c,size,r=4,power=.23,detail=32):
        # A cushion built from rounded sections rather than intersecting boxes.
        c=np.array(c)
        u=sides(detail)
        def signed(a,exponent):return np.sign(a)*abs(a)**exponent
        xy=np.stack((signed(np.cos(u),power),signed(np.sin(u),power)),axis=1)*np.array(size[:2])/2
        h=size[2]/2
        rv=min(h*.88,r)
        def section(z,f):
            return np.c_[xy*f,np.full(len(xy),z)]+c
        rings=[section(z,f) for z,f in [(-h,.08),(-h+.3,.83),(-h+rv*.28,.95),
               (-h+rv,.996),(0,1),(h-rv,.996),(h-rv*.28,.95),(h-.3,.83),(h,.08)]]
        self.loft(mat,rings)
        for end,s in [(rings[0],-1),(rings[-1],1)]:
            self.mesh(mat,[end.mean(0),*end],[(0,j+1,(j+s)%detail+1) for j in range(detail)])

    def bind(self,mat,path,r=.85):
        self.hose(path,r,mat,count=7)

    def band(self,points,width=46,axis=X,material='fabric',seam=True):
        # Cross-section has a slightly convex face, twin woven edges and a
        # radiused selvedge. Orient along the local tangent at each station.
        path=np.array(points,float)
        arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
        curve=CubicSpline(arc,path,bc_type='natural')
        sta=np.linspace(0,arc[-1],len(points)*7)
        t=unit(curve(sta,1))
        x=unit(axis-(t@axis)[:,None]*t)
        y=np.cross(t,x)
        def sample(dx,dy):return curve(sta)+dx*x+dy*y
        sections=[(-.5,0),(-.49,-.77),(-.43,-.82),(0,-1),(.43,-.82),(.49,-.77),
                  (.5,0),(.49,.77),(.43,.82),(0,1),(-.43,.82),(-.49,.77)]
        self.loft(material,np.stack([sample(i*width,j) for i,j in sections],axis=1))
        if seam:
            for a in [-1,1]:
                for b in [-1,1]:
                    self.bind('binding',sample(a*(.5*width-2),b*.79)[::3],.43)
        return curve

    def receiver(self,point,anchor,angle,mr=False,extra=False):
        # Local z follows the slightly tilted case. Slot and release face are
        # separated by a raised trim ring on the older Toyota receiver.
        self.frame()
        up=unit(np.array([angle,0.,1.]))
        p=np.array(point,float)
        a=np.array(anchor,float)
        self.band([a,(a+p-58*up)*.5,p-50*up],29,seam=False,material='resin')
        self.pin('dark',a-7*Y,a+7*Y,13)
        self.frame(p,z=up)
        self.box('resin',(0,0,-38),(48,31,72),7)
        for z in (-55,-49,-8):
            self.box('binding',(0,0,z),(48.8,31.8,2.4),1.1)
        self.box('satin' if mr else 'dark',(0,0,-3),(47,30,7),3)
        self.box('recess',(0,4,.6),(35,5,1.2),.55)
        self.box('resin' if mr or extra else 'red',(0,-7,1),(38,11,4.6),2.1)
        if mr:
            self.box('dark',(0,0,-15),(38,32,14),3)
            # The raised black face carries the small moulded PRESS legend.
            for side in (-1,1):
                c=p-15*up+Y*(16.16*side)
                self.frame(c,x=up,z=-side*Y)
                self.print_plate(np.zeros(3),27,7,'PRESS','#303134','#999999')
            self.frame(p,z=up)
        self.frame()

    def latch(self,point,direction,side,axis=X,small=False):
        # Slotted metal tongue with molded handle over the parked webbing.
        self.frame(point,axis,direction)
        s=side
        y=s*3
        self.box('resin',(0,y,1),(53,8,19),3.7)
        self.box('dark',(0,-s*3,1),(55,6,16),2.5)
        for a in (-1,1):
            self.box('dark',(a*25,0,1),(5,11,23),2.2)
            self.box('satin',(a*10,y,-24),(7.7,2.9,18),1.3)
        self.box('satin',(0,y,-12),(28,2.9,10),1.3)
        self.box('satin',(0,y,-32),(25,2.9,6),1.25)
        self.box('binding',(0,y+s*4,2),(43,1.2,2),.55)
        if not small:self.pin('resin',(0,-s*1,-14),(0,s*2,-14),4)
        self.frame()

    def guide(self,c,side,tilt,slider=False,axis=X):
        self.frame(c,x=axis,z=[tilt,-side*.338 if slider else 0,1])
        s=side
        if slider:
            self.box('dark',(0,18*s,0),(81,19,205),9)
            self.box('resin',(0,9*s,0),(45,7,171),3)
            self.box('vinyl',(0,5*s,25),(52,15,87),7)
            for x in (-12,0,12):self.box('binding',(x,-3*s,47),(5,2,13),.8)
        self.pin('steel',(0,23*s,0),(0,-s*4,0),12)
        self.pin('resin',(0,4*s,0),(0,-s*8,0),16)
        self.pin('dark',(0,-s*7,0),(0,-s*11,0),12.8)
        for sign in (-1,1):
            self.pin('resin',(sign*5,-s*4,-4),(sign*27,-s*8,-31),4.8)
        self.box('dark',(0,-s*8,-32),(60,10,9),4)
        self.box('resin',(0,-s*5,-20),(52,8,5),2)
        self.frame()


def mr2_console_clearance(d):
    # The existing inboard bolster came within 2 mm of the console. Fair a
    # channel for the receiver without changing the outboard seat mounts.
    import DracoPy
    for node in d.nodes:
        if node['name'] not in ('MR2_Seat_Cabin_Leather_We','MR2_Seat_Cabin_Perforated',
                                'MR2_Seat_Cabin_Satin_Plas','MR2_Seat_Interior_Black_L'):continue
        p=d.doc['meshes'][node['mesh']]['primitives'][0]
        ext=p['extensions']['KHR_draco_mesh_compression']
        view=d.doc['bufferViews'][ext['bufferView']]
        j=view.get('byteOffset',0)
        mesh=DracoPy.decode(bytes(d.buf[j:j+view['byteLength']]))
        v=mesh.points.astype(float)
        n=mesh.normals.astype(float)
        lat=v[:,2]*18
        f=np.clip((380-abs(lat))/207,0,1)
        slope=1-36*6*f*(1-f)/207
        v[:,2]+=np.sign(lat)*2*f*f*(3-2*f)
        n[:,2]/=slope
        n=unit(n)
        other={k:mesh.get_attribute_by_unique_id(v)['data'] for k,v in ext['attributes'].items()
               if k not in ('POSITION','NORMAL')}
        if 'TANGENT' in other:
            t=other['TANGENT']
            t[:,2]*=slope
            t[:,:3]=unit(t[:,:3])
        data=DracoPy.encode(v,mesh.faces,normals=n,quantization_bits=18,normal_quantization_bits=13,
                            compression_level=7,generic_attributes=other,preserve_order=True)
        result=DracoPy.decode(data)
        assert np.array_equal(result.faces,mesh.faces)
        ext['attributes']={a['name'] or {0:'POSITION',1:'NORMAL'}[a['attribute_type']]:a['unique_id']
                           for a in result.attributes}
        assert set(p['attributes'])==set(ext['attributes'])
        ext['bufferView']=d.blob(data)
        acc=d.doc['accessors'][p['attributes']['POSITION']]
        acc.update(min=result.points.min(0).tolist(),max=result.points.max(0).tolist())


def mr2(d):
    mr2_console_clearance(d)
    # BaT frames 109, 112, 113, 115 and 116 of the Super Red car.
    d.start('MR2_Seat_Seatbelt_Webbing','MR2_SeatBelt_Webbing')
    for s in (-1,1):
        track=d.band([(-489,s*627,1041),(-479,s*619,1022),(-425,s*623,857),
                      (-350,s*641,599),(-270,s*637,354),(-234,s*613,245)])
        d.latch(track(213),[-.31,0,1],-s)
        d.guide((-493,s*631,1050),s,-.28)
        d.pin('resin',(-234,s*602,245),(-234,s*627,245),19)
        d.pin('satin',(-234,s*617,245),(-234,s*629,245),8.5,6)
        d.box('dark',(-232,s*610,243),(65,18,26),6)
        d.band([(-234,s*613,245),(-296,s*617,262),(-422,s*621,264),(-486,s*621,287)],43,axis=Z)
    d.start('MR2_SeatBelt_Cabin_Satin_Plas')
    for s in (-1,1):
        d.receiver((-135,s*148,413),(-219,s*149,256),.41,mr=True)
    # Molded trim follows the inside of the painted sail panel.
    d.start('MR2_SeatBelt_Plate_Red_Text','MR2_SeatBelt_PillarTrim')
    for s in (-1,1):
        d.frame((-544,s*642,988),z=[-.30,-s*.25,1])
        d.soft('dark',(0,0,0),(98,49,330),20)
        d.box('resin',(25,-s*23,53),(51,11,45),5)
        d.frame()
        d.soft('dark',(-510,s*650,561),(92,58,669),25)
        d.box('binding',(-526,s*646,333),(75,69,186),17)
        d.frame()
    d.start('MR2_Seat_SideAdjusters')
    for s in (-1,1):
        # Stamped hinge and recline handle at the outside of each seat.
        d.pin('dark',(-187,543*s,300),(-187,578*s,300),45)
        d.pin('resin',(-187,578*s,300),(-187,581*s,300),30)
        d.pin('steel',(-187,580*s,300),(-187,582*s,300),6)
        d.frame((-117,575*s,301),z=[-.14,0,1])
        d.box('dark',(0,0,0),(139,12,16),6)
        d.box('resin',(36,0,0),(97,21,24),9)
        for k in range(7):
            d.box('binding',(10+k*8,11*s,0),(2,2,11),.85)
        d.frame()
        d.pin('resin',(-319,s*575,457),(-319,s*602,457),13)
        d.pin('dark',(-319,s*602,457),(-314,s*603,420),7)
        d.soft('resin',(-314,s*604,414),(17,14,32),6)
        # Seat track toe and slide release.
        d.bind('steel',[(210,s*510,247),(221,s*509,249),(238,s*471,252),
                        (241,s*351,252),(226,s*333,245),(205,s*330,244)],4)
        d.box('dark',(240,s*416,252),(18,77,14),6)
        for y in (209,513):
            d.box('resin',(220,s*y,237),(47,38,20),5)
            d.pin('steel',(230,s*y,246),(230,s*y,250),6,6)
    d.start('MR2_Seat_ConsoleCarpet')
    for s in (-1,1):
        d.box('binding',(-187,s*131.5,330),(544,4,169),2)
        d.bind('thread',[(-453,s*134,413),(-270,s*134,412),(-130,s*134,411),(80,s*134,405)],1.0)


def jacquard():
    # Repeating sloped blocks in two yarn directions. Pattern frequency and
    # value range estimated from the front passenger cushion and headrest.
    j,i=np.mgrid[0:512,0:512]
    a=(i-j*.75)/32
    b=(i+j*.75)/64
    rng=np.random.default_rng(23)
    pattern=rng.uniform(-1,1,(4,4))
    shade=pattern[np.floor(a).astype(int)%4,np.floor(b+.64*(a%1)).astype(int)%4]
    shade+=.32*pattern[np.floor(b*2).astype(int)%4,np.floor(a+.31*(b%1)).astype(int)%4]
    twill=(np.cos((i+j)*math.pi*.5)+.6*np.cos((i-j)*math.pi))*.5
    grain=rng.normal(0,4,i.shape)
    value=65+shade*9+grain+twill*7
    return Image.fromarray(np.uint8(np.clip(value[...,None]+[0,1.5,2],0,255)))


def pad(d,length,width,depth,bolster=26,back=False,head=False,outer=0):
    # A succession of transverse sections. Each covers the outer roll,
    # upholstered insert, piping and the back face without intersecting skins.
    # X runs toward the toe / head, +Z points out of the padded face.
    w=width*.5
    h=depth*.5
    m=length*.5
    stations=np.unique(np.r_[-m,-m+2,-m+7,-m+15,-m+26,
                    np.linspace(-m+33,m-33,16),m-26,m-15,m-7,m-2,m])
    # Trace the section clockwise from underneath on the positive Y side,
    # up and over the face and return along the underside.
    section=[(0,-1),(.72,-.99),(.91,-.92),(.96,-.8),(.99,-.53),(1,-.15),(.998,.40),
             (.983,.72),(.96,.91),(.92,.995),(.865,1.03),(.795,1.016),(.74,1),(.717,.975),
             (.704,1),(.635,1.02),(.51,1.035),(.34,1.049),(.17,1.055),(0,1.06)]
    path=np.array(section+[(-a,b) for a,b in reversed(section[1:-1])])
    rings=[]
    for x in stations:
        f=(x+m)/length
        edge=min(m-abs(x),32)
        drop=1-np.sqrt(max(0,1-((32-edge)/32)**2))
        shrink=1-drop*(.17 if head else .109)
        if back:shrink*=1-(.24 if head else .095)*f**2
        y,z=path.T
        height=z*h
        # The seat base has a shallow well. The side rolls fade at the toe.
        peak=(np.sin(np.pi*f)**.64 if 0<f<1 else 0)
        roll=bolster*peak*np.exp(-((abs(y)-.83)/.18)**2)*np.maximum(0,z)
        if back and not head:height=height+(6+10*np.sin(2*np.pi*f))*np.maximum(z,0)
        height=(height+roll)*(1-drop*.7)
        rings.append(np.c_[x+0*y,y*w*shrink,height])
    rings=np.array(rings)
    n=len(path)
    # Share surface normals across material boundaries along the insert seam.
    along=np.gradient(rings,axis=0)
    across=np.roll(rings,-1,axis=1)-np.roll(rings,1,axis=1)
    ns=unit(np.cross(across,along))
    for lo,hi,mat in [(0,13,'vinyl'),(13,n-13,'cloth'),(n-13,n,'vinyl')]:
        if head:mat='cloth'
        if outer and ((lo==0 and outer==-1) or (hi==n and outer==1)):
            mat='cloth'
        index=np.arange(lo,hi+1)%n
        a=np.arange(len(stations)*len(index)).reshape(len(stations),-1)
        p=a[:-1,:-1].ravel()
        q=p+len(index)
        faces=np.r_[np.c_[p,p+1,q+1],np.c_[p,q+1,q]]
        d.mesh(mat,rings[:,index],faces,ns[:,index])
    for s,end in [(-1,rings[0]),(1,rings[-1])]:
        d.mesh('cloth' if head or s>0 else 'vinyl',[end.mean(0),*end],[(0,j+1,(j+s)%n+1) for j in range(n)])
    for i in [8,-8] if head else [13,-13]:
        d.bind('binding',rings[1:-1,i],1.53)
        d.bind('thread',rings[1:-1,i]*[1,.98,1.013],.57)
    if not head:
        # Panel join across the upper back / forward edge of cushion.
        k=15 if back else 16
        d.bind('binding',rings[k,13:n-12],1.2)
        d.bind('thread',rings[k,13:n-12]+[3,0,.4],.48)


def crv_seats(d):
    d.create_material('cloth',[1,1,1],0,.88,jacquard())
    for row in ['Front','Rear']:
        rear=row=='Rear'
        d.start('CRV_Seat_'+row+'_Interior_Black_C')
        for s in (-1,1):
            if rear:
                # The wider section is on the passenger side. The armrest
                # folds from the centre of that section only.
                d.frame((-809,s*388,515),z=[-.079,0,1])
                pad(d,448,447,131,12,outer=s)
                d.frame((-1102,s*388,823),x=Z,z=[1,0,.235])
                pad(d,566,449,127,18,True,outer=-s)
                d.frame((-1190,s*388,1222),x=Z,z=[1,0,.17])
                pad(d,193,279,128,0,True,True)
            else:
                d.frame((-34,s*373,544),z=[-.114,0,1])
                pad(d,433,464,121,26)
                d.frame((-327,s*373,826),x=Z,z=[1,0,.301])
                pad(d,597,462,125,36,True)
                d.frame((-454,s*373,1221),x=Z,z=[1,0,.21])
                pad(d,189,272,128,0,True,True)
            d.frame()
        if rear:
            d.soft('cloth',(-974,0,557),(118,1208,69),22,.11)
            d.frame((-809,0,515),z=[-.079,0,1])
            for lo,hi in [(-169,117),(121,169)]:
                d.soft('cloth',(0,(lo+hi)*.5,-1),(442,hi-lo,130),27,.19)
            d.frame((-1102,0,823),x=Z,z=[1,0,.235])
            d.soft('cloth',(0,0,-18),(564,386,94),25,.19)
            d.soft('cloth',(0,-149,26),(548,70,78),24)
            d.soft('cloth',(0,144,26),(548,87,78),24)
            d.soft('cloth',(234,0,32),(94,244,67),19)
            d.soft('recess',(-46,1,33),(468,237,53),17)
            d.soft('cloth',(-46,1,36),(462,227,71),24,.174)
            d.soft('binding',(165,1,72),(20,79,6),3)
            d.soft('fabric',(147,1,76),(43,38,7),3)
            for s in (-1,1):d.bind('binding',[(-236,104*s,61),(-115,112*s,58),(112,112*s,58),(160,105*s,59)],1.2)
            d.frame()
        d.start('CRV_Seat_'+row+'_Mirror_Chrome')
        for s in (-1,1):
            for i in (-1,1):
                y=s*(388 if rear else 373)+i*63
                x=-1167 if rear else -415
                d.pin('satin',(x+4,y,1072),(x-34,y,1163),7.3)
                d.pin('resin',(x-7,y,1094),(x-14,y,1116),16)
        d.start('CRV_Seat_'+row+'_Interior_Black_V')
        for s in (-1,1):
            if rear:
                lo,hi=(-590,117) if s==-1 else (121,590)
                d.frame((-1102,(lo+hi)*.5,823),x=Z,z=[1,0,.235])
                d.soft('binding',(-5,0,-61),(541,hi-lo,24),10,.133)
                d.soft('dark',(195,-s*(hi-lo)*.37,-74),(83,34,8),3)
                d.frame()
                d.pin('resin',(-991,551*s,587),(-991,622*s,587),47)
                d.pin('dark',(-991,622*s,587),(-991,625*s,587),34)
                d.box('dark',(-809,s*607,479),(332,34,53),12)
            else:
                # Fold-down inboard armrests, seatback map pockets and
                # outer recline adjusters on the two seat bases.
                d.start('CRV_Seat_Front_Armrests')
                d.frame((-139,s*107,773),z=[.053,0,1])
                d.soft('cloth',(0,0,0),(344,67,81),26,.37)
                d.soft('vinyl',(-13,-s*27,0),(315,17,68),8,.43)
                d.pin('dark',(-124,-s*36,0),(-124,s*70,0),33)
                d.pin('resin',(-124,-s*37,0),(-124,-s*35,0),19)
                d.start('CRV_Seat_Front_Interior_Black_V')
                d.frame((-327,s*373,826),x=Z,z=[1,0,.301])
                d.soft('vinyl',(-86,0,-64),(262,379,22),8,.27)
                d.bind('binding',[(39,-179,-70),(39,-110,-75),(36,0,-76),(39,110,-75),(39,179,-70)],3)
                d.frame()
                d.soft('dark',(-42,s*592,496),(397,46,74),17,.38)
                d.pin('dark',(-210,538*s,555),(-210,615*s,555),55)
                d.pin('resin',(-210,612*s,555),(-210,620*s,555),39)
                d.frame((-138,s*617,565),z=[.16,0,1])
                d.soft('dark',(0,0,0),(166,20,37),14,.42)
                d.frame()
                if s==1:
                    # Driver-side scalloped height dial and centre cap.
                    d.pin('dark',(82,596,519),(82,625,519),47)
                    d.pin('resin',(82,625,519),(82,637,519),43)
                    for a in sides(8):
                        d.pin('resin',(82+35*np.sin(a),617,519+35*np.cos(a)),
                              (82+35*np.sin(a),637,519+35*np.cos(a)),13)
                    d.pin('binding',(82,636,519),(82,638,519),25)
                    d.pin('dark',(82,637,519),(82,639,519),22)
                for y in (205,537):
                    d.box('resin',(-40,s*y,405),(497,49,80),12)
                    d.box('satin',(-17,s*y,449),(395,21,10),3)
                    d.box('dark',(183,s*y,394),(67,59,48),12)
                d.bind('dark',[(113,s*527,458),(144,s*502,449),(177,s*404,451),(177,s*319,451),(144,s*229,449),(113,s*208,458)],6)
                d.box('resin',(176,368*s,451),(20,109,18),7)


def crv_belts(d):
    d.start('CRV_SeatBelt_Interior_Black_D')
    for s in (-1,1):
        d.receiver((-109,s*132,676),(-203,s*136,482),.34)
        d.frame((-251,706*s,860),z=[-.03,-s*.105,1])
        d.soft('dark',(0,0,-94),(105,53,780),18)
        # Match the inward slope of the side glass. The top must clear
        # the narrow roof rail even when both doors are closed.
        d.frame((-247,s*616,1320),z=[-.032,-s*.356,1])
        d.soft('roof',(0,0,0),(84,37,537),15)
        d.frame()
        d.guide((-249,s*589,1335),s,-.035,slider=True)
        track=d.band([(-251,s*590,1370),(-249,s*578,1309),(-243,s*614,1125),
                      (-240,s*641,887),(-236,s*647,620),(-222,s*650,419)])
        d.latch(track(432),[-.04,0,1],-s)
        d.pin('resin',(-222,s*635,425),(-222,s*690,425),24)
        d.pin('satin',(-222,s*633,425),(-222,s*640,425),8,6)
    d.start('CRV_SeatBelt_Interior_Seatbel')
    for s in (-1,1):
        # The rear belts cross the outer edge of the back cushion and
        # disappear into the trim behind the rear doors.
        d.frame((-1164,s*651,1121),x=Z,z=[1,0,.24])

        d.soft('dark',(-215,0,-3),(359,92,58),23)
        d.frame()
        d.frame((-1175,s*620,1297),z=[.064,-s*.332,1])
        d.soft('roof',(0,0,0),(92,45,582),17)
        d.frame()
        d.soft('roof',(-1177,s*590,1262),(80,105,127),23)
        d.guide((-1140,566*s,1271),1,-.12,axis=Y)
        track=d.band([(-1155,s*567,1281),(-1129,s*566,1240),(-1104,s*553,1130),
                      (-1054,s*551,1073),(-1023,s*555,962),(-953,s*565,742),(-924,s*591,596),
                      (-952,s*623,533)],axis=Y)
        d.latch(track(500),[-.28,-s*.1,1],-1,axis=Y)
        d.pin('resin',(-952,615*s,533),(-952,633*s,533),24)
        d.pin('satin',(-952,631*s,533),(-952,636*s,533),9,6)
    d.start('CRV_SeatBelt_Interior_Buckle_')
    for s in (-1,1):
        d.receiver((-893,s*191,618),(-990,192*s,472),.59)
        d.receiver((-896,s*137,602),(-981,135*s,463),.61,extra=(s==-1))
    # Centre shoulder belt is detached and parked in the right headliner.
    d.start('CRV_SeatBelt_RearCenter_Roof')
    d.soft('roof',(-1611,-430,1561),(182,175,84),38,.48)
    d.soft('pad',(-1598,-422,1519),(33,73,9),4)
    d.band([(-1598,-422,1528),(-1599,-422,1512),(-1590,-422,1475)],axis=Y)
    d.latch((-1592,-422,1484),[-.25,0,1],-1,axis=Y,small=True)
    d.start('CRV_Int_Headliner_Handles')
    for s in (-1,1):
        for x in [-756,25]:
            if x>0 and s==1:continue
            for k in (-1,1):
                d.soft('roof',(x+k*86,s*541,1568),(52,59,41),15)
            d.bind('roof',[(x-86,s*542,1564),(x-80,s*524,1530),(x-63,s*508,1523),
                           (x+63,s*508,1523),(x+80,s*524,1530),(x+86,s*542,1564)],10)
    for x in (-1510,-536):
        d.soft('roof',(x,0,1579),(91,152,15),6)
        d.soft('satin',(x+8,0,1571),(57,119,5),2)
        d.box('dark',(x-31,0,1570),(12,26,6),2)


def crv_tray(d):
    # Two linked stepped wells, a shallow side pocket and rear stowage pad.
    d.start('CRV_CenterTray_Interior_Black_D')
    d.soft('dark',(78,0,596),(421,220,23),9,.19)
    d.box('dark',(78,100,543),(339,21,129),9)
    for x in (-63,208):
        d.pin('resin',(x-28,100,592),(x+28,100,592),16)
        d.box('dark',(x,113,509),(62,65,41),9)
    outline=rounded(426,226,28,10)+[78,0]
    def wall(loop,z,scale=1):
        xy=(loop-loop.mean(0))*scale+loop.mean(0)
        return np.c_[xy,np.full(len(loop),z)]
    d.loft('dark',[wall(outline,h,f) for h,f in [(589,.946),(594,.984),(601,1),(640,1),(645,.989),(648,.964)]])
    wells=[]
    for x in (106,208):
        angle=sides(48)
        wells.append(np.stack([x+47*np.cos(angle),-36+47*np.sin(angle)],axis=1))
    pockets=[rounded(212,63,14)+[157,56],rounded(156,181,20)+[-34,0]]
    d.start('CRV_CenterTray_Interior_Black_T')
    # Constrained triangulation keeps the narrow ledge between each well
    # and the storage pocket. Check that the entire lid is accounted for.
    import mapbox_earcut
    loops=[wall(outline,648,.964)[:,:2],*wells,*pockets]
    points=np.vstack(loops)
    ends=np.cumsum([len(x) for x in loops],dtype=np.uint32)
    faces=mapbox_earcut.triangulate_float64(points,ends).reshape(-1,3)
    def area(a,b):return .5*np.sum(a[...,0]*b[...,1]-a[...,1]*b[...,0])
    sizes=[area(loop,np.roll(loop,-1,axis=0)) for loop in loops]
    a,b,c=points[faces.T]
    assert np.isclose(area(b-a,c-a), sizes[0]-sum(sizes[1:]))
    d.mesh('dark',np.c_[points,np.full(len(points),648)],faces)
    for x in (106,208):
        d.turn('dark',[x,-36,648],Z,[(47,0),(45,-1),(43,-3),(42,-18),(40,-20),(35,-20),
                                   (34,-22),(33,-39),(30,-42)],48)
        d.pin('recess',[x,-36,604],[x,-36,607],32)
    d.start('CRV_CenterTray_Interior_Black_V')
    for loop,h in zip(pockets,[623,638]):
        d.loft('dark',[wall(loop,648),wall(loop,647,.97),wall(loop,644,.96),wall(loop,h+3,.96),wall(loop,h,.94)])
        pts=wall(loop,h,.95)
        d.mesh('binding',[pts.mean(0),*pts],[(0,k+1,(k+1)%len(loop)+1) for k in range(len(loop))])
    d.bind('pad',np.vstack([wall(outline,648,.956),wall(outline,648,.956)[0]]),1.6)


if __name__=='__main__':
    source,dest=map(Path,sys.argv[1:])
    d=Cabin(source)
    if d.crv:
        crv_seats(d)
        crv_belts(d)
        crv_tray(d)
    elif any(n['name'].startswith('MR2_') for n in d.nodes):
        mr2(d)
    else:
        raise ValueError('Expected the CR-V or MR2 model')
    d.write(dest)
