"""Refine Porsche interiors. Inputs are panel-smoothed GLBs before contact shading.
Usage: python3 restraints.py INPUT.glb OUTPUT.glb
   or: python3 restraints.py INPUT_DIR OUTPUT_DIR
Coordinates are full-size mm, +X toward the nose, +Y toward the driver, +Z up.
"""
from pathlib import Path
import hashlib,io,runpy,sys,copy
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from PIL import Image
import DracoPy

# Share the Draco stream packer and parametric mesh primitives with the
# other detail passes. Material names, units and moving groups belong here.
base=runpy.run_path(str(Path(__file__).resolve().parents[1]/'honda-mechanics.py'))
Detail,unit=(base[k] for k in ('Detail','unit'))
X,Y,Z=np.eye(3)
C='Pivot_Interior_Cabin'
FILES={
    'porsche.glb':'3fd561490c5614914a68d69d6089ccf504e7a0f63cf033a48e9b149d2c8f6cac',
    'porsche_911_gt3_992_2.glb':'4e74d4a12d1fb44b156b7d489ff6388c0660eb2eafb5b1c05015086436e3ebd2',
}

# The previous released GLBs are also valid, readily available sources.
# Only this precise revision allows undoing the old contact pass.
PREVIOUS={
    'porsche.glb':'e25efec422b020a999948c5f59b16191d9eab6c72e14c54d8bb72d4f93e33d1d',
    'porsche_911_gt3_992_2.glb':'637ca34163d1777767a2387de5e5fe2bf0e7e8beb1924fb867d9f6b064aabc02',
}

def rounded(w,h,r,n=5):
    # The outline travels anticlockwise in its local section.
    a,b=w*.5,h*.5
    r=min(a*.998,b*.998,r)
    angles=np.linspace(0,np.pi/2,n)[None,:]+np.arange(4)[:,None]*np.pi/2
    arc=np.stack([np.cos(angles),np.sin(angles)],axis=2)
    return (arc*r+np.array([[1,1],[-1,1],[-1,-1],[1,-1]])[:,None,:]*[a-r,b-r]).reshape(-1,2)

def section(o,u,v,w,h,r):
    return np.asarray(o)+rounded(w,h,r)@np.stack([u,v])

def basis(u,v):
    u=unit(np.array(u,float))
    n=unit(np.cross(u,v))
    return u,np.cross(n,u),n

class Cabin(Detail):
    def __init__(self,path):
        super().__init__(path)
        self.scale=np.repeat(18.,3)
        self.lookup={n['name']:i for i,n in enumerate(self.nodes)}
        self.materials={m['name']:i for i,m in enumerate(self.doc['materials'])}
        self.turbo='TSC_SeatBelt_Front_L' in self.lookup
        model='porsche.glb' if self.turbo else 'porsche_911_gt3_992_2.glb'
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if digest==PREVIOUS[model]:
            # bake-contact.py appends one view and accessor for each affected
            # primitive, leaving all earlier views at their original offsets.
            contacts=[p['attributes'].pop('_CONTACT') for m in self.doc['meshes']
                      for p in m['primitives'] if '_CONTACT' in p['attributes']]
            start=min(contacts)
            assert sorted(contacts)==list(range(start,len(self.doc['accessors'])))
            first=self.doc['accessors'][start]['bufferView']
            size=self.doc['bufferViews'][first]['byteOffset']
            del self.doc['accessors'][start:]
            del self.doc['bufferViews'][first:]
            del self.buf[size:]
            self.doc['buffers'][0]['byteLength']=size
        elif digest!=FILES[model]:
            raise ValueError('Expected the pre-contact panel build or the released d3f2288 GLB.')
        self.side=1
        self.tints=dict(black='Cabin_Trim_Dark',shade='Cabin_Rubber',edge='Cabin_Brushed_Aluminum',
                        web='Cabin_Seatbelt_Turbonite',red='Cabin_Red_Accent',seam='Cabin_Stitch_Turbonite',
                        leather='Cabin_Leather_Black',dark='Cabin_Leather_Dark',insert='Cabin_Seat_Insert',
                        steel='Cabin_Knurled_Metal')
        if not self.turbo:
            self.tints.update(black='Cabin_Soft_Touch',shade='Cabin_Recess',edge='Cabin_Satin_Aluminium',
                              web='Racing_Yellow_Webbing',red='Engine_Red_Accent',seam='Cabin_Stitch_BlueGrey',
                              leather='Service_Loom',dark='Service_Boot',steel='Cabin_Satin_Anthracite')
            # Most inherited GT3 interior surfaces have baked vertex colors.
            # Share the same finishes in separate slots for parts without the
            # old baked channels, so the viewport never samples absent colors.
            for key in ('black','shade','edge','steel','seam'):
                old='Mat_'+self.tints[key]
                replica=copy.deepcopy(self.doc['materials'][self.materials[old]])
                self.tints[key]+='_Fittings'
                replica['name']='Mat_'+self.tints[key]
                self.materials[replica['name']]=len(self.doc['materials'])
                self.doc['materials'].append(replica)
            # Keep both ends of each parked belt together when the cabin
            # separates. The fixed outlet and its upholstered pillar insert
            # had been assigned to the body while the guide followed the seat.
            body=self.nodes[self.lookup['Pivot_Body_Assembly']]
            interior=self.nodes[self.lookup[C]]
            for i in list(body['children']):
                n=self.nodes[i]
                if n['name'].startswith('GT3_SeatBelt_'):
                    body['children'].remove(i)
                    interior['children'].append(i)
                    n['translation']=(-np.asarray(interior['translation'])).tolist()
        self.weave()

    def pack(self):
        # The GT3 clutch diaphragm has sparse morph accessors. Keep their
        # exact indices and original binary streams. Turbo has only static
        # vertex attributes, so superseded streams can be compacted there.
        if self.turbo:super().pack()

    def material(self,key):
        return self.materials['Mat_'+self.tints.get(key,key)]

    def weave(self):
        # A small tile with overlapping pairs of warp yarns. The base tint
        # and roughness come from the existing webbing material.
        y,x=np.mgrid[:256,:256]
        warp=.5+.5*np.cos(x*np.pi/4)
        weft=.5+.5*np.cos(y*np.pi/8)
        row=((x//8+y//16)%4)<2
        intensity=233+19*np.where(row,warp,weft)+2*np.sin(np.pi*y/2)*warp
        raw=io.BytesIO()
        Image.fromarray(intensity.astype('uint8')).convert('RGB').save(raw,format='PNG')
        self.doc['images'].append(dict(name='Webbing twill',bufferView=self.blob(raw.getvalue()),mimeType='image/png'))
        self.doc['textures'].append(dict(source=len(self.doc['images'])-1))
        mat=self.doc['materials'][self.material('web')]['pbrMetallicRoughness']
        mat['baseColorTexture']=dict(index=len(self.doc['textures'])-1)

    def geometry(self,name):
        node=self.nodes[self.lookup[name]]
        prim,=self.doc['meshes'][node['mesh']]['primitives']
        ext=prim['extensions']['KHR_draco_mesh_compression']
        view=self.doc['bufferViews'][ext['bufferView']]
        k=view.get('byteOffset',0)
        data=DracoPy.decode(bytes(self.buf[k:k+view['byteLength']]))
        v=data.points[:,[0,2,1]]*[18.,-18.,18.]
        return v,data

    def choose(self,key,new=False):
        self.part(C,key,None if new else key)

    def mesh(self,mat,verts,faces,normals=None,uv=None):
        def rotate(arr):
            return np.ascontiguousarray(np.array(arr,float).reshape(-1,3)[:,[0,2,1]]*[1,1,-self.side])
        f=np.asarray(faces,np.uint32).reshape(-1,3)
        if self.side<0:f=f[:,::-1]
        super().mesh(mat,rotate(verts),f,None if normals is None else rotate(normals),uv)

    def end(self,mat,ring,sign):
        v=np.asarray(ring)
        self.mesh(mat,[v.mean(0),*v],[(0,j+1,(j+sign)%len(v)+1) for j in range(len(v))])

    def solid(self,mat,rings):
        self.loft(mat,rings)
        self.end(mat,rings[0],-1)
        self.end(mat,rings[-1],1)

    def pad(self,mat,c,u,v,profile):
        # Axial position followed by width, height and corner radius.
        u,v,n=basis(u,v)
        self.solid(mat,[section(c+n*t,u,v,w,h,r) for t,w,h,r in profile])

    def ring(self,mat,c,u,v,w,h,r,iw,ih,ir,depth,bevel,offset=(0,0)):
        # True through-opening with a rolled lip. Extruded along u × v.
        u,v,n=basis(u,v)
        k=bevel
        inner=c+u*offset[0]+v*offset[1]
        rings=[section(o+n*z,u,v,a,b,rr) for o,a,b,rr,z in [
            (c,w-2*k,h-2*k,r-k,0),(c,w,h,r,k),(c,w,h,r,depth-k),
            (c,w-2*k,h-2*k,r-k,depth),(inner,iw+2*k,ih+2*k,ir+k,depth),
            (inner,iw,ih,ir,depth-k),(inner,iw,ih,ir,k),(inner,iw+2*k,ih+2*k,ir+k,0)]]
        self.loft(mat,[*rings,rings[0]])

    def ribbon(self,knots,width=47):
        # Stations include a local across-belt direction. Orthogonalize
        # against the tangent so the band stays full width on the turn.
        knots=np.array(knots,float)
        distances=np.r_[0,np.cumsum(np.linalg.norm(np.diff(knots[:,:3],axis=0),axis=1))]
        curve=CubicSpline(distances,knots[:,:3],bc_type='natural')
        rotation=PchipInterpolator(distances,knots[:,3:])
        def frame(q):
            t=unit(curve(q,1))
            face=unit(np.cross(t,rotation(q)))
            return curve(q),np.cross(face,t),face,t
        steps=np.unique(np.r_[distances,np.linspace(0,distances[-1],153)])
        points,w,n,t=frame(steps)
        half=width*.5
        profile=[(-half,0),(-half+.34,.55),(-half+1.1,.78),(-half+2,.66),
                 (-half+2.55,.88),(-half+3,.70),(-9,.83),(0,.86)]
        profile+= [(-x,y) for x,y in reversed(profile[:-1])]
        profile+= [(half-.55,-.58),(half-2,-.68),(0,-.8),(-half+2,-.68),(-half+.55,-.58)]
        band=np.array(profile[::-1])
        rings=points[:,None,:]+band[:,0,None]*w[:,None,:]+band[:,1,None]*n[:,None,:]
        i=np.arange(len(points)*len(band)).reshape(len(points),-1)
        j=np.roll(i,-1,axis=1)
        f=np.vstack([np.stack((i[:-1],j[:-1],j[1:]),axis=2),np.stack((i[:-1],j[1:],i[1:]),axis=2)])
        uv=np.stack(np.meshgrid(band[:,0]/24,steps/24),axis=-1).reshape(-1,2)
        self.mesh('web',rings,f,uv=uv)
        # Both ends terminate inside a concealed fitting.
        return lambda z: frame(np.interp(z,points[::-1,2],steps[::-1]))

    def latch(self,names,frame,z):
        c,w,n,t=frame(z)
        self.choose(names[0])
        self.ring('black',c-t*6,w,n,62,18,6,50,5.5,2.4,13,1.3)
        self.ring('dark',c-t*3,w,n,62.6,18.4,6,60,16,5.2,1.2,.23)
        self.pad('black',c+n*6.2+t*7,w,-t,[(-1,34,8,2),(1,34,8,2),(2.3,29,6,2)])
        # Low stop and the two tabs sit on the same broad face as the blade.
        for k in (-19,19):
            p=c+w*k+t*10
            self.pin('dark',p-n*1.6,p+n*1.9,3.8,14)
            self.pin('black',p+n*1.9,p+n*2.7,2.9,14)
        self.choose(names[1])
        self.ring('edge',c+t*19+n*4,w,-t,22,30,3.3,11.3,14,1.9,2.75,.44,(0,-1.7))
        self.pad('edge',c+t*7+n*4.4,w,-t,[(-.5,23,5,1.2),(1.6,23,5,1.2)])

    def socket(self,keys,top,axis,basepoint):
        c=np.array(top,float)
        axis=unit(axis)
        u=unit(np.cross(Y,axis))
        v=np.cross(axis,u)
        b=np.array(basepoint,float)
        if len(keys)==4:self.choose(keys[2])
        else:self.choose(keys[0])
        # Reinforced seat-mounted stalk, concertina sleeve and pivot.
        self.solid('black',[section(b,u,v,23,14,4),section(b+axis*16,u,v,23,14,4),
                            section(c-axis*59,u,v,25,15,4),section(c-axis*41,u,v,25,17,5)])
        for k in range(6):
            q=c-axis*(57+k*4)
            self.pad('dark',q,u,v,[(-1.5,26,17,4),(0,28,19,4),(1.5,26,17,4)])
        self.pin('steel',b-v*10,b+v*10,12,24)
        self.pin('edge',b-v*12,b-v*10,7,6)
        if len(keys)==4:self.choose(keys[0])
        # Lower housing, molded joint and rounded upper shell around the slot.
        self.pad('black',c,u,v,[(-61,26,19,5),(-55,36,26,7),(-45,46,31,7),
                          (-19,48,32,7),(-15,47,32,7),(-14,45,31,7)])
        self.pad('dark',c,u,v,[(-18,48.2,32.2,7),(-16,48.5,32.5,7)])
        self.ring('black',c-16*axis,u,v,47.5,32.5,7,6.8,24,2.1,16,1.4,(-10,0))
        if len(keys)==4:self.choose(keys[3])
        self.pad('shade',c-10*u,u,v,[(-15,9,25,3),(-10,9,25,3)])
        for sign in (-1,1):
            p=c-10*u+sign*3.2*u
            self.pad('steel',p,u,v,[(-8,.9,19,.4),(-2,.9,19,.4)])
        self.choose(keys[1])
        self.pad('red',c+7.8*u,u,v,[(-1,20,25,3),(.8,20,25,3),(2.4,19,24,2.7),
                                     (2.9,17,22,2.4)])
        for i in range(-1,2):
            p=c+u*(11+i*2.5)+axis*2.86
            self.pin('red',p-v*7.4,p+v*7.4,.49,7)

def lower_mount(d,base,w):
    n=unit(np.cross(-Z,w))
    p=np.asarray(base)
    d.pad('black',p,w,n,[(-16,55,17,5),(-1,58,18,6),(15,56,22,6),(24,49,21,5)])
    # A pressed foot joins the lower pivot to the sill behind the seat.
    d.pad('black',p,w,-n,[(205-p[2],65,41,9),(215-p[2],61,30,7),
                         (-19,54,18,6),(-9,47,17,5)])
    d.pin('steel',p-n*11,p+n*13,12,24)
    d.pin('edge',p+n*12,p+n*15,8,6)
    d.pin('shade',p+n*14,p+n*15.3,4,6)

def gt3(d,side):
    def name(prefix):
        return next(n for n in d.lookup if n.startswith('GT3_SeatBelt_'+prefix+'_'+side+'_'))
    d.choose(name('PillarOutlet'))
    # The opening runs up the sloping pillar. Full belt width appears
    # after the ribbon has rounded the lower lip.
    c=np.array([-552.,557.,1056.])
    inward=unit([0.,-1.,-.57])
    along=unit(X*.32+unit([0.,-.57,1.])*.948)
    cross=unit(np.cross(along,inward))
    d.ring('black',c-8*inward,cross,along,85,110,19,17,65,7,14,2)
    d.ring('dark',c+5.9*inward,cross,along,36,81,12,17,63,7,2,.56)
    d.choose(name('OutletRecess'))
    d.pad('shade',c,cross,along,[(-10,30,74,8),(-7,30,74,8)])
    d.choose(name('Webbing'))
    path=[[-552,562,1059,-.32,.47,-.82],[-552,548,1051,-.32,.47,-.82],
          [-551,531,1034,-.33,.68,-.68],[-549,519,1004,-.4,.85,-.37],
          [-545,508,951,-.4,.91,-.16],[-541,502,897,-.4,.916,0]]
    path += [[x,y,z,-.4,.916,0] for x,y,z in [
        (-529,511,859),(-495,527,819),(-466,531,785),(-445,533,747),
        (-428,536,701),(-403,539,650),(-386,542,596),(-371,547,538),
        (-360,551,486),(-353,574,445),(-338,599,383),(-336,613,327),
        (-344,619,281),(-349,620,249)]]
    frame=d.ribbon(path)
    d.latch([name('LatchCarrier'),name('LatchPlate')],frame,645)
    d.choose(name('LowerAnchor'))
    lower_mount(d,[-349.,620.,252.],unit([-.4,.916,0]))
    d.choose(name('ShoulderKeeper'))
    q,w,n,t=frame(854)
    d.ring('leather',q-10*t-6*n,w,n,62,24,7,52,10,4,20,1.45,(0,5))
    d.pad('leather',q-14*n,w,-t,[(-22,43,32,8),(-7,54,24,6),(3,50,21,6)])
    for k in (-6,6):
        for j in np.arange(-21,22,5):
            p=q+6*n+w*j+t*k
            d.pin('seam',p-w*1.6,p+w*1.6,.41,6)
    d.socket([name(a) for a in ('Buckle','Release','BuckleStalk','BuckleMouth')],
             [-290.,145.,455.],[.255,.02,1.],[-330.,144.,284.])

    # The removable head pad bridges two sculpted wings over the open slot.
    # Fit the release tab, two screws and center bracket into this void.
    d.choose('GT3_Seat_CFRP_Shell_PadBridge_'+side,True)
    p=np.array([-589.,345.,871.])
    d.pad('steel',p,Y,Z,[(-43,126,31,9),(-18,137,36,10),(0,128,29,6),
                         (3,116,24,5)])
    d.pad('black',p-Z*16,Y,Z,[(-37,83,27,6),(-16,87,25,5),(-6,82,20,4)])
    for j in (-1,1):
        q=p+Y*28*j-Z*20-6*X
        d.pin('steel',q-X,q+X*3,5.4)
        d.pin('edge',q+X*3,q+X*3.4,4.2)
        d.pin('shade',q+X*3.3,q+X*4,2.7,6)
    d.pad('leather',p+Z*10,Y,Z,[(2,48,30,7),(9,45,29,6),(13,42,27,6)])
    for j in (-1,1):
        for k in range(5):
            q=p+Y*18*j+Z*(1+4*k)+X*13.2
            d.pin('seam',q,q+Z*2.7,.46,6)
    # Low relief in the bridge directly under the release tab.
    strokes={
        'P':['00 04 74 72 02'], 'O':['00 04 74 70 00'],
        'R':['00 04 74 72 02','52 70'], 'S':['74 04 02 72 70 00'],
        'C':['74 04 00 70'], 'H':['00 04','02 72','70 74'],
        'E':['74 04 00 70','02 62']}
    for i,letter in enumerate('PORSCHE'):
        for poly in strokes[letter]:
            pts=[p+3.16*X+d.side*(i*9+int(y)-30.5)*Y+(int(z)-9)*Z
                 for y,z in poly.split()]
            for a,b in zip(pts,pts[1:]):
                d.pin('dark',a,b,.36,7)
    # Lift arrow on the leather release tab.
    d.pad('red',p+10*Z,Y,Z,[(13,6,9,1),(13.7,6,9,1)])
    a=p+14*X+Z*12
    d.mesh('red',[a-8*Y,a+8*Y,a+Z*7],[(0,1,2)])
    # Arched seam around the removable headrest insert.
    q=[]
    for j in (-1,1):
        points=[(-588,92,974),(-592,89,1017),(-599,80,1043),
                (-602,70,1051),(-607,59,1059),(-611,42,1065),(-614,18,1069)]
        q.extend([np.array([x,345+j*y,z]) for x,y,z in (points if j<0 else points[::-1])])
    d.hose(q,1.02,'leather',count=7)
    # Embroidered circuit outline follows the stock thread color.
    def padfront(y,z):
        x=np.interp(z,[917,998,1037],[-576,-585,-591])
        return np.array([x-14.8*(abs(y)/106)**4+.95,345+y,z])
    pts=[(-25,989),(-39,990),(-50,986),(-57,984),(-47,982),(-50,976),
         (-42,971),(-28,969),(-17,965),(-24,961),(-5,954),(7,949),
         (16,947),(29,946),(42,940),(54,941),(54,946),(40,953),
         (21,959),(6,965),(-5,965),(-3,960),(9,955),(14,954)]
    d.hose([padfront(y,z) for y,z in pts],.98,'seam',count=7)
    # A woven pull loop behind the outboard side of the folding bucket.
    d.solid('black',[section(np.array([x,y,z]),X,Z,3,14,1.25)
                     for x,y,z in [(-634,457,930),(-629,478,940),
                                   (-621,492,946),(-612,488,943),(-598,458,929)]])

def gt3_lettering(d):
    # Reuse the embedded lettering outlines and thread finish, correcting
    # the tiny embroidery at the center of the existing pad.
    name='GT3_Seat_CFRP_Shell_Cabin_Stitch_Blu'
    d.side=1
    v,data=d.geometry(name)
    x,y,z=v.T
    keep=(abs(abs(y)-345)<68)&(z>963)&(z<985)
    assert keep.sum()>40
    y[keep]=np.sign(y[keep])*(345+(abs(y[keep])-345)*2.12)
    z[keep]=976+(z[keep]-976)*1.33
    x[keep]=-576.0-(z[keep]-917)*9/81-14.8*((abs(y[keep])-345)/106)**4+1.55+(x[keep]+580.3)
    d.choose(name)
    d.mesh('seam',v,data.faces,data.normals[:,[0,2,1]]*[1,-1,1])

def turbo(d,side):
    # Place the front outlet in the shoulder-high quarter-panel trim.
    c=np.array([-529.,622.,851.])
    u=unit(X-Z*.12)
    v=unit(np.cross(-Y,u))
    d.choose('TSC_Trim_BeltBezel_'+side)
    d.pad('leather',c,u,v,[(-62,149,74,22),(-23,144,68,22),(-8,137,62,19),(-5,129,54,17)])
    d.choose('TSC_Trim_BeltGuide_'+side)
    d.ring('black',c+Y*8,u,v,123,48,17,86,17,8,16,2)
    d.ring('shade',c-Y*7.9,u,v,99,29,13,87,16,7,2,.5)
    d.pad('shade',c,u,v,[(-6.5,91,20,8),(-5,91,20,8)])
    d.choose('TSC_SeatBelt_Front_'+side)
    front=d.ribbon([[-532,635,853,1,0,-.12],[-531,620,851,1,0,-.12],
          [-527,605,847,1,.04,-.11],[-518,598,829,.99,.06,0],
          [-512,603,808,.99,.14,0],[-505,621,768,.95,.32,0],
          [-492,638,693,.9,.42,0],[-479,648,612,.91,.41,0],
          [-479,650,565,.94,.33,0],[-477,639,516,.95,.31,0],
          [-452,626,467,.95,.31,0],[-404,618,405,.94,.35,0],
          [-343,615,338,.97,.22,0],[-316,648,271,1,0,0]])
    d.latch(['TSC_SeatBelt_TongueGrip_Front_'+side,'TSC_SeatBelt_Tongue_Front_'+side],front,629)
    d.choose('TSC_SeatBelt_LowerAnchor_Front_'+side,True)
    lower_mount(d,[-316.,648.,275.],X)
    # The small tab at the shoulder belongs to the folding front backrest.
    d.choose('TSC_Seat_Front_BeltLoop_'+side)
    d.pad('black',np.array([-429,558,850.]),Y,Z,[(-15,33,24,5),(11,28,21,5)])
    d.hose([(-438,554,854),(-442,572,866),(-451,571,874),(-451,552,865)],3.3,'leather')
    d.socket(['TSC_CenterConsole_BuckleBody_F'+side,'TSC_CenterConsole_BuckleRed_F'+side],
             [-125.,147.,490.],[.32,.02,1.],[-185.,141.,310.])

    # Rear webbing turns over the seatback and follows the outer bolster.
    c=np.array([-989.,478.,963.])
    d.choose('TSC_SeatBelt_UpperGuide_Rear_'+side,True)
    d.ring('black',c-9*Z,Y,-X,83,29,9,63,11,4,14,1.6)
    d.pad('shade',c,Y,-X,[(-15,67,15,5),(-8,67,15,5)])
    d.choose('TSC_SeatBelt_Rear_'+side)
    rear=d.ribbon([[-989,478,953,0,1,0],[-989,478,969,0,1,0],[-979,479,974,0,1,0],
           [-964,481,970,0,1,0],[-946,485,953,.04,1,0],[-930,490,923,.07,1,0],
           [-905,498,866,.12,.99,0],[-856,511,766,.21,.98,0],
           [-803,522,664,.35,.94,0],[-771,529,605,.38,.925,0],
           [-728,536,538,.41,.9,0],[-708,540,514,.45,.89,0],[-707,540,490,.45,.89,0]])
    d.latch(['TSC_SeatBelt_TongueGrip_Rear_'+side,'TSC_SeatBelt_Tongue_Rear_'+side],rear,605)
    d.choose('TSC_SeatBelt_LowerAnchor_Rear_'+side,True)
    d.ring('black',np.array([-708.,540.,499.]),unit(-Y-.46*X),unit(X-.46*Y),66,29,6,51,14,4,15,1.4)
    d.socket(['TSC_CenterConsole_BuckleBody_R'+side,'TSC_CenterConsole_BuckleRed_R'+side],
             [-508.,167.,603.],[.39,.14,1.],[-562.,141.,477.])

def smooth(t):
    t=np.clip(t,0.,1.)
    return t*t*(3-2*t)

def quilt(d,point,amount,first,last,left,right,ribs,keys,pitch):
    # Padded panel with a perforated face. Additional stations on
    # either side of the recess keep the grooves round under grazing light.
    ys=np.linspace(left,right,29)
    ts=np.unique(np.r_[np.linspace(first,last,41),
                      np.ravel(np.array(ribs)[:,None]+[-8,-5,-3,-1,0,1,3,5,8])])
    def surface(t,y):
        edge=min((y-left)/9,(right-y)/9,(t-first)/12,(last-t)/12)
        seam=min(abs(t-k) for k in ribs)
        extra=amount-4*(1-smooth(edge))-2.8*np.exp(-(seam/4.7)**2)
        return point(t,y,extra)
    a=np.stack([[surface(t,y) for y in ys] for t in ts])
    i=np.arange(len(ts)*len(ys)).reshape(len(ts),-1)
    p,q,r,s=i[:-1,:-1],i[:-1,1:],i[1:,1:],i[1:,:-1]
    uv=np.stack(np.meshgrid((ys-left)/pitch,(ts-first)/pitch),axis=-1).reshape(-1,2)
    d.mesh('insert',a,np.concatenate([np.stack(k,axis=2) for k in [(p,q,r),(r,s,p)]]),uv=uv)
    for k,key in zip(ribs,keys):
        d.choose(key)
        paths=[]
        for y in np.linspace(left+4,right-4,38):
            paths.append([surface(k+v,y) for v in [-1.4,0,1.4]])
        h=np.arange(len(paths)*3).reshape(-1,3)
        p,q,r,s=h[:-1,:-1],h[:-1,1:],h[1:,1:],h[1:,:-1]
        d.mesh('dark',np.array(paths)+X*.28,np.concatenate([np.stack(k,axis=2) for k in [(p,s,r),(r,q,p)]]))

def speaker(d,side):
    # The convertible rear speakers sit in angled upholstered pods. Sink
    # the perforated grille into the bezel with its pull recess at the top.
    c=np.array([-657.,628.,575.])
    u,v,n=basis(X,Z+1.02*Y)
    d.choose('TSC_Trim_RearSpeakerPod_'+side)
    rings=[section(c+n*t+v*off,u,v,a,b,r) for t,off,a,b,r in [
        (-107,4,258,198,44),(-91,9,254,197,46),(-53,9,248,188,48),
        (-21,3,242,179,45),(-8,1,229,157,39),(-3,0,208,139,32)]]
    d.solid('leather',rings)
    d.choose('TSC_Trim_RearSpeakerFrame_'+side)
    d.ring('black',c-6*n,u,v,201,128,26,178,107,19,10,1.8)
    d.pad('black',c+43*v,u,v,[(1,88,24,10),(4,84,20,9),(5,76,15,7)])
    d.pad('shade',c+43*v,u,v,[(5,68,11,5),(5.5,65,10,5)])
    d.choose('TSC_Trim_RearSpeakerMesh_'+side)
    d.pad('Cabin_Speaker_Mesh',c,u,v,[(-6,185,119,19),(1,183,117,18)])
    # Staggered rows of shallow, dark perforations over the mesh panel.
    p=[]
    for j in range(-14,15):
        for i in range(-25,26):
            x=(i+.5*(j%2))*3.35
            y=j*3.3
            if (max(abs(x)-65,0)**2+max(abs(y)-28,0)**2>21**2 or
               (y>29 and abs(x)<44)):continue
            p.append(c+n*1.08+u*x+v*y)
    arc=np.linspace(0,np.pi*2,7)[:-1]
    disks=np.asarray(p)[:,None,:]+1.07*(np.cos(arc)[:,None]*u+np.sin(arc)[:,None]*v)
    f=np.array([[0,1,2],[0,2,3],[0,3,4],[0,4,5]])[None,:,:]+np.arange(len(p))[:,None,None]*6
    d.mesh('shade',disks,f)

def rear_seat(d,side):
    # The location of the inverter and the center tunnel constrain the
    # inner seat edge. Blend the transition into the outboard seating well.
    inner=PchipInterpolator([485,554,636,735,843,948,970],
                             [-509,-543,-627,-729,-846,-964,-994])
    outer=PchipInterpolator([485,538,590,700,780,844,907,942,963,970],
                             [-752,-773,-810,-858,-891,-918,-945,-961,-981,-995])
    def back(z,y,dx=0):
        k=smooth((y-124)/262)
        cheek=15*smooth((y-477)/72)+8*(1-smooth((y-115)/78))
        cheek*=1-.65*smooth((z-785)/132)
        x=outer(z)*k+inner(z)*(1-k)+cheek+dx
        return np.array([x,y,z])
    d.choose('TSC_Seat_Rear_Back_'+side)
    rings=[]
    for z in np.linspace(484,970,46):
        w=560-34*smooth((z-780)/191)
        l=106-13*smooth((z-635)/304)
        ring=[back(z,y) for y in np.linspace(l,w,34)]
        ring.extend([back(z,w+9,-4),back(z,w+16,-13),back(z,w+17,-34),
                     back(z,w+7,-47)])
        ring.extend(back(z,y,-52) for y in np.linspace(w,l,34))
        ring.extend([back(z,l-7,-47),back(z,l-10,-33),back(z,l-10,-17),
                     back(z,l-7,-5)])
        rings.append(ring)
    d.solid('leather',rings)
    d.choose('TSC_Seat_Rear_BackInsert_'+side)
    quilt(d,back,8,537,936,161,493,[602,666,730,794,858],
          ['TSC_Seat_Rear_Rib_'+side+'_'+str(i+1) for i in range(5)],280.)
    d.choose('TSC_Seat_Rear_Edge_'+side,True)
    # Piping follows the edge of the actual perforated insert.
    for y in [161,493]:
        path=[back(z,y,4.7) for z in np.linspace(539,932,17)]
        d.hose(path,1.45,'dark',count=7)
    for z in range(548,932,7):
        a,b=[back(q,151,1.05) for q in (z,z+4)]
        d.pin('seam',a,b,.62,6)

    # Replace the crooked string-like strips across the cushion with
    # low welt seams seated in compressions in the leather itself.
    def seat(x,y):
        k=smooth((y-119)/247)
        z=578-84*k+19*((y-411)/193)**2*k
        z+=18*smooth((x+788)/347)-12*smooth((x+390)/50)
        z+=7*smooth((y-526)/50)
        z-=3.8*np.exp(-((x-round((x+715)/115)*115+715)/5.7)**2)
        return np.array([x,y,z])
    d.choose('TSC_Seat_Rear_Cushion_'+side)
    seams=[-715,-600,-485]
    steps=np.unique(np.r_[np.linspace(-805,-337,42),np.ravel(np.array(seams)[:,None]+[-9,-5,-2,0,2,5,9])])
    rings=[]
    for x in steps:
        q=[seat(x,y) for y in np.linspace(102,587,34)]
        q.extend([q[-1]+Y*12-Z*6,q[-1]+Y*16-Z*18,q[-1]+Y*14-Z*56])
        q.extend([seat(x,y)-Z*64 for y in np.linspace(587,102,34)])
        q.extend([q[0]-Y*9-Z*59,q[0]-Y*13-Z*18,q[0]-Y*9-Z*4])
        rings.append(q[::-1])
    d.solid('leather',rings)
    for i,x in enumerate(seams):
        d.choose('TSC_Seat_Rear_CushionRib_'+side+'_'+str(i+1))
        d.hose([seat(x,y)+Z*.35 for y in np.linspace(167 if i else 300,541 if i else 512,23)],1.2,'dark',count=7)

def front_seat(d,side):
    # The original bolsters ended above the seat base. Fit the leather
    # return and hinge surround into the gap where both moldings meet.
    d.choose('TSC_Seat_Front_Hinge_'+side,True)
    c=np.array([-248.,365.,344.])
    d.pad('leather',c,X,Z,[(-222,78,68,31),(-199,95,84,36),(-127,104,75,35),
                          (118,105,78,36),(204,104,85,34),(224,92,86,32)])
    d.pad('black',np.array([-246,568,353.]),X,Z,[(-23,104,121,29),(10,95,100,31)])
    for material,r,h in [('dark',36,4),('steel',30,7),('black',28,9)]:
        d.pin(material,c-X*14+Y*223,c-X*14+Y*(223+h),r,32)

    # The shoulders were too wide for the quarter panel outlets. Taper
    # the shell and front hide together, retaining the existing UVs.
    for piece,material in [('Leather','leather'),('Shell','Cabin_Seatback_Shell'),('Stitch','seam')]:
        tag='TSC_Seat_Front_Back'+piece+'_'+side
        v,component=d.geometry(tag)
        v[:,1]*=d.side
        y,z=v[:,1:].T
        y-=36*smooth((y-450)/145)*smooth((z-462)/311)*smooth((981-z)/121)
        normals=component.normals[:,[0,2,1]]*[1,-d.side,1]
        d.choose(tag)
        f=component.faces if d.side==1 else component.faces[:,::-1]
        d.mesh(material,v,f,normals,component.tex_coord.astype(float))

    # Refit the perforated inserts, bringing them clear of the leather
    # surface. Interpolate the molded recesses to place each welt.
    for kind in ('back','base'):
        back=kind=='back'
        tag=('TSC_Seat_Front_BackInsert_' if back else 'TSC_Seat_Cushion_Insert_F')+side
        vertices,component=d.geometry(tag)
        vertices[:,1]*=d.side
        from scipy.interpolate import LinearNDInterpolator
        along=0 if back else 2
        # Tension the cushion against the surrounding leather and add a subtle
        # crown between transverse seams. Upsample the stock UV grid so the
        # insert still uses the original material registration.
        uv=component.tex_coord
        if uv is None:raise ValueError('Missing seat insert coordinates')
        interp=LinearNDInterpolator(uv,vertices)
        r=np.linspace(uv[:,0].min(),uv[:,0].max(),39)
        s=np.linspace(uv[:,1].min(),uv[:,1].max(),67 if back else 44)
        U=np.stack(np.meshgrid(r,s),axis=-1)
        p=interp(U)
        if not np.isfinite(p).all():raise ValueError('Unexpected cut-out in insert')
        ridges=[474,552,630,708,786] if back else [-103,7,117]
        # Follow the same physical seam stations in every longitudinal
        # row. This avoids intermittent contact shadows from coarse UVs.
        axis=2 if back else 0
        h=p[...,axis]
        stations=np.ravel(np.array(ridges)[:,None]+[-11,-7,-4,-1.3,0,1.3,4,7,11])
        axis_points=np.r_[np.linspace(h[:,0].max()+10,h[:,-1].min()-10,45),stations]
        delta=np.min(abs(axis_points[:,None]-ridges),axis=-1)
        axis_points=np.unique(np.r_[axis_points[delta>15],stations])
        U=np.stack([np.column_stack((np.interp(np.r_[z[0],axis_points,z[-1]],z,r),
                                     np.repeat(t,len(axis_points)+2))) for z,t in zip(h,s)])
        r=U[0,:,0]
        p=interp(U)
        h=p[...,axis]
        ds=np.min(abs(h[...,None]-ridges),axis=-1)
        margin=np.minimum.reduce([np.abs(U[...,0]-r[0])/(r[-1]-r[0]),np.abs(U[...,0]-r[-1])/(r[-1]-r[0]),
                                  np.abs(U[...,1]-s[0])/(s[-1]-s[0]),np.abs(U[...,1]-s[-1])/(s[-1]-s[0])])
        p[...,along]+=smooth(margin/.12)*(10 if back else 5.3)-2.5*np.exp(-(ds/5)**2)
        idx=np.arange(len(r)*len(s)).reshape(len(s),len(r))
        a,b,c,e=idx[:-1,:-1],idx[:-1,1:],idx[1:,1:],idx[1:,:-1]
        f=np.concatenate([np.stack(t,axis=2) for t in [(a,b,c),(c,e,a)]]).reshape(-1,3)
        q=p.reshape(-1,3)
        direction=np.mean(np.cross(q[f[:,1]]-q[f[:,0]],q[f[:,2]]-q[f[:,0]]),axis=0)[along]
        if direction<0:f=f[:,::-1]
        d.choose(tag)
        d.mesh('insert',p,f,uv=U.reshape(-1,2))
        for i,k in enumerate(ridges):
            name=('TSC_Seat_Front_Rib_'+side if back else 'TSC_Seat_Cushion_Rib_F'+side)+'_'+str(i+1)
            d.choose(name)
            col=np.searchsorted(axis_points,k)+1
            cloth=p[1:-1,col-1:col+2].copy()
            cloth[...,along]+=.26
            idx=np.arange(len(cloth)*3).reshape(len(cloth),3)
            a,b,c,e=idx[:-1,:-1],idx[:-1,1:],idx[1:,1:],idx[1:,:-1]
            f=np.concatenate([np.stack(t,axis=2) for t in [(a,b,c),(c,e,a)]]).reshape(-1,3)
            d.mesh('dark',cloth,f[:,::-1] if direction<0 else f)

def rear_tub(d):
    # The broad carpet molding emerged through both front belts just
    # below the armrests. Tuck it back into the outer cushion returns.
    d.side=1
    tag='TSC_Trim_Rear_Seat_Tub'
    v,data=d.geometry(tag)
    x,y,z=v.T
    y-=np.sign(y)*147*smooth((abs(y)-380)/356)*smooth((x+830)/295)
    d.choose(tag)
    d.mesh('Cabin_Carpet',v,data.faces,data.normals[:,[0,2,1]]*[1,-1,1],data.tex_coord.astype(float))

def build(src,dst):
    d=Cabin(src)
    for side in ('L','R'):
        d.side=1 if side=='L' else -1
        if d.turbo:
            turbo(d,side)
            speaker(d,side)
            rear_seat(d,side)
            front_seat(d,side)
        else: gt3(d,side)
    if d.turbo: rear_tub(d)
    else: gt3_lettering(d)
    d.write(dst)
    print(dst.name,len(d.replace),'replaced meshes',hashlib.sha256(dst.read_bytes()).hexdigest())

if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit(__doc__)
    source,dest=map(Path,sys.argv[1:])
    if source.resolve()==dest.resolve():raise ValueError('Use a separate output path.')
    if source.is_file():
        build(source,dest)
    else:
        for file in FILES:
            build(source/file,dest/file)
