"""Refine the US 2000 GS-R. Run after openings.py and before contact baking."""
import io, runpy, sys
from PIL import Image
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial import Delaunay,cKDTree
from scipy.sparse import csr_matrix
from shapely import vectorized
from shapely.geometry import Polygon
from scipy.spatial.transform import Rotation
lib=runpy.run_path(str(Path(__file__).resolve().with_name('openings.py')))
Openings,unit,X,Y,Z,sides=[lib[k] for k in ('Openings','unit','X','Y','Z','sides')]
A=np.asarray
pi=np.pi

def ease(a,b,x):
    t=np.clip((x-a)/(b-a),0,1)
    return t*t*(3-2*t)

def face_normals(v,f):
    tri=v[f]
    n=np.zeros_like(v)
    for j in range(3):
        q=unit(tri[:,(j+1)%3]-tri[:,j])
        r=unit(tri[:,(j+2)%3]-tri[:,j])
        normal=np.cross(q,r)
        angle=np.arctan2(np.linalg.norm(normal,axis=1),(q*r).sum(1))
        np.add.at(n,f[:,j],unit(normal)*angle[:,None])
    return unit(n)

def circle(r,n=72):
    return r*np.c_[np.cos(sides(n)),np.sin(sides(n))]

def turn(q,a):
    c,s=np.cos(a),np.sin(a)
    return q@A([[c,s],[-s,c]])

def casting():
    # Match the six windows of the photographed GS-R rim. Dimension the
    # polished face, the rounded return and the darker inner barrel separately.
    # This profile stays continuous across the dish and all six spokes.
    section=PchipInterpolator([0,24,46,57,65,75,83,98,130,155,172,181,188,198],
                              [91,89,82,82,84,92,93,91,88,87,86,86,88,91])
    def height(q):
        r=np.linalg.norm(q,axis=1)
        theta=np.arctan2(q[:,1],q[:,0])
        across=r*np.sin((theta%(pi/3))-pi/6)
        return section(r)-.0041*np.minimum(abs(across),34)**2*ease(69,96,r)*ease(185,165,r)
    hole=A([[81,0],[86,-16],[115,-35],[144,-52],[156,-59],[163,-57],
            [171,-39],[175,-18],[176,0],[175,18],[171,39],[163,57],[156,59],[144,53],[115,36],[86,16],[81,0]])
    t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(hole,axis=0),axis=1))]
    outline=CubicSpline(t,hole,bc_type='periodic')(np.linspace(0,t[-1],96,endpoint=False))
    hub=circle(50,4)@A([[np.cos(.18),-np.sin(.18)],[np.sin(.18),np.cos(.18)]])
    holes=[turn(outline,a) for a in sides(6)]+[circle(16.1,48)+b for b in hub]+[circle(22.7)]
    rim=circle(188,220)
    border=np.vstack([rim,*holes])
    grid=np.mgrid[-186:187:3.1,-186:187:3.1].reshape(2,-1).T
    grid=grid[(np.linalg.norm(grid,axis=1)<188)&(cKDTree(border).query(grid)[0]>2.0)]
    def solid(q):
        mask=np.ones(len(q),bool)
        for hole in holes:mask &= ~vectorized.contains(Polygon(hole),q[:,0],q[:,1])
        return mask
    # Clip each opening by its actual perimeter, preserving the inward bow.
    points=np.vstack([border,grid[solid(grid)]])
    f=Delaunay(points).simplices
    f=f[solid(points[f].mean(axis=1))]
    verts=[np.c_[points,height(points)]]
    faces=[f]
    def wall(first,rings):
        for ring in rings:
            b=np.arange(len(first))+sum(len(v) for v in verts)
            verts.append(ring)
            faces.extend([np.c_[first,np.roll(first,-1),b],np.c_[np.roll(first,-1),np.roll(b,-1),b]])
            first=b
    index=len(rim)
    for j,hole in enumerate(holes):
        delta=np.roll(hole,-1,0)-np.roll(hole,1,0)
        normal=unit(np.c_[-delta[:,1],delta[:,0]])
        # Offset at tight corners using a blend of inwards normal and
        # centre direction. The throat of each pocket is narrower.
        normal=unit(normal+unit(hole.mean(0)-hole)*.45)
        steps=[(1.7,.45),(3.4,1.8),(4.5,4.2),(5,8),(5.5,18),(4,30)] if j<6 else [(1,.4),(1.6,1.4),(1.7,5),(1.6,13)]
        wall(np.arange(index,index+len(hole)),[np.c_[hole+normal*w,height(hole)-d] for w,d in steps])
        index+=len(hole)
    wall(np.arange(len(rim))[::-1],[np.c_[circle(radius,len(rim))[::-1],np.full(len(rim),z)]
        for radius,z in [(191,88.6),(195,91.7),(198,92.4),(199,91),(199,88),(196,83),(193,74),(191,63)]])
    v,f=np.vstack(verts),np.vstack(faces)
    n=face_normals(v,f)
    # Keep the specular streaks on the machined face independent of the
    # triangulation between the apertures.
    idx=np.r_[np.arange(len(rim)),np.arange(len(border),len(points))]
    q=points[idx]
    dx,dy=[(height(q+e*.02)-height(q-e*.02))/.04 for e in np.eye(2)]
    n[idx]=unit(np.c_[-dx,-dy,np.ones(len(q))])
    return v,f,n,hub

class Integra(Openings):
    def __init__(self,path):
        super().__init__(path)
        self.mats.update(paint=5,bright=2,lip=25,bore=26,lugs=27,wall=28)
        self.create_material('Cast pocket',(.15,.16,.17),.84,.32)
        self.create_material('Polished edge',(.67,.68,.69),.99,.105)
        self.create_material('Polished step',(.34,.36,.38),.95,.18)
        self.create_material('Wheel balancing mark',(.58,.46,.046),.14,.47)

    def revise(self,i,label):
        # Original export repeats a few mesh names. Use their stable node
        # indices so the viewer retains the original assembly hierarchy.
        self.part(self.parents[i],label)
        self.replace[label]=i

    def wheels(self):
        v,f,n,centers=casting()
        face=self.doc['materials'][25]
        face['pbrMetallicRoughness'].update(metallicFactor=.97,roughnessFactor=.191)
        face['extensions']['KHR_materials_clearcoat'].update(clearcoatFactor=.36,clearcoatRoughnessFactor=.126)
        for i in [78,83,88,93]:
            name=self.parents[i]
            c=self.groups[name][1]*self.scale
            s=np.sign(c[2])
            a=s*Z
            self.revise(i,name+' machined six-spoke alloy')
            self.mesh('lip',c+v*[1,1,s],f if s>0 else f[:,::-1],n*[1,1,s])
            self.turn('Polished edge',c,a,[(186,87.6),(189,89),(192,91),(195,92.2),(197,92.8),(198,92.3)],128)
            self.turn('Cast pocket',c,a,[(183,29),(183,56),(182,62),(181,73),(178,78),(175,79),(174,75),(174,68),(171,62),(170,53),(170,41),(168,35),(168,32)],128)
            self.turn('Polished step',c,a,[(169,53),(171,54),(171,56),(169,59),(167,57)],128)
            self.turn('Polished edge',c,a,[(23,86),(23.8,88.4),(24.5,89.2),(25.5,89.1),(26,88.5)],64)
            self.pin('lip',c+a*85,c+a*93.6,22.4,72)
            self.revise(i+2,name+' recessed fasteners')
            for x,y in centers:
                p=c+x*X+y*Y
                self.turn('bore',p,a,[(14.6,52),(15.3,66),(15.3,78),(14.6,81),(13,81),(12,75),(9,74)],36)
                self.pin('Polished step',p+a*69,p+a*78,10.6,32)
                self.pin('lugs',p+a*77,p+a*87,9.3,6)
                self.turn('Polished edge',p,a,[(8.4,86),(8,87.6),(6.7,88.5),(4.2,89.2),(.2,89.6)],28)
            self.part(name,name+' bead seat and tyre mouldings')
            for radius,z in [(201,89),(207,91),(218,93),(265,96),(273,94)]:
                self.turn('loom' if radius<205 else 'tube',c,a,[(radius-1,z-8),(radius-1,z-.7),(radius,z),(radius+1,z-.7),(radius+1,z-8)],144)
            if i>=83 and i!=88:
                p=c-208*Y+75*X
                self.pin('Wheel balancing mark',p+90*a,p+97*a,4.6,20)

    def lenses(self):
        # Both beams sit just proud of the bumper. The old optical axes
        # pointed towards the fenders and left a deep shelf under each glass.
        # Rotate the glass, barrels, reflector bowls and the cut edges together.
        optics=[]
        self.create_material('Crystal flute',(.52,.56,.63),.71,.132)
        self.create_material('Chrome bezel',(.51,.54,.56),.97,.127)
        self.create_material('Bulb shade',(.075,.085,.097),.81,.16)
        for side,base in [(1,111),(-1,104)]:
            for outer in [False,True]:
                i=base+(3 if outer else 0)
                lens=i+3 if outer else i+2
                v=self.get(lens)[0]
                old=v.mean(0)
                start=np.linalg.svd(v-old,full_matrices=False)[2][-1]
                start*=-np.sign(start[0])
                center=A([-1977,554,617*side] if outer else [-2072,554,441*side],float)
                axis=unit(A([-1,.58,.32*side] if outer else [-1,.60,.21*side]))
                u=unit(np.cross(axis,Y))
                h=np.cross(u,axis)
                rot=Rotation.align_vectors(axis.reshape(1,3),start.reshape(1,3))[0]
                optics.append((outer,side,old,start,center,axis,rot))
                for j in range(i,lens+1):
                    v,f,n,uv,m=self.get(j)
                    mat='optical'+str(m)
                    self.mats[mat]=m
                    p=rot.apply(v-old)
                    if outer and j==i+2:
                        # The projector is behind its own cover, offset slightly
                        # above the axis of the reflector (see views 29 and 30).
                        p=p*1.05+h*8-axis*15
                    elif j==i:
                        # Retain the perimeter bezel while blending the internal
                        # projector barrel into the elevated lens mount.
                        radius=np.linalg.norm(p-(p@axis)[:,None]*axis,axis=1)
                        if outer:p+=(1-ease(29,48,radius))[:,None]*h*8
                    self.revise(j,'Seated '+self.nodes[j]['name'])
                    self.mesh(mat,p+center,f,rot.apply(n),uv)
                self.part('Body','Lamp seals and cut glass '+str(i))
                r=70 if outer else 63
                self.turn('tube',center,axis,[(r+11,-18),(r+11,-5),(r+9,-2),(r+7,.6),(r+4,1),(r+1,-2)],80)
                self.turn('Chrome bezel',center,axis,[(r+3,-2),(r+3,.4),(r+2,1.3),(r,1.3),(r-1,-1.5)],80)
                self.turn('paint',center,axis,[(r+14,-19),(r+14,-5),(r+12,-1),(r+10,.1),(r+9,-2),(r+8,-8)],80)
                if outer:
                    p=center+h*8
                    self.turn('Bulb shade',p,axis,[(37,-31),(37,-17),(34,-11),(30,-8),(29,-12)],64)
                    self.turn('Polished edge',p,axis,[(35,-14),(35,-10),(34,-9),(31,-9),(30,-11)],64)
                    for y in [10,29]:
                        w=np.sqrt((r-5)**2-y*y)
                        pts=[center+u*x+h*y+axis*(2.94-4.8*(x*x+y*y)/(r*r)) for x in np.linspace(-w,w,12)]
                        self.hose(pts,.56,'Crystal flute',count=7)
                    for angle in np.linspace(-2.2,-.95,32):
                        e=np.cos(angle)*u+np.sin(angle)*h
                        pts=[center+e*k+axis*(-7-34*(1-(k/67)**2)) for k in np.linspace(36,65,6)]
                        self.hose(pts,.8,'Chrome bezel',count=7)
                else:
                    for x in np.arange(-46,49,6.6):
                        span=np.sqrt((r-2)**2-x*x)
                        pts=[center+u*x+h*y+axis*(3.46-5.3*(x*x+y*y)/(r*r)) for y in np.linspace(-span,span,13)]
                        self.hose(pts,.72,'Crystal flute',count=7)
        # Remove the paired grille bars and black plastic recesses on the
        # lower valance. This GS-R has a continuous painted surround.
        self.remove_components('Body',self.nodes[9]['name'],lambda x,y,z:x<-1850 and y<345 and abs(z)>520)
        self.revise(6,'Headlamp bucket returns')
        for outer,side,old,start,center,axis,rot in optics:
            r=80 if outer else 73
            self.turn('shadow',center,axis,[(1,-71),(r*.6,-60),(r,-40),(r,-18),(r-2,-14),(r-4,-28),(r*.7,-44),(.5,-57)],64)

        # Roll the surrounding steel into each lamp. The original boundary
        # vertices are reused so the adjoining body panels keep their seams.
        v,f,n,_,_=self.get(249)
        shape=v.copy()
        x,y,z=v.T
        mid=ease(481,520,y)*ease(657,612,y)*ease(505,220,abs(z))
        shape[:,0]-=25*mid
        for outer,side,old,start,center,axis,rot in optics:
            dy,dz=y-old[1],z-old[2]
            dx=-(start[1]*dy+start[2]*dz)/start[0]
            rad=np.linalg.norm(np.c_[dx,dy,dz],axis=1)
            rim=79 if outer else 71
            weight=ease(rim+42,rim-1,rad)*ease(460,482,y)*ease(662,633,y)
            q=rot.apply(np.c_[dx,dy,dz])
            q+=axis*(-4-6*ease(rim+1,rim+25,rad))[:,None]
            shape+=weight[:,None]*(center+q-shape)
        # The lower inserts on this car are painted and closed. Complete
        # both openings at the boundary loops of the original moulding.
        # Trim the old rolled edge as well as the holes. Leaving any of the
        # undercut behind would expose flipped faces in direct sunlight.
        cut=(y>263)&(y<335)&(abs(z)>555)&(abs(z)<722)
        f=f[~np.any(cut[f],axis=1)]
        edges=np.sort(f[:,[0,1,1,2,2,0]].reshape(-1,2),1)
        key,count=np.unique(edges,axis=0,return_counts=True)
        for side in (-1,1):
            good=(side*z>530)&(side*z<740)&(y<350)&(y>246)
            ed=key[(count==1)&good[key[:,0]]&good[key[:,1]]]
            neighbours={}
            for a,b in ed:
                neighbours.setdefault(a,[]).append(b)
                neighbours.setdefault(b,[]).append(a)
            ids=list(ed[0])
            while len(ids)<len(ed):
                ids.append(next(k for k in neighbours[ids[-1]] if k!=ids[-2]))
            ids=np.array(ids)
            assert len(np.unique(ids))==len(ed)
            if np.dot(side*z[ids],np.roll(y[ids],-1)-np.roll(y[ids],1))<0:
                ids=ids[::-1]
            ring=shape[ids].copy()
            mid=ring.mean(0)
            mid[0]-=13
            first=ids
            for t in [.92,.8,.58,.32,.01]:
                nxt=ring*t+mid*(1-t)
                nxt[:,0]-=2*np.sin(t*pi)
                k=np.arange(len(first))+len(shape)
                shape=np.vstack([shape,nxt])
                tris=np.vstack([np.c_[first,np.roll(first,-1),k],np.c_[np.roll(first,-1),np.roll(k,-1),k]])
                f=np.vstack([f,tris if side==1 else tris[:,::-1]])
                first=k
            f=np.vstack([f,np.c_[first[1:-1],first[2:],np.full(len(first)-2,first[0])][:,::side]])
        # Fair the two inserts into the adjacent skin using the same crown
        # as the unbroken panel immediately under the amber optics.
        xx,yy,zz=shape.T
        r=abs(zz)
        fac=ease(240,258,yy)*ease(352,338,yy)*ease(515,549,r)*ease(764,727,r)
        crown=CubicSpline([510,550,590,630,670,710,750],[-2114,-2094,-2069,-2038,-1999,-1949,-1882],bc_type='natural')
        shape[:,0]+=(crown(r)+.14*(300-yy)+.001*(300-yy)**2-xx)*fac
        self.revise(249,'Recontoured GS-R nose and closed indicator valances')
        nn=face_normals(shape,f)
        nn[:len(v)][cut]=n[cut]
        # Retain the original curvature outside the pockets.
        outside=np.linalg.norm(shape[:len(v)]-v,axis=1)<.01
        outside &= (fac[:len(v)]<.001)
        nn[:len(v)][outside]=n[outside]
        # Set the exact tangent field across the filled panels. Fair the
        # bumper highlights with edge-aware diffusion. Preserve the hard hood
        # seam, all bezel geometry and the horizontal belt below the lamps.
        dd=np.c_[-np.ones(len(r)),-.14+.002*(yy-300),crown(r,1)*np.sign(zz)]
        nn=unit(nn+(unit(dd)-nn)*fac[:,None])
        mask=ease(457,501,yy)*ease(679,627,yy)*ease(800,699,r)
        a,b=f[:,[0,1,1,2,2,0]].reshape(-1,2).T
        length=np.linalg.norm(shape[a]-shape[b],axis=1)
        w=ease(.35,.91,(nn[a]*nn[b]).sum(1))*ease(32,12,length)
        matrix=csr_matrix((w,(a,b)),shape=(len(shape),)*2)
        matrix=matrix+matrix.T
        s=matrix.sum(1).A.ravel()
        matrix=matrix.multiply((1/np.maximum(s,.001))[:,None]).tocsr()
        strength=(.74*mask*(s>.01))[:,None]
        for _ in range(25):
            nn=unit(nn+strength*(matrix@nn-nn))
        # Rebuild a continuous highlight on the broad central apron.
        apron=unit(np.c_[-np.ones(len(r)),.47+.0018*(yy-550),.00068*zz])
        blend=ease(474,513,yy)*ease(657,612,yy)*ease(408,278,r)
        nn=unit(nn+(apron-nn)*blend[:,None])
        keep,reindex=np.unique(f,return_inverse=True)
        self.mesh('paint',shape[keep],reindex.reshape(-1,3),nn[keep])
        # Align the raised lettering and badge with the newly crowned nose.
        for i in [2,120]:
            v,f,n,uv,m=self.get(i)
            if i==2:v[:,0]-=25*ease(481,520,v[:,1])*ease(657,612,v[:,1])
            else:v[:,0]-=.36
            self.revise(i,'Front '+self.nodes[i]['name'])
            self.mats['detail'+str(i)]=m
            self.mesh('detail'+str(i),v,f,n,uv)
        # The projector barrel's cast lip is visible on the low beam, and
        # the crown of the bulb catches a thin crescent from the clear cover.
        for j in [32,33,49,50]:
            pbr=self.doc['materials'][j]['pbrMetallicRoughness']
            if j==32:pbr.update(metallicFactor=.41,roughnessFactor=.104)
            if j==33:pbr.update(metallicFactor=.82,roughnessFactor=.117)
            if j in (49,50):pbr.update(metallicFactor=.32,roughnessFactor=.08)
        # US-spec amber indicator with four horizontal bars and a field of
        # small prisms on the wraparound portion. Generate an optical backing
        # and retain the directional normal map and physical corner facets.
        y,x=np.mgrid[0:256,0:1536]/A([256.,1536.])[:,None,None]
        flute=np.cos(8*pi*(y-.025))
        line=np.exp(-((flute-.78)**2)*22.)
        beam=(.49+.26*flute+.31*line)*(.64+.36*np.sin(31*x)**2)
        prism=.68+.16*np.cos(pi*98*x)*np.sin(pi*27*y)+.12*np.cos(pi*55*x)**2
        k=np.where(x<.505,beam,prism)*(.32+.68*ease(.0,.08,np.minimum(y,1-y)))
        k*=.51+.49*ease(.002,.012,abs(x-.505))
        rgb=np.dstack([.69+.67*k,.069+.60*k,.002+.064*k*k])
        im=Image.fromarray(np.uint8(255*np.clip(rgb,0,1)))
        stream=io.BytesIO()
        im.save(stream,format='PNG')
        image=self.doc['images'][self.doc['textures'][14]['source']]
        image['bufferView']=self.blob(stream.getvalue())
        for j in [0,34]:
            self.doc['materials'][j]['pbrMetallicRoughness'].update(metallicFactor=.27,roughnessFactor=.145)
        self.doc['materials'][35]['pbrMetallicRoughness'].update(baseColorFactor=[.015,.014,.017,1],metallicFactor=.47,roughnessFactor=.21)

    def finish(self):
        paint=self.doc['materials'][5]
        paint['pbrMetallicRoughness']['roughnessFactor']=.213
        paint['extensions']['KHR_materials_clearcoat'].update(clearcoatFactor=.91,clearcoatRoughnessFactor=.086)
        glass=self.doc['materials'][10]
        glass['pbrMetallicRoughness'].update(baseColorFactor=[.045,.059,.059,.383],metallicFactor=.18,roughnessFactor=.072)
        glass['extensions']['KHR_materials_clearcoat'].update(clearcoatFactor=.36,clearcoatRoughnessFactor=.08)

if __name__=='__main__':
    car=Integra(Path(sys.argv[1]))
    car.wheels()
    car.lenses()
    car.finish()
    car.write(Path(sys.argv[2]))
