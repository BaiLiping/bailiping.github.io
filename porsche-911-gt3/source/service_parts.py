"""Small parts in vehicle mm. The loom follows a transported frame to prevent twists."""
import bpy, bmesh, math
from math import sin, cos, pi, tau
from mathutils import Vector as V, Quaternion

X,Y,Z = V((1,0,0)), V((0,1,0)), V((0,0,1))
FINISH = {
    'Loom': ('222329',.02,.64),
    'Polymer': ('34383d',.08,.46),
    'Boot': ('161819',.05,.48),
    'Alloy': ('a5aaad',.67,.43),
    'Flange': ('c1c5c6',.81,.28),
    'Bolt': ('475059',.75,.34),
    'Brass': ('b98952',.67,.34),
    'Shaft': ('8d959f',.82,.29),
    'CastSteel': ('777d85',.75,.36),
    'Casing': ('bcbfc3',.52,.46),
    'Seal': ('8e4632',.17,.54),
    'Label': ('d7d2c8',.08,.65),
    'Stud': ('4b4137',.7,.58),
}

def material(key):
    name = 'Mat_Service_' + key
    m = bpy.data.materials.get(name)
    if m: return m
    color,metallic,roughness = FINISH[key]
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes.get('Principled BSDF')
    m.diffuse_color = tuple(((i/255+.055)/1.055)**2.4 for i in bytes.fromhex(color)) + (1,)
    m.metallic, m.roughness = metallic, roughness
    b.inputs['Base Color'].default_value = m.diffuse_color
    b.inputs['Metallic'].default_value = metallic
    b.inputs['Roughness'].default_value = roughness
    return m

def around(n, phase=0):
    return [phase+tau*i/n for i in range(n)]

class Parts:
    def __init__(self):
        self.pieces = {}

    def loft(self, mat, sections, closed=False):
        pts,faces = self.pieces.setdefault(mat,([],[]))
        offset = len(pts)
        k = len(sections[0])
        for ring in sections:
            assert len(ring)==k
            pts.extend(ring)
        for i in range(len(sections)-1+int(closed)):
            a = offset+i*k
            b = offset+((i+1)%len(sections))*k
            faces.extend((a+j,a+(j+1)%k,b+(j+1)%k,b+j) for j in range(k))
        if not closed:
            faces.append(tuple(reversed(range(offset,offset+k))))
            faces.append(tuple(range(len(pts)-k,len(pts))))

    def turn(self, mat, origin, axis, profile, n=24, bore=0):
        """Profile records (offset, radius) from the starting station to the lip."""
        vec = V(axis).normalized()
        u = vec.orthogonal().normalized()
        v = vec.cross(u)
        dirs = [u*cos(a)+v*sin(a) for a in around(n)]
        if bore:
            profile = list(profile)+[(profile[-1][0],bore),(profile[0][0],bore)]
        self.loft(mat,[[V(origin)+vec*d+r*w for w in dirs] for d,r in profile],bool(bore))

    def bolt(self, p, a, r=5, h=4):
        self.turn('Flange',p,a,[(-1,r*1.35),(1,r*1.35),(1.6,r*1.25)],14)
        self.turn('Bolt',p,a,[(1.4,r),(h,r),(h+.5,r*.88)],6)
        self.turn('Boot',p,a,[(h+.4,r*.47),(h+.65,r*.47)],6)

    def box(self,mat,center,size,r=1,axis=X,up=Z):
        """Rounded cross-section with lightly chamfered ends."""
        a=V(axis).normalized()
        b=V(up).cross(a).normalized()
        c=a.cross(b)
        x,y,z = [i*.5 for i in size]
        r=min(r,x*.95,y*.95,z*.95)
        sections=[]
        for t,rr in [(-x,r*.40),(-x+r*.5,r),(x-r*.5,r),(x,r*.40)]:
            ring=[]
            for j,(s1,s2) in enumerate([(1,1),(-1,1),(-1,-1),(1,-1)]):
                for i in range(4):
                    angle = j*pi/2+i*pi/6
                    ring.append(V(center)+a*t +b*((y-r)*s1+rr*cos(angle))+c*((z-r)*s2+rr*sin(angle)))
            sections.append(ring)
        self.loft(mat,sections)

    def route(self,mat,pts,r,n=10,samples=4,clips=(),collar_material='Polymer'):
        ps=list(map(V,pts))
        path=[]
        for i in range(len(ps)-1):
            a,b,c,d=ps[max(i-1,0)],ps[i],ps[i+1],ps[min(i+2,len(ps)-1)]
            for j in range(samples):
                t=j/samples
                path.append(b+((c-a)+((a*2-b*5+c*4-d)+(b*3-a-c*3+d)*t)*t)*t*.5)
        path.append(ps[-1])
        dirs=[(path[min(k+1,len(path)-1)]-path[max(0,k-1)]).normalized() for k in range(len(path))]
        rings=[]
        u=dirs[0].orthogonal().normalized()
        for p,a in zip(path,dirs):
            v=a.cross(u).normalized()
            u=v.cross(a)
            rings.append([p+r*(cos(t)*u+sin(t)*v) for t in around(n)])
        self.loft(mat,rings)
        for i in clips:
            k=round(i*samples)
            self.turn(collar_material,path[k],dirs[k],[(-r*.53,r*1.15),(-r*.4,r*1.24),(r*.4,r*1.24),(r*.53,r*1.15)],n+2)
        return path, dirs

    def commit(self,name,parent,scale=.001,separate=False,internal=False):
        objs=[]
        batches=[[(m,p)] for m,p in self.pieces.items()] if separate else [list(self.pieces.items())]
        for batch in batches:
            key=name+('_'+batch[0][0] if separate else '')
            co,faces,slots=[],[],[]
            for idx,(m,(pts,polys)) in enumerate(batch):
                start=len(co)
                co.extend(V(p)*scale for p in pts)
                faces.extend(tuple(i+start for i in f) for f in polys)
                slots.extend([idx]*len(polys))
            mesh=bpy.data.meshes.new(key)
            mesh.from_pydata(co,[],faces)
            for m,parts in batch: mesh.materials.append(material(m))
            mesh.polygons.foreach_set('material_index',slots)
            bm=bmesh.new()
            bm.from_mesh(mesh)
            bmesh.ops.recalc_face_normals(bm,faces=list(bm.faces))
            bm.normal_update()
            for f in bm.faces: f.smooth=True
            for edge in bm.edges:
                if edge.calc_face_angle(0)>math.radians(33):
                    edge.smooth=False
            bm.to_mesh(mesh)
            bm.free()
            mesh.update()
            obj=bpy.data.objects.new(key,mesh)
            bpy.context.scene.collection.objects.link(obj)
            obj.parent=bpy.data.objects[parent]
            obj.matrix_parent_inverse=obj.parent.matrix_world.inverted()
            if internal: obj['pdkInternal']=True
            objs.append(obj)
        return objs

def knurl(parts, c, axis, radius, length, count, mat='Bolt'):
    """Turned sleeve with rounded lands around the circumference."""
    a=V(axis).normalized()
    u=a.orthogonal().normalized()
    v=a.cross(u)
    rings=[]
    for dx,r in [(-.5,radius*.98),(-.39,radius),(.39,radius),(.5,radius*.98)]:
        ring=[]
        for t in around(count):
            for f,mul in [(-.45,0),(-.22,.65),(.22,.65),(.45,0)]:
                w=t+f*tau/count
                ring.append(c+a*(dx*length)+(u*cos(w)+v*sin(w))*(r+mul))
        rings.append(ring)
    parts.loft(mat,rings)

def vent(parts,x,y,z,width,height):
    # Vertical guide vanes inside the horizontal slats. A slim chrome tab
    # crosses the central blade and its rubber pad rolls over the nose.
    for j in range(-2,3):
        parts.box('Boot',(x+7,y+width*j*.17,z),(13,2.1,height),.6)
    parts.box('Polymer',(x,y,z),(11,20,7),2)
    parts.box('Shaft',(x-5,y,z),(2,19,4),.8)
    for i in (-1,1):
        parts.box('Boot',(x+7,y+i*width*.51,z),(23,4,height+8),1)
        parts.box('Loom',(x+6,y,z+i*height*.51),(20,width+4,5),1)
