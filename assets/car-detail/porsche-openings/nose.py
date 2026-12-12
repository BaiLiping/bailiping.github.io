"""Refine the 992.2 GT3 front valance after gt3_front.py and before contact.
Usage: python3 nose.py INPUT.glb OUTPUT.glb
The matching photos are Porsche views 00, 01, 03, 16, 21, 23 and 24.
Coordinates are in millimetres, X forward, Y left, Z up.
"""
from pathlib import Path
from hashlib import sha256
import sys, runpy, struct, json
from scipy.spatial import cKDTree
import numpy as np
from scipy.interpolate import CubicSpline

Model=runpy.run_path(str(Path(__file__).resolve().parents[1]/'american-cabin/mesh.py'))['Model']
BODY='Pivot_Body_Assembly'

def unit(v):
    return v / np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)

def smooth(x,l,h):
    t=np.clip((x-l)/(h-l),0,1)
    return t*t*(3-2*t)

def fair(v):
    """Keep the frunk seam and headlamps fixed. Bring the intake shoulders
    forward in plan, flare their outer edges, and flatten the splitter ramp.
    The paint, side ducts, trim and end fences all follow the same field.
    """
    x,y,z=v.T
    r=np.abs(y)
    w=smooth(x,1560,1910)*(1-smooth(z,369,494))
    corners=smooth(r,270,675)*(1-smooth(r,720,930))
    flare=smooth(r,417,705)*(1-smooth(r,710,894))
    bottom=smooth(z,115,180)
    lip=(1-smooth(z,145,182))
    dx=(3+11*corners+7*smooth(r,300,490))*(.18+.82*bottom)
    dx+=1.2*np.exp(-((z-414)/30)**2)*(1-smooth(r,0,450))
    dx-=lip*(2+3*smooth(r,455,723))
    dy=np.sign(y)*flare*36*(.58+.42*bottom)
    # Roll the side into the horizontal lip, preserving a narrow highlight.
    cheek=smooth(r,609,705)*(1-smooth(r,796,867))
    ridge=425+.13*(r-692)+.00092*(r-692)**2
    dx+=cheek*(3.8*np.exp(-((z-ridge+9)/12)**2)-3.4*np.exp(-((z-ridge-3)/10)**2))
    dz=-21*smooth(z,120,178)*(1-smooth(z,188,351))
    dz+=-8*smooth(z,225,323)*(1-smooth(z,330,421))
    dz-=np.exp(-((z-376)/82)**2)*1.5*corners
    dz-=5*lip*corners+6*lip*smooth(r,725,842)
    return v+np.stack([dx,dy,dz],1)*w[:,None]

def bent(v,n):
    # Transform the original smooth split normals with the local cofactor.
    a,b,c=[(fair(v+d)-fair(v-d))/.2 for d in np.eye(3)*.1]
    normal=np.cross(b,c)*n[:,0:1]+np.cross(c,a)*n[:,1:2]+np.cross(a,b)*n[:,2:3]
    return fair(v),unit(normal)

def quads(g,m,v):
    """Independent facets. The front rim and return of the expanded metal
    must have separate normals for the light to catch each cell lip."""
    v=fair(np.asarray(v).reshape(-1,3)).reshape(-1,4,3)
    n=unit(np.cross(v[:,1]-v[:,0],v[:,3]-v[:,0]))
    f=np.arange(len(v))[:,None]*4+np.array([0,1,2,2,3,0])
    g.put(m,v,np.repeat(n,4,0),f)

def skin(y,z,depth=0):
    # Inlet face set behind the painted lip. The slant increases near
    # the end returns so that the grille dives under the cheek vanes.
    r=np.abs(y)
    x=2212-(.000315+.000158*smooth(r,180,460))*r*r-(.169+.135*smooth(r,220,475))*(332-z)
    return np.stack(np.broadcast_arrays(x-depth,y,z),axis=-1)

def cells(g,mat):
    radius=6.9
    # Flat-top honeycomb in staggered columns. Each cell has its own
    # raised half-land, short bevel and cooling-duct return.
    i,j=np.meshgrid(np.arange(-59,60),np.arange(-10,11))
    y=radius*1.5*i
    z=258+radius*np.sqrt(3)*(j+.5*(i%2))
    keep=(z>=171)&(z<344)&(np.abs(y)<np.minimum(606,590-.73*(z-183)))
    y,z=y[keep,None],z[keep,None]
    t=np.arange(6)*np.pi/3
    def rim(r,d):
        return skin(y+r*np.cos(t),z+r*np.sin(t),d)
    last=rim(radius,.0)
    for r,d in [(radius-.46,0),(radius-.72,.37),(radius-.72,3.8)]:
        this=rim(r,d)
        quads(g,mat,np.stack([last,np.roll(last,-1,1),np.roll(this,-1,1),this],2))
        last=this

def strip(g,m,path,profile):
    """Sweep a closed section at y stations along the curved inlet."""
    v=np.stack([path(x,z) for x,z in profile],axis=1)
    last=np.roll(v,-1,axis=1)
    quads(g,m,np.stack([v[:-1],v[1:],last[1:],last[:-1]],axis=2))
    for end in [0,-1]:
        p=fair(v[end])
        n=np.zeros_like(p)
        n[:,1]=1 if end else -1
        f=np.stack([np.zeros(len(p)-2),np.arange(1,len(p)-1),np.arange(2,len(p))],1)
        if np.cross(p[1]-p[0],p[2]-p[0])@n[0]<0:f=f[:,::-1]
        g.put(m,p,n,f)

def core(g,m,shadow):
    # Stacked cooling fins remain visible through the physical hex cells.
    # Their ends are inset from the cheek dividers.
    for z in np.arange(184,338,4.6):
        for y in (np.linspace(-264,264,40),np.linspace(434,579-(z-184)*.70,13),np.linspace(-579+(z-184)*.70,-434,13)):
            if np.ptp(y)<=0:continue
            def path(x,dz):
                return skin(y,z+dz,9-x)
            strip(g,m if len(y)==40 else shadow,path,[(0,-1.2),(0,.64),(-.78,1.3),(-4.3,1.3),(-4.3,-1.25)])
    for y in (-432,-145,145,432):
        z=np.linspace(180,339,17)
        g.pipe(m,fair(skin(y,z,-.75)),1.02,8,1)

def frame(g,m):
    # Closed lower return keeps the sloping top of the splitter out of
    # sight behind the mesh, including at the quarter-view sight lines.
    y=np.linspace(-575,575,94)
    strip(g,m,lambda x,dz:skin(y,182+dz,5-x),
          [(0,-9),(0,2.4),(-4,5.5),(-57,8),(-71,-7)])
    for z,b in [(181,578),(326,462)]:
        y=np.linspace(-b,b,96)
        def path(x,dz):
            return skin(y,z+dz,-x-1.6)
        strip(g,m,path,[(3,-5.7),(4.5,-4.7),(4.5,2.4),(3.3,4),(-15,4),(-15,-5.7)])

def wings(g,m,edge):
    # Taper the diagonal feature into the molded surface rather than
    # spanning the upper through-slot with a rectangular bar.
    for side in (-1,1):
        for top in (True,False):
            if top:
                y=np.linspace(498,715,46)
                z=338+.146*(y-491)
                x=CubicSpline([491,530,582,620,655,686,718],
                              [2121,2098,2065,2039,2015,1987,1957])(y)
                th=.09+.91*smooth(y,491,628)
                section=[(-4,-6),(9,-5.7),(12,-4),(12,.6),(10,2.1),(2,7),(-10,12),(-17,-3)]
            else:
                y=np.linspace(566,748,40)
                z=204+.018*(y-566)
                x=CubicSpline([566,580,620,670,700,745],[2038,2030,2004,1968,1942,1901])(y)
                th=.16+.84*smooth(y,566,591)
                section=[(-8,-7),(3,-6),(6,-3.5),(6,1),(4,4),(-2,6),(-14,6),(-14,-7)]
            def path(dx,dz):
                return np.stack([x+dx*th,side*y,z+dz*th],1)
            strip(g,m,path,section[::side])
        # Return bead and transition to the black inlet surround.
        yz=np.array([[707,413],[678,411],[622,403],[568,396],[492,387],[468,384],[457,377],[453,362],[458,344],[479,313],[519,255],[559,200],[569,191],[581,189],[620,189],[683,190],[738,191]])
        xx=np.array([1966,1996,2037,2077,2128,2143,2149,2146,2139,2118,2076,2037,2028,2020,1997,1953,1906])
        g.pipe(edge,fair(np.column_stack((xx,yz[:,0]*side,yz[:,1]-5*smooth(yz[:,1]-.121*(yz[:,0]-490),351,388)))),4.15,12,4)

def edge_normals(v,n):
    # The upper return was cut on an irregular grid. Smooth only the
    # exterior normals at the cheek, without crossing the painted rim.
    x,y,z=v.T
    r=np.abs(y)
    weight=(smooth(r,691,739)*(1-smooth(r,802,842))*smooth(z,385,407)*(1-smooth(z,455,474))
            *smooth(x,1650,1800)*smooth(np.sign(y)*n[:,1],.22,.55))
    take=weight>0
    p=v[take]
    dist,j=cKDTree(p).query(p,k=30,distance_upper_bound=14)
    valid=j<len(p)
    j=np.minimum(j,len(p)-1)
    w=valid*np.exp(-.5*(dist/6.5)**2)
    nn=n[take][j]
    nn=unit((w[:,:,None]*nn).sum(1))
    n[take]=unit(n[take]+(.86*weight[take,None])*(nn-n[take]))
    return n

def badge_height(v,n,surface):
    # Re-seat the GT3 lettering on the newly flattened splitter ramp.
    from scipy.interpolate import LinearNDInterpolator
    x,y,z=surface.T
    pts=surface[(np.abs(y)<148)&(x>2165)&(z>130)]
    # Only use the top surface of the bevel if its XY samples coincide.
    pts=pts[pts[:,2].argsort()[::-1]]
    _,i=np.unique(pts[:,:2],axis=0,return_index=True)
    top=LinearNDInterpolator(pts[i,:2],pts[i,2])(v[:,:2])
    if not np.isfinite(top).all():raise ValueError('Badge beyond front lip')
    offset=v[:,2]-top
    v[:,2]=top+.7+.88*(offset-np.mean(offset))
    return v,n

def compact(dst):
    """Prune detached streams left by successive retopology passes.
    The input is an unskinned, unanimated GT3. Preserve sparse clutch
    morph targets and all embedded images, including their alignment.
    """
    raw=Path(dst).read_bytes()
    size=struct.unpack_from('<I',raw,12)[0]
    doc=json.loads(raw[20:size+20])
    binary=raw[28+size:]
    assert not any(doc.get(x) for x in ('skins','animations')) and len(doc['buffers'])==1
    def repack(name,refs):
        original=doc[name]
        use=sorted(set(obj[k] for obj,k in refs))
        lookup={old:new for new,old in enumerate(use)}
        for obj,k in refs:obj[k]=lookup[obj[k]]
        doc[name]=[original[i] for i in use]
    repack('meshes',[(n,'mesh') for n in doc['nodes'] if 'mesh' in n])
    access=[]
    views=[(im,'bufferView') for im in doc['images']]
    for obj in doc['meshes']:
        for prim in obj['primitives']:
            if 'indices' in prim:access.append((prim,'indices'))
            for attrs in [prim['attributes'],*prim.get('targets',[])]:
                access.extend((attrs,key) for key in attrs)
            ext=prim.get('extensions',{}).get('KHR_draco_mesh_compression')
            if ext is not None:views.append((ext,'bufferView'))
    repack('accessors',access)
    for ac in doc['accessors']:
        if 'bufferView' in ac:views.append((ac,'bufferView'))
        if 'sparse' in ac:
            views.extend((ac['sparse'][k],'bufferView') for k in ('indices','values'))
    repack('bufferViews',views)
    data=bytearray()
    for view in doc['bufferViews']:
        start=view.get('byteOffset',0)
        view['byteOffset']=len(data)
        data+=binary[start:start+view['byteLength']]
        data+=b'\0'*(-len(data)%4)
    doc['buffers'][0]['byteLength']=len(data)
    j=json.dumps(doc,separators=(',',':'),ensure_ascii=False).encode()
    j+=b' '*(-len(j)%4)
    result=(struct.pack('<4sIII4s',b'glTF',2,28+len(j)+len(data),len(j),b'JSON')+
            j+struct.pack('<I4s',len(data),b'BIN\0')+data)
    Path(dst).write_bytes(result)
    print('Packed',dst,len(result),sha256(result).hexdigest())

def refine(src,dst):
    if Path(src).resolve()==Path(dst).resolve():
        raise ValueError('Keep the original pre-contact input separate')
    g=Model(src,18,sha256(Path(src).read_bytes()).hexdigest())
    if any('_CONTACT' in p['attributes'] for m in g.g['meshes'] for p in m['primitives']):
        raise ValueError('Run this pass before bake-contact.py')
    if ('GT3_Body_Shell_Lugano_Blue_Q5G' not in g.nodes or
        'GT3_Front_Grille_Molded_Rails' in g.nodes):
        raise ValueError('This pass only fits the 992.2 GT3')
    def mat(name,rgb,metal,rough):
        i=len(g.g['materials'])
        g.g['materials'].append(dict(name='Mat_Front_'+name,doubleSided=True,
            pbrMetallicRoughness=dict(baseColorFactor=[*rgb,1],metallicFactor=metal,roughnessFactor=rough)))
        return i
    alloy=mat('CoolerFins',[.147,.156,.168],.31,.44)
    shadow=mat('CoolerEnds',[.031,.033,.036],.12,.52)
    mesh=mat('ExpandedScreen',[.054,.058,.063],.27,.41)
    trim=mat('InletReturn',[.021,.022,.025],.075,.51)
    vanes=mat('InletEdges',[.063,.068,.074],.11,.41)
    wing=mat('AirGuide',[.078,.081,.090],.09,.52)
    splitter=mat('ChinLip',[.032,.034,.038],.05,.51)
    # Seat the lettering after sampling the splitter surface, even if an
    # exporter changes scene traversal order.
    for name in sorted(g.nodes,key=lambda n:n.startswith('GT3_Splitter_Badge_')):
        if not name.startswith(('GT3_Body_Shell_Lugano_Blue_Q5G','GT3_Front_Grille_','GT3_Front_Splitter_Aero_','GT3_GT3_Front_Intake_','GT3_GT3_Front_TowCap_','GT3_Splitter_Badge_')):
            continue
        node=g.nodes[name]
        assert g.g['nodes'].index(node) in g.nodes[BODY]['children']
        g.part(BODY,name)
        vv,nn,f=g.read(name)
        prim,=g.g['meshes'][node['mesh']]['primitives']
        matid=prim['material']
        node.pop('translation',None)
        g.replacements[name]=True
        if 'Honeycomb' in name:
            cells(g,mesh)
        elif 'RadarGrid' in name:
            core(g,alloy,shadow)
        else:
            if 'OuterBaffle' in name:
                matid=wing
                vv[:,2]-=5*smooth(vv[:,2]-.121*(abs(vv[:,1])-490),351,388)
            if 'OuterLouver' in name:
                matid=vanes
                vv[:,0]+=6
            if 'Splitter_Aero' in name:matid=splitter
            if 'Splitter_Badge' in name:
                g.restore[name,matid]=dict(uv=np.ascontiguousarray(g.decoded.tex_coord,dtype=float))
            v,n=bent(vv,nn)
            if 'Body_Shell' in name:n=edge_normals(v,n)
            if 'Splitter_Aero' in name:lip=v
            if 'Splitter_Badge' in name:v,n=badge_height(v,n,lip)
            g.put(matid,v,n,f)
    g.part(BODY,'GT3_Front_Grille_Molded_Rails')
    frame(g,trim)
    g.part(BODY,'GT3_Front_Intake_Outer_AirGuides')
    wings(g,vanes,trim)
    g.save(dst)
    compact(dst)

if __name__=='__main__':refine(*sys.argv[1:])
