"""Detail the Super Red AW11 using the photographed 4A-GZE, relay and E51.

Run on the site GLB at d7c3cb9. Coordinates in ToyotaMR2_AW11_SC model mm.
The gallery's ignition, plumbing, relay and E51 frames establish visible
fittings. The hidden return paths and fork radii are illustrative. Gear centres
and synchronizer spacing are taken from the existing E51 master.
Requires numpy, scipy, trimesh and DracoPy.
"""
from pathlib import Path
import math
import sys
import struct
import json
import numpy as np
from scipy.interpolate import CubicSpline
import trimesh
import DracoPy

ENGINE = 'Pivot_Engine_4AGZE'
BODY = 'Pivot_Body_Assembly'
BOX = 'Pivot_Transaxle_E51'
STEEL = 'Bolt_Hardware_Steel'
GOLD = 'Zinc_Cad_Gold'
BLACK = 'Bolt_Black_Oxide'
HOSE = 'Engine_Rubber_Hose'
IVORY = 'Trunk_connector_ivory'
CAST = 'Engine_Cast_Aluminum'
X,Y,Z = np.eye(3)
groups = {}


def batch(pivot, name):
    def insert(material, geometry):
        groups.setdefault((pivot,'MR2_'+name+'_'+material,material), []).append(geometry)
    return insert


def cylinder(start, end, r, sides=18):
    return trimesh.creation.cylinder(radius=r,segment=[start,end],sections=sides)


def ring(c, axis, radius, thickness, sides=36):
    mat = trimesh.geometry.align_vectors(Z,axis)
    mat[:3,3] = c
    return trimesh.creation.torus(radius,thickness,major_sections=sides,minor_sections=8,transform=mat)


def block(c, dims):
    return trimesh.creation.box(extents=dims).apply_translation(c)


def sweep(path, r, ribs=0):
    # Parallel-transport the cross section, including around the tight return bends.
    p = np.asarray(path,float)
    arc = np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    spline = CubicSpline(arc,p,bc_type='natural')
    u = np.linspace(0,arc[-1],max(len(p)*8,4*ribs+1))
    center = spline(u)
    tangent = trimesh.unitize(spline(u,1))
    e = np.eye(3)[np.argmin(abs(tangent[0]))]
    loops = []
    a = np.arange(12) * math.tau/12
    for i,t in enumerate(tangent):
        e = trimesh.unitize(e-t*(e@t))
        size = r*(1+.07*math.sin(math.tau*ribs*i/(len(u)-1)))
        loops.append(center[i]+size*(np.outer(np.cos(a),e)+np.outer(np.sin(a),np.cross(t,e))))
    faces = []
    for i in range(len(u)-1):
        for j in range(12):
            b,c = 12*i+j,12*i+(j+1)%12
            faces += [(b,c,c+12),(b,c+12,b+12)]
    return trimesh.Trimesh(np.vstack(loops),faces,process=False)


def retain_boots(doc,binary,node):
    # Keep the original distributor and molded plug boots. Replace only the
    # four cable runs whose splines turned back on themselves at the elbows.
    prim = doc['meshes'][node['mesh']]['primitives'][0]
    ext = prim['extensions']['KHR_draco_mesh_compression']
    view = doc['bufferViews'][ext['bufferView']]
    start = view['byteOffset']
    dec = DracoPy.decode(bytes(binary[start:start+view['byteLength']]))
    tm = trimesh.Trimesh(dec.points,dec.faces,process=False)
    parts = trimesh.graph.connected_components(tm.edges, nodes=np.arange(len(dec.points)))
    boots = [g for g in parts if np.ptp(dec.points[g,0])*18 < 50]
    assert len(boots)==8 and len(parts)==12
    ids = np.concatenate(boots)
    idx = np.full(len(dec.points),-1)
    idx[ids] = np.arange(len(ids))
    faces = idx[dec.faces]
    faces = np.ascontiguousarray(faces[(faces>=0).all(axis=1)],dtype=np.uint32)
    attrs = {k:dec.get_attribute_by_unique_id(v)['data'][ids] for k,v in ext['attributes'].items()
             if k not in ('POSITION','NORMAL')}
    blob = DracoPy.encode(dec.points[ids],faces,normals=dec.normals[ids].astype(float),quantization_bits=16,
                          normal_quantization_bits=12,generic_attributes=attrs)
    result = DracoPy.decode(blob)
    ext['attributes'] = {a['name'] or {0:'POSITION',1:'NORMAL'}[a['attribute_type']]:a['unique_id']
                         for a in result.attributes}
    view.update(byteOffset=len(binary),byteLength=len(blob))
    binary.extend(blob+bytes(-len(blob)%4))
    for k,i in prim['attributes'].items():
        a = doc['accessors'][i]
        a['count']=len(result.points)
        if k=='POSITION':
            a.update(min=result.points.min(0).tolist(),max=result.points.max(0).tolist())
    doc['accessors'][prim['indices']]['count']=result.faces.size


def engine():
    leads = batch(ENGINE,'Eng_Ignition_BootCollars')
    for i,y in enumerate((-330,-233,-136,-39)):
        axis = trimesh.unitize([.06,-1,.13])
        elbow = np.array([-1018,y+8,733])
        for offset,r in ((12,10.05),(23,9.3),(29.8,6.1),(33.5,6.1)):
            leads('Spark_Wire_Red',ring(elbow+offset*axis,axis,r,.63,22))
        dest = -357+i*17
        # The corner nearest the cap needs a generous turn out of the boot.
        bend = y-45-i*5
        leads('Spark_Wire_Red',sweep([(-1016,y-25,737),(-1014,y-37,739),
              (-1007,bend-5,742),(-993,bend-10,746),(-969,.71*bend+.29*dest-6,754+i),
              (-933,.24*bend+.76*dest-6,764+i),(-900,dest-7,769+3-i),
              (-876,dest-4,769),(-858,dest,765),(-848,dest,752)],4.3))
        leads(HOSE, cylinder((-855,dest,751),(-851,dest,760),6.85))
        leads(BLACK,ring((-851,dest,759),Z,6.5,.85,20))
    # Narrow retaining comb like the ivory clips visible on the red leads.
    for i in range(4):
        leads(IVORY,cylinder((-898+2*i,-312-i*17,769+i),(-892+2*i,-312-i*17,769+i),5.45))
    leads(IVORY,block((-892,-337,767),(6,58,3.8)))
    hose = batch(ENGINE,'Eng_Harness_ChargeTakeoff')
    hose(HOSE,sweep([(-962,-12,811),(-958,-15,818),(-945,-20,819),(-916,-23,805),
                     (-880,-30,778),(-851,-31,741),(-819,-36,730),(-764,-47,736)],3.7))
    hose(BLACK,cylinder((-966,-12,808),(-962,-13,814),5.1))
    hose(GOLD,ring((-961,-14,816),trimesh.unitize([.5,-.3,1]),4.1,.72))
    hose(CAST,cylinder((-1138,-179,717),(-1151,-179,718),10.4))
    hose(STEEL,ring((-1152,-179,718),X,10,.88))
    hose(GOLD,ring((-1187,-91,706),Y,10,.9))
    harness = batch(ENGINE,'Eng_Harness_Branch')
    harness(BLACK,sweep([(-1260,-438,650),(-1290,-416,631),(-1310,-316,639),
                         (-1289,-244,651),(-1271,-209,644),(-1251,-200,602)],6.5,64))
    harness(HOSE,sweep([(-1176,-458,697),(-1216,-461,715),(-1288,-388,745),
                        (-1322,-329,741),(-1330,-237,718),(-1280,-129,697),(-1251,-87,635)],5.2))
    harness(IVORY,cylinder((-1290,-386,746),(-1294,-380,746),6.65))
    harness(GOLD,cylinder((-1280,-129,697),(-1275,-120,692),6.2))
    # Cast throttle bridge visible between the cooler and the cover. The
    # cable adjuster and lever run back to the existing stop and return spring.
    manifold = batch(ENGINE,'Eng_IntakePlenum_ThrottleBridge')
    def bridge(material, part):
        # The cam covers terminate at y=32. Port flange begins past the lip.
        manifold(material,part.apply_translation((0,75,0)))
    bridge(CAST,cylinder((-1100,-54,685),(-1100,38,685),39,40))
    for y in (-40,23):
        bridge(CAST,cylinder((-1100,y-3,685),(-1100,y+3,685),42,40))
        bridge(BLACK,ring((-1100,y+3,685),Y,39.6,1.15))
        for x in (-1128,-1072):
            bridge(CAST,cylinder((x,y,691),(x,y,721),9.2))
            bridge(STEEL,ring((x,y,722),Z,7,.98))
            bridge(GOLD,cylinder((x,y,722),(x,y,727),5.7,6))
    bridge(CAST,block((-1057,-7,688),(25,48,42)))
    for y in (-22,9):
        bridge(CAST,cylinder((-1051,y,693),(-1051,y,716),8.6))
        bridge(STEEL,cylinder((-1051,y,716),(-1051,y,721),5.9,6))
    bridge(STEEL,cylinder((-1134,-8,695),(-1167,-8,695),6.2))
    bridge(GOLD,cylinder((-1142,-8,695),(-1147,-8,695),18,40))
    bridge(BLACK,ring((-1146,-8,695),X,15,1.1))
    bridge(STEEL,cylinder((-1147,-8,695),(-1153,-8,695),9.8,6))
    bridge(GOLD,cylinder((-1145,-8,695),(-1136,-44,684),4.6))
    bridge(IVORY,cylinder((-1154,-9,695),(-1172,-10,694),5.8))
    manifold(GOLD,sweep([(-1136,31,684),(-1150,22,693),(-1154,-3,697),(-1154,-34,696)],3.7))
    manifold(STEEL,ring((-1154,-4,697),Y,4.2,.92,18))
    manifold(CAST,cylinder((-1100,111,685),(-1100,128,685),33))
    manifold(BLACK,cylinder((-1100,126,684),(-1100,133,684),34.2))
    manifold(CAST,sweep([(-1100,131,685),(-1100,145,680),(-1100,154,657),(-1100,154,610)],31))
    # Takeoff fittings, EGR control lines and the narrow loom behind the
    # lower cast pipe, following the plumbing close-up in the open-lid set.
    for y,s in ((-42,1),(-66,-1)):
        start = np.array([-1220,y,676])
        axis = trimesh.unitize([-1,.24*s,.46])
        manifold(GOLD,cylinder(start,start+25*axis,5.6))
        manifold(STEEL,cylinder(start+13*axis,start+18*axis,7,6))
        harness(HOSE,sweep([start+23*axis,start+34*axis,(-1279,y+6*s,684),
                            (-1302,y-14,644),(-1284,y-87,620),(-1243,y-102,589)],4.85))
        manifold(STEEL,ring(start+27*axis,axis,5.3,1,24))
    harness(BLACK,sweep([(-1115,48,703),(-1115,44,716),(-1153,50,710),
                         (-1153,73,650),(-1159,43,617),(-1148,26,567)],5.4,49))
    manifold(IVORY,block((-1115,45,715),(14,10,9)))
    # Braided feed passing below the right strut, secured at the filler neck.
    feed = [(-1216,-447,667),(-1203,-452,700),(-1228,-419,725),(-1268,-352,730),
            (-1276,-312,697),(-1258,-301,661),(-1210,-294,629)]
    harness(HOSE,sweep(feed,10.8,59))
    for point,axis in [((-1206,-449,710),(-.42,.34,.8)),((-1270,-320,710),(-.23,.7,-.8))]:
        t = trimesh.unitize(axis)
        harness(STEEL,cylinder(point-4*t,point+4*t,12.2))
        harness(STEEL,ring(point+4*t,t,12.3,.76))
    # Worm-drive band recesses, rolled beads and small zinc screw housings.
    clamps = batch(ENGINE,'Eng_ChargePipe_BandSlots')
    for point,axis,r in [((-960,97,743),(0,.97,-.24),32),((-960,52,757),(0,.92,-.39),32),
                         ((-1178,-71,733),(-.22,-.03,-.97),32),((-1196,106,666),Y,34),((-1200,0,670),Y,34)]:
        t = trimesh.unitize(axis)
        e = trimesh.unitize(np.cross(t,X))
        for a in np.linspace(0,math.tau,48,endpoint=False):
            c = point+(r+.04)*(e*math.cos(a)+np.cross(t,e)*math.sin(a))
            clamps(BLACK,cylinder(c-3.1*t,c+3.1*t,.48,6))


def relay():
    plug = batch(BODY,'Trunk_HarnessRelay_Terminals')
    # Two distinct runs leave the plug, tied into the lower corrugated conduit.
    for i,mat in enumerate(['Spark_Wire_Red','Tokico_Strut_Blue',IVORY,GOLD,BLACK,IVORY]):
        x,z = -1442+7*(i%3),713+12*(i//3)
        plug(IVORY,block((x,-497,z),(6,6,9)))
        plug(BLACK,block((x,-500,z),(4,.9,5)))
        plug(mat,sweep([(x,-500,z),(x,-506,z),(-1449+i*3,-516,721+i*3),
                        (-1445+i*2,-521,737+i),(-1423+i,-508,748)],1.26))
    plug(BLACK,sweep([(-1412,-483,777),(-1424,-508,748),(-1432,-513,700),
                      (-1435,-508,679),(-1445,-489,661),(-1453,-451,644)],5.4,39))
    plug(BLACK,sweep([(-1395,-343,760),(-1410,-369,729),(-1426,-394,678)],6.35,29))
    plug(IVORY,block((-1403,-376,790),(20,4.2,13)))
    plug(IVORY,block((-1433,-496,728),(28,3,3)))
    plug('Trunk_relay_blue',block((-1453.3,-440.5,697),(1.4,64,2)))
    plug(GOLD,cylinder((-1446,-399,692),(-1455,-399,692),6,6))
    plug(STEEL,ring((-1450,-399,692),X,6.7,1))
    plug(BLACK,block((-1440,-398,706),(13,20,47)))


def transaxle():
    case = batch(BOX,'Transaxle_E51_FlangeBosses')
    for y,s in [(139,1.016),(241,1.019),(343,.969)]:
        for x,z in [(-112,-94),(-57,-86),(8,-99),(60,-82),(87,-65),(99,15)]:
            p = np.array([-1038+x*s,y,414+z*s])
            case(CAST,cylinder(p-10*Y,p+5*Y,9.6))
            case(STEEL,cylinder(p+5*Y,p+6.6*Y,8.35))
            case(GOLD,cylinder(p+6.5*Y,p+11.5*Y,6.2,6))
            case(STEEL,ring(p+11.4*Y,Y,3.1,.47,16))
    for x,y,z in [(-1007,278,318),(-1120,188,326),(-965,170,338)]:
        p = np.array([x,y,z])
        case(CAST,cylinder(p+14*Z,p-4*Z,12))
        case(GOLD,cylinder(p-4*Z,p-6*Z,10.6))
        case(STEEL,cylinder(p-6*Z,p-11*Z,8.75,6))
    for x,y in [(-1029,65),(-1021,100)]:
        case(STEEL,cylinder((x,y,279),(x,y,266),6.1))
        case(GOLD,ring((x,y,274),Z,6.1,.8))
        case(STEEL,cylinder((x,y,270),(x,y,265),6.7,6))
    # Machined lands concentric with each gear web. The axial dog rings and
    # quadrant forks follow the existing E51 synchronizer grooves.
    pairs = [(161,14,46,20),(204,20,40,19),(233,25,35,20),(277,30,30,18),(327,34,26,17)]
    for idx,(y,a,b,width) in enumerate(pairs):
        lands = batch(BOX,'Transaxle_Internal_Gear'+str(idx+1)+'_Lands')
        for x,z,teeth in [(-1019,418,a),(-1075,381,b)]:
            web = (math.hypot(56,37)/60)*(teeth-2.3)*.83
            if web<13: continue
            for sign in (-1,1):
                p = np.array([x,y+sign*width/2,z])
                lands(STEEL,ring(p,Y,web-.88,.71,64))
                lands(BLACK,ring(p,Y,web-2,.35,64))
                lands(STEEL,ring(p,Y,11.9,.56,40))
    for x,y,z,r,tag in [(-1075,182,381,25,'12'),(-1019,255,418,22,'34'),(-1019,349,418,21,'5')]:
        fork = batch(BOX,'Transaxle_Internal_Synchro'+tag+'_Fork')
        for a in np.linspace(-1.28,1.28,25):
            p = np.array([x+r*math.sin(a),y,z+r*math.cos(a)])
            fork(GOLD,cylinder(p-1.42*Y,p+1.42*Y,1.65,8))
        fork(CAST,sweep([(x+(r+3.3)*math.sin(a),y,z+(r+3.3)*math.cos(a))
                        for a in np.linspace(-1.28,1.28,12)],2.65))
        guide = 451 if tag=='12' else 470
        fork(CAST,block((x,y,(guide+z+r)/2),(9,6,guide-z-r)))
        fork(CAST,cylinder((x,y-6,guide),(x,y+6,guide),7))
        if tag != "5":  # Third through fifth share the upper guide.
            fork(STEEL,cylinder((x,148 if tag=='12' else 220,guide),(x,218 if tag=='12' else 361,guide),4.6))
        fork(BLACK,cylinder((x,y,guide+6),(x,y,guide+8.5),3.2,6))


def restore_trim_uvs(doc, binary):
    # The unibody and luggage trim use texture sets indexed at -1 on meshes
    # without coordinates. Map them in physical millimetres. An oblique axis
    # keeps the vinyl grain continuous around the door and luggage box corners.
    for index in (8,32):
        m = doc['materials'][index]
        size = m['extras']['tile_mm']
        assert m['pbrMetallicRoughness']['baseColorTexture'].pop('texCoord') == -1
        if 'normalTexture' in m:
            assert m['normalTexture'].pop('texCoord') == -1
        for mesh in doc['meshes']:
            for prim in mesh['primitives']:
                if prim.get('material') != index:
                    continue
                ext = prim['extensions']['KHR_draco_mesh_compression']
                view = doc['bufferViews'][ext['bufferView']]
                start = view.get('byteOffset',0)
                dec = DracoPy.decode(bytes(binary[start:start+view['byteLength']]))
                u,v = (X+.63*Z,Y-.71*Z) if index==8 else (X-.62*Y,Z+.7*Y)
                attrs = {'TEXCOORD_0':dec.points @ np.stack((u,v),axis=1)*(18/size)}
                if 'normalTexture' in m:
                    T = trimesh.unitize(np.cross(v,dec.normals))
                    sign = np.where(T@u<0,-1.,1.)
                    attrs['TANGENT'] = np.column_stack((T*sign[:,None],sign))
                for name,values in attrs.items():
                    blob = values.astype('<f4').tobytes()
                    prim['attributes'][name] = len(doc['accessors'])
                    doc['accessors'].append(dict(bufferView=len(doc['bufferViews']),componentType=5126,
                                                 count=len(values),type='VEC'+str(values.shape[1])))
                    doc['bufferViews'].append(dict(buffer=0,byteOffset=len(binary),byteLength=len(blob),target=34962))
                    binary.extend(blob)


def write(src,dst):
    data = src.read_bytes()
    size = struct.unpack_from('<I',data,12)[0]
    doc = json.loads(data[20:20+size])
    binary = bytearray(data[28+size:])
    restore_trim_uvs(doc, binary)
    names = {node['name']:node for node in doc['nodes']}
    retain_boots(doc,binary,names["MR2_Eng_Ignition_Spark_Wire_Red"])
    mats = {m['name']:i for i,m in enumerate(doc['materials'])}
    for (pivot,name,material),parts in groups.items():
        mesh = trimesh.util.concatenate(parts)
        mesh = trimesh.graph.smooth_shade(mesh,angle=math.radians(42))
        points = np.ascontiguousarray(mesh.vertices[:,[0,2,1]]*[1,1,-1]/18)
        normals = np.ascontiguousarray(mesh.vertex_normals[:,[0,2,1]]*[1,1,-1])
        blob = DracoPy.encode(points,mesh.faces.astype(np.uint32),normals=normals,quantization_bits=16,
                              normal_quantization_bits=12,compression_level=7)
        decoded = DracoPy.decode(blob)
        base = len(doc['accessors'])
        doc['accessors'].extend([
            dict(componentType=5126,count=len(decoded.points),type='VEC3',min=decoded.points.min(0).tolist(),max=decoded.points.max(0).tolist()),
            dict(componentType=5126,count=len(decoded.points),type='VEC3'),
            dict(componentType=5123 if len(decoded.points)<65535 else 5125,count=decoded.faces.size,type='SCALAR')])
        ids = {['POSITION','NORMAL'][a['attribute_type']]:a['unique_id'] for a in decoded.attributes}
        extension = dict(attributes=ids,bufferView=len(doc['bufferViews']))
        doc['bufferViews'].append(dict(buffer=0,byteOffset=len(binary),byteLength=len(blob)))
        binary.extend(blob+bytes(-len(blob)%4))
        primitive = dict(attributes=dict(POSITION=base,NORMAL=base+1),indices=base+2,material=mats['Mat_'+material],
                         extensions={'KHR_draco_mesh_compression':extension})
        parent = names[pivot]
        parent['children'].append(len(doc['nodes']))
        doc['nodes'].append(dict(name=name,mesh=len(doc['meshes']),translation=(-np.array(parent['translation'])).tolist()))
        doc['meshes'].append(dict(name=name,primitives=[primitive]))
    doc['buffers'][0]['byteLength']=len(binary)
    head=json.dumps(doc,separators=(',',':'),ensure_ascii=False).encode()
    head+=b' '*(-len(head)%4)
    dst.write_bytes(struct.pack('<4sIII4s',b'glTF',2,28+len(head)+len(binary),len(head),b'JSON')+head+struct.pack('<I4s',len(binary),b'BIN\0')+binary)
    print(len(groups),'new batches')


if __name__=='__main__':
    engine()
    relay()
    transaxle()
    write(*map(Path,sys.argv[1:]))
