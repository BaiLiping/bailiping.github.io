"""Bake local contact shading after the model build. No conversion of the Draco meshes.

Run python3 bake-contact.py input.glb output.glb with numpy scipy embreex DracoPy.
Each sample is the cosine-weighted fraction of nearby geometry within an assembly.
Use a short falloff to avoid baking the shadow of a door, lid or case onto the
contents when a visitor removes it. Cabin, drivetrain and gearbox are separate.
"""
from pathlib import Path
import json
import re
import struct
import sys
import DracoPy
import numpy as np
from scipy.spatial.transform import Rotation
from embreex.rtcore_scene import EmbreeScene
from embreex.mesh_construction import TriangleMesh


def matrix(node):
    if 'matrix' in node:
        return np.array(node['matrix']).reshape(4,4).T
    m = np.eye(4)
    m[:3,:3] = Rotation.from_quat(node.get('rotation', [0,0,0,1])).as_matrix() * node.get('scale', 1)
    m[:3,3] = node.get('translation', 0)
    return m


def group(path):
    if re.search(r'Engine_Lid|Body_Assembly|WheelSpin|Pivot_Corner',path):
        return None
    if re.search('Interior_Cabin|/Interior/|/Seat(Left|Right)/|/Dashboard/|/Steering/|/Console/',path):
        return 'cabin'
    if re.search('Gearset|TSC_PDK_(?:Gear|Shaft|Clutch|EMotor|Diff)|GT3_MT_(?:Gear|InputShaft|OutputShaft|Clutch|Bearing|Selector|Reverse|Final)|Transaxle_Internal|/MT_(?:Gear|Shaft|Bearing|Selector)|Internal_Gear|Reduction_Gear|Diff_Gear',path,re.I):
        return 'gears'
    if re.search('Transaxle|Transmission|Pivot_Drivetrain|Front_Drive|Rear_Drive|PDK|Gearbox|/Pivot_Clutch',path,re.I):
        return 'drive'
    if re.search('Engine|Powertrain|Inverter|/Battery/|Intake|Radiator|Ignition|/CylinderHead/',path,re.I):
        return 'engine'


def trace(vertices, normals, triangles, reach):
    scene = EmbreeScene()
    geometry = TriangleMesh(scene, vertices, triangles)
    normals /= np.maximum(1e-8, np.linalg.norm(normals,axis=1,keepdims=True))
    origins = vertices + normals * (.009 * reach)
    visibility = np.zeros(len(vertices), dtype=np.float32)
    weights = np.zeros_like(visibility)
    # Equal-area Fibonacci directions on a sphere. Project on each vertex hemisphere.
    for i in range(64):
        z = (i+.5)/32 - 1
        radius = np.sqrt(1-z*z)
        angle = i * 2.39996323
        direction = np.array([radius*np.cos(angle),radius*np.sin(angle),z],dtype=np.float32)
        w = np.einsum('ij,j->i', normals, direction)
        mask = w > 0
        dist = scene.run(origins[mask], direction.reshape(1,3), dists=float(reach), query='DISTANCE')
        weights[mask] += w[mask]
        visibility[mask] += w[mask] * (1-dist/reach)**2
    occlusion = visibility / np.maximum(weights, .00001)
    # Gentle adjacency filter only along connected faces, never across seams.
    i, j, k = triangles.T
    count = np.bincount(triangles.ravel(),minlength=len(occlusion))
    total = sum(np.bincount(a,occlusion[b]+occlusion[c],minlength=len(count))
                for a,b,c in ((i,j,k),(j,k,i),(k,i,j)))
    return np.clip(.77*occlusion + .115*total/np.maximum(count,1),0,1)


def bake(src, dst):
    data = src.read_bytes()
    size = struct.unpack_from('<I',data,12)[0]
    doc = json.loads(data[20:20+size])
    binary = bytearray(data[28+size:])
    assert not any('_CONTACT' in p['attributes'] for m in doc['meshes'] for p in m['primitives'])
    sets = {}
    seen = set()

    def visit(index, parent, path):
        node = doc['nodes'][index]
        world = parent @ matrix(node)
        path += '/' + node.get('name','')
        for child in node.get('children',[]):
            visit(child,world,path)
        key = group(path)
        if not key or 'mesh' not in node or node['mesh'] in seen:
            return
        seen.add(node['mesh'])
        for prim in doc['meshes'][node['mesh']]['primitives']:
            ext = prim.get('extensions',{}).get('KHR_draco_mesh_compression')
            if not ext or 'NORMAL' not in prim['attributes']:
                continue
            view = doc['bufferViews'][ext['bufferView']]
            offset = view.get('byteOffset',0)
            mesh = DracoPy.decode(bytes(binary[offset:offset+view['byteLength']]))
            if mesh.normals is None or not len(mesh.faces):
                continue
            points = mesh.points @ world[:3,:3].T + world[:3,3]
            normals = mesh.normals @ np.linalg.inv(world[:3,:3])
            assert doc['accessors'][prim['attributes']['POSITION']]['count'] == len(points)
            sets.setdefault(key,[]).append((prim,points,normals,mesh.faces))

    for root in doc['scenes'][doc.get('scene',0)]['nodes']:
        visit(root,np.eye(4),'')
    extent = max(max(a['max'])-min(a['min']) for a in doc['accessors'] if a['type']=='VEC3' and 'max' in a)
    units = 1 if extent < 12 else 1000/18
    for name,pieces in sets.items():
        starts = np.cumsum([0]+[len(v) for _,v,_,_ in pieces])
        faces = np.vstack([part[3]+start for part,start in zip(pieces,starts)]).astype(np.int32)
        positions = np.vstack([p[1] for p in pieces]).astype(np.float32)
        normals = np.vstack([p[2] for p in pieces]).astype(np.float32)
        reach = {'cabin':.088,'drive':.042,'engine':.048,'gears':.015}[name] * units
        contact = trace(positions,normals,faces,reach)
        assert np.isfinite(contact).all()
        print(name,len(contact),'mean occlusion',round(float(contact.mean()),3),flush=True)
        for (prim,*_),lo,hi in zip(pieces,starts,starts[1:]):
            values = contact[lo:hi]
            if values.max() < .025: continue
            # FLOAT maintains 4-byte alignment for independent vertex streams.
            prim['attributes']['_CONTACT'] = len(doc['accessors'])
            doc['accessors'].append(dict(bufferView=len(doc['bufferViews']),componentType=5126,count=len(values),type='SCALAR'))
            blob = values.astype('<f4').tobytes()
            doc['bufferViews'].append(dict(buffer=0,byteOffset=len(binary),byteLength=len(blob),target=34962))
            binary.extend(blob)
    doc['buffers'][0]['byteLength'] = len(binary)
    raw = json.dumps(doc,separators=(',',':'),ensure_ascii=False).encode()
    raw += b' '*(-len(raw)%4)
    header = struct.pack('<4sIII4s',b'glTF',2,28+len(raw)+len(binary),len(raw),b'JSON')
    dst.write_bytes(header+raw+struct.pack('<I4s',len(binary),b'BIN\0')+binary)


if __name__ == '__main__':
    bake(*map(Path,sys.argv[1:]))
