"""Fair the painted outer panels and glazing on a Draco glTF before contact baking.

Usage: python3 fair-panels.py input.glb output.glb
Dependencies: numpy, scipy, DracoPy. Output statistics are in full-size millimetres.
"""
import json
import re
import struct
import sys
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
import DracoPy

FINISH = re.compile(r'Flamenco Black Pearl|Rallye Red clear coat|Mat_(Rapid_Red_Paint|Torch_Red_GKZ|Boost_Blue_B637P|Body_Paint|Gentian_Blue_Metallic|Lugano_Blue_Q5G|Deep_Blue_Metallic_PPSB|Super_Red_3E5)')
GLASS = re.compile(r'Smoke blue-green glass|Mat_(Automotive_Glass|Fixed_Quarter_Glass|Rear_Window_Smoke|Privacy_Glass|Roof_Glass|Windshield_Glass|Door_Glass|Rear_Privacy_Glass|Quarter_Glass|Glass_(Door|Hatch|Windshield))')
DRACO = 'KHR_draco_mesh_compression'


def unit(v):
    return v / np.maximum(1e-12, np.linalg.norm(v, axis=1, keepdims=True))


def dot(a,b):
    return np.einsum('ij,ij->i',a,b)


def fair(pos, normals, faces, glass):
    # Work on actual edges only. Lock borders, hard folds and the ends of thin
    # triangles, keeping slots, badges, arch lips and panel gaps in place.
    size = len(pos)
    edges = np.vstack([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]])
    a,b = np.sort(edges.astype(np.int64),axis=1).T
    ids, counts = np.unique(a*size+b,return_counts=True)
    i,j = np.divmod(ids,size)
    fixed = np.zeros(size,bool)
    lengths = np.linalg.norm(pos[j]-pos[i],axis=1)
    bend = np.linalg.norm(normals[i]-normals[j],axis=1)
    lock = (counts!=2)|(bend>.26)|(lengths<.08)
    fixed[i[lock]]=True
    fixed[j[lock]]=True
    # Suppress diffusion around high curvature edges. The local linear fit
    # compensates for asymmetric sample spacing on triangulated surfaces.
    weight = np.exp(-(bend/.145)**2 - (lengths/52.)**2)
    i,j,w = np.r_[i,j], np.r_[j,i], np.r_[weight,weight]
    delta = pos[j]-pos[i]
    axis = np.eye(3)[np.argmin(np.abs(normals),axis=1)]
    u = unit(np.cross(normals,axis))
    v = np.cross(normals,u)
    x,y = dot(delta,u[i]),dot(delta,v[i])
    def total(value):
        return np.bincount(i,w*value,minlength=size)
    a,b,c = total(x*x)+1.,total(x*y),total(y*y)+1.
    d,e = total(x),total(y)
    det = a*c-b*b
    w *= np.clip(1 - ((c*d-b*e)/det)[i]*x - ((a*e-b*d)/det)[i]*y,0,2)
    w /= np.maximum(3.,np.bincount(i,w,minlength=size))[i]
    smooth = csr_matrix((w,(i,j)),shape=(size,size))
    strength = np.asarray(smooth.sum(axis=1))
    normal = normals.copy()
    p = pos.copy()
    for _ in range(10):
        normal = unit(normal+.58*(smooth@normal-strength*normal))
        normal[fixed] = normals[fixed]
        # Along an ideal arc the chord is perpendicular to the average of
        # its endpoint normals. Correct only the residual in the normal direction.
        midpoint = (normal[i]+normal[j])*.5
        height = dot(p[j]-p[i],midpoint)
        step = np.bincount(i,w*height,minlength=size)
        distance = dot(p-pos,normals)+.49*step
        distance[fixed]=0
        limit = .42 if glass else 1.65
        p = pos+np.clip(distance,-limit,limit)[:,None]*normals
    # Guard against inversions on tiny sliver faces.
    def face_normals(points):
        a,b,c = points[faces].transpose(1,0,2)
        return np.cross(b-a,c-a)
    original = face_normals(pos)
    for _ in range(6):
        bad = dot(original,face_normals(p)) < .5*dot(original,original)
        if not bad.any():break
        p[faces[bad]]=pos[faces[bad]]
    if np.any(dot(original,face_normals(p)) < 0):
        p = pos
    def ripple(n):
        return np.linalg.norm(smooth@n-strength*n,axis=1)[~fixed]
    return p,normal,ripple(normals),ripple(normal)


def run(src,dst):
    raw = src.read_bytes()
    size = struct.unpack_from('<I',raw,12)[0]
    doc = json.loads(raw[20:20+size])
    binary = raw[28+size:]
    blobs = []
    for view in doc['bufferViews']:
        offset = view.get('byteOffset',0)
        blobs.append(binary[offset:offset+view['byteLength']])
    scale = 1000 if max(max(a['max'])-min(a['min']) for a in doc['accessors'] if a['type']=='VEC3' and 'max' in a)<12 else 18
    metrics = []
    done = set()
    for m in doc['meshes']:
        for p in m['primitives']:
            material = doc['materials'][p.get('material',0)]['name']
            glass = bool(GLASS.search(material))
            ext = p.get('extensions',{}).get(DRACO)
            if not (glass or FINISH.search(material)) or not ext:continue
            view = ext['bufferView']
            if view in done or doc['accessors'][p['attributes']['POSITION']]['count'] < 800: continue
            mesh = DracoPy.decode(blobs[view])
            if mesh.normals is None or np.ptp(mesh.points,axis=0).max()*scale < 200:continue
            orig = mesh.points.astype(float)*scale
            points,normals,before,after = fair(orig,unit(mesh.normals.astype(float)),mesh.faces,glass)
            if not before.size or before.mean()<1e-5:continue
            extras = {k:mesh.get_attribute_by_unique_id(v)['data'] for k,v in ext['attributes'].items() if k not in ('NORMAL','POSITION')}
            packed = DracoPy.encode(np.ascontiguousarray(points/scale), mesh.faces, normals=np.ascontiguousarray(normals),
                quantization_bits=18, normal_quantization_bits=13, compression_level=7, generic_attributes=extras or None)
            decoded = DracoPy.decode(packed)
            if len(decoded.faces)!=len(mesh.faces):
                packed = DracoPy.encode(np.ascontiguousarray(points/scale), mesh.faces, normals=np.ascontiguousarray(normals),
                    quantization_bits=18, normal_quantization_bits=13, compression_level=7, generic_attributes=extras or None, preserve_order=True)
                decoded = DracoPy.decode(packed)
                assert np.array_equal(decoded.faces, mesh.faces)
            ext['attributes'] = {a['name'] or {0:'POSITION',1:'NORMAL'}[a['attribute_type']]:a['unique_id'] for a in decoded.attributes}
            assert set(p['attributes'])==set(ext['attributes'])
            for k,accessor in p['attributes'].items():
                a = doc['accessors'][accessor]
                a['count']=len(decoded.points)
                if k=='POSITION':
                    a['min']=decoded.points.min(0).tolist()
                    a['max']=decoded.points.max(0).tolist()
            indices = doc['accessors'][p['indices']]
            if 'max' in indices: indices['max']=[int(decoded.faces.max())]
            blobs[view]=packed
            done.add(view)
            metrics.append((np.linalg.norm(points-orig,axis=1),before,after))
    result = bytearray()
    for v,b in zip(doc['bufferViews'],blobs):
        v.update(byteOffset=len(result),byteLength=len(b))
        result.extend(b)
        result.extend(bytes(-len(result)%4))
    doc['buffers'][0]['byteLength']=len(result)
    head=json.dumps(doc,separators=(',',':'),ensure_ascii=False).encode()
    head+=b' '*(-len(head)%4)
    dst.write_bytes(struct.pack('<4sIII4s',b'glTF',2,28+len(head)+len(result),len(head),b'JSON')+head+struct.pack('<I4s',len(result),b'BIN\0')+result)
    moves,old,new = [np.concatenate(a) for a in zip(*metrics)]
    print(src.name,len(metrics),'primitives',len(moves),'vertices','change mm p95/max',np.percentile(moves,[95,100]),'local normal variation',old.mean(),new.mean(),flush=True)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
