"""Recess only the blind lower ledges of the original engine bay.

The old engine sat inside two closed shelves. Opening the engine bay above
508 mm alone leaves the compressor, part of the header and the converted
exhaust behind a solid red sheet. Keep every exterior face and the original
two-channel visibility field at full precision on the surrounding bodywork.
"""
import DracoPy
from shapes import *

# Car mm. The corners stop inside the continuous wheelhouse liners.
RECESSES=[
    ((-850.0,-519.,156.),(-717.,519.,508.6)),
    ((-1216.,-600.,611.),(-1072.,-448.,740.)),
    ((-1216.,448.,611.),(-1072.,600.,740.)),
    ((-1799.,-533.,183.),(-1368.,533.,452.)),
]


def trim(vertices,faces,lo,hi):
    """Clip only intersected triangles. Carry the original normals and both
    visibility channels barycentrically at the new silhouette.
    """
    t=vertices[faces,:3]
    outside=np.any((t.max(1)<=lo)|(t.min(1)>=hi),axis=1)
    inside=np.all((t.min(1)>=lo)&(t.max(1)<=hi),axis=1)
    v=vertices.tolist()
    tris=faces[outside].tolist()
    count=len(faces)
    for tri in faces[~inside&~outside]:
        piece=vertices[tri]
        for ax,s,bound in [(k,s,lo[k] if s>0 else hi[k]) for k in range(3) for s in (1,-1)]:
            if len(piece)<3:break
            signed=(piece[:,ax]-bound)*s
            if signed.min()>=0:continue
            inner,outer=[],[]
            for k,point in enumerate(piece):
                if (signed[k]>=0)!=(signed[k-1]>=0):
                    w=signed[k]/(signed[k]-signed[k-1])
                    split=point*(1-w)+piece[k-1]*w
                    inner.append(split)
                    outer.append(split)
                (inner if signed[k]>=0 else outer).append(point)
            if len(outer)>=3:
                start=len(v)
                v.extend(outer)
                tris.extend([start,start+j,start+j+1] for j in range(1,len(outer)-1))
            piece=np.array(inner)
    verts=np.array(v)
    faces=np.array(tris)
    areas=trimesh.triangles.area(verts[faces,:3])
    faces=faces[(areas>1.e-6) | (np.arange(len(faces))<outside.sum())]
    keep,indices=np.unique(faces.ravel(),return_inverse=True)
    assert len(tris)>count*.90
    return verts[keep],indices.reshape(-1,3).astype('uint32')


def postprocess(doc,binary):
    from scipy.spatial import cKDTree
    name='MR2_Body_Shell_Unibody_Super_Red_3E5'
    n=next(n for n in doc['nodes'] if n['name']==name)
    p,=doc['meshes'][n['mesh']]['primitives']
    e=p['extensions']['KHR_draco_mesh_compression']
    v=doc['bufferViews'][e['bufferView']]
    k=v['byteOffset']
    raw=DracoPy.decode(bytes(binary[k:k+v['byteLength']]))
    pos=raw.points[:,[0,2,1]]*[18.,-18.,18.]
    studio=next(a['data'] for a in raw.attributes if a['name']=='_STUDIO_VISIBILITY')
    v=np.hstack([pos,raw.normals,studio])
    f=raw.faces
    for low,high in RECESSES:
        v,f=trim(v,f,low,high)
    gltf=v[:,[0,2,1]]*[1.,1.,-1.]/18.
    normals=np.ascontiguousarray(trimesh.unitize(v[:,3:6]))
    field=np.ascontiguousarray(v[:,6:8])
    blob=DracoPy.encode(np.ascontiguousarray(gltf),f,normals=normals,
                generic_attributes={'_STUDIO_VISIBILITY':field},
                quantization_bits=22,normal_quantization_bits=16,compression_level=7)
    result=DracoPy.decode(blob)
    xyz=result.points[:,[0,2,1]]*[18.,-18.,18.]
    retain=np.ones(len(pos),dtype=bool)
    for low,high in RECESSES:
        retain &= ~np.all((pos>=low)&(pos<=high),axis=1)
    err=cKDTree(xyz).query(pos[retain])[0]
    assert err.max()<.002, np.max(err)
    print(f'Body clearance: {retain.sum()} protected vertices, max drift {err.max():.6f} mm')
    assert result.faces.size==f.size and len(result.points)<65536
    e['bufferView']=len(doc['bufferViews'])
    e['attributes']={a['name'] or ('POSITION','NORMAL')[a['attribute_type']]:a['unique_id']
                                    for a in result.attributes}
    doc['bufferViews'].append(dict(buffer=0,byteOffset=len(binary),byteLength=len(blob)))
    binary.extend(blob+bytes(-len(blob)%4))
    doc['accessors'][p['indices']]['count']=result.faces.size
    for index in p['attributes'].values():doc['accessors'][index]['count']=len(xyz)
    doc['accessors'][p['attributes']['POSITION']].update(
        min=result.points.min(0).tolist(),max=result.points.max(0).tolist())


def build(g):
    key='MR2_EngineBay_Separators'
    add=lambda mat,m:g.part(key,mat,m,BODY)
    # Back of the lower cabin bulkhead. Only the inboard faces are new.
    add('black',box((-715.4,0,346.5),(1.6,1044,325),.7,1))
    add('black',box((-1583,0,453.3),(434,1070,3.8),1.8,1))
    for sign in (-1,1):
        add('black',box((-782,sign*520,346.5),(134,2.,325),.9,1))
        add('black',box((-1583,sign*534,358.5),(434,2.,191),.9,1))
    # Backing to the four valance slots, behind the muffler.
    add('black',box((-1800,0,389),(2.,1067,131),.85,1))
