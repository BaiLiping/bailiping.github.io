"""Rebuild the AW11 mechanical assemblies inside the final, rigged exterior.

Usage: python3 rebuild.py BASE.glb OUTPUT.glb [--only accessories,trunk] [--rays 96]
The base is the site snapshot documented in README.md, not the 2026-11 lid study.
Reuses existing compressed surfaces and all existing joints outside these assemblies.
"""
import argparse
from collections import defaultdict
import io
import hashlib
import importlib
import json
from pathlib import Path
import struct
import time

import DracoPy
from shapes import ENGINE, BODY, BOX, np, trimesh, math

BASE = '4b932012aa36b69152c1acbbde41526c4b96f81e6737b30c605a9658fc9782d7'
SOURCES = {
    'accessories': ('MR2_Eng_TimingCover_', 'MR2_Eng_Supercharger_', 'MR2_Eng_Alternator_'),
    'longblock': ('MR2_Eng_4AGZE_',),
    'flywheel': ('MR2_Eng_Clutch_',),
    'exhaust': ('MR2_Exh_Header_', 'MR2_Exh_Muffler_', 'MR2_Exh_Pipe_'),
    'clearance': (),
    'camshafts': ('MR2_Eng_ValveCover_', 'MR2_Eng_Ignition_'),
    'charge': ('MR2_Eng_Intercooler_', 'MR2_Eng_Intake_', 'MR2_Eng_ChargePipe_'),
    'induction': ('MR2_Eng_IntakePlenum_', 'MR2_Eng_ThrottleCable_', 'MR2_Eng_Vacuum_'),
    'looms': ('MR2_Eng_Battery_', 'MR2_Eng_Harness_', 'MR2_Eng_Coolant_'),
    'battery': (),
    'cooling': (),
    'support': (),
    'underlid': ('MR2_EngineLid_EngineLid_Notice', 'MR2_EngineLid_Bolt_Hardware_St',
                 'MR2_EngineLid_Tire_Rubber'),
    'surround': ('MR2_Body_Shell_Aero_Matte_Black', 'MR2_Body_Shell_Bolt_Black_Oxide',
                 'MR2_Body_Shell_Bolt_Hardware_St', 'MR2_Body_Shell_Tire_Rubber'),
    'rear_chassis': (),
    'transaxle': ('MR2_Transaxle_E51_', 'MR2_Transaxle_Oil_', 'MR2_Drivetrain_Axle_'),
    'trunk': ('MR2_Trunk_HarnessRelay_',),
}
# The main glTF scene opens with the owner's twincharged configuration.
# Keep the displaced hardware in a second scene. The browser reattaches
# those batches when showing the 1988 auction photos or the SC12-only setup.
CONVERSION = ('turbo', 'turbo_exhaust', 'meter', 'twin', 'lubrication')
SOURCES.update({name: () for name in CONVERSION})
REFERENCE_ONLY = ('MR2_Exh_Header_', 'MR2_Eng_Intercooler_', 'MR2_Eng_Intake_ChargeElbow',
                  'MR2_Eng_Intake_AirMeter', 'MR2_Eng_Supercharger_Discharge',
                  'MR2_Eng_Intake_Boot', 'MR2_Eng_Harness_AirMeter_Connector')
TWIN_ONLY = ('MR2_Eng_Turbo_', 'MR2_Eng_Twin_', 'MR2_Exh_Turbo_')


PALETTE = {
    # sRGB metal colours, metallic and roughness. Separate materials for the
    # sand-cast parts, stamped/plated hardware and satin-painted twin covers.
    'alloy': ('#c7c7c4', .75, .36), 'cast': ('#a6a6a2', .67, .55),
    'steel': ('#bbbdbf', .88, .31), 'zinc': ('#b9b296', .76, .35),
    'chrome': ('#e1e3e5', .93, .22), 'gold': ('#c3a360', .72, .34),
    'iron': ('#5b5b59', .68, .55), 'black': ('#1c1d20', .33, .39),
    'plastic': ('#25262a', .04, .39), 'rubber': ('#202125', .01, .61),
    'hose': ('#303035', .01, .53), 'ivory': ('#e1d7b7', 0., .45),
    'red': ('#eb3222', .0, .39), 'blue': ('#295376', .04, .4),
    'green': ('#138351', .01, .41), 'white': ('#eeeae1', .01, .45),
    'orange': ('#c86437', 0., .43), 'yellow': ('#f4b527', 0., .46),
    'copper': ('#bf7043', .81, .38), 'paint': ('#d91712', .04, .24),
}


def srgb(code):
    c = np.array(list(bytes.fromhex(code.lstrip('#'))))/255.
    return np.where(c <= .04045, c/12.92, ((c+.055)/1.055)**2.4).tolist()


def contact(parts, rays, receivers=None):
    """Cosine-weighted visibility from the actual surfaces, with a second
    broader falloff for the warm, shaded recesses of the installed assembly.
    The rest of the car is excluded so a removed part is never silhouetted.
    """
    from embreex.rtcore_scene import EmbreeScene
    from embreex.mesh_construction import TriangleMesh
    starts = np.cumsum([0]+[len(m.vertices) for m in parts])
    pos = np.vstack([m.vertices for m in parts]).astype('f')
    normals = np.vstack([m.vertex_normals for m in parts]).astype('f')
    tri = np.vstack([m.faces+i for m,i in zip(parts,starts)]).astype('i')
    scene = EmbreeScene()
    accel = TriangleMesh(scene, pos, tri)
    if receivers is not None:
        # The reference pass includes shadow casters from the common engine
        # while paying the cost of the rays only for the displaced parts.
        end = starts[receivers]
        pos, normals = pos[:end], normals[:end]
        tri = tri[:sum(len(m.faces) for m in parts[:receivers])]
        starts = starts[:receivers+1]
    origin = pos + normals*.12
    num = np.zeros(len(pos), dtype='f')
    den = np.zeros_like(num)
    reach = 128
    for i in range(rays):
        z = (i+.5)*2/rays - 1
        radius, angle = np.sqrt(1-z*z), i*2.39996323
        d = np.array([radius*np.cos(angle),radius*np.sin(angle),z],dtype='f')
        w = np.einsum('ij,j->i', normals, d)
        mask = w > 0
        dist = scene.run(origin[mask],d[None,:],dists=float(reach),query='DISTANCE')
        proximity = (.68*np.maximum(0,1-dist/42)**2+.32*(1-dist/reach)**2)
        num[mask] += w[mask]*proximity
        den[mask] += w[mask]
    val = num / np.maximum(1e-8,den)
    i,j,k = tri.T
    count = np.bincount(tri.ravel(),minlength=len(val))
    adj = sum(np.bincount(a,val[b]+val[c],minlength=len(val)) for a,b,c in ((i,j,k),(j,k,i),(k,i,j)))
    val = np.clip(.81*val+.095*adj/np.maximum(count,1),0,1)
    assert np.isfinite(val).all()
    # Blender imports normalized byte custom attributes as integers. Like the
    # existing body, keep a true scalar with 8-bit precision in the stream.
    return np.split((np.rint(255*val)/255.).astype(np.float32)[:,None],starts[1:-1])


def prune(doc, binary, remove):
    """Filter the named leaves, compact indices and repack retained data without
    re-encoding a single original mesh. This rig contains no skins or clips."""
    assert not {'skins','animations'} & doc.keys()
    def compact(field, refs):
        items = doc[field]
        used = sorted({obj[k] for obj,k in refs})
        new = {old:i for i,old in enumerate(used)}
        for obj,k in refs:
            obj[k] = new[obj[k]]
        doc[field] = [items[i] for i in used]
    refs = []
    for node in doc['nodes'] + doc['scenes']:
        field = 'children' if 'children' in node else 'nodes'
        if field in node:
            group = [i for i in node[field] if not remove(doc['nodes'][i]['name'])]
            if group:
                node[field] = group
                refs.extend((group,i) for i in range(len(group)))
            else:
                del node[field]
    compact('nodes', refs)
    compact('meshes', [(n,'mesh') for n in doc['nodes'] if 'mesh' in n])
    primitives = [p for m in doc['meshes'] for p in m['primitives']]
    compact('materials', [(p,'material') for p in primitives if 'material' in p])
    # Include the texture slots on the paint and clearcoat extensions. Retire
    # unused originals such as the small bitmap inside the engine lid.
    def texture_slots(obj):
        for key,value in obj.items():
            if not isinstance(value,dict):
                continue
            if key.endswith('Texture') and 'index' in value:
                yield value,'index'
            else:
                yield from texture_slots(value)
    compact('textures', [slot for m in doc['materials'] for slot in texture_slots(m)])
    compact('images', [(t,'source') for t in doc['textures']])
    compact('samplers', [(t,'sampler') for t in doc['textures'] if 'sampler' in t])
    refs = [(p['attributes'],k) for p in primitives for k in p['attributes']]
    compact('accessors', refs+[(p,'indices') for p in primitives])
    refs = [(p['extensions']['KHR_draco_mesh_compression'],'bufferView') for p in primitives]
    refs.extend((a,'bufferView') for a in doc['accessors']+doc['images'] if 'bufferView' in a)
    compact('bufferViews', refs)
    out = bytearray()
    for view in doc['bufferViews']:
        start = view.get('byteOffset',0)
        view['byteOffset'] = len(out)
        out.extend(binary[start:start+view['byteLength']])
        out.extend(bytes(-len(out)%4))
    return out


class Assembly:
    def __init__(self):
        self.palette = PALETTE.copy()
        self.parts = defaultdict(list)
        self.artwork = {}

    def print_surface(self, name, image, mesh, uv, pivot=ENGINE, metallic=.0, roughness=.47):
        """One sRGB print on a flat label or a finished round cable. UVs are glTF top-down."""
        assert len(uv)==len(mesh.vertices)
        mat = self.material(name[4:]+'_Print', '#ffffff', metallic, roughness)
        self.artwork[mat] = image, np.ascontiguousarray(uv, dtype=float)
        self.part(name, mat, mesh, pivot)


    def material(self, name, color, metallic, roughness):
        properties = (color,metallic,roughness)
        if name in self.palette and self.palette[name] != properties:
            raise ValueError(f'Conflicting material {name}')
        self.palette[name] = properties
        return name

    def part(self, name, material, mesh, pivot=ENGINE):
        assert name.startswith('MR2_') and material in self.palette, (name,material)
        assert np.isfinite(mesh.vertices).all() and len(mesh.faces), name
        self.parts[pivot,name,material].append(mesh)
        return mesh

    def export(self, src, dst, modules, rays):
        data = src.read_bytes()
        assert hashlib.sha256(data).hexdigest() == BASE, 'Use the unmodified base GLB'
        size = struct.unpack_from('<I',data,12)[0]
        doc = json.loads(data[20:20+size])
        drop = tuple(pref for m in modules for pref in SOURCES[m])
        old = [node['name'] for node in doc['nodes'] if node['name'].startswith(drop)]
        source_bytes = bytearray(data[28+size:])
        for name in modules:
            hook = getattr(importlib.import_module(name),'postprocess',None)
            if hook:
                hook(doc,source_bytes)
        binary = prune(doc, source_bytes, lambda s:s.startswith(drop))
        nodes = {n['name']:n for n in doc['nodes']}
        # Keep new components in the canonical car frame during modelling.
        # The rig includes moving panels underneath the body pivot.
        parents={doc['nodes'][i]['name']:n for n in doc['nodes'] for i in n.get('children',[])}
        def offset(name):
            node=nodes[name]
            assert 'rotation' not in node and 'matrix' not in node and 'scale' not in node
            pos=np.array(node.get('translation',[0.,0.,0.]))
            return pos+offset(parents[name]['name']) if name in parents else pos
        converted = 'twin' in modules
        spares = {}
        if converted:
            from twin import airflow
            doc['scenes'][0]['name']='AW11 Twincharged'
            doc['scenes'][0].setdefault('extras',{})['airflow']=airflow()
            doc['scenes'].append(dict(name='Supercharged reference parts',nodes=[]))
            for parent in (ENGINE, 'Pivot_Exhaust_System'):
                spares[parent]=dict(name='Reference_'+parent,translation=offset(parent).tolist(),
                                    extras=dict(mount=parent),children=[])
                doc['scenes'][1]['nodes'].append(len(doc['nodes']))
                doc['nodes'].append(spares[parent])
        mats = {}
        for key in sorted({mat for _,_,mat in self.parts}):
            col,metal,rough = self.palette[key]
            pbr = dict(baseColorFactor=[*srgb(col),1.],metallicFactor=metal,roughnessFactor=rough)
            if key in self.artwork:
                buf = io.BytesIO()
                self.artwork[key][0].save(buf,format='PNG',optimize=True)
                blob = buf.getvalue()
                pbr['baseColorTexture'] = dict(index=len(doc['textures']))
                doc['textures'].append(dict(source=len(doc['images'])))
                doc['images'].append(dict(mimeType='image/png',bufferView=len(doc['bufferViews']),name=key))
                doc['bufferViews'].append(dict(buffer=0,byteOffset=len(binary),byteLength=len(blob)))
                binary.extend(blob+bytes(-len(blob)%4))
            mats[key] = len(doc['materials'])
            doc['materials'].append(dict(name='AW11_'+key,pbrMetallicRoughness=pbr))
        groups = defaultdict(list)
        count = 0
        for key,pieces in self.parts.items():
            if key[2] in self.artwork:
                assert len(pieces) == 1
                m = pieces[0]
                groups[key[0]].append((key,m))
                count += len(m.faces)
                continue
            m = trimesh.util.concatenate(pieces)
            valid = m.area_faces > 1e-7
            if not valid.all():
                m.update_faces(valid)
                m.remove_unreferenced_vertices()
            m = trimesh.graph.smooth_shade(m, angle=math.radians(44),facet_minarea=None)
            _ = m.vertex_normals
            assert np.isfinite(m.vertex_normals).all()
            groups[key[0]].append((key,m))
            count += len(m.faces)
        print(f'{len(old)} old batches replaced by {len(self.parts)} batches, {count:,} triangles',flush=True)
        for parent,entries in groups.items():
            print(parent,len(entries),'batches,',sum(len(m.faces) for _,m in entries),'triangles',flush=True)
            if converted and rays and parent in spares:
                alt = [i for i,((_,name,_),_) in enumerate(entries) if name.startswith(REFERENCE_ONLY)]
                keep = [i for i in range(len(entries)) if i not in set(alt)]
                both = [i for i in keep if not entries[i][0][1].startswith(TWIN_ONLY)]
                shading=[None]*len(entries)
                for order,context in [(keep,[]),(alt,both)]:
                    if not order:continue
                    values=contact([entries[i][1] for i in order+context],rays,len(order))
                    for i,value in zip(order,values):shading[i]=value
            else:
                shading = contact([m for _,m in entries],rays) if rays else [None]*len(entries)
            for ((pivot,prefix,material),mesh),ao in zip(entries,shading):
                name = prefix if material in self.artwork else prefix + '_' + material
                assert name not in nodes, name
                verts = np.ascontiguousarray(mesh.vertices[:,[0,2,1]]*[1,1,-1]/18)
                norms = np.ascontiguousarray(mesh.vertex_normals[:,[0,2,1]]*[1,1,-1])
                attributes = {'_CONTACT':ao} if ao is not None else None
                blob = DracoPy.encode(verts,mesh.faces.astype('uint32'),normals=norms,
                                      tex_coord=self.artwork.get(material,(None,None))[1],
                                      tex_coord_quantization_bits=15,
                                      generic_attributes=attributes,quantization_bits=17,
                                      normal_quantization_bits=12,compression_level=7)
                check = DracoPy.decode(blob)
                accessor = doc['accessors']
                idx = len(accessor)
                accessor.append(dict(componentType=5123 if len(check.points)<65535 else 5125,
                                     count=check.faces.size,type='SCALAR'))
                attrs, ids = {}, {}
                for attr in check.attributes:
                    label = attr['name'] or {0:'POSITION',1:'NORMAL',3:'TEXCOORD_0'}[attr['attribute_type']]
                    ids[label] = attr['unique_id']
                    attrs[label] = len(accessor)
                    a = dict(componentType=5126,count=len(check.points),type='VEC3')
                    if label=='TEXCOORD_0':
                        a.update(type='VEC2')
                    if label=='POSITION':
                        a.update(min=check.points.min(0).tolist(),max=check.points.max(0).tolist())
                    if label=='_CONTACT':
                        a.update(type='SCALAR')
                    accessor.append(a)
                ext = dict(attributes=ids,bufferView=len(doc['bufferViews']))
                doc['bufferViews'].append(dict(buffer=0,byteOffset=len(binary),byteLength=len(blob)))
                binary.extend(blob+bytes(-len(blob)%4))
                prim = dict(attributes=attrs,indices=idx,material=mats[material],
                            extensions={'KHR_draco_mesh_compression':ext})
                node = dict(name=name,mesh=len(doc['meshes']),translation=(-offset(pivot)).tolist())
                parent_node=nodes[pivot]
                if converted:
                    if name.startswith(REFERENCE_ONLY):
                        parent_node=spares[pivot]
                        node['extras']=dict(powertrain='sc')
                    elif name.startswith(TWIN_ONLY):
                        node['extras']=dict(powertrain='twin')
                parent_node.setdefault('children',[]).append(len(doc['nodes']))
                doc['nodes'].append(node)
                doc['meshes'].append(dict(name=name,primitives=[prim]))
                nodes[name] = node
        if converted:
            assert all(p['children'] for p in spares.values())
        doc['buffers'][0]['byteLength'] = len(binary)
        head = json.dumps(doc,separators=(',',':'),ensure_ascii=False).encode()
        head += b' '*(-len(head)%4)
        dst.parent.mkdir(parents=True,exist_ok=True)
        dst.write_bytes(struct.pack('<4sIII4s',b'glTF',2,28+len(head)+len(binary),len(head),b'JSON')+
                        head+struct.pack('<I4s',len(binary),b'BIN\0')+binary)
        print(dst, dst.stat().st_size, hashlib.sha256(dst.read_bytes()).hexdigest())


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('base',type=Path)
    args.add_argument('output',type=Path)
    args.add_argument('--only',default=','.join(SOURCES))
    args.add_argument('--reference', action='store_true',help='Export the reference car alone')
    args.add_argument('--rays',type=int,default=192)
    opt = args.parse_args()
    start = time.monotonic()
    g = Assembly()
    mods = [m for m in opt.only.split(',') if not opt.reference or m not in CONVERSION]
    for mod in mods:
        assert mod in SOURCES
        importlib.import_module(mod).build(g)
        print(f'{mod} built in {time.monotonic()-start:.1f}s',flush=True)
    g.export(opt.base,opt.output,mods,opt.rays)
    print(f'Done in {time.monotonic()-start:.1f}s')
