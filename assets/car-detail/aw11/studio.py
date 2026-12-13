"""Build the full-size editable AW11 scene and render the actual viewer geometry.

blender --background --factory-startup --python-exit-code 1 --python scripts/aw11/studio.py -- \
    --model web/toyota_mr2_aw11_sc.glb --cameras references/gallery/cameras.json \
    --save output/toyota_mr2_aw11_sc_studio.blend --out output/studio --device OPTIX
"""
import sys
import re
import bpy
import hashlib
import json
import math
import argparse
from pathlib import Path
from mathutils import Matrix, Vector

SCALE=.018
B=Matrix.Rotation(math.pi/2,4,'X')
# Keep the flange, clutch, turbo, pressure bypass and starter on the long
# block. Intake and charge tubes are removable as a separate plumbing study.
DETACHED=re.compile(r'^MR2_(?:Exh_(?:Header_FourToTwo_|Turbo_Header)|Eng_(?!4AGZE_OilCooler|Battery|Coolant|Harness_(?!Starter)|Intercooler|Intake_AirMeter|Accessory_(?:ACGrommets|Leads|ACLines)|Ignition_Coil|ThrottleCable_(?:Actuator|Sheaths)|Supercharger_Discharge|Twin_(?:Intercooler|HotPipe|ColdPipe|Crossover|Inlet|MeterWire)))')
ASSEMBLED=re.compile(r'^MR2_(?:Exh_Turbo_Header|Eng_(?!4AGZE_OilCooler|Battery|Coolant|Harness_(?!Starter)|Accessory_(?:ACGrommets|Leads|ACLines)|Ignition_Coil|ThrottleCable_(?:Actuator|Sheaths)|Twin_(?:MeterWire|IntercoolerMount|InletSupport)))')
INDUCTION=re.compile(r'^MR2_(?:Exh_Turbo_Header|Eng_(?:Turbo_|Twin_(?!MeterWire|Oil|IntercoolerMount|InletSupport)|Intake_(?:ThrottleBody|ThrottleElbow)|Supercharger|IntakePlenum_CastRunners))')
# Eye, focus, focal length, f-stop, aspect. The studio works in metres.
VIEWS={
    'compressor': ((-1.03579, 0.40519, 0.509), (-0.79345, -0.05729, 0.39153), 53, 20, 1.22),
    'hot': ((-1.13798, -0.48583, 0.59153), (-0.78109, -0.07562, 0.39873), 53, 20, 1.3),
    'compressorWheel': ((-0.89329, 0.11619, 0.45328), (-0.80449, -0.00382, 0.41368), 57, 25.0, 1.23),
    'control': ((-1.24283, -0.30431, 0.30187), (-0.7937, -0.06627, 0.39889), 53, 20, 1.29),
    'system': ((.345,1.397,1.168),(-1.020,.022,.509),61,13.,1.43),
    'assembly': ((-2.485,-1.409,1.389),(-1.025,-.087,.512),56,14.,1.44),
    # Look up at the two distinct pipes on the inboard side of the cooler.
    'airpath': ((-3.38881,1.32604,-.09455),(-1.027,0,.615),80,18.,1.58),
    'turbo': ((-.041,.37,.617),(-.812,-.121,.47),53,15.,1.40),
    'loom-detail': ((-1.076,-.049,1.168),(-1.018,-.22,.731),50,15.,1.63),
    'connector': ((-.9665,.139,.5524),(-.866,.231,.455),44,22.,1.62),
    'meter': ((-1.503,.7169,.848),(-.791,.1659,.428),60,17.,1.37),
    'blower-case': ((-1.9104,-.7158,.8043),(-1.1984,-.2888,.5073),70,17.,1.42),
    'exhaust': ((-.155,.3635,.7733),(-.824,-.1135,.4703),51,16.,1.38),
    'harness': ((-1.9784,-.6543,1.9448),(-.9834,-.0743,.5928),47,16.,1.47),
    'plumbing': ((-.405,-1.578,1.308),(-1.061,-.053,.539),54,17.,1.36),
    'bypass': ((-1.6,.241,1.273),(-1.102,.035,.757),54,16.,1.52),
    'clutch': ((-1.394,1.415,1.033),(-1.050,-.046,.545),64,14.,1.23),
    'bay': ((-1.873,-.027,2.528),(-1.069,0,.75),54,13.,1.60),
    'ignition': ((-1.703,-.526,1.314),(-1.019,-.183,.738),64,14.,1.55),
    'drive': ((-1.996,-1.563,1.415),(-.989,-.156,.513),68,14.,1.18),
    'linkage': ((-1.546,.384,1.394),(-1.096,.008,.742),65,12.,1.54),
    'blower': ((-2.024,-.656,.788),(-1.218,-.244,.557),62,14.,1.6),
    'manifold': ((-.002,-1.597,1.232),(-1.033,-.185,.481),65,13.,1.23),
    'overhead': ((-1.427,-.001,2.685),(-1.094,0,.747),57,13.,1.78),
    'ports': ((-1.766,1.241,1.102),(-1.023,-.142,.514),59,14.,1.29),
    'loom': ((-1.646,-.501,1.674),(-1.184,-.251,.701),60,15.,1.45),
    'wiring': ((-1.957,-.444,1.285),(-1.131,-.225,.613),52,16.,1.45),
    'rear': ((-4.085,-1.734,2.72),(-1.043,0,.61),44,10.,1.36),
}

def collection(name):
    col=bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(col)
    return col

def view_camera(name):
    data=bpy.data.cameras.new(name)
    ob=bpy.data.objects.new(name,data)
    data.display_size=.042
    data.clip_start=.005
    data.clip_end=220.
    data.sensor_fit='HORIZONTAL'
    data.sensor_width=36.
    return ob

def gallery(file):
    col=collection('Reference cameras')
    for key,entry in json.loads(file.read_text()).items():
        v=entry['solved']
        ob=view_camera(key)
        col.objects.link(ob)
        ob.matrix_world=B@Matrix([v['matrixWorld'][i:i+4] for i in range(0,16,4)]).transposed()
        ob.location*=SCALE
        ob.data.lens=36*v['fx']/v['width']
        ob.data.shift_x=.5-v['cx']/v['width']
        ob.data.shift_y=(v['cy']-.5*v['height'])/v['width']
        ob['width']=v['width']
        ob['height']=v['height']
        ob['view_id']=key
        viewer=entry['viewer']
        ob['state']=json.dumps({k:viewer[k] for k in ('panels','isolate','hide','hideFloor') if k in viewer})
        ob['image']=viewer.get('image','')
    col.hide_viewport=True

def cameras():
    col=collection('Studio cameras')
    for name,(eye,aim,lens,aperture,aspect) in VIEWS.items():
        ob=view_camera('Studio '+name)
        col.objects.link(ob)
        ob.location=eye
        ob.rotation_euler=(Vector(aim)-ob.location).to_track_quat('-Z','Y').to_euler()
        ob.data.lens=lens
        ob.data.dof.use_dof=True
        ob.data.dof.focus_distance=(Vector(aim)-ob.location).length
        ob.data.dof.aperture_fstop=aperture
        ob.data.dof.aperture_blades=9
        ob['aspect']=aspect
        ob['studio_view']=name

def area(col,name,eye,target,size,power,rgb):
    light=bpy.data.lights.new(name,'AREA')
    o=bpy.data.objects.new(name,light)
    col.objects.link(o)
    o.location=eye
    o.rotation_euler=(Vector(target)-o.location).to_track_quat('-Z','Y').to_euler()
    light.energy=power
    light.shape='RECTANGLE'
    light.size,light.size_y=size
    light.color=rgb
    return o

def looks():
    # The AO fields are retained for WebGL. Cycles traces contact, reflected
    # color and all shadows from the actual mesh without a second AO pass.
    for m in bpy.data.materials:
        if not m.node_tree:continue
        nt=m.node_tree
        bs=next((x for x in nt.nodes if x.type=='BSDF_PRINCIPLED'),None)
        if not bs:continue
        name=m.name
        if name=='Mat_Super_Red_3E5':
            bs.inputs['Base Color'].default_value=(.715,.009,.006,1.)
            bs.inputs['Coat Weight'].default_value=.82
            bs.inputs['Coat Roughness'].default_value=.1
            bs.inputs['Roughness'].default_value=.285
        if not name.startswith('AW11_'):continue
        # The base glTF materials supply the exact cable sleeve and label UVs.
        if re.search('Print|letter|mark|ink|emblem',name,re.I): continue
        def node(kind,pos):
            x=nt.nodes.new(kind)
            x.location=pos
            return x
        def socket(a,b): nt.links.new(a,b)
        if re.search('cast|E51Gray|housing|blockIron|catalyst|flange|stipple|oxide|turboIron|hotCasting|abv$',name,re.I):
            frequency,height,strength,mottle=1070.,.00031,.34,.30
        elif re.search('silver|steel|iron|cadmium|copper|cover|alloy|silencer|zinc|band|header|collector|weld|shield|tubeCoat|hxTube|Plate|tig|chargeAl|hotPipe|ferrule|hotNut|mesh|weave',name,re.I):
            frequency,height,strength,mottle=1800.,.000105,.22,.21
        elif re.search('hose|boot|rubber|coupler|loom|terminal|plastic|wrap|black|cap|lead|corrugated',name,re.I):
            frequency,height,strength,mottle=1890.,.000115,.23,.25
        else:continue
        if 'covers' in name:frequency,height,strength,mottle=2310.,.000066,.19,.095
        if 'coupler' in name:frequency,height,strength,mottle=1160.,.000153,.33,.41
        geo=node('ShaderNodeNewGeometry',(-1150,30))
        noise=node('ShaderNodeTexNoise',(-900,-205))
        socket(geo.outputs['Position'],noise.inputs['Vector'])
        noise.inputs['Scale'].default_value=frequency
        noise.inputs['Detail'].default_value=3.1
        noise.inputs['Roughness'].default_value=.63
        bump=node('ShaderNodeBump',(-411,-222))
        bump.inputs['Strength'].default_value=strength
        bump.inputs['Distance'].default_value=height
        socket(noise.outputs['Fac'],bump.inputs['Height'])
        socket(bump.outputs['Normal'],bs.inputs['Normal'])
        grain=node('ShaderNodeMapRange',(-600,10))
        r=bs.inputs['Roughness'].default_value
        grain.inputs['To Min'].default_value=max(.085,r-.135)
        grain.inputs['To Max'].default_value=min(.98,r+.135)
        socket(noise.outputs['Fac'],grain.inputs['Value'])
        socket(grain.outputs['Result'],bs.inputs['Roughness'])
        if bs.inputs['Base Color'].is_linked:continue
        cloud=node('ShaderNodeTexNoise',(-880,311))
        socket(geo.outputs['Position'],cloud.inputs['Vector'])
        cloud.inputs['Scale'].default_value=32.4
        cloud.inputs['Detail'].default_value=6.1
        cloud.inputs['Roughness'].default_value=.673
        variation=node('ShaderNodeValToRGB',(-550,334))
        lo,hi=variation.color_ramp.elements
        lo.position,hi.position=.16,.84
        c=bs.inputs['Base Color'].default_value
        heat=bool(re.search('header|collector|weld|catalyst|downpipe|silencer|hotCasting|hotPipe|turboIron|turbineHeat',name,re.I))
        low=(.55,.46,.39) if heat else (1.-mottle,)*3
        high=(1.03,1.07,1.19) if heat else (1.+mottle,)*3
        lo.color=[c[j]*low[j] for j in range(3)]+[1.]
        hi.color=[c[j]*high[j] for j in range(3)]+[1.]
        socket(cloud.outputs['Fac'],variation.inputs['Fac'])
        socket(variation.outputs['Color'],bs.inputs['Base Color'])

def set_lid(fraction):
    lid=bpy.data.objects['Pivot_Engine_Lid']
    lid.rotation_mode='XYZ'
    lid.rotation_euler.y=math.radians(78.)*fraction
    prop=bpy.data.objects['Pivot_Engine_Prop']
    # Browser local rotation order is yaw at the hinge then rise. Conjugate
    # the composed transform by the glTF Y-up to Blender Z-up change of basis.
    track=prop.get('stayAngles')
    if track is not None:
        u=fraction*(len(track)-1)
        i=min(len(track)-2,int(u))
        lift,yaw=[track[i][k]+(u-i)*(track[i+1][k]-track[i][k]) for k in (0,1)]
        rot=Matrix.Rotation(yaw,4,'Y')@Matrix.Rotation(lift,4,'Z')@Matrix.Rotation(-prop['parkYaw'],4,'Y')
    else:
        rot=Matrix.Rotation(fraction*prop['liftRadians'],4,'Z')
    prop.rotation_mode='QUATERNION'
    prop.rotation_quaternion=(B@rot@B.inverted()).to_quaternion()
    bpy.context.view_layer.update()

def scene_setup(args):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc=bpy.context.scene
    sc.unit_settings.system='METRIC'
    sc.unit_settings.scale_length=1
    assert bpy.ops.import_scene.gltf(filepath=str(args.model.resolve()))=={'FINISHED'}
    # Blender imports the variant as a second collection in the active
    # scene plus an empty scene. Give the swap-in meshes their own collection
    # so a modeller can switch both sets from the Outliner.
    for extra in list(bpy.data.scenes):
        if extra != sc and not extra.objects:bpy.data.scenes.remove(extra)
    twin=collection('Twincharger conversion')
    for ob in list(bpy.data.objects):
        if ob.get('powertrain')=='twin':
            for c in list(ob.users_collection):c.objects.unlink(ob)
            twin.objects.link(ob)
        if not ob.parent:
            ob.location*=SCALE
            ob.scale*=SCALE
        if ob.type=='EMPTY':
            ob.empty_display_size=.023/SCALE
    bpy.context.view_layer.update()
    sc['glb_sha256']=hashlib.sha256(args.model.read_bytes()).hexdigest()
    sc['reference_notes']='Owner-described twincharged 4A-GZE. Turbo compressor to throttle to SC12 to intercooler to plenum. The bypass rejoins at the cooler inlet. Turbo specification, controls and hidden plumbing are estimates. Switch the two hardware collections for the SC12-only reference.'
    sc.name='AW11 • 4A-GZE'
    sc['meter_per_glb_unit']=SCALE
    sc['camera_notes']='Studio cameras are composed for individual assemblies. Reference cameras retain their image sizes and panel/visibility settings in custom properties.'
    sc.render.engine='CYCLES'
    sc.render.film_transparent=False
    sc.cycles.use_denoising=True
    sc.cycles.max_bounces=8
    sc.cycles.diffuse_bounces=4
    sc.cycles.glossy_bounces=5
    sc.cycles.transparent_max_bounces=10
    sc.cycles.sample_clamp_indirect=7.5
    sc.cycles.use_adaptive_sampling=True
    sc.cycles.adaptive_threshold=.012
    sc.cycles.samples=args.samples
    sc.cycles.seed=510
    sc.render.resolution_percentage=100
    sc.render.image_settings.file_format='PNG'
    sc.render.image_settings.color_mode='RGB'
    sc.render.image_settings.color_depth='8'
    sc.render.image_settings.compression=22
    sc.render.use_persistent_data=True
    sc.view_settings.view_transform='Khronos PBR Neutral'
    sc.view_settings.look='None'
    sc.view_settings.exposure=-.25
    if args.cameras:gallery(args.cameras)
    cameras()
    looks()
    studio=collection('Light banks')
    aim=(-1.084,-.038,.604)
    area(studio,'Key bank',(-2.39,.96,2.68),aim,(1.53,.73),119,(1.,.945,.881))
    area(studio,'Overhead strip',(-.758,-.12,3.49),aim,(.42,1.91),77,(.835,.932,1.))
    area(studio,'Long side window',(-1.04,-2.28,1.67),aim,(1.82,.54),57,(.853,.929,1.))
    area(studio,'Bounce card',(-2.75,.31,1.29),aim,(1.94,.95),15,(1.,.975,.925))
    area(studio,'Back light',(.39,.346,1.825),aim,(.45,1.52),119,(1.,.950,.90))
    area(studio,'Edge light',(-.26,1.528,1.27),aim,(.22,1.33),46,(.69,.783,1.))
    area(studio,'Belt-side fill',(-1.523,-1.78,.74),aim,(1.19,.41),26,(.914,.948,1.))
    area(studio,'Rear rake',(-2.379,.17,.98),aim,(.693,.26),13,(.847,.911,1.))
    area(studio,'White bounce',(-1.407,-.18,1.421),(-1.042,-.207,.635),(.764,.277),6.8,(.844,.932,1.))
    sc.world=bpy.data.worlds.new('Studio sky')
    sc.world.use_nodes=True
    sky=sc.world.node_tree.nodes.get('Background')
    sky.inputs['Color'].default_value=(.58,.65,.76,1.)
    sky.inputs['Strength'].default_value=.20
    floor_mat=bpy.data.materials.new('Studio · seamless grey surface')
    floor_mat.use_nodes=True
    floor= floor_mat.node_tree.nodes.get('Principled BSDF')
    floor.inputs['Base Color'].default_value=(.051,.058,.068,1.)
    floor.inputs['Roughness'].default_value=.535
    surface=bpy.data.meshes.new('Studio floor')
    surface.from_pydata([(-45,-45,0),(45,-45,0),(45,45,0),(-45,45,0)],[],[(0,1,2,3)])
    floor_obj=bpy.data.objects.new('Studio floor',surface)
    studio.objects.link(floor_obj)
    floor_obj.data.materials.append(floor_mat)
    # Removable low plinth. The two pads land under the pressed sump ribs,
    # leaving a recess for the drain plug. Hidden for all installed views.
    pad=bpy.data.materials.new('Studio · neoprene')
    pad.use_nodes=True
    foam=pad.node_tree.nodes.get('Principled BSDF')
    foam.inputs['Base Color'].default_value=(.025,.027,.03,1.)
    foam.inputs['Roughness'].default_value=.635
    for part,center,size,bevel in [
        ('Plinth',(-1.019,-.249,.1915),(.244,.242,.013),.0025),
        ('Pad A',(-1.019,-.302,.212),(.17,.043,.028),.004),
        ('Pad B',(-1.019,-.223,.212),(.17,.043,.028),.004)]:
        bpy.ops.mesh.primitive_cube_add(size=1,location=center)
        block=bpy.context.object
        block.name='Support '+part
        block.dimensions=size
        bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
        for group in list(block.users_collection):group.objects.unlink(block)
        studio.objects.link(block)
        block.data.materials.append(pad)
        rounded=block.modifiers.new('Radiused edges',type='BEVEL')
        rounded.width=bevel
        rounded.segments=5
        rounded.harden_normals=True
    area(studio,'Axial fill',(-.754,.632,.489),(-.798,-.018,.410),(.323,.164),3.7,(.88,.925,1.))
    return sc


def component_backdrop(sc,name):
    """Keep the horizon out of the low-angle induction and turbo views."""
    floor=bpy.data.objects['Studio floor']
    floor.hide_render=True
    if 'Studio sweep' in bpy.data.objects:
        bpy.data.objects.remove(bpy.data.objects['Studio sweep'],do_unlink=True)
    target=Vector(VIEWS[name][1])
    target.z=.354 if name in ('compressorWheel','turbineWheel') else .28672
    d=Vector(VIEWS[name][0])-Vector(VIEWS[name][1])
    d.z=0;d.normalize()
    r=Vector((-d.y,d.x,0))
    profile=[(-2.9,0)]
    profile += [(.27+.236*math.sin(math.pi*i/96),.236*(1.-math.cos(math.pi*i/96))) for i in range(49)]
    profile += [(.506,3.8)]
    if name=='airpath':
        # The camera is below the induction system. Extend the sweep down
        # past the camera and far enough back to clear both chargers.
        target.z=-.85
        profile=[(u*3.1,z*5.7) for u,z in profile]
    v=[target-d*u+r*k*2.7+Vector((0,0,z)) for u,z in profile for k in (-1,1)]
    f=[(j,j+1,j+3,j+2) for j in range(0,len(v)-2,2)]
    surf=bpy.data.meshes.new('Paper')
    surf.from_pydata(v,[],f)
    for face in surf.polygons:face.use_smooth=True
    ob=bpy.data.objects.new('Studio sweep',surf)
    sc.collection.objects.link(ob)
    ob.visible_shadow=False
    ob.visible_glossy=False
    mat=bpy.data.materials.get('Seamless paper')
    if not mat:
        mat=bpy.data.materials.new('Seamless paper');mat.use_nodes=True
        bs=mat.node_tree.nodes.get('Principled BSDF')
        bs.inputs['Base Color'].default_value=(.081,.094,.116,1.)
        bs.inputs['Roughness'].default_value=.79
    surf.materials.append(mat)


def frame(sc,name,width):
    system=name in ('system','assembly')
    isolated=name in ('compressor','hot','control','compressorWheel')
    loose=name in ('airpath','plumbing','exhaust','blower-case','meter','connector','harness') or isolated
    detached=system or loose or name in ('drive','blower','manifold','ports','wiring','clutch','airpath','turbo')
    spare=bpy.data.collections.get('Supercharged reference parts')
    if spare:
        spare.hide_render=True
        spare.hide_viewport=True
    sc.camera=bpy.data.objects['Studio '+name]
    aspect=sc.camera['aspect']
    sc.render.resolution_x=width
    sc.render.resolution_y=round(width/aspect)
    if 'Studio sweep' in bpy.data.objects:
        bpy.data.objects.remove(bpy.data.objects['Studio sweep'],do_unlink=True)
    view = ASSEMBLED if system else DETACHED
    if name in ('airpath','plumbing'):view=INDUCTION
    if name=='exhaust':view=re.compile(r'^MR2_(?:Eng_Turbo_|Exh_Turbo_Header)')
    if name=='connector':view=re.compile(r'^MR2_Eng_Twin_(?:Inlet|MeterWire)')
    if name=='meter':view=re.compile(r'^MR2_Eng_(?:Turbo_|Twin_Inlet|Twin_MeterWire)')
    if name=='blower-case':view=re.compile(r'^MR2_Eng_Supercharger_(?:SC12(?!_Outlet)|Clutch)')
    if name=='harness':view=re.compile(r'^MR2_Eng_(?:Harness|Ignition|Battery|Accessory_Leads|Twin_MeterWire)')
    if isolated:view=re.compile(r'^MR2_Eng_Turbo_Impeller' if name=='compressorWheel' else r'^MR2_Eng_Turbo_')
    for o in bpy.data.objects:
        if o.type!='MESH' or not o.name.startswith('MR2_'):continue
        if o.get('powertrain')=='sc':continue
        hide=(not view.search(o.name)) if detached else o.name.startswith('MR2_Transaxle_Internal')
        o.hide_render=hide
        o.hide_set(hide)
        if name=='wiring' and o.name.startswith(('MR2_Eng_Harness_', 'MR2_Eng_Ignition_Coil', 'MR2_Eng_Accessory_Leads')):o.hide_render=False; o.hide_set(False)
    for o in bpy.data.objects:
        if o.name.startswith('Support '):
            o.hide_render=not detached or loose
            o.hide_set(o.hide_render)
    bpy.data.objects['Studio floor'].hide_render=isolated
    bpy.data.objects['Studio floor'].location.z=.159 if loose else .185 if detached else -.0022
    bpy.data.objects['Axial fill'].hide_render=not isolated
    if isolated or name=='airpath':component_backdrop(sc,name)
    set_lid(0. if detached else 1.)
    sc['active_configuration']='isolated components' if loose else 'engine on plinth' if detached else 'installed with lid raised'
    bpy.data.objects['White bounce'].hide_render=detached
    bpy.data.objects['White bounce'].data.energy=4.4 if name=='rear' else 6.9
    bpy.data.objects['Rear rake'].hide_render=not detached or isolated
    bpy.data.objects['Belt-side fill'].hide_render=not detached or isolated
    sc.view_settings.exposure=-1.13 if isolated else -1.27 if detached else -1.32
    bpy.context.view_layer.update()

def set_device(sc,device):
    if device=='CPU':
        sc.cycles.device='CPU'
        return
    pref=bpy.context.preferences.addons['cycles'].preferences
    pref.compute_device_type=device
    entries=pref.get_devices_for_type(device)
    for entry in entries:
        entry.use=entry.type==device
    sc.cycles.device='GPU' if any(e.use for e in entries) else 'CPU'
    print('Render device',sc.cycles.device,[e.name for e in entries if e.use],flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',type=Path)
    parser.add_argument('--save',type=Path)
    parser.add_argument('--cameras',type=Path)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--views',default='bay,ignition,drive,linkage,blower')
    parser.add_argument('--device',default='CPU')
    parser.add_argument('--samples',type=int,default=128)
    parser.add_argument('--width',type=int,default=3200)
    args=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    sc=scene_setup(args) if args.model else bpy.context.scene
    sc.cycles.samples=args.samples
    if args.save:
        frame(sc,'bay',args.width)
        bpy.ops.object.select_all(action='DESELECT')
        for area_ in bpy.context.screen.areas:
            if area_.type=='VIEW_3D':
                space=area_.spaces.active
                space.clip_start=.004
                space.clip_end=220.
                space.overlay.show_overlays=False
                space.region_3d.view_perspective='CAMERA'
                space.region_3d.view_camera_zoom=8.
                space.shading.color_type='MATERIAL'
        bpy.ops.file.pack_all()
        args.save.parent.mkdir(exist_ok=True,parents=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(args.save.resolve()),compress=True)
    if args.out:
        args.out.mkdir(exist_ok=True,parents=True)
        set_device(sc,args.device)
        for name in args.views.split(','):
            frame(sc,name,args.width)
            sc.render.filepath=str((args.out/(name+'.png')).resolve())
            bpy.ops.render.render(write_still=True)

if __name__=='__main__':main()
