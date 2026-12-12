"""Rear suspension and connections seen under the 1988 4A-GZE car.

Toyota's US repair manual RA-30, RA-36 to RA-40 identifies the separate
strut rod, lower transverse arm and adjustable 336 mm rear suspension arm.
Photos 162–164 and 168–171 of BaT lot 49,633 show their brackets, the
MacPherson struts, cables and the engine stay from both sides. Mount
centres and formed sections are fitted approximations in original mm.
"""
from shapes import *
from shapely.geometry import Polygon, Point, LineString
from transaxle import CHASSIS, _Casting, _nut


def _liner(vertices,normals,faces):
    """Enlarge only the rear axle windows and punch the damper apertures.

    The fronts, wheel lips, and the separate outer and front return panels
    retain their source vertex attributes. Only the two inner aprons need
    updated normals along the new edges.
    """
    from scipy.spatial import cKDTree
    mm=vertices[:,[0,2,1]]*[18.,-18.,18.]
    retain=np.ones(len(vertices),dtype=bool)
    inserts=[]
    for sign in (-1,1):
        region=(mm[:,0]<0.) & (mm[:,1]*sign>535.)
        triangles=faces[region[faces].all(axis=1)]
        group=trimesh.Trimesh(mm,triangles,process=True)
        skins=[m for m in group.split(only_watertight=False)
               if np.min(sign*m.vertices[:,1])<590.]
        assert len(skins)==2 and all(m.is_volume for m in skins)
        apron=trimesh.util.concatenate(skins)
        retain &= cKDTree(apron.vertices).query(mm,k=1)[0] > .0001
        verts=apron.vertices.copy()
        q=verts[:,[0,2]]-[-1160.,288.8]
        radius=np.linalg.norm(q,axis=1)
        # Keep the return thickness and a rolled edge at the relief.
        affected=radius<212.
        target=199.+.30*radius[affected]
        q[affected]*=(target/radius[affected])[:,None]
        verts[:,[0,2]]=q+[-1160.,288.8]
        apron.vertices=verts
        c=np.array([-1160.,581.*sign,355.])
        d=np.array([-1142.,518.*sign,730.])
        clear=cylinder(c,d,67.,36)
        for inner in apron.split():
            result=inner.difference(clear,engine='manifold')
            assert result.is_volume
            inserts.append(trimesh.graph.smooth_shade(result,angle=math.radians(42),facet_minarea=None))
    assert np.all(retain[faces].all(axis=1)==retain[faces].any(axis=1))
    faces=(np.cumsum(retain)-1)[faces[retain[faces].all(axis=1)]]
    vertices,normals=vertices[retain],normals[retain]
    for m in inserts:
        faces=np.vstack([faces,m.faces+len(vertices)])
        vertices=np.vstack([vertices,m.vertices[:,[0,2,1]]/[18.,18.,-18.]])
        normals=np.vstack([normals,m.vertex_normals[:,[0,2,1]]*[1.,1.,-1.]])
    return vertices,normals,faces


def postprocess(doc, binary):
    """Retain the front end of batches originally shared by both axles.

    Decode only the affected meshes. Preserve all retained face, vertex
    and _CONTACT ordering. Repack with sub-micron position tolerance.
    """
    import DracoPy
    # The source belly pan and the lower red body sheet were coplanar at
    # z=184 mm. Keep the original pan, contact field and pivot. Sub-millimetre
    # separation removes moiré when viewing the complete rear underbody.
    pan,=[node for node in doc['nodes'] if node['name']=='MR2_Undertray_Aero_Matte_Black']
    pan['translation'][1]-=.7/18.
    split = {
        'MR2_Subframe_Bolt_Black_Oxide',
        'MR2_Wheelhouse_Liner_Wheelhouse_Liner',
        'MR2_SwayBar_Bolt_Black_Oxide',
        'MR2_Suspension_Arm_Bolt_Black_Oxide',
        'MR2_Suspension_Arm_Engine_Cast_Iron',
        'MR2_Suspension_Spring_Suspension_Sprin',
        'MR2_Suspension_Strut_Tokico_Strut_Blu',
        'MR2_Suspension_Arm_Aero_Matte_Black',
        'MR2_Chassis_Radiator_Engine_Cast_Alum',
        'MR2_Brake_Rotor_RL_Brake_Iron_Rotor',
        'MR2_Brake_Rotor_RR_Brake_Iron_Rotor',
        'MR2_Brake_RL_Brake_DustShield_RL_Bolt_Black_Oxide',
        'MR2_Brake_RR_Brake_DustShield_RR_Bolt_Black_Oxide',
    }
    def append(blob):
        view = dict(buffer=0,byteOffset=len(binary),byteLength=len(blob))
        doc['bufferViews'].append(view)
        binary.extend(blob + bytes(-len(blob)%4))
        return len(doc['bufferViews'])-1
    def read(index):
        v=doc['bufferViews'][index]
        start=v.get('byteOffset',0)
        return bytes(binary[start:start+v['byteLength']])
    def acc(k):
        return doc['accessors'][k]
    for node in doc['nodes']:
        name=node['name']
        if name not in split: continue
        split.remove(name)
        prim,=doc['meshes'][node['mesh']]['primitives']
        ext=prim['extensions']['KHR_draco_mesh_compression']
        xyz=DracoPy.decode(read(ext['bufferView']))
        vertices, normals, faces = xyz.points.copy(), xyz.normals, xyz.faces
        pos,normal=[acc(prim['attributes'][k]) for k in ('POSITION','NORMAL')]
        contact=prim['attributes'].get('_CONTACT')
        # Shared suspension batches have a clean split at the car centre.
        # On the radiator the two old open-ended tubes run full length.
        # Even the front ends of these pipes are clear of the core.
        cut=1680. if 'Radiator' in name else 0.
        keep=vertices[:,0]*18 > cut
        if 'Wheelhouse' in name:
            assert contact is None
            vertices,normals,faces=_liner(vertices,normals,faces)
            keep=np.ones(len(vertices),dtype=bool)
        if 'Brake' in name:
            keep[:]=True
            if 'Rotor' in name:
                # The inherited rear brake rotor had a solid 127 mm post
                # running through the entire carrier and the outer CV joint.
                # Preserve the disc and all wheel-facing vertices.
                inside=np.abs(vertices[:,2])*18 < 612.
                assert inside.any()
                vertices[inside,2]=np.sign(vertices[inside,2])*705./18.
            else:
                # Move the inboard dust shield off the coincident rotor face.
                vertices[:,2]-=np.sign(vertices[:,2])*2./18.
        assert np.all(keep[faces].all(axis=1)==keep[faces].any(axis=1))
        faces=(np.cumsum(keep)-1)[faces[keep[faces].all(axis=1)]]
        if contact is not None:
            contact=acc(contact)
            assert contact['componentType']==5126 and contact['type']=='SCALAR'
            ao=np.frombuffer(read(contact['bufferView']),dtype='<f')
            assert len(ao)==len(vertices)
            contact.update(bufferView=append(ao[keep].tobytes()),count=int(keep.sum()))
        vertices,normals=vertices[keep],normals[keep]
        buf=DracoPy.encode(vertices.astype(float),faces.astype('uint32'),
                           normals=normals.astype(float),preserve_order=True,
                           compression_level=7,quantization_bits=24)
        new=DracoPy.decode(buf)
        assert np.array_equal(new.faces,faces)
        assert np.max(np.abs(new.points-vertices))*18 < .001
        assert np.max(np.abs(new.normals-normals)) < .0001
        ext['bufferView']=append(buf)
        ext['attributes']={{0:'POSITION',1:'NORMAL'}[a['attribute_type']]:a['unique_id']
                           for a in new.attributes}
        pos.update(min=new.points.min(0).tolist(),max=new.points.max(0).tolist())
        pos['count']=normal['count']=len(vertices)
        acc(prim['indices'])['count']=int(new.faces.size)
    assert not split, split


# Bolt datums for the two lateral links and the strut rod. Build from the
# left half and reflect about Y=0, including the handed bracket pressings.
LOWER = np.array([-1247.,320.,273.])
TOE = np.array([-1360.,313.,300.])
TRACK = TOE+np.array([80., math.sqrt(336.**2-80.**2-54.**2), -54.])
EAR = np.array([-1160.,588.,211.])
BALL = np.array([-1160.,656.,199.])
STRUT = np.array([-749.,442.,266.])
HUB = np.array([-1160.,650.,288.8])


def _rounded(poly,r=4):
    return Polygon(poly).buffer(-r,resolution=3).buffer(r,resolution=3)


def _plate(poly,origin,h,v,depth):
    return framed(extrude(poly,depth),origin,h,v)


def _collar(p,a,r,b,e,t=2.,n=20):
    return lathe(p,a,[(r-t,b),(r-.4,b),(r,b+.55),(r,e-.55),
                      (r-.4,e),(r-t,e),(r-t,b)],n)


def _bolt(add,p,a,r=9.,metal='AxleZinc',stud=0):
    add('Hardware',metal,lathe(p,a,[(r+2.4,-.4),(r+2.4,1.3),
                                   (r+2.,1.7)],12))
    add('Hardware',metal,lathe(p,a,[(r,1.5),(r,6.6),(r-.95,7.5)],6))
    if stud:
        add('Hardware','AxleIron',lathe(p,a,[(r*.58,6.),(r*.58,7.+stud),
                                              (r*.48,8.+stud)],10))


def _crossmember(add):
    # Rolled edge and stepped flanges of the rear body rail. The underside
    # remains open on either side of the gearbox's centre mounting fork.
    sections=[]
    for y,dx,z,h in [(-487,-8,363,44),(-439,-4,342,36),(-337,0,338,34),
                     (-211,3,336,31),(-146,7,336,31),(146,7,336,31),
                     (211,3,336,31),(337,0,338,34),(439,-4,342,36),(487,-8,363,44)]:
        sections.append([(-1361+dx+x,y,z+t) for x,t in [
            (-29,-14),(-25,-20),(23,-20),(29,-14),(29,h-8),
            (21,h),(-22,h),(-29,h-8)]])
    add('Crossmember','ChassisRed',loft(sections))
    for sign in (-1,1):
        a=sign*Y
        # Torque mount fork on the transmission stay follows the chassis
        # in the exploded view. Folded side cheeks tie it into the rail.
        q=np.array([-1293.,61.,292.])+23*a
        section=_rounded([(-78,27),(-72,15),(-41,13),(-24,-27),
                          (8,-27),(21,-12),(24,17),(-28,35),(-71,35)],4)
        section=section.difference(Point(-4,0).buffer(10,resolution=4))
        add('EngineStay','AxleBlack',_plate(section,q,X,Z,4.4))
        p=np.array([-1351.,61.,312.])+48*a
        add('EngineStay','AxleBlack',box(p+3*Z,(54.,69.,6.),2.,1))
        _bolt(add,p,-Z,10.,'gold')
    add('EngineStay','AxleBlack',box((-1349.,61.,317.),(46.,145.,6.),2.,1))
    add('EngineStay','AxleBlack',box((-1323.,61.,303.),(5.,49.,37.),2.,1))


def _sockets(add):
    # Two independent pivot tubes live in a folded double-skinned clevis.
    # The triangular openings expose the black oxide bolt washers.
    for center,r,w in ((LOWER,25.,23.),(TOE,21.,20.)):
        add('Bushings','AxleOxide',_collar(center,X,r,-w,w,4.,24))
        add('Bushings','rubber',lathe(center,X,[(7,-w-2.),(r-5.,-w-2),
              (r-3.,-w+1),(r-3.,w-1),(r-5.,w+2),(7.,w+2),(7,-w-2.)],20))
        add('Bushings','AxleIron',cylinder(center-X*(w+6),center+X*(w+8),7.,16))
        _bolt(add,center-X*(w+6),-X,10.,'gold')
        _bolt(add,center+X*(w+6),X,10.,'AxleIron',6.)
    # Hat-section side pressing and its shallow reinforcing bead.
    relief=LineString([(259,321),(275,330)]).buffer(8,resolution=4)
    for sign in (-1,1):
        p=LOWER+(sign*27.)*X
        outline=_rounded([(213,338),(235,303),(277,282),(301,252),
                (313,244),(330,244),(351,263),(378,298),(417,335),
                (429,369),(386,387),(302,370),(217,365)],9)
        outline=outline.difference(relief)
        outline=outline.difference(Point(320.,273.).buffer(8.,resolution=5))
        plate=_plate(outline,(p[0],0.,0.),Y,Z,3.8)
        add('Crossmember','AxleBlack',plate)
        x=p[0]+sign*1.75
        add('Crossmember','AxleBlack',tube([(x,239,331),(x,263,301),
             (x,286,287),(x,317,299),(x,348,308),(x,391,337)],2.55,8,4))
        # Folded return from the leading to the trailing edge of the clevis.
        r=p[0]+sign*1.3
        add('Crossmember','AxleBlack',tube([(r,234,307),(r,277,284),
             (r,301,254),(r,314,246),(r,328,246),(r,349,266),(r,377,300)],2.3,8,3))
    # Front and rear tabs retain the threaded toe link.
    for sign in (-1,1):
        p=TOE+sign*24.*X
        outline=_rounded([(-122,16),(-110,3),(-42,2),(-21,-17),(-8,-24),
                          (10,-24),(35,-8),(67,-4),(137,30),(127,63),
                          (26,36),(-96,27)],7)
        outline=outline.difference(Point(0,0).buffer(8.,resolution=4))
        add('Crossmember','AxleBlack',_plate(outline,p,Y,Z,4.))
    # The two mounts share the same upper web. Pressed transverse plates
    # continue onto the body rail, with a folded return on the lower edge.
    for y,z in ((249.,323.),(391.,339.)):
        outline=_rounded([(-1389,324),(-1366,305),(-1303,298),
                (-1213,z-22),(-1208,z+35),(-1360,393),(-1385,369)],7)
        add('Crossmember','AxleBlack',_plate(outline,(0.,y,0.),X,Z,5.5))
        p=np.array([-1358.,y,308.])
        add('Crossmember','AxleBlack',box(p+5*Z,(49.,48.,8.),3.,1))
        _bolt(add,p,-Z,9.3,'gold')
    add('Crossmember','AxleBlack',box((-1302.,331.,365.),(184.,164.,14.),6.,2))
    add('Crossmember','AxleBlack',box((-1357.,449.,403.),(98.,85.,109.),12.,2))
    q=np.array([-1358.,443.,332.])
    add('Crossmember','AxleBlack',lathe(q,Z,[(22,-1),(27.,2),(29.,23)],20))
    _bolt(add,q,-Z,10.,'AxleIron')


def _lower_arm(add):
    # The lower arm is a narrow web with two forged ridges and rolled
    # shoulders at each bushing. Wind the web along the actual inclined link.
    p,q=LOWER,EAR
    d=unit(q-p)
    h=unit(np.cross(d,Z))
    v=unit(np.cross(h,d))
    profile=[(-9,-7),(-8,-9),(8,-9),(9,-7),(9,7),(8,9),(-8,9),(-9,7)]
    def section(t,w,s):
        return [(p+(q-p)*t)+h*(x*w/9.)+v*(z*s/9.) for x,z in profile]
    sections=[section(*args) for args in ((.05,16,14),(.09,14,13),
              (.13,12.5,10),(.24,11.8,9),(.71,12.3,9.3),(.83,14.4,11),
              (.89,18.,13.),(.93,20,14),(.96,21,14))]
    add('LowerArm','AxleCast',loft(sections))
    for sign in (-1,1):
        points=[]
        for t,w,s in ((.105,9.2,9.),(.14,9.5,10.),(.26,8.5,9.6),
                      (.73,9.2,10.),(.84,11.,10.4),(.905,13.2,10.)):
            points.append(p+(q-p)*t+h*w*sign-v*s)
        add('LowerArm','AxleOxide',tube(points,3.4,10,3))
    # Through bushing and the ball joint pad are separate from the strut rod.
    axis=unit(EAR-STRUT)
    add('LowerArm','AxleOxide',_collar(q,axis,24.5,-18.,18.,5.,24))
    add('LowerArm','AxleOxide',loft([
       [c+x*X+z*Z for x,z in np.array(profile)*[w/9.,s/9.]]
       for c,w,s in [(q+10*Y,21.,15.),(q+24*Y,18.,15.),
                     (BALL-18*Y,15.,13.),(BALL,16.,12.)]]))
    add('LowerArm','AxleOxide',lathe(BALL,Z,[(15,-12.),(17.5,-9.),
                                              (18.,6.),(16.,10.)],22))
    _bolt(add,BALL-12*Z,-Z,10.,'AxleIron',3.)
    add('Bushings','rubber',lathe(BALL,Z,[(11.,9.),(15.,11.),(18.,15.),
           (18.,18.),(16.,20.),(13.,21.),(11.,25.)],24))
    add('Hardware','AxleIron',lathe(BALL,Z,[(12.,23.),(15.,25.),
                                              (15.,30.),(17.,31.)],22))


def _strut_rod(add):
    a=unit(EAR-STRUT)
    add('StrutRod','AxleBlack',cylinder(STRUT,EAR+41*a,9.,20))
    for sign in (-1,1):
        b=a*sign
        add('Bushings','rubber',lathe(EAR,b,[(9.,0.),(19.8,0.),(19.8,18.),
            (21.,18.5),(21.,22.),(19.,23.),(20.,25.),(19.,28.),(9.,28.),(9.,0.)],24))
        add('Hardware','AxleZinc',lathe(EAR,b,[(20.,27.),(21.,28.),
                                                (19.,30.),(10.,31.)],24))
    _bolt(add,EAR+30.5*a,a,11.,'AxleZinc',12.)
    # Aft aperture in the shield reveals the front mounting bracket.
    b=Y
    add('StrutRod','AxleBlack',_collar(STRUT,b,25.,-21,21,5.5,24))
    add('Bushings','rubber',cylinder(STRUT-23*b,STRUT+23*b,20.,20))
    for sign in (-1,1):
        c=STRUT+25*b*sign
        tab=_rounded([(-38,-13),(-16,-32),(31,-32),(52,1),
                      (55,50),(-19,47),(-41,13)],7)
        add('StrutRod','AxleBlack',_plate(tab,c,X,Z,4.4))
        _bolt(add,c+2*b*sign,sign*b,9.,'AxleZinc',3.)
    add('StrutRod','AxleBlack',box(STRUT+46*Z,(81.,66.,8.),3.,1))
    add('StrutRod','AxleBlack',box(STRUT+48*X+19*Z,(10.,54.,63.),3.,1))


def _toe_link(add):
    p,q=TOE,TRACK
    assert abs(np.linalg.norm(q-p)-336.) < .001
    axis=unit(q-p)
    add('TieRod','AxleBlack',cylinder(p+15*axis,q-9*axis,6.6,16))
    add('TieRod','AxleBlack',lathe(p,axis,[(8.4,123.),(9.8,126.),
          (9.8,268.),(8.7,271.)],20))
    # Two split pinch clamps with the bolt below the tube.
    for offset in (132.,262.):
        a=p+axis*offset
        add('TieRod','AxleOxide',_collar(a,axis,12.,-7.,7.,3.,20))
        for sign in (-1,1):
            b=a-Z*11.+sign*X*4.
            add('TieRod','AxleOxide',framed(box((0,0,0),(4.,13.,12.),1.8,1),
                                             b,X,axis))
        add('Hardware','AxleIron',cylinder(a-12*X-12*Z,a+11*X-12*Z,3.4,12))
        _bolt(add,a-6*X-12*Z,-X,5.4)
        _bolt(add,a+6*X-12*Z,X,5.4)
    add('TieRod','AxleOxide',lathe(q,Z,[(10.,-15.),(16.,-11.),(17.,-7.),
                                            (17.,7.),(14.,11.),(8.,13.)],24))
    add('Bushings','rubber',lathe(q,Z,[(13.,10.),(17.,12.),(18.,17.),
                 (16.,20.),(17.,22.),(16.,25.),(10.,28.)],24))
    add('Hardware','AxleIron',cylinder(q+20*Z,q+58*Z,6.,14))
    _bolt(add,q+47.*Z,Z,10.,'AxleZinc',5.)
    add('Hardware','AxleZinc',cylinder(q+54.*Z-12*X,q+54.*Z+12.*X,1.2,8))


def _carrier():
    # A continuous casting around the outboard bearing. The opening is
    # through-cut after forming the steering arm and damper support.
    c=_Casting((-1315,565,198),(-1035,734,463),1.85)
    c.turn(-1160,288.8,[(630,47),(634,53),(640,58),(656,59),
             (674,61),(690,57),(694,50),(702,46),(708,46)])
    c.box((-1182,629,330),(-1138,669,420))
    c.box((-1177,620,347),(-1143,649,416))
    c.web([(-1160,658,324),(-1160,667,363),(-1160,653,410)],20.)
    c.web([(-1160,659,255),(-1160,656,226)],20.)
    c.box((-1190,636,224),(-1130,676,238))
    c.web([(-1160,649,244),(-1186,649,280),(-1199,658,297)],19.)
    c.web([(-1177,656,265),(-1227,642,272),(-1279,635,281)],12.)
    c.web([(-1191,672,294),(-1233,651,283),(-1272,634,285)],11.)
    c.web([(-1268,635,284),(-1280,635,284)],16.)
    c.web([(-1138,670,303),(-1105,681,318),(-1080,702,326)],13.)
    c.web([(-1130,668,263),(-1102,687,255),(-1079,702,249)],13.)
    for z in (359.,406.):
        c.turn(-1160,z,[(620,16),(639,18),(665,18)])
    for z in (326.,249.):
        c.turn(-1080,z,[(687,12),(720,15)])
    c.turn(-1160,288.8,[(585,43),(629,42),(633,38.),(665,37.),
           (678,36.),(683,28.),(687,20.),(697,20.),(701,39.),(726,39.)],bore=True)
    return c.finish(3800,578,721)


def _upright(add,carrier):
    add('RearUpright','AxleCast',carrier)
    # Back seal wraps around the CV stem. The wheel face and rim are original.
    add('RearUpright','rubber',_collar(HUB,Y,44.,-21.5,-17.,7.,32))
    add('RearUpright','AxleIron',_collar(HUB,Y,44.,44.,55.5,26.,28))
    for sign in (-1,1):
        p=BALL+X*20.*sign+Z*25.
        add('Hardware','AxleIron',cylinder(p-2.*Z,p+21.*Z,4.3,12))
        _bolt(add,p,-Z,7.,'AxleIron')
        _bolt(add,p+17*Z,Z,7.,'AxleZinc',4.)
    # Twin brackets retain the brake screws on the cast ears.
    for z in (326.,249.):
        p=np.array([-1080.,688.,z])
        add('RearUpright','AxleIron',cylinder(p+15*Y,p+53*Y,12.,20))
        _bolt(add,p,-Y,9.3,'AxleIron')


def _damper(add):
    base=np.array([-1160.,581.,355.])
    top=np.array([-1142.,518.,730.])
    axis=unit(top-base)
    length=np.linalg.norm(top-base)
    add('Strut','AxleIron',lathe(base,axis,[(18.,-3.),(23.,0.),(24.,4.),
        (24.,118.),(24.8,120.),(24.8,125.),(24.,127.),(24.,230.),
        (26.,233.),(26.,240.),(22.,243.)],24))
    add('Strut','steel',cylinder(base+axis*238,top,10.,18))
    add('Strut','rubber',lathe(top,axis,[(18.,-98.),(22.,-92.),(22.,-81.),
        (19.,-77.),(23.,-73.),(23.,-52.),(18.,-47.),(18.,-32.)],20))
    # Formed clamp and two through-bolts, longitudinal through the carrier.
    side=_rounded([(-26,-6),(-16,-11),(53,-11),(66,-4),
                   (76,17),(68,26),(68,35),(76,45),
                   (74,61),(61,69),(-31,69),(-39,53)],6.)
    for sgn in (-1,1):
        add('Strut','AxleIron',_plate(side,base+sgn*23.*X,Y,Z,4.4))
    for z in (359.,406.):
        p=np.array([-1160.,641.,z])
        add('Hardware','AxleIron',cylinder(p-31*X,p+41*X,7.3,14))
        _bolt(add,p-25*X,-X,11.,'AxleZinc')
        _bolt(add,p+25*X,X,11.,'AxleZinc',7.)
    # Spring and upper/lower insulators are centred on the same piston rod.
    lo,hi=121.,length-39.
    for p,d in ((base+axis*lo,axis),(base+axis*hi,-axis)):
        add('SpringSeat','AxleBlack',lathe(p,d,[(19.,-16.),(24.,-16.),
             (31.,-10.),(42.,-9.),(53.,-6.),(57.,-4.),(58.,-1.),(57.,1.),
             (55.,1.),(53.,-3.),(38.,-5.),(19.,-8.),(19.,-16.)],28))
        add('Strut','rubber',_collar(p,d,56.,-6.,-.2,13.,28))
    u,v,_=basis(axis)
    t=np.linspace(0.,1.,129)
    theta=t*6.5*math.tau
    # Flatten the dead end turns against their respective seats.
    z=t-.10*np.sin(2*math.pi*t)
    path=base+(lo+5.+(hi-lo-10.)*z[:,None])*axis+49.*(
         np.cos(theta[:,None])*u+np.sin(theta[:,None])*v)
    add('Spring','AxleBlack',pipe(path,trimesh.unitize(np.gradient(path,axis=0)),6.9,8))
    add('Strut','AxleBlack',lathe(top,Z,[(22.,-50.),(30.,-39.),(32.,-11.),
           (40.,-2.),(47.,-1.),(48.,2.),(47.,4.)],24))
    # The body-mounted tower and dome continue above z=732 in surround.py.


def _cables(add):
    # Parking brake cable, ferrule, retaining tab and rubber bellows. The
    # second rubber line loops from the inner wing to the strut and caliper.
    path=[(-584,214,238),(-703,265,240),(-806,346,224),(-879,425,214),
          (-976,490,216),(-1014,550,226),(-1033,589,260),(-1038,625,280)]
    add('ParkingCable','hose',tube(path,6.1,10,5))
    p=np.asarray(path[-1],float)
    b=unit((-.14,.98,.15))
    add('Hardware','AxleIron',lathe(p,b,[(7.,-17.),(8.,-13.),(8.,2.),
         (10.,5.),(10.,10.),(6.,12.),(6.,23.)],16))
    add('Hardware','AxleIron',box(p+8*Y-13*Z,(25.,4.,44.),2.,1))
    add('Hardware','AxleIron',tube([p+8*Y-31*Z,(-1048,655,255),
                       (-1062,682,258),(-1080,701,249)],6.,10,4))
    add('ParkingCable','hose',tube([p+20*b,(-1041,677,277),
                  (-1044,699,273)],7.9,12,8,ribs=7))
    add('Hardware','AxleIron',tube([(-1044,696,273),(-1048,713,272),
                  (-1048,741,274)],5.,10,4))
    add('BrakeHose','hose',tube([(-1226,505,507),(-1238,529,482),
        (-1237,553,452),(-1212,564,437),(-1191,567,437),(-1173,584,434),
        (-1142,607,434),(-1091,651,410),(-1063,674,352),(-1058,730,305)],4.7,10,5))
    for p,d in [((-1226,508,507),Y),((-1191,567,437),X),((-1058,730,305),Y)]:
        add('Hardware','AxleIron',lathe(p,d,[(6.,-12.),(6.,-5.),
              (8.,-3.),(8.,4.),(6.,6.),(6.,17.)],14))
    add('Hardware','AxleIron',box((-1180.,567.,437.),(39.,25.,4.),1.8,1))
    add('Hardware','AxleIron',cylinder((-1058.,724.,305.),(-1058.,746.,305.),6.,12))


def _shield(add):
    # Vented splash pan ahead of the sump, with the asymmetrical cut-out
    # for the header and the timing-belt end of the engine (photos 162/166).
    contour=_rounded([(-743,-440),(-743,103),(-804,102),(-812,66),
        (-919,66),(-919,19),(-908,-12),(-869,-54),(-849,-85),
        (-843,-146),(-855,-204),(-911,-269),(-1000,-326),
        (-1061,-345),(-1063,-442),(-936,-452),(-865,-426),
        (-809,-429)],10)
    for x,y0,y1 in [(-793,-278,31),(-824,-244,27),(-862,-334,-260),
                    (-896,-380,-293),(-930,-393,-332)]:
        contour=contour.difference(LineString([(x,y0),(x,y1)]).buffer(6.,resolution=4))
        for sign in (-1,1):
            a=x+sign*7.5
            add('SplashPan','AxleBlack',tube([(a,y0,183.),(a,y0+12,181.6),
                  (a,y1-12,181.6),(a,y1,183.)],1.7,8,2))
    add('SplashPan','AxleBlack',_plate(contour,(0.,0.,184.),X,Y,3.8))
    # Formed rim, with returns to the undertray and the adjacent side rail.
    lip=[(-750,102),(-799,102),(-809,96),(-810,76),(-820,66),
         (-898,66),(-913,64),(-919,57),(-918,18),(-909,-9),(-869,-54),
         (-849,-85),(-843,-146),(-855,-204),(-911,-269),(-1000,-326),
         (-1054,-346),(-1062,-354),(-1062,-436),(-1054,-443),(-942,-451),
         (-872,-428),(-819,-428),(-755,-438)]
    # Corner-control points are close so the lip follows the shield's edge.
    add('SplashPan','AxleBlack',tube([(x,y,185.8) for x,y in lip],2.65,8,3))
    for x,y in [(-763,36),(-763,-366),(-889,24),(-954,-375)]:
        p=np.array([x,y,182.])
        _bolt(add,p,-Z,7.,'AxleIron')
        if x<-800:
            add('SplashPan','AxleBlack',tube([p+3*Z,p+12*Z,
                (-827,y,207.),(-783,y,210.),(-761,y,209.)],5.,10,3))
    for y in (-348.,-321.,-294.):
        add('SplashPan','AxleBlack',box((-809.,y,182.),(71.,9.,5.),2.,1))


def _side_rail(add):
    # Pressed box rail and the braced support for the strut-rod clevis.
    rings=[]
    for x,y,z,w,h in [(-1390,456,416,36,31),(-1310,486,429,21,30),
                      (-1213,503,456,20,26),(-980,507,454,20,27),
                      (-880,506,436,21,34),(-791,507,396,22,44),
                      (-715,508,359,25,48),(-637,457,360,61,65),
                      (-571,445,371,66,79)]:
        rings.append([(x,y+dy,z+dz) for dy,dz in [
            (-w+7,-h),(w-7,-h),(w,-h+6),(w,h-8),(w-9,h),
            (-w+9,h),(-w,h-8),(-w,-h+7)]])
    add('Crossmember','AxleBlack',loft(rings))
    tab=_rounded([(-811,313),(-804,287),(-782,246),(-757,228),
        (-705,229),(-677,248),(-633,298),(-625,331),(-716,347)],10.)
    window=LineString([(-749,264),(-713,277)]).buffer(17.,resolution=6)
    for y in (402.,482.):
        add('Crossmember','AxleBlack',_plate(tab.difference(window),(0.,y,0.),X,Z,3.6))
    add('Crossmember','AxleBlack',box((-732.,442.,229.),(73.,84.,6.),2.,1))
    add('Crossmember','AxleBlack',box((-719.,489.,316.),(62.,28.,21.),5.,1))
    add('Crossmember','AxleBlack',box((-685.,442.,281.),(8.,83.,74.),3.,1))
    _bolt(add,np.array([-720.,442.,226.]),-Z,8.,'AxleIron')
    # Body support for the brake hose union.
    add('Crossmember','AxleBlack',box((-1226.,510.,469.),(37.,5.,94.),2.,1))
    add('Crossmember','AxleBlack',box((-1226.,495.,507.),(37.,33.,5.),2.,1))
    _bolt(add,np.array([-1226.,513.,507.]),Y,8.,'AxleZinc')


def _coolant(add):
    # Along the protected edges of the centre tunnel, then up the forward
    # firewall to the two hoses. Opposite-direction bends stay in one sweep.
    for sign,y in ((1,110.),(-1,45.)):
        lane=177.*sign
        path=[(1698.,300.*sign,283.),(1653.,300.*sign,283.),
              (1534.,274.*sign,283.),(1330.,lane,291.),(1160.,lane,294.),
              (1000.,lane,272.),(831.,lane,244.),(689.,lane,215.),
              (568.,lane,211.),(431.,lane,211.),(113.,lane,211.),(-114.,lane,211.),
              (-288.,lane,211.),(-400.,lane,211.),(-472.,lane,211.),
              (-522.,lane,214.),(-587.,lane,227.),(-614.,lane*.94+y*.06,236.),
              (-645.,(lane+y)*.5,258.),(-658.,y+14.*sign,283.),(-667.,y,315.),
              (-674.,y,347.),(-674.,y,380.)]
        add('CoolantPipe','alloy',tube(path,14.5,14,3))
        for x in (1676.,1630.):
            p=np.array([x,300.*sign,283.])
            add('HoseCollars','AxleIron',_collar(p,X,17.,-3.,3.,3.,16))
        add('HoseCollars','hose',cylinder((1623.,300.*sign,283.),(1686.,300.*sign,283.),16.,18))
        add('CoolantPipe','alloy',_collar((-674.,y,373.),Z,15.5,-2.,2.,2.,18))
        for x in (-415.,353.):
            p=np.array([x,lane,208.])
            add('HoseCollars','hose',_collar(p,X,19.,-10.,10.,5.,16))
            add('HoseCollars','AxleIron',_collar(p,X,20.,-5.,5.,3.,16))
            add('HoseCollars','AxleIron',box(p-17*Z,(13.,54.,4.),2.,1))


def build(g):
    g.material('AxleBlack','#39393b',.42,.51)
    g.material('AxleOxide','#574f49',.52,.55)
    g.material('AxleIron','#565551',.52,.56)
    g.material('AxleCast','#53534f',.42,.61)
    g.material('AxleZinc','#a09b85',.75,.44)
    g.material('ChassisRed','#831717',.26,.51)
    def fixed(name,mat,obj):
        prefix='MR2_Subframe_Rear_' if name in ('Crossmember','EngineStay') else 'MR2_Suspension_Rear_'
        if name in ('HoseCollars','CoolantPipe','SplashPan'):
            prefix='MR2_Chassis_'
        return g.part(prefix+name,mat,obj,pivot=CHASSIS)
    def both(name,mat,obj):
        fixed(name,mat,obj)
        fixed(name,mat,obj.copy().apply_scale([1.,-1.,1.]))
    _coolant(fixed)
    _shield(fixed)
    _side_rail(both)
    _crossmember(fixed)
    _sockets(both)
    _lower_arm(both)
    _strut_rod(both)
    _toe_link(both)
    _upright(both,_carrier())
    _damper(both)
    _cables(both)
