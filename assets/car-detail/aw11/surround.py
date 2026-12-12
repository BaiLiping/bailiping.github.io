"""Fixed inner wings, strut tops, hinge rail and striker receiver of the AW11.

The black caps and swept corners are clearest in BaT 31 images 189, 190, 194
and BaT 60 images 116, 117, 118 and 120. The folded lower returns and hidden
latch linkage interpolate between those views. Millimetres in the body frame.
"""
from shapes import (np, math, trimesh, BODY, X, Y, Z, unit, framed, box, lathe,
                    cylinder, ring, tube, pipe, loft, extrude, sample_path)
from shapely.geometry import Polygon, Point, box as rectangle
from scipy.interpolate import PchipInterpolator
from fittings import bolt


def postprocess(doc, binary):
    """Retire four separate old red stampings and both flat wall strips.

    The base GLB batches the cups and aprons with the front fascia and bumper
    corners by material. Its side-wall strips cut through the rear springs.
    No unibody, lid or exterior surface is edited. Check every retained
    vertex, normal and visibility sample after re-encoding.
    """
    for name in ('MR2_Body_Shell_Super_Red_3E5','MR2_Body_Shell_Engine_Bay_Wall'):
        _retain(doc,binary,name)


def _retain(doc,binary,name):
    import DracoPy
    from scipy.spatial import cKDTree

    node = next(n for n in doc['nodes'] if n['name']==name)
    prim, = doc['meshes'][node['mesh']]['primitives']
    ext = prim['extensions']['KHR_draco_mesh_compression']
    assert not set(prim['attributes'])-{'POSITION','NORMAL','_STUDIO_VISIBILITY'}
    view = doc['bufferViews'][ext['bufferView']]
    start = view.get('byteOffset',0)
    data = DracoPy.decode(bytes(binary[start:start+view['byteLength']]))
    x,z,y = data.points.T*18
    y = np.abs(y)
    if name.endswith('_Wall'):
        remove = (y>515)&np.isin(np.rint(x),[-1372.,-1088.,-847.])
        count = 2*24
    else:
        remove = ((x>=-1364)&(x<=-850)&(y>=477)&(y<=629)&(z<=851)&
                  ((x < -863)|(y>532)))
        count = 2*(640+280)
    corners = remove[data.faces]
    assert (corners.any(axis=1)==corners.all(axis=1)).all()
    assert corners.all(axis=1).sum()==count
    keep = ~remove
    ijk = (np.cumsum(keep)-1)[data.faces[~corners[:,0]]]
    pts = np.ascontiguousarray(data.points[keep],dtype=float)
    normals = np.ascontiguousarray(data.normals[keep],dtype=float)
    extra = {}
    if '_STUDIO_VISIBILITY' in prim['attributes']:
        vis = next(a['data'] for a in data.attributes if a['attribute_type']==4)
        extra['_STUDIO_VISIBILITY']=np.ascontiguousarray(vis[keep])
    blob = DracoPy.encode(pts,ijk.astype('uint32'),normals=normals,
                          generic_attributes=extra or None,
                          quantization_bits=22,normal_quantization_bits=16,
                          compression_level=7)
    result = DracoPy.decode(blob)
    assert len(result.faces)==len(ijk)
    drift = np.max(cKDTree(result.points).query(pts)[0])*18.
    assert drift<.002, drift
    print(f'{name} preserved {len(pts)} vertices with max drift {drift:.6f} mm')
    a = np.column_stack([pts, normals,*extra.values()])
    b = np.column_stack([result.points, result.normals,
                         *(a['data'] for a in result.attributes if a['attribute_type']==4)])
    for src,dst in [(a,b),(b,a)]:
        dist,_ = cKDTree(dst).query(src)
        assert np.max(dist)<.00025, (len(src),len(dst),np.max(dist))
    ext['bufferView'] = len(doc['bufferViews'])
    ext['attributes'] = {a['name'] or ('POSITION','NORMAL')[a['attribute_type']]:a['unique_id']
                         for a in result.attributes}
    doc['bufferViews'].append(dict(buffer=0,byteOffset=len(binary),byteLength=len(blob)))
    binary.extend(blob + bytes(-len(blob)%4))
    doc['accessors'][prim['indices']]['count'] = result.faces.size
    for key in prim['attributes']:
        doc['accessors'][prim['attributes'][key]]['count'] = len(result.points)
    doc['accessors'][prim['attributes']['POSITION']].update(
        min=result.points.min(0).tolist(),max=result.points.max(0).tolist())


PREFIX='MR2_EngineBay_'


def _sidewall(x):
    return 526. + np.maximum(0,-1088.-x)*(80./284.)


def _sweep(sections, axes):
    """Join open sheets with nonconvex ends, retaining the rolled edges."""
    import mapbox_earcut
    sections=np.asarray(sections)
    m=loft(sections,caps=False)
    count=sections.shape[1]
    end_faces=[]
    for i,base in [(0,0),(-1,len(m.vertices)-count)]:
        path=np.ascontiguousarray(sections[i][:,axes],dtype='float64')
        f=mapbox_earcut.triangulate_float64(path,np.array([count],dtype='uint32'))
        end_faces.append(f.reshape(-1,3)+base)
    m.faces=np.vstack([m.faces,*end_faces])
    m.fix_normals()
    assert m.is_volume
    return m


def _mirror(mesh,side):
    return mesh if side==1 else mesh.apply_scale([1.,-1.,1.])


def _add(g,group,material,mesh):
    return g.part(PREFIX+group,material,mesh,pivot=BODY)


def _rounded(path,r):
    return Polygon(path).buffer(-r,4).buffer(r,4)


def _inner_wing(g):
    # The supporting shelf necks in around the intercooler and expansion tank.
    # Return the free edge down and under the spring tower. A shallow ridge
    # follows the upper skin almost all the way to the rear stop.
    controls = np.array([
        (-1362,323,837),(-1355,337,836),(-1341,380,834),(-1325,426,831),
        (-1314,455,826),(-1294,483,818),(-1270,496,811),(-1249,492,808),
        (-1226,476,807),(-1209,459,808),(-1193,453,809),(-1165,452,809),
        (-1142,452,809),(-1115,453,809),(-1098,456,809),(-1080,469,806),
        (-1070,481,800),(-1048,501,784),(-1012,504,769),(-954,506,751),
        (-896,508,749),(-850,506,749)],float)
    profile=PchipInterpolator(controls[:,0],controls[:,1:])
    stations=np.unique(np.r_[controls[:,0],np.arange(-1360,-850,8.)])
    rows=[]
    for x,(inner,h) in zip(stations,profile(stations)):
        wall=_sidewall(x)
        w=wall-inner
        # The slender front section narrows next to the fuse box.
        f=min(1.,w/41.)
        # Shorter folded return beside the expansion-reservoir seam.
        depth=np.interp(x,[-1356,-1342,-1324,-1295],[128.,114.,114.,128.])
        edge=h-min(depth,w*.81+45.)
        clear=np.interp(x,[-1260,-1222,-1066,-1030],[0.,1.,1.,0.])
        edge+=(744.-edge)*clear*clear*(3.-2.*clear)
        lip=wall-.48
        shoulder=min(33.,w*.66)
        section=[(inner+shoulder,edge),(inner+shoulder*.63,h-47),
                 (inner+9.3*f,h-24),(inner+3.28*f,h-14),(inner,h-9),
                 (inner+.52*f,h-5.8),(inner+2.35*f,h-2.31),
                 (inner+5.25*f,h-.47),(inner+8.8*f,h),
                 (inner+12*f,h),(inner+14*f,h+1.14),
                 (inner+17*f,h+1.5),(inner+20*f,h+.54),(inner+24*f,h),
                 (lip-9*f,h+.4),(lip-4*f,h+1.8),(lip-f,h+4.6),
                 (lip,h+8),(lip,h+10),(wall+2,h+10),(wall+2,h-4),
                 (inner+12*f,h-4),(inner+6.6*f,h-6.1),(inner+4.5*f,h-12),
                 (inner+12.6*f,h-24),(inner+shoulder*.63+3.,h-47),
                 (inner+shoulder+3.,edge)]
        # The upturn flattens under the stamped circular landing.
        a=np.interp(x,[-1201,-1183,-1098,-1082],[1.,.07,.07,1.])
        section=[(y,z if z<=h else h+(z-h)*a) for y,z in section]
        # A shallow stamped line runs just inside the two inboard studs.
        bead=np.interp(x,[-1246.,-1232.,-1094.,-1081.],[0.,1.,1.,0.])
        section[8:8]=[(inner+5.94*f,h-.38+.26*bead),
                      (inner+6.46*f,h-.31+.95*bead),
                      (inner+6.9*f,h-.25+1.17*bead),
                      (inner+7.5*f,h-.17+1.02*bead),
                      (inner+7.94*f,h-.1+.36*bead)]
        rows.append([(x,y,z) for y,z in section])
    wing=_sweep(rows,[1,2])
    for side in (-1,1):
        shell=_mirror(wing.copy(),side)
        if side>0:
            # The fusible-link cover reaches 746 mm. On this side the
            # apron folds flat and runs just above that service lid.
            x,_,z = shell.vertices.T
            u=np.clip((x+1066.)/21.,0.,1.)
            shell.vertices[:,2]=z+u*u*(3.-2.*u)*(773.+.33*(z-749.)-z)
        _add(g,'TowerApron','paint',shell)
        # Overlapped metal at the back of the strut tower. Blend it into
        # the longitudinal pressing before it reaches the side-cover flange.
        _add(g,'TowerApron','paint',tube([(x,side*y,z) for x,y,z in
            [(-1233.,489.,806.),(-1237.,495.,807.7),(-1243.,501.,808.2),
             (-1246.,515.,808.),(-1246.,542.,808.),(-1246.,569.,808.25)]],
             1.12,9,4))
        # The side cover hides a narrow flange. The opening below reveals
        # the darker recess alongside the fuse box and coolant pipes.
        rows=[]
        for x in (-1360,-1302,-1250,-1170,-1088,-1010,-931,-872,-848):
            w=_sidewall(x)
            h=839 if x>-1302 else 843
            rows.append([(x,side*(w+dy),z) for dy,z in [
                (-8,851),(-7,847),(-5,845),(-2.2,844),(-1.6,h),
                (1.3,h),(1.3,855),(-5.3,855)]])
        _add(g,'TowerApron','paint',_sweep(rows,[1,2]))
        # A top-hat recess, matching the shortened unibody relief around
        # each MacPherson spring. The old flat strips cut through the coil.
        arch=[(-1372,516),(-1244,516),(-1233,527),(-1231,676),
              (-1229,710),(-1225,730),(-1220,740),(-1210,742),
              (-1142,742),(-1088,742),(-1074,742),(-1067,740),
              (-1061,729),(-1058,709),(-1057,654),(-1052,530),
              (-1040,516),(-847,516)]
        rows=[]
        for x,z in arch:
            w=_sidewall(x)
            rows.append([(x,side*(w+dy),z+dz*(855.-z)) for dy,dz in [
                (1.7,0),(.38,.025),(0.,.078),(0.,.88),(-.32,.93),
                (-.24,1.),(9.4,1.),(9.4,0.)]])
        _add(g,'TowerApron','rubber',_sweep(rows,[1,2]))
        # Inverted pan bridges the strut seat to the folded apron.
        pan=_rounded([(-1209,547),(-1197,508),(-1180,484),(-1158,473),
                      (-1127,473),(-1107,481),(-1086,498),(-1071,521),
                      (-1088,527),(-1142,543),(-1211,561)],9.)
        pan=pan.union(Point(-1142,518).buffer(53.8,24))
        pan=pan.intersection(Polygon([(-1220,448),(-1060,448),(-1060,527),
                                      (-1088,527),(-1220,_sidewall(-1220)+1.)]))
        pan=pan.difference(Point(-1142,516).buffer(31.5,12))
        _add(g,'TowerApron','paint',_mirror(extrude(pan,3.8)
            .apply_translation([0,0,743.8]),side))
        # Form a deep reverse curve around the spring. Its upper end tucks
        # under the pan, leaving a continuous wall between engine and tyre.
        sections=[]
        for z,r in [(516,68.6),(548,68.6),(642,68.6),(681,68.6),
                    (694,68.6),(703,65.),(711,61.),(718,56.),
                    (725,53.),(733,52.4),(745,51.4)]:
            f=min(1.,(z-355.)/385.)
            cx=-1160.+18*f
            cy=581.-63*f
            def return_line(d):
                rr=r-d
                arc=[(cx+rr*np.sin(t),cy-rr*np.cos(t))
                     for t in np.linspace(-np.pi/2,np.pi/2,27)]
                return [(-1234.,_sidewall(-1234.)+.7+d),
                        (-1227.,_sidewall(-1227.)-.3+d),
                        (cx-rr-3.,cy+4.8+d),*arc,
                        (cx+r+3+.5*d,cy+2.6+d),(-1065.,526.+d),(-1051.,526.7+d)]
            path=return_line(0.)+return_line(1.7)[::-1]
            sections.append([(x,y*side,z) for x,y in path])
        _add(g,'TowerApron','paint',_sweep(sections,[0,1]))
        # The platform rises locally to receive the underside stop on the lid.
        p=np.array([-1335.,side*468.,833.])
        _add(g,'TowerApron','paint',lathe(p,Z,[(22,-3),(22,0),(20,2),
             (17,3.8),(16,6.1),(14.7,7.3),(11,7.7),(9,7.5),(8,7.15)],32))
        for x,y,z in [(-1347,533,835.2),(-1342,563,834.95)]:
            p=np.array([x,side*y,z])
            _add(g,'TowerApron','paint',ring(p,Z,4.1,.64,20,6))


def _struts(g):
    cap=g.material('strut_top_rubber','#36383d',.045,.52)
    for side in (-1,1):
        # The end of the piston is inclined toward the centre of the car.
        # rear_chassis supplies the lower rubber lip on the spring end plate.
        base=np.array([-1142.,518.*side,734.])
        top=np.array([-1138.,500.*side,809.])
        axis=unit(top-base)
        _add(g,'StrutTower','iron',lathe(base,Z,[(36,-.09),(38,1.),
             (38,2.4),(36,3.8),(31,5.2),(24,6.6),(21.2,9.),(21,15)],32))
        _add(g,'StrutTower','rubber',lathe(base,axis,[(24,11),(26,14),
             (26,19),(24,21),(23,29),(25,33),(28,36),(29,41),(30,48),
             (31,56),(33,63),(35,68)],32))
        _add(g,'StrutTower','paint',lathe(top,Z,[(31,-24),(35,-21),
             (40,-13),(43,-9),(44,-5),(44,0),(43.7,1),(42.5,1.8),
             (40,2.2),(37.7,1.3),(36.6,1.05)],48))
        # Smooth bowl and tiny mould sprue in the original rubber dust cap.
        _add(g,'StrutCap',cap,lathe(top,Z,[(35,1.),(37.8,1.26),(39.1,2.34),
             (39.65,4.8),(39.56,6.3),(39.15,7.3),(39.15,10.7),
             (39.5,11.8),(39.3,13.3),(38.84,14.55),(37.7,15.1),
             (35.5,15.46),(28,15.65),(22.0,15.62),(19.9,15.41),
             (17.35,14.29),(15.5,12.2),(13.75,10.65),(11.1,9.08),
             (8.4,8.3),(5.5,7.92),(2.3,7.83),(1.2,7.94),(.8,8.16)],56))
        _add(g,'StrutCap','black',ring(top+Z*3.94,Z,39.43,.57,50,6))
        # Two inboard studs and the partially concealed outboard fastener.
        for dx,dy in [(38.5,-32.8),(-40.2,-31.2),(-35.5,36.1)]:
            foot=top+[dx,side*dy,1.67]
            _add(g,'StrutTower','paint',lathe(foot,Z,[(10.,-2.41),(10.,-.15),
                (9.,.31),(8.2,.55),(7.7,.58)],22))
            bolt(g,PREFIX+'StrutFasteners',foot+Z*.38,Z,6.95,'zinc','steel',BODY)
            _add(g,'StrutFasteners','steel',lathe(foot,Z,
                [(3.53,7.8),(3.54,10.),(3.12,10.55)],14))


def _prop_and_cover_tabs(g):
    for side in (-1,1):
        # The visible brace terminates in one of the side-cover screws.
        outline=_rounded([(-1099,832),(-1099,821),(-1096,806),(-1086,791),
                          (-1065,787),(-1056,805),(-1050,832)],3.)
        if side==-1:
            outline=outline.difference(Point(-1088,816).buffer(6.6,8))
        plate=framed(extrude(outline,3.4),side*519.2*Y,X,Z)
        _add(g,'SideBracket','paint',plate)
        _add(g,'SideBracket','paint',box((-1080,side*515,800),(47,11,6),2,2))
        for x,y,z in [(-1064,518,821.6),(-1321,586,838)]:
            p=np.array([x,y*side,z])
            n=-side*Y
            _add(g,'SideBracket','paint',lathe(p,n,[(12,-8.5),(12,-4),
                  (11.4,-1.7),(10,.25),(9,.6)],22))
            _add(g,'SideBracket','black',lathe(p,n,[(8.4,.2),(8.4,1.8),
                  (7.2,2.42),(6.,3.2),(5.,4.6),(3.1,4.92)],24))
            for d in (X,Z):
                _add(g,'SideBracket','iron',framed(box((0,0,0),(5.4,.42,.89)),
                    p+n*4.92,d,n))
        if side==-1:
            p=np.array([-1088.,-508.,816.])
            # Nylon pivot and metal retaining tab. The movable stay is built
            # by the viewer's prop module and rotates about this Y axis.
            _add(g,'PropPivot','ivory',lathe(p,Y,[(3.15,-17),(6.1,-17),
                (6.2,-13),(6.24,-10),(8.45,-9.6),(8.8,-8.4),(8.4,-7.2),
                (6.5,-6.8),(6.2,-1.2),(5.14,0),(3.15,0),(3.15,-17)],26))
            _add(g,'PropPivot','gold',ring(p-6.25*Y,Y,6.85,.76,22,6))
            bolt(g,PREFIX+'PropPivot',(-1073,-516,810),Y,4.3,'zinc','steel',BODY)


def _hinges(g):
    # The outer two knuckles remain part of the painted host body. The
    # centre knuckle and arm still rotate with the stock lid's +/-500 pivots.
    for side in (-1,1):
        center=np.array([-853.,500.*side,861.])
        axis=Y*side
        _add(g,'Hinge','steel',lathe(center,axis,[(4.12,-20),(5.4,-19.8),
             (5.4,-18.45),(3.45,-17.95),(3.45,18.3),(4.5,18.9),
             (4.4,20.2),(3.6,20.65)],22))
        for s in (-1,1):
            _add(g,'Hinge','zinc',lathe(center,axis*s,
                 [(3.5,9.),(7.7,9.),(7.65,9.7),(3.5,9.7),(3.5,9.)],18))
        plate=_rounded([(-834,452),(-864,452),(-887,466),(-906,505),
                        (-906,524),(-834,524)],4.)
        floor=extrude(plate,5.2).apply_translation([0,0,829.65])
        _add(g,'HingeSeat','paint',_mirror(floor,side))
        # Folded support, twin plated fixing bolts and stamped stiffeners.
        for y in (483.,514.):
            rib=_rounded([(-888,828),(-887,831),(-867,835),(-857,843),
                          (-849,836),(-850,828)],1.2)
            _add(g,'HingeSeat','paint',framed(extrude(rib,7.),side*y*Y,X,Z))
            seat=np.array([-873.,y*side,833.5])
            _add(g,'HingeSeat','paint',lathe(seat,Z,
                [(9.7,-2.1),(9.7,-1.2),(8.44,1.35),(7.2,1.7)],20))
            bolt(g,PREFIX+'HingeSeat',seat+Z*1.35,Z,5.7,'paint','paint',BODY)
        q=np.array([-896.,506.*side,832.])
        _add(g,'HingeSeat','black',lathe(q,Z,[(6,0),(7.3,.52),(7.3,1.53),
            (6.7,2.1),(4.5,2.85),(2,3.54)],18))


def _weatherseal(g):
    # A pinchweld sweeps round both corners below the hinge mounts. The
    # longer return on the passenger side is visible alongside the prop.
    corners=np.array([(0,-860.1,843.1),(170,-860.4,843.),(309,-861.3,842.6),
            (346,-862.4,842.1),(367,-865,841.8),(382,-869.3,841.3),
            (401,-877.2,840.3),(440,-900.4,838),(468,-914,836.2),
            (487,-918.7,835.6),(502,-920.4,835.4),(519,-921,835.2)])
    curve=PchipInterpolator(corners[:,0],corners[:,1:])
    half=np.unique(np.r_[corners[:,0],np.arange(0,320,31.),np.arange(320,519,7.)])
    rows=[]
    for y in np.r_[-half[:0:-1],half]:
        x,h=curve(abs(y))
        section=[(x+2,h-12),(x+1,h-8),(x+1,h-3),(x+3.1,h-.1),
                 (x+7,h),(x+11,h-1.),(-846,h-1.),(-838,h-5.3),
                 (-838,h-10),(x+17,h-9),(x+9,h-9),(x+6,h-12)]
        rows.append([(u,y,z) for u,z in section])
    _add(g,'HingeSeat','paint',_sweep(rows,[0,2]))
    # A shallow jaw straddles the upright lip. The rounded upper chamber
    # and the thin retaining skirt are different sections of one extrusion.
    path=[(x,y,h) for y,(x,h) in zip(half[::-1],curve(half[::-1]))]
    path += [(x,-y,h) for y,(x,h) in zip(half[1:],curve(half[1:])) if y<=468]
    path += [(-922,-487,835.6),(-931,-500,835.6),(-944,-508,836),
             (-972,-515,837.6),(-1024,-519.9,839),(-1063,-521.,839),
             (-1086,-523.,839),(-1124,-529,839),(-1161,-539,839),
             (-1204,-551,839),(-1239,-561,839),(-1265,-568,839)]
    from scipy.interpolate import CubicSpline
    path=np.array(path,float)
    arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
    spline=CubicSpline(arc,path,bc_type='natural')
    u=arc
    p,t=spline(u),spline(u,1)
    out=trimesh.unitize(np.cross(Z,t))
    up=np.cross(trimesh.unitize(t),out)
    section=[(5.35,-7.41),(5.63,-3.22),(6.51,-.65),(6.49,1.45),
             (5.65,3.54),(4.,5.18),(1.6,6.),(-1.3,6.1),(-3.73,5.39),
             (-5.85,3.99),(-7.17,2.),(-7.5,-.4),(-7.,-2.73),
             (-5.58,-4.24),(-4.6,-4.54),(-4.72,-5.1),(-5.65,-5.57),
             (-5.6,-6.69),(-4.09,-7.61),(-1.,-7.73),(.73,-6.14),
             (1.32,-5.02),(1.82,-8.13),(3.95,-8.1)]
    seal=np.stack([p+out*x+up*z for x,z in section],axis=1)
    _add(g,'Weatherseal','rubber',_sweep(seal,[0,2]))
    _add(g,'Weatherseal','hose',pipe(p-out*5.45-up*6.28,trimesh.unitize(t),.67,7))


def _firewall(g):
    # The acoustic blanket follows the partition and turns under the ledge.
    # Leave the battery-side recess clear right up to the original bulkhead.
    blanket=g.material('firewall_stipple','#272622',.025,.82)
    skins=[]
    for y in (-501,-488,-463,-416,-373,-302,-256,-200,-139,-80,-19,61,
              112,141,158,166):
        x=-680.7-1.6*math.cos(.034*y)
        skins.append([(x,y,509),(x-2,y,548),(x-3.4,y,621),(x-2,y,685),
              (x-4.1,y,755),(x-3.9,y,797),(x-7.8,y,809),(x-13.,y,816),
              (x-25.,y,823),(x-78.,y,826),(x-142.,y,831),(x-164.,y,834),
              (x-163.,y,841),(x-67.,y,836),(x-18,y,830),(-675,y,813),(-675,y,509)])
    _add(g,'Firewall',blanket,_sweep(skins,[0,2]))
    # Fold the lower edge over the step to the underbody partition.
    _add(g,'Firewall','black',box((-698.,0.,508.8),(42.5,1004.,4.7),1.4,2))
    for y in (-465,-371,-245,-103,-44,67,140):
        x=-684.6-1.6*math.cos(.034*y)
        _add(g,'Firewall',blanket,tube([(x+2.3,y,575),(x+.7,y+1.5,595),
            (x-.7,y+1.7,621),(x+1.9,y,680),(x-.4,y-.6,755),
            (x+.8,y,779),(x+2.6,y,789)],3.3,10,3))
    for y in (-448,-298,-163,8,121):
        p=np.array([-679.,y,792.])
        _add(g,'Firewall','black',lathe(p,-X,[(3,0),(3,6.3),(8,6.6),
             (8,7.85),(7.3,8.35),(4.18,8.51),(3.9,9.1),(3.,9.2)],18))
    # Finish the two open ends of the firewall shelf with formed red returns.
    for side in (-1,1):
        upright=_rounded([(-861,552),(-807,535),(-685,527),(-680,797),
                          (-728,826),(-860,834)],7.)
        if side>0:
            # Recess for the adjoining battery ground boss and fuse bracket.
            upright=upright.intersection(rectangle(-848,500,-675,840))
        y=506.1 if side<0 else 509.1
        _add(g,'Firewall','paint',framed(extrude(upright,9.0),side*y*Y,X,Z))
        for z in (581,790):
            p=np.array([-840.,side*(y-4.8),z])
            _add(g,'Firewall','black',lathe(p,-side*Y,[(6,-1),(7,.5),
                (6.2,1.9),(5.6,2.45),(4.3,2.93)],16))


def _latch(g):
    # Folded rear cross-member. Clearance at the two ends of the red bridge
    # is deliberate, for the cooler-to-lid gap and the overflow bottle.
    lip=[]
    for y,front,h in [(-601,-1351,844),(-510,-1352,843),(-402,-1354,843),
                     (-266,-1355,841),(-174,-1354,839),(-118,-1352,838),
                     (118,-1352,838),(174,-1354,839),(266,-1355,841),
                     (402,-1354,843),(510,-1352,843),(601,-1351,844)]:
        lip.append([(front,y,780),(front,y,h-9),(front-.6,y,h-4),
                    (front-2,y,h-1.4),(front-5,y,h),(-1365,y,h),
                    (-1365,y,780)])
    _add(g,'LatchBridge','paint',_sweep(lip,[0,2]))
    # A radiused, forward-opening throat accepts the horizontal 24 mm bow
    # on the original engine lid. Its pilot holes pass through both layers.
    gap=rectangle(-1339,-16,-1297,16).union(Point(-1339,0).buffer(16,10))
    base=_rounded([(-1364,-174),(-1346,-174),(-1340,-131),(-1325,-115),
                   (-1316,-101),(-1316,101),(-1325,115),(-1340,131),
                   (-1346,174),(-1364,174)],5.2)
    stamp=_rounded([(-1360,-75),(-1313,-72),(-1308,-63),(-1310,-43),
                    (-1316,-35),(-1317,35),(-1310,43),(-1308,63),
                    (-1313,72),(-1360,75)],3.7)
    for y in (-58,-23,23,58):
        q=Point(-1321,y).buffer(2.42 if abs(y)==58 else 1.67,5)
        stamp=stamp.difference(q)
        base=base.difference(q)
    _add(g,'LatchBridge','paint',extrude(base.difference(gap),4.3).apply_translation(Z*828.6))
    _add(g,'LatchBridge','paint',extrude(stamp.difference(gap),2.6).apply_translation(Z*832.0))
    for side in (-1,1):
        _add(g,'LatchBridge','paint',box((-1340,side*46,833.49),(34.,9.,3.4),1.68,2))
        _add(g,'LatchBridge','paint',box((-1352,side*63,827.),(12.,17.,23.),3,2))
        _add(g,'LatchBridge','paint',tube([(-1358,side*87,829),
              (-1342,side*85,830.1),(-1327,side*79,830.4),(-1318,side*70,829.4)],1.73,10,3))
        bolt(g,PREFIX+'Latch',(-1325.,side*84.,830.6),Z,5.1,'gold','steel',BODY)
    # Front-facing zinc latch plate, two pivots and opposing stamped pawls.
    plate=_rounded([(-87,792),(-85,819),(-71,825),(71,825),(85,819),
                    (87,792),(58,784),(-57,784)],5.)
    _add(g,'Latch','gold',framed(extrude(plate,3.2),-1321.*X,Y,Z))
    for y in (-55,47):
        pin=np.array([-1327.,y,812.])
        _add(g,'Latch','steel',lathe(pin,X,[(7,-.65),(8,.16),(8,2),
             (5.2,3),(5.2,14),(6.44,14.4),(6.,16.)],18))
    pawls=[
        [(-58,799),(-64,814),(-54,824),(-27,824),(-11,818),
         (-4,812),(-12,808),(-33,811),(-43,798)],
        [(60,799),(62,817),(52,829),(39,831),(33,841),
         (27,841),(21,828),(9,823),(8,819),(36,813),(48,797)]]
    for i,outline in enumerate(pawls):
        _add(g,'Latch','gold',framed(extrude(_rounded(outline,1.5),4.7),
                                     (-1317.2+3*i)*X,Y,Z))
    for y in (-60,61):
        bolt(g,PREFIX+'Latch',(-1316.,y,806.),X,5.3,'gold','steel',BODY)
    # Visible return spring under the U-shaped slot.
    t=np.linspace(0,math.tau*14,154)
    p=np.column_stack([-1336.+6.2*np.cos(t),np.linspace(-28,28,len(t)),
                       816.+6.2*np.sin(t)])
    _add(g,'Latch','iron',pipe(p,trimesh.unitize(np.gradient(p,axis=0)),1.18,7))
    _add(g,'Latch','iron',cylinder((-1336,-29,816),(-1336,29,816),4.,16))
    for s in (-1,1):
        _add(g,'Latch','gold',box((-1330,s*30.,815.),(18,3.,16.),1.3,1))
    # Sheathed release cable follows the back of the cooler.
    _add(g,'Latch','rubber',tube([(-1323,65,799),(-1331,83,793),
          (-1341,122,784),(-1347,167,774),(-1349,258,765),
          (-1349,332,756),(-1349,428,738),(-1340,470,718),
          (-1300,493,683),(-1264,512,659)],3.45,12,4))
    for y,z in [(161,774),(321,757)]:
        _add(g,'Latch','steel',box((-1351,y,z),(11,12,4),1.4,1))
        _add(g,'Latch','steel',ring((-1348,y,z),Y,4.0,1.03,16,6))


def build(g):
    _inner_wing(g)
    _struts(g)
    _prop_and_cover_tabs(g)
    _hinges(g)
    _weatherseal(g)
    _firewall(g)
    _latch(g)
