"""Inner pressings, door seal, striker, and artwork of the AW11 engine cover.

The installed 1988 car in BaT 49,633 pictures 187–190 shows both faces of the
duct and all four service notices. Photo 188 resolves the blue table and C2
diagram. The small yellow catch label and concealed folds are approximate.
All positions are full-size mm in the lid's closed position.
"""
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import PchipInterpolator
from shapely.geometry import Point, Polygon, box as rectangle
from shapes import (np, math, trimesh, X, Y, Z, unit, cylinder, tube, ring,
                    lathe, loft, box, extrude)
from surround import _sweep
from fittings import bolt

LID='Pivot_Engine_Lid'
KEY='MR2_EngineLid_'
PAINT='lidPressedSteel'


def postprocess(doc,binary):
    """Retain the exterior, the louver crossbar, both hinge leaves and pivots.

    The molded skin and the old detached reinforcements share one material.
    Only the hidden, lower two rows in the left vent throats change on the
    skin. The perimeter of the openings and the two upper rows stay in place.
    """
    import DracoPy
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    node=next(n for n in doc['nodes'] if n['name']==KEY+'Super_Red_3E5')
    prim,=doc['meshes'][node['mesh']]['primitives']
    ext=prim['extensions']['KHR_draco_mesh_compression']
    view=doc['bufferViews'][ext['bufferView']]
    start=view.get('byteOffset',0)
    data=DracoPy.decode(bytes(binary[start:start+view['byteLength']]))
    original=data.points.astype(float)
    xyz=original[:,[0,2,1]]*[18.,-18.,18.]
    verts,ind=np.unique(np.round(xyz,2),axis=0,return_inverse=True)
    i,j,k=ind.ravel()[data.faces].T
    edges=coo_matrix((np.ones(len(i)*3),(np.r_[i,j,k],np.r_[j,k,i])),
                     shape=(len(verts),len(verts)))
    _,groups=connected_components(edges,directed=False)
    cid=groups[ind.ravel()]
    counts=np.bincount(groups[i])[cid]
    # Remove the old perimeter, flat backing, two ribs and decal surround.
    keep=~np.isin(counts,[360,32,392])
    keep&=~((counts==108)&(xyz[:,1]<0))
    assert np.all(keep[data.faces]==keep[data.faces[:,0],None])
    filtered=keep[data.faces[:,0]]
    assert filtered.sum()==11184
    faces=(np.cumsum(keep)-1)[data.faces[filtered]]
    p=np.ascontiguousarray(original[keep])
    normals=np.ascontiguousarray(data.normals[keep],dtype=float)
    vis=next(a['data'] for a in data.attributes if a['name']=='_STUDIO_VISIBILITY')
    vis=np.ascontiguousarray(vis[keep])
    x,y,z=xyz[keep].T
    inner=((counts[keep]==10500)&(y>115.)&(y<469.)&(x>-1304)&(x<-942)&
           ((abs(z-911.)<.08)|(abs(z-916.)<.08)))
    assert inner.sum()==1376
    # Leave about 3.5 mm of sheet at the rolled underside instead of a
    # 12 mm deep blind slot when viewed obliquely from the rear of the car.
    p[inner,1]=(919.5+(z[inner]-911.)*.15)/18.
    normals[inner,1]/=.15
    normals[inner]=trimesh.unitize(normals[inner])
    blob=DracoPy.encode(p,faces.astype('uint32'),normals=normals,
        generic_attributes={'_STUDIO_VISIBILITY':vis},quantization_bits=22,
        normal_quantization_bits=16,compression_level=7)
    result=DracoPy.decode(blob)
    v=next(a['data'] for a in result.attributes if a['name']=='_STUDIO_VISIBILITY')
    assert result.faces.size==faces.size
    target=cKDTree(np.hstack([result.points,result.normals,v]))
    assert target.query(np.hstack([p,normals,vis]))[0].max()<.00025
    # Verify original positions against the encoded result, including the
    # entire exposed surface, the hinge bearings and the upper louver lips.
    fixed=original[keep][~inner]
    drift=cKDTree(result.points).query(fixed)[0].max()*18
    assert drift<.002
    print(f'Lid retained {len(fixed)} exterior and rig vertices with max drift {drift:.6f} mm')
    ext['bufferView']=len(doc['bufferViews'])
    ext['attributes']={a['name'] or ('POSITION','NORMAL')[a['attribute_type']]:a['unique_id']
                       for a in result.attributes}
    doc['bufferViews'].append(dict(buffer=0,byteOffset=len(binary),byteLength=len(blob)))
    binary.extend(blob+bytes(-len(blob)%4))
    doc['accessors'][prim['indices']]['count']=result.faces.size
    for a in prim['attributes'].values(): doc['accessors'][a]['count']=len(result.points)
    doc['accessors'][prim['attributes']['POSITION']].update(
        min=result.points.min(0).tolist(),max=result.points.max(0).tolist())


def _add(g,group,m,mat=PAINT):
    g.part(KEY+group,mat,m,pivot=LID)


def _path(bounds,r,n=10):
    x0,x1,y0,y1=bounds
    xy=[]
    for i,(cx,cy) in enumerate([(x1-r,y1-r),(x0+r,y1-r),(x0+r,y0+r),(x1-r,y0+r)]):
        a=np.linspace(i*math.pi/2,(i+1)*math.pi/2,n+1)
        xy.extend(zip(cx+r*np.cos(a),cy+r*np.sin(a)))
    return xy


def _frame(bounds,rad,profile,perimeter=False):
    """Roll a pressed sheet section along the hem or one of the recesses."""
    x0,x1,y0,y1=bounds
    rows=[]
    for d,z in profile:
        row=_path((x0+d,x1-d,y0+d,y1-d),rad-d)
        if perimeter:
            # Follow the outer skin flare. The raised corner at the prop
            # socket keeps the nylon clip visible below the side fold.
            result=[]
            for (x,y),(xx,_) in zip(row,row[1:]+row[:1]):
                result.append((x,y))
                stations=[q for q in (-1088.,-1077.,-1066.,-1058.,-1033.,-1022.,-1012.,-995.)
                          if min(x,xx)<q<max(x,xx)]
                result.extend((q,y) for q in sorted(stations,reverse=xx<x))
            pts=np.array(result)
            x,y=pts.T
            y+=np.sign(y)*np.interp(x,[-1370,-1088,-849],[100,20,20])
            lift=np.interp(x,[-1088,-1058,-1033,-995],[0.,1.,1.,0.])
            z=z+(y<0)*lift*max(0.,(861.-z)*.48)
        else:
            pts=np.asarray(row)
        rows.append(np.column_stack([pts,np.broadcast_to(z,len(pts))]))
    return loft(rows,closed=True)


def _pressings(g):
    hem=_frame((-1368.,-852.,-506.,506.),47.,[
        (0.,866.5),(.34,864.7),(1.4,863.8),(3.8,863.8),(4.5,864.6),
        (5.8,864.6),(7.7,862.3),(11.5,853.5),(13.7,849.2),(16.4,846.8),
        (19.8,845.6),(23.,845.5),(26.3,846.1),(29.2,848.2),(31.8,851.4),
        (34.9,859.2),(37.3,862.6),(40.1,864.),(43.,864.6),(43.,866.5)],True)
    # Relief for both rotating bearings and the fixed hinge-pin heads.
    relief=[cylinder((-853.,s*478.,861.),(-853.,s*522.,861.),8.52,32) for s in (-1,1)]
    for s in (-1,1):
        for x,y,r in [(-989.,507.,4.7),(-1280.,562.,4.3),(-1347.,114.,3.1)]:
            relief.append(cylinder((x,s*y,838.),(x,s*y,862.),r,22))
        relief.append(extrude(rectangle(-1166.,526*s-1.6,-1150.,526*s+1.6)
            .buffer(3.83,6),24.).apply_translation(Z*850.))
    _add(g,'Hem',trimesh.boolean.difference([hem,*relief],engine='manifold'))
    # A shallow rectangular pan sits almost flush with the skin. The four
    # decals stay inside the flat area all the way round the sloped wall.
    _add(g,'Baffle',_frame((-1319.,-936.,-477.,-102.),38.,[
        (0.,866.5),(.2,865.),(2.4,864.),(4.4,864.),(6.7,862.6),
        (9.2,856.2),(11.,853.2),(12.7,851.9),(14.8,851.3),(17.4,851.4),
        (20.,852.2),(22.2,854.4),(26.3,861.2),(28.4,862.6),
        (30.4,863.),(32.4,863.2),(34.5,864.1),(34.6,866.6)]))
    _add(g,'Baffle',box((-1127.5,-289.5,864.9),(322.,314.,3.4),1.4,2))
    # Shallow panel directly behind the small yellow warning.
    _add(g,'Baffle',box((-913.,-289.,865.1),(54.,354.,2.8),1.39,3))
    # Paired hat sections join both transverse return flanges. Shallow
    # scallops interrupt the flat crown at the same height on both sides.
    data=[(-1333.,88.,32.,859.),(-1320.,86.,33.,851.4),
          (-1300.,83.,31.,848.5),(-1260.,80.,30.,848.8),(-1186.,77.,29.,850.),
          (-1131.,77.,28.,850.5),(-1124.,77.,28.,851.),(-1118.,77.,28.,854.),
          (-1110.,77.,28.,855.),(-1090.,77.,28.,855.),(-1083.,77.,28.,853.),
          (-1078.,77.,28.,850.),(-1063.,77.,28.,849.),(-1005.,81.,28.,848.),
          (-962.,87.,28.,848.),(-944.,90.,30.,849.),(-917.,95.,33.,846.5),
          (-891.,98.,36.,852.),(-882.,98.,37.,860.)]
    p=PchipInterpolator(np.array(data)[:,0],np.array(data)[:,1:])
    for s in (-1,1):
        rows=[]
        for x in np.unique(np.r_[np.array(data)[:,0],np.arange(-1320.,-883.,13.)]):
            y,w,z=p(x)
            sides=[(0.,z+.2),(.27,z+.3),(.46,z+.12),(.54,z+.35),
                   (.61,z+1.23),(.68,z+2.65),(.83,862.),(.9,864.1),
                   (.97,864.9),(1.,864.9),(1.,866.6)]
            sect=[(-dy,dz) for dy,dz in sides[:0:-1]]+sides
            rows.append([(x,s*(y+w*dy),dz) for dy,dz in sect])
        _add(g,'Ribs',_sweep(rows,[1,2]))
    profile=[(-1007.,866.55),(-1007.,864.6),(-993.,864.),(-985.,862.2),
             (-978.,857.8),(-971.,855.8),(-963.,855.6),(-935.,856.2),
             (-925.,857.1),(-916.,860.2),(-907.,864.3),(-879.,864.7),
             (-879.,866.55)]
    _add(g,'Ribs',_sweep([[(x,y,z) for x,z in profile] for y in (-83.,83.)],[0,2]))



def _duct(g):
    # The opening is surrounded by a red flange with a thinner rubber skirt.
    # Its rear edge sits almost flush, while both side pieces turn down into
    # the engine bay. It follows the real through-vent, never the blind bank.
    _add(g,'Duct',_frame((-1323.,-923.,99.,487.),32.,[
        (0.,866.5),(.9,864.3),(2.2,862.8),(3.3,856.7),(6.1,853.5),
        (11.,853.6),(14.,855.1),(16.,859.5),(19.,863.6),(20.5,865.3),
        (20.,866.7)]))
    gasket=_frame((-1320.,-924.,100.,485.),29.,[
        (0.,861.),(.45,852.),(1.1,849.),(2.4,848.),(2.4,845.),
        (3.3,841.),(4.85,838.7),(6.45,838.3),(7.7,838.8),(8.3,840.),
        (8.5,843.),(10.3,848.2),(11.,849.),(11.25,852.),
        (12.45,856.8),(11.3,861.3)])
    x,y,z=gasket.vertices.T
    z+=(861.-z)*np.interp(x,[-1310.,-1297.,-1278.,-968.,-935.],[.47,.36,0.,0.,.04])
    _add(g,'Duct',gasket,'ductSeal')
    for y in (135.,290.,450.):
        p=np.array([-1315.,y,851.4])
        _add(g,'Duct',lathe(p,-Z,[(3.,-4.),(5.3,-1.),(5.8,1.3),
              (5.5,2.4),(4.5,3.),(2.4,2.51),(1.2,1.9)],22),'black')
    for s in (-1,1):
        cy=292.5+185.*s
        for x in (-1261.,-969.):
            q=np.array([x,cy,845.])
            _add(g,'Duct',lathe(q,-Z,[(3.,-3.),(4.8,0.),(4.9,1.3),
                (4.,2.15),(1.2,2.4)],18),'black')
    # The retained narrow cross-tie ends short of the revised inner sheet.
    # A returned spine carries the turned-in lip at every divider.
    _add(g,'Duct',box((-1123.,293.,915.6),(344.,9.1,8.5),1.25,2))
    for x in np.linspace(-1267.,-983.,15)[:-1]+284./28.-1.84:
        # A narrow return catches the light on the underside of each vane.
        _add(g,'Duct',box((x,302.,919.35),(5.4,320.,2.74),1.18,2))
        _add(g,'Duct',lathe((x,293.,901.18),-Z,[(1.36,-.4),(1.83,.1),
                                (1.66,.56),(.94,.82)],12))
        for s in (-1,1):
            _add(g,'Duct',box((x,293.+s*6.7,916.9),(5.3,6.1,4.5),1.48,1))


def _latch(g):
    # Long oval relief and its two short keyways. The center slot is a
    # cut through the pressing, with a second layer and round bail behind.
    throat=Point(0.,0.).buffer(1.,24)
    from shapely.affinity import scale,translate
    throat=translate(scale(throat,13.7,44.),-1329.,0.)
    throat=throat.union(rectangle(-1350.,-8.,-1306.,8.)).buffer(2.,6)
    pan=Polygon([(-1356.,-83.),(-1337.,-82.),(-1289.,-76.),
                 (-1289.,76.),(-1337.,82.),(-1356.,83.)]).buffer(-8.,6).buffer(8.,6)
    pan=pan.intersection(rectangle(-1347.,-84.,-1285.,84.))
    _add(g,'Striker',extrude(pan.difference(throat),2.3).apply_translation(849.2*Z))
    _add(g,'Striker',extrude(pan.buffer(-1.,4).difference(throat.buffer(-.3,3)),
                            4.9).apply_translation(852.64*Z))
    _add(g,'Striker',extrude(throat.buffer(1.5),2.).apply_translation(855.*Z),'lidPocket')
    _add(g,'Striker',box((-1315.,0.,861.),(64.,154.,11.),5.,3))
    _add(g,'Striker',box((-1294.,0.,856.),(15.,145.,6.),2.9,2))
    for s in (-1,1):
        for x,y in [(-1300.,58.),(-1336.,63.)]:
            p=np.array([x,s*y,848.5])
            _add(g,'Striker',lathe(p,-Z,[(4.0,-2.),(4.65,0.),(4.6,.7),
                 (3.85,1.65),(2.,1.5),(1.4,.82)],20),'zinc')
            _add(g,'Striker',cylinder(p-.3*Z,p-1.05*Z,1.28,12),'lidPocket')
        _add(g,'Striker',tube([(-1345,s*85,851),(-1330,s*79,850),
             (-1303,s*77,851),(-1291,s*74,850),(-1288,s*71,851)],3.,12,4))
    # Painted round bar, with a narrow zinc-colored wear area at the catch.
    _add(g,'Striker',tube([(-1344.,0.,857.),(-1344.,0.,843.),
         (-1343.5,0.,837.),(-1341.,0.,833.7),(-1338.,0.,833.),
         (-1327.,0.,833.),(-1323.,0.,834.),(-1321.,0.,838.),
         (-1321.,0.,844.),(-1321.,0.,856.)],3.7,18,4))
    _add(g,'Striker',lathe((-1333.,0.,832.98),X,[(3.7,-2.5),(3.77,-2.1),
                                (3.78,1.6),(3.7,2.)],20),'steel')
    for x in (-1344.,-1321.):
        _add(g,'Striker',lathe((x,0.,854.1),-Z,[(4.3,-1.),(5.2,.02),
                (4.8,.64),(3.6,.89)],18))
    for x,y in [(-1295.,26.),(-1338.,-40.)]:
        p=np.array([x,y,848.15])
        _add(g,'Striker',ring(p,Z,2.7,.58,18,6))
        _add(g,'Striker',cylinder(p+.3*Z,p-.32*Z,2.32,16),'lidPocket')


def _hardware(g):
    for s in (-1,1):
        # The existing leaf contains the rotating hinge barrel. Paint extends
        # over both flanged hex heads on each side.
        for x in (-921.,-905.):
            bolt(g,KEY+'HingeLeaf',(x,s*500.,847.4),-Z,4.52,PAINT,PAINT,LID)
        p=np.array([-1335.,s*468.,855.])
        _add(g,'BumpStop',lathe(p,-Z,[(11.,-12.),(14.,-10.),(15.,-4.),
             (14.,-2.),(13.,.6),(11.,1.2)],28))
        _add(g,'BumpStop',lathe(p,-Z,[(10.,-1.),(11.3,.3),(11.35,1.3),
             (10.4,2.1),(10.5,2.8),(11.,3.2),(10.9,4.7),(10.2,5.2),
             (9.84,10.6),(9.38,12.),(8.15,13.5),(7.2,13.95),(4.8,14.),
             (3.7,13.2),(3.3,11.3),(2.1,11.)],32),'ductSeal')
        _add(g,'BumpStop',cylinder(p-10.4*Z,p-11.05*Z,2.55,16),'black')
        # Dark recesses in the edge fold, with turned steel lips.
        for x,y,z,r in [(-989.,507.,845.95,5.),(-1280.,562.,846.1,4.6),
                        (-1347.,114.,845.92,3.55)]:
            p=np.array([x,s*y,z])
            _add(g,'Hem',ring(p,-Z,r,.87,22,6))
            _add(g,'Hem',cylinder(p+5.*Z,p+6.*Z,r+.2,22),'lidPocket')
        p=np.array([-1158.,s*526.,852.])
        _add(g,'Hem',_frame((-1172.,-1144.,s*526.-7.3,s*526.+7.3),6.8,[
             (0.,848.),(.2,846.1),(.9,845.25),(1.8,845.1),(2.9,846.4),(3.3,848.1)]))
        _add(g,'Hem',box(p,(25.,12.,1.4),.62,3),'lidPocket')



# The five stickers are drawn directly in plan, never projected from a photo.
# Use the legible photographed headings, service values, diagram and code marks.
_PAPER='#fffef5'
_BLUE='#163766'
_INK='#242122'
_JP='/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
_FONT='/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf'
_NARROW='/usr/share/fonts/truetype/liberation/LiberationSansNarrow-Bold.ttf'


@lru_cache(maxsize=96)
def _font(path,size):
    return ImageFont.truetype(path,int(size))


def _line(d,x,y,w,s,px,ink=_INK,align='l',face=_FONT):
    # All text drawn on the graphic stays inside its printed field.
    f=_font(face,px)
    while f.getlength(s)>w and px>8:
        px-=1
        f=_font(face,px)
    d.text((x+(w*.5 if align=='m' else 0),y),s,fill=ink,font=f,anchor=align+'m')


def _service():
    art=Image.new('RGB',(1040,360),_PAPER)
    d=ImageDraw.Draw(art)
    d.rounded_rectangle((10,10,1029,349),radius=18,outline=_INK,width=4)
    for i,words in enumerate([
        ('AIR  CLEANER  SERVICE',
         'REPLACE ELEMENT EVERY 30,000 MILES  (48,000 km)  OR 36 MONTHS.',
         'FOR DRIVING ON DUSTY ROAD CLEAN ELEMENT EVERY 5,000 MILES  (8,000 km)',
         'OR 6 MONTHS AND REPLACE EVERY 30,000 MILES  (48,000 km)  OR 36 MONTHS.'),
        ('ENGINE  OIL  &  OIL  FILTER  SERVICE',
         'REPLACE ENGINE OIL & OIL FILTER',
         'UNDER NORMAL CONDITIONS EVERY 10,000 MILES  (16,000 km)  OR 12 MONTHS.',
         'UNDER SEVERE CONDITIONS EVERY 5,000 MILES  (8,000 km)  OR 6 MONTHS.'),
        ('SUPERCHARGER  OIL  SERVICE',
         'INSPECT THE OIL LEVEL EVERY 30,000 MILES  (48,000 km)  OR 36 MONTHS.',
         'USE TOYOTA SUPERCHARGER OIL OR EQUIVALENT FOR REPLENISHMENT.',
         'SEE OWNER’S MANUAL FOR DETAILS.')]):
        y=33+i*99
        _line(d,36,y,961,words[0],28)
        for j,s in enumerate(words[1:]):
            _line(d,28,y+25+21*j,984,s,21)
    _line(d,41,328,92,'16030',24)
    _line(d,923,321,98,'C6',43)
    return art


def _coolant():
    art=Image.new('RGB',(1040,460),_PAPER)
    d=ImageDraw.Draw(art)
    d.rounded_rectangle((10,10,1029,449),radius=12,outline=_BLUE,width=3)
    d.line((383,10,383,449),fill=_BLUE,width=3)
    for top,h,title,left,right in [
        (10,110,'ご  注  意',['冷却水の交換に特別な','注意が必要です。'],
         ['整備手帳に従い確実に注水をおこなって','ください。','注水が完全でないと、エンジンを損傷する','ことがあります。']),
        (120,151,'NOTICE',['THIS VEHICLE','REQUIRES SPECIAL','COOLANT FILLING','PROCEDURE.'],
         ['READ OWNER’S OR REPAIR MANUAL','FOR FILLING COOLANT PROPERLY.','FAILURE TO DO SO COULD RESULT','IN SERIOUS DAMAGE TO ENGINE.']),
        (271,178,'A V I S',['CE VÉHICULE','EXIGE UN PROCÉDÉ','PARTICULIER POUR','FAIRE LE PLEIN DU','RADIATEUR.'],
         ['PRIÈRE DE LIRE LE MANUEL','DE SERVICE OU DU PROPRIÉTAIRE','POUR FAIRE LE PLEIN DU','RADIATEUR CORRECTEMENT.','À DÉFAUT DE QUOI LE MOTEUR','POURRAIT SUBIR DE SÉRIEUX DOMMAGES.'])]:
        jp=top==10
        face=_JP if jp else _FONT
        d.rectangle((11,top+1,383,top+48),fill=_BLUE)
        d.line((10,top+h,1029,top+h),fill=_BLUE,width=3)
        _line(d,12,top+24,370,title,36 if jp else 43,_PAPER,'m',face)
        for x,w,words,t,b in ((25,345,left,top+50,top+h-3),(400,605,right,top+5,top+h-4)):
            for i,s in enumerate(words):
                y=t+(b-t)*(i+.5)/len(words)
                _line(d,x,y,w,s,min(25,int((b-t)/len(words))),_BLUE,'l',face)
    return art


def _emission():
    art=Image.new('RGB',(1040,557),_PAPER)
    d=ImageDraw.Draw(art)
    def line(x,y,w,s,p=21,align='l'):
        _line(d,x,y,w,s,p,_BLUE,align)
    d.rectangle((19,16,1021,498),outline=_BLUE,width=3)
    d.rectangle((19,16,338,70),fill=_BLUE)
    _line(d,31,43,299,'T O Y O T A',43,_PAPER,'m')
    line(345,31,664,'VEHICLE   EMISSION   CONTROL   INFORMATION',23,'m')
    line(344,58,666,'TOYOTA    MOTOR    CORPORATION',21,'m')
    d.line((338,44,1021,44),fill=_BLUE,width=2)
    for y in (70,111,205,244,332,390,453):
        d.line((19,y,1021,y),fill=_BLUE,width=2)
    line(44,81,934,'ENGINE  FAMILY    JTY1.6V5FBS3                 EVAP.  FAMILY    EV-E',21)
    line(95,101,848,'96.8  CID                    EFI / EGR / O₂ S / TWC',21,'m')
    for j,s in enumerate(('MAKE  ALL  ADJUSTMENTS  (EXCEPT  VALVE  CLEARANCE)  WITH',
            'ENGINE  AT  NORMAL  OPERATING  TEMPERATURE.  AIR  CLEANER',
            'INSTALLED.  ALL  ACCESSORIES  TURNED  OFF.  COOLING  FAN  OFF',
            'AND  TRANSMISSION  IN  NEUTRAL.')):
        line(33,122+17*j,968,s,18)
    line(40,194,960,'ENGINE  TUNE-UP  SPECIFICATIONS  FOR  ALL  ALTITUDES',22,'m')
    d.line((292,205,292,453),fill=_BLUE,width=2)
    for y,l,c in [(215,'IDLE   SPEED   AND',None),(234,'FAST   IDLE   SPEED',None),
        (254,'IGNITION  TIMING','10° WITH THE CHECK CONNECTOR SHORT-'),
        (273,'AT  IDLE','CIRCUITED.'),(293,'(° BTDC)',None),
        (344,'IDLE MIXTURE','IDLE MIXTURE SCREW IS PRESET AND SEALED'),
        (363,'SETTING','AT FACTORY. ADJUSTMENT DURING TUNE-UP'),
        (381,'','IS NOT RECOMMENDED.'),
        (401,'VALVE  CLEARANCE','INTAKE       0.006–0.010   IN.   (0.15–0.25 mm)'),
        (421,'','EXHAUST   0.008–0.012   IN.   (0.20–0.30 mm)'),
        (441,'','WITH ENGINE AT COLD.')]:
        line(34,y,244,l,19)
        if c: line(308,y,696,c,19)
    line(308,224,676,'N / A    (AUTOMATICALLY  CONTROLLED.)',22)
    line(363,304,312,'CHECK CONNECTOR',21)
    for col,rows in enumerate(([1],[0,1,2],[0,1,2],[0,1,2],[],[0,2],[],[0,1,2],[0,1,2])):
        for row in rows:
            x,y=715+26*col,266+20*row
            d.rectangle((x,y,x+26,y+20),outline=_BLUE,width=2)
    for x,y in ((782,275),(755,295)):
        d.line((x-25,y,x,y),fill=_BLUE,width=4)
        d.polygon([(x-3,y-6),(x+14,y),(x-3,y+6)],fill=_BLUE)
    line(33,465,964,'THIS VEHICLE CONFORMS TO U.S. EPA REGULATIONS APPLICABLE TO',21)
    line(33,485,964,'1988  MODEL  YEAR  NEW  LIGHT-DUTY  VEHICLES.',21)
    line(38,523,118,'16540',25)
    line(193,523,256,'4A–GZE     FED',25)
    line(470,523,391,'C A T A L Y S T',35)
    line(913,523,92,'C3',41)
    return art



def _vacuum():
    """C2 legend redrawn at the relative symbol locations of photo 188."""
    art=Image.new('RGB',(1040,680),_PAPER)
    d=ImageDraw.Draw(art)
    def line(x,y,w,s,p=24):
        _line(d,x,y,w,s,p)
    def path(*pts,w=7,ink=_INK):
        d.line(pts,fill=ink,width=w,joint='curve')
    def hollow(*pts,w=9):
        path(*pts,w=w)
        path(*pts,w=w-4,ink=_PAPER)
    def oval(x,y,rx,ry,n=3):
        d.ellipse((x-rx,y-ry,x+rx,y+ry),fill=_PAPER,outline=_INK,width=n)
    def oblong(x,y,w,h,r=3):
        d.rounded_rectangle((x,y,x+w,y+h),radius=r,fill=_PAPER,outline=_INK,width=3)
    d.rounded_rectangle((12,12,1027,667),radius=17,outline=_INK,width=3)
    d.rounded_rectangle((601,13,1027,125),radius=17,fill=_INK)
    d.rectangle((601,40,1027,125),fill=_INK)
    _line(d,618,51,394,'VACUUM  HOSE  INFORMATION',32,_PAPER,'m',_NARROW)
    _line(d,618,97,394,'4A–GZE     USA  &  CANADA',24,_PAPER,'m')
    line(40,42,164,'Canister')
    oval(108,110,66,54)
    oval(111,111,42,27)
    oval(120,115,10,7)
    path((121,116),(122,280))
    path((143,280),(143,196),(220,196),(220,46),(410,46))
    hollow((410,46),(446,46),(446,57))
    for x,y,w,h in [(78,277,19,21),(96,270,16,35),(110,276,24,23),(134,279,26,17)]:
        oblong(x,y,w,h)
    line(80,326,108,'BVSV')
    oval(285,159,47,38)
    oval(285,159,33,27)
    line(253,108,27,'P',21)
    line(317,108,27,'R',21)
    line(255,215,22,'Q',21)
    line(304,214,124,'EGR-VM',22)
    hollow((446,57),(446,121))
    path((278,127),(278,67),(537,67),(537,124),(469,124),(469,154))
    path((300,127),(300,87),(516,87),(516,106),(457,106),(457,130))
    path((289,198),(289,226))
    path((289,249),(289,272))
    path((289,296),(289,362),(359,370))
    # Shaded twin lines distinguish the metal bypass from the vacuum hose.
    for i in range(3):
        a=12*i
        hollow((445+a,[116,130,154][i]),(445+a,173),(464+a,219),
            (464+a,236),(450+a,241),(450+a,277-a),(542+a,277-a),
            (542+a,298-a),(561+a,332-a),(598+a,332-a),(624+a,349-a))
        hollow((624+a,349-a),(624+a,358-a),(618+a,364-a),(618+a,383))
    path((168,389),(168,238),(423,238))
    hollow((423,238),(463,238))
    path((168,404),(224,404),(224,297),(437,251))
    hollow((437,251),(471,241))
    for x,y,w,h in [(133,384,13,39),(145,384,25,9),(145,400,25,9),
                    (126,417,26,30),(152,428,20,14),(129,447,17,13),(125,460,28,21)]:
        oblong(x,y,w,h)
    line(52,471,72,'VSV')
    oblong(327,310,46,21)
    for i in range(4): oval(370+i*4,356+i*6,39-i*7,30-i*5)
    line(305,411,138,'EGR Valve')
    # Throttle body, bypass valve, regulator and switch symbols.
    d.polygon([(470,365),(580,365),(593,358),(621,358),(628,368),
               (660,368),(670,389),(670,414),(660,431),(644,435),
               (638,445),(615,445),(606,433),(470,433)],
               fill=_PAPER,outline=_INK,width=3)
    oblong(466,365,7,70)
    for a in ((546,434,18,16),(562,434,49,22),(571,456,72,37),
              (620,442,44,22),(610,465,28,19),(585,492,31,9),
              (657,370,42,62),(674,363,13,28)):
        oblong(*a)
    for x,y,t in ((546,349,'E'),(657,344,'R'),(706,353,'P')):
        line(x,y,27,t,22)
    hollow((658,373),(681,372),(681,270),(539,270))
    path((680,359),(680,315))
    line(446,468,133,'Throttle')
    line(446,493,91,'Body')
    for i in range(4): oval(732+i*5,431+i*8,53-7*i,36-6*i)
    line(805,412,102,'Air')
    line(805,437,116,'Bypass')
    line(805,462,104,'Valve')
    path((772,448),(796,458))
    path((811,481),(878,481),(889,511))
    path((575,456),(575,547),(769,547),(783,543))
    path((803,537),(860,523))
    line(608,529,18,'A',19)
    line(679,529,18,'B',19)
    oblong(641,533,27,30)
    line(626,581,80,'VTV')
    path((699,333),(793,333),(793,573))
    path((793,592),(793,618),(741,618))
    hollow((699,333),(691,333),(689,370),(669,380))
    for x,y,w,h in [(850,504,39,23),(866,488,14,16),(888,508,25,9),(913,501,23,20)]:
        oblong(x,y,w,h)
    line(875,549,78,'VSV',22)
    line(817,231,124,'Pressure')
    line(817,255,140,'Regulator')
    oval(882,314,26,20)
    oval(882,297,23,14)
    oval(882,289,34,8)
    oval(882,283,7,10)
    path((896,328),(971,399),(971,582),(717,582),(717,619))
    for a in ((699,610,47,12),(680,605,28,21),(736,602,43,23),(754,585,22,17)):
        oblong(*a)
    line(611,622,79,'VSV')
    d.polygon([(611,198),(622,198),(622,175),(629,175),(616,145),
               (604,175),(611,175)],fill=_INK)
    for j,s in enumerate(['Front','of','Vehicle']): line(638,151+j*24,128,s,23)
    hollow((140,529),(131,540),(133,550),(141,563),(143,577))
    oblong(79,561,80,40,10)
    oblong(85,566,69,30,7)
    for i,s in enumerate(['Check Connector','for ignition','timing setting']):
        line(192,577+i*24,247,s,22)
    d.arc((177,564,206,645),90,270,fill=_INK,width=3)
    d.arc((401,564,430,645),270,90,fill=_INK,width=3)
    line(40,643,112,'16260',24)
    line(915,619,93,'C 2',43)
    return art


def _caution():
    art=Image.new('RGB',(496,160),'#ffbc26')
    d=ImageDraw.Draw(art)
    d.rectangle((8,8,487,151),outline=_INK,width=5)
    d.rectangle((8,8,487,52),fill=_INK)
    _line(d,25,29,444,'C A U T I O N',37,'#ffcb36','m')
    # The small copy in 58/133 is illegible. Record ink density only.
    rng=np.random.default_rng(133)
    for i,spans in enumerate([[(23,469)],[(23,428)],[(23,180),(200,424)],
                             [(25,145),(180,366),(399,460)],[(65,359)]]):
        y=63+16*i
        for a,b in spans:
            while a<b-6:
                w=min(int(rng.integers(14,44)),b-a)
                for j in range(0,w,3):
                    d.line((a+j,y+int(rng.integers(0,4)),a+j,y+int(rng.integers(6,11))),
                           fill=rng.choice(['#795512','#604812','#483214']),width=2)
                a+=w+int(rng.integers(4,8))
    return art


def _decals(g):
    art=Image.new('RGB',(2144,1312),_PAPER)
    verts,faces,uv=[],[],[]
    for label,u,v,x,y,w,h,z in [
        (_service(),16,16,-1225.5,-216.,141.,49.,863.2),
        (_coolant(),16,720,-1121.,-216.,141.,64.,863.2),
        (_vacuum(),1088,16,-1204.,-361.,141.,92.,863.2),
        (_emission(),1088,720,-1118.,-361.,141.,77.,863.2),
        (_caution(),275,467,-913.,-302.,57.,19.,863.7)]:
        if w<100: art.paste('#ffbc26',(u-16,v-16,u+label.width+16,v+label.height+16))
        art.paste(label,(u,v))
        # Thin self-adhesive sheet with a clipped corner radius. The art plane
        # and the cream paper backing share the same perimeter and lie directly
        # against the flat steel. Axis -Y reads right and -X reads up.
        outline=_path((x-h/2,x+h/2,y-w/2,y+w/2),1.92 if w>100 else .77,6)
        mat='lidPaper' if w>100 else 'lidAmber'
        edge=extrude(Polygon(outline),.292).apply_translation(Z*(z-.112))
        edge.update_faces(abs(edge.face_normals[:,2])<.01)
        _add(g,'Notices',edge,mat)
        k=len(verts)
        for i,(px,py) in enumerate(outline):
            verts.append((px,py,z-.258))
            uv.append(((u+(.5-(py-y)/w)*label.width)/art.width,
                       (v+(.5+(px-x)/h)*label.height)/art.height))
            faces.append((k+len(outline),k+(i+1)%len(outline),k+i))
        verts.append((x,y,z-.258))
        uv.append(((u+label.width*.5)/art.width,(v+label.height*.5)/art.height))
    mesh=trimesh.Trimesh(verts,faces,process=False)
    assert np.all(mesh.face_normals[:,2]<-.99999)
    g.print_surface(KEY+'NoticeGraphics',art,mesh,np.array(uv),pivot=LID,roughness=.53)


def build(g):
    g.material(PAINT,'#df1b15',.04,.24)
    g.material('ductSeal','#27272a',.02,.65)
    g.material('lidPocket','#330b09',.06,.76)
    g.material('lidPaper',_PAPER,.0,.61)
    g.material('lidAmber','#ffbc26',.0,.62)
    _pressings(g)
    _duct(g)
    _latch(g)
    _hardware(g)
    _decals(g)
