"""E51 exterior for the 1988 4A-GZE car.

References are the same car in BaT lot 49,633, photos 162–164, 166,
168–171 and Toyota's 1988 US repair manual, MT-38/39, MT-90, MT-94,
MT-95 and RA-14/26/29. The manual distinguishes the 4A-GZE six-bolt
joints and RH shaft damper from the 4A-GE tripod. Cast web dimensions,
bolt positions and the concealed profiles are estimates from those views.
The shafts and existing gear train share the master axle and input datums.
"""
from shapes import *

from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

CHASSIS = 'Pivot_Drivetrain_Chassis'
DIFF = np.array([-1160., 0., 350.])
INPUT = np.array([-1019., 0., 418.])
# Joint plane, crank centreline and existing selector/shift-fork clearances.
SPLIT, COVER = 145., 311.
# Screw count follows MT-90 and MT-94. Positions pick up the cast webs.
CASE_BOLTS = [
    (-1229,293), (-1195,269), (-1157,264), (-1104,266), (-1060,282),
    (-1007,291), (-958,291), (-917,326), (-902,373), (-904,420),
    (-920,462), (-1029,504), (-1071,490), (-1109,469), (-1165,439),
    (-1229,407), (-1247,349),
]
COVER_BOLTS = [
    (-1097,320), (-1055,309), (-1009,306), (-955,311), (-912,359),
    (-905,422), (-932,476), (-1001,500), (-1063,490), (-1113,439)
]
# XZ outlines, taken on the mating faces, not a row of concentric barrels.
PARTING = [
    (-1246,334),(-1237,303),(-1215,278),(-1192,267),(-1159,264),
    (-1111,265),(-1080,271),(-1054,281),(-1012,291),(-964,294),
    (-937,302),(-917,324),(-906,348),(-902,384),(-905,431),
    (-917,462),(-936,483),(-968,500),(-1004,506),(-1048,501),
    (-1077,491),(-1110,469),(-1132,445),(-1169,438),(-1201,433),
    (-1230,411),(-1243,385),(-1247,360)
]
OUTER = [
    (-1105,346),(-1099,320),(-1079,311),(-1057,309),(-1009,306),
    (-964,308),(-946,315),(-927,329),(-914,354),(-907,383),
    (-905,422),(-912,452),(-933,477),(-966,496),(-1001,500),
    (-1042,496),(-1064,490),(-1093,468),(-1113,441),(-1121,412),
    (-1118,392),(-1109,371)
]


class _Casting:
    """Blend webs and draft into the foundry surface before triangulation.

    Each transition is cut from a signed-distance volume. Ribs therefore
    merge into the shell with a fillet, even around the differential and
    oil gallery. Preserve mechanical parting faces at specified Y planes.
    """
    def __init__(self, lo, hi, step=1.65):
        self.lo = np.asarray(lo, dtype=float)
        self.step = step
        coords = [np.arange(a,b,step,dtype='f') for a,b in zip(lo,hi)]
        self.X, self.Y, self.Z = np.meshgrid(*coords, indexing='ij', sparse=True)
        self.field = np.full(tuple(map(len,coords)), 1e4, dtype='f')

    def solid(self, values):
        np.minimum(self.field, values, out=self.field)

    def cut(self, values):
        np.maximum(self.field, -values, out=self.field)

    def box(self, lo, hi):
        p,q,r = [np.maximum(a-v,v-b) for a,b,v in zip(lo,hi,(self.X,self.Y,self.Z))]
        self.solid(np.maximum(np.maximum(p,q),r))

    def section(self, xz, stations):
        """A cambered polygon. Each station gives Y and the local draft."""
        x,z=self.X,self.Z
        outer = np.zeros((len(x),1,z.shape[-1]), dtype=bool)
        dist = np.full(outer.shape, 1e7, dtype='f')
        for (u,v),(s,t) in zip(xz,xz[1:]+xz[:1]):
            a,b = s-u,t-v
            k = np.clip(((x-u)*a + (z-v)*b) / (a*a+b*b), 0,1)
            np.minimum(dist,(x-u-k*a)**2 + (z-v-k*b)**2,out=dist)
            if b:
                outer ^= ((v>z)!=(t>z)) & (x < u+a*(z-v)/b)
        np.sqrt(dist,out=dist)
        dist[outer] *= -1
        self.solid(self._axial(dist,stations))

    def _axial(self, radial, stations):
        pos,offset=zip(*stations)
        r=np.interp(self.Y,pos,offset).astype('f')
        ends=np.maximum(pos[0]-self.Y,self.Y-pos[-1])
        return np.maximum(radial-r,ends)

    def turn(self, x, z, stations, bore=False):
        surface = self._axial(np.hypot(self.X-x,self.Z-z),stations)
        (self.cut if bore else self.solid)(surface)

    def web(self, line, radius):
        """Locally rasterize a raised rib, including the cast ends."""
        for a,b in zip(line,line[1:]):
            p,q = np.asarray(a),np.asarray(b)
            start = np.maximum(0,np.floor((np.minimum(p,q)-self.lo-radius-7)/self.step)).astype(int)
            stop = np.ceil((np.maximum(p,q)-self.lo+radius+7)/self.step).astype(int)
            sl=tuple(slice(i,j) for i,j in zip(start,stop))
            v=[self.X[sl[0]]-a[0],self.Y[:,sl[1]]-a[1],self.Z[:,:,sl[2]]-a[2]]
            d=q-p
            k=np.clip(sum(vi*di for vi,di in zip(v,d))/(d@d),0,1)
            r=np.sqrt(sum((vi-k*di)**2 for vi,di in zip(v,d)))
            np.minimum(self.field[sl],r-radius,out=self.field[sl])

    def finish(self, faces, start, stop):
        # One gentle blend for broad corners, then a smaller edge break
        # on the flat flanges. Decimate by quadric error, in millimetres.
        gaussian_filter(self.field,1.10,output=self.field)
        np.maximum(self.field,np.maximum(start-self.Y,self.Y-stop),out=self.field)
        gaussian_filter(self.field,.43,output=self.field)
        verts,tri,_,_=marching_cubes(self.field,0.,spacing=(self.step,)*3,
                                     gradient_direction='ascent',allow_degenerate=False)
        mesh=trimesh.Trimesh(verts+self.lo,tri,process=False)
        mesh=mesh.simplify_quadric_decimation(face_count=faces,aggression=6)
        # A collapsed through-hole may leave two coincident, opposing
        # triangles. Drop both faces of that zero-thickness pair.
        _,inv,count=np.unique(np.sort(mesh.faces,axis=1),axis=0,
                              return_inverse=True,return_counts=True)
        if count.max() > 1:
            mesh.update_faces(count[inv.ravel()] == 1)
            mesh.remove_unreferenced_vertices()
        if mesh.volume < 0: mesh.invert()
        return mesh


def _bell():
    c=_Casting((-1270,7,238),(-842,162,591))
    c.turn(-1019,418,[(18,148),(38,148),(41,139),(74,135),(102,128),(144,110)])
    c.turn(-1160,350,[(32,40),(50,58),(72,76),(94,83),(120,84),(146,86)])
    # Differential lower bolster and broad saddle for the cooler fittings.
    c.box((-1199,37,302),(-1023,145,372))
    c.box((-1110,34,296),(-1018,121,380))
    c.box((-1085,76,281),(-1010,143,324))
    c.box((-1059,64,277),(-974,126,316))
    c.section(PARTING,[(114,-16),(131,-3),(134,1),(148,1)])
    for i in range(12):
        a=i*math.pi/6.
        if i in (6,7,8,9): continue
        c.web([(-1019+r*math.cos(a),y,418+r*math.sin(a))
               for y,r in ((32,145),(69,138),(101,128),(135,114))],4.6)
    for x,z in [(-1162,266),(-1123,271),(-1080,282),(-966,286)]:
        c.web([(x,40,306 if x<-1100 else 284),(x,75,z+4),(x,115,z),(x,143,z)],5.)
    c.web([(-1191,45,311),(-1172,74,273),(-1135,74,271),(-1096,75,279),(-1075,76,282)],5.8)
    c.web([(-1189,127,275),(-1110,129,267),(-1060,129,279)],5.)
    c.web([(-1162,33,304),(-1162,49,288),(-1162,77,272)],5.4)
    c.web([(-1121,71,275),(-1121,129,266)],5.7)
    c.web([(-1168,80,265),(-1168,112,261),(-1168,129,266)],5.0)
    c.web([(-1205,77,285),(-1205,110,280),(-1200,129,269)],5.1)
    c.web([(-1103,38,306),(-1103,55,297),(-1103,73,276)],6.)
    # Two local casting bosses emerge from the web on the rear stay.
    c.box((-1218,31,323),(-1186,66,379))
    for x,z in CASE_BOLTS:
        c.turn(x,z,[(117,10),(126,10),(146,10)])
    for angle in (-93,-67,-28,11,45,82,122,139):
        a=math.radians(angle)
        x,z=-1019+140*math.cos(a),418+140*math.sin(a)
        c.turn(x,z,[(20,12),(39,12)])
        c.turn(x,z,[(38.8,10.6),(47,11.4),(62,14.)],bore=True)
    # The low bell bolt faces the engine side below the RH bearing.
    c.turn(-1160,298,[(32,10.),(51,11.),(67,14.)])
    # Hollow bell is visible when pulled off the flywheel in the viewer.
    # Relief for the 271 mm starter ring (Y=24.6 to 33.4) and the turned
    # cover lands. The outer bell and all external bolt locations are fixed.
    c.turn(-1019,418,[(10,138.5),(35.,138.5),(38.,128.),(51,127.6),
                       (55,124.),(68,118.),(79,110.),(90,101),(105,85),
                       (118,62),(122,42),(134,32)],bore=True)
    c.turn(-1019,418,[(6,15),(151,15)],bore=True)
    c.turn(-1160,350,[(20,23),(79,23),(85,48),(103,50),(112,80),(153,80)],bore=True)
    # Relief for the protected right output, the secondary pinion and
    # the existing release fork entering from the bellhousing crown.
    c.turn(-1160,350,[(10,49),(21,49),(28,38),(33,33)],bore=True)
    c.turn(-1075,381,[(101,13),(113,23),(152,23)],bore=True)
    c.turn(-1025,457,[(88,20),(114,22),(130,21)],bore=True)
    c.cut(np.maximum(np.maximum(np.abs(c.X+1025)-18.,np.abs(c.Y-117)-17.),
                     np.maximum(448.-c.Z,c.Z-548.)))
    c.turn(-1019,418,[(136,20.8),(156,20.8)],bore=True)
    # Pocket for the tapered starter nose and a shoulder on the case side.
    c.turn(-1154,488,[(13,37.5),(18,37.5),(23,29.),(35,18.),(39,16.)],bore=True)
    c.turn(-987,532,[(97,15.8),(152,15.8)],bore=True)
    c.cut(np.maximum(np.maximum(np.abs(c.X+1023)-24.,np.abs(c.Y-134)-23.),
                     np.maximum(516.-c.Z,c.Z-548.)))
    # Flat deck beneath the cylinder-head overhang.
    c.cut(np.maximum(c.Y-36.,556.5-c.Z))
    return c.finish(19200,22,144.72)


def _main():
    c=_Casting((-1270,132,238),(-867,324,537))
    c.section(OUTER,[(142,7),(171,4),(199,1),(225,0),(296,-4),(304,0),(314,1)])
    c.section(PARTING,[(140,1),(160,1),(165,-8),(174,-20)])
    # Side-bearing snout, with shoulders that sweep into the gear case.
    c.turn(-1160,350,[(141,85),(157,84),(166,71),(179,59),
                        (195,47),(207,42),(218,42),(220,36)])
    c.box((-1142,145,319),(-1077,177,432))
    # Cast buttress runs diagonally toward the CV output.
    c.web([(-1194,167,325),(-1162,178,309),(-1128,201,306),(-1081,227,313)],10.)
    c.web([(-1214,167,361),(-1163,203,400),(-1114,211,415)],7.2)
    c.web([(-1195,168,310),(-1138,184,292),(-1080,196,308)],8.7)
    for x,z in CASE_BOLTS:
        c.turn(x,z,[(143,10.6),(162,10.6),(166,9.3)])
    for x,z in COVER_BOLTS:
        c.turn(x,z,[(292,8.6),(302,10),(312,10)])
    for x,z in [(-1100,326),(-1079,310),(-1010,303),(-922,349),
                (-903,389),(-921,455),(-969,493),(-1048,494),(-1116,435)]:
        c.web([(x,161,z-2),(x,194,z),(x,286,z+3),(x,309,z)],5.3)
    c.web([(-1099,159,289),(-1098,182,302),(-1081,221,309)],6.4)
    c.web([(-968,218,301),(-963,240,301),(-963,296,302),(-960,311,303)],11.7)
    # Cast datum along the forward face. Three small merging transitions
    # leave open flat panels between it and the reverse-idler screw.
    c.web([(-931,162,307),(-928,191,313),(-927,260,315),(-927,309,312)],5.9)
    c.web([(-946,158,300),(-936,182,302),(-934,258,307),(-933,312,307)],4.8)
    c.web([(-969,182,301),(-991,194,303),(-1010,193,304)],6.4)
    c.web([(-1045,188,295),(-1079,217,310),(-1104,225,338)],6.7)
    c.web([(-1104,311,338),(-1110,281,347),(-1110,220,349)],5.4)
    # A drain boss is broad and flat. The narrow rib next to it is raised.
    c.box((-955,150,293),(-923,174,352))
    c.box((-1071,157,293),(-1020,180,329))
    c.box((-1066,170,290),(-1045,195,330))
    c.box((-1060,152,295),(-1034,170,332))
    c.box((-1012,148,485),(-923,211,504))
    c.box((-990,208,480),(-935,239,502))
    c.box((-1155,150,424),(-1127,182,453))
    for x,z in CASE_BOLTS:
        c.turn(x,z,[(165.8,10.),(173,11.),(180,12.),(183,10.)],bore=True)
    # Cavity for the original gear train and the side-bearing bores.
    c.turn(-1160,350,[(130,80),(148,80),(154,48),(180,42),(189,24),(233,24)],bore=True)
    c.turn(-1075,381,[(134,57),(171,57),(216,51),(245,47),
                        (288,39),(298,32),(321,32)],bore=True)
    c.turn(-1019,418,[(137,50),(179,49),(295,49),(319,50)],bore=True)
    c.turn(-1019,364,[(140,24),(212,24)],bore=True)
    # Recess over the short shaft and its flange. Unlike rectangular
    # undersides this keeps the side gear cover visible from the wheel.
    c.turn(-1160,350,[(221,33),(250,39),(263,52),(323,52)],bore=True)
    # Milled selector turret seat and the clearance below its cross-shaft.
    c.cut(np.maximum(np.maximum(np.abs(c.X+976)-39.,np.abs(c.Y-191.5)-39.),
                     474.4-c.Z))
    c.cut(np.maximum(np.maximum(np.abs(c.X+937)-31.,np.abs(c.Y-193)-20.),
                     490.-c.Z))
    # Fork shafts and operating fingers above the original synchro hubs.
    c.turn(-1075,448,[(139,10),(220,10)],bore=True)
    c.turn(-1075,430,[(172,32),(191,32)],bore=True)
    c.turn(-1019,470,[(211,10),(320,10)],bore=True)
    c.turn(-1019,450,[(245,31),(265,31)],bore=True)
    return c.finish(16900,145.28,310.72)


def _end_cover():
    c=_Casting((-1143,301,283),(-884,389,528),1.5)
    c.section(OUTER,[(309,1),(321,1),(325,-4),(330,-12),(354,-16),(363,-26)])
    c.turn(-1019,418,[(323,59),(354,59),(363,54),(371,49),(374,44)])
    c.turn(-1075,381,[(320,42),(350,42),(357,35)])
    for x,z in COVER_BOLTS:
        c.turn(x,z,[(310,10),(326,10),(329,9)])
    for x,z,t,s in [(-1100,327,-1059,378),(-1055,311,-1031,365),
                    (-1009,308,-1006,365),(-955,313,-972,393),
                    (-911,363,-965,416),(-908,419,-968,435),
                    (-938,474,-986,452),(-1083,467,-1050,447)]:
        c.web([(x,320,z),(.75*x+.25*t,350,.75*z+.25*s),
               (.4*x+.6*t,362,.4*z+.6*s),(t,368,s)],4.4)
    c.turn(-1019,469,[(320,20),(355,19),(364,16),(369,12)])
    c.turn(-1019,470,[(303,10),(363,10)],bore=True)
    c.turn(-1019,451,[(339,31),(359,31)],bore=True)
    c.turn(-1019,418,[(300,50),(344,47),(354,40),(364,29)],bore=True)
    c.turn(-1075,381,[(302,36),(346,34)],bore=True)
    c.turn(-1160,350,[(300,51),(384,51)],bore=True)
    return c.finish(8900,311.28,377)


def _nut(center,axis,rad=7.,height=5.):
    return lathe(center,axis,[(rad-.6,-.15),(rad,.5),
                              (rad,height-.8),(rad-1.,height)],6)


def _bolts(add):
    """Casting pads, machined seats, zinc washers and separate chamfered heads."""
    def assemble(points,base,size):
        for k,(x,z) in enumerate(points):
            p=np.array([x,base,z])
            back=-3.65 if base==39. else -7.
            add('CaseFasteners','E51Cast',lathe(p,Y,[(10.,back),(9.9,-1),(8.9,0)],18))
            add('CaseFasteners','zinc',lathe(p,Y,[(8.55,-.1),(8.8,.2),(8.8,1.35),(8.5,1.55)],18))
            head=_nut(p+1.5*Y,Y,size,5.25)
            head.apply_transform(trimesh.transformations.rotation_matrix(
                math.radians(k*23),Y,p))
            add('CaseFasteners','E51Bolt',head)
    assemble(CASE_BOLTS,166.,7.1)
    assemble(COVER_BOLTS,329.,7.)
    bell=[]
    for angle in (-93,-67,-28,11,45,82,122,139):
        a=math.radians(angle)
        bell.append((-1019+140*math.cos(a),418+140*math.sin(a)))
    assemble(bell,39.,8.35)
    p=np.array([-1160.,32.,298.])
    add('CaseFasteners','E51Cast',lathe(p,-Y,[(9.8,-7.),(9.8,-1.),(9.,0.)],18))
    add('CaseFasteners','zinc',lathe(p,-Y,[(8.4,-.1),(8.8,.2),(8.6,1.3)],18))
    add('CaseFasteners','zinc',_nut(p-1.1*Y,-Y,7.8,5.6))
    # The castings are separated by a narrow sealant line visible from below.
    for y,outline,anchors in [(SPLIT,PARTING,CASE_BOLTS),(COVER,OUTER,COVER_BOLTS)]:
        loop=np.array(outline)
        radial=trimesh.unitize(loop-loop.mean(0))
        def band(delta,width):
            pts=loop+radial*width
            return np.c_[pts[:,0],np.full(len(loop),y+delta),pts[:,1]]
        add('JointSeal','E51Seal',loft([band(-.55,-6),band(-.55,.65),
                                       band(.55,.65),band(.55,-6)],closed=True))
        for x,z in anchors:
            add('JointSeal','E51Seal',cylinder((x,y-.6,z),(x,y+.6,z),9.48,18))
    # A few short traces of excess orange sealant appear in close-ups.
    for y,points in [
        (SPLIT,[(-1172,264.5),(-1167,263.3),(-1164,258.1),(-1162,256.2)]),
        (SPLIT,[(-929,308.1),(-934,302.8),(-939,299.8)]),
        (COVER,[(-1034,307.4),(-1032,306.7),(-1029,306.6)]),
        (COVER,[(-966,308.1),(-962,307.4),(-959,304.2),(-957,302.7)])]:
        add('JointSeal','E51Packing',tube([(x,y,z) for x,z in points],1.15,n=8,samples=3))


def _starter_mount(add):
    """E51 starter nose, paired machined pads and gearbox-side long bolts.

    The eye spacing and heights follow the starter in Toyota ST-3.
    Relief around the nose leaves the internal 106-tooth ring unobstructed.
    """
    from foundry import Foundry
    from starter import P, MOUNT_EYES
    cast = Foundry((-1205.,10.,416.),(-1098.,80.,555.),step=.92)
    x,y,z = cast.pos
    radial = np.hypot(x-P[0],z-P[2])

    def turn(profile):
        t,r = zip(*profile)
        h = np.interp(y,t,r).astype('f')
        return np.maximum(radial-h,np.maximum(t[0]-y,y-t[-1]))

    # Cast hood around the starter drive. It blends into the outside edge
    # of the bell behind the recessed engine-side lip.
    cast.solid(turn([(18.0,38.2),(26.3,39.1),(34.,37.5),(40.,32.2),
                     (51.,25.7),(58.,17.2),(62.2,12.),(64.4,5.)]))
    seats = list(zip(MOUNT_EYES,(35.8,44.8)))
    for eye,top in seats:
        d = unit(eye-P)
        cast.line(eye+Y*16.85,eye+Y*top,11.,12.32,blend=2.1)
        cast.line(eye+Y*24.1,P+d*29.+Y*27.3,7.42,11.15,blend=3.23,rounded=True)
        cast.line(eye-d*6.+Y*(top-7.5),P+d*25.+Y*36.5,6.65,9.1,blend=2.6,rounded=True)
    # The outer rib and two return gussets follow the narrowing crown.
    for a in (2.12,2.85,3.54):
        d = np.cos(a)*X+np.sin(a)*Z
        points = [P+d*r+Y*t for t,r in [(23.,37.8),(33.,36.8),(43.,30.),
                                        (56.,19.6),(62.,11.)]]
        for p,q in zip(points,points[1:]):
            cast.line(p,q,2.74,blend=1.65,rounded=True)
    cast.cut(turn([(14.,31.9),(19.,31.9),(25.,24.4),(32.,19.6),
                   (38.,16.8),(42.,14.1),(45.,11.1),(47.,2.)]))
    crank = np.hypot(x-INPUT[0],z-INPUT[2])
    cast.cut(crank-np.interp(y,[17.,24.86,30.,55.],[147.15,147.15,141.85,141.85]))
    # Relief for the neighbouring upper bell bolt and the flywheel backplate.
    a = math.radians(139.)
    q = INPUT+140.*(math.cos(a)*X+math.sin(a)*Z)
    cast.line(q+Y*11.,q+Y*23.,12.45,12.1,cut=True)
    cast.line(q+Y*34.8,q+Y*64.,11.4,11.9,cut=True)
    for eye,top in seats:
        cast.line(eye+Y*11.,eye+Y*57.,5.42,cut=True)
        cast.line(eye+Y*top,eye+Y*75.,11.34,cut=True)
    body = cast.cast(samples=11600,soften=.78)
    # A few very short edges at the pocket runout would quantize to
    # zero during Draco encoding. Collapse them while both faces exist.
    parent = np.arange(len(body.vertices))
    for a,b in body.edges_unique[body.edges_unique_length < .006]:
        parent[parent==parent[b]] = parent[a]
    body = trimesh.Trimesh(body.vertices,parent[body.faces],process=False)
    body.update_faces(body.nondegenerate_faces())
    body.remove_unreferenced_vertices()
    assert body.is_volume and body.body_count==1 and body.euler_number==-2
    add('StarterSeat','E51Cast',body)
    for eye,top in seats:
        def collar(mat,section):
            m = lathe(eye,Y,section+[section[0]],28)
            if section[0][1]<16. and np.linalg.norm(eye-P)<46.:
                m = m.difference(cylinder(P+Y*13.,P+Y*21.,35.56,56),engine='manifold')
            add('StarterSeat',mat,m)
        collar('alloy',[(5.17,15.6),(9.48,15.6),(10.14,15.92),
                 (10.56,17.86),(5.14,17.86)])
        collar('alloy',[(5.14,top-.9),(10.94,top-.9),(10.94,top+.51),
                 (10.7,top+.94),(5.14,top+.94)])
        add('StarterBolts','steel',lathe(eye,Y,[(3.93,4.52),(4.97,5.5),
             (4.97,13.74),(4.63,14.18),(4.63,top+2.67)],24))
        add('StarterBolts','zinc',lathe(eye,Y,[(4.9,top+.84),(10.63,top+.84),
             (10.78,top+1.23),(10.78,top+2.51),(10.46,top+2.77),
             (4.9,top+2.77),(4.9,top+.84)],24))
        add('StarterBolts','E51Bolt',_nut(eye+Y*(top+2.62),Y,8.52,6.47))


def _clutch(add):
    """Visible interior of the bell, input splines, release collar and seal."""
    from shapely.geometry import Point, box as crop
    outer=Point(0.,0.).buffer(146.,resolution=18)
    inner=Point(0.,0.).buffer(128.7,resolution=18)
    relief=Point(-141.,-68.).buffer(49.,resolution=10)
    starter=Point(-135.,70.).buffer(32.,resolution=10)
    lip=outer.difference(inner).difference(relief).difference(starter)
    lip=lip.intersection(crop(-149.,-149.,149.,138.5))
    for arc in lip.geoms if lip.geom_type=='MultiPolygon' else [lip]:
        add('BellAndHardware','steel',framed(extrude(arc,2.4),INPUT+22.8*Y,X,Z))
    add('BellAndHardware','black',lathe(INPUT,Y,[(14.,108),(27.,108),(31,111),
                                                  (31,123),(29,125),(14.,125),(14.,108)],32))
    add('BellAndHardware','steel',lathe(INPUT,Y,[(14,107),(24,107),(28.4,109.5),
                                                 (28,111),(17,111),(17,116),(14,116),(14,107)],36))
    add('BellAndHardware','steel',lathe(INPUT,Y,[(12.3,77),(13.,79),(13.,108),
                                                 (14.,111),(14.,128),(12.3,128),(12.3,77)],30))
    # The supercharged 225 mm disc slides over a 21-spline input. Keep
    # the 106-tooth ring clear of the bearing and the side-gear neck.
    add('BellAndHardware','steel',lathe(INPUT,Y,[(11.25,44),(12.98,45.5),
                                                 (12.98,78.75),(12.16,79.8)],42))
    for i in range(21):
        a=math.tau*i/21
        d=np.array([math.cos(a),0,math.sin(a)])
        t=np.array([-math.sin(a),0,math.cos(a)])
        tooth=[]
        for y,r in [(48.,13.14),(49.55,14.48),(99.,14.48),(101.,13.14)]:
            tooth.append([INPUT+y*Y+d*u+t*v for u,v in
                         [(12.62,-.80),(r,-.56),(r,.56),(12.62,.8)]])
        add('BellAndHardware','steel',loft(tooth))
    # Outer annulus and recessed screw heads on the gearbox side of the bell.
    for a in math.tau*np.array([0.,.39,.75,.9]):
        p=INPUT+np.array([50*math.cos(a),120.,50*math.sin(a)])
        add('BellAndHardware','steel',cylinder(p-3.8*Y,p+4*Y,7.,14))
        add('BellAndHardware','black',_nut(p-3.5*Y,-Y,5.,3.5))


def _oil_circuit(add):
    """Two offset 90 degree unions, hex sleeve nuts and the continuous U pipe."""
    for x,y in [(-1049,78),(-1032,116)]:
        p=np.array([x,y,263.])
        add('OilCooler','E51Cast',lathe(p,Z,[(11.,12),(13.,14),(14.,25)],24))
        add('OilCooler','E51Bolt',lathe(p,Z,[(9.,4),(11.,5),(11.,12),
                                                  (9.,13),(8.,15)],6))
        add('OilCooler','E51Steel',lathe(p,Z,[(6.1,-7),(7.,-6),
                                                     (7.,5.4),(8.5,6.1),(8.5,7.3)],18))
        add('OilCooler','E51Steel',lathe(p,X,[(6.5,-4),(7.,-3),
                                                     (7.,10),(8.,11),(8.,14)],18))
        add('OilCooler','E51Bolt',lathe(p,X,[(7.2,12),(8.45,13),
                                                   (8.45,24.5),(7.2,25.6)],6))
        add('OilCooler','E51Steel',lathe(p,X,[(6.3,25.3),(6.3,27),(5.5,28),
                                                     (5.5,31),(6.,31.5),(6.,33)],16))
        add('OilCooler','zinc',_nut(p+32*X,X,7.85,6.2))
        add('OilCooler','E51Steel',lathe(p,X,[(4.,37.),(5.5,38.),
                                        (5.5,39.3),(4.6,39.9)],16))
        add('OilCooler','zinc',lathe(p,Z,[(8.,11.),(11.,11.4),
                                        (11.,12.5),(9.,12.7)],18))
        for t in (28.,29.5,31.):
            add('OilCooler','E51Steel',lathe(p+t*X,X,
                [(5.2,-.55),(6.1,-.12),(6.1,.12),(5.2,.55)],16))
    add('OilCooler','E51Steel',tube([
        (-1013,78,263),(-993,78,263),(-969,78,263.3),(-956,78,263.5),
        (-947,80.8,264.5),(-941,87,265),(-939,97,265),(-941,107,265),
        (-947,113.2,264.5),(-956,116,264),(-971,116,263.5),(-997,116,263)
    ],4.18,16,4))
    # MT-38 plug and reverse idler fixing. The two have different seat sizes.
    for x,y,z,r,metal in [(-940,161,289.,9.2,'zinc'),(-963,231,289.,7.,'E51Bolt')]:
        p=np.array([x,y,z])
        add('CaseFasteners','E51Cast',lathe(p,Z,[(r+1.8,-.4),(r+3.,1),
                                               (r+3.,10),(r+5.,16)],22))
        add('CaseFasteners','steel',cylinder(p-2*Z,p-.2*Z,r+1.9,24))
        add('CaseFasteners',metal,_nut(p-2*Z,-Z,r,5.8))
        add('CaseFasteners',metal,cylinder(p-8.*Z,p-7.5*Z,r*.56,18))
        if metal == 'zinc':
            for j in range(6):
                a=j*math.tau/6
                q=p-8.12*Z+4.4*np.array([math.cos(a),math.sin(a),0])
                add('CaseFasteners','steel',cylinder(q,q+Z*.35,.46,6))
    p=np.array([-1056.,191.,290.])
    add('CaseFasteners','E51Cast',lathe(p,Z,[(3.7,-2),(7.,-2),(8.5,0),
                                           (8.5,14),(3.7,14),(3.7,-2)],20))
    add('CaseFasteners','E51Bolt',cylinder(p-1.6*Z,p+3*Z,3.8,16))
    add('CaseFasteners','E51Bolt',_nut((-908,251,421),X,10.,9.))


def _shift_fittings(add):
    # The original selector and slave cylinder stay in place. The reverse
    # switch cable and speedometer drive attach to bosses beside that shifter.
    p=np.array([-1048.,207.,497.])
    add('SelectorFittings','E51Cast',lathe(p,Z,[(16,-12),(16,2),(14,6)],22))
    add('SelectorFittings','zinc',_nut(p+6*Z,Z,11,8))
    add('SelectorFittings','black',lathe(p,Z,[(9.,13),(9.,21),(7.,23),
                                            (5.,23),(4.,27)],20))
    q=np.array([-1091.,148.,505.])
    add('SelectorFittings','black',tube([p+25*Z,p+34*Z,(-1054,204,537),
                                      (-1078,175,541),q+20*Z,q+7*Z],2.65,10,5))
    add('SelectorFittings','ivory',box(q,(15.,18.,20.),2,1))
    add('SelectorFittings','ivory',box(q+Z*5,(18.,19.,2.8),.75,1))
    add('SelectorFittings','E51Cast',box(q-Z*21,(18.,19.,32.),2,2))
    p=np.array([-1141.,168.,452.])
    a=unit((-.21,.24,.94))
    add('SelectorFittings','E51Cast',lathe(p,a,[(19,-22),(18,-6),(15,0),
                                                   (13,2),(13,16),(10,18)],24))
    add('SelectorFittings','black',lathe(p,a,[(9.5,17),(10,18),(10,40),
                                                (8,42),(6,42)],20))
    add('SelectorFittings','zinc',_nut(p+19*a,a,11.5,6.))
    add('SelectorFittings','zinc',lathe(p+35*a,X,[(6.,4),(7.,10),(7.,18),
                                                    (6.,20),(5.4,22)],16))
    add('SelectorFittings','E51Cast',cylinder(p-14*a,p+3*a,7,16))


def _side_gears(add):
    # RA-14 side-gear shafts stay with the case. The separate six-bolt joints
    # travel with the half-shafts on the original rolling chassis pivot.
    for sign,face,seal in ((1,285.7,219.),(-1,14.86,38.9)):
        a=sign*Y; p=DIFF+seal*Y; q=DIFF+face*Y
        radius=39. if sign>0 else 30.13
        add('SideGearFlanges','E51Cast',lathe(p,a,[(21.,-7),(radius,-7),(radius-1.5,-1),
                                              (radius-4.,0),(22.,0),(21.,-7)],32))
        add('SideGearFlanges','black',lathe(p,a,[(15.,-4),(28.,-4),(28.,1),
                                           (27.,2),(21.,2),(20.,3),(16.,3),(15.,-4)],32))
        add('SideGearFlanges','E51Drive',cylinder(p-20*a,q,16,28))
        # On the right side the steel neck passes the starter ring before
        # opening onto the original CV flange. Seat the seal behind the gear.
        neck=[(20.,2.4),(21.,3.5),(20.,6.5),(17.5,7.2),(17.,9.)] if sign>0 else [
              (19.5,2.4),(19.8,3.5),(19.2,6.5),(17.5,7.2),(17.,10.4)]
        add('SideGearFlanges','steel',lathe(p,a,neck,28))
        lead=[(17.,-14),(22.,-13)] if sign>0 else [(16.9,-14.5),(18.5,-13.1),(19.2,-9.6)]
        add('SideGearFlanges','E51Drive',lathe(q,a,lead+[
             (26.,-8),(34.,-6),(45.,-5),(47.,-3),(47.,0)],36))
        add('SideGearFlanges','zinc',lathe(q,a,[(46.,-4.1),(47.3,-2.7),
                                                 (47.3,-.6),(46.5,.1)],36))
        if sign>0:
            add('SideGearFlanges','E51Drive',lathe(p,a,[(19.,7.5),(21.,8),
                 (24.,11),(24.,15),(22.,17),(21.,21),(21.,29),(23.,31),
                 (23.,35),(26.,38),(29.,43),(33.,47),(37.,51),(41.,56),
                 (43.,60),(43.,62)],32))
            add('SideGearFlanges','steel',lathe(p,a,[(20.,17.),(22.,18.),
                 (22.,22.),(21.,23.)],26))
            add('SideGearFlanges','zinc',lathe(p,a,[(31.,47.),(34.,47.5),
                 (35.,48.5),(34.,50.)],26))


def _boot(add,center,axis,tilt,outer):
    """Rubber bellows with rolled lips, deep valleys and two crimped bands."""
    base=38. if outer else 30.
    stations=[(base-1.,-3.),(base+.5,-1.),(base+.5,1.3),(base,2.),
              (base,8.5),(base+.8,9.3),(base,11.)]
    for i,r in enumerate((41.,36.,30.5,24.) if outer else (36.,34.,29.,24.)):
        t=12.+19*i
        stations.extend([(r-8.,t),(r-3.,t+3),(r,t+5),(r+.7,t+7),
                         (r,t+9),(r-2.,t+11),(r-10.,t+16)])
    stations.extend([(16.7,87.),(18.9,88.5),(19.,90.),(18.4,91.),
                     (18.4,97.),(19.,98.),(18.5,100.),(14.,101.)])
    # Let the convolutions take up the shaft angle without kinking the clamps.
    t=np.array([i[1] for i in stations])
    blend=np.clip(t[:,None]/50,0.,1.)
    tangents=trimesh.unitize(axis+(tilt-axis)*blend)
    path=center+t[:,None]*tilt
    add('CVBoots','E51Boot',
        pipe(path,tangents,[s[0] for s in stations],n=32))
    for k,(at,rad) in enumerate(((5.2,base+.25),(94.,18.5))):
        root=center+at*tilt
        normal=axis if not k else tilt
        add('BandClips','E51Steel',lathe(root,normal,[
            (rad-1.6,-2.8),(rad+.4,-2.8),(rad+.7,-2.45),(rad+.7,2.45),
            (rad+.4,2.8),(rad-1.6,2.8),(rad-1.6,-2.8)],32))
        u=unit(np.cross(normal,X))
        if u[2]>0:u=-u
        d=unit(np.cross(u,normal))
        end=root+u*(rad+.85)
        add('BandClips','E51Steel',framed(box((0,0,0),(9,7,2.1),.6,1),end,d,normal))
        add('BandClips','E51Steel',framed(box((0,0,0),(3.8,4,1.6),.5,1),end+u,d,normal))


def _axles(add):
    # RA-26 manual lengths measured from inboard mating plane to the
    # outboard joint shoulder. Preserve both the shaft angle and hub datum.
    for sign,face,target in ((1,285.7,387.2),(-1,14.86,685.6)):
        a=sign*Y
        inner=DIFF+face*Y
        outer=np.array([-1160.,sign*668.,288.8])
        assert abs(np.linalg.norm(inner-outer)-target)<.3
        add('CVJoints','black',cylinder(inner-.1*a,inner+1.6*a,46.6,36))
        add('CVJoints','E51Drive',lathe(inner,a,[(44.8,1.5),(47.,2.8),
             (47.4,5.),(47.4,17.),(46.4,18.),(46.5,28.),(45.2,29.8),
             (34.,31.),(29.5,34.),(29.5,46.),(28.,49.)],40))
        add('CVJoints','E51Steel',lathe(inner,a,[(46.,5.),(47.65,5.5),
                                                 (47.65,9.5),(47.,10.)],36))
        # Three crescent joint washers pick up adjacent pairs of cap screws.
        for j in range(3):
            phi=.2+j*math.tau/3.
            path=[inner+30.5*a+39.5*np.array([math.cos(q),0,math.sin(q)])
                  for q in np.linspace(phi,phi+math.pi/3.,7)]
            strips=[]
            for point in path:
                radial=unit(point-inner-30.5*a)
                strips.append([point+i*radial+j*a for i,j in ((-6,-1.7),(6,-1.7),(6,1.6),(-6,1.6))])
            add('CVJoints','zinc',loft(strips))
            for p in (path[0],path[-1]):
                add('CVJoints','zinc',cylinder(p-1.75*a,p+1.62*a,6.,14))
                # Six-sided socket recess inside each cylindrical cap.
                theta=np.linspace(0.,math.tau,18,endpoint=False)
                polar=np.c_[np.cos(theta),np.zeros(len(theta)),np.sin(theta)]
                radii=3.65/np.cos(np.remainder(theta,math.pi/3)-math.pi/6)
                profile=[(6.7,1.4),(7.,2.),(7.,8.3),(6.4,9.2),
                         (radii+.35,9.2),(radii,8.85),(radii,5.25)]
                add('CVJoints','E51Bolt',loft([p+t*a+np.asarray(r).reshape(-1,1)*polar
                                                   for r,t in profile]))
        # The outboard joint neck fits through the bearing in the original upright.
        add('CVJoints','E51Drive',lathe(outer,-a,[(15.,-32.),(16.,-31.),
            (16.,-16.),(24.,-13.),(31.,-8.),(33.5,-3.),(33.5,17.),
            (34.,24.),(37.,33.),(38.,39.),(38.,52.),(35.,57.)],32))
        add('CVJoints','E51Steel',lathe(outer,-a,[(32.,4.),(34.,5.),(34.,8.),
                                                  (32.,9.)],28))
        li,lo=inner+42*a,outer-48*a
        direction=unit(lo-li)
        add('HalfShaft','E51ShaftOxide',cylinder(li,lo,13.2,24))
        _boot(add,li,a,direction,False)
        _boot(add,lo,-a,-direction,True)
        if sign<0:
            p=li+direction*172.
            add('Damper','E51Boot',lathe(p,direction,[(15.,-24.),(18.,-23.),
                (20.,-22.),(22.,-18.),(23.,-17.),(23.,12.),(22.,15.),
                (20.,18.),(18.,19.),(18.,22.),(15.,23.)],32))
            add('BandClips','E51Steel',lathe(p,direction,[(22.5,-11.),(23.6,-10.),
                (23.6,-5.),(23.,-4.)],32))


def _stay(case,axle):
    # Rear stabilizing mount, visible between the differential and exhaust.
    p=np.array([-1293.,61.,292.])
    case('RearMount','E51Gray',box((-1238.,61.,343.),(48.,39.,58.),7.,2))
    case('RearMount','E51Gray',tube([(-1212,61,340),(-1249,61,334),
                                      (-1276,61,311),p],14.,16,5))
    for z in (330.,356.):
        case('CaseFasteners','E51Bolt',_nut((-1261,61,z),-X,8.,6.))
    case('RearMount','E51Drive',lathe(p,Y,[(19,-18),(26,-18),(27,-16),
            (27,16),(26,18),(19,18),(19,-18)],32))
    case('RearMount','rubber',cylinder(p-19*Y,p+19*Y,21.,32))
    for sign in (-1,1):
        a=sign*Y
        axle('RearStay','E51Drive',box(p+23*a-10*Z,(51.,5.,69.),2.,1))
        axle('RearStay','zinc',cylinder(p+25*a,p+27*a,12.,20))
        axle('RearStay','E51Bolt',_nut(p+27*a,a,9.,8.))
    axle('RearStay','E51Drive',box(p-30*Z,(60.,52.,6.),2.,1))
    axle('RearStay','E51Bolt',cylinder(p-30*Y,p+30*Y,5.,12))


def build(g):
    g.material('E51Cast','#bbc1c4',.56,.54)
    g.material('E51Gray','#a8b0b4',.58,.53)
    g.material('E51Steel','#c0c2ba',.80,.34)
    g.material('E51Bolt','#817d74',.74,.47)
    g.material('E51Drive','#4d4d4b',.64,.46)
    g.material('E51Boot','#343537',.02,.63)
    g.material('E51ShaftOxide','#72634e',.47,.56)
    g.material('E51Seal','#624f44',.07,.59)
    g.material('E51Packing','#b25430',.01,.57)

    def case(name,mat,obj):
        return g.part('MR2_Transaxle_E51_'+name,mat,obj,pivot=BOX)

    def axle(name,mat,obj):
        return g.part('MR2_Drivetrain_Axle_'+name,mat,obj,pivot=CHASSIS)

    case('Bellhousing','E51Cast',_bell())
    case('Casting','E51Gray',_main())
    case('EndCover','E51Cast',_end_cover())
    _bolts(case)
    _clutch(case)
    _starter_mount(case)
    _oil_circuit(case)
    _shift_fittings(case)
    _side_gears(case)
    _axles(axle)
    _stay(case,axle)
