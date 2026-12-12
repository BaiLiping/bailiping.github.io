"""Rebuild the GT3 dressing and save a new Blender scene from the shipped base mesh.
Usage: blender --background -P gt3_service.py -- BASE.glb OUTPUT.glb
"""
import sys,math,bpy,json,struct,hashlib
from pathlib import Path
from math import sin,cos,pi,tau,atan2,acos,hypot
sys.path.insert(0,str(Path(__file__).resolve().parent))
from service_parts import Parts,X,Y,Z,V,around

REFIT={'GT3_Dash_Cabin_MicroSuede','GT3_Eng_ValveBolt_Bolt_Hardware_St'}
REPLACE = {'GT3_Eng_Pulley_Aero_Matte_Black','GT3_Eng_Pulley_Machined_Billet_'}
ENGINE='Pivot_Flat6_Engine'
EXHAUST='Pivot_Exhaust_System'
changes=[]
def add(parts,label,parent=ENGINE,replace=None):
    objs=parts.commit(label,parent,scale=1/18,separate=True)
    if replace:
        assert len(objs)==1
        objs[0].name=replace
    changes.extend(objs)

def accessories():
    # Build true pitch-line tangencies for three driven pulleys and one
    # reverse idler. The old circular-section cord missed that pulley.
    belt,discs,drive=Parts(),Parts(),Parts()
    wheels=[(0,485,61),(125,625,41),(0,610,-25),(-118,595,45)]
    paths=[]
    for i,(y,z,r) in enumerate(wheels):
        yy,zz,rr=wheels[(i+1)%4]
        paths.append(atan2(zz-z,yy-y)-acos((r-rr)/hypot(yy-y,zz-z)))
    sections=[]
    for i,(y,z,r) in enumerate(wheels):
        sign=1 if r>0 else -1
        a=paths[i-1]
        db=sign*((sign*(paths[i]-a))%tau)
        n=max(6,round(abs(db)*16))
        for j in range(n+1):
            t=a+db*j/n
            ring=[]
            profile=[(-8.8,-1.7),(-8.8,1.3),(-7.6,2.4),(7.6,2.4),(8.8,1.3),(8.8,-1.7)]
            for k in range(6):
                u=7.5-k*3
                profile.extend([(u+.65,-1.7),(u,-2.8),(u-.65,-1.7)])
            for dx,dr in profile:
                ring.append((-1902+dx,y+(r+dr)*cos(t),z+(r+dr)*sin(t)))
            sections.append(ring)
        cr=abs(r)
        p=V((-1902,y,z))
        discs.turn('CastSteel',p,-X,[(-15,cr+1),(-14,cr+2),(-10,cr+2),(-9,cr-2.5),
                    (9,cr-2.5),(10,cr+2),(15,cr+2),(16,cr+1)],56,bore=10)
        drive.turn('Boot',p,-X,[(15.7,cr),(16.5,cr)],48,bore=cr-7)
        drive.turn('Flange',p,-X,[(15.6,cr-6),(17.2,cr-6),(18,cr-7)],48,bore=cr-8)
        drive.turn('Bolt',p,-X,[(15,15),(16.2,15)],28,bore=10)
        # Recessed bores on the crank balancer and pump face.
        if i in (0,3):
            for a in around(6,pi/6):
                q=p+(cr-20)*(Y*cos(a)+Z*sin(a))
                drive.turn('Bolt',q,-X,[(15.8,6),(16.4,6)],16)
                drive.turn('Boot',q,-X,[(16.1,5),(16.5,5)],16)
        drive.turn('Shaft',p,X,[(14,17),(39,19),(48,22),(77,22)],32)
    belt.loft('Boot',sections,True)
    add(belt,'belt',replace='GT3_Eng_Pulley_Aero_Matte_Black')
    add(discs,'pulleys',replace='GT3_Eng_Pulley_Machined_Billet_')
    # Cast alternator cage, fan and windings behind the left pulley.
    c=V((-1875,125,625))
    drive.turn('Bolt',c,X,[(-8,58),(43,58)],40)
    drive.turn('Brass',c,X,[(4,59),(26,59)],36)
    for t in around(18):
        d=Y*cos(t)+Z*sin(t)
        drive.box('Alloy',c+59*d+X*11,(51,6,6),1.3,X,d)
        drive.box('Alloy',c+36*d-X*11,(9,48,5),1,X,d.cross(X))
    for dx in (-9,32,39):
        drive.turn('Alloy',c,X,[(dx,62),(dx+5,62)],44,bore=54)
    # Pump body, idler bracket and pivot bosses.
    drive.turn('Alloy',(-1887,-118,595),X,[(1,53),(10,56),(26,56),(28,47),(70,47)],36)
    drive.box('Casing',(-1868,-19,603),(83,19,32),7,axis=(0,-1,-.28))
    for y,z in [(69,664),(175,654),(180,584),(-70,623),(-163,565),(-130,651)]:
        drive.turn('Alloy',(-1880,y,z),X,[(-3,12),(18,13),(65,16)],18)
        drive.bolt((-1883,y,z),-X,6)
    add(drive,'GT3_Eng_Pulley_Accessories')

def casework():
    case=Parts()
    for s in (-1,1):
        ray=Y*s
        # The timing cover carries the cam phasers on the outboard ends.
        case.box('Alloy',(-1864,229*s,496),(39,193,166),18)
        for z in (448,542):
            c=V((-1882,257*s,z))
            case.turn('Alloy',c,-X,[(-9,47),(4,43),(10,41),(13,36)],36)
            case.turn('Shaft',c,-X,[(10,34),(14,34),(15,32)],30)
            case.turn('Polymer',c,-X,[(13,21),(19,21),(23,19),(23,14)],24)
            case.turn('Boot',c,-X,[(22,13),(24,13)],20)
            for a in around(3):
                d=cos(a)*ray+sin(a)*Z
                case.turn('Alloy',c+32*d,-X,[(-2,10),(15,10)],16)
                case.bolt(c+32*d-15*X,-X,4)
        for y,z in [(176,443),(190,494),(176,559),(240,495),(305,512)]:
            p=V((-1883,y*s,z))
            case.turn('Alloy',p,-X,[(-25,13),(0,10),(9,10)],18)
            case.bolt(p-9*X,-X,5)
            for q in (448,542):
                case.route('Casing',[p-2*X,(-1885,228*s,q)],3.5,n=7,samples=1)
        # Reinforcing ribs and sockets anchor the accessory brackets.
        for y,z in [(58,560),(105,492),(122,531),(91,434),(97,410)]:
            q=V((-1875,y*s,z))
            case.turn('Alloy',q,-X,[(-15,12),(7,12),(9,10)],16)
            case.bolt(q-9*X,-X,4.5)
            case.route('Casing',[q-X*3,(-1879,74*s,490),(-1878,36*s,495)],3,n=8)
        case.turn('Alloy',(-1876,0,485),-X,[(0,71),(5,71)],48,bore=67)
        case.route('Loom',[(-1688,30*s,611),(-1752,29*s,631),(-1837,15*s,641),
                   (-1856,45*s,637),(-1844,114*s,604),(-1808,158*s,579)],8,clips=(.88,2.31,4.58))
        # Visible crankcase ribs meet the oil sump rail.
        for i in range(7):
            x=-1805+52*i
            case.box('Alloy',(x,160*s,389),(9,24,66),3)
            case.box('Shaft',(x,167*s,355),(19,18,8),3)
            case.bolt((x,167*s,351),-Z)
        # Coil sockets and channel along the outer valve-cover face.
        for z in (453,540,551):
            case.box('Polymer',(-1645,362*s,z),(397,8,7),2)
        for x in (-1510,-1645,-1780):
            p=V((x,361*s,485))
            case.turn('Polymer',p,ray,[(-6,39),(3,39),(6,36),(17,34)],24,bore=25)
            case.box('Boot',p+ray*31,(44,12,44),5)
            case.box('Polymer',p+ray*28+Z*24,(29,22,18),4)
            case.box('Seal',p+ray*39+Z*25,(18,3,7),1)
            case.bolt(p+ray*37,ray,7,5)
        for x in (-1830,-1756,-1682,-1608,-1534,-1460):
            for z in (432,568):
                case.turn('Polymer',(x,362*s,z),ray,[(-6,13),(2,13)],18,bore=9.6)
            case.box('Polymer',(x,363*s,500),(5,5,120),1)
        # Retain the side coolant galleries on the engine when the front
        # of the transmission pulls away. Sleeve each radial opening.
        for z in (442,553):
            p=V((-1435,242*s,z))
            case.turn('Alloy',p,X,[(-40,47),(6,47),(13,42),(17,36)],36)
            case.turn('Shaft',p,X,[(16.8,32),(20,32)],30,bore=23)
            case.turn('Bolt',p,X,[(16.9,24),(17.4,24)],30)
            for a in around(4,pi/4):
                d=ray*cos(a)+Z*sin(a)
                case.turn('Alloy',p+40*d,X,[(-35,10),(12,10)],16)
                case.bolt(p+40*d+12*X,X,4)
        for z in (423,478,519,569):
            case.box('Alloy',(-1436,209*s,z),(31,166,6),2)
        case.box('Casing',(-1434,284*s,482),(20,5,131),2)
    c=V((-1415,0,485))
    # Crankshaft rear main seal and annular machined face, registered to
    # the flywheel and input shaft. The pilot bore opens toward the clutch.
    case.turn('Casing',c,X,[(-52,146),(-28,161),(-12,169),(0,169)],72,bore=46)
    case.turn('Alloy',c,X,[(-7,151),(-.3,147)],72,bore=59)
    case.turn('Bolt',c,X,[(-1,138),(.5,138)],72,bore=135)
    case.turn('Bolt',c,X,[(-1,79),(.4,79)],56,bore=49)
    case.turn('CastSteel',c,X,[(-5,47),(1,47),(2,41)],56,bore=18)
    case.turn('Bolt',c,X,[(0,18),(1,18)],24)
    for t in around(12,pi/12):
        d=Y*cos(t)+Z*sin(t)
        case.turn('Alloy',c+163*d,X,[(-47,17),(0,14)],20,bore=6)
        case.turn('Bolt',c+163*d,X,[(-1,7),(.6,7)],12)
        case.turn('Bolt',c+111*d,X,[(-1,8),(.6,8)],16)
        case.turn('Boot',c+111*d,X,[(.5,6),(.8,6)],16)
        case.turn('Shaft',c+63*d,X,[(0,7),(1,7)],14)
        case.turn('Boot',c+63*d,X,[(.9,4),(1.2,4)],8)
    add(case,'GT3_Eng_Crankcase_Covers')

def ignition():
    loom=Parts()
    for s in (-1,1):
        # The same bank follows the three individual ignition coil positions
        # in the existing model, then bends around to the timing sensors.
        main=[(-1441,318*s,552),(-1467,373*s,576),(-1538,386*s,577),
              (-1647,379*s,574),(-1751,386*s,579),(-1837,377*s,575),
              (-1873,351*s,589),(-1905,314*s,585),(-1911,278*s,574),(-1906,257*s,555)]
        path,dirs=loom.route('Loom',main,8.5,n=12,samples=8,clips=(.42,1.42,2.44,3.54,4.75,6,8.4))
        for i in range(6,len(path)-4,2):
            loom.turn('Polymer',path[i],dirs[i],[(-1.75,8.96),(1.75,8.96)],12)
        for j,x in enumerate((-1510,-1645,-1780)):
            p=V((x,389*s,518))
            q=V((x+15,383*s,578))
            loom.route('Boot',[p-Z*2,p+Z*15,p+Z*27+X*4,q-X*3,q],5.5,clips=(.5,1.4,2.7))
            loom.turn('Polymer',p,Z,[(-5,9),(3,9),(6,7)],12)
            loom.box('Polymer',q,(19,20,20),3)
        for x in (-1488,-1592,-1695,-1806):
            loom.box('Polymer',(x,374*s,571),(9,30,31),4)
            loom.bolt((x,374*s,586),Z,4)
        loom.route('Loom',[(-1887,339*s,588),(-1910,314*s,539),
                            (-1919,294*s,468),(-1914,260*s,451),(-1905,257*s,448)],4.7,clips=(1.34,2,3.32))
        for z in (448,542):
            loom.box('Polymer',(-1907,257*s,z),(15,27,24),4)
        # Two bent oil feed lines ending in crimped hex unions.
        loom.route('Flange',[(-1891,190*s,494),(-1911,189*s,494),(-1920,199*s,558),
                              (-1905,225*s,591),(-1850,254*s,609),(-1808,289*s,609),
                              (-1808,289*s,588)],5.4,n=12,clips=(.52,5.63),collar_material='Shaft')
        loom.turn('Shaft',(-1890,190*s,494),-X,[(0,10),(14,10)],6)
        loom.turn('Shaft',(-1808,289*s,593),Z,[(0,10),(12,10)],6)
        # Both original service caps now sit on a ribbed threaded neck and
        # continue into the cylinder head instead of floating above the block.
        c=V((-1890,285*s,775))
        loom.turn('Boot',c,Z,[(-35,20),(-20,22),(-16,25),(-4,25),(-2,26),(1,26)],32)
        loom.turn('Shaft',c,Z,[(-27,22),(-20,22)],28)
        loom.route('Boot',[c-Z*31,c-Z*62,(-1870,295*s,673),(-1843,281*s,624),(-1822,267*s,586)],
                         19,n=18,clips=(1.56,3.36),collar_material='Shaft')
        loom.turn('Alloy',(-1826,267*s,586),Z,[(-3,26),(16,26),(18,23)],24)
        loom.box('Polymer',(-1890,282*s,725),(40,49,11),3)
        # Cam cover fasteners at the rear of the bank.
        loom.box('Polymer',(-1884,275*s,591),(54,66,21),5)
        loom.bolt((-1883,302*s,601),Z,4)
    add(loom,'GT3_Eng_CoilPack_Harness')

def induction():
    fuel=Parts()
    plenum=Parts()
    for s in (-1,1):
        ray=Y*s
        # The six runners and both fuel rails lift together in the viewer.
        for x in (-1510,-1645,-1780):
            p=V((x,225*s,592))
            axis=(Z-.16*ray).normalized()
            for h in (23,65,87):
                fuel.turn('Bolt',p,axis,[(h-1,31),(h,32),(h+3,32),(h+4,31)],32,bore=29)
            fuel.turn('Polymer',p,axis,[(90,36),(96,39),(103,39)],32,bore=31)
            fuel.turn('Flange',p,axis,[(94,40),(99,40)],32,bore=38)
            # Original injectors stopped short of their ports. The cast
            # sockets meet the throttle throat and the high pressure rail.
            p=V((x,254*s,644))
            a=(.5*ray+Z).normalized()
            fuel.turn('Shaft',p,a,[(-34,13),(-7,13),(-5,14),(6,14)],20)
            fuel.turn('Bolt',p,a,[(4,14),(8,15),(13,15)],16)
            fuel.turn('Shaft',p,a,[(28,11),(34,14),(46,14)],16)
            fuel.turn('Flange',(x,276*s,688),X,[(-15,14),(15,14)],18)
            fuel.box('Polymer',p+ray*21+Z*19,(18,24,17),3)
            fuel.box('Seal',p+ray*32+Z*19,(14,6,12),2)
            fuel.route('Loom',[p+ray*32+Z*20,(x,305*s,665),(x-7,309*s,681),
                       (x-19,309*s,688),(x-22,310*s,705)],3.7,clips=(.42,3.54))
        fuel.route('Boot',[(-1820,276*s,686),(-1836,294*s,701),(-1770,310*s,705),
                         (-1656,310*s,705),(-1511,310*s,705),(-1467,292*s,692),
                         (-1467,276*s,688)],6.5,n=12,clips=(.55,1.56,2.4,3.4,4.2,5.48))
        for x in (-1810,-1700,-1575,-1485):
            fuel.box('Polymer',(x,293*s,697),(12,44,25),3)
            fuel.bolt((x,297*s,709),Z,3)
        for x in (-1820,-1470):
            fuel.turn('Shaft',(x,276*s,688),X,[(-9,14),(9,14)],6)
        for x in (-1535,-1755):
            for y in (35,96):
                z=782-(y/185)**2*27
                a=(ray-.20*Z).normalized()
                plenum.turn('Boot',(x,y*s,z),a,[(-13,34),(13,34)],24,bore=29)
                plenum.turn('Flange',(x,y*s,z),a,[(-5,35),(5,35)],24,bore=33)
                plenum.box('Alloy',(x,y*s,z+34),(16,8,7),2)
        # Molded reinforcing bands on the two variable intake plenums.
        for x in (-1731,-1706,-1682,-1623,-1596,-1570,-1537,-1512,-1487):
            t=(x+1845)/390
            env=.78+.22*sin(t*pi)
            z=756-18*t
            plenum.route('Polymer',[(x,s*(185+68*env*cos(a)),z+52*env*sin(a))
                          for a in [pi*i/10 for i in range(-2,13)]],2.7,n=8,samples=1)
        # The old 4.0 letters were hovering above the plenum.
        plenum.box('Polymer',(-1650,s*185,803),(38,108,14),4)
        # Clamped breather pipes following the plenum flanks.
        plenum.route('Loom',[(-1899,180*s,783),(-1844,223*s,806),
                             (-1791,252*s,796),(-1721,259*s,766),
                             (-1650,257*s,753),(-1554,259*s,761),
                             (-1491,235*s,778),(-1459,190*s,752)],
                             8,n=12,clips=(.62,1.53,2.67,4.26,5.43,6.37))
        for x,y,z in [(-1791,252,796),(-1721,259,766),(-1554,259,761)]:
            plenum.box('Polymer',(x,s*(y-12),z-4),(14,44,28),3)
            plenum.bolt((x,s*(y-4),z+10),Z,4)
        for x in (-1912,-1802):
            for y in (68,195):
                # Bridge molded lid to pre-existing airbox bolts.
                plenum.turn('Polymer',(x,s*y,836),Z,[(-23,14),(-6,13),(0,11)],16)
                plenum.bolt((x,s*y,836),Z,7,5)
    # Ribbed filter housing, throttle mouth and exposed aluminum hose collars.
    for y in (-206,-183,-160,-139,-117,-94,-71,96,121,147,171,196,211):
        plenum.box('Polymer',(-1938,y,784),(16,5,77),2)
    plenum.box('Polymer',(-1942,0,786),(10,418,6),2)
    plenum.box('Boot',(-1925,0,786),(32,438,87),11)
    throat=V((-1924,33,788))
    plenum.turn('Alloy',throat,-X,[(-4,54),(17,56),(26,54),(27,50),(56,50),(59,52),(65,52)],36,bore=43)
    plenum.turn('Flange',throat,-X,[(55,53),(64,53)],36,bore=49)
    plenum.turn('Bolt',throat,-X,[(12,45),(21,45)],36)
    plenum.turn('Shaft',throat,-X,[(21,41),(23,41)],36)
    plenum.box('Flange',(-1949,33,788),(5,86,6),2)
    for y in (-17,83):
        for z in (756,820):
            plenum.turn('Alloy',(-1952,y,z),X,[(0,10),(30,12)],16)
            plenum.bolt((-1952,y,z),-X,5)
    for i in range(8):
        y=-166+i*18
        plenum.box('Polymer',(-1935,y,749),(16,9,15),2)
    plenum.box('Loom',(-1945,-110,738),(31,88,42),6)
    for y in (-135,-85):
        plenum.box('Polymer',(-1968,y,738),(29,37,29),3)
        plenum.box('Seal',(-1982,y,738),(6,25,18),2)
        plenum.route('Boot',[(-1985,y,738),(-1994,y+2,762),(-1989,y-12,794),
                             (-1973,y-36,813),(-1932,y-58,815),(-1858,y-76,817)],6.5,n=12,clips=(1.34,2.65,4.6))
    add(fuel,'GT3_Eng_FuelRail_Sockets')
    add(plenum,'GT3_Eng_IntakePlenum_Controls')

def exhaust():
    # Keep these components with the header bank. The central shell moves
    # rearwards on its own path when the car is exploded.
    oxygen,shields=Parts(),Parts()
    for s in (-1,1):
        ray=Y*s
        p=V((-1955,475*s,285))
        a=(ray+Z*.4).normalized()
        oxygen.turn('Shaft',p,a,[(17,9),(28,8),(31,7),(47,7)],16)
        oxygen.turn('Polymer',p,a,[(43,7),(55,6),(62,5)],12)
        oxygen.route('Loom',[p+55*a,p+71*a+Z*12,(-1925,529*s,355),(-1866,497*s,378),
                         (-1812,433*s,368),(-1799,387*s,329),(-1810,369*s,305)],3.8,n=10,
                         clips=(1.37,2.12,3,4.5))
        oxygen.box('Bolt',(-1810,369*s,305),(32,34,27),4)
        for x in (-2049,-2012,-1914):
            radius=58+4*(x+2050)/170
            oxygen.turn('Shaft',(x,415*s,265),X,[(-6,radius),(-5,radius+2),(5,radius+2),(6,radius)],32,bore=radius-3)
        # Formed upper silencer shield and embossed circumferential ribs.
        sections=[]
        for i in range(13):
            y=(28+i*14)*s
            rib=1.5+3*sin(i*pi/2)**2
            sections.append([(-2060+(80+rib)*cos(t),y,296+(57+rib)*sin(t)) for t in around(36)])
        shields.loft('Alloy',sections)
        for y in (78,164):
            rings=[[(-2060+rx*cos(t),(y+d)*s,296+rz*sin(t)) for t in around(36)]
                   for d,rx,rz in [(-6,86,63),(6,86,63),(6,80,56),(-6,80,56)]]
            shields.loft('Shaft',rings,True)
            shields.box('Shaft',(-2129,y*s,336),(19,29,14),4)
            shields.bolt((-2139,y*s,336),-X,5)
    shields.loft('Alloy',[[(-2060+82*cos(t),y,296+59*sin(t)) for t in around(36)]
                         for y in (-40,40)])
    add(oxygen,'GT3_Exh_O2Sensor_Loom',EXHAUST)
    add(shields,'GT3_Exh_CenterMuffler_Shields',EXHAUST)

def separate_parts():
    import bmesh
    # The source contains the old A-pillar inserts and the filter lid screws
    # in two much larger shared meshes. Remove just these disconnected parts.
    # Preserve the remaining UVs, colors and material assignment.
    for name in sorted(REFIT):
        o=bpy.data.objects[name]
        bm=bmesh.new()
        bm.from_mesh(o.data)
        if name.startswith('GT3_Dash_'):
            visited=set()
            remove=[]
            for v in bm.verts:
                if v.index in visited: continue
                island=[]
                q=[v]
                while q:
                    p=q.pop()
                    if p.index in visited: continue
                    visited.add(p.index)
                    island.append(p)
                    q.extend(e.other_vert(p) for e in p.link_edges)
                if (len(island) in (42,79) and min(p.co.x for p in island)>6 and min(p.co.z for p in island)>49
                        and max(p.co.z for p in island)>64
                        and min(abs(p.co.y) for p in island)>21):
                    remove.extend(island)
            assert len(remove)==494,len(remove)
        else:
            remove=[v for v in bm.verts if v.co.z>43]
            assert remove
        bmesh.ops.delete(bm,geom=remove,context='VERTS')
        bm.to_mesh(o.data)
        bm.free()
        o.data.update()
        changes.append(o)

def cockpit():
    from service_parts import knurl
    trim,steer=Parts(),Parts()
    for s in (-1,1):
        # The previous inner inserts were about 20 cm inboard of the actual
        # A pillars. Follow the measured curved windshield border under glass.
        frame=[]
        rail=[]
        for x,y,z in [(581,715,827),(568,716,872),(538,704,913),(493,691,944),
                      (438,674,981),(382,657,1019),(326,641,1054),(267,624,1090),
                      (209,607,1124),(161,588,1151),(113,564,1175),(68,536,1186)]:
            frame.append([(x+a,s*(y+b),z+c) for a,b,c in [(4,-8,4),(1,-51,7),
                          (-21,-61,2),(-39,-58,-8),(-48,-34,-22),(-45,-13,-26),
                          (-26,2,-13),(-10,6,-3)]])
            rail.append((x-38,s*(y-57),z-9))
        trim.loft('Loom',frame)
        trim.route('Boot',rail,3.8,n=9)
        trim.loft('Loom',[[(x,s*(y+b),z+c) for b,c in
                  [(-40,-31),(-38,-6),(-26,-1),(7,0),(24,-7),(30,-19),(27,-72),(-41,-73)]]
                  for x,y,z in [(296,683,824),(369,695,841),(438,699,846),
                                (487,699,848),(541,698,857),(578,698,862)]])
        trim.route('Boot',[(352,711*s,831),(424,714*s,841),(495,713*s,850),
                          (541,706*s,858),(550,695*s,875)],11,n=12)
        # Full-depth louver guides and a two-piece adjustable vent tab.
        for x,y,z,w,h,ang in [(259,596 if s==1 else -587,776,117 if s==1 else 130,57,-.16*s),
                              (207,66 if s==1 else -49,649,110,40,0)]:
            right=V((ang,-1,0)).normalized()
            up=V((.09,0,1))
            face=right.cross(up).normalized()
            c=V((x,y,z))
            for j in range(-2,3):
                trim.box('Loom',c+right*(j*w*.16)+face*2,(8,2.1,h-8),.6,face,up)
            trim.box('Boot',c+face*5,(6,22,7),2,face,up)
            trim.box('Shaft',c+face*7.9,(1,19,3),.4,face,up)
    trim.box('Boot',(479,466,516),(47,107,59),12)
    trim.box('Loom',(469,466,510),(31,85,58),9)
    trim.box('Loom',(461,466,472),(25,58,42),6)
    for y in (433,499):
        trim.bolt((453,y,502),-X,4)
    add(trim,'GT3_Dash_Liners','Pivot_Interior_Cabin')

    center=V((89,345,758))
    axis=V((-.96,0,.28)).normalized()
    right=-Y
    up=axis.cross(right)
    def pos(x,y,z):
        return center+right*x+up*y+axis*z
    dial=pos(96,-51,1)
    knurl(steer,dial+axis*2,axis,16.3,12,43,'Polymer')
    steer.turn('Shaft',dial,axis,[(8,16),(10,15.7),(11,14.7)],48,bore=14.1)
    steer.turn('Bolt',center,axis,[(21,50.7),(23,50),(23.6,49.2)],84,bore=48)
    for s in (-1,1):
        stalk=pos(s*144,-9,-86)
        side=right*s
        steer.box('Boot',stalk,(57,26,23),7,side,up)
        steer.turn('Polymer',stalk,side,[(23,13),(27,13),(30,12),(32,9)],22)
        knurl(steer,stalk+side*22,side,13,9,24,'Loom')
        for d in (-1,1):
            c=stalk-side*4+up*4*d+axis*13.8
            steer.route('Label',[c-side*4-up*d*1.3,c+up*d,c+side*4-up*d*1.3],.65,n=6,samples=1)
        # Machined rollers over the original legends and injection molded
        # recesses. Keep the existing lighting and the center crest intact.
        p=pos(s*111,6,9)
        knurl(steer,p,side,5.4,15,20)
        for t in (-1,1):
            steer.turn('Shaft',p,t*side,[(7,5.4),(8.2,5.4),(8.7,5)],20)
            steer.box('Polymer',p-up*10.4*t,(3,57,1.4),.6,axis,up)
        for x,y in [(s*141,21),(s*141,-8),(s*79,19),(s*79,-10)]:
            q=pos(x,y,4.2)
            steer.turn('Bolt',q,axis,[(-2,2.6),(1,2.6),(1.4,2.3)],12)
            steer.turn('Boot',q,axis,[(1.2,1.5),(1.5,1.5)],6)
    add(steer,'GT3_SteeringWheel_Controls','Pivot_Interior_Cabin')

def load(path):
    b=path.read_bytes()
    split=20+struct.unpack_from('<I',b,12)[0]
    return json.loads(b[20:split]),b[split+8:]

def merge(base,patch,out,parents):
    # Preserve the compressed bytes and metadata of every other system,
    # including optional accent, clutch linkage, camera calibration and glass.
    model,body=load(base)
    addendum,delta=load(patch)
    assert not addendum.get('images') and not addendum.get('animations')
    offsets={k:len(model[k]) for k in ('meshes','accessors','bufferViews','materials')}
    for view in addendum['bufferViews']:
        view['byteOffset']=view.get('byteOffset',0)+len(body)
    for a in addendum['accessors']:
        if 'bufferView' in a:a['bufferView']+=offsets['bufferViews']
    for mesh in addendum['meshes']:
        for p in mesh['primitives']:
            p['indices']+=offsets['accessors']
            p['material']+=offsets['materials']
            for k in p['attributes']:p['attributes'][k]+=offsets['accessors']
            p['extensions']['KHR_draco_mesh_compression']['bufferView']+=offsets['bufferViews']
    for k in offsets:model[k].extend(addendum[k])
    orig={n['name']:n for n in model['nodes']}
    assert len(parents)==len(addendum['nodes'])
    for n in addendum['nodes']:
        name=n['name']
        pivot=orig[parents[name]]
        mesh=n['mesh']+offsets['meshes']
        if name in REFIT:
            previous=model['meshes'][orig[name]['mesh']]['primitives'][0]
            current=model['meshes'][mesh]['primitives'][0]
            assert current['attributes'].keys()==previous['attributes'].keys(),(name,current['attributes'])
            current['material']=previous['material']
        if name in REPLACE or name in REFIT:
            orig[name]['mesh']=mesh
        else:
            assert name not in orig
            pivot['children'].append(len(model['nodes']))
            model['nodes'].append(dict(name=name,mesh=mesh,translation=[-v for v in pivot['translation']]))
    payload=body+delta
    model['buffers'][0]['byteLength']=len(payload)
    data=json.dumps(model,separators=(',',':'),ensure_ascii=False).encode()
    data+=b' '*(-len(data)%4)
    out.write_bytes(struct.pack('<4sIII4s',b'glTF',2,28+len(data)+len(payload),len(data),b'JSON')+
                    data+struct.pack('<I4s',len(payload),b'BIN\0')+payload)

def build(src,dst):
    if hashlib.sha256(src.read_bytes()).hexdigest()!='f334af9087f0cda35257444da22a6a48cf846c7a3500a74f320a47c0d3796b88':
        raise ValueError('Expected the original calibrated GT3 asset.')
    assert src.resolve()!=dst.resolve()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(src.resolve()),import_pack_images=True)
    for name in sorted(REPLACE):
        bpy.data.objects.remove(bpy.data.objects[name],do_unlink=True)
    separate_parts()
    cockpit()
    accessories()
    casework()
    ignition()
    induction()
    exhaust()
    bpy.context.view_layer.update()
    assert all(o.matrix_world.translation.length<.0001 for o in changes)
    bpy.context.scene.unit_settings.system='METRIC'
    bpy.context.scene.unit_settings.scale_length=.018
    bpy.ops.wm.save_as_mainfile(filepath=str(dst.with_suffix('.blend').resolve()),compress=True)
    parents={o.name:o.parent.name for o in changes}
    bpy.ops.object.select_all(action='DESELECT')
    for o in changes:
        if o.name in REFIT:
            o.data.materials[0]=bpy.data.materials['Mat_Service_Loom']
        o.parent=None
        o.select_set(True)
    bpy.context.scene.unit_settings.scale_length=1
    bpy.context.view_layer.update()
    patch=dst.with_suffix('.parts.glb')
    bpy.ops.export_scene.gltf(filepath=str(patch.resolve()),export_format='GLB',use_selection=True,
        export_yup=True,export_tangents=True,export_vertex_color="ACTIVE",export_animations=False,export_draco_mesh_compression_enable=True,
        export_draco_mesh_compression_level=6,export_draco_position_quantization=15,export_draco_normal_quantization=12)
    merge(src,patch,dst,parents)
    print('GT3 BUILT',len(changes),'service meshes',hashlib.sha256(dst.read_bytes()).hexdigest())

build(*map(Path,sys.argv[sys.argv.index('--')+1:]))
