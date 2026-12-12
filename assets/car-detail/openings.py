"""Form the CR-V and MR2 door returns and service openings on the cabin build.

python3 assets/car-detail/openings.py cabin.glb openings.glb
X forward, Y left, Z up. Dimensions in millimetres. Hidden hardware is approximate.
"""
from pathlib import Path
import runpy
import sys
import numpy as np

base=runpy.run_path(str(Path(__file__).with_name('cabins.py')))
Cabin,Detail,rounded=(base[k] for k in ('Cabin','Detail','rounded'))
X,Y,Z=np.eye(3)
BODY='Pivot_Body_Assembly'


class Openings(Cabin):
    pack=Detail.pack

    def __init__(self,path):
        Detail.__init__(self,path)
        self.scale=np.full(3,18)
        self.frame()
        self.crv=any(n['name'].startswith('CRV_') for n in self.nodes)
        self.mats.update(paint=2 if self.crv else 6,black=1,seal=46 if self.crv else 7,
                         dark=37 if self.crv else 36,silver=59 if self.crv else 70)
        self.create_material('liner',[.019,.021,.022],.03,.61)
        self.create_material('handle',[.012,.013,.014],.07,.38)

    def origin(self,p):
        return self.groups[p][1][[0,2,1]]*[18,-18,18]

    def fuel(self):
        if self.crv:
            flap,cap='Pivot_FuelDoor','Pivot_FuelCap'
            well,neck,lid='CRV_FuelFiller_Trim_Matte_Black','CRV_FuelFiller_Engine_Cast_Alum','CRV_FuelCap_Trim_Matte_Black'
            w,h,r=186,174,25
        else:
            flap,cap='Pivot_Fuel_Flap','Pivot_Fuel_Cap'
            well,neck,lid='MR2_Fuel_Filler_Super_Red_3E5','MR2_Fuel_Filler_Bolt_Hardware_St','MR2_Fuel_Cap_Aero_Matte_Black'
            w,h,r=180,146,14
        c=self.origin(cap)
        hinge=self.origin(flap)
        # Recessed tub. The green body axis is the outward normal.
        self.frame(c,X,Y)
        self.part(BODY,well,well)
        mat='liner' if self.crv else 'paint'
        def ring(inset,z):
            xy=rounded(w-2*inset,h-2*inset,max(7,r-inset*.7),10)
            return np.c_[xy,np.full(len(xy),z)]
        self.loft(mat,[ring(-3,6),ring(-2,20),ring(.5,23),ring(2,20),
                       ring(5,-24),ring(7,-29),ring(11,-32),ring(20,-33)])
        self.box(mat,[0,0,-36],[w-30,h-30,6.2],3)
        self.pin('shadow',[0,h/2-18,-33],[0,h/2-18,-32.25],6)
        self.box('handle',[-w/2+9,0,-2],[14,26,18],3)
        self.pin('steel',[-w/2+8,0,-1],[-w/2+8,0,10],4)
        self.part(BODY,neck,neck)
        # Sealing boot, mounting flange, rolled edge and reducer down into the neck.
        self.turn('seal',np.zeros(3),Z,[(57,-34),(57,-32),(55,-29),(48,-26),(44,-21),
                                      (43,-13),(41,-11),(37,-11),(36,-19)],64)
        self.turn('darksteel',np.zeros(3),Z,[(39,-29),(39,-13),(38,-11),(30,-10),(29,-14)],64)
        self.turn('alloy',np.zeros(3),Z,[(31,-13),(31,-5),(30,-4),(29,-2),(29,-1),
                                    (28.2,0),(26,0),(25,-1),(25,-7),(23,-11),(22,-15),
                                    (14,-16),(13,-17),(13,-26)],64)
        self.turn('edge',np.zeros(3),Z,[(24.8,-6),(23,-7),(23,-8),(24.5,-9)],64)
        self.pin('shadow',[0,0,-30],[0,0,-25 if self.crv else -12],16,48)
        self.turn('darksteel',np.zeros(3),Z,[(14,-17),(13,-15),(11.5,-16),(11,-21)],48)
        for t in np.arange(3)*np.pi*2/3+.27:
            v=np.array([np.cos(t),np.sin(t),0])
            self.fastener(52*v-29*Z,3.8,Z)
            self.pin('zinc',35*v-12*Z,35*v-9*Z,2.1,10)
        self.part(cap,lid,lid)
        self.turn('handle',np.zeros(3),Z,[(6,-22),(19,-22),(21,-20),(21,-5),(23,-3),
                            (25,.4),(33,.4),(34,1.3),(34,6.5),(33,8),(29,9),(24,9.3),(1,9.3)],64)
        self.pin('handle',[0,0,-22.3],[0,0,9.3],8)
        self.turn('seal',np.zeros(3),Z,[(23,-3),(24,-1),(24,.5)],48)
        for z in (-19,-15,-11,-7):
            self.turn('liner',np.zeros(3),Z,[(20,z-1),(22.5,z),(22.5,z+1),(20,z+2)],48)
        for t in np.arange(36)*np.pi/18:
            v=np.array([np.cos(t),np.sin(t),0])
            self.pin('handle',v*34+1.6*Z,v*34+6.6*Z,.72,7)
        self.box('handle',[0,0,12.5],[58,12,10],3.7)
        self.box('liner',[0,0,17.1],[43,6,1.4],.65)
        # Inside of the flap. A short U-shaped clip holds the threaded end.
        self.part(flap,('CRV_FuelDoor' if self.crv else 'MR2_Fuel_Flap')+'_Inner')
        self.frame(hinge,X,Y+.16*Z if self.crv else Y)
        depth=-11 if self.crv else -5
        self.box('paint',[-w*.49,0,depth],[w-42,h-44,10],4)
        for j in [-1,1]:
            self.box('paint',[-w*.48,j*(h/2-29),depth-5],[w-62,9,7],3.3)
            self.box('paint',[-15,j*24,depth-2],[34,15,12],4)
            self.box('black',[-41,j*25,depth-5],[23,18,6],2)
            self.pin('steel',[-41,j*25,depth-5],[-41,j*25,depth-9],3.5,8)
        self.frame(hinge-(17 if self.crv else 2)*Y-9*X,X,Y)
        self.pin('darksteel',[0,-39,0],[0,39,0],4)
        for a,b in [(-37,-20),(-18,18),(20,37)]:
            self.pin('paint',[0,a,0],[0,b,0],6.1)
        self.box('paint',[-10,0,-6],[22,31,11],5)
        self.box('seal',[-w+20,0,depth-7],[10,18,9],3)
        self.frame(hinge,X,Y)
        clip=np.array([-95,0,depth-9])
        self.bind('black',[(clip+v).tolist() for v in ([-24,-17,2],[-24,9,0],[-16,22,0],
                             [0,25,0],[16,22,0],[24,9,0],[24,-17,2])],3.1)
        # Carry the cap in the flap's local frame at the end of its arc.
        a=-np.pi*.52
        R=np.array([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])
        parked=hinge+R@[-95,depth-27,0]
        self.nodes[self.groups[cap][0]]['extras'].update(liftOffset=[0,.55,-6.8],
                    parkOffset=((parked-c)[[0,2,1]]*[1,1,-1]/18).tolist())
        self.frame()

    def door(self,s,rear=False):
        code=('R' if rear else 'F') if self.crv else ''
        code+='L' if s>0 else 'R'
        pivot='Pivot_Door_'+code
        prefix='CRV_' if self.crv else 'MR2_'
        m=self.origin(pivot)
        self.part(pivot,prefix+'Door_Shell_'+code+'_Return')
        # Stations on the cut lines at the bottom, wheel arch and belt line.
        # Each offset section runs from the folded outer skin to the card.
        if self.crv:
            if rear:
                rows=[(466,-877,-216,791,752),(486,-889,-214,796,747),(548,-919,-215,802,745),
                      (619,-962,-215,806,744),(701,-1040,-216,808,747),(774,-1133,-218,812,748),
                      (830,-1194,-219,811,749),(910,-1198,-221,805,750),(992,-1192,-224,791,751),
                      (1055,-1184,-228,780,754),(1076,-1174,-241,776,762)]
                x,y,z=-1197,781,896
            else:
                rows=[(466,-201,821,791,757),(480,-202,823,799,750),(552,-203,823,807,749),
                      (676,-205,822,810,746),(794,-206,822,812,748),(875,-207,822,808,746),
                      (978,-209,821,788,745),(1047,-211,818,778,750),(1068,-212,799,774,756)]
                x,y,z=-207,778,836
            rings=[]
            for h,a,b,yo,yi in rows:
                edge=yo+(20 if rear else 0)
                ring=[(a+20,yi),(b-27,yi),(b-12,yi+2),(b-5,yi+6),(b,yi+12),(b,yo+2),
                      (b-5,yo+4),(a+7,edge+4),(a,edge),(a,yi+14),(a+4,yi+6),(a+9,yi+2)]
                rings.append(np.array([[u,s*v,h] for u,v in ring[::s]]))
            self.loft('paint',rings)
            for end,flip in [(rings[0],-1),(rings[-1],1)]:
                self.mesh('paint',[end.mean(0),*end],[(0,j+1,(j+flip)%len(end)+1) for j in range(len(end))])
            for i in [1,2]:
                path=[]
                for h,a,b,yo,yi in rows:
                    path.append([a+16 if i==1 else b-16,s*(yi-1.6),h+1])
                self.bind('seal',path,5.3)
            self.pin('seal',[rows[0][1]+14,s*759,468],[rows[0][2]-15,s*759,468],5.3)
            # Inner glass scraper and weather lip.
            h,a,b,yo,yi=rows[-1]
            self.box('black',[(a+b)/2,s*767,h-4],[b-a-17,19,10],4.6)
            self.bind('seal',[[a+12,s*770,h],[a+80,s*771,h+3],[b-130,s*771,h+3],[b-17,s*770,h]],3.8)
        else:
            x,y,z=-501,731,599
            self.bind('seal',[[-478,s*669,817],[-490,s*669,689],[-490,s*669,456],
                              [-470,s*670,325],[-414,s*671,291],[-118,s*671,288],
                              [380,s*671,288],[601,s*671,295],[656,s*671,350]],5)
            self.box('black',[69,s*713,842],[1070,24,15],6)
        self.part(pivot,prefix+'Door_Lock_'+code)
        self.frame([x-1,s*y,z],Y,-X)
        self.box('darksteel',[0,0,1],[34,71,4],2)
        self.box('shadow',[0,0,3.8],[29,24,3],1)
        self.box('steel',[3,6,6],[17,5,4],1.7)
        for t in [-24,24]:
            self.pin('zinc',[0,t,2],[0,t,4],4.2,12)
            self.pin('shadow',[0,t,4],[0,t,4.2],1.9,6)
        for t in [-118,104]:
            self.pin('seal',[2,t,-3],[2,t,5],7.2)
        self.frame()
        self.part(BODY,prefix+'Door_Striker_'+code)
        self.box('darksteel',[x-9,s*(y-8),z],[7,37,59],3)
        for t in [-21,21]:
            self.pin('steel',[x-6,s*(y-9),z+t],[x-3,s*(y-9),z+t],4.8)
        self.bind('zinc',[[x-7,s*(y-15),z],[x+10,s*(y-15),z],[x+13,s*(y-6),z],
                          [x+10,s*(y+4),z],[x-7,s*(y+4),z]],4)
        for dz in [-139,148]:
            a=m+Z*dz
            self.part(pivot,prefix+'Door_Hinge_'+code)
            self.pin('darksteel',a-25*Z,a+25*Z,7.8)
            self.box('paint',a-31*X-s*12*Y,[70,19,26],4)
            self.pin('paint',a-13*Z,a+13*Z,10.4)
            self.part(BODY,prefix+'Door_Hinge_Base_'+code)
            self.box('paint',a+8*X-s*20*Y,[24,43,38],3.7)
            for side in (-1,1):
                self.pin('steel',a+side*13*Z,a+side*23*Z,10.5)
            self.pin('zinc',a+23*Z,a+26*Z,8,6)
        self.part(BODY,prefix+'Door_Sill_'+code)
        if self.crv:
            x=-550 if rear else 299
            w=664 if rear else 998
            self.box('dark',[x,s*704,398],[w+12,141,90],11)
            self.box('liner',[x,s*721,440],[w-18,121,22],10)
            self.box('seal',[x,s*670,453],[w-27,14,13],5)
            for i in range(5):
                self.box('black',[x,s*(698+12*i),451],[w-109,4,3],1.25)
        else:
            self.box('liner',[86,s*718,277],[1100,94,12],5)
            for i in range(4):
                self.box('black',[86,s*(695+14*i),283],[975,5,3],1.3)

    def lids(self):
        front='Pivot_Hood' if self.crv else 'Pivot_Front_Lid'
        self.part(front,'CRV_Hood_Hinge' if self.crv else 'MR2_Front_Lid_Brackets')
        for s in (-1,1):
            c=self.origin(front)+s*(463 if self.crv else 486)*Y
            self.pin('darksteel',c-17*Y,c+17*Y,10.5)
            self.pin('zinc',c-20*Y,c+20*Y,6.3,6)
            a=c+[41,0,4 if self.crv else -35]
            self.bind('paint',[c,c+[13,0,-12],a,a+89*X-15*Z],8)
            for x in [9,64]:
                self.fastener(a+[x,0,-5-x*.17],4.6,-Z)
            self.part(BODY,'CRV_Body_Shell_Hinge' if self.crv else 'MR2_Body_Shell_Hinge')
            self.box('darksteel',c-[0,0,21],[33,27,42],5)
            self.part(front,'CRV_Hood_Hinge' if self.crv else 'MR2_Front_Lid_Brackets')
        if self.crv:
            self.part('Pivot_Tailgate','CRV_Tailgate_Inner_Seal')
            self.bind('seal',[[-2010,-564,1107],[-2005,-580,1035],[-2006,-580,685],
                              [-1998,-535,607],[-2000,0,604],[-1998,535,607],[-2006,580,685],
                              [-2005,580,1035],[-2010,564,1107]],9)
            self.box('black',[-1998,614,907],[68,25,79],7)
            self.box('shadow',[-1994,629,907],[45,7,21],3)
            for h in [878,936]:
                self.fastener([-1994,627,h],4,Y)
            for z in [743,1021]:
                a=np.array([-2085,-665,z])
                self.pin('darksteel',a-34*Z,a+34*Z,12)
                self.pin('steel',a-25*Z,a+25*Z,14)
                self.box('paint',a+32*Y+19*X,[43,76,45],6)
            for s in (-1,1):
                self.box('black',[-1878,588*s,1457],[35,26,47],9)
                self.box('black',[-2018,594*s,1134],[26,33,18],6)
            self.part('Pivot_RearGlass','CRV_RearGlass_Mounts')
            for s in (-1,1):
                self.box('black',[-2028,s*586,1192],[13,32,28],6)
                self.fastener([-2020,s*586,1192],4,X)
            self.part(BODY,'CRV_Body_Shell_Cargo_Threshold')
            self.box('dark',[-1937,0,578],[127,1174,30],11)
            for j in range(5):
                self.box('black',[-1904-j*16,0,593],[5,1063,3],1)
            self.part(BODY,'CRV_Body_Shell_Apertures')
            for s in (-1,1):
                # Bridge to the interior B-pillar behind the window channel.
                self.box('dark',[-209,s*716,741],[92,47,594],15)
                for x in [-254,-164]:
                    self.bind('seal',[[x,s*728,446],[x,s*733,625],[x,s*733,923],
                               [x,s*731,1069],[x-12,s*680,1276],[x-34,s*602,1525]],6.8)
            return
        self.part('Pivot_Trunk_Lid','MR2_Trunk_Lid_Inner_Pressing')
        # Shallow pressed channels return into the underside of the decklid.
        for s in (-1,1):
            self.bind('paint',[[-1413,s*339,854],[-1452,s*375,853],[-1481,s*465,852],
                          [-1517,s*509,851],[-1694,s*509,852],[-1751,s*464,852],
                          [-1771,s*268,852],[-1778,s*40,851]],13)
            self.bind('paint',[[-1423,s*288,853],[-1510,s*246,851],[-1601,s*165,852],
                          [-1651,s*91,852],[-1768,s*45,851]],13)
            self.box('paint',[-1451,s*340,849],[114,52,16],7)
            for x in [-1487,-1421]:
                self.fastener([x,s*340,841],5,-Z)
            self.pin('black',[-1752,s*552,856],[-1752,s*552,838],10)
        self.box('paint',[-1780,0,848],[81,137,19],7)
        self.box('darksteel',[-1786,0,831],[38,57,20],5)
        self.box('shadow',[-1786,0,820],[25,28,5],2)
        self.part(BODY,'MR2_Frunk_SpareTire_Interior_Matte_V','MR2_Frunk_SpareTire_Interior_Matte_V')
        center=np.array([1395,0,429])
        # Compact spare with a dished stamped wheel and captive centre nut.
        self.turn('seal',center,Z,[(162,-65),(224,-65),(246,-57),(256,-46),(259,-32),
                                (259,32),(256,46),(246,58),(224,65),(189,66),(167,63),(162,59),(162,-65)],96)
        for r in [182,190,224,234]:
            self.turn('seal',center,Z,[(r-2,64),(r,66.8),(r+2,64)],80)
        for a in np.arange(72)*np.pi/36:
            v=np.array([np.cos(a),np.sin(a),0])
            self.pin('seal',center+256*v-41*Z,center+257*v+42*Z,4,7)
        self.turn('darksteel',center,Z,[(164,-65),(167,-65),(166,59),(171,64),(171,67),
                                       (169,69),(163,67),(159,60),(156,41),(149,36),(133,35),
                                       (115,17),(106,12),(90,13),(65,25),(23,25)],80)
        for a in np.arange(10)*np.pi/5:
            v=np.array([np.cos(a),np.sin(a),0])
            self.pin('shadow',center+126*v+16*Z,center+126*v+33*Z,15,20)
        self.pin('black',center+19*Z,center+30*Z,38)
        self.pin('zinc',center+28*Z,center+43*Z,19,6)
        self.box('black',center+44*Z,[79,15,15],4)
        self.part(BODY,'MR2_Frunk_Bulkhead')
        for s in [-1,1]:
            self.bind('seal',[[1790,s*395,581],[1680,s*405,611],[1600,s*420,647],
                             [1563,s*517,648],[1480,s*544,648],[1199,s*557,671],[937,s*576,700]],9)
            self.turn('paint',np.array([1117,s*487,587]),Z,[(117,-26),(107,0),(87,25),(76,41),(11,41)],56)
            for a in np.arange(3)*np.pi*2/3:
                self.fastener([1117+68*np.cos(a),s*487+68*np.sin(a),628],5)
        self.box('black',[911,0,585],[135,866,189],11)
        for z in [566,594,622]:
            self.hose([[973,-448,z],[985,-239,z+6],[988,226,z+6],[1008,387,z+1],[1038,445,z-20]],3,'steel',[.25,.78])
        self.pin('black',[931,490,634],[931,490,641],27)
        self.box('dark',[1005,-305,654],[117,155,113],8)
        self.box('liner',[1005,-305,711],[127,165,14],4)
        self.hose([[1062,-285,677],[1095,-269,655],[1124,-295,562],[1145,-447,532]],11,'loom',[.12,.8])
        self.part('Pivot_Front_Lid','MR2_Front_Lid_Catch')
        self.box('paint',[1694,0,645],[83,118,16],6)
        self.bind('steel',[[1694,-21,643],[1694,-21,622],[1694,0,617],[1694,21,622],[1694,21,643]],4)

    def build(self):
        self.fuel()
        self.lids()
        for s in (-1,1):
            self.door(s)
            if self.crv:self.door(s,True)


if __name__=='__main__':
    d=Openings(Path(sys.argv[1]))
    d.build()
    d.write(Path(sys.argv[2]))
