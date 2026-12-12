"""Detail the 2005 Civic EX Coupe after honda-openings, before bake-contact.

python3 assets/car-detail/coupe.py openings/civic.glb exterior/civic.glb
The EM2 model uses X aft, Y up, Z left. Author dimensions in millimetres.
"""
from pathlib import Path
import runpy
import sys
import numpy as np

base=runpy.run_path(str(Path(__file__).with_name('honda-mechanics.py')))
Detail=base['Detail']
X,Y,Z=np.eye(3)


class Coupe(Detail):
    def __init__(self,path):
        super().__init__(path)
        self.mats.update(paint=7,trim=1,web=16,rubber=58,alloy=61)
        self.create_material('apron',[.007,.008,.009],.02,.87)
        self.create_material('moulding',[.023,.024,.026],.06,.53)
        self.create_material('rim',[.57,.58,.59],.59,.26)
        for i,metal,r in [(61,.45,.37),(60,.46,.43),(19,.54,.27),(20,.37,.31)]:
            self.doc['materials'][i]['pbrMetallicRoughness'].update(metallicFactor=metal,roughnessFactor=r)
        # Route the modulator inboard of the tower, clear of the tire
        # envelope. The formed lines and hose move with the block.
        lines=next(n for n in self.nodes if n['name']=='D17 hydraulic modulator and formed lines')
        lines['translation']=(np.array(lines.get('translation',[0.,0.,0.]))+[0,.037,-.053]).tolist()
        # Match the rounded silver wheel lips and optical flutes to the EX.
        # Neither the steel wheel covers on some references nor accessory fog lamps are fitted.

    def wheel(self,front,s):
        corner=('Front' if front else 'Rear')+('Left' if s>0 else 'Right')
        center=np.array([-1309.5 if front else 1309.5,307.5,0])
        self.part('Wheel'+corner,'Wheel'+corner+' · outer rim')
        self.turn('rim',center,Z*s,[(189,820),(190,824),(191,825.1),(195,825.5),
                                  (198,824.6),(199,823),(198,820)],128)
        self.part('Tire'+corner,'Tire'+corner+' · bead and shoulder')
        for r,z in [(201,822),(204,824),(216,828),(220,829),(265,829),(268,828),(274,826)]:
            self.turn('rubber',center,s*Z,[(r+2,z-3),(r+1,z),(r,z+.95),(r-1,z),(r-2,z-3)],128)
        # Follow the measured arch from the rocker return to the bumper
        # flange. The dark wheel tub should hide the far side of the engine.
        self.part('Body','Body · '+corner+' wheelhouse')
        p=np.deg2rad(np.linspace(-21,201,97))
        r=350+(11 if front else 9)*np.sin(p)**2
        c=np.stack((np.cos(p),np.sin(p),np.zeros_like(p)),axis=1)
        dz=797+19*np.sin(p)+3*np.sin(p)**2
        footprint=[]
        for i,t in enumerate(p):
            x=max(0,-np.sin(t))
            v=c[i]
            offset=center+v*max(0,x*44)
            profile=[(r[i]+4,531),(r[i]+4,652),(r[i]+8,dz[i]-14),
                     (r[i]+5,dz[i]-9),(r[i]-.7,dz[i]-9),(r[i]-1.6,dz[i]-11),
                     (r[i]+1,dz[i]-25),(r[i]-1,749),(r[i]-24,725),(r[i]-32,688),(r[i]-32,606),
                     (r[i]-32,569),(r[i]-40,547),(r[i]-69,541),(r[i]-121,541),(r[i]-121,531)]
            footprint.append([offset+v*d+s*Z*w for d,w in profile[::-s]])
        self.loft('apron',footprint)
        for a,b in [(0,13),(83,96)]:
            self.hose([center+c[k]*(r[k]+1)+s*(dz[k]-5)*Z for k in range(a,b+1,2)],2.8,'trim')
        # Fasteners in the rolled-in edge of the splash shield.
        for k in [12,26,47,70,83]:
            tip=center+c[k]*(r[k]-2)+s*(dz[k]-27)*Z
            self.pin('moulding',tip+4*c[k],tip-2*c[k],5.2,12)

    def grille(self):
        self.part('FrontBumper','FrontBumper · lower air guide')
        z=np.linspace(-743,743,101)
        # Section around the lower return, swept through the curved valance.
        self.loft('moulding',[[[x+.000405*t*t+.00000000030*t**4,y+.000018*t*t,t]
            for x,y in [(-1999,146),(-1992,141),(-1979,141),(-1973,155),
                        (-1954,184),(-1969,195),(-1998,174)]] for t in z])
        self.box('apron',[-1692,212,0],[498,24,934],16)
        # The lower opening has a thick return, horizontal corner blanks
        # and a central grille with vertical supports.
        self.part('FrontBumper','FrontBumper · lower grille blades')
        for t in [-274,-137,0,137,274]:
            self.box('web',[-2011+.00022*t*t,296,t],[36,116,7],2.7)
        for y in [252,289,326]:
            self.loft('web',[[[-2040+.00022*t*t+x,y+h,t] for x,h in
                  [(-5,-1),(-4,-3),(31,-5),(33,0),(30,3),(-4,3)]] for t in np.linspace(-334,334,47)])
        for s in [-1,1]:
            for y,w in [(269,78),(293,128),(317,164),(341,184)]:
                self.loft('moulding',[[[-2043+.00035*t*t+x,y+h,t*s] for x,h in
                   [(-3,-1),(0,-5),(32,-6),(36,0),(33,5),(0,4)][::s]]
                     for t in np.linspace(462,430+w,15)])
        # Empty mounting frame, including the two recesses in the EX reference.
        self.part('FrontBumper','FrontBumper · front plate carrier')
        for s in [-1,1]:
            self.box('moulding',[-2109,439,s*138],[22,136,35],7)
            self.box('moulding',[-2111,439+s*56,0],[26,33,309],7)
            self.box('trim',[-2108,439,s*49],[21,109,48],6)
            self.box('apron',[-2105,438,s*97],[12,102,57],4)
            self.pin('trim',[-2124,495,s*89],[-2127,495,s*89],8.3,18)
            self.pin('zinc',[-2126,495,s*89],[-2129,495,s*89],4.8,12)
            self.pin('shadow',[-2129,495,s*89],[-2129.3,495,s*89],2.2,6)
            self.box('shadow',[-2125,382,s*89],[3.1,7,16],1.3)
        self.box('moulding',[-2111,439,0],[28,132,90],7)
        self.part('Body','Body · rocker returns')
        for s in [-1,1]:
            self.box('apron',[0,179,711*s],[1872,25,118],13)
            self.box('trim',[0,174,757*s],[1858,12,10],4)
            self.box('apron',[1851,261,578*s],[335,59,162],22)
            self.box('moulding',[1705,281,718*s],[65,135,133],22)
        self.part('RearBumper','RearBumper · inner apron')
        self.box('apron',[2161,275,0],[171,53,1009],22)
        self.box('apron',[2068,286,0],[204,41,1310],19)
        self.part('Subframes','Subframes · crossmember gussets')
        for s in [-1,1]:
            self.pin('darksteel',[1289,235,s*568],[1381,227,s*243],28)
            self.pin('darksteel',[1377,221,s*232],[1377,221,s*281],43)
            self.pin('tube',[1377,221,s*232],[1377,221,s*286],29)
            self.fastener([1377,221,s*286],9,s*Z)
        self.box('darksteel',[1400,216,0],[113,59,471],23)


if __name__=='__main__':
    d=Coupe(Path(sys.argv[1]))
    for front in (False,True):
        for s in (-1,1):d.wheel(front,s)
    d.grille()
    d.write(Path(sys.argv[2]))
