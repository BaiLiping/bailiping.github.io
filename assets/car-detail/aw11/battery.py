"""Battery shelf, keyed cable covers and in-bay fusible-link box.

The paired battery covers and fuse positions are based on overhead views
31/190, 31/191 and 58/138. The fine diagrams are a visual reconstruction.
"""
from loom_parts import *
from markings import Image,ImageDraw,typeface,place,fine_print
from shapely.geometry import Polygon

BAT='MR2_Eng_Battery_'
FUSE=H+'RelayBox'


def lid_art(g):
    # The warning labels are printed upside down as seen from the rear lid.
    for i,(y,legend) in enumerate([(245,'DANGER / POISON'),(365,'DANGER / POISON')]):
        a=Image.new('RGB',(800,376),'#1a1b1e')
        d=ImageDraw.Draw(a)
        ink='#e1e3e3'
        d.rounded_rectangle((7,7,793,369),radius=29,width=7,outline=ink)
        d.text((400,47),legend,font=typeface(53),fill=ink,anchor='mm')
        d.line([(11,82),(789,82)],fill=ink,width=6)
        for k in range(3):
            x=22+190*k
            d.line([(x,90),(x,288)],fill=ink,width=3)
            fine_print(d,ink,x+12,100,163,10,19)
        d.line([(582,90),(582,290)],fill=ink,width=5)
        for k in range(3):
            x=630+59*k
            d.polygon([(x-28,178),(x,119),(x+28,178)],outline=ink,width=4)
            d.text((x,158),'!',font=typeface(32),fill=ink,anchor='mm')
        d.text((678,227),'Pb',font=typeface(69),fill=ink,anchor='mm')
        fine_print(d,ink,26,307,741,2,20)
        place(g,'Eng_Battery_CapPrint'+str(i),a,(-809,y,735.1),Y,-X,94,44)


def fuse_art(g):
    art=Image.new('RGB',(416,1536),'#161719')
    d=ImageDraw.Draw(art)
    ink='#67b29b'
    d.rounded_rectangle((9,9,407,1527),radius=39,width=6,outline=ink)
    # Diagram proportions are taken from the dark green legend near the IC.
    for x,y,w,h,tag in [(32,38,187,209,'EFI'),(32,262,187,230,'FAN'),(32,511,187,210,'A/C'),
            (246,57,127,162,'FAN'),(246,239,127,187,'EFI'),(246,446,127,169,'AM2'),
            (32,772,187,176,'HEAD'),(32,967,187,199,'VENT'),(32,1190,187,217,'ST'),
            (246,715,127,162,'ALT'),(246,897,127,169,'FAN'),(246,1085,127,162,'A/C')]:
        d.rounded_rectangle((x,y,x+w,y+h),radius=16,width=6,outline=ink)
        d.text((x+w/2,y+h*.32),tag,font=typeface(30 if w>130 else 26),fill=ink,anchor='mm')
        d.rectangle((x+22,y+h*.60,x+w-22,y+h*.78),outline=ink,width=4)
        d.line([(x+w/2,y+h*.46),(x+w/2,y+h*.88)],fill=ink,width=5)
    d.text((201,1468),'TOYOTA',font=typeface(40),fill=ink,anchor='mm')
    place(g,'Eng_Harness_RelayBoxDiagram',art,(-948,487,746.15),-Y,X,48.5,153.)


def battery(g):
    key=BAT+'Case'
    add=lambda mat,m:g.part(key,mat,m)
    # Pressed support, isolating mat, taper and raised lid lip.
    add('iron',box((-812,313,538),(180,274,13),5,2))
    add('rubber',box((-812,313,545),(164,265,5),2,2))
    add('caseBlack',box((-812,313,631),(156,248,172),6.,3))
    add('terminal',box((-812,313,558),(160,253,13),3.,2))
    for x in (-889,-734):
        for y in np.linspace(198,428,7):
            add('terminal',box((x,y,638),(3.8,5.1,148),1.6,1))
    add('caseBlack',box((-812,313,714),(166,256,15),5.4,3))
    add('rubber',box((-812,313,722),(165,255,4.2),1.8,2))
    add('caseBlack',box((-812,313,725.2),(164,254,5.9),2.65,2))
    for y in (245,365):
        add('terminal',box((-809,y,729.5),(68,106,5),2.3,2))
        add('caseBlack',box((-809,y,732.8),(67,106,4.4),1.85,2))
        for sign in (-1,1):
            add('caseBlack',box((-809,y+sign*50,729),(25,12,8),2.6,2))
    lid_art(g)
    # Stamped hold-down, lip, threaded rods and ring nuts.
    key=BAT+'Retainer'
    add('black',box((-811,305,737.5),(190,16,5.3),2.,2))
    for y in (299,311):
        add('iron',box((-812,y,734.),(153,1.8,10),.7,1))
    for x in (-900,-726):
        add('steel',cylinder((x,305,536),(x,305,752),3.7,14))
        bolt(g,key,(x,305,740),Z,7.5)
        for z in range(747,754,2): add('steel',ring((x,305,z),Z,3.8,.46,14,5))
    # Positive boot has a closed insulating top with a narrower crimp neck.
    key=BAT+'Terminals'
    for i,y in enumerate((220,402)):
        p=np.array([-861.,y,728.])
        add('rubber',cylinder(p-2*Z,p+2*Z,17.1,25))
        add('steel',lathe(p,Z,[(11,0),(11,5),(9.7,16),(8.,17)],26))
        add('zinc',lathe(p,Z,[(10.,4),(14,4),(14,12),(11.8,13.4),(10,13.4),(10,4)],24))
        add('zinc',box(p-X*12+Z*8,(14,23,10),3.2,2))
        bolt(g,key,p-X*11+Z*8+Y*11,Y,r=5.)
    add('terminalRed',framed(box((0,0,0),(49,38,24),7,4),(-862,219,742),unit([.84,-.54,0]),unit([.54,.84,0])))
    add('terminalRed',framed(box((0,0,0),(39,28,21),5,3),(-878,231,739),unit([.83,-.55,0]),unit([.55,.83,0])))
    add('terminalRed',box((-859,219,754.4),(18,3.,1.4),.6,1))
    add('terminalRed',box((-859,219,754.4),(3.,18,1.5),.6,1))
    # Small chassis ground strap meets the ledge above the fuse box.
    a=lug(g,key,(-799.,492.,701.),-Y,-X)
    add('rubber',tube([a,(-851,480,709),(-864,452,720),(-878,428,734),(-873,402,736)],6.35,14,5))
    add('loomTape',cylinder((-878,424,733),(-874,402,736),7.8,16))
    add('black',box((-793,498,699),(40,10,37),2.3,2))
    add('ivory',text3d('-',(-836,426,728.15),-Y,X,8.4,1.8,.6))


def fuse(g):
    key=FUSE
    add=lambda mat,m:g.part(key,mat,m)
    add('black',box((-948,488,675),(179,64,99),7,3))
    add('terminal',box((-948,487,721),(184,65,7),3.,2))
    add('caseBlack',box((-948,487,734),(184,64,22),5.,3))
    add('caseBlack',box((-948,487,744),(158,52,4),1.8,2))
    for x in (-1023,-874):
        add('terminal',box((x,454,725),(19,8,26),2.,2))
        add('black',box((x,450,735),(15,5,8),1.9,1))
        add('black',box((x,518,657),(51,19,10),4,2))
        bolt(g,key,(x,514,662),Z,r=6.7)
    fuse_art(g)
    # The two main protective boots under the lid.
    for x in (-942,-882):
        add('rubber',lathe((x,464,631),-Z,[(14,-17),(17,-1),(15,7),(10,19)],20))
    conduit(g,key,[(-942,464,620),(-951,447,602),(-971,388,590),(-992,305,588),
                   (-989,251,584),(-985,212,580)],8.,pitch=5.1,n=10)


def build(g):
    materials(g)
    g.material('caseBlack','#1c1c20',.08,.41)
    g.material('terminalRed','#cb261c',.0,.38)
    battery(g)
    fuse(g)
