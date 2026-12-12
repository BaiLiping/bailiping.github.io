"""Feed and gravity return for the added turbo, rendered in the assembled bay.

Filter adapter and sump are shared with the SC12 study. Line locations and
coupling styles are a visual reconstruction of a low turbo installation.
"""
from shapes import *
from fittings import coatings, worm

KEY='MR2_Eng_Twin_Oil'
SUPPLY=np.array([-905.,-193.,459.5])
DRAIN=np.array([-950.,-129.,305.])
FEED=[(-798,-76,456),(-798,-76,478),(-808,-76,490),(-830,-77,493),(-851,-83,491),
      (-878,-106,492),(-897,-129,491),(-905,-148,480),(-905,-162,472),(-905,-182,472)]
# A swept bend has to pass above the wastegate rod and below the lower
# cartridge plate. Use a constant-radius first elbow before the long descent.
LOW=[(-798,-76,367),(-798,-76,361),(-798,-76,357.8)]
for a in np.linspace(0.,math.pi/2,7)[1:]:
    reach=18.5*(1.-math.cos(a))
    LOW.append((-798-.953*reach,-76-.303*reach,357.8-18.5*math.sin(a)))
LOW.extend([(-828,-86,339.),(-841,-93,337.),(-852,-100,332.),(-875,-116,316.),
            (-903,-128,305),(-937,-129,305)])


def braid(g,key,path):
    # Interlaced flat tapes are sheared on the radius and rolled back under
    # the ferrules. Two wire colours retain the diagonal at grazing angles.
    p,t,u=sample_path(path,samples=4,minimum=135)
    e,f=frames(t)
    g.part(key,'iron',pipe(p[::3],t[::3],4.84,16))
    total=8
    for direction in (1,-1):
        wire=[]
        for j in range(total):
            angle=math.tau*(direction*u/35.+j/total)
            bias=.122*direction*np.cos(math.tau*total*u/35.)
            contour=[]
            for add,rad in [(-.238,4.81),(-.307,4.98),(-.28,5.08),(.24,5.08),(.31,4.94),(.25,4.81)]:
                n=e*np.cos(angle+add)[:,None]+f*np.sin(angle+add)[:,None]
                contour.append(p+n*(rad+bias)[:,None])
            wire.append(loft(np.array(contour).transpose(1,0,2)))
        for strip in wire:g.part(key,'oilBraid' if direction==1 else 'steel',strip)


def feed(g):
    key=KEY+'Feed'
    def add(mat,mesh):g.part(key,mat,mesh)
    base=SUPPLY
    add('cast',lathe(base,Y,[(10.,-7.),(10.,-.5),(8.85,1.3),(8.1,2.1)],24))
    add('copper',lathe(base,Y,[(8.34,1.9),(8.57,2.3),(8.57,3.55),(8.,3.86)],24))
    add('gold',lathe(base,Y,[(7.6,3.5),(8.24,4.2),(8.24,9.3),(7.81,10.2)],6))
    add('zinc',lathe(base,Y,[(5.6,9.),(5.6,12.4),(5.,13.5)],20))
    add('zinc',lathe(base+Y*11,Z,[(5.65,-4.5),(6.13,-3.3),(6.13,10.9),(5.8,11.8)],22))
    elbow=base+Y*11+Z*12.5
    add('zinc',trimesh.creation.icosphere(subdivisions=2,radius=5.8).apply_translation(elbow))
    add('alloy',lathe(elbow,Y,[(4.7,1.3),(4.8,5.3),(5.4,6.1),(5.4,8.2),(4.45,8.7)],20))
    # A bent hard connection delays the start of the flexible braid until
    # the hose is free of the turbine flange and the block's gallery web.
    add('zinc',lathe(FEED[0],Z,[(5.5,-1.7),(6.42,-.8),(6.42,6.6),(5.45,7.8)],6))
    add('steel',tube(FEED[:4],4.6,20,7))
    braid(g,key,FEED[3:-1])
    add('steel',cylinder(FEED[-2],FEED[-1],4.5,20))
    for p,d in [(np.array(FEED[3]),unit([1.,.04,0.])),(np.array(FEED[-2]),-Y)]:
        add('ferrule',lathe(p,d,[(5.1,-8.2),(6.3,-7.43),(6.35,-4.5),(6.1,-4.1),(6.1,-2.8),
                 (6.4,-2.4),(6.4,1.6),(6.1,2.4),(6.,3.1),(6.25,3.5),(6.25,6.1),(5.34,6.8)],26))
        add('oilBlue',lathe(p,d,[(6.85,6.65),(7.25,7.0),(7.25,12.2),(6.86,12.9)],6))
        add('zinc',lathe(p,d,[(5.2,12.8),(5.57,13.2),(5.57,15.2),(4.86,15.8)],22))


def drain(g):
    key=KEY+'Return'
    def add(mat,m):g.part(key,mat,m)
    # The upper rolled lip enters the moulded elbow. The lower spigot
    # continues into an independent land, alongside the oil cooler return.
    add('oilHose',tube(LOW,13.38,28,8))
    add('iron',lathe(DRAIN,X,[(14.3,-8.),(14.8,-1.),(14.8,1.1),(14.,2.2)],32))
    add('copper',lathe(DRAIN,X,[(13.5,2.),(13.9,2.4),(13.9,3.4),(13.2,3.85)],28))
    add('ferrule',lathe(DRAIN,X,[(13.,3.8),(14.2,4.6),(14.2,10.9),(13.,12.)],6))
    add('steel',lathe(DRAIN,X,[(11.,11.92),(11.,23.7),(11.8,24.9),(11.8,26.4),(10.9,27.2)],26))
    worm(g,key,[-798.,-76.,358.3],Z,13.38,X,8.35)
    worm(g,key,[-927.,-129.,305.],X,13.38,-Y,9.1)


def build(g):
    coatings(g)
    g.material('oilHose','#2e2d2b',.06,.53)
    g.material('oilBraid','#a4a7a5',.85,.414)
    g.material('ferrule','#c0bdb0',.85,.37)
    g.material('oilBlue','#215282',.68,.37)
    feed(g)
    drain(g)
