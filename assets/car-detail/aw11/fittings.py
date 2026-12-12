"""Small ferrous, galvanised and elastomer joints shared across the engine."""
from shapes import *


def bolt(g,key,base,axis,r=5.8,material='zinc',washer='steel',pivot=ENGINE):
    v=unit(axis)
    p=np.asarray(base)
    g.part(key,washer,lathe(p,v,[(r*1.28,-.45),(r*1.36,.1),(r*1.33,1.17),(r*1.14,1.42)],18),pivot)
    g.part(key,material,lathe(p,v,[(r*.94,1.3),(r,1.83),(r,r*.83+1.25),(r*.87,r+1.1)],6),pivot)
    g.part(key,material,cylinder(p+v*r,p+v*(r+1.35),r*.56,12),pivot)


def worm(g,key,p,d,r,normal,width=11.6):
    """Rolled steel band with worm housing and a slotted overlap."""
    p,d=np.asarray(p,float),unit(d)
    n=unit(normal-d*(d@normal))
    side=np.cross(n,d)
    half=width*.5
    add=lambda mat,m:g.part(key,mat,m)
    profile=[(r-.44,-half),(r+.45,-half),(r+.82,-half+.36),(r+.82,half-.33),
             (r+.43,half),(r-.44,half),(r-.44,-half)]
    add('band',lathe(p,d,profile,56))
    # At the back of the screw the free end stands clear of the main hoop.
    def strip(t,a,b,s0,s1):
        tic=n*np.cos(t)+side*np.sin(t)
        return [p+tic*rr+d*ax for rr,ax in [(s0,a),(s1,a),(s1,b),(s0,b)]]
    add('band',loft([strip(t,-half,half,r+.57,r+1.37) for t in np.linspace(-1.51,.21,18)]))
    # Limit the slot run on the smaller bypass and oil-line clips. Each
    # impression must stay on the raised tail rather than beyond its end.
    for k in range(13):
        t=(-12.8-k*2.35)/r
        if t-.43/r < -1.50:break
        add('slot',loft([strip(t+q,-half+2.,half-2.,r+1.23,r+1.46) for q in (-.43/r,.43/r)]))
    pivot=p+n*(r+4.4)
    add('band',framed(box((0,0,0),(13,19,6.1),1.85,2),pivot-n*1.65,d,side))
    add('band',lathe(pivot,side,[(3.7,-10),(4.36,-9.6),(4.53,7.7),(4.1,8.2),(3.1,8.5)],24))
    add('steel',lathe(pivot,side,[(2,6),(2.2,9.7),(4.95,9.95),(4.95,11.1)],22))
    add('zinc',lathe(pivot,side,[(4.4,11),(4.8,11.5),(4.8,15.2),(4.25,15.8)],6))
    add('slot',framed(box((0,0,0),(6,.85,.27)),pivot+side*15.78,n,d))


def coupling(g,key,start,end,r,front,back,bore=0):
    d=np.array(end)-np.array(start)
    length=np.linalg.norm(d)
    d=unit(d)
    profile = [(r-2,0),(r,.5),(r+.18,2.),(r,4),(r,16),(r+.7,19),
                          (r+1,length*.50),(r+.6,length-18),(r,length-15),(r,length-3),
                          (r+.12,length-1.6),(r-.2,length-.44),(r-2,length)]
    if bore:
        profile += [(bore+.6,length),(bore,length-.7),(bore,.85),(bore+.4,0),profile[0]]
    g.part(key,'coupler',lathe(start,d,profile,64))
    for off,normal in [(10.,front),(length-10.,back)]:
        worm(g,key+'Clamp',np.array(start)+d*off,d,r,normal)


def coatings(g):
    g.material('coupler','#343236',.05,.44)
    g.material('slot','#404244',.62,.42)
    g.material('band','#c8c9c7',.90,.32)


def spring(g, key, a,b,r,wire,turns,mat='zinc',phase=0,sides=7,res=15,pivot=ENGINE):
    length=np.linalg.norm(np.subtract(b,a))
    d,e,f=basis(np.subtract(b,a))
    t=np.linspace(0,math.tau*turns,int(turns*res)+1)
    p=a + d[None,:]*(r*np.cos(t+phase))[:,None]+e[None,:]*(r*np.sin(t+phase))[:,None]+f[None,:]*(t*length/t[-1])[:,None]
    g.part(key,mat,pipe(p,trimesh.unitize(np.gradient(p,axis=0)),wire,sides),pivot)
    return p[0],p[-1]


def clip(g,key,center,axis,r,across=Z,mat='band',w=6.):
    """Two ears of the flat spring hose clip."""
    c,d=np.array(center),unit(axis)
    s=unit(across-d*(d@across))
    t=np.cross(d,s)
    g.part(key,mat,lathe(c,d,[(r-.25,-w/2),(r+.88,-w/2),(r+.88,w/2),(r-.25,w/2),(r-.25,-w/2)],26))
    for k in (-1,1):
        a=c+s*(r+2.7)+t*k*2.7
        g.part(key,mat,framed(box((0,0,0),(w-.7,1.,6.4),.25,1),a,d,t-k*.37*s))
