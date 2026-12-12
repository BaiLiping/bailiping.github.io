"""Vinyl loom tape, split conduit, locking tabs, individual cores and seals."""
from shapes import *
from fittings import bolt,coatings

H='MR2_Eng_Harness_'


def materials(g):
    coatings(g)
    for k,color,m,r in [
       ('loomTape','#26262b',.05,.34),('loomBacking','#303034',.04,.46),
       ('terminal','#35363b',.09,.45),('corrugated','#2a2a2e',.04,.44),
       ('clipNylon','#d6cdb1',.02,.52),('looseClip','#343136',.07,.38),
       ('plugSky','#6b9aa6',.08,.44),('wireRed','#ab2a20',.02,.43),
       ('wireGreen','#258165',.03,.44),('wireIvory','#dad3bd',.03,.44),
       ('wireBlue','#286386',.04,.39),('wireOchre','#d5a25e',.04,.44),
       ('harnessMark','#ead87f',.02,.51)]:
        g.material(k,color,m,r)


def conduit(g,key,path,r,pitch=0.,tape=0.,n=13,mat=None):
    """The stations are cut on planes normal to the centre line. The taped
    bundle has a spiral overlapping edge. Corrugated sections have flat crests.
    """
    from scipy.interpolate import CubicSpline
    estimated=np.linalg.norm(np.diff(path,axis=0),axis=1).sum()
    if not pitch and not tape:
        return g.part(key,mat or 'rubber',tube(path,r,n,5))
    count=max(1,int(estimated/(pitch or tape)+.5))
    p,t,u=sample_path(path,9)
    curve=CubicSpline(u,p,bc_type='natural')
    if pitch:
        d=estimated/count
        s=(np.arange(count)[:,None]+np.array([.0,.22,.35,.83])) .ravel()*d
        s=np.r_[s,estimated]
        radii=r*np.r_[np.tile([.905,.905,1.,1.],count),.905]
        tangents=trimesh.unitize(curve(s,1))
        return g.part(key,mat or 'corrugated',pipe(curve(s),tangents,radii,n))
    # A nearly cylindrical support, slightly broader at the overlaps.
    s=np.linspace(0,estimated,max(8,3*count+1))
    pt=curve(s)
    tangents=trimesh.unitize(curve(s,1))
    radii=r*(1.+.017*np.sin(1.7*s/tape)+.011*np.sin(.39*s/tape))
    outer=g.part(key,mat or 'loomTape',pipe(pt,tangents,radii,n))
    # A fine, tapering lap line winds along the outside of the tape.
    s=np.linspace(.03*estimated,.97*estimated,max(9,int(count*12)))
    t=trimesh.unitize(curve(s,1))
    u,v=frames(t)
    winding=s[:,None]*(math.tau*count/estimated)
    direction=u*np.cos(winding)+v*np.sin(winding)
    edge=curve(s)+direction*(r*(.989+.017*np.sin(1.7*s[:,None]/tape)+.011*np.sin(.39*s[:,None]/tape)))
    g.part(key,mat or 'loomBacking',pipe(edge,trimesh.unitize(np.gradient(edge,axis=0)),min(.33,r*.048),5))
    return outer


def boot(g,key,p,d,r,mat='loomTape',height=12):
    g.part(key,mat,lathe(p,d,[(.99*r,-1),(1.05*r,0),(1.08*r,.8),(1.05*r,2.4),
                               (1.05*r,height-1),(1.01*r,height)],16))


def tie(g,key,p,d,r,face,mat='looseClip',width=4.8):
    p,d=np.array(p),unit(d)
    f=unit(face-d*(face@d))
    right=np.cross(d,f)
    g.part(key,mat,lathe(p,d,[(r-.24,-width/2),(r+.68,-width/2),(r+.68,width/2),
                             (r-.24,width/2),(r-.24,-width/2)],20))
    g.part(key,mat,framed(box((0,0,0),(6.1,width+1,3.8),.9,1),p+f*(r+1.6),right,d))
    g.part(key,mat,framed(box((0,0,0),(4.5,width,.9),.3,1),p+f*(r+2.7)+right*4.1,right+f*.42,d))


def plug(g,key,p,d,up,w=21,h=16,length=23,mat='terminal',seal='black',latch=True):
    """Connector nose at p, wire end at p + length*d."""
    p,d=np.array(p,dtype=float),unit(d)
    u=unit(up-d*(up@d))
    s=np.cross(u,d)
    def brick(m,x,y,z,dim,r):
        g.part(key,m,framed(box((0,0,0),dim,r,2 if r>2 else 1),p+s*x+u*y+d*z,s,u))
    brick(mat,0,0,length*.48,(w,h,length*.96),min(2.6,.2*h))
    brick(mat,0,0,1.2,(w+2.2,h+2.2,3.8),1.5)
    brick(seal,0,0,length*.963,(w-2,h-2,length*.15),1.35)
    if latch:
        brick(mat,0,h*.5,length*.77,(w*.41,4.2,length*.20),.95)
        brick(mat,0,h*.5+2.9,length*.48,(w*.41,2.,length*.76),.75)
        brick(seal,0,h*.5+3.99,length*.25,(w*.26,.4,length*.11),.15)
    for k in (-1,1):
        brick(mat,k*w*.49,0,length*.52,(1.8,h*.29,length*.60),.6)
    return p+d*length


def cores(g,key,points,across,colors=('wireRed','wireIvory','wireGreen'),spacing=3.45,r=1.36):
    """Short insulated tails at the end of the taped loom. Supply points from
    the weather seal outward. Conductors converge inside the wrap."""
    p=np.asarray(points)
    d=unit(p[1]-p[0])
    s=unit(across-(d@across)*d)
    e=np.cross(s,d)
    w=np.linspace(0,1,len(p))
    for k,color in enumerate(colors):
        j=k-(len(colors)-1)*.5
        a=p+(j*spacing*(1.-.69*w**2))[:,None]*s+(.96*np.sin(k*2.7)*np.sin(w*math.pi))[:,None]*e
        a[0]-=d*1.35
        g.part(key,color,tube(a,r,8,4))
        g.part(key,'rubber',lathe(a[0],unit(a[1]-a[0]),[(r+1.,-.7),(r+1.,2.7),(r+.35,3.8)],10))


def lug(g,key,base,normal,along,r=7.6):
    p,d=np.asarray(base),unit(normal)
    axis=unit(along-along.dot(d)*d)
    g.part(key,'zinc',lathe(p,d,[(r,-.4),(r+2,.2),(r+2,2),(r+1,2.3)],18))
    g.part(key,'zinc',framed(box((0,0,0),(r*1.2,18,3.),.75,1),p+axis*11+d*1.8,np.cross(axis,d),axis))
    g.part(key,'zinc',lathe(p+axis*14+d*3,axis,[(3,0),(4,2),(4,10),(5,11)],16))
    bolt(g,key,p+d*2,d,r=r*.8,material='steel',washer='iron')
    return p+axis*24+d*3
