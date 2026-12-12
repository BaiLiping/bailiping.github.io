"""Refit the painted GT3 front clip after openings.py and before the bumper pass."""
from pathlib import Path
import hashlib, runpy, sys
import numpy as np
from scipy.interpolate import RectBivariateSpline, PchipInterpolator
from scipy.spatial import cKDTree, Delaunay
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

shared=runpy.run_path(str(Path(__file__).with_name('openings.py')))
Detail,Openings,recut,unit,smooth,rounded,X,Y,Z,FRONT,BODY=[shared[k] for k in (
    'Detail','Openings','recut','unit','smooth','rounded','X','Y','Z','FRONT','BODY')]
HOOD='GT3_Front_Lid_Lugano_Blue_Q5G'
SHELL='GT3_Body_Shell_Lugano_Blue_Q5G'
LENS='GT3_Headlight_Lens_Headlight_Clear_'
STRIPE='GT3_Weissach_CenterStripe_Weissach_Carbon_'
DUCT='GT3_Hood_Nostril_Black_Duct'

class Model(Openings):
    def __init__(self,path):
        if hashlib.sha256(path.read_bytes()).hexdigest()!='3432f5e203b7ca97d3814b9604d16d70408fec0b0afb8c4e6120884f77d32a77':
            raise ValueError('Expected the pre-shading GT3 export from openings.py')
        Detail.__init__(self,path)
        self.lookup={n['name']:i for i,n in enumerate(self.nodes)}
        self.materials={m['name']:i for i,m in enumerate(self.doc['materials'])}
        self.turbo=False
        self.prefix='GT3_'
        self.scale=np.repeat(18.,3)
        self.side=1
        self.tints=dict(paint='Lugano_Blue_Q5G',black='Aero_Matte_Black',
                        vent='Black_Duct',steel='Wheel_Satin_Black')
    def old(self,key):
        self.part(FRONT,key,key)

def outer(v,f):
    # The longest border is the folded underside. Take the unbroken 508
    # edge loop on the top surface for the new painted perimeter.
    e=f[:,[0,1,1,2,2,0]].reshape(-1,2)
    _,idx,c=np.unique(np.sort(e,axis=1),axis=0,return_counts=True,return_index=True)
    b=e[idx[c==1]]
    _,l=connected_components(coo_matrix((np.ones(len(b)),b.T),shape=(len(v),len(v))),directed=False)
    label,n=np.unique(l[b[:,0]],return_counts=True)
    for k in label[n==508]:
        e=b[l[b[:,0]]==k]
        if v[e[:,0],2].max()<870:continue
        after=dict(e)
        order=[e[0,0]]
        for j in range(len(e)-1):order.append(after[order[-1]])
        assert after[order[-1]]==order[0]
        return v[order]
    raise ValueError('Missing GT3 hood border')

def shift(x,y):
    side=abs(y)
    # Straighter shutline on the fender crest, and a tighter nose radius.
    f=np.exp(-((side-354.)/112.)**2-((x-2060.)/85.)**2)
    lift=np.exp(-((x-1360.)/335.)**2-((side-607.)/125.)**2)*smooth((x-944)/240)
    return 17*f,np.sign(y)*(28*f-18*lift)

# Longitudinal stations across the center strip, shoulder and fender.
# Preserve the cowl, nose badge and front lower valance datums.
skin=RectBivariateSpline(
    [675,780,890,1003,1100,1200,1300,1400,1500,1580,1660,1740,1820,1900,1970,2025,2075,2120,2160],
    [0,130,260,380,480,555,620,690,760,820],[
    [879,880,881,882,882,880,878,871,844,821],
    [873,875,877,879,880,877,868,851,840,818],
    [863,865,869,873,872,867,859,849,836,814],
    [843,845,851,856,857,855,851,842,826,800],
    [830,831,837,845,850,851,848,839,815,784],
    [812,814,820,831,840,844,841,828,802,769],
    [793,795,803,817,830,838,836,819,788,751],
    [771,773,783,801,819,831,831,814,781,741],
    [746,747,758,778,800,816,819,803,779,731],
    [724,725,735,754,777,792,797,794,776,713],
    [699,698,707,721,738,747,753,748,718,664],
    [671,670,674,684,692,694,697,682,655,607],
    [641,639,639,644,646,640,633,611,578,540],
    [608,606,602,602,600,590,570,537,501,455],
    [583,580,573,572,561,546,526,497,465,414],
    [564,559,549,546,534,516,495,462,430,382],
    [541,539,532,522,509,491,467,437,401,344],
    [516,514,510,501,483,464,437,405,373,310],
    [492,491,487,475,455,435,408,379,341,291]],s=3.)
def top(x,y):
    u=abs(y)
    # The outlet mouths turn into shallow longitudinal swages. Each
    # swage fades well before the windshield end of the stripe.
    z=skin.ev(x,u)
    groove=smooth((x-1670)/297)*smooth((2078-x)/106)
    z-=23*groove*smooth((u-110)/20)*smooth((407-u)/53)
    z+=3*smooth((1170-x)/159)*smooth((x-981)/90)*smooth((u-114)/20)*smooth((275-u)/130)
    z-=4.6*smooth((1057-x)/64)*smooth((386-u)/161)
    z+=13.*np.exp(-((x-680)/22)**2-((u-707)/24)**2)
    z-=5.9*np.exp(-((x-801)/115)**2-((u-610)/138)**2)
    z+=5.2*np.exp(-((x-828)/109)**2-((u-701)/72)**2)*smooth((x-711)/57)
    return z
def normal(x,y):
    dx=(top(x+.3,y)-top(x-.3,y))/.6
    dy=(top(x,y+.3)-top(x,y-.3))/.6
    dy*=smooth(abs(y)/48)
    return unit(np.column_stack([-dx,-dy,np.ones_like(dy)]))

def outlet(clearance=0):
    # A softly rounded trapezoid, with evenly spaced samples along the
    # straight edges so the rolled bead follows the panel curvature.
    q=rounded(66-2*clearance,251-2*clearance,11-clearance,8)
    steps=[6 if i%8==7 and i//8 in (0,2) else 28 if i%8==7 else 1 for i in range(len(q))]
    x,y=np.concatenate([np.linspace(a,b,n,endpoint=False) for a,b,n in zip(q,np.roll(q,-1,axis=0),steps)]).T
    return np.c_[2003+x-y*.158,y+244]

def contains(p,B):
    a,b=B.T
    i,j=np.roll(a,1),np.roll(b,1)
    def inside(p):
        x,y=p[:,[0]],p[:,[1]]
        return (((b>y)!=(j>y)) & (x < (i-a)*(y-b)/(j-b+1e-14)+a)).sum(1)%2==1
    return np.concatenate([inside(c) for c in np.array_split(p,1+len(p)//1200)])
def triangulate(B,rings):
    q=np.vstack([B,*rings])
    x,y=np.meshgrid(np.r_[np.arange(685.,1830.,10.),np.arange(1830.,2120.,5.)],
                    np.r_[np.arange(-703.,704.,10.),-128.,-122.,-116.,-110.,110.,116.,122.,128.])
    samples=np.unique(np.c_[x.ravel(),y.ravel()],axis=0)
    def valid(uv):
        mask=contains(uv,B)
        for R in rings:mask&=~contains(uv,R)
        return mask
    samples=samples[valid(samples)&(cKDTree(q).query(samples)[0]>4.2)]
    # Keep every constrained edge in the triangulation. Clear a diameter
    # circle around each boundary segment before seeding the interior.
    edges=[]
    start=0
    for ring in [B,*rings]:
        i=start+np.arange(len(ring))
        edges.append(np.c_[i,np.roll(i,-1)])
        start+=len(ring)
    E=np.vstack(edges)
    L,H=q[E].transpose(1,0,2)
    tree=cKDTree(samples)
    mid=(L+H)*.5
    ok=np.ones(len(samples),bool)
    for k in tree.query_ball_point(mid,np.linalg.norm(L-mid,axis=1)+.01):ok[k]=False
    q=np.vstack([q,samples[ok]])
    f=Delaunay(q).simplices
    f=f[valid(q[f].mean(1))]
    a=f[:,[0,1,1,2,2,0]].reshape(-1,2)
    U,c=np.unique(np.sort(a,axis=1),axis=0,return_counts=True)
    error=set(map(tuple,U[c==1]))^set(map(tuple,np.sort(E,axis=1)))
    assert not error
    return q,f

def panel(v,dz=0.):
    return np.c_[v,top(*v.T)+dz]

def hood(d):
    v,a=d.geometry(HOOD)
    edge=outer(v,a.faces)
    x,y,z=edge.T
    dx,dy=shift(x,y)
    B=np.c_[x+dx,y+dy]
    R=outlet()
    holes=[R,R*[1,-1]]
    q,f=triangulate(B,holes)
    normals=normal(*q.T)
    d.old(HOOD)
    d.mesh('paint',panel(q),f,normals)
    # The outer edge rolls down onto a separate black inner panel. The
    # edge trim shares all 508 stations of the painted outer perimeter.
    tangent=unit(np.roll(B,-1,axis=0)-np.roll(B,1,axis=0))
    outerN=tangent[:,[1,0]]*[1,-1]
    d.loft('paint',[panel(B+outerN*dr,dz) for dr,dz in [
        (-.6,-10.),(.4,-3.),(.43,-1.),(.2,-.25),(0.,0.)]])
    d.old('GT3_Front_Lid_Inner')
    d.mesh('black',panel(q,-10.),f[:,::-1],-normals)
    d.old(DUCT)
    d.loft('vent',[panel(B+outerN*dr,dz) for dr,dz in [
        (6.,-5.),(3.9,-1.8),(2.7,.1),(.2,.1),(-1.,-2.8)]])
    # Both outlets have an opening in the painted skin and the inner
    # liner. A very small radius turns into the recessed black sidewall.
    for sign in (-1,1):
        p=np.array([1.,sign])
        d.old('GT3_GT3_Hood_Outlet_Liner_'+str(sign)+'_Aero_Matte_Black')
        rings=[panel(outlet(dr)*p,dz) for dr,dz in [
             (-1.,-1.),(0.,-.12),(.6,-.2),(1.6,-1.3),(2.6,-5.1),(3.,-17.5),(5.5,-21.)]]
        d.loft('black',rings if sign==1 else rings[::-1])
    # The stock carbon stripe follows the newly raised center section.
    # Preserve the stripe material and the original rounded terminus.
    def lay(v,f,N):
        x,y,z=v.T
        y*=1.-.085*smooth((1190-x)/175)
        # Match the upper and lower surfaces by their nearest projected
        # counterpart instead of relying on the old sunken crown.
        grouped,ix=np.unique(np.round(v[:,:2],1),axis=0,return_inverse=True)
        high=np.full(len(grouped),-np.inf)
        np.maximum.at(high,ix,z)
        T=normal(x,y)
        z[:]=top(x,y)+1.2+np.clip(z-high[ix],-2,0)
        w=smooth((abs(N[:,2])-.15)/.57)[:,None]
        N=unit((1-w)*N+w*T*np.sign(N[:,2:]))
        return v,f,N
    recut(d,STRIPE,lay,True)
    # Transfer the honeycomb to the floor of each new mouth. The
    # original seven-millimeter depth and hexagonal walls are retained.
    def mesh(v,f,N):
        x,y,z=v.T
        s=np.sign(y)
        side=abs(y)
        zmax=np.full(len(v),-np.inf)
        _,ix=np.unique(np.round(v[:,:2],2),axis=0,return_inverse=True)
        np.maximum.at(zmax,ix,z)
        off=z-zmax[ix]
        x0=x-2004+(side-235)*.225
        y[:]=s*(244+(side-235)*1.018)
        x[:]=2003+x0*.89-(abs(y)-244)*.158
        z[:]=top(x,y)-14.5+off
        return v,f,N
    recut(d,'GT3_Hood_Nostril_Wheel_Satin_Blac',mesh,True)
    for k in d.lookup:
        if k.startswith('GT3_Porsche_Nose_Crest_'):
            recut(d,k,lambda v,f:(v+[0,0,2.4],f))
    # Offset the embossed pockets under the new shell without changing
    # the side walls of the stamped ribs.
    def raise_ribs(v,f):
        v+=[681,0,902]
        x,y,z=v.T
        a=abs(y)
        old=PchipInterpolator([1100,1200,1300,1400,1500,1600,1700,1750],
                              [806,777,752,728,703,678,652,640])(x)
        old+=smooth((a-150)/230)*np.interp(x,[1100,1300,1500,1700],[10,14,18,11])
        z[:]=top(x,y)+np.clip(z-old,-25,-12)
        return v-[681,0,902],f
    recut(d,'GT3_Front_Lid_Ribs',raise_ribs)
    return edge

def lamps(d,edge):
    # Refit the entire lens, DRL and projector as a single lamp. The
    # surrounding opening expands by the same amount at the gasket.
    def move(v,N,w):
        x,y,z=v.T
        y+=w*np.sign(y)*(4.2+.051*(abs(y)-696))
        x+=w*5.2
        z+=w*(5.2+.016*(z-670))
        N[:,1]/=1+.051*w
        N[:,2]/=1+.016*w
        return v,unit(N)
    q,_=d.geometry(LENS)
    lens=cKDTree(q)
    def lamp(v,f,N):
        v,N=move(v,N,1.)
        return v,f,N
    for k in d.lookup:
        if k.startswith('GT3_Headlight_'):recut(d,k,lamp,True)
    tree=cKDTree(edge)
    def fair(v,f,N):
        # The old brow included two overlapping skins. Keep the rolled
        # inner edge, recess the redundant flange under the outer panel.
        i,j,k=f.T
        _,labels=connected_components(coo_matrix((np.ones(len(i)*3),
            (np.r_[i,j,k],np.r_[j,k,i])),shape=(len(v),len(v))),directed=False)
        seals=[]
        for part in np.where(np.bincount(labels)==3204)[0]:
            group=labels==part
            if v[group,0].mean()>600:seals.append(part)
        assert len(seals)==2
        q=np.where(np.isin(labels,seals))[0]
        x,y,z=v[q].T
        r=np.sqrt((x-1228.5)**2+(z-342)**2)
        w=smooth((x-992)/138)*smooth((1506-x)/129)
        v[q,1]-=np.sign(y)*w*(.8+30*smooth((r-366)/22))

        # Keep the bumper and the arch behind the axle out of this pass.
        i=np.where((v[:,0]>655)&(v[:,0]<2240)&(v[:,2]>427)&(v[:,2]<904))[0]
        u=v[i].copy()
        n=N[i].copy()
        x,y,z=u.T
        dx,dy=shift(x,y)
        dist,near=tree.query(u)
        head=lens.query(u)[0]
        near_edge=smooth((136-dist)/108)
        top_mask=smooth((z-495)/22)*smooth((902-z)/25)
        nose=smooth((x-1985)/51)*smooth((z-495)/6)*smooth((34-dist)/16)
        w=np.maximum(nose,top_mask*near_edge*smooth((head-7)/40))
        w*=smooth((x-888)/180)
        # Extend the plan displacement to the entire local return. A
        # rapid falloff in front of the gap folds the narrow nose triangles.
        blend=smooth((x-1870)/114)
        planar=w*(1-blend)+blend*smooth((z-427)/61)
        x+=dx*planar
        y+=dy*planar
        new=top(x,y)
        # Match the edge to its new height while retaining the depth of
        # the narrow sheet return immediately below it.
        old=edge[near]
        dx0,dy0=shift(*old[:,:2].T)
        dh=top(old[:,0]+dx0,old[:,1]+dy0)-old[:,2]
        diff=new-z
        cap=np.clip(dh,-12,12)
        delta=cap+np.clip(diff-cap,-3,3)
        w*=smooth((32-abs(diff))/16)
        z+=w*delta+nose*(diff-w*delta)*smooth((n[:,2]-.1)/.5)
        T=normal(x,y)
        blend=(w*smooth((n[:,2]-.1)/.45))[:,None]
        n=unit(n*(1-blend)+T*blend)
        u,n=move(u,n,smooth((82-head)/63)*smooth((z-495)/28))
        v[i]=u
        N[i]=n
        # Fair the shoulders near both wheel brows. Sample the neighboring
        # normals on the same painted skin and keep the stamped edges.
        main=np.argmax(np.bincount(labels))
        q=np.where((labels==main)&(v[:,0]>929)&(v[:,0]<1650)&(abs(v[:,1])>680)&(v[:,2]>575))[0]
        tree2=cKDTree(v[q])
        dist,idx=tree2.query(v[q],k=80)
        W=np.exp(-(dist/30.)**2)
        W*=smooth((np.sum(N[q][idx]*N[q][:,None],axis=-1)-.63)/.27)
        avg=unit(np.sum(N[q][idx]*W[:,:,None],axis=1))
        x,y,z=v[q].T
        mask=smooth((x-1014)/84)*smooth((1627-x)/112)*smooth((abs(y)-728)/62)*smooth((z-602)/80)
        N[q]=unit(N[q]+(avg-N[q])*mask[:,None])
        # Blend the two old stamped depressions below the outlets back
        # into the continuous bumper crown ahead of the hood seam.
        front=(labels==main)&(v[:,0]>1970)&(v[:,0]<2220)&(v[:,2]>425)&(abs(v[:,1])<576)
        q=np.where(front)[0]
        x,y,z=v[q].T
        u=abs(y)
        zz=top(x,y)-np.maximum(x-2160,0.)*.65
        target=normal(np.minimum(x,2159.3),y)
        w=smooth((x-1970)/88)*smooth((2212-x)/91)*smooth((u-124)/120)*smooth((570-u)/146)
        w*=smooth((z-427)/36)*smooth((N[q,2]-.12)/.51)
        v[q,2]+=w*(zz-z)
        # Extend the smooth normal field up to the folded seam, including
        # tiny slivers where its longitudinal returns meet at the corners.
        extra=smooth((x-1970)/88)*smooth((2210-x)/45)*smooth((u-124)/120)*smooth((570-u)/146)
        extra*=smooth((z-427)/36)*smooth((N[q,2]+.16)/.5)
        N[q]=unit(N[q]+(target-N[q])*extra[:,None])
        return v,f,N
    recut(d,SHELL,fair,True)

def build(src,dst):
    if src.resolve()==dst.resolve():raise ValueError('Specify a separate output file.')
    d=Model(src)
    edge=hood(d)
    lamps(d,edge)
    d.write(dst)
    print(dst,hashlib.sha256(dst.read_bytes()).hexdigest())

if __name__=='__main__':build(*map(Path,sys.argv[1:]))
