"""Form a continuous GS-R rear valance with a distinct license-plate recess.

Run after integra.py and before the contact bake. Dimensions in millimetres.
"""
from pathlib import Path
import runpy
import sys
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.sparse import coo_matrix,diags
from scipy.interpolate import RectBivariateSpline,LinearNDInterpolator
base=runpy.run_path(str(Path(__file__).with_name('openings.py')))
Openings,unit,X,Y,Z=(base[k] for k in ('Openings','unit','X','Y','Z'))


def ease(x,lo,hi):
    a=np.clip((x-lo)/(hi-lo),0,1)
    return a*a*(3-2*a)


# Sweep the crown through both sides. The plate sits on a flat land below
# the embossed lettering. Use a single recess with radiused upper corners.
curve=CubicSpline([374,395,428,483,538,563,588,612,634,659,682,699],
                  [2121,2138,2143,2146,2148,2152,2160,2165,2165,2160,2143,2116])
def panel(y,z):
    width=abs(z)
    fall=.000014*width**2+.000000000363*width**4
    wall=curve(y)-fall*(1+.69*ease(y,596,704))
    r=np.hypot(np.maximum(0,width-155),np.maximum(0,y-471))
    return wall+(2088+(y-423)*.033-wall)*(1-ease(r,42,99))


# Sweep from the flat plate land into the corner caps by azimuth. Shared
# samples on different meshes use the same section and the same derivatives.
radii=RectBivariateSpline(
    [340,392,470,522,565,595,616,640,666,697,720],
    [30,36,42,48,54,60,64,69],
    [[633,686,742,790,844,872,875,868],
     [672,717,766,810,852,879,880,868],
     [676,721,770,814,856,885,885,872],
     [678,724,774,821,864,893,894,875],
     [685,736,788,835,879,905,905,883],
     [696,749,799,844,885,910,907,884],
     [700,751,800,841,880,905,904,880],
     [697,747,794,831,863,888,889,875],
     [682,730,774,804,832,855,862,865],
     [644,682,720,755,792,819,831,855],
     [612,652,690,732,770,798,822,846]])

def mantle(y,angle):
    t=np.deg2rad(angle)
    radius=radii.ev(y,angle)
    # Intersect the ray with the central analytic face.
    dist=radius
    for _ in range(7):
        z=dist*np.sin(t)
        err=1550+dist*np.cos(t)-panel(y,z)
        grad=np.cos(t)+np.sin(t)*(panel(y,z-.5)-panel(y,z+.5))
        dist=dist-err/np.maximum(np.abs(grad),.5)
    return radius+(np.clip(dist,300,1200)-radius)*(1-ease(np.abs(angle),28,44))


def surface(d,i):
    p,f,n,uv,m=d.get(i)
    x,y,z=p.T
    r=np.hypot(z,x-1550)
    a=np.rad2deg(np.arctan2(np.abs(z),x-1550))
    c,s=(x-1550)/r,z/r
    weight=ease(y,369,402)*(1-ease(y,661,700))*(1-ease(a,55.8,63.4))
    x0,z0=x.copy(),z.copy()
    target=mantle(y,a)
    delta=weight*(target-r)
    x+=c*delta
    z+=s*delta
    central=1-ease(a,31,43)
    x+=central*(x0+weight*(panel(y,z0)-x0)-x)
    z+=central*(z0-z)
    slope=mantle(y+.5,a)-mantle(y-.5,a)
    phi=np.sign(z)*(mantle(y,a+.03)-mantle(y,np.abs(a-.03)))/np.deg2rad(.06)/target
    analytic=unit(np.c_[c+phi*s,-slope,s-phi*c])
    central=central[:,None]
    norm=unit(np.c_[np.ones(len(p)),(panel(y-.5,z)-panel(y+.5,z)),(panel(y,z-.5)-panel(y,z+.5))])
    analytic=unit(analytic*(1-central)+central*norm)
    # At the outer cut lines retain the original normal. Average the normal
    # only along the transition into the existing lamp and lower return.
    edges=np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]).astype(int)
    a,b=edges.T
    g=coo_matrix((np.ones(len(a)),(a,b)),shape=(len(p),len(p))).tocsr()
    g=g+g.T
    g=diags(1/np.maximum(np.asarray(g.sum(1)).ravel(),1))@g
    tri=p[f]
    area=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    normal=np.zeros_like(n)
    for k in range(3):np.add.at(normal,f[:,k],area)
    normal=unit(normal)
    normal*=np.where(np.sum(normal*n,axis=1)<0,-1.,1.)[:,None]
    mix=weight[:,None]
    normal=unit((1-mix)*normal+mix*analytic)
    region=(ease(y,364,402)*(1-ease(y,656,704))*(1-ease(x,2100,2145)))[:,None]
    for _ in range(12):
        normal=unit(normal+.78*region*(g@normal-normal))
    blend=np.maximum(mix,region)
    normal=unit((1-blend)*n+blend*normal)
    normal=unit((1-central*mix)*normal+central*mix*analytic)
    name=d.nodes[i]['name']
    if name.endswith('corner'):
        name+=' L' if z.mean()>0 else ' R'
        d.nodes[i]['name']=name
        d.doc['meshes'][d.nodes[i]['mesh']]['name']=name
    d.renew(i,name)
    d.mesh('bumper',p,f,normal,uv)
    if name=='Rear bumper cover':
        # Re-project the foil onto the new shoulder with its own UVs intact.
        j=next(j for j,node in enumerate(d.nodes) if node['name']=='Right rear DOHC VTEC plaque')
        v,faces,_,tex,material=d.get(j)
        region=(p[:,2]<-412)&(p[:,1]>598)&(p[:,1]<683)
        sample=LinearNDInterpolator(p[region,1:],np.c_[p[region,0],normal[region]])(v[:,1:])
        assert np.isfinite(sample).all()
        v[:,0]=sample[:,0]+.97
        d.renew(j,d.nodes[j]['name'])
        d.mats['foil']=material
        d.mesh('foil',v,faces,unit(sample[:,1:]),tex)

def rebuild(d):
    from copy import deepcopy
    mat=deepcopy(d.doc['materials'][5])
    mat['name']='Rear bumper · NH-592P clear coat'
    mat['pbrMetallicRoughness']['roughnessFactor']=.305
    mat['extensions']['KHR_materials_clearcoat']['clearcoatRoughnessFactor']=.169
    d.mats['bumper']=len(d.doc['materials'])
    d.doc['materials'].append(mat)
    for i,node in enumerate(d.nodes):
        if node['name'] in ('Rear bumper cover','Rear bumper corner'):surface(d,i)
    # Return the two edges of the recess behind the plate holder.
    d.part('Body','Rear plate · backing and lamps')
    d.box('tube',[2099,441,0],[20,132,309],8)
    for s in [-1,1]:
        d.box('shadow',[2117,535,87*s],[25,9,58],4)
        d.box('alloy',[2116,530,87*s],[18,3.8,45],1.7)
    d.part('Body','Rear silencer · shell and rolled seams')
    center=np.array([1857,299,-419])
    def oval(r):
        t=np.arange(48)*np.pi/24
        return r*(90*np.cos(t)[:,None]*Y+138*np.sin(t)[:,None]*Z)
    d.loft('darksteel',[center+a*X+oval(r) for a,r in [(-143,.12),(-143,.85),(-141,.97),
            (-133,1),(125,1),(133,.97),(135,.84),(135,.1)]])
    for a in [-134,126]:
        d.loft('steel',[center+(a+j)*X+oval(r) for j,r in [(-4,.98),(-3,1.016),(0,1.028),(3,1.016),(4,.98)]])
    # Optical covers retain their existing red prism texture and clear flutes.
    for mat in d.doc['materials']:
        if mat['name'] not in ('Wraparound rear lens','Red combination reflector','Ruby prism facets','Clear prism facets','Red chamber bead'):continue
        pbr=mat['pbrMetallicRoughness']
        pbr.update(roughnessFactor=.215,metallicFactor=.055)
        mat['emissiveTexture']=pbr['baseColorTexture'].copy()
        mat['emissiveFactor']=[.18,.18,.18]
        if 'normalTexture' in mat:mat['normalTexture']['scale']=.53



if __name__=='__main__':
    d=Openings(Path(sys.argv[1]))
    rebuild(d)
    d.write(Path(sys.argv[2]))
