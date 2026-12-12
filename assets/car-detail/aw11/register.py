"""Camera fit of real-car millimetre landmarks to oriented photo coordinates.
Coordinates below are at the documented preview widths, with no crop or warp.
"""
import math
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares


def position(pose):
    theta,phi,roll = pose['theta'],pose['phi'],pose.get('roll',0)
    ct,st,cp,sp,cr,sr = np.cos(theta),np.sin(theta),np.cos(phi),np.sin(phi),np.cos(roll),np.sin(roll)
    outward = np.array([ct*sp,-st*sp,cp])
    right = np.array([st,ct,0])
    up = np.cross(outward,right)
    center = np.array(pose['center'])[[0,2,1]]*[18,-18,18]
    eye = center+pose['distance']*18*outward
    return eye,np.stack([right*cr+up*sr,right*sr-up*cr,-outward])


def project(pose, points, size):
    eye,R = position(pose)
    p = (np.atleast_2d(points)-eye)@R.T
    f = size[1]/(2*np.tan(np.radians(pose['fov'])/2))
    return np.array(size)*.5+(p[:,:2]/p[:,2,None])*f


def unproject(pose,coords,size,z):
    eye,R = position(pose)
    coords = np.atleast_2d(coords)
    f = size[1]/(2*np.tan(np.radians(pose['fov'])/2))
    lines = np.c_[coords-np.array(size)*.5, np.full(len(coords),f)]@R
    return eye+lines*((z-eye[2])/lines[:,2:3])


def solve(initial, pts, size, fov_sd=5., report=False):
    """Fit Euler orbit and roll with an EXIF/companion-view lens prior.
    The target is constrained to the same plane for a repeatable orbit pivot.
    """
    default = np.array([initial[k] for k in ('theta','phi','roll','distance','fov')]+initial['center'])
    fixed = 6 if np.cos(default[1])>.35 else 5+int(abs(np.sin(default[0]))>.7)*2
    def unpack(v):
        w = np.insert(v,fixed,default[fixed])
        return dict(theta=w[0],phi=w[1],roll=w[2],distance=w[3],fov=w[4],center=w[5:].tolist())
    xyz = np.array([a[0] for a in pts.values()])
    ref = np.array([a[1] for a in pts.values()])
    sd = np.array([a[2] if len(a)>2 else 1. for a in pts.values()])
    def residual(v):
        pose = unpack(v)
        xy = project(pose,xyz,size)
        return np.r_[((xy-ref)/sd[:,None]).ravel(),(pose['fov']-default[4])/fov_sd]
    result = least_squares(residual, np.delete(default,fixed),loss='soft_l1',f_scale=3.)
    pose = unpack(result.x)
    if report:
        xy = project(pose,xyz,size)
        for k,r,p in zip(pts,ref,xy):
            print('%14s'%k, 'source',r.round(1),'projected',p.round(1),'error',(p-r).round(1))
        print('median residual',np.median(np.linalg.norm(xy-ref, axis=1)))
        print(json.dumps(pose))
    return pose


def lid(x,y,z,fraction):
    a = math.radians(-78*fraction)
    return (-853+(x+853)*np.cos(a)-(z-861)*np.sin(a),y,
            861+(x+853)*np.sin(a)+(z-861)*np.cos(a))


def installed(number):
    # The same car, from above the rear luggage lid at two elevations.
    high = number == 190
    size = (1918,1278) if high else (1260,708)
    roof = [(-853,500,861),(-853,-500,861),(-1160,536,836),(-1160,-536,836),
            (-848,0,863),(-1355,0,836)]
    key = [(-1093,-336,777),(-1093,-250,747),(-1019,-303,743),(-1019,-213,743),
           (-1019,-123,743),(-945,-168,746),(-1093,-168,746),(-900,26,746),(-900,-370,746)]
    xy = [(376,394),(1708,392),(265,817),(1823,822),(1028,415),(1039,998),
          (1455,664),(1360,690),(1390,645),(1277,646),(1165,646),(1217,565),(1251,691),(976,546),(1474,546)] if high else [
           (213,317),(1063,315),(145,605),(1125,627),(636,335),(646,745),
           (902,495),(840,511),(864,475),(791,475),(721,474),(748,419),(760,512),(602,406),(918,411)]
    weights = [6,6,6,6,5,10,3.,3.,3.,3.,8.,8.,9.,6.,6.]
    pts = dict(zip(['hingeL','hingeR','towerL','towerR','seal','latch','oil','thread','boot1','boot2','boot3',
                    'twin','toyota','frontL','frontR'],zip(roof+key,xy,weights)))
    guess = dict(theta=3.12,phi=.56,roll=0.,distance=109.,fov=24.,center=[-59,48,0])
    return size,pts,guess


if __name__ == '__main__':
    for n in [189,190]:
        s,pts,guess = installed(n)
        p = solve(guess,pts,s,report=True)
        for z,marks in [
            (784,[(418,546),(875,546),(856,914),(343,910)] if n==190 else [(256,420),(530,424),(503,680),(185,673)]),
            (790,[(880,615),(1150,616),(1180,720)] if n==190 else [(535,470),(690,465),(730,537)]),
            (705,[(900,895),(1044,893),(1222,904)] if n==190 else [(540,650),(655,653),(759,656)]),
            (774,[(1664,710),(1617,962),(847,460),(1375,470)] if n==190 else [(1040,539),(1020,681),(520,351),(854,362)])
        ]:
            print(unproject(p,marks,s,z).round(1))
