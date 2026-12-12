"""Engine lid support and body-mounted nylon bush.

Coordinates refer to the open photos 187, 189, 190, and 60/116. The rod
swivels inboard to clear the hinge before engaging a sliding nylon socket.
The hidden stowage clip and intermediate hand movement are reconstructed.
"""
from shapes import *
from register import lid
from fittings import bolt

JOINT='Pivot_Engine_Prop'
SOCKET='Pivot_Engine_Lid'
BASE=np.array([-1088.,-508.,816.])
TIP=np.array([-1045.,-508.,845.])
OPEN=np.array(lid(*TIP,1.))
LENGTH=np.linalg.norm(OPEN-BASE)
PARK_YAW=math.radians(40.)
REST=math.radians(2.)


def _smooth(x,lo,hi):
    a=min(1.,max(0.,(x-lo)/(hi-lo)))
    return a*a*(3.-2.*a)


def motion(t):
    """Elevation and yaw of the rigid stay at a given panel opening.

    Once the rod enters the fork, solve the circle-plane intersection on
    the lid underside. Its point moves along the receiving slot as the
    lid changes angle. The rear solution keeps it aft of the hinge.
    """
    a=math.radians(78.)*t
    h=(235.*math.sin(a)+45.*math.cos(a)-16.)/LENGTH
    angle=math.pi-math.asin(h)-a
    lift=(angle-REST)*_smooth(t,.54,.945)
    lift+=math.radians(3.9)*_smooth(t,.79,.875)*(1.-_smooth(t,.905,.95))
    yaw=PARK_YAW+math.radians(29.)*_smooth(t,.32,.685)-math.radians(69.)*_smooth(t,.759,.943)
    return lift,yaw


def postprocess(doc,binary):
    parent=next(n for n in doc['nodes'] if n['name']==BODY)
    parent['children'].append(len(doc['nodes']))
    center=BASE[[0,2,1]]*[1,1,-1]/18.
    delta=OPEN-BASE
    doc['nodes'].append(dict(name=JOINT,translation=(center-parent['translation']).tolist(),
                    extras=dict(liftRadians=float(np.arctan2(delta[2],delta[0])-REST),
                                lengthMm=float(LENGTH),parkYaw=PARK_YAW,
                                stayAngles=[[round(v,9) for v in motion(t)]
                                            for t in np.linspace(0.,1.,201)])))


def build(g):
    key='MR2_EngineBay_PropRod'
    p=BASE
    d=np.cos(REST)*X+np.sin(REST)*Z
    parked=trimesh.transformations.rotation_matrix(PARK_YAW,Z,p)
    add=lambda mat,m:g.part(key,mat,m.apply_transform(parked),JOINT)
    # The short fixed pin stays inside the eye as the rod swings inboard.
    g.part('MR2_EngineBay_PropRodPin','iron',cylinder(p-16*Y,p+Y*2.1,3.04,18),BODY)
    g.part('MR2_EngineBay_PropRodPin','black',lathe(p,Y,[(3.,-.3),(4.5,.4),
          (4.8,2.4),(4.4,4.2),(3.4,5.6),(1.6,6.2)],20),BODY)
    add('black',tube([p+d*2.7+Y*3.35,p+d*4+Y*3.35,p+d*11+Y*3.35],2.96,14,4))
    a=p+d*6+Y*3.35
    add('black',lathe(a,d,[(3.19,0),(3.25,4),(3.25,LENGTH-37),(3.06,LENGTH-24)],18))
    add('black',lathe(p,d,[(3.,LENGTH-37),(3.1,LENGTH-34),(3.1,LENGTH)],14))
    add('black',tube([p+d*(LENGTH-39)+Y*3.35,p+d*(LENGTH-31)+Y*3.35,
                p+d*(LENGTH-23)+Y*2,p+d*(LENGTH-17),p+d*(LENGTH-12)],3.16,14,3))
    g.material('propSleeve','#8ca3a9',.04,.47)
    add('propSleeve',lathe(p,d,[(3.55,LENGTH-21),(4.5,LENGTH-20),
                                 (4.5,LENGTH-6),(4.2,LENGTH-5),(3.,LENGTH-4)],18))
    # The parked tip rests in a clip hidden below the front seal. Its open
    # side faces the first part of the sideways sweep.
    key='MR2_EngineBay_PropRodClip'
    b=trimesh.transform_points([p+d*(LENGTH-12.5)],parked)[0]
    f=parked[:3,:3]@d
    n=unit(np.cross(Z,f))
    h=np.cross(f,n)
    angles=np.linspace(math.radians(79),math.radians(281),24)
    pad=[b+r*(n*np.cos(angles[:,None])+h*np.sin(angles[:,None]))
         for r in (4.65,6.7)]
    polygon=np.vstack([pad[0],pad[1][::-1]])
    from surround import _sweep
    g.part(key,'black',_sweep([polygon+s*f for s in (-4.2,4.2)],[1,2]),BODY)
    g.part(key,'black',box(b-8.2*n+Z*2,(4.9,4.9,11.),1.8,2),BODY)
    g.part(key,'black',box(b+[10.,-7.,5.8],(20.,8.,5.6),1.85,2),BODY)
    # Retainer on the underside of the lid. The tongue receives the bent tip.
    key='MR2_EngineLid_PropSocket'
    q=TIP
    add=lambda mat,m:g.part(key,mat,m,SOCKET)
    add('ivory',box(q+[-4.,0.,5.35],(36,16,6.15),2.1,2))
    add('ivory',box(q+[11.6,0.,.1],(5,16,7.2),1.8,2))
    for sign in (-1,1):
        add('ivory',box(q+[-5.,6*sign,.1],(30,3.,8.5),1.3,2))
    add('ivory',cylinder(q+X*14+Z*2,q+X*14+Z*8,6.7,18))
    bolt(g,key,q+X*14+Z*2,-Z,3.8,material='zinc',pivot=SOCKET)
