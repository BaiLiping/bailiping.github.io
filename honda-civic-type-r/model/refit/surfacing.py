"""Fair the joined panel surfaces in the closed pose, in world millimeters."""
import numpy as np
from scipy.spatial import cKDTree
from sides import unit, step, warp


def barrel(v):
    # Slight transverse crown from the lower door fold to the beltline.
    # Fade into the fenders and carry both sides of each gap together.
    x, y, z = v.T
    envelope = step(x, -1000, -485) * step(x, 897, 470) * step(abs(z), 780, 844)
    arch = step(y, 340, 609) * step(y, 877, 609)
    return np.c_[x, y, z + 7.5*envelope*arch*np.sign(z)]


def arc(p, x0, y0, rear):
    # Constrain the broad face of the flare to a family of concentric
    # profiles. Stay off the rolled hem, the return and the bumper joint.
    x, y, z = p.v.T
    s = np.sign(z)
    dx, dy = x-x0, y-y0
    r = np.hypot(dx, dy)
    angle = np.degrees(np.arctan2(dy, dx))
    radial = np.c_[dx, dy] / np.maximum(r, 1.)[:, None]
    outward = p.n[:, 2]*s
    band = step(r, 368, 386)*step(r, 487, 439)*step(outward, .60, .85)
    if rear:
        band *= step(angle, 16, 49)*step(angle, 160, 122)
        slope = np.interp(r, [370, 409, 421, 446, 479], [-.02, .014, .19, .60, .31])
    else:
        band *= step(angle, 21, 49)*step(angle, 162, 132)
        slope = np.interp(r, [370, 411, 425, 446, 475], [.04, .055, .18, .49, .67])
    guide = unit(np.c_[radial*slope[:,None], s])
    p.n = unit(p.n + (guide-p.n)*(.71*band[:,None]))


def fair(p, mask, radius, sigma, count=144):
    # Reduce ripples in the reflected softboxes. Limit by angular distance
    # and signed distance to the tangent plane so nearby returns stay crisp.
    idx = np.flatnonzero(mask > .005)
    tree = cKDTree(p.v)
    n = p.n.copy()
    for i in np.array_split(idx, len(idx)//1500+1):
        if not len(i):
            continue
        d, j = tree.query(p.v[i], k=min(count, len(p.v)))
        angle = np.sum((n[i,None]-n[j])**2, axis=2)
        depth = np.einsum('ijk,ik->ij', p.v[j]-p.v[i,None], n[i])
        weight = np.exp(-.5*((d/radius)**2 + (depth/(.23*radius))**2 + angle/sigma**2))
        avg = unit(np.einsum('ij,ijk->ik', weight, n[j]))
        p.n[i] = unit(n[i] + (avg-n[i])*mask[i,None])


def guide(p, dx, dy, weight):
    # Blend in the tangent of a smooth styling section on broad side faces.
    # Leave cut edges and wheelhouse returns on their geometric normals.
    s = np.sign(p.v[:, 2])
    t = np.sqrt(np.maximum(.001, 1-dx**2-dy**2))
    n = unit(np.c_[dx, dy, s*t])
    p.n = unit(p.n + (n-p.n)*weight[:,None])


def section(p):
    x, y, z = p.v.T
    _, ny, nz = p.n.T
    side = nz*np.sign(z)
    name = p.name.removeprefix('Civic_')
    if name in ('Door_Shell_RL','Door_Shell_RR'):
        # Keep a single shoulder direction on the two sides of the rear handle.
        # The lower scallop dies away before it meets the wheel opening.
        r = np.hypot(x+1348, y-320)
        crown = step(y, 465, 870)
        folded = step(ny, .35, .50)
        dx = -.004 + .013*crown + .025*folded
        dy = .00081*(y-604)+.02*step(-x,530,870)+folded*(.36+.041*step(-x,530,870))
        m = step(r,458,534)*step(-x,315,565)*step(-x,1200,1025)
        m *= step(y,432-.10*x,493-.10*x)*step(y,1020,970)*step(side,.6,.77)
        guide(p,dx,dy,.94*m)
    elif name.startswith('Body_Shell_FrontFender_'):
        # Turn the reflection over the top of the flare without a flat
        # spot at either end of the fender.
        r = np.hypot(x-1351,y-320)
        arc = step(r,411,469)
        dx = .025+.35*step(x,1270,1740)-.125*step(x,1200,895)
        dy = .04+.59*step(y,597-.06*(x-1400),835-.10*(x-1400))
        w = step(r,395,428)*step(x,889,947)*step(y,902,826)*step(x,1790,1670)
        guide(p, dx*arc, .045+(dy-.045)*arc, .95*w*step(side,.28,.61))
    elif name.startswith('Body_Shell_RearQuarter_') or name=='Fuel_Flap':
        r = np.hypot(x+1348,y-320)
        dx = -.04-.18*step(-x,1500,1760)+.07*step(x,-1395,-1110)
        dy = .02+.26*step(y,646,885)+.32*step(ny,.35,.55)
        w = step(r,440,493)*step(-x,1020,1166)*step(y,975,893)*step(side,.52,.76)
        guide(p, dx, dy, .86*w)
    elif name=='Rear_Bumper':
        # The broad bumper shoulder under the lamps follows a swept
        # section that tightens towards the rear vent frames.
        dx = -.09-.59*step(-x,1700,2055)
        dy = .003+.22*step(y,545,820)+.115*step(-x,1710,2010)*step(y,594,759)
        w = step(side,.27,.54)*step(y,366,423)*step(-x,2120,1990)
        w *= step(-x,1605,1700)*step(ny,.86,.63)*step(ny,-.61,-.23)
        guide(p, dx, dy, .96*w)
    elif name=='Front_Bumper_Cover':
        dx = .035+.39*step(x,1620,2000)
        dy = -.065+.38*step(y,456-.24*(x-1710),673-.24*(x-1710))
        m = step(x,1580,1720)*step(x,1968,1860)*step(side,.52,.82)*step(y,328,425)
        guide(p,dx,dy,.94*m*step(ny,.75,.50))


def apply(parts):
    for p in parts:
        name = p.name.removeprefix('Civic_')
        if name.startswith('Body_Shell_Inner_Apron_'):
            # Formerly visible below the black liner at the very top of
            # the wheel opening. Lift its bottom edge above the arch.
            def clear(v):
                x, y, z = v.T
                return np.c_[x, y+57*step(y, 776, 651)*step(x, 1030, 1260)*step(x, 1680, 1450), z]
            warp(p, clear)
        if name.startswith(('Door_', 'Body_Shell_Door_', 'Body_Shell_BPillar_', 'Body_Shell_Sill_')):
            warp(p, barrel)
        if 'Blue_B637P' not in p.mat:
            continue
        x, y, z = p.v.T
        facing = step(np.sign(z)*p.n[:, 2], .4, .78)
        if name.startswith('Body_Shell_FrontFender_'):
            fair(p, .93*facing, 49., .35)
            arc(p, 1351, 320, False)
        if name.startswith('Body_Shell_RearQuarter_'):
            fair(p, .9*facing*step(y, 1130, 970), 38., .27)
            arc(p, -1348, 320, True)
        if name in ('Door_Shell_RL', 'Door_Shell_RR'):
            fair(p, .87*facing*step(-x, 475, 695)*step(y, 872, 775), 50., .25)
        if name == 'Rear_Bumper':
            band = step(abs(z), 682, 829)*step(np.sign(z)*p.n[:,2], .37, .82)
            fair(p, .95*band, 41., .55, 206)
            fair(p, .94*band, 41., .55, 206)
        if name.startswith('Front_Bumper_Cover'):
            fair(p, .9*facing*step(y, 339, 538), 32., .37)
        if name in ('Hatch_Panel', 'Hatch_Side_Frame_L', 'Hatch_Side_Frame_R', 'Roof_Spoiler'):
            fair(p, .77*np.ones(len(p.v)), 32., .25)
        section(p)
