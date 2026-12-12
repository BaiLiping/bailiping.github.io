"""Fair the FK8 side pressings and fit the greenhouse to the calibrated studio views.

All profile measurements are full-size mm. X points forward, Y up, Z right.
"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree


def step(x, a, b):
    t = np.clip((x-a)/(b-a), 0., 1.)
    return t*t*(3.-2.*t)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def warp(p, mapping):
    """Transport split and rolled-edge normals with the local inverse transpose."""
    v = p.v
    h = .06*np.eye(3)
    J = np.stack([(mapping(v+d)-mapping(v-d))/.12 for d in h], axis=1)
    p.n = unit(np.linalg.solve(J, p.n[..., None])[..., 0])
    p.v = mapping(v)


def mirror(v):
    # The driver housing is turned farther out in 00, 09 and 27. Pivot both
    # housings near the stalk. Rotate each reflector as one flat glass pane.
    x, y, z = v.T
    w = abs(z)
    angle = np.deg2rad(np.where(z < 0, 9.5, 1.))
    c, s = np.cos(angle), np.sin(angle)
    arm = step(w, 793, 816)
    dx = (c-1)*(x-602) + s*(w-816)
    dw = (c-1)*(w-816) - s*(x-602)
    # Softer crown at the inboard tip and a broader rolled underside on the
    # outer half. Carry the turn repeater, its light guide and bezel together.
    cap = step(y, 1031, 1066)*step(w, 863, 813)
    bottom = step(y, 991, 931)*step(w, 864, 978)
    dy = -9*cap - 8*bottom - 2*step(w, 830, 970)
    return v + arm[:, None]*np.c_[dx, dy, np.sign(z)*dw]


def crown(v):
    x, y, z = v.T
    # Lift the bow, not the hatch shut line. Keep the glass, frit, rails and
    # antenna foot on the same continuous field where they touch the roof.
    dy = 4.7*step(x, -1208, -820)*step(x, 710, 275)*step(y, 1160, 1340)
    # Tuck in the forward edge of the greenhouse below the roof rail.
    dw = -4.*step(y, 950, 1080)*step(y, 1305, 1165)*step(x, 100, 495)*step(abs(z), 500, 675)
    return np.c_[x, y+dy, z+np.sign(z)*dw]


# Difference between the wheel-opening edge and Honda views 00, 03, 18, 33,
# sampled in radial sections round the original P24 rear wheel center.
_LIP = CubicSpline([0, 17, 36, 52, 65, 78, 92, 107, 120, 132],
                   [0, 0, 4, 3, 0, -4, -6.5, -5, -1.5, 0],
                   bc_type="clamped")


def haunch(v):
    x, y, z = v.T
    dx, dy = x+1348.4, y-319.5
    r = np.maximum(1., np.hypot(dx, dy))
    a = np.degrees(np.arctan2(dy, dx))
    # Pull the arch lip in slightly at the top. Move the flare's roll-over
    # outward in radius, narrowing the highlight at the crown. The lip and
    # highlight are separate constraints. Fade both into the bumper joint.
    lip = _LIP(np.clip(a, 0, 132))*step(r, 437, 382)
    roll = 10*step(r, 378, 430)*step(r, 479, 430)*step(a, 56, 81)
    dr = (lip+roll)*step(a, 123, 108)*step(a, 16, 29)*step(x, -1660, -1585)
    return np.c_[x+dr*dx/r, y+dr*dy/r, z]


def fair(p, weight, radius, sigma):
    """Local Gaussian normal averaging that respects disconnected sharp folds."""
    i = np.flatnonzero(weight > 1e-5)
    v, n = p.v[i], p.n[i]
    pairs = cKDTree(v).sparse_distance_matrix(cKDTree(v), 2.2*radius, output_type='coo_matrix')
    a, b = pairs.row, pairs.col
    angular = np.sum((n[a]-n[b])**2, axis=1)
    pairs.data[:] = np.exp(-.5*((pairs.data/radius)**2 + angular/sigma**2))
    t = weight[i, None]
    p.n[i] = unit(n*(1.-t)+unit(pairs@n)*t)


def rear_glass(p):
    # The little pane behind the rear door was following the C-pillar's
    # surround, curling up toward the corners. Fit a gently curved sheet,
    # leaving its actual cut line seated in the rubber channel.
    x, y, z = p.v.T
    u, v = (x+1200)/100, (y-1140)/100
    A = np.c_[np.ones(len(x)), u, v, u*u, u*v, v*v]
    coeff = np.linalg.lstsq(A, abs(z), rcond=None)[0]
    _, dx, dy, xx, xy, yy = coeff
    p.n = unit(np.c_[-dx-2*xx*u-xy*v, -dy-xy*u-2*yy*v, np.sign(z)*100])
    target = np.sign(z)*(A@coeff)
    f = p.f
    e, count = np.unique(np.sort(np.vstack((f[:, [0,1]], f[:, [1,2]], f[:, [2,0]])), axis=1),
                         axis=0, return_counts=True)
    border = p.v[np.unique(e[count == 1])]
    z += (target-z)*step(cKDTree(border).query(p.v)[0], 0, 19)


def seal(door, jamb, rubber, rear):
    """Extrude a recessed rubber lip from the actual door return flange.

    The weatherstrip travels with the door. The leading and trailing edges
    share the center gap equally so the lips clear when opening either door.
    """
    distance, _ = cKDTree(door.v).query(jamb.v)
    tri = jamb.f
    edges = np.vstack([tri[:, [0,1]], tri[:, [1,2]], tri[:, [2,0]]])
    edges = edges[(distance[edges] < .15).all(axis=1)]
    ids, edges = np.unique(edges.ravel(), return_inverse=True)
    edges = edges.reshape(-1, 2)
    v = jamb.v[ids]
    side = np.sign(v[:, 2])
    outward = unit(np.c_[jamb.n[ids, :2], np.zeros(len(ids))])
    face = np.c_[np.zeros((len(v), 2)), side]
    shared = (v[:, 0] > -340) if rear else (v[:, 0] < -170)
    width = np.where(shared, 1.8, 3.35)[:, None]
    # The ends of the returns sit 12.5 mm under the skin. A curled bead
    # leaves the joint recessed even where the outer hem rolls inward.
    rows = [v+face*9.2-outward*.6,
            v+face*9.7+outward*(width*.65),
            v+face*8.9+outward*width,
            v+face*2.2+outward*width,
            v+face*1.1-outward*.6]
    normals = [face, unit(face+.35*outward), unit(.38*face+outward),
               unit(-.6*face+outward), -face]
    a, b = edges.T
    m = len(v)
    strip = np.vstack([np.c_[a,b,b+m], np.c_[a,b+m,a+m]])
    f = np.vstack([strip + k*m for k in range(len(rows)-1)])
    pts, n = np.vstack(rows), np.vstack(normals)
    A, B, C = pts[f].transpose(1,0,2)
    flip = (np.cross(B-A, C-A)*n[f].sum(1)).sum(1) < 0
    f[flip] = f[flip, ::-1]
    rubber.f = np.vstack((rubber.f, f+len(rubber.v)))
    rubber.v = np.vstack((rubber.v, pts))
    rubber.n = np.vstack((rubber.n, n))



def panel_gaps(door, jamb, rubber, pocket, grip, rear):
    # The v3 beveled skins overran their design lines at the vertical
    # joints, with a 0.4 mm overlap at the B-pillar and up to 2.3 mm at
    # the curved rear cut. Recover a 3.75 mm running clearance. Use the
    # actual return as the curve, including the rear cut's change in slope.
    outer = cKDTree(door.v).query(jamb.v)[0] < .15
    a = jamb.v[outer]
    m = unit(np.c_[jamb.n[outer, :2], np.zeros(len(a))])
    x, y = a[:, :2].T
    center = (x > -405) if rear else (x < -109)
    if rear:
        allowance = (4.6+1.*step(y, 770, 610))*step(y, 365, 435)
    else:
        allowance = (2.1+2.*step(y, 675, 830))*step(y, 342, 438)
    shift = -m*np.where(center, 2.16*step(abs(m[:, 0]), .15, .95), allowance)[:, None]
    tree = cKDTree(a[:, :2])

    def pull(v):
        dist, index = tree.query(v[:, :2], k=18)
        weights = np.exp(-(dist/16)**2)
        weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-20)
        d = np.einsum('ij,ijk->ik', weights, shift[index])
        d *= step(dist[:, 0], 95, 31)[:, None]
        return v+d

    for p in (door, jamb, rubber, pocket, grip):
        warp(p, pull)


def pillar_lining(v):
    # The upper run of the seal was exiting the roof through the outer
    # A-pillar sheet metal. Seat it inside the pillar behind the sash.
    x, y, z = v.T
    dw = 17*step(x, 355, 560)*step(y, 942, 1050)*step(y, 1240, 1150)
    return np.c_[x,y,z-np.sign(z)*dw]


def rear_scoop(v):
    # Ease the abrupt 72 mm transition at the end of the lower scoop into
    # the wheel opening. Carry the adjacent sill and hem through the same
    # longitudinal displacement, fading just before the arch.
    x, y, z = v.T
    shift = -75*step(x, -890, -683)*step(x, -375, -575)*step(y, 650, 485)
    dy = -.10*shift*step(y, 305, 455)
    return np.c_[x+shift, y+dy, z]


def liner(p, stations, side):
    # Pillar garnishes inside the glass. Each section gives height, the two
    # fore/aft limits, and the width to the outer edge under the sash.
    section = np.array(stations, float)
    y = np.linspace(section[0,0], section[-1,0], 38)
    rear, front, w = CubicSpline(section[:,0], section[:,1:])(y).T
    # Rounded rectangular cross section, biased toward the inboard edge.
    theta = np.arange(24)*(2*np.pi/24)
    def rounded(a):
        return np.sign(a)*abs(a)**.58
    a, b = rounded(np.cos(theta)), rounded(np.sin(theta))
    x = (front+rear)[:,None]/2+(front-rear)[:,None]*a/2
    z = side*(w[:,None]-27+27*b)
    pts = np.stack([x, np.broadcast_to(y[:,None],x.shape), z], axis=2)
    du = np.roll(pts,-1,1)-np.roll(pts,1,1)
    dv = np.gradient(pts, axis=0)
    normals = unit((side*np.cross(dv, du)).reshape(-1,3))
    i = np.arange(x.size).reshape(x.shape)
    a, b = i[:-1].ravel(), np.roll(i, -1, 1)[:-1].ravel()
    f = np.vstack([np.c_[a,a+24,b+24], np.c_[a,b+24,b]])
    if side < 0:
        f = f[:, ::-1]
    p.f = np.vstack([p.f, f+len(p.v)])
    p.v = np.vstack([p.v, pts.reshape(-1,3)])
    p.n = np.vstack([p.n, normals])


def garnishes(parts):
    # Close exposed blue returns seen through the windscreen and the opposite
    # rear quarter glass. Dimensions inside the cabin are inferred from the
    # apertures. Attach these pieces to the fixed, dark trim on the shell.
    for suffix, side in (('L', -1), ('R', 1)):
        p = parts['Door_Weatherstrip_Body_'+suffix]
        liner(p, [(840,805,942,742), (940,718,855,732), (1020,626,744,707),
                  (1100,523,619,679), (1180,395,478,645), (1260,217,318,606),
                  (1305,87,206,575), (1332,27,122,558)], side)
        liner(p, [(840,-333,-199,775), (1000,-358,-219,747),
                  (1170,-393,-254,676), (1280,-413,-274,616),
                  (1330,-420,-278,585)], side)
        liner(p, [(890,-1560,-1254,748), (1020,-1451,-1192,712),
                  (1100,-1310,-1155,674), (1190,-1230,-1090,630),
                  (1280,-1190,-990,587), (1325,-1150,-934,562)], side)


def fair_pressing(p, a, r, side_n):
    # The original flare was formed by intersecting the door and arch
    # profiles, leaving a flat spot where the two curves met. Blend their
    # tangents in the same radial frame on the door and on the quarter.
    x, y, z = p.v.T
    t = step(a, 33, 82)
    s = step(r, 394, 462)
    slope = (-.03+.20*s) + t*(.68*s-.04)
    q = np.radians(a)
    direction = unit(np.c_[slope*np.cos(q)+.025,
                           slope*np.sin(q), np.sign(z)])
    w = (.93*step(a, 27, 49)*step(a, 125, 102)*step(r, 375, 406)
         *step(r, 486, 448)*step(side_n, .52, .78))
    p.n = unit(p.n+(direction-p.n)*w[:,None])


def fair_scoop(p, side_n):
    # Continue the lower scoop tangentially across the rear door. The
    # terminal highlight fades under the haunch over 390 mm, with the
    # lower crease and the rolled sill edge left distinct.
    x, y, z = p.v.T
    h = np.clip(433.-.10*x-y, 0, 144)
    t = np.clip((x+847)/390, 0., 1.)
    s = t*t*(3.-2.*t)
    slope = .26*h*6.*t*(1.-t)/390
    direction = unit(np.c_[slope-.022*s, -.03-.23*s*step(h, 154, 125),
                           np.sign(z)])
    w = (.97*step(x,-885,-782)*step(x,-350,-512)*step(y,300,335)
         *step(h,0,20)*step(side_n,.68,.86))
    p.n = unit(p.n+(direction-p.n)*w[:,None])


def apply(parts):
    by_name = {p.name.removeprefix('Civic_'): p for p in parts}
    for side in ('L', 'R', 'RL', 'RR'):
        panel_gaps(by_name['Door_Shell_'+side], by_name['Door_Shell_Jamb_'+side],
                   by_name['Door_Weatherstrip_Belt_'+side], by_name['Door_Handle_Pocket_'+side],
                   by_name['Door_Handle_'+side], len(side)==2)
        seal(by_name['Door_Shell_'+side], by_name['Door_Shell_Jamb_'+side],
             by_name['Door_Weatherstrip_Belt_'+side], len(side)==2)
    for p in parts:
        name = p.name.removeprefix('Civic_')
        if name.startswith('Mirror_') and 'Cabin' not in name:
            warp(p, mirror)
        if name.startswith(('Body_Shell_Roof', 'Body_Shell_Pillars_', 'Body_Shell_APillar_',
                            'Body_Shell_Cowl_Side_', 'Glass_Windshield', 'Glass_Door_', 'Windshield_',
                            'Door_Frame_', 'Door_Sail_', 'Roof_SharkFin', 'Body_Shell_RearQuarter_')):
            warp(p, crown)
        if name.startswith('Glass_Quarter_'):
            rear_glass(p)
        if name.startswith(('Body_Shell_RearQuarter_', 'Door_Shell_RL', 'Door_Shell_RR',
                            'Door_Shell_Jamb_R', 'Door_Weatherstrip_Belt_R')):
            warp(p, haunch)
        if name.startswith(('Door_Weatherstrip_Body_', 'Body_Shell_Door_Jamb_')):
            warp(p, pillar_lining)
        if name.startswith(('Door_Shell_RL', 'Door_Shell_RR', 'Door_Shell_Jamb_R',
                            'Door_Weatherstrip_Belt_R', 'Body_Shell_Sill_L', 'Body_Shell_Sill_R')):
            warp(p, rear_scoop)
        x, y, z = p.v.T
        side_n = np.sign(z)*p.n[:, 2]
        if name.startswith(('Body_Shell_RearQuarter_', 'Door_Shell_RL', 'Door_Shell_RR')):
            a = np.degrees(np.arctan2(y-319.5, x+1348.4))
            r = np.hypot(y-319.5, x+1348.4)
            # Fair the run-out of the pressing where it sweeps onto the door.
            fair(p, step(a, 14, 33)*step(a, 90, 67)*step(r, 381, 413)*
                 step(r, 555, 491)*step(side_n, .65, .88), 19., .27)
            fair_pressing(p, a, r, side_n)
            fair(p, step(y, 1140, 1230)*step(side_n, .24, .58), 26., .42)
        if name.startswith(('Door_Shell_RL','Door_Shell_RR')):
            fair(p, step(x, -900, -760)*step(x, -310, -510)*
                 step(y, 540, 430)*step(side_n, .75, .91), 28., .26)
            fair_scoop(p, side_n)
        if name.startswith('Body_Shell_Sill_') and 'Plate' not in name:
            fair(p, step(side_n, .05, .43), 12., .30)
        if name.startswith('Body_Shell_Cowl_Side_'):
            fair(p, step(y, 830, 900)*step(side_n, -.25, .02), 39., .46)
        if name.startswith('Body_Shell_APillar_'):
            fair(p, np.ones(len(x)), 15., .22)
        if name in ('Door_Shell_L','Door_Shell_R','Door_Shell_RL','Door_Shell_RR'):
            fair(p, step(y, 390, 320)*step(side_n, .65, .91), 9., .18)
    garnishes(by_name)
