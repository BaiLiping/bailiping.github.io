"""Refit the FK8 nose, preserving the hood, lamp and grille part names.

Dimensions are world millimetres. View numbers below are zero based, matching
the filenames in civic-views. Positive Z is the passenger side.
"""
import numpy as np
from scipy.interpolate import CubicSpline, LinearNDInterpolator
from scipy.spatial import cKDTree


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def ease(x, start, end):
    u = np.clip((x-start)/(end-start), 0, 1)
    return u*u*(3-2*u)


def warp(p, offset):
    """Transport the authored split normals with the local deformation."""
    x = p.v
    eye = np.eye(3)
    jac = np.stack([(offset(x+d*.25)-offset(x-d*.25))*2 for d in eye], 1)
    p.n = unit(np.linalg.solve(eye+jac, p.n[..., None])[..., 0])
    p.v = x+offset(x)


def sheet(grid, outward=None, wrap=False):
    """Triangulate a swept profile, optionally closing its circumferential seam."""
    nr, nc = grid.shape[:2]
    first = np.arange(nr*nc).reshape(nr, nc)[:, :-1]
    if not wrap:
        first = first[:-1]
    a = first.ravel()
    b = (a+nc) % (nr*nc)
    f = np.vstack((np.stack((a, b, b+1), 1), np.stack((a, b+1, a+1), 1)))
    v = grid.reshape(-1, 3)
    u, w, t = v[f].transpose(1, 0, 2)
    fn = np.cross(w-u, t-u)
    keep = np.linalg.norm(fn, axis=1) > 1e-7
    f, fn = f[keep], fn[keep]
    if outward is not None and np.sum(fn @ np.array(outward)) < 0:
        f, fn = f[:, ::-1], -fn
    n = np.zeros_like(v)
    for k in range(3):
        np.add.at(n, f[:, k], unit(fn))
    i, j = np.unique(f, return_inverse=True)
    return v[i], unit(n[i]), j.reshape(-1, 3)


def install(p, surfaces, side=1, keep=False):
    v, n, f = zip(*surfaces)
    off = np.cumsum([0]+[len(q) for q in v[:-1]])
    v, n = np.vstack(v), np.vstack(n)
    f = np.vstack([a+b for a, b in zip(f, off)])
    if side < 0:
        v[:, 2] *= -1
        n[:, 2] *= -1
        f = f[:, ::-1]
    if keep:
        f = np.vstack((p.f, f+len(p.v)))
        v, n = np.vstack((p.v, v)), np.vstack((p.n, n))
    p.v, p.n, p.f = v, n, f.astype(np.int32)


def press(v):
    x, y, z = v.T
    # Carry the two creases around the mouth of the scoop. In views 04
    # and 09 the shoulder rises out of a valley inboard of the bonnet edge.
    a = np.abs(z)
    crest = CubicSpline([1150, 1500, 1700, 1900, 2050], [752, 731, 681, 564, 447])(x)
    valley = CubicSpline([1150, 1460, 1700, 1900, 2050], [470, 532, 493, 446, 427])(x)
    weight = ease(x, 1180, 1420)*ease(x, 2020, 1790)
    # A softly radiused fold, with no displacement at either shut line.
    floor = ease(a, 233, valley)
    slope = (a-valley)/np.maximum(crest-valley, 50)
    run = .5*(slope + np.sqrt(.0025+slope*slope))
    dh = -9.0*weight*floor*(1.-np.minimum(run, 1.))**1.25
    dh *= ease(y, 745, 795)
    return np.stack((0*x, dh, 0*x), 1)


def flank(v):
    x, y, z = v.T
    a = np.abs(z)
    # Honda's side profile has a distinct concentric outer break around
    # the wheel opening. The highlight is about 65 mm above the rolled edge.
    dx = x-1350
    radius = np.hypot(dx, y-320)
    flank = ease(x, 957, 1040)*ease(x, 1740, 1630)*ease(y, 480, 640)
    u = (radius-431)/72
    rim = .5*(u+np.sqrt(.003+u*u))
    ring = ease(radius, 366, 436) * (1.-np.minimum(rim, 1.))**2.25
    dz = 6.7*flank*ring*ease(a, 845, 883)
    # Carry the shoulder out over the side marker. Sections at x=1650 and
    # x=1900 are inboard by 12–20 mm in the front and +/-20 degree views.
    dz += 14*ease(x, 1380, 1660)*ease(x, 1860, 1720)*ease(y, 347, 565)*ease(y, 780, 615)*ease(a, 833, 896)
    dz += 19*ease(x, 1700, 1910)*ease(x, 2115, 1940)*ease(y, 260, 331)*ease(y, 665, 504)*ease(a, 750, 852)
    return np.stack((0*x, 0*x, dz*np.sign(z)), 1)


def nose(v):
    x, y, z = v.T
    a = np.abs(z)
    # Shift the belt below the garnish back, bringing the lower bar forward.
    bend = ease(x, 2020, 2190)*ease(a, 690, 388)
    dx = bend * (19*ease(y, 230, 279)*ease(y, 406, 335) -
                 10*ease(y, 383, 485)*ease(y, 673, 595))
    return np.stack((dx, 0*x, 0*x), 1)


def monogram():
    # The Honda emblem has splayed uprights with a low, curved crosspiece.
    # Trace the inner radius as a pair of ellipses rolling into the bridge.
    profiles = []
    for sign in (-1, 1):
        for lower in (True, False):
            t = np.linspace(0, 1, 29)[:, None]
            h = -14-20*t if lower else -7+41*t
            inner = 11*np.sqrt(t*(2-t)) + 2*t if lower else 15*np.sqrt(1-(1-t)**5)+10*t
            outer = 27.1+.09*h
            f = np.linspace(0, 1, 8)
            z = sign*(inner+(outer-inner)*f)
            x = 2239.8+.36*np.sin(np.pi*f)
            y = np.broadcast_to(h, z.shape)
            grid = np.stack((np.broadcast_to(x, y.shape), y, z), -1)
            profiles.append(sheet(grid, (1, 0, 0)))
            for edge in (grid[:, 0], grid[:, -1], grid[-1]):
                profiles.append(sheet(np.stack((edge, edge-[4, 0, 0]), 1)))
        y, f = np.meshgrid(np.linspace(-14, -7, 7), np.linspace(0, 1, 8), indexing='ij')
        z = sign*(27.1+.09*y)*f
        bridge = np.stack((2239.8+.36*np.sin(np.pi*f), y, z), -1)
        profiles.append(sheet(bridge, (1, 0, 0)))
        edge = bridge[:, -1]
        profiles.append(sheet(np.stack((edge, edge-[4, 0, 0]), 1)))
    return profiles


def grille(P):
    install(P['Front_Grille_Emblem_H'], monogram())
    P['Front_Grille_Emblem_H'].v[:, 1] += 615
    # Carry the black moulding across the two half-panel parting lines.
    for key, section in [
        ('Frame', [[2227, 461], [2240, 470], [2241, 486], [2231, 511]]),
        ('Brow', [[2195, 654], [2211, 664], [2205, 684], [2183, 695]]),
    ]:
        section = np.array([[x, y, 0.] for x, y in section])
        strip = section[:, None]+np.array([[0, 0, -13], [0, 0, 13]])
        install(P['Front_Grille_'+key], [sheet(strip, (1, 0, 0))], keep=True)

    # The existing badge is partly buried in the upper bar. Stand the
    # backing off the bar and give the red field and the rim a slight crown.
    for key in ('Emblem_Base', 'Emblem_Rim', 'Emblem_H', 'Emblem'):
        p = P['Front_Grille_'+key]
        def badge(v):
            x, y, z = v.T
            dx = 13 - .0014*z*z - .001*(y-615)**2
            return np.stack((dx, 2+0*x, .0015*(y-615)*z), 1)
        warp(p, badge)

    # Close the two end faces of the upper grille. Their open edges
    # previously exposed the engine compartment beyond the far headlamp.
    wings = []
    for side in (-1, 1):
        y = np.linspace(526, 644, 13)[:, None]
        x = np.linspace(2093, 2180, 9)[None, :]
        z = side*(353+.31*(y-580)+.07*(2142-x))
        wings.append(sheet(np.stack(np.broadcast_arrays(x, y, z), -1), (0, 0, -side)))
    install(P['Front_Grille_Backing'], wings, keep=True)

    # Fit the intake's dark radiator face behind the diamond screen. The
    # old model showed the studio floor through the lower grille in view 09.
    yy, zz = np.meshgrid(np.linspace(211, 403, 4), np.linspace(-425, 425, 39))
    xx = 2152 - .000024*zz**2
    back = np.stack((xx, yy, zz), -1)
    surfaces = [sheet(back, (1, 0, 0))]
    for edge in [back[0], back[-1], back[:, 0], back[:, -1]]:
        surfaces.append(sheet(np.stack((edge, edge+[43, 0, 0]), 1)))
    install(P['Front_Grille_Lower'], surfaces, keep=True)
    # The centre of the upper grille should bend with the leading edge
    # of the bumper. The original diamond bars were straight chords.
    p = P['Front_Grille_Mesh']
    rails = []
    for sign in (-1, 1):
        for y0 in np.arange(345, 836, 23.2):
            z = np.linspace(-365, 365, 101)
            y = y0+sign*z*.466
            ok = (y >= 527)&(y <= 644)&(np.abs(z) < 356+.32*(y-580))
            if ok.sum() < 2:
                continue
            z, y = z[ok, None], y[ok, None]
            section = np.array([[-10,-2.4],[-1.2,-2.4],[0,-1.5],[0,1.5],[-1.2,2.4],[-10,2.4]])
            xx = 2197-.00036*z**2+section[:, 0]
            rails.append(sheet(np.stack((xx, y+section[:, 1], np.broadcast_to(z, xx.shape)), -1), (1, 0, 0)))
    install(p, rails)
    for name in ('Badge_Type', 'Badge_TypeR'):
        p = P['Front_Grille_'+name]
        p.v[:, 0] += 9


def headlights(P, side, suffix):
    def lamp(k):
        return P['Headlamp_'+k+suffix]

    # The flange between the visor and bonnet should read as a continuous
    # dark seal, including at the hood's front corner when seen from below.
    z = np.linspace(397, 832, 88)
    x = CubicSpline([397, 450, 525, 650, 740, 800, 832],
                    [2093, 2074, 2016, 1895, 1786, 1695, 1661])(z)
    h = CubicSpline([397, 450, 525, 650, 740, 800, 832],
                    [709, 713, 735, 755, 772, 782, 784])(z)
    seal = np.stack((x, h, z), 1)[:, None]+np.array(
        [[15, -23, -2], [4, -5, -2], [-3, 3, 0], [-16, 5, 1],
         [-39, 3, 0], [-55, -29, -7], [-54, -75, -13]])
    install(lamp('Visor'), [sheet(seal, (1, 1, 1))], side, keep=True)

    # Fit the upper row to the lens in the same cylindrical chart as the
    # original skin. Individual concave upper facets flank the projector
    # cells. Retain the lower bowls and the outer J-shaped light guide.
    p = lamp('Lens')
    x, y, z = p.v.T
    angle = 1400*np.arctan2(np.abs(z), x-500)
    r = np.hypot(x-500, z)
    mask = (p.n[:, 1] > .25)&(p.n[:, 0] > .25)&(side*p.n[:, 2] > .2)
    surface = LinearNDInterpolator(np.stack((angle[mask], y[mask]), 1), r[mask])
    top = CubicSpline([389, 435, 500, 559, 616, 677, 728, 781],
                      [668, 690, 707, 714, 725, 741, 747, 754])
    bottom = CubicSpline([389, 435, 500, 559, 616, 677, 728, 781],
                         [646, 651, 667, 675, 689, 704, 713, 727])
    facets = []
    for lo, hi in zip(np.arange(413, 763, 26), np.arange(437, 787, 26)):
        u, t = np.meshgrid(np.linspace(0, 1, 8), np.linspace(0, 1, 7))
        a = lo+(hi-lo)*u-7*t
        Y = bottom(a)+2+(top(a)-bottom(a)-7)*t
        d = 2.8 + 5.8*(4*u*(1-u))*(4*t*(1-t))
        R = surface(a, Y)-d
        if not np.all(np.isfinite(R)):
            continue
        xyz = np.stack((500+R*np.cos(a/1400), Y, R*np.sin(a/1400)), -1)
        facets.append(sheet(xyz, (1, 1, 1)))
    install(lamp('Reflector'), facets, side, keep=True)
    for k in ('LED_Cube_Frames', 'LED_Cubes', 'LED_Cube_Reflectors'):
        lamp(k).v -= [4, 5, side*4]


def fog(P, side, suffix):
    """Four open ducts and a forward-facing reflector, traced in 04 and 09."""
    def part(k):
        return P['Front_'+k+suffix]

    # Recess the fog panel and move the blade off the bumper so its outer
    # tip is free standing. The black panel is deepest behind the lamp.
    def setback(v):
        x, y, z = v.T
        a = np.abs(z)
        dx = -(30+39*ease(a, 590, 685))*ease(a, 355, 478)*ease(a, 833, 740)
        dx *= ease(y, 264, 340)*ease(y, 557, 447)
        return np.stack((dx, 0*x, 0*x), 1)
    for k in ('Fog_Panel', 'Fog_Inner_Panel'):
        warp(part('Bumper_'+k), setback)

    def slim(v):
        x, y, z = v.T
        return np.stack((-34+6*ease(np.abs(z), 637, 710), -.02*(y-418), 0*x), 1)
    warp(part('Bumper_Painted_Blade'), slim)

    # The original channel was a flat painted sheet with very small holes.
    # Build real horizontal slats with turned lips between the two rails.
    # Parameter s runs outboard from the blade toward the corner.
    def duct(s, h, depth):
        s = .06+.84*s
        # Round into the bumper return at the bottom of the duct.
        x0 = 1995+.28*(h-350)-.00065*(h-437)**2
        z0 = 797-.145*(h-350)
        x = x0 - 92*s - depth*.87
        z = z0 + 53*s - depth*.43 + 4*np.sin(np.pi*s)
        return np.stack(np.broadcast_arrays(x, h, z), -1)

    rails = []
    levels = np.linspace(316, 550, 28)[:, None]
    for s, flip in ((.035, 1), (.965, -1)):
        cross = np.array([[-.15, 23], [-.15, 7], [-.12, 2], [-.09, 0], [-.03, 0],
                          [0, 2], [.01, 4], [.01, 24]])
        rails.append(sheet(duct(s+flip*cross[:, 0], levels, cross[:, 1]), (1, 0, 1)))
    s = np.linspace(-.025, 1.025, 17)[:, None]
    for h in (321, 378, 434, 490, 544):
        cross = np.array([[-5.5, 27], [-4.5, 3.8], [-3.6, 1.2], [-2, 0], [1.5, 0],
                          [3.1, 1.2], [4, 3.8], [6, 27]])
        rails.append(sheet(duct(s, h+cross[:, 0]+2*s, cross[:, 1]), (1, 0, 1)))
    install(part('Bumper_Intake_Channel'), rails, side)
    wall = duct(np.linspace(-.17, 1.17, 4), levels, 25)
    back = [sheet(wall, (1, 0, 1))]
    for edge in (wall[0], wall[-1], wall[:, 0], wall[:, -1]):
        back.append(sheet(np.stack((edge, edge+[19, 0, 9]), 1)))
    install(part('Bumper_Intake_Duct'), back, side)

    # The fog lamp aims nearly straight forward, independently of the
    # pronounced wrap of the painted pocket. Its centre triangulates to
    # x=2021, y=362, |z|=721 mm. The outer collar tapers into the pocket.
    phase = np.arange(64)[:, None]*np.pi/32
    def spin(k, profile, rib=0):
        d, r = np.array(profile).T
        x = d+rib*np.cos(12*phase)*np.sin(np.pi*r/43)
        z = np.cos(phase)*r
        y = np.sin(phase)*r
        dome = np.stack((2025+.993*x-.12*z, 364+y, 721+.12*x+.993*z), -1)
        install(part('Fog_Lamp_'+k), [sheet(dome, (1, 0, 0), wrap=True)], side)

    spin('Cup', [(-88, 59),(-35, 57),(-6, 56),(9, 54),(13, 51),(13, 47),(9, 44)])
    spin('Bezel', [(-19, 51),(6, 51),(12, 48),(14, 44),(14, 42),(11, 40),(0, 39),(-12, 38)])
    spin('Lens', [(10, 0),(9.8, 12),(9.1, 22),(8, 31),(6.5, 38),(5, 40),(-3, 40)])
    spin('Reflector', [(-24, 0),(-22, 12),(-19, 17),(-16, 23),(-18, 25),(-10, 31),
                       (-7, 33),(-10, 35),(-3, 37),(0, 39)], 1.8)
    spin('Projector', [(-23, 0),(-22, 15),(-14, 19),(-8, 17),(-4, 12),(-2, 0)])


def finish_fender(p):
    # The source surface has ripples around the rear corner of the hood
    # and below the A pillar. Fair the painted face while preserving the
    # rolled edges and the crease where the shoulder meets the vent.
    x, y, z = p.v.T
    normal = p.n.copy()
    side = np.sign(z)*normal[:, 2]
    region = ease(y, 655, 785)*ease(x, 1790, 1600)*ease(side, .45, .72)
    indices = np.flatnonzero(region > 0)
    d, j = cKDTree(p.v).query(p.v[indices], k=88)
    dots = np.einsum('ic,ijc->ij', normal[indices], normal[j])
    weights = np.exp(-.5*(d/26)**2)*ease(dots, .83, .945)
    avg = unit(np.einsum('ij,ijc->ic', weights, normal[j]))
    strength = .93*region[indices, None]
    p.n[indices] = unit(normal[indices]*(1-strength)+avg*strength)


def intake_return(p):
    # Continue the painted bar into the upper corner of each intake.
    # This is the short section just above the inboard tip of the blade.
    def return_normal(v):
        x, y, z = v.T
        a = np.abs(z)-360
        t = y-485-.22*a
        dy = .315+.0074*t
        dz = (.22+.00144*a-.22*dy)*np.sign(z)
        return unit(np.stack((np.ones_like(a), dy, dz), 1))

    x, y, z = p.v.T
    a = np.abs(z)-360
    t = y-485-.22*a
    strength = ease(x, 2168, 2190)*ease(np.abs(t), 26, 13)*ease(a, -40, -8)*ease(a, 101, 80)
    strength *= ease(p.n[:, 0], .6, .9)
    p.n = unit(p.n+(return_normal(p.v)-p.n)*strength[:, None])
    patches = []
    for sign in (-1, 1):
        a, t = np.meshgrid(np.linspace(-28, 99, 41), np.linspace(-19, 20, 15))
        z = 360+a
        y = 485+.22*a+t
        x = 2222.3-.22*a-.00072*a*a-.315*t-.0037*t*t
        # Blend the apron and the new face to a single tangent plane.
        zcut = 99 - 7*ease(t, 3, 12) - 13*ease(t, 2, -13)
        dx = 7*(ease(np.abs(t), 10, 21)+ease(a, zcut-9, zcut)+ease(a, 0, -26))
        v, _, f = sheet(np.stack((x-dx, y, z*sign), -1), (1, 0, 0))
        patches.append((v, return_normal(v), f))
    install(p, patches, keep=True)


def apply(parts):
    P = {p.name.removeprefix('Civic_'): p for p in parts}
    # Make the folded pressings exactly coincident at the split normals.
    # Their original export introduced sub-0.1 mm position differences.
    for key in ('Hood_Panel', 'Front_Bumper_Upper_Garnish', 'Front_Grille_Frame',
                'Front_Bumper_Cover', 'Front_Grille_Brow', 'Front_Grille_Bar'):
        p = P[key]
        i, j = cKDTree(p.v).query_pairs(.07, output_type='ndarray').T
        p.v[i] = p.v[j] = .5*(p.v[i]+p.v[j])

    # The rear wall under the slots protruded through the painted sill.
    def lower_return(v):
        x, y, z = v.T
        dx = -17*ease(y, 220, 270)*ease(np.abs(z), 710, 762)*ease(x, 1890, 1980)
        return np.stack((dx, 0*x, 0*x), 1)
    warp(P['Front_Splitter'], lower_return)
    # A corner of the original engine bay penetrates both lamp assemblies.
    # Pull its outer wall back while retaining the radiator cross-member.
    def clear_lamps(v):
        x, y, z = v.T
        dx = -138*ease(x, 1600, 1910)*ease(np.abs(z), 528, 670)*ease(y, 495, 644)
        return np.stack((dx, 0*x, 0*x), 1)
    warp(P['Eng_BayWalls'], clear_lamps)
    for key in ('Hood_Panel', 'Hood_Panel_Underside', 'Hood_Inner_Frame'):
        warp(P[key], press)
    grille(P)
    for side, suffix in [(-1, '_L'), (1, '_R')]:
        headlights(P, side, suffix)
        fog(P, side, suffix)
    for key, p in P.items():
        if key.startswith(('Front_Grille_', 'Front_Bumper_', 'Front_Fog_')):
            if key != 'Front_Grille_Lower':
                warp(p, nose)
        if key.startswith(('Front_Bumper_', 'Body_Shell_FrontFender_', 'Headlamp_')):
            warp(p, flank)
        if key.startswith('Body_Shell_FrontFender_'):
            finish_fender(p)
    intake_return(P['Front_Bumper_Cover'])
