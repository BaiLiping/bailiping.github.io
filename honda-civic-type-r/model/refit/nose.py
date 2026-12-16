"""Refine the US facelift FK8 bumper, grilles and lighting in full-size mm.

The outer lamp covers, fenders and panel apertures stay on the original rig.
American Honda frames 04, 06, 09 and 13 set the proportions. The JP Boost
Blue cutout and European GT studio photos show the individual optical layers
and bumper recesses. Their depths are inferred from oblique views.
"""
import numpy as np
from scipy.interpolate import LinearNDInterpolator, PchipInterpolator

from fk8 import DRACO, DracoPy
from front import sheet, install, unit, ease, warp


def finish(car, part, material):
    part.prim['material'] = next(i for i, m in enumerate(car.doc['materials']) if m['name'] == material)
    part.mat = material


def tint(part, brightness):
    light = np.broadcast_to(np.asarray(brightness), (len(part.v),))
    part.colors = np.repeat(np.rint(np.clip(light, 0, 1) * 255).astype('u1')[:, None], 3, 1)


def headlights(car, parts, side, suffix):
    """Build the optics in cylindrical coordinates following the actual lens."""

    def lamp(k):
        return parts['Headlamp_' + k + suffix]

    lens = lamp('Lens')
    x, y, z = lens.v.T
    z = abs(z)
    a = 1400 * np.arctan2(z, x - 500)
    r = np.hypot(x - 500, z)
    mask = (lens.n[:, 1] > 0.2) & (lens.n[:, 0] > 0.24) & (side * lens.n[:, 2] > 0.2)
    radius = LinearNDInterpolator(np.c_[a[mask], y[mask]], r[mask])

    def optical(a, h, depth):
        a, h, depth = np.broadcast_arrays(a, h, depth)
        rr = radius(a, h) - depth
        assert np.isfinite(rr).all()
        grid = np.stack((500 + rr * np.cos(a / 1400), h, rr * np.sin(a / 1400)), -1)
        return sheet(grid, (1, 0.4, 0.75))

    # Eight separate reflector cups beneath the narrow prismatic indicator rail.
    # Convex returns between them turn into the black bezel at the bottom.
    stations = [380, 420, 465, 515, 565, 615, 665, 715, 755, 780, 802]
    low = PchipInterpolator(stations, [620, 615, 616, 621, 633, 648, 663, 679, 689, 701, 722])
    high = PchipInterpolator(stations, [643, 658, 666, 678, 688, 699, 710, 721, 729, 733, 736])
    top = PchipInterpolator(stations, [661, 681, 693, 704, 713, 720, 731, 743, 749, 750, 751])
    chrome, edges, frames, crystals = [], [], [], []
    for lo, hi in zip(stations[:-3], stations[1:-2]):
        u, t = np.meshgrid(np.linspace(0, 1, 21), np.linspace(0, 1, 13))
        a = lo + 2 + (hi - lo - 3) * u + 12 * t + 4 * np.sin(np.pi * t)
        h = low(a) + (high(a) - low(a) - 3) * t
        dome = (4 * u * (1 - u)) * (4 * t * (1 - t))
        # Asymmetric bowls, ribbing pressed into their floors and separate
        # polished fins. All stay behind the outer lens even at the edges.
        d = 10 + 16 * dome + 4 * (1 - u) + 1.55 * np.sin(10 * np.pi * u) * (1 - t) ** 2
        chrome.append(optical(a, h, d))
        t = np.linspace(0, 1, 16)[:, None]
        a = hi + 12 * t + 4 * np.sin(np.pi * t) + np.array([-2.3, -1.7, -0.6, 0.6, 1.3, 1.8])
        h = low(a) - 1 + (high(a) - low(a) - 1) * t
        edges.append(optical(a, h, np.array([21, 12, 8, 8, 10, 21])))
        # Inboard cutoff plates and small light sources under the rail.
        a = np.linspace(lo + 13, hi + 10, 11)[:, None]
        frames.append(optical(a, high(a) + np.array([-4, -3.3, -2.0, -0.8, 0]), [23, 11, 8, 8, 16]))
        a = np.linspace(0.5 * (lo + hi) + 8, 0.5 * (lo + hi) + 17, 7)[:, None]
        crystals.append(optical(a, high(a) + np.array([-7, -5, -4]), [15, 10, 14]))
    # The outermost mirror tapers towards the rising return of the DRL.
    u, t = np.meshgrid(np.linspace(0, 1, 13), np.linspace(0, 1, 10))
    a = 758 + 13 * t + 30 * u
    h = low(a) + t * (high(a) - low(a) - 3)
    chrome.append(optical(a, h, 11 + 9 * (4 * u * (1 - u)) * (4 * t * (1 - t))))
    install(lamp('Reflector'), chrome, side)
    # Slightly darken the anti-glare hoods at the top of each mirror.
    cp = lamp('Reflector')
    x, y, z = cp.v.T
    a = 1400 * np.arctan2(abs(z), x - 500)
    tint(cp, 0.28 + 0.65 * ease(high(a) - y, 9, 23))

    # Linear light-pipe ridges and the three square optical blocks called out
    # on P24. The clear upper cover spans both the rail and the reflector cups.
    a = np.linspace(389, 791, 113)[:, None]
    for offset in (-1, 2):
        edges.append(optical(a, high(a) + offset + np.array([-0.72, 0, 0.78]), [10, 5.5, 10]))
    frames.append(optical(a, high(a) + [1, 4, 6, 8, 12], [13, 13, 13, 13, 14]))
    for offset in (5, 9, 13):
        a = np.linspace(392, 785, 301)[:, None]
        d = 9 + 1.6 * np.cos(a * 2 * np.pi / 8)
        chrome_offset = high(a) + offset
        edges.append(optical(a, chrome_offset + [-1.2, 0, 1.2], d + [2, 0, 2]))
    for lo in (588, 635, 679):
        t = np.linspace(0, 1, 7)[:, None]
        span = np.array([-3.2, -2.5, -1, 0, 1, 1.9, 2.4])
        for da in (0, 32):
            a = lo + da + t * 8 + span
            h = high(a) + 2 + (top(a) - high(a) - 3) * t
            edges.append(optical(a, h, [13, 6, 4.2, 4, 4.2, 6, 13]))
        a = np.linspace(lo + 2, lo + 30, 33)[None, :] + t * 8
        h = high(a) + 2 + (top(a) - high(a) - 3) * t
        frames.append(optical(a, h, 10 - 1.6 * np.cos(a * np.pi / 3.5)))
        a = np.linspace(lo + 14, lo + 19, 7)[None, :] + t * 8
        crystals.append(optical(a, high(a) + 4 + (top(a) - high(a) - 8) * t, 6 + 0.6 * np.cos(a * np.pi)))
    install(lamp('LED_Cube_Reflectors'), edges, side)
    install(lamp('LED_Cube_Frames'), frames, side)
    install(lamp('LED_Cubes'), crystals, side)
    finish(car, lamp('LED_Cubes'), lamp('Light_Guide_Lower').mat)
    tint(lamp('LED_Cubes'), 0.92)
    # Ribbed light pipe starts partway along the lamp, turning sharply upward
    # at the outer corner. Smoked surfaces continue inboard of the active part.
    guide = lamp('Light_Guide_Lower')
    x, y, z = guide.v.T
    tint(guide, 0.16 + 0.76 * ease(1400 * np.arctan2(abs(z), x - 500), 493, 505))


def rounded(corners, steps=7):
    """Fillet a convex loop through its tangent points. Third column is setback."""
    points = []
    corners = np.asarray(corners, float)
    for i, (x, y, setback) in enumerate(corners):
        mid = np.array([x, y])
        left = mid + setback * unit(corners[i - 1, :2] - mid)
        right = mid + setback * unit(corners[(i + 1) % len(corners), :2] - mid)
        t = np.linspace(0, 1, steps)[:, None]
        points.extend((1 - t) ** 2 * left + 2 * t * (1 - t) * mid + t**2 * right)
    points = np.asarray(points)
    out = []
    for a, b in zip(points, np.roll(points, -1, 0)):
        out.extend(np.linspace(a, b, int(np.linalg.norm(b - a) / 8) + 1, endpoint=False))
    return np.asarray(out)


def pocket(parts, side, suffix):
    """Fit the fog-lamp insert to sections normal to the bumper at 30 degrees."""

    def part(key):
        return parts['Front_' + key + suffix]

    def project(s, h, d):
        s, h, d = np.broadcast_arrays(s, h, d)
        return np.stack((2100 - 0.5 * s + 0.8660254 * d, h, 600 + 0.8660254 * s + 0.5 * d), -1)

    def skin(s, h, d, wrap=False):
        return sheet(project(s, h, d), (1, 0, 0.6), wrap=wrap)

    def depth(s, h):
        return -9 - 0.00092 * (s + 20) ** 2 - 0.00017 * (h - 410) ** 2 + 9 * ease(s, -75, -175)

    # Outer outline encloses all trims. The raised gloss-black rim folds into
    # the satin backing and the lower lip is continuous under the fog cup.
    outer = rounded(
        [(-257, 385, 13), (-162, 496, 26), (176, 548, 9), (234, 307, 17), (185, 279, 23), (-188, 277, 22)]
    )
    s, h = outer.T[:, :, None]
    # A thin raised return catches the light along the full perimeter.
    u = np.array([0, 0.019, 0.032, 0.046, 0.061, 0.073, 0.082, 0.10, 0.125])
    s, h = s * (1 - u), h + (407 - h) * u
    d0 = depth(s, h)
    top = ease(h, 395, 496)
    lip = 22 + 12 * top + 19 * ease(h, 375, 300) + 12 * ease(s, 80, 164)
    d = d0 + lip * np.array([0.3, 0.83, 0.98, 1.0, 0.98, 0.93, 0.67, 0.12, -0.05])
    bezel = [skin(s, h, d, True)]
    # The lamp aims forward while its trim turns through the corner.
    # Trace the opening in the oblique panel and connect it all the way
    # to the circular collar instead of placing a cup in front of a sheet.
    center = np.array([146.0, 369.0])
    circle = center + unit(outer - center) * np.array([56.0, 54.0])
    u = np.linspace(0, 1, 22)
    s, h = (outer[:, :, None] * (1 - u) + circle[:, :, None] * u).transpose(1, 0, 2)
    backing = [skin(s, h, depth(s, h), True)]
    s, h = circle.T
    t = np.arctan2(h - center[1], s - center[0])[:, None]
    root = project(s, h, depth(s, h))
    radius = np.array([45.8, 45.2, 44, 42, 41])
    x = np.array([-4, -0.5, 1.5, 2.0, -0.8])
    z = np.cos(t) * radius
    ring = np.stack((2008 + 0.993 * x - 0.12 * z, 369 + np.sin(t) * radius, 716 + 0.12 * x + 0.993 * z), -1)
    wall = np.concatenate((root[:, None, :], 0.8 * root[:, None, :] + 0.2 * ring[:, :1], ring), axis=1)
    install(part('Fog_Lamp_Cup'), [sheet(wall, (1.0, 0, 0.4), True)], side)
    tint(part('Fog_Lamp_Cup'), 0.84)
    # A second pressed section sits under the blade. The slot is a real recess
    # with a rolled upper lip and a dark back wall.
    panel = rounded([(-216, 385, 6), (-201, 413, 8), (68, 443, 5), (75, 308, 5), (-165, 300, 18)])
    s, h = panel.T[:, :, None]
    u = np.linspace(0, 1, 33)
    s, h = s + (-86 - s) * u, h + (378 - h) * u

    def slot(s, h):
        k = h - 394 - 0.112 * (s + 160)
        span = ease(s, -201 + 0.97 * k, -195 + 0.97 * k) * ease(s, 12, -6)
        return span * ease(abs(k), 11, 6)

    d = depth(s, h) + 6.0 - 4.9 * slot(s, h)
    inner_panel = [skin(s, h, d, True)]
    s, h = panel.T[:, :, None]
    inner_panel.append(skin(s, h, depth(s, h) + [6, 5, -2], True))
    # Add a smooth narrow aperture to the deep center of the slot.
    s = np.linspace(-183, 3, 32)[:, None]
    k = np.array([-6.5, -5, -3, 3, 5, 6.5])
    s = s + 0.95 * k
    h = 394 + 0.112 * (s + 160) + k
    bezel.append(skin(s, h, depth(s, h) + [6.1, 5.1, 3.8, 3.8, 5.1, 6.1]))
    install(part('Bumper_Fog_Bezel'), bezel, side)
    tint(part('Bumper_Fog_Bezel'), 0.88)
    install(part('Bumper_Fog_Panel'), backing, side)
    tint(part('Bumper_Fog_Panel'), 1.0)
    install(part('Bumper_Fog_Inner_Panel'), inner_panel, side)
    panel = part('Bumper_Fog_Inner_Panel')
    x, h, z = panel.v.T
    tint(panel, 0.86 - 0.74 * slot(-0.5 * (x - 2100) + 0.8660254 * (abs(z) - 600), h))

    # The 2020 insert has a thin blue blade. Its outer end widens as it
    # turns up to meet the black stile, with no free-floating tip.
    s = np.linspace(-197, 176, 91)[:, None]
    bottom = PchipInterpolator(
        [-204, -155, -34, 29, 59, 86, 125, 163], [416, 422, 437, 445, 450, 459, 480, 500]
    )(s)
    width = 4 + 10 * ease(s, -204, -172) + 18 * ease(s, 30, 133)
    d = depth(s, bottom)
    h = bottom + width * np.array([0, 0, 0.05, 0.16, 0.49, 0.79, 0.92, 1, 1, 1, 0])
    offset = np.array([0, 16, 24, 26, 26.6, 26, 24, 19, 10, -1, -1])
    offset = offset * (0.36 + 0.61 * ease(s, -204, -153)) * (1 - 0.27 * ease(s, 118, 163))
    blade = project(s, h, d + offset)
    surfaces = [sheet(blade, (1, 0, 0.6))]
    for end, normal in [(blade[0], (0, 0, -1)), (blade[-1], (0, 0, 1))]:
        surfaces.append(sheet(np.stack((end, np.broadcast_to(end.mean(0), end.shape)), 1), normal))
    install(part('Bumper_Painted_Blade'), surfaces, side)
    tint(part('Bumper_Painted_Blade'), 0.8)

    # Four filleted intake throats share flush crossbars. The old ladder-like
    # rails did not reach the sides of the recess, leaving a gap at both ends.
    def grille(u, h, drop):
        s = 199 - 0.301 * (h - 480) + 100 * u
        d = 8 - 38 * u + 3.5 * np.sin(np.pi * u) + 0.09 * (h - 443) - drop
        d -= 29 * ease(h, 538, 564) + 19 * ease(h, 327, 306)
        d -= 14 * ease(u, 1, 1.30)
        return project(s, h, d)

    channel = []
    for i in range(4):
        # Insets shared by the four ports. Keep exactly matching dimensions
        # along each abutting edge for clean reflections across the slats.
        half = 28.5
        h0 = 346.5 + 2 * i * half
        outer = np.array([[-52, -half], [52, -half], [52, half], [-52, half]])
        ring = []
        for j, c in enumerate(outer):
            u, v = np.sign(c)
            phi = np.linspace(0, np.pi / 2, 7)
            if j % 2 == 0:
                phi = phi[::-1]
            # Move around the quarter arc and continue tangent to the next edge.
            x, y = u * (30 + 5 * np.sin(phi)), v * (15 + 5 * np.cos(phi))
            for a, b in zip(x, y):
                ring.append((a, b, c[0], c[1]))
            nxt = outer[(j + 1) % 4]
            start = np.array([x[-1], y[-1]])
            end = start * np.where(nxt == c, 1, -1)
            for u in np.linspace(0, 1, 13)[1:-1]:
                ring.append((*((1 - u) * start + u * end), *((1 - u) * c + u * nxt)))
        q, k, border, edge = np.array(ring).T[:, :, None]
        u = np.array([0, 0.08, 0.23, 0.45, 0.70, 0.9, 1, 1, 1, 1])
        q, k = border + (q - border) * u, edge + (k - edge) * u
        cut = np.array([0, 0, 0.04, 0.16, 0.45, 1.3, 3.5, 8, 16, 24])
        channel.append(sheet(grille(0.5 + q / 104, h0 + k, cut), (1, 0, 1), wrap=True))
    v = np.linspace(318, 546, 42)[:, None]
    u = np.linspace(-0.20, 1.18, 30)
    for edge, sign in ((0, -1), (1, 1)):
        channel.append(
            sheet(
                grille(
                    edge + sign * np.array([0, 0.05, 0.11, 0.17, 0.22, 0.28]), v, [0, -0.8, -2, -3, 1, 31]
                ),
                (1, 0, 1),
            )
        )
    for end, sign in ((318, -1), (546, 1)):
        channel.append(
            sheet(
                grille(
                    np.linspace(-0.28, 1.28, 41)[:, None],
                    end + sign * np.array([0, 5, 13, 24]),
                    [0, -1, -2, 18],
                ),
                (1, 0, 1),
            )
        )
    install(part('Bumper_Intake_Channel'), channel, side)
    tint(part('Bumper_Intake_Channel'), 0.49)
    install(part('Bumper_Intake_Duct'), [sheet(grille(u, v, 23), (1, 0, 1))], side)
    tint(part('Bumper_Intake_Duct'), 0.42)


def fog_lamp(parts, side, suffix):
    """Flat LED shutter and divided parabola inside the retained circular cover."""

    def lamp(k):
        return parts['Front_Fog_Lamp_' + k + suffix]

    def project(x, y, z):
        x, y, z = np.broadcast_arrays(x, y, z)
        return np.stack((2025 + 0.993 * x - 0.12 * z, 364 + y, 721 + 0.12 * x + 0.993 * z), -1)

    def spin(profile):
        phase = np.arange(72)[:, None] * np.pi / 36
        d, r = np.array(profile).T
        return sheet(project(d, r * np.sin(phase), r * np.cos(phase)), (1, 0, 0), wrap=True)

    # The front studio photos show straight cutoffs across each reflector.
    chrome = [spin([(-26, 0), (-24, 17), (-18, 24), (-9, 33), (-6, 35), (-1, 37), (1, 39)])]
    dark = []
    for sign in (-1, 1):
        z = np.linspace(-33, 33, 27)[:, None]
        h = sign * np.array([14, 14.4, 15, 16, 17, 17.4, 18])
        dark.append(sheet(project([-18, 0, 2, 2, 2, 0, -12], h, z), (1, 0, 0)))
        chrome.append(
            sheet(project([-14, -2, 1, -1, -12], sign * np.array([13, 13.2, 13.5, 13.8, 14]), z), (1, 0, 0))
        )
    for i in range(-2, 3):
        y = np.linspace(-13, 13, 9)[:, None]
        z = 10 * i + np.linspace(-4.9, 4.9, 10)
        d = -11 - 5 * (1 - ((z - 10 * i) / 5) ** 2) + 0.012 * y * y
        chrome.append(sheet(project(d, y, z), (1, 0, 0)))
    install(lamp('Reflector'), chrome, side)
    install(lamp('Bezel'), dark, side, keep=True)
    tint(lamp('Reflector'), 0.75)
    for k in ('Lens', 'Projector', 'Reflector', 'Bezel'):
        p = lamp(k)
        p.v = (p.v - [2025, 364, side * 721]) * 0.84 + [1998, 369, side * 715]


def grille(parts):
    """Close the radiator opening behind the mesh, including below the emblem."""

    def part(key):
        return parts['Front_Grille_' + key]

    def skin(x, y, z, direction=(1, 0, 0)):
        return sheet(np.stack(np.broadcast_arrays(x, y, z), -1), direction)

    z = np.linspace(-360, 360, 97)[:, None]
    x0 = 2195 - 0.00036 * z * z
    # Return from the chin all the way to the radiator. Previously the grille
    # ended over an open gap, revealing the body and floor from above.
    x = x0 + np.array([-65, -24, -14, 0, 12, 18])
    h = 536 + 0.000078 * z * z
    apron = [skin(x, h + np.array([2, 2, 1, 0, 0, -1]), z, (0, 1, 0))]
    apron.append(skin(x0 + np.array([-65, -64, -63]), h + np.array([-51, 1, 125]), z))
    apron.append(skin(x0 + np.array([16, 17, 20, 20]), h + np.array([-41, -19, -3, 0]), z))
    apron.append(skin(x0 + np.array([15, 21, 30, 39]), h + np.array([-0.8, -0.4, -1, -4]), z, (0, 1, 0)))
    # Seal the ends of the upper opening, where the oblique sightline
    # previously reached a narrow strip of blue paint behind the grille.
    for sign in (-1, 1):
        h = np.linspace(521, 624, 14)[:, None]
        x = np.linspace(2080, 2199, 12) - 44 * ease(h, 563, 615)
        zedge = 350 + 0.30 * (h - 558) - 0.065 * (x - 2150)
        apron.append(skin(x, h, sign * zedge, (0, 0, -sign)))
    z = np.linspace(-335, 335, 57)[:, None]
    x = 2186 - 0.00044 * z * z
    apron.append(skin(x + [0, 3, -4, -27], [637, 661, 677, 703], z))
    install(part('Backing'), apron, keep=True)
    grille_mesh(part('Mesh'), lower=False)
    grille_mesh(part('Lower_Mesh'), lower=True)
    # Back the leading edge and the center joint with a continuous molded
    # web. It also seats the lower row of the mesh into the painted surround.
    y = np.linspace(422, 501, 13)[:, None]
    z = np.linspace(-144, 144, 43)
    install(part('Frame'), [skin(2237 - 0.00025 * z * z - 0.08 * (y - 465), y, z)], keep=True)
    # The silver TYPE glyphs in the JP front closeup are slightly wider
    # than the red R. Seat them on a common raised black carrier.
    p = part('Badge_Type')
    p.v[:, 2] = -250 + 2.45 * (p.v[:, 2] + 249.43)
    p.v[:, 1] = 578 + 1.52 * (p.v[:, 1] - 578.5)
    p.v[:, 0] += 15 + 0.18 * (p.v[:, 2] + 220)
    p = part('Badge_TypeR')
    p.v[:, 2] = -251 + 1.17 * (p.v[:, 2] + 251.19) - 0.18 * (p.v[:, 1] - 577)
    p.v[:, 0] += 6 + 0.18 * (p.v[:, 2] + 271)
    tint(p, 1)
    profiles = []
    for outer, left, bottom, top in [(-252, -184, 575, 592), (-307, -247, 574, 608)]:
        u = np.linspace(0, 1, 11)[:, None]
        offs = np.array([0, 0, -0.5, -1.5, -1.5, -0.5, 0, 0])
        z = left + (outer - left) * u + offs
        y = np.array([bottom, bottom, bottom + 0.4, bottom + 1, bottom + 2, top - 1, top, top])
        x = 2190 + 0.18 * (z + 220) + np.array([-24, -2, -1, 0, 0, 0, -2, -24])
        panel = np.stack(np.broadcast_arrays(x, y, z), -1)
        profiles.append(sheet(panel, (1, 0, 0)))
        for edge in (panel[0], panel[-1]):
            profiles.append(sheet(np.stack([edge, np.broadcast_to(edge.mean(0), edge.shape)], 1)))
    install(part('Emblem_Base'), profiles, keep=True)
    # The inlet net must end below the painted lip, even with the hood raised.
    p = parts['Hood_Scoop_Mesh']
    p.v[:, 2] *= 0.94
    p.v[:, 0] -= 8


def grille_mesh(part, lower):
    """Press both sets of narrow diamond ribs into the curved grille surround."""
    if lower:
        limit = PchipInterpolator([222, 250, 265, 321, 353, 372, 403], [418, 413, 403, 352, 335, 356, 385])
        base, end, pitch = 222, 403, 25.5
    else:
        limit = PchipInterpolator([523, 567, 624, 654], [342, 360, 382, 390])
        base, end, pitch = 523, 654, 23.2
    ribs = []
    # The front of each rib is slightly convex. Its side walls are much
    # darker, avoiding a continuous bright stripe at grazing angles.
    for sign in (-1, 1):
        for intercept in np.arange(base - 216, end + 220, pitch):
            z = np.linspace(-419, 419, 155)
            y = intercept + 0.479 * sign * z
            ok = (y >= base) & (y <= end) & (abs(z) < limit(y))
            if ok.sum() < 2:
                continue
            z, y = z[ok, None], y[ok, None]
            y = y + np.array([-1.9, -1.85, -1.55, -0.92, 0.92, 1.55, 1.85, 1.9])
            if lower:
                x = 2211 - 0.00015 * z * z - 0.0016 * (y - 308) ** 2
            else:
                x = 2189 - 0.00036 * z * z + 0.036 * (y - 585)
            x = x - np.array([10, 3, 1, 0.1, 0.1, 1, 3, 10])
            rib = np.stack(np.broadcast_arrays(x, y, z), -1)
            ribs.append(sheet(rib, (1, 0, 0)))
    install(part, ribs)
    tint(part, 0.28 + 0.69 * ease(part.n[:, 0], 0.26, 0.94))


def apron(car, parts):
    """Model the front bumper cover as one crown between the fog apertures."""
    p = parts['Front_Bumper_Cover']
    x, y, z = p.v.T
    z = abs(z)

    # Set the former front skin back under the new pressing. Leave the
    # original hem where it doubles back into each fog aperture.
    def lower(z):
        return PchipInterpolator(
            [0, 180, 285, 318, 330, 340, 355, 393, 428, 448, 480, 520],
            [387, 387, 388, 389, 391, 394, 405, 445, 484, 501, 509, 515],
        )(z)

    def upper(z):
        return PchipInterpolator(
            [0, 160, 243, 282, 312, 345, 380, 410, 461, 520],
            [479, 479, 481, 486, 499, 517, 540, 556, 565, 574],
        )(z)

    def crown(z, h):
        # Match the adjoining painted face in the outer third of each section.
        v = (h - 431) / 50
        return (
            2260.7
            - 0.00025 * z * z
            - 3.8 * v
            - 4.65 * v * v
            + 2.8 * ease(z, 90, 234) * ease(z, 459, 365)
            + 10 * ease(z, 360, 450) * ease(h, 540, 475)
        )

    region = ease(z, 492, 435) * ease(y, 344, 383) * ease(y, upper(z) + 18, upper(z) - 26)
    p.v[:, 0] -= 10 * region
    # Smooth the horizontal edge of each lower air dam. Keep the fin,
    # wheel opening and the receding rear edge of the bumper unchanged.
    x, y, z = p.v.T
    sgn = np.sign(z)
    s = -0.5 * (x - 2100) + 0.8660254 * (abs(z) - 600)
    d = 0.8660254 * (x - 2100) + 0.5 * (abs(z) - 600)
    m = ease(s, -266, -183) * ease(s, 338, 217) * ease(y, 363, 320) * ease(y, 205, 252)
    ds = (s + 63) / 310
    h = y - 275
    desired = 43 - 18 * ds**2 - 0.09 * h - 0.009 * h * h
    w = m * ease(d, desired - 22, desired - 7)
    # Preserve the underside bevel through Draco coordinate quantization.
    delta = (desired - d) * w * (0.84 + 0.16 * ease(y, 256, 265))
    p.v[:, 0] += 0.8660254 * delta
    p.v[:, 2] += 0.5 * sgn * delta
    g = 36 * ds / 310
    direction = unit(np.c_[0.8660254 - 0.5 * g, 0.09 + 0.018 * h, sgn * (0.5 + 0.8660254 * g)])
    w = 0.96 * w * ease(np.sum(direction * p.n, axis=1), 0.29, 0.89)
    p.n = unit(p.n + (direction - p.n) * w[:, None])

    z = np.linspace(-509, 509, 239)[:, None]
    r = abs(z)
    u = np.r_[0, 0.008, 0.024, np.linspace(0.06, 0.94, 15), 0.98, 1]
    lo, hi = lower(r), upper(r)
    h = lo + (hi - lo) * u
    x = crown(r, h)
    x -= 1.8 * ease(u, 0.04, 0) + 16 * ease(u, 0.84, 1)
    x -= 22 * ease(r, 444, 509)
    v = np.stack(np.broadcast_arrays(x, h, z), -1)
    skirt = v[:, 0, None, :] + np.array([[0, 0, 0], [-1.2, -0.4, 0], [-4, -0.4, 0], [-22, 2, 0], [-38, 8, 0]])
    front = sheet(v, (1, 0, 0))
    surfaces = [front, sheet(skirt, (0, -1, 0))]
    # Keep the existing shading on the original wings. The new pressed
    # surface has its own falloff along the upper and lower folds.
    ext = p.prim['extensions'][DRACO]
    old = DracoPy.decode(bytes(car.blobs[ext['bufferView']]))
    colors = next(a['data'] for a in old.attributes if a['unique_id'] == ext['attributes']['COLOR_0'])
    front_start = len(p.v)
    skirt_start = front_start + len(front[0])
    install(p, surfaces, keep=True)
    colors = np.vstack((colors, np.full((len(p.v) - front_start, 3), 255, 'u1')))
    x, y, z = p.v.T
    r = abs(z)
    # The upper ends of the bridge and the two side panels meet on the
    # same tangent. Apply it on the turned edge of each fog pocket as well.
    side = ease(r, 333, 455)
    fold = 485 + 0.22 * (r - 360)
    direction = unit(
        np.c_[
            np.ones_like(x), 0.058 + 0.0021 * (y - 411) + 0.28 * side, np.sign(z) * (0.0005 * r + 0.19 * side)
        ]
    )
    weight = ease(r, 333, 413) * ease(r, 562, 495) * ease(y, fold - 45, fold - 12) * ease(y, 598, 555)
    weight *= ease(p.n[:, 0], 0.18, 0.61) * ease(x, crown(r, y) - 49, crown(r, y) - 21)
    weight[front_start:skirt_start] = np.maximum(
        weight[front_start:skirt_start],
        (ease(r, 375, 438) * ease(y, fold - 37, fold - 9))[front_start:skirt_start],
    )
    p.n = unit(p.n + (direction - p.n) * weight[:, None])
    colors = np.rint(colors * (1 - weight[:, None]) + 249 * weight[:, None]).astype('u1')
    edge = upper(r) - y
    light = 0.80 + 0.17 * np.maximum(ease(edge, 0, 21), ease(r, 362, 437))
    colors[front_start:skirt_start] = (255 * light[front_start:skirt_start, None]).astype('u1')
    colors[skirt_start:] = 176
    p.colors = colors
    # A shallow black return under the grille conceals the otherwise open
    # center seam between the two halves of its molded frame.
    z = np.linspace(-125, 125, 65)[:, None]
    h = np.array([468, 469, 471, 475, 482, 493, 505, 514, 520])
    x = np.array([2240, 2250, 2253, 2254, 2252, 2249, 2245, 2242, 2238]) - 0.00014 * z * z
    x -= 12 * ease(abs(z), 8, 42) + 9 * ease(h, 476, 493)
    v = np.stack(np.broadcast_arrays(x, h, z), -1)
    install(parts['Front_Grille_Frame'], [sheet(v, (1, 0, 0))], keep=True)

    # Keep the vertical wall behind the lower blue bumper lip. The two
    # originally touched, exposing a dotted black line across the paint.
    splitter = parts['Front_Splitter']
    x, y, z = splitter.v.T
    reach = ease(abs(z), 405, 462) * ease(abs(z), 862, 800) * ease(y, 231, 275)
    splitter.v[:, 0] -= 14 * reach


def shoulder(v):
    """Bring the shoulders and their inserts forward as one continuous section.

    In studio views 04 and 14 the far intake is 4–7 pixels inside the profile
    at 1920px. The adjacent 03/05 views constrain the two ends of the step.
    Fade the offset to zero before the lamp and the lower splitter.
    """
    x, y, z = v.T
    r = abs(z)
    start = 368 - 91 * ease(r, 471, 712)
    weight = ease(y, start, start + 52) * ease(y, 612, 501) * ease(x, 1710, 1974) * ease(r, 242, 392)
    reach = 17 + 10 * ease(r, 448, 684) * ease(y, 392, 496)
    outboard = ease(r, 782, 877) * ease(y, 394, 494)
    dx = weight * reach * (1 - 0.56 * outboard)
    dz = weight * np.sign(z) * (3 + 4 * ease(r, 579, 820) - 10 * outboard)
    return np.c_[dx, 0 * x, dz]


def apply(car):
    parts = {p.name.removeprefix('Civic_'): p for p in car}
    for side, suffix in [(-1, '_L'), (1, '_R')]:
        headlights(car, parts, side, suffix)
        pocket(parts, side, suffix)
        fog_lamp(parts, side, suffix)
    grille(parts)
    apron(car, parts)
    for name, p in parts.items():
        if name.startswith(('Front_Bumper_', 'Front_Fog_Lamp_', 'Front_Grille_Lower')):
            original = p.n
            warp(p, shoulder)
            # Retain the styling normals through the shoulder and the
            # aperture returns. Only part of the angular change takes
            # effect on these surfaces, which already turn sharply.
            p.n = unit(0.69 * original + 0.31 * p.n)
