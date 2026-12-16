"""Cabin display graphics and physical dash trim based on the 2020 US Touring.

The speed, rev scale and centre stack are static illustrations. Buttons have
depth but do not change the radio or operate the car.
"""
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from detail import add_part
from wheels import _join, _normals, _strip

BLACK = 'Mat_Aero_Matte_Black'
SATIN = 'Cabin | darksteel'
SILVER = 'Mat_Cabin_Brushed_Aluminum'
SCARLET = 'Mat_Brake_Caliper_Red'
DASH = 'Mat_Interior_Dash_SoftTouch'
RED = '#f32037'
WHITE = '#f6f7fc'


def _text(draw, xy, string, size, color=WHITE, bold=False):
    name = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    draw.text(xy, string, font=ImageFont.truetype(name, size), fill=color, anchor='mm')


def _cluster():
    im = Image.new("RGB", (1536, 544), '#08090d')
    d = ImageDraw.Draw(im)
    for side in (-1, 1):
        a = 768 + side * 350
        d.line([(768 + side * 84, 42), (a, 65), (768 + side * 475, 94)], fill=RED, width=7)
        d.line([(768 + side * 475, 108), (768 + side * 364, 504)], fill='#50535e', width=9)
        for j in range(25):
            t = np.radians(9 + 2.96 * j)

            def xy(r):
                return (768 + side * (424 + r * np.sin(t)), 478 - r * np.cos(t))

            d.line([xy(259), xy(294)], fill=RED if j > 20 else '#48505c', width=8)
            d.line([xy(248), xy(254)], fill=WHITE, width=7)
        _text(d, (768 + side * 458, 237), 'H' if side < 0 else 'F', 35, bold=True)
        _text(d, (768 + side * 626, 441), 'C' if side < 0 else 'E', 35, bold=True)
        _text(d, (768 + side * 523, 369), 'TEMP' if side < 0 else 'FUEL', 25)
    for i in range(81):
        a = np.radians(-195 + 2.625 * i)

        def xy(r):
            return 768 + np.cos(a) * r, 376 + np.sin(a) * r

        color = RED if i >= 68 else WHITE
        d.line([xy(272 if i % 10 == 0 else 284), xy(301)], width=6 if i % 10 == 0 else 4, fill=color)
        if i % 10 == 0:
            _text(d, xy(243), str(i // 10), 35, color, bold=True)
        if i == 8:
            d.line([xy(211), xy(302)], width=8, fill='#ffdc61')
    for radius, width, color in [(306, 6, '#a3b2ce'), (264, 4, RED)]:
        d.arc((768 - radius, 376 - radius, 768 + radius, 376 + radius), 165, 375, fill=color, width=width)
    _text(d, (768, 189), '×1000 r/min', 19)
    _text(d, (768, 270), '0', 105, WHITE, True)
    _text(d, (855, 297), 'mph', 28)
    _text(d, (768, 386), 'TYPE R', 42, RED, True)
    _text(d, (768, 463), 'SPORT', 24, WHITE, True)
    return im


def _radio():
    im = Image.new("RGB", (1000, 514), '#090a0d')
    d = ImageDraw.Draw(im)
    for y in range(14, 490):
        k = 0.5 + 0.5 * np.cos((y - 310) * np.pi / 188)
        d.line((166, y, 974, y), fill=(int(23 + 54 * k), 13, 18))
    for j, title in enumerate(['HOME', 'MAP', 'AUDIO', 'PHONE', 'BACK']):
        y = 52 + 69 * j
        d.line((23, y + 27, 142, y + 27), fill='#b9bcca', width=3)
        _text(d, (85, y), title, 21)
    _text(d, (83, 390), 'VOL', 16)
    _text(d, (267, 49), 'AUDIO', 24, WHITE, True)
    _text(d, (888, 49), '12:48', 28, WHITE)
    d.rectangle((168, 79, 975, 84), fill=RED)
    d.ellipse((230, 119, 380, 269), outline=RED, width=8)
    _text(d, (305, 194), 'FM', 52, RED, True)
    _text(d, (585, 186), '102.9', 76, WHITE, True)
    _text(d, (760, 204), 'MHz', 30)
    for i, title in enumerate(['Scan', '‹   Tune   ›', '‹   Seek   ›']):
        x = 185 + 261 * i
        d.rectangle((x, 312, x + 255, 388), fill='#771829', outline='#e33d53', width=3)
        _text(d, (x + 126, 350), title, 29)
    for i, title in enumerate(['87.9', '90.1', '94.1', '98.3', '102.9', '106.1']):
        x = 186 + i * 130
        d.rectangle(
            (x, 411, x + 122, 472), fill='#aa2033' if i == 4 else '#45151b', outline='#e54352', width=2
        )
        _text(d, (x + 61, 443), title, 23)
    return im


def _display(car, p, image, x, y, z, width, height, tilt):
    # Existing display materials each own one image. Keep the texture indices
    # stable, lighting only the pixels of the display, never its entire face.
    mat = car.doc['materials'][p.prim['material']]
    tex = mat['pbrMetallicRoughness']['baseColorTexture']['index']
    entry = car.doc['images'][car.doc['textures'][tex]['source']]
    stream = BytesIO()
    image.save(stream, format='PNG')
    car.blobs[entry['bufferView']] = stream.getvalue()
    entry['name'] = p.name.removeprefix('Civic_')
    mat.update(emissiveTexture=dict(index=tex), emissiveFactor=[0.78, 0.78, 0.78])
    mat['pbrMetallicRoughness'].update(baseColorFactor=[0.16, 0.16, 0.16, 1], roughnessFactor=0.46)
    u, v = p.uv.astype(float).T
    h = (0.5 - v) * height
    p.v = np.c_[x + h * tilt, y + h, z + (u - 0.5) * width]
    p.n[:] = np.array([-1.0, tilt, 0.0]) / np.hypot(1.0, tilt)


def _trim(x, y, z, width, height, depth, radius=2, tilt=0, ring=0):
    # Rounded rectangular bezel with a rolled edge. Positive x faces the road.
    q = np.concatenate([np.linspace(k, k + 0.5, 8) * np.pi for k in (0, 0.5, 1, 1.5)])
    c, s = np.cos(q), np.sin(q)
    dx = np.repeat([1, -1, -1, 1], 8)
    dy = np.repeat([1, 1, -1, -1], 8)
    radius = min(radius, width * 0.49, height * 0.49)
    corner = min(radius * 0.5, 1.65, depth * 0.26, ring * 0.42 if ring else 2.0)
    section = [(depth, 0), (corner, 0), (0.18 * corner, 0.38 * corner), (0, corner)]
    if ring:
        section.extend([(0, ring - 0.3 * corner), (0.45 * corner, ring), (depth, ring)])
    else:
        section.extend([(0, 0.71 * radius)])
    rows = []
    for dist, inset in section:
        r = max(min(0.52, 0.065 * min(width, height)), radius - inset)
        h = dy * (height * 0.5 - inset - r) + r * s
        w = dx * (width * 0.5 - inset - r) + r * c
        rows.append(np.c_[x + dist + h * tilt, y + h, z + w])
    v, f = _strip(np.stack(rows), closed=bool(ring))
    f = f[:, ::-1]
    if not ring:
        lo = len(v) - len(q)
        front = np.array([[len(v), lo + j, lo + (j + 1) % len(q)] for j in range(len(q))])
        v = np.vstack((v, [x, y, z]))
        f = np.vstack((f, front))
    return v, f


def _cluster_hood():
    # A sweeping cowl tucked behind the gauges, with a folded lower edge.
    a = np.linspace(-1, 1, 73)
    z = a * 185
    shape = 1023 - 18 * a * a - 60 * abs(a) ** 8
    sections = []
    for dx, h in [
        (0, -9),
        (-3, -8),
        (-4, -5),
        (-3, -2),
        (0, 0),
        (5, 1),
        (24, 2),
        (135, -14),
        (213, -43),
        (261, -89),
    ]:
        sections.append(np.c_[520 + dx + 32 * a * a, shape + h, -365 + z])
    v, f = _strip(np.stack(sections), loop=False)
    return v, f[:, ::-1]


def apply(car):
    by = {p.name: p for p in car}
    dash = by['Civic_Dashboard']
    # Drop the old rectangular cluster box, whose front edge obscured both
    # the display and the steering rim. Preserve the lower dash and glovebox.
    old = dash.v[dash.f]
    keep = (old[:, :, 1].max(1) < 945) & ~((old[:, :, 1].min(1) > 865) & (old[:, :, 2].max(1) < -135))
    ids, faces = np.unique(dash.f[keep], return_inverse=True)
    dash.v, dash.n, dash.uv, dash.f = dash.v[ids], dash.n[ids], dash.uv[ids], faces.reshape(-1, 3)
    _display(car, by['Civic_GaugeCluster'], _cluster(), 531, 951, -365, 323, 115, 0.125)
    _display(car, by['Civic_Infotainment_Screen'], _radio(), 507, 788, 0, 202, 105, 0.085)

    def install(name, mat, *meshes):
        v, f = _join(*meshes)
        add_part(car, dash, 'Civic_' + name, mat, v, _normals(v, f), f)

    install(
        'GaugeCluster_Binnacle', DASH, _cluster_hood(), _trim(538, 945, -365, 356, 139, 112, 27, 0.125)
    )
    install('GaugeCluster_Visor', BLACK, _trim(518, 951, -365, 348, 130, 39, 22, 0.125, 12))
    install('GaugeCluster_Rim', SATIN, _trim(516, 951, -365, 349, 132, 5, 21, 0.125, 2.4))
    # Centre fascia and start key. Each finish stays attached to the dashboard
    # when the cabin separates into its assemblies in the viewer.
    install('Infotainment_Bezel', BLACK, _trim(510, 788, 0, 224, 132, 20, 10, 0.085, 10))
    install('Infotainment_Keyline', SILVER, _trim(508, 788, 0, 226, 133, 4, 10, 0.085, 1.7))
    install('Infotainment_Volume', SILVER, _trim(490, 751, -84, 18, 18, 18, 9))
    install('Infotainment_Knob', BLACK, _trim(489, 751, -84, 14, 14, 4, 7))
    install('Dashboard_Start_Switch', SATIN, _trim(519, 785, -151, 50, 50, 65, 24))
    install('Dashboard_Start_Ring', SILVER, _trim(515, 785, -151, 43, 43, 6, 21, ring=4))
    install('Dashboard_Start_Button', SCARLET, _trim(513, 785, -151, 34, 34, 11, 17))
    install('Dashboard_Centre_Vent_Web', BLACK, _trim(510, 906, 0, 28, 54, 49, 6))
    install('Dashboard_Hazard_Switch', SATIN, _trim(507, 907, 0, 23, 34, 6, 3))
    # Open red warning triangle and individual satin vane adjusters.
    v = np.array([[504.8, 913, 0], [504.8, 903, 6], [504.8, 903, -6]])
    install('Dashboard_Hazard_Triangle', SCARLET, _strip(np.stack([v, v * 0.59 + v.mean(0) * 0.41])))
    install(
        'Dashboard_Vent_Adjusters',
        SILVER,
        *[_trim(509, 909, z, 31, 5, 15, 2) for z in (-615, -69, 69, 615)]
    )
    install(
        'Dashboard_Vent_Bezels',
        SATIN,
        *[_trim(516, 909, z, w, 64, 43, 10, ring=4) for z, w in [(-618, 169), (0, 261), (618, 169)]]
    )
    install(
        'Dashboard_Red_Piping',
        SCARLET,
        _trim(516, 945, 19, 313, 4.7, 10, 2),
        _trim(516, 945, -617, 152, 4.7, 10, 2),
        _trim(527, 846, 411, 541, 4, 43, 2),
    )
    install('Climate_Console', SATIN, _trim(529, 710, 0, 225, 19, 38, 4))
    install('Climate_Selectors', BLACK, *[_trim(520, 710, z, 45, 17, 12, 2) for z in [-70, -23, 23, 70]])
    install('Climate_Indicators', SILVER, *[_trim(519, 710, z, 12, 2, 4, 1) for z in [-70, -23, 23, 70]])
    # Roll the dash brow over the centre vents. The ends taper into the
    # passenger fascia and meet the woven garnish under the vent openings.
    install(
        'Dashboard_Brow',
        DASH,
        _trim(520, 944, -612, 172, 18, 151, 8),
        _trim(520, 944, 19, 322, 18, 151, 8),
        _trim(534, 913, 163, 74, 75, 91, 9),
        _trim(531, 941, 394, 489, 11, 101, 5),
    )
    install(
        'Dashboard_Carbon_Insert',
        'Mat_Carbon_Fiber.001',
        _trim(526, 896, 370, 409, 84, 38, 10),
        _trim(526, 857, -616, 156, 32, 39, 6),
    )
    install(
        'Dashboard_Deep_Return',
        BLACK,
        _trim(553, 799, 0, 281, 188, 85, 18),
        _trim(543, 685, 0, 247, 85, 84, 12),
        _trim(601, 603, -395, 489, 239, 135, 49),
        _trim(600, 609, 389, 490, 240, 136, 51),
    )
    install('Dashboard_Glovebox', DASH, _trim(587, 662, 378, 468, 210, 39, 26))
    install('Dashboard_Glovebox_Latch', BLACK, _trim(581, 732, 378, 84, 16, 13, 7))
    install(
        'Dashboard_Kick_Panels',
        'Mat_Black_Duct',
        *[_trim(612, 448, side * 680, 65, 461, 338, 14) for side in (-1, 1)],
        _trim(919, 373, 0, 1388, 328, 28, 21)
    )
    # Three forward shift gates and a short reverse gate, wrapped onto the
    # conical top of the original aluminium knob.
    lines = []

    def stroke(points):
        for (x1, y1), (x2, y2) in zip(points, points[1:]):
            t = np.linspace(0, 1, 7)
            x = x1 + t * (x2 - x1)
            y = y1 + t * (y2 - y1)
            r = np.hypot(x, y)
            h = 722.39 - 0.537 * np.maximum(r - 2, 0)
            a = np.arange(8) * np.pi / 4
            along = np.c_[y, h, x]
            tangent = np.gradient(along, axis=0)
            nx = np.cross(tangent, [0.0, 1.0, 0.0])
            nx /= np.linalg.norm(nx, axis=1)[:, None]
            ny = np.cross(tangent, nx)
            ny /= np.linalg.norm(ny, axis=1)[:, None]
            path = along[:, None, :] + 0.365 * (
                nx[:, None, :] * np.cos(a)[None, :, None] + ny[:, None, :] * np.sin(a)[None, :, None]
            )
            lines.append(_strip(path + [326, 0, 25]))

    stroke([(-10, 0), (9.5, 0), (9.5, -4)])
    for col in (-10, -3.5, 3):
        stroke([(col, -4.5), (col, 4.5)])
    glyphs = ['258', '678543012', '678545210', '634528', '876345210', '8763012543', '036785342']
    for i, coords in enumerate(glyphs):
        x = [-10, -3.5, 3, 9.5][i // 2]
        y = 7.65 if i % 2 == 0 and i < 6 else -7.65
        stroke([(x + (int(q) % 3 - 1) * 1.12, y + (int(q) // 3 - 1) * 1.69) for q in coords])
    v, f = _join(*lines)
    add_part(car, by['Civic_Shifter'], 'Civic_Shifter_Pattern', SCARLET, v, _normals(v, f), f)
