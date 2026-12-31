"""CC850 engine fittings. Coordinates are physical millimetres, right-handed Y up."""
from joins import *
from mathutils import Matrix

E = "Pivot_V8_Engine"
P = "Pivot_Drivetrain_Chassis"
X, Y, Z = [Vector(a) for a in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
rubber = mat("Connector EPDM", "#16181c", 0.06, 0.55)
black = mat("Moulded connector", "#20242a", 0.13, 0.37)
ink = mat("Recess black", "#090a0d", 0.04, 0.47)
grey = mat("Polyamide clip", "#4d4d52", 0.18, 0.38)
satin = mat("Satin castings", "#a5a3a0", 0.68, 0.37)
titanium = mat("Passivated titanium", "#8b8880", 0.81, 0.31)
silver = mat("Machined clamp", "#dbdde1", 0.86, 0.218)
zinc = mat("Zinc fastener", "#caae65", 0.74, 0.286)
gold = mat("Anodised reservoir", "#db8a19", 0.76, 0.244)
red = mat("Vermilion enamel", "#e71c0c", 0.28, 0.235)
white = mat("Harness heat shrink", "#e5dfd1", 0.06, 0.48)
orange = mat("Silicone seal", "#dc4819", 0.021, 0.39)
blue = mat("Socket retainer", "#28a49e", 0.22, 0.39)
fibre = mat("Carbon inlet CC850", "#21252a", 0.44, 0.199)
composite = mat("Carbon_twill_CC850", "#171d21", 0.43, 0.27)
steel = mat("Heat stained metal", "#948171", 0.87, 0.31)
copper = mat("Copper lugs", "#b3714b", 0.73, 0.26)
loom = mat("Harness textile braid", "#242429", 0.08, 0.54)
wires = [
    mat("Cable insulation " + str(j), hexcode, 0.058, 0.4)
    for j, hexcode in enumerate(
        [
            "#a4321c",
            "#b19c71",
            "#333a4e",
            "#dbd9cd",
            "#863c35",
            "#455347",
            "#d4a521",
            "#1d2027",
        ]
    )
]
for m in (fibre, composite):
    b = m.node_tree.nodes.get("Principled BSDF")
    b.inputs["Coat Weight"].default_value = 0.79 if m == fibre else 0.48
    b.inputs["Coat Roughness"].default_value = 0.093 if m == fibre else 0.17


def vec(a):
    return Vector(a)


def normalized(d):
    return Vector(d).normalized()


def basis(d):
    u = normalized(d)
    x = u.orthogonal().normalized()
    return x, u.cross(x).normalized()


def curve(points, n=6):
    pts = list(map(Vector, points))
    path = []
    for i, (a, b) in enumerate(zip(pts, pts[1:])):
        va = (b - pts[max(i - 1, 0)]).normalized() * (b - a).length
        vb = (pts[min(i + 2, len(pts) - 1)] - a).normalized() * (b - a).length
        for j in range(n):
            t = j / n
            path.append(a.lerp(b, ease(t)) + (1 - t) * t * ((1 - t) * va - t * vb))
    return path + [pts[-1]]


def pipe(name, pts, r, m=loom, p=E, segments=12, samples=6):
    path = curve(pts, samples)
    tube(p, name + "__", m, path, r, segments)
    return path


def station(path, t):
    # Interpolate by distance so a sleeve always lands on the swept conductor.
    dist = [(b - a).length for a, b in zip(path, path[1:])]
    x = sum(dist) * clip(t)
    for i, length in enumerate(dist):
        if x <= length or i == len(dist) - 1:
            return (
                path[i].lerp(path[i + 1], x / max(length, 0.00001)),
                (path[i + 1] - path[i]).normalized(),
            )
        x -= length


def ring(name, m, c, axis, r, h, p=E, n=24, r2=None):
    c = vec(c)
    a = normalized(axis) * (0.5 * h)
    return cyl(p, name + "__", m, c - a, c + a, r, n, r2)


def stud(name, c, axis, r=4, p=E, m=zinc):
    n = normalized(axis)
    c = vec(c)
    ring(name + "_Flange", titanium, c + n * 0.18 * r, n, r * 1.35, r * 0.44, p, 16)
    ring(name + "_Bolt", m, c + n * 0.62 * r, n, r, 0.735 * r, p, 6)
    ring(name + "_Socket", ink, c + n * 0.993 * r, n, r * 0.56, r * 0.05, p, 6)


def collar(name, c, axis, r, w, p=E):
    n = normalized(axis)
    c = vec(c)
    ring(name, rubber, c, n, r + 1.6, w + 3, p, 32)
    ring(name, silver, c, n, r + 2.35, w, p, 38)
    for sign in (-1, 1):
        torus(
            p,
            name + "_Roll__",
            titanium,
            c + n * sign * (w * 0.48),
            r + 2,
            0.65,
            n,
            34,
            6,
        )
    # Screw barrel and slotted steel band.
    face = Y - n * n.y
    if face.length < 0.05:
        face = X - n * n.x
    face.normalize()
    t = n.cross(face).normalized()
    top = c + face * (r + 4.4)
    ring(name + "_Latch", titanium, top, t, 4.42, 19, p, 14)
    stud(name + "_Latch", top + t * 9.5, t, 3.8, p, silver)
    for k in range(10):
        a = 0.31 + 0.076 * k
        q = c + (face * cos(a) + t * sin(a)) * (r + 2.38)
        cyl(
            p,
            name + "_Notch__",
            grey,
            q - n * (0.274 * w),
            q + n * (0.274 * w),
            0.58,
            5,
        )


def tie(name, path, t, r, w=4, m=rubber, p=E):
    c, d = station(path, t)
    ring(name, m, c, d, r + 0.78, w, p, 16)
    return c, d


def boot(name, path, r, p=E, count=7):
    for j in range(count):
        q = (j + 0.45) / count
        c, d = station(path, q)
        torus(p, name + "__", rubber, c, r * (1.025 - 0.15 * q), r * 0.17, d, 14, 6)


def tag(name, path, t, r, width=12, p=E):
    c, d = tie(name + "_ID", path, t, r, width, white, p)
    for k in (-0.37, -0.29, 0.34):
        ring(name + "_Ink", black, c + k * width * d, d, r + 0.93, 0.62, p, 16)


def signed(x, e):
    return copysign(abs(x) ** e, x)
