"""CC850 trim. Stitch lines are projected onto the assembled leather surfaces."""
from joins import *
from mathutils.bvhtree import BVHTree

shade = mat("Seam shadow", "#792115", 0.01, 0.57)
thread = mat("Contrast thread", "#f28156", 0.012, 0.54)
lining = mat("Stitched piping", "#322d2c", 0.06, 0.53)
seam = mat("Upholstery welt", "#b3321e", 0.015, 0.45)
silver = mat("Console satin", "#a1a0a1", 0.64, 0.27)
graphite = mat("Grille satin", "#17191e", 0.46, 0.32)
amber = mat("Vent datum", "#f05624", 0.21, 0.38, 1, 0.36)
cfrp = mat("Carbon_twill_cockpit", "#17191e", 0.33, 0.27)
matte = mat("Leather grip", "#202125", 0.013, 0.42)


def drape(name):
    obj = bpy.data.objects[name]
    tree = BVHTree.FromPolygons(
        [obj.matrix_world @ q.co for q in obj.data.vertices],
        [tuple(f.vertices) for f in obj.data.polygons],
    )

    def cast(src, normal, lift):
        p = tree.ray_cast(v(src), -v(normal).normalized())[0]
        if p is None:
            return
        return Vector((p.x, p.z, -p.y)) * 1000 + Vector(normal) * lift

    return cast


def stitch(p, name, m, pts, spacing=4.2, r=0.34):
    # Discrete stitches with their own section save shadow and specular detail
    # at near focus, including on the curved rail around the driver's hand.
    verts = []
    faces = []
    offset = 0
    for a, b in zip(pts, pts[1:]):
        a, b = Vector(a), Vector(b)
        span = b - a
        if not span.length:
            continue
        axis = span.normalized()
        radial = axis.orthogonal().normalized() * r
        perpendicular = axis.cross(radial)
        while offset < span.length:
            q = a + axis * offset
            j = len(verts)
            for k in (0, spacing * 0.66):
                verts.extend(
                    q
                    + axis * k
                    + radial * cos(tau * i / 5)
                    + perpendicular * sin(tau * i / 5)
                    for i in range(5)
                )
            for i in range(5):
                h = (i + 1) % 5
                faces.append((j + i, j + h, j + h + 5, j + i + 5))
            offset += spacing
        offset -= span.length
    if verts:
        mesh(p, name, m, verts, faces, True)


def sew(name, p, projection, lines, trim, r, width):
    for linepts in lines:
        segment = []
        for start, normal in linepts:
            hit = projection(start, normal, width)
            if hit is None or segment and (hit - segment[-1]).length > 14:
                if len(segment) > 5:
                    tube(p, name, trim, segment, r, 6)
                segment = []
            if hit is not None:
                segment.append(hit)
        if len(segment) > 5:
            tube(p, name, trim, segment, r, 6)


def seats(s, suffix):
    z = s * 345
    cast = drape("Seat_Cushion_" + suffix)
    for k in range(-3, 4):
        for delta, radius, lift, m in [
            (0, 1.43, -0.44, shade),
            (-1.85, 0.89, 0.12, seam),
            (1.85, 0.89, 0.12, seam),
        ]:
            # At the back of the cushion the centre pleats curve around the hip pad.
            linepts = [
                (
                    (x, 794, z + k * (34 + 5.4 * ease((x + 247) / 250)) + delta),
                    (0, 1, 0),
                )
                for x in vals(-281, 122, 104)
            ]
            sew("Seat_Cushion_Pleat__", C, cast, [linepts], m, radius, lift)
        pts = [
            cast(
                (x, 794, z + k * (34 + 5.4 * ease((x + 247) / 250)) + 3.15),
                (0, 1, 0),
                0.44,
            )
            for x in vals(-237, 102, 122)
        ]
        stitch(
            C,
            "Seat_Cushion_Thread__",
            thread,
            [q for q in pts if q is not None],
            4,
            0.32,
        )
    for n, lo, hi, dz in [
        ("Lumbar", 303, 465, 111),
        ("Spine", 502, 692, 29),
        ("Shoulder", 486, 688, 54),
    ]:
        cast = drape("Seat_" + n + "_Pad_" + suffix)
        for side in (-1, 1):
            if n == "Shoulder":
                mid = z + side * 152
            else:
                mid = z
            for y in vals(lo + 24, hi - 14, 4):
                linepts = [
                    ((420, y + side * ((u - mid) * 0.37), u), (1, 0, 0))
                    for u in vals(mid, mid + side * dz, 38)
                ]
                sew("Seat_Chevron__", C, cast, [linepts], seam, 1.06, -0.31)
            pts = [
                cast((450, y, mid + side * dz * 0.84), (1, 0, 0), 0.58)
                for y in vals(lo, hi, 116)
            ]
            stitch(
                C,
                "Seat_Pad_Thread__",
                thread,
                [q for q in pts if q is not None],
                4.6,
                0.36,
            )
    cast = drape("Seat_Headrest_Pad_" + suffix)
    for side in (-1, 1):
        pts = [
            cast((232, y, z + side * 53), (1, 0, 0), 0.24) for y in vals(795, 928, 77)
        ]
        stitch(
            C,
            "Seat_Head_Thread__",
            thread,
            [q for q in pts if q is not None],
            4.3,
            0.47,
        )
    # The inner rail of the seat carries the belt receptacle and its release.
    box(
        C,
        "Belt_Anchor_Base__",
        graphite,
        (-190, 295, s * 151),
        (51, 63, 38),
        9,
        (0, 0.03, 0.18),
    )
    box(
        C,
        "Belt_Anchor_Release__",
        mat("Safety catch", "#b00907", 0.05, 0.34),
        (-195, 328, s * 151),
        (36, 9, 24),
        3,
        (0, 0.03, 0.18),
    )
    tube(
        C,
        "Belt_Anchor_Loop__",
        lining,
        [(-193, 258, 151 * s), (-183, 238, 140 * s), (-169, 203, 140 * s)],
        10,
        9,
    )


def door(s, tag):
    p = "Pivot_Door_" + tag
    # Padded armrest, twin edge seams and an inset release escutcheon.
    red = mat("Vermilion leather", "#df4621", 0.02, 0.41)

    def uphol(u, v, d=0):
        x = 23 + u * 151
        y = 421 + 20 * u + v * (22 - 8 * u * u)
        z = s * (673 + 8 * u - 10 * sin(pi * (u + 1) * 0.5) + 3 * v * v + d)
        return x, y, z

    path = loop2(0, 0, 1, 1, 0.76, 70)
    skin(
        p,
        "Door_Elbow_Pad",
        red,
        [
            [uphol(u * k, v * k, h) for u, v in path]
            for k, h in [
                (0.002, -2),
                (0.46, -1.7),
                (0.82, -0.7),
                (0.94, 2),
                (1, 7),
                (1, 16),
                (0.96, 28),
                (0.8, 40),
            ]
        ],
    )
    tube(
        p,
        "Door_Elbow_Welt",
        shade,
        [uphol(u * 0.96, v * 0.96, 3) for u, v in path],
        1.2,
        8,
        True,
    )
    stitch(
        p,
        "Door_Handle_Stitch",
        thread,
        [uphol(u * 0.858, v * 0.858, -0.14) for u, v in path],
        4.8,
        0.47,
    )
    for side in (-1, 1):
        cast = drape("Door_Handle_pad" + (".001" if tag == "R" else ""))
        pts = [
            cast((x, 578 + side * 14, 0), (0, 0, -s), 0.4) for x in vals(-285, 255, 140)
        ]
        stitch(
            p,
            "Door_Shoulder_Thread__",
            thread,
            [q for q in pts if q is not None],
            5.2,
            0.39,
        )


def dashboard():
    # Carbon binnacle around the separate centre air outlet.
    def pod(a, b, d):
        return 307 + 0.242 * (b) - d, 684 + b, a

    def border(k, d):
        return [pod(u * k, b * k, d) for u, b in loop2(0, 0, 87, 30, 0.63, 64)]

    skin(
        C,
        "Centre_Vent_Housing",
        cfrp,
        [
            border(k, h)
            for k, h in [
                (0.01, -72),
                (0.91, -57),
                (1.02, -20),
                (1.04, -6),
                (1, 4),
                (0.93, 9),
                (0.87, 8),
                (0.83, 3),
            ]
        ],
    )
    skin(
        C,
        "Centre_Vent_Bezel",
        silver,
        [border(0.94, 8), border(0.934, 9.5), border(0.915, 9.45), border(0.90, 9)],
    )
    skin(
        C,
        "Centre_Vent_Throat",
        edge,
        [
            border(0.91, 9),
            border(0.89, 6),
            border(0.875, -7),
            border(0.84, -19),
            border(0.001, -19),
        ],
    )
    for i in range(-3, 4):
        h = i * 5.8
        w = 74 - 16 * (abs(h) / 19) ** 2
        patch(
            C,
            "Centre_Vent_Louvre__",
            graphite,
            lambda a, b: pod(w * a, h + 1.6 * b, -7 + 10 * b),
            vals(-1, 1, 17),
            [0, 1],
        )
        line(
            C,
            "Centre_Vent_Lip__",
            polish(),
            lambda a: pod(a, h + 1.6, 3),
            [-w, w],
            0.91,
        )
    for u in range(-62, 63, 8):
        line(C, "Centre_Vent_Fin__", edge, lambda h: pod(u, h, -8), [-16, 16], 1.1)
    for u in [-37, 37]:
        box(C, "Centre_Vent_Tab__", graphite, pod(u, 1, 6), (10, 6, 18), 2.1)
        box(C, "Centre_Vent_Mark__", amber, pod(u, 1, 11.3), (1.2, 1.6, 12), 0.45)
    # Outline of the central screen, with a satin line inside the carbon frame.
    for s in [-1, 1]:
        path = [(215 + 121 * t, 448 + 194 * t, 92 * s) for t in vals(0, 1, 48)]
        tube(C, "Console_Trim_Line__", graphite, path, 1.35, 7)
        stitch(
            C,
            "Console_Trim_Stitch__",
            silver,
            [(x + 3, y, z + 4 * s) for x, y, z in path],
            4.8,
            0.38,
        )
    # Radial vents, fine grip band and stitching on the steering rim.
    for sign in (-1, 1):
        for i in range(3):
            a = pi * 0.33 if sign == 1 else pi * 0.67
            t = a + sign * (i - 1) * 0.009
            pt = Vector((141 + 36 * sin(t), 620 + 152 * sin(t), -345 + 156 * cos(t)))
            tangent = (36 * cos(t), 152 * cos(t), -156 * sin(t))
            torus(
                C,
                "Steering_Grip_Band__",
                lining if i != 1 else graphite,
                pt,
                16.9,
                0.65,
                tangent,
                46,
                6,
            )
        for side in (-1, 1):
            path = []
            for t in vals(pi * 0.68, 2.32 * pi, 242):
                tangent = Vector(
                    (36 * cos(t), 152 * cos(t), -156 * sin(t))
                ).normalized()
                nd = Vector((-1, 0.236, 0)).normalized()
                tangent2 = tangent.cross(nd).normalized()
                center = Vector(
                    (141 + 36 * sin(t), 620 + 152 * sin(t), -345 + 156 * cos(t))
                )
                path.append(
                    center
                    + nd * (14.2 + sign * 0.71)
                    + tangent2 * (side * 8.01 - sign * 1.14)
                )
            stitch(
                C,
                "Steering_Saddle_Stitch__",
                seam if sign == 1 else lining,
                path,
                4.35,
                0.49,
            )
    for s in (-1, 1):
        cast = drape("Dash_Suede_fascia")
        pts = [cast((0, 576, a * s), (-1, 0, 0), 0.49) for a in vals(132, 536, 121)]
        stitch(
            C, "Dash_Topstitching__", silver, [q for q in pts if q is not None], 4, 0.32
        )


def polish():
    return mat("Black nickel", "#1b2028", 0.72, 0.175)


def build():
    bpy.context.view_layer.update()
    for s, tag in [(-1, "L"), (1, "R")]:
        seats(s, tag)
        door(s, tag)
    dashboard()
