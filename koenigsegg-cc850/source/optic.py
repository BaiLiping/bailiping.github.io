"""CC850 optical modules and cooling apertures in the front clamshell."""
from joins import *

black = mat("Optic housing", "#080f19", 0.34, 0.265)
frame = mat("Reflector ribs", "#424d5a", 0.78, 0.205)
blue = mat("Optic coating", "#1a304f", 0.59, 0.102)
reflect = mat("Cold mirror", "#788faa", 0.93, 0.11)
crystal = mat("Lamp_Lens", "#354a5b", 0.48, 0.082, 0.14)
opal = mat("Opal return", "#8eabc5", 0.24, 0.21, 1, 0.62)
day = mat("Daylight LED", "#e5f7ff", 0.05, 0.20, 1, 2.1)


def headlamp(s, ob, lamp):
    """Build a cut-through lamp recess and a separate shadowed inlet below it."""
    outline = loop2(0, 0, 1, 1, 0.61, 104)

    def ring(scale, d):
        return [lamp(u * scale, b * scale, d) for u, b in outline]

    opening(ob, ring(1, 0))
    skin(
        F,
        "Headlamp_Reveal",
        paint,
        [
            ring(k, d)
            for k, d in [
                (1.034, 0.23),
                (1.016, 0.9),
                (1, 1.3),
                (0.987, 0.2),
                (0.972, -3),
                (0.99, -7),
            ]
        ],
    )
    tube(F, "Headlamp_Gasket", edge, ring(0.978, -0.4), 3.7, 10, True)
    tube(F, "Headlamp_Pinstripe", metal, ring(0.995, 0.82), 0.84, 8, True)

    # Lamp and its lower intake share the opening. The lower return projects
    # forward and curves into the black air blade under each pod.
    def lens(u, t, d=0):
        return lamp(u * 0.98, t * 0.79 + 0.153 + 0.05 * u * u, d)

    def cover(k, d):
        return [lens(u * k, b * k, d) for u, b in outline]

    skin(
        F,
        "Headlamp_Casting",
        black,
        [
            ring(k, d)
            for k, d in [
                (1, -0.4),
                (0.952, -4),
                (0.962, -8),
                (0.907, -41),
                (0.83, -55),
                (0.5, -57),
                (0.14, -57),
                (0.001, -58),
            ]
        ],
    )
    skin(
        F,
        "Headlamp_Intake",
        carbon,
        [cover(k, d) for k, d in [(1, -1), (0.98, -21), (0.95, -54), (0.87, -55)]],
    )
    for h in range(3):
        line(
            F,
            "Headlamp_Vent_Slat__",
            frame,
            lambda u: lamp(u, -0.789 - h * 0.068, -10 - h * 6),
            vals(-0.67, 0.67, 46),
            0.93,
        )
    tube(F, "Headlamp_Inlet_Lip", black, cover(0.987, 1.35), 3.1, 10, True)
    tube(F, "Headlamp_Seal", bezel(), cover(0.966, 1.95), 1.6, 9, True)
    skin(
        F,
        "Headlamp_Tray",
        black,
        [
            cover(k, d)
            for k, d in [
                (0.986, 0),
                (0.952, -13),
                (0.926, -18),
                (0.882, -27),
                (0.84, -33),
                (0.7, -35),
                (0.54, -36),
                (0.3, -36),
                (0.002, -36),
            ]
        ],
    )
    skin(
        F,
        "Headlamp_Lens",
        crystal,
        [cover(r, 3 + 9 * (1 - r * r)) for r in vals(0.002, 0.978, 24)],
    )
    for c in (-0.545, 0, 0.545):

        def bowl(k, h):
            return [
                lens(c + 0.193 * k * a, 0.173 + 0.36 * k * b, h)
                for a, b in loop2(0, 0, 1, 1, 0.585, 48)
            ]

        skin(
            F,
            "Headlamp_Baffle__",
            frame,
            [
                bowl(k, d)
                for k, d in [
                    (1.025, -32),
                    (1.017, -11),
                    (1, -8.7),
                    (0.927, -8.2),
                    (0.903, -9),
                    (0.886, -19),
                ]
            ],
        )
        skin(
            F,
            "Headlamp_Reflector__",
            black,
            [
                bowl(k, d)
                for k, d in [
                    (0.915, -8.8),
                    (0.867, -15),
                    (0.72, -26),
                    (0.5, -30),
                    (0.01, -32),
                ]
            ],
        )
        tube(F, "Headlamp_Bead__", metal, bowl(0.945, -8.2), 0.59, 6, True)
        for j in range(22):
            a = tau * j / 22
            line(
                F,
                "Headlamp_Flute__",
                reflect,
                lambda k: lens(
                    c + 0.155 * k * cos(a), 0.173 + 0.248 * k * sin(a), -20 + k * k * 7
                ),
                [0.58, 0.74, 0.87, 1],
                0.43,
            )

        def projector(a, k, d):
            return lens(c + 0.145 * k * cos(a), 0.173 + 0.242 * k * sin(a), d)

        patch(
            F,
            "Headlamp_Projector__",
            blue,
            lambda a, k: projector(a, k, -17 + 12 * (1 - k * k)),
            vals(0, tau, 52),
            vals(0.001, 1, 14),
        )
        for k, r, h, m in [
            (1.05, 1, -17, reflect),
            (0.96, 0.75, -15.86, frame),
            (0.88, 0.4, -14, blue),
            (0.38, 0.47, -6.64, black),
        ]:
            tube(
                F,
                "Headlamp_Condenser_Ring__",
                m,
                [projector(a, k, h) for a in vals(0, tau, 52)[:-1]],
                r,
                7,
                True,
            )
        line(
            F,
            "Headlamp_Catchlight__",
            reflect,
            lambda a: projector(a, 0.6, -9),
            vals(1.35, 2.56, 17),
            0.82,
        )
        line(
            F,
            "Headlamp_Coating_Glint__",
            blue,
            lambda a: projector(a, 0.44, -7.2),
            vals(3.43, 4.76, 14),
            0.89,
        )
        # One continuous tapered light pipe around the bend, enclosed in
        # polished channels and an opal diffuser. A ribbed backing breaks up glare.
        track = [(u, -0.436) for u in vals(-0.215, 0.137, 26)]
        track += [
            (0.137 + 0.068 * sin(t), -0.436 + 0.133 * (1 - cos(t)))
            for t in vals(0, pi / 2, 11)[1:]
        ]
        track += [
            (0.205 + 0.012 * t, lerp(-0.303, 0.094, t)) for t in vals(0, 1, 14)[1:]
        ]
        for layer, m, rad, dy in [
            ("Reflector", frame, 10.4, -12),
            ("Strip", black, 9.7, -9),
            ("Diffuser", opal, 6.9, -4.5),
            ("DRL", day, 5.94, -1.7),
        ]:
            pts = [lens(c + u, t, dy) for u, t in track]
            rr = [
                rad * min(1, 0.48 + min(j, len(pts) - 1 - j) * 0.28)
                for j in range(len(pts))
            ]
            tube(F, "Headlamp_" + layer + "__", m, pts, rr, 12)
        for u, t in track[1:25]:
            tube(
                F,
                "Headlamp_Prism__",
                opal,
                [lens(c + u, t - 0.06, -7), lens(c + u, t - 0.1, -12)],
                0.42,
                5,
            )
    for u in [-0.76, 0.76]:
        pt = lens(u, 0.64, -15)
        cyl(
            F, "Headlamp_Lock__", bezel(), pt, Vector(pt) + Vector((1, 1.2, 0)), 3.1, 12
        )


def bezel():
    return mat("Lamp shadow chrome", "#363f4b", 0.74, 0.19)


def scoop(ob, mapper, front):
    # Clip the actual sheet in the two coordinates spanning each inlet.
    parent, name = (B, "Brake_Cooling") if front else (F, "Radiator_Exit")
    outline = loop2(0, 0, 1, 1, 0.49, 62)

    def border(k, d):
        return [mapper(u * k, t * k, d) for u, t in outline]

    opening(ob, border(1, 0), (1, 2) if front else (0, 1))
    skin(
        parent,
        name + "_Moulding",
        paint,
        [
            border(k, d)
            for k, d in [
                (1.105, 0.18),
                (1.04, 0.93),
                (1, 1.2),
                (0.96, -1.5),
                (0.865, -9),
            ]
        ],
    )
    skin(
        parent,
        name + "_Duct",
        black,
        [
            border(k, d)
            for k, d in [(0.88, -7), (0.85, -12), (0.79, -32), (0.72, -47), (0.02, -48)]
        ],
    )
    tube(parent, name + "_Rolled_Edge", bezel(), border(0.868, -7), 1.25, 8, True)
    for i in range(-2, 3):
        k = 0.25 * i
        patch(
            parent,
            name + "_Blade__",
            frame,
            lambda u, t: mapper(u, k + t * 0.087, -15 - t * 6),
            vals(-0.735, 0.735, 29),
            [0, 1],
            not front,
        )
    for i in range(-13, 14):
        line(
            parent,
            name + "_Mesh__",
            carbon,
            lambda t: mapper(i * 0.055, t, -22),
            vals(-0.62, 0.62, 8),
            0.66,
        )
