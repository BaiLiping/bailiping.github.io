"""Fit the interior to the FK8 door skins, then finish the window and mirror trim.

Coordinates are world millimetres. Each moving part keeps its own door pivot.
"""
import DracoPy
import numpy as np
from scipy.interpolate import CubicSpline

from detail import add_part
from fk8 import DRACO
from sides import step, unit, warp
from surfacing import fair


def card(v):
    """Wrap the door card and its backing beneath the belt line.

    The inner pads used to have flat outer faces. The door stamping rolls
    in toward the glass and drops toward the nose. These two sections follow
    its inner envelope above the armrest. Smoothly compress the thick backing
    there, preserving thickness and leaving the cabin-facing controls in place.
    """
    x, y, z = v.T
    rear = x < -244
    limit = np.where(
        rear, 806 - 0.86 * (y - 950), 826 - 0.78 * (y - 900) - 0.032 * x - 0.00006 * x * x
    )
    delta = (abs(z) - limit) / 12
    inset = 0.88 * 12 * np.logaddexp(0.0, delta)
    return np.c_[x, y, z - np.sign(z) * inset]


def glass_run(v):
    # Recess the round rubber cord behind the black sash. At the two
    # upper corners it used to cross over both the sash and the roof.
    x, y, z = v.T
    inset = 13 + 12 * step(x, -96, 65) + 7 * step(x, 308, 590) + 16 * step(x, -925, -1050)
    return np.c_[x, y, z - np.sign(z) * inset]


def capped(xyz, normals, k, reverse):
    """Join adjacent rings and close both ends with recessed flat caps."""
    p = xyz.reshape(-1, 3)
    idx = np.arange(len(p)).reshape(-1, k)
    a, b = idx[:-1].ravel(), np.roll(idx[:-1], -1, axis=1).ravel()
    f = [np.c_[a, b, b + k], np.c_[a, b + k, a + k]]
    for end, ring in [(0, idx[0, ::-1]), (-1, idx[-1])]:
        center = p[ring].mean(axis=0)
        # Pull the ring normals around the cap edge for the rounded end.
        face = np.cross(p[ring[0]] - center, p[ring[1]] - center)
        if reverse:
            face *= -1
        face /= np.linalg.norm(face)
        normals[ring] = unit(normals[ring] + face * 0.68)
        f.append(np.c_[ring, np.roll(ring, -1), np.full(k, len(p))])
        p = np.vstack((p, center))
        normals = np.vstack((normals, face))
    f = np.vstack(f)
    return p, normals, f[:, ::-1] if reverse else f


def bead(path, half_width, half_depth, side, spacing=7):
    """Sweep a rounded rubber extrusion along a measured path on the body."""
    stations = np.asarray(path, float)
    stations[:, 2] *= side
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(stations, axis=0), axis=1))]
    spline = CubicSpline(arc, stations)
    t = np.linspace(0, arc[-1], int(arc[-1] / spacing) + 2)
    normal = unit(np.cross(spline(t, 1), [0, 0, 1]))
    angle = np.arange(16) * np.pi / 8
    u, v = np.cos(angle), np.sin(angle)
    points = spline(t)[:, None, :] + (half_width * u)[None, :, None] * normal[:, None]
    points[:, :, 2] += half_depth * v
    n = unit(
        (
            u[None, :, None] * normal[:, None] / half_width
            + v[None, :, None] * np.array([0, 0, 1]) / half_depth
        ).reshape(-1, 3)
    )
    return capped(points, n, 16, True)


def glass_return(car, p, suffix):
    """Black interior backing under the small triangular rear door garnish."""
    # The dark triangles on both sides of the rear door seam can be seen
    # in Honda's profiles and in the matching Boost Blue walkaround.
    v = p.v - p.n * 3.0
    a = len(v)
    e = np.vstack((p.f[:, [0, 1]], p.f[:, [1, 2]], p.f[:, [2, 0]]))
    _, pos, count = np.unique(np.sort(e, axis=1), axis=0, return_index=True, return_counts=True)
    i, j = e[pos[count == 1]].T
    f = np.vstack((p.f, p.f[:, ::-1] + a, np.c_[j, i, i + a], np.c_[j, i + a, j + a]))
    xyz = np.vstack((v, v - p.n * 5))
    n = np.vstack((p.n, -p.n))
    edge_normal = unit(np.cross(v[j] - v[i], p.n[i]))
    for corner in [i, j]:
        np.add.at(n, corner, 0.52 * edge_normal)
        np.add.at(n, corner + a, 0.52 * edge_normal)
    add_part(
        car, p, "Civic_Door_Sash_Return_" + suffix, "Mat_Gloss_Black_Trim.002", xyz, unit(n), f
    )


def sail_return(car, p, side, suffix):
    """Connect the leading edge of the glass to the mirror mounting plate.

    The pane had a curved cutout for a former mirror support. The sail
    was 90 mm forward of the deepest point of that cutout. Follow the
    pane edge under the seal and close the mount down to the belt moulding.
    """
    section = np.array(
        [
            # height, aft x, forward x, half-width at each end
            (905, 490, 628, 790, 784),
            (922, 487, 628, 797, 790),
            (941, 483, 624, 790, 783),
            (970, 477, 620, 780, 773),
            (1007, 470, 610, 766, 760),
            (1025, 467, 602, 760, 754),
            (1037, 465, 596, 755, 750),
            (1055, 462, 585, 749, 746),
            (1075, 462, 578, 741, 741),
            (1100, 463, 567, 731, 732),
            (1110, 464, 552, 727, 727),
            (1125, 465, 529, 720, 721),
            (1140, 466, 499, 714, 714),
            (1151, 467, 482, 706, 705),
        ]
    )
    y = np.linspace(905, 1151, 64)
    aft, front, inner, outer = CubicSpline(section[:, 0], section[:, 1:])(y).T
    # Round off each edge with a 2.5 mm lip, with a planar back under the trim.
    x = np.stack(
        [
            aft + 2.5,
            aft + 5,
            (aft + front) * 0.5,
            front - 2,
            front,
            front,
            front - 2,
            aft + 2,
            aft,
            aft,
            aft + 0.6,
        ],
        axis=1,
    )
    w = np.stack(
        [
            inner,
            inner,
            (inner + outer) * 0.5,
            outer,
            outer - 2,
            outer - 12,
            outer - 14,
            inner - 15,
            inner - 13,
            inner - 2.5,
            inner - 1,
        ],
        axis=1,
    )
    xyz = np.stack((x, np.broadcast_to(y[:, None], x.shape), side * w), axis=2)
    dx = np.roll(xyz, -1, axis=1) - np.roll(xyz, 1, axis=1)
    n = unit((side * np.cross(dx, np.gradient(xyz, axis=0))).reshape(-1, 3))
    # A single curved outer face between the two edge radii.
    n.reshape(x.shape + (3,))[:, :4] = unit(
        np.c_[0.04 + 0 * y, 0.31 + (y - 920) * 0.0004, np.full(len(y), side)]
    )[:, None]
    add_part(
        car, p, "Civic_Door_Sail_Return_" + suffix, p.mat, *capped(xyz, n, x.shape[1], side < 0)
    )


def finger_cup(car, p):
    # The lever shields the upper lip of the cup. Ease the tiny triangles
    # through the change of curvature and keep the rolled edge distinct.
    x, y, _ = p.v.T
    rear = x.min() < -700
    center = -1015 if rear else -78
    height = (905 if rear else 832) - 0.073 * (x - center)
    below = y - height
    fair(p, 0.85 * step(below, 8, -9), 6, 0.39)
    t = step(below, 9, -10) * step(below, -47, -27)
    shade = 0.61 * t + 0.15 * step(below, 30, 10) * step(below, -51, -40)
    p.colors = np.rint(old_color(car, p) * (1 - shade[:, None])).astype("u1")


def window_seals(car):
    # The body seal follows the lower edge of the roof rail and carries on
    # beneath the A-pillar trim to the sail at the base of the windscreen.
    roof = [
        (-1110, 1232, 630),
        (-1050, 1255, 636),
        (-950, 1282, 626),
        (-850, 1304, 619),
        (-700, 1325, 612),
        (-500, 1340, 607),
        (-300, 1343, 605),
        (-100, 1337, 605),
        (0, 1329, 608),
        (100, 1314, 613),
        (200, 1290, 622),
        (300, 1254, 636),
        (400, 1206, 655),
        (500, 1151, 677),
        (600, 1090, 701),
        (695, 1031, 722),
        (735, 997, 728),
        (770, 968, 726),
    ]
    # The aft edge is part of the rear door, separate from the fixed
    # quarter window. Carry this bead on the opening door.
    rear = [
        (-1083, 1244, 666),
        (-1103, 1231, 674),
        (-1135, 1175, 698),
        (-1168, 1112, 722),
        (-1197, 1059, 740),
        (-1193, 1042, 745),
    ]
    by_name = {p.name: p for p in car}
    for side, suffix in [(-1, "L"), (1, "R")]:
        anchor = by_name["Civic_Door_Weatherstrip_Body_" + suffix]
        add_part(
            car,
            anchor,
            "Civic_Door_Weatherstrip_Roof_" + suffix,
            anchor.mat,
            *bead(roof, 12, 7, side)
        )
        sail_return(car, by_name["Civic_Door_Sail_" + suffix], side, suffix)
        pane = by_name["Civic_Glass_Door_Fixed_R" + suffix]
        glass_return(car, pane, "R" + suffix)
        add_part(
            car, pane, "Civic_Door_Sash_Edge_R" + suffix, anchor.mat, *bead(rear, 4.1, 6, side)
        )


def lower_fold(v):
    """Roll the lower channel between the door crease and the sill."""
    x, y, z = v.T
    upper = 429.7 - 0.108 * x
    lower = 302 - 0.022 * x
    span = upper - lower
    t = np.clip((y - lower) / span, 0, 1)
    fade = step(x, -825, -485) * step(x, 795, 626)
    tuck = -0.095 * span * t * (1 - t) * fade
    return np.c_[x, y, z - np.sign(z) * tuck]


def pressing(p):
    original = p.n.copy()
    warp(p, lower_fold)
    # The upper and lower crease share positions but have split normals.
    # Preserve the section above the crease on both doors. Below it, ease
    # the turn into the sill, tapering out before the rear wheel arch.
    x, y, z = p.v.T
    upper = 429.7 - 0.108 * x
    lower = 302 - 0.022 * x
    t = np.clip((y - lower) / (upper - lower), 0, 1)
    fade = step(x, -825, -485) * step(x, 795, 626)
    side = original[:, 2] * np.sign(z)
    line = step(y, upper - 4, upper + 1)
    keep = line * step(original[:, 1], -0.2, -0.12)
    p.n = unit(p.n + (original - p.n) * keep[:, None])
    ny = -0.165 - 0.235 * (1 - t) ** 1.45
    nx = original[:, 0] - 0.022 * step(t, 0.45, 0.95)
    guide = unit(np.c_[nx, ny, np.sign(z) * np.sqrt(np.maximum(0.001, 1.0 - nx * nx - ny * ny))])
    w = step(y, upper + 5, upper + 2) * step(y, lower - 2, lower + 40) * fade
    w *= step(side, 0.70, 0.9) * (1.0 - keep)
    p.n = unit(p.n + (guide - p.n) * w[:, None])


def sill(v):
    """Align the top of the rocker with the fixed fender and quarter panel."""
    x, y, z = v.T
    w = abs(z)
    # Front sill stood 12 mm proud at the bottom of the fender vent.
    front = step(x, 794, 887) * step(y, 222, 369)
    dw = front * np.clip(0.221 * (x - 950), -16, 3)
    # The rear return originally rolled inward as much as 50 mm before
    # reaching the quarter. Carry the flare down to the skirt instead.
    a = np.clip(-x, 790, 975)
    crest = CubicSpline(
        [790, 810, 820, 840, 860, 880, 900, 920, 950, 975],
        [290, 299, 309, 336, 366, 389, 407, 411, 411, 411],
    )(a)
    slope = 0.55 + 0.60 * step(a, 897, 828)
    old = 871 + (crest - y - 3) * slope
    target = 919 - 0.00060 * (a - 959) ** 2 - 0.07 * (412 - y)
    rear = step(a, 810, 863)
    dw += rear * (target + 0.42 * (w - old) - w)
    # Straighten the joint through the middle without touching the rounds.
    dy = 1.7 * step(x, 910, 934) * step(x, 960, 934) * step(y, 348, 369) + 1.8 * step(
        a, 914, 940
    ) * step(a, 963, 940) * step(y, 387, 408)
    return np.c_[x, y + dy, z + np.sign(z) * dw]


def liner(v):
    # The liner had been fitted to the old recessed sill. Carry the lower
    # wheelhouse lip out to approximately 913 mm through this short arc too.
    x, y, z = v.T
    arc = step(x, -1110, -1030) * step(y, 369, 372.8) * step(y, 413.6, 408.5)
    delta = (26.9 + 0.52 * (y - 373.6)) * arc * step(abs(z), 804, 846)
    return np.c_[x, y, z + np.sign(z) * delta]


def old_color(car, p):
    source = p.prim["extensions"][DRACO]
    mesh = DracoPy.decode(bytes(car.blobs[source["bufferView"]]))
    return next(
        a["data"] for a in mesh.attributes if a["unique_id"] == source["attributes"]["COLOR_0"]
    ).astype(float)


def rocker(car, p):
    warp(p, sill)
    x, y, z = p.v.T
    # The small return below the quarter is now exposed to the studio.
    # Lift the old contact shadow only on that face. Preserve the dark
    # rebates at both ends and against the carbon-fibre skirt.
    t = step(-x, 805, 880) * step(np.sign(z) * p.n[:, 2], 0.54, 0.9)
    target = unit(np.c_[0.0012 * (959 + x), -0.035 + 0.0009 * (y - 395), np.sign(z)])
    p.n = unit(p.n + (target - p.n) * t[:, None] * 0.96)
    color = old_color(car, p)
    brightness = 223 + 27 * step(-x, 825, 885)
    p.colors = np.rint(color + t[:, None] * (brightness[:, None] - color)).astype("u1")


def sill_seals(car):
    # Recessed backing at both transverse joints. Extend the rear leg over
    # the return under the trailing edge of the opening rear door.
    front = [
        (885, 371, 889),
        (895, 375, 895),
        (920, 374, 906),
        (940, 374, 914),
        (962, 375, 920),
        (972, 377, 918),
    ]
    rear = [
        (-815, 298, 882),
        (-831, 319, 885),
        (-860, 363, 889),
        (-888, 399, 895),
        (-905, 412, 899),
        (-933, 412, 905),
        (-976, 412, 905),
    ]
    # Continuous sill seal sits underneath the four moving door hems.
    belt = [
        (-833, 318, 886),
        (-813, 298, 882),
        (-780, 293, 878),
        (-710, 290, 869),
        (-645, 289, 850),
        (-530, 287, 847),
        (-380, 284, 848),
        (-230, 281, 851),
        (-100, 279, 855),
        (100, 276, 861),
        (330, 272, 867),
        (590, 268, 873),
        (710, 265, 877),
        (793, 264, 881),
        (837, 266, 883),
        (852, 280, 883),
    ]
    by_name = {p.name: p for p in car}
    for side, suffix in [(-1, "L"), (1, "R")]:
        anchor = by_name["Civic_Body_Shell_Sill_" + suffix]
        add_part(
            car,
            anchor,
            "Civic_Body_Shell_Sill_Seal_Lower_" + suffix,
            "Mat_Weatherstrip_Rubber.001",
            *bead(belt, 10, 9, side, spacing=12)
        )
        for name, path in [("Front", front), ("Rear", rear)]:
            add_part(
                car,
                anchor,
                "Civic_Body_Shell_Sill_Seal_" + name + "_" + suffix,
                "Mat_Weatherstrip_Rubber.001",
                *bead(path, 12, 10, side, spacing=3)
            )


def apply(car):
    for p in car:
        if p.name.startswith("Civic_DoorCard_") and (
            p.mat == "Mat_Interior_Dash_SoftTouch" or "_Backing_" in p.name
        ):
            warp(p, card)
        elif p.name.startswith("Civic_Door_Handle_Pocket_"):
            finger_cup(car, p)
        elif p.name.startswith("Civic_Mirror_") and p.name.endswith("Painted_Cap"):
            # Remove the ripples on the crown. Preserve the edge above
            # the signal repeater and the rolled lip around the glass.
            fair(p, 0.96 * step(p.n[:, 1], 0.12, 0.52), 13.0, 0.44)
            fair(p, 0.88 * step(p.n[:, 1], 0.16, 0.60), 10.0, 0.35)
        elif p.name.startswith("Door glass run, Pivot_Door_"):
            warp(p, glass_run)
        elif p.name.endswith(("Pivot_Door_RL", "Pivot_Door_RR")) and p.name.startswith(
            ("Door jamb brackets and striker,", "Rotary latch, weather stops and hinges,")
        ):
            # Tuck the lower hinge leaf behind the scooped rear door skin.
            _, y, z = p.v.T
            z -= np.sign(z) * 7 * step(y, 550, 485)
        elif p.name in ("Civic_Body_Shell_Sill_L", "Civic_Body_Shell_Sill_R"):
            rocker(car, p)
        elif p.name in ("Civic_Wheelhouse_Liner_RL", "Civic_Wheelhouse_Liner_RR"):
            warp(p, liner)
        elif p.name in (
            "Civic_Door_Shell_L",
            "Civic_Door_Shell_R",
            "Civic_Door_Shell_RL",
            "Civic_Door_Shell_RR",
        ):
            pressing(p)
        elif p.name.startswith(
            ("Civic_Door_Shell_Jamb_", "Civic_Door_Weatherstrip_Belt_", "Civic_Door_Shell_Inner_")
        ):
            warp(p, lower_fold)
    window_seals(car)
    sill_seals(car)
