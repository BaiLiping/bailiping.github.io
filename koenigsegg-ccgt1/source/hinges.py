"""Dihedral door study. Link proportions inferred from EP3511500A1 figs. 3c–3h.
The two parallel cranks move the carrier out and up. A transverse rotary
bearing on the carrier rolls the door as the cranks turn. All dimensions mm.
"""
from kit import *

B = "Pivot_Body_Assembly"


def build():
    alloy = mat("Machined hinge alloy", "#929ca6", 0.81, 0.27)
    bolt = mat("Hinge fastener", "#c3c6c9", 0.83, 0.21)
    steel = mat("Bearing black oxide", "#252a32", 0.67, 0.28)
    clevis = mat("Forged hinge arm", "#535b65", 0.72, 0.26)
    cfrp = mat("Carbon_twill", "#262932", 0.5, 0.32)
    seal = mat("Hinge grommet", "#121416", 0.09, 0.52)
    warn = mat("Door marker", "#c0040a", 0.35, 0.17, 1, 0.46)
    for s, tag in [(-1, "L"), (1, "R")]:
        D = "Pivot_Door_" + tag
        C = "Pivot_Hinge_Carrier_" + tag
        center = Vector((456, 456, s * 746))
        out = Vector((0, 73, s * 320)).normalized()
        axis = Vector((0, 320, -s * 73)).normalized()
        ax = Vector((1, 0, 0))
        up = Vector((0, 1, 0))
        length = hypot(73, 320)
        rise = -38
        reach = (210**2 + length**2 + 2 * rise * length) / (2 * 210)
        base = center + reach * ax - rise * out
        pivot(C, B, center)

        def pin(p, name, m, o, d, l, r, count=18):
            return cyl(p, name, m, o - d * (l * 0.5), o + d * (l * 0.5), r, count)

        def boss(p, o, rad):
            pin(p, "Hinge_Boss__", alloy, o, axis, 76, rad)
            for sign in (-1, 1):
                pin(p, "Hinge_Bushing__", steel, o + axis * sign * 38, axis, 7, rad * 0.86)
                pin(p, "Hinge_Washer__", bolt, o + axis * sign * 42, axis, 2.4, rad * 0.63)
                pin(p, "Hinge_Fastener__", alloy, o + axis * sign * 46, axis, 7, rad * 0.45, 6)
                pin(p, "Hinge_Socket__", steel, o + axis * sign * 49.7, axis, 1, rad * 0.21, 6)

        def beam(p, n, m, a, b, w, h, r=4):
            direction = (b - a).normalized()
            rot = ax.rotation_difference(direction).to_euler()
            box(p, n, m, (a + b) * 0.5, ((b - a).length, h, w), r, rot)

        # Recessed reinforced hinge pocket in the forward door jamb.
        box(B, "Hinge_Bulkhead__" + tag, cfrp, (759, 460, s * 762), (142, 202, 97), 20)
        box(B, "Hinge_Base__" + tag, clevis, (728, 465, s * 770), (158, 158, 49), 13)
        for jj in (-1, 1):
            box(B, "Hinge_Base_Ear__" + tag, steel, (731, 465 + jj * 64, s * 784), (148, 21, 79), 8)
            for i in [-1, 1]:
                o = Vector((731 + i * 54, 465 + jj * 64, s * 825))
                pin(B, "Hinge_Anchor__" + tag, bolt, o, Vector((0, 0, s)), 10, 9, 6)
                pin(
                    B,
                    "Hinge_Anchor_Socket__" + tag,
                    steel,
                    o + Vector((0, 0, s * 5)),
                    Vector((0, 0, s)),
                    2,
                    4,
                    6,
                )
        for j, part in enumerate(("Crank", "Follower")):
            p = "Pivot_Hinge_" + part + "_" + tag
            offset = -ax * (j * 71)
            a = base + offset
            b = center + offset
            pivot(p, B, a)
            # Fine piercings, tapered ribs and fork bearings on the parallel arms.
            mid = (a + b) * 0.5
            w = (b - a).normalized()
            z = axis.cross(w).normalized()
            for end in (a, b):
                boss(p, end, 22 if not j else 19)
            for k in (-1, 1):
                beam(p, "Hinge_Link__", clevis, a + k * axis * 27, b + k * axis * 24, 23, 14, 5)
                beam(
                    p,
                    "Hinge_Milled_Rim__",
                    alloy,
                    a + k * axis * 32 + z * 10,
                    b + k * axis * 29 + z * 10,
                    3.8,
                    4,
                    1.8,
                )
            for k in range(5):
                p1 = a.lerp(b, k / 5) + axis * (23 if k % 2 else -23)
                p2 = a.lerp(b, (k + 1) / 5) + axis * (-23 if k % 2 else 23)
                beam(p, "Hinge_Web__", clevis, p1, p2, 18, 11)
            for t in (0.2, 0.4, 0.6, 0.8):
                pt = a.lerp(b, t) + axis * (23 if round(t * 5) % 2 else -23)
                pin(p, "Hinge_Web_Pin__", bolt, pt + z * 10, z, 4, 5, 8)
            # stationary vs. rotating knuckles
            for k in (-1, 1):
                pin(C, "Hinge_Outboard_Ear__", alloy, b + k * axis * 34, axis, 9, 24)
                beam(
                    C,
                    "Hinge_Coupler__",
                    alloy,
                    center + k * axis * 34,
                    center - ax * 71 + k * axis * 34,
                    36,
                    10,
                )
        # Sealed gear head and concentric rotary bearing at the door interface.
        zz = Vector((0, 0, s))
        pin(C, "Hinge_Gearcase", clevis, center, zz, 66, 54, 32)
        for off, rad, len_, m in (
            (-38, 44, 12, steel),
            (-45, 40, 5, alloy),
            (-50, 23, 8, steel),
            (-55, 15, 3, bolt),
            (37, 49, 10, alloy),
            (45, 45, 9, steel),
        ):
            pin(C, "Hinge_Bearing__" + tag, m, center + zz * off, zz, len_, rad, 36)
        for j in range(10):
            a = tau * j / 10
            pt = center - zz * 49 + Vector((cos(a) * 32, sin(a) * 32, 0))
            pin(C, "Hinge_Case_Screw__" + tag, bolt, pt, zz, 6, 3.8, 6)
        # Door-side mounting flange rotates with the trim, fixed to the hinge spindle.
        box(D, "Hinge_Door_Reinforcement", cfrp, (455, 456, s * 803), (188, 195, 46), 20)
        box(D, "Hinge_Door_Flange", clevis, (455, 456, s * 793), (153, 162, 28), 12)
        pin(D, "Hinge_Spindle", alloy, center + zz * 36, zz, 57, 34, 32)
        for x in (-54, 54):
            for y in (-55, 55):
                pin(
                    D,
                    "Hinge_Flange_Fastener__" + tag,
                    bolt,
                    center + Vector((x, y, s * 30)),
                    zz,
                    11,
                    8,
                    6,
                )
        # Sleeve and rod run along the input arm with a retained eye at each end.
        p = "Pivot_Hinge_Crank_" + tag
        a = base + axis * 40 - out * 21
        b = center + axis * 40 - out * 21
        for t1, t2, r, m in [
            (0, 0.12, 7, steel),
            (0.11, 0.6, 12, steel),
            (0.59, 0.65, 13, alloy),
            (0.64, 0.94, 6, bolt),
            (0.935, 1, 8, clevis),
        ]:
            cyl(p, "Hinge_Damper__", m, a.lerp(b, t1), a.lerp(b, t2), r, 16)
        for pt in (a, b):
            pin(p, "Hinge_Damper_Eye__", alloy, pt, axis, 14, 13)
            pin(p, "Hinge_Damper_Pin__", bolt, pt, axis, 17, 7, 6)
        # A recessed access opening lets the articulated linkage pass through the trim.
        for j in (-1, 1):
            box(D, "Door_Hinge_Seal__", seal, (478, 456 + j * 98, s * 752), (232, 9, 17), 4)
        box(D, "Door_Edge_Marker", warn, (-282, 612, s * 764), (14, 64, 16), 6)
        # Spiral-sleeved feed on the rear arm, terminated in both pin bosses.
        follower = "Pivot_Hinge_Follower_" + tag
        a = base - ax * 71
        b = center - ax * 71
        direction = (b - a).normalized()
        cross = axis.cross(direction).normalized()
        path = []
        for i in range(43):
            t = i / 42
            path.append(
                a.lerp(b, t) - cross * (11 + 10 * sin(t * pi)) + axis * (-34 - 16 * sin(t * pi))
            )
        tube(follower, "Door_Harness", seal, path, 6, 12)
        for k in (3, 10, 19, 25, 32, 39):
            pin(follower, "Door_Loom_Clamp__", alloy, path[k], direction, 5, 7.7)
        for k in (0, -1):
            o = path[k]
            pin(follower, "Door_Loom_Gland__", steel, o, direction, 17, 11)
            pin(follower, "Door_Loom_Ring__", bolt, o, direction, 3, 11.8)
        # Recessed fasteners, plug and a narrow reflector on the inside return.
        box(D, "Door_Hinge_Trim", cfrp, (451, 450, s * 731), (198, 218, 49), 16)
        for k in (-1, 1):
            for h in (-1, 1):
                pin(
                    D,
                    "Door_Trim_Pin__",
                    alloy,
                    Vector((451 + k * 73, 450 + h * 84, s * 706)),
                    zz,
                    7,
                    5,
                    6,
                )
        box(D, "Door_Guide", seal, (614, 361, s * 749), (30, 148, 19), 9)
        box(D, "Door_Reflector", warn, (615, 366, s * 738), (18, 87, 8), 4)
        # Base screws are capped; pivots remain with the body in the exploded layout.
        for h in (372, 556):
            pin(B, "Jamb_Hinge_Anchor__", alloy, Vector((743, h, s * 807)), ax, 22, 12, 16)
            pin(B, "Jamb_Hinge_Bolt__", steel, Vector((729, h, s * 807)), ax, 9, 7, 6)
        # Rolled edge of the reinforced hinge pocket.
        box(B, "Hinge_Backing_Plate", clevis, (748, 466, s * 806), (27, 213, 81), 11)
        # Hood / rear panel hinges lie on the two clamshell rotation axes.
        for mov, xx, yy, width in [
            ("Pivot_Front_Lid", 932, 672, 532),
            ("Pivot_Rear_Clam", -570, 835, 477),
        ]:
            o = Vector((xx, yy, s * width))
            t = 1 if xx > 0 else -1
            baseplate = o - up * 102
            box(B, "Clam_Bracket", clevis, baseplate, (49, 123, 48), 8)
            for h in (-1, 1):
                d = o + zz * h * 31
                pin(B, "Clam_Lug__", steel, d, zz, 15, 20)
                beam(B, "Clam_Hinge_Web__", clevis, d, d - up * 90, 14, 24)
                pin(B, "Clam_Bolt__", bolt, d + zz * h * 11, zz, 10, 10, 6)
            pin(mov, "Clam_Pin", alloy, o, zz, 78, 11)
            pin(mov, "Clam_Barrel", steel, o, zz, 41, 17)
            beam(
                mov, "Clam_Link", cfrp, o, o + ax * t * 88 + up * (51 if xx > 0 else -31), 32, 18, 6
            )
