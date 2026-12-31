"""CC850 launch model. Supply the pinned gallery Koenigsegg rig as the input file."""
import os, sys, hashlib
from pathlib import Path

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root))
from kit import *
import numpy as np

base = Path(os.environ.get("KOENIGSEGG_RIG", root / "rig.blend"))
assert (
    hashlib.sha256(base.read_bytes()).hexdigest().startswith("ad292895a7fe")
), "See README for the pinned rig"
bpy.ops.wm.open_mainfile(filepath=str(base))
bpy.context.view_layer.update()
for o in bpy.data.objects:
    if o.type == "EMPTY":
        origins[o.name] = o.matrix_world.translation.copy()


def retain(o):
    n, p = o.name, o.parent.name
    if p == "Pivot_Front_Lid":
        return n.startswith("Clam_")
    if p == "Pivot_Active_Wing":
        return False
    if p == "Pivot_Exhaust_System":
        return n.startswith(("Exhaust_Downpipes", "Exhaust_Catalyst", "Exhaust_Bands"))
    if p == "Pivot_Body_Assembly":
        if n.startswith(("Front_Apron", "Front_Clam_Join")):
            return o.name in (
                "Front_Apron",
                "Front_Apron.002",
                "Front_Clam_Join",
                "Front_Clam_Join.002",
            )
        return not n.startswith(
            (
                "Brake_",
                "Splitter_",
                "Diffuser_",
                "Front_Bumper",
                "Front_Camera",
                "Front_Lid",
                "Grille_",
                "Parking_Sensor",
                "Side_Winglet",
                "Winglet_",
                "Rear_Brake",
                "Intake_",
                "Side_Intake",
                "Quarter_Intake",
                "Quarter_Shut",
                "Side_Skirt",
                "Sill_Highlight",
                "Tail_Apron_Seal",
            )
        )
    if p == "Pivot_Rear_Clam":
        return not n.startswith(
            (
                "Roof_Scoop",
                "Scoop_Lip",
                "Quick_Release",
                "Fastener",
                "Roof_Feed",
                "Roof_Latch",
                "Rear_NACA",
            )
        )
    if p.startswith("Pivot_Door_"):
        return not n.startswith("Door_Badge")
    if p.startswith("Pivot_WheelSpin"):
        return n.startswith(
            (
                "Rim_Barrel",
                "Rim_Register",
                "Rim_Turned_edge",
                "Rim_Drop",
            )
        ) or (n.startswith("Tyre_") and "tread" in o.data.materials[0].name)
    if p == "Pivot_Interior_Cabin":
        if n == "Harness_Release.001":
            return False
        if n.startswith("Harness_"):
            return n.startswith(
                (
                    "Harness_Outboard",
                    "Harness_Anchor",
                    "Harness_Receptacle",
                    "Harness_Wall_guide",
                    "Harness_Release",
                )
            )
        if n.startswith("KSS_"):
            return n.startswith(
                (
                    "KSS_Base",
                    "KSS_Balljoint",
                    "KSS_Bush",
                    "KSS_Hydraulic",
                    "KSS_Link",
                    "KSS_Clamp",
                    "KSS_Mount",
                    "KSS_Damper",
                    "KSS_Roller",
                    "KSS_Pivot",
                )
            )
        return not n.startswith(
            (
                "Console_Ignition",
                "Console_Starter",
                "Console_Guard",
                "Steering_Shift_paddle",
                "Steering_Paddle",
                "Chronocluster_",
                "Seat_Badge",
                "Dash_Badge",
                "Steering_Rim",
                "Steering_Upper_carbon",
                "Steering_Stitching",
                "Steering_Red_seam",
            )
        )
    return True


remove = [o for o in bpy.data.objects if o.type == "MESH" and not retain(o)]
bpy.data.batch_remove(ids=remove)
wing = bpy.data.objects["Pivot_Active_Wing"]
origins[wing.name] = v((-1839, 783, 0))
wing.location = origins[wing.name] - origins[wing.parent.name]


def color(m, code, metal=None, rough=None):
    col = tuple(
        (a / 255 / 12.92 if a <= 10 else ((a / 255 + 0.055) / 1.055) ** 2.4)
        for a in bytes.fromhex(code)
    ) + (1.0,)
    m.diffuse_color = col
    node = m.node_tree.nodes.get("Principled BSDF")
    if not node:
        return
    b = node.inputs
    if b["Base Color"].is_linked:
        for link in list(b["Base Color"].links):
            m.node_tree.links.remove(link)
    b["Base Color"].default_value = col
    if metal != None:
        b["Metallic"].default_value = metal
    if rough != None:
        b["Roughness"].default_value = rough


for m in list(bpy.data.materials):
    n = m.name
    if n.startswith("Body_paint"):
        color(m, "e3090d", 0.4, 0.28)
    if n in (
        "Ivory leather",
        "Ivory leather quilting",
        "Door ivory leather",
        "Bucket pearl shell",
        "Ivory quilted headliner",
    ):
        color(m, "e04728" if n != "Bucket pearl shell" else "ba3922", 0.015, 0.43)
        m.name = (
            n.replace("Ivory", "Vermilion")
            .replace("ivory", "vermilion")
            .replace("pearl", "leather")
        )
    if n == "Harness | red":
        color(m, "23252a", 0.02, 0.52)
    if n == "Caliper enamel":
        color(m, "ff450d", 0.25, 0.25)
    if n == "Trofeo | tread and shoulder":
        m.name = "Michelin | tread and shoulder"
    if n.startswith("KSS |"):
        m.name = n.replace("KSS |", "ESS |")
for o in list(bpy.data.objects):
    if o.type != "MESH":
        continue
    n = o.name
    if n.startswith("KSS_"):
        o.name = n.replace("KSS_", "ESS_")
    if n.startswith("Tyre_Trofeo_RS"):
        o.name = n.replace("Trofeo_RS", "Pilot_Sport_Cup_2_R")
    if n.startswith(("Mirror_Housing", "Mirror_Stalk", "Taillamp_Wordmark")):
        o.data.materials[0] = bpy.data.materials["Carbon_twill"]
    if n.startswith(("Door_Pull", "Seat_Shell", "Seat_Bolster", "Seat_Seatpan_rim")):
        o.data.materials[0] = bpy.data.materials["Carbon_twill_cockpit"]
    if n.startswith("Seat_Firewall_liner"):
        o.data.materials[0] = bpy.data.materials["Graphite Alcantara"]
    if n.startswith("Steering_Airbag"):
        o.data.materials[0] = bpy.data.materials["Vermilion leather"]
    if n.startswith("Side_Splitter"):
        o.data.materials[0] = bpy.data.materials["Body_paint"]
    if n.startswith(("Steering_Ivory",)):
        o.name = n.replace("Ivory", "Leather")
    # Adapt tread widths and outside diameters about each axle.
    if n.startswith("Tyre_"):
        front = "Spin_F" in o.parent.name
        o.data.transform(
            __import__("mathutils").Matrix.Diagonal(
                (
                    346.75 / 350 if front else 364.2 / 367,
                    265 / 275 if front else 325 / 335,
                    346.75 / 350 if front else 364.2 / 367,
                    1.0,
                )
            )
        )
    if n.startswith(("Brake_Rotor", "Brake_Vanes")):
        scale = 410 / 408 if "Corner_F" in o.parent.name else 395 / 390
        o.data.transform(
            __import__("mathutils").Matrix.Diagonal((scale, 1, scale, 1.0))
        )
for name in ["FL", "FR", "RL", "RR"]:
    bpy.data.objects["Pivot_Corner_" + name].location.z = (
        346.75 if name.startswith("F") else 364.2
    ) * 0.001

import body, wheels, cabin, finish, trim

body.build()
wheels.build()
cabin.build()
finish.build()
trim.build()
# Narrow the shoulder line and raise the hardtop to the launch dimensions.
for o in bpy.data.objects:
    if o.type != "MESH":
        continue
    parent = o.parent.name
    if parent not in (
        "Pivot_Roof",
        "Pivot_Body_Assembly",
        "Pivot_Rear_Clam",
        "Pivot_Door_L",
        "Pivot_Door_R",
        "Pivot_Front_Lid",
        "Pivot_Exhaust_System",
        "Pivot_Active_Wing",
    ):
        continue
    data = o.data
    xyz = np.empty((len(data.vertices), 3), dtype=np.float32)
    data.vertices.foreach_get("co", xyz.ravel())
    org = np.array(origins[parent]) * 1000
    x, z, y = xyz.T * 1000 + org[:, None]
    # Fit the overhangs without moving the hubs or lengthening the cabin.
    lead = np.clip((x - 1660) / 521.8, 0, 1)
    aft = np.clip((-x - 1785) / 340, 0, 1)
    x += 28 * lead * lead * (3 - 2 * lead) - 29.2 * aft * aft * (3 - 2 * aft)
    amt = np.clip((-x - 440) / 580, 0, 1)
    z *= 1 - 0.01527 * amt * amt * (3 - 2 * amt)
    # Fair the two shallow race-car vent stamps into the CC850 rear deck.
    if o.name.startswith("Rear_Fender"):
        for i in np.flatnonzero(
            (x < -1360) & (x > -1752) & (abs(z) > 562) & (abs(z) < 918) & (y > 766)
        ):
            weight = (
                ease((abs(z[i]) - 585) / 78)
                * ease((916 - abs(z[i])) / 74)
                * ease((-1360 - x[i]) / 112)
                * ease((x[i] + 1749) / 140)
            )
            blended = (
                854 - 0.00033 * (x[i] + 1420) ** 2 + 5 * bell((abs(z[i]) - 764) / 134)
            )
            y[i] += (blended - y[i]) * weight
    h = np.clip((y - 840) / 265, 0, 1)
    y += 20.517 * h * h * (3 - 2 * h)
    xyz[:] = (np.stack((x, z, y), axis=1) - org) / 1000
    data.vertices.foreach_set("co", xyz.ravel())
    data.update()
import powerunit

powerunit.build()
import export
