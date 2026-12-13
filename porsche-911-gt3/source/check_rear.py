"""Regression checks on the closed GT3 after compression, in millimetres.

The tolerances describe this reconstruction. They are intended to catch a
reintroduced ripple, broken symmetry, a detached lamp or a lost moving pivot.
"""

from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from embreex.mesh_construction import TriangleMesh
from embreex.rtcore_scene import EmbreeScene
from scipy.spatial import cKDTree

from surface import BODY, SHELL, MatModel


def upper_surface(model, name):
    """Probe individual triangles. Interpolating a point cloud can bridge gaps."""
    model.part(BODY, name)
    vertices, _, triangles = model.read(name)
    scene = EmbreeScene()
    geometry = TriangleMesh(scene, vertices.astype("f"), triangles.astype("i"))

    def trace(x, y):
        x, y = np.broadcast_arrays(x, y)
        origin = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 1500.0)))
        down = np.array([[0, 0, -1]], dtype="f")
        distance = scene.run(origin.astype("f"), down, query="DISTANCE")
        if not np.all((distance > 160) & (distance < 800)):
            raise ValueError(f"An upper surface is missing on {name}")
        return 1500.0 - distance.reshape(x.shape)

    # Keep the Embree geometry alive until all probes are complete.
    return trace, geometry


def check_outlets(model):
    """Trace both painted cutouts, including the taper where they meet the diffuser."""
    name = "GT3_Body_Shell_Rear_Apron"
    model.part(BODY, name)
    paint, _, faces = model.read(name)
    scene = EmbreeScene()
    geometry = TriangleMesh(scene, paint.astype("f"), faces.astype("i"))
    span = np.arange(756.0, 856.0, 0.25)
    levels = [300, 340, 380, 410, 455, 493, 517]
    sign, z, y = np.meshgrid([-1, 1], levels, span, indexing="ij")
    origins = np.stack([np.full_like(y, -2299.0), y * sign, z], axis=-1)
    rays = np.array([[1.0, 0.0, 0.0]], dtype="f")
    misses = scene.run(origins.reshape(-1, 3).astype("f"), rays) < 0
    gap = misses.reshape(y.shape)
    # View the painted return from the side as well. A straight rear
    # view alone cannot detect a hollow between the outlet and the arch.
    x, z = np.meshgrid(np.arange(-1840.0, -1660.0, 6.0), levels)
    for side in (-1, 1):
        start = np.stack([x, np.full_like(x, 1100.0 * side), z], axis=-1)
        rays = np.array([[0.0, -side, 0.0]], dtype="f")
        distance = scene.run(start.reshape(-1, 3).astype("f"), rays, query="DISTANCE")
        extent = 1100.0 - distance.reshape(x.shape)
        sag = (extent[:, 12:] + extent[:, :-12]) / 2 - extent[:, 6:-6]
        print(f"Outlet to wheel arch {side:+d}, maximum sag on a 72 mm chord: {sag.max():.2f} mm")
        if (
            np.any((extent < 860) | (extent > 906))
            or np.min(np.diff(extent, axis=1)) <= 0
            or sag.max() > 0.1
        ):
            raise ValueError("Check the curve from the vent to the wheel arch")
    del geometry
    if np.any(gap[..., [0, -1]]) or np.any(np.count_nonzero(np.diff(gap), axis=-1) != 2):
        raise ValueError("Expected one continuous opening per side at each height")
    edges = np.stack([span[gap.argmax(-1)], span[::-1][gap[..., ::-1].argmax(-1)]], axis=-1)
    expected = [[818, 835], [802, 835], [789, 834], [786, 832], [783, 828], [780, 823], [778, 818]]
    widths = gap.sum(axis=-1) * 0.25
    print(f"Outlet clear widths at Z = {levels} mm, viewed from behind: {widths} mm")
    if np.max(abs(edges[0] - edges[1])) > 0.5 or np.max(abs(edges - expected)) > 1.5:
        raise ValueError("Check both edges of the rear bumper outlets")

    # The bead shares a row of vertices with each upright of the painted return.
    # Check the extent of the joint without depending on the vertex order in Draco.
    bead, _, _ = model.read("GT3_Rear_AirCurtain_Aero_Matte_Black")
    joined = bead[cKDTree(paint).query(bead)[0] < 0.1]
    blades, _, _ = model.read("GT3_Rear_AirCurtain_Rear_Corner_Louv")
    if cKDTree(blades).query(blades * [1, -1, 1])[0].max() > 0.1:
        raise ValueError("The corner slats are not mirrored")
    for side in (-1, 1):
        rail = joined[joined[:, 1] * side > 0]
        if len(rail) == 0 or np.ptp(rail[:, 2]) < 284:
            raise ValueError("Detached trim along the rear outlet")
        heights = np.sort(blades[blades[:, 1] * side > 0, 2])
        rows = np.split(heights, np.flatnonzero(np.diff(heights) > 30) + 1)
        if len(rows) != 4 or any(not 8 < np.ptp(row) < 11 for row in rows):
            raise ValueError("Each rear outlet should have four rolled slats")
        centers = np.array([row.mean() for row in rows])
        if np.max(abs(centers - [339, 396, 454, 511])) > 1:
            raise ValueError("Check the spacing of the rear outlet slats")


def check(path):
    model = MatModel(path, 18, sha256(path.read_bytes()).hexdigest())
    parent = {
        model.g["nodes"][i]["name"]: name
        for name, node in model.nodes.items()
        for i in node.get("children", [])
    }
    parts = {
        "GT3_Body_Shell_Rear_Apron": BODY,
        "GT3_Rear_AirCurtain_Rear_Corner_Louv": BODY,
        "GT3_Rear_AirCurtain_Aero_Matte_Black": BODY,
        "GT3_Rear_AirCurtain_Black_Duct": BODY,
        "GT3_Reflector_Rear_Reflector_R": BODY,
        "GT3_Reflector_Gloss_Black_Trim": BODY,
        "GT3_Rear_Diffuser_Rear_Diffuser_Sa": BODY,
        "GT3_Taillight_LED_Tail_Red": BODY,
        "GT3_Rear_PorscheWordmark_Rear_Graphite": BODY,
        "GT3_EngineLid_Center_Stop_Lamp": BODY,
        "GT3_Wing_Mainplane_Lugano_Blue_Q5G": "Pivot_SwanNeck_Wing",
        "GT3_SwanNeck_Pylon_Aero_Matte_Black": "Pivot_SwanNeck_Wing",
        "GT3_Service_Flap_Aero_Matte_Black": "Pivot_Service_Flap",
    }
    for wheel in ("FL", "FR", "RL", "RR"):
        parts["GT3_YSpoke_Valve_" + wheel] = "Pivot_WheelSpin_" + wheel
    for name, pivot in parts.items():
        if parent.get(name) != pivot:
            raise ValueError(f"{name} must move with {pivot}")

    check_outlets(model)

    # The outer backlight previously dipped as it came out of the lower seal.
    glass, glass_mesh = upper_surface(model, "GT3_Glass_RearFastback_Rear_Window_Smok")
    x = np.arange(-1590, -945, 10)
    z = glass(x[:, None], [-460, -423, 0, 423, 460])
    rise = np.diff(z, axis=0)
    # Departure from the chord between points 60 mm either side of the sample.
    sag = (z[12:] + z[:-12]) / 2 - z[6:-6]
    print(f"Rear glass rise per 10 mm: {rise.min():.2f} to {rise.max():.2f} mm")
    print(f"Maximum glass sag below a 120 mm chord: {sag.max():.2f} mm")
    if rise.min() < 1.4 or rise.max() > 3.8 or sag.max() > 0.6:
        raise ValueError("Check the curve from the lower window seal to the roof")
    if np.max(np.abs(z - z[:, ::-1])) > 0.25:
        raise ValueError("Rear glass symmetry has changed")

    # Stay on the painted crown, between the side window and the wheel lip.
    paint, paint_mesh = upper_surface(model, SHELL)
    x = np.arange(-1580, -780, 10)[:, None]
    y = np.arange(726, 806, 10)
    h = paint(x, y)
    difference = np.max(np.abs(h - paint(x, -y)))
    bend = np.max(np.abs(np.diff(h, n=2, axis=0)))
    crest = paint(-1228.5, 770.0)
    print(f"Quarter height at the axle, 770 mm off center: {crest:.2f} mm")
    print(f"Maximum side difference: {difference:.3f} mm")
    print(f"Maximum change of rise over successive 10 mm samples: {bend:.3f} mm")
    if difference > 0.20 or bend > 0.33 or not 875 < crest < 882:
        raise ValueError("Check the shape of the rear fenders and their join to the pillars")

    # The former almost-flat crown ended in a tight corner above each
    # wheel. A single height at the axle would not detect that shape.
    stations = np.array([-1440.0, -1360.0, -1228.5, -1080.0])[:, None]
    span = np.arange(760.0, 901.0, 10.0)
    cross = paint(stations, span)
    drop = cross[:, 1] - cross[:, 11]
    print(f"Shoulder drop between Y = 770 and 870 mm: {drop.round(2)} mm")
    if np.max(np.abs(drop - [69.2, 55.9, 49.3, 50.2])) > 2.5:
        raise ValueError("Check the radius of the outer shoulders")
    if np.max(np.diff(cross, axis=1)) >= 0 or np.max(np.diff(cross, n=2, axis=1)) > 0.08:
        raise ValueError("A hollow or ridge interrupts the outward roll of the fender")
    if np.max(np.abs(cross - paint(stations, -span))) > 0.25:
        raise ValueError("The two shoulders do not match")

    # Probe the painted overhang from the top. On a truncated lip the last
    # two rays miss the crest or land on the low sill above the lamp.
    deck, deck_mesh = upper_surface(model, "GT3_GT3_Rear_Ducktail_Lip_Lugano_Blue_Q5G")
    edge_x = np.array([-2187.0, -2154.0, -2117.0, -2060.0])
    edge_y = np.array([35.0, 305.0, 450.0, 520.0])
    top = deck(edge_x, edge_y)
    print(f"Upper lip heights from center to shoulder: {top.round(2)} mm")
    if np.max(abs(top - [910.1, 903.1, 890.4, 876.5])) > 2.5:
        raise ValueError("Check the sweep and reach of the deck lip")
    if np.max(abs(top - deck(edge_x, -edge_y))) > 0.25:
        raise ValueError("Deck lip symmetry has changed")

    model.part(BODY, "GT3_Taillight_LED_Tail_Red")
    led, _, _ = model.read("GT3_Taillight_LED_Tail_Red")
    if np.ptp(led[:, 1]) < 1450 or led[:, 2].min() < 745 or led[:, 2].max() > 796:
        raise ValueError("Check the light strip in its recess")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
