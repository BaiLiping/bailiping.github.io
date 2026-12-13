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


def check(path):
    model = MatModel(path, 18, sha256(path.read_bytes()).hexdigest())
    parent = {
        model.g["nodes"][i]["name"]: name
        for name, node in model.nodes.items()
        for i in node.get("children", [])
    }
    parts = {
        "GT3_Body_Shell_Rear_Apron": BODY,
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
    if difference > 0.20 or bend > 0.33 or not 880 < crest < 891:
        raise ValueError("Check the shape of the rear fenders and their join to the pillars")

    model.part(BODY, "GT3_Taillight_LED_Tail_Red")
    led, _, _ = model.read("GT3_Taillight_LED_Tail_Red")
    if np.ptp(led[:, 1]) < 1450 or led[:, 2].min() < 745 or led[:, 2].max() > 796:
        raise ValueError("Check the light strip in its recess")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
