"""Check the GT3 crown, shoulder height and moving lid on the exported mesh.

The tolerances cover the photo fit and Draco quantization. They are visual
regression checks on this model, not dimensions for a factory part.
"""

from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import LinearNDInterpolator

from surface import BODY, HOOD, LID, MatModel


def check(path):
    model = MatModel(path, 18, sha256(path.read_bytes()).hexdigest())

    def upper(parent, name):
        node = model.nodes[parent]
        children = {model.g["nodes"][i]["name"] for i in node["children"]}
        if name not in children:
            raise ValueError(f"{name} must move with {parent}")
        model.part(parent, name)
        if parent == LID:
            model.t = model.t + np.array(model.nodes[BODY]["translation"])
        v, n, _ = model.read(name)
        v = v[n[:, 2] > 0.5]
        return LinearNDInterpolator(v[:, :2], v[:, 2])

    hood = upper(LID, HOOD)
    # Stay ahead of the hinges and behind the intentional vent recesses.
    x = np.arange(1150, 1751, 25)[:, None]
    y = np.arange(-450, 451, 25)
    z = hood(x, y)
    if not np.isfinite(z).all() or np.max(np.abs(z - z[:, ::-1])) > 0.5:
        raise ValueError("Check coverage and symmetry of the painted lid")
    crown = z[:, len(y) // 2] - (z[:, 0] + z[:, -1]) / 2
    mid = int(np.flatnonzero(x[:, 0] == 1500)[0])
    print(f"Center height relative to ±450 mm at X = 1500 mm: {crown[mid]:+.1f} mm")
    if crown.min() < -4 or crown.max() > 14 or not 1 < crown[mid] < 9:
        raise ValueError("The center of the lid must have a shallow crown")
    # At the spine the slope down to the badge should steepen smoothly.
    spine = hood(np.arange(1150, 2101, 50), 0)
    if not (np.all(np.diff(spine) < 0) and np.all(np.diff(spine, n=2) < 0.15)):
        raise ValueError("Check the curve from the windshield to the badge")

    wing = upper(BODY, "GT3_Body_Shell_Forward_Fenders")
    for sign in (-1, 1):
        peak = np.max(wing(1500, sign * np.arange(570, 741)))
        rise = peak - hood(1500, 0)
        print(f"Fender {sign:+d} above the hood center: {rise:.1f} mm")
        if not 14 < rise < 28:
            raise ValueError("Check the shoulder between the lid and lamp")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
