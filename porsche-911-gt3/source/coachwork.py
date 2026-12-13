"""Reconstruct the GT3 body after the front pass and before contact shading.

The construction frame uses full-size millimetres, X forward, Y left, Z up.
All edits are expressed in the closed, assembled vehicle frame. The writer
restores the original local coordinate systems for moving components.
"""
from pathlib import Path
import sys
import numpy as np
from surface import Car as FrontCar, MatModel, BODY

INPUT_SHA256 = "5a1af65e1acd6aabaf78f704b1cfeb8446ee1491123c130a357ace2184e4b07b"


class Car(FrontCar):
    def __init__(self, path):
        MatModel.__init__(self, path, 18, INPUT_SHA256)
        self.lookup = {n["name"]: i for i, n in enumerate(self.g["nodes"])}
        self.parents = {j: p["name"] for p in self.g["nodes"] for j in p.get("children", [])}
        self.mats = {m["name"][4:]: i for i, m in enumerate(self.g["materials"])}
        self.paint = self.mats["Lugano_Blue_Q5G"]
        self.black = self.mats["Aero_Matte_Black"]
        self.seal = self.mats["Black_Duct"]
        self.cache = {}

    def part(self, parent, name):
        MatModel.part(self, parent, name)
        while self.lookup[parent] in self.parents:
            parent = self.parents[self.lookup[parent]]
            node = self.nodes[parent]
            if any(k in node for k in ("rotation", "matrix", "scale")):
                raise ValueError(f"Unexpected transform on {parent}")
            self.t = self.t + np.asarray(node.get("translation", [0, 0, 0]))

    def use(self, name, parent=BODY):
        if name in self.nodes:
            parent = self.parents[self.lookup[name]]
            self.replacements[name] = True
        self.part(parent, name)


def build(src, dst):
    if src.resolve() == dst.resolve():
        raise ValueError("Keep the unmodified input for future builds")
    import quarters
    import valance
    import aft_wing
    from rear_fascia import Fascia
    import lightbar
    import flanks
    import glazing
    import fastback
    import tyres
    import wheels

    car = Car(src)
    skin = quarters.build(car)
    valance.build(car)
    aft_wing.build(car)
    fascia = Fascia(skin)
    fascia.build(car)
    lightbar.build(car, fascia)
    flanks.build(car)
    glazing.build(car)
    fastback.build(car)
    tyres.build(car)
    wheels.build(car)
    car.save(dst)


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
