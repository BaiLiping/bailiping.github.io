"""Fit the CCGT1 release camera set to the uncropped Koenigsegg frames.

Run python3 solve.py alongside inventory.json. Requires scipy and numpy.
The manual picks below are in full-image preview pixels. The solver scales
them uniformly into each native image, with no crop or warp. The solved
camera coordinates and viewer targets use one unit per 18 real mm.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from math import *

ROOT = Path(__file__).resolve().parent
REV = "ccgt1-stations-r6"
points = {
    "scoop": (-320, 1160, 0),
    "roof": (0, 1100, 0),
    "badge": (2034, 471, 0),
    "splitter": (2239, 126, 0),
    "diffuser": (-2153, 100, 0),
    "tail": (-2059, 655, 0),
    "wing": (-2130, 1095, 0),
    "windscreen": (1210, 717, 0),
}
for side, s in [("L", -1), ("R", 1)]:
    for label, (x, y, z) in dict(
        hubF=(1300, 350, 969),
        hubR=(-1400, 367, 1003),
        contactF=(1300, 0, 850),
        contactR=(-1400, 0, 846),
        outerF=(1300, 350, 987),
        outerR=(-1400, 367, 1014),
        mirror=(393, 898, 1010),
        wing=(-1991, 1055, 1021),
        edge=(-2230, 1087, 1017),
        lamp=(1845, 540, 692),
        inlet=(2040, 318, 630),
        light1=(-2030, 681, 606),
        light3=(-1901, 701, 816),
        pipe=(-2126, 277, 575),
        fence=(-2153, 100, 742),
        cheek=(1560, 434, 989),
        skirt=(1800, 230, 1015),
        lock=(-665, 931, 661),
        rimFt=(1300, 614, 973),
        rimFb=(1300, 86, 973),
        rimRt=(-1400, 644, 1008),
        rimRb=(-1400, 90, 1008),
        door=(-490, 765, 910),
    ).items():
        points[label + side] = (x, y, s * z)

# Angles are azimuth, elevation and camera roll, followed by eye distance
# in millimetres and a rough initial scale in working pixels per real mm.
picks = [
    (
        (1040, 624),
        (0, 2, 0, 10500, 0.228),
        dict(
            badge=(520, 358),
            splitter=(520, 454),
            roof=(520, 192),
            scoop=(520, 181),
            mirrorL=(758, 241),
            mirrorR=(282, 241),
            wingL=(702, 215),
            wingR=(338, 215),
            lampL=(710, 333),
            lampR=(330, 333),
            inletL=(694, 404),
            inletR=(346, 404),
            cheekR=(256, 360),
            cheekL=(784, 360),
            contactFL=(740, 477),
            contactFR=(300, 477),
        ),
    ),
    (
        (752, 940),
        (-47, 12, -5, 7500, 0.162),
        dict(
            hubFL=(395, 541),
            hubRL=(638, 448),
            lockL=(525, 392),
            mirrorL=(497, 411),
            mirrorR=(261, 429),
            badge=(150, 555),
            splitter=(146, 626),
            wingL=(657, 347),
            scoop=(427, 369),
            roof=(388, 378),
            lampL=(269, 531),
            lampR=(106, 529),
            inletL=(240, 591),
        ),
    ),
    (
        (1040, 624),
        (-90, 1, 0, 14500, 0.144),
        dict(
            hubFL=(327, 372),
            hubRL=(740, 369),
            lockL=(623, 286),
            contactFL=(327, 425),
            contactRL=(740, 425),
            mirrorL=(468, 289),
            scoop=(573, 248),
            roof=(520, 257),
            wingL=(822, 262),
            splitter=(187, 404),
            fenceL=(844, 406),
            light3L=(803, 312),
        ),
    ),
    (
        (752, 940),
        (-133, 29, 0, 6500, 0.135),
        dict(
            hubFL=(122, 442),
            hubRL=(301, 547),
            lockL=(276, 410),
            mirrorL=(145, 404),
            mirrorR=(386, 319),
            scoop=(315, 329),
            wingL=(335, 455),
            wingR=(612, 336),
            edgeL=(362, 453),
            edgeR=(644, 327),
            light1L=(405, 489),
            light3L=(357, 502),
            light1R=(573, 410),
            light3R=(590, 392),
            pipeL=(447, 567),
            pipeR=(594, 484),
            tail=(500, 455),
        ),
    ),
    (
        (1040, 624),
        (180, 0, 0, 11000, 0.238),
        dict(
            tail=(520, 285),
            edgeL=(221, 168),
            edgeR=(819, 168),
            light1L=(343, 279),
            light1R=(697, 279),
            light3L=(281, 279),
            light3R=(759, 279),
            pipeL=(356, 403),
            pipeR=(684, 403),
            fenceL=(306, 468),
            fenceR=(734, 468),
            outerRL=(242, 377),
            outerRR=(798, 377),
            contactRL=(290, 475),
            contactRR=(750, 475),
        ),
    ),
    (
        (1040, 624),
        (126, -5, -9, 7000, 0.153),
        dict(
            hubFR=(770, 322),
            hubRR=(445, 375),
            lockR=(501, 267),
            rimFtR=(765, 283),
            rimFbR=(775, 363),
            rimRtR=(437, 325),
            rimRbR=(450, 423),
            mirrorR=(669, 250),
            scoop=(500, 236),
            wingR=(335, 247),
            wingL=(212, 291),
            edgeR=(292, 246),
            edgeL=(192, 288),
            light1R=(317, 315),
            light3R=(350, 308),
            pipeL=(236, 397),
            pipeR=(302, 388),
            tail=(278, 328),
        ),
    ),
    (
        (1040, 585),
        (0, 30, 0, 7700, 0.143),
        dict(
            scoop=(520, 140),
            badge=(520, 429),
            splitter=(520, 498),
            windscreen=(520, 315),
            mirrorL=(677, 224),
            mirrorR=(363, 224),
            wingL=(637, 99),
            wingR=(403, 99),
            lampL=(645, 395),
            lampR=(395, 395),
            inletL=(634, 449),
            inletR=(406, 449),
        ),
    ),
    (
        (752, 940),
        (-72, 32, -1, 8600, 0.12),
        dict(
            hubFL=(209, 583),
            hubRL=(560, 506),
            lockL=(444, 440),
            mirrorL=(317, 501),
            mirrorR=(302, 385),
            scoop=(385, 380),
            wingL=(626, 411),
            wingR=(549, 316),
            light3L=(612, 440),
            badge=(119, 526),
            lampL=(122, 561),
            fenceL=(641, 496),
        ),
    ),
    (
        (1040, 637),
        (180, 16, 0, 9800, 0.232),
        dict(
            tail=(520, 311),
            roof=(520, 103),
            edgeL=(208, 206),
            edgeR=(832, 206),
            mirrorL=(308, 146),
            mirrorR=(732, 146),
            light1L=(339, 304),
            light1R=(701, 304),
            light3L=(274, 296),
            light3R=(766, 296),
            pipeL=(354, 438),
            pipeR=(686, 438),
            outerRL=(240, 358),
            outerRR=(800, 358),
            contactRL=(282, 460),
            contactRR=(758, 460),
        ),
    ),
    (
        (752, 940),
        (0, 6, 0, 6600, 0.157),
        dict(
            badge=(376, 608),
            splitter=(376, 696),
            scoop=(376, 447),
            roof=(376, 456),
            wingR=(262, 465),
            wingL=(490, 465),
            lampR=(220, 582),
            lampL=(532, 582),
            inletR=(230, 645),
            inletL=(522, 645),
            cheekR=(165, 602),
            cheekL=(587, 602),
            skirtR=(153, 631),
            skirtL=(599, 631),
        ),
    ),
    (
        (752, 940),
        (0, 33, 0, 6700, 0.161),
        dict(
            badge=(376, 659),
            splitter=(376, 736),
            scoop=(376, 338),
            windscreen=(376, 533),
            wingR=(245, 291),
            wingL=(507, 291),
            lampR=(233, 623),
            lampL=(519, 623),
            inletR=(248, 683),
            inletL=(504, 683),
        ),
    ),
]


def axes(p):
    t, e, r = p[:3]
    view = np.array([cos(e) * cos(t), sin(e), cos(e) * sin(t)])
    right = np.array([sin(t), 0, -cos(t)])
    up = np.cross(view, right)
    return view, cos(r) * right + sin(r) * up, cos(r) * up - sin(r) * right


ref = np.array([0, 570, 0])


def project(p, xyz, wh):
    view, right, up = axes(p)
    _, _, _, dist, scale, dx, dy = p
    target = ref + dx * right + dy * up
    q = xyz - target
    return (np.stack([q @ right, -q @ up], axis=-1) * scale / (1 - q @ view / dist)[:, None]) + np.array(
        wh
    ) * 0.5


def solve(i, f, verbose=False):
    wh, start, anchors = picks[i]
    target = np.array(list(anchors.values()))
    xyz = np.array([points[name] for name in anchors])
    # Wheel centres and tread positions are constrained directly by the
    # published wheelbase and tyre sizes. Other locations are estimates.
    weights = np.array(
        [
            3
            if name.startswith("hub")
            else 0.55
            if name.startswith(("lamp", "wind", "contact", "inlet", "cheek", "fence", "skirt"))
            else 1
            for name in anchors
        ]
    )
    if i == 3:
        weights[:2] = 6
    if i == 5:
        weights[:2] = 6
        weights[3:7] = 1.2
        for n in ("wingL", "wingR", "edgeR", "edgeL"):
            weights[list(anchors).index(n)] = 1.5

    p0 = np.r_[np.radians(start[:3]), start[3:], 0.0, 0.0]

    def error(p):
        return ((project(p, xyz, wh) - target) * weights[:, None]).flatten()

    res = least_squares(
        error,
        p0,
        bounds=(
            [-4, -0.52, -0.65, 3700, 0.06, -1400, -1400],
            [4, 1.52, 0.65, 13500 if i == 5 else 50000, 0.48, 1400, 1400],
        ),
        x_scale="jac",
        loss="soft_l1",
        f_scale=4,
    )
    t, e, r, d, s, x, y = res.x
    view, right, up = axes(res.x)
    aim = (ref + x * right + y * up) / 18
    eye = aim + view * d / 18
    fy = d * s * f["height"] / wh[1]
    viewer = dict(
        theta=t,
        phi=pi / 2 - e,
        roll=r,
        center=aim.tolist(),
        radius=wh[1] / (36 * s * tan(pi / 12)),
        fov=degrees(2 * atan(f["height"] / 2 / fy)),
    )
    if i >= 9:
        viewer["panels"] = dict(left=1, right=1)
    delta = project(res.x, xyz, wh) - target
    err = np.linalg.norm(delta, axis=1)
    scale = f["height"] / wh[1]
    print(
        f["id"],
        "angles",
        np.degrees(res.x[:3]).round(2),
        "distance",
        round(d),
        "median/max",
        round(np.median(err), 2),
        round(err.max(), 2),
        "at",
        wh,
    )
    if verbose:
        print(
            " ".join("%s(%d,%d)" % (name, round(dx), round(dy)) for name, (dx, dy) in zip(anchors, delta))
        )
    solved = dict(
        position=eye.tolist(),
        target=aim.tolist(),
        roll=r,
        width=f["width"],
        height=f["height"],
        fy=fy,
        cx=f["width"] / 2,
        cy=f["height"] / 2,
        crop=None,
        projection="centred perspective",
        units="18 mm",
        state=f["state"],
    )
    return dict(
        viewer=viewer,
        revision=REV,
        solved=solved,
        anchors=list(anchors),
        checks=["arch clearance", "window surround", "spoiler supports"],
        residuals_px={name: round(err[j] * scale, 2) for j, name in enumerate(anchors)},
    )


def main():
    inv = json.loads((ROOT / "inventory.json").read_text())
    frames = sorted((f for f in inv["frames"] if f["id"].startswith("view-")), key=lambda f: f["id"])
    assert len(frames) == len(picks)
    cams = {f["id"]: solve(i, f, "-v" in sys.argv) for i, f in enumerate(frames)}
    listing = [
        dict(
            label=f["view"],
            image="koenigsegg-views/" + f["id"] + ".webp",
            width=f["width"],
            height=f["height"],
            **cams[f["id"]]["viewer"]
        )
        for f in frames
    ]
    (ROOT / "cameras.json").write_text(json.dumps(cams, indent=2) + "\n")
    dest = ROOT / "site" / "koenigsegg-ccgt1"
    if not dest.exists():
        dest = ROOT
    (dest / "koenigsegg-views.json").write_text(json.dumps(listing, indent=2) + "\n")


if __name__ == "__main__":
    main()
