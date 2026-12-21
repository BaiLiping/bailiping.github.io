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
            hubFL=(123.5, 447.0),
            hubRL=(301.0, 550.5),
            mirrorL=(145.0, 404.5),
            mirrorR=(385.5, 319.5),
            lockL=(277.0, 408.5),
            ledL=(364.0, 450.0),
            frontTopL=(302.5, 429.0),
            frontBaseL=(307.5, 458.0),
            trailingTopL=(360.0, 446.5),
            trailingBaseL=(367.0, 481.0),
            frontTopR=(579.0, 317.0),
            trailingTopR=(647.5, 326.5),
            trailingBaseR=(647.5, 352.0),
            light1L=(405.5, 488.0),
            light2L=(382.5, 494.0),
            light3L=(358.0, 500.5),
            light1R=(572.5, 409.0),
            light2R=(580.5, 400.0),
            light3R=(588.0, 391.0),
            tail=(499.0, 450.5),
            pipeL=(448.0, 566.0),
            pipeR=(594.5, 485.5),
            logotype=(522.0, 510.0),
            refL=(395.0, 563.5),
        ),
    ),
    (
        (1040, 624),
        (180, 0, 0, 11000, 0.238),
        dict(
            light1L=(344.0, 280.0),
            light2L=(312.5, 279.5),
            light3L=(281.0, 279.0),
            light1R=(696.0, 280.0),
            light2R=(727.5, 279.5),
            light3R=(759.0, 279.0),
            tail=(520.0, 283.5),
            ledL=(228.5, 168.5),
            ledR=(811.5, 168.5),
            trailingTopL=(219.5, 154.5),
            trailingTopR=(820.5, 154.5),
            trailingBaseL=(219.5, 201.5),
            trailingBaseR=(820.5, 201.5),
            pipeL=(356.5, 403.5),
            pipeR=(683.5, 403.5),
            sensor=(520.0, 324.0),
            logotype=(520.0, 377.0),
            refL=(291.0, 378.0),
            refR=(749.0, 378.0),
            outerRL=(242.0, 375.5),
            outerRR=(798.0, 375.5),
        ),
    ),
    (
        (1040, 624),
        (126, -5, -9, 7000, 0.153),
        dict(
            hubFR=(768.5, 323.0),
            hubRR=(443.5, 373.5),
            rimFtR=(764.5, 286.5),
            rimFbR=(772.0, 363.0),
            lockR=(500.5, 266.5),
            mirrorR=(669.0, 249.5),
            scoop=(500.5, 235.5),
            trailingTopR=(291.5, 236.5),
            trailingBaseR=(295.0, 265.0),
            frontTopR=(377.0, 231.0),
            frontBaseR=(380.5, 257.5),
            trailingTopL=(190.0, 281.5),
            trailingBaseL=(192.5, 303.0),
            light1R=(319.0, 315.0),
            light2R=(334.5, 311.5),
            light3R=(351.5, 308.0),
            tail=(277.0, 327.0),
            plate=(257.0, 365.0),
            logotype=(261.0, 380.0),
            pipeR=(295.5, 391.0),
            pipeL=(236.0, 396.5),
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
            light1L=(338.0, 303.5),
            light2L=(306.5, 300.5),
            light3L=(273.5, 296.0),
            light1R=(702.0, 303.5),
            light2R=(733.5, 300.5),
            light3R=(766.5, 296.0),
            tail=(520.0, 310.5),
            ledL=(215.0, 205.5),
            ledR=(825.0, 205.5),
            trailingTopL=(205.5, 199.0),
            trailingTopR=(834.5, 199.0),
            trailingBaseL=(208.5, 245.5),
            trailingBaseR=(831.5, 245.5),
            frontTopL=(237.5, 171.0),
            frontTopR=(802.5, 171.0),
            pipeL=(355.5, 437.5),
            pipeR=(684.5, 437.5),
            logotype=(520.0, 413.0),
            refL=(289.0, 399.5),
            refR=(751.0, 399.5),
            roof=(520.0, 103.0),
            mirrorL=(306.5, 146.0),
            mirrorR=(733.5, 146.0),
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


# Rear cameras were registered against post-process stations. The revised
# anchors are local to those cameras so shared labels do not change the
# other seven solved frames. Panel coordinates include the rear wrap and
# the -107 mm wing translation. Inspection picks were transformed back to
# the full, uncropped image coordinate system before fitting.
rear_marks = {3, 4, 5, 8}
rear_points = dict(
    tail=(-2029, 685, 0),
    plate=(-2096, 437, 0),
    logotype=(-2078, 340, 0),
    sensor=(-2106, 524, 0),
    scoop=(-321, 1155, 0),
    roof=(0, 1100, 0),
)
for side, s in (("L", -1), ("R", 1)):
    for label, (x, y, z) in dict(
        hubF=(1300, 350, 968),
        hubR=(-1400, 367, 1002),
        mirror=(391, 892, 1013),
        lock=(-677, 922, 673),
        light1=(-1995, 702, 609),
        light2=(-1940, 703, 721),
        light3=(-1872, 704, 833),
        pipe=(-2115, 277, 566),
        led=(-2234.73, 1080.75, 995),
        trailingTop=(-2239, 1131, 1028),
        trailingBase=(-2239, 981, 1028),
        frontTop=(-1745, 1129, 991),
        frontBase=(-1745, 982, 991),
        ref=(-1900, 340, 811),
        outerR=(-1400, 367, 1014),
        rimFt=(1300, 614, 976),
        rimFb=(1300, 86, 976),
    ).items():
        rear_points[label + side] = (x, y, s * z)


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


# Overhead frame 3405 in the 25 fps premiere film. The baseline
# landmarks are fixed across shape revisions. Image coordinates were
# measured at 1920 x 800, exactly half the original size in both axes.
plan = [
    ("splitter", (2239, 118, 0), (1553, 403)),
    ("nose", (2115, 373, 0), (1526, 402)),
    ("badge", (2034, 471, 0), (1511, 402)),
    ("screen", (1210, 717, 0), (1308, 401)),
    ("roof", (622, 1033, 0), (1111, 401)),
    ("channel", (311, 1092, 0), (1018, 400)),
    ("intake", (-350, 1157, 0), (834, 399)),
    ("collar", (-1200, 862, 0), (598, 398)),
    ("ghost", (-1398, 827, 0), (552, 397)),
    ("deck", (-1730, 800, 0), (464, 396)),
    ("aft", (-2239, 1100, 0), (322, 395)),
]
pairs = [
    ("flamp", (1864, 544, 700), (1452, 217), (1450, 584)),
    ("wind", (403, 774, 747), (1075, 191), (1071, 609)),
    ("roofCorner", (-428, 977, 552), (811, 249), (811, 550)),
    ("hood", (1960, 538, 200), (1473, 346), (1471, 458)),
    ("seam", (-502, 715, 946), (784, 159), (781, 652)),
    ("arch", (1300, 695, 989), (1284, 136), (1282, 670)),
    ("rear", (-1400, 746, 1011), (555, 134), (554, 671)),
    ("pillar", (-677, 926, 633), (746, 241), (744, 557)),
    ("wing", (-1745, 1129, 991), (438, 134), (436, 670)),
]
plan += [
    (k + side, (x, y, z * s), pix)
    for k, (x, y, z), a, b in pairs
    for side, s, pix in [("L", -1, a), ("R", 1, b)]
]

picks.append(((1920, 800), (90, 90, 0.34, 24000, 0.275), {key: xy for key, point, xy in plan}))
plan_points = {key: point for key, point, xy in plan}


def overhead_fit(xyz, target):
    # Near the pole, yaw and roll are coupled. Constrain the camera to
    # a vertical orientation and regularise the slight roll of the car.
    factors = {
        "deck": 0.2,
        "pillar": 0.15,
        "rear": 0.25,
        "wing": 0.3,
        "wind": 0.45,
        "screen": 0.35,
        "ghost": 0.2,
        "seam": 0.5,
        "roofCorner": 0.6,
        "intake": 0.68,
        "collar": 0.4,
    }
    weights = np.array([factors.get(k.rstrip("LR"), 1) for k in plan_points])

    def error(v):
        delta = project(v, xyz, (1920, 800)) - target
        return np.r_[
            (delta * weights[:, None]).ravel(),
            (v[0] - pi / 2) * 800,
            (v[1] - pi / 2) * 700,
            (v[2] - 0.006) * 900,
        ]

    return least_squares(
        error,
        [pi / 2, pi / 2, 0.006, 24000, 0.275, 79, 0],
        bounds=([1, 1.5, -0.4, 6500, 0.23, -280, -90], [2, pi / 2, 0.4, 90000, 0.32, 280, 90]),
        loss="soft_l1",
        f_scale=4,
        x_scale="jac",
    )


def cluster_camera(frame, announce=True):
    # Approximate dial centres, bezel, wheel rim and horn pad in millimetres.
    # Factory instrument photograph, 1090 x 654 working copy.
    picks = [
        ("left hub", (259, 653, -418), (242, 372)),
        ("right hub", (259, 653, -272), (817, 372)),
        ("left rim", (269, 696, -418), (242, 199)),
        ("right rim", (269, 696, -272), (817, 199)),
        ("G meter", (269, 693, -345), (544, 215)),
        ("hub crown", (132, 683, -345), (544, 483)),
        ("rim inner", (178, 757, -345), (545, 92)),
    ]
    xyz = np.array([p for k, p, q in picks])
    target = np.array([q for k, p, q in picks])

    def delta(p):
        y, z, pitch, f = p
        eye = np.array([-315, y, z])
        direction = np.array([cos(pitch), sin(pitch), 0])
        right = np.array([0, 0, 1.0])
        up = np.cross(right, direction)
        uv = np.stack(((xyz - eye) @ right, -(xyz - eye) @ up), axis=1) * f / ((xyz - eye) @ direction)[
            :, None
        ] + [545, 327]
        return (uv - target).ravel()

    result = least_squares(
        delta, [907, -343, -0.405, 2490], bounds=([820, -351, -0.55, 1800], [939, -339, -0.28, 3000])
    )
    y, z, pitch, f = result.x
    eye = np.array([-315, y, z])
    d = (259 + 315) / cos(pitch)
    aim = eye + np.array([cos(pitch), sin(pitch), 0]) * d
    width, height = frame["width"], frame["height"]
    scale = width / 1090
    viewer = dict(
        theta=pi,
        phi=pi / 2 + pitch,
        roll=0.0,
        radius=d * 327 / (18 * f * tan(pi / 12)),
        fov=degrees(2 * atan(327 / f)),
        center=list(aim / 18),
    )
    errors = np.linalg.norm(delta(result.x).reshape(-1, 2), axis=1) * scale
    if announce:
        print(frame["id"], "eye", eye, "aim", aim, viewer, "median error", np.median(errors))
    return dict(
        viewer=viewer,
        revision="ccgt1-chronocluster-r9",
        solved=dict(
            position=list(eye / 18),
            target=list(aim / 18),
            roll=0.0,
            width=width,
            height=height,
            fy=f * scale,
            cx=width / 2,
            cy=height / 2,
            crop=None,
            projection="centred perspective",
            units="18 mm",
            state="parked",
        ),
        anchors=[n for n, p, q in picks],
        checks=["paddle slots", "auxiliary gauges", "speedometer"],
        residuals_px={n: round(float(err), 2) for (n, p, q), err in zip(picks, errors)},
    )


def solve(i, f, verbose=False):
    wh, start, anchors = picks[i]
    target = np.array(list(anchors.values()))
    locations = plan_points if i == 11 else rear_points if i in rear_marks else points
    xyz = np.array([locations[name] for name in anchors])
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
    if i in rear_marks:
        # Keep the hub span on both obliques. The rear-right studio image
        # shows supports under the body, so some wheel offset remains.
        # Prioritize the six lamp centres over the mirror bounds in the
        # elevated rear view. Points directly visible from the back get
        # equal weight there, including the sensor and reflector centres.
        weights = np.array(
            [
                2.5
                if n.startswith("hub")
                else 1.0
                if i == 4
                else 1.35
                if i == 8 and n.startswith("light")
                else 0.50
                if n.startswith(
                    (
                        "ref",
                        "rim",
                        "contact",
                        "lock",
                        "mirror",
                        "roof",
                        "scoop",
                        "plate",
                        "frontTop",
                        "logotype",
                    )
                )
                else 1.0
                for n in anchors
            ]
        )

    p0 = np.r_[np.radians(start[:3]), start[3:], 0.0, 0.0]

    def error(p):
        return ((project(p, xyz, wh) - target) * weights[:, None]).flatten()

    res = (
        overhead_fit(xyz, target)
        if i == 11
        else least_squares(
            error,
            p0,
            bounds=(
                [-4, -0.52, -0.65, 3700, 0.06, -1400, -1400],
                [4, 1.52, 0.65, 13500 if i == 5 else 50000, 0.48, 1400, 1400],
            ),
            x_scale="jac",
            loss="linear" if i in rear_marks else "soft_l1",
            f_scale=4,
        )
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
    if i in (9, 10):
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
        revision="ccgt1-overhead-r8" if i == 11 else "ccgt1-rear-r7" if i in rear_marks else REV,
        solved=solved,
        anchors=list(anchors),
        checks=["canopy", "hood apertures", "wing chord"]
        if i == 11
        else ["arch clearance", "window surround", "spoiler supports"],
        residuals_px={name: round(err[j] * scale, 2) for j, name in enumerate(anchors)},
    )


def main():
    inv = json.loads((ROOT / "inventory.json").read_text())
    frames = sorted((f for f in inv["frames"] if f["id"].startswith("view-")), key=lambda f: f["id"])
    assert len(frames) == len(picks) + 1 and frames[-1]["id"] == "view-12"
    cams = {f["id"]: solve(i, f, "-v" in sys.argv) for i, f in enumerate(frames[:-1])}
    cams["view-12"] = cluster_camera(frames[-1])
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
    listing[12].update(interior=True, sourcePhoto=frames[12]["original_url"])
    listing[11]["sourceFrame"] = frames[11]["original_url"]
    (ROOT / "cameras.json").write_text(json.dumps(cams, indent=2) + "\n")
    dest = ROOT / "site" / "koenigsegg-ccgt1"
    if not dest.exists():
        dest = ROOT
    (dest / "koenigsegg-views.json").write_text(json.dumps(listing, indent=2) + "\n")


if __name__ == "__main__":
    main()
