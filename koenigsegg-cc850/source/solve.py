"""Fit fixed studio poses from landmarks on the 2022 CC850. Angles in radians in outputs."""
import json
from pathlib import Path
import numpy as np
from math import *
from scipy.optimize import least_squares

root = Path(__file__).resolve().parent
frames = json.loads((root / "inventory.json").read_text())["frames"][:11]
pts = dict(
    roof=(0, 1127, 0),
    tip=(2209, 100, 0),
    badge=(2097, 467, 0),
    seal=(2192, 370, 0),
    pipe=(-2154, 254, 0),
    tail=(-2098, 592, 0),
    inlet=(-429, 1080, 0),
    frontGlass=(622, 1048, 0),
    skylight=(289, 1086, 0),
    mark=(-1402, 831, 0),
    exchanger=(-1661, 797, 0),
    cover=(-1067, 886, 0),
    blade=(-1961, 749, 0),
)
for s, L in [(-1, "L"), (1, "R")]:
    for k, (x, y, z) in dict(
        hubF=(1300, 347, 978),
        hubR=(-1400, 364, 1003),
        topF=(1300, 610, 978),
        topR=(-1400, 642, 1003),
        bottomF=(1300, 83, 978),
        bottomR=(-1400, 86, 1003),
        front=(1300, 0, 850),
        back=(-1400, 0, 846),
        mirror=(373, 902, 1019),
        lamp=(1944, 525, 700),
        emblem=(552, 655, 930),
        arch=(1300, 748, 981),
        intake=(-658, 434, 923),
        post=(-502, 818, 912),
        sill=(525, 249, 899),
        light=(-2034, 720, 616),
        outer=(-1916, 723, 841),
        foot=(-1821, 808, 325),
        fin=(-2116, 100, 446),
        slot=(1450, 674, 452),
        edge=(-1958, 773, 534),
        wiper=(1325, 728, 8),
    ).items():
        pts[k + L] = (x, y, s * z)
# Starting azimuth, elevation, roll, range and preview pixels/mm. All preview
# positions are measured in uncropped 1560 x 873 or 648 x 1050 images.
views = [
    (
        (0, 2, 0, 18500, 0.368),
        dict(
            roof=(780, 243),
            tip=(780, 633),
            seal=(780, 518),
            badge=(780, 478),
            lampL=(1061, 444),
            lampR=(499, 444),
            mirrorL=(1138, 313),
            mirrorR=(422, 313),
            archL=(1123, 356),
            archR=(437, 356),
            frontL=(1107, 641),
            frontR=(453, 641),
        ),
    ),
    (
        (-54, 1, -1, 6100, 0.321),
        dict(
            hubFL=(785, 550),
            hubRL=(1315, 501),
            topFL=(785, 447),
            bottomFL=(785, 631),
            mirrorL=(994, 374),
            roof=(875, 322),
            emblemL=(922, 430),
            intakeL=(1151, 510),
            lampL=(516, 480),
            badge=(368, 502),
            tip=(342, 600),
            frontGlass=(790, 341),
            postL=(1145, 407),
        ),
    ),
    (
        (-90, 1, 0, 28000, 0.254),
        dict(
            hubFL=(451, 486),
            hubRL=(1158, 481),
            topFL=(451, 418),
            bottomFL=(451, 557),
            topRL=(1158, 410),
            bottomRL=(1158, 555),
            frontL=(451, 575),
            backL=(1158, 575),
            roof=(779, 287),
            frontGlass=(612, 310),
            emblemL=(641, 402),
            intakeL=(951, 465),
            mirrorL=(693, 346),
            postL=(927, 362),
            tip=(218, 548),
            pipe=(1321, 516),
            sillL=(646, 514),
            lampL=(290, 439),
            outerL=(1284, 382),
        ),
    ),
    (
        (180, 38, 0, 9500, 0.256),
        dict(
            mirrorL=(519, 220),
            mirrorR=(1041, 220),
            pipe=(779, 716),
            mark=(779, 426),
            inlet=(779, 278),
            edgeR=(942, 557),
            edgeL=(616, 557),
            lightL=(590, 582),
            outerL=(518, 567),
            lightR=(968, 582),
            outerR=(1038, 567),
            skylight=(779, 174),
            slotL=(674, 150),
            slotR=(884, 150),
            footL=(676, 534),
            footR=(883, 534),
            finL=(641, 754),
            finR=(916, 754),
        ),
    ),
    (
        (132, 0, 0, 6000, 0.34),
        dict(
            hubRR=(669, 526),
            hubFR=(1289, 544),
            topRR=(668, 425),
            bottomRR=(670, 615),
            mirrorR=(1106, 377),
            pipe=(257, 531),
            lightR=(441, 397),
            outerR=(521, 393),
            lightL=(201, 386),
            outerL=(177, 385),
            roof=(731, 293),
            emblemR=(1125, 442),
            intakeR=(856, 497),
            postR=(864, 382),
            frontGlass=(987, 333),
        ),
    ),
]


def axes(t, e, r):
    view = np.array([cos(e) * cos(t), sin(e), cos(e) * sin(t)])
    right = np.array([sin(t), 0, -cos(t)])
    up = np.cross(view, right)
    return view, cos(r) * right + sin(r) * up, cos(r) * up - sin(r) * right


def project(v, xyz, ref, wh):
    t, e, r, d, s, x, y = v
    eye, right, up = axes(t, e, r)
    q = xyz - ref - x * right - y * up
    return (
        np.stack((q @ right, -q @ up), axis=1) * s / (1 - q @ eye / d)[:, None]
        + np.array(wh) * 0.5
    )


def solve(i, f, ref, init, coords, marks, limits, wh=(1560, 873)):
    loc = np.array([coords[k] for k in marks])
    target = np.array(list(marks.values()))
    v = np.r_[np.radians(init[:3]), init[3:], 0.0, 0.0]
    weights = np.array(
        [
            3
            if k.startswith("hub")
            else 1.5
            if k.startswith(("top", "bottom", "pipe", "inlet"))
            else 1
            for k in marks
        ]
    )

    def error(q):
        err = ((project(q, loc, ref, wh) - target) * weights[:, None]).flatten()
        if i in (6, 7):
            # Keep the camera inside the door aperture and ahead of the backrest.
            view, right, up = axes(*q[:3])
            eye = ref + q[3] * view + q[5] * right + q[6] * up
            return np.r_[
                err,
                15 * min(0, eye[0] + 300),
                15 * max(0, eye[1] - 950),
                6 * max(0, abs(eye[2]) - 790),
            ]
        return err

    t, e, r, d, s, x, y = out = least_squares(
        error,
        v,
        bounds=(
            np.r_[
                v[0] - (0.005 if i in (0, 2, 3) else 0.43),
                (
                    0.01
                    if i == 2
                    else 0.003
                    if i == 1
                    else v[1] - (0.043 if i == 9 else 0.30)
                ),
                -0.46,
                limits[0],
                init[4] * 0.65,
                -1400,
                -1200,
            ],
            np.r_[
                v[0] + (0.005 if i in (0, 2, 3) else 0.43),
                v[1] + (0.043 if i == 9 else 0.30),
                0.46,
                limits[1],
                init[4] * 1.4,
                1400,
                1200,
            ],
        ),
        x_scale="jac",
        loss="soft_l1",
        f_scale=10,
    ).x
    view, right, up = axes(t, e, r)
    aim = ref + x * right + y * up
    native = f["width"] / wh[0]
    err = np.linalg.norm(project(out, loc, ref, wh) - target, axis=1) * native
    pose = dict(
        theta=t,
        phi=pi / 2 - e,
        roll=r,
        center=list(aim / 18),
        radius=wh[1] / (36 * s * tan(pi / 12)),
        fov=degrees(2 * atan(wh[1] / (2 * d * s))),
    )
    print(
        i,
        np.round(np.degrees(out[:3]), 1),
        np.round(aim + d * view),
        np.round(aim),
        round(pose["fov"], 2),
        round(np.median(err) / native, 2),
    )
    return dict(
        viewer=pose,
        eye_mm=list(aim + d * view),
        target_mm=list(aim),
        width=f["width"],
        height=f["height"],
        fy=native * d * s,
        crop=None,
        landmarks_mm={k: coords[k] for k in marks},
        picks_px={k: list(np.round(np.array(m) * native, 1)) for k, m in marks.items()},
        errors_px=dict(zip(marks, np.round(err, 2))),
        median_px=round(np.median(err), 1),
    )


def detail(i, f):
    if i == 5:
        return solve(
            i,
            f,
            (-1400, 364, 1003),
            (72, 16, -7, 1210, 1.58),
            dict(
                hub=(-1400, 364, 1003),
                r1=(-1400, 646, 994),
                r2=(-1400, 88, 994),
                l=(-1619, 374, 989),
                l1=(-1502, 499, 1003),
                r=(-1240, 316, 1000),
                lower=(-1400, 201, 1002),
                upper=(-1302, 499, 1003),
            ),
            dict(
                hub=(359, 458),
                r1=(305, 21),
                r2=(418, 949),
                l=(19, 419),
                l1=(194, 279),
                r=(570, 478),
                lower=(411, 737),
                upper=(464, 237),
            ),
            (790, 3700),
            (648, 1050),
        )
    p = dict(
        wheel=(94, 621, -345),
        rimT=(176, 772, -345),
        rimB=(105, 468, -345),
        knob=(103, 579, 0),
        base=(115, 438, 0),
        column=(250, 698, -345),
        glass=(283, 550, 0),
        cup=(-58, 382, 0),
        screen=(351, 603, 391),
        stalk=(216, 615, -160),
        right=(-367, 832, 346),
        arm=(-170, 402, 0),
        start=(32, 432, 0),
        toggle=(206, 455, 0),
        cover=(157, 450, 43),
        tab=(88, 440, -60),
        cap=(103, 603, 0),
        left=(237, 655, -435),
        aux=(237, 655, -255),
        dialT=(271, 748, -345),
        dialB=(241, 646, -345),
        outer=(251, 698, -397),
    )
    if i == 6:
        return solve(
            i,
            f,
            (40, 530, 0),
            (-122, 13, 0, 990, 0.85),
            p,
            dict(
                wheel=(436, 375),
                rimT=(365, 179),
                rimB=(384, 532),
                knob=(647, 343),
                base=(663, 414),
                column=(310, 260),
                glass=(550, 324),
                cup=(774, 489),
                screen=(703, 239),
                arm=(854, 548),
                right=(1312, 169),
            ),
            (770, 1690),
        )
    if i == 7:
        return solve(
            i,
            f,
            (65, 535, -152),
            (118, 9, 0, 1090, 0.91),
            p,
            dict(
                wheel=(883, 362),
                rimT=(941, 196),
                rimB=(931, 501),
                knob=(1116, 487),
                base=(1132, 620),
                column=(1034, 277),
                stalk=(1102, 360),
                glass=(1267, 486),
                cup=(866, 759),
            ),
            (731, 1850),
        )
    if i == 8:
        return solve(
            i,
            f,
            (97, 477, 0),
            (-135, 36, 0, 510, 3.8),
            p,
            dict(
                cap=(623, 119),
                knob=(623, 204),
                base=(563, 535),
                start=(804, 646),
                toggle=(393, 375),
                tab=(517, 631),
                cover=(554, 430),
            ),
            (350, 1180),
        )
    return solve(
        i,
        f,
        (255, 685, -345),
        (180, 17, 0, 155, 5.1),
        p,
        dict(
            column=(777, 377),
            left=(322, 575),
            aux=(1196, 515),
            dialT=(770, 116),
            dialB=(778, 641),
            outer=(518, 375),
        ),
        (136, 161),
    )


def goodwood(f):
    # Andrew Basterfield, 13 July 2023. Full-frame picks on a 1200 px preview.
    # The moving panels are excluded from the fixed-body pose fit.
    marks = dict(
        hubFL=(206, 468),
        hubRL=(801, 508),
        topFL=(206, 410),
        bottomFL=(206, 524),
        topRL=(801, 422),
        bottomRL=(801, 591),
        frontL=(209, 540),
        backL=(803, 627),
        arch=(823, 401),
        nose=(70, 468),
        noseLamp=(144, 402),
        intakeL=(664, 446),
        windshield=(455, 270),
        roof=(563, 237),
        sill=(395, 478),
        light=(1017, 414),
        blade=(867, 339),
        strut=(867, 394),
        rearLip=(1114, 449),
        tipTail=(1125, 489),
    )
    coords = dict(
        pts,
        arch=(-1400, 753, -1010),
        nose=(2145, 311, -806),
        noseLamp=(1950, 532, -704),
        windshield=(562, 1051, -402),
        sill=(525, 249, -899),
        light=(-1970, 717, -705),
        blade=(-1107, 775, -196),
        strut=(-1540, 583, -410),
        rearLip=(-2091, 541, -55),
        tipTail=(-2154, 254, 0),
    )
    camera = solve(
        10,
        f,
        (-150, 786, 0),
        (-126, 12, 0, 5100, 0.248),
        coords,
        marks,
        (3500, 5900),
        (1200, 801),
    )
    camera["viewer"]["panels"] = {"left": 1, "right": 1, "lid": 1.0}
    camera["viewer"]["credit"] = "Andrew Basterfield"
    camera["viewer"]["sourcePhoto"] = f["source"]
    camera["viewer"]["license"] = f["license"]
    camera["viewer"]["licenseUrl"] = f["license_url"]
    return camera


cams = {}
gallery = []
for i, f in enumerate(frames):
    if i < 5:
        init, m = views[i]
        cam = solve(
            i, f, (0, 570, 0), init, pts, m, (3900, 10500 if i in (1, 4) else 50000)
        )
    elif i == 10:
        cam = goodwood(f)
    else:
        cam = detail(i, f)
    if i in (6, 7, 9):
        cam["viewer"]["clip"] = {6: 27, 7: 28, 9: 10}[i]
    if 6 <= i <= 9:
        cam["viewer"]["interior"] = ["cockpit", "cockpit", "shifter", "instruments"][
            i - 6
        ]
    if i in (6, 7):
        cam["viewer"]["omitDoor"] = "L" if i == 6 else "R"
    cams[f["id"]] = cam
    gallery.append(
        dict(
            label=f["label"],
            image=f["image"],
            width=f["width"],
            height=f["height"],
            **cam["viewer"]
        )
    )
for file, data in [("koenigsegg-views.json", gallery), ("cameras.json", cams)]:
    (root / file).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
