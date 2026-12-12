"""Fender, cab and box joints, weatherstrips and rocker closures."""
from fitting import *
import design as D


def width(x, z):
    x, z = np.broadcast_arrays(x, z)
    return 1000.0 * D.Y_SIDE(np.asarray(x) * 0.001, np.asarray(z) * 0.001)


def front_seam(g):
    # The hinge of the moving front door sits inboard of the skin. A
    # conventional straight flange would hit the door as the nose swings
    # in, so form a curved pocket around the actual hinge axis.
    profile = np.array(
        [
            [563, 1131, 50],
            [570, 1146, 60],
            [578, 1153, 66],
            [587, 1157, 71],
            [600, 1162, 77],
            [616, 1163, 84.2],
            [680, 1165.4, 90.4],
            [709, 1166.5, 93.7],
            [727, 1167.2, 96.0],
            [740, 1167.8, 93.0],
            [750, 1168.2, 89.6],
            [767, 1168.9, 83.5],
            [780, 1169.4, 79.8],
            [794, 1170, 78.6],
            [820, 1171.2, 79.5],
            [840, 1172.1, 80.3],
            [882, 1173.9, 82.2],
            [940, 1176.6, 85.7],
            [1000, 1179.6, 90.1],
            [1050, 1180.2, 93.3],
            [1130, 1180.8, 99.0],
            [1190, 1180.8, 103.1],
            [1230, 1181, 105.6],
            [1255, 1181.2, 106.5],
            [1280, 1181.6, 105.3],
            [1330, 1182.2, 99.5],
            [1350, 1182.5, 98.4],
            [1362, 1182.7, 98],
            [1376, 1183, 97.6],
            [1388, 1183.4, 97.2],
        ]
    )
    z = np.unique(np.r_[np.linspace(573.0, 1388.0, 131), profile[2:, 0]])[:, None]
    x0, r = PchipInterpolator(profile[:, 0], profile[:, 1:])(z).transpose(2, 0, 1)
    x0 = x0 + 6.85
    # Blend back into the existing fender, slightly below the upper skin.
    t = np.array([0.0, 0.04, 0.12, 0.23, 0.41, 0.62, 0.78, 0.9, 1.0])[None, :]
    x = lerp(x0, 1201.0, t)
    y = width(x, z) - 1.8 - 2.7 * (1.0 - smooth(0.0, 0.18, t)) - 4.6 * smooth(0.42, 1.0, t)
    mindist = np.sqrt(np.clip((r + 2.1) ** 2 - (x - 1113.0) ** 2, 0.0, None)) + 922.0
    y = np.maximum(y, mindist)
    g.put("Fender_CowlHem", RAPID, grid(point(x, y, z), [0, 1, 0], 0.57 + 0.27 * t), both=True)
    t = np.linspace(0.0, 1.0, 13)[None, :]
    # Continue with the tight radiused return and hinge well.
    theta = np.arctan2(y[:, :1] - 922.0, x0 - 1113.0) * (1.0 - t)
    r = lerp(np.hypot(y[:, :1] - 922.0, x0 - 1113.0), r + 4.0, smooth(0.0, 0.45, t))
    p = point(1113.0 + r * np.cos(theta), 922.0 + r * np.sin(theta), z)
    g.put("Fender_CowlHem", RAPID, grid(p, [-1, -1, 0], 0.34 - 0.18 * t), both=True)
    u = np.linspace(0.0, 1.0, 4)[None, :]
    p = point(lerp(1113.0 + r[:, -1:], 1245.0, u), 922.0 - 45.0 * u, z)
    g.put("Fender_CowlHem", MATTE, grid(p, [-1, 0, 0], 0.14), both=True)


def roof_seal(g):
    # Use the actual lower boundary of the A-pillar so the weatherstrip
    # meets the swept header at the curved windshield corner.
    def border(name, start, end):
        v, n, f = g.mesh(name)
        edges, counts = np.unique(
            np.sort(f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1), axis=0, return_counts=True
        )
        b = edges[counts == 1]
        a, c = [np.argmin(np.linalg.norm(v - loc, axis=1)) for loc in (start, end)]
        adj = defaultdict(list)
        for i, j in b:
            adj[i].append(j)
            adj[j].append(i)

        def walk(first):
            seq = [a, first]
            while seq[-1] != c:
                seq.append(next(q for q in adj[seq[-1]] if q != seq[-2]))
                assert len(seq) < len(b)
            return seq

        return v[min([walk(z) for z in adj[a]], key=len)]

    rail = border("RaptorR_Body_Cab_RoofRail_L", [-1082, 735, 1949], [430.3, 722.9, 1949.2])
    pillar = border("RaptorR_Body_Cab_APillar_L", rail[-1], [1164.1, 885.3, 1502.3])
    chain = np.concatenate([rail, pillar[1:]], axis=0)
    x, y, z = chain.T[:, :, None]
    t = smooth(490.0, 935.0, x)
    # This profile seats on the stationary rail and returns just behind
    # the moving door frame. The entire window aperture remains usable.
    profile = np.array(
        [
            [0.0, -15.0, 3.0],
            [0.2, -4.0, 2.0],
            [0.0, -0.5, 0.2],
            [-0.22, -1.7, -0.85],
            [-0.2, -6.0, -2.5],
            [0.5, -11.0, -8.5],
            [0.8, -18.0, -20.0],
        ]
    )
    g.put(
        "Body_Cab_RailWeatherstrip",
        MATTE,
        grid(
            point(
                x + profile[:, 0] - 0.12 * t,
                y + profile[:, 1] - 10.5 * np.exp(-(((x + 87.0) / 85.0) ** 4)),
                z + profile[:, 2],
            ),
            [0, 1, -1],
            0.28,
        ),
        both=True,
    )


def cab_box_joint(g):
    # Fold the sheet metal of the cab and the box back independently. The
    # natural reveal remains open between the stamped parts, while each
    # side is closed against the real back wall and bed header.
    z = np.linspace(565.0, 1414.0, 119)[:, None]
    cx = np.interp(z, [565, 574, 600, 1414], [-1120.0, -1140.0, -1148.0, -1146.0])
    w0 = width(cx, z)
    x = np.concatenate(
        [
            cx + 5.1,
            cx + 1.6,
            cx - 1.6,
            cx - 3.1,
            np.maximum(-1153.0, cx - 5.0),
            cx * 0.0 - 1153.0,
            cx * 0.0 - 1153.0,
            cx * 0.0 - 1137.0,
        ],
        axis=1,
    )
    u = np.array([0.0, 0.007, 0.034, 0.084, 0.144, 0.49, 0.79, 1.0])[None, :]
    w = lerp(w0 - 0.8, 895.0, u)
    g.put(
        "Body_Cab_BackReturn",
        RAPID,
        grid(point(x, w, z), [-1, 0, 0], 0.12 + 0.32 * (1.0 - u) ** 7),
        both=True,
    )
    a = np.linspace(0.0, np.pi / 2, 12)[1:, None]
    z = np.linspace(565.0, 1405.0, 118)[:, None]
    w1 = width(-1172.0, z)
    w1 = np.concatenate([w1, w1[-1] - 45.0 * (1.0 - np.cos(a))], axis=0)
    z = np.concatenate([z, 1405.0 + 47.0 * np.sin(a)], axis=0)
    u = np.array([0.0, 0.002, 0.021, 0.055, 0.15, 0.41, 0.84, 0.93, 1.0])[None, :]
    w = lerp(w1 - 0.8, 821.0, u)
    x = np.array([-1178.0, -1173.6, -1170.7, -1169.8, -1170.4, -1171.2, -1171.5, -1175.0, -1223.0])[
        None, :
    ]
    g.put(
        "Body_Bed_FrontReturn",
        RAPID,
        grid(point(x, w, z), [1, 0, 0], 0.17 + 0.28 * (1.0 - u) ** 9),
        both=True,
    )
    # Front header with a rolled return above the forward face of the bed
    # and a separate dark top cap that tucks under the tonneau header.
    w = np.linspace(-835.0, 835.0, 115)[:, None]
    xz = np.array(
        [
            [-1226.0, 895.0],
            [-1176.0, 897.0],
            [-1171.0, 903.0],
            [-1170.0, 933.0],
            [-1171.0, 1158.0],
            [-1171.0, 1438.0],
            [-1173.0, 1449.0],
            [-1177.0, 1452.0],
            [-1211.0, 1451.0],
            [-1222.0, 1437.0],
        ]
    )
    g.put("Body_Bed_FrontHeader", RAPID, grid(point(xz[:, 0], w, xz[:, 1]), [1, 0, 0], 0.19))
    xz = np.array(
        [
            [-1172.0, 1443.0],
            [-1172.0, 1452.0],
            [-1175.0, 1458.0],
            [-1183.0, 1462.0],
            [-1194.0, 1463.0],
            [-1212.0, 1462.0],
            [-1213.0, 1450.0],
        ]
    )
    g.put("Body_Bed_FrontHeader", MATTE, grid(point(xz[:, 0], w, xz[:, 1]), [0, 0, 1], 0.52))
    # Recessed channel under the space between box and cab. Remains a
    # distinct part of the bed and leaves the cab back unobstructed.
    w = np.linspace(-921.0, 921.0, 33)[:, None]
    xz = np.array(
        [
            [-1241.0, 875.0],
            [-1194.0, 864.0],
            [-1180.0, 862.0],
            [-1164.0, 861.0],
            [-1152.0, 862.0],
            [-1147.0, 854.0],
            [-1144.0, 819.0],
        ]
    )
    g.put("Body_Bed_FrontHeader", MATTE, grid(point(xz[:, 0], w, xz[:, 1]), [0, 0, 1], 0.17))


def rocker(g):
    # Cast end caps close the actual taper at both ends of each running
    # board. Keep the two sides separate in the exploded view.
    for sign in (-1, 1):
        yz = np.array(
            [
                [900.0, 535.0],
                [972.0, 538.0],
                [976.0, 522.0],
                [970.0, 500.0],
                [900.0, 498.0],
                [900.0, 535.0],
            ]
        )
        u = np.array([0.0, 0.1, 0.19, 0.68, 1.0])[None, :]
        p = point(
            sign * (1120.0 + 2.5 * smooth(0.0, 0.2, u)),
            lerp(yz[:, 0, None], 935.0, u),
            lerp(yz[:, 1, None], 518.0, u),
        )
        g.put("RunningBoard_EndCap", 41, grid(p, [sign, 0, 0], 0.43), both=True)
    # Continuous sill return behind the lower painted hem.
    x = np.linspace(-1150.0, 1170.0, 107)[:, None]
    w0 = width(x, 556.0)
    yz = np.array(
        [
            [-6.0, 553.0],
            [-8.0, 557.0],
            [-12.0, 558.5],
            [-40.0, 557.0],
            [-71.0, 542.0],
            [-106.0, 538.0],
        ]
    )
    g.put(
        "Body_Cab_RockerReturn",
        MATTE,
        grid(point(x, w0 + yz[:, 0], yz[:, 1]), [0, 0, 1], 0.26),
        both=True,
    )
    # Separate lower quarter returns from the front and rear liners.
    for edge in [
        np.array(
            [
                [-1364.0, 511.0, 692.0],
                [-1351.0, 508.0, 687.0],
                [-1320.0, 505.0, 681.0],
                [-1250.0, 506.0, 653.0],
                [-1174.0, 510.0, 611.0],
                [-1163.0, 524.0, 583.0],
                [-1149.0, 520.0, 578.0],
                [-1110.0, 493.0, 574.0],
                [-1020.0, 488.0, 572.0],
            ]
        ),
        np.array(
            [
                [1040.0, 495.0, 562.0],
                [1122.0, 508.0, 575.0],
                [1167.0, 510.0, 589.0],
                [1208.0, 506.0, 597.0],
                [1237.0, 504.0, 614.0],
                [1280.0, 506.0, 632.0],
                [1301.0, 534.0, 645.0],
            ]
        ),
    ]:
        u = np.linspace(0.0, 1.0, 14)[None, :]
        x = edge[:, 0, None]
        z = lerp(edge[:, 1, None], edge[:, 2, None], u)
        w = lerp(814.0, 882.0, smooth(0.0, 0.68, u))
        g.put("Body_Cab_RockerReturn", MATTE, grid(point(x, w, z), [0, 1, 0], 0.26), both=True)


def trim(g):
    # Full depth behind the hinge bucket so a steep top view sees the
    # jamb and inner fender rather than the floor behind the truck.
    z = np.linspace(534.0, 861.0, 16)[:, None]
    x = np.linspace(1160.0, 1276.0, 15)[None, :]
    w = 843.0 + 14.0 * smooth(559.0, 740.0, z)
    g.put("Fender_CowlHem", MATTE, grid(point(x, w, z), [0, 1, 0], 0.29), both=True)
    # Small shaped base beneath the cargo lamp/camera housing. Its width
    # tapers as it follows the rolled corner of the cab roof.
    x = np.array([-1099.8, -1096.0, -1092.0, -1084.0, -1072.0, -1050.0, -1033.0, -1012.0, -1000.0])[
        :, None
    ]
    w = np.array([149.0, 149.0, 148.0, 146.0, 145.0, 142.0, 141.0, 141.0, 140.0])[:, None]
    h = np.array([1974.0, 1988.0, 2001.0, 2019.0, 2022.0, 2030.0, 2031.0, 2033.0, 2033.0])[:, None]
    t = np.linspace(0.0, 1.0, 7)[None, :]
    z = lerp(h, 1000.0 * D.Z_ROOF(0.001 * x, 0.001 * w) - 2.0, t)
    y = w - 1.0 + 0.8 * np.sin(t * np.pi)
    g.put("Body_CHMSL_CameraBase", MATTE, grid(point(x, y, z), [0, 1, 0], 0.51), both=True)


def apply(g):
    front_seam(g)
    roof_seal(g)
    cab_box_joint(g)
    rocker(g)
    trim(g)
