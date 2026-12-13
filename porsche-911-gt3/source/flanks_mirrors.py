"""GT3 exterior mirror housings, blades and door-mounted pedestals."""
import numpy as np
from scipy.interpolate import BSpline, CubicSpline
from surface import X, Y, Z, grid_faces, unit, vec
from flanks_profile import at_z


def _ring(controls):
    """Use corresponding stations around the housing and glass."""
    pts = np.array(controls, float)
    spline = BSpline(np.arange(-3, len(pts) + 4), np.vstack([pts[-1], pts, pts[:2]]), 3)
    return spline(np.arange(len(pts) * 5) / 5.0)


def _dome(rim):
    """Loft the painted crown from the bezel to the forward tip."""
    station1 = _ring(
        [
            [351, 847, 969],
            [358, 834, 962],
            [365, 824, 950],
            [372, 819, 925],
            [372, 820, 893],
            [369, 824, 872],
            [365, 838, 858],
            [356, 851, 852],
            [341, 878, 849],
            [321, 918, 850],
            [297, 959, 854],
            [280, 989, 862],
            [272, 1006, 879],
            [266, 1024, 900],
            [263, 1028.6, 922],
            [266, 1004, 941],
            [276, 981, 953],
            [291, 944, 960],
            [310, 906, 962],
            [335, 874, 970],
        ]
    )
    station2 = _ring(
        [
            [400, 841, 938],
            [405, 836, 936],
            [410, 829, 930],
            [416, 824, 914],
            [416, 824, 894],
            [410, 829, 878],
            [405, 843, 869],
            [401, 854, 863],
            [390, 878, 858],
            [374, 910, 857],
            [356, 942, 861],
            [341, 964, 867],
            [338, 978, 879],
            [335, 985, 897],
            [336, 982, 914],
            [334, 969, 924],
            [343, 949, 933],
            [358, 922, 940],
            [372, 896, 940],
            [387, 865, 940],
        ]
    )
    station3 = _ring(
        [
            [433, 848, 921],
            [435, 838, 917],
            [437, 834, 911],
            [437, 833, 906],
            [437, 833, 896],
            [436, 835, 886],
            [435, 844, 881],
            [432, 849, 876],
            [426, 859, 872],
            [417, 877, 871],
            [407, 895, 872],
            [398, 909, 875],
            [392, 919, 881],
            [389, 924, 890],
            [389, 925, 900],
            [391, 918, 908],
            [396, 908, 915],
            [405, 893, 921],
            [416, 879, 923],
            [426, 861, 923],
        ]
    )
    tip = np.array([448.0, 849.0, 897.0])
    # The last ring lies in the tangent plane at the nose.
    normal = unit(np.array([1.0, 0.10, 0.0]))
    end = 0.32 * (station3 - station3.mean(0))
    last = tip + end - np.outer(end @ normal, normal)
    _, y, z = rim.T
    lip = rim + vec(13.0, 0.030 * (y - 845.0), (z - 914.0) * 0.001)
    support = np.array(
        [rim, lip, station1, station2, station3, last, np.broadcast_to(tip, last.shape)]
    )
    return BSpline([0.0, 0.0, 0.0, 0.0, 0.20, 0.50, 0.78, 1.0, 1.0, 1.0, 1.0], support, 3)


def _case_and_glass(car, name, sign):
    k = np.array([1.0, sign, 1.0])
    car.use(f"GT3_Mirror_{name}_Lugano_Blue_Q5G")
    # The driver and passenger bezels turn inwards at different angles.
    left = sign > 0
    yaw = 0.372 if left else 0.64
    tail = 207.0 if left else 193.0
    yz = _ring(
        [
            [849, 982],
            [831, 976],
            [817, 955],
            [816, 925],
            [816, 893],
            [817, 869],
            [832, 854],
            [844, 847],
            [872, 845],
            [918, 846],
            [957, 847],
            [982, 859],
            [998, 877],
            [1005, 901],
            [1009, 923],
            [1001, 942],
            [981, 955],
            [945, 966],
            [906, 973],
            [872, 979.5],
        ]
    )
    y, z = yz.T
    x = tail + yaw * (1005.0 - y) + 0.087 * (z - 921.0)
    rim = vec(x, y, z)
    shell = _dome(rim)
    # End the loft just before the pole and close it with a fan.
    rows = shell(np.r_[np.arange(40) / 41.0, 0.992])
    assert np.max(rows[..., 1]) <= 1016.5
    count = len(rim)
    ids = np.arange(count)
    fan = np.c_[ids, np.roll(ids, -1), np.full(count, count)]
    grid = grid_faces(*rows.shape[:2], loop=True)
    faces = np.vstack([grid, fan + (len(rows) - 1) * count])
    car.layer(car.paint, np.vstack([rows.reshape(-1, 3), shell(1.0)[0]]) * k, faces, flip=sign < 0)

    # The aperture turns toward the driver. Its outer lower corner recedes
    # more sharply than the upper edge in the rear three-quarter photographs.
    def ring(d, r, u=0):
        """Offset the rim in depth, radial scale and tilt toward the optical face."""
        yf = 917 + (y - 917) * r + u * (-1.7 + 0.13 * (z - 932.0) * (y - 817.0) / 192.0)
        zf = 914 + (z - 914) * r - u * 0.2
        xf = (
            tail
            + yaw * (1005.0 - yf)
            + 0.087 * (zf - 921.0)
            + d
            + u * (0.144 * (1005.0 - yf) + 0.073 * (zf - 913.0))
        )
        return vec(xf, yf, zf)

    junction = ring(2.0, 0.896, 0.65)
    rows = [
        rim,
        ring(-1.3, 1.0),
        ring(-2.2, 0.994),
        ring(-2.4, 0.983),
        ring(-2.1, 0.948),
        ring(-1.4, 0.928),
        ring(0.1, 0.913, 0.15),
        junction,
    ]
    car.grid(car.paint, np.array(rows) * k, loop=True, flip=sign > 0)
    # A thin seam around the joint between cap and bezel.
    band = shell([0.054, 0.058, 0.062, 0.071, 0.075, 0.079])
    axis = unit(
        np.cross(np.roll(band, -1, axis=1) - np.roll(band, 1, axis=1), np.gradient(band, axis=0))
    )
    band += np.array([-0.4, 0.35, 0.8, 0.85, 0.35, -0.4])[:, None, None] * axis
    car.grid(car.paint, band * k, loop=True, flip=sign < 0)
    car.use(f"GT3_Mirror_{name}_Gloss_Black_Trim")
    rows = [
        junction,
        ring(3.0, 0.883, 0.73),
        ring(3.9, 0.867, 0.84),
        ring(4.7, 0.85, 0.94),
        ring(5.4, 0.82, 1.0),
        ring(7.0, 0.805, 1.0),
        ring(9.0, 0.80, 1.0),
        ring(16.0, 0.798, 1.0),
    ]
    car.grid(car.seal, np.array(rows) * k, loop=True, flip=sign > 0)
    car.use(f"GT3_Mirror_{name}_Mirror_Chrome")
    # The glass sits inside the rubber seal with a shallow convex surface.
    perimeter = ring(8.5, 0.813, 1.0)
    center = perimeter.mean(0)
    radial = perimeter - center
    offset = np.linspace(0.09, 1, 11)[:, None, None] * radial
    sag = (offset[..., 1] ** 2 + offset[..., 2] ** 2) / 3200.0
    glass = center + offset + sag[..., None] * X
    grid = grid_faces(*glass.shape[:2], loop=True)
    faces = np.vstack([grid, np.c_[ids, np.full(count, len(glass) * count), np.roll(ids, -1)]])
    car.layer(
        car.mats["Mirror_Chrome"],
        np.vstack([glass.reshape(-1, 3), center]) * k,
        faces,
        flip=sign < 0,
    )


def _oval(t):
    return np.sign(t) * np.abs(t) ** 0.73


def _support(car, name, sign):
    """An inclined foot resting on the skin with a narrower neck beneath the fin."""
    k = np.array([1.0, sign, 1.0])
    car.use(f"GT3_Mirror_{name}_Aero_Matte_Black")
    t = np.linspace(0.0, 2 * np.pi, 56, endpoint=False)
    c, s = _oval(np.cos(t)), _oval(np.sin(t))
    x, z = 395.0 + 46.0 * c, 804.0 + 15.0 * s + 1.0 * c
    base = at_z(x, z)

    def ellipse(x, y, z, rx, ry, angle):
        return vec(x + rx * c, y - ry * s, z + angle * c)

    rows = [
        base - 4 * Y,
        base + 1.5 * Y,
        ellipse(395, 838, 818, 52.0, 23.0, 2.0) + 6.0 * s[:, None] * Z,
        ellipse(397, 842, 831, 57.0, 26.0, 3.5) + 2.0 * s[:, None] * Z,
        ellipse(398, 843, 837.5, 60.0, 27.5, 4.5),
        ellipse(399, 844, 841, 60.8, 28.0, 5.0),
        ellipse(399, 844.4, 842, 60.6, 27.7, 5.0),
    ]
    # The oval runs clockwise from above. Wind the skin outward.
    car.grid(car.black, np.array(rows) * k, loop=True, flip=sign > 0)
    a = ellipse(399, 844.4, 843.0, 58.0, 27.0, 5.0)
    car.grid(
        car.mats["Gloss_Black_Trim"],
        np.array([rows[-1], a, a + Z * 2.7]) * k,
        loop=True,
        flip=sign > 0,
    )
    neck = [
        a + Z * 2.7,
        ellipse(399, 845, 846.7, 59.0, 27.7, 5.0),
        ellipse(400, 846, 848.5, 60.0, 28.0, 5.0),
        ellipse(401, 849, 853.0, 58.0, 31.0, 5.0),
        ellipse(401, 853, 861.0, 54.0, 36.0, 5.0),
        ellipse(396, 857, 870.0, 50.0, 41.0, 4.0),
        ellipse(389, 859, 881.0, 45.0, 44.0, 2.0),
        ellipse(382, 861, 889.0, 38.0, 38.0, 2.0),
        ellipse(380, 862, 894.0, 35.0, 35.0, 1.0),
    ]
    car.grid(car.black, np.asarray(neck) * k, loop=True, flip=sign > 0)
    _blade(car, k, sign)


def _blade(car, k, sign):
    """Sweep a dark aero blade along the leading face of the painted dome."""
    y = np.r_[
        np.linspace(814.0, 827.0, 18, endpoint=False),
        np.linspace(827.0, 974.0, 65, endpoint=False),
        np.linspace(974.0, 988.0, 19),
    ]
    x, z, r = CubicSpline(
        [
            814.0,
            816.0,
            819.0,
            824.0,
            831.0,
            840.0,
            854.0,
            867.0,
            898.0,
            938.0,
            965.0,
            978.0,
            984.0,
            986.5,
            988.0,
        ],
        [
            [402.0, 881.0, 0.12],
            [412.0, 882.0, 0.53],
            [425.0, 883.0, 0.83],
            [438.0, 884.0, 0.98],
            [445.0, 885.0, 1.0],
            [449.0, 885.0, 1.0],
            [447.0, 886.0, 1.0],
            [440.0, 887.0, 1.0],
            [416.0, 888.0, 1.0],
            [378.0, 889.0, 0.96],
            [348.0, 890.0, 0.92],
            [332.0, 891.5, 0.90],
            [324.0, 892.0, 0.8],
            [320.0, 892.0, 0.54],
            [313.0, 892.0, 0.04],
        ],
    )(y).T
    profile = [
        [-29, 13.5],
        [-13.0, 13.8],
        [-5.0, 12.5],
        [1.0, 11.6],
        [3.3, 9.5],
        [4.4, 6.0],
        [4.1, -0.8],
        [3.3, -7.2],
        [1.6, -10.9],
        [-1.8, -13.1],
        [-13.0, -14.0],
        [-27.0, -12.5],
        [-31.0, -4.0],
        [-30.0, 8.0],
    ]
    fin = np.array([vec(x + r * a, y, z + r * b) for a, b in profile]).transpose(1, 0, 2)
    car.grid(car.black, fin * k, loop=True, flip=sign < 0)
    ids = np.arange(len(profile))
    faces = np.c_[ids, np.roll(ids, -1), np.full(len(ids), len(ids))]
    for side in [0, -1]:
        car.layer(
            car.black,
            np.vstack([fin[side], fin[side].mean(0)]) * k,
            faces,
            flip=(sign < 0) ^ (side == 0),
        )


def build(car):
    chrome = car.g["materials"][car.mats["Mirror_Chrome"]]["pbrMetallicRoughness"]
    chrome.update(
        baseColorFactor=[0.78, 0.875, 0.94, 1.0], metallicFactor=0.32, roughnessFactor=0.145
    )
    for name, sign in [("L", 1), ("R", -1)]:
        _case_and_glass(car, name, sign)
        _support(car, name, sign)
