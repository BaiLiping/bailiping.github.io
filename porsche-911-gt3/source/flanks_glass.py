"""Align the GT3 windshield edge and its dark reveal with the A pillar."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree
from surface import unit, vec
from tail_curves import clip
from flanks_profile import step

GLASS = "GT3_Glass_Windshield_Automotive_Glass"
SEAL = "GT3_Glass_Windshield_Aero_Matte_Black"

# Side edge of the painted opening. The glazing in the original assembly
# extends through the pillar by ~17 mm, leaving a second exposed strip.
_edge = CubicSpline(
    [
        121.0,
        132.0,
        138.0,
        148.0,
        161.0,
        191.0,
        225.0,
        270.0,
        330.0,
        380.0,
        455.0,
        530.0,
        570.0,
        605.0,
        625.0,
        640.0,
        652.0,
        666.0,
        680.0,
        700.0,
        725.0,
        745.0,
        770.0,
        800.0,
    ],
    [
        [540.0, 1193.0],
        [551.0, 1188.0],
        [562.0, 1181.0],
        [571.0, 1174.6],
        [579.0, 1167.0],
        [592.7, 1149.0],
        [603.1, 1130.4],
        [614.7, 1107.2],
        [630.3, 1075.2],
        [643.8, 1045.1],
        [664.9, 997.7],
        [687.4, 950.4],
        [699.5, 925.4],
        [709.7, 904.6],
        [714.4, 894.3],
        [716.6, 888.0],
        [717.0, 883.8],
        [707.6, 887.5],
        [690.7, 891.7],
        [666.7, 885.4],
        [628.0, 875.3],
        [593.5, 874.2],
        [543.7, 878.2],
        [480.0, 881.0],
    ],
    bc_type="natural",
)


# Set back the base of the windscreen without tilting its centre.
_rake = CubicSpline(
    [-50.0, -24.0, 65.0, 165.0, 280.0, 440.0, 560.0, 627.0, 688.0, 736.0, 827.0, 930.0],
    [0.0, 0.012, 0.16, 0.37, 0.65, 0.86, 1.0, 1.15, 1.21, 1.03, 0.44, 0.0],
    bc_type="natural",
)


def _position(p):
    x, y, z = p.T
    r = np.abs(y)
    amount = _rake(np.clip(x, -50.0, 930.0)) * step(r, 146.0, 577.0)
    dx = -36.0 * amount * step(z, 841.0, 913.0)
    dz = -10.5 * amount * step(z, 856.0, 929.0)
    # Roll off the small upturned corner where the gasket meets the cowl.
    z0 = z - 864.0
    dz -= (
        0.24
        * 0.5
        * (np.sqrt(z0 * z0 + 16.0) + z0)
        * step(x, 626.0, 682.0)
        * step(x, 759.0, 690.0)
        * step(r, 633.0, 698.0)
        * step(z, 939.0, 891.0)
    )
    return p + vec(dx, 0.0, dz)


def _cowl(p):
    x, y, z = p.T
    r = np.abs(y)
    # Only the moulded cowl ends are above |Y| 584. The blades clear this region.
    a = step(r, 584.0, 719.0) * step(x, 788.0, 686.0)
    return p + vec(-3.0 * a, -np.sign(y) * 6.5 * a, -9.0 * a)


def reshape(v, n, form=_position):
    """Move the windshield, pillars and door glass together, including the seals."""
    x, y, z = v.T
    a = (x > -50.0) & (x < 930.0) & (np.abs(y) > 146.0) & (z > 821.0)
    if not np.any(a):
        return v, n
    p = v[a]
    j = np.stack([(form(p + 0.05 * w) - form(p - 0.05 * w)) * 10.0 for w in np.eye(3)], axis=1)
    assert np.all(np.linalg.det(j) > 0.0)
    v, n = v.copy(), n.copy()
    v[a] = form(p)
    n[a] = unit(np.linalg.solve(j, n[a, ..., None])[..., 0])
    return v, n


def _lining(p):
    x, y, z = p.T
    r = np.abs(y)
    q = _position(p)
    ht = step(z, 819.0, 907.0) * step(r, 425.0, 613.0) * step(x, -50.0, 145.0)
    f = step(x, 485.0, 616.0) * step(x, 840.0, 708.0)
    return q + vec(-5.0 * ht, -np.sign(y) * 16.0 * ht, -ht * (5.0 + 17.0 * f))


def _lining_bow(p):
    """Match the lower edge of the inner headlining to the rear aperture."""
    x, y, z = p.T
    corner = np.minimum(np.abs(y), 500.0) / 500.0
    height = z + 24.0 * corner**3
    a = step(x, -1170.0, -945.0) * step(x, -535.0, -886.0)
    a *= step(np.abs(y), 598.0, 491.0)
    a *= step(height, 956.0, 1087.0) * step(height, 1192.0, 1092.0)
    hz = z + (50.0 - 16.0 * corner**2) * a
    # Roll the inner header and pillar trims underneath the glass. The
    # optical surfaces have a separate transverse bow and edge radius.
    from glazing import _screen_z

    reach = step(x, -1760.0, -1632.0) * step(x, -763.0, -910.0) * step(np.abs(y), 590.0, 518.0)
    limit = _screen_z(np.clip(x, -1660.0, -909.0), np.abs(y).clip(0, 535.0)) - 14.0
    tuck = 0.86 * np.logaddexp(0.0, 0.37 * (hz - limit)) / 0.37
    # Seat the tip of the headliner behind the quarter window reveal.
    sill = step(x, -1175.0, -978.0) * step(x, -596.0, -794.0)
    sill *= step(np.abs(y), 578.0, 647.0) * step(z, 851.0, 895.0) * step(z, 1045.0, 960.0)
    return vec(x, y - 11.0 * sill * np.sign(y), hz - reach * tuck)


def dashboard(p):
    # This textured trim is encoded separately, so apply the shared
    # headliner correction here before its vertex data is compressed.
    from fastback import align

    return align(_lining_bow(_lining(p)))


_center = CubicSpline(
    [110.0, 180.0, 210.0, 310.0, 410.0, 510.0, 610.0, 710.0, 810.0, 860.0, 895.0],
    [1245.0, 1219.0, 1206.0, 1161.0, 1114.0, 1065.0, 1014.0, 964.0, 921.0, 899.0, 878.0],
    bc_type="natural",
)
_rise = CubicSpline(
    [
        108.0,
        135.0,
        161.0,
        206.0,
        280.0,
        377.0,
        476.0,
        537.0,
        573.0,
        620.0,
        694.0,
        778.0,
        840.0,
        900.0,
    ],
    [65.0, 70.0, 76.0, 82.0, 88.0, 95.0, 101.0, 103.0, 101.0, 93.0, 87.0, 85.0, 81.0, 80.0],
    bc_type="natural",
)


_header = CubicSpline(
    [0.0, 100.0, 200.0, 300.0, 400.0, 470.0, 510.0, 532.0, 552.0],
    [198.7, 197.0, 192.6, 182.0, 165.5, 152.0, 142.4, 136.5, 128.6],
    bc_type=((1, 0.0), (1, -0.46)),
)
_header_lift = CubicSpline(
    [0.0, 100.0, 200.0, 300.0, 400.0, 470.0, 510.0, 542.0, 560.0, 595.0, 645.0],
    [-0.6, 0.64, 2.3, 3.0, 2.76, 1.94, 1.2, 0.30, -1.52, -2.33, 0.0],
    bc_type="clamped",
)


def _glazing(x, y):
    width = 545.0 + 0.29 * x
    t = step(x, 105.0, 550.0)
    factor = 0.24 - 0.36 * t
    lift = _header_lift(np.minimum(np.abs(y), 645.0)) * step(x, 411.0, 209.0)
    return (
        _center(x) + lift - _rise(x) * (y / 600.0) ** 2 * (1.0 - factor * (1.0 - (y / width) ** 2))
    )


def _optic(p, n):
    """Fair the two optical faces and match the 4.7 mm edge returns."""
    outer = n[:, 2] > 0.5
    rear = n[:, 2] < -0.5
    side = ~(outer | rear)
    _, j = cKDTree(p[outer, :2]).query(p[side, :2])
    rear[side] = p[side, 2] < p[outer, 2][j] - 2.35
    p, n = reshape(p, n)
    x, y, z = p.T
    z[:] = _glazing(x, y) - rear * 4.7
    a = (_glazing(x + 0.1, y) - _glazing(x - 0.1, y)) * 5
    b = (_glazing(x, y + 0.1) - _glazing(x, y - 0.1)) * 5
    ns = unit(vec(-a, -b, 1.0))
    n[~side] = ns[~side] * (1.0 - 2.0 * rear[~side, None])
    return p, n


def _frit(car):
    # The opaque ceramic margin on the inner pane masks the join with the
    # lower cowl and the upholstered A-pillar.
    xs = np.linspace(135.0, 734.0, 181)
    p = _position(np.c_[xs, _edge(xs)])
    x = p[:, 0]
    # Turn the inner edge more gradually than the tight moulded outer
    # radius so adjacent rows never double back over one another.
    angle = 0.19 - 0.81 * step(x, 434.0, 719.0)
    normal = vec(np.sin(angle), -np.cos(angle))
    width = 36.0 + 18.0 * step(x, 325.0, 563.0) + 13.0 * step(x, 195.0, 130.0)
    rows = []
    for d in [0.0, 0.26, 0.55, 0.8, 1.0]:
        u, v = (p[:, :2] + normal * (width * d)[:, None]).T
        rows.append(vec(u, v, _glazing(u, v) - 5.15))
    car.grid(car.seal, rows, mirror=True, flip=True)

    # Inner ceramic band under the upper gasket and at the headliner.
    # The roof bows more strongly across the last 100 mm at each corner.
    y = np.linspace(0.0, 550.0, 124)
    header = _header(y)
    rows = []
    for t in (0.0, 0.18, 0.45, 0.74, 1.0):
        x = header - 4.0 + (239.0 - 68.0 * (y / 550.0) ** 2 - header) * t
        rows.append(vec(x, y, _glazing(x, y) - 5.25))
    car.grid(car.seal, rows, flip=True, mirror=True)


def _reveal(car, mat):
    """Sweep a single extruded seal over the header and down the A pillar."""
    y = np.linspace(0.0, 533.0, 100)
    header = vec(_header(y), y)
    turn = np.array(
        [
            [134.1, 540.0],
            [131.3, 548.0],
            [130.2, 553.0],
            [130.3, 558.0],
            [132.2, 562.5],
            [135.8, 566.0],
            [142.5, 571.0],
            [151.5, 576.0],
        ]
    )
    x = np.linspace(169.0, 707.0, 142)
    side = _position(np.c_[x, _edge(x)])
    path = np.vstack((header, turn, side[:, :2]))
    l = np.r_[0.0, np.linalg.norm(np.diff(path, axis=0), axis=-1).cumsum()]
    spline = CubicSpline(l, path)
    x, y = spline(np.linspace(0.0, l[-1], 425)).T
    p = vec(x, y, _glazing(x, y))
    n = unit(
        vec(
            -(_glazing(x + 0.125, y) - _glazing(x - 0.125, y)) * 4.0,
            -(_glazing(x, y + 0.125) - _glazing(x, y - 0.125)) * 4.0,
            1.0,
        )
    )
    inward = unit(np.cross(np.gradient(p, axis=0), n))
    foot = step(x, 570.0, 652.0)
    header = step(y, 574.0, 535.0)
    cowl = _position(np.c_[np.linspace(470.0, 708.0, 88), _edge(np.linspace(470.0, 708.0, 88))])
    cowl_z = CubicSpline(cowl[:, 0], cowl[:, 2])
    p[:, 2] += foot * (cowl_z(x) - p[:, 2])
    outer = 1.8 + 0.6 * header + 6.0 * foot
    inner = 4.35 - 0.7 * header + 13.0 * foot
    extent = (inner + outer)[:, None]
    edge = p - inward * outer[:, None]
    rows = [
        edge + d * inward * extent + h * (1.0 - 0.39 * header)[:, None] * n
        for d, h in [
            (0.0, -8.5),
            (0.0, 0.20),
            (0.08, 1.06),
            (0.17, 1.48),
            (0.34, 1.62),
            (0.65, 1.46),
            (0.88, 0.99),
            (1.0, 0.36),
            (1.0, -5.8),
        ]
    ]
    car.grid(mat, rows, flip=True, mirror=True)


def build(car):
    parts = {
        "GT3_Glass_Door_L_Automotive_Glass": _position,
        "GT3_Glass_Door_R_Automotive_Glass": _position,
        "GT3_Body_Shell_Interior_RaceTex": _position,
        "GT3_Dash_Liners_Boot": _lining,
        "GT3_Dash_Liners_Loom": _lining,
        "GT3_Wiper_Aero_Matte_Black": _cowl,
    }
    for key, form in parts.items():
        car.use(key)
        p, n, f, m = car.get(key)
        p, n = reshape(p, n, form)
        if key.endswith("Interior_RaceTex"):
            j = np.stack(
                [(_lining_bow(p + 0.05 * w) - _lining_bow(p - 0.05 * w)) * 10.0 for w in np.eye(3)],
                axis=1,
            )
            n = unit(np.linalg.solve(j, n[..., None])[..., 0])
            p = _lining_bow(p)
        if key.endswith(("Interior_RaceTex", "Dash_Liners_Loom")):
            # Collapsed faces in the imported lining cannot be repacked.
            a, b, c = p[f].transpose(1, 0, 2)
            f = f[np.linalg.norm(np.cross(a - b, a - c), axis=1) > 1.0e-6]
        car.layer(m, p, f, n)

    car.use(GLASS)
    p, n, f, m = car.get(GLASS)
    x, y, _ = p.T
    edge = _edge(np.clip(x, 121.0, 800.0))[:, 0]
    # Clip only the overhang along the sides before correcting the crown.
    d = edge + 1.0 - np.abs(y) + 60.0 * step(x, 674.0, 728.0) + 2.0 * step(x, 143.0, 120.0)
    q, nn, faces = clip(p, n, f, d)
    q, nn = _optic(q, nn)
    car.layer(m, q, faces, nn)
    car.use(SEAL)
    p, n, f, m = car.get(SEAL)
    x, y, _ = p.T
    # The lower band and wiper bed keep their own molded corners.
    q, nn, faces = clip(p, n, f, x - 691.0)
    q, nn = reshape(q, nn)
    car.layer(m, q, faces, nn)
    _reveal(car, m)
    _frit(car)
