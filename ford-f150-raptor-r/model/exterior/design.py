"""Measured design data for the 2024 F-150 Raptor R exterior, model frame (m):
X forward, Y left, Z up, origin at mid-wheelbase on the ground. Body measurements were traced from
Ford's official F-150 Raptor 360-degree configurator renders (calibrated cameras, ortho-rectified)
and raised 62 mm to Ford's published 80.6 in overall height; widths follow Ford Pro BBLB W116/W144."""
import numpy as np
from geo import pchip

WB2 = 3.6932 / 2
HUB_Z = 0.4635

# ---------------- body side (left; mirror for right) ----------------
# plan of the side surface at its fullest height
# the bed tapers in plan over its last ~30 cm so the taillamp side faces look partly rearward
# (BaT rear photo, plate-scaled: body edge at lamp height ~0.94 m; Ford rear render lamp edge ~3 cm inside a square tail)
_YP = [(-2.999, 0.905), (-2.994, 0.926), (-2.985, 0.938), (-2.970, 0.946), (-2.94, 0.957), (-2.90, 0.968), (-2.86, 0.979),
       (-2.80, 0.993), (-2.74, 1.004), (-2.66, 1.011), (-2.55, 1.013), (-1.50, 1.013),
       (-1.25, 1.011), (-1.172, 1.006), (-1.150, 1.000), (-1.06, 1.004), (-0.50, 1.006), (0.50, 1.006),
       (1.10, 1.005), (1.19, 1.004), (1.60, 1.004), (2.10, 1.002), (2.25, 0.998), (2.35, 0.990),
       (2.45, 0.972), (2.52, 0.945), (2.56, 0.920), (2.60, 0.885)]
YP = pchip(*zip(*_YP))
# vertical insets (relative to plan) by zone
# Lower bodyside stamping in both Ford profiles and the auction three-quarters.
# The face turns back in above the sill and rises through a short angled shelf.
# In the side views the bright lower shelf spans about 90 mm in height.
# Its leading end fades down toward the front flare. A smaller crease returns
# the skin into the rocker, below the shelf.
I_DOOR = pchip(*zip(*[(0.50, -0.053), (0.556, -0.039), (0.579, -0.028),
                      (0.602, -0.021), (0.617, -0.013), (0.632, -0.012),
                      (0.681, -0.008), (0.739, -0.003), (0.751, -0.002),
                      (0.769, -0.006), (0.822, -0.023), (0.839, -0.027),
                      (0.864, -0.027), (0.98, -0.021), (1.160, -0.006),
                      (1.235, 0.000), (1.261, 0.001), (1.281, -0.001),
                      (1.335, -0.010), (1.40, -0.015), (1.445, -0.0235)]))
I_BED = pchip(*zip(*[(0.55, -0.036), (0.62, -0.029), (0.70, -0.019), (0.765, -0.0125), (0.785, -0.0075), (0.86, -0.0035),
                     (1.00, -0.0008), (1.15, 0.0), (1.30, -0.0035), (1.38, -0.0110), (1.42, -0.0215), (1.445, -0.034)]))
I_FEN = pchip(*zip(*[(0.55, -0.030), (0.78, -0.009), (0.95, -0.0025), (1.10, 0.0), (1.22, -0.0020), (1.29, -0.0060),
                     (1.33, -0.0125)]))
def zone_w(x):
    """weights (bed, door, fender) blending smoothly across the panel gaps"""
    x = np.asarray(x, float)
    s = lambda a, w: 0.5 + 0.5 * np.tanh((x - a) / (2 * w))
    wf = s(1.19, 0.004); wb = 1 - s(-1.165, 0.004); wd = 1 - wf - wb
    return wb, wd, wf
def Y_SIDE(x, z):
    wb, wd, wf = zone_w(x)
    # Ford 13 / 31: the lower pressing turns down at the front fender,
    # then continues across the box joint before disappearing into the flare.
    t = np.clip((x - 0.912) / 0.27, 0, 1)
    zd = z + 0.054 * t*t*(3-2*t) * np.exp(-((z - 0.81) / 0.090) ** 2)
    side = I_DOOR(zd)
    bed = I_BED(z)
    a = np.clip((x + 1.350) / .16, 0, 1) * np.clip((0.99-z)/.105, 0, 1)
    bed += a * a * (3 - 2*a) * (side - bed)
    # Broad shoulder and shallow return just below the rail. The return
    # swings down at the front of the box and disappears ahead of the lamp.
    crease = 1.384 - .118 * np.exp(-((x + 1.172) / .145) ** 2)
    fade = np.clip((x + 2.935) / .235, 0, 1)
    bed += .009 * fade * np.exp(-((z - crease) / .043) ** 2)
    # The upper fender pinches in above the flare, before the lens wraps
    # onto the side of the truck. Keep the lower wheel opening unchanged.
    d = np.clip((z - 1.058) / .234, 0, 1)
    shoulder = np.clip((x - 2.118) / .256, 0, 1)
    inset = .055 * shoulder ** 2 * d*d*(3-2*d)
    # Round off the lower lamp pocket into the upper bumper edge in
    # the 30–50 degree views. End before the wheel arch and side marker.
    corner = np.clip((x - 2.348) / .084, 0, 1)
    inset += .023 * corner**2
    return YP(x) + wb * bed + wd * side + wf * I_FEN(z) - inset

# ---------------- fender deck / hood gap ----------------
# z of the fender top at the hood gap line, and the gap line's half-width
# Common plan contour of the lamp brow and hood lip, measured from the
# far-side silhouette in the 20, 30, 40, 50 and 60 degree Ford views.
_lip = pchip([0, .04, .20, .38, .50, .55, .60, .65, .70, .75, .80, .845, .895, .92],
             [2.710, 2.7096, 2.701, 2.675, 2.642, 2.625, 2.606, 2.584,
              2.560, 2.527, 2.483, 2.430, 2.355, 2.310])
def X_HOOD_LIP(y):
    return _lip(np.abs(y))

def X_HOOD_EDGE(y):
    return X_HOOD_LIP(y) - .056

Z_DECK = pchip([1.20, 1.45, 1.65, 1.85, 2.00, 2.10, 2.18, 2.27, 2.33, 2.374, 2.43],
               [1.460, 1.459, 1.455, 1.447, 1.436, 1.424, 1.405, 1.381, 1.364, 1.349, 1.317])
Y_GAP = pchip([1.20, 1.60, 2.20, 2.374], [.840, .843, .847, .848])
def Z_SHOULDER(x):
    fall = np.clip((x - 2.20) / .174, 0, 1)
    return Z_DECK(x) - .072 + .027 * fall**2

# ---------------- doors / cab side (side view outlines, x,z) ----------------
# The upper door skins and the rolled sill return share one edge.
FRONT_SILL = [(-.034,1.411), (.295,1.411), (.355,1.405), (.408,1.392),
              (.535,1.346), (.592,1.332), (.652,1.327), (1.079,1.327),
              (1.118,1.332), (1.155,1.348), (1.175,1.371)]
REAR_SILL = [(-1.007,1.414), (-.046,1.411)]
FRONT_DOOR = [(1.160, 0.600), (1.148, 0.572), (1.124, 0.561), (1.00, 0.559), (0.10, 0.559), (-0.012, 0.561),
              (-0.033, 0.572), (-0.040, 0.600), (-0.037, 1.000)] + FRONT_SILL + [(1.181, 1.398), (1.176, 1.000)]
REAR_DOOR = [(-0.046, 0.600), (-0.052, 0.572), (-0.075, 0.561), (-0.20, 0.559), (-0.95, 0.559), (-0.982, 0.566),
             (-1.000, 0.590), (-1.004, 1.000)] + REAR_SILL
CAB_QUARTER = [(-1.012, 0.565), (-1.012, 1.414), (-1.146, 1.414), (-1.148, 0.600), (-1.140, 0.574), (-1.12, 0.565)]
# Visible glass edges. The glossy pillar is split at the two moving door frames.
FRONT_DLO = [(.080,1.435), (.298,1.435), (.366,1.427), (.427,1.408), (.545,1.366),
             (.598,1.353), (.671,1.350), (1.080,1.350), (1.106,1.364), (1.104,1.436),
             (1.078,1.499), (1.032,1.554), (.858,1.682), (.675,1.804), (.586,1.852),
             (.518,1.873), (.396,1.890), (.205,1.898), (.075,1.898)]
REAR_DLO = [(-.182,1.435), (-.728,1.438), (-.799,1.444), (-.860,1.464),
            (-.909,1.493), (-.913,1.559), (-.907,1.807), (-.898,1.850),
            (-.881,1.880), (-.840,1.895), (-.734,1.899), (-.176,1.899)]

# ---------------- greenhouse sections ----------------
Z_BELT = 1.448
Z_DRIP = 1.957
Y_BELT = pchip([-1.16, -1.0, -0.5, 0.0, 0.5, 0.85, 1.05, 1.20], [0.938, 0.943, 0.946, 0.945, 0.932, 0.915, 0.900, 0.888])   # glass outer at belt
P_TUMBLE = pchip([-1.2, -0.5, 0.3, 0.9, 1.2], [2.0, 1.9, 1.6, 1.35, 1.3])   # tumblehome exponent (front: straight raked glass)
Y_DRIP = pchip([-1.16, -1.0, -0.5, 0.0, 0.4, 0.60], [0.716, 0.730, 0.742, 0.738, 0.714, 0.694])
ROOF_FRONT_X = 0.556  # header (windshield top) at centre
ROOF_REAR_X = -1.092
def Z_ROOF(x, y):
    zc = pchip([-1.092, -1.070, -1.040, -1.000, -0.950, -0.900, -0.600, -0.300, 0.000, 0.250, 0.450, 0.520, 0.560],
               [1.940, 1.980, 2.013, 2.034, 2.042, 2.045, 2.045, 2.042, 2.036, 2.028, 2.014, 2.001, 1.990])(x)
    ym = Y_DRIP(x)
    t = np.clip(np.abs(y) / ym, 0, 1)
    zd = np.minimum(Z_DRIP + 0.012, zc - 0.004)
    pw = np.interp(x, [-1.1, -0.6, 0.0, 0.5], [3.2, 3.8, 3.5, 2.8])
    return zc - (zc - zd) * t ** pw
# windshield
WS_BASE_X = pchip([0.0, 0.5, 0.84], [1.222, 1.222, 1.222])    # x of glass bottom edge vs |y|
WS_BASE_Z = pchip([0.0, 0.5, 0.84], [1.516, 1.511, 1.501])
# In frame 04 the glass top meets the red header at row 210, and
# rolls down to 215 at the A-pillars. The edge follows the cantrail.
WS_TOP_X = pchip([0.0, 0.4, 0.70], [0.628, 0.644, 0.680])
WS_TOP_Z = pchip([0.0, 0.4, 0.70], [1.932, 1.933, 1.917])
WS_HALF_BASE, WS_HALF_TOP = 0.832, float(Y_DRIP(ROOF_FRONT_X))

# ---------------- hood ----------------
HOOD_REAR_X = 1.272
HOOD_FRONT_X = 2.640
def Z_HOOD(x, y):
    base = pchip([1.25, 1.50, 1.80, 2.10, 2.35, 2.50, 2.60, 2.66], [1.470, 1.468, 1.458, 1.432, 1.400, 1.372, 1.346, 1.322])(x)
    crown = 0.020 * (1 - np.clip(np.abs(y) / 0.85, 0, 1) ** 2)
    # power dome: plateau on the centre, fading forward
    amp = pchip([1.25, 1.45, 1.60, 1.72, 1.95, 2.10, 2.25, 2.42, 2.55], [0.004, 0.018, 0.036, 0.058, 0.046, 0.031, 0.019, 0.006, 0.0])(x)
    wy = 0.5 * (1 - np.tanh((np.abs(y) - 0.43) / 0.035))
    dome = amp * wy
    # Bring the outer skin down to the shared lamp brow. The broad center
    # of the Power Dome and its extractor retain their original height.
    edge = X_HOOD_EDGE(y)
    t = np.clip((x - 2.005) / (edge - 2.005), 0, 1)
    taper = np.clip((np.abs(y) - .355) / .490, 0, 1)
    drop = .049 * taper*taper*(3-2*taper) * t*t*(3-2*t)
    return base + crown + dome - drop

# ---------------- flares (outer and inner edges, side view x,z) ----------------
FLARE_F_OUT = [(1.166, 0.505), (1.170, 0.800), (1.200, 0.920), (1.250, 1.020), (1.320, 1.100), (1.400, 1.160),
               (1.500, 1.210), (1.600, 1.240), (1.700, 1.252), (1.800, 1.256), (1.900, 1.249), (2.000, 1.230),
               (2.100, 1.190), (2.180, 1.130), (2.240, 1.050), (2.280, 0.970), (2.310, 0.900), (2.335, 0.840)]
FLARE_F_IN = [(1.285, 0.505), (1.300, 0.800), (1.330, 0.900), (1.380, 0.980), (1.450, 1.050), (1.550, 1.110),
              (1.650, 1.146), (1.750, 1.160), (1.850, 1.161), (1.950, 1.150), (2.050, 1.110), (2.120, 1.060),
              (2.180, 0.990), (2.220, 0.920), (2.250, 0.850), (2.265, 0.810)]
FLARE_R_OUT = [(-1.295, 0.615), (-1.310, 0.800), (-1.340, 0.880), (-1.380, 0.970), (-1.450, 1.060), (-1.550, 1.130),
               (-1.650, 1.175), (-1.750, 1.200), (-1.850, 1.213), (-1.950, 1.211), (-2.050, 1.196), (-2.150, 1.166),
               (-2.250, 1.120), (-2.350, 1.042), (-2.420, 0.960), (-2.460, 0.880), (-2.478, 0.800), (-2.485, 0.740)]
FLARE_R_IN = [(-1.405, 0.615), (-1.420, 0.800), (-1.450, 0.900), (-1.520, 1.005), (-1.620, 1.070), (-1.720, 1.105),
              (-1.850, 1.121), (-1.980, 1.111), (-2.100, 1.080), (-2.200, 1.030), (-2.280, 0.970), (-2.330, 0.900),
              (-2.360, 0.830), (-2.372, 0.740)]
FLARE_Y_OUT = 1.105    # official 87.0 in (2210 mm) width without mirrors

# ---------------- bed ----------------
BED_FRONT_X = -1.172
BED_REAR_X = -2.960
BED_RAIL_Z = 1.462
BED_FLOOR_Z = 0.905
BED_IN_Y = 0.828         # inner wall at top (W502A 1686/2 less wall taper)
TAILGATE_Y = 0.815       # tailgate outer half width (between the lamps)
