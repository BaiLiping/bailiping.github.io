"""Shape the splash shields behind the wide flares, including lower returns."""
from fitting import *


def front(g):
    # The stock flat back panel stops at 965, leaving a gap all the way
    # across the crown. Follow the actual wheelhouse to its inner edge.
    v, n, f = g.mesh("RaptorR_Wheelhouse_F_L")
    edge = v[np.abs(v[:, 1] - 400.0) < 0.08]
    edge = edge[np.argsort(edge[:, 0])]
    edge = edge[edge[:, 2] > 911.0]
    t = np.linspace(0.0, 1.0, 14)[None, :]
    x = edge[:, 0, None]
    z = lerp(899.0 + 0.0 * x, edge[:, 2, None] + 1.5, t)
    w = 401.8 + 9.0 * np.sin(np.pi * t) + 2.5 * np.exp(-(((x - 1690.0) / 17.0) ** 2))
    g.put("Wheelhouse_F_Crown", SHADOW, grid(point(x, w, z), [0, 1, 0], 0.17), both=True)
    # A molded lead-in extends forward in a contour that clears the full
    # suspension and steering sweep. Keep each side open below the arm.
    xz = np.array(
        [
            [2268.0, 876.0],
            [2280.0, 852.0],
            [2283.0, 818.0],
            [2292.0, 760.0],
            [2316.0, 696.0],
            [2338.0, 633.0],
            [2351.0, 563.0],
            [2357.0, 483.0],
        ]
    )
    u = np.linspace(0.0, 1.0, 39)[None, :]
    x = xz[:, 0, None] + 14.0 * np.sin(np.pi * u)
    z = xz[:, 1, None]
    limit = np.array([1017.0, 1018.0, 991.0, 942.0, 905.0, 840.0, 746.0, 618.0])[:, None]
    w = lerp(399.0, limit, u)
    g.put(
        "Wheelhouse_F_SplashGuard",
        FLARE,
        grid(point(x, w, z), [-1, 0, 0], 0.29 + 0.17 * u),
        both=True,
    )
    # Forward part of the liner behind the lower edge of the bumper shell.
    u = np.linspace(0.0, 1.0, 9)[None, :]
    x = lerp(2199.0, xz[:, 0, None] + 4.0, u)
    g.put(
        "Wheelhouse_F_SplashGuard",
        SHADOW,
        grid(point(x, 402.0 + 0.7 * u, z), [0, 1, 0], 0.17),
        both=True,
    )
    # Bridge the original rolled flare directly to the top of the apron.
    # This return is hidden when looking straight at the marker.
    x = np.array([2264.0, 2279.0, 2301.0, 2332.0, 2368.0])[:, None]
    t = np.linspace(0, 1, 11)[None, :]
    w = lerp(905.0, np.array([1058.0, 1051.0, 1040.0, 1028.0, 999.0])[:, None], t)
    z = 856.0 - 24.0 * np.sin(t * np.pi)
    g.put("Wheelhouse_F_SplashGuard", FLARE, grid(point(x, w, z), [0, 0, -1], 0.22), both=True)


def rear(g):
    # The inboard return of each rear arch rolls into the ribbed bed well.
    # Use the painted arch immediately behind the tread. The rear splash
    # shield continues below the flare to cover the exposed tailpipe wrap.
    v, n, f = g.mesh("RaptorR_Wheelhouse_Rr_L")
    edge = v[np.abs(v[:, 1] - 400.0) < 0.08]
    edge = edge[np.argsort(edge[:, 0])]
    edge = edge[edge[:, 2] > 889.0]
    t = np.linspace(0, 1, 24)[None, :]
    x = edge[:, 0, None]
    z = lerp(876.0, edge[:, 2, None] + 1.1, t)
    radius = np.hypot(x + 1846.6, z - 463.5)
    w = 761.0 + 79.0 * smooth(469.0, 485.0, radius) + 3.6 * np.sin(t * np.pi)
    for k in (-2194.0, -1953.0, -1711.0, -1492.0):
        w = w + 10.5 * np.exp(-(((x - k) / 9.0) ** 2))
    g.put(
        "Wheelhouse_Rr_Crown",
        RAPID,
        grid(point(x, w, z), [0, 1, 0], 0.185 + 0.16 * (1 - t)),
        both=True,
    )
    # Tuck the inner lining beneath the fender flare. Cover the exposed
    # heat shield beside each rear tire, leaving the two actual tips visible.
    xz = np.array(
        [
            [-2369.0, 719.0],
            [-2366.0, 706.0],
            [-2362.0, 683.0],
            [-2357.0, 658.0],
            [-2360.0, 601.0],
            [-2368.0, 570.0],
            [-2371.0, 555.0],
        ]
    )
    x = xz[:, 0, None]
    z = xz[:, 1, None]
    t = np.linspace(0.0, 1.0, 15)[None, :]
    w = lerp(840.0, np.array([1040.0, 1034.0, 1025.0, 1010.0, 997.0, 986.0, 980.0])[:, None], t)
    g.put(
        "Wheelhouse_Rr_SplashGuard",
        FLARE,
        grid(point(x - 7.0 * np.sin(np.pi * t), w, z), [1, 0, 0], 0.32),
        both=True,
    )
    # A short rib sweeps aft under the corner bumper. The lower edge
    # rises toward the exhaust cut-out as on the broadside reference.
    p = np.array(
        [
            [-2367.0, 1044.0, 719.0, 980.0, 555.0],
            [-2390.0, 1060.0, 719.0, 977.0, 550.0],
            [-2420.0, 1073.0, 720.0, 975.0, 547.0],
            [-2462.0, 1051.0, 720.0, 973.0, 542.0],
            [-2490.0, 1028.0, 730.0, 971.0, 536.0],
            [-2510.0, 1007.0, 714.0, 966.0, 529.0],
            [-2560.0, 989.0, 680.0, 962.0, 523.0],
            [-2660.0, 968.0, 660.0, 939.0, 524.0],
            [-2740.0, 944.0, 659.0, 906.0, 535.0],
            [-2785.0, 924.0, 658.0, 887.0, 552.0],
            [-2825.0, 906.0, 655.0, 875.0, 588.0],
            [-2838.0, 897.0, 654.0, 867.0, 647.0],
        ]
    )
    t = np.linspace(0, 1, 17)[None, :]
    x = p[:, 0, None]
    z = lerp(p[:, 2, None], p[:, 4, None], t)
    w = lerp(p[:, 1, None], p[:, 3, None], t) + 3.3 * np.sin(np.pi * t)
    g.put(
        "Wheelhouse_Rr_SplashGuard",
        FLARE,
        grid(point(x, w, z), [0, 1, 0], 0.42 + 0.20 * t),
        both=True,
    )
    w = lerp(p[:, 3, None], 856.0, t)
    z = p[:, 4, None] + 1.45 * t + 4.0 * t * t
    g.put("Wheelhouse_Rr_SplashGuard", FLARE, grid(point(x, w, z), [0, 0, -1], 0.19), both=True)


def lower_reveal(g):
    # Close the inner edges between the two independent splash guards.
    xz = np.array(
        [
            [2268.0, 876.0, 2330.0],
            [2280.0, 852.0, 2349.0],
            [2283.0, 818.0, 2356.0],
            [2292.0, 760.0, 2375.0],
            [2316.0, 696.0, 2383.0],
            [2338.0, 633.0, 2389.0],
            [2351.0, 563.0, 2419.0],
            [2357.0, 483.0, 2519.0],
        ]
    )
    u = np.linspace(0.0, 1.0, 12)[None, :]
    x = lerp(xz[:, 0, None] + 1.0, xz[:, 2, None], u)
    g.put(
        "Wheelhouse_F_SplashGuard",
        FLARE,
        grid(point(x, 604.0 + 22.0 * u, xz[:, 1, None]), [0, 1, 0], 0.32),
        both=True,
    )
    # The outer corner at the forward end of the flare is visible from
    # directly above. Roll it into the lower lamp return at the same taper.
    u = np.linspace(0.0, 1.0, 14)[None, :]
    x = np.array([2198.0, 2221.0, 2257.0, 2298.0, 2324.0, 2361.0, 2380.0])[:, None]
    w = lerp(934.0, np.array([1059.0, 1069.0, 1060.0, 1042.0, 1029.0, 1014.0, 994.0])[:, None], u)
    g.put(
        "Wheelhouse_F_SplashGuard",
        FLARE,
        grid(point(x, w, 864.0 - 22.0 * np.sin(np.pi * u)), [0, 0, 1], 0.33),
        both=True,
    )
    # Inner mud shield against the exhaust wrap. At the top this joins the
    # existing dark liner while the lower flange is well inside the flare.
    xz = np.array(
        [
            [-2186.0, 665.0, 803.0],
            [-2214.0, 623.0, 817.0],
            [-2251.0, 596.0, 807.0],
            [-2291.0, 569.0, 798.0],
            [-2313.0, 551.0, 762.0],
            [-2339.0, 542.0, 739.0],
            [-2362.0, 542.0, 731.0],
            [-2400.0, 546.0, 718.0],
            [-2445.0, 553.0, 725.0],
            [-2487.0, 554.0, 711.0],
            [-2513.0, 571.0, 701.0],
        ]
    )
    u = np.linspace(0.0, 1.0, 19)[None, :]
    x = xz[:, 0, None]
    z = lerp(xz[:, 1, None], xz[:, 2, None], u)
    w = 765.0 + 62.0 * smooth(-2295.0, -2418.0, x) + 3.0 * np.sin(2 * np.pi * u)
    g.put(
        "Wheelhouse_Rr_SplashGuard",
        FLARE,
        grid(point(x, w, z), [0, 1, 0], 0.37 + 0.10 * u),
        both=True,
    )
    # Continue the flap to the inside face of the rear flare.
    z = np.linspace(555.0, 718.0, 16)[:, None]
    w = lerp(774.0, 865.0, u)
    x = -2365.0 - 7.0 * np.sin(np.pi * u)
    g.put(
        "Wheelhouse_Rr_SplashGuard",
        FLARE,
        grid(point(x, w, z), [1, 0, 0], 0.29 + 0.17 * u),
        both=True,
    )


def rear_sill(g):
    # Recessed riser behind the rear bumper step. The spare sits below
    # the centre of the sill and needs a shallow crown. The tailgate
    # remains clear from closed through fully open.
    w = np.linspace(-896.0, 896.0, 111)[:, None]
    u = smooth(472.0, 348.0, abs(w))
    low = 773.0 + 47.0 * u
    x = np.array([-2770.0, -2820.0, -2836.0, -2845.0, -2848.0, -2851.0, -2855.0, -2859.0])[None, :]
    t = np.array([0.0, 0.01, 0.04, 0.16, 0.50, 0.76, 0.95, 1.0])[None, :]
    g.put("Rear_Bumper_InnerSill", MATTE, grid(point(x, w, lerp(low, 877.0, t)), [-1, 0, 0], 0.27))


def apply(g):
    front(g)
    rear(g)
    lower_reveal(g)
    rear_sill(g)
