"""Mating surfaces along the lamp pockets, grille, lower apron and guard."""
from fitting import *
import design as D
from geo import pchip


def lip(w):
    return 1000 * D.X_HOOD_LIP(abs(w) / 1000.0)


def brow(g):
    # The hood pivots up from the cowl. Keep its curved, 1305 mm high
    # leading hem clear of the stationary non-painted compression strip.
    w = np.linspace(-882, 882, 241)[:, None]
    x = lip(w)
    z = 1304.48 - 8.95 * smooth(834.0, 881.0, abs(w))
    # Top support rolls into the unlit grille surround. The seal is recessed
    # so the reveal is a thin dark line even against the white studio.
    offsets = np.array(
        [
            [-57.0, -20.0],
            [-33.0, -10.0],
            [-18.0, -7.5],
            [-11.0, -5.8],
            [-5.0, -3.1],
            [-5.0, -1.6],
            [-6.0, -0.4],
            [-12.0, 0.0],
            [-21.0, 0.0],
            [-25.0, -0.7],
            [-28.0, -3.8],
            [-44.0, -6.1],
            [-73.0, -8.3],
            [-83.0, -17.0],
        ]
    )
    offsets[:, 1] += 0.22
    section = point(x + offsets[:, 0], w, z + offsets[:, 1])
    g.put("Front_Grille_HeaderSeal", GRILLE, grid(section, [0, 0, 1], 0.22))
    # Panels at either side of the lock bridge span the open gap to the
    # rear of the lamp and cover its inboard rim with a continuous ledge.
    t = np.linspace(0, 1, 6)[None, :]
    u = smooth(430.0, 693.0, abs(w))
    length = lerp(88.0, 62.0, u)
    g.put(
        "Front_Grille_HeaderSeal",
        SHADOW,
        grid(point(x - 44.0 - length * t, w, z - 10.0 - 9.0 * t * t), [0, 0, 1], 0.34),
    )
    # The fairing over the lamps exposes the cavity from either side. Use
    # separate molded pockets so the amber side marker reads through glass.
    x = np.linspace(2223.0, 2416.0, 65)[:, None]
    floor = 1000 * pchip(
        [2.232, 2.236, 2.246, 2.30, 2.355, 2.395, 2.47],
        [1.29, 1.271, 1.202, 1.118, 1.010, 0.950, 0.950],
    )(x / 1000.0)
    t = np.linspace(0, 1, 14)[None, :]
    # Recess the upper inside edge behind the horizontal and vertical
    # amber light guides. The lower return retains its original position.
    h = lerp(floor - 4.0, 1290.0, t)
    wall = x - 25.0 * smooth(2338.0, 2416.0, x) * smooth(1130.0, 1200.0, h)
    panel = point(wall, 856.0 - 6.5 * t, h)
    g.put("Fender_LampSocket", GRILLE, grid(panel, [0, 1, 0], 0.21), both=True)
    # A return behind the side lens. At its outer edge the two flanges
    # turn back to the side pressing. Keep the 907 mm lens out of the paint.
    x = np.linspace(2226.0, 2418.0, 105)[:, None]
    floor = 1000 * pchip(
        [2.232, 2.236, 2.246, 2.30, 2.355, 2.395, 2.47],
        [1.29, 1.271, 1.202, 1.118, 1.010, 0.950, 0.950],
    )(x / 1000.0)
    w = np.array([843.0, 870.0, 899.0, 907.5, 909.0, 910.0, 913.0, 919.0, 926.0])[None, :]
    z = np.array([-5.0, -4.9, -4.5, -4.0, -2.0, 0.6, 1.6, 1.9, 1.2])[None, :]
    g.put("Fender_LampSocket", GRILLE, grid(point(x, w, floor + z), [0, 0, 1], 0.22), both=True)
    x = np.linspace(2221.0, 2378.0, 57)[:, None]
    # The short diagonal tip at the outer rear corner of the lens needs a
    # wider seat than the rest of the brow.
    w = np.array([844.0, 870.0, 898.0, 906.0, 910.0, 912.0, 916.0, 920.0])[None, :]
    z = np.array([1294.0, 1294.0, 1294.0, 1294.5, 1295.0, 1296.0, 1297.0, 1299.0])[None, :]
    g.put("Fender_LampSocket", GRILLE, grid(point(x, w, z), [0, 0, -1], 0.16), both=True)
    # Taper the return immediately aft of the lens from lower edge to upper.
    h = np.linspace(950.0, 1291.0, 79)[:, None]
    edge = pchip([950, 1010, 1118, 1202, 1271, 1290], [2395, 2355, 2300, 2246, 2236, 2232])(h)
    x = point(edge - 14.0, 905.0, h)
    p = point(edge - 10.0, 910.0, h)
    q = point(edge + 1.5, 913.0, h)
    end = point(edge + 6.0, 917.0, h)
    u = point(edge - 14.5, 867.0, h)
    g.put(
        "Fender_LampSocket",
        GRILLE,
        grid(np.concatenate([u, x, p, q, end], axis=1), [1, 1, 0], 0.22),
        both=True,
    )
    # Recessed edge of the unlit internal bezel along the outer DRL branch.
    # This surface closes the cavity seen through the clear side of the lens.
    h = np.linspace(956.0, 1282.0, 68)[:, None]
    edge = pchip([950, 1010, 1118, 1202, 1271, 1290], [2395, 2355, 2300, 2246, 2236, 2232])(h)
    face = lip(np.array([892.0])) + 53.0 * (1292.0 - h) / 342.0 - 3.0
    t = np.linspace(0, 1, 21)[None, :]
    x = lerp(edge - 3.0, face - 3.1, t)
    w = 870.0 + 15.0 * np.sin(np.pi * t / 2) ** 1.4
    # Recess for the original amber reflector, seats and rear lens body.
    land = (
        smooth(1110.0, 1130.0, h)
        * smooth(1219.0, 1201.0, h)
        * smooth(2241.0, 2259.0, x)
        * smooth(2345.0, 2327.0, x)
    )
    w = lerp(w, 860.0, land)
    g.put("Fender_LampSocket", GLOSS, grid(point(x, w, h), [0, 1, 0], 0.52), both=True)
    # Return the valance behind the grille and both lower lamp edges.
    w = np.linspace(0.0, 885.0, 161)[:, None]
    z = np.interp(
        w,
        [0, 580, 599, 653, 666, 798, 835, 880],
        [904.0, 904.0, 907.0, 946.0, 947.0, 947.0, 937.0, 937.0],
    )
    lead = lip(w) + 15.0 + 35.0 * np.clip((w - 640.0) / 250.0, 0.0, 1.0) ** 2
    sh = np.array(
        [
            [-63.0, -26.0],
            [-33.0, -9.0],
            [-18.0, -0.4],
            [-14.0, 1.0],
            [-13.0, 2.8],
            [-15.0, 4.0],
            [-26.0, 5.0],
            [-45.0, 8.0],
            [-56.0, 18.0],
        ]
    )
    g.put(
        "Front_Grille_LowerGasket",
        GRILLE,
        grid(point(lead + sh[:, 0], w, z + sh[:, 1]), [1, 0, 1], 0.18),
        both=True,
    )


def bumper(g):
    # Remove the sliver of sky at the top of the bumper by giving the
    # original horizontal pad its missing rolled front edge.
    w = np.linspace(-1002.0, 1002.0, 239)[:, None]
    y = abs(w)
    inset = 40.0 * smooth(320.0, 720.0, y) * smooth(974.0, 752.0, y)
    front = (
        2758.0
        - inset
        - 184.0 * (y / 850.0) ** 3.5
        - 43.0 * np.clip((y - 800.0) / 200.0, 0.0, 1.0) ** 2
    )
    lip_x = front - 30.0 * 79.0 / 90.0
    seam = np.array(
        [
            [-46, 871],
            [-22, 865],
            [-9, 863],
            [-1.2, 861],
            [0.12, 858],
            [-0.25, 852],
            [-5, 846],
            [-16, 836],
        ]
    )
    g.put(
        "Front_Bumper_PadReturn",
        FLARE,
        grid(point(lip_x + seam[:, 0], w, seam[:, 1]), [1, 0, 1], 0.29),
    )
    # Deeply recessed air guide under the lower grille. Hide the floor of
    # the radiator without lifting the top of the steel skid plate.
    w = np.linspace(-645.0, 645.0, 71)[:, None]
    sections = np.array(
        [
            [2686.0, 574.0],
            [2669.0, 584.0],
            [2651.0, 616.0],
            [2640.0, 719.0],
            [2621.0, 831.0],
            [2598.0, 857.0],
        ]
    )
    g.put(
        "Front_Bumper_AirGuide",
        SHADOW,
        grid(point(sections[:, 0] - 131.0 * (w / 645.0) ** 2, w, sections[:, 1]), [1, 0, 0], 0.16),
    )
    # The side of the lower guard is open in the earlier mesh. A continuous
    # folded skirt follows the guard joint and bolts up under the bumper.
    # The alloy underside and the visible outer ends of the hooks are kept.
    x = np.array(
        [
            2040.0,
            2070.0,
            2110.0,
            2240.0,
            2300.0,
            2450.0,
            2515.0,
            2550.0,
            2575.0,
            2620.0,
            2665.0,
            2679.0,
            2676.0,
            2647.0,
        ]
    )[:, None]
    low = np.array(
        [
            422.4,
            422.7,
            423.05,
            424.25,
            425.0,
            432.0,
            435.0,
            437.0,
            442.0,
            458.0,
            470.0,
            501.0,
            512.0,
            568.0,
        ]
    )[:, None]
    high = np.array(
        [
            431.0,
            444.0,
            461.0,
            534.0,
            582.0,
            629.0,
            671.0,
            678.0,
            676.0,
            666.0,
            648.0,
            613.0,
            600.0,
            570.0,
        ]
    )[:, None]
    t = np.array([0.0, 0.04, 0.14, 0.34, 0.72, 0.92, 1.0])[None, :]
    y = 620.0 + 9.0 * np.sin(np.pi * t) * smooth(2000.0, 2230.0, x)
    g.put(
        "Front_SkidPlate_EdgeFold",
        SKID,
        grid(point(x, y, lerp(low, high, t)), [0, 1, 0], 0.58),
        FRAME,
        True,
    )
    # Die-formed inner wheel-facing extension. Run up to the black arch
    # liner with space for both 37 inch tires at full steering travel.
    xz = np.array(
        [
            [2276.0, 859.0],
            [2293.0, 831.0],
            [2319.0, 785.0],
            [2344.0, 716.0],
            [2355.0, 645.0],
            [2363.0, 603.0],
            [2374.0, 568.0],
            [2397.0, 534.0],
            [2464.0, 492.0],
            [2521.0, 466.0],
            [2578.0, 449.0],
        ]
    )
    x, z = xz[:, 0, None], xz[:, 1, None]
    stop = np.array(
        [1018.0, 1004.0, 995.0, 958.0, 899.0, 855.0, 815.0, 764.0, 691.0, 645.0, 620.0]
    )[:, None]
    t = np.linspace(0, 1, 37)[None, :]
    w = lerp(616.0, stop, t)
    skin = grid(point(x + 14.0 * (1 - t) ** 2, w, z), [-1, 0, -1], 0.44 + 0.19 * t)
    g.put("Front_Bumper_WheelApron", FLARE, skin, both=True)
    t = np.linspace(0, 1, 23)[None, :]
    far = np.array(
        [2372.0, 2386.0, 2398.0, 2403.0, 2453.0, 2485.0, 2530.0, 2572.0, 2617.0, 2628.0, 2616.0]
    )[:, None]
    w = lerp(
        stop,
        np.array([1002.0, 1002.0, 1000.0, 985.0, 834.0, 762.0, 696.0, 664.0, 638.0, 625.0, 620.0])[
            :, None
        ],
        t,
    )
    z2 = np.array([857.0, 830.0, 797.0, 756.0, 668.0, 626.0, 603.0, 558.0, 522.0, 479.0, 453.0])[
        :, None
    ]
    g.put(
        "Front_Bumper_WheelApron",
        BUMPER,
        grid(point(lerp(x, far, t), w, lerp(z, z2, t)), [0, 1, 0], 0.66),
        both=True,
    )
    # The undershield between guard and bumper turns up along the closing
    # flange behind the fog-light recess.
    t = np.linspace(0, 1, 22)[None, :]
    w = np.array([618.0, 639.0, 680.0, 735.0, 799.0, 864.0, 929.0, 978.0, 1002.0])[:, None]
    start = np.array([2552.0, 2518.0, 2479.0, 2436.0, 2396.0, 2374.0, 2354.0, 2345.0, 2336.0])[
        :, None
    ]
    bottom = np.array([437.0, 465.0, 485.0, 512.0, 549.0, 602.0, 673.0, 714.0, 736.0])[:, None]
    end = np.array([2608.0, 2596.0, 2581.0, 2561.0, 2534.0, 2491.0, 2455.0, 2398.0, 2367.0])[
        :, None
    ]
    top = np.array([584.0, 587.0, 596.0, 610.0, 674.0, 691.0, 708.0, 726.0, 748.0])[:, None]
    g.put(
        "Front_Bumper_WheelApron",
        SHADOW,
        grid(
            point(lerp(start, end, t), w, lerp(bottom, top, t) - 8.0 * np.sin(t * np.pi)),
            [1, 0, -1],
            0.32,
        ),
        both=True,
    )
    # Close the two exposed tips of the arch molding to the top pad.
    a = point(np.linspace(2264.0, 2379.0, 19), np.linspace(1067.0, 995.0, 19), 852.0)
    b = point(np.linspace(2290.0, 2376.0, 19), np.linspace(978.0, 1004.0, 19), 830.0)
    c = point(np.linspace(2311.0, 2385.0, 19), np.linspace(972.0, 1004.0, 19), 804.0)
    p = point(np.linspace(2317.0, 2378.0, 19), np.linspace(967.0, 998.0, 19), 756.0)
    g.put("Front_Bumper_EndGasket", FLARE, grid([a, b, c, p], [1, 1, 0], 0.33), both=True)


def deck_return(g):
    # A drip channel just outside the hood skin, from the cowl to the
    # turned-down nose of the fender. This closes the pointed notch above
    # the outer end of the lamp while leaving the hood free to lift.
    x = np.r_[np.linspace(1273.0, 2374.0, 106), np.linspace(2376.0, 2424.0, 25)][:, None]
    high = np.where(
        x < 2374.0,
        1000.0 * D.Z_DECK(x * 0.001) - 1.9,
        np.interp(
            x,
            [2374.0, 2388.0, 2404.0, 2414.0, 2422.0, 2424.0],
            [1347.1, 1345.4, 1338.1, 1331.3, 1320.0, 1313.0],
        ),
    )
    w = 1000.0 * D.Y_GAP(x * 0.001) + 1.0
    z0 = np.maximum(1297.7, high - 47.0 - smooth(2310.0, 2369.0, x) * 35.0)
    u = np.array([0.0, 0.07, 0.21, 0.56, 0.81, 0.95, 1.0])[None, :]
    wide = lerp(26.0, 5.6, smooth(2380.0, 2425.0, x))
    y = w + 0.4 + wide * smooth(0.68, 1.0, u) + 3.0 * smooth(0.15, 0.0, u)
    g.put(
        "Fender_DeckReturn",
        RAPID,
        grid(point(x, y, lerp(high, z0, u)), [0, -1, 0], 0.19 + 0.23 * (1.0 - u)),
        both=True,
    )
    # Continuous lamp seal under the turned-down corner. Keep above the
    # lens, even at the tip of the longer outer branch.
    w = np.linspace(845.0, 922.0, 59)[:, None]
    xend = np.interp(
        w,
        [845.0, 850.0, 855.0, 865.0, 870.0, 880.0, 895.0, 908.0, 922.0],
        [2421.0, 2424.0, 2421.0, 2411.0, 2406.0, 2397.0, 2384.0, 2377.0, 2374.0],
    )
    t = np.linspace(0.0, 1.0, 15)[None, :]
    z = 1296.0 + 1.2 * np.sin(t * np.pi) + 2.4 * t * t
    g.put(
        "Fender_DeckReturn",
        GRILLE,
        grid(point(lerp(2280.0, xend, t), w, z), [0, 0, -1], 0.46),
        both=True,
    )


def lamp_reveal(g):
    # The return of the painted opening is distinct from the dark inner
    # seal. Follow the back edge of the side lens with a rolled leading
    # bead. Keep all of the original clear lens and the amber marker.
    h = np.linspace(946.0, 1298.0, 105)[:, None]
    edge = pchip(
        [
            946.0,
            955.0,
            985.0,
            1010.0,
            1040.0,
            1080.0,
            1100.0,
            1120.0,
            1135.0,
            1150.0,
            1170.0,
            1190.0,
            1203.0,
            1225.0,
            1250.0,
            1270.0,
            1284.0,
            1298.0,
        ],
        [
            2395.0,
            2388.0,
            2368.0,
            2355.0,
            2339.0,
            2320.0,
            2310.0,
            2299.0,
            2288.0,
            2275.0,
            2260.0,
            2250.0,
            2246.0,
            2242.0,
            2239.0,
            2236.0,
            2233.0,
            2231.0,
        ],
    )(h)
    # Tighter at the angled bottom corner than beneath the brow.
    lip = pchip(
        [946.0, 988.0, 1050.0, 1117.0, 1160.0, 1204.0, 1249.0, 1271.0, 1282.0, 1292.0, 1298.0],
        [15.0, 15.0, 20.0, 24.0, 26.0, 28.0, 26.0, 23.0, 25.0, 32.0, 53.0],
    )(h)
    end = edge + lip
    t = np.array([0.0, 0.16, 0.52, 0.76, 0.93, 1.0, 0.97, 0.83])[None, :]
    x = lerp(edge + 2.0, end, t)
    w = np.array([929.0, 923.0, 919.0, 916.5, 914.0, 912.0, 910.0, 909.0])[None, :]
    w = w + 5.0 * smooth(1007.0, 950.0, h)
    g.put("Fender_LampHem", RAPID, grid(point(x, w, h), [1, 1, 0], 0.46 + 0.29 * t), both=True)
    # Round off the remaining top corner beneath the fender deck.
    x = np.linspace(2232.0, 2388.0, 46)[:, None]
    yz = np.array(
        [
            [907.0, 1293.5],
            [909.5, 1293.6],
            [914.0, 1295.8],
            [923.0, 1297.7],
            [948.0, 1299.6],
            [958.0, 1299.9],
        ]
    )
    g.put("Fender_LampHem", RAPID, grid(point(x, yz[:, 0], yz[:, 1]), [0, 0, -1], 0.46), both=True)

    # Blend the last 16 mm beneath the top shelf, between the original
    # rear edge of the opening and the pressed lip above it. Without this
    # small return the cylinder head and wiring show above the lamp.
    w = np.linspace(911.0, 984.0, 37)[:, None]
    x = pchip(
        [911.0, 919.0, 928.0, 941.0, 951.0, 960.0, 969.0, 979.0, 982.0, 984.0],
        [2241.0, 2240.9, 2240.7, 2239.8, 2238.7, 2237.3, 2235.3, 2231.6, 2229.6, 2226.0],
    )(w)
    t = np.array([0.0, 0.08, 0.24, 0.49, 0.68, 0.83, 0.94, 1.0])[None, :]
    z = lerp(1278.7 - 0.022 * (w - 915.0), 1299.8, t)
    x = x - 1.6 - 1.7 * t + 9.0 * smooth(0.22, 0.96, t) ** 3 * smooth(984.0, 955.0, w)
    g.put("Fender_LampHem", RAPID, grid(point(x, w, z), [1, 0, 0], 0.49 - 0.19 * t), both=True)
    # Turn the lower lip into the valance corner without touching the
    # transparent cover or the lower projector housing.
    w = np.linspace(912.0, 963.0, 22)[:, None]
    k = smooth(945.0, 963.0, w)
    t = np.linspace(0.0, 1.0, 10)[None, :]
    x = lerp(2390.0 - 7.0 * k, 2429.0 - 15.0 * k, t)
    z = lerp(943.0 + 3.0 * k, 940.0 + 4.0 * k, t) + 3.6 * np.sin(t * np.pi)
    g.put("Fender_LampHem", RAPID, grid(point(x, w, z), [0, 0, 1], 0.54), both=True)


def apply(g):
    brow(g)
    deck_return(g)
    lamp_reveal(g)
    bumper(g)
