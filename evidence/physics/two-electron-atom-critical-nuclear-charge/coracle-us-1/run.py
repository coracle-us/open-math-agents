#!/usr/bin/env python3
"""
Exact integer certificate for two-electron-atom-critical-nuclear-charge:
  Z_c in [1/2, 0.9110286178]

Lower bound: Z_c >= 1/2 (Lieb 1984: N < 2Z + 1 implies no 2-electron bound state for Z <= 1/2).

Upper bound: Z_c <= Z = 9110286178 / 10000000000 = 0.9110286178 by the Rayleigh-Ritz principle
applied to the explicit symmetric pure-exponential trial function in perimetric coordinates
  u = r_2 + r_12 - r_1 >= 0,  v = r_1 + r_12 - r_2 >= 0,  w = r_1 + r_2 - r_12 >= 0,
  psi(u, v, w) = sum_{k=1}^{150} c_k (exp(-(a_k u + b_k v + g_k w)/D) + exp(-(b_k u + a_k v + g_k w)/D))
with D = 1000, strictly positive integers a_k, b_k, g_k, and integer coefficients c_k.

(Terms with a_k == b_k are counted once, matching the single symmetrized exponential.)
Because every exponent is strictly positive, psi is continuous, bounded, Lipschitz on R^6,
smooth away from the codimension-3 sets {r_1=0}, {r_2=0}, {r_12=0}, and exponentially
decaying with all weak first derivatives in L^2(R^6); hence psi lies in the form domain
H^1(R^6) of H_Z = -(1/2)(Delta_1 + Delta_2) - Z/r_1 - Z/r_2 + 1/r_12.

Up to the positive Jacobian constant pi^2 / 4 and positive coordinate-scaling factor D^4,
all matrix elements reduce to elementary Laplace integrals int_0^inf x^p e^{-Ax} dx = p!/A^{p+1}
with p in {0, 1, 2}, sharing the exact common integer denominator A^3 B^3 C^3.
Exact pure-integer fixed-point interval arithmetic (scale K = 2^300, floor/ceil rounding)
proves:
  1) I_S[psi] > 0  (so ||psi||_2 > 0), and
  2) 2 Z_den^2 * (I_T[psi] + D Z I_Vnuc[psi] + D I_Vee[psi] + (D^2 Z^2 / 2) I_S[psi]) < 0
     (so <psi, H_Z psi> / ||psi||_2^2 < -Z^2 / 2, proving inf sigma(H_Z) < -Z^2 / 2 and Z_c <= Z).

Zero floating-point arithmetic is used in the certification. Pure Python standard library only.
"""
import json

D = 1000
Z_NUM = 9110286178
Z_DEN = 10000000000
Z_STR = "0.9110286178"
PREC_BITS = 300

# Exact integer polynomial coefficients in perimetric coordinates (u, v, w):
#   r_1 = (v+w)/2, r_2 = (u+w)/2, r_12 = (u+v)/2
#   W_S    = 8 r_1 r_2 r_12 = (v+w)(u+w)(u+v)
#   W_Vnuc = 8 (-r_2 r_12 - r_1 r_12) = -2 (u+v)(u+v+2w)
#   W_Vee  = 8 r_1 r_2 = 2 (v+w)(u+w)
#   K_MAT  = 4 r_1 r_2 r_12 (|grad_1|^2 + |grad_2|^2) as quadratic form on (d_u, d_v, d_w)
WS_POLY = (
    (1, 1, 1, 2), (2, 1, 0, 1), (1, 2, 0, 1),
    (2, 0, 1, 1), (1, 0, 2, 1), (0, 2, 1, 1), (0, 1, 2, 1),
)
WVN_POLY = (
    (2, 0, 0, -2), (1, 1, 0, -4), (0, 2, 0, -2),
    (1, 0, 1, -4), (0, 1, 1, -4),
)
WVE_POLY = (
    (1, 1, 0, 2), (1, 0, 1, 2), (0, 1, 1, 2), (0, 0, 2, 2),
)
# Sparse upper/lower symmetric entries of K_MAT (p, q, poly_terms)
K_ENTRIES = (
    (0, 0, ((2, 1, 0, 2), (1, 2, 0, 2), (1, 1, 1, 4), (2, 0, 1, 4), (1, 0, 2, 4))),
    (1, 1, ((2, 1, 0, 2), (1, 2, 0, 2), (1, 1, 1, 4), (0, 2, 1, 4), (0, 1, 2, 4))),
    (2, 2, ((0, 2, 1, 2), (2, 0, 1, 2), (1, 0, 2, 2), (0, 1, 2, 2))),
    (0, 2, ((2, 0, 1, -2), (1, 0, 2, -2))),
    (1, 2, ((0, 2, 1, -2), (0, 1, 2, -2))),
)

# 150 pure-exponential symmetrized basis terms: (a_k, b_k, g_k, c_k)
TERMS = (
    (1, 322, 322, 0),
    (239, 720, 582, -205597384484),
    (132, 869, 746, 4102962145),
    (294, 468, 629, -3173748297),
    (25, 617, 632, 717039),
    (195, 466, 274, 41218471),
    (222, 614, 572, -355973778625),
    (79, 763, 700, -1762909630),
    (362, 413, 756, 765642082),
    (234, 761, 598, -335280150744),
    (140, 910, 775, -244674818),
    (236, 508, 592, 8857466903),
    (29, 657, 657, -6153382),
    (205, 506, 304, -53905947),
    (205, 655, 576, -145321831495),
    (86, 804, 728, 7873586884),
    (303, 402, 666, 3275297015),
    (233, 801, 618, 82900025253),
    (149, 400, 255, 4578414),
    (198, 549, 575, -142499393321),
    (34, 698, 683, 21189573),
    (546, 715, 835, -466941528),
    (196, 695, 588, 25808445235),
    (94, 844, 757, -4271753164),
    (228, 443, 612, 379860000),
    (236, 842, 641, 511418338010),
    (158, 440, 285, 22439489),
    (174, 589, 572, -44080592591),
    (41, 738, 711, -60675091),
    (575, 587, 716, 7589456394),
    (193, 736, 605, 40274961812),
    (103, 884, 787, -2239162202),
    (178, 483, 584, -6959500218),
    (240, 882, 666, -377636275442),
    (168, 481, 315, 1838374),
    (160, 630, 580, 57616331735),
    (49, 778, 739, 124365713),
    (480, 627, 642, 4069867138),
    (193, 776, 626, -97162310226),
    (112, 375, 267, 2582306),
    (147, 524, 573, -1520279492),
    (246, 922, 693, 172420619223),
    (521, 615, 784, -326486608),
    (154, 670, 594, -47648037418),
    (57, 819, 768, -72561772),
    (416, 668, 599, -2140317098),
    (196, 816, 651, 15458708693),
    (121, 415, 297, -672397),
    (127, 564, 574, 624669701),
    (253, 963, 722, -18421198816),
    (494, 562, 683, -5048832632),
    (152, 710, 613, 19399818191),
    (66, 859, 798, 99191177),
    (124, 458, 578, 54178439),
    (202, 857, 677, -56495631499),
    (456, 676, 872, -662602195),
    (116, 604, 584, -1458353326),
    (11, 753, 750, -48),
    (412, 602, 622, -34893276),
    (154, 751, 635, -6500342383),
    (75, 350, 278, -259232),
    (97, 498, 572, -76420366),
    (208, 897, 704, 18333671329),
    (496, 523, 740, 216171423),
    (112, 645, 601, 4640279389),
    (20, 794, 780, 5623),
    (357, 642, 589, -9083036276),
    (158, 791, 660, -10680183933),
    (84, 390, 308, 413179),
    (82, 539, 577, 200054331),
    (216, 938, 732, 3600924876),
    (418, 536, 656, 9802845289),
    (112, 685, 621, -11608006875),
    (29, 284, 260, -610),
    (322, 683, 574, 7611623802),
    (163, 832, 687, 35158115901),
    (430, 570, 815, 841000447),
    (74, 579, 590, -461569023),
    (224, 978, 762, -13304742722),
    (348, 577, 607, -7764541344),
    (114, 726, 645, 15488315699),
    (38, 324, 290, 15706),
    (300, 723, 573, 35025863537),
    (170, 872, 715, -22282070917),
    (437, 471, 703, -3109929235),
    (71, 620, 608, 1061405681),
    (232, 1018, 791, 3350623861),
    (301, 617, 581, 39704248639),
    (119, 766, 670, -7487124966),
    (47, 365, 320, -10434),
    (287, 764, 581, -76399944715),
    (178, 912, 744, 11525172682),
    (347, 511, 634, -7027078720),
    (72, 660, 630, -1779676053),
    (241, 509, 271, -259712),
    (271, 658, 572, -118333709915),
    (125, 806, 698, 99656947),
    (405, 472, 766, -64208526),
    (281, 804, 596, 40729085129),
    (186, 953, 773, 2533280000),
    (287, 552, 594, -2683014928),
    (75, 700, 654, 847863791),
    (251, 549, 301, 785943),
    (253, 698, 575, 149436197421),
    (133, 847, 726, -6340320562),
    (358, 446, 672, 4948479487),
    (30, 594, 616, 642462),
    (195, 443, 252, -3071698),
    (247, 592, 576, 31209069197),
    (81, 741, 681, 5605800230),
    (340, 528, 849, -71832021),
    (244, 738, 586, 3449732901),
    (141, 887, 755, 2409540589),
    (280, 486, 616, 3462820778),
    (32, 635, 639, -1507463),
    (204, 484, 282, -28513311),
    (223, 632, 572, 397531427519),
    (87, 781, 708, -15691782524),
    (380, 383, 725, -1916643185),
    (240, 779, 603, 740296344020),
    (149, 928, 784, -5130204315),
    (229, 526, 585, -982205588),
    (36, 675, 664, 8755846),
    (214, 524, 313, 48121327),
    (208, 673, 579, 59585014836),
    (95, 822, 737, 11966423331),
    (284, 420, 647, -5010278634),
    (240, 819, 624, -1000000000000),
    (158, 418, 264, -16874955),
    (196, 567, 573, 236977733922),
    (42, 716, 691, -34821130),
    (564, 675, 795, -404519203),
    (201, 713, 592, 8083169433),
    (103, 862, 766, -4985507946),
    (218, 461, 602, 2493670733),
    (243, 860, 648, 420858265089),
    (167, 458, 294, -11416069),
    (175, 607, 574, -48231890874),
    (50, 756, 719, 122402736),
    (550, 605, 691, -7872652840),
    (199, 754, 611, 12258736159),
    (112, 902, 795, 4494514114),
    (174, 501, 579, 13067345803),
    (248, 900, 674, -134891642852),
    (499, 739, 887, 614797035),
    (164, 648, 583, 17754624338),
    (57, 796, 748, -236298513),
    (465, 645, 627, 1575454983),
    (200, 794, 633, 64899303719),
    (121, 393, 275, -4547369),
)


def pair_numerators(e1, e2):
    """Exact integer (den, num_S, num_T, num_Vnuc, num_Vee) for exp(-e1.x) and exp(-e2.x)."""
    a1, b1, g1 = e1
    a2, b2, g2 = e2
    A = a1 + a2
    B = b1 + b2
    C = g1 + g2
    A2 = A * A
    B2 = B * B
    C2 = C * C
    Iu = (A2, A, 2)
    Iv = (B2, B, 2)
    Iw = (C2, C, 2)
    den = A * A2 * B * B2 * C * C2

    nS = 0
    for p, q, r, v in WS_POLY:
        nS += v * Iu[p] * Iv[q] * Iw[r]
    nVn = 0
    for p, q, r, v in WVN_POLY:
        nVn += v * Iu[p] * Iv[q] * Iw[r]
    nVe = 0
    for p, q, r, v in WVE_POLY:
        nVe += v * Iu[p] * Iv[q] * Iw[r]

    d1 = (-a1, -b1, -g1)
    d2 = (-a2, -b2, -g2)
    nT = 0
    for p, q, poly in K_ENTRIES:
        s = 0
        for ip, iq, ir, v in poly:
            s += v * Iu[ip] * Iv[iq] * Iw[ir]
        if p == q:
            nT += d1[p] * d2[p] * s
        else:
            nT += (d1[p] * d2[q] + d1[q] * d2[p]) * s
    return den, nS, nT, nVn, nVe


def certify():
    # Basic sanity checks on exponents and Z
    if D <= 0 or Z_NUM <= 0 or Z_DEN <= 0:
        return False
    for a, b, g, c in TERMS:
        if not (isinstance(a, int) and isinstance(b, int) and isinstance(g, int) and isinstance(c, int)):
            return False
        if a <= 0 or b <= 0 or g <= 0:
            return False

    K = 1 << PREC_BITS
    cT = 2 * Z_DEN * Z_DEN
    cVn = 2 * D * Z_NUM * Z_DEN
    cVe = 2 * D * Z_DEN * Z_DEN
    cS = D * D * Z_NUM * Z_NUM

    s_lo = 0   # exact lower bound on K * I_S_int
    q_hi = 0   # exact upper bound on K * (2 * Z_DEN^2 * Q_Z_int)
    n = len(TERMS)
    for i in range(n):
        a1, b1, g1, ci = TERMS[i]
        if ci == 0:
            continue
        ti = ((a1, b1, g1),) if a1 == b1 else ((a1, b1, g1), (b1, a1, g1))
        for j in range(i, n):
            a2, b2, g2, cj = TERMS[j]
            if cj == 0:
                continue
            mult = ci * cj if i == j else 2 * ci * cj
            tj = ((a2, b2, g2),) if a2 == b2 else ((a2, b2, g2), (b2, a2, g2))
            for e1 in ti:
                for e2 in tj:
                    den, nS, nT, nVn, nVe = pair_numerators(e1, e2)
                    qnum = mult * (cT * nT + cVn * nVn + cVe * nVe + cS * nS)
                    # Exact ceil(qnum * K / den): Python // floors toward -inf.
                    q_hi += -((-qnum * K) // den)
                    # Exact floor(mult * nS * K / den).
                    s_lo += (mult * nS * K) // den
    return (s_lo > 0) and (q_hi < 0)


def main():
    try:
        if certify():
            print(json.dumps({"interval": ["1/2", Z_STR]}))
            return
    except Exception:
        pass
    # Fail-safe rigorous enclosure: Lieb (1984) lower bound and H^- binding (Hill 1977)
    print(json.dumps({"interval": ["1/2", "1"]}))


if __name__ == "__main__":
    main()
