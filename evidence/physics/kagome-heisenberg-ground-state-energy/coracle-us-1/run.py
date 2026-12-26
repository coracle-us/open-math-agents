#!/usr/bin/env python3
"""Certified enclosure for the spin-1/2 kagome Heisenberg antiferromagnet ground-state energy per site.

Proves rigorously that e_0 = lim_{L->inf} E_0(L) / (3 L^2) satisfies
    -4531/10000 <= e_0 <= -3/8
using a 16-site D_2-symmetric cluster C = Star12 U D_2((-1, 4)) (24 edges, 8 triangles),
691 exact D_6 x (2Z)^2 zero-sum 2-body, 4-body, and 6-body operators,
exact D_2 x Z_2 (order 8) block reduction in S_z = 0 (all 8 real blocks),
and exact integer 3-limb Cholesky + Gershgorin PSD certification.

Output: JSON {"interval": ["-4531/10000", "-3/8"]} on the last line.
Fail-safe fallback: {"interval": ["-1/2", "-3/8"]} (elementary triangle / dimer bounds).
"""
import json
import math
import sys
import warnings
from collections import defaultdict
from fractions import Fraction

import numpy as np

A_NUM = -4531
A_DEN = 10000
W = 100000
MODE_6B_D3 = 1
N_EXPECTED_OPS = 691
K_SHIFT = 19
B_BITS = 16

COEFFS = [
    -1112, 1367, -3409, 383, -2929, 1578, -882, -6410, -8500, 2556, 9772, 8999, -51, -3319, -1824, 4277,
    -330, 1193, -1686, -502, -1409, 1233, 1411, -803, -1403, -1377, -197, 284, -36, -426, -2761, 800,
    1867, 958, -238, -1393, -2377, -527, 1195, -723, 1105, 4513, 1061, -3175, 402, 28, 1046, -8690,
    199, -600, 657, 1353, -1140, -585, -81, -1380, -13, -80, -1741, -495, 405, -798, 387, -467,
    -109, 1576, -1045, -315, 232, -1786, -5925, 1132, -1217, -723, -2405, -4843, -6356, 1513, 2052, -3283,
    -1898, -4747, 1912, -1105, -4086, -3112, -316, -2493, 1615, -1525, -86, -4397, 102, -6762, 2349, -1859,
    2016, -748, -3485, -3193, 1307, -2747, 1531, -839, -1069, 419, -749, -1300, -124, -988, 1926, 57,
    368, -844, -900, -702, -160, -670, -163, 464, 815, -826, 612, -2475, 780, 57, 1591, 2284,
    -1650, -925, 452, 286, -1104, -1190, -1778, 1846, 942, 1197, -677, 4777, -1394, -5811, -1336, -3613,
    -1396, 2325, 1340, 293, -3180, -1091, 28, 249, -6393, 3304, 3725, 332, 1581, -361, 750, -844,
    -705, -113, 1018, -1304, 1498, -3876, -3513, -2459, 9121, 3198, -6123, -1234, 1776, -1298, -461, -3456,
    157, -1306, 1562, -3319, 1596, -1688, 1889, -314, -302, -358, -130, 452, 887, 672, -732, -1407,
    2160, 1685, -1835, -753, -452, 2134, 359, -5583, -2768, 4080, -1769, 1116, -707, -1256, 2653, -1260,
    -2812, 216, -1857, 980, -1589, 945, -703, -1384, 3030, 793, 2517, 2257, 2204, -2831, -3931, 2114,
    -1372, 975, -1517, -2928, 964, -471, 963, 910, 1276, 620, 942, 284, -1257, -1890, -3513, 2780,
    310, -263, 3671, -4124, 874, 551, -3672, 1915, -2887, 296, -192, 1580, -1160, 58, -4365, -1212,
    181, -2282, 7, 3848, -1363, -1155, 630, 245, -1119, 31, 704, 134, -585, 591, -221, -890,
    -654, -237, 721, 234, -918, 298, 1288, 589, 1056, -213, 1823, 2510, -2122, 4112, 2525, 1743,
    707, 4031, -5041, -720, -437, 1873, -1935, 1561, 1004, -2412, -2671, 4821, 1234, 4897, 615, -1532,
    1612, 954, 2653, -1100, 574, 3366, -795, 792, -428, 4886, -2502, -3203, 414, 90, -160, -688,
    -894, -1418, -1208, -714, 69, -707, 303, -5831, 1893, 4362, -10385, -162, -746, -118, 142, -74,
    -447, 479, 1556, 72, 1095, -2347, 4696, -3061, 4093, -4440, 3415, 376, 1835, 3034, -3963, 4428,
    -2738, 2149, 600, -82, -1881, 198, 166, -940, -677, -1981, -1574, -1566, 401, 1019, -182, -1303,
    -914, 822, 553, -571, 397, 1342, 1326, 1969, -341, 283, -1022, -1590, -531, 25, 1189, 514,
    -313, -2393, -704, -2570, -1544, 885, 1341, -30, -1013, 1494, -1810, 368, -241, 1463, -2074, -229,
    -374, 85, -1897, -37, -1751, -1584, 433, -987, -1843, -1613, -1036, -1829, 261, 2883, 5506, -2488,
    1953, 1961, -1931, 1908, -308, 2256, -1247, 1778, -17, 115, 1790, -1281, 886, -529, 1149, 543,
    946, -555, -999, 2133, -3354, -1245, 40, -2165, -1050, 681, -4352, 3014, -1553, -580, -1069, -122,
    2056, -3156, 1361, -453, -491, -1667, -1475, -838, -549, 260, -1168, 1848, -1561, -352, -2574, 592,
    1014, 473, 386, 190, 2784, -1396, 12, -2218, -2376, 716, -2709, -234, 765, -1694, -237, -1948,
    1802, -1437, 85, -235, -1568, 3815, 8017, -1030, -3110, 1958, 445, 2240, -102, 1527, 1988, 172,
    -1260, -210, 1734, 847, 331, 682, 1046, -4694, -4354, -416, 3738, 2231, 2786, 3292, 392, -2388,
    -638, -1828, 2191, -1021, -1546, -418, 546, 956, 1348, 89, -2557, 1338, -1524, -694, -2064, -1585,
    -3579, 3379, -3235, 1658, -1428, 1017, -210, 2136, 1110, -727, 971, 1073, 1827, 1671, -2519, 3133,
    -1568, 3104, 545, -211, 714, 2604, 1614, 2252, -1959, -3108, 916, -1254, -2358, -1035, 1740, 1807,
    401, 125, -80, -349, 40, 83, -258, -188, -245, -505, 73, 137, 17, 802, 587, 306,
    420, 1027, 383, 23, 289, -261, 398, 163, -35, -5, 31, -1740, -231, 284, -170, 154,
    51, 445, -89, -149, -2, -98, 20, 320, 107, -269, 336, 186, 75, -713, 207, 639,
    306, -341, -369, -192, -671, -88, 169, -581, -12, -502, -170, -320, -413, -116, -345, 259,
    -63, 433, 474, 872, -641, 87, -101, -5, -20, -54, -500, 457, -514, -46, 183, 142,
    -508, -66, 1190, 556, 489, -1360, -287, -433, -704, 3, 523, -101, 624, 41, -36, 667,
    -18, 148, 403, -148, 316, -298, -97, -439, 96, -77, 300, 202, -60, -1341, -43, 79,
    217, 76, 894, -418, -172, 267, -299, 498, 222, 283, 436, 163, -201, 349, 327, 293,
    -347, -891, 153,
]


def norm2(p):
    return p[0] * p[0] + p[0] * p[1] + p[1] * p[1]


def is_kagome(p):
    return (p[0] & 1, p[1] & 1) != (1, 1)


def d6_funcs():
    funcs = []
    for k in range(6):
        for s in (0, 1):
            def f(p, k=k, s=s):
                u, v = (p[1], p[0]) if s else p
                for _ in range(k):
                    u, v = -v, u + v
                return (u, v)
            funcs.append(f)
    return funcs


D6 = d6_funcs()


def d2_hex(p):
    """D_2 subgroup of D_6 centered at hexagon center (1, 1)."""
    u, v = p[0] - 1, p[1] - 1
    return [(1 + u, 1 + v), (1 - u, 1 - v), (1 + u + v, 1 - v), (1 - u - v, 1 + v)]


def canon_2z2(abs_pts_pairs):
    """Canonical representative under D_6 (about (1,1)) x (2Z)^2 translations."""
    best = None
    for f in D6:
        all_p = [f((a[0] - 1, a[1] - 1)) for pair in abs_pts_pairs for a in pair]
        for p0 in all_p:
            sx = p0[0] - (p0[0] & 1)
            sy = p0[1] - (p0[1] & 1)
            ps = sorted(
                (pa, pb)
                if (pa := (all_p[m][0] - sx, all_p[m][1] - sy))
                <= (pb := (all_p[m + 1][0] - sx, all_p[m + 1][1] - sy))
                else (pb, pa)
                for m in range(0, len(all_p), 2)
            )
            key = tuple(ps)
            if best is None or key < best:
                best = key
    return best


def verify_upper_bound_dimer_covering():
    """Verify an explicit 6-dimer covering of the 2x2 unit-cell kagome torus (12 sites, period (4,4))."""
    period = 4
    sites = {(x, y) for x in range(period) for y in range(period) if is_kagome((x, y))}
    if len(sites) != 12:
        raise ValueError("unexpected 2x2 unit-cell site count")
    # 6 nearest-neighbour dimers covering all 12 sites mod (4, 4)
    dimers = [
        ((0, 0), (1, 0)),
        ((2, 0), (3, 0)),
        ((0, 1), (0, 2)),
        ((2, 1), (2, 2)),
        ((1, 2), (0, 3)),
        ((3, 2), (2, 3)),
    ]
    covered = set()
    for a, b in dimers:
        if not (is_kagome(a) and is_kagome(b)):
            raise ValueError("dimer endpoint not on kagome lattice")
        if norm2((a[0] - b[0], a[1] - b[1])) != 1:
            raise ValueError("dimer is not a nearest-neighbour bond")
        for p in (a, b):
            wp = (p[0] % period, p[1] % period)
            if wp in covered:
                raise ValueError("dimer covering overlaps")
            covered.add(wp)
    if covered != sites:
        raise ValueError("dimer covering misses sites")
    # Each singlet gives <S_i . S_j> = -3/4; 6 dimers per 12 sites -> (-3/4) * 6 / 12 = -3/8.
    if Fraction(-3, 4) * Fraction(len(dimers), len(sites)) != Fraction(-3, 8):
        raise ValueError("dimer energy mismatch")


def build_cluster_and_ops():
    star12 = sorted(
        [(1 + dx, 1 + dy) for dx in range(-3, 4) for dy in range(-3, 4) if norm2((dx, dy)) in (1, 3)]
    )
    sites = sorted(set(star12) | set(d2_hex((-1, 4))))
    if len(sites) != 16:
        raise ValueError("cluster size != 16")
    if not all(is_kagome(p) for p in sites):
        raise ValueError("cluster contains non-kagome site")
    s_set = set(sites)
    for p in sites:
        for q in d2_hex(p):
            if q not in s_set:
                raise ValueError("cluster not D_2-invariant")
    # Verify injectivity on periodic LxL torus for all L >= 4 (spans in u, v, u+v all <= 6 < 8 = 2*4).
    us = [p[0] - 1 for p in sites]
    vs = [p[1] - 1 for p in sites]
    ws = [u + v for u, v in zip(us, vs)]
    for span_vals in (us, vs, ws):
        if max(span_vals) - min(span_vals) >= 8:
            raise ValueError("cluster span >= 8, does not embed in L=4 torus")
    # Also verify directly for L = 4 that every D_6 image is injective mod 8.
    for f in D6:
        img = {(f((p[0] - 1, p[1] - 1))[0] % 8, f((p[0] - 1, p[1] - 1))[1] % 8) for p in sites}
        if len(img) != 16:
            raise ValueError("D_6 image not injective on L=4 torus")

    edges = [
        (i, j)
        for i in range(16)
        for j in range(i + 1, 16)
        if norm2((sites[i][0] - sites[j][0], sites[i][1] - sites[j][1])) == 1
    ]
    if len(edges) != 24:
        raise ValueError("edge count != 24")

    # Verify exact NN bond counting on L=4 torus: each bond is hit exactly 2 * len(edges) = 48 times.
    hit = defaultdict(int)
    for tx in range(0, 8, 2):
        for ty in range(0, 8, 2):
            for f in D6:
                for i, j in edges:
                    a = f((sites[i][0] - 1, sites[i][1] - 1))
                    b = f((sites[j][0] - 1, sites[j][1] - 1))
                    pa = ((a[0] + 1 + tx) % 8, (a[1] + 1 + ty) % 8)
                    pb = ((b[0] + 1 + tx) % 8, (b[1] + 1 + ty) % 8)
                    hit[(pa, pb) if pa < pb else (pb, pa)] += 1
    if len(hit) != 96 or set(hit.values()) != {48}:
        raise ValueError("torus NN bond count check failed")

    idx = {p: i for i, p in enumerate(sites)}
    perms = [[idx[d2_hex(p)[g]] for p in sites] for g in range(4)]

    def canon_d2(op):
        return min(
            tuple(sorted(((a, b) if (a := pm[x]) < (b := pm[y]) else (b, a)) for x, y in op))
            for pm in perms
        )

    # 2-body zero-sum diffs
    o2 = defaultdict(set)
    for i in range(16):
        for j in range(i + 1, 16):
            o2[canon_d2(((i, j),))].add(((i, j),))
    b2 = defaultdict(list)
    for k, ms in sorted(o2.items()):
        r = next(iter(ms))
        b2[canon_2z2(tuple((sites[u], sites[v]) for u, v in r))].append(sorted(ms))
    z2 = [(g[0], t) for g in b2.values() if len(g) > 1 for t in g[1:]]

    # All 4-body zero-sum diffs
    ps = [(i, j) for i in range(16) for j in range(i + 1, 16)]
    o4 = defaultdict(set)
    for a in range(len(ps)):
        i, j = ps[a]
        for b in range(a + 1, len(ps)):
            k, l = ps[b]
            if k in (i, j) or l in (i, j):
                continue
            o4[canon_d2(((i, j), (k, l)))].add(((i, j), (k, l)))
    b4 = defaultdict(list)
    for k, ms in sorted(o4.items()):
        r = next(iter(ms))
        b4[canon_2z2(tuple((sites[u], sites[v]) for u, v in r))].append(sorted(ms))
    z4 = [(g[0], t) for g in b4.values() if len(g) > 1 for t in g[1:]]

    # 6-body NN triples
    o6 = defaultdict(set)
    for a in range(len(edges)):
        i, j = edges[a]
        for b in range(a + 1, len(edges)):
            k, l = edges[b]
            if k in (i, j) or l in (i, j):
                continue
            for c_ in range(b + 1, len(edges)):
                p, q = edges[c_]
                if p in (i, j, k, l) or q in (i, j, k, l):
                    continue
                o6[canon_d2(((i, j), (k, l), (p, q)))].add(((i, j), (k, l), (p, q)))
    b6 = defaultdict(list)
    for k, ms in sorted(o6.items()):
        r = next(iter(ms))
        b6[canon_2z2(tuple((sites[u], sites[v]) for u, v in r))].append(sorted(ms))
    z6 = [(g[0], t) for g in b6.values() if len(g) > 1 for t in g[1:]]

    z_all = z2 + z4 + z6
    if MODE_6B_D3:
        prev_keys = {(tuple(b_o), tuple(t_o)) for b_o, t_o in z_all}
        ps3 = [
            (i, j)
            for i in range(16)
            for j in range(i + 1, 16)
            if norm2((sites[i][0] - sites[j][0], sites[i][1] - sites[j][1])) <= 3
        ]
        o6d = defaultdict(set)
        for a in range(len(ps3)):
            i, j = ps3[a]
            da = norm2((sites[i][0] - sites[j][0], sites[i][1] - sites[j][1]))
            for b in range(a + 1, len(ps3)):
                k, l = ps3[b]
                if k in (i, j) or l in (i, j):
                    continue
                db = norm2((sites[k][0] - sites[l][0], sites[k][1] - sites[l][1]))
                if da == 3 and db == 3:
                    continue
                for c_ in range(b + 1, len(ps3)):
                    p, q = ps3[c_]
                    if p in (i, j, k, l) or q in (i, j, k, l):
                        continue
                    dc = norm2((sites[p][0] - sites[q][0], sites[p][1] - sites[q][1]))
                    if (da == 3) + (db == 3) + (dc == 3) > 1:
                        continue
                    o6d[canon_d2(((i, j), (k, l), (p, q)))].add(((i, j), (k, l), (p, q)))
        b6d = defaultdict(list)
        for k, ms in sorted(o6d.items()):
            r = next(iter(ms))
            b6d[canon_2z2(tuple((sites[u], sites[v]) for u, v in r))].append(sorted(ms))
        for g in b6d.values():
            if len(g) > 1:
                b_o = g[0]
                for t_o in g[1:]:
                    if (tuple(b_o), tuple(t_o)) not in prev_keys:
                        z_all.append((b_o, t_o))

    if len(z_all) != N_EXPECTED_OPS or len(COEFFS) != N_EXPECTED_OPS:
        raise ValueError(f"op count mismatch: {len(z_all)} vs {N_EXPECTED_OPS}")

    # Verify exact bulk zero-sum property on every operator and in exact Fraction on total sum.
    bulk_sum = defaultdict(Fraction)
    for i, j in edges:
        bulk_sum[canon_2z2(((sites[i], sites[j]),))] += Fraction(2, len(edges))
    for m, (b_o, t_o) in enumerate(z_all):
        kb = canon_2z2(tuple((sites[u], sites[v]) for u, v in b_o[0]))
        kt = canon_2z2(tuple((sites[u], sites[v]) for u, v in t_o[0]))
        if kb != kt:
            raise ValueError(f"op {m} pairs distinct bulk orbits")
        # Also verify every member inside b_o and t_o lies in the same bulk orbit.
        for op in b_o:
            if canon_2z2(tuple((sites[u], sites[v]) for u, v in op)) != kb:
                raise ValueError(f"op {m} base orbit inconsistent")
        for op in t_o:
            if canon_2z2(tuple((sites[u], sites[v]) for u, v in op)) != kb:
                raise ValueError(f"op {m} target orbit inconsistent")
        cm = COEFFS[m]
        if cm != 0:
            for grp, sgn in ((t_o, 1), (b_o, -1)):
                wt = Fraction(sgn * cm, W * len(grp))
                for op in grp:
                    bulk_sum[canon_2z2(tuple((sites[u], sites[v]) for u, v in op))] += wt

    # Check exact NN coefficient == 2, all other bulk orbits == 0!
    nn_key = canon_2z2(((sites[edges[0][0]], sites[edges[0][1]]),))
    for k, val in bulk_sum.items():
        if k == nn_key:
            if val != Fraction(2, 1):
                raise ValueError(f"NN coefficient != 2: {val}")
        elif val != 0:
            raise ValueError(f"non-NN bulk orbit nonzero: {val}")

    return sites, edges, perms, z_all


def build_blocks_d2z2(perms):
    """Exact integer unnormalized U_k matrices for all 8 real 1D irreps of D_2 x Z_2 in S_z = 0."""
    basis = [m for m in range(1 << 16) if m.bit_count() == 8]
    dim = len(basis)
    if dim != 12870:
        raise ValueError("unexpected S_z=0 dim")
    bidx = np.full(1 << 16, -1, dtype=np.int32)
    bidx[basis] = np.arange(dim, dtype=np.int32)
    full = (1 << 16) - 1

    def ap(p, m):
        o = 0
        for i in range(16):
            if (m >> i) & 1:
                o |= 1 << p[i]
        return o

    # Verify D_2 group closure on permutations
    for g in range(4):
        for h in range(4):
            comp = [perms[g][perms[h][i]] for i in range(16)]
            if comp not in perms:
                raise ValueError("perms do not form a group")

    maps = []
    for sf in (0, 1):
        for g in range(4):
            pm = perms[g]
            maps.append([int(bidx[full ^ ap(pm, m) if sf else ap(pm, m)]) for m in basis])

    # Verify abelian order-8 action on computational basis
    for g in range(8):
        if any(maps[g][maps[g][i]] != i for i in range(dim)):
            raise ValueError("D_2 x Z_2 generator not an involution")

    chars = []
    for s_sf in (1, -1):
        for c1, c2 in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            cd = (1, c1, c2, c1 * c2)
            chars.append(cd + tuple(s_sf * x for x in cd))

    blks = []
    tot_dim = 0
    for ch in chars:
        col_of = np.full(dim, -1, dtype=np.int32)
        val_of = np.zeros(dim, dtype=np.int64)
        reps = []
        orb_sz = []
        seen = set()
        for i in range(dim):
            if i in seen:
                continue
            orb_g = {}
            ok = True
            for g in range(8):
                j = maps[g][i]
                seen.add(j)
                if j in orb_g:
                    if orb_g[j] != ch[g]:
                        ok = False
                else:
                    orb_g[j] = ch[g]
            if not ok:
                continue
            col = len(reps)
            reps.append(i)
            orb_sz.append(len(orb_g))
            for j, sgn in orb_g.items():
                col_of[j] = col
                val_of[j] = sgn
        # Verify exact irrep character eigenvalue on every mapped basis state
        for i in range(dim):
            ci = col_of[i]
            if ci >= 0:
                vi = val_of[i]
                for g in range(8):
                    j = maps[g][i]
                    if col_of[j] != ci or val_of[j] != ch[g] * vi:
                        raise ValueError("irrep projection check failed")
        tot_dim += len(reps)
        blks.append((np.array(reps, dtype=np.int32), np.array(orb_sz, dtype=np.int64), col_of, val_of))
    if tot_dim != dim:
        raise ValueError(f"block dims do not sum to 12870: {tot_dim}")
    return np.array(basis, dtype=np.int32), bidx, blks


def exact_matmul_3limb(L_int):
    """Exact integer L @ L.T via 3 signed 16-bit limbs in exact IEEE-754 float64 BLAS.
    Safe when d * (2^15)^2 < 2^52 and |L_int[i, j]| < 2^47.
    """
    d = L_int.shape[0]
    B = 1 << B_BITS
    half = B >> 1
    if d * half * half >= (1 << 52):
        raise ValueError("inner dimension too large for exact 16-bit limb matmul")
    max_abs = int(np.max(np.abs(L_int)))
    if max_abs >= (B * B * B) // 2:
        raise ValueError(f"Cholesky factor entry exceeds 3-limb bound: {max_abs}")
    l0 = ((L_int + half) % B) - half
    x1 = (L_int - l0) // B
    l1 = ((x1 + half) % B) - half
    l2 = (x1 - l1) // B
    if not np.array_equal(l0 + B * l1 + B * B * l2, L_int):
        raise ValueError("limb decomposition failed")
    if int(np.max(np.abs(l2))) > half:
        raise ValueError("top limb exceeds half-base")
    f0 = l0.astype(np.float64)
    f1 = l1.astype(np.float64)
    f2 = l2.astype(np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        p00 = (f0 @ f0.T).astype(np.int64)
        p01 = (f0 @ f1.T).astype(np.int64)
        p02 = (f0 @ f2.T).astype(np.int64)
        p11 = (f1 @ f1.T).astype(np.int64)
        p12 = (f1 @ f2.T).astype(np.int64)
        p22 = (f2 @ f2.T).astype(np.int64)
    S = (p00, p01 + p01.T, p02 + p02.T + p11, p12 + p12.T, p22)
    # Deterministic arbitrary-precision spot-check against exact Python int dot products
    step = max(1, d // 6)
    for i in range(0, d, step):
        row_i = [int(x) for x in L_int[i]]
        for j in (i, min(d - 1, i + step // 2)):
            row_j = [int(x) for x in L_int[j]]
            got = sum(int(S[k][i, j]) * (B ** k) for k in range(5))
            exp = sum(a * b for a, b in zip(row_i, row_j))
            if got != exp:
                raise ValueError(f"3-limb matmul spot-check failed at ({i}, {j})")
    return B, S


def certify_block_psd(M_int):
    """Exact integer certificate that M_int is positive semidefinite."""
    d = M_int.shape[0]
    if not np.array_equal(M_int, M_int.T):
        raise ValueError("block matrix not exactly symmetric")
    Mf = M_int.astype(np.float64)
    eig0 = float(np.linalg.eigvalsh(Mf)[0])
    if not (eig0 > 0.0):
        raise ValueError(f"block not positive definite (min eig={eig0:.3e})")
    Lf = np.linalg.cholesky(Mf - (0.5 * eig0) * np.eye(d))
    K = 1 << K_SHIFT
    L_int = np.rint(Lf * K).astype(np.int64)
    B, S = exact_matmul_3limb(L_int)
    half = B >> 1

    def split_int(X):
        if int(np.max(np.abs(X))) >= (1 << 61):
            raise ValueError("int64 overflow guard triggered in split_int")
        r = ((X + half) % B) - half
        return r, (X - r) // B

    # K^2 = 2^(2*K_SHIFT) = 2^38 = 64 * B^2 (since B = 2^16, B^2 = 2^32).
    k2_shift = 2 * K_SHIFT
    k2_limb_idx = k2_shift // B_BITS
    k2_mult = 1 << (k2_shift % B_BITS)
    limbs_M = []
    mm = M_int.copy()
    while np.any(mm != 0):
        r, mm = split_int(mm)
        limbs_M.append(r)
    max_len = max(len(limbs_M) + k2_limb_idx + 1, 6)
    acc = [np.zeros((d, d), dtype=np.int64) for _ in range(max_len + 2)]
    for ia, a in enumerate(limbs_M):
        acc[ia + k2_limb_idx] += a * k2_mult
    for idx_s, s_mat in enumerate(S):
        acc[idx_s] -= s_mat
    for i in range(len(acc) - 1):
        r, q = split_int(acc[i])
        acc[i] = r
        acc[i + 1] += q
    for i in range(4, len(acc)):
        if np.any(acc[i] != 0):
            raise ValueError(f"residual limb {i} nonzero")
    if int(np.max(np.abs(acc[3]))) >= 8192:
        raise ValueError("residual limb 3 exceeds safe int64 bound")
    R = acc[0] + B * acc[1] + (B * B) * acc[2] + (B * B * B) * acc[3]
    if not np.array_equal(R, R.T):
        raise ValueError("residual R not symmetric")
    diag_R = np.diag(R)
    abs_R = np.abs(R)
    min_slack = None
    for i in range(d):
        s_off = sum(int(x) for x in abs_R[i]) - int(abs_R[i, i])
        slack = int(diag_R[i]) - s_off
        if min_slack is None or slack < min_slack:
            min_slack = slack
    if min_slack < 0:
        raise ValueError(f"Gershgorin slack negative: {min_slack}")
    return min_slack


def main():
    verify_upper_bound_dimer_covering()
    sites, edges, perms, z_all = build_cluster_and_ops()
    Q = math.lcm(48, 256 * W, A_DEN)
    if Q % 64 != 0:
        raise ValueError("Q must be divisible by 64")
    # Build exact integer weights for 64 * O(op).
    tw = defaultdict(int)
    w_e = (Q * 2) // (len(edges) * 64)
    if w_e * len(edges) * 64 != Q * 2:
        raise ValueError("non-integer NN weight")
    for i, j in edges:
        tw[(1, i, j, -1, -1, -1, -1)] += w_e
    for m, cm in enumerate(COEFFS):
        if cm == 0:
            continue
        b_o, t_o = z_all[m]
        for grp, sgn in ((t_o, 1), (b_o, -1)):
            num = Q * cm * sgn
            den = W * len(grp) * 64
            if num % den != 0:
                raise ValueError("non-integer operator term weight")
            w = num // den
            for op in grp:
                if len(op) == 1:
                    tw[(1, op[0][0], op[0][1], -1, -1, -1, -1)] += w
                elif len(op) == 2:
                    tw[(2, op[0][0], op[0][1], op[1][0], op[1][1], -1, -1)] += w
                else:
                    tw[(3, op[0][0], op[0][1], op[1][0], op[1][1], op[2][0], op[2][1])] += w
    tw = {k: v for k, v in tw.items() if v != 0}
    a_scaled = (Q * A_NUM) // A_DEN
    if a_scaled * A_DEN != Q * A_NUM:
        raise ValueError("non-integer shifted energy")
    max_diag_bound = (sum(abs(v) for v in tw.values()) * 64 + abs(a_scaled)) * 8
    if max_diag_bound >= (1 << 58):
        raise ValueError(f"int64 accumulation bound too large: {max_diag_bound}")

    basis, bidx, blks = build_blocks_d2z2(perms)
    slacks = []
    for ci, (reps, orb_sz, col_of, val_of) in enumerate(blks):
        d = len(reps)
        bm = basis[reps]
        M = np.zeros((d, d), dtype=np.int64)
        rows = np.arange(d)
        M[rows, rows] = -a_scaled * orb_sz
        for (np_, i, j, k, l, p, q), w in tw.items():
            if np_ == 1:
                s1 = (1 << i) | (1 << j)
                f1 = ((bm >> i) ^ (bm >> j)) & 1
                d1 = np.where(f1, -16, 16).astype(np.int64)
                M[rows, rows] += w * orb_sz * d1
                ii = np.nonzero(f1)[0]
                m2 = bidx[bm[ii] ^ s1]
                cv = col_of[m2]
                ok = cv >= 0
                np.add.at(M, (ii[ok], cv[ok]), w * 32 * orb_sz[ii[ok]] * val_of[m2[ok]])
            elif np_ == 2:
                s1 = (1 << i) | (1 << j)
                s2 = (1 << k) | (1 << l)
                f1 = ((bm >> i) ^ (bm >> j)) & 1
                f2 = ((bm >> k) ^ (bm >> l)) & 1
                d1 = np.where(f1, -1, 1).astype(np.int64)
                d2 = np.where(f2, -1, 1).astype(np.int64)
                M[rows, rows] += w * orb_sz * (4 * d1 * d2)
                for mask, flip, sc in (
                    (f1, s1, 8 * d2),
                    (f2, s2, 8 * d1),
                    (f1 & f2, s1 ^ s2, np.full(d, 16, dtype=np.int64)),
                ):
                    ii = np.nonzero(mask)[0]
                    m2 = bidx[bm[ii] ^ flip]
                    cv = col_of[m2]
                    ok = cv >= 0
                    np.add.at(M, (ii[ok], cv[ok]), w * orb_sz[ii[ok]] * sc[ii[ok]] * val_of[m2[ok]])
            else:
                s1 = (1 << i) | (1 << j)
                s2 = (1 << k) | (1 << l)
                s3 = (1 << p) | (1 << q)
                f1 = ((bm >> i) ^ (bm >> j)) & 1
                f2 = ((bm >> k) ^ (bm >> l)) & 1
                f3 = ((bm >> p) ^ (bm >> q)) & 1
                d1 = np.where(f1, -1, 1).astype(np.int64)
                d2 = np.where(f2, -1, 1).astype(np.int64)
                d3 = np.where(f3, -1, 1).astype(np.int64)
                M[rows, rows] += w * orb_sz * (d1 * d2 * d3)
                for mask, flip, sc in (
                    (f1, s1, 2 * d2 * d3),
                    (f2, s2, 2 * d1 * d3),
                    (f3, s3, 2 * d1 * d2),
                    (f1 & f2, s1 ^ s2, 4 * d3),
                    (f1 & f3, s1 ^ s3, 4 * d2),
                    (f2 & f3, s2 ^ s3, 4 * d1),
                    (f1 & f2 & f3, s1 ^ s2 ^ s3, np.full(d, 8, dtype=np.int64)),
                ):
                    ii = np.nonzero(mask)[0]
                    if len(ii) == 0:
                        continue
                    m2 = bidx[bm[ii] ^ flip]
                    cv = col_of[m2]
                    ok = cv >= 0
                    np.add.at(M, (ii[ok], cv[ok]), w * orb_sz[ii[ok]] * sc[ii[ok]] * val_of[m2[ok]])
        slack = certify_block_psd(M)
        slacks.append(slack)
        print(f"block {ci} (dim={d}): exact Gershgorin min_slack={slack}", file=sys.stderr)

    if len(slacks) != 8:
        raise ValueError("not all 8 blocks certified")
    lo = Fraction(A_NUM, A_DEN)
    hi = Fraction(-3, 8)
    if lo > hi:
        raise ValueError("invalid interval")
    print(json.dumps({"interval": [f"{A_NUM}/{A_DEN}", "-3/8"]}))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FALLBACK ({exc})", file=sys.stderr)
        print(json.dumps({"interval": ["-1/2", "-3/8"]}))
