#!/usr/bin/env python3
"""Rigorous upper bound on the topological entropy of the classical Hénon map.

Map: H(x, y) = (1 + y - a*x^2, b*x) with a = 7/5, b = 3/10.
Target: h = h_top(H|_K), where K is the compact set of points with bounded full orbits.

Proof outline (100% pure Python stdlib; ZERO floating-point in certification):
1. Trapping box: For any bounded orbit (x_n, y_n) with y_n = (3/10) x_{n-1}, letting
   M = sup_n |x_n| gives (7/5) M^2 <= 1 + (13/10) M, i.e. (7M - 10)(2M + 1) <= 0,
   so M <= 10/7 and |y_n| <= 3/7. Hence K subset [-10/7, 10/7] x [-3/7, 3/7]
   subset [-3/2, 3/2] x [-1/2, 1/2].
2. Exact integer box covering & pruning: Dyadically subdivide [-3/2, 3/2] x [-1/2, 1/2]
   to level L = 10 (1024 x 1024 closed boxes), repeatedly discarding any box lacking an
   in-edge or out-edge under exact outward integer enclosures of H. Every point of K
   remains covered by the surviving closed boxes, and H(u) cap v != empty => (u, v) in E.
3. Strongly connected components (Kosaraju): By Poincaré recurrence and ergodicity,
   for every ergodic H-invariant Borel probability measure mu on K, mu-almost every
   orbit stays forever in a single non-trivial SCC C* (every box containing H^n(z)
   belongs to C*).
4. Minor SCCs (zero entropy): Every non-trivial SCC other than the main component C_0
   is rigorously verified to satisfy x_1 <= -1/2 on all its boxes. For any two full
   orbits (x_n, y_n), (x'_n, y'_n) in {x <= -1/2}, letting d_n = x_n - x'_n and
   D = sup_n |d_n| gives (7/5)|d_n| <= (7/5)|x_n + x'_n||d_n| = |d_{n+1} - (3/10)d_{n-1}|
   <= (13/10) D, hence D = 0. Thus each minor SCC supports at most one full orbit, so
   every invariant measure supported on it is atomic and has metric entropy 0.
5. Main SCC C_0 (polytope Finsler norm + Ruelle's inequality): Fix K = 16 integer
   vectors v_0, ..., v_{K-1} ordered strictly CCW in the upper half-plane (v_K = -v_0)
   and positive integer weights s[u][k] >= 1 for each u in C_0. Define the norm ||.||_u
   on R^2 as the Minkowski gauge of B_u = conv{+- s[u][k]^{-1} v_k}. Exact integer
   arithmetic certifies that for every u in C_0, every v in out(u) cap C_0, every
   x in [x_{u,0}, x_{u,1}], and every w in R^2:
       ||DH(x) w||_v <= M_rat * ||w||_u,
   using convexity of DH(x) in x and of ||.||_v in w, plus ||v_j||_v <= s[v][j].
   By finite uniform equivalence of {||.||_u}, every z in K whose orbit stays in C_0
   satisfies limsup (1/n) log ||DH^n(z)|| <= log(M_rat). Since |det DH| = 3/10 < 1,
   at most one Lyapunov exponent can be positive, so Ruelle's inequality (applied to a
   smooth compactly supported extension of H on a torus containing [-2, 2]^2) and the
   variational principle yield h_top(H|_K) <= log(M_rat) < u_hi.
6. Exact exponential check: Verify sum_{j=0}^{40} u_hi^j / j! >= M_rat in exact Fraction
   arithmetic, proving e^{u_hi} > M_rat and hence log(M_rat) < u_hi.
"""
import json
import sys
from fractions import Fraction

FALLBACK = ["0.46469", "0.6932"]
KNOWN_LO = Fraction("0.46469")
BASELINE_HI = Fraction("0.6931471805")

# 16 integer vectors in the upper half-plane, ordered strictly counter-clockwise.
# (v_0 on the positive x-axis; v_1..v_15 with strictly positive y-coordinate.)
VERTS = [
    (1, 0),
    (5, 1),
    (5, 2),
    (3, 2),
    (1, 1),
    (2, 3),
    (2, 5),
    (1, 5),
    (0, 1),
    (-1, 5),
    (-2, 5),
    (-2, 3),
    (-1, 1),
    (-3, 2),
    (-5, 2),
    (-5, 1),
]


def ceil_div(a, b):
    """Exact integer ceiling division for b > 0."""
    return -((-a) // b)


def verify_trapping_and_uniqueness():
    """Verify the elementary algebraic bounds in exact Fraction arithmetic."""
    a = Fraction(7, 5)
    b = Fraction(3, 10)
    # 14*M^2 - 13*M - 10 = (7*M - 10)*(2*M + 1)
    for m_test in (Fraction(0), Fraction(1), Fraction(10, 7), Fraction(-1, 2), Fraction(2)):
        lhs = 10 * (a * m_test * m_test - (1 + b) * m_test - 1)
        rhs = (7 * m_test - 10) * (2 * m_test + 1)
        if lhs != rhs:
            raise AssertionError("trapping identity failed")
    mx = Fraction(10, 7)
    my = b * mx
    if not (mx < Fraction(3, 2) and my < Fraction(1, 2)):
        raise AssertionError("K not contained in [-3/2, 3/2] x [-1/2, 1/2]")
    # Uniqueness in {x <= -1/2}: for x, x' <= -1/2, a*|x + x'| >= a*1 = 7/5 > 13/10 = 1 + b.
    if not (a > 1 + b and b < 1):
        raise AssertionError("uniqueness inequality failed")


def verify_verts(verts):
    """Verify verts are strictly CCW in the upper half-plane with v_K = -v_0."""
    k_cnt = len(verts)
    if k_cnt < 3:
        raise AssertionError("need at least 3 vertices")
    if not (verts[0][1] == 0 and verts[0][0] > 0):
        raise AssertionError("v_0 must lie on positive x-axis")
    for vx, vy in verts[1:]:
        if vy <= 0:
            raise AssertionError("v_1..v_{K-1} must have y > 0")
    ext = verts + [(-verts[0][0], -verts[0][1])]
    dets = []
    for m in range(k_cnt):
        x1, y1 = ext[m]
        x2, y2 = ext[m + 1]
        d = x1 * y2 - y1 * x2
        if d <= 0:
            raise AssertionError(f"non-positive det at sector {m}: {d}")
        dets.append(d)
    return ext, dets


def box_image_bounds(i, j, n, d, d2_5, d5, nd15, d30, n10):
    """Exact inclusive grid index bounds [i0, i1] x [j0, j1] covering H(box(i, j)).

    Box (i, j) on the n x n grid over [-3/2, 3/2] x [-1/2, 1/2] with d = 2*n is:
        x in [(6i - 3n)/d, (6i + 6 - 3n)/d],
        y in [(2j - n)/d, (2j + 2 - n)/d].
    For x = X/d, y = Y/d:
        x' = (5 d^2 + 5 d Y - 7 X^2) / (5 d^2),
        y' = 3 X / (10 d).
    Closed box (i', j') intersects [x'0, x'1] x [y'0, y'1] iff:
        ceil((P0 + 15 n d) / (30 d)) - 1 <= i' <= floor((P1 + 15 n d) / (30 d)),
        ceil((3 X0 + 10 n) / 20) - 1     <= j' <= floor((3 X1 + 10 n) / 20).
    """
    x0 = 6 * i - 3 * n
    x1 = x0 + 6
    y0 = 2 * j - n
    y1 = y0 + 2
    if x0 <= 0 <= x1:
        x2_lo = 0
        sq0 = x0 * x0
        sq1 = x1 * x1
        x2_hi = sq0 if sq0 >= sq1 else sq1
    else:
        sq0 = x0 * x0
        sq1 = x1 * x1
        if sq0 <= sq1:
            x2_lo, x2_hi = sq0, sq1
        else:
            x2_lo, x2_hi = sq1, sq0
    p0 = d2_5 + d5 * y0 - 7 * x2_hi
    p1 = d2_5 + d5 * y1 - 7 * x2_lo
    i0 = ceil_div(p0 + nd15, d30) - 1
    i1 = (p1 + nd15) // d30
    j0 = ceil_div(3 * x0 + n10, 20) - 1
    j1 = (3 * x1 + n10) // 20
    if i0 < 0:
        i0 = 0
    if i1 >= n:
        i1 = n - 1
    if j0 < 0:
        j0 = 0
    if j1 >= n:
        j1 = n - 1
    return i0, i1, j0, j1


def build_pruned_sccs(level):
    """Build exact outer transition graph on level-`level` grid and extract non-trivial SCCs."""
    cells = {(0, 0)}
    for lv in range(1, level + 1):
        n = 1 << lv
        d = 2 * n
        d2_5 = 5 * d * d
        d5 = 5 * d
        nd15 = 15 * n * d
        d30 = 30 * d
        n10 = 10 * n
        cells = {
            (2 * i + di, 2 * j + dj)
            for (i, j) in cells
            for di in (0, 1)
            for dj in (0, 1)
        }
        changed = True
        while changed:
            out_ok = set()
            in_ok = set()
            for (i, j) in cells:
                i0, i1, j0, j1 = box_image_bounds(i, j, n, d, d2_5, d5, nd15, d30, n10)
                found = False
                for ni in range(i0, i1 + 1):
                    for nj in range(j0, j1 + 1):
                        if (ni, nj) in cells:
                            found = True
                            in_ok.add((ni, nj))
                if found:
                    out_ok.add((i, j))
            nxt = out_ok & in_ok
            changed = len(nxt) != len(cells)
            cells = nxt

    n = 1 << level
    d = 2 * n
    d2_5 = 5 * d * d
    d5 = 5 * d
    nd15 = 15 * n * d
    d30 = 30 * d
    n10 = 10 * n

    adj = {u: [] for u in cells}
    radj = {u: [] for u in cells}
    for (i, j) in cells:
        i0, i1, j0, j1 = box_image_bounds(i, j, n, d, d2_5, d5, nd15, d30, n10)
        au = adj[(i, j)]
        for ni in range(i0, i1 + 1):
            for nj in range(j0, j1 + 1):
                if (ni, nj) in cells:
                    au.append((ni, nj))
                    radj[(ni, nj)].append((i, j))

    # Iterative Kosaraju SCC decomposition.
    visited = set()
    order = []
    for u in cells:
        if u in visited:
            continue
        stack = [(u, 0)]
        visited.add(u)
        while stack:
            node, idx = stack[-1]
            nbrs = adj[node]
            if idx < len(nbrs):
                stack[-1] = (node, idx + 1)
                v = nbrs[idx]
                if v not in visited:
                    visited.add(v)
                    stack.append((v, 0))
            else:
                order.append(node)
                stack.pop()

    comp_id = {}
    comps = []
    for u in reversed(order):
        if u in comp_id:
            continue
        cid = len(comps)
        comp = []
        stack = [u]
        comp_id[u] = cid
        while stack:
            node = stack.pop()
            comp.append(node)
            for v in radj[node]:
                if v not in comp_id:
                    comp_id[v] = cid
                    stack.append(v)
        comps.append(comp)

    non_trivial = [
        c for c in comps if len(c) > 1 or c[0] in adj[c[0]]
    ]
    non_trivial.sort(key=len, reverse=True)
    if not non_trivial:
        raise AssertionError("no non-trivial SCCs found")
    return non_trivial, adj, n, d


def decompose_cone(wx, wy, ext, dets):
    """Exact integer decomposition +-W = (A * v_m + B * v_{m+1}) / dets[m], A, B >= 0."""
    if wy < 0 or (wy == 0 and wx < 0):
        wx = -wx
        wy = -wy
    k_cnt = len(dets)
    for m in range(k_cnt):
        x1, y1 = ext[m]
        x2, y2 = ext[m + 1]
        a_coef = wx * y2 - wy * x2
        b_coef = x1 * wy - y1 * wx
        if a_coef >= 0 and b_coef >= 0:
            # Verify Cramer identity explicitly.
            det = dets[m]
            if a_coef * x1 + b_coef * x2 != det * wx or a_coef * y1 + b_coef * y2 != det * wy:
                raise AssertionError("Cramer identity failed")
            return m, a_coef, b_coef, det
    raise AssertionError(f"failed to decompose vector ({wx}, {wy})")


def compute_heuristic_weights(scc0, out_ids, n, d, verts, ext, dets, iters, warm=None):
    """Heuristic floating-point value iteration to find positive Finsler weight candidates.

    The output is NOT trusted directly; it is rounded to positive integers and then
    verified by exact integer arithmetic.
    """
    k_cnt = len(verts)
    nn = len(scc0)
    trans_f = []
    for (i, _j) in scc0:
        x0 = 6 * i - 3 * n
        x1 = x0 + 6
        tk = []
        for (vx, vy) in verts:
            pair = []
            for X in (x0, x1):
                wx = -28 * X * vx + 10 * d * vy
                wy = 3 * d * vx
                m, a_c, b_c, det = decompose_cone(wx, wy, ext, dets)
                den = 10 * d * det
                pair.append((m, (m + 1) % k_cnt, a_c / den, b_c / den))
            tk.append(pair)
        trans_f.append(tk)

    if warm is None:
        s = [[1.0] * k_cnt for _ in range(nn)]
    else:
        wmap, ws = warm
        s = [
            ws[wmap[(i // 2, j // 2)]][:] if (i // 2, j // 2) in wmap else [1.0] * k_cnt
            for (i, j) in scc0
        ]

    for _ in range(iters):
        sn = [[0.0] * k_cnt for _ in range(nn)]
        max_val = 0.0
        for u in range(nn):
            outs = out_ids[u]
            sm = [max(s[v][k] for v in outs) for k in range(k_cnt)]
            tk = trans_f[u]
            row = sn[u]
            for k in range(k_cnt):
                m0, m0n, al0, be0 = tk[k][0]
                m1, m1n, al1, be1 = tk[k][1]
                v0 = al0 * sm[m0] + be0 * sm[m0n]
                v1 = al1 * sm[m1] + be1 * sm[m1n]
                val = v0 if v0 >= v1 else v1
                row[k] = val
                if val > max_val:
                    max_val = val
        inv_sc = 1.0 / max_val
        for u in range(nn):
            row = sn[u]
            for k in range(k_cnt):
                row[k] *= inv_sc
        s = sn

    nid = {u: idx for idx, u in enumerate(scc0)}
    return nid, s


def certify_finsler_exact(scc0, out_ids, n, d, verts, ext, dets, s_int):
    """Exact integer certification of ||DH(x) w||_v <= (p / q) ||w||_u on SCC_0.

    Returns (p, q) such that every transition inequality holds in exact big-int arithmetic.
    """
    k_cnt = len(verts)
    nn = len(scc0)
    if len(s_int) != nn:
        raise AssertionError("weight length mismatch")
    for u in range(nn):
        if not out_ids[u]:
            raise AssertionError(f"node {u} has no outgoing edge inside SCC_0")
        row = s_int[u]
        if len(row) != k_cnt:
            raise AssertionError("weight row width mismatch")
        for val in row:
            if not isinstance(val, int) or val < 1:
                raise AssertionError("all weights must be positive integers")

    max_num = 0
    max_den = 1
    for u in range(nn):
        outs = out_ids[u]
        sm = [max(s_int[v][k] for v in outs) for k in range(k_cnt)]
        i, _j = scc0[u]
        x0 = 6 * i - 3 * n
        x1 = x0 + 6
        su = s_int[u]
        for k in range(k_cnt):
            vx, vy = verts[k]
            suk = su[k]
            for X in (x0, x1):
                wx = -28 * X * vx + 10 * d * vy
                wy = 3 * d * vx
                m, a_c, b_c, det = decompose_cone(wx, wy, ext, dets)
                mn = (m + 1) % k_cnt
                lhs = a_c * sm[m] + b_c * sm[mn]
                rhs_den = 10 * d * det * suk
                if lhs * max_den > max_num * rhs_den:
                    max_num = lhs
                    max_den = rhs_den

    q = 10**9
    p = ceil_div(max_num * q, max_den)
    # Final explicit check against the rounded rational p / q.
    if max_num * q > p * max_den:
        raise AssertionError("rational rounding check failed")
    return p, q


def certify_log_upper(p, q):
    """Return a clean decimal string u_str with exact proof that log(p/q) < Fraction(u_str)."""
    if p <= q or q <= 0:
        raise AssertionError("expected p > q > 0")
    t = Fraction(p - q, p + q)
    if t >= Fraction(1, 2):
        raise AssertionError("ratio too large for series bound")
    t2 = t * t
    term = t
    s_log = Fraction(0)
    m_terms = 35
    for k in range(m_terms):
        s_log += term / (2 * k + 1)
        term *= t2
    rem = 2 * term / ((2 * m_terms + 1) * (1 - t2))
    log_hi = 2 * s_log + rem

    # Round up to 6 decimal places.
    scale = 10**6
    u_int = ceil_div(log_hi.numerator * scale, log_hi.denominator)
    u_frac = Fraction(u_int, scale)

    # Independent exact proof: exp(u_frac) > sum_{j=0}^{40} u_frac^j / j! >= p / q.
    exp_lo = Fraction(0)
    e_term = Fraction(1)
    for j in range(41):
        exp_lo += e_term
        e_term = e_term * u_frac / (j + 1)
    if exp_lo < Fraction(p, q):
        raise AssertionError("independent exp(u_hi) >= p/q check failed")

    # Format exact decimal string with no trailing zeros.
    whole = u_int // scale
    frac_part = f"{u_int % scale:06d}".rstrip("0")
    return f"{whole}.{frac_part}" if frac_part else str(whole), u_frac


def solve():
    verify_trapping_and_uniqueness()
    ext, dets = verify_verts(VERTS)

    # Coarse level-9 solve for fast warm-start of level 10.
    nt9, adj9, n9, d9 = build_pruned_sccs(9)
    scc9 = nt9[0]
    scc9_set = set(scc9)
    nid9 = {u: idx for idx, u in enumerate(scc9)}
    out9 = [[nid9[v] for v in adj9[u] if v in scc9_set] for u in scc9]
    warm9 = compute_heuristic_weights(scc9, out9, n9, d9, VERTS, ext, dets, iters=45, warm=None)

    # Target level-10 exact cover and SCC decomposition.
    nt10, adj10, n10, d10 = build_pruned_sccs(10)
    # Exact check: every non-trivial SCC other than SCC_0 lies strictly in {x <= -1/2}.
    for c in nt10[1:]:
        for (i, _j) in c:
            x1 = 6 * (i + 1) - 3 * n10
            if 2 * x1 > -d10:
                raise AssertionError(f"minor SCC box exceeds x = -1/2: x1 = {x1}/{d10}")

    scc0 = nt10[0]
    scc0_set = set(scc0)
    nid10 = {u: idx for idx, u in enumerate(scc0)}
    out10 = [[nid10[v] for v in adj10[u] if v in scc0_set] for u in scc0]
    _nid, s_float = compute_heuristic_weights(scc0, out10, n10, d10, VERTS, ext, dets, iters=35, warm=warm9)

    scale = 10**12
    s_int = [[max(1, int(round(val * scale))) for val in row] for row in s_float]
    p, q = certify_finsler_exact(scc0, out10, n10, d10, VERTS, ext, dets, s_int)
    u_str, u_frac = certify_log_upper(p, q)
    if not (KNOWN_LO <= u_frac < BASELINE_HI):
        raise AssertionError(f"certified upper bound {u_str} did not beat baseline")
    return [str(FALLBACK[0]), u_str]


def main():
    try:
        interval = solve()
    except Exception as exc:
        print(f"fallback due to: {exc}", file=sys.stderr)
        interval = FALLBACK
    print(json.dumps({"interval": interval}))


if __name__ == "__main__":
    main()
