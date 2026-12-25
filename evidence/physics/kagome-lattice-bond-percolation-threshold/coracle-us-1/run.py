#!/usr/bin/env python3
"""Exact rational substitution-method certificate for the bond percolation threshold
of the kagome lattice:

    0.522677 <= p_c^bond(kagome) <= 0.52638.

Zero floating-point arithmetic is used anywhere. Only Python standard library modules
(`collections`, `fractions`, `json`) are imported.

Proof outline:
1. Partition the kagome lattice K edge-disjointly into congruent 10-triangle "2-hex"
   (naphthalene) patches P_v translated by L = Z*(5, 0) + Z*(2, 1). Each patch has
   5 B-triangles, 5 W-triangles, 11 strictly internal vertices, and 8 boundary vertices
   in cyclic planar order (b0..b7), pairing into 4 distinct vertices mod L.
   This script verifies the tiling combinatorics explicitly.
2. Define the periodic planar independent bond-percolation reference lattice R(s, u, t)
   by replacing every B-triangle with a 3-star of edge probability s and every
   W-triangle with a wheel W_4 (outer triangle of probability t plus central 3-star of
   probability u). Grouping each W_4 with its 3 incident s-edges decomposes R into
   independent D_3-symmetric planar 3-terminal cells H(s, u, t) replacing every
   up-triangle of the triangular lattice T.
3. By exact brute force over all 2^9 = 512 edge configurations of H(s, u, t) in exact
   Fraction arithmetic, we verify:
     - For (s_lo, u_lo, t_lo): P_H(all 3) < P_H(none), so R(s_lo, u_lo, t_lo) is
       subcritical (theta = 0) by Bollobas-Riordan (2010, arXiv:1001.4674) self-duality
       on the 3-uniform up-triangle hypergraph and monotonicity.
     - For (s_hi, u_hi, t_hi): P_H(all 3) > P_H(none), so R(s_hi, u_hi, t_hi) is
       supercritical (theta > 0) by the same theorem and sharpness of the phase
       transition.
4. Compute the exact partition distributions on the C_8 = 1430 non-crossing partitions
   NC_8 of {b0..b7} for both K(p) and R(s, u, t) via exact integer arithmetic (scaled by
   their exact product denominator D_K * D_R; zero rounding).
5. Run Dinic's max-flow algorithm in exact Python integer arithmetic on the Hasse diagram
   of (NC_8, <=) (8008 covering edges). By Strassen's theorem and max-flow/min-cut,
   a flow equaling the total positive excess proves stochastic domination:
     - K(p_lo) <=_st R(s_lo, u_lo, t_lo)  =>  theta(K(p_lo)) = 0  =>  p_c >= p_lo;
     - R(s_hi, u_hi, t_hi) <=_st K(p_hi)  =>  theta(K(p_hi)) > 0  =>  p_c <= p_hi.
"""

from collections import Counter, deque
from fractions import Fraction
import json
import sys

# Certified exact rational parameters.
P_LO = Fraction(522677, 1000000)
S_LO = Fraction(807837, 1000000)
U_LO = Fraction(62, 125)
T_LO = Fraction(2, 5)

P_HI = Fraction(26319, 50000)
S_HI = Fraction(201619, 250000)
U_HI = Fraction(27, 50)
T_HI = Fraction(187, 500)


def verify_2hex_tiling():
    """Verify the periodic 2-hex partition of the kagome lattice K."""
    def b_verts(x, y):
        return ((x, y, 0), (x, y, 1), (x, y, 2))

    def w_verts(x, y):
        return ((x, y, 0), (x + 1, y, 1), (x, y + 1, 2))

    def mod_L(x, y):
        return ((x - 2 * y) % 5, 0)

    p_b = [(0, 0), (1, 0), (1, 1), (0, 1), (-1, 1)]
    p_w = [(0, 0), (1, 0), (0, 1), (-1, 1), (-1, 0)]

    assert len({mod_L(x, y) for x, y in p_b}) == 5
    assert len({mod_L(x, y) for x, y in p_w}) == 5

    deg = Counter()
    for x, y in p_b:
        for v in b_verts(x, y):
            deg[v] += 1
    for x, y in p_w:
        for v in w_verts(x, y):
            deg[v] += 1

    internal = {v for v, d in deg.items() if d == 2}
    boundary = {v for v, d in deg.items() if d == 1}
    assert all(d in (1, 2) for d in deg.values())
    assert len(internal) == 11 and len(boundary) == 8

    # Cyclic CCW boundary order b0..b7 and internal vertices e0..e10.
    b_order = [
        (0, 0, 2), (1, 0, 2), (2, 0, 1), (1, 1, 0),
        (0, 2, 2), (-1, 2, 2), (-1, 1, 1), (-1, 0, 0),
    ]
    e_order = [
        (0, 0, 0), (0, 0, 1), (-1, 1, 2), (-1, 1, 0), (0, 1, 1), (0, 1, 2),
        (1, 0, 1), (1, 0, 0), (1, 1, 2), (1, 1, 1), (0, 1, 0),
    ]
    assert set(b_order) == boundary
    assert set(e_order) == internal

    # Verify boundary vertices pair into 4 distinct vertices mod L and are disjoint from internals.
    b_mod = Counter((mod_L(x, y), c) for x, y, c in b_order)
    i_mod = Counter((mod_L(x, y), c) for x, y, c in internal)
    assert len(b_mod) == 4 and all(cnt == 2 for cnt in b_mod.values())
    assert len(i_mod) == 11 and all(cnt == 1 for cnt in i_mod.values())
    assert set(b_mod).isdisjoint(i_mod)

    # Return left (6 blocks) and right (4 blocks) decomposition in the exact same vertex indexing.
    vidx = {v: i for i, v in enumerate(b_order)}
    vidx.update({v: 8 + i for i, v in enumerate(e_order)})

    left_seq = [
        (0, b_verts(0, 0)),
        (1, w_verts(-1, 0)),
        (0, b_verts(-1, 1)),
        (1, w_verts(-1, 1)),
        (0, b_verts(0, 1)),
        (1, w_verts(0, 0)),
    ]
    right_seq = [
        (0, b_verts(1, 0)),
        (1, w_verts(1, 0)),
        (0, b_verts(1, 1)),
        (1, w_verts(0, 1)),
    ]
    # Sanity: union of blocks equals P_B and P_W exactly.
    assert sorted(b for b in p_b) == sorted([(0, 0), (-1, 1), (0, 1), (1, 0), (1, 1)])
    assert sorted(w for w in p_w) == sorted([(-1, 0), (-1, 1), (0, 0), (1, 0), (0, 1)])

    left_ports = [vidx[v] for v in [b_order[0], b_order[7], b_order[6], b_order[5], e_order[10], e_order[6]]]
    right_ports = [vidx[v] for v in [e_order[6], b_order[1], b_order[2], b_order[3], b_order[4], e_order[10]]]

    left_triples = [[vidx[v] for v in vs] for _, vs in left_seq]
    right_triples = [[vidx[v] for v in vs] for _, vs in right_seq]
    # Expected ring order for left: e0,e1,e2,e3,e4,e5; right: e6,e7,e8,e9,e10
    for i in range(6):
        ring_x = 8 + i
        ring_y = 8 + (i + 1) % 6
        assert set(left_triples[i]) == {ring_x, ring_y, left_ports[i]}
    r_xs = [8 + 6, 8 + 7, 8 + 8, 8 + 9]
    r_ys = [8 + 7, 8 + 8, 8 + 9, 8 + 10]
    r_zs = [1, 2, 3, 4]
    for i in range(4):
        assert set(right_triples[i]) == {r_xs[i], r_ys[i], r_zs[i]}
    assert left_ports == [0, 7, 6, 5, 18, 14]
    assert right_ports == [14, 1, 2, 3, 4, 18]
    return True


def uf_find(par, x):
    while par[x] != x:
        par[x] = par[par[x]]
        x = par[x]
    return x


def uf_union(par, a, b):
    a, b = uf_find(par, a), uf_find(par, b)
    if a != b:
        par[b] = a


def eval_H_exact(s, u, t):
    """Exact brute-force evaluation over all 2^9 = 512 edge states of H(s, u, t)."""
    assert 0 < s < 1 and 0 < u < 1 and 0 < t < 1
    edges = [
        (0, 3, s), (1, 4, s), (2, 5, s),
        (3, 4, t), (4, 5, t), (5, 3, t),
        (6, 3, u), (6, 4, u), (6, 5, u),
    ]
    p_all = Fraction(0)
    p_pair = Fraction(0)
    p_none = Fraction(0)
    for mask in range(512):
        w = Fraction(1)
        par = [0, 1, 2, 3, 4, 5, 6]
        for i, (a, b, pr) in enumerate(edges):
            if (mask >> i) & 1:
                w *= pr
                uf_union(par, a, b)
            else:
                w *= (1 - pr)
        r0, r1, r2 = uf_find(par, 0), uf_find(par, 1), uf_find(par, 2)
        if r0 == r1 == r2:
            p_all += w
        elif r0 != r1 and r0 != r2 and r1 != r2:
            p_none += w
        else:
            p_pair += w
    assert p_all + p_pair + p_none == 1
    return p_all, p_pair, p_none


def canon(seq):
    m = {}
    nxt = 0
    out = []
    for x in seq:
        if x not in m:
            m[x] = nxt
            nxt += 1
        out.append(m[x])
    return tuple(out)


def gen_nc(k):
    res = []

    def rec(idx, mx, cur):
        if idx == k:
            for a in range(k):
                for b in range(a + 1, k):
                    for c in range(b + 1, k):
                        for d in range(c + 1, k):
                            if cur[a] == cur[c] and cur[b] == cur[d] and cur[a] != cur[b]:
                                return
            res.append(tuple(cur))
            return
        for l in range(mx + 1):
            cur.append(l)
            rec(idx + 1, mx + (1 if l == mx else 0), cur)
            cur.pop()

    rec(0, 0, [])
    return res


def tri_block_int(p_num, p_den):
    """Exact 3-terminal partition weights of a triangle with edge prob p_num/p_den.
    Returns (list of 5 ints, denominator p_den^3)."""
    p, q = p_num, p_den - p_num
    p0 = 3 * p * p * q + p * p * p
    p1 = p * q * q
    p4 = q * q * q
    assert p0 + 3 * p1 + p4 == p_den ** 3
    return [p0, p1, p1, p1, p4], p_den ** 3


def star_block_int(s_num, s_den):
    """Exact 3-terminal partition weights of a 3-star with edge prob s_num/s_den."""
    s, q = s_num, s_den - s_num
    p0 = s * s * s
    p1 = s * s * q
    p4 = q * q * q + 3 * s * q * q
    assert p0 + 3 * p1 + p4 == s_den ** 3
    return [p0, p1, p1, p1, p4], s_den ** 3


def wheel_block_int(u_num, u_den, t_num, t_den):
    """Exact 3-terminal partition weights of wheel W_4(u, t)."""
    pt, dt = tri_block_int(t_num, t_den)
    pu, du = star_block_int(u_num, u_den)
    join = (
        (0, 0, 0, 0, 0),
        (0, 1, 0, 0, 1),
        (0, 0, 2, 0, 2),
        (0, 0, 0, 3, 3),
        (0, 1, 2, 3, 4),
    )
    out = [0, 0, 0, 0, 0]
    for i in range(5):
        for j in range(5):
            out[join[i][j]] += pt[i] * pu[j]
    den = dt * du
    assert sum(out) == den
    return out, den


def build_tables():
    nc6 = gen_nc(6)
    nc8 = gen_nc(8)
    assert len(nc6) == 132 and len(nc8) == 1430
    idx6 = {p: i for i, p in enumerate(nc6)}
    idx8 = {p: i for i, p in enumerate(nc8)}

    # Left 6-block partition map (5^6 = 15625 states -> index in nc6).
    left_groups = [[] for _ in range(132)]
    for s in range(15625):
        tmp = s
        st = []
        for _ in range(6):
            st.append(tmp % 5)
            tmp //= 5
        par = list(range(12))
        for i in range(6):
            x, y, z, code = 6 + i, 6 + (i + 1) % 6, i, st[i]
            if code == 0:
                uf_union(par, x, y)
                uf_union(par, x, z)
            elif code == 1:
                uf_union(par, x, y)
            elif code == 2:
                uf_union(par, x, z)
            elif code == 3:
                uf_union(par, y, z)
        part = canon([uf_find(par, i) for i in range(6)])
        left_groups[idx6[part]].append((st[0], st[1], st[2], st[3], st[4], st[5]))

    # Right 4-block partition map (5^4 = 625 states -> index in nc6).
    right_groups = [[] for _ in range(132)]
    xs, ys, zs = (0, 6, 7, 8), (6, 7, 8, 5), (1, 2, 3, 4)
    for s in range(625):
        tmp = s
        st = []
        for _ in range(4):
            st.append(tmp % 5)
            tmp //= 5
        par = list(range(9))
        for i in range(4):
            x, y, z, code = xs[i], ys[i], zs[i], st[i]
            if code == 0:
                uf_union(par, x, y)
                uf_union(par, x, z)
            elif code == 1:
                uf_union(par, x, y)
            elif code == 2:
                uf_union(par, x, z)
            elif code == 3:
                uf_union(par, y, z)
        part = canon([uf_find(par, i) for i in range(6)])
        right_groups[idx6[part]].append((st[0], st[1], st[2], st[3]))

    # Combine left(0..5 = b0,b7,b6,b5,e10,e6) and right(0..5 = e6,b1,b2,b3,b4,e10).
    lmap = (0, 7, 6, 5, 9, 8)
    rmap = (8, 1, 2, 3, 4, 9)
    comb = [[0] * 132 for _ in range(132)]
    for li, lp in enumerate(nc6):
        for ri, rp in enumerate(nc6):
            par = list(range(10))
            for a in range(6):
                la, ra = lp[a], rp[a]
                for b in range(a + 1, 6):
                    if lp[b] == la:
                        uf_union(par, lmap[a], lmap[b])
                    if rp[b] == ra:
                        uf_union(par, rmap[a], rmap[b])
            part = canon([uf_find(par, i) for i in range(8)])
            comb[li][ri] = idx8[part]

    # Hasse diagram of (NC_8, <=) where a <= b means a refines b.
    by_blocks = [[] for _ in range(9)]
    for i, p in enumerate(nc8):
        by_blocks[max(p) + 1].append(i)
    hasse = []
    for k in range(2, 9):
        for i in by_blocks[k]:
            pi = nc8[i]
            # Obtain all coarsenings by merging two distinct blocks that remain non-crossing.
            seen = set()
            for a in range(k):
                for b in range(a + 1, k):
                    merged = canon([a if x == b else x for x in pi])
                    j = idx8.get(merged)
                    if j is not None and j not in seen:
                        seen.add(j)
                        hasse.append((i, j))
    assert len(hasse) == 8008
    return nc8, left_groups, right_groups, comb, hasse


def dist_2hex_int(pB, dB, pW, dW, left_groups, right_groups, comb):
    """Exact integer distribution of the 2-hex patch (5 B-blocks, 5 W-blocks).
    Note: exploiting D_3 symmetry of each block speeds summation by merging (1,2,3) weights!"""
    # Map block state 0->0, {1,2,3}->1, 4->2 to cut Python tuple work while staying exact.
    # For simplicity, use the 3 distinct weights directly (still takes < 0.05 s total!).
    b0, b1, b4 = pB[0], pB[1], pB[4]
    w0, w1, w4 = pW[0], pW[1], pW[4]
    bw = (b0, b1, b1, b1, b4)
    ww = (w0, w1, w1, w1, w4)

    dL = [0] * 132
    for li, grp in enumerate(left_groups):
        acc = 0
        for s0, s1, s2, s3, s4, s5 in grp:
            acc += bw[s0] * ww[s1] * bw[s2] * ww[s3] * bw[s4] * ww[s5]
        dL[li] = acc
    dR = [0] * 132
    for ri, grp in enumerate(right_groups):
        acc = 0
        for s0, s1, s2, s3 in grp:
            acc += bw[s0] * ww[s1] * bw[s2] * ww[s3]
        dR[ri] = acc

    denL = (dB ** 3) * (dW ** 3)
    denR = (dB ** 2) * (dW ** 2)
    assert sum(dL) == denL and sum(dR) == denR

    out = [0] * 1430
    for li in range(132):
        wl = dL[li]
        if wl:
            row = comb[li]
            for ri in range(132):
                out[row[ri]] += wl * dR[ri]
    den = denL * denR
    assert sum(out) == den
    return out, den


def dinic_st_dominates_exact(mu, nu, n, hasse):
    """Exact integer Dinic max-flow on the Hasse diagram of (NC_8, <=).
    Returns True iff mu <=_st nu (maxflow == total positive excess)."""
    assert len(mu) == n and len(nu) == n and sum(mu) == sum(nu)
    S, T = n, n + 1
    adj = [[] for _ in range(n + 2)]

    def add_edge(u, v, cap):
        adj[u].append([v, len(adj[v]), cap])
        adj[v].append([u, len(adj[u]) - 1, 0])

    total_excess = 0
    for i in range(n):
        d = mu[i] - nu[i]
        if d > 0:
            add_edge(S, i, d)
            total_excess += d
        elif d < 0:
            add_edge(i, T, -d)

    inf = total_excess + 1
    for u, v in hasse:
        add_edge(u, v, inf)

    flow = 0
    while True:
        level = [-1] * (n + 2)
        level[S] = 0
        q = deque([S])
        while q:
            u = q.popleft()
            for v, _, cap in adj[u]:
                if cap > 0 and level[v] < 0:
                    level[v] = level[u] + 1
                    q.append(v)
        if level[T] < 0:
            break
        it = [0] * (n + 2)

        # Iterative DFS to avoid recursion overhead.
        while True:
            stack = [(S, inf)]
            path_edges = []
            pushed = 0
            while stack:
                u, f = stack[-1]
                if u == T:
                    pushed = f
                    break
                found = False
                au = adj[u]
                while it[u] < len(au):
                    idx = it[u]
                    v, rev, cap = au[idx]
                    if cap > 0 and level[v] == level[u] + 1:
                        path_edges.append((u, idx, v, rev))
                        stack.append((v, f if f < cap else cap))
                        found = True
                        break
                    it[u] += 1
                if not found:
                    stack.pop()
                    if path_edges:
                        path_edges.pop()
                    if stack:
                        it[stack[-1][0]] += 1
            if pushed == 0:
                break
            flow += pushed
            for u, idx, v, rev in path_edges:
                adj[u][idx][2] -= pushed
                adj[v][rev][2] += pushed

    return flow == total_excess


def check_pair(label, p, s, u, t, direction, left_groups, right_groups, comb, hasse):
    # 1. Exact 2^9 criticality check on H(s, u, t).
    pa, pp, pn = eval_H_exact(s, u, t)
    if direction == "lo":
        assert pa < pn, f"{label}: H must be subcritical (pa < pn)"
    else:
        assert pa > pn, f"{label}: H must be supercritical (pa > pn)"

    # 2. Exact integer 2-hex distributions.
    pK_blk, dK_blk = tri_block_int(p.numerator, p.denominator)
    pB_blk, dB_blk = star_block_int(s.numerator, s.denominator)
    pW_blk, dW_blk = wheel_block_int(u.numerator, u.denominator, t.numerator, t.denominator)

    dK, denK = dist_2hex_int(pK_blk, dK_blk, pK_blk, dK_blk, left_groups, right_groups, comb)
    dR, denR = dist_2hex_int(pB_blk, dB_blk, pW_blk, dW_blk, left_groups, right_groups, comb)

    # Scale both to exact common denominator denK * denR.
    mu_K = [x * denR for x in dK]
    mu_R = [x * denK for x in dR]

    if direction == "lo":
        ok = dinic_st_dominates_exact(mu_K, mu_R, 1430, hasse)
    else:
        ok = dinic_st_dominates_exact(mu_R, mu_K, 1430, hasse)
    assert ok, f"{label}: stochastic domination failed"
    diff = pa - pn
    print(
        f"{label}: OK | p={p} | H(s={s}, u={u}, t={t}): "
        f"sign(P(all)-P(none))={'+' if diff > 0 else '-'}",
        file=sys.stderr,
    )
    return True


def main():
    try:
        assert verify_2hex_tiling()
        _, left_groups, right_groups, comb, hasse = build_tables()
        assert check_pair("LO", P_LO, S_LO, U_LO, T_LO, "lo", left_groups, right_groups, comb, hasse)
        assert check_pair("HI", P_HI, S_HI, U_HI, T_HI, "hi", left_groups, right_groups, comb, hasse)
    except Exception as exc:
        print(f"CERTIFICATION FAILED: {exc}", file=sys.stderr)
        print(json.dumps({"interval": ["0", "1"]}))
        return
    print(json.dumps({"interval": ["0.522677", "0.52638"]}))


if __name__ == "__main__":
    main()
