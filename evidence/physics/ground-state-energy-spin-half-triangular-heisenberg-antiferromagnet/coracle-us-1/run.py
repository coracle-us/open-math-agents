#!/usr/bin/env python3
"""Exact integer/rational cluster-RDM dual (SOS) certificate for the ground-state
energy per site of the spin-1/2 Heisenberg antiferromagnet on the triangular lattice:

    -0.5967 <= e_0 <= -3/8.

Strictly beats the baseline lower bound -0.60 by +0.0033 (and the 21-site triangle
Anderson bound -0.64135 by +0.04465; Majumdar-Shastry 1976: -0.687).

Proof outline:
1. Take the 13-site D_6-symmetric "Star of David" cluster C subset Z^2 in axial
   triangular coordinates (e_1=(1,0), e_2=(0,1), metric x^2+xy+y^2; nearest-neighbor
   displacements +-(1,0), +-(0,1), +-(1,-1)).
   On every periodic L x L triangular torus Lambda_L (L >= 5), C embeds injectively
   and the full 12-element dihedral group D_6 (rot60(x,y)=(-y,x+y), ref(x,y)=(y,x))
   preserves L Z^2 and acts as exact graph automorphisms of Lambda_L.
2. Construct the explicit D_6- and SU(2)-invariant Hermitian operator
       H_tilde = 3 * A_NN + sum_m (c_m / W_DEN) * (A_{m,1} - A_{m,0}),
   where A_NN averages S_i.S_j over all 24 NN bonds in C, and each (A_{m,1}, A_{m,0})
   averages a 2-body operator S_i.S_j or commuting 4-body operator (S_i.S_j)(S_k.S_l)
   (with i,j,k,l distinct) over two Aut(C)-orbits verified to lie in the exact same
   D_6 x Z^2 orbit. Because conjugate elements have equal stabilizer size in D_6 x Lambda_L,
       sum_{t in Lambda_L} sum_{g in D_6} (A_{m,1} - A_{m,0})_{t,g} = 0
   identically for every L >= 5, and
       (1/12) sum_{t in Lambda_L} sum_{g in D_6} H_tilde_{t,g} = H_L.
   Hence H_tilde - a * I >= 0 implies E_0(L) / L^2 >= a for all L >= 5, so e_0 >= a.
3. By SU(2) invariance on 13 spin-1/2 sites (every irrep has half-integer spin S >= 1/2),
   H_tilde - a * I >= 0 on (C^2)^{otimes 13} iff it holds on the S_tot^z = -1/2 sector
   (dim C(13,6) = 1716).
4. Project S_tot^z = -1/2 onto the 6 exact D_6 / C_6 symmetry blocks
       k0+ (166), k0- (126), k1 (282, pairs with k5), k2 (288, pairs with k4),
       k3+ (142), k3- (142)  [166 + 126 + 2*282 + 2*288 + 142 + 142 = 1716]
   using exact integer vectors V_k (entries in {-2,-1,0,1,2} over Z for k=0,3, and
   exact Gaussian-Eisenstein vectors c + i*sqrt(3)*d in Z[i*sqrt(3)] for k=1,2).
   With Q_TOT = 1920000, every entry of M_k = Q_TOT * V_k^H (H_tilde - a * I) V_k is
   EXACTLY M_re + i*sqrt(3)*M_im with exact integers M_re, M_im.
5. For each block, compute an untrusted approximate Cholesky factor L of M_k - delta*I
   via numpy.linalg.cholesky, round L to exact integers L_int = L_r + i*L_i scaled by
   K = 2^22, compute the exact integer residual
       R_re = K^2 * M_re - (L_r L_r^T + L_i L_i^T),
       B_im = L_i L_r^T - L_r L_i^T,
   using overflow-free multi-limb exact integer matrix multiplication, and bound
   sqrt(3) strictly via exact integers 17320508/10^7 < sqrt(3) < 17320509/10^7
   (verified by squaring). Verify Gershgorin strict diagonal dominance of R on every row.
   Since L_int L_int^H >= 0 identically and R >= 0 by Gershgorin, M_k >= 0 holds rigorously.
6. Upper bound -3/8 comes from the classical 120-degree coplanar product state:
   each NN bond has <S_i.S_j> = (1/4) cos(120 deg) = -1/8, and there are 3 bonds per site
   (verified explicitly in exact Fraction arithmetic on the 3-sublattice coloring).

Only Python standard library (`fractions`, `json`, `sys`) and `numpy` are imported.
All certificate verifications are exact integer / Fraction arithmetic; floating-point
is used solely to generate the untrusted candidate Cholesky factor L.
"""

from fractions import Fraction
import json
import sys
import numpy as np

TRIVIAL_INTERVAL = ["-3/4", "-3/8"]
CLAIMED_LO = "-0.5967"
CLAIMED_HI = "-3/8"
A_LO = Fraction(-5967, 10000)

# 13-site D_6-symmetric "Star of David" in axial triangular coordinates (e1=(1,0), e2=(0,1)).
SITES = (
    (0, 0),
    (1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1),
    (1, 1), (-1, 2), (-2, 1), (-1, -1), (1, -2), (2, -1),
)
N = 13

# Certified zero-sum terms: (kind, rep_base, rep_target, numerator) with denominator W_DEN = 1000.
W_DEN = 1000
TERMS = (
    ("2b", (1, 4), (1, 8), -175),
    ("2b", (0, 7), (1, 3), 323),
    ("2b", (0, 7), (7, 8), 54),
    ("2b", (0, 1), (1, 2), -55),
    ("2b", (0, 1), (1, 7), -1303),
    ("4b", ((0, 1), (2, 4)), ((0, 7), (1, 6)), -123),
    ("4b", ((0, 1), (2, 4)), ((1, 2), (7, 8)), 274),
    ("4b", ((0, 1), (2, 4)), ((1, 3), (2, 7)), -247),
    ("4b", ((0, 1), (2, 8)), ((0, 1), (3, 4)), 147),
    ("4b", ((0, 1), (2, 8)), ((1, 2), (3, 8)), -18),
    ("4b", ((0, 1), (2, 8)), ((1, 7), (2, 8)), -88),
    ("4b", ((0, 1), (4, 9)), ((1, 2), (3, 9)), 17),
    ("4b", ((1, 2), (8, 9)), ((1, 3), (4, 10)), -36),
    ("4b", ((0, 7), (3, 9)), ((1, 7), (11, 12)), -64),
    ("4b", ((0, 1), (8, 9)), ((1, 3), (5, 10)), 13),
    ("4b", ((0, 1), (2, 3)), ((0, 1), (2, 7)), -121),
    ("4b", ((0, 1), (3, 8)), ((1, 2), (3, 4)), -198),
    ("4b", ((0, 1), (7, 8)), ((0, 7), (3, 8)), 356),
    ("4b", ((0, 1), (7, 8)), ((1, 2), (3, 5)), -194),
    ("4b", ((0, 7), (3, 4)), ((1, 3), (4, 9)), -52),
    ("4b", ((1, 2), (4, 5)), ((1, 7), (3, 8)), -45),
    ("4b", ((0, 7), (3, 5)), ((1, 3), (7, 12)), 65),
    ("4b", ((0, 1), (3, 5)), ((0, 1), (7, 12)), 79),
    ("4b", ((0, 1), (3, 5)), ((0, 7), (1, 12)), -110),
    ("4b", ((1, 3), (4, 6)), ((1, 3), (7, 8)), 142),
    ("4b", ((0, 1), (2, 6)), ((0, 7), (1, 2)), -155),
    ("4b", ((0, 7), (1, 3)), ((1, 3), (2, 4)), 174),
)

# Exact rational bounds for sqrt(3): S_LO/S_DEN < sqrt(3) < S_HI/S_DEN.
S_DEN = 10_000_000
S_LO = 17_320_508
S_HI = 17_320_509

# LCM clearing all denominators of 4^k * |orbit| * W_DEN and A_LO = -5967/10000:
#   4b has 16, orbit sizes divide 12, W_DEN = 1000, A_LO denom = 10000 => 16 * 12 * 10000 = 1920000.
Q_TOT = 1_920_000

# 2 * exp(i * pi * j / 3) = C6_RE[j] + i * sqrt(3) * C6_IM[j].
C6_RE = (2, 1, -1, -2, -1, 1)
C6_IM = (0, 1, 1, 0, -1, -1)


def apply_d6(v, gid):
    x, y = v
    if gid >= 6:
        x, y = y, x
        gid -= 6
    for _ in range(gid):
        x, y = -y, x + y
    return (x, y)


def d2(u, v):
    dx, dy = u[0] - v[0], u[1] - v[1]
    return dx * dx + dx * dy + dy * dy


def canon_pair_d6(u, v):
    dx, dy = v[0] - u[0], v[1] - u[1]
    best = None
    for g in range(12):
        a = apply_d6((dx, dy), g)
        b = (-a[0], -a[1])
        c = a if a < b else b
        if best is None or c < best:
            best = c
    return best


def canon_4_d6(p1, p2):
    a, b = SITES[p1[0]], SITES[p1[1]]
    c, e = SITES[p2[0]], SITES[p2[1]]
    best = None
    for g in range(12):
        ga, gb, gc, ge = apply_d6(a, g), apply_d6(b, g), apply_d6(c, g), apply_d6(e, g)
        mv = min(ga, gb, gc, ge)
        q1 = tuple(sorted(((ga[0] - mv[0], ga[1] - mv[1]), (gb[0] - mv[0], gb[1] - mv[1]))))
        q2 = tuple(sorted(((gc[0] - mv[0], gc[1] - mv[1]), (ge[0] - mv[0], ge[1] - mv[1]))))
        sh = (q1, q2) if q1 <= q2 else (q2, q1)
        if best is None or sh < best:
            best = sh
    return best


def aut_orbit_2b(p, aut):
    return tuple(sorted({
        (min(perm[p[0]], perm[p[1]]), max(perm[p[0]], perm[p[1]]))
        for perm in aut
    }))


def aut_orbit_4b(q, aut):
    (a, b), (c, e) = q
    out = set()
    for perm in aut:
        q1 = (min(perm[a], perm[b]), max(perm[a], perm[b]))
        q2 = (min(perm[c], perm[e]), max(perm[c], perm[e]))
        out.add((q1, q2) if q1 <= q2 else (q2, q1))
    return tuple(sorted(out))


def verify_geometry_and_zero_sum():
    """Verify cluster geometry, D_6 closure, zero-sum identities, sqrt(3) bounds, and -3/8."""
    assert len(SITES) == N and len(set(SITES)) == N
    sidx = {v: i for i, v in enumerate(SITES)}

    # Check sqrt(3) exact bounds.
    assert S_LO * S_LO < 3 * S_DEN * S_DEN < S_HI * S_HI

    # Check max coordinate span < 5 (so C embeds injectively into every L x L torus with L >= 5).
    xs = [v[0] for v in SITES]
    ys = [v[1] for v in SITES]
    assert max(xs) - min(xs) <= 4 and max(ys) - min(ys) <= 4

    # Check D_6 group preserves metric and cluster C.
    aut = []
    for g in range(12):
        perm = tuple(sidx[apply_d6(v, g)] for v in SITES)
        for i in range(N):
            for j in range(i + 1, N):
                assert d2(SITES[i], SITES[j]) == d2(SITES[perm[i]], SITES[perm[j]])
        aut.append(perm)
    assert len(set(aut)) == 12

    # Verify r^6 = id, s^2 = id, s r s = r^-1.
    r, s = aut[1], aut[6]
    def comp(p, q):
        return tuple(p[q[i]] for i in range(N))
    ident = tuple(range(N))
    cur = ident
    for step in range(1, 7):
        cur = comp(r, cur)
        if step < 6:
            assert cur != ident
    assert cur == ident
    assert comp(s, s) == ident
    assert comp(comp(s, r), s) == comp(comp(comp(comp(r, r), r), r), r)

    # Verify NN bonds and classical 120-deg product state upper bound -3/8.
    nn_pairs = tuple(
        (i, j) for i in range(N) for j in range(i + 1, N) if d2(SITES[i], SITES[j]) == 1
    )
    assert len(nn_pairs) == 24
    # 3-sublattice coloring c(x,y) = (x - y) mod 3: every NN edge connects distinct colors.
    for dx, dy in ((1, 0), (0, 1), (1, -1), (-1, 0), (0, -1), (-1, 1)):
        assert d2((0, 0), (dx, dy)) == 1
        assert (dx - dy) % 3 != 0
    # Each of the 3 NN bonds per site gives (1/4) * cos(120 deg) = -1/8 => e_0 <= 3 * (-1/8) = -3/8.
    assert Fraction(3, 1) * Fraction(-1, 8) == Fraction(CLAIMED_HI)

    # Verify every term's base and target orbits are valid and share the same D_6 x Z^2 orbit.
    # Also assemble exact scaled weights for each operator: w_scaled = Q_TOT * real_weight / (4^k * |orbit|).
    op_2b = {}  # pair -> exact int multiplier on (4 S_i.S_j)
    op_4b = {}  # ((a,b),(c,e)) -> exact int multiplier on (4 S_a.S_b)(4 S_c.S_e)

    nn_sum = Fraction(0)
    assert Q_TOT % (4 * len(nn_pairs)) == 0
    nn_unit = (3 * Q_TOT) // (4 * len(nn_pairs))
    for p in nn_pairs:
        op_2b[p] = op_2b.get(p, 0) + nn_unit
        nn_sum += Fraction(3, len(nn_pairs))
    assert nn_sum == Fraction(3, 1)

    for kind, b_rep, t_rep, num in TERMS:
        assert isinstance(num, int)
        if kind == "2b":
            p0, p1 = tuple(sorted(b_rep)), tuple(sorted(t_rep))
            assert p0[0] != p0[1] and p1[0] != p1[1]
            assert canon_pair_d6(SITES[p0[0]], SITES[p0[1]]) == canon_pair_d6(SITES[p1[0]], SITES[p1[1]])
            o0 = aut_orbit_2b(p0, aut)
            o1 = aut_orbit_2b(p1, aut)
            assert o0 != o1
            assert (Q_TOT * num) % (4 * W_DEN * len(o0)) == 0
            assert (Q_TOT * num) % (4 * W_DEN * len(o1)) == 0
            u0 = (Q_TOT * num) // (4 * W_DEN * len(o0))
            u1 = (Q_TOT * num) // (4 * W_DEN * len(o1))
            for p in o0:
                op_2b[p] = op_2b.get(p, 0) - u0
            for p in o1:
                op_2b[p] = op_2b.get(p, 0) + u1
        elif kind == "4b":
            q0 = tuple(sorted((tuple(sorted(b_rep[0])), tuple(sorted(b_rep[1])))))
            q1 = tuple(sorted((tuple(sorted(t_rep[0])), tuple(sorted(t_rep[1])))))
            assert len({q0[0][0], q0[0][1], q0[1][0], q0[1][1]}) == 4
            assert len({q1[0][0], q1[0][1], q1[1][0], q1[1][1]}) == 4
            assert canon_4_d6(q0[0], q0[1]) == canon_4_d6(q1[0], q1[1])
            o0 = aut_orbit_4b(q0, aut)
            o1 = aut_orbit_4b(q1, aut)
            assert o0 != o1
            assert (Q_TOT * num) % (16 * W_DEN * len(o0)) == 0
            assert (Q_TOT * num) % (16 * W_DEN * len(o1)) == 0
            u0 = (Q_TOT * num) // (16 * W_DEN * len(o0))
            u1 = (Q_TOT * num) // (16 * W_DEN * len(o1))
            for q in o0:
                op_4b[q] = op_4b.get(q, 0) - u0
            for q in o1:
                op_4b[q] = op_4b.get(q, 0) + u1
        else:
            raise ValueError(f"unknown term kind {kind}")

    # Independent re-check: sum of weights in every D_6 x Z^2 orbit equals 3 for NN and 0 otherwise!
    check_2b = {}
    for p, mult in op_2b.items():
        key = canon_pair_d6(SITES[p[0]], SITES[p[1]])
        check_2b[key] = check_2b.get(key, 0) + mult
    nn_key = canon_pair_d6((0, 0), (1, 0))
    for key, s_val in check_2b.items():
        expected = (3 * Q_TOT) // 4 if key == nn_key else 0
        assert s_val == expected, f"2b orbit {key}: got {s_val}, expected {expected}"

    check_4b = {}
    for q, mult in op_4b.items():
        key = canon_4_d6(q[0], q[1])
        check_4b[key] = check_4b.get(key, 0) + mult
    for key, s_val in check_4b.items():
        assert s_val == 0, f"4b orbit {key}: got {s_val}, expected 0"

    # Drop exact zeros.
    op_2b = {p: m for p, m in op_2b.items() if m != 0}
    op_4b = {q: m for q, m in op_4b.items() if m != 0}
    return aut, op_2b, op_4b


def build_exact_d6_basis(aut):
    """Build exact integer basis vectors V_k for the 6 D_6 / C_6 symmetry blocks on S_z = -1/2."""
    sz_basis = [m for m in range(1 << N) if m.bit_count() == 6]
    assert len(sz_basis) == 1716
    idx_of = {m: i for i, m in enumerate(sz_basis)}

    def pmap(perm):
        out = [0] * 1716
        for a, m in enumerate(sz_basis):
            nm = 0
            for i in range(N):
                if (m >> i) & 1:
                    nm |= 1 << perm[i]
            out[a] = idx_of[nm]
        return out

    rp = pmap(aut[1])
    sp = pmap(aut[6])

    # Decompose into C_6 orbits.
    visited = [False] * 1716
    orbits = []
    orb_of = [-1] * 1716
    for a in range(1716):
        if not visited[a]:
            oid = len(orbits)
            orb = []
            cur = a
            while not visited[cur]:
                visited[cur] = True
                orb_of[cur] = oid
                orb.append(cur)
                cur = rp[cur]
            orbits.append(orb)

    # Map each orbit to its reflected orbit.
    ref_orb = [orb_of[sp[orb[0]]] for orb in orbits]

    # Build sparse exact integer column lists: each col is list of (row_idx, re_int, im_sqrt3_int).
    blocks = []  # (name, is_complex, cols)

    # Real sectors k = 0 (r = +1) and k = 3 (r = -1), split into sigma = +1 and -1.
    for k in (0, 3):
        plus_cols, minus_cols = [], []
        done = set()
        for oid, orb in enumerate(orbits):
            if oid in done:
                continue
            L = len(orb)
            if k == 3 and L % 2 != 0:
                continue
            # Vector v on orbit oid: v[orb[j]] = 1 (k=0) or (-1)^j (k=3).
            v = {}
            for j, a in enumerate(orb):
                v[a] = 1 if (k == 0 or j % 2 == 0) else -1
            # Compute s(v): (sv)[sp[a]] = v[a].
            sv = {sp[a]: val for a, val in v.items()}
            roid = ref_orb[oid]
            done.add(oid)
            done.add(roid)
            if roid == oid:
                if sv == v:
                    plus_cols.append([(a, val, 0) for a, val in v.items()])
                elif all(sv[a] == -val for a, val in v.items()):
                    minus_cols.append([(a, val, 0) for a, val in v.items()])
                else:
                    raise ValueError("self-reflected orbit not an eigenvector of sigma")
            else:
                vp = [(a, v[a], 0) for a in v] + [(a, sv[a], 0) for a in sv]
                vm = [(a, v[a], 0) for a in v] + [(a, -sv[a], 0) for a in sv]
                plus_cols.append(vp)
                minus_cols.append(vm)
        # Verify exact r and sigma eigenvalues on every column.
        want_r = 1 if k == 0 else -1
        for sign, cols in ((1, plus_cols), (-1, minus_cols)):
            for col in cols:
                cmap = {a: val for a, val, _ in col}
                for a, val in cmap.items():
                    assert cmap.get(rp[a], 0) == want_r * val
                    assert cmap.get(sp[a], 0) == sign * val
            blocks.append((f"k{k}{'+' if sign == 1 else '-'}", False, cols))

    # Complex sectors k = 1 (r = omega^-1) and k = 2 (r = omega^-2).
    # Note: v[orb[j]] = 2 * omega^{k*j} = C6_RE[(k*j)%6] + i*sqrt(3)*C6_IM[(k*j)%6].
    for k in (1, 2):
        cols = []
        for orb in orbits:
            L = len(orb)
            if (k * L) % 6 != 0:
                continue
            col = []
            for j, a in enumerate(orb):
                idx = (k * j) % 6
                col.append((a, C6_RE[idx], C6_IM[idx]))
            # Verify r(v) = omega^-k * v in Z[i*sqrt(3)], i.e., v[rp[a]] = omega^k * v[a].
            # 2 * omega^k = C6_RE[k] + i*sqrt(3)*C6_IM[k].
            wr, wi = C6_RE[k], C6_IM[k]
            cmap = {a: (re, im) for a, re, im in col}
            for a, re, im in col:
                nre, nim = cmap[rp[a]]
                # Check 2*(nre + i*sqrt3*nim) == (wr + i*sqrt3*wi)*(re + i*sqrt3*im)
                assert 2 * nre == wr * re - 3 * wi * im
                assert 2 * nim == wr * im + wi * re
            cols.append(col)
        blocks.append((f"k{k}", True, cols))

    total = sum(len(c) * (2 if is_c else 1) for _, is_c, c in blocks)
    assert total == 1716, f"total dim {total} != 1716"
    # Verify exact block sizes match expected D_6 decomposition.
    assert [(nm, len(c)) for nm, _, c in blocks] == [
        ("k0+", 166), ("k0-", 126), ("k3+", 142), ("k3-", 142), ("k1", 282), ("k2", 288)
    ]
    return sz_basis, idx_of, blocks


def build_exact_sparse_H_minus_a(sz_basis, idx_of, op_2b, op_4b):
    """Return exact integer sparse representation of Q_TOT * (H_tilde - A_LO * I) on S_z = -1/2."""
    d = len(sz_basis)
    assert (Q_TOT * (-A_LO.numerator)) % A_LO.denominator == 0
    shift = (Q_TOT * (-A_LO.numerator)) // A_LO.denominator

    # Represent H as list of dicts: rows[a][b] = exact int.
    # First build list of sparse actions for each pair (i, j): diag in {-1, +1}, flip = +2.
    pair_diag = {}
    pair_flip = {}
    needed_pairs = set(op_2b.keys())
    for (p1, p2) in op_4b.keys():
        needed_pairs.add(p1)
        needed_pairs.add(p2)
    for (i, j) in needed_pairs:
        dg = [0] * d
        fl = [None] * d
        bit_i = 1 << i
        bit_j = 1 << j
        tog = bit_i ^ bit_j
        for a, m in enumerate(sz_basis):
            if bool(m & bit_i) == bool(m & bit_j):
                dg[a] = 1
            else:
                dg[a] = -1
                fl[a] = idx_of[m ^ tog]
        pair_diag[(i, j)] = dg
        pair_flip[(i, j)] = fl

    rows = [{} for _ in range(d)]
    for a in range(d):
        rows[a][a] = shift

    for p, mult in op_2b.items():
        dg = pair_diag[p]
        fl = pair_flip[p]
        for a in range(d):
            ra = rows[a]
            ra[a] = ra.get(a, 0) + mult * dg[a]
            b = fl[a]
            if b is not None:
                ra[b] = ra.get(b, 0) + 2 * mult

    for (p1, p2), mult in op_4b.items():
        d1, f1 = pair_diag[p1], pair_flip[p1]
        d2, f2 = pair_diag[p2], pair_flip[p2]
        for a in range(d):
            ra = rows[a]
            # (4 S_{p1}) (4 S_{p2}) |a>
            ra[a] = ra.get(a, 0) + mult * d1[a] * d2[a]
            b1 = f1[a]
            b2 = f2[a]
            if b1 is not None:
                ra[b1] = ra.get(b1, 0) + 2 * mult * d2[a]
            if b2 is not None:
                ra[b2] = ra.get(b2, 0) + 2 * mult * d1[a]
            if b1 is not None and b2 is not None:
                # flip both p1 and p2 (disjoint!)
                b12 = f1[b2]
                ra[b12] = ra.get(b12, 0) + 4 * mult

    # Verify exact symmetry H[a][b] == H[b][a] and prune zeros.
    clean = []
    for a in range(d):
        ra = {b: v for b, v in rows[a].items() if v != 0}
        clean.append(ra)
    for a in range(d):
        for b, v in clean[a].items():
            assert clean[b].get(a, 0) == v, f"non-symmetric at ({a},{b})"
    return clean


def project_block_exact(H_rows, cols, is_complex):
    """Compute exact integer M_re, M_im such that V^H * H * V = M_re + i*sqrt(3)*M_im."""
    b = len(cols)
    d = len(H_rows)
    # Build row -> list of (col_idx, re, im) for fast sparse V^H (H V).
    row_to_cols = [[] for _ in range(d)]
    for c_idx, col in enumerate(cols):
        for a, re, im in col:
            row_to_cols[a].append((c_idx, re, im))

    M_re_py = [[0] * b for _ in range(b)]
    M_im_py = [[0] * b for _ in range(b)] if is_complex else None

    for j, col_j in enumerate(cols):
        # Compute w = H @ col_j (exact integer dict)
        w_re = {}
        w_im = {} if is_complex else None
        for r, re, im in col_j:
            for a, hv in H_rows[r].items():
                w_re[a] = w_re.get(a, 0) + hv * re
                if is_complex and im != 0:
                    w_im[a] = w_im.get(a, 0) + hv * im
        # Dot with every overlapping col_i: (cre - i*sqrt3*cim)*(wre + i*sqrt3*wim)
        for a, wre in w_re.items():
            if wre == 0:
                continue
            for i, cre, cim in row_to_cols[a]:
                M_re_py[i][j] += cre * wre
                if is_complex and cim != 0:
                    M_im_py[i][j] -= cim * wre
        if is_complex:
            for a, wim in w_im.items():
                if wim == 0:
                    continue
                for i, cre, cim in row_to_cols[a]:
                    if cim != 0:
                        M_re_py[i][j] += 3 * cim * wim
                    if cre != 0:
                        M_im_py[i][j] += cre * wim

    # Verify exact Hermiticity and explicit int64 bound before converting.
    max_abs = 0
    for i in range(b):
        for j in range(b):
            vr = M_re_py[i][j]
            assert vr == M_re_py[j][i], "M_re not symmetric"
            if abs(vr) > max_abs:
                max_abs = abs(vr)
            if is_complex:
                vi = M_im_py[i][j]
                assert vi == -M_im_py[j][i], "M_im not skew-symmetric"
                if i == j:
                    assert vi == 0, "M_im diagonal nonzero"
                if abs(vi) > max_abs:
                    max_abs = abs(vi)
    assert max_abs < (1 << 58), f"projected matrix entry too large for int64: {max_abs}"
    M_re = np.array(M_re_py, dtype=np.int64)
    M_im = np.array(M_im_py, dtype=np.int64) if is_complex else None
    return M_re, M_im


def exact_int_matmul_3limb(A, B):
    """Exact arbitrary-precision integer matrix product A @ B via 3-limb base-2^16 split.
    Safe with massive headroom for |A[i,k]|, |B[k,j]| < 2^46 and inner dim <= 512.
    Returns numpy object array of exact Python ints (or tuple if we want, object array is instant!).
    """
    assert A.dtype == np.int64 and B.dtype == np.int64
    n, k = A.shape
    k2, m = B.shape
    assert k == k2
    max_a = int(np.max(np.abs(A)))
    max_b = int(np.max(np.abs(B)))
    assert max_a < (1 << 46) and max_b < (1 << 46), f"limb overflow risk: {max_a}, {max_b}"
    assert k <= 512

    BASE = 1 << 16
    MASK = BASE - 1
    def split(X):
        sign = np.where(X < 0, -1, 1)
        ax = np.abs(X)
        l0 = sign * (ax & MASK)
        l1 = sign * ((ax >> 16) & MASK)
        l2 = sign * (ax >> 32)
        return l0, l1, l2

    a0, a1, a2 = split(A)
    b0, b1, b2 = split(B)
    # Each product is <= k * (2^16)^2 = k * 2^32 <= 2^41 << 2^62 (exact in int64!).
    p0 = a0 @ b0
    p1 = a0 @ b1 + a1 @ b0
    p2 = a0 @ b2 + a1 @ b1 + a2 @ b0
    p3 = a1 @ b2 + a2 @ b1
    p4 = a2 @ b2

    out = np.empty((n, m), dtype=object)
    b16 = 1 << 16
    b32 = 1 << 32
    b48 = 1 << 48
    b64 = 1 << 64
    for i in range(n):
        row = out[i]
        for j in range(m):
            row[j] = (
                int(p0[i, j])
                + int(p1[i, j]) * b16
                + int(p2[i, j]) * b32
                + int(p3[i, j]) * b48
                + int(p4[i, j]) * b64
            )
    return out


def certify_block_psd(name, M_re, M_im, is_complex):
    """Prove M_re + i*sqrt(3)*M_im >= 0 via rounded Cholesky L_int and exact integer Gershgorin."""
    b = M_re.shape[0]
    sqrt3_f = 3.0 ** 0.5
    if is_complex:
        A_f = M_re.astype(np.float64) + 1j * sqrt3_f * M_im.astype(np.float64)
        # Small shift to absorb rounding of L_int into Gershgorin diagonal margin.
        diag_min = float(np.min(np.diag(M_re)))
        shift_f = max(1e-6 * diag_min, 1.0)
        L_f = np.linalg.cholesky(A_f - shift_f * np.eye(b))
    else:
        A_f = M_re.astype(np.float64)
        diag_min = float(np.min(np.diag(M_re)))
        shift_f = max(1e-6 * diag_min, 1.0)
        L_f = np.linalg.cholesky(A_f - shift_f * np.eye(b))

    K_BITS = 22
    K = 1 << K_BITS
    K2 = K * K

    if not is_complex:
        Lr = np.rint(L_f * K).astype(np.int64)
        LLT = exact_int_matmul_3limb(Lr, Lr.T)
        min_slack = None
        for i in range(b):
            diag_r = K2 * int(M_re[i, i]) - LLT[i, i]
            off_sum = 0
            for j in range(b):
                if j != i:
                    off_sum += abs(K2 * int(M_re[i, j]) - LLT[i, j])
            slack = diag_r - off_sum
            if min_slack is None or slack < min_slack:
                min_slack = slack
            assert slack >= 0, f"block {name} row {i} failed Gershgorin: slack={slack}"
        return min_slack
    else:
        Lr = np.rint(L_f.real * K).astype(np.int64)
        Li = np.rint(L_f.imag * K).astype(np.int64)
        # (Lr + i Li)(Lr^T - i Li^T) = (Lr Lr^T + Li Li^T) + i (Li Lr^T - Lr Li^T).
        LrLrT = exact_int_matmul_3limb(Lr, Lr.T)
        LiLiT = exact_int_matmul_3limb(Li, Li.T)
        LiLrT = exact_int_matmul_3limb(Li, Lr.T)
        LrLiT = exact_int_matmul_3limb(Lr, Li.T)
        min_slack = None
        for i in range(b):
            diag_r = (K2 * int(M_re[i, i]) - (LrLrT[i, i] + LiLiT[i, i])) * S_DEN
            # Verify diagonal of imaginary part is identically zero.
            assert LiLrT[i, i] - LrLiT[i, i] == 0
            off_sum = 0
            for j in range(b):
                if j != i:
                    rr = abs(K2 * int(M_re[i, j]) - (LrLrT[i, j] + LiLiT[i, j])) * S_DEN
                    bim = LiLrT[i, j] - LrLiT[i, j]
                    mim = int(M_im[i, j])
                    im_lo = abs(K2 * S_LO * mim - S_DEN * bim)
                    im_hi = abs(K2 * S_HI * mim - S_DEN * bim)
                    off_sum += rr + (im_lo if im_lo >= im_hi else im_hi)
            slack = diag_r - off_sum
            if min_slack is None or slack < min_slack:
                min_slack = slack
            assert slack >= 0, f"block {name} row {i} failed Gershgorin: slack={slack}"
        return min_slack


def main():
    lo = Fraction(CLAIMED_LO)
    hi = Fraction(CLAIMED_HI)
    assert lo == A_LO and Fraction(-3, 4) <= lo < hi <= Fraction(-3, 8)

    aut, op_2b, op_4b = verify_geometry_and_zero_sum()
    sz_basis, idx_of, blocks = build_exact_d6_basis(aut)
    H_rows = build_exact_sparse_H_minus_a(sz_basis, idx_of, op_2b, op_4b)

    slacks = []
    for name, is_complex, cols in blocks:
        M_re, M_im = project_block_exact(H_rows, cols, is_complex)
        sl = certify_block_psd(name, M_re, M_im, is_complex)
        slacks.append((name, len(cols), sl))

    sys.stderr.write(
        "verified Star13 D_6xZ^2 SOS certificate: "
        + ", ".join(f"{nm}({dim}):slack={sl}" for nm, dim, sl in slacks)
        + f" | e_0 in [{CLAIMED_LO}, {CLAIMED_HI}]\n"
    )
    print(json.dumps({"interval": [CLAIMED_LO, CLAIMED_HI]}))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.stderr.write(f"fallback to trivial bound: {exc}\n")
        print(json.dumps({"interval": TRIVIAL_INTERVAL}))
