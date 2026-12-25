#!/usr/bin/env python3
"""Exact certified upper bound g_d <= 697/1000 = 0.697 for the spin-1/2
Shastry-Sutherland dimer phase boundary.

Proof overview (zero-gap, infinite-lattice, finite-depth SU(2) circuit):
  Tile the Shastry-Sutherland lattice by disjoint 2x2 empty square plaquettes
  p(a, b) = {(2a,2b), (2a+1,2b), (2a+1,2b+1), (2a,2b+1)} (corners 0,1,2,3 CCW).
  Each plaquette carries a 4-spin Hilbert space C^16; we restrict to the exact
  10-dimensional SU(2)-closed subspace spanned by its unique ground singlet
  |s> (E_sq = -2g) and its three spin-1 triplets |t_0, m> (E_sq = -g),
  |t_1, m>, |t_2, m> (E_sq = 0), m in {+1, 0, -1}.

  Define the infinite-lattice 4-layer brickwork circuit
      |Psi> = U_4 U_3 U_2 U_1 |prod_p s_p>,
  where:
    Layer 1 (H_even): East pairs  (2a, b)   -- (2a+1, b),
    Layer 2 (H_odd):  East pairs  (2a+1,b) -- (2a+2, b),
    Layer 3 (V_even): North pairs (a, 2b)  -- (a, 2b+1),
    Layer 4 (V_odd):  North pairs (a,2b+1) -- (a, 2b+2).
  Each 2-plaquette gate U_l is the exact orthogonal SU(2)-invariant rotation
      U_l = I + (c - 1)(|ss><ss| + |w_l><w_l|) + s(|w_l><ss| - |ss><w_l|)
  with exact Pythagorean rational angle c = 143/145, s = 24/145 (c^2+s^2=1),
  and exact rational unit 3x3 triplet-pair matrices (norm^2 = 100 = 10^2):
      W_E = (1/10) * [[-5,  5, -1], [-5,  1,  3], [ 1,  3, -2]],
      W_N = (1/10) * [[-5,  1,  5], [-1, -2, -3], [-5, -3,  1]].

  Because U_2 U_1 factors into independent 1D rows and U_4 U_3 factors into
  independent 1D columns, the EXACT infinite-lattice expectation value of every
  term in H(g) has a finite backward lightcone that reduces identically to:
    - Exact 10x10 and 100x100 density matrices for E_Ve, E_Vo, E_intra,
      evaluated in 50-digit rigorous mpmath.iv interval arithmetic.
    - Exact 4-row factorized pair contraction for E_He, E_Ho (using the
      zero-residual elementary decomposition R_pq = sum E_{p0,p0'} (x) B_{p0,p0'},
      no SVD), evaluated with rigorous IEEE-754 Rump (1999) midpoint-radius
      matrix interval arithmetic with generous safety factor.

  All 4-spin and 8-spin SU(2) / orthonormality / Hamiltonian-eigenvalue /
  lattice-partition identities are checked directly from scratch in mpmath.iv.
  At g = 697/1000, the certified upper endpoint satisfies e(g) < -3/8 exactly,
  implying g_d <= 697/1000 < 0.7050 (strictly below the published bound).
  Lower endpoint 1/2 is the classic Shastry-Sutherland (1981) bound.
"""

from fractions import Fraction
import json
import sys
import numpy as np
from mpmath import iv

TRIVIAL_INTERVAL = ["1/2", "1"]
CLAIMED_LO = "1/2"
CLAIMED_HI = "697/1000"

G_NUM, G_DEN = 697, 1000
C_NUM, C_DEN = 143, 145
S_NUM, S_DEN = 24, 145

# Exact integer matrices with sum of squares = 100 = 10^2
W_E_INT = (
    (-5, 5, -1),
    (-5, 1, 3),
    (1, 3, -2),
)
W_N_INT = (
    (-5, 1, 5),
    (-1, -2, -3),
    (-5, -3, 1),
)

D = 10
D2 = D * D


def verify_lattice_geometry():
    """Verify the empty-plaquette Shastry-Sutherland partition on a 4x4 torus
    of plaquettes (64 sites, 128 square bonds, 32 orthogonal dimer bonds)."""
    L = 4
    def sid(x, y):
        return (y % (2 * L)) * (2 * L) + (x % (2 * L))

    def plaq_corner(a, b, k):
        dx, dy = ((0, 0), (1, 0), (1, 1), (0, 1))[k]
        return sid(2 * a + dx, 2 * b + dy)

    sq_bonds = set()
    for y in range(2 * L):
        for x in range(2 * L):
            u, v = sid(x, y), sid(x + 1, y)
            sq_bonds.add((min(u, v), max(u, v)))
            u, v = sid(x, y), sid(x, y + 1)
            sq_bonds.add((min(u, v), max(u, v)))
    assert len(sq_bonds) == 128

    # Diagonal dimers: East-bond (p.2, q.0) and North-bond (p.3, q.1).
    dimers = set()
    east_dimers = set()
    north_dimers = set()
    for b in range(L):
        for a in range(L):
            u, v = plaq_corner(a, b, 2), plaq_corner(a + 1, b, 0)
            e = (min(u, v), max(u, v))
            dimers.add(e)
            east_dimers.add(e)
            u, v = plaq_corner(a, b, 3), plaq_corner(a, b + 1, 1)
            e = (min(u, v), max(u, v))
            dimers.add(e)
            north_dimers.add(e)
    assert len(dimers) == 32
    assert len(east_dimers) == 16 and len(north_dimers) == 16
    # Verify dimers form a perfect matching covering all 64 sites exactly once
    deg = [0] * (4 * L * L)
    for u, v in dimers:
        deg[u] += 1
        deg[v] += 1
    assert all(d == 1 for d in deg)
    # Verify dimers lie on checkerboard diagonals (orthogonal on adjacent squares)
    for u, v in dimers:
        ux, uy = u % (2 * L), u // (2 * L)
        vx, vy = v % (2 * L), v // (2 * L)
        dx = (vx - ux + 2 * L) % (2 * L)
        dy = (vy - uy + 2 * L) % (2 * L)
        if dx == 2 * L - 1:
            dx = -1
        if dy == 2 * L - 1:
            dy = -1
        assert abs(dx) == 1 and abs(dy) == 1
        # Check Shastry-Sutherland orientation parity:
        #   East-bond dimer goes (2a+1, 2b+1) -> (2a+2, 2b): dx*dy = -1, even x+y
        #   North-bond dimer goes (2a, 2b+1)  -> (2a+1, 2b+2): dx*dy = +1, odd x+y
        if (ux + uy) % 2 == 0:
            assert dx * dy == -1
        else:
            assert dx * dy == +1

    # Verify exact disjoint partition of ALL 128 sq bonds + 32 dimers into:
    #   intra plaq sq (64) + H_even (24) + H_odd (24) + V_even (24) + V_odd (24) = 160
    used_sq = {}
    used_d = {}

    def record(dct, u, v, tag):
        e = (min(u, v), max(u, v))
        assert e not in dct, f"Duplicate bond {e} in {tag} and {dct[e]}"
        dct[e] = tag

    for b in range(L):
        for a in range(L):
            c = [plaq_corner(a, b, k) for k in range(4)]
            for k in range(4):
                record(used_sq, c[k], c[(k + 1) % 4], "intra")
            qE = [plaq_corner(a + 1, b, k) for k in range(4)]
            tagH = "H_even" if (a % 2 == 0) else "H_odd"
            record(used_d, c[2], qE[0], tagH)
            record(used_sq, c[1], qE[0], tagH)
            record(used_sq, c[2], qE[3], tagH)
            qN = [plaq_corner(a, b + 1, k) for k in range(4)]
            tagV = "V_even" if (b % 2 == 0) else "V_odd"
            record(used_d, c[3], qN[1], tagV)
            record(used_sq, c[2], qN[1], tagV)
            record(used_sq, c[3], qN[0], tagV)

    assert set(used_sq.keys()) == sq_bonds
    assert set(used_d.keys()) == dimers
    for tag, cnt in (("intra", 64), ("H_even", 16), ("H_odd", 16), ("V_even", 16), ("V_odd", 16)):
        assert sum(1 for v in used_sq.values() if v == tag) == cnt
    for tag in ("H_even", "H_odd", "V_even", "V_odd"):
        assert sum(1 for v in used_d.values() if v == tag) == 8


def iv_norm_vec(v):
    n2 = sum(x * x for x in v)
    n = iv.sqrt(n2)
    return [x / n for x in v]


def apply_Sm_4(v):
    out = [iv.mpf(0)] * 16
    for a in range(16):
        if v[a] == 0:
            continue
        for i in range(4):
            if (a >> i) & 1:
                out[a ^ (1 << i)] += v[a]
    return iv_norm_vec(out)


def build_and_verify_plaq_basis():
    def vec(entries):
        v = [iv.mpf(0)] * 16
        for (b0, b1, b2, b3), val in entries:
            v[b0 | (b1 << 1) | (b2 << 2) | (b3 << 3)] += iv.mpf(val)
        return iv_norm_vec(v)

    s = vec([
        ((0, 1, 0, 1), 2), ((1, 0, 1, 0), 2),
        ((0, 0, 1, 1), -1), ((0, 1, 1, 0), -1), ((1, 1, 0, 0), -1), ((1, 0, 0, 1), -1),
    ])
    t0_p = vec([((1, 1, 1, 0), 1), ((1, 0, 1, 1), 1), ((1, 1, 0, 1), -1), ((0, 1, 1, 1), -1)])
    t0_0 = apply_Sm_4(t0_p)
    t0_m = apply_Sm_4(t0_0)
    t1_p = vec([((1, 1, 1, 0), 1), ((1, 0, 1, 1), -1)])
    t1_0 = apply_Sm_4(t1_p)
    t1_m = apply_Sm_4(t1_0)
    t2_p = vec([((1, 1, 0, 1), 1), ((0, 1, 1, 1), -1)])
    t2_0 = apply_Sm_4(t2_p)
    t2_m = apply_Sm_4(t2_0)
    B = [s, t0_p, t0_0, t0_m, t1_p, t1_0, t1_m, t2_p, t2_0, t2_m]

    # 1. Orthonormality in R^16
    for i in range(D):
        for j in range(D):
            dot = sum(B[i][a] * B[j][a] for a in range(16))
            tgt = iv.mpf(1) if i == j else iv.mpf(0)
            assert iv.mpf(0) in (dot - tgt), f"Non-orthonormal ({i},{j}): {dot}"

    # 2. Exact S_i . S_j action on 4-spin basis
    def apply_sdot4(v, i, j):
        out = [iv.mpf(0)] * 16
        mi, mj = 1 << i, 1 << j
        for a in range(16):
            va = v[a]
            if va == 0:
                continue
            si = (a >> i) & 1
            sj = (a >> j) & 1
            if si == sj:
                out[a] += va / 4
            else:
                out[a] -= va / 4
                out[a ^ mi ^ mj] += va / 2
        return out

    # Verify H_sq eigenvalues: (-2, -1,-1,-1, 0,0,0,0,0,0)
    exp_Hsq = (-2, -1, -1, -1, 0, 0, 0, 0, 0, 0)
    exp_S2 = (0, 2, 2, 2, 2, 2, 2, 2, 2, 2)
    for j in range(D):
        hv = [iv.mpf(0)] * 16
        for e0, e1 in ((0, 1), (1, 2), (2, 3), (3, 0)):
            t = apply_sdot4(B[j], e0, e1)
            for a in range(16):
                hv[a] += t[a]
        # S_tot^2 = 4*(3/4) + 2 * sum_{i<j} S_i.S_j = 3 + 2 * sum_{i<j} S_i.S_j
        sv = [3 * B[j][a] for a in range(16)]
        for i0 in range(4):
            for i1 in range(i0 + 1, 4):
                t = apply_sdot4(B[j], i0, i1)
                for a in range(16):
                    sv[a] += 2 * t[a]
        for a in range(16):
            assert iv.mpf(0) in (exp_Hsq[j] * B[j][a] - hv[a])
            assert iv.mpf(0) in (exp_S2[j] * B[j][a] - sv[a])

    # 3. Build exact single-plaquette S_i^z (10x10) and verify B[i]^T S_i^z B[j] closure
    #    and exact Wigner-Eckart S^+, S^- checks (via S_tot^+ lowering/raising).
    Sz = []
    for site in range(4):
        op = {}
        for i in range(D):
            for j in range(D):
                acc = iv.mpf(0)
                for a in range(16):
                    if B[i][a] != 0 and B[j][a] != 0:
                        sz = iv.mpf(1) / 2 if ((a >> site) & 1) else -iv.mpf(1) / 2
                        acc += B[i][a] * B[j][a] * sz
                if acc != 0:
                    op[(i, j)] = acc
        Sz.append(op)

    # Verify the spin-1 triplets follow the exact Condon-Shortley ladder relations
    # S_tot^- |t_a, +1> = sqrt(2) |t_a, 0>, S_tot^- |t_a, 0> = sqrt(2) |t_a, -1>
    rt2 = iv.sqrt(2)
    for base in (1, 4, 7):
        for step in (0, 1):
            inp = B[base + step]
            out = [iv.mpf(0)] * 16
            for a in range(16):
                if inp[a] == 0:
                    continue
                for i in range(4):
                    if (a >> i) & 1:
                        out[a ^ (1 << i)] += inp[a]
            for a in range(16):
                assert iv.mpf(0) in (rt2 * B[base + step + 1][a] - out[a])

    return B, Sz


def build_and_verify_pair_singlet(B, W_int):
    """Verify |w> = (1/sqrt(3)) sum W[a][b] (|a,+1;b,-1> - |a,0;b,0> + |a,-1;b,+1>)
    is an EXACT unit-norm SU(2) singlet in the full 256-dim 8-spin space!"""
    W = [[iv.mpf(x) / 10 for x in row] for row in W_int]
    inv_rt3 = 1 / iv.sqrt(3)
    w = {}
    for a in range(3):
        for b in range(3):
            v = W[a][b] * inv_rt3
            if v != 0:
                w[(1 + a * 3 + 0, 1 + b * 3 + 2)] = v
                w[(1 + a * 3 + 1, 1 + b * 3 + 1)] = -v
                w[(1 + a * 3 + 2, 1 + b * 3 + 0)] = v
    # Check norm^2 == 1 and orthogonal to |0, 0>
    assert (0, 0) not in w
    n2 = sum(v * v for v in w.values())
    assert iv.mpf(1) in n2

    # Expand in 256-dim 8-spin basis and verify S_tot^+ |w> = 0, S_tot^- |w> = 0, S_tot^z |w> = 0!
    vec256 = [iv.mpf(0)] * 256
    for (p, q), coeff in w.items():
        bp, bq = B[p], B[q]
        for a in range(16):
            if bp[a] == 0:
                continue
            ca = coeff * bp[a]
            for b in range(16):
                if bq[b] != 0:
                    vec256[a | (b << 4)] += ca * bq[b]

    # S_tot^z = 0
    for x in range(256):
        if vec256[x] != 0:
            assert bin(x).count("1") == 4
    # S_tot^+ |w> = 0 and S_tot^- |w> = 0
    sp = [iv.mpf(0)] * 256
    sm = [iv.mpf(0)] * 256
    for x in range(256):
        vx = vec256[x]
        if vx == 0:
            continue
        for i in range(8):
            if (x >> i) & 1:
                sm[x ^ (1 << i)] += vx
            else:
                sp[x ^ (1 << i)] += vx
    for x in range(256):
        assert iv.mpf(0) in sp[x]
        assert iv.mpf(0) in sm[x]

    return w


# ---- Exact sparse mpmath.iv density-matrix operations (used for 1D, V_even, V_odd, intra) ----

def apply_U_sparse(rho, w, c, s):
    cm1 = c - 1
    w_items = list(w.items())

    def mult_side(by_key, row_mode):
        out = {}
        for key, entries in by_key.items():
            v0 = entries.get((0, 0), iv.mpf(0))
            vw = iv.mpf(0)
            for idx, wv in w_items:
                ev = entries.get(idx)
                if ev is not None:
                    vw += wv * ev
            ne = dict(entries)
            if v0 != 0 or vw != 0:
                n0 = c * v0 - s * vw
                if n0 != 0:
                    ne[(0, 0)] = n0
                elif (0, 0) in ne:
                    del ne[(0, 0)]
                dw = s * v0 + cm1 * vw
                if dw != 0:
                    for idx, wv in w_items:
                        nv = ne.get(idx, iv.mpf(0)) + dw * wv
                        if nv != 0:
                            ne[idx] = nv
                        elif idx in ne:
                            del ne[idx]
            if row_mode:
                for (j0, j1), val in ne.items():
                    out[(key[0], key[1], j0, j1)] = val
            else:
                out[key] = ne
        return out

    by_col = {}
    for (i0, i1, j0, j1), val in rho.items():
        by_col.setdefault((j0, j1), {})[(i0, i1)] = val
    after_L = mult_side(by_col, False)

    by_row = {}
    for (j0, j1), entries in after_L.items():
        for (i0, i1), val in entries.items():
            by_row.setdefault((i0, i1), {})[(j0, j1)] = val
    return mult_side(by_row, True)


def trace_left(rho):
    out = {}
    for (i0, i1, j0, j1), val in rho.items():
        if i0 == j0:
            k = (i1, j1)
            out[k] = out.get(k, iv.mpf(0)) + val
    return out


def trace_right(rho):
    out = {}
    for (i0, i1, j0, j1), val in rho.items():
        if i1 == j1:
            k = (i0, j0)
            out[k] = out.get(k, iv.mpf(0)) + val
    return out


def kron_sparse(A, B):
    out = {}
    for (i0, j0), a in A.items():
        for (i1, j1), b in B.items():
            out[(i0, i1, j0, j1)] = a * b
    return out


def apply_on_plaq0(rho, env_left, w, c, s):
    by_p1 = {}
    for (i0, i1, j0, j1), v in rho.items():
        by_p1.setdefault((i1, j1), {})[(i0, j0)] = v
    out = {}
    for (i1, j1), M in by_p1.items():
        R = trace_left(apply_U_sparse(kron_sparse(env_left, M), w, c, s))
        for (i0, j0), v in R.items():
            out[(i0, i1, j0, j1)] = v
    return out


def apply_on_plaq1(rho, env_right, w, c, s):
    by_p0 = {}
    for (i0, i1, j0, j1), v in rho.items():
        by_p0.setdefault((i0, j0), {})[(i1, j1)] = v
    out = {}
    for (i0, j0), M in by_p0.items():
        R = trace_right(apply_U_sparse(kron_sparse(M, env_right), w, c, s))
        for (i1, j1), v in R.items():
            out[(i0, i1, j0, j1)] = v
    return out


def dict_to_iv_mat100(dct):
    M = [[iv.mpf(0)] * D2 for _ in range(D2)]
    for (i0, i1, j0, j1), v in dct.items():
        M[i0 * D + i1][j0 * D + j1] = v
    return M


def dict_to_iv_mat10(dct):
    M = [[iv.mpf(0)] * D for _ in range(D)]
    for (i, j), v in dct.items():
        M[i][j] = v
    return M


# ---- Rigorous Rump (1999) midpoint-radius interval matrix arithmetic in numpy float64 ----

# Conservative error factor for IEEE-754 binary64 matrix multiplication (n <= 100):
#   Theoretical Rump Thm 3.1: gamma_n = n*u/(1-n*u), u=2^-53 -> gamma_100 = 1.1103e-14.
#   We use GAMMA_SAFE = 1e-12 (~90x above gamma_100) and RAD_INFLATE = 1.001 for
#   rounding in the radius arithmetic itself, plus explicit ETA_SAFE = 1e-280
#   underflow guard and strict finiteness/magnitude assertions.
GAMMA_SAFE = 1e-12
RAD_INFLATE = 1.001
ETA_SAFE = 1e-280
U_F64 = 2.0 ** -52


def iv_to_mr_array(shape, getter):
    """Convert mpmath.iv entries to rigorous numpy (mid, rad) enclosing every entry."""
    mid = np.zeros(shape, dtype=np.float64)
    rad = np.zeros(shape, dtype=np.float64)
    for idx in np.ndindex(shape):
        x = getter(idx)
        lo_f = float(x.a)
        hi_f = float(x.b)
        # Ensure outer rounding when converting mpmath mpf to float64
        if iv.mpf(lo_f) > x.a:
            lo_f = float(np.nextafter(lo_f, -np.inf))
        if iv.mpf(hi_f) < x.b:
            hi_f = float(np.nextafter(hi_f, np.inf))
        assert iv.mpf(lo_f) <= x.a and iv.mpf(hi_f) >= x.b
        m = 0.5 * (lo_f + hi_f)
        # Compute upper bound on max(hi_f - m, m - lo_f)
        r = max(abs(hi_f - m), abs(m - lo_f))
        r = r * RAD_INFLATE + U_F64 * max(abs(m), abs(hi_f), abs(lo_f)) + ETA_SAFE
        assert iv.mpf(m) - iv.mpf(r) <= x.a and iv.mpf(m) + iv.mpf(r) >= x.b
        mid[idx] = m
        rad[idx] = r
    assert np.all(np.isfinite(mid)) and np.all(np.isfinite(rad))
    return mid, rad


def mr_add(A, B):
    mA, rA = A
    mB, rB = B
    m = mA + mB
    r = (rA + rB + U_F64 * np.abs(m)) * RAD_INFLATE + ETA_SAFE
    return m, r


def mr_sub(A, B):
    mA, rA = A
    mB, rB = B
    m = mA - mB
    r = (rA + rB + U_F64 * np.abs(m)) * RAD_INFLATE + ETA_SAFE
    return m, r


def mr_scale(s_mr, A):
    sm, sr = s_mr
    mA, rA = A
    m = sm * mA
    r = ((abs(sm) + sr) * rA + sr * np.abs(mA) + U_F64 * np.abs(m)) * RAD_INFLATE + ETA_SAFE
    return m, r


def mr_matmul(A, B):
    """Rigorous enclosure of matrix product A @ B (Rump 1999 Thm 3.1)."""
    mA, rA = A
    mB, rB = B
    m = mA @ mB
    absA = np.abs(mA)
    absB = np.abs(mB)
    r = (GAMMA_SAFE * (absA @ absB)
         + rA @ (absB + rB)
         + absA @ rB) * RAD_INFLATE + ETA_SAFE
    assert np.all(np.isfinite(m)) and np.all(np.isfinite(r))
    assert float(np.max(np.abs(m))) < 1e100
    assert float(np.max(r)) < 1e100
    return m, r


def mr_superop_elem_left(p0, p0p, Wmat, c, s, env_side):
    """Exact 100x100 superoperator for E(M) = Tr_env[U (E_{p0,p0'} (x) M) U^T]
    (env_side=0: env on left) or Tr_env[U (M (x) E_{p0,p0'}) U^T] (env_side=1: env on right).
    Here A = E_{p0, p0'} has a single entry 1 at (p0, p0').
    Output is (mid, rad) of shape (100, 100), indexed [out_r*10+out_c, in_r*10+in_c]."""
    mW, rW = Wmat
    mc, rc = c
    ms, rs = s
    cm1 = mr_sub(c, (1.0, 0.0))
    u0 = mr_scale(s, Wmat)
    u0[0][0, 0] += cm1[0]
    u0[1][0, 0] = (u0[1][0, 0] + cm1[1] + U_F64 * abs(u0[0][0, 0])) * RAD_INFLATE + ETA_SAFE
    uw = mr_scale(cm1, Wmat)
    uw[0][0, 0] -= ms
    uw[1][0, 0] = (uw[1][0, 0] + rs + U_F64 * abs(uw[0][0, 0])) * RAD_INFLATE + ETA_SAFE

    # Transpose u0, uw, Wmat when env_side == 1
    if env_side == 0:
        u0e = u0
        uwe = uw
        We = Wmat
    else:
        u0e = (u0[0].T.copy(), u0[1].T.copy())
        uwe = (uw[0].T.copy(), uw[1].T.copy())
        We = (Wmat[0].T.copy(), Wmat[1].T.copy())

    u0e_T = (u0e[0].T, u0e[1].T)
    uwe_T = (uwe[0].T, uwe[1].T)
    P00 = mr_matmul(u0e_T, u0e)
    P0w = mr_matmul(u0e_T, uwe)
    Pw0 = mr_matmul(uwe_T, u0e)
    Pww = mr_matmul(uwe_T, uwe)

    trA = 1.0 if p0 == p0p else 0.0
    Sm = np.zeros((D2, D2), dtype=np.float64)
    Sr = np.zeros((D2, D2), dtype=np.float64)

    def add_entry(row, col, val_m, val_r):
        nm = Sm[row, col] + val_m
        nr = (Sr[row, col] + val_r + U_F64 * abs(nm)) * RAD_INFLATE + ETA_SAFE
        Sm[row, col] = nm
        Sr[row, col] = nr

    if trA != 0.0:
        idx = np.arange(D2)
        Sm[idx, idx] += 1.0

    # |u0><L0| : nonzero only when r == 0, out_j == c_
    if p0 == 0:
        for c_ in range(D):
            for i in range(D):
                add_entry(i * D + c_, c_, u0e[0][p0p, i], u0e[1][p0p, i])
    # |R0><u0| : nonzero only when c_ == 0, out_i == r
    if p0p == 0:
        for r in range(D):
            for j in range(D):
                add_entry(r * D + j, r * D, u0e[0][p0, j], u0e[1][p0, j])
    # |uw><Lw| : Lw[i, r] = uw_e[p0p, i] * W_e[p0, r], out_j == c_
    for r in range(D):
        wr_m, wr_r = We[0][p0, r], We[1][p0, r]
        if wr_m == 0.0 and wr_r == 0.0:
            continue
        for i in range(D):
            ui_m, ui_r = uwe[0][p0p, i], uwe[1][p0p, i]
            if ui_m == 0.0 and ui_r == 0.0:
                continue
            vm = ui_m * wr_m
            vr = ((abs(ui_m) + ui_r) * wr_r + ui_r * abs(wr_m) + U_F64 * abs(vm)) * RAD_INFLATE + ETA_SAFE
            for c_ in range(D):
                add_entry(i * D + c_, r * D + c_, vm, vr)
    # |Rw><uw| : Rw[c_, j] = W_e[p0p, c_] * uw_e[p0, j], out_i == r
    for c_ in range(D):
        wc_m, wc_r = We[0][p0p, c_], We[1][p0p, c_]
        if wc_m == 0.0 and wc_r == 0.0:
            continue
        for j in range(D):
            uj_m, uj_r = uwe[0][p0, j], uwe[1][p0, j]
            if uj_m == 0.0 and uj_r == 0.0:
                continue
            vm = wc_m * uj_m
            vr = ((abs(wc_m) + wc_r) * uj_r + wc_r * abs(uj_m) + U_F64 * abs(vm)) * RAD_INFLATE + ETA_SAFE
            for r in range(D):
                add_entry(r * D + j, r * D + c_, vm, vr)
    # Scalar terms: c00, c0w, cw0, cww
    if p0 == 0 and p0p == 0:
        Sm[:, 0] += P00[0].ravel()
        Sr[:, 0] = (Sr[:, 0] + P00[1].ravel() + U_F64 * np.abs(Sm[:, 0])) * RAD_INFLATE + ETA_SAFE
    if p0 == 0:
        for c_ in range(D):
            wm, wr = We[0][p0p, c_], We[1][p0p, c_]
            if wm != 0.0 or wr != 0.0:
                t = mr_scale((wm, wr), P0w)
                col = c_
                Sm[:, col] += t[0].ravel()
                Sr[:, col] = (Sr[:, col] + t[1].ravel() + U_F64 * np.abs(Sm[:, col])) * RAD_INFLATE + ETA_SAFE
    if p0p == 0:
        for r in range(D):
            wm, wr = We[0][p0, r], We[1][p0, r]
            if wm != 0.0 or wr != 0.0:
                t = mr_scale((wm, wr), Pw0)
                col = r * D
                Sm[:, col] += t[0].ravel()
                Sr[:, col] = (Sr[:, col] + t[1].ravel() + U_F64 * np.abs(Sm[:, col])) * RAD_INFLATE + ETA_SAFE
    for r in range(D):
        w1m, w1r = We[0][p0, r], We[1][p0, r]
        if w1m == 0.0 and w1r == 0.0:
            continue
        for c_ in range(D):
            w2m, w2r = We[0][p0p, c_], We[1][p0p, c_]
            if w2m == 0.0 and w2r == 0.0:
                continue
            pm = w1m * w2m
            pr = ((abs(w1m) + w1r) * w2r + w1r * abs(w2m) + U_F64 * abs(pm)) * RAD_INFLATE + ETA_SAFE
            t = mr_scale((pm, pr), Pww)
            col = r * D + c_
            Sm[:, col] += t[0].ravel()
            Sr[:, col] = (Sr[:, col] + t[1].ravel() + U_F64 * np.abs(Sm[:, col])) * RAD_INFLATE + ETA_SAFE
    return Sm, Sr


def mr_superop_general(A, Wmat, c, s, env_side):
    """Exact 100x100 superoperator for E(M) = Tr_env[U (A (x) M) U^T] (env_side=0)
    or Tr_env[U (M (x) A) U^T] (env_side=1) for general 10x10 interval matrix A."""
    cm1 = mr_sub(c, (1.0, 0.0))
    u0 = mr_scale(s, Wmat)
    u0[0][0, 0] += cm1[0]
    u0[1][0, 0] = (u0[1][0, 0] + cm1[1] + U_F64 * abs(u0[0][0, 0])) * RAD_INFLATE + ETA_SAFE
    uw = mr_scale(cm1, Wmat)
    uw[0][0, 0] -= s[0]
    uw[1][0, 0] = (uw[1][0, 0] + s[1] + U_F64 * abs(uw[0][0, 0])) * RAD_INFLATE + ETA_SAFE

    if env_side == 0:
        u0e, uwe, We = u0, uw, Wmat
    else:
        u0e = (u0[0].T.copy(), u0[1].T.copy())
        uwe = (uw[0].T.copy(), uw[1].T.copy())
        We = (Wmat[0].T.copy(), Wmat[1].T.copy())

    u0e_T = (u0e[0].T, u0e[1].T)
    uwe_T = (uwe[0].T, uwe[1].T)
    P00 = mr_matmul(u0e_T, u0e)
    P0w = mr_matmul(u0e_T, uwe)
    Pw0 = mr_matmul(uwe_T, u0e)
    Pww = mr_matmul(uwe_T, uwe)

    mA, rA = A
    AT = (mA.T, rA.T)
    trA_m = float(np.trace(mA))
    trA_r = float(np.sum(np.diag(rA)) + D * U_F64 * np.sum(np.abs(np.diag(mA)))) * RAD_INFLATE + ETA_SAFE

    # L0v = A[0:1, :] @ u0e, R0v = A[:, 0:1]^T @ u0e
    L0 = mr_matmul((mA[0:1, :], rA[0:1, :]), u0e)
    R0 = mr_matmul((mA[:, 0:1].T, rA[:, 0:1].T), u0e)
    # Lw[i, r] = (uwe^T @ A^T @ We)[i, r]
    Lw = mr_matmul(mr_matmul(uwe_T, AT), We)
    # Rw[c_, j] = (We^T @ A^T @ uwe)[c_, j]
    WeT = (We[0].T, We[1].T)
    Rw = mr_matmul(mr_matmul(WeT, AT), uwe)
    # OW = A[0:1, :] @ We, W0 = A[:, 0:1]^T @ We
    OW = mr_matmul((mA[0:1, :], rA[0:1, :]), We)
    W0 = mr_matmul((mA[:, 0:1].T, rA[:, 0:1].T), We)
    # WA = We^T @ A @ We
    WA = mr_matmul(mr_matmul(WeT, A), We)

    Sm = np.zeros((D2, D2), dtype=np.float64)
    Sr = np.zeros((D2, D2), dtype=np.float64)
    Sa = np.zeros((D2, D2), dtype=np.float64)  # tracks sum of |terms| for cancellation-safe rounding
    idx = np.arange(D2)
    Sm[idx, idx] += trA_m
    Sa[idx, idx] += abs(trA_m)
    Sr[idx, idx] += trA_r

    # |u0><L0| (r == 0, out_j == c_)
    for c_ in range(D):
        rows = np.arange(D) * D + c_
        vm = L0[0][0, :]
        Sm[rows, c_] += vm
        Sa[rows, c_] += np.abs(vm)
        Sr[rows, c_] += L0[1][0, :]
    # |R0><u0| (c_ == 0, out_i == r)
    for r in range(D):
        rows = r * D + np.arange(D)
        vm = R0[0][0, :]
        Sm[rows, r * D] += vm
        Sa[rows, r * D] += np.abs(vm)
        Sr[rows, r * D] += R0[1][0, :]
    # |uw><Lw| (out_j == c_)
    for r in range(D):
        for c_ in range(D):
            rows = np.arange(D) * D + c_
            vm = Lw[0][:, r]
            Sm[rows, r * D + c_] += vm
            Sa[rows, r * D + c_] += np.abs(vm)
            Sr[rows, r * D + c_] += Lw[1][:, r]
    # |Rw><uw| (out_i == r)
    for r in range(D):
        for c_ in range(D):
            rows = r * D + np.arange(D)
            vm = Rw[0][c_, :]
            Sm[rows, r * D + c_] += vm
            Sa[rows, r * D + c_] += np.abs(vm)
            Sr[rows, r * D + c_] += Rw[1][c_, :]
    # Scalar terms
    p00_m, p00_r = P00[0].ravel(), P00[1].ravel()
    p0w_m, p0w_r = P0w[0].ravel(), P0w[1].ravel()
    pw0_m, pw0_r = Pw0[0].ravel(), Pw0[1].ravel()
    pww_m, pww_r = Pww[0].ravel(), Pww[1].ravel()

    tm = mA[0, 0] * p00_m
    Sm[:, 0] += tm
    Sa[:, 0] += np.abs(tm)
    Sr[:, 0] += (abs(mA[0, 0]) + rA[0, 0]) * p00_r + rA[0, 0] * np.abs(p00_m)
    for c_ in range(D):
        wm, wr = OW[0][0, c_], OW[1][0, c_]
        tm = wm * p0w_m
        Sm[:, c_] += tm
        Sa[:, c_] += np.abs(tm)
        Sr[:, c_] += (abs(wm) + wr) * p0w_r + wr * np.abs(p0w_m)
    for r in range(D):
        wm, wr = W0[0][0, r], W0[1][0, r]
        tm = wm * pw0_m
        Sm[:, r * D] += tm
        Sa[:, r * D] += np.abs(tm)
        Sr[:, r * D] += (abs(wm) + wr) * pw0_r + wr * np.abs(pw0_m)
    for r in range(D):
        for c_ in range(D):
            wm, wr = WA[0][r, c_], WA[1][r, c_]
            col = r * D + c_
            tm = wm * pww_m
            Sm[:, col] += tm
            Sa[:, col] += np.abs(tm)
            Sr[:, col] += (abs(wm) + wr) * pww_r + wr * np.abs(pww_m)

    Sr = (Sr + 16.0 * U_F64 * Sa) * RAD_INFLATE + ETA_SAFE
    return Sm, Sr


def apply_F3_mr(R_pq_mr, X_mr, env_side, Wmat_mr, c_mr, s_mr):
    """Exact ZERO-RESIDUAL F_3(R_pq, X) using R_pq = sum_{p0,p0'} E_{p0,p0'} (x) B_{p0,p0'}!
    No SVD, no approximation, rigorous Rump midpoint-radius enclosure."""
    mR, rR = R_pq_mr
    mX, rX = X_mr
    # Reshape X into Xop[(p1,p1'), (q1,q1')]
    Xop_m = mX.reshape(D, D, D, D).transpose(0, 2, 1, 3).reshape(D2, D2)
    Xop_r = rX.reshape(D, D, D, D).transpose(0, 2, 1, 3).reshape(D2, D2)
    Xop = (Xop_m, Xop_r)

    Yop = (np.zeros((D2, D2), dtype=np.float64), np.zeros((D2, D2), dtype=np.float64))
    for p0 in range(D):
        for p0p in range(D):
            # Extract 10x10 block B_{p0, p0'}[q0, q0'] = R_pq[p0*10+q0, p0'*10+q0']
            Bm = mR[p0 * D:(p0 + 1) * D, p0p * D:(p0p + 1) * D]
            Br = rR[p0 * D:(p0 + 1) * D, p0p * D:(p0p + 1) * D]
            if not np.any(Bm) and not np.any(Br):
                continue
            Cp = mr_superop_elem_left(p0, p0p, Wmat_mr, c_mr, s_mr, env_side)
            Dq = mr_superop_general((Bm, Br), Wmat_mr, c_mr, s_mr, env_side)
            DqT = (Dq[0].T, Dq[1].T)
            term = mr_matmul(mr_matmul(Cp, Xop), DqT)
            Yop = mr_add(Yop, term)

    out_m = Yop[0].reshape(D, D, D, D).transpose(0, 2, 1, 3).reshape(D2, D2)
    out_r = Yop[1].reshape(D, D, D, D).transpose(0, 2, 1, 3).reshape(D2, D2)
    return out_m, out_r


def apply_U_100_mr(O_mr, Wmat_mr, c_mr, s_mr):
    """Compute U^T O U in rigorous (mid, rad) via U = I + (c-1)(P_0+P_w) + s(|w><0|-|0><w|)."""
    # Build exact 100x100 U_mat (mid, rad) with s negated for U^T
    wv_m = Wmat_mr[0].ravel()
    wv_r = Wmat_mr[1].ravel()
    assert wv_m[0] == 0.0 and wv_r[0] <= 10.0 * ETA_SAFE
    mc, rc = c_mr
    ms, rs = s_mr
    cm1_m, cm1_r = mr_sub(c_mr, (1.0, 0.0))

    Um = np.eye(D2, dtype=np.float64)
    Ur = np.zeros((D2, D2), dtype=np.float64)
    # U^T = U(c, -s)
    # |0><0| -> c, |w><0| -> -s, |0><w| -> +s, |w><w| -> c
    Um[0, 0] = mc
    Ur[0, 0] = rc
    Um[:, 0] += -ms * wv_m
    Ur[:, 0] += (abs(ms) + rs) * wv_r + rs * np.abs(wv_m)
    Um[0, :] += ms * wv_m
    Ur[0, :] += (abs(ms) + rs) * wv_r + rs * np.abs(wv_m)
    # Wait: Um[0,0] got wv[0]=0 so unchanged.
    ww_m = np.outer(wv_m, wv_m)
    ww_r = np.outer(np.abs(wv_m) + wv_r, wv_r) + np.outer(wv_r, np.abs(wv_m))
    Um += cm1_m * ww_m
    Ur += (abs(cm1_m) + cm1_r) * ww_r + cm1_r * np.abs(ww_m)
    Ur = (Ur + 8.0 * U_F64 * np.abs(Um)) * RAD_INFLATE + ETA_SAFE
    U = (Um, Ur)
    UT = (Um.T, Ur.T)
    return mr_matmul(mr_matmul(U, O_mr), UT)


def eval_horiz_mr(S1_mr, S2_mr, g_mr, Sz_mr, WmatN_mr, c_mr, s_mr):
    """Exact <h_E> = sum_k w_k * 3 * Tr(Zp^T S1op Zq S2op^T)."""
    S1op = (S1_mr[0].reshape(D, D, D, D).transpose(0, 2, 1, 3).reshape(D2, D2),
            S1_mr[1].reshape(D, D, D, D).transpose(0, 2, 1, 3).reshape(D2, D2))
    S2op = (S2_mr[0].reshape(D, D, D, D).transpose(0, 2, 1, 3).reshape(D2, D2),
            S2_mr[1].reshape(D, D, D, D).transpose(0, 2, 1, 3).reshape(D2, D2))
    S2opT = (S2op[0].T, S2op[1].T)
    I10 = (np.eye(D, dtype=np.float64), np.zeros((D, D), dtype=np.float64))

    def build_Z(Sz_i):
        Om = np.kron(Sz_i[0], I10[0])
        Or = np.kron(Sz_i[1], I10[1])
        O_ev = apply_U_100_mr((Om, Or), WmatN_mr, c_mr, s_mr)
        Zm = O_ev[0].reshape(D, D, D, D).transpose(2, 0, 3, 1).reshape(D2, D2)
        Zr = O_ev[1].reshape(D, D, D, D).transpose(2, 0, 3, 1).reshape(D2, D2)
        return Zm, Zr

    tot = (0.0, 0.0)
    for ip, iq, wt in ((2, 0, (1.0, 0.0)), (1, 0, g_mr), (2, 3, g_mr)):
        Zp = build_Z(Sz_mr[ip])
        Zq = build_Z(Sz_mr[iq])
        ZpT = (Zp[0].T, Zp[1].T)
        T1 = mr_matmul(ZpT, S1op)
        T2 = mr_matmul(Zq, S2opT)
        # Tr(T1 @ T2) = sum_{K,J} T1[K,J] * T2[J,K]
        prod_m = T1[0] * T2[0].T
        prod_r = (np.abs(T1[0]) + T1[1]) * T2[1].T + T1[1] * np.abs(T2[0].T)
        s_m = float(np.sum(prod_m))
        s_r = float(np.sum(prod_r) + D2 * U_F64 * np.sum(np.abs(prod_m))) * RAD_INFLATE + ETA_SAFE
        # Multiply by 3 * wt
        wm = 3.0 * wt[0]
        wr = 3.0 * wt[1]
        tm = wm * s_m
        tr = ((abs(wm) + wr) * s_r + wr * abs(s_m) + U_F64 * abs(tm)) * RAD_INFLATE + ETA_SAFE
        nm = tot[0] + tm
        nr = (tot[1] + tr + U_F64 * abs(nm)) * RAD_INFLATE + ETA_SAFE
        tot = (nm, nr)
    return tot


def certify():
    np.seterr(all="ignore")  # Explicit np.isfinite & magnitude bounds checked on every matmul
    iv.dps = 50

    # Step 1: Lattice geometry & disjoint partition
    verify_lattice_geometry()

    # Step 2: Exact rational identities for parameters
    g_frac = Fraction(G_NUM, G_DEN)
    c_frac = Fraction(C_NUM, C_DEN)
    s_frac = Fraction(S_NUM, S_DEN)
    assert c_frac * c_frac + s_frac * s_frac == 1
    assert sum(x * x for row in W_E_INT for x in row) == 100
    assert sum(x * x for row in W_N_INT for x in row) == 100

    g_iv = iv.mpf(G_NUM) / G_DEN
    c_iv = iv.mpf(C_NUM) / C_DEN
    s_iv = iv.mpf(S_NUM) / S_DEN

    # Step 3: Exact 4-spin & 8-spin Hilbert-space verification in mpmath.iv (dps=50)
    B, Sz_iv = build_and_verify_plaq_basis()
    wE = build_and_verify_pair_singlet(B, W_E_INT)
    wN = build_and_verify_pair_singlet(B, W_N_INT)

    # Step 4: Exact 1D chain + V_even + V_odd + intra in mpmath.iv (dps=50)
    u1 = apply_U_sparse({(0, 0, 0, 0): iv.mpf(1)}, wE, c_iv, s_iv)
    rL = trace_right(u1)
    rR = trace_left(u1)
    R_Ho = apply_U_sparse(kron_sparse(rR, rL), wE, c_iv, s_iv)
    rho0 = trace_left(R_Ho)
    rho1 = trace_right(R_Ho)
    R_He = apply_on_plaq1(apply_on_plaq0(u1, rR, wE, c_iv, s_iv), rL, wE, c_iv, s_iv)

    # Marginal self-consistency checks in mpmath.iv
    assert iv.mpf(1) in sum(v for (i, j), v in rho0.items() if i == j)
    assert iv.mpf(1) in sum(v for (i, j), v in rho1.items() if i == j)
    assert iv.mpf(1) in sum(v for (i0, i1, j0, j1), v in R_He.items() if i0 == j0 and i1 == j1)
    assert iv.mpf(1) in sum(v for (i0, i1, j0, j1), v in R_Ho.items() if i0 == j0 and i1 == j1)
    m0 = trace_right(R_He)
    m1 = trace_left(R_He)
    for k in set(m0) | set(rho0):
        assert iv.mpf(0) in (m0.get(k, iv.mpf(0)) - rho0.get(k, iv.mpf(0)))
    for k in set(m1) | set(rho1):
        assert iv.mpf(0) in (m1.get(k, iv.mpf(0)) - rho1.get(k, iv.mpf(0)))

    # North-bond Hamiltonian (100x100) in mpmath.iv
    HN = {}
    for ip, iq, wt in ((3, 1, iv.mpf(1)), (2, 1, g_iv), (3, 0, g_iv)):
        Sp, Sq = Sz_iv[ip], Sz_iv[iq]
        w3 = 3 * wt
        for (i0, j0), sp in Sp.items():
            for (i1, j1), sq in Sq.items():
                k = (i0, i1, j0, j1)
                HN[k] = HN.get(k, iv.mpf(0)) + w3 * sp * sq

    Et = [iv.mpf(0)] + [g_iv] * 3 + [2 * g_iv] * 6
    E_Ve = iv.mpf(0)
    E_Vo = iv.mpf(0)
    E_in = iv.mpf(0)
    for rp in (rho0, rho1):
        r3 = apply_U_sparse(kron_sparse(rp, rp), wN, c_iv, s_iv)
        r3b = trace_right(r3)
        r3t = trace_left(r3)
        sVe = apply_on_plaq1(apply_on_plaq0(r3, r3t, wN, c_iv, s_iv), r3b, wN, c_iv, s_iv)
        sVo = apply_U_sparse(kron_sparse(r3t, r3b), wN, c_iv, s_iv)
        ev = sum(sVe[(i0, i1, j0, j1)] * hv for (j0, j1, i0, i1), hv in HN.items() if (i0, i1, j0, j1) in sVe)
        eo = sum(sVo[(i0, i1, j0, j1)] * hv for (j0, j1, i0, i1), hv in HN.items() if (i0, i1, j0, j1) in sVo)
        ei1 = sum((Et[i0] + Et[i1]) * sVe[(i0, i1, i0, i1)] / 2 for i0 in range(D) for i1 in range(D) if (i0, i1, i0, i1) in sVe)
        ei2 = sum((Et[i0] + Et[i1]) * sVo[(i0, i1, i0, i1)] / 2 for i0 in range(D) for i1 in range(D) if (i0, i1, i0, i1) in sVo)
        # Verify exact equality between sVe and sVo intra-plaquette energy
        assert iv.mpf(0) in (ei1 - ei2)
        E_Ve += ev / 2
        E_Vo += eo / 2
        E_in += ei1 / 2

    # Step 5: Exact H_even, H_odd via rigorous Rump midpoint-radius arithmetic
    WmatN_iv = [[iv.mpf(0)] * D for _ in range(D)]
    for (p, q), v in wN.items():
        WmatN_iv[p][q] = v

    WmatN_mr = iv_to_mr_array((D, D), lambda idx: WmatN_iv[idx[0]][idx[1]])
    g_m, g_r = iv_to_mr_array((1,), lambda _: g_iv)
    c_m, c_r = iv_to_mr_array((1,), lambda _: c_iv)
    s_m, s_r = iv_to_mr_array((1,), lambda _: s_iv)
    g_mr = (float(g_m[0]), float(g_r[0]))
    c_mr = (float(c_m[0]), float(c_r[0]))
    s_mr = (float(s_m[0]), float(s_r[0]))

    Sz_mr = [iv_to_mr_array((D, D), lambda idx, op=op: op.get(idx, iv.mpf(0))) for op in Sz_iv]

    R_He_iv = dict_to_iv_mat100(R_He)
    R_Ho_iv = dict_to_iv_mat100(R_Ho)
    R_He_mr = iv_to_mr_array((D2, D2), lambda idx: R_He_iv[idx[0]][idx[1]])
    R_Ho_mr = iv_to_mr_array((D2, D2), lambda idx: R_Ho_iv[idx[0]][idx[1]])

    S1_He = apply_F3_mr(R_He_mr, R_He_mr, 0, WmatN_mr, c_mr, s_mr)
    S2_He = apply_F3_mr(R_He_mr, R_He_mr, 1, WmatN_mr, c_mr, s_mr)
    S1_Ho = apply_F3_mr(R_Ho_mr, R_Ho_mr, 0, WmatN_mr, c_mr, s_mr)
    S2_Ho = apply_F3_mr(R_Ho_mr, R_Ho_mr, 1, WmatN_mr, c_mr, s_mr)

    # Rigorous trace == 1 and symmetry self-checks on S1, S2
    for name, (Sm, Sr) in (("S1_He", S1_He), ("S2_He", S2_He), ("S1_Ho", S1_Ho), ("S2_Ho", S2_Ho)):
        tr_m = float(np.trace(Sm))
        tr_r = float(np.sum(np.diag(Sr)) + D2 * U_F64 * np.sum(np.abs(np.diag(Sm)))) * RAD_INFLATE + ETA_SAFE
        assert abs(tr_m - 1.0) <= tr_r, f"{name} trace != 1: {tr_m} +/- {tr_r}"
        sym_diff = np.abs(Sm - Sm.T)
        sym_bound = Sr + Sr.T + U_F64 * (np.abs(Sm) + np.abs(Sm.T))
        assert np.all(sym_diff <= sym_bound), f"{name} not symmetric!"

    E_He_mr = eval_horiz_mr(S1_He, S2_He, g_mr, Sz_mr, WmatN_mr, c_mr, s_mr)
    E_Ho_mr = eval_horiz_mr(S1_Ho, S2_Ho, g_mr, Sz_mr, WmatN_mr, c_mr, s_mr)

    # Combine ALL terms rigorously in mpmath.iv
    E_He_iv = iv.mpf([iv.mpf(E_He_mr[0]) - iv.mpf(E_He_mr[1]),
                      iv.mpf(E_He_mr[0]) + iv.mpf(E_He_mr[1])])
    E_Ho_iv = iv.mpf([iv.mpf(E_Ho_mr[0]) - iv.mpf(E_Ho_mr[1]),
                      iv.mpf(E_Ho_mr[0]) + iv.mpf(E_Ho_mr[1])])

    e_site = (-2 * g_iv + E_in + (E_He_iv + E_Ho_iv) / 2 + (E_Ve + E_Vo) / 2) / 4
    # Convert upper endpoint rigorously to exact Fraction (round UP!)
    e_hi_f = float(e_site.b)
    if iv.mpf(e_hi_f) < e_site.b:
        e_hi_f = float(np.nextafter(e_hi_f, np.inf))
    assert iv.mpf(e_hi_f) >= e_site.b
    e_hi_frac = Fraction(e_hi_f)
    assert e_hi_frac < Fraction(-3, 8), f"FAILED: e_hi={e_hi_f} >= -3/8"

    print(
        f"CERTIFIED g={G_NUM}/{G_DEN}: "
        f"E_He={E_He_mr[0]:+.10f}+/-{E_He_mr[1]:.2e}, "
        f"E_Ho={E_Ho_mr[0]:+.10f}+/-{E_Ho_mr[1]:.2e}, "
        f"E_Ve={float(E_Ve.mid):+.10f}, E_Vo={float(E_Vo.mid):+.10f}, "
        f"E_intra={float(E_in.mid):+.10f}, "
        f"e_site in [{float(e_site.a):.12f}, {float(e_site.b):.12f}] < -0.375 "
        f"(margin={float(e_site.b) + 0.375:+.10f})",
        file=sys.stderr,
    )
    return [CLAIMED_LO, CLAIMED_HI]


def main():
    try:
        interval = certify()
    except Exception as exc:
        print(f"Verification failed, falling back to trivial bound: {exc}", file=sys.stderr)
        interval = TRIVIAL_INTERVAL
    print(json.dumps({"interval": interval}))


if __name__ == "__main__":
    main()
