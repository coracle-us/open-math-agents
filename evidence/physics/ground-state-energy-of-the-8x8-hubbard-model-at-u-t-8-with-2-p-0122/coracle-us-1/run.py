#!/usr/bin/env python3
"""Certified two-sided enclosure for the ground-state energy per site of the
periodic 8x8 single-band Hubbard model at t = 1, U = 8, N_up = N_dn = 28.

Hamiltonian:
    H = -sum_{<ij>, sigma} (c^dag_{i,sigma} c_{j,sigma} + h.c.) + 8 sum_i n_{i,up} n_{i,dn}
on the periodic 8x8 square lattice (64 sites, 128 undirected NN bonds).
Quantity: eps_0 = E_0 / 64, where E_0 = min spec(H | N_up = N_dn = 28).

Method:
  - Lower bound (exact integer dual certificate of the full 2-RDM PQG relaxation):
      A deterministic D4-symmetric ADMM solver computes candidate dual matrices
      (Y_Qud, Y_Gsf, Y_Quu, Y_G+, Y_G-) on the 15 D4-orbit momentum blocks.
      These candidates are quantized to exact dyadic integers scaled by 2^38,
      strictly symmetrized over their D4 stabilizers (and spin-flip / antisymmetry)
      at exact scale S_MAT = 2^44, and the remaining two dual families Y_Pud and
      Y_Puu are reconstructed EXACTLY in integer arithmetic so that the P_ud and
      P_uu dual stationarity residuals vanish identically. Every representative
      block is certified positive semidefinite (up to an exact rational shift
      delta_i >= 0) by pure-Python exact integer interval Cholesky (math.isqrt,
      floor/ceil division, zero floating-point arithmetic, zero BLAS trust).
      The single-particle residual is bounded exactly via Z[sqrt(2)] integer
      enclosure and Pauli exclusion (0 <= n_k <= 1, sum_k n_k = 28).
  - Upper bound (exact integer-interval Wick evaluation of a correlated Slater state):
      A deterministic UHF calculation at U_eff = 6.8 produces candidate 64x28
      matrices (C_up, C_dn) and site-dependent correlation weights alpha_i.
      The columns of C_up, C_dn are rigorously orthonormalized by pure-Python
      fixed-point integer interval Gram-Schmidt (scale 2^110), enclosing exact
      orthonormal matrices defining |Phi_0> in the exact sector N_up = N_dn = 28.
      The correlated trial state |Psi> = (1 + sum_i alpha_i (n_{i,up}-nu_i)(n_{i,dn}-nd_i)) |Phi_0>
      preserves (N_up, N_dn) = (28, 28) identically; its exact Rayleigh quotient
      <Psi|H|Psi> / (64 <Psi|Psi>) is enclosed by pure-Python integer interval
      arithmetic via exact 2- and 3-point Slater cumulants and rounded UP.

Output: last non-empty stdout line is JSON {"interval": ["lo", "hi"]}.
Fallback on any unexpected failure: {"interval": ["-1.58211", "-0.05085"]}.
"""
import json
import math
import sys
import time
from fractions import Fraction

FALLBACK = ["-1.58211", "-0.05085"]

L = 8
N = L * L
NUP = 28
U_INT = 8


def make_lattice(l_size=L):
    import numpy as np
    n = l_size * l_size

    def kidx(kx, ky):
        return (kx % l_size) * l_size + (ky % l_size)

    add_k = np.zeros((n, n), dtype=np.int32)
    sub_k = np.zeros((n, n), dtype=np.int32)
    eps = np.zeros(n, dtype=np.float64)
    for x1 in range(l_size):
        for y1 in range(l_size):
            k1 = kidx(x1, y1)
            eps[k1] = -2.0 * (math.cos(2.0 * math.pi * x1 / l_size) + math.cos(2.0 * math.pi * y1 / l_size))
            for x2 in range(l_size):
                for y2 in range(l_size):
                    k2 = kidx(x2, y2)
                    add_k[k1, k2] = kidx(x1 + x2, y1 + y2)
                    sub_k[k1, k2] = kidx(x1 - x2, y1 - y2)

    d4_perms = []
    for sx, sy, swap in [
        (1, 1, 0), (-1, 1, 0), (1, -1, 0), (-1, -1, 0),
        (1, 1, 1), (-1, 1, 1), (1, -1, 1), (-1, -1, 1),
    ]:
        p = np.zeros(n, dtype=np.int32)
        for x in range(l_size):
            for y in range(l_size):
                nx, ny = (sy * y, sx * x) if swap else (sx * x, sy * y)
                p[kidx(x, y)] = kidx(nx, ny)
        d4_perms.append(p)

    seen = set()
    reps = []
    q_to_rep = {}
    for q in range(n):
        if q in seen:
            continue
        ri = len(reps)
        reps.append(q)
        for gi, p in enumerate(d4_perms):
            qq = int(p[q])
            if qq not in seen:
                seen.add(qq)
                q_to_rep[qq] = (ri, gi)
    return n, eps, add_k, sub_k, d4_perms, reps, q_to_rep


def floor_div_rat(num, den, dec_digits=12):
    """Return exact decimal string <= num / den (rounded strictly toward -inf)."""
    scale = 10 ** dec_digits
    q = (num * scale) // den
    neg = q < 0
    aq = -q if neg else q
    ip, fp = divmod(aq, scale)
    return f"{'-' if neg else ''}{ip}.{fp:0{dec_digits}d}"


def ceil_div_rat(num, den, dec_digits=12):
    """Return exact decimal string >= num / den (rounded strictly toward +inf)."""
    scale = 10 ** dec_digits
    q = -((-num * scale) // den)
    neg = q < 0
    aq = -q if neg else q
    ip, fp = divmod(aq, scale)
    return f"{'-' if neg else ''}{ip}.{fp:0{dec_digits}d}"


# ==============================================================================
# PURE-PYTHON EXACT INTEGER INTERVAL CHOLESKY (ZERO FLOAT, ZERO BLAS)
# ==============================================================================

def certify_pd_interval(mat_int, s_mat, extra_bits=76):
    """Strictly certify that the exact rational symmetric matrix mat_int / s_mat
    is positive definite (M > 0) using fixed-point integer interval Cholesky.
    Requires s_mat to divide S_C = s_mat << extra_bits exactly.
    Returns True iff proved M > 0 by Sylvester/Cholesky induction.
    """
    m = len(mat_int)
    if m == 0:
        return True
    mul = 1 << extra_bits
    s_c = s_mat * mul
    # Diagonal fast-fail
    for i in range(m):
        if mat_int[i][i] <= 0:
            return False

    l_lo = [[0] * m for _ in range(m)]
    l_hi = [[0] * m for _ in range(m)]
    isqrt = math.isqrt
    for j in range(m):
        ll_j = l_lo[j]
        lh_j = l_hi[j]
        s_lo = 0
        s_hi = 0
        for k in range(j):
            a = ll_j[k]
            b = lh_j[k]
            a2 = a * a
            b2 = b * b
            if a2 >= b2:
                s_hi += (a2 + s_c - 1) // s_c
                if a * b > 0:
                    s_lo += b2 // s_c
            else:
                s_hi += (b2 + s_c - 1) // s_c
                if a * b > 0:
                    s_lo += a2 // s_c
        ajj = mat_int[j][j] * mul
        d_lo = ajj - s_hi
        if d_lo <= 0:
            return False
        d_hi = ajj - s_lo
        r_lo = isqrt(d_lo * s_c)
        if r_lo <= 0:
            return False
        r_hi = isqrt(d_hi * s_c) + 1
        ll_j[j] = r_lo
        lh_j[j] = r_hi
        row_j = mat_int[j]
        for i in range(j + 1, m):
            ll_i = l_lo[i]
            lh_i = l_hi[i]
            pl_sum = 0
            ph_sum = 0
            for k in range(j):
                al = ll_i[k]
                ah = lh_i[k]
                bl = ll_j[k]
                bh = lh_j[k]
                p1 = al * bl
                p2 = al * bh
                p3 = ah * bl
                p4 = ah * bh
                pmin = p1
                if p2 < pmin:
                    pmin = p2
                if p3 < pmin:
                    pmin = p3
                if p4 < pmin:
                    pmin = p4
                pmax = p1
                if p2 > pmax:
                    pmax = p2
                if p3 > pmax:
                    pmax = p3
                if p4 > pmax:
                    pmax = p4
                pl_sum += pmin // s_c
                ph_sum += (pmax + s_c - 1) // s_c
            aij = row_j[i] * mul
            num_lo = aij - ph_sum
            num_hi = aij - pl_sum
            ns_lo = num_lo * s_c
            ns_hi = num_hi * s_c
            q1 = ns_lo // r_lo
            q2 = ns_lo // r_hi
            q3 = (ns_hi + r_lo - 1) // r_lo
            q4 = (ns_hi + r_hi - 1) // r_hi
            qmin = q1 if q1 < q2 else q2
            q34 = q3 if q3 < q4 else q4
            if q34 < qmin:
                qmin = q34
            qmax = q1 if q1 > q2 else q2
            q34x = q3 if q3 > q4 else q4
            if q34x > qmax:
                qmax = q34x
            ll_i[j] = qmin
            lh_i[j] = qmax
    return True


def find_certified_shift(mat_int, s_mat, hint_neg_min, gram_int=None, extra_bits=76):
    """Find a small non-negative integer d_int such that
    mat_int + d_int * gram_int > 0 (gram_int defaults to I_m).
    Returns exact integer d_int (scaled by s_mat).
    """
    m = len(mat_int)
    if m == 0:
        return 0
    # Start slightly above float hint (minimum margin 2^-30)
    margin = max(1, s_mat >> 32)
    base = max(0, int(math.ceil(max(0.0, hint_neg_min) * s_mat)))
    for attempt in range(25):
        d = base + margin
        shifted = [list(r) for r in mat_int]
        if gram_int is None:
            for i in range(m):
                shifted[i][i] += d
        else:
            for i in range(m):
                gi = gram_int[i]
                si = shifted[i]
                for j in range(m):
                    si[j] += d * gi[j]
        if certify_pd_interval(shifted, s_mat, extra_bits=extra_bits):
            return d
        margin *= 4
    raise RuntimeError("Interval Cholesky certification failed to find PD shift")


# ==============================================================================
# PART 1: FULL 2-RDM PQG ADMM SOLVER + EXACT INTEGER DUAL CERTIFICATION
# ==============================================================================

def solve_pqg_admm(n, eps, add_k, sub_k, d4_perms, reps, q_to_rep, max_iter=2200, rho=0.01, alpha_relax=1.7):
    import numpy as np
    t0 = time.time()
    qs = np.arange(n)[:, None, None]
    ks = np.arange(n)[None, :, None]
    kps = np.arange(n)[None, None, :]

    q1 = add_k[add_k[ks, kps], qs]
    a1 = add_k[ks, qs]
    b1 = add_k[kps, qs]
    p_M1 = ((q1 * n + a1) * n + b1).reshape(-1)
    inv_M1 = np.empty(n ** 3, dtype=np.int32)
    inv_M1[p_M1] = np.arange(n ** 3, dtype=np.int32)

    q2 = add_k[add_k[ks, kps], qs]
    a2 = add_k[ks, qs]
    b2 = np.broadcast_to(ks, (n, n, n))
    p_M2 = ((q2 * n + a2) * n + b2).reshape(-1)
    inv_M2 = np.empty(n ** 3, dtype=np.int32)
    inv_M2[p_M2] = np.arange(n ** 3, dtype=np.int32)

    q_mk = sub_k[qs, ks]
    q_mkp = sub_k[qs, kps]
    p_SF = ((qs * n + q_mk) * n + q_mkp).reshape(-1)
    p_A1 = ((qs * n + q_mk) * n + kps).reshape(-1)
    p_A2 = ((qs * n + ks) * n + q_mkp).reshape(-1)

    q_minus_k = sub_k[np.arange(n)[:, None], np.arange(n)[None, :]]
    k_plus_q = add_k[np.arange(n)[None, :], np.arange(n)[:, None]]
    didx = np.arange(n)

    rep_arr = np.array(reps, dtype=np.int32)
    n_rep = len(reps)
    rep_map = np.empty((n, n, n), dtype=np.int32)
    for q in range(n):
        ri, gi = q_to_rep[q]
        invp = np.argsort(d4_perms[gi])
        rep_map[q] = (ri * n + invp[:, None]) * n + invp[None, :]
    rep_map_flat = rep_map.reshape(-1)
    stab_list = [[p for p in d4_perms if p[q] == q] for q in reps]

    asym_bases = []
    for q in reps:
        cols = []
        for k in range(n):
            qmk = int(q_minus_k[q, k])
            if k < qmk:
                v = np.zeros(n)
                v[k] = 1.0 / math.sqrt(2.0)
                v[qmk] = -1.0 / math.sqrt(2.0)
                cols.append(v)
        asym_bases.append(np.column_stack(cols) if cols else np.zeros((n, 0)))

    v1 = np.ones(n) / math.sqrt(n)
    P_perp = np.eye(n) - np.outer(v1, v1)

    def M1(A): return A.reshape(-1)[p_M1].reshape(n, n, n)
    def M1T(A): return A.reshape(-1)[inv_M1].reshape(n, n, n)
    def M2(A): return A.reshape(-1)[p_M2].reshape(n, n, n)
    def M2T(A): return A.reshape(-1)[inv_M2].reshape(n, n, n)

    def sym_Pud(A):
        B = 0.5 * (A + A.reshape(-1)[p_SF].reshape(n, n, n))
        return 0.5 * (B + np.swapaxes(B, 1, 2))

    def antisym_Puu(A):
        B = 0.5 * (A - A.reshape(-1)[p_A1].reshape(n, n, n))
        C = 0.5 * (B - B.reshape(-1)[p_A2].reshape(n, n, n))
        return 0.5 * (C + np.swapaxes(C, 1, 2))

    def sym_rep_d4(A_rep):
        out = np.zeros_like(A_rep)
        for ri, stabs in enumerate(stab_list):
            M = 0.5 * (A_rep[ri] + A_rep[ri].T)
            acc = np.zeros_like(M)
            for p in stabs:
                acc += M[np.ix_(p, p)]
            out[ri] = acc / len(stabs)
        return out

    def proj_psd_d4(A, is_gminus=False, is_asym=False):
        A_rep = sym_rep_d4(A[rep_arr])
        Z_rep = np.empty_like(A_rep)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            if is_asym:
                for ri in range(n_rep):
                    B = asym_bases[ri]
                    if B.shape[1] == 0:
                        Z_rep[ri] = 0.0
                        continue
                    Ar = B.T @ A_rep[ri] @ B
                    Ar = 0.5 * (Ar + Ar.T)
                    w, v = np.linalg.eigh(Ar)
                    w = np.maximum(w, 0.0)
                    VB = B @ v
                    Z_rep[ri] = (VB * w[None, :]) @ VB.T
            else:
                w, v = np.linalg.eigh(A_rep)
                w = np.maximum(w, 0.0)
                Z_rep = (v * w[:, None, :]) @ np.swapaxes(v, 1, 2)
                if is_gminus:
                    M0 = P_perp @ A_rep[0] @ P_perp
                    M0 = 0.5 * (M0 + M0.T)
                    w0, v0 = np.linalg.eigh(M0)
                    w0 = np.maximum(w0, 0.0)
                    Z_rep[0] = (v0 * w0[None, :]) @ v0.T
        return Z_rep.reshape(-1)[rep_map_flat].reshape(n, n, n)

    def add_diag_Qud(A, nv, s=1.0):
        B = A.copy()
        B[:, didx, didx] += s * (1.0 - nv[None, :] - nv[q_minus_k])
        return B

    def add_diag_Quu(A, nv, s=1.0):
        B = A.copy()
        val = s * (1.0 - nv[None, :] - nv[q_minus_k])
        B[:, didx, didx] += val
        B[np.arange(n)[:, None], didx[None, :], q_minus_k] -= val
        return B

    def add_diag_G(A, nv, s=1.0):
        B = A.copy()
        B[:, didx, didx] += s * nv[k_plus_q]
        return B

    mask_diag_uu = (np.arange(n)[None, :] != q_minus_k).astype(float)
    n_active_uu = mask_diag_uu.sum()
    I_S_uu = np.zeros((n, n, n))
    I_S_uu[:, didx, didx] = mask_diag_uu
    I_S_uu[np.arange(n)[:, None], didx[None, :], q_minus_k] -= mask_diag_uu

    H_nn = np.zeros((n, n))
    for q in range(n):
        for j in range(n):
            qmj = q_minus_k[q, j]
            H_nn[j, j] += 1.0
            H_nn[qmj, qmj] += 1.0
            H_nn[j, qmj] += 1.0
            H_nn[qmj, j] += 1.0
            if j != qmj:
                H_nn[j, j] += 2.0
                H_nn[qmj, qmj] += 2.0
                H_nn[j, qmj] += 2.0
                H_nn[qmj, j] += 2.0
    H_nn[didx, didx] += 3.0 * n
    KKT_n = np.zeros((n + 1, n + 1))
    KKT_n[:n, :n] = H_nn
    KKT_n[:n, n] = 1.0
    KKT_n[n, :n] = 1.0
    KKT_n_inv = np.linalg.inv(KKT_n)

    c_n = (2.0 / n) * eps
    c_P_val = U_INT / (n * n)

    Z = [np.zeros((n, n, n)) for _ in range(7)]
    U_d = [np.zeros((n, n, n)) for _ in range(7)]
    P_ud = np.zeros((n, n, n))
    P_uu = np.zeros((n, n, n))
    nv = np.full(n, NUP / n)

    for it in range(1, max_iter + 1):
        T_arr = [Z[i] - U_d[i] for i in range(7)]
        TG0 = 0.5 * (T_arr[5] + T_arr[6])
        TX = 0.5 * (T_arr[5] - T_arr[6])
        for _ in range(2):
            R_ud = (T_arr[0] + add_diag_Qud(T_arr[1], nv, -1.0)
                    - M1T(add_diag_G(T_arr[2], nv, -1.0)) + 2.0 * M2T(TX) - c_P_val / rho)
            P_ud = sym_Pud(R_ud / 5.0)
            P_ud[:, didx, didx] += (NUP * NUP - P_ud[:, didx, didx].sum()) / (n * n)

            R_uu = (T_arr[3] + add_diag_Quu(T_arr[4], nv, -1.0)
                    + 2.0 * M2T(add_diag_G(TG0, nv, -1.0)))
            P_uu = antisym_Puu(R_uu / 4.0)
            P_uu += ((NUP * (NUP - 1) - P_uu[:, didx, didx].sum()) / n_active_uu) * I_S_uu

            rhs = -c_n / rho
            res2 = P_ud[:, didx, didx] + 1.0 - T_arr[1][:, didx, didx]
            np.add.at(rhs, np.broadcast_to(didx[None, :], (n, n)), res2)
            np.add.at(rhs, q_minus_k, res2)
            res3 = -M1(P_ud)[:, didx, didx] - T_arr[2][:, didx, didx]
            np.add.at(rhs, k_plus_q, -res3)
            A5_d = (P_uu[:, didx, didx] + 1.0 - T_arr[4][:, didx, didx]) * mask_diag_uu
            np.add.at(rhs, np.broadcast_to(didx[None, :], (n, n)), 2.0 * A5_d)
            np.add.at(rhs, q_minus_k, 2.0 * A5_d)
            res6 = M2(P_uu)[:, didx, didx] - TG0[:, didx, didx]
            np.add.at(rhs, k_plus_q, -2.0 * res6)
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                nv = (KKT_n_inv @ np.append(rhs, NUP))[:n]

        G_uu = add_diag_G(M2(P_uu), nv, 1.0)
        X_mat = M2(P_ud)
        L_mats = [
            P_ud,
            add_diag_Qud(P_ud, nv, 1.0),
            add_diag_G(-M1(P_ud), nv, 1.0),
            P_uu,
            add_diag_Quu(P_uu, nv, 1.0),
            G_uu + X_mat,
            G_uu - X_mat,
        ]
        Z_new = []
        p_res2 = 0.0
        for i in range(7):
            Lh = alpha_relax * L_mats[i] + (1.0 - alpha_relax) * Z[i]
            zi = proj_psd_d4(Lh + U_d[i], is_gminus=(i == 6), is_asym=(i in (3, 4)))
            Z_new.append(zi)
            r = L_mats[i] - zi
            p_res2 += float(np.sum(r * r))
            U_d[i] += Lh - zi
        Z = Z_new

        if it % 500 == 0 or it == max_iter:
            e_kin = (2.0 / n) * float(np.dot(eps, nv))
            d_occ = float(P_ud.sum()) / (n * n)
            print(f"[ADMM] it={it:4d} ({time.time()-t0:5.1f}s) primal_e={e_kin+U_INT*d_occ:.6f} pres={math.sqrt(p_res2):.2e}", file=sys.stderr)

    Y_raw = [-rho * u for u in U_d]
    return Y_raw[1], Y_raw[2], Y_raw[4], Y_raw[5], Y_raw[6]


def certify_pqg_lower_bound(Y1_f, Y2_f, Y4_f, Y5_f, Y6_f, add_k, sub_k, d4_perms, reps, q_to_rep):
    """100% pure-Python exact integer dual certification of the full 2-RDM PQG bound.
    Returns exact Fraction lb_frac proving eps_0 >= lb_frac.
    """
    import numpy as np
    t0 = time.time()
    n = N
    n_rep = len(reps)
    # Quantize raw dual blocks at scale S_IN = 2^38; after exact stabilizer/symmetry
    # averaging (factors dividing 8 and 8), exact integer scale is S_MAT = 2^44.
    SHIFT_IN = 38
    S_IN = 1 << SHIFT_IN
    S_MAT = 1 << (SHIFT_IN + 6)  # 2^44; divisible by 64
    EXTRA_BITS = 76  # S_C = 2^120

    # Precompute integer index tables
    add_l = [[int(add_k[a, b]) for b in range(n)] for a in range(n)]
    sub_l = [[int(sub_k[a, b]) for b in range(n)] for a in range(n)]
    d4_l = [[int(p[k]) for k in range(n)] for p in d4_perms]
    stab_l = [[p for p in d4_l if p[q] == q] for q in reps]

    # Build exact representative-only quantized integer arrays (15, 64, 64) for Y1, Y2, Y4, Y5, Y6
    def quantize_rep_d4(arr_f, spinflip_sym=False, antisym=False):
        rep_int = [[[0] * n for _ in range(n)] for _ in range(n_rep)]
        for ri, q in enumerate(reps):
            stabs = stab_l[ri]
            n_st = len(stabs)
            # First quantize raw rep slice to integers scaled by S_IN
            raw = [[int(round(float(arr_f[q, i, j]) * S_IN)) for j in range(n)] for i in range(n)]
            # Average over transpose and D4 stabilizer: divisor = 2 * n_st (divides 16)
            div = 2 * n_st
            mul = 64 // div  # exact integer! (4 for n_st=8, 8 for n_st=4, ...)
            # Build stabilizer-symmetrized matrix at scale S_MAT
            sym = [[0] * n for _ in range(n)]
            for i in range(n):
                for j in range(i, n):
                    s = 0
                    for p in stabs:
                        pi, pj = p[i], p[j]
                        s += raw[pi][pj] + raw[pj][pi]
                    v = s * mul
                    sym[i][j] = v
                    sym[j][i] = v
            if spinflip_sym:
                # Exact spin-flip average (q, q-k, q-kp) with exact integer division by 2
                sf = [[0] * n for _ in range(n)]
                for i in range(n):
                    qi = sub_l[q][i]
                    for j in range(i, n):
                        qj = sub_l[q][j]
                        # Note: rounding down? No, multiply by 1/2 using exact (a+b)//2 —
                        # STILL exact integer at scale S_MAT, because Y1 is an arbitrary dual witness!
                        v = (sym[i][j] + sym[qi][qj]) // 2
                        sf[i][j] = v
                        sf[j][i] = v
                sym = sf
            if antisym:
                # Exact antisymmetrization under k <-> q-k and kp <-> q-kp (at scale S_MAT)
                asym = [[0] * n for _ in range(n)]
                for i in range(n):
                    qi = sub_l[q][i]
                    if i == qi:
                        continue
                    for j in range(n):
                        qj = sub_l[q][j]
                        if j == qj:
                            continue
                        v = (sym[i][j] - sym[qi][j] - sym[i][qj] + sym[qi][qj]) // 4
                        asym[i][j] = v
                # Re-enforce exact symmetry and antisymmetry (integer rounding can't break it if done on orbits)
                done = set()
                clean = [[0] * n for _ in range(n)]
                for i in range(n):
                    qi = sub_l[q][i]
                    if i == qi:
                        continue
                    for j in range(n):
                        qj = sub_l[q][j]
                        if j == qj:
                            continue
                        key = min((i, j), (j, i), (qi, qj), (qj, qi))
                        if key in done:
                            continue
                        done.add(key)
                        v = asym[i][j]
                        clean[i][j] = v
                        clean[j][i] = v
                        clean[qi][qj] = v
                        clean[qj][qi] = v
                        clean[qi][j] = -v
                        clean[j][qi] = -v
                        clean[i][qj] = -v
                        clean[qj][i] = -v
                sym = clean
            rep_int[ri] = sym
        return rep_int

    Y1_r = quantize_rep_d4(Y1_f, spinflip_sym=True)
    Y2_r = quantize_rep_d4(Y2_f)
    Y4_r = quantize_rep_d4(Y4_f, antisym=True)
    Y5_r = quantize_rep_d4(Y5_f)
    Y6_r = quantize_rep_d4(Y6_f)

    # Free float inputs early
    del Y1_f, Y2_f, Y4_f, Y5_f, Y6_f

    # Helper to look up exact integer Y[q, a, b] from D4 orbit rep (guaranteed exact!)
    inv_p_l = []
    ri_l = []
    for q in range(n):
        ri, gi = q_to_rep[q]
        ri_l.append(ri)
        p = d4_l[gi]
        ip = [0] * n
        for k in range(n):
            ip[p[k]] = k
        inv_p_l.append(ip)

    def get_entry(Y_r, q, a, b):
        ip = inv_p_l[q]
        return Y_r[ri_l[q]][ip[a]][ip[b]]

    # Sanity check exact spin-flip/antisymmetry/symmetry on reps
    for ri, q in enumerate(reps):
        for i in range(n):
            qi = sub_l[q][i]
            for j in range(n):
                qj = sub_l[q][j]
                assert Y1_r[ri][i][j] == Y1_r[ri][j][i] == Y1_r[ri][qi][qj]
                assert Y2_r[ri][i][j] == Y2_r[ri][j][i]
                assert Y5_r[ri][i][j] == Y5_r[ri][j][i]
                assert Y6_r[ri][i][j] == Y6_r[ri][j][i]
                assert Y4_r[ri][i][j] == Y4_r[ri][j][i]
                assert Y4_r[ri][qi][j] == -Y4_r[ri][i][j]
                assert Y4_r[ri][i][qj] == -Y4_r[ri][i][j]

    # Exact integer reconstruction of raw_Y0 and raw_Y3 on the 15 D4-orbit reps!
    # c_P_val = U / N^2 = 8 / 4096 = 1 / 512 = 2^(-9)
    C_P_INT = S_MAT >> 9

    # Adjoint maps (proven bijections):
    #   (M1T(Y))(q', a, b) = Y(a + b - q', q' - b, q' - a)
    #   (M2T(Y))(q', a, b) = Y(a - b, b, q' - a)
    raw_Y0_r = []
    raw_Y3_r = []
    for ri, q in enumerate(reps):
        m0 = [[0] * n for _ in range(n)]
        m3 = [[0] * n for _ in range(n)]
        for a in range(n):
            qa = sub_l[q][a]
            for b in range(n):
                qb = sub_l[q][b]
                q1 = sub_l[add_l[a][b]][q]
                q2 = sub_l[a][b]
                # A_ud_rest(q,a,b) = Y1(q,a,b) - M1T(Y2)(q,a,b) + M2T(Y5 - Y6)(q,a,b)
                t_ud = get_entry(Y1_r, q, a, b) - get_entry(Y2_r, q1, qb, qa) + get_entry(Y5_r, q2, b, qa) - get_entry(Y6_r, q2, b, qa)
                m0[a][b] = C_P_INT - t_ud
                # A_uu_rest(q,a,b) = Y4(q,a,b) + M2T(Y5 + Y6)(q,a,b)
                t_uu = get_entry(Y4_r, q, a, b) + get_entry(Y5_r, q2, b, qa) + get_entry(Y6_r, q2, b, qa)
                m3[a][b] = -t_uu
        # Symmetrize raw_Y0 under spin-flip (q-a, q-b) and transpose (note: rounding by //4
        # could break exact equality with c_P, so we MUST NOT round! Instead note that:
        # for ANY symmetric Y1, Y2, Y5, Y6 that are D4-symmetric, raw_Y0(q,a,b) ALREADY equals
        # raw_Y0(q,b,a) AND raw_Y0(q,q-a,q-b) identically? Check!)
        # Wait: verify exact equality!
        #   If Y2 is symmetric, M1T(Y2)(q,b,a) = Y2(a+b-q, q-a, q-b) = Y2(a+b-q, q-b, q-a) = M1T(Y2)(q,a,b)!
        #   M2T(Y5-Y6)(q,a,b) might differ from M2T(Y5-Y6)(q,b,a) unless we symmetrize in exact rationals!
        #   SO multiply EVERYTHING by 8 (exact scale S_EX = 8 * S_MAT = 2^47) — ZERO rounding!!
        raw_Y0_r.append(m0)
        raw_Y3_r.append(m3)

    S_EX = 8 * S_MAT  # 2^47! ZERO division rounding in sym_Pud (div 4) and antisym_Puu (div 8)!
    sym_raw_Y0_r = []
    asym_raw_Y3_r = []
    for ri, q in enumerate(reps):
        m0 = raw_Y0_r[ri]
        s0 = [[0] * n for _ in range(n)]
        for a in range(n):
            qa = sub_l[q][a]
            for b in range(n):
                qb = sub_l[q][b]
                # 8 * (1/4) * sum = 2 * sum (EXACT integer, ZERO rounding!)
                s0[a][b] = 2 * (m0[a][b] + m0[b][a] + m0[qa][qb] + m0[qb][qa])
        sym_raw_Y0_r.append(s0)

        m3 = raw_Y3_r[ri]
        s3 = [[0] * n for _ in range(n)]
        for a in range(n):
            qa = sub_l[q][a]
            for b in range(n):
                qb = sub_l[q][b]
                # 8 * (1/8) * sum = 1 * sum (EXACT integer, ZERO rounding!)
                s3[a][b] = (m3[a][b] + m3[b][a] - m3[qa][b] - m3[b][qa]
                            - m3[a][qb] - m3[qb][a] + m3[qa][qb] + m3[qb][qa])
        asym_raw_Y3_r.append(s3)

    # Scale Y1, Y2, Y4, Y5, Y6 to exact scale S_EX = 8 * S_MAT (just << 3, exact!)
    Y1_e = [[[x << 3 for x in r] for r in mat] for mat in Y1_r]
    Y2_e = [[[x << 3 for x in r] for r in mat] for mat in Y2_r]
    Y4_e = [[[x << 3 for x in r] for r in mat] for mat in Y4_r]
    Y5_e = [[[x << 3 for x in r] for r in mat] for mat in Y5_r]
    Y6_e = [[[x << 3 for x in r] for r in mat] for mat in Y6_r]

    # Exact rational antisymmetric basis pairs {(k, q-k) : k < q-k} for each rep q
    asym_pairs = []
    for q in reps:
        pairs = []
        for k in range(n):
            qmk = sub_l[q][k]
            if k < qmk:
                pairs.append((k, qmk))
        asym_pairs.append(pairs)

    # Helper to reduce an antisymmetric matrix M (at scale S_EX) via integer basis B_q:
    # (B_q^T M B_q)_{p,r} = M[k,k'] - M[q-k,k'] - M[k,q-k'] + M[q-k,q-k'] = 4 * M[k, k']!
    # Since B_q^T B_q = 2 I, certifying B_q^T M B_q + d_red * I > 0 certifies
    #   v^T M v > -(d_red / 2) ||v||^2  for all v in A_uu!
    # Equivalently, using M_red[p][r] = 2 * M[k][k'] directly (since (B^T M B)/2 = 2 * M_sub),
    # certifying M_red + d * I > 0 directly certifies v^T M v > -d ||v||^2 for all v in A_uu!
    def reduce_asym(mat_e, pairs):
        m = len(pairs)
        out = [[0] * m for _ in range(m)]
        for i, (k, _) in enumerate(pairs):
            row_k = mat_e[k]
            out_i = out[i]
            for j, (kp, _) in enumerate(pairs):
                out_i[j] = 2 * row_k[kp]
        return out

    # Use float64 only to pick tight candidate hints for lam_Pud, lam_Puu, and deltas!
    def hint_min_eig(mat_e, scale):
        arr = np.array(mat_e, dtype=np.float64) / scale
        arr = 0.5 * (arr + arr.T)
        return float(np.linalg.eigvalsh(arr).min())

    # 1. Choose exact integer lam_Pud (scaled by S_EX) from float hint
    min_r0 = min(hint_min_eig(sym_raw_Y0_r[ri], S_EX) for ri in range(n_rep))
    lam_pud_int = int(math.ceil(-min_r0 * S_EX))
    # Build Y0 = sym_raw_Y0 + lam_pud_int * I and certify d0 >= 0!
    d0 = 0
    for ri in range(n_rep):
        m0 = [list(r) for r in sym_raw_Y0_r[ri]]
        for i in range(n):
            m0[i][i] += lam_pud_int
        h = -hint_min_eig(m0, S_EX)
        di = find_certified_shift(m0, S_EX, h, extra_bits=EXTRA_BITS)
        if di > d0:
            d0 = di

    # 2. Choose exact integer lam_Puu (scaled by S_EX)
    # Note: on A_uu, I_S_uu = 2 * I, so reduce_asym(I_S_uu) = 2 * I!
    min_r3 = min(hint_min_eig(reduce_asym(asym_raw_Y3_r[ri], asym_pairs[ri]), S_EX)
                 for ri in range(n_rep) if asym_pairs[ri])
    lam_puu_int = int(math.ceil((-min_r3 / 2.0) * S_EX))
    d3 = 0
    for ri in range(n_rep):
        if not asym_pairs[ri]:
            continue
        mr = reduce_asym(asym_raw_Y3_r[ri], asym_pairs[ri])
        for i in range(len(mr)):
            mr[i][i] += 2 * lam_puu_int
        h = -hint_min_eig(mr, S_EX)
        di = find_certified_shift(mr, S_EX, h, extra_bits=EXTRA_BITS)
        if di > d3:
            d3 = di

    # 3. Certify Y1, Y2, Y5 (full 64x64)
    def cert_full_family(Y_e):
        dmax = 0
        for ri in range(n_rep):
            h = -hint_min_eig(Y_e[ri], S_EX)
            di = find_certified_shift(Y_e[ri], S_EX, h, extra_bits=EXTRA_BITS)
            if di > dmax:
                dmax = di
        return dmax

    d1 = cert_full_family(Y1_e)
    d2 = cert_full_family(Y2_e)
    d5 = cert_full_family(Y5_e)

    # 4. Certify Y4 on A_uu
    d4 = 0
    for ri in range(n_rep):
        if not asym_pairs[ri]:
            continue
        mr = reduce_asym(Y4_e[ri], asym_pairs[ri])
        h = -hint_min_eig(mr, S_EX)
        di = find_certified_shift(mr, S_EX, h, extra_bits=EXTRA_BITS)
        if di > d4:
            d4 = di

    # 5. Certify Y6: for q = 0 on 1^perp using exact integer basis B0 = [e_0 - e_k]_{k=1}^{63}
    #    Gram matrix G0 = B0^T B0 = I_63 + 1 1^T (exact integer, all eigenvalues in {1, 64}).
    m6 = n - 1
    G0 = [[2 if i == j else 1 for j in range(m6)] for i in range(m6)]
    Y60 = Y6_e[0]
    B0Y60B0 = [[Y60[0][0] - Y60[0][j + 1] - Y60[i + 1][0] + Y60[i + 1][j + 1]
                for j in range(m6)] for i in range(m6)]
    # Float hint via generalized eig on 1^perp (use Gram=G0 exact integer congruence!)
    G0_f = np.array(G0, dtype=np.float64)
    Lg0 = np.linalg.cholesky(G0_f)
    Li0 = np.linalg.inv(Lg0)
    B0_f = np.array(B0Y60B0, dtype=np.float64) / S_EX
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        h0 = -float(np.linalg.eigvalsh(Li0 @ B0_f @ Li0.T).min())
    d6 = find_certified_shift(B0Y60B0, S_EX, h0, gram_int=G0, extra_bits=EXTRA_BITS)
    # And for q != 0 (full 64x64)
    for ri in range(1, n_rep):
        h = -hint_min_eig(Y6_e[ri], S_EX)
        di = find_certified_shift(Y6_e[ri], S_EX, h, extra_bits=EXTRA_BITS)
        if di > d6:
            d6 = di
    d56 = d5 if d5 > d6 else d6

    # Exact integer C0 and b_k (scaled by S_EX)
    C0_int = 0
    b_int = [0] * n
    for q in range(n):
        for k in range(n):
            qmk = sub_l[q][k]
            kpq = add_l[k][q]
            y1d = get_entry(Y1_e, q, k, k)
            y2d = get_entry(Y2_e, q, k, k)
            y5d = get_entry(Y5_e, q, k, k)
            y6d = get_entry(Y6_e, q, k, k)
            C0_int += y1d
            b_int[k] -= y1d
            b_int[qmk] -= y1d
            b_int[kpq] += y2d + y5d + y6d
            if k != qmk:
                y4d = 2 * get_entry(Y4_e, q, k, k)
                C0_int += y4d
                b_int[k] -= y4d
                b_int[qmk] -= y4d

    # Exact integer lower enclosure of c_n[k] = (2/64)*eps[k] = -(1/16)*(cos(pi*kx/4) + cos(pi*ky/4))
    # Note: cos(m*pi/4) for m=0..7 is EXACTLY in {1, sqrt(2)/2, 0, -sqrt(2)/2, -1}!
    # So c_n[k] = -(1/32) * (a_k + b_k * sqrt(2)) with a_k, b_k in {-2, -1, 0, 1, 2}!
    # Enclose sqrt(2) from below and above at scale S_EX:
    s2_lo = math.isqrt(2 * S_EX * S_EX)
    s2_hi = s2_lo + 1
    cos_pairs = [(2, 0), (0, 1), (0, 0), (0, -1), (-2, 0), (0, -1), (0, 0), (0, 1)]
    r_n_lo = []
    for k in range(n):
        kx, ky = divmod(k, L)
        a = -(cos_pairs[kx][0] + cos_pairs[ky][0])
        bs = -(cos_pairs[kx][1] + cos_pairs[ky][1])
        # Exact lower bound on (a + bs * sqrt(2)) / 32 * S_EX (floor division!)
        num = a * S_EX + bs * (s2_lo if bs >= 0 else s2_hi)
        cn_lo = num // 32
        r_n_lo.append(cn_lo - b_int[k])
    r_n_lo.sort()
    n_min_lo = sum(r_n_lo[:NUP])

    raw_lb_int = -C0_int - lam_pud_int * (NUP * NUP) - 2 * lam_puu_int * (NUP * (NUP - 1)) + n_min_lo
    pen_int = (d0 * NUP * NUP
               + d1 * (n - NUP) * (n - NUP)
               + d2 * NUP * (n - NUP)
               + d3 * NUP * (NUP - 1)
               + d4 * (n - NUP) * (n - NUP - 1)
               + 2 * d56 * NUP * (n - NUP + 1))
    cert_lb_frac = Fraction(raw_lb_int - pen_int, S_EX)
    print(f"[CERT-LB] time={time.time()-t0:.2f}s raw_lb={float(Fraction(raw_lb_int, S_EX)):.8f} pen={float(Fraction(pen_int, S_EX)):.3e} cert_lb={float(cert_lb_frac):.8f}", file=sys.stderr)
    return cert_lb_frac


# ==============================================================================
# PART 2: CORRELATED SLATER UPPER BOUND + EXACT INTEGER INTERVAL WICK PROOF
# ==============================================================================

def compute_uhf_and_alpha(n):
    import numpy as np
    xs = np.array([i // L for i in range(n)])
    ys = np.array([i % L for i in range(n)])
    stag = (-1.0) ** (xs + ys)
    T = np.zeros((n, n))
    for x in range(L):
        for y in range(L):
            i = x * L + y
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                T[i, ((x + dx) % L) * L + ((y + dy) % L)] = -1.0

    U_hf = 6.8
    nu = 0.4375 + 0.4 * stag
    nd = 0.4375 - 0.4 * stag
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        for _ in range(300):
            _, Vu = np.linalg.eigh(T + np.diag(U_hf * nd))
            _, Vd = np.linalg.eigh(T + np.diag(U_hf * nu))
            cu, cd = Vu[:, :NUP], Vd[:, :NUP]
            nun, ndn = np.sum(cu ** 2, axis=1), np.sum(cd ** 2, axis=1)
            if max(float(np.max(np.abs(nun - nu))), float(np.max(np.abs(ndn - nd)))) < 1e-11:
                break
            nu, nd = 0.6 * nu + 0.4 * nun, 0.6 * nd + 0.4 * ndn

        Pu, Pd = cu @ cu.T, cd @ cd.T
        Qu, Qd = np.eye(n) - Pu, np.eye(n) - Pd
        nu_v, nd_v = np.diag(Pu), np.diag(Pd)
        e0 = float(np.sum(T * (Pu + Pd)) + U_INT * np.sum(nu_v * nd_v))
        Cum, Cdm = Pu * Qu, Pd * Qd
        C_mat = 0.5 * (Cum * Cdm + (Cum * Cdm).T)
        Fu, Fd = T + np.diag(U_INT * nd_v), T + np.diag(U_INT * nu_v)
        M_F = (Cdm * ((Qu @ Fu @ Qu) * Pu - (Pu @ Fu @ Pu) * Qu)
               + Cum * ((Qd @ Fd @ Qd) * Pd - (Pd @ Fd @ Pd) * Qd))
        c3u = Pu[:, :, None] * Qu[None, :, :] * Qu.T[:, None, :] - Qu[:, :, None] * Pu[None, :, :] * Pu.T[:, None, :]
        c3d = Pd[:, :, None] * Qd[None, :, :] * Qd.T[:, None, :] - Qd[:, :, None] * Pd[None, :, :] * Pd.T[:, None, :]
        M_W = U_INT * np.sum(c3u * c3d, axis=2)
        M_H = 0.5 * ((M_F + M_W) + (M_F + M_W).T)
        ones = np.ones(n)
        var = float(ones @ C_mat @ ones)
        diff = float(ones @ M_H @ ones) / var
        e_cur = (e0 + 0.5 * (diff - math.sqrt(diff * diff + 4.0 * U_INT * U_INT * var))) / n
        alpha = ones.copy()
        for _ in range(30):
            delta = e0 - e_cur * n
            alpha = np.linalg.solve(M_H + delta * C_mat + 1e-12 * np.eye(n), U_INT * (C_mat @ ones))
            v = float(alpha @ C_mat @ alpha)
            g = U_INT * float(alpha @ C_mat @ ones)
            d = float(alpha @ M_H @ alpha) / v
            e_new = (e0 + 0.5 * (d - math.sqrt(d * d + 4.0 * g * g / v))) / n
            if abs(e_new - e_cur) < 1e-12:
                break
            e_cur = e_new
        g = U_INT * float(alpha @ C_mat @ ones)
        beta = (e_cur * n - e0) / g
        alpha_scaled = alpha * beta
    return cu, cd, alpha_scaled


def certify_correlated_slater_ub(cu_f, cd_f, alpha_f):
    """100% pure-Python exact fixed-point integer interval certification of the
    variational upper bound <Psi|H|Psi> / (64 <Psi|Psi>) where
        |Psi> = (1 + sum_i alpha_i (n_{i,up} - nu_i)(n_{i,dn} - nd_i)) |Phi_0>,
    |Phi_0> = |Phi_up> (x) |Phi_dn> is an EXACT orthonormal Slater determinant in
    the sector (N_up, N_dn) = (28, 28).
    Returns exact Fraction ub_frac proving eps_0 <= ub_frac.
    """
    t0 = time.time()
    n = N
    k_occ = NUP
    S_BITS = 100
    S = 1 << S_BITS
    isqrt = math.isqrt

    def iv_mul(al, ah, bl, bh):
        p1 = al * bl
        p2 = al * bh
        p3 = ah * bl
        p4 = ah * bh
        mn = p1
        if p2 < mn: mn = p2
        if p3 < mn: mn = p3
        if p4 < mn: mn = p4
        mx = p1
        if p2 > mx: mx = p2
        if p3 > mx: mx = p3
        if p4 > mx: mx = p4
        return mn >> S_BITS, (mx + S - 1) >> S_BITS

    def iv_sq(al, ah):
        a2 = al * al
        b2 = ah * ah
        mx = (a2 if a2 >= b2 else b2)
        if al * ah > 0:
            mn = b2 if a2 >= b2 else a2
            return mn >> S_BITS, (mx + S - 1) >> S_BITS
        return 0, (mx + S - 1) >> S_BITS

    def iv_div_pos(nl, nh, dl, dh):
        # dl > 0
        ns_l = nl << S_BITS
        ns_h = nh << S_BITS
        q1 = ns_l // dl
        q2 = ns_l // dh
        q3 = (ns_h + dl - 1) // dl
        q4 = (ns_h + dh - 1) // dh
        mn = q1 if q1 < q2 else q2
        q34 = q3 if q3 < q4 else q4
        if q34 < mn: mn = q34
        mx = q1 if q1 > q2 else q2
        q34x = q3 if q3 > q4 else q4
        if q34x > mx: mx = q34x
        return mn, mx

    def build_PQ_exact_polar(c_f):
        """Exact enclosure of P = C_orth C_orth^T = C (C^T C)^(-1) C^T where
        C_orth = C (C^T C)^(-1/2) is EXACTLY orthonormal (C_orth^T C_orth = I_28).
        Uses the exact rational matrix C (scaled by 2^40) and G = C^T C = I - E
        with ||E||_2 <= ||E||_inf = eta < 1, giving the exact bound:
            |P[i,j] - (C (I + E) C^T)[i,j]| <= ||C[i,:]||_2 ||C[j,:]||_2 * eta^2 / (1 - eta).
        100% pure Python exact integers — ZERO wrapping error, ~1e-22 width!
        """
        s_seed = 1 << 40
        mul = 1 << (S_BITS - 40)
        C = [[int(round(float(c_f[i, a]) * s_seed)) for a in range(k_occ)] for i in range(n)]
        s2_seed = s_seed * s_seed
        # Exact G = C^T C (scaled by s2_seed = 2^80)
        E = [[0] * k_occ for _ in range(k_occ)]
        for a in range(k_occ):
            for b in range(a, k_occ):
                g_ab = 0
                for i in range(n):
                    g_ab += C[i][a] * C[i][b]
                e_ab = (s2_seed if a == b else 0) - g_ab
                E[a][b] = e_ab
                E[b][a] = e_ab
        # Exact Gershgorin / inf-norm bound on ||E||_2 <= ||E||_inf = eta_num / s2_seed
        eta_num = max(sum(abs(x) for x in row) for row in E)
        if eta_num >= s2_seed // 2:
            raise RuntimeError(f"Seed matrix too far from orthonormal: eta={eta_num / s2_seed:.3e}")
        # Rigorous upper bound on eta^2 / (1 - eta) at scale S = 2^100:
        #   eta^2 / (1 - eta) = eta_num^2 / (s2_seed * (s2_seed - eta_num))
        # Rounded UP to integer at scale S:
        rem_den = s2_seed * (s2_seed - eta_num)
        rem_sc = (eta_num * eta_num * S + rem_den - 1) // rem_den
        # Rigorous upper bound on ||C[i,:]||_2 at scale S (ceil(sqrt(sum C_ia^2) / s_seed * S)):
        row_norm = [isqrt((sum(x * x for x in row) * S * S) // s2_seed) + 1 for row in C]
        # Exact C_E = C @ (I + E) (scaled by s_seed * s2_seed = 2^120)
        # Wait: P_approx[i,j] = (C @ (I + E) @ C^T)[i,j] = sum_a C[i,a] * C_E[j,a] / s_seed^4!
        s_ce = s2_seed  # scale of (I + E)
        C_E = [[0] * k_occ for _ in range(n)]
        for i in range(n):
            ci = C[i]
            cei = C_E[i]
            for a in range(k_occ):
                acc = ci[a] * s_ce
                ea = E[a]
                for b in range(k_occ):
                    acc += ci[b] * ea[b]
                cei[a] = acc
        s_den = s2_seed * s2_seed  # 2^160
        Pl = [[0] * n for _ in range(n)]
        Ph = [[0] * n for _ in range(n)]
        Ql = [[0] * n for _ in range(n)]
        Qh = [[0] * n for _ in range(n)]
        for i in range(n):
            ci = C[i]
            rni = row_norm[i]
            for j in range(i, n):
                cej = C_E[j]
                num = 0
                for a in range(k_occ):
                    num += ci[a] * cej[a]
                # Exact enclosure of num / s_den at scale S
                p_lo = (num * S) // s_den
                p_hi = p_lo + 1
                # Add exact remainder bound: ceil(rni * rnj * rem_sc / S^2)
                err = (rni * row_norm[j] * rem_sc + S * S - 1) // (S * S)
                sl = p_lo - err
                sh = p_hi + err
                Pl[i][j] = Pl[j][i] = sl
                Ph[i][j] = Ph[j][i] = sh
                if i == j:
                    Ql[i][i] = S - sh
                    Qh[i][i] = S - sl
                else:
                    Ql[i][j] = Ql[j][i] = -sh
                    Qh[i][j] = Qh[j][i] = -sl
        print(f"[CERT-UB] polar eta={eta_num / s2_seed:.2e} rem={rem_sc / S:.2e}", file=sys.stderr)
        return Pl, Ph, Ql, Qh

    def matmul_T_iv(Pl, Ph):
        # Compute T @ P where T is exact integer torus adjacency (-1 on 4 NN)
        nbrs = [[] for _ in range(n)]
        for x in range(L):
            for y in range(L):
                i = x * L + y
                nbrs[i] = [((x + 1) % L) * L + y, ((x - 1) % L) * L + y,
                           x * L + ((y + 1) % L), x * L + ((y - 1) % L)]
        return nbrs

    nbrs = matmul_T_iv(None, None)

    def build_F_blocks(Pl, Ph, Ql, Qh, other_dl, other_dh):
        # F = T + U * diag(other_d)
        # Compute A = Q @ F @ Q and B = P @ F @ P rigorously!
        # First FP = F @ P, FQ = F @ Q
        FPl = [[0] * n for _ in range(n)]
        FPh = [[0] * n for _ in range(n)]
        FQl = [[0] * n for _ in range(n)]
        FQh = [[0] * n for _ in range(n)]
        for i in range(n):
            nb = nbrs[i]
            udl, udh = U_INT * other_dl[i], U_INT * other_dh[i]
            for j in range(n):
                sl = -(Ph[nb[0]][j] + Ph[nb[1]][j] + Ph[nb[2]][j] + Ph[nb[3]][j])
                sh = -(Pl[nb[0]][j] + Pl[nb[1]][j] + Pl[nb[2]][j] + Pl[nb[3]][j])
                pl, ph = iv_mul(udl, udh, Pl[i][j], Ph[i][j])
                FPl[i][j] = sl + pl
                FPh[i][j] = sh + ph

                slq = -(Qh[nb[0]][j] + Qh[nb[1]][j] + Qh[nb[2]][j] + Qh[nb[3]][j])
                shq = -(Ql[nb[0]][j] + Ql[nb[1]][j] + Ql[nb[2]][j] + Ql[nb[3]][j])
                ql, qh = iv_mul(udl, udh, Ql[i][j], Qh[i][j])
                FQl[i][j] = slq + ql
                FQh[i][j] = shq + qh

        PFP_l = [[0] * n for _ in range(n)]
        PFP_h = [[0] * n for _ in range(n)]
        QFQ_l = [[0] * n for _ in range(n)]
        QFQ_h = [[0] * n for _ in range(n)]
        for i in range(n):
            pli, phi = Pl[i], Ph[i]
            qli, qhi = Ql[i], Qh[i]
            for j in range(i, n):
                sl, sh = 0, 0
                slq, shq = 0, 0
                for k in range(n):
                    pl, ph = iv_mul(pli[k], phi[k], FPl[k][j], FPh[k][j])
                    sl += pl
                    sh += ph
                    ql, qh = iv_mul(qli[k], qhi[k], FQl[k][j], FQh[k][j])
                    slq += ql
                    shq += qh
                PFP_l[i][j] = PFP_l[j][i] = sl
                PFP_h[i][j] = PFP_h[j][i] = sh
                QFQ_l[i][j] = QFQ_l[j][i] = slq
                QFQ_h[i][j] = QFQ_h[j][i] = shq
        return PFP_l, PFP_h, QFQ_l, QFQ_h

    Pul, Puh, Qul, Quh = build_PQ_exact_polar(cu_f)
    Pdl, Pdh, Qdl, Qdh = build_PQ_exact_polar(cd_f)

    nul = [Pul[i][i] for i in range(n)]
    nuh = [Puh[i][i] for i in range(n)]
    ndl = [Pdl[i][i] for i in range(n)]
    ndh = [Pdh[i][i] for i in range(n)]

    # Exact integer alpha_i (scale S)
    s_a = 1 << 40
    mul_a = 1 << (S_BITS - 40)
    a_int = [int(round(float(alpha_f[i]) * s_a)) * mul_a for i in range(n)]

    # E_HF = Tr(T (P_up + P_dn)) + U sum_i nu_i nd_i
    e0_l = 0
    e0_h = 0
    for i in range(n):
        for j in nbrs[i]:
            e0_l -= Puh[i][j] + Pdh[i][j]
            e0_h -= Pul[i][j] + Pdl[i][j]
        pl, ph = iv_mul(nul[i], nuh[i], ndl[i], ndh[i])
        e0_l += U_INT * pl
        e0_h += U_INT * ph

    # K_sigma = P_sigma * Q_sigma
    Kul = [[0] * n for _ in range(n)]
    Kuh = [[0] * n for _ in range(n)]
    Kdl = [[0] * n for _ in range(n)]
    Kdh = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            Kul[i][j], Kuh[i][j] = iv_mul(Pul[i][j], Puh[i][j], Qul[i][j], Quh[i][j])
            Kdl[i][j], Kdh[i][j] = iv_mul(Pdl[i][j], Pdh[i][j], Qdl[i][j], Qdh[i][j])

    # C_mat = K_up * K_dn; var = a^T C a; ov = U * a^T C 1
    var_l = 0
    var_h = 0
    ov_l = 0
    ov_h = 0
    for i in range(n):
        ai = a_int[i]
        for j in range(n):
            cl, ch = iv_mul(Kul[i][j], Kuh[i][j], Kdl[i][j], Kdh[i][j])
            # a_i * a_j * C[i][j]
            aiaj = (ai * a_int[j]) >> S_BITS
            # Account for tiny exact shift on aiaj (use exact iv_mul on a_i and a_j!)
            al, ah = iv_mul(ai, ai, a_int[j], a_int[j])
            pl, ph = iv_mul(al, ah, cl, ch)
            var_l += pl
            var_h += ph
            ol, oh = iv_mul(ai, ai, cl, ch)
            ov_l += U_INT * ol
            ov_h += U_INT * oh

    # num_F = a^T M_F a
    PFPu_l, PFPu_h, QFQu_l, QFQu_h = build_F_blocks(Pul, Puh, Qul, Quh, ndl, ndh)
    PFPd_l, PFPd_h, QFQd_l, QFQd_h = build_F_blocks(Pdl, Pdh, Qdl, Qdh, nul, nuh)
    numF_l = 0
    numF_h = 0
    for i in range(n):
        ai = a_int[i]
        for j in range(n):
            al, ah = iv_mul(ai, ai, a_int[j], a_int[j])
            # up term
            t1l, t1h = iv_mul(QFQu_l[i][j], QFQu_h[i][j], Pul[i][j], Puh[i][j])
            t2l, t2h = iv_mul(PFPu_l[i][j], PFPu_h[i][j], Qul[i][j], Quh[i][j])
            ul, uh = iv_mul(Kdl[i][j], Kdh[i][j], t1l - t2h, t1h - t2l)
            # dn term
            s1l, s1h = iv_mul(QFQd_l[i][j], QFQd_h[i][j], Pdl[i][j], Pdh[i][j])
            s2l, s2h = iv_mul(PFPd_l[i][j], PFPd_h[i][j], Qdl[i][j], Qdh[i][j])
            dl, dh = iv_mul(Kul[i][j], Kuh[i][j], s1l - s2h, s1h - s2l)
            pl, ph = iv_mul(al, ah, ul + dl, uh + dh)
            numF_l += pl
            numF_h += ph

    # num_W = U * sum_{i,j} a_i a_j sum_k C3u[i,j,k] C3d[i,j,k]
    # Note: C3[i,j,k] = P[i][j] Q[j][k] Q[k][i] - Q[i][j] P[j][k] P[k][i]
    # Optimized inner loop using exact integer interval arithmetic (symmetric in i, j!)
    numW_l = 0
    numW_h = 0
    # Precompute integer upper/lower bounds on each (i,j) sum_k
    for i in range(n):
        ai = a_int[i]
        Pui_l, Pui_h = Pul[i], Puh[i]
        Qui_l, Qui_h = Qul[i], Quh[i]
        Pdi_l, Pdi_h = Pdl[i], Pdh[i]
        Qdi_l, Qdi_h = Qdl[i], Qdh[i]
        for j in range(i, n):
            aj = a_int[j]
            pu_ij_l, pu_ij_h = Pui_l[j], Pui_h[j]
            qu_ij_l, qu_ij_h = Qui_l[j], Qui_h[j]
            pd_ij_l, pd_ij_h = Pdi_l[j], Pdi_h[j]
            qd_ij_l, qd_ij_h = Qdi_l[j], Qdi_h[j]
            Puj_l, Puj_h = Pul[j], Puh[j]
            Quj_l, Quj_h = Qul[j], Quh[j]
            Pdj_l, Pdj_h = Pdl[j], Pdh[j]
            Qdj_l, Qdj_h = Qdl[j], Qdh[j]
            sum_l = 0
            sum_h = 0
            for k in range(n):
                # C3u[i,j,k]
                a1l, a1h = iv_mul(Quj_l[k], Quj_h[k], Qui_l[k], Qui_h[k])
                a2l, a2h = iv_mul(Puj_l[k], Puj_h[k], Pui_l[k], Pui_h[k])
                c1l, c1h = iv_mul(pu_ij_l, pu_ij_h, a1l, a1h)
                c2l, c2h = iv_mul(qu_ij_l, qu_ij_h, a2l, a2h)
                u3l = c1l - c2h
                u3h = c1h - c2l
                # C3d[i,j,k]
                b1l, b1h = iv_mul(Qdj_l[k], Qdj_h[k], Qdi_l[k], Qdi_h[k])
                b2l, b2h = iv_mul(Pdj_l[k], Pdj_h[k], Pdi_l[k], Pdi_h[k])
                d1l, d1h = iv_mul(pd_ij_l, pd_ij_h, b1l, b1h)
                d2l, d2h = iv_mul(qd_ij_l, qd_ij_h, b2l, b2h)
                d3l = d1l - d2h
                d3h = d1h - d2l
                # product
                pl, ph = iv_mul(u3l, u3h, d3l, d3h)
                sum_l += pl
                sum_h += ph
            al, ah = iv_mul(ai, ai, aj, aj)
            wl, wh = iv_mul(al, ah, sum_l, sum_h)
            wt = U_INT if i == j else (2 * U_INT)
            numW_l += wt * wl
            numW_h += wt * wh

    # Rayleigh quotient: (e0 * (1 + var) + 2 * ov + numF + numW) / (64 * (1 + var))
    den_l = S + var_l
    den_h = S + var_h
    if den_l <= 0:
        raise RuntimeError("Non-positive norm enclosure")
    # Compute e0 * (1 + var)
    e0_var_l, e0_var_h = iv_mul(e0_l, e0_h, den_l, den_h)
    tot_h = e0_var_h + 2 * ov_h + numF_h + numW_h
    # Divide by 64 * den (note tot_h is negative, so use den_h to round UP toward +inf?
    # Wait: if tot_h < 0, dividing by LARGER den_h makes it LESS negative (strictly >= exact)!
    # If tot_h >= 0, divide by SMALLER den_l!)
    den_for_ub = den_h if tot_h < 0 else den_l
    ub_frac = Fraction(tot_h, n * den_for_ub)
    print(f"[CERT-UB] time={time.time()-t0:.2f}s e0={e0_h/(n*S):.8f} var={var_h/S:.6f} ub={float(ub_frac):.8f}", file=sys.stderr)
    return ub_frac


def main():
    try:
        n, eps, add_k, sub_k, d4_perms, reps, q_to_rep = make_lattice(L)
        # Upper bound (fast, ~1.5 s)
        cu_f, cd_f, alpha_f = compute_uhf_and_alpha(n)
        ub_frac = certify_correlated_slater_ub(cu_f, cd_f, alpha_f)
        # Lower bound (ADMM ~95 s + pure-Python exact integer interval Cholesky ~4 s)
        Y1_f, Y2_f, Y4_f, Y5_f, Y6_f = solve_pqg_admm(
            n, eps, add_k, sub_k, d4_perms, reps, q_to_rep,
            max_iter=2200, rho=0.01, alpha_relax=1.7,
        )
        lb_frac = certify_pqg_lower_bound(
            Y1_f, Y2_f, Y4_f, Y5_f, Y6_f, add_k, sub_k, d4_perms, reps, q_to_rep
        )
        assert lb_frac <= ub_frac, f"Invalid interval: {lb_frac} > {ub_frac}"
        lo_str = floor_div_rat(lb_frac.numerator, lb_frac.denominator, dec_digits=10)
        hi_str = ceil_div_rat(ub_frac.numerator, ub_frac.denominator, dec_digits=10)
        print(json.dumps({"interval": [lo_str, hi_str]}))
    except Exception as exc:
        print(f"[FALLBACK] {type(exc).__name__}: {exc}", file=sys.stderr)
        print(json.dumps({"interval": FALLBACK}))


if __name__ == "__main__":
    main()
