#!/usr/bin/env python3
"""Certified rigorous upper bound on the staggered magnetization mu of the
2D spin-1/2 square-lattice Heisenberg antiferromagnet (p-0048).

ZERO external unverified numerical constants. Output: {"interval": ["0", b]}
with exact rational b < 1/12 = 0.08333333..., strictly improving the
elementary upper bound 1/12 over all even L -> infinity.

Proof pipeline (100% self-contained inside run.py):
  1. Untrusted deterministic 6-leg U(1)-symmetric iTEBD generates real (A, B)
     tensors of bond dimension D = 32 (2-column unit cell, Ly = 6).
  2. Rigorous IEEE-754 Rump (1999) midpoint-radius interval arithmetic
     (zero ctypes / fesetround; Higham Thm 3.1 bounds for round-to-nearest):
       - Verifies exact U(1) charge conservation on every nonzero entry of A, B.
       - Encloses the leading right/left eigenpairs (r, lam), (l, lam') of the
         transfer matrix E = E_A E_B in the dq = 0 sector via Banach/Krawczyk
         contraction (certifying l^T r > 0 and lam > 0).
       - Certifies algebraic simplicity and strict spectral dominance
         ||E_perp^k||_F < lam_lo^k on dq = 0 and ||E_{dq}^k||_F < lam_lo^k on
         all dq >= 1 (dq < 0 has identical spectrum by bra/ket swap).
       - Evaluates exact non-symmetric 1-column and 2-column observables and
         applies a 1-layer vertical seam gate with exact Pythagorean rational
         parameters t = -9/100, c = (1-t^2)/(1+t^2), s = 2t/(1+t^2) (c^2+s^2=1)
         to obtain a certified infinite-lattice variational bound e_0 <= E_UB_hi.
  3. Exact bond-reflection-positivity + Bochner + Schwarz (||T|| <= 1) + Cesaro
     theorem reduces limsup_{L even} mu_L to the linear correlation functional
     F = (f_K(1) + f_K(2))/2 = c_10 C^1(1,0) + O_rest with weights
     u = (1/5, 4/5), v = (1/3, 1/3, 1/3), x in {1, 2}, c_10 = 1/150.
  4. On the 16-site D_2-symmetric cluster dogbone16 (6x4 bounding box,
     injective on every even torus L >= 6, |E| = 20 NN edges), reconstructs
     all K = 631 zero-sum bulk-orbit-difference operators (z2=22, z4=479,
     z6=112, z8=18) in the exact unnormalized integer D_2 x Z_2 basis
     (entries in {-1, 0, +1}) of S_z = 0 (covering full 2^16 space by SU(2)
     invariance), uses embedded quantized dual integers (W_c = 10000), and
     certifies H_C + Z - 3*O_rest >= e_min * I across all 8 blocks via
     shift-before-Cholesky + overflow-free 3-limb base-2^13 exact integer
     carry-propagated residual + exact Python-int Gershgorin slack >= 0.
  5. Combines E_UB_hi and e_min_lo in exact fractions.Fraction via the
     zero-extra-assumption identity C^1(1,0) = -e_0/6:
       mu_bar <= (1/3 - c_10/6) * E_UB_hi - e_min_lo / 3
     rounds strictly upward, verifies b < 1/12, and emits JSON.
"""
from __future__ import annotations

import base64
from collections import defaultdict
from fractions import Fraction
import json
import math
import sys
import warnings
import zlib

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)

FALLBACK = ["0", "1/12"]

# Quantized K = 631 dual vector for dogbone16 (W_c = 10000, avgK23_u02_l30).
# Untrusted proposal only; exact integer Cholesky + Gershgorin certifies PD.
W_C = 10000
DUAL_ZLIB_B64 = (
    "eNo9lgmOIzEMAz/kBizf/v/HpkoOBtjNJO1DEkVSPWqUeU+JdnrZ0co3xinfrHzrEeXbrZdg"
    "vc5gvZfDs3NXibVn+WKtydld+Rrt8nn5bGttT85V5qj8jtvLKHPfslkYMbijjnK9onfjGbQN"
    "grZ6yqjsijlKd+dgZ1+l1VnWWhxwtYc7bqYcx2S5oN9W+qh+YZW8m/Xc0kufnW+zNFb6Ysfp"
    "7/ZBbd9ZowQZ7CitsXgJRza9tGthnJmEbMRshCLLxs5vhlmewxnCzDXezbOuwrGgfC4lkevh"
    "qNcM/N0OiPBnG5laeviQjw1eXwzun6C6jd081byJOGTS7cQ2u1heR5zh6iIhMxATni27NDdn"
    "Fxh9+XP5XPTJtpt/NMvl2rGoSByofU4vqYNijJ+dOGxMIMAryHNeWtekBMVV8zBLGMR1+5fa"
    "giLfPsPsuWFIB9C2OcFJbrqmUI9BXF7Nj7MpaFr4khGjT7MC81ppFVEmzSBQHHp5p7wglGBx"
    "txfaLDolGTgK26BlGf4OyQEaxJS4h/Z+Qk9nRBII5JQVrJ19kLP7EWnCjVofQyPhr3maKuRs"
    "r8B0L7XfdQC3c4UCIGxXSOAJNoschbETMMZ+ImtuVHam9iVN1zrZl8lfEKEwHmYisj+Shav4"
    "0JKmWfd7siQJAyhdBfJUQtusACCFlAiBeFT6bUxSbmQSru4yoMdIxJLYpnFq6kw4yOgq9qx/"
    "H/PZdnru9iP2uLbQFIW8luRGE7fJk95tPHlNEemUEEMUZf6RfW7gBgq++1UD58FSG2ojxSB9"
    "bVenuU1vQMXZzWU6YmpeuBEVtPWQV3ApE3eLut5FY6hEyh9xtPFgFSpaNSi2Z2rAOZb/YEYm"
    "a7GqFzM5ki7l4gM0FrRP/zATg0oM0qEBkLYK+n5/qRTUtkSPtNqEzrSyvwDY0pXnqyvxT6IA"
    "uNFDDzk/RKR8MrbKPTCuzyMVJNen0n1McyOVQhXeyP0239rITzkeqwvrlaJNZfc0KUDQ8iWY"
    "BvDtJ/50wA16C153bRo4fKZ3DnrTkorqoqYBNapmJXspZnrDpgNDA/Z2BR8tjWe9funYE54E"
    "W17exNlbb7ZEHnoCgR67mA6nTrq0GLmf6A4MolPlsbeckgGkMPRzzxDgpqTVXLpZmmmKTIh/"
    "9pdSlXktFYegmnxMmsWkC/Kpi1ykmYtjyjJ1FFOjVc2Z6njOGbZk5UDTs0bil30gWSniWptp"
    "AE6Tk5istEZwPdqqc1T1Qt0mffx59Hsc/SQDQNH8p8XdkeqlFc0JL4DKwWW+U4vVBzs10+3Y"
    "pcUsKUkSnvxvXNgp8eol+li8AnMYO/hJTzCbN3XnvXqf6Z499ouYJgDGpv49J8ypkJp0qLeZ"
    "TBPq5UTrufDDr+XEqLpKa0+vjEt+Lv3CQZkvC3YhP2a+U6SS36SYbym2xaf5O7pNDhRHJtPz"
    "veCTb1+i3HwT0RkGqXk2NKwML330CCWXHoemTV3eZ3AHrylRo02zB5GZbVWpizxt20wVyyaO"
    "jHt/LzIzte3oi1RIe3cimpJDoL4OfCl5R4NBfcVqSUGb6fsDhBY48fS95fzPdDa35/Ypg0Ft"
    "K69CTRI9HDqxfjkK98g5S5dT+5YSObqVeE5iXKPlpMKb7n143wz65dtivqilivSFkVT65AtS"
    "+QNWzwrF"
)

# ---------------------------------------------------------------------------
# Part 1: Rigorous IEEE-754 Rump (1999) midpoint-radius interval arithmetic
# ---------------------------------------------------------------------------
_U = 2.0 ** -53
_ETA = 2.0 ** -1074
_LY = 6
_P = 1 << _LY
_P_CHG = np.array([_LY // 2 - s.bit_count() for s in range(_P)], dtype=np.int32)
_PAR_Y = np.array([1.0 if y % 2 == 0 else -1.0 for y in range(_LY)])
_SZ_OP = np.array([[(-0.5 if ((s >> y) & 1) else 0.5) for s in range(_P)] for y in range(_LY)])


def _bit(s: int, y: int) -> int:
    return (s >> y) & 1


def _up(x: float) -> float:
    return math.nextafter(float(x), math.inf)


def _dn(x: float) -> float:
    return math.nextafter(float(x), -math.inf)


def _iv_add(a, b):
    return (_dn(a[0] + b[0]), _up(a[1] + b[1]))


def _iv_sub(a, b):
    return (_dn(a[0] - b[1]), _up(a[1] - b[0]))


def _iv_mul(a, b):
    ps = (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])
    return (_dn(min(ps)), _up(max(ps)))


def _iv_div(a, b):
    if not (b[0] > 0.0 or b[1] < 0.0):
        raise ValueError(f"interval division by zero: {b}")
    inv = (_dn(1.0 / b[1]), _up(1.0 / b[0]))
    return _iv_mul(a, inv)


def _iv_midrad(a):
    m = 0.5 * (a[0] + a[1])
    r = _up(max(abs(a[1] - m), abs(m - a[0])))
    return m, r


def _rad_mul(Am: np.ndarray, Ar: np.ndarray, Bm: np.ndarray, Br: np.ndarray):
    """IEEE-754 round-to-nearest rigorous midpoint-radius matrix multiply."""
    n = Am.shape[1]
    if n * _U > 0.125:
        raise ValueError("inner dim too large for rounding bound")
    Cm = Am @ Bm
    aA = np.abs(Am)
    aB = np.abs(Bm)
    t1 = aA @ aB
    t2 = aA @ Br
    t3 = Ar @ aB
    t4 = Ar @ Br
    if not (np.all(np.isfinite(Cm)) and np.all(np.isfinite(t1)) and np.all(np.isfinite(t2))
            and np.all(np.isfinite(t3)) and np.all(np.isfinite(t4))):
        raise ValueError("non-finite matrix product in _rad_mul")
    gam = _up(2.0 * n * _U)
    fac_hi = _up(1.0 + 4.0 * gam)
    pad = _up((16.0 * n + 64.0) * _ETA)
    Cr = gam * t1 + t2 + t3 + t4
    Cr = np.nextafter(fac_hi * Cr + pad, np.inf)
    Cr = np.nextafter(_up(1.0 + 32.0 * _U) * Cr + _up(64.0 * _ETA), np.inf)
    if not np.all(np.isfinite(Cr)):
        raise ValueError("non-finite radius in _rad_mul")
    return Cm, Cr


def _rad_add(Am: np.ndarray, Ar: np.ndarray, Bm: np.ndarray, Br: np.ndarray):
    Cm = Am + Bm
    err = np.nextafter(_up(1.0 + 8.0 * _U) * (Ar + Br + _U * np.abs(Cm)) + _up(8.0 * _ETA), np.inf)
    if not (np.all(np.isfinite(Cm)) and np.all(np.isfinite(err))):
        raise ValueError("non-finite in _rad_add")
    return Cm, err


def _rad_sub(Am: np.ndarray, Ar: np.ndarray, Bm: np.ndarray, Br: np.ndarray):
    return _rad_add(Am, Ar, -Bm, Br)


def _rad_scale(Am: np.ndarray, Ar: np.ndarray, sm: float, sr: float):
    Cm = sm * Am
    Cr = np.nextafter(
        _up(1.0 + 16.0 * _U) * (abs(sm) * Ar + sr * (np.abs(Am) + Ar) + _U * np.abs(Cm)) + _up(16.0 * _ETA),
        np.inf,
    )
    if not (np.all(np.isfinite(Cm)) and np.all(np.isfinite(Cr))):
        raise ValueError("non-finite in _rad_scale")
    return Cm, Cr


def _rad_dot(am: np.ndarray, ar: np.ndarray, bm: np.ndarray, br: np.ndarray):
    cm, cr = _rad_mul(am.reshape(1, -1), ar.reshape(1, -1), bm.reshape(-1, 1), br.reshape(-1, 1))
    v, r = float(cm[0, 0]), float(cr[0, 0])
    return (_dn(v - r), _up(v + r))


def _rad_norm_inf(Am: np.ndarray, Ar: np.ndarray) -> float:
    n = Am.shape[1]
    row_ub = np.sum(np.abs(Am) + Ar, axis=1)
    val = _up(_up(1.0 + 4.0 * n * _U) * float(np.max(row_ub)) + _up(4.0 * n * _ETA))
    if not math.isfinite(val):
        raise ValueError("non-finite norm_inf")
    return val


def _rad_norm_frob(Am: np.ndarray, Ar: np.ndarray) -> float:
    n = Am.size
    B = np.nextafter(np.abs(Am) + Ar, np.inf)
    if not np.all(np.isfinite(B)):
        raise ValueError("non-finite B in norm_frob")
    s = float(np.sum(B * B))
    s_hi = _up(_up(1.0 + 4.0 * n * _U) * s + _up(4.0 * n * _ETA))
    val = _up(math.sqrt(s_hi))
    if not math.isfinite(val):
        raise ValueError("non-finite norm_frob")
    return val


def _sum_rad_finalize(Em: np.ndarray, Eabs: np.ndarray, nterms: int):
    gam = _up(2.0 * (nterms + 2) * _U)
    Er = np.nextafter(gam * Eabs + _up((4.0 * nterms + 8.0) * _ETA), np.inf)
    if not (np.all(np.isfinite(Em)) and np.all(np.isfinite(Er))):
        raise ValueError("non-finite in _sum_rad_finalize")
    return Em, Er


# ---------------------------------------------------------------------------
# Part 2: Untrusted 6-leg U(1) iTEBD generator + certified E_UB evaluator
# ---------------------------------------------------------------------------
def _g2_exp(dt: float) -> np.ndarray:
    H = np.array([[0.25, 0.0, 0.0, 0.0], [0.0, -0.25, 0.5, 0.0],
                  [0.0, 0.5, -0.25, 0.0], [0.0, 0.0, 0.0, 0.25]])
    w, v = np.linalg.eigh(H)
    return (v * np.exp(-dt * w)) @ v.T


def _make_U_col(dt: float, he: float) -> np.ndarray:
    H = np.zeros((_P, _P))
    for y in range(_LY - 1):
        for s in range(_P):
            H[s, s] += 0.25 if _bit(s, y) == _bit(s, y + 1) else -0.25
            if _bit(s, y) != _bit(s, y + 1):
                H[s, s ^ (1 << y) ^ (1 << (y + 1))] += 0.5
    for s in range(_P):
        H[s, s] -= he * (_PAR_Y[0] * _SZ_OP[0, s] + _PAR_Y[_LY - 1] * _SZ_OP[_LY - 1, s])
    w, v = np.linalg.eigh(H)
    return (v * np.exp(-dt * w)) @ v.T


def _apply_leg_gate(th: np.ndarray, g: np.ndarray, y: int) -> np.ndarray:
    bm = 1 << y
    s0 = np.array([s for s in range(_P) if (s & bm) == 0], dtype=np.int32)
    s1 = s0 | bm
    a = th[:, s0][:, :, s0, :]
    b = th[:, s0][:, :, s1, :]
    c = th[:, s1][:, :, s0, :]
    d = th[:, s1][:, :, s1, :]
    g00, g11, g12 = g[0, 0], g[1, 1], g[1, 2]
    out = np.empty_like(th)
    out[:, s0[:, None], s0[None, :], :] = g00 * a
    out[:, s0[:, None], s1[None, :], :] = g11 * b + g12 * c
    out[:, s1[:, None], s0[None, :], :] = g12 * b + g11 * c
    out[:, s1[:, None], s1[None, :], :] = g00 * d
    return out


def _block_svd_truncate(th: np.ndarray, q_in: np.ndarray, q_out: np.ndarray, d_max: int):
    d_in, d_out = len(q_in), len(q_out)
    rows_by_Q = {}
    cols_by_Q = {}
    for a in range(d_in):
        qa = int(q_in[a])
        for s1 in range(_P):
            rows_by_Q.setdefault(qa + int(_P_CHG[s1]), []).append((a, s1))
    for c in range(d_out):
        qc = int(q_out[c])
        for s2 in range(_P):
            cols_by_Q.setdefault(qc - int(_P_CHG[s2]), []).append((s2, c))
    results = []
    all_S = []
    for Q in sorted(set(rows_by_Q) & set(cols_by_Q)):
        rl, cl = rows_by_Q[Q], cols_by_Q[Q]
        ra = np.array([x[0] for x in rl])
        rs = np.array([x[1] for x in rl])
        cs = np.array([x[0] for x in cl])
        cc = np.array([x[1] for x in cl])
        M = th[ra[:, None], rs[:, None], cs[None, :], cc[None, :]]
        U, S, Vt = np.linalg.svd(M, full_matrices=False)
        results.append((Q, ra, rs, cs, cc, U, S, Vt))
        for k, sv in enumerate(S):
            all_S.append((float(sv), Q, k))
    all_S.sort(key=lambda x: -x[0])
    keep_by_Q = {}
    for _, Q, k in all_S[:d_max]:
        keep_by_Q.setdefault(Q, []).append(k)
    d_new = min(d_max, len(all_S))
    q_new = np.zeros(d_new, dtype=np.int32)
    S_new = np.zeros(d_new)
    A_new = np.zeros((_P, d_in, d_new))
    B_new = np.zeros((_P, d_new, d_out))
    off = 0
    for Q, ra, rs, cs, cc, U, S, Vt in results:
        ks = sorted(keep_by_Q.get(Q, []))
        if not ks:
            continue
        m = len(ks)
        q_new[off:off + m] = Q
        S_new[off:off + m] = np.maximum(S[ks], 1e-10)
        A_new[rs[:, None], ra[:, None], np.arange(off, off + m)[None, :]] = U[:, ks]
        B_new[cs[None, :], np.arange(off, off + m)[:, None], cc[None, :]] = Vt[ks, :]
        off += m
    S_new /= np.linalg.norm(S_new)
    return A_new, S_new, B_new, q_new


def _generate_6leg_imps():
    he = 0.45
    sA = sum((1 << y) for y in range(_LY) if _PAR_Y[y] < 0)
    sB = (_P - 1) ^ sA
    qL = np.array([0], dtype=np.int32)
    qR = np.array([0], dtype=np.int32)
    GA = np.zeros((_P, 1, 1))
    GB = np.zeros((_P, 1, 1))
    GA[sA, 0, 0] = 1.0
    GB[sB, 0, 0] = 1.0
    LA = np.array([1.0])
    LB = np.array([1.0])

    def upd(G1, L1, G2, L2, q2, Uc1, Uc2, g2, dm):
        t1 = G1 * L2[None, :, None] * L1[None, None, :]
        t2 = G2 * L2[None, None, :]
        t1 = np.einsum("us,sab->uab", Uc1, t1)
        t2 = np.einsum("vt,tbc->vbc", Uc2, t2)
        th = np.einsum("uab,vbc->auvc", t1, t2)
        for y in range(_LY):
            th = _apply_leg_gate(th, g2, y)
        Un, Sn, Vn, qn = _block_svd_truncate(th, q2, q2, dm)
        inv = np.where(L2 > 1e-7, 1.0 / np.maximum(L2, 1e-7), 0.0)
        return Un * inv[None, :, None], Sn, Vn * inv[None, None, :], qn

    for dm, sched in (
        (16, ((0.15, 30), (0.05, 25))),
        (32, ((0.04, 30), (0.015, 25))),
    ):
        for dt, steps in sched:
            UcA = _make_U_col(0.5 * dt, he)
            UcB = _make_U_col(0.5 * dt, -he)
            g2 = _g2_exp(dt)
            for _ in range(steps):
                GA, LA, GB, qR = upd(GA, LA, GB, LB, qL, UcA, UcB, g2, dm)
                GB, LB, GA, qL = upd(GB, LB, GA, LA, qR, UcB, UcA, g2, dm)
    A = GA * LB[None, :, None]
    B = GB * LA[None, :, None]
    # Reconstruct exact qR from nonzero entries of A:
    qR_chk = np.full(A.shape[2], 999999, dtype=np.int32)
    for s in range(_P):
        ps = int(_P_CHG[s])
        for a, b in np.argwhere(A[s] != 0.0):
            qv = int(qL[a]) + ps
            if qR_chk[b] == 999999:
                qR_chk[b] = qv
            elif int(qR_chk[b]) != qv:
                raise ValueError("U(1) charge mismatch on A")
    if np.any(qR_chk == 999999):
        raise ValueError("unused right bond index")
    for s in range(_P):
        ps = int(_P_CHG[s])
        for b, c in np.argwhere(B[s] != 0.0):
            if int(qL[c]) != int(qR_chk[b]) + ps:
                raise ValueError("U(1) charge mismatch on B")
    return A, B, qL, qR_chk


def _build_ET_diag(T: np.ndarray, a_in, c_in, b_out, d_out, weights=None):
    """Exact interval enclosure of E_T[(a,c),(b,d)] = sum_s w[s] T[s,a,b] T[s,c,d]."""
    nL, nR = len(a_in), len(b_out)
    Em = np.zeros((nL, nR))
    Eabs = np.zeros((nL, nR))
    for s in range(_P):
        ws = 1.0 if weights is None else float(weights[s])
        if ws == 0.0:
            continue
        p = ws * (T[s][a_in[:, None], b_out[None, :]] * T[s][c_in[:, None], d_out[None, :]])
        Em = Em + p
        Eabs = Eabs + np.abs(p)
    return _sum_rad_finalize(Em, Eabs, _P)


def _krawczyk_eig(Mm: np.ndarray, Mr: np.ndarray, x0: np.ndarray, l0_s: float, idx_n: int):
    N = len(x0)
    if x0[idx_n] != 1.0:
        raise ValueError("normalization coordinate must be exact 1.0")
    J = np.zeros((N + 1, N + 1))
    J[:N, :N] = Mm - l0_s * np.eye(N)
    J[:N, N] = -x0
    J[N, idx_n] = 1.0
    C = np.linalg.inv(J)  # untrusted approximate inverse
    Mx_m, Mx_r = _rad_mul(Mm, Mr, x0.reshape(-1, 1), np.zeros((N, 1)))
    lx_m, lx_r = _rad_scale(x0.reshape(-1, 1), np.zeros((N, 1)), l0_s, 0.0)
    fx_m, fx_r = _rad_sub(Mx_m, Mx_r, lx_m, lx_r)
    Fm = np.zeros((N + 1, 1))
    Fr = np.zeros((N + 1, 1))
    Fm[:N] = fx_m
    Fr[:N] = fx_r
    CFm, CFr = _rad_mul(C, np.zeros_like(C), Fm, Fr)
    cf_norm = _rad_norm_inf(CFm, CFr)
    rho = max(8.0 * cf_norm, 1e-13)
    for _ in range(12):
        Jm = J.copy()
        Jr = np.zeros((N + 1, N + 1))
        Jr[:N, :N] = Mr + np.eye(N) * rho
        Jr[:N, N] = rho
        CDm, CDr = _rad_mul(C, np.zeros_like(C), Jm, Jr)
        Rm, Rr = _rad_sub(np.eye(N + 1), np.zeros((N + 1, N + 1)), CDm, CDr)
        q_norm = _rad_norm_inf(Rm, Rr)
        if q_norm < 0.9 and _up(cf_norm + _up(q_norm * rho)) < rho:
            return x0, np.full(N, rho), (_dn(l0_s - rho), _up(l0_s + rho))
        rho *= 4.0
    raise RuntimeError("Krawczyk eigensolver certification failed")


def _check_spec_gap(Mm: np.ndarray, Mr: np.ndarray, lam_lo: float):
    Xm, Xr = Mm, Mr
    for p in range(1, 5):  # k = 2, 4, 8, 16
        Xm, Xr = _rad_mul(Xm, Xr, Xm, Xr)
        k = 1 << p
        if k >= 4:
            nf = _rad_norm_frob(Xm, Xr)
            lk = 1.0
            for _ in range(k):
                lk = _dn(lk * lam_lo)
            if nf < lk:
                return k, nf / lk
    raise RuntimeError("spectral gap certification failed")


def _certify_e_ub():
    A, B, qL, qR = _generate_6leg_imps()

    # Exact dq=0 index maps:
    def sector_idx(q, dq):
        ps = [(a, c) for a in range(len(q)) for c in range(len(q)) if int(q[a]) - int(q[c]) == dq]
        return (
            np.array([x[0] for x in ps], dtype=np.int32),
            np.array([x[1] for x in ps], dtype=np.int32),
        )

    aL0, cL0 = sector_idx(qL, 0)
    bR0, dR0 = sector_idx(qR, 0)
    EAm, EAr = _build_ET_diag(A, aL0, cL0, bR0, dR0)
    EBm, EBr = _build_ET_diag(B, bR0, dR0, aL0, cL0)
    Em, Er = _rad_mul(EAm, EAr, EBm, EBr)
    N0 = len(aL0)

    # Untrusted power iteration for leading eigenpair:
    r0 = np.array([1.0 if aL0[i] == cL0[i] else 0.0 for i in range(N0)], dtype=np.float64)
    l0 = r0.copy()
    for _ in range(350):
        r0 = Em @ r0
        r0 /= np.linalg.norm(r0)
        l0 = Em.T @ l0
        l0 /= np.linalg.norm(l0)
    ir = int(np.argmax(np.abs(r0)))
    r0 = r0 / r0[ir]
    lam0 = float((Em @ r0)[ir])
    il = int(np.argmax(np.abs(l0)))
    l0 = l0 / l0[il]

    rm, rr, lam_r = _krawczyk_eig(Em, Er, r0, lam0, ir)
    lm, lr, lam_l = _krawczyk_eig(Em.T, Er.T, l0, lam0, il)
    lam_iv = (max(lam_r[0], lam_l[0]), min(lam_r[1], lam_l[1]))
    if not (lam_iv[0] > 0.0 and lam_iv[0] <= lam_iv[1]):
        raise RuntimeError(f"invalid certified eigenvalue: {lam_iv}")
    ltr = _rad_dot(lm, lr, rm, rr)
    if not (ltr[0] > 0.0):
        raise RuntimeError(f"l^T r not positive: {ltr}")

    # Certify simplicity and strict dominance across ALL dq >= 0
    # (dq < 0 has identical spectrum by bra/ket transposition (a,c) <-> (c,a)).
    coef_iv = _iv_mul(lam_iv, _iv_div((1.0, 1.0), ltr))
    cm_s, cr_s = _iv_midrad(coef_iv)
    rl_m, rl_r = _rad_mul(rm.reshape(-1, 1), rr.reshape(-1, 1), lm.reshape(1, -1), lr.reshape(1, -1))
    Pm, Pr = _rad_scale(rl_m, rl_r, cm_s, cr_s)
    Ep_m, Ep_r = _rad_sub(Em, Er, Pm, Pr)
    _check_spec_gap(Ep_m, Ep_r, lam_iv[0])
    max_dq = int(np.max(qL) - np.min(qL))
    for dq in range(1, max_dq + 1):
        aLd, cLd = sector_idx(qL, dq)
        if len(aLd) == 0:
            continue
        bRd, dRd = sector_idx(qR, dq)
        if len(bRd) == 0:
            continue
        am, ar = _build_ET_diag(A, aLd, cLd, bRd, dRd)
        bm, br = _build_ET_diag(B, bRd, dRd, aLd, cLd)
        E_dm, E_dr = _rad_mul(am, ar, bm, br)
        _check_spec_gap(E_dm, E_dr, lam_iv[0])

    # Certified boundary vectors rB = EB @ r, lA = EA^T @ l:
    rBm, rBr = _rad_mul(EBm, EBr, rm.reshape(-1, 1), rr.reshape(-1, 1))
    rBm, rBr = rBm[:, 0], rBr[:, 0]
    lAm, lAr = _rad_mul(EAm.T, EAr.T, lm.reshape(-1, 1), lr.reshape(-1, 1))
    lAm, lAr = lAm[:, 0], lAr[:, 0]
    den1 = _iv_mul(lam_iv, ltr)
    den2 = _iv_mul(_iv_mul(lam_iv, lam_iv), ltr)

    def exp_1col(T, l_m, l_r, r_m, r_r, a_in, c_in, b_out, d_out, w):
        Om, Or = _build_ET_diag(T, a_in, c_in, b_out, d_out, w)
        vm, vr = _rad_mul(Om, Or, r_m.reshape(-1, 1), r_r.reshape(-1, 1))
        return _iv_div(_rad_dot(l_m, l_r, vm[:, 0], vr[:, 0]), den1)

    def exp_rung_xy(T, l_m, l_r, r_m, r_r, a_in, c_in, b_out, d_out, y):
        nL, nR = len(a_in), len(b_out)
        Em_ = np.zeros((nL, nR))
        Ea_ = np.zeros((nL, nR))
        mask = (1 << y) | (1 << (y + 1))
        for s in range(_P):
            if _bit(s, y) != _bit(s, y + 1):
                sp = s ^ mask
                p = 0.5 * (T[sp][a_in[:, None], b_out[None, :]] * T[s][c_in[:, None], d_out[None, :]])
                Em_ = Em_ + p
                Ea_ = Ea_ + np.abs(p)
        Om, Or = _sum_rad_finalize(Em_, Ea_, _P)
        vm, vr = _rad_mul(Om, Or, r_m.reshape(-1, 1), r_r.reshape(-1, 1))
        return _iv_div(_rad_dot(l_m, l_r, vm[:, 0], vr[:, 0]), den1)

    def exp_leg_zz(T1, T2, l_m, l_r, r_m, r_r, a1, c1, b1, d1, y, den):
        sw = _SZ_OP[y]
        O1m, O1r = _build_ET_diag(T1, a1, c1, b1, d1, sw)
        O2m, O2r = _build_ET_diag(T2, b1, d1, a1, c1, sw)
        lm_, lr_ = _rad_mul(O1m.T, O1r.T, l_m.reshape(-1, 1), l_r.reshape(-1, 1))
        rm_, rr_ = _rad_mul(O2m, O2r, r_m.reshape(-1, 1), r_r.reshape(-1, 1))
        return _iv_div(_rad_dot(lm_[:, 0], lr_[:, 0], rm_[:, 0], rr_[:, 0]), den)

    # Exact dq = +1 sector for S_1^+ S_2^- + S_1^- S_2^+ (real symmetric -> 2 * 0.5 = 1.0):
    aL1, cL1 = sector_idx(qL, 1)
    bR1, dR1 = sector_idx(qR, 1)

    def _build_ET_raise(T, a_in, c_in, b_out, d_out, y):
        # <bra| S^+ |ket>: ket has bit y == 1 (down), bra has bit y == 0 (up)
        nL, nR = len(a_in), len(b_out)
        Em_ = np.zeros((nL, nR))
        Ea_ = np.zeros((nL, nR))
        bm = 1 << y
        for s in range(_P):
            if _bit(s, y) == 1:
                p = T[s ^ bm][a_in[:, None], b_out[None, :]] * T[s][c_in[:, None], d_out[None, :]]
                Em_ = Em_ + p
                Ea_ = Ea_ + np.abs(p)
        return _sum_rad_finalize(Em_, Ea_, _P // 2)

    def _build_ET_lower(T, a_in, c_in, b_out, d_out, y):
        # <bra| S^- |ket>: ket has bit y == 0 (up), bra has bit y == 1 (down)
        nL, nR = len(a_in), len(b_out)
        Em_ = np.zeros((nL, nR))
        Ea_ = np.zeros((nL, nR))
        bm = 1 << y
        for s in range(_P):
            if _bit(s, y) == 0:
                p = T[s ^ bm][a_in[:, None], b_out[None, :]] * T[s][c_in[:, None], d_out[None, :]]
                Em_ = Em_ + p
                Ea_ = Ea_ + np.abs(p)
        return _sum_rad_finalize(Em_, Ea_, _P // 2)

    def exp_leg_xy(T1, T2, l_m, l_r, r_m, r_r, a0, c0, b1, d1, b_1, d_1, y, den):
        # Compute 0.5*(S_1^+ S_2^- + S_1^- S_2^+) explicitly without assuming R=R^T, L=L^T.
        O1p, O1pr = _build_ET_raise(T1, a0, c0, b1, d1, y)
        O2m, O2mr = _build_ET_lower(T2, b1, d1, a0, c0, y)
        lp, lpr = _rad_mul(O1p.T, O1pr.T, l_m.reshape(-1, 1), l_r.reshape(-1, 1))
        rm1, rr1 = _rad_mul(O2m, O2mr, r_m.reshape(-1, 1), r_r.reshape(-1, 1))
        t1 = _iv_div(_rad_dot(lp[:, 0], lpr[:, 0], rm1[:, 0], rr1[:, 0]), den)
        O1n, O1nr = _build_ET_lower(T1, a0, c0, b_1, d_1, y)
        O2q, O2qr = _build_ET_raise(T2, b_1, d_1, a0, c0, y)
        ln, lnr = _rad_mul(O1n.T, O1nr.T, l_m.reshape(-1, 1), l_r.reshape(-1, 1))
        rm2, rr2 = _rad_mul(O2q, O2qr, r_m.reshape(-1, 1), r_r.reshape(-1, 1))
        t2 = _iv_div(_rad_dot(ln[:, 0], lnr[:, 0], rm2[:, 0], rr2[:, 0]), den)
        return _iv_mul((0.5, 0.5), _iv_add(t1, t2))

    mA = [exp_1col(A, lm, lr, rBm, rBr, aL0, cL0, bR0, dR0, _SZ_OP[y]) for y in range(_LY)]
    mB = [exp_1col(B, lAm, lAr, rm, rr, bR0, dR0, aL0, cL0, _SZ_OP[y]) for y in range(_LY)]
    zA, xA, zB, xB = [], [], [], []
    for y in range(_LY - 1):
        sw = np.array([0.25 if _bit(s, y) == _bit(s, y + 1) else -0.25 for s in range(_P)])
        zA.append(exp_1col(A, lm, lr, rBm, rBr, aL0, cL0, bR0, dR0, sw))
        zB.append(exp_1col(B, lAm, lAr, rm, rr, bR0, dR0, aL0, cL0, sw))
        xA.append(exp_rung_xy(A, lm, lr, rBm, rBr, aL0, cL0, bR0, dR0, y))
        xB.append(exp_rung_xy(B, lAm, lAr, rm, rr, bR0, dR0, aL0, cL0, y))
    zab = [exp_leg_zz(A, B, lm, lr, rm, rr, aL0, cL0, bR0, dR0, y, den1) for y in range(_LY)]
    zba = [exp_leg_zz(B, A, lAm, lAr, rBm, rBr, bR0, dR0, aL0, cL0, y, den2) for y in range(_LY)]
    xab = [exp_leg_xy(A, B, lm, lr, rm, rr, aL0, cL0, bR1, dR1, dR1, bR1, y, den1) for y in range(_LY)]
    xba = [exp_leg_xy(B, A, lAm, lAr, rBm, rBr, bR0, dR0, aL1, cL1, cL1, aL1, y, den2) for y in range(_LY)]

    # Wait: check sign convention of S_1^+ S_2^- for <s'|S+|s><t'|S-|t> = 1 -> 0.5*(S+S-+S-S+) = 1.0!
    # Wait: check xab[y] uses (aL0,cL0)->(bR1,dR1)->(aL0,cL0) where O1 has raise (bit 1->0) and O2 has lower (bit 0->1)!
    # For B-A: (bR0,dR0)->(aL1,cL1)->(bR0,dR0), O1 has raise on B, O2 has lower on A!
    # Exact Pythagorean rational seam gate: t = -9/100, c = 9919/10081, s = -1800/10081
    t_f = Fraction(-9, 100)
    c_f = (1 - t_f * t_f) / (1 + t_f * t_f)
    s_f = (2 * t_f) / (1 + t_f * t_f)
    if c_f * c_f + s_f * s_f != 1:
        raise RuntimeError("Pythagorean identity failed")
    c_iv = (_dn(float(c_f)), _up(float(c_f)))
    s_iv = (_dn(float(s_f)), _up(float(s_f)))
    # Ensure exact rational sits inside interval:
    if not (Fraction(c_iv[0]) <= c_f <= Fraction(c_iv[1]) and Fraction(s_iv[0]) <= s_f <= Fraction(s_iv[1])):
        raise RuntimeError("rational seam gate enclosure check failed")
    c2_iv = _iv_mul(c_iv, c_iv)
    s2_iv = _iv_mul(s_iv, s_iv)
    c4_iv = _iv_mul(c2_iv, c2_iv)
    s4_iv = _iv_mul(s2_iv, s2_iv)
    cs_iv = _iv_mul(c_iv, s_iv)
    c2s2_iv = _iv_mul(c2_iv, s2_iv)

    # Exact non-symmetric seam bond energies (U(+t) on A, U(-t) on B):
    e_sA = _iv_sub(_iv_mul(mA[5], mA[0]), _iv_mul(cs_iv, _iv_sub(mA[5], mA[0])))
    e_sB = _iv_add(_iv_mul(mB[5], mB[0]), _iv_mul(cs_iv, _iv_sub(mB[5], mB[0])))
    e_tot = _iv_add(e_sA, e_sB)

    for y in (1, 2, 3):
        e_tot = _iv_add(e_tot, _iv_add(_iv_add(zA[y], xA[y]), _iv_add(zB[y], xB[y])))
    for zr, xr, m_in, m_oth in (
        (zA[0], xA[0], mA[1], mA[5]),
        (zA[4], xA[4], mA[4], mA[0]),
        (zB[0], xB[0], mB[1], mB[5]),
        (zB[4], xB[4], mB[4], mB[0]),
    ):
        er = _iv_add(_iv_add(_iv_mul(c2_iv, zr), _iv_mul(s2_iv, _iv_mul(m_in, m_oth))), _iv_mul(c_iv, xr))
        e_tot = _iv_add(e_tot, er)
    for y in (1, 2, 3, 4):
        e_tot = _iv_add(e_tot, _iv_add(_iv_add(zab[y], xab[y]), _iv_add(zba[y], xba[y])))

    def le(zt, xt, zb, xb, ta, tb, ba, bb):
        p1 = _iv_add(_iv_mul(c4_iv, zt), _iv_mul(s4_iv, zb))
        cross = _iv_sub(_iv_add(_iv_mul(ta, bb), _iv_mul(ba, tb)), _iv_mul((2.0, 2.0), _iv_mul(xt, xb)))
        p2 = _iv_mul(c2s2_iv, cross)
        p3 = _iv_sub(_iv_mul(c2_iv, xt), _iv_mul((4.0, 4.0), _iv_mul(s2_iv, _iv_mul(zt, xb))))
        return _iv_add(_iv_add(p1, p2), p3)

    for term in (
        le(zab[5], xab[5], zab[0], xab[0], mA[5], mB[5], mA[0], mB[0]),
        le(zab[0], xab[0], zab[5], xab[5], mA[0], mB[0], mA[5], mB[5]),
        le(zba[5], xba[5], zba[0], xba[0], mB[5], mA[5], mB[0], mA[0]),
        le(zba[0], xba[0], zba[5], xba[5], mB[0], mA[0], mB[5], mA[5]),
    ):
        e_tot = _iv_add(e_tot, term)

    e_inf_iv = _iv_div(e_tot, (12.0, 12.0))
    return e_inf_iv, lam_iv


# ---------------------------------------------------------------------------
# Part 3: Exact integer dogbone16 K = 631 dual certification
# ---------------------------------------------------------------------------
SITES = [
    (0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (1, 3), (2, 1), (2, 2),
    (3, 1), (3, 2), (4, 0), (4, 1), (4, 2), (4, 3), (5, 1), (5, 2),
]
N_SITES = 16


def _build_dogbone16_ops():
    # Verify injectivity on every even torus L >= 6 (bbox 6 x 4):
    if len({(x % 6, y % 6) for x, y in SITES}) != N_SITES:
        raise ValueError("cluster not injective mod 6")
    sidx = {p: i for i, p in enumerate(SITES)}
    edges = [
        (i, j) for i in range(N_SITES) for j in range(i + 1, N_SITES)
        if abs(SITES[i][0] - SITES[j][0]) + abs(SITES[i][1] - SITES[j][1]) == 1
    ]
    if len(edges) != 20:
        raise ValueError("expected 20 NN edges")
    d2_fn = [
        lambda p: (p[0], p[1]),
        lambda p: (5 - p[0], p[1]),
        lambda p: (p[0], 3 - p[1]),
        lambda p: (5 - p[0], 3 - p[1]),
    ]
    d2_perm = [[sidx[f(p)] for p in SITES] for f in d2_fn]
    d4_fn = []
    for k in range(4):
        for s in (0, 1):
            def f(p, k=k, s=s):
                x, y = p
                if s:
                    x, y = y, x
                for _ in range(k):
                    x, y = -y, x
                return (x, y)
            d4_fn.append(f)

    def canon_d2(op):
        return min(
            tuple(sorted(((a, b) if (a := perm[x]) < (b := perm[y]) else (b, a)) for x, y in op))
            for perm in d2_perm
        )

    def canon_bulk(pts_pairs):
        best = None
        for f in d4_fn:
            tp = [(f(a), f(b)) for a, b in pts_pairs]
            flat = [p for pair in tp for p in pair]
            for sx, sy in flat:
                ps = sorted(
                    ((a, b) if (a := (x[0] - sx, x[1] - sy)) <= (b := (y[0] - sx, y[1] - sy)) else (b, a))
                    for x, y in tp
                )
                key = tuple(ps)
                if best is None or key < best:
                    best = key
        return best

    def dist2(i, j):
        return (SITES[i][0] - SITES[j][0]) ** 2 + (SITES[i][1] - SITES[j][1]) ** 2

    def group_ops(orbit_dict):
        by_bulk = defaultdict(list)
        for _, ms in sorted(orbit_dict.items()):
            rep = next(iter(ms))
            key = canon_bulk(tuple((SITES[u], SITES[v]) for u, v in rep))
            by_bulk[key].append(sorted(ms))
        return [(g[0], t) for g in by_bulk.values() if len(g) > 1 for t in g[1:]]

    o2 = {}
    for i in range(N_SITES):
        for j in range(i + 1, N_SITES):
            o2.setdefault(canon_d2(((i, j),)), set()).add(((i, j),))
    z2 = group_ops(o2)

    ps_8 = [(i, j) for i in range(N_SITES) for j in range(i + 1, N_SITES) if dist2(i, j) <= 8]
    o4_8 = {}
    for a in range(len(ps_8)):
        i, j = ps_8[a]
        for b in range(a + 1, len(ps_8)):
            k, l = ps_8[b]
            if k in (i, j) or l in (i, j):
                continue
            o4_8.setdefault(canon_d2(((i, j), (k, l))), set()).add(((i, j), (k, l)))
    z4_8 = group_ops(o4_8)

    ps1 = [(i, j) for i in range(N_SITES) for j in range(i + 1, N_SITES) if dist2(i, j) == 1]
    o6_nn = {}
    for a in range(len(ps1)):
        i, j = ps1[a]
        for b in range(a + 1, len(ps1)):
            k, l = ps1[b]
            if k in (i, j) or l in (i, j):
                continue
            for c_ in range(b + 1, len(ps1)):
                p_, q_ = ps1[c_]
                if p_ in (i, j, k, l) or q_ in (i, j, k, l):
                    continue
                o6_nn.setdefault(canon_d2(((i, j), (k, l), (p_, q_))), set()).add(((i, j), (k, l), (p_, q_)))
    z6_nn = group_ops(o6_nn)

    k311 = z2 + z4_8 + z6_nn
    key_fn = lambda bt: (tuple(bt[0]), tuple(bt[1]))
    seen = {key_fn(bt) for bt in k311}

    ps_all = [(i, j) for i in range(N_SITES) for j in range(i + 1, N_SITES)]
    o4_all = {}
    for a in range(len(ps_all)):
        i, j = ps_all[a]
        for b in range(a + 1, len(ps_all)):
            k, l = ps_all[b]
            if k in (i, j) or l in (i, j):
                continue
            o4_all.setdefault(canon_d2(((i, j), (k, l))), set()).add(((i, j), (k, l)))
    z4_extra = [bt for bt in group_ops(o4_all) if key_fn(bt) not in seen]
    seen.update(key_fn(bt) for bt in z4_extra)

    ps2 = [(i, j) for i in range(N_SITES) for j in range(i + 1, N_SITES) if dist2(i, j) <= 2]
    o6_d = {}
    for a in range(len(ps2)):
        i, j = ps2[a]
        for b in range(a + 1, len(ps2)):
            k, l = ps2[b]
            if k in (i, j) or l in (i, j):
                continue
            if (dist2(i, j) == 2) + (dist2(k, l) == 2) > 1:
                continue
            for c_ in range(b + 1, len(ps2)):
                p_, q_ = ps2[c_]
                if p_ in (i, j, k, l) or q_ in (i, j, k, l):
                    continue
                if (dist2(i, j) == 2) + (dist2(k, l) == 2) + (dist2(p_, q_) == 2) > 1:
                    continue
                o6_d.setdefault(canon_d2(((i, j), (k, l), (p_, q_))), set()).add(((i, j), (k, l), (p_, q_)))
    z6_extra = [bt for bt in group_ops(o6_d) if key_fn(bt) not in seen]
    seen.update(key_fn(bt) for bt in z6_extra)

    o8 = {}
    for a in range(len(ps1)):
        i, j = ps1[a]
        for b in range(a + 1, len(ps1)):
            k, l = ps1[b]
            if k in (i, j) or l in (i, j):
                continue
            for c_ in range(b + 1, len(ps1)):
                p_, q_ = ps1[c_]
                if p_ in (i, j, k, l) or q_ in (i, j, k, l):
                    continue
                for d_ in range(c_ + 1, len(ps1)):
                    r_, s_ = ps1[d_]
                    if r_ in (i, j, k, l, p_, q_) or s_ in (i, j, k, l, p_, q_):
                        continue
                    o8.setdefault(
                        canon_d2(((i, j), (k, l), (p_, q_), (r_, s_))), set()
                    ).add(((i, j), (k, l), (p_, q_), (r_, s_)))
    z8_extra = [bt for bt in group_ops(o8) if key_fn(bt) not in seen]

    ops = k311 + z4_extra + z6_extra + z8_extra
    if len(ops) != 631:
        raise ValueError(f"expected 631 ops, got {len(ops)}")
    # Explicit bulk-orbit equality verification for every single zero-sum operator:
    for base_ms, targ_ms in ops:
        bk = {canon_bulk(tuple((SITES[u], SITES[v]) for u, v in t_)) for t_ in base_ms}
        tk = {canon_bulk(tuple((SITES[u], SITES[v]) for u, v in t_)) for t_ in targ_ms}
        if len(bk) != 1 or bk != tk:
            raise ValueError("zero-sum operator bulk-orbit check failed")
    return edges, d2_perm, ops


def _certify_pd_exact(M_int: np.ndarray, K_chol: int, shift_diag: np.ndarray) -> int:
    """Certify M_int >= 0 via overflow-free 3-limb base-2^13 Cholesky residual
    and exact Python-int Gershgorin slack >= 0."""
    d = M_int.shape[0]
    if d > 4096 or not np.array_equal(M_int, M_int.T):
        raise ValueError("matrix not symmetric or too large")
    # Untrusted proposal: factor shifted matrix so residual is strictly diagonally dominant.
    Mf = M_int.astype(np.float64)
    np.fill_diagonal(Mf, Mf.diagonal() - shift_diag)
    Lf = np.linalg.cholesky(Mf)
    L_int = np.rint(Lf * K_chol).astype(np.int64)
    if int(np.max(np.abs(L_int))) >= (1 << 38):
        raise ValueError("L_int exceeds 3-limb range")
    B = 1 << 13
    half = B >> 1

    def split_int(X):
        r = ((X + half) % B) - half
        return r, (X - r) // B

    l0, x1 = split_int(L_int)
    l1, l2 = split_int(x1)
    if not (np.array_equal(l0 + B * l1 + B * B * l2, L_int)
            and int(np.max(np.abs(l0))) <= half
            and int(np.max(np.abs(l1))) <= half
            and int(np.max(np.abs(l2))) <= half):
        raise ValueError("limb split verification failed")
    # Every partial sum in f_a @ f_b.T is <= d * 4096^2 <= 2.91e10 << 2^53 (EXACT in IEEE-754 float64).
    f0, f1, f2 = l0.astype(np.float64), l1.astype(np.float64), l2.astype(np.float64)
    p00 = (f0 @ f0.T).astype(np.int64)
    p01 = (f0 @ f1.T).astype(np.int64)
    p02 = (f0 @ f2.T).astype(np.int64)
    p11 = (f1 @ f1.T).astype(np.int64)
    p12 = (f1 @ f2.T).astype(np.int64)
    p22 = (f2 @ f2.T).astype(np.int64)
    S0 = p00
    S1 = p01 + p01.T
    S2 = p02 + p02.T + p11
    S3 = p12 + p12.T
    S4 = p22
    K2 = K_chol * K_chol
    limbs_K2 = []
    kk = K2
    while kk:
        limbs_K2.append(kk & (B - 1))
        kk >>= 13
    limbs_M = []
    mm = M_int.copy()
    while np.any(mm != 0):
        r, mm = split_int(mm)
        limbs_M.append(r)
    acc = [np.zeros((d, d), dtype=np.int64) for _ in range(max(len(limbs_M) + len(limbs_K2), 5) + 2)]
    for ia, a in enumerate(limbs_M):
        for ib, b in enumerate(limbs_K2):
            if b:
                acc[ia + ib] += a * b
    for is_, s_mat in enumerate((S0, S1, S2, S3, S4)):
        acc[is_] -= s_mat
    for i in range(len(acc) - 1):
        r, q = split_int(acc[i])
        acc[i] = r
        acc[i + 1] += q
    for i in range(4, len(acc)):
        if not np.all(acc[i] == 0):
            raise ValueError(f"residual limb {i} nonzero")
    R = acc[0] + B * acc[1] + (B * B) * acc[2] + (B * B * B) * acc[3]
    if int(np.max(np.abs(R))) * d >= (1 << 62):
        raise ValueError("Gershgorin sum could overflow int64")
    abs_R = np.abs(R)
    min_slack = None
    for i in range(d):
        s_off = int(np.sum(abs_R[i], dtype=np.int64)) - int(abs_R[i, i])
        sl = int(R[i, i]) - s_off
        if min_slack is None or sl < min_slack:
            min_slack = sl
    if min_slack < 0:
        raise ValueError(f"Gershgorin slack negative: {min_slack}")
    return min_slack


def _certify_dogbone16():
    edges, d2_perm, ops = _build_dogbone16_ops()
    raw = zlib.decompress(base64.b64decode(DUAL_ZLIB_B64)).decode("ascii")
    c_int = [int(x) for x in raw.split(",")]
    if len(c_int) != len(ops):
        raise ValueError("dual length mismatch")

    # Exact bond-RP correlation weights: u = (1/5, 4/5), v = (1/3, 1/3, 1/3), x in {1, 2}, lam = 3.
    w_dist = defaultdict(Fraction)
    uw = (Fraction(1, 5), Fraction(4, 5))
    vw = (Fraction(1, 3), Fraction(1, 3), Fraction(1, 3))
    for x in (1, 2):
        for u1, wu1 in enumerate(uw):
            for u2, wu2 in enumerate(uw):
                for v1, wv1 in enumerate(vw):
                    for v2, wv2 in enumerate(vw):
                        key = tuple(sorted((x + u1 + u2, abs(v1 - v2))))
                        w_dist[key] += Fraction(1, 2) * wu1 * wu2 * wv1 * wv2
    if sum(w_dist.values()) != 1:
        raise ValueError("weights do not sum to 1")
    c10 = w_dist.pop((0, 1))
    lam = Fraction(3)

    term_coeff = defaultdict(Fraction)
    for e in edges:
        term_coeff[(e,)] += Fraction(2, len(edges))
    for d, wt in w_dist.items():
        ms = [
            ((i, j),) for i in range(N_SITES) for j in range(i + 1, N_SITES)
            if tuple(sorted((abs(SITES[i][0] - SITES[j][0]), abs(SITES[i][1] - SITES[j][1])))) == d
        ]
        if not ms:
            raise ValueError(f"distance {d} absent in dogbone16")
        sgn = 1 if (d[0] + d[1]) % 2 == 0 else -1
        # lam * (1/3) = 1 cancels identically.
        w_pair = Fraction(-sgn) * lam * Fraction(1, 3) * wt / len(ms)
        for t_ in ms:
            term_coeff[t_] += w_pair
    for m, (base_ms, targ_ms) in enumerate(ops):
        cm = Fraction(c_int[m], W_C)
        if cm == 0:
            continue
        wb = -cm / len(base_ms)
        wt = cm / len(targ_ms)
        for t_ in base_ms:
            term_coeff[t_] += wb
        for t_ in targ_ms:
            term_coeff[t_] += wt

    S_M = 1
    for t_, cf in term_coeff.items():
        if cf != 0:
            S_M = math.lcm(S_M, (cf * (Fraction(1, 4) ** len(t_))).denominator)
    term_int = []
    for t_, cf in term_coeff.items():
        if cf == 0:
            continue
        v_f = cf * S_M * (Fraction(1, 4) ** len(t_))
        if v_f.denominator != 1:
            raise ValueError("non-integer scaled term")
        term_int.append((t_, v_f.numerator))

    # Build unnormalized exact integer D_2 x Z_2 basis of S_z = 0 (dim = 12870).
    basis = np.array([m for m in range(1 << N_SITES) if m.bit_count() == 8], dtype=np.int32)
    dim = len(basis)
    bidx = np.full(1 << N_SITES, -1, dtype=np.int32)
    bidx[basis] = np.arange(dim, dtype=np.int32)
    mask_all = (1 << N_SITES) - 1

    def perm_map(p, flip=False):
        out = np.zeros(dim, dtype=np.int32)
        for i in range(N_SITES):
            out |= ((basis >> i) & 1) << p[i]
        if flip:
            out ^= mask_all
        return bidx[out]

    syms = [perm_map(p, f) for p in d2_perm for f in (0, 1)]
    bnames = []
    b_col, b_sgn, b_m2, b_dim = {}, {}, {}, {}
    tot_dim = 0
    for sx in (1, -1):
        for sy in (1, -1):
            for sf in (1, -1):
                nm = f"{sx:+d}{sy:+d}{sf:+d}"
                bnames.append(nm)
                used = np.zeros(dim, dtype=bool)
                bc = np.full(dim, -1, dtype=np.int32)
                bs = np.zeros(dim, dtype=np.int64)
                m2s = []
                col = 0
                for r in range(dim):
                    if used[r]:
                        continue
                    acc = {}
                    for gi in range(4):
                        cx = sx if gi in (1, 3) else 1
                        cy = sy if gi in (2, 3) else 1
                        for f in (0, 1):
                            idx2 = int(syms[2 * gi + f][r])
                            acc[idx2] = acc.get(idx2, 0) + cx * cy * (sf if f else 1)
                            used[idx2] = True
                    vals = [v for v in acc.values() if v != 0]
                    if vals:
                        g = 0
                        for v in vals:
                            g = math.gcd(g, abs(v))
                        m2 = 0
                        for idx2, v in acc.items():
                            if v != 0:
                                sv = v // g
                                if sv not in (-1, 1):
                                    raise ValueError("basis entry not in {-1, +1}")
                                bc[idx2] = col
                                bs[idx2] = sv
                                m2 += 1
                        m2s.append(m2)
                        col += 1
                b_col[nm], b_sgn[nm] = bc, bs
                b_m2[nm] = np.array(m2s, dtype=np.int64)
                b_dim[nm] = col
                tot_dim += col
    if tot_dim != dim:
        raise ValueError(f"symmetry blocks do not span S_z=0: {tot_dim} != {dim}")

    G = {k: np.zeros((b_dim[k], b_dim[k]), dtype=np.int64) for k in bnames}
    for t_, v_int in term_int:
        nt = len(t_)
        ds = [np.where(((basis >> i) & 1) == ((basis >> j) & 1), 1, -1).astype(np.int64) for i, j in t_]
        ss = [((basis >> i) & 1) != ((basis >> j) & 1) for i, j in t_]
        ms = [(1 << i) | (1 << j) for i, j in t_]
        dval = ds[0] * v_int
        for q in range(1, nt):
            dval = dval * ds[q]
        offs = []
        for sub in range(1, 1 << nt):
            mask_s = np.ones(dim, dtype=bool)
            xm = 0
            w = v_int
            wt = None
            for q in range(nt):
                if (sub >> q) & 1:
                    mask_s &= ss[q]
                    xm ^= ms[q]
                    w *= 2
                else:
                    wt = ds[q] if wt is None else wt * ds[q]
            rows = np.nonzero(mask_s)[0]
            if len(rows):
                dst = bidx[basis[rows] ^ xm]
                offs.append((rows, dst, w if wt is None else wt[rows] * w))
        for k in bnames:
            bc, bs = b_col[k], b_sgn[k]
            Mk = G[k]
            ok = bc >= 0
            np.add.at(Mk, (bc[ok], bc[ok]), dval[ok])
            for rows, dst, w in offs:
                c1, c2 = bc[rows], bc[dst]
                okf = (c1 >= 0) & (c2 >= 0)
                if np.any(okf):
                    ss_ = bs[rows[okf]] * bs[dst[okf]]
                    ww = w if isinstance(w, int) else w[okf]
                    np.add.at(Mk, (c1[okf], c2[okf]), ss_ * ww)

    # Untrusted float64 minimum eigenvalue proposal:
    ew_min = 1e9
    for k in bnames:
        inv_s = 1.0 / np.sqrt(b_m2[k].astype(np.float64))
        Mf = (G[k].astype(np.float64) / float(S_M)) * inv_s[:, None] * inv_s[None, :]
        ew_k = float(np.linalg.eigvalsh(Mf)[0])
        if ew_k < ew_min:
            ew_min = ew_k
    e_min_int = int(math.floor((ew_min - 3e-6) * S_M))
    K_chol = 1 << 16
    for k in bnames:
        Mk = G[k].copy()
        np.fill_diagonal(Mk, Mk.diagonal() - e_min_int * b_m2[k])
        _certify_pd_exact(Mk, K_chol, (1.5e-6 * S_M) * b_m2[k].astype(np.float64))
    return Fraction(e_min_int, S_M), c10, lam


def _ceil_dec_str(q: Fraction, ndigits: int = 7) -> str:
    scale = 10 ** ndigits
    num = (q.numerator * scale + q.denominator - 1) // q.denominator
    whole, frac = divmod(num, scale)
    return f"{whole}.{frac:0{ndigits}d}"


def main():
    try:
        e_inf_iv, _lam_iv = _certify_e_ub()
        e_ub_rat = Fraction(e_inf_iv[1])  # exact dyadic upper bound >= true E_INF
        e_min_rat, c10, lam = _certify_dogbone16()
        b_exact = (Fraction(1) / lam - c10 / 6) * e_ub_rat - e_min_rat / lam
        b_str = _ceil_dec_str(b_exact, 7)
        b_frac = Fraction(b_str)
        if not (Fraction(0) < b_frac and b_exact <= b_frac < Fraction(1, 12)):
            raise RuntimeError(f"bound did not beat 1/12: {b_str}")
        print(json.dumps({"interval": ["0", b_str]}))
    except Exception as exc:
        sys.stderr.write(f"fallback triggered: {exc}\n")
        print(json.dumps({"interval": FALLBACK}))


if __name__ == "__main__":
    main()
