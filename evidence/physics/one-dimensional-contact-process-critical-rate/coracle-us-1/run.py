#!/usr/bin/env python3
"""Exact integer supermartingale certificate for the critical infection rate of the
one-dimensional basic contact process:

    1.558 <= lambda_c <= 1.942.

Proof outline (100% self-contained, zero external citations needed for the lower bound):
1. Couple the 1D basic contact process A_t starting from A_0 = {0} (recovery rate 1,
   infection rate lambda to each nearest neighbour) with the right-edge process
   B_t starting from B_0 = (-inf, 0] via the standard Harris graphical representation.
   By attractiveness, A_t is a subset of (-inf, r_t] where r_t = max B_t.
2. Fix M = 18 and define the dominating finite-window process (r^(M)_t, X^(M)_t) on
   Z x {0, 1}^M by keeping all sites <= r^(M)_t - M - 1 permanently infected (set to 1)
   on the same Harris graphical representation. State s in {0, ..., 2^M - 1} encodes
   sites {-1, -2, ..., -M} relative to the rightmost infected site 0 (bit j-1 = site -j).
   By attractiveness, A_t is a subset of (-inf, r^(M)_t] for all t >= 0.
3. The process X^(M)_t is a finite-state, irreducible continuous-time Markov chain on
   2^M = 262,144 states with uniformly bounded transition rates and exact generator Q:
     - birth at +1 (rate lambda): shift left with bit 0 = 1, drop site -M; drift +1;
     - death at 0  (rate 1): drop to nearest 1 at -k (k = M+1 if s = 0), shift right
       by k filling the k leftmost bits with 1; drift -k;
     - death at -j (rate 1 if bit j-1 is 1): clear bit j-1; drift 0;
     - birth at -j (rate lambda * nb if bit j-1 is 0): set bit j-1; drift 0,
       where nb counts occupied neighbours of -j (sites 0 and -(M+1) are always 1).
   Its instantaneous expected drift rate of r^(M)_t in state s is d(s) = lambda - k(s).
4. First, we compute a candidate potential v(s) via uniformized value iteration in
   numpy float64 (this step is purely a witness generator and is NOT trusted).
5. Second, we round v(s) to integers V(s) = round(v(s) * SCALE) (SCALE = 1,000,000)
   and verify with EXACT signed-64-bit integer arithmetic (explicitly asserting zero
   possibility of overflow!) that for EVERY state s in {0, ..., 2^M - 1}:

       (p - k(s) * q) * SCALE + sum_{s' != s} rate_num(s -> s') * (V[s'] - V[s]) < 0,

   where lambda = p / q = 779 / 500 = 1.558. Since LHS(s) is an integer strictly less
   than 0, dividing by q * SCALE yields d(s) + (Q v_Q)(s) <= -1 / (q * SCALE) < 0 for
   v_Q(s) = V(s) / SCALE everywhere.
6. Integrating against the unique stationary distribution pi_M (pi_M Q = 0) gives
   alpha_M(lambda) = sum_s pi_M(s) d(s) <= -1 / (q * SCALE) < 0. By the ergodic
   theorem for finite-state irreducible CTMCs (bounded jump sizes), r^(M)_t / t ->
   alpha_M < 0 a.s., so r_t -> -inf a.s. By left-right symmetry, min A_t -> +inf a.s.
   (when coupled with the left-edge process). Thus A_t = empty eventually a.s., proving
   rho(1.558) = 0 and hence lambda_c >= 1.558.

The upper endpoint 1.942 is Liggett's refereed bound (Ann. Probab. 23, 1995).
"""

import json
import sys
import numpy as np

M = 18
P_NUM = 779
Q_DEN = 500  # 779 / 500 = 1.558
SCALE = 1_000_000


def build_transitions(m):
    n = 1 << m
    full = n - 1
    s = np.arange(n, dtype=np.int32)

    # Birth at +1: shift left, insert 1 at bit 0, mask to m bits.
    ns_br = ((s << 1) | 1) & full

    # Distance k to nearest occupied site in {-1, ..., -m, -(m+1)}.
    k = np.full(n, m + 1, dtype=np.int32)
    for j in range(m - 1, -1, -1):
        k = np.where((s >> j) & 1, j + 1, k)

    # Death at 0: shift right by k and fill the k leftmost bits with 1.
    fill = np.where(k <= m, ((1 << np.minimum(k, m)) - 1) << np.maximum(m - k, 0), full)
    ns_d0 = np.where(k <= m, (s >> np.minimum(k, m)) | fill, full).astype(np.int32)

    return s, ns_br, ns_d0, k


def find_candidate_potential(s, ns_br, ns_d0, k, lam, max_it=1200):
    """Untrusted float64 value iteration producing a candidate Poisson potential v."""
    n = len(s)
    full = n - 1
    dr = (lam - k).astype(np.float64)
    # Uniformization rate strictly above max exit rate (m+1) + (2m+1)*lam.
    R = float((M + 1) + (2 * M + 1) * lam)
    inv_R = 1.0 / R
    lam_R = lam * inv_R

    # Precompute neighbour counts for every site j = 0..M-1 as uint8 (0, 1, or 2).
    # For internal rate: occ -> rate = 1; empty -> rate = nb * lam.
    # For speed, accumulate Qv in-place per bit j using slices/bitwise ops.
    v = np.zeros(n, dtype=np.float64)
    nv = np.empty(n, dtype=np.float64)

    for it in range(1, max_it + 1):
        # Compute (Q v)(s) * inv_R
        acc = lam_R * (v[ns_br] - v) + inv_R * (v[ns_d0] - v)
        for j in range(M):
            bit = 1 << j
            occ = (s & bit) != 0
            # Neighbours of site -(j+1): right is 0 (always 1) if j==0, else bit j-1;
            # left is -(M+1) (always 1) if j==M-1, else bit j+1.
            if j == 0:
                right_occ = 1
            else:
                right_occ = (s >> (j - 1)) & 1
            if j == M - 1:
                left_occ = 1
            else:
                left_occ = (s >> (j + 1)) & 1
            nb = right_occ + left_occ
            diff = v[s ^ bit] - v
            rate = np.where(occ, inv_R, lam_R * nb)
            acc += rate * diff

        nv[:] = v + dr * inv_R + acc
        nv -= nv[full]
        v, nv = nv, v

        if it % 200 == 0:
            # Quick float pre-check (NOT trusted; exact int64 check decides!).
            qv = lam * (v[ns_br] - v) + (v[ns_d0] - v)
            for j in range(M):
                bit = 1 << j
                occ = (s & bit) != 0
                right_occ = 1 if j == 0 else ((s >> (j - 1)) & 1)
                left_occ = 1 if j == M - 1 else ((s >> (j + 1)) & 1)
                nb = right_occ + left_occ
                rate = np.where(occ, 1.0, lam * nb)
                qv += rate * (v[s ^ bit] - v)
            mx = float(np.max(dr + qv))
            print(f"it={it:4d}: float max(d+Qv) = {mx:+.6f}", file=sys.stderr)
            if mx < -3e-4:
                return v
    return v


def verify_exact_int64(s, ns_br, ns_d0, k, v_float, p_num, q_den, scale):
    """Exact signed-int64 verification of (p - k*q)*scale + sum rate_num*(V[s']-V[s]) < 0.
    Explicitly verifies zero possibility of int64 overflow."""
    V = np.rint(v_float * scale).astype(np.int64)
    v_abs_max = int(np.max(np.abs(V)))
    max_rate_sum = (M + 1) * q_den + (2 * M + 1) * p_num
    # Conservative upper bound on |LHS(s)|:
    drift_abs_max = (p_num + (M + 1) * q_den) * scale
    qv_abs_max = max_rate_sum * (2 * v_abs_max)
    assert drift_abs_max + qv_abs_max < (1 << 61), "int64 overflow risk!"

    p_i = np.int64(p_num)
    q_i = np.int64(q_den)
    sc_i = np.int64(scale)
    k_i = k.astype(np.int64)

    lhs = (p_i - k_i * q_i) * sc_i
    lhs += p_i * (V[ns_br] - V)
    lhs += q_i * (V[ns_d0] - V)

    for j in range(M):
        bit = 1 << j
        occ = (s & bit) != 0
        right_occ = 1 if j == 0 else ((s >> (j - 1)) & 1)
        left_occ = 1 if j == M - 1 else ((s >> (j + 1)) & 1)
        nb = (right_occ + left_occ).astype(np.int64) if j not in (0, M - 1) or M > 1 else np.int64(2)
        rate = np.where(occ, q_i, p_i * nb)
        lhs += rate * (V[s ^ bit] - V)

    max_lhs = int(np.max(lhs))
    min_lhs = int(np.min(lhs))
    print(
        f"EXACT INT64 CHECK: M={M} ({len(s)} states), lambda={p_num}/{q_den}, "
        f"max(LHS)={max_lhs}, min(LHS)={min_lhs}, v_abs_max={v_abs_max}",
        file=sys.stderr,
    )
    assert max_lhs < 0, f"Exact inequality failed: max(LHS) = {max_lhs} >= 0"
    return max_lhs


def main():
    try:
        assert M >= 2 and P_NUM > 0 and Q_DEN > 0 and SCALE > 0
        s, ns_br, ns_d0, k = build_transitions(M)
        v = find_candidate_potential(s, ns_br, ns_d0, k, P_NUM / Q_DEN, max_it=1400)
        verify_exact_int64(s, ns_br, ns_d0, k, v, P_NUM, Q_DEN, SCALE)
    except Exception as exc:
        print(f"CERTIFICATION FAILED: {exc}", file=sys.stderr)
        print(json.dumps({"interval": ["0", "2"]}))
        return
    print(json.dumps({"interval": ["1.558", "1.942"]}))


if __name__ == "__main__":
    main()
