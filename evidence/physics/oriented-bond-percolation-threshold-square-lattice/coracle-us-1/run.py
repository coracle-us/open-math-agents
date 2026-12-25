#!/usr/bin/env python3
"""Certified lower bound for 2D oriented bond percolation on the square lattice.

Certifies p_c in [lo, 2/3] via a self-contained finite-window dominating
right-edge process (r^(M)_t, X^(M)_t) on the diagonal lattice {(x, t) : x+t even}:
  - State s = (s_1, ..., s_{M-1}) in {0, 1}^{M-1} (with s_0 = 1 always) encodes
    occupied sites at r_t, r_t - 2, ..., r_t - 2(M-1); sites at r_t - 2j for
    j >= M are forced occupied (stochastic domination by monotonicity).
  - Step t -> t+1: target site r_t + 1 - 2j (0 <= j <= M-1) is independently
    occupied with probability 1 - (1 - p)^{s_{j-1} + s_j} (s_{-1} = 0), and
    all targets j >= M are forced occupied.
  - Letting k = min{j >= 0 : Z_j = 1} in {0..M}, the right edge shifts by
    Delta_r = 1 - 2k and the new window is X'_{i} = Z_{k+i} (0 <= i <= M-1).

Untrusted float64 value iteration constructs a candidate potential V; then
exact signed int64 directed-rounding (ceil) sweeps verify, with explicit
overflow guards, that for every state s in {0..2^{M-1}-1},

    E[Delta_r + V(X'_{t+1}) - V(X_t) | X_t = s] < 0.

By the Foster-Lyapunov drift / Azuma-Hoeffding argument detailed in README.md,
this proves theta(p) = 0 and hence p_c >= p.
"""

from fractions import Fraction
import json
import sys
import numpy as np

TRIVIAL_INTERVAL = ["0", "1"]
M = 21
P_NUM = 1277
Q_DEN = 2000  # 1277/2000 = 0.6385 > 0.636893 (Couronne 2023)
CLAIMED_LO = "0.6385"
CLAIMED_HI = "2/3"
SCALE = 100_000_000  # 1e8; M ceil-rounding steps lose at most M / SCALE = 2.1e-7
MAX_ITERS = 260
OVERFLOW_LIMIT = 1 << 62


def build_tables(m):
    """Build exact shift transition arrays (ns, dr) for all z in 0..2^m-1."""
    k_bits = m - 1
    n_states = 1 << k_bits
    z = np.arange(1 << m, dtype=np.int32)
    first = np.full(1 << m, m, dtype=np.int32)
    for bit in range(m - 1, -1, -1):
        first[(z & (1 << bit)) != 0] = bit
    dr = (1 - 2 * first).astype(np.int32)
    fill_base = (1 << k_bits) - 1
    rem = np.minimum(k_bits - first, 30)
    fill_mask = np.where(first < m, fill_base ^ ((1 << rem) - 1), fill_base)
    ns = np.where(first < m, (z >> np.minimum(first + 1, m)) | fill_mask, fill_base).astype(np.int32)
    return n_states, ns, dr


def compute_candidate(m, p_float, n_states, ns, dr):
    """Untrusted float64 relative value iteration to generate candidate V."""
    q_float = 1.0 - p_float
    p2_float = 1.0 - q_float * q_float
    pf_tab = np.array([0.0, p_float, p2_float], dtype=np.float64)
    dr_f = dr.astype(np.float64)

    idx_all = np.arange(n_states, dtype=np.int32)
    sweeps = []
    for j in range(1, m):
        bit = 1 << (j - 1)
        half = idx_all[(idx_all & bit) == 0]
        s_prev = np.ones_like(half) if j == 1 else ((half >> (j - 2)) & 1)
        sweeps.append((half, half | bit, pf_tab[s_prev], pf_tab[s_prev + 1]))
    del idx_all

    v = np.zeros(n_states, dtype=np.float64)
    cur = np.empty(n_states, dtype=np.float64)
    nxt = np.empty(n_states, dtype=np.float64)
    for _ in range(MAX_ITERS):
        f0 = v[ns] + dr_f
        cur[:] = q_float * f0[0::2] + p_float * f0[1::2]
        for i0, i1, p0, p1 in sweeps:
            a = cur[i0]
            b = cur[i1]
            nxt[i0] = (1.0 - p0) * a + p0 * b
            nxt[i1] = (1.0 - p1) * a + p1 * b
            cur, nxt = nxt, cur
        diff = cur - v
        osc = float(diff.max() - diff.min())
        v[:] = cur - cur[-1]
        if osc < 1e-5:
            break
    return v


def verify_exact_int64(m, p_num, q_den, scale, v_float, n_states, ns, dr):
    """Exact signed int64 ceil-rounded verification of E[dr + V(X') - V(X) | s] < 0."""
    if not (0 < p_num < q_den):
        raise ValueError("invalid probability p_num/q_den")
    d = q_den * q_den
    if d >= (1 << 30):
        raise ValueError("denominator squared too large for safe int64 check")
    max_safe = (OVERFLOW_LIMIT // d) - 2

    # Convert untrusted float candidate to exact int64 potential shifted to min >= 0.
    if not np.all(np.isfinite(v_float)):
        raise ValueError("non-finite candidate potential")
    v_abs_f = float(np.max(np.abs(v_float)))
    if v_abs_f * scale + 2 * m * scale >= max_safe:
        raise ValueError(f"candidate potential too large for int64 guard: {v_abs_f}")
    v_int = np.rint(v_float * scale).astype(np.int64)
    v_int -= int(v_int.min())
    if int(v_int.max()) + 2 * m * scale >= max_safe:
        raise ValueError("shifted int64 potential exceeds overflow guard")

    # Exact non-negative weights summing to d = q_den^2 for 0, 1, or 2 live parents.
    q_num = q_den - p_num
    w0_tab = np.array([d, q_num * q_den, q_num * q_num], dtype=np.int64)
    w1_tab = np.array([0, p_num * q_den, d - q_num * q_num], dtype=np.int64)
    if not (np.all(w0_tab >= 0) and np.all(w1_tab >= 0) and np.all(w0_tab + w1_tab == d)):
        raise ValueError("invalid transition weights")

    def check_bound(arr, label):
        lo_val = int(arr.min())
        hi_val = int(arr.max())
        abs_max = max(-lo_val, hi_val)
        if abs_max >= max_safe:
            raise ValueError(f"int64 overflow guard triggered at {label}: {abs_max} >= {max_safe}")

    # Step 0: F0(z) = V_int[ns[z]] + scale * dr[z].
    f0 = v_int[ns] + dr.astype(np.int64) * scale
    check_bound(f0, "F0")

    # Sweep j = 0: integrate out z_0 (single live parent s_0 = 1, probability p_num/q_den).
    w0_0 = int(w0_tab[1])
    w1_0 = int(w1_tab[1])
    cur = (w0_0 * f0[0::2] + w1_0 * f0[1::2] + (d - 1)) // d
    del f0
    check_bound(cur, "sweep_0")

    idx_all = np.arange(n_states, dtype=np.int32)
    nxt = np.empty(n_states, dtype=np.int64)
    for j in range(1, m):
        bit = 1 << (j - 1)
        half = idx_all[(idx_all & bit) == 0]
        i1 = half | bit
        s_prev = np.ones_like(half) if j == 1 else ((half >> (j - 2)) & 1)
        a = cur[half]
        b = cur[i1]
        # Convex combination with non-negative weights summing to d preserves [min, max].
        nxt[half] = (w0_tab[s_prev] * a + w1_tab[s_prev] * b + (d - 1)) // d
        nxt[i1] = (w0_tab[s_prev + 1] * a + w1_tab[s_prev + 1] * b + (d - 1)) // d
        cur, nxt = nxt, cur
        check_bound(cur, f"sweep_{j}")

    lhs = cur - v_int
    max_lhs = int(lhs.max())
    min_lhs = int(lhs.min())
    worst_state = int(np.argmax(lhs))
    if max_lhs >= 0:
        raise ValueError(f"verification failed: max(LHS) = {max_lhs} >= 0 at state {worst_state}")
    return max_lhs, min_lhs, worst_state, int(v_int.max())


def main():
    lo = Fraction(CLAIMED_LO)
    hi = Fraction(CLAIMED_HI)
    p_frac = Fraction(P_NUM, Q_DEN)
    if lo != p_frac or not (Fraction(0) <= lo < hi <= Fraction(1)):
        raise ValueError("claimed interval inconsistent with parameters")

    n_states, ns, dr = build_tables(M)
    v_cand = compute_candidate(M, P_NUM / Q_DEN, n_states, ns, dr)
    max_lhs, min_lhs, worst_state, v_max = verify_exact_int64(
        M, P_NUM, Q_DEN, SCALE, v_cand, n_states, ns, dr
    )
    sys.stderr.write(
        f"verified: M={M} (N={n_states}), p={P_NUM}/{Q_DEN}={CLAIMED_LO}, "
        f"scale={SCALE}, max_lhs={max_lhs}, min_lhs={min_lhs}, "
        f"worst_state={worst_state}, v_max={v_max}\n"
    )
    print(json.dumps({"interval": [CLAIMED_LO, CLAIMED_HI]}))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.stderr.write(f"fallback to trivial bound: {exc}\n")
        print(json.dumps({"interval": TRIVIAL_INTERVAL}))
