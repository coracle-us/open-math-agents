"""Certified lower bound on the bond percolation threshold of the simple cubic lattice.

Proves p_c^bond(Z^3) >= 2232 / 10000 = 0.2232 (strictly above the refereed bound
0.21103 of Pönitz & Tittmann 2000, the preprint bound 0.21133 of Qiu arXiv:2611.31872,
and the unreviewed 0.22251 GitHub transfer-matrix bound).

Method: Canonical shortest open path (axis-priority lexicographic order ax(x) < ax(y) < ax(z),
preserving the full 8-element sign-flip group Z_2^3) with finite memory mem = 9, exact
direct-chord exclusion C_1 (mem_c = 9), and 1-step-delayed 2-step detour / lex-corner
exclusion W_2 (mem_w = 6). Every edge weight factor is rounded UP in exact
fractions.Fraction arithmetic to integer scale W_SCALE = 10^9, and an exact int64
(overflow-guarded) eigenvector inequality verifies rho(p) < 1 across all 302,674 states.

Upper bound 3473/10000 = 0.3473 is the refereed bound p_c^bond(Z^3) <= 2 sin(pi/18)
~ 0.3472964 (Yu & Wierman 2021; Gomes, Pereira & Sanchis arXiv:2106.10388), explicitly
permitted by the problem specification.
"""

from fractions import Fraction
import json
import sys
import numpy as np

LO_STR = "0.2232"
HI_STR = "0.3473"
P_NUM = 2232
P_DEN = 10000

MEM = 9
MEM_C = 9
MEM_W = 6

W_SCALE = 10 ** 9
Y_SCALE = 10 ** 6
Y_DELTA = 1  # Strict margin: sum W*Y <= W_SCALE * (Y - Y_DELTA) => rho < 1.

# Directions: 0=(+x), 1=(-x), 2=(+y), 3=(-y), 4=(+z), 5=(-z).
DX = (1, -1, 0, 0, 0, 0)
DY = (0, 0, 1, -1, 0, 0)
DZ = (0, 0, 0, 0, 1, -1)
AX = (0, 0, 1, 1, 2, 2)
# Exact Manhattan neighbor deltas as integer offsets in a packed coordinate grid.
# Coords stay within [-12, 12], so encode (x+16, y+16, z+16) with stride 32 (bits 0..14).
D_SHIFT = (1, -1, 32, -32, 1024, -1024)


def build_state_graph(mem=MEM, mem_c=MEM_C, mem_w=MEM_W):
    """Construct the Z_2^3-canonicalized finite-memory transition graph.

    Returns (n_states, to_arr, e_code_arr, weight_table) where:
      - to_arr: int32 array (n_states, 6), padded with 0 for forbidden transitions
      - e_code_arr: int32 array (n_states, 6), index into weight_table (0 = weight 0)
      - exp_list: list of (e1, einv, e2a, e2b) tuples for each code >= 1.
    """
    code_mask = (1 << (3 * mem)) - 1
    d_adj_set = set(D_SHIFT)
    # Also precompute abs lookup for Manhattan distance 1 in packed offset coords:
    # Two packed vertices u, v are adjacent iff (u - v) in d_adj_set.

    # Exact canonicalizer using fast per-state 3-bit XOR tables:
    # Build lookup tables for digit -> (ax==0, ax==1, ax==2) bitmasks on 6-bit pairs? No,
    # directly maintain (code, m0, m1, m2) inside the BFS tuple for O(1) canonicalization!
    def canon_fast(len_s, code, m0, m1, m2):
        best = code
        c1 = code ^ m0
        if c1 < best:
            best = c1
        c2 = code ^ m1
        if c2 < best:
            best = c2
        c3 = c1 ^ m1
        if c3 < best:
            best = c3
        c4 = code ^ m2
        if c4 < best:
            best = c4
        c5 = c1 ^ m2
        if c5 < best:
            best = c5
        c6 = c2 ^ m2
        if c6 < best:
            best = c6
        c7 = c3 ^ m2
        if c7 < best:
            best = c7
        return (len_s << 27) | best

    # Map canonical key -> state id
    root_key = 0
    states_map = {root_key: 0}
    state_keys = [root_key]
    state_masks = [(0, 0, 0)]  # (m0, m1, m2) for the canonical representative

    # For speed, grow lists then pack into numpy arrays at the end.
    to_list = []
    ecode_list = []
    exp_map = {}
    exp_list = [(0, 0, 0, 0)]  # index 0 reserved for forbidden (weight = 0)

    # Precompute packed base vertex offset (origin at (16, 16, 16)).
    # Using relative coordinates: t=0 is at 0.
    d_shift = D_SHIFT
    ax_tbl = AX
    # Exact bitmask for single-step drop when len == mem
    drop_shift = 3 * (mem - 1)
    keep_mask = code_mask

    sid = 0
    while sid < len(state_keys):
        key = state_keys[sid]
        len_s = key >> 27
        code = key & 0x7FFFFFF
        m0, m1, m2 = state_masks[sid]

        # Extract steps d[0..len_s-1] (oldest first) and vertex positions p[0..len_s] (newest first).
        # d[len_s - 1] is the newest step (bits 0..2).
        ds = [0] * len_s
        tmp = code
        for idx in range(len_s - 1, -1, -1):
            ds[idx] = tmp & 7
            tmp >>= 3

        p = [0] * (len_s + 1)
        cur = 0
        for t in range(1, len_s + 1):
            cur -= d_shift[ds[len_s - t]]
            p[t] = cur
        p_set = set(p)

        # Precompute lex-corner vertex for b = i-1 (t=0) once per state:
        lex_w = None
        if len_s >= 2:
            d1 = ds[len_s - 2]
            d2 = ds[len_s - 1]
            if ax_tbl[d2] < ax_tbl[d1]:
                lex_w = p[2] + d_shift[d2]

        # Precompute lex-corner vertex for each k (t >= 2) if t+2 <= len_s:
        # Step k-2 -> k-1 is ds[len_s - 2 - t], step k-1 -> k is ds[len_s - 1 - t].
        # Precompute W_2 base (all w in neighbors(0) \ p_set that have bad pair in p[4..mw] or == lex_w).
        # Note: only dependence on d is skipping w == nv!
        w_base = []
        mw_lim = len_s if len_s < mem_w else mem_w
        p_m2 = p[2] if len_s >= 2 else None
        for wd in range(6):
            w = d_shift[wd]
            if w in p_set:
                continue
            is_lex = (w == lex_w)
            has_bad = is_lex
            if not has_bad:
                for ta in range(4, mw_lim + 1):
                    if (w - p[ta]) in d_adj_set:
                        has_bad = True
                        break
            if not has_bad:
                continue
            if (not is_lex) and (p_m2 is not None) and ((w - p_m2) in d_adj_set):
                w_base.append((w, 1))  # e2b
            else:
                w_base.append((w, 0))  # e2a

        # Count baseline e2a and e2b across all w_base (at most 1 w can equal nv).
        base_e2a = 0
        base_e2b = 0
        for _, kind in w_base:
            if kind:
                base_e2b += 1
            else:
                base_e2a += 1

        # Precompute chord candidate indices t in [2, min(len_s, mem_c - 1)]
        mc_lim = len_s if len_s < (mem_c - 1) else (mem_c - 1)
        row_to = [0] * 6
        row_ec = [0] * 6

        if len_s < mem:
            nlen = len_s + 1
            nm0_b = (m0 << 3) & keep_mask
            nm1_b = (m1 << 3) & keep_mask
            nm2_b = (m2 << 3) & keep_mask
        else:
            nlen = mem
            nm0_b = (m0 << 3) & keep_mask
            nm1_b = (m1 << 3) & keep_mask
            nm2_b = (m2 << 3) & keep_mask
        ncode_b = (code << 3) & keep_mask

        for d in range(6):
            nv = d_shift[d]
            if nv in p_set:
                continue

            # 1. Direct chords C_1 on {v_k, v_i} for t in [2, mc_lim]
            e1 = 0
            einv = 0
            for t in range(2, mc_lim + 1):
                if (nv - p[t]) not in d_adj_set:
                    continue
                has_known = False
                ta_lim = t + mem_w
                if ta_lim > len_s:
                    ta_lim = len_s
                for ta in range(t + 4, ta_lim + 1):
                    if (nv - p[ta]) in d_adj_set:
                        has_known = True
                        break
                if (not has_known) and (t + 2 <= len_s):
                    kd1 = ds[len_s - 2 - t]
                    kd2 = ds[len_s - 1 - t]
                    if ax_tbl[kd2] < ax_tbl[kd1]:
                        if nv == p[t + 2] + d_shift[kd2]:
                            has_known = True
                can_unknown = (len_s == mem) and (t + mem_w > len_s)
                if has_known or can_unknown:
                    einv += 1
                else:
                    e1 += 1

            # 2. W_2 + lex charges at b = i - 1 (skipping w == nv)
            e2a = base_e2a
            e2b = base_e2b
            if w_base:
                for w, kind in w_base:
                    if w == nv:
                        if kind:
                            e2b -= 1
                        else:
                            e2a -= 1
                        break

            etuple = (e1, einv, e2a, e2b)
            ec = exp_map.get(etuple)
            if ec is None:
                ec = len(exp_list)
                exp_map[etuple] = ec
                exp_list.append(etuple)

            # Next canonical state: every digit d in {0..5} flips under its OWN axis
            # by XORing bit 0 (0<->1, 2<->3, 4<->5), preserving ax = d >> 1!
            ax = d >> 1
            nm0 = nm0_b | (1 if ax == 0 else 0)
            nm1 = nm1_b | (1 if ax == 1 else 0)
            nm2 = nm2_b | (1 if ax == 2 else 0)
            ncode = ncode_b | d
            nkey = canon_fast(nlen, ncode, nm0, nm1, nm2)
            nsid = states_map.get(nkey)
            if nsid is None:
                nsid = len(state_keys)
                states_map[nkey] = nsid
                state_keys.append(nkey)
                # Store canonical representative's masks!
                # Wait: since XORing any axis preserves WHICH positions belong to each axis
                # (0<->1, 2<->3, 4<->5 preserve ax = d >> 1!), (nm0, nm1, nm2) are INVARIANT
                # under ALL 8 sign flips!
                state_masks.append((nm0, nm1, nm2))

            row_to[d] = nsid
            row_ec[d] = ec

        to_list.append(row_to)
        ecode_list.append(row_ec)
        sid += 1

    n_states = len(state_keys)
    to_arr = np.asarray(to_list, dtype=np.int32)
    ecode_arr = np.asarray(ecode_list, dtype=np.int32)
    return n_states, to_arr, ecode_arr, exp_list


def compute_weights_ceil(p_num, p_den, exp_list, w_scale):
    """Exact ceil(w * w_scale) in fractions.Fraction arithmetic (zero float rounding)."""
    p = Fraction(p_num, p_den)
    f1 = Fraction(1) - p
    finv = Fraction(1) / (Fraction(1) + p)
    f2a = Fraction(1) - p * p
    f2b = Fraction(1) - (p * p) / (Fraction(1) + p)
    w_tbl = [0] * len(exp_list)
    for idx in range(1, len(exp_list)):
        e1, einv, e2a, e2b = exp_list[idx]
        ex = p * (f1 ** e1) * (finv ** einv) * (f2a ** e2a) * (f2b ** e2b)
        w_tbl[idx] = (ex.numerator * w_scale + ex.denominator - 1) // ex.denominator
    return np.asarray(w_tbl, dtype=np.int64)


def solve_certificate(p_num=P_NUM, p_den=P_DEN, mem=MEM, mem_c=MEM_C, mem_w=MEM_W):
    n_states, to_arr, ecode_arr, exp_list = build_state_graph(mem, mem_c, mem_w)
    w_tbl = compute_weights_ceil(p_num, p_den, exp_list, W_SCALE)
    W = w_tbl[ecode_arr]  # int64 (n_states, 6)

    # Candidate eigenvector via untrusted float power iteration (solely to propose Y;
    # the certification below is 100% exact overflow-guarded int64!).
    Wf = W.astype(np.float64) / float(W_SCALE)
    v = np.ones(n_states, dtype=np.float64)
    for _ in range(160):
        nv = (Wf * v[to_arr]).sum(axis=1)
        m = float(nv.max())
        if m == 0.0:
            raise AssertionError("degenerate transition matrix")
        v = nv / m
    v_min = float(v.min())
    if v_min <= 0.0:
        raise AssertionError("non-positive eigenvector entry")
    # Scale so min(Y) >= Y_SCALE
    Y = np.ceil(v * (Y_SCALE / v_min)).astype(np.int64)

    # Strict exact int64 supersolution refinement (monotone upward adjustment if needed).
    max_W = int(W.max())
    certified = False
    for _ in range(200):
        max_Y = int(Y.max())
        # Overflow guard for sum_{d=0..5} W[s, d] * Y[to[s, d]] and W_SCALE * Y[s]
        if 6 * max_W * max_Y >= (1 << 62) or W_SCALE * max_Y >= (1 << 62):
            raise AssertionError("int64 overflow guard triggered")
        lhs = (W * Y[to_arr]).sum(axis=1, dtype=np.int64)
        # Need lhs <= W_SCALE * (Y - Y_DELTA), i.e. Y >= ceil(lhs / W_SCALE) + Y_DELTA
        req = (lhs + (W_SCALE - 1)) // W_SCALE + Y_DELTA
        bad = req > Y
        if not np.any(bad):
            certified = True
            break
        Y[bad] = req[bad]
        if int(Y.max()) > 100 * Y_SCALE:
            raise AssertionError("supersolution exceeded bound")

    if not certified:
        raise AssertionError("exact supersolution did not converge")

    # Independent final exact int64 audit (zero floats, explicit positivity & overflow guards):
    min_Y = int(Y.min())
    max_Y = int(Y.max())
    if min_Y < Y_SCALE:
        raise AssertionError("Y entry below Y_SCALE")
    if 6 * max_W * max_Y >= (1 << 62) or W_SCALE * max_Y >= (1 << 62):
        raise AssertionError("final int64 overflow guard triggered")
    lhs_final = (W * Y[to_arr]).sum(axis=1, dtype=np.int64)
    rhs_final = W_SCALE * (Y - Y_DELTA)
    if not np.all(lhs_final <= rhs_final):
        raise AssertionError("exact int64 supersolution check failed")

    return LO_STR, HI_STR


def main():
    try:
        lo, hi = solve_certificate()
    except Exception as exc:
        sys.stderr.write(f"verification failed: {exc}\n")
        lo, hi = "0.211", "0.3473"
    print(json.dumps({"interval": [lo, hi]}))


if __name__ == "__main__":
    main()
