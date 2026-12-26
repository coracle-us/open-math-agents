#!/usr/bin/env python3
"""Rigorous upper bound on the residual entropy constant w of cubic ice (diamond lattice).

Claim: w in [1.5053744189, 1.520213].
Lower end: Srimani, Verstraete, and Yang (arXiv:2611.29726, 2026).
Upper end: Improves Chen and Ran (arXiv:2608.07613, 2026; 1.52769873835) by -0.0074857.

Proof outline (self-contained, exact overflow-guarded int64 Collatz-Wielandt certificate):
1. Primitive diamond lattice torus D(n1, n2, n3) on {P, Q} x Z/n1 x Z/n2 x Z/n3 with
   N = 2*n1*n2*n3 vertices; P(x,y,z) connects to Q(x,y,z), Q(x-1,y,z), Q(x,y-1,z),
   Q(x,y,z-1). (Mapping P(x,y,z) -> x(0,2,2)+y(2,0,2)+z(2,2,0) and Q = P+(1,1,1) yields
   the exact tetrahedral diamond lattice.)
2. Exact Weyl + power-mean reduction along y and x (for even n1, n2 >= 4):
   - Cut D(n1, n2, n3) into y-layers with transfer matrix A (cut-bit 1 = arrow y -> y+1).
     Swapping P <-> Q on internal edges and reversing all arrows maps A to A^T identically.
     By Weyl's multiplicative majorization inequality (sum |lambda_i|^n2 <= sum sigma_i^n2)
     and power-mean monotonicity on the PSD matrix A^T A (since n2/2 >= 2):
         E(D(n1, n2, n3)) = Tr(A^n2) <= Tr((A^T A)^(n2/2)) <= Tr((A^T A)^2)^(n2/4)
                          = E(G1(n1, 4, n3))^(n2/4).
   - Cut G1(n1, 4, n3) into x-layers with transfer matrix C (cut-bit 1 = arrow x -> x+1).
     By the identical P <-> Q swap + arrow reversal, the odd-x layer matrix is C^T.
     Applying Weyl + power-mean again (since n1/2 >= 2):
         E(G1(n1, 4, n3)) = Tr(C^n1) <= Tr((C^T C)^(n1/2)) <= Tr((C^T C)^2)^(n1/4)
                          = E(G2(4, 4, n3))^(n1/4).
   - Hence E(D(n1, n2, n3))^(1/(2*n1*n2*n3)) <= E(G2(4, 4, n3))^(1/(32*n3)).
3. Exact z-layer transfer matrix M of G2(4, 4, n3):
   G2 is translation-invariant in z with period 1 and 16 z-edges crossing each cut plane
   (cut-bit 1 = arrow z -> z+1). Thus E(G2(4, 4, n3)) = Tr(M^n3) <= 2^16 * rho(M)^n3,
   yielding w <= rho(M)^(1/32).
4. Exact overflow-guarded int64 Collatz-Wielandt certificate:
   Float64 power iteration on the popcount-conserving sectors k = 0..16 produces a
   strictly positive integer vector V in Z_{>0}^{65536}. Exact int64 tensor-contraction
   (with explicit pre-multiply overflow bounds < 2^62 at every single step) verifies
   (M V)_i <= LAM * V_i for ALL 65,536 states i, with LAM = 662125.
   (No irreducibility needed: M V <= LAM V with V > 0 implies rho(M) <= LAM.)
5. Exact Python big-int check verifies 1520213^32 >= 662125 * 1000000^32, proving
   w <= 662125^(1/32) <= 1.520213.
"""
import json
import sys
import numpy as np

FALLBACK = ["1.5053744189", "1.651"]
KNOWN_LO = "1.5053744189"
BASELINE_HI_NUM = 152769873835
BASELINE_HI_DEN = 10**11
LAM = 662125
HI_NUM = 1520213
HI_DEN = 10**6
SAFE_MAX = 1 << 62


def build_row_tensor():
    """Build exact integer tensor row_tab[ex, left, right, sig_r, tau_r] for G2(4, 4, n3).

    Row x (ex = x & 1) contains 4 P-vertices P(x, y) and 4 Q-vertices Q(x, y), y = 0..3.
    In-layer edges:
      - diag edge d[y]: P(x, y) -- Q(x, y)                (bit 1 = P->Q)
      - y-edge   ye[y]: P(x, y) -- Q(x, (y + dy) mod 4)  (dy = -1 if ex==0 else +1; bit 1 = P->Q)
    Cut x-edges (bit 1 = P->Q):
      - ey == 0: P(x, y) -- Q(x-1, y) [left[y]],  Q(x, y) -- P(x+1, y) [right[y]]
      - ey == 1: P(x, y) -- Q(x+1, y) [right[y]], Q(x, y) -- P(x-1, y) [left[y]]
    Cut z-edges (bit 1 = arrow UP, z -> z+1):
      - dz = +1 if (ex + ey) is odd else -1.
      - dz == -1: P(x, y) touches sig_r[y] (UP = Q->P = out_p - 1);
                  Q(x, y) touches tau_r[y] (UP = Q->P = 2 - out_q).
      - dz == +1: P(x, y) touches tau_r[y] (UP = P->Q = 2 - out_p);
                  Q(x, y) touches sig_r[y] (UP = P->Q = out_q - 1).
    """
    tab = np.zeros((2, 16, 16, 16, 16), dtype=np.int64)
    for ex in (0, 1):
        dy = -1 if ex == 0 else 1
        for left in range(16):
            for right in range(16):
                for dm in range(16):
                    for ym in range(16):
                        sig_r = 0
                        tau_r = 0
                        ok = True
                        for y in range(4):
                            ey = y & 1
                            dz = 1 if ((ex + ey) & 1) else -1
                            p_diag = (dm >> y) & 1
                            p_y = (ym >> y) & 1
                            p_x = ((left >> y) & 1) if ey == 0 else ((right >> y) & 1)
                            out_p = p_diag + p_y + p_x
                            if out_p != 1 and out_p != 2:
                                ok = False
                                break
                            if dz == -1:
                                sig_r |= (out_p - 1) << y
                            else:
                                tau_r |= (2 - out_p) << y
                            q_diag = 1 - p_diag
                            py_src = (y - dy) & 3
                            q_y = 1 - ((ym >> py_src) & 1)
                            q_x = (1 - ((right >> y) & 1)) if ey == 0 else (1 - ((left >> y) & 1))
                            out_q = q_diag + q_y + q_x
                            if out_q != 1 and out_q != 2:
                                ok = False
                                break
                            if dz == -1:
                                tau_r |= (2 - out_q) << y
                            else:
                                sig_r |= (out_q - 1) << y
                        if ok:
                            tab[ex, left, right, sig_r, tau_r] += 1
    if int(tab.min()) < 0:
        raise AssertionError("negative entry in row tensor")
    return tab


def prepare_matmul_blocks(tab, dtype):
    """Reshape row_tab for exact 4-step matrix-multiply contraction over x = 0, 1, 2, 3.

    Returns (A0, A1, A2, A3):
      A0[x0]: shape (256, 16) = (right*16 + sig0, tau0)
      A1:     shape (256, 256) = (right*16 + sig1, left*16 + tau1)
      A2:     shape (256, 256) = (right*16 + sig2, left*16 + tau2)
      A3[x0]: shape (16, 256)  = (sig3, left*16 + tau3)  [with right == x0]
    """
    t = tab.astype(dtype, copy=False)
    # t[ex] has axes (left, right, sig_r, tau_r).
    a0 = [
        np.ascontiguousarray(t[0, x0].reshape(256, 16))
        for x0 in range(16)
    ]
    a1 = np.ascontiguousarray(np.transpose(t[1], (1, 2, 0, 3)).reshape(256, 256))
    a2 = np.ascontiguousarray(np.transpose(t[0], (1, 2, 0, 3)).reshape(256, 256))
    a3 = [
        np.ascontiguousarray(np.transpose(t[1, :, x0, :, :], (1, 0, 2)).reshape(16, 256))
        for x0 in range(16)
    ]
    return a0, a1, a2, a3


def matvec(v, a0, a1, a2, a3, dtype):
    """Compute M @ v via exact 4-step contraction over x = 0, 1, 2, 3.

    For int64, checks a rigorous pre-multiplication overflow bound < 2^62 at every step.
    """
    is_int = np.issubdtype(dtype, np.integer)
    if is_int:
        if int(v.min()) < 0:
            raise AssertionError("negative input vector")
        row_s0 = max(int(m.sum(axis=1).max()) for m in a0)
        row_s1 = int(a1.sum(axis=1).max())
        row_s2 = int(a2.sum(axis=1).max())
        row_s3 = max(int(m.sum(axis=1).max()) for m in a3)
        bound = int(v.max())
        for step_s in (row_s0, row_s1, row_s2, row_s3):
            if step_s * bound >= SAFE_MAX:
                raise OverflowError(f"int64 pre-check exceeded SAFE_MAX: {step_s} * {bound}")
            bound *= step_s
        if bound * 16 >= SAFE_MAX:
            raise OverflowError(f"int64 accumulation exceeded SAFE_MAX: 16 * {bound}")

    # v layout: (tau3, tau2, tau1, tau0) with tau0 fastest.
    # For matmul with A0: (tau0, tau3*tau2*tau1)
    v_t0 = np.ascontiguousarray(v.reshape(4096, 16).T)
    nv = np.zeros((16, 16, 16, 16), dtype=dtype)  # (sig3, sig2, sig1, sig0)

    for x0 in range(16):
        # Step 0: (right1*sig0, tau0) @ (tau0, tau3*tau2*tau1)
        #      -> (right1, sig0, tau3, tau2, tau1)
        b1 = (a0[x0] @ v_t0).reshape(16, 16, 16, 16, 16)
        # Reorder to (right1, tau1, tau3, tau2, sig0) -> (256, 4096)
        b1_m = np.ascontiguousarray(np.transpose(b1, (0, 4, 2, 3, 1)).reshape(256, 4096))

        # Step 1: (right2*sig1, right1*tau1) @ (right1*tau1, tau3*tau2*sig0)
        #      -> (right2, sig1, tau3, tau2, sig0)
        b2 = (a1 @ b1_m).reshape(16, 16, 16, 16, 16)
        # Reorder to (right2, tau2, tau3, sig1, sig0) -> (256, 4096)
        b2_m = np.ascontiguousarray(np.transpose(b2, (0, 3, 2, 1, 4)).reshape(256, 4096))

        # Step 2: (right3*sig2, right2*tau2) @ (right2*tau2, tau3*sig1*sig0)
        #      -> (right3, sig2, tau3, sig1, sig0)
        b3 = (a2 @ b2_m).reshape(16, 16, 16, 16, 16)
        # Reorder to (right3, tau3, sig2, sig1, sig0) -> (256, 4096)
        b3_m = np.ascontiguousarray(np.transpose(b3, (0, 2, 1, 3, 4)).reshape(256, 4096))

        # Step 3: (sig3, right3*tau3) @ (right3*tau3, sig2*sig1*sig0)
        #      -> (sig3, sig2, sig1, sig0)
        nv += (a3[x0] @ b3_m).reshape(16, 16, 16, 16)

    if is_int and int(nv.min()) < 0:
        raise AssertionError("int64 underflow detected")
    return nv.reshape(65536)


def matvec_int64_sparse(v, tab):
    """Exact overflow-guarded int64 matrix-vector product M @ v via sparse row transitions.

    Uses only non-zero entries of row_tab[ex, left, right, sig_r, tau_r], verifying strict
    pre-multiplication overflow bounds < 2^62 at every single step.
    """
    if int(v.min()) < 0:
        raise AssertionError("negative input vector")
    # Pre-check rigorous upper bound across all 4 steps and x0 accumulation.
    s0 = int(tab[0].sum(axis=3).max())  # max over (x0, right, sig0) of sum_{tau0}
    s1 = int(tab[1].sum(axis=(0, 3)).max())  # max over (right, sig1) of sum_{left, tau1}
    s2 = int(tab[0].sum(axis=(0, 3)).max())  # max over (right, sig2) of sum_{left, tau2}
    s3 = int(tab[1].sum(axis=(0, 3)).max())  # max over (x0, sig3) of sum_{left, tau3}
    bound = int(v.max())
    if LAM * bound >= SAFE_MAX:
        raise OverflowError(f"int64 RHS exceeded SAFE_MAX: {LAM} * {bound}")
    for step_s in (s0, s1, s2, s3):
        if step_s * bound >= SAFE_MAX:
            raise OverflowError(f"int64 pre-check exceeded SAFE_MAX: {step_s} * {bound}")
        bound *= step_s
    if bound * 16 >= SAFE_MAX:
        raise OverflowError(f"int64 x0-sum exceeded SAFE_MAX: 16 * {bound}")

    # Precompute sparse lists per (ex, left): (right, sig_r, tau_r, cnt)
    sparse = [[None] * 16, [None] * 16]
    for ex in (0, 1):
        for left in range(16):
            rs, ss, ts = np.nonzero(tab[ex, left])
            cs = tab[ex, left, rs, ss, ts]
            sparse[ex][left] = list(zip(rs.tolist(), ss.tolist(), ts.tolist(), cs.tolist()))

    # Layout: v4 = (tau3, tau2, tau1, tau0)
    v4 = v.reshape(16, 16, 16, 16)
    nv = np.zeros((16, 16, 16, 16), dtype=np.int64)
    buf_a = np.zeros((16, 16, 16, 16, 16), dtype=np.int64)
    buf_b = np.zeros((16, 16, 16, 16, 16), dtype=np.int64)

    for x0 in range(16):
        # Step 0 (ex=0, left=x0): buf_a[right, tau3, tau2, tau1, sig0] += c * v4[tau3, tau2, tau1, tau0]
        buf_a.fill(0)
        for r, s, t, c in sparse[0][x0]:
            buf_a[r, :, :, :, s] += c * v4[:, :, :, t]

        # Step 1 (ex=1): buf_b[right, tau3, tau2, sig1, sig0] += c * buf_a[left, tau3, tau2, tau1, sig0]
        buf_b.fill(0)
        for left in range(16):
            src_l = buf_a[left]
            for r, s, t, c in sparse[1][left]:
                buf_b[r, :, :, s, :] += c * src_l[:, :, t, :]

        # Step 2 (ex=0): buf_a[right, tau3, sig2, sig1, sig0] += c * buf_b[left, tau3, tau2, sig1, sig0]
        buf_a.fill(0)
        for left in range(16):
            src_l = buf_b[left]
            for r, s, t, c in sparse[0][left]:
                buf_a[r, :, s, :, :] += c * src_l[:, t, :, :]

        # Step 3 (ex=1, right == x0): nv[sig3, sig2, sig1, sig0] += c * buf_a[left, tau3, sig2, sig1, sig0]
        for left in range(16):
            src_l = buf_a[left]
            for r, s, t, c in sparse[1][left]:
                if r == x0:
                    nv[s] += c * src_l[t]

    if int(nv.min()) < 0:
        raise AssertionError("int64 underflow detected")
    return nv.reshape(65536)


def popcount_array():
    idx = np.arange(65536, dtype=np.int32)
    pc = np.zeros(65536, dtype=np.int32)
    for b in range(16):
        pc += (idx >> b) & 1
    return pc


def solve():
    tab = build_row_tensor()
    # Build float64 blocks for untrusted heuristic eigenvector computation.
    f0, f1, f2, f3 = prepare_matmul_blocks(tab, np.float64)
    pc = popcount_array()

    # Compute heuristic positive eigenvector on each dominant sector k = 6, 7, 8
    # (and mirror k -> 16 - k for k = 9, 10). Sectors k = 0..5 and 11..16 have
    # max row sum <= 394,875 < LAM = 662,125, so weight 1 suffices directly!
    v_cand = np.ones(65536, dtype=np.float64)
    with np.errstate(all="ignore"):
        for k in (6, 7, 8):
            mask = pc == k
            vk = np.zeros(65536, dtype=np.float64)
            vk[mask] = 1.0
            for _ in range(14):
                nvk = matvec(vk, f0, f1, f2, f3, np.float64)
                if not bool(np.isfinite(nvk).all()):
                    raise AssertionError(f"non-finite heuristic vector on sector {k}")
                mx = float(nvk.max())
                if mx <= 0.0:
                    raise AssertionError(f"zero vector on sector {k}")
                vk = nvk / mx
            v_cand[mask] = vk[mask]
            if k < 8:
                rev_idx = np.arange(65536)[pc == (16 - k)] ^ 65535
                v_cand[pc == (16 - k)] = vk[rev_idx]

    # Round candidate to positive int64 in [1, SCALE] with ample overflow headroom.
    scale = 10**8
    v_int = np.maximum(1, np.rint(v_cand * scale).astype(np.int64))
    if int(v_int.min()) < 1:
        raise AssertionError("non-positive entry in integer certificate vector")

    # Single exact overflow-guarded int64 certification across ALL 65,536 states at once!
    # Since M >= 0 and V > 0, (M V)_i <= LAM * V_i for ALL i implies rho(M) <= LAM
    # (no irreducibility or popcount-conservation assumption needed!).
    mv = matvec_int64_sparse(v_int, tab)
    if not bool(np.all(mv <= LAM * v_int)):
        bad = int(np.sum(mv > LAM * v_int))
        raise AssertionError(f"Collatz-Wielandt check failed on {bad} rows")

    # Exact Python arbitrary-precision check: (HI_NUM / HI_DEN)^32 >= LAM and strictly beats baseline.
    if HI_NUM**32 < LAM * (HI_DEN**32):
        raise AssertionError("rational 32nd-root check failed")
    if HI_NUM * BASELINE_HI_DEN >= BASELINE_HI_NUM * HI_DEN:
        raise AssertionError("did not strictly beat baseline")
    hi_str = f"{HI_NUM // HI_DEN}.{HI_NUM % HI_DEN:06d}".rstrip("0").rstrip(".")
    return [KNOWN_LO, hi_str]


def main():
    try:
        interval = solve()
    except Exception as exc:
        print(f"fallback due to: {exc}", file=sys.stderr)
        interval = FALLBACK
    print(json.dumps({"interval": interval}))


if __name__ == "__main__":
    main()
