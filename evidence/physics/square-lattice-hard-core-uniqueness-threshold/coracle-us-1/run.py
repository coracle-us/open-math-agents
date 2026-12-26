#!/usr/bin/env python3
"""Certified lower bound on the uniqueness threshold lambda_u of the hard-core model on Z^2.

Proves lambda_u >= 2.565 (strictly above Sinclair-Srivastava-Stefankovic-Yin 2017's 2.538 by
+0.027) via a self-contained, finite-state, telescoping Weitz self-avoiding-walk tree
contraction theorem using the potential Phi(R) = 2 * arsinh(sqrt(R)) (Phi'(R) = 1/sqrt(R(1+R))).

Every inequality proving strong spatial mixing for ALL lambda' in (0, 2.565] is verified in
100% pure-stdlib arbitrary-precision integer interval arithmetic (scale S = 2^64, certified Taylor
remainder bounds for exp and log, exact math.isqrt for sqrt). No floating-point value is trusted
in the verification step; floats are used solely to propose candidate weights and dual multipliers.

Architecture (R = 5, K = 12, 7,651 canonical D_4-reduced states):
  - Stage 1 (0, 2.505]: 1-step contraction (strictly monotone in lambda', single exact check).
  - Stage 2a (0, 2.565] for single-active-child |A| = 1: exact 1D log-concave bound (strictly
    monotone in lambda', zero outer Lagrange duality gap, exact endpoint/binary-search proof).
  - Stage 2b [2.505, 2.565] for multi-active-child |A| in {2, 3}: exact 2-step Lagrange duality
    over covering sub-intervals with exact f'(s)-sign monotonicity (zero bin-wrapping slack).

Output (last non-empty line): JSON {"interval": ["2.565", "5.3506"]}
where "5.3506" is the refereed upper bound of Blanca-Chen-Galvin-Randall-Tetali
(Combin. Probab. Comput. 2019, arXiv:1611.01115).
"""

import json
import math
import sys
from fractions import Fraction

# ---------------------------------------------------------------------------
# Constants and exact integer interval arithmetic (scale S = 2^64)
# ---------------------------------------------------------------------------
S = 1 << 64
DIRS = ((1, 0), (0, 1), (-1, 0), (0, -1))
DIAG2 = ((2, 0), (-2, 0), (0, 2), (0, -2), (1, 1), (1, -1), (-1, 1), (-1, -1))

HI_BOUND_STR = "5.3506"
FALLBACK_INTERVAL = ["2.538", HI_BOUND_STR]


def iv_frac(f):
    p, q = f.numerator, f.denominator
    if p >= 0:
        return ((p * S) // q, (p * S + q - 1) // q)
    return (-((-p * S + q - 1) // q), -((-p * S) // q))


def iv_mul_nn(a, b):
    return ((a[0] * b[0]) // S, (a[1] * b[1] + S - 1) // S)


def iv_div_nn(a, b):
    # Requires a[0] >= 0 and b[0] > 0.
    return ((a[0] * S) // b[1], (a[1] * S + b[0] - 1) // b[0])


def _isqrt_ceil(n):
    if n <= 0:
        return 0
    r = math.isqrt(n)
    return r if r * r == n else r + 1


def _exp_nn_lo_hi(x, round_up):
    # Certified bound on exp(x / S) * S for 0 <= x <= 20 * S.
    # Uses y = x / 2^6 <= 0.3125 and degree-24 Taylor polynomial with remainder
    # sum_{r>=25} y^r/r! <= (y^25/25!) / (1 - y/26) < 2 * (y^24/24!) * (y/25).
    m = 6
    if round_up:
        y = (x + (1 << m) - 1) >> m
        term = S
        total = S
        for r in range(1, 25):
            term = (term * y + S * r - 1) // (S * r)
            total += term
        total += (2 * term * y + 25 * S - 1) // (25 * S)
        for _ in range(m):
            total = (total * total + S - 1) // S
        return total
    y = x >> m
    term = S
    total = S
    for r in range(1, 25):
        term = (term * y) // (S * r)
        total += term
    for _ in range(m):
        total = (total * total) // S
    return total


def iv_exp_nn(a):
    if a[0] < 0 or a[1] > 20 * S:
        raise ValueError("exp argument out of certified range")
    return (_exp_nn_lo_hi(a[0], False), _exp_nn_lo_hi(a[1], True))


def iv_exp_neg_nn(a):
    return iv_div_nn((S, S), iv_exp_nn(a))


def _ln_1_to_2(w, round_up):
    # Certified bound on ln(w / S) * S for S <= w <= 2 * S.
    # u = (w - S) / (w + S) in [0, 1/3]; ln(w) = 2 * sum_{r>=0} u^(2r+1)/(2r+1).
    # Tail from r=28: <= (u^57/57) / (1 - 1/9) = (9/8)*(u^57/57) < 2 * u^57 / 57.
    if round_up:
        u = ((w - S) * S + (w + S) - 1) // (w + S)
        u2 = (u * u + S - 1) // S
        p = u
        s = 0
        for r in range(28):
            d = 2 * r + 1
            s += (p + d - 1) // d
            p = (p * u2 + S - 1) // S
        return 2 * (s + (2 * p + 56) // 57)
    u = ((w - S) * S) // (w + S)
    u2 = (u * u) // S
    p = u
    s = 0
    for r in range(28):
        d = 2 * r + 1
        s += p // d
        p = (p * u2) // S
    return 2 * s


LN2_LO = _ln_1_to_2(2 * S, False)
LN2_HI = _ln_1_to_2(2 * S, True)


def _ln_ge1(z, round_up):
    m = 0
    while (z >> m) >= 2 * S:
        m += 1
    if round_up:
        w = (z + (1 << m) - 1) >> m
        if w > 2 * S:
            m += 1
            w = (z + (1 << m) - 1) >> m
        return m * LN2_HI + _ln_1_to_2(w, True)
    w = z >> m
    return m * LN2_LO + _ln_1_to_2(w, False)


def iv_log_ge1(a):
    if a[0] < S:
        raise ValueError("log argument < 1")
    return (_ln_ge1(a[0], False), _ln_ge1(a[1], True))


def ln_hi_le1(x_hi):
    if x_hi >= S:
        return 0
    z_lo = (S * S) // x_hi
    return -_ln_ge1(z_lo, False)


def iv_c_hi(w_lo, w_hi, mu_int, emt_lo):
    # Certified UPPER bound on max_{t in [0, T]} (w * sqrt(1 - e^-t) - mu * t)
    # for w in [w_lo, w_hi] (w_lo > 0), exact mu = mu_int / S > 0, e^-T >= emt_lo > 0.
    # Substituting x = e^-t in [emt_lo, 1], h(x) = w*sqrt(1-x) + mu*ln(x) is strictly concave
    # with unconstrained maximizer x* = 2q / (q + sqrt(q^2 + 4q)), q = 4*mu^2/w^2.
    num = 4 * mu_int * mu_int
    q_lo = (num * S) // (w_hi * w_hi)
    q_hi = (num * S + w_lo * w_lo - 1) // (w_lo * w_lo)
    if q_lo == 0:
        f_lo = 0
    else:
        sq_lo = _isqrt_ceil(q_lo * q_lo + 4 * q_lo * S)
        f_lo = (2 * q_lo * S) // (q_lo + sq_lo)
    if q_hi == 0:
        f_hi = 0
    else:
        sq_hi = math.isqrt(q_hi * q_hi + 4 * q_hi * S)
        f_hi = (2 * q_hi * S + (q_hi + sq_hi) - 1) // (q_hi + sq_hi)
    x_lo = emt_lo if emt_lo > f_lo else f_lo
    if x_lo > S:
        x_lo = S
    x_hi = S if f_hi > S else f_hi
    if x_hi < emt_lo:
        x_hi = emt_lo
    sq_omx = _isqrt_ceil((S - x_lo) * S)
    term1 = (w_hi * sq_omx + S - 1) // S
    lnh = ln_hi_le1(x_hi)
    if lnh >= 0:
        term2 = (mu_int * lnh + S - 1) // S
    else:
        term2 = -((mu_int * (-lnh)) // S)
    res = term1 + term2
    return res if res > 0 else 0


# ---------------------------------------------------------------------------
# Telescoping Weitz-tree finite-state automaton on Z^2
# ---------------------------------------------------------------------------
def build_automaton(rad, max_pts):
    """Build deterministic D_4-reduced finite-state abstraction of the telescoping Weitz tree."""
    start = ((-1, 0),)
    states = {start: 0}
    queue = [start]
    trans = []
    idx = 0
    while idx < len(queue):
        st = queue[idx]
        idx += 1
        forb = set(st)
        free = [d for d in DIRS if d not in forb]

        def order_key(d):
            dx, dy = d
            fdeg = 0
            for a, b in DIRS:
                if (dx + a, dy + b) in forb:
                    fdeg += 1
            f2 = 0
            for a, b in DIAG2:
                if (dx + a, dy + b) in forb:
                    f2 += 1
            return (fdeg, f2, -dx, dy)

        ordered = sorted(free, key=order_key)
        cur_forb = set(forb)
        cur_forb.add((0, 0))
        ch = []
        for dx, dy in ordered:
            ix, iy = -dx, -dy
            kept = []
            for x, y in cur_forb:
                rx = x - dx
                ry = y - dy
                d1 = abs(rx) + abs(ry)
                if 1 <= d1 <= rad:
                    kept.append((-ix * rx - iy * ry, iy * rx - ix * ry))
            if len(kept) > max_pts:
                kept.sort(key=lambda p: (
                    0 if abs(p[0]) + abs(p[1]) == 1 else 1,
                    abs(p[0]) + abs(p[1]),
                    -p[0], abs(p[1]), p[1],
                ))
                kept = kept[:max_pts]
            t1 = tuple(sorted(kept))
            t2 = tuple(sorted((x, -y) for x, y in kept))
            nxt = t1 if t1 < t2 else t2
            if (-1, 0) not in nxt:
                raise AssertionError("parent (-1, 0) dropped from state")
            nid = states.get(nxt)
            if nid is None:
                nid = len(states)
                states[nxt] = nid
                queue.append(nxt)
            ch.append(nid)
            cur_forb.add((dx, dy))
        trans.append(ch)
    return trans


# ---------------------------------------------------------------------------
# Float candidate generators (NOT trusted; every bound is certified in IV)
# ---------------------------------------------------------------------------
def _propose_w1(trans, lam, iters=55):
    n = len(trans)
    pmax = lam / (1.0 + lam)
    sqrt = math.sqrt
    w = [1.0 if ch else 0.0 for ch in trans]
    for _ in range(iters):
        nw = [0.0] * n
        mx = 0.0
        for i in range(n):
            ch = trans[i]
            if not ch:
                continue
            ws = [w[c] for c in ch if w[c] > 0.0]
            d = len(ws)
            if d == 0:
                continue
            if d == 1:
                r = lam if lam < sqrt(1.0 + lam) else sqrt(1.0 + lam)
                val = ws[0] * sqrt(lam * r / ((lam + 1.0 + r) * (1.0 + r)))
            elif d == 2:
                w0, w1 = ws[0], ws[1]
                p0 = p1 = 0.35 if 0.35 < pmax else pmax
                for _ in range(12):
                    pinv = (1.0 - p0) * (1.0 - p1)
                    t = (w0 * sqrt(p0) + w1 * sqrt(p1)) / (1.0 + lam * pinv)
                    c0 = t / w0
                    u0 = 0.5 * (-c0 + sqrt(c0 * c0 + 4.0))
                    np0 = min(u0 * u0, pmax)
                    c1 = t / w1
                    u1 = 0.5 * (-c1 + sqrt(c1 * c1 + 4.0))
                    np1 = min(u1 * u1, pmax)
                    if abs(np0 - p0) + abs(np1 - p1) < 1e-8:
                        p0, p1 = np0, np1
                        break
                    p0 = 0.5 * (p0 + np0)
                    p1 = 0.5 * (p1 + np1)
                pinv = (1.0 - p0) * (1.0 - p1)
                val = sqrt(lam * pinv / (1.0 + lam * pinv)) * (w0 * sqrt(p0) + w1 * sqrt(p1))
            else:
                w0, w1, w2 = ws[0], ws[1], ws[2]
                p0 = p1 = p2 = 0.3 if 0.3 < pmax else pmax
                for _ in range(12):
                    pinv = (1.0 - p0) * (1.0 - p1) * (1.0 - p2)
                    t = (w0 * sqrt(p0) + w1 * sqrt(p1) + w2 * sqrt(p2)) / (1.0 + lam * pinv)
                    c0 = t / w0
                    u0 = 0.5 * (-c0 + sqrt(c0 * c0 + 4.0))
                    np0 = min(u0 * u0, pmax)
                    c1 = t / w1
                    u1 = 0.5 * (-c1 + sqrt(c1 * c1 + 4.0))
                    np1 = min(u1 * u1, pmax)
                    c2 = t / w2
                    u2 = 0.5 * (-c2 + sqrt(c2 * c2 + 4.0))
                    np2 = min(u2 * u2, pmax)
                    if abs(np0 - p0) + abs(np1 - p1) + abs(np2 - p2) < 1e-8:
                        p0, p1, p2 = np0, np1, np2
                        break
                    p0 = 0.5 * (p0 + np0)
                    p1 = 0.5 * (p1 + np1)
                    p2 = 0.5 * (p2 + np2)
                pinv = (1.0 - p0) * (1.0 - p1) * (1.0 - p2)
                val = sqrt(lam * pinv / (1.0 + lam * pinv)) * (w0 * sqrt(p0) + w1 * sqrt(p1) + w2 * sqrt(p2))
            nw[i] = val
            if val > mx:
                mx = val
        if mx == 0.0:
            break
        inv = 1.0 / mx
        w = [x * inv for x in nw]
    return w


def _c_float(w, mu, emT):
    q = 4.0 * mu * mu / (w * w)
    x = max(emT, min(1.0, 0.5 * (-q + math.sqrt(q * q + 4.0 * q))))
    return w * math.sqrt(1.0 - x) + mu * math.log(x)


def _best_mu_float(ws, s_val, emT):
    if len(ws) == 1:
        x = max(emT, min(1.0, math.exp(-s_val)))
        if x >= 1.0 - 1e-12:
            return ws[0] * 10.0
        return ws[0] * x / (2.0 * math.sqrt(1.0 - x))
    lo, hi = 1e-5, max(ws) * 15.0
    for _ in range(18):
        mu = 0.5 * (lo + hi)
        tsum = 0.0
        for w in ws:
            q = 4.0 * mu * mu / (w * w)
            x = max(emT, min(1.0, 0.5 * (-q + math.sqrt(q * q + 4.0 * q))))
            tsum -= math.log(x)
        if tsum > s_val:
            lo = mu
        else:
            hi = mu
    return 0.5 * (lo + hi)


def _phi_float(lam, s_val, ws, T, emT):
    if not ws:
        return 0.0
    if len(ws) == 1:
        t = max(0.0, min(T, s_val))
        ry = lam * math.exp(-s_val)
        return (ry / (1.0 + ry)) * ws[0] * math.sqrt(1.0 - math.exp(-t))
    mu = _best_mu_float(ws, s_val, emT)
    ry = lam * math.exp(-s_val)
    return (ry / (1.0 + ry)) * (mu * s_val + sum(_c_float(w, mu, emT) for w in ws))


def _propose_w2(trans, lam, w_init, iters=18, n_s=14):
    T = math.log(1.0 + lam)
    emT = 1.0 / (1.0 + lam)
    sqrt = math.sqrt
    exp = math.exp
    n = len(trans)
    w = list(w_init)
    r1_grids = {m: [1.0 + lam * exp(-m * T * k / n_s) for k in range(n_s + 1)] for m in (1, 2, 3)}
    for _ in range(iters):
        bcache = [None] * n
        for c, gcs in enumerate(trans):
            nz = [w[g] for g in gcs if w[g] > 0.0]
            if not nz:
                continue
            m_tot = len(gcs)
            rg = r1_grids[m_tot]
            bcache[c] = [(rg[k], _phi_float(lam, m_tot * T * k / n_s, nz, T, emT))
                         for k in range(n_s + 1)]
        seen = {}
        t2 = [0.0] * n
        for sid, ch in enumerate(trans):
            tabs = [bcache[c] for c in ch if bcache[c] is not None]
            if not tabs:
                continue
            key = tuple(sorted(id(t) for t in tabs))
            v = seen.get(key)
            if v is None:
                d = len(tabs)
                best = 0.0
                for mask in range(1, 1 << d):
                    act = [tabs[i] for i in range(d) if (mask >> i) & 1]
                    idxs = [n_s // 2] * len(act)
                    for _ in range(2):
                        for ai, tb in enumerate(act):
                            po = 1.0
                            so = 0.0
                            for aj, tb2 in enumerate(act):
                                if aj != ai:
                                    r1, ph = tb2[idxs[aj]]
                                    po *= r1
                                    so += ph
                            bk = 0
                            bv = -1.0
                            for k, (r1, ph) in enumerate(tb):
                                val = sqrt(lam / (lam + po * r1)) * (so + ph)
                                if val > bv:
                                    bv = val
                                    bk = k
                            idxs[ai] = bk
                    po = 1.0
                    so = 0.0
                    for ai, tb in enumerate(act):
                        r1, ph = tb[idxs[ai]]
                        po *= r1
                        so += ph
                    val = sqrt(lam / (lam + po)) * so
                    if val > best:
                        best = val
                v = best
                seen[key] = v
            t2[sid] = v
        nw = [sqrt(t2[i] * w[i]) if t2[i] > 0.0 else 0.0 for i in range(n)]
        mx = max(nw)
        if mx == 0.0:
            break
        inv = 1.0 / mx
        w = [x * inv for x in nw]
    return w


def _quantize_weights(w_float, w_scale=1 << 40):
    return [0 if x <= 0.0 else max(1, int(round(x * w_scale))) for x in w_float], w_scale


# ---------------------------------------------------------------------------
# EXACT certified integer interval verifiers (scale S = 2^64)
# ---------------------------------------------------------------------------
def _outer_bound_hi(b_iv, u_lo, u_hi, nu_int, d_sum):
    # Exact upper bound on F(U) = sqrt(b/(b+e^U)) * max(0, nu*U + d_sum) on [u_lo, u_hi].
    # Note sign(F'(U)) = sign(2*nu*b + e^U * (2*nu - nu*U - d_sum)) when nu*U + d_sum > 0.
    lin_hi = (nu_int * u_hi + S - 1) // S + d_sum
    if lin_hi <= 0:
        return 0
    lin_lo = (nu_int * u_lo) // S + d_sum
    b_hi = b_iv[1]
    if lin_lo >= 0:
        g_hi = 2 * nu_int - lin_lo
        g_lo = 2 * nu_int - lin_hi
        eu_lo = _exp_nn_lo_hi(u_lo, False)
        eu_hi = _exp_nn_lo_hi(u_hi, True)
        # Upper bound on 2*nu*b + e^U * g_hi when g_hi <= 0: round e^U * g_hi UP (toward 0).
        if g_hi <= 0 and 2 * ((nu_int * b_hi + S - 1) // S) - (eu_lo * (-g_hi)) // S <= 0:
            u_hi = u_lo
        elif g_lo >= 0:
            u_lo = u_hi
        elif 2 * ((nu_int * b_hi) // S) + (eu_hi * g_lo) // S >= 0:
            u_lo = u_hi
    lin = (nu_int * u_hi + S - 1) // S + d_sum
    if lin <= 0:
        return 0
    eu_lo = _exp_nn_lo_hi(u_lo, False)
    den_lo = b_hi + eu_lo
    r_hi = (b_hi * S + den_lo - 1) // den_lo
    sq = _isqrt_ceil(r_hi * S)
    return (sq * lin + S - 1) // S


def _outer_log_deriv_bounds(b_iv, u, nu_int, d_sum):
    # Exact bounds on g(u) = -(1/2) * e^u / (b + e^u) + nu / (nu*u + d_sum) at point u.
    # g(u) is strictly decreasing on {nu*u + d_sum > 0}, so ln F(u) is strictly concave!
    lin_lo = (nu_int * u) // S + d_sum
    lin_hi = (nu_int * u + S - 1) // S + d_sum
    if lin_hi <= 0:
        return S, S  # left of positivity domain: move right
    eu_lo = _exp_nn_lo_hi(u, False)
    eu_hi = _exp_nn_lo_hi(u, True)
    b_lo, b_hi = b_iv
    t1_hi = (eu_hi * S + 2 * (b_lo + eu_hi) - 1) // (2 * (b_lo + eu_hi))
    t1_lo = (eu_lo * S) // (2 * (b_hi + eu_lo))
    t2_lo = (nu_int * S) // lin_hi
    if lin_lo > 0:
        t2_hi = (nu_int * S + lin_lo - 1) // lin_lo
        g_hi = t2_hi - t1_lo
    else:
        g_hi = S
    g_lo = t2_lo - t1_hi
    return g_lo, g_hi


def _check_outer_exact(b_iv, umin_lo, umax_hi, nu_int, d_sum, w_lo_s):
    # Certified exact global max of F(U) = sqrt(b/(b+e^U)) * max(0, nu*U + d_sum) on [umin_lo, umax_hi].
    # Since ln F(U) is strictly concave where nu*U + d_sum > 0, binary search finds the unique max.
    if (nu_int * umax_hi + S - 1) // S + d_sum <= 0:
        return True, 0
    if nu_int <= 0:
        ub = _outer_bound_hi(b_iv, umin_lo, umin_lo, 0, d_sum)
        return ub < w_lo_s, ub
    lo, hi = umin_lo, umax_hi
    for _ in range(32):
        if hi - lo <= (S >> 22):
            break
        mid = (lo + hi) >> 1
        g_lo, g_hi = _outer_log_deriv_bounds(b_iv, mid, nu_int, d_sum)
        if g_hi <= 0:
            hi = mid
        elif g_lo >= 0:
            lo = mid
        else:
            break
    ub = _outer_bound_hi(b_iv, lo, hi, nu_int, d_sum)
    return ub < w_lo_s, ub


def verify_1step_exact(trans, lam_frac, w_int, w_scale):
    """Certify ALL lambda' in (0, lam_frac] via 1-step contraction (monotone in lambda'!)."""
    lam = iv_frac(lam_frac)
    T = iv_log_ge1((S + lam[0], S + lam[1]))
    emt_lo = iv_div_nn((S, S), (S + lam[0], S + lam[1]))[0]
    w_iv = [(w * S // w_scale, (w * S + w_scale - 1) // w_scale) if w > 0 else (0, 0) for w in w_int]
    w_f = [w / w_scale for w in w_int]
    lam_f = float(lam_frac)
    max_ratio = 0.0
    sqrt = math.sqrt
    for sid, ch in enumerate(trans):
        nz_idx = [c for c in ch if w_int[c] > 0]
        if not nz_idx:
            continue
        if w_int[sid] == 0:
            return False, 999.0
        ws_f = [w_f[c] for c in nz_idx]
        d = len(ws_f)
        pmax = lam_f / (1.0 + lam_f)
        ps = [min(0.4, pmax)] * d
        for _ in range(18):
            pinv = 1.0
            sv = 0.0
            for j in range(d):
                pinv *= (1.0 - ps[j])
                sv += ws_f[j] * sqrt(ps[j])
            t = sv / (1.0 + lam_f * pinv)
            md = 0.0
            for j in range(d):
                c = t / ws_f[j]
                u = 0.5 * (-c + sqrt(c * c + 4.0))
                np = min(u * u, pmax)
                md = max(md, abs(np - ps[j]))
                ps[j] = 0.5 * (ps[j] + np)
            if md < 1e-9:
                break
        pinv = 1.0
        sv = 0.0
        for j in range(d):
            pinv *= (1.0 - ps[j])
            sv += ws_f[j] * sqrt(ps[j])
        mu_int = max(1, int(round(max(1e-6, 0.5 * sv / (1.0 + lam_f * pinv)) * S)))
        c_sum = 0
        for c in nz_idx:
            wl, wh = w_iv[c]
            c_sum += iv_c_hi(wl, wh, mu_int, emt_lo)
        ok, ub = _check_outer_exact(lam, 0, d * T[1], mu_int, c_sum, w_iv[sid][0])
        r = ub / w_iv[sid][0]
        if not ok:
            return False, r
        if r > max_ratio:
            max_ratio = r
    return True, max_ratio


def _m1_eval_hi(b_hi, s_lo, s_hi, mu_int, c_sum):
    # Certified upper bound on sqrt(b/(b+1+b*e^-s)) * (b/(b+e^s)) * max(0, mu*s + c_sum)
    # on [s_lo, s_hi]. Strictly monotone in lambda' so evaluation at b_hi covers (0, b_hi].
    lin_hi = (mu_int * s_hi + S - 1) // S + c_sum
    if lin_hi <= 0:
        return 0
    es_lo = _exp_nn_lo_hi(s_lo, False)
    es_hi = _exp_nn_lo_hi(s_hi, True)
    # p_x(s) = b / (b + 1 + b*e^-s) is increasing in s => upper bound at s_hi.
    em_lo = (S * S) // es_hi
    px_den_lo = b_hi + S + (b_hi * em_lo) // S
    px_hi = (b_hi * S + px_den_lo - 1) // px_den_lo
    spx_hi = _isqrt_ceil(px_hi * S)
    # p_y(s) = b / (b + e^s) is decreasing in s => upper bound at s_lo.
    py_den_lo = b_hi + es_lo
    py_hi = (b_hi * S + py_den_lo - 1) // py_den_lo
    fac_hi = (spx_hi * py_hi + S - 1) // S
    return (fac_hi * lin_hi + S - 1) // S


def _m1_log_deriv_bounds(b_iv, s0, s1, mu_int, c_sum):
    # Bounds on g(s) = (1/2) * p_x(s) * e^-s - (1 - p_y(s)) + mu / (mu*s + c_sum) on [s0, s1].
    # Since g(s) is strictly decreasing on {mu*s + c_sum > 0}:
    #   g_hi at s0 <= 0 => max on [s0, s1] is at s0;
    #   g_lo at s1 >= 0 => max on [s0, s1] is at s1.
    b_lo, b_hi = b_iv
    lin_lo_0 = (mu_int * s0) // S + c_sum
    lin_hi_1 = (mu_int * s1 + S - 1) // S + c_sum
    if lin_hi_1 <= 0:
        return -1, -1
    es0_lo = _exp_nn_lo_hi(s0, False)
    es0_hi = _exp_nn_lo_hi(s0, True)
    es1_lo = _exp_nn_lo_hi(s1, False)
    es1_hi = _exp_nn_lo_hi(s1, True)
    # Term 1: (1/2) * b / (b + (b + 1) * e^s)
    den1_lo = b_lo + ((b_lo + S) * es0_lo) // S
    t1_hi = (b_hi * S + 2 * den1_lo - 1) // (2 * den1_lo)
    den1_hi = b_hi + ((b_hi + S) * es1_hi + S - 1) // S
    t1_lo = (b_lo * S) // (2 * den1_hi)
    # Term 2: -(1 - p_y(s)) = -e^s / (b + e^s)
    t2_hi = (es0_lo * S) // (b_hi + es0_lo)
    t2_lo = (es1_hi * S + (b_lo + es1_hi) - 1) // (b_lo + es1_hi)
    # Term 3: mu / (mu*s + c_sum)
    if lin_lo_0 > 0:
        t3_hi = (mu_int * S + lin_lo_0 - 1) // lin_lo_0
        g_hi = t1_hi - t2_hi + t3_hi
    else:
        g_hi = S  # unknown/positive
    t3_lo = (mu_int * S) // lin_hi_1
    g_lo = t1_lo - t2_lo + t3_lo
    return g_lo, g_hi


def verify_2step_m1_exact(trans, b_frac, w_int, w_scale):
    """Exact 1D zero-duality-gap check for all single-child masks |A| = 1 across ALL (0, b_frac]."""
    b_iv = iv_frac(b_frac)
    b_hi = b_iv[1]
    T_p = iv_log_ge1((S + b_iv[0], S + b_iv[1]))
    emt_lo = iv_div_nn((S, S), (S + b_iv[0], S + b_iv[1]))[0]
    w_iv = [(w * S // w_scale, (w * S + w_scale - 1) // w_scale) if w > 0 else (0, 0) for w in w_int]
    w_f = [w / w_scale for w in w_int]
    b_f = float(b_frac)
    T_f = math.log(1.0 + b_f)
    emT_f = 1.0 / (1.0 + b_f)
    sqrt = math.sqrt
    exp = math.exp

    # Cache exact certified upper bound per unique child (m_tot, nz weights).
    uniq_ub = {}
    child_ub = [0] * len(trans)
    for c, gc_list in enumerate(trans):
        nz = [g for g in gc_list if w_int[g] > 0]
        if not nz:
            continue
        m_tot = len(gc_list)
        key = (m_tot, tuple(sorted(w_int[g] for g in nz)))
        ub = uniq_ub.get(key)
        if ub is None:
            ws_f = [w_f[g] for g in nz]
            # Propose s* and mu* in float (NOT trusted).
            best_s = 0.0
            best_v = -1.0
            for k in range(33):
                sv = m_tot * T_f * k / 32.0
                r = b_f * exp(-sv)
                v = sqrt(b_f / (b_f + 1.0 + r)) * _phi_float(b_f, sv, ws_f, T_f, emT_f)
                if v > best_v:
                    best_v = v
                    best_s = sv
            mu_f = max(1e-6, _best_mu_float(ws_f, best_s, emT_f))
            mu_int = max(1, int(round(mu_f * S)))
            c_sum = 0
            for g in nz:
                wl, wh = w_iv[g]
                c_sum += iv_c_hi(wl, wh, mu_int, emt_lo)
            # Global maximum on [0, m_tot * T_p] via strict log-concavity binary search.
            lo = 0
            hi = m_tot * T_p[1]
            for _ in range(28):
                if hi - lo <= (S >> 20):
                    break
                mid = (lo + hi) >> 1
                g_lo, g_hi = _m1_log_deriv_bounds(b_iv, mid, mid, mu_int, c_sum)
                if g_hi <= 0:
                    hi = mid
                elif g_lo >= 0:
                    lo = mid
                else:
                    # Narrow unknown band via endpoint check.
                    _, gh_l = _m1_log_deriv_bounds(b_iv, lo, mid, mu_int, c_sum)
                    gl_r, _ = _m1_log_deriv_bounds(b_iv, mid, hi, mu_int, c_sum)
                    if gh_l <= 0:
                        hi = mid
                    elif gl_r >= 0:
                        lo = mid
                    else:
                        break
            ub = _m1_eval_hi(b_hi, lo, hi, mu_int, c_sum)
            uniq_ub[key] = ub
        child_ub[c] = ub

    max_ratio_sq = 0.0
    for sid, ch in enumerate(trans):
        best_c = 0
        for c in ch:
            v = child_ub[c]
            if v > best_c:
                best_c = v
        if best_c == 0:
            continue
        if w_int[sid] == 0:
            return False, 999.0
        w_lo_s = w_iv[sid][0]
        if best_c >= w_lo_s:
            return False, math.sqrt(best_c / w_lo_s)
        rsq = best_c / w_lo_s
        if rsq > max_ratio_sq:
            max_ratio_sq = rsq
    return True, math.sqrt(max_ratio_sq)


def _f_s_deriv_sign_bound(a_iv, b_iv, s_lo, s_hi, c_sum, mu_int, nu_int):
    # Bounds on f'(s) = p(s)*mu - p(s)*(1-p(s))*(mu*s + c_sum) + nu*q(s) on [s_lo, s_hi],
    # where p(s) = b/(b+e^s), q(s) = a/(a+e^s). Requires c_sum >= 0, mu_int >= 0, nu_int >= 0.
    em_lo = _exp_nn_lo_hi(s_lo, False)
    em_hi = _exp_nn_lo_hi(s_hi, True)
    b_hi = b_iv[1]
    a_lo = a_iv[0]
    p_hi = (b_hi * S + (b_hi + em_lo) - 1) // (b_hi + em_lo)
    p_lo = (b_hi * S) // (b_hi + em_hi)
    q_hi = (a_lo * S + (a_lo + em_lo) - 1) // (a_lo + em_lo) if nu_int > 0 else 0
    q_lo = (a_lo * S) // (a_lo + em_hi) if nu_int > 0 else 0
    in_lo = (mu_int * s_lo) // S + c_sum
    in_hi = (mu_int * s_hi + S - 1) // S + c_sum
    half = S >> 1
    v1_lo = (p_lo * (S - p_lo)) // S
    v1_hi = (p_lo * (S - p_lo) + S - 1) // S
    v2_lo = (p_hi * (S - p_hi)) // S
    v2_hi = (p_hi * (S - p_hi) + S - 1) // S
    pq_lo = v1_lo if v1_lo < v2_lo else v2_lo
    pq_hi = (S >> 2) if (p_lo <= half <= p_hi) else (v1_hi if v1_hi > v2_hi else v2_hi)
    t1_lo = (p_lo * mu_int) // S
    t1_hi = (p_hi * mu_int + S - 1) // S
    t2_lo = (pq_hi * in_hi + S - 1) // S if in_hi > 0 else 0
    t2_hi = (pq_lo * in_lo) // S if in_lo > 0 else 0
    t3_lo = (nu_int * q_lo) // S
    t3_hi = (nu_int * q_hi + S - 1) // S
    return t1_lo - t2_lo + t3_lo, t1_hi - t2_hi + t3_hi


def _branch_d_hi(a_iv, b_iv, s_lo, s_hi, c_sum, mu_int, nu_int, cap_hi=None):
    # Exact upper bound on p(s) * min(mu*s + c_sum, cap_hi) - nu * u(s) on [s_lo, s_hi].
    # Three sound cases:
    #   1. Entire interval above kink (mu*s_lo + c_sum >= cap_hi): constant cap regime (mu=0, c=cap_hi).
    #   2. Entire interval below kink (mu*s_hi + c_sum <= cap_hi): pure linear regime.
    #   3. Interval straddles kink: evaluate endpoint reduction ONLY on the unclamped linear function
    #      g_lin(s) (never clamping at a reduced endpoint, which would drop a kink peak!), and cap
    #      only when evaluating over the unreduced interval [s_lo, s_hi].
    b_hi = b_iv[1]
    a_lo = a_iv[0]
    in_lo_0 = (mu_int * s_lo) // S + c_sum
    in_hi_1 = (mu_int * s_hi + S - 1) // S + c_sum
    if cap_hi is not None and in_lo_0 >= cap_hi:
        df_lo, df_hi = _f_s_deriv_sign_bound(a_iv, b_iv, s_lo, s_hi, cap_hi, 0, nu_int)
        eff_mu, eff_c = 0, cap_hi
        allow_cap = True
    else:
        df_lo, df_hi = _f_s_deriv_sign_bound(a_iv, b_iv, s_lo, s_hi, c_sum, mu_int, nu_int)
        eff_mu, eff_c = mu_int, c_sum
        allow_cap = (cap_hi is None) or (in_hi_1 <= cap_hi)
    if df_hi <= 0:
        s_lo_ev, s_hi_ev = s_lo, s_lo
    elif df_lo >= 0:
        s_lo_ev, s_hi_ev = s_hi, s_hi
    else:
        s_lo_ev, s_hi_ev = s_lo, s_hi
        allow_cap = True  # unreduced interval: clamping inner_hi at cap_hi is sound!
    em_lo_s = _exp_nn_lo_hi(s_lo_ev, False)
    p_hi = (b_hi * S + (b_hi + em_lo_s) - 1) // (b_hi + em_lo_s)
    inner_hi = (eff_mu * s_hi_ev + S - 1) // S + eff_c
    if allow_cap and cap_hi is not None and inner_hi > cap_hi:
        inner_hi = cap_hi
    ph_hi = (p_hi * inner_hi + S - 1) // S if inner_hi > 0 else 0
    if nu_int <= 0:
        return ph_hi
    em_hi_s = _exp_nn_lo_hi(s_hi_ev, True)
    arg_lo = S + (a_lo * S) // em_hi_s
    u_lo = _ln_ge1(arg_lo, False)
    return ph_hi - (nu_int * u_lo) // S


def verify_2step_m2_interval_exact(trans, a_frac, b_frac, w_int, w_scale, n_s=24, n_u=192):
    """Certify ALL lambda' in [a_frac, b_frac], ALL states s, ALL subsets |A| >= 2
    in 100% pure integer interval arithmetic (scale S = 2^64)."""
    a_iv = iv_frac(a_frac)
    b_iv = iv_frac(b_frac)
    T_p = iv_log_ge1((S + b_iv[0], S + b_iv[1]))
    emt_lo = iv_div_nn((S, S), (S + b_iv[0], S + b_iv[1]))[0]

    # Precompute S-grid quantities covering [0, 3 * T_p].
    M_s = 3 * n_s
    s_pts = [((T_p[0] * k) // n_s, (T_p[1] * k + n_s - 1) // n_s) for k in range(M_s + 1)]
    p_hi_s = []
    u_lo_s = []
    u_hi_s = []
    for s_iv in s_pts:
        em = iv_exp_neg_nn(s_iv)
        b_em = iv_mul_nn(b_iv, em)
        p_hi_s.append(iv_div_nn(b_em, (S + b_em[0], S + b_em[1]))[1])
        a_em = iv_mul_nn(a_iv, em)
        u_lo_s.append(iv_log_ge1((S + a_em[0], S + a_em[1]))[0])
        u_hi_s.append(iv_log_ge1((S + b_em[0], S + b_em[1]))[1])

    # Precompute outer U-grid covering [0, 3 * T_p].
    u_grid_lo = [(3 * T_p[0] * k) // n_u for k in range(n_u + 1)]
    u_grid_hi = [(3 * T_p[1] * k + n_u - 1) // n_u for k in range(n_u + 1)]
    outer_hi = []
    b_hi = b_iv[1]
    for j in range(n_u):
        eu_lo = _exp_nn_lo_hi(u_grid_lo[j], False)
        den_lo = b_hi + eu_lo
        r_hi = (b_hi * S + den_lo - 1) // den_lo
        outer_hi.append(_isqrt_ceil(r_hi * S))

    w_iv = [(w * S // w_scale, (w * S + w_scale - 1) // w_scale) if w > 0 else (0, 0) for w in w_int]
    w_f = [w / w_scale for w in w_int]
    b_f = float(b_frac)
    T_f = math.log(1.0 + b_f)
    emT_f = 1.0 / (1.0 + b_f)

    # Precompute sqrt(1 - e^-T(b)) upper bound for exact inner sum cap M_cap = sqrt(1-e^-T) * sum(w_nz).
    sq_emt_hi = _isqrt_ceil((S - emt_lo) * S)

    # Deduplicate branch_cache by (m_tot, sorted nz weights).
    uniq_b = {}
    branch_cache = [None] * len(trans)
    for c, gc_list in enumerate(trans):
        nz = [g for g in gc_list if w_int[g] > 0]
        if not nz:
            continue
        m_tot = len(gc_list)
        key = (m_tot, tuple(sorted(w_int[g] for g in nz)))
        binfo = uniq_b.get(key)
        if binfo is None:
            k_end = m_tot * n_s
            ws_f = [w_f[g] for g in nz]
            w_sum_hi = sum(w_iv[g][1] for g in nz)
            cap_hi = (w_sum_hi * sq_emt_hi + S - 1) // S
            bins = []
            phi_f_pts = []
            u_f_pts = []
            for k in range(k_end):
                s_mid_f = (k + 0.5) * T_f / n_s
                mu_f = max(1e-6, _best_mu_float(ws_f, s_mid_f, emT_f))
                mu_int = max(1, int(round(mu_f * S)))
                c_sum = 0
                for g in nz:
                    wl, wh = w_iv[g]
                    c_sum += iv_c_hi(wl, wh, mu_int, emt_lo)
                s_hi_k = s_pts[k + 1][1]
                inner_hi = (mu_int * s_hi_k + S - 1) // S + c_sum
                if inner_hi > cap_hi:
                    inner_hi = cap_hi
                ph_hi = (p_hi_s[k] * inner_hi + S - 1) // S if inner_hi > 0 else 0
                bins.append((ph_hi, u_lo_s[k + 1]))
                phi_f_pts.append(_phi_float(b_f, s_mid_f, ws_f, T_f, emT_f))
                u_f_pts.append(math.log(1.0 + b_f * math.exp(-s_mid_f)))
            binfo = (nz, m_tot, k_end, bins, phi_f_pts, u_f_pts, u_lo_s[k_end], u_hi_s[0], ws_f, cap_hi)
            uniq_b[key] = binfo
        branch_cache[c] = binfo

    def refine_branch_d(binfo, nu_int):
        # Single-mu* exact f'(s)-sign monotonicity proof over ALL S in [0, m_tot * T_p],
        # with exact upper cap M_cap = sqrt(1 - e^-T(b)) * sum_{g in nz} w_g!
        # Also handle the cap-active regime S >= len(nz) * T_p with exact derivative (mu = 0, c = cap_hi)!
        nz, m_tot, k_end, _, phi_f_pts, u_f_pts, _, _, ws_f, cap_hi = binfo
        nu_f = nu_int / S
        best_s = 0.0
        best_v = None
        for k in range(k_end):
            v = phi_f_pts[k] - nu_f * u_f_pts[k]
            if best_v is None or v > best_v:
                best_v = v
                best_s = (k + 0.5) * T_f / n_s
        n_nz = len(nz)
        mu_f = max(1e-6, _best_mu_float(ws_f, best_s, emT_f))
        mu_int = max(1, int(round(mu_f * S)))
        cs = 0
        for g in nz:
            wl, wh = w_iv[g]
            cs += iv_c_hi(wl, wh, mu_int, emt_lo)
        # Split domain at n_nz * T_p if m_tot > n_nz so S >= n_nz * T_p uses exact constant cap_hi!
        s_end = m_tot * T_p[1]
        s_cap_lo = n_nz * T_p[0]
        if m_tot > n_nz and s_cap_lo < s_end:
            regimes = [(0, min(s_end, n_nz * T_p[1]), mu_int, cs),
                       (s_cap_lo, s_end, 0, cap_hi)]
        else:
            regimes = [(0, s_end, mu_int, cs)]
        best_hi = None
        for r_lo, r_hi, r_mu, r_cs in regimes:
            n_init_b = 6
            span = r_hi - r_lo
            stack = [(r_lo + (span * k) // n_init_b, r_lo + (span * (k + 1) + n_init_b - 1) // n_init_b)
                     for k in range(n_init_b)]
            while stack:
                s0, s1 = stack.pop()
                # If interval straddles the kink r_mu * s + r_cs == cap_hi, pass cap_hi=None on
                # the linear regime (never clamp at a reduced endpoint!).
                if r_mu > 0 and (r_mu * s0) // S + r_cs < cap_hi < (r_mu * s1 + S - 1) // S + r_cs:
                    dfl, dfh = _f_s_deriv_sign_bound(a_iv, b_iv, s0, s1, r_cs, r_mu, nu_int)
                    if dfh <= 0:
                        v = _branch_d_hi(a_iv, b_iv, s0, s0, r_cs, r_mu, nu_int, None)
                    elif dfl >= 0:
                        v = _branch_d_hi(a_iv, b_iv, s1, s1, r_cs, r_mu, nu_int, None)
                    elif s1 - s0 <= (S >> 14):
                        v = _branch_d_hi(a_iv, b_iv, s0, s1, r_cs, r_mu, nu_int, cap_hi)
                    else:
                        mid = (s0 + s1) >> 1
                        stack.append((s0, mid))
                        stack.append((mid, s1))
                        continue
                else:
                    if (r_mu * s0) // S + r_cs >= cap_hi:
                        dfl, dfh = _f_s_deriv_sign_bound(a_iv, b_iv, s0, s1, cap_hi, 0, nu_int)
                    else:
                        dfl, dfh = _f_s_deriv_sign_bound(a_iv, b_iv, s0, s1, r_cs, r_mu, nu_int)
                    if dfh <= 0:
                        v = _branch_d_hi(a_iv, b_iv, s0, s0, r_cs, r_mu, nu_int, cap_hi)
                    elif dfl >= 0:
                        v = _branch_d_hi(a_iv, b_iv, s1, s1, r_cs, r_mu, nu_int, cap_hi)
                    elif s1 - s0 <= (S >> 14):
                        v = _branch_d_hi(a_iv, b_iv, s0, s1, r_cs, r_mu, nu_int, cap_hi)
                    else:
                        mid = (s0 + s1) >> 1
                        stack.append((s0, mid))
                        stack.append((mid, s1))
                        continue
                if best_hi is None or v > best_hi:
                    best_hi = v
        return best_hi

    # Deduplicate states by sorted tuple of unique branch info ids, keeping MIN w_lo_s.
    req_min_w = {}
    for sid, ch in enumerate(trans):
        active_all = [branch_cache[c] for c in ch if branch_cache[c] is not None]
        if len(active_all) < 2:
            continue
        if w_int[sid] == 0:
            return False, 999.0, 0
        key = tuple(sorted(id(b) for b in active_all))
        wl = w_iv[sid][0]
        prev = req_min_w.get(key)
        if prev is None or wl < prev[0]:
            req_min_w[key] = (wl, active_all)

    max_ratio_sq = 0.0
    n_refined = 0
    for w_lo_s, active_all in req_min_w.values():
        d_act = len(active_all)
        for mask in range(1, 1 << d_act):
            # Singletons (|A| == 1) are certified exactly with zero gap by verify_2step_m1_exact.
            if (mask & (mask - 1)) == 0:
                continue
            act = [active_all[i] for i in range(d_act) if (mask >> i) & 1]
            Umin_lo = sum(b[6] for b in act)
            Umax_hi = sum(b[7] for b in act)
            Umin_f = Umin_lo / S
            Umax_f = Umax_hi / S

            def dv_f(nu):
                Ds = sum(max(ph - nu * u for ph, u in zip(b[4], b[5])) for b in act)
                mx = 0.0
                for j in range(13):
                    U = Umin_f + (Umax_f - Umin_f) * j / 12.0
                    v = math.sqrt(b_f / (b_f + math.exp(U))) * (nu * U + Ds)
                    if v > mx:
                        mx = v
                return mx

            lo_nu = 0.0
            hi_nu = max(1.0, max(max(b[4]) for b in act) * 2.0)
            for _ in range(14):
                m1 = lo_nu + 0.382 * (hi_nu - lo_nu)
                m2 = lo_nu + 0.618 * (hi_nu - lo_nu)
                if dv_f(m1) < dv_f(m2):
                    hi_nu = m2
                else:
                    lo_nu = m1
            nu_int = max(0, int(round(0.5 * (lo_nu + hi_nu) * S)))

            # Fast coarse pass using precomputed bins (zero exp/log calls).
            d_sum = 0
            for b in act:
                best_d = None
                for ph_hi, u_lo in b[3]:
                    v = ph_hi - (nu_int * u_lo) // S
                    if best_d is None or v > best_d:
                        best_d = v
                d_sum += best_d
            ok = True
            ub = 0
            for j in range(n_u):
                if u_grid_hi[j + 1] < Umin_lo:
                    continue
                if u_grid_lo[j] > Umax_hi:
                    break
                eff_hi = Umax_hi if u_grid_hi[j + 1] > Umax_hi else u_grid_hi[j + 1]
                lin = (nu_int * eff_hi + S - 1) // S + d_sum
                if lin <= 0:
                    continue
                val = (outer_hi[j] * lin + S - 1) // S
                if val > ub:
                    ub = val
                    if ub >= w_lo_s:
                        ok = False
                        break
            if not ok:
                n_refined += 1
                d_sum_ref = sum(refine_branch_d(b, nu_int) for b in act)
                ok, ub = _check_outer_exact(b_iv, Umin_lo, Umax_hi, nu_int, d_sum_ref, w_lo_s)
            if not ok:
                for dnu in (-S // 200, S // 200, -S // 100, S // 100, -S // 50, S // 50):
                    nc = nu_int + dnu
                    if nc < 0:
                        continue
                    ds = sum(refine_branch_d(b, nc) for b in act)
                    ok2, ub2 = _check_outer_exact(b_iv, Umin_lo, Umax_hi, nc, ds, w_lo_s)
                    if ok2:
                        ok, ub = True, ub2
                        break
                    if ub2 < ub:
                        ub = ub2
            if not ok:
                return False, math.sqrt(ub / w_lo_s), n_refined
            rsq = ub / w_lo_s
            if rsq > max_ratio_sq:
                max_ratio_sq = rsq
    return True, math.sqrt(max_ratio_sq), n_refined


def main():
    try:
        rad = 5
        max_pts = 12
        lam_1 = Fraction(2505, 1000)      # 2.505: 1-step covers ALL (0, 2.505]
        lam_target = Fraction(2565, 1000) # 2.565: strictly beats 2.538 by +0.027!

        print(f"Building telescoping Weitz automaton (R={rad}, K={max_pts})...", file=sys.stderr)
        trans = build_automaton(rad, max_pts)
        n = len(trans)
        print(f"States: {n}", file=sys.stderr)
        if not (n > 0 and len(trans[0]) == 3):
            raise RuntimeError("automaton root invariant failed")

        # Stage 1: Certify ALL lambda' in (0, lam_1] via 1-step contraction (monotone in lambda'!).
        w1_f = _propose_w1(trans, float(lam_1), iters=55)
        w1_int, w1_scale = _quantize_weights(w1_f)
        if w1_int[0] <= 0:
            raise RuntimeError("state 0 weight is 0 in stage 1")
        ok1, mr1 = verify_1step_exact(trans, lam_1, w1_int, w1_scale)
        print(f"Stage 1 1-step (0, {float(lam_1):.4f}]: ok={ok1}, max_gamma={mr1:.8f}", file=sys.stderr)
        if not ok1:
            raise RuntimeError(f"Stage 1 failed: max_gamma={mr1}")

        # Propose 2-step weights for Stage 2: warm-start band 2 from band 1 for speed.
        # Use n_s=16 then polish at n_s=24 so the float proposal captures every peak accurately.
        w2_mid_init = _propose_w1(trans, 2.540, iters=45)
        w2_mid_f = _propose_w2(trans, 2.540, w2_mid_init, iters=12, n_s=16)
        w2_mid_f = _propose_w2(trans, 2.540, w2_mid_f, iters=6, n_s=24)
        w2_mid_int, wm_scale = _quantize_weights(w2_mid_f)

        w2_hi_f = _propose_w2(trans, float(lam_target), w2_mid_f, iters=12, n_s=16)
        w2_hi_f = _propose_w2(trans, float(lam_target), w2_hi_f, iters=6, n_s=24)
        w2_hi_int, wh_scale = _quantize_weights(w2_hi_f)
        if w2_mid_int[0] <= 0 or w2_hi_int[0] <= 0:
            raise RuntimeError("state 0 weight is 0 in stage 2")

        # Stage 2a: Exact |A|=1 check (zero duality gap, monotone in lambda'!) on BOTH weight vectors.
        ok_m1_mid, mr_m1_mid = verify_2step_m1_exact(trans, Fraction(2540, 1000), w2_mid_int, wm_scale)
        print(f"Stage 2a |A|=1 (0, 2.5400] (w_mid): ok={ok_m1_mid}, max_gamma={mr_m1_mid:.8f}", file=sys.stderr)
        if not ok_m1_mid:
            raise RuntimeError(f"Stage 2a (w_mid) failed: max_gamma={mr_m1_mid}")

        ok_m1_hi, mr_m1_hi = verify_2step_m1_exact(trans, lam_target, w2_hi_int, wh_scale)
        print(f"Stage 2a |A|=1 (0, {float(lam_target):.4f}] (w_hi): ok={ok_m1_hi}, max_gamma={mr_m1_hi:.8f}", file=sys.stderr)
        if not ok_m1_hi:
            raise RuntimeError(f"Stage 2a (w_hi) failed: max_gamma={mr_m1_hi}")

        # Stage 2b: Exact |A|>=2 Lagrange duality covering [lam_1, lam_target].
        bands = [
            (lam_1, Fraction(2525, 1000), w2_mid_int, wm_scale),
            (Fraction(2525, 1000), Fraction(2540, 1000), w2_mid_int, wm_scale),
            (Fraction(2540, 1000), Fraction(2550, 1000), w2_hi_int, wh_scale),
            (Fraction(2550, 1000), Fraction(2558, 1000), w2_hi_int, wh_scale),
            (Fraction(2558, 1000), lam_target, w2_hi_int, wh_scale),
        ]
        for ak, bk, wi, ws in bands:
            sub = [(ak, bk)]
            while sub:
                ca, cb = sub.pop(0)
                okk, mrk, nref = verify_2step_m2_interval_exact(trans, ca, cb, wi, ws, n_s=24, n_u=192)
                if okk:
                    print(f"Stage 2b |A|>=2 [{float(ca):.4f}, {float(cb):.4f}]: ok=True, max_gamma={mrk:.8f}, refined={nref}", file=sys.stderr)
                elif cb - ca >= Fraction(1, 2000):
                    cm = (ca + cb) / 2
                    print(f"  bisect [{float(ca):.4f}, {float(cb):.4f}] (gamma={mrk:.6f})", file=sys.stderr)
                    sub.insert(0, (cm, cb))
                    sub.insert(0, (ca, cm))
                else:
                    raise RuntimeError(f"Stage 2b failed on [{ca}, {cb}]: max_gamma={mrk}")

        lo_str = "2.565"
        assert Fraction(lo_str) == lam_target
        print(json.dumps({"interval": [lo_str, HI_BOUND_STR]}))
    except Exception as exc:
        print(f"FALLBACK due to: {exc}", file=sys.stderr)
        print(json.dumps({"interval": FALLBACK_INTERVAL}))


if __name__ == "__main__":
    main()
