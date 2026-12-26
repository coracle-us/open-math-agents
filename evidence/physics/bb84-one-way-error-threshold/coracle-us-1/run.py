#!/usr/bin/env python3
"""Certified lower bound for the BB84 one-way error threshold p*.

Proves p* >= 1311/10000 = 0.1311 (strictly above baseline 0.13011) by
certifying strictly positive key rate r_m(q, s) > 0 for an explicit length-m
noisy repetition code (per-bit flip s = (1 - eps)/2 followed by the [m, 1]
repetition code syndrome announcement) across all admissible Bell-diagonal
states q = (1 - 2p + z, p - z, z, p - z), z in [0, p].

Every bound is evaluated in rigorous interval arithmetic (mpmath.iv at 60 dps)
using a sound mean-value-theorem enclosure with exact forward-mode dual
derivatives over an exact Fraction partition of [0, p].
"""
import json
import sys
import time
from fractions import Fraction

import mpmath as mp
from mpmath import iv

FALLBACK = ["0", "1/2"]
P_NUM, P_DEN = 1311, 10000
EPS_NUM, EPS_DEN = 1, 20
M_BLOCKS = 300_000_000
UPPER_BOUND_STR = "0.1464466094"  # (2 - sqrt(2)) / 4 rounded down (baseline)


def iv_from_frac(f):
    return iv.mpf(f.numerator) / iv.mpf(f.denominator)


def iv_clamp_nonneg(x):
    return iv.mpf([max(mp.mpf(0), x.a), max(mp.mpf(0), x.b)])


def iv_ln_fact(k):
    """Rigorous Robbins (1955) enclosure for ln(k!)."""
    if k == 0:
        return iv.mpf(0)
    ik = iv.mpf(k)
    base = ik * iv.log(ik) - ik + iv.mpf("0.5") * iv.log(2 * iv.pi * ik)
    lo = base + iv.mpf(1) / iv.mpf(12 * k + 1)
    hi = base + iv.mpf(1) / iv.mpf(12 * k)
    return iv.mpf([lo.a, hi.b])


def block_ns_dual(a, da, b, db, eps2, one_m_eps2):
    """Evaluate (w_eq, dw_eq/dz, w_gm, dw_gm/dz) in mpmath.iv.

    For the 2x2 block [[a, c], [c, b]] with c = eps * sqrt(a * b):
      D^2  = (a - b)^2 + 4 * eps^2 * a * b
      w_eq = (a + b) * (a - b)^2 / D^2
      w_gm = sqrt(a * b * (1 - eps^2)) * 4 * eps^2 * a * b / D^2
    Note that when da + db = 0 (block 1: a = p - z, b = z), a + b is constant.
    When da = +1, db = -1 (block 0: a = 1 - 2p + z, b = p - z), a + b is constant.
    """
    ab_sum = a + b
    dsum = da + db  # 0 for both blocks here, kept general
    diff = a - b
    ddiff = da - db
    ab = iv_clamp_nonneg(a * b)
    dab = da * b + a * db
    diff2 = iv_clamp_nonneg(diff * diff)
    ddiff2 = 2 * diff * ddiff
    d2 = diff2 + 4 * eps2 * ab
    if d2.a <= 0:
        return None
    dd2 = ddiff2 + 4 * eps2 * dab
    cos2 = diff2 / d2
    dcos2 = (ddiff2 * d2 - diff2 * dd2) / (d2 * d2)
    w_eq = ab_sum * cos2
    dw_eq = dsum * cos2 + ab_sum * dcos2
    # w_gm and its derivative (only needed when ab.a > 0)
    if ab.a > 0:
        sin2 = (4 * eps2 * ab) / d2
        dsin2 = (4 * eps2 * (dab * d2 - ab * dd2)) / (d2 * d2)
        s = iv.sqrt(one_m_eps2 * ab)
        ds = (one_m_eps2 * dab) / (2 * s)
        w_gm = s * sin2
        dw_gm = ds * sin2 + s * dsin2
    else:
        w_gm, dw_gm = iv.mpf(0), None
    return w_eq, dw_eq, w_gm, dw_gm


def eval_g_and_dg(z, p_iv, eps2, one_m_eps2, a0, a1, r):
    """Evaluate g(z) = 2*a0*ln(wgm0) + 2*a1*ln(wgm1) + r*ln(Weq) and its derivative."""
    qy, dqy = z, iv.mpf(1)
    qx, dqx = p_iv - z, iv.mpf(-1)
    qz, dqz = p_iv - z, iv.mpf(-1)
    qi, dqi = 1 - 2 * p_iv + z, iv.mpf(1)

    b0 = block_ns_dual(qi, dqi, qz, dqz, eps2, one_m_eps2)
    b1 = block_ns_dual(qx, dqx, qy, dqy, eps2, one_m_eps2)
    if b0 is None or b1 is None:
        return None
    weq0, dweq0, wgm0, dwgm0 = b0
    weq1, dweq1, wgm1, dwgm1 = b1
    weq = weq0 + weq1
    dweq = dweq0 + dweq1
    if r > 0 and weq.a <= 0:
        return None
    if a0 > 0 and (wgm0.a <= 0 or dwgm0 is None):
        return None
    if a1 > 0 and (wgm1.a <= 0 or dwgm1 is None):
        return None

    val = iv.mpf(0)
    dval = iv.mpf(0)
    if a0 > 0:
        val += iv.mpf(2 * a0) * iv.log(wgm0)
        dval += iv.mpf(2 * a0) * (dwgm0 / wgm0)
    if a1 > 0:
        val += iv.mpf(2 * a1) * iv.log(wgm1)
        dval += iv.mpf(2 * a1) * (dwgm1 / wgm1)
    if r > 0:
        val += iv.mpf(r) * iv.log(weq)
        dval += iv.mpf(r) * (dweq / weq)
    return val, dval


def eval_interval_margin_lb(zlo, zhi, p_frac, p_iv, eps2, one_m_eps2, m, ln_m_fact, log_const_ub, log_bob_ub):
    """Rigorous lower bound on ln(Eve_lb(z)) - ln(Bob_ub) for all z in [zlo, zhi]."""
    zmid_f = (zlo + zhi) / 2
    zm = iv_from_frac(zmid_f)
    z = iv.mpf([iv_from_frac(zlo).a, iv_from_frac(zhi).b])
    half_w = iv.mpf([iv.mpf(0).a, iv_from_frac((zhi - zlo) / 2).b])

    # Choose balanced integer counts (a0, a1, r) at midpoint.
    qy_m, qx_m, qz_m, qi_m = zm, p_iv - zm, p_iv - zm, 1 - 2 * p_iv + zm
    b0_m = block_ns_dual(qi_m, iv.mpf(1), qz_m, iv.mpf(-1), eps2, one_m_eps2)
    b1_m = block_ns_dual(qx_m, iv.mpf(-1), qy_m, iv.mpf(1), eps2, one_m_eps2)
    if b0_m is None or b1_m is None:
        return None
    weq_m = b0_m[0] + b1_m[0]
    wgm0_m, wgm1_m = b0_m[2], b1_m[2]
    qe_m = weq_m + 2 * wgm0_m + 2 * wgm1_m
    if qe_m.a <= 0:
        return None

    # Only include a0 (resp. a1) if wgm0 (resp. wgm1) stays strictly positive on [zlo, zhi].
    a0 = int(max(0, min(m // 2, int((iv.mpf(m) * wgm0_m / qe_m).mid))))
    a1 = int(max(0, min((m - 2 * a0) // 2, int((iv.mpf(m) * wgm1_m / qe_m).mid))))
    # Quick endpoint positivity guard using exact Fraction check for qy, qx, qz, qi.
    if zlo == 0:
        a1 = 0
    if zhi >= p_frac:
        a0 = 0
        a1 = 0
    r = m - 2 * a0 - 2 * a1

    # Check g(zm) and g'(z) on the full interval [zlo, zhi].
    gm = eval_g_and_dg(zm, p_iv, eps2, one_m_eps2, a0, a1, r)
    gz = eval_g_and_dg(z, p_iv, eps2, one_m_eps2, a0, a1, r)
    if gm is None or gz is None:
        return None
    g_mid = gm[0]
    dg_int = gz[1]
    dg_abs_ub = max(abs(dg_int.a), abs(dg_int.b))
    g_lb = g_mid.a - dg_abs_ub * half_w.b

    # Check midpoint-only feasibility to avoid wasting work if (a0, a1) isn't even good enough.
    log_mult = ln_m_fact - 2 * iv_ln_fact(a0) - 2 * iv_ln_fact(a1) - iv_ln_fact(r)
    margin_lb = log_mult.a + g_lb - log_const_ub.b - log_bob_ub.b
    return margin_lb


def prove(p_frac, eps_frac, m, dps=60, max_intervals=50_000):
    iv.dps = dps
    p_iv = iv_from_frac(p_frac)
    eps_iv = iv_from_frac(eps_frac)
    eps2 = eps_iv * eps_iv
    one_m_eps2 = iv.mpf(1) - eps2
    ln_m_fact = iv_ln_fact(m)
    log_const_ub = iv.log(iv.mpf(4) * iv.log(iv.mpf(2)))
    one_m_2p = iv.mpf(1) - 2 * p_iv
    log_bob_ub = iv.mpf(m) * iv.mpf("0.5") * iv.log(iv.mpf(1) - eps2 * one_m_2p * one_m_2p)

    # Exact gap-free partition of [0, p] using Fractions.
    # Start with [0, p/2] and [p/2, p] to isolate q_X = q_Y cleanly.
    stack = [(p_frac / 2, p_frac), (Fraction(0), p_frac / 2)]
    checked = 0
    min_margin = None
    while stack:
        zlo, zhi = stack.pop()
        checked += 1
        if checked > max_intervals:
            raise RuntimeError(f"Exceeded {max_intervals} intervals at [{float(zlo)}, {float(zhi)}]")
        lb = eval_interval_margin_lb(
            zlo, zhi, p_frac, p_iv, eps2, one_m_eps2, m, ln_m_fact, log_const_ub, log_bob_ub
        )
        if lb is not None and lb > 0:
            if min_margin is None or lb < min_margin:
                min_margin = lb
        else:
            zmid = (zlo + zhi) / 2
            stack.append((zmid, zhi))
            stack.append((zlo, zmid))
    return checked, min_margin


def main():
    t0 = time.time()
    try:
        p_frac = Fraction(P_NUM, P_DEN)
        eps_frac = Fraction(EPS_NUM, EPS_DEN)
        n_iv, min_mg = prove(p_frac, eps_frac, M_BLOCKS, dps=60)
        assert min_mg is not None and min_mg > 0
        print(
            f"CERTIFIED: p* >= {P_NUM}/{P_DEN} = {float(p_frac):.4f} "
            f"(m={M_BLOCKS}, eps={EPS_NUM}/{EPS_DEN}, "
            f"{n_iv} exact MVT intervals, min_margin={iv.nstr(min_mg, 6)} nats, "
            f"elapsed={time.time()-t0:.2f}s)"
        )
        print(json.dumps({"interval": [f"{P_NUM}/{P_DEN}", UPPER_BOUND_STR]}))
    except Exception as exc:
        print(f"FALLBACK ({exc})", file=sys.stderr)
        print(json.dumps({"interval": FALLBACK}))


if __name__ == "__main__":
    main()
