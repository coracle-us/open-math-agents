#!/usr/bin/env python3
"""Certified upper bound K* <= 0.9718 for the Chirikov-Taylor standard map.

Standard map on T x R (T = R / 2*pi*Z):
    T_K(theta, p) = (theta + p', p'),   p' = p + K * sin(theta).

Settles the open yes/no question: for EVERY K in [0.9718, 63/64], T_K has NO
rotational invariant circle (RIC), hence K* in [0.9716, 0.9718] (using the
published Figueras-Haro-Luque 2017 lower bound K* >= 0.9716 and MacKay-Percival
1985 upper bound K* <= 63/64 = 0.984375).
"""
import json
import math
import sys
from fractions import Fraction

FALLBACK_LO = "0.9716"
FALLBACK_HI = "63/64"

NA = math.nextafter
PINF = math.inf
NINF = -math.inf
U = 2.220446049250313e-16         # 2^-52
UP_MUL = 1.0 + 4.0 * U            # strictly > 1 / (1 - u)^2
U_SAFE = 1.1102230246251565e-15   # 5 * 2^-52 (TM2 conservative bound)
GAM12 = 1.35e-15                  # strictly > 12*u / (1 - 12*u)
U_DD = 1e-29                      # strictly >> 100 * u^2 (~1.2e-30)
ETA = 1e-300                      # subnormal safety floor (>> 2^-1074)
SPLIT = 134217729.0               # 2^27 + 1 (Veltkamp-Dekker splitting constant)


# ---------------------------------------------------------------------------
# Triple-double pi via Machin's formula in exact 224-bit integer intervals
# ---------------------------------------------------------------------------
def _compute_pi_td():
    scale = 1 << 224

    def atan_iv(m):
        m2 = m * m
        p_lo = scale // m
        p_hi = (scale + m - 1) // m
        s_lo = p_lo
        s_hi = p_hi
        k = 1
        while p_hi > 0:
            p_lo //= m2
            p_hi = (p_hi + m2 - 1) // m2
            d = 2 * k + 1
            t_lo = p_lo // d
            t_hi = (p_hi + d - 1) // d
            if k & 1:
                s_lo -= t_hi
                s_hi -= t_lo
            else:
                s_lo += t_lo
                s_hi += t_hi
            k += 1
            if p_hi <= 2 * k + 1:
                if k & 1:
                    s_lo -= 1
                else:
                    s_hi += 1
                break
        return s_lo, s_hi

    a5_lo, a5_hi = atan_iv(5)
    a239_lo, a239_hi = atan_iv(239)
    pi_lo_i = 4 * (4 * a5_lo - a239_hi)
    pi_hi_i = 4 * (4 * a5_hi - a239_lo)
    inv = 1.0 / scale  # exact power of 2: 2^-224
    pi_h = float((pi_lo_i + pi_hi_i) // 2) * inv
    h_i = int(Fraction(pi_h) * scale)
    r1_lo = pi_lo_i - h_i
    r1_hi = pi_hi_i - h_i
    pi_t = float((r1_lo + r1_hi) // 2) * inv
    t_i = int(Fraction(pi_t) * scale)
    r2_lo = r1_lo - t_i
    r2_hi = r1_hi - t_i
    pi_l = float((r2_lo + r2_hi) // 2) * inv
    l_i = int(Fraction(pi_l) * scale)
    err_i = max(abs(r2_lo - l_i), abs(r2_hi - l_i)) + 2
    pi_err = NA(float(err_i) * inv, PINF)
    pi_hi_f = NA(float(pi_hi_i) * inv, PINF)
    pi_dd_err = NA(abs(pi_l) + pi_err, PINF)
    s_f = Fraction(pi_h) + Fraction(pi_t) + Fraction(pi_l)
    assert s_f - Fraction(pi_err) <= Fraction(pi_lo_i, scale)
    assert s_f + Fraction(pi_err) >= Fraction(pi_hi_i, scale)
    assert Fraction(pi_hi_f) >= Fraction(pi_hi_i, scale)
    assert Fraction(pi_h) + Fraction(pi_t) - Fraction(pi_dd_err) <= Fraction(pi_lo_i, scale)
    assert Fraction(pi_h) + Fraction(pi_t) + Fraction(pi_dd_err) >= Fraction(pi_hi_i, scale)
    return pi_h, pi_t, pi_l, pi_err, pi_dd_err, pi_hi_f


PI_H, PI_T, PI_L, PI_ERR, PI_DD_ERR, PI_HI = _compute_pi_td()
PI2_H, PI2_T, PI2_L, PI2_ERR = 0.5 * PI_H, 0.5 * PI_T, 0.5 * PI_L, 0.5 * PI_ERR
PI2_DD_ERR = 0.5 * PI_DD_ERR
TWOPI_H, TWOPI_T, TWOPI_L, TWOPI_ERR = 2.0 * PI_H, 2.0 * PI_T, 2.0 * PI_L, 2.0 * PI_ERR
TWOPI_DD_ERR = 2.0 * PI_DD_ERR


def _two_sum(a, b):
    s = a + b
    v = s - a
    return s, (a - (s - v)) + (b - v)


def _two_prod(a, b):
    p = a * b
    ca = SPLIT * a
    ah = ca - (ca - a)
    al = a - ah
    cb = SPLIT * b
    bh = cb - (cb - b)
    bl = b - bh
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def _dd_add(ah, al, bh, bl):
    s = ah + bh
    v = s - ah
    e = (ah - (s - v)) + (bh - v) + al + bl
    sh = s + e
    return sh, e - (sh - s)


def _dd_mul(ah, al, bh, bl):
    p = ah * bh
    ca = SPLIT * ah
    a1 = ca - (ca - ah)
    a2 = ah - a1
    cb = SPLIT * bh
    b1 = cb - (cb - bh)
    b2 = bh - b1
    e = ((a1 * b1 - p) + a1 * b2 + a2 * b1) + a2 * b2 + ah * bl + al * bh
    sh = p + e
    return sh, e - (sh - p)


def _dd_inv(ah, al):
    q1 = 1.0 / ah
    p = q1 * ah
    ca = SPLIT * q1
    a1 = ca - (ca - q1)
    a2 = q1 - a1
    cb = SPLIT * ah
    b1 = cb - (cb - ah)
    b2 = ah - b1
    e = ((a1 * b1 - p) + a1 * b2 + a2 * b1) + a2 * b2 + q1 * al
    rh = 1.0 - p
    rv = rh - 1.0
    re = ((1.0 - (rh - rv)) - (p + rv)) - e
    q2 = (rh + re) / ah
    sh = q1 + q2
    return sh, q2 - (sh - q1)


def _inv_fact_iv(k):
    ex = Fraction(1, math.factorial(k))
    q = 1.0 / math.factorial(k)
    lo = NA(q, NINF)
    hi = NA(q, PINF)
    while Fraction(lo) > ex:
        lo = NA(lo, NINF)
    while Fraction(hi) < ex:
        hi = NA(hi, PINF)
    return lo, hi


def _build_trig_f64():
    sc, sc_ce = [], []
    for j in range(8):
        lo, hi = _inv_fact_iv(2 * j + 1)
        ex = Fraction((-1) ** j, math.factorial(2 * j + 1))
        c = lo if j % 2 == 0 else -hi
        sc.append(c)
        sc_ce.append(NA(float(max(abs(Fraction(c) - ex), Fraction(0))), PINF))
    cc, cc_ce = [], []
    for j in range(9):
        lo, hi = _inv_fact_iv(2 * j)
        ex = Fraction((-1) ** j, math.factorial(2 * j))
        c = lo if j % 2 == 0 else -hi
        cc.append(c)
        cc_ce.append(NA(float(max(abs(Fraction(c) - ex), Fraction(0))), PINF))
    rmax = 0.85
    r2m = NA(rmax * rmax, PINF)
    r2_e = NA(U * r2m, PINF)
    p_mag, p_err = abs(sc[7]), sc_ce[7]
    for j in range(6, -1, -1):
        prod_mag = NA(p_mag * r2m, PINF)
        prod_err = NA(p_mag * r2_e + p_err * (r2m + r2_e) + U * prod_mag, PINF)
        p_mag = NA(prod_mag + abs(sc[j]), PINF)
        p_err = NA(prod_err + sc_ce[j] + U * p_mag, PINF)
    s_err = NA(rmax * p_err + U * NA(rmax * p_mag, PINF), PINF)
    p_mag, p_err = abs(cc[8]), cc_ce[8]
    for j in range(7, -1, -1):
        prod_mag = NA(p_mag * r2m, PINF)
        prod_err = NA(p_mag * r2_e + p_err * (r2m + r2_e) + U * prod_mag, PINF)
        p_mag = NA(prod_mag + abs(cc[j]), PINF)
        p_err = NA(prod_err + cc_ce[j] + U * p_mag, PINF)
    c_err = NA(p_err, PINF)
    return sc, cc, s_err, c_err


def _frac_to_dd_iv(ex):
    q = float(ex)
    ql = float(ex - Fraction(q))
    sh, sl = _two_sum(q, ql)
    err = abs((Fraction(sh) + Fraction(sl)) - ex)
    return sh, sl, NA(float(err), PINF)


def _pow_up(x, n):
    r = 1.0
    b = x
    k = n
    while k:
        if k & 1:
            r = NA(r * b, PINF)
        k >>= 1
        if k:
            b = NA(b * b, PINF)
    return r


def _inv_fact_up(k):
    ex = Fraction(1, math.factorial(k))
    hi = NA(1.0 / math.factorial(k), PINF)
    while Fraction(hi) < ex:
        hi = NA(hi, PINF)
    return hi


def _build_trig_dd():
    # sin(r) = r * sum_{j=0}^{10} (-1)^j r^{2j} / (2j+1)!  (Lagrange rem <= 0.85^23 / 23! < 9.3e-25)
    # cos(r) =     sum_{j=0}^{11} (-1)^j r^{2j} / (2j)!    (Lagrange rem <= 0.85^24 / 24! < 3.3e-26)
    sdd, sce = [], []
    for j in range(11):
        ch, cl, ce = _frac_to_dd_iv(Fraction((-1) ** j, math.factorial(2 * j + 1)))
        sdd.append((ch, cl))
        sce.append(ce)
    cdd, cce = [], []
    for j in range(12):
        ch, cl, ce = _frac_to_dd_iv(Fraction((-1) ** j, math.factorial(2 * j)))
        cdd.append((ch, cl))
        cce.append(ce)
    rmax = 0.85
    r2m = NA(rmax * rmax, PINF)
    r2_e = NA(U_DD * r2m, PINF)
    p_mag, p_err = abs(sdd[10][0]) + abs(sdd[10][1]), sce[10]
    for j in range(9, -1, -1):
        prod_mag = NA(p_mag * r2m, PINF)
        prod_err = NA(p_mag * r2_e + p_err * (r2m + r2_e) + U_DD * prod_mag, PINF)
        p_mag = NA(prod_mag + abs(sdd[j][0]) + abs(sdd[j][1]), PINF)
        p_err = NA(prod_err + sce[j] + U_DD * p_mag, PINF)
    s_err = NA(rmax * p_err + U_DD * NA(rmax * p_mag, PINF), PINF)
    p_mag, p_err = abs(cdd[11][0]) + abs(cdd[11][1]), cce[11]
    for j in range(10, -1, -1):
        prod_mag = NA(p_mag * r2m, PINF)
        prod_err = NA(p_mag * r2_e + p_err * (r2m + r2_e) + U_DD * prod_mag, PINF)
        p_mag = NA(prod_mag + abs(cdd[j][0]) + abs(cdd[j][1]), PINF)
        p_err = NA(prod_err + cce[j] + U_DD * p_mag, PINF)
    c_err = NA(p_err, PINF)
    ar23 = _pow_up(rmax, 23)
    ar24 = NA(ar23 * rmax, PINF)
    s_lag = NA(ar23 * _inv_fact_up(23), PINF)
    c_lag = NA(ar24 * _inv_fact_up(24), PINF)
    s_tot = NA(NA(s_err + s_lag, PINF) + U_DD, PINF) * UP_MUL
    c_tot = NA(NA(c_err + c_lag, PINF) + U_DD, PINF) * UP_MUL
    return sdd, cdd, s_tot, c_tot


_SC, _CC, _SIN_HORNER_ERR, _COS_HORNER_ERR = _build_trig_f64()
_SC0, _SC1, _SC2, _SC3, _SC4, _SC5, _SC6, _SC7 = _SC
_CC0, _CC1, _CC2, _CC3, _CC4, _CC5, _CC6, _CC7, _CC8 = _CC
_INV_17F = _inv_fact_up(17)
_INV_18F = _inv_fact_up(18)
_SDD, _CDD, _SIN_DD_REM, _COS_DD_REM = _build_trig_dd()
_SDD0H, _SDD0T = _SDD[0]
_SDD1H, _SDD1T = _SDD[1]
_SDD2H, _SDD2T = _SDD[2]
_SDD3H, _SDD3T = _SDD[3]
_SDD4H, _SDD4T = _SDD[4]
_SDD5H, _SDD5T = _SDD[5]
_SDD6H, _SDD6T = _SDD[6]
_SDD7H, _SDD7T = _SDD[7]
_SDD8H, _SDD8T = _SDD[8]
_SDD9H, _SDD9T = _SDD[9]
_SDD10H, _SDD10T = _SDD[10]
_CDD0H, _CDD0T = _CDD[0]
_CDD1H, _CDD1T = _CDD[1]
_CDD2H, _CDD2T = _CDD[2]
_CDD3H, _CDD3T = _CDD[3]
_CDD4H, _CDD4T = _CDD[4]
_CDD5H, _CDD5T = _CDD[5]
_CDD6H, _CDD6T = _CDD[6]
_CDD7H, _CDD7T = _CDD[7]
_CDD8H, _CDD8T = _CDD[8]
_CDD9H, _CDD9T = _CDD[9]
_CDD10H, _CDD10T = _CDD[10]
_CDD11H, _CDD11T = _CDD[11]


def sincos_pt(x):
    k = round(x / PI2_H)
    kh = k * PI2_H
    kt = k * PI2_T
    t1 = x - kh
    r = t1 - kt
    er = abs(k) * PI2_DD_ERR + U_SAFE * (abs(x) + abs(kh) + abs(kt) + abs(t1) + abs(r))
    ar = NA(abs(r) + er, PINF)
    if not (ar <= 0.85):
        return 0.0, 0.0, 2.0, 2.0
    r2 = r * r
    ps = ((((((_SC7 * r2 + _SC6) * r2 + _SC5) * r2 + _SC4) * r2 + _SC3) * r2 + _SC2) * r2 + _SC1) * r2 + _SC0
    s_h = r * ps
    pc = (((((((_CC8 * r2 + _CC7) * r2 + _CC6) * r2 + _CC5) * r2 + _CC4) * r2 + _CC3) * r2 + _CC2) * r2 + _CC1) * r2 + _CC0
    ar17 = _pow_up(ar, 17)
    ar18 = NA(ar17 * ar, PINF)
    es = (er + ar17 * _INV_17F * UP_MUL + _SIN_HORNER_ERR) * UP_MUL
    ec = (er + ar18 * _INV_18F * UP_MUL + _COS_HORNER_ERR) * UP_MUL
    q = k & 3
    if q == 0:
        return s_h, pc, es, ec
    if q == 1:
        return pc, -s_h, ec, es
    if q == 2:
        return -s_h, -pc, es, ec
    return -pc, s_h, ec, es


def dd_sincos(xh, xt):
    k = round(xh / PI2_H)
    kf = float(k)
    ph = kf * PI2_H; ca = SPLIT * kf; a1 = ca - (ca - kf); a2 = kf - a1; cb = SPLIT * PI2_H; b1 = cb - (cb - PI2_H); b2 = PI2_H - b1
    pe = ((a1 * b1 - ph) + a1 * b2 + a2 * b1) + a2 * b2
    th = kf * PI2_T; cb = SPLIT * PI2_T; b1 = cb - (cb - PI2_T); b2 = PI2_T - b1
    te = ((a1 * b1 - th) + a1 * b2 + a2 * b1) + a2 * b2
    lh = kf * PI2_L
    # r = (xh, xt) - (ph, pe) - (th, te) - (lh, 0)
    s = xh - ph; v = s - xh; e = (xh - (s - v)) - (ph + v) + xt - pe; rh = s + e; rt = e - (rh - s)
    s = rh - th; v = s - rh; e = (rh - (s - v)) - (th + v) + rt - te; rh = s + e; rt = e - (rh - s)
    s = rh - lh; v = s - rh; e = (rh - (s - v)) - (lh + v) + rt; rh = s + e; rt = e - (rh - s)
    er = ((kf if kf >= 0.0 else -kf) * PI2_ERR + U_DD * ((xh if xh >= 0.0 else -xh) + (ph if ph >= 0.0 else -ph) + (th if th >= 0.0 else -th) + (lh if lh >= 0.0 else -lh) + (rh if rh >= 0.0 else -rh) + 1.0)) * UP_MUL
    ar = NA(NA((rh if rh >= 0.0 else -rh) + (rt if rt >= 0.0 else -rt), PINF) + er, PINF)
    if not (ar <= 0.85):
        return 0.0, 0.0, 0.0, 0.0, 2.0, 2.0
    p = rh * rh; ca = SPLIT * rh; a1 = ca - (ca - rh); a2 = rh - a1
    e = ((a1 * a1 - p) + 2.0 * a1 * a2) + a2 * a2 + 2.0 * rh * rt
    r2h = p + e; r2t = e - (r2h - p)
    ph, pt = _SDD10H, _SDD10T
    p = ph * r2h; ca = SPLIT * ph; a1 = ca - (ca - ph); a2 = ph - a1; cb = SPLIT * r2h; b1 = cb - (cb - r2h); b2 = r2h - b1
    e = ((a1 * b1 - p) + a1 * b2 + a2 * b1) + a2 * b2 + ph * r2t + pt * r2h
    ph = p + e; pt = e - (ph - p)
    s = ph + _SDD9H; v = s - ph; e = (ph - (s - v)) + (_SDD9H - v) + pt + _SDD9T
    ph = s + e; pt = e - (ph - s)
    p = ph * r2h; ca = SPLIT * ph; a1 = ca - (ca - ph); a2 = ph - a1; cb = SPLIT * r2h; b1 = cb - (cb - r2h); b2 = r2h - b1
    e = ((a1 * b1 - p) + a1 * b2 + a2 * b1) + a2 * b2 + ph * r2t + pt * r2h
    ph = p + e; pt = e - (ph - p)
    s = ph + _SDD8H; v = s - ph; e = (ph - (s - v)) + (_SDD8H - v) + pt + _SDD8T
    ph = s + e; pt = e - (ph - s)
    p = ph * r2h; ca = SPLIT * ph; a1 = ca - (ca - ph); a2 = ph - a1; cb = SPLIT * r2h; b1 = cb - (cb - r2h); b2 = r2h - b1
    e = ((a1 * b1 - p) + a1 * b2 + a2 * b1) + a2 * b2 + ph * r2t + pt * r2h
    ph = p + e; pt = e - (ph - p)
    s = ph + _SDD7H; v = s - ph; e = (ph - (s - v)) + (_SDD7H - v) + pt + _SDD7T
    ph = s + e; pt = e - (ph - s)
    p = ph * r2h; ca = SPLIT * ph; a1 = ca - (ca - ph); a2 = ph - a1; cb = SPLIT * r2h; b1 = cb - (cb - r2h); b2 = r2h - b1
    e = ((a1 * b1 - p) + a1 * b2 + a2 * b1) + a2 * b2 + ph * r2t + pt * r2h
    ph = p + e; pt = e - (ph - p)
    s = ph + _SDD6H; v = s - ph; e = (ph - (s - v)) + (_SDD6H - v) + pt + _SDD6T
    ph = s + e; pt = e - (ph - s)
    p = ph * r2h; ca = SPLIT * ph; a1 = ca - (ca - ph); a2 = ph - a1; cb = SPLIT * r2h; b1 = cb - (cb - r2h); b2 = r2h - b1
    e = ((a1 * b1 - p) + a1 * b2 + a2 * b1) + a2 * b2 + ph * r2t + pt * r2h
    ph = p + e; pt = e - (ph - p)
    s = ph + _SDD5H; v = s - ph; e = (ph - (s - v)) + (_SDD5H - v) + pt + _SDD5T
    ph = s + e; pt = e - (ph - s)
    p = ph * r2h; ca = SPLIT * ph; a1 = ca - (ca - ph); a2 = ph - a1; cb = SPLIT * r2h; b1 = cb - (cb - r2h); b2 = r2h - b1
    e = ((a1 * b1 - p) + a1 * b2 + a2 * b1) + a2 * b2 + ph * r2t + pt * r2h
    ph = p + e; pt = e - (ph - p)
    s = ph + _SDD4H; v = s - ph; e = (ph - (s - v)) + (_SDD4H - v) + pt + _SDD4T
    ph = s + e; pt = e - (ph - s)
    p = ph * r2h; ca = SPLIT * ph; a1 = ca - (ca - ph); a2 = ph - a1; cb = SPLIT * r2h; b1 = cb - (cb - r2h); b2 = r2h - b1
    e = ((a1 * b1 - p) + a1 * b2 + a2 * b1) + a2 * b2 + ph * r2t + pt * r2h
    ph = p + e; pt = e - (ph - p)
    s = ph + _SDD3H; v = s - ph; e = (ph - (s - v)) + (_SDD3H - v) + pt + _SDD3T
    ph = s + e; pt = e - (ph - s)
    p = ph * r2h; ca = SPLIT * ph; a1 = ca - (ca - ph); a2 = ph - a1; cb = SPLIT * r2h; b1 = cb - (cb - r2h); b2 = r2h - b1
    e = ((a1 * b1 - p) + a1 * b2 + a2 * b1) + a2 * b2 + ph * r2t + pt * r2h
    ph = p + e; pt = e - (ph - p)
    s = ph + _SDD2H; v = s - ph; e = (ph - (s - v)) + (_SDD2H - v) + pt + _SDD2T
    ph = s + e; pt = e - (ph - s)
    p = ph * r2h; ca = SPLIT * ph; a1 = ca - (ca - ph); a2 = ph - a1; cb = SPLIT * r2h; b1 = cb - (cb - r2h); b2 = r2h - b1
    e = ((a1 * b1 - p) + a1 * b2 + a2 * b1) + a2 * b2 + ph * r2t + pt * r2h
    ph = p + e; pt = e - (ph - p)
    s = ph + _SDD1H; v = s - ph; e = (ph - (s - v)) + (_SDD1H - v) + pt + _SDD1T
    ph = s + e; pt = e - (ph - s)
    p = ph * r2h; ca = SPLIT * ph; a1 = ca - (ca - ph); a2 = ph - a1; cb = SPLIT * r2h; b1 = cb - (cb - r2h); b2 = r2h - b1
    e = ((a1 * b1 - p) + a1 * b2 + a2 * b1) + a2 * b2 + ph * r2t + pt * r2h
    ph = p + e; pt = e - (ph - p)
    s = ph + _SDD0H; v = s - ph; e = (ph - (s - v)) + (_SDD0H - v) + pt + _SDD0T
    ph = s + e; pt = e - (ph - s)
    p = rh * ph; ca = SPLIT * rh; a1 = ca - (ca - rh); a2 = rh - a1; cb = SPLIT * ph; b1 = cb - (cb - ph); b2 = ph - b1
    e = ((a1 * b1 - p) + a1 * b2 + a2 * b1) + a2 * b2 + rh * pt + rt * ph
    sh = p + e; st = e - (sh - p)
    ch, ct = _CDD11H, _CDD11T
    p = ch * r2h; ca = SPLIT * ch; a1 = ca - (ca - ch); a2 = ch - a1; cb = SPLIT * r2h; b1 = cb - (cb - r2h); b2 = r2h - b1
    e = ((a1 * b1 - p) + a1 * b2 + a2 * b1) + a2 * b2 + ch * r2t + ct * r2h
    ch = p + e; ct = e - (ch - p)
    s = ch + _CDD10H; v = s - ch; e = (ch - (s - v)) + (_CDD10H - v) + ct + _CDD10T
    ch = s + e; ct = e - (ch - s)
    p = ch * r2h; ca = SPLIT * ch; a1 = ca - (ca - ch); a2 = ch - a1; cb = SPLIT * r2h; b1 = cb - (cb - r2h); b2 = r2h - b1
    e = ((a1 * b1 - p) + a1 * b2 + a2 * b1) + a2 * b2 + ch * r2t + ct * r2h
    ch = p + e; ct = e - (ch - p)
    s = ch + _CDD9H; v = s - ch; e = (ch - (s - v)) + (_CDD9H - v) + ct + _CDD9T
    ch = s + e; ct = e - (ch - s)
    p = ch * r2h; ca = SPLIT * ch; a1 = ca - (ca - ch); a2 = ch - a1; cb = SPLIT * r2h; b1 = cb - (cb - r2h); b2 = r2h - b1
    e = ((a1 * b1 - p) + a1 * b2 + a2 * b1) + a2 * b2 + ch * r2t + ct * r2h
    ch = p + e; ct = e - (ch - p)
    s = ch + _CDD8H; v = s - ch; e = (ch - (s - v)) + (_CDD8H - v) + ct + _CDD8T
    ch = s + e; ct = e - (ch - s)
    p = ch * r2h; ca = SPLIT * ch; a1 = ca - (ca - ch); a2 = ch - a1; cb = SPLIT * r2h; b1 = cb - (cb - r2h); b2 = r2h - b1
    e = ((a1 * b1 - p) + a1 * b2 + a2 * b1) + a2 * b2 + ch * r2t + ct * r2h
    ch = p + e; ct = e - (ch - p)
    s = ch + _CDD7H; v = s - ch; e = (ch - (s - v)) + (_CDD7H - v) + ct + _CDD7T
    ch = s + e; ct = e - (ch - s)
    p = ch * r2h; ca = SPLIT * ch; a1 = ca - (ca - ch); a2 = ch - a1; cb = SPLIT * r2h; b1 = cb - (cb - r2h); b2 = r2h - b1
    e = ((a1 * b1 - p) + a1 * b2 + a2 * b1) + a2 * b2 + ch * r2t + ct * r2h
    ch = p + e; ct = e - (ch - p)
    s = ch + _CDD6H; v = s - ch; e = (ch - (s - v)) + (_CDD6H - v) + ct + _CDD6T
    ch = s + e; ct = e - (ch - s)
    p = ch * r2h; ca = SPLIT * ch; a1 = ca - (ca - ch); a2 = ch - a1; cb = SPLIT * r2h; b1 = cb - (cb - r2h); b2 = r2h - b1
    e = ((a1 * b1 - p) + a1 * b2 + a2 * b1) + a2 * b2 + ch * r2t + ct * r2h
    ch = p + e; ct = e - (ch - p)
    s = ch + _CDD5H; v = s - ch; e = (ch - (s - v)) + (_CDD5H - v) + ct + _CDD5T
    ch = s + e; ct = e - (ch - s)
    p = ch * r2h; ca = SPLIT * ch; a1 = ca - (ca - ch); a2 = ch - a1; cb = SPLIT * r2h; b1 = cb - (cb - r2h); b2 = r2h - b1
    e = ((a1 * b1 - p) + a1 * b2 + a2 * b1) + a2 * b2 + ch * r2t + ct * r2h
    ch = p + e; ct = e - (ch - p)
    s = ch + _CDD4H; v = s - ch; e = (ch - (s - v)) + (_CDD4H - v) + ct + _CDD4T
    ch = s + e; ct = e - (ch - s)
    p = ch * r2h; ca = SPLIT * ch; a1 = ca - (ca - ch); a2 = ch - a1; cb = SPLIT * r2h; b1 = cb - (cb - r2h); b2 = r2h - b1
    e = ((a1 * b1 - p) + a1 * b2 + a2 * b1) + a2 * b2 + ch * r2t + ct * r2h
    ch = p + e; ct = e - (ch - p)
    s = ch + _CDD3H; v = s - ch; e = (ch - (s - v)) + (_CDD3H - v) + ct + _CDD3T
    ch = s + e; ct = e - (ch - s)
    p = ch * r2h; ca = SPLIT * ch; a1 = ca - (ca - ch); a2 = ch - a1; cb = SPLIT * r2h; b1 = cb - (cb - r2h); b2 = r2h - b1
    e = ((a1 * b1 - p) + a1 * b2 + a2 * b1) + a2 * b2 + ch * r2t + ct * r2h
    ch = p + e; ct = e - (ch - p)
    s = ch + _CDD2H; v = s - ch; e = (ch - (s - v)) + (_CDD2H - v) + ct + _CDD2T
    ch = s + e; ct = e - (ch - s)
    p = ch * r2h; ca = SPLIT * ch; a1 = ca - (ca - ch); a2 = ch - a1; cb = SPLIT * r2h; b1 = cb - (cb - r2h); b2 = r2h - b1
    e = ((a1 * b1 - p) + a1 * b2 + a2 * b1) + a2 * b2 + ch * r2t + ct * r2h
    ch = p + e; ct = e - (ch - p)
    s = ch + _CDD1H; v = s - ch; e = (ch - (s - v)) + (_CDD1H - v) + ct + _CDD1T
    ch = s + e; ct = e - (ch - s)
    p = ch * r2h; ca = SPLIT * ch; a1 = ca - (ca - ch); a2 = ch - a1; cb = SPLIT * r2h; b1 = cb - (cb - r2h); b2 = r2h - b1
    e = ((a1 * b1 - p) + a1 * b2 + a2 * b1) + a2 * b2 + ch * r2t + ct * r2h
    ch = p + e; ct = e - (ch - p)
    s = ch + _CDD0H; v = s - ch; e = (ch - (s - v)) + (_CDD0H - v) + ct + _CDD0T
    ch = s + e; ct = e - (ch - s)
    es = (er + _SIN_DD_REM) * UP_MUL
    ec = (er + _COS_DD_REM) * UP_MUL
    q = k & 3
    if q == 0:
        return sh, st, ch, ct, es, ec
    if q == 1:
        return ch, ct, -sh, -st, ec, es
    if q == 2:
        return -sh, -st, -ch, -ct, es, ec
    return -ch, -ct, sh, st, ec, es


def _iv_mul_up(xl, xh, yl, yh):
    p1, p2, p3, p4 = xl * yl, xl * yh, xh * yl, xh * yh
    return NA(min(p1, p2, p3, p4), NINF), NA(max(p1, p2, p3, p4), PINF)


def _iv_div_neg_denom(bl, bh, dl, dh):
    q1, q2, q3, q4 = bl / dl, bl / dh, bh / dl, bh / dh
    return NA(min(q1, q2, q3, q4), NINF), NA(max(q1, q2, q3, q4), PINF)


def _quad_eval_hi(a0, au, av, auu, auv, avv, ul, uh, vl, vh):
    if ul <= 0.0 <= uh:
        u2l, u2h = 0.0, NA(max(ul * ul, uh * uh), PINF)
    else:
        p1, p2 = ul * ul, uh * uh
        u2l, u2h = NA(min(p1, p2), NINF), NA(max(p1, p2), PINF)
    if vl <= 0.0 <= vh:
        v2l, v2h = 0.0, NA(max(vl * vl, vh * vh), PINF)
    else:
        p1, p2 = vl * vl, vh * vh
        v2l, v2h = NA(min(p1, p2), NINF), NA(max(p1, p2), PINF)
    uvl, uvh = _iv_mul_up(ul, uh, vl, vh)
    t1 = NA(au * (uh if au >= 0.0 else ul), PINF)
    t2 = NA(av * (vh if av >= 0.0 else vl), PINF)
    t3 = NA(auu * (u2h if auu >= 0.0 else u2l), PINF)
    t4 = NA(auv * (uvh if auv >= 0.0 else uvl), PINF)
    t5 = NA(avv * (v2h if avv >= 0.0 else v2l), PINF)
    return NA(NA(NA(a0 + t1, PINF) + NA(t2 + t3, PINF), PINF) + NA(t4 + t5, PINF), PINF)


def tm2_upper(a0, au, av, auu, auv, avv, ae):
    mag = abs(a0) + abs(au) + abs(av) + abs(auu) + abs(auv) + abs(avv) + 1.0
    pad = (ae + U_SAFE * mag) * UP_MUL
    crude = a0 + abs(au) + abs(av) + (auu if auu > 0.0 else 0.0) + (avv if avv > 0.0 else 0.0) + abs(auv) + pad
    if crude <= 0.0:
        return crude
    best = a0 + au + av + auu + auv + avv
    t = a0 + au - av + auu - auv + avv
    if t > best:
        best = t
    t = a0 - au + av + auu - auv + avv
    if t > best:
        best = t
    t = a0 - au - av + auu + auv + avv
    if t > best:
        best = t
    if avv < 0.0:
        dl, dh = NA(2.0 * avv, NINF), NA(2.0 * avv, PINF)
        if dh < 0.0:
            for us in (1.0, -1.0):
                p_l, p_h = NA(auv * us, NINF), NA(auv * us, PINF)
                bl, bh = NA(NA(-av, NINF) - p_h, NINF), NA(NA(-av, PINF) - p_l, PINF)
                vl, vh = _iv_div_neg_denom(bl, bh, dl, dh)
                if vh > -1.0 and vl < 1.0:
                    val = _quad_eval_hi(a0, au, av, auu, auv, avv, us, us, max(vl, -1.0), min(vh, 1.0))
                    if val > best:
                        best = val
    if auu < 0.0:
        dl, dh = NA(2.0 * auu, NINF), NA(2.0 * auu, PINF)
        if dh < 0.0:
            for vs in (1.0, -1.0):
                p_l, p_h = NA(auv * vs, NINF), NA(auv * vs, PINF)
                bl, bh = NA(NA(-au, NINF) - p_h, NINF), NA(NA(-au, PINF) - p_l, PINF)
                ul, uh = _iv_div_neg_denom(bl, bh, dl, dh)
                if uh > -1.0 and ul < 1.0:
                    val = _quad_eval_hi(a0, au, av, auu, auv, avv, max(ul, -1.0), min(uh, 1.0), vs, vs)
                    if val > best:
                        best = val
    p1, p2 = 4.0 * auu * avv, auv * auv
    det_pad = U_SAFE * (abs(p1) + abs(p2) + ETA)
    det_l, det_h = (p1 - p2) - det_pad, (p1 - p2) + det_pad
    if det_l > 0.0 or det_h < 0.0:
        nu = -2.0 * avv * au + auv * av
        nu_e = U_SAFE * (2.0 * abs(avv * au) + abs(auv * av) + ETA)
        nv = auv * au - 2.0 * auu * av
        nv_e = U_SAFE * (abs(auv * au) + 2.0 * abs(auu * av) + ETA)
        inv_dl, inv_dh = NA(1.0 / det_h, NINF), NA(1.0 / det_l, PINF)
        if inv_dl > inv_dh:
            inv_dl, inv_dh = inv_dh, inv_dl
        ul, uh = _iv_mul_up(nu - nu_e, nu + nu_e, inv_dl, inv_dh)
        vl, vh = _iv_mul_up(nv - nv_e, nv + nv_e, inv_dl, inv_dh)
        if uh > -1.0 and ul < 1.0 and vh > -1.0 and vl < 1.0:
            val = _quad_eval_hi(a0, au, av, auu, auv, avv, max(ul, -1.0), min(uh, 1.0), max(vl, -1.0), min(vh, 1.0))
            if val > best:
                best = val
    else:
        return crude
    return NA(best + pad, PINF)


def _exact_float_iv(frac):
    q = float(frac)
    lo, hi = NA(q, NINF), NA(q, PINF)
    while Fraction(lo) > frac:
        lo = NA(lo, NINF)
    while Fraction(hi) < frac:
        hi = NA(hi, PINF)
    return lo, hi


_ALPHA_FRAC = Fraction(1205, 10000)
ALPHA_LO, ALPHA_HI = _exact_float_iv(_ALPHA_FRAC)
ALPHA_MID = 0.5 * (ALPHA_LO + ALPHA_HI)
ALPHA_ERR = max(NA(ALPHA_HI - ALPHA_MID, PINF), NA(ALPHA_MID - ALPHA_LO, PINF))
ALPHA_DD_H, ALPHA_DD_T, ALPHA_DD_E = _frac_to_dd_iv(_ALPHA_FRAC)


def box_killed_tm2(pt_lo, pt_hi, K_lo, K_hi, K_ref, max_n):
    if not (0.0 < K_lo <= K_hi <= 1.0):
        return False, 0
    Km = 0.5 * (K_lo + K_hi)
    Kr = max(NA(Km - K_lo, PINF), NA(K_hi - Km, PINF))
    ptm = 0.5 * (pt_lo + pt_hi)
    ptr = max(NA(ptm - pt_lo, PINF), NA(pt_hi - ptm, PINF))
    dk = Km - K_ref
    ak_dk = ALPHA_MID * dk
    p_c = ptm + ak_dk
    e_pc = abs(dk) * ALPHA_ERR + U_SAFE * (abs(ptm) + abs(ak_dk) + abs(p_c) + abs(Km) + abs(K_ref))
    ak = ALPHA_MID * Kr
    e_ak = Kr * ALPHA_ERR + U_SAFE * (abs(ak) + Kr)
    th_c = p_c + PI_H
    e_th0 = abs(PI_T) + abs(PI_L) + PI_ERR + e_pc + U_SAFE * (abs(th_c) + abs(p_c) + PI_H)

    a1, b1, a2, b2 = ptr, ak, ptr, ak
    tuu = tuv = tvv = 0.0
    puu = puv = pvv = 0.0
    u0, u1 = 1.0, 0.0
    q0 = q1 = (e_th0 + e_ak) * UP_MUL

    s0, c0, es0, ec0 = sincos_pt(th_c)
    rm = (abs(u0) * q0 + abs(u1) * q1) * UP_MUL
    Lm = (abs(a1) + abs(b1)) * UP_MUL
    dm = (Lm + rm) * UP_MUL
    if not (dm <= 0.35):
        return False, 0
    as0, ac0, hc0 = abs(s0) + es0, abs(c0) + ec0, -0.5 * c0
    cc0, ccu, ccv = Km * c0, -Km * s0 * a1, -Km * s0 * b1 + Kr * c0
    ccuu, ccuv, ccvv = Km * hc0 * a1 * a1, Km * hc0 * 2.0 * a1 * b1 - Kr * s0 * a1, Km * hc0 * b1 * b1 - Kr * s0 * b1
    cce = (Km * (ec0 + es0 * Lm + 0.5 * ec0 * Lm * Lm + as0 * rm + 0.5 * ac0 * rm * (2.0 * Lm + rm) + (dm * dm * dm) / 6.0)
           + Kr * (ec0 + es0 * Lm + as0 * rm + 0.5 * dm * dm)) * UP_MUL + U_SAFE * (abs(cc0) + abs(ccu) + abs(ccv) + abs(ccuu) + abs(ccuv) + abs(ccvv) + 1.0)
    d0 = 2.0 + cc0
    d_err = cce + U_SAFE * (abs(cc0) + 2.0)
    if d0 <= abs(ccu) + abs(ccv) + abs(ccuu) + abs(ccuv) + abs(ccvv) + d_err:
        return (tm2_upper(d0, ccu, ccv, ccuu, ccuv, ccvv, d_err) <= 0.0), 1
    ld, qd = (abs(ccu) + abs(ccv)) * UP_MUL, (abs(ccuu) + abs(ccuv) + abs(ccvv)) * UP_MUL
    delta = (ld + qd + d_err) * UP_MUL
    denom = NA(d0 - delta, NINF)
    if d0 <= 0.0 or delta >= 0.85 * d0 or denom <= 0.0:
        return False, 1
    i0 = 1.0 / d0; i2 = i0 * i0; i3 = i2 * i0
    h0, hu, hv = i0, -i2 * ccu, -i2 * ccv
    huu, huv, hvv = -i2 * ccuu + i3 * ccu * ccu, -i2 * ccuv + 2.0 * i3 * ccu * ccv, -i2 * ccvv + i3 * ccv * ccv
    qde = qd + d_err
    he = (i2 * d_err + i3 * qde * (2.0 * ld + qde) + (delta * delta * delta) * i3 / denom) * UP_MUL + U_SAFE * (i0 + i2 * (ld + qd) + i3 * ld * ld + 1.0)
    g0, gu, gv, guu, guv, gvv, ge = h0, hu, hv, huu, huv, hvv, he
    s_0, s_u, s_v, s_uu, s_uv, s_vv, s_e = h0, hu, hv, huu, huv, hvv, he
    sc0 = 2.0 - Km - 2.0 * s_0
    if sc0 <= 2.0 * (abs(s_u) + abs(s_v) + abs(s_uu) + abs(s_uv) + abs(s_vv) + s_e) + Kr + 1e-12:
        sc_pad = 2.0 * s_e + U_SAFE * (abs(Km) + 2.0 * abs(s_0) + abs(Kr) + 2.0 * abs(s_v) + 4.0)
        if tm2_upper(sc0, -2.0 * s_u, -Kr - 2.0 * s_v, -2.0 * s_uu, -2.0 * s_uv, -2.0 * s_vv, sc_pad) <= 0.0:
            return True, 1

    Qm = 0.0
    for n in range(2, max_n + 1):
        dm = (Lm + Qm + rm) * UP_MUL
        if not (dm <= 0.35):
            return False, n - 1
        k0, hs0 = Km * c0, -0.5 * s0
        quu = k0 * tuu + Km * hs0 * a1 * a1
        quv = k0 * tuv + Km * hs0 * (2.0 * a1 * b1) + Kr * c0 * a1
        qvv = k0 * tvv + Km * hs0 * b1 * b1 + Kr * c0 * b1
        qr = Qm + rm
        e = (Km * (es0 + ec0 * (Lm + Qm) + 0.5 * es0 * Lm * Lm + 0.5 * as0 * qr * (2.0 * Lm + qr) + (dm * dm * dm) / 6.0)
             + Kr * (es0 + ec0 * Lm + ac0 * qr + 0.5 * dm * dm) + Km * ec0 * rm) * UP_MUL
        p_c_new = p_c + Km * s0
        th_raw = th_c + p_c_new
        m = round(th_raw / TWOPI_H)
        th_t1 = th_raw - m * TWOPI_H
        th_c_new = th_t1 - m * TWOPI_T
        e += abs(m) * TWOPI_DD_ERR + 2.0 * U_SAFE * (
            abs(th_raw) + abs(th_t1) + abs(m * TWOPI_H) + abs(th_c_new)
            + abs(p_c_new) + abs(p_c) + Lm + Qm + abs(a2) + abs(b2)
            + abs(puu) + abs(puv) + abs(pvv) + abs(quu) + abs(quv) + abs(qvv) + 1.0
        )
        p_c, th_c = p_c_new, th_c_new
        na1, nb1 = a1 + a2 + k0 * a1, b1 + b2 + k0 * b1 + Kr * s0
        na2, nb2 = a2 + k0 * a1, b2 + k0 * b1 + Kr * s0
        npuu, npuv, npvv = puu + quu, puv + quv, pvv + qvv
        ntuu, ntuv, ntvv = tuu + npuu, tuv + npuv, tvv + npvv
        a00, a10, a01, a11 = (1.0 + k0) * u0 + u1, k0 * u0 + u1, -(1.0 + k0) * u1 + u0, -k0 * u1 + u0
        n0_app = math.hypot(a00, a10)
        if not (n0_app > 0.0 and math.isfinite(n0_app)):
            return False, n
        nu0, nu1 = a00 / n0_app, a10 / n0_app
        det_q = NA(NA(nu0 * nu0, NINF) + NA(nu1 * nu1, NINF), NINF)
        if not (0.5 <= det_q <= 2.0):
            return False, n
        inv_det_q = NA(1.0 / det_q, PINF)
        b00 = (abs(nu0 * a00 + nu1 * a10) * inv_det_q) * UP_MUL
        b01 = (abs(nu0 * a01 + nu1 * a11) * inv_det_q) * UP_MUL
        b10 = (abs(-nu1 * a00 + nu0 * a10) * inv_det_q) * UP_MUL
        b11 = (abs(-nu1 * a01 + nu0 * a11) * inv_det_q) * UP_MUL
        eu, ev = (abs(nu0 + nu1) * inv_det_q * e) * UP_MUL, (abs(-nu1 + nu0) * inv_det_q * e) * UP_MUL
        qsum = (q0 + q1) * inv_det_q * U_SAFE * 8.0
        nq0, nq1 = (b00 * q0 + b01 * q1 + eu + qsum) * UP_MUL, (b10 * q0 + b11 * q1 + ev + qsum) * UP_MUL
        a1, b1, a2, b2 = na1, nb1, na2, nb2
        tuu, tuv, tvv, puu, puv, pvv = ntuu, ntuv, ntvv, npuu, npuv, npvv
        u0, u1, q0, q1 = nu0, nu1, nq0, nq1
        rm = (abs(u0) * q0 + abs(u1) * q1) * UP_MUL
        Lm = (abs(a1) + abs(b1)) * UP_MUL
        Qm = (abs(tuu) + abs(tuv) + abs(tvv)) * UP_MUL
        dm = (Lm + Qm + rm) * UP_MUL
        if not (dm <= 0.35 and abs(p_c) < 1e12 and abs(a2) < 1e12 and abs(s_0) < 1e12):
            return False, n
        s0, c0, es0, ec0 = sincos_pt(th_c)
        as0, ac0, hc0 = abs(s0) + es0, abs(c0) + ec0, -0.5 * c0
        cc0, ccu, ccv = Km * c0, -Km * s0 * a1, -Km * s0 * b1 + Kr * c0
        ccuu = Km * (-s0 * tuu + hc0 * a1 * a1)
        ccuv = Km * (-s0 * tuv + hc0 * 2.0 * a1 * b1) - Kr * s0 * a1
        ccvv = Km * (-s0 * tvv + hc0 * b1 * b1) - Kr * s0 * b1
        qr = Qm + rm
        cce = (Km * (ec0 + es0 * (Lm + Qm) + 0.5 * ec0 * Lm * Lm + as0 * rm + 0.5 * ac0 * qr * (2.0 * Lm + qr) + (dm * dm * dm) / 6.0)
               + Kr * (ec0 + es0 * Lm + as0 * qr + 0.5 * dm * dm)) * UP_MUL + U_SAFE * (abs(cc0) + abs(ccu) + abs(ccv) + abs(ccuu) + abs(ccuv) + abs(ccvv) + 1.0)
        d0 = 2.0 + cc0 - h0
        du, dv, duu, duv, dvv = ccu - hu, ccv - hv, ccuu - huu, ccuv - huv, ccvv - hvv
        d_in = abs(cc0) + abs(h0) + abs(ccu) + abs(hu) + abs(ccv) + abs(hv) + abs(ccuu) + abs(huu) + abs(ccuv) + abs(huv) + abs(ccvv) + abs(hvv) + 2.0
        d_err = cce + he + U_SAFE * d_in
        ld, qd = (abs(du) + abs(dv)) * UP_MUL, (abs(duu) + abs(duv) + abs(dvv)) * UP_MUL
        delta = (ld + qd + d_err) * UP_MUL
        if d0 <= delta:
            return (tm2_upper(d0, du, dv, duu, duv, dvv, d_err) <= 0.0), n
        denom = NA(d0 - delta, NINF)
        if delta >= 0.85 * d0 or denom <= 0.0:
            return False, n
        i0 = 1.0 / d0; i2 = i0 * i0; i3 = i2 * i0
        h0, hu, hv = i0, -i2 * du, -i2 * dv
        huu, huv, hvv = -i2 * duu + i3 * du * du, -i2 * duv + 2.0 * i3 * du * dv, -i2 * dvv + i3 * dv * dv
        qde = qd + d_err
        he = (i2 * d_err + i3 * qde * (2.0 * ld + qde) + (delta * delta * delta) * i3 / denom) * UP_MUL + U_SAFE * (i0 + i2 * (ld + qd) + i3 * ld * ld + 1.0)
        ng0, ngu, ngv = g0 * h0, g0 * hu + h0 * gu, g0 * hv + h0 * gv
        nguu, nguv, ngvv = g0 * huu + h0 * guu + gu * hu, g0 * huv + h0 * guv + gu * hv + gv * hu, g0 * hvv + h0 * gvv + gv * hv
        lg, qg = (abs(gu) + abs(gv)) * UP_MUL, (abs(guu) + abs(guv) + abs(gvv)) * UP_MUL
        lh, qh = (abs(hu) + abs(hv)) * UP_MUL, (abs(huu) + abs(huv) + abs(hvv)) * UP_MUL
        mg, mh = abs(g0) + lg + qg, abs(h0) + lh + qh
        nge = (lg * qh + qg * lh + qg * qh + mg * he + mh * ge + ge * he) * UP_MUL + U_SAFE * (mg * mh + 1.0)
        io, iu, iv = g0 * ng0, g0 * ngu + ng0 * gu, g0 * ngv + ng0 * gv
        iuu, iuv, ivv = g0 * nguu + ng0 * guu + gu * ngu, g0 * nguv + ng0 * guv + gu * ngv + gv * ngu, g0 * ngvv + ng0 * gvv + gv * ngv
        lng, qng = (abs(ngu) + abs(ngv)) * UP_MUL, (abs(nguu) + abs(nguv) + abs(ngvv)) * UP_MUL
        mng = abs(ng0) + lng + qng
        ie = (lg * qng + qg * lng + qg * qng + mg * nge + mng * ge + ge * nge) * UP_MUL + U_SAFE * (mg * mng + 1.0)
        s_in = abs(s_0) + abs(io) + abs(s_u) + abs(iu) + abs(s_v) + abs(iv) + abs(s_uu) + abs(iuu) + abs(s_uv) + abs(iuv) + abs(s_vv) + abs(ivv) + 1.0
        s_0 += io; s_u += iu; s_v += iv; s_uu += iuu; s_uv += iuv; s_vv += ivv
        s_e += ie + U_SAFE * s_in
        g0, gu, gv, guu, guv, gvv, ge = ng0, ngu, ngv, nguu, nguv, ngvv, nge
        if not (math.isfinite(s_e) and math.isfinite(ge) and abs(g0) < 1e12 and abs(s_0) < 1e12):
            return False, n
        sc0 = 2.0 - Km - 2.0 * s_0
        if sc0 <= 2.0 * (abs(s_u) + abs(s_v) + abs(s_uu) + abs(s_uv) + abs(s_vv) + s_e) + Kr + 1e-12:
            sc_pad = 2.0 * s_e + U_SAFE * (abs(Km) + 2.0 * abs(s_0) + abs(Kr) + 2.0 * abs(s_v) + 4.0)
            if tm2_upper(sc0, -2.0 * s_u, -Kr - 2.0 * s_v, -2.0 * s_uu, -2.0 * s_uv, -2.0 * s_vv, sc_pad) <= 0.0:
                return True, n
    return False, max_n


# ---------------------------------------------------------------------------
# Unrolled TM4 (15 terms) + double-double center orbit (fast + exact)
# ---------------------------------------------------------------------------
_TM4_BASIS = ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3),
              (4, 0), (3, 1), (2, 2), (1, 3), (0, 4))


def _tm4_pow_iv(xl, xh, d):
    if d == 0:
        return 1.0, 1.0
    if d == 1:
        return xl, xh
    if d == 2:
        if xl <= 0.0 <= xh:
            return 0.0, NA(max(xl * xl, xh * xh), PINF)
        p1, p2 = xl * xl, xh * xh
        return NA(min(p1, p2), NINF), NA(max(p1, p2), PINF)
    if d == 3:
        if xl >= 0.0:
            p1, p2 = NA(xl * xl, NINF), NA(xh * xh, PINF)
            return NA(p1 * xl, NINF), NA(p2 * xh, PINF)
        if xh <= 0.0:
            return NA(NA(xl * xl, PINF) * xl, NINF), (0.0 if xh == 0.0 else NA(NA(xh * xh, NINF) * xh, PINF))
        return NA(NA(xl * xl, PINF) * xl, NINF), NA(NA(xh * xh, PINF) * xh, PINF)
    l2, h2 = _tm4_pow_iv(xl, xh, 2)
    return NA(l2 * l2, NINF), NA(h2 * h2, PINF)


def _tm4_eval_hi(c0h, c0l, cs, rem, ul, uh, vl, vh):
    up = [_tm4_pow_iv(ul, uh, d) for d in range(5)]
    vp = [_tm4_pow_iv(vl, vh, d) for d in range(5)]
    hi = NA(NA(NA(c0h, PINF) + NA(c0l, PINF), PINF) + NA(rem, PINF), PINF)
    for k in range(1, 15):
        ck = cs[k - 1]
        if ck == 0.0:
            continue
        i, j = _TM4_BASIS[k]
        ml, mh = _iv_mul_up(up[i][0], up[i][1], vp[j][0], vp[j][1])
        hi = NA(hi + NA(ck * (mh if ck >= 0.0 else ml), PINF), PINF)
    return hi


def _tm4_neg_rec(c0h, c0l, cs, rem, ul=-1.0, uh=1.0, vl=-1.0, vh=1.0, depth=0):
    if _tm4_eval_hi(c0h, c0l, cs, rem, ul, uh, vl, vh) <= 0.0:
        return True
    um, vm = 0.5 * (ul + uh), 0.5 * (vl + vh)
    val = c0h + c0l
    mag = abs(c0h) + abs(c0l) + 1.0
    for k in range(1, 15):
        ck = cs[k - 1]
        if ck == 0.0:
            continue
        i, j = _TM4_BASIS[k]
        t = ck * (um ** i) * (vm ** j)
        val += t
        mag += abs(t)
    if val - rem - U_SAFE * mag > 0.0 or depth >= 6:
        return False
    if uh - ul >= vh - vl:
        return (_tm4_neg_rec(c0h, c0l, cs, rem, ul, um, vl, vh, depth + 1)
                and _tm4_neg_rec(c0h, c0l, cs, rem, um, uh, vl, vh, depth + 1))
    return (_tm4_neg_rec(c0h, c0l, cs, rem, ul, uh, vl, vm, depth + 1)
            and _tm4_neg_rec(c0h, c0l, cs, rem, ul, uh, vm, vh, depth + 1))


def box_killed_tm4(pt_lo, pt_hi, K_lo, K_hi, K_ref, max_n):
    if not (0.0 < K_lo <= K_hi <= 1.0):
        return False, 0
    _abs = abs
    _na = NA
    _hypot = math.hypot
    _isfinite = math.isfinite
    _dd_sc = dd_sincos
    _up = UP_MUL
    _g12 = GAM12
    _udd = U_DD
    _eta = ETA
    _sp = SPLIT

    Km = 0.5 * (K_lo + K_hi)
    Kr = max(_na(Km - K_lo, PINF), _na(K_hi - Km, PINF))
    ptm = 0.5 * (pt_lo + pt_hi)
    ptr = max(_na(ptm - pt_lo, PINF), _na(pt_hi - ptm, PINF))

    dkh, dkt = _dd_add(Km, 0.0, -K_ref, 0.0)
    akh, akt = _dd_mul(ALPHA_DD_H, ALPHA_DD_T, dkh, dkt)
    p0h, p0l = _dd_add(ptm, 0.0, akh, akt)
    e_pc = ((_abs(dkh) + _abs(dkt)) * ALPHA_DD_E + _udd * (_abs(ptm) + _abs(akh) + _abs(p0h) + 1.0)) * _up
    ak = ALPHA_MID * Kr
    e_ak = (Kr * ALPHA_ERR + U_SAFE * (_abs(ak) + Kr)) * _up
    x0h, x0l = _dd_add(p0h, p0l, PI_H, PI_T)
    x0h, x0l = _dd_add(x0h, x0l, PI_L, 0.0)
    e_th0 = (PI_ERR + e_pc + _udd * (_abs(x0h) + _abs(p0h) + PI_H + 1.0)) * _up

    x1 = p1 = ptr
    x2 = p2 = ak
    x3 = x4 = x5 = x6 = x7 = x8 = x9 = x10 = x11 = x12 = x13 = x14 = 0.0
    p3 = p4 = p5 = p6 = p7 = p8 = p9 = p10 = p11 = p12 = p13 = p14 = 0.0
    u0, u1 = 1.0, 0.0
    q0 = q1 = (e_th0 + e_ak) * _up

    for n in range(1, max_n + 1):
        rm = ((u0 if u0 >= 0.0 else -u0) * q0 + (u1 if u1 >= 0.0 else -u1) * q1) * _up
        L1 = (x1 if x1 >= 0.0 else -x1) + (x2 if x2 >= 0.0 else -x2)
        L2 = (x3 if x3 >= 0.0 else -x3) + (x4 if x4 >= 0.0 else -x4) + (x5 if x5 >= 0.0 else -x5)
        L3 = (x6 if x6 >= 0.0 else -x6) + (x7 if x7 >= 0.0 else -x7) + (x8 if x8 >= 0.0 else -x8) + (x9 if x9 >= 0.0 else -x9)
        L4 = (x10 if x10 >= 0.0 else -x10) + (x11 if x11 >= 0.0 else -x11) + (x12 if x12 >= 0.0 else -x12) + (x13 if x13 >= 0.0 else -x13) + (x14 if x14 >= 0.0 else -x14)
        L = (L1 + L2 + L3 + L4) * _up
        if not (L + rm <= 0.35 and -1e12 < p0h < 1e12):
            return False, n - 1

        s0h, s0l, c0h, c0l, es0, ec0 = _dd_sc(x0h, x0l)
        k0 = Km * c0h
        if not (-10.0 < x0h < 10.0 and es0 < 1e-10 and ec0 < 1e-10):
            return False, n

        q3 = x1*x1
        q4 = 2.0*x1*x2
        q5 = x2*x2
        q6 = 2.0*x1*x3
        q7 = 2.0*x1*x4 + 2.0*x2*x3
        q8 = 2.0*x1*x5 + 2.0*x2*x4
        q9 = 2.0*x2*x5
        q10 = 2.0*x1*x6 + x3*x3
        q11 = 2.0*x1*x7 + 2.0*x2*x6 + 2.0*x3*x4
        q12 = 2.0*x1*x8 + 2.0*x2*x7 + 2.0*x3*x5 + x4*x4
        q13 = 2.0*x1*x9 + 2.0*x2*x8 + 2.0*x4*x5
        q14 = 2.0*x2*x9 + x5*x5
        t6 = q3*x1
        t7 = q3*x2 + q4*x1
        t8 = q4*x2 + q5*x1
        t9 = q5*x2
        t10 = q3*x3 + q6*x1
        t11 = q3*x4 + q4*x3 + q6*x2 + q7*x1
        t12 = q3*x5 + q4*x4 + q5*x3 + q7*x2 + q8*x1
        t13 = q4*x5 + q5*x4 + q8*x2 + q9*x1
        t14 = q5*x5 + q9*x2
        w10 = t6*x1
        w11 = t6*x2 + t7*x1
        w12 = t7*x2 + t8*x1
        w13 = t8*x2 + t9*x1
        w14 = t9*x2
        tr2 = (L1 * L4 + L2 * (L3 + L4) + L3 * (L2 + L3 + L4) + L4 * L) * _up
        L2q = (L * L) * _up
        Q2 = (_abs(q3) + _abs(q4) + _abs(q5)) * _up
        Q3 = (_abs(q6) + _abs(q7) + _abs(q8) + _abs(q9)) * _up
        Q4 = (_abs(q10) + _abs(q11) + _abs(q12) + _abs(q13) + _abs(q14)) * _up
        T3 = (_abs(t6) + _abs(t7) + _abs(t8) + _abs(t9)) * _up
        T4 = (_abs(t10) + _abs(t11) + _abs(t12) + _abs(t13) + _abs(t14)) * _up
        tr3 = (Q2 * (L3 + L4) + Q3 * (L2 + L3 + L4) + Q4 * L + tr2 * L) * _up
        tr4 = (T3 * (L2 + L3 + L4) + T4 * L + tr3 * L) * _up
        er_q = _g12 * L2q + 64.0 * _eta
        er_t = _g12 * ((Q2 + Q3 + Q4) * L) + 64.0 * _eta
        er_w = _g12 * ((T3 + T4) * L) + 32.0 * _eta
        sc_tail = (0.5 * (tr2 + er_q) + (tr3 + er_t) * (1.0 / 6.0) + (tr4 + er_w) * (1.0 / 24.0) + (L2q * L2q * L) * (1.0 / 120.0)) * _up

        hs0, hc0 = -0.5 * s0h, -0.5 * c0h
        ts0, tc0 = (-1.0 / 6.0) * c0h, (1.0 / 6.0) * s0h
        fs0, fc0 = (1.0 / 24.0) * s0h, (1.0 / 24.0) * c0h
        s1 = c0h * x1; s2 = c0h * x2
        s3 = c0h * x3 + hs0 * q3; s4 = c0h * x4 + hs0 * q4; s5 = c0h * x5 + hs0 * q5
        s6 = c0h * x6 + hs0 * q6 + ts0 * t6; s7 = c0h * x7 + hs0 * q7 + ts0 * t7
        s8 = c0h * x8 + hs0 * q8 + ts0 * t8; s9 = c0h * x9 + hs0 * q9 + ts0 * t9
        s10 = c0h * x10 + hs0 * q10 + ts0 * t10 + fs0 * w10
        s11 = c0h * x11 + hs0 * q11 + ts0 * t11 + fs0 * w11
        s12 = c0h * x12 + hs0 * q12 + ts0 * t12 + fs0 * w12
        s13 = c0h * x13 + hs0 * q13 + ts0 * t13 + fs0 * w13
        s14 = c0h * x14 + hs0 * q14 + ts0 * t14 + fs0 * w14
        ms0 = -s0h
        c1 = ms0 * x1; c2 = ms0 * x2
        c3 = ms0 * x3 + hc0 * q3; c4 = ms0 * x4 + hc0 * q4; c5 = ms0 * x5 + hc0 * q5
        c6 = ms0 * x6 + hc0 * q6 + tc0 * t6; c7 = ms0 * x7 + hc0 * q7 + tc0 * t7
        c8 = ms0 * x8 + hc0 * q8 + tc0 * t8; c9 = ms0 * x9 + hc0 * q9 + tc0 * t9
        c10 = ms0 * x10 + hc0 * q10 + tc0 * t10 + fc0 * w10
        c11 = ms0 * x11 + hc0 * q11 + tc0 * t11 + fc0 * w11
        c12 = ms0 * x12 + hc0 * q12 + tc0 * t12 + fc0 * w12
        c13 = ms0 * x13 + hc0 * q13 + tc0 * t13 + fc0 * w13
        c14 = ms0 * x14 + hc0 * q14 + tc0 * t14 + fc0 * w14

        e_base0 = es0 if es0 >= ec0 else ec0
        as0l = s0l if s0l >= 0.0 else -s0l
        ac0l = c0l if c0l >= 0.0 else -c0l
        e_tail = as0l if as0l >= ac0l else ac0l
        Pmag = L + 0.5 * (Q2 + Q3 + Q4) + (T3 + T4) * (1.0 / 6.0) + (_abs(w10) + _abs(w11) + _abs(w12) + _abs(w13) + _abs(w14)) * (1.0 / 24.0)
        sc_err = (sc_tail + e_base0 + (e_base0 + e_tail) * Pmag + _g12 * Pmag + 128.0 * _eta) * _up

        # Inline cc = Km * (c0h, c0l)
        _p = Km * c0h; _ca = _sp * Km; _a1 = _ca - (_ca - Km); _a2 = Km - _a1
        _cb = _sp * c0h; _b1 = _cb - (_cb - c0h); _b2 = c0h - _b1
        _e = ((_a1 * _b1 - _p) + _a1 * _b2 + _a2 * _b1) + _a2 * _b2 + Km * c0l
        cc0h = _p + _e; cc0l = _e - (cc0h - _p)
        cc1 = Km * c1; cc2 = Km * c2 + Kr * c0h; cc3 = Km * c3; cc4 = Km * c4 + Kr * c1; cc5 = Km * c5 + Kr * c2
        cc6 = Km * c6; cc7 = Km * c7 + Kr * c3; cc8 = Km * c8 + Kr * c4; cc9 = Km * c9 + Kr * c5
        cc10 = Km * c10; cc11 = Km * c11 + Kr * c6; cc12 = Km * c12 + Kr * c7; cc13 = Km * c13 + Kr * c8; cc14 = Km * c14 + Kr * c9
        c_d4 = _abs(c10) + _abs(c11) + _abs(c12) + _abs(c13) + _abs(c14)
        c_p = _abs(c1) + _abs(c2) + _abs(c3) + _abs(c4) + _abs(c5) + _abs(c6) + _abs(c7) + _abs(c8) + _abs(c9) + c_d4
        s_d4 = _abs(s10) + _abs(s11) + _abs(s12) + _abs(s13) + _abs(s14)
        s_p = _abs(s1) + _abs(s2) + _abs(s3) + _abs(s4) + _abs(s5) + _abs(s6) + _abs(s7) + _abs(s8) + _abs(s9) + s_d4
        # Sharp Taylor bound: |sin(x0+P) - s0| <= s_p + sc_err (exact!)
        dc_rm = (_abs(s0h) + as0l + es0 + s_p + sc_err) * rm + 0.5 * rm * rm
        cc_r = ((Km + Kr) * (sc_err + dc_rm) + Kr * (c_d4 + ac0l) + _udd * (Km + 1.0)
                + _g12 * (Km * c_p + Kr * (_abs(c0h) + c_p)) + 64.0 * _eta) * _up

        if n == 1:
            _s = 2.0 + cc0h; _v = _s - 2.0; _e = (2.0 - (_s - _v)) + (cc0h - _v) + cc0l
            d0h = _s + _e; d0l = _e - (d0h - _s)
            d1, d2, d3, d4, d5, d6, d7 = cc1, cc2, cc3, cc4, cc5, cc6, cc7
            d8, d9, d10, d11, d12, d13, d14 = cc8, cc9, cc10, cc11, cc12, cc13, cc14
            d_r = (cc_r + _udd * 4.0) * _up
        else:
            _s = 2.0 + cc0h; _v = _s - 2.0; _e = (2.0 - (_s - _v)) + (cc0h - _v) + cc0l
            d0h = _s + _e; d0l = _e - (d0h - _s)
            _s = d0h - h0h; _v = _s - d0h; _e = (d0h - (_s - _v)) - (h0h + _v) + d0l - h0l
            d0h = _s + _e; d0l = _e - (d0h - _s)
            d1 = cc1 - h1; d2 = cc2 - h2; d3 = cc3 - h3; d4 = cc4 - h4; d5 = cc5 - h5
            d6 = cc6 - h6; d7 = cc7 - h7; d8 = cc8 - h8; d9 = cc9 - h9
            d10 = cc10 - h10; d11 = cc11 - h11; d12 = cc12 - h12; d13 = cc13 - h13; d14 = cc14 - h14
            dh_mag = (_abs(cc1) + _abs(h1) + _abs(cc2) + _abs(h2) + _abs(cc3) + _abs(h3) + _abs(cc4) + _abs(h4)
                      + _abs(cc5) + _abs(h5) + _abs(cc6) + _abs(h6) + _abs(cc7) + _abs(h7) + _abs(cc8) + _abs(h8)
                      + _abs(cc9) + _abs(h9) + _abs(cc10) + _abs(h10) + _abs(cc11) + _abs(h11)
                      + _abs(cc12) + _abs(h12) + _abs(cc13) + _abs(h13) + _abs(cc14) + _abs(h14))
            d_r = (cc_r + h_r + _udd * (4.0 + _abs(cc0h) + _abs(h0h)) + _g12 * dh_mag + 32.0 * _eta) * _up

        dL1 = _abs(d1) + _abs(d2)
        dL2 = _abs(d3) + _abs(d4) + _abs(d5)
        dL3 = _abs(d6) + _abs(d7) + _abs(d8) + _abs(d9)
        dL4 = _abs(d10) + _abs(d11) + _abs(d12) + _abs(d13) + _abs(d14)
        dL = (dL1 + dL2 + dL3 + dL4) * _up
        delta = (dL + d_r) * _up
        d0_lo = _na(_na(d0h, NINF) + _na(d0l, NINF), NINF)
        if d0_lo <= delta:
            return _tm4_neg_rec(d0h, d0l, (d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13, d14), d_r), n
        denom = _na(d0_lo - delta, NINF)
        if delta >= 0.85 * d0_lo or denom <= 0.0:
            return False, n

        # Inline dd_inv(d0h, d0l)
        _q1 = 1.0 / d0h; _p = _q1 * d0h
        _ca = _sp * _q1; _a1 = _ca - (_ca - _q1); _a2 = _q1 - _a1
        _cb = _sp * d0h; _b1 = _cb - (_cb - d0h); _b2 = d0h - _b1
        _e = ((_a1 * _b1 - _p) + _a1 * _b2 + _a2 * _b1) + _a2 * _b2 + _q1 * d0l
        _rh = 1.0 - _p; _rv = _rh - 1.0; _re = ((1.0 - (_rh - _rv)) - (_p + _rv)) - _e
        _q2 = (_rh + _re) / d0h; i0h = _q1 + _q2; i0l = _q2 - (i0h - _q1)
        i0_hi = _na(_na(_abs(i0h), PINF) + _na(_abs(i0l), PINF), PINF)
        z1 = i0h * d1; z2 = i0h * d2; z3 = i0h * d3; z4 = i0h * d4; z5 = i0h * d5
        z6 = i0h * d6; z7 = i0h * d7; z8 = i0h * d8; z9 = i0h * d9
        z10 = i0h * d10; z11 = i0h * d11; z12 = i0h * d12; z13 = i0h * d13; z14 = i0h * d14
        zL1 = _abs(z1) + _abs(z2); zL2 = _abs(z3) + _abs(z4) + _abs(z5)
        zL3 = _abs(z6) + _abs(z7) + _abs(z8) + _abs(z9)
        zL4 = _abs(z10) + _abs(z11) + _abs(z12) + _abs(z13) + _abs(z14)
        zL = (zL1 + zL2 + zL3 + zL4) * _up
        q3 = z1*z1
        q4 = 2.0*z1*z2
        q5 = z2*z2
        q6 = 2.0*z1*z3
        q7 = 2.0*z1*z4 + 2.0*z2*z3
        q8 = 2.0*z1*z5 + 2.0*z2*z4
        q9 = 2.0*z2*z5
        q10 = 2.0*z1*z6 + z3*z3
        q11 = 2.0*z1*z7 + 2.0*z2*z6 + 2.0*z3*z4
        q12 = 2.0*z1*z8 + 2.0*z2*z7 + 2.0*z3*z5 + z4*z4
        q13 = 2.0*z1*z9 + 2.0*z2*z8 + 2.0*z4*z5
        q14 = 2.0*z2*z9 + z5*z5
        t6 = q3*z1
        t7 = q3*z2 + q4*z1
        t8 = q4*z2 + q5*z1
        t9 = q5*z2
        t10 = q3*z3 + q6*z1
        t11 = q3*z4 + q4*z3 + q6*z2 + q7*z1
        t12 = q3*z5 + q4*z4 + q5*z3 + q7*z2 + q8*z1
        t13 = q4*z5 + q5*z4 + q8*z2 + q9*z1
        t14 = q5*z5 + q9*z2
        w10 = t6*z1
        w11 = t6*z2 + t7*z1
        w12 = t7*z2 + t8*z1
        w13 = t8*z2 + t9*z1
        w14 = t9*z2
        ztr2 = (zL1 * zL4 + zL2 * (zL3 + zL4) + zL3 * (zL2 + zL3 + zL4) + zL4 * zL) * _up
        zQ2 = (_abs(q3) + _abs(q4) + _abs(q5)) * _up
        zQ3 = (_abs(q6) + _abs(q7) + _abs(q8) + _abs(q9)) * _up
        zQ4 = (_abs(q10) + _abs(q11) + _abs(q12) + _abs(q13) + _abs(q14)) * _up
        zT3 = (_abs(t6) + _abs(t7) + _abs(t8) + _abs(t9)) * _up
        zT4 = (_abs(t10) + _abs(t11) + _abs(t12) + _abs(t13) + _abs(t14)) * _up
        ztr3 = (zQ2 * (zL3 + zL4) + zQ3 * (zL2 + zL3 + zL4) + zQ4 * zL + ztr2 * zL) * _up
        ztr4 = (zT3 * (zL2 + zL3 + zL4) + zT4 * zL + ztr3 * zL) * _up
        zL2p = (zL * zL) * _up
        zer_q = _g12 * zL2p + 64.0 * _eta
        zer_t = _g12 * ((zQ2 + zQ3 + zQ4) * zL) + 64.0 * _eta
        zer_w = _g12 * ((zT3 + zT4) * zL) + 32.0 * _eta

        h0h, h0l = i0h, i0l
        mi0 = -i0h
        h1 = mi0 * z1; h2 = mi0 * z2
        h3 = i0h * (q3 - z3); h4 = i0h * (q4 - z4); h5 = i0h * (q5 - z5)
        h6 = i0h * (q6 - z6 - t6); h7 = i0h * (q7 - z7 - t7); h8 = i0h * (q8 - z8 - t8); h9 = i0h * (q9 - z9 - t9)
        h10 = i0h * (q10 - z10 - t10 + w10); h11 = i0h * (q11 - z11 - t11 + w11)
        h12 = i0h * (q12 - z12 - t12 + w12); h13 = i0h * (q13 - z13 - t13 + w13); h14 = i0h * (q14 - z14 - t14 + w14)

        dz = _na(dL / d0_lo, PINF)
        one_m_dz = _na(1.0 - dz, NINF)
        if not (one_m_dz > 0.0 and dz < 0.85):
            return False, n
        dz2 = dz * dz
        geom = i0_hi * ((dz2 * dz2 * dz) * _up) / one_m_dz
        rem_d = (d_r / (denom * denom)) * _up
        z_in_err = ((_abs(i0l) + _udd * i0_hi) * dL + _g12 * i0_hi * dL) * _up
        hmag = zL + (zQ2 + zQ3 + zQ4) + (zT3 + zT4) + (_abs(w10) + _abs(w11) + _abs(w12) + _abs(w13) + _abs(w14))
        h_r = (i0_hi * (ztr2 + zer_q + ztr3 + zer_t + ztr4 + zer_w) + geom + rem_d
               + z_in_err / (one_m_dz * one_m_dz) + _udd * i0_hi + (_abs(i0l) + _g12 * i0_hi) * hmag + 128.0 * _eta) * _up

        if n == 1:
            g0h, g0l = h0h, h0l
            g1, g2, g3, g4, g5, g6, g7 = h1, h2, h3, h4, h5, h6, h7
            g8, g9, g10, g11, g12, g13, g14 = h8, h9, h10, h11, h12, h13, h14
            g_r = h_r
            s0_h, s0_l = h0h, h0l
            sv1, sv2, sv3, sv4, sv5, sv6, sv7 = h1, h2, h3, h4, h5, h6, h7
            sv8, sv9, sv10, sv11, sv12, sv13, sv14 = h8, h9, h10, h11, h12, h13, h14
            s_r = h_r
            s_mode_tm2 = False
            s_mode_tm1 = False
        else:
            # Fast exact-guarded TM1/TM2 updates for g and s once g_0 is small:
            # drops higher-degree terms rigorously into the scalar remainder!
            if s_mode_tm1 or (s_mode_tm2 and n >= 600 and _abs(g0h) < 1e-4):
                if not s_mode_tm1:
                    s_mode_tm1 = True
                    g_r = (g_r + _abs(g3) + _abs(g4) + _abs(g5)) * _up
                    s_r = (s_r + _abs(sv3) + _abs(sv4) + _abs(sv5)) * _up
                    g3 = g4 = g5 = sv3 = sv4 = sv5 = 0.0
                h_hi_r = (h_r + _abs(h3) + _abs(h4) + _abs(h5) + _abs(h6) + _abs(h7) + _abs(h8) + _abs(h9) + _abs(h10) + _abs(h11) + _abs(h12) + _abs(h13) + _abs(h14)) * _up
                ng0h, ng0l = _dd_mul(g0h, g0l, h0h, h0l)
                ng1 = g0h * h1 + g1 * h0h; ng2 = g0h * h2 + g2 * h0h
                gA1 = _abs(g1) + _abs(g2); hB1 = _abs(h1) + _abs(h2)
                ng_r = (gA1 * hB1 + (_abs(g0h) + gA1) * h_hi_r + (_abs(h0h) + hB1) * g_r + g_r * h_hi_r
                        + _abs(g0l) * hB1 + _abs(h0l) * gA1 + _udd * (_abs(g0h * h0h) + _eta)
                        + _g12 * (_abs(g0h) * hB1 + _abs(h0h) * gA1 + gA1 * hB1) + 32.0 * _eta) * _up
                ic0h, ic0l = _dd_mul(g0h, g0l, ng0h, ng0l)
                ic1 = g0h * ng1 + g1 * ng0h; ic2 = g0h * ng2 + g2 * ng0h
                nC1 = _abs(ng1) + _abs(ng2)
                ic_r = (gA1 * nC1 + (_abs(g0h) + gA1) * ng_r + (_abs(ng0h) + nC1) * g_r + g_r * ng_r
                        + _abs(g0l) * nC1 + _abs(ng0l) * gA1 + _udd * (_abs(g0h * ng0h) + _eta)
                        + _g12 * (_abs(g0h) * nC1 + _abs(ng0h) * gA1 + gA1 * nC1) + 32.0 * _eta) * _up
                s_in = _abs(sv1) + _abs(ic1) + _abs(sv2) + _abs(ic2)
                s0_h, s0_l = _dd_add(s0_h, s0_l, ic0h, ic0l)
                sv1 += ic1; sv2 += ic2
                s_r = (s_r + ic_r + _udd * (_abs(s0_h) + _abs(ic0h) + 1.0) + _g12 * s_in + 16.0 * _eta) * _up
                g0h, g0l, g1, g2, g_r = ng0h, ng0l, ng1, ng2, ng_r
            elif s_mode_tm2 or (n >= 200 and _abs(g0h) < 1e-3):
                if not s_mode_tm2:
                    s_mode_tm2 = True
                    g_r = (g_r + _abs(g6) + _abs(g7) + _abs(g8) + _abs(g9) + _abs(g10) + _abs(g11) + _abs(g12) + _abs(g13) + _abs(g14)) * _up
                    s_r = (s_r + _abs(sv6) + _abs(sv7) + _abs(sv8) + _abs(sv9) + _abs(sv10) + _abs(sv11) + _abs(sv12) + _abs(sv13) + _abs(sv14)) * _up
                    g6 = g7 = g8 = g9 = g10 = g11 = g12 = g13 = g14 = 0.0
                    sv6 = sv7 = sv8 = sv9 = sv10 = sv11 = sv12 = sv13 = sv14 = 0.0
                h_hi_r = (h_r + _abs(h6) + _abs(h7) + _abs(h8) + _abs(h9) + _abs(h10) + _abs(h11) + _abs(h12) + _abs(h13) + _abs(h14)) * _up
                ng0h, ng0l = _dd_mul(g0h, g0l, h0h, h0l)
                ng1 = g0h * h1 + g1 * h0h; ng2 = g0h * h2 + g2 * h0h
                ng3 = g0h * h3 + g1 * h1 + g3 * h0h
                ng4 = g0h * h4 + g1 * h2 + g2 * h1 + g4 * h0h
                ng5 = g0h * h5 + g2 * h2 + g5 * h0h
                gA1 = _abs(g1) + _abs(g2); gA2 = _abs(g3) + _abs(g4) + _abs(g5); gp = (gA1 + gA2) * _up
                hB1 = _abs(h1) + _abs(h2); hB2 = _abs(h3) + _abs(h4) + _abs(h5); hp = (hB1 + hB2) * _up
                ng_r = ((gA1 * hB2 + gA2 * hp) + (_abs(g0h) + gp) * h_hi_r + (_abs(h0h) + hp) * g_r + g_r * h_hi_r
                        + _abs(g0l) * hp + _abs(h0l) * gp + _udd * (_abs(g0h * h0h) + _eta)
                        + _g12 * (_abs(g0h) * hp + _abs(h0h) * gp + gp * hp) + 64.0 * _eta) * _up
                ic0h, ic0l = _dd_mul(g0h, g0l, ng0h, ng0l)
                ic1 = g0h * ng1 + g1 * ng0h; ic2 = g0h * ng2 + g2 * ng0h
                ic3 = g0h * ng3 + g1 * ng1 + g3 * ng0h
                ic4 = g0h * ng4 + g1 * ng2 + g2 * ng1 + g4 * ng0h
                ic5 = g0h * ng5 + g2 * ng2 + g5 * ng0h
                nC1 = _abs(ng1) + _abs(ng2); nC2 = _abs(ng3) + _abs(ng4) + _abs(ng5); np_m = (nC1 + nC2) * _up
                ic_r = ((gA1 * nC2 + gA2 * np_m) + (_abs(g0h) + gp) * ng_r + (_abs(ng0h) + np_m) * g_r + g_r * ng_r
                        + _abs(g0l) * np_m + _abs(ng0l) * gp + _udd * (_abs(g0h * ng0h) + _eta)
                        + _g12 * (_abs(g0h) * np_m + _abs(ng0h) * gp + gp * np_m) + 64.0 * _eta) * _up
                s_in = _abs(sv1) + _abs(ic1) + _abs(sv2) + _abs(ic2) + _abs(sv3) + _abs(ic3) + _abs(sv4) + _abs(ic4) + _abs(sv5) + _abs(ic5)
                s0_h, s0_l = _dd_add(s0_h, s0_l, ic0h, ic0l)
                sv1 += ic1; sv2 += ic2; sv3 += ic3; sv4 += ic4; sv5 += ic5
                s_r = (s_r + ic_r + _udd * (_abs(s0_h) + _abs(ic0h) + 1.0) + _g12 * s_in + 16.0 * _eta) * _up
                g0h, g0l, g1, g2, g3, g4, g5, g_r = ng0h, ng0l, ng1, ng2, ng3, ng4, ng5, ng_r
            else:
                ng0h, ng0l = _dd_mul(g0h, g0l, h0h, h0l)
                ng1 = g0h*h1 + g1*h0h
                ng2 = g0h*h2 + g2*h0h
                ng3 = g0h*h3 + g1*h1 + g3*h0h
                ng4 = g0h*h4 + g1*h2 + g2*h1 + g4*h0h
                ng5 = g0h*h5 + g2*h2 + g5*h0h
                ng6 = g0h*h6 + g1*h3 + g3*h1 + g6*h0h
                ng7 = g0h*h7 + g1*h4 + g2*h3 + g3*h2 + g4*h1 + g7*h0h
                ng8 = g0h*h8 + g1*h5 + g2*h4 + g4*h2 + g5*h1 + g8*h0h
                ng9 = g0h*h9 + g2*h5 + g5*h2 + g9*h0h
                ng10 = g0h*h10 + g1*h6 + g3*h3 + g6*h1 + g10*h0h
                ng11 = g0h*h11 + g1*h7 + g2*h6 + g3*h4 + g4*h3 + g6*h2 + g7*h1 + g11*h0h
                ng12 = g0h*h12 + g1*h8 + g2*h7 + g3*h5 + g4*h4 + g5*h3 + g7*h2 + g8*h1 + g12*h0h
                ng13 = g0h*h13 + g1*h9 + g2*h8 + g4*h5 + g5*h4 + g8*h2 + g9*h1 + g13*h0h
                ng14 = g0h*h14 + g2*h9 + g5*h5 + g9*h2 + g14*h0h
                gA1 = _abs(g1) + _abs(g2); gA2 = _abs(g3) + _abs(g4) + _abs(g5)
                gA3 = _abs(g6) + _abs(g7) + _abs(g8) + _abs(g9); gA4 = _abs(g10) + _abs(g11) + _abs(g12) + _abs(g13) + _abs(g14)
                gp = (gA1 + gA2 + gA3 + gA4) * _up
                hB1 = _abs(h1) + _abs(h2); hB2 = _abs(h3) + _abs(h4) + _abs(h5)
                hB3 = _abs(h6) + _abs(h7) + _abs(h8) + _abs(h9); hB4 = _abs(h10) + _abs(h11) + _abs(h12) + _abs(h13) + _abs(h14)
                hp = (hB1 + hB2 + hB3 + hB4) * _up
                g_tr = (gA1 * hB4 + gA2 * (hB3 + hB4) + gA3 * (hB2 + hB3 + hB4) + gA4 * hp) * _up
                ng_r = (g_tr + (_abs(g0h) + gp) * h_r + (_abs(h0h) + hp) * g_r + g_r * h_r
                        + _abs(g0l) * hp + _abs(h0l) * gp + _udd * (_abs(g0h * h0h) + _eta)
                        + _g12 * (_abs(g0h) * hp + _abs(h0h) * gp + gp * hp) + 200.0 * _eta) * _up
                ic0h, ic0l = _dd_mul(g0h, g0l, ng0h, ng0l)
                ic1 = g0h*ng1 + g1*ng0h
                ic2 = g0h*ng2 + g2*ng0h
                ic3 = g0h*ng3 + g1*ng1 + g3*ng0h
                ic4 = g0h*ng4 + g1*ng2 + g2*ng1 + g4*ng0h
                ic5 = g0h*ng5 + g2*ng2 + g5*ng0h
                ic6 = g0h*ng6 + g1*ng3 + g3*ng1 + g6*ng0h
                ic7 = g0h*ng7 + g1*ng4 + g2*ng3 + g3*ng2 + g4*ng1 + g7*ng0h
                ic8 = g0h*ng8 + g1*ng5 + g2*ng4 + g4*ng2 + g5*ng1 + g8*ng0h
                ic9 = g0h*ng9 + g2*ng5 + g5*ng2 + g9*ng0h
                ic10 = g0h*ng10 + g1*ng6 + g3*ng3 + g6*ng1 + g10*ng0h
                ic11 = g0h*ng11 + g1*ng7 + g2*ng6 + g3*ng4 + g4*ng3 + g6*ng2 + g7*ng1 + g11*ng0h
                ic12 = g0h*ng12 + g1*ng8 + g2*ng7 + g3*ng5 + g4*ng4 + g5*ng3 + g7*ng2 + g8*ng1 + g12*ng0h
                ic13 = g0h*ng13 + g1*ng9 + g2*ng8 + g4*ng5 + g5*ng4 + g8*ng2 + g9*ng1 + g13*ng0h
                ic14 = g0h*ng14 + g2*ng9 + g5*ng5 + g9*ng2 + g14*ng0h
                nC1 = _abs(ng1) + _abs(ng2); nC2 = _abs(ng3) + _abs(ng4) + _abs(ng5)
                nC3 = _abs(ng6) + _abs(ng7) + _abs(ng8) + _abs(ng9); nC4 = _abs(ng10) + _abs(ng11) + _abs(ng12) + _abs(ng13) + _abs(ng14)
                np_m = (nC1 + nC2 + nC3 + nC4) * _up
                ic_tr = (gA1 * nC4 + gA2 * (nC3 + nC4) + gA3 * (nC2 + nC3 + nC4) + gA4 * np_m) * _up
                ic_r = (ic_tr + (_abs(g0h) + gp) * ng_r + (_abs(ng0h) + np_m) * g_r + g_r * ng_r
                        + _abs(g0l) * np_m + _abs(ng0l) * gp + _udd * (_abs(g0h * ng0h) + _eta)
                        + _g12 * (_abs(g0h) * np_m + _abs(ng0h) * gp + gp * np_m) + 200.0 * _eta) * _up
                s_in = (_abs(sv1) + _abs(ic1) + _abs(sv2) + _abs(ic2) + _abs(sv3) + _abs(ic3) + _abs(sv4) + _abs(ic4)
                        + _abs(sv5) + _abs(ic5) + _abs(sv6) + _abs(ic6) + _abs(sv7) + _abs(ic7) + _abs(sv8) + _abs(ic8)
                        + _abs(sv9) + _abs(ic9) + _abs(sv10) + _abs(ic10) + _abs(sv11) + _abs(ic11)
                        + _abs(sv12) + _abs(ic12) + _abs(sv13) + _abs(ic13) + _abs(sv14) + _abs(ic14))
                s0_h, s0_l = _dd_add(s0_h, s0_l, ic0h, ic0l)
                sv1 += ic1; sv2 += ic2; sv3 += ic3; sv4 += ic4; sv5 += ic5; sv6 += ic6; sv7 += ic7
                sv8 += ic8; sv9 += ic9; sv10 += ic10; sv11 += ic11; sv12 += ic12; sv13 += ic13; sv14 += ic14
                s_r = (s_r + ic_r + _udd * (_abs(s0_h) + _abs(ic0h) + 1.0) + _g12 * s_in + 32.0 * _eta) * _up
                g0h, g0l = ng0h, ng0l
                g1, g2, g3, g4, g5, g6, g7 = ng1, ng2, ng3, ng4, ng5, ng6, ng7
                g8, g9, g10, g11, g12, g13, g14 = ng8, ng9, ng10, ng11, ng12, ng13, ng14
                g_r = ng_r

        if not (_isfinite(s_r) and _isfinite(g_r) and -1e12 < g0h < 1e12 and -1e12 < s0_h < 1e12):
            return False, n

        # Fast Schur complement check (strictly outward-rounded)
        _s = 2.0 - Km; _v = _s - 2.0; _e = (2.0 - (_s - _v)) - (Km + _v)
        sc0h = _s + _e; sc0l = _e - (sc0h - _s)
        _t1 = -2.0 * s0_h; _t2 = -2.0 * s0_l
        _s = sc0h + _t1; _v = _s - sc0h; _e = (sc0h - (_s - _v)) + (_t1 - _v) + sc0l + _t2
        sc0h = _s + _e; sc0l = _e - (sc0h - _s)
        _sv_abs = (_abs(sv1) + _abs(sv2) + _abs(sv3) + _abs(sv4) + _abs(sv5) + _abs(sv6) + _abs(sv7)
                   + _abs(sv8) + _abs(sv9) + _abs(sv10) + _abs(sv11) + _abs(sv12) + _abs(sv13) + _abs(sv14))
        sc_r_tot = (2.0 * s_r + _udd * (_abs(sc0h) + _abs(s0_h) + 8.0) + _g12 * (2.0 * _sv_abs + Kr + 16.0)) * _up
        sc_sum_abs = (2.0 * _sv_abs + Kr + sc_r_tot) * (1.0 + 32.0 * U)
        sc0_hi = _na(_na(sc0h, PINF) + _na(sc0l, PINF), PINF)
        if sc0_hi <= sc_sum_abs:
            if _na(sc0_hi + _na(sc_sum_abs, PINF), PINF) <= 0.0:
                return True, n
            sc_cs = (-2.0 * sv1, -Kr - 2.0 * sv2, -2.0 * sv3, -2.0 * sv4, -2.0 * sv5, -2.0 * sv6, -2.0 * sv7,
                     -2.0 * sv8, -2.0 * sv9, -2.0 * sv10, -2.0 * sv11, -2.0 * sv12, -2.0 * sv13, -2.0 * sv14)
            if (n & 7) == 0 or n >= max_n - 5:
                if _tm4_neg_rec(sc0h, sc0l, sc_cs, sc_r_tot):
                    return True, n

        if n == max_n:
            break

        # Advance (x, p) via K*sin(x) keeping linear part k0*r_x in the Lohner frame
        _p = Km * s0h; _ca = _sp * Km; _a1 = _ca - (_ca - Km); _a2 = Km - _a1
        _cb = _sp * s0h; _b1 = _cb - (_cb - s0h); _b2 = s0h - _b1
        _e = ((_a1 * _b1 - _p) + _a1 * _b2 + _a2 * _b1) + _a2 * _b2 + Km * s0l
        ks0h = _p + _e; ks0l = _e - (ks0h - _p)
        ks1 = Km * s1; ks2 = Km * s2 + Kr * s0h; ks3 = Km * s3; ks4 = Km * s4 + Kr * s1; ks5 = Km * s5 + Kr * s2
        ks6 = Km * s6; ks7 = Km * s7 + Kr * s3; ks8 = Km * s8 + Kr * s4; ks9 = Km * s9 + Kr * s5
        ks10 = Km * s10; ks11 = Km * s11 + Kr * s6; ks12 = Km * s12 + Kr * s7; ks13 = Km * s13 + Kr * s8; ks14 = Km * s14 + Kr * s9
        ks_r = ((Km + Kr) * sc_err + Kr * (s_d4 + as0l) + _udd * (Km + 1.0)
                + _g12 * (Km * s_p + Kr * (_abs(s0h) + s_p)) + 64.0 * _eta) * _up
        # Sharp exact Taylor bound: |cos(x0+P) - c0| <= c_p + sc_err
        e_nl = (ks_r + Km * ((c_p + sc_err + ac0l + ec0) * rm + 0.5 * rm * rm) + Kr * rm) * _up

        _s = p0h + ks0h; _v = _s - p0h; _e = (p0h - (_s - _v)) + (ks0h - _v) + p0l + ks0l
        p0h = _s + _e; p0l = _e - (p0h - _s)
        p1 += ks1; p2 += ks2; p3 += ks3; p4 += ks4; p5 += ks5; p6 += ks6; p7 += ks7
        p8 += ks8; p9 += ks9; p10 += ks10; p11 += ks11; p12 += ks12; p13 += ks13; p14 += ks14

        _s = x0h + p0h; _v = _s - x0h; _e = (x0h - (_s - _v)) + (p0h - _v) + x0l + p0l
        x0h = _s + _e; x0l = _e - (x0h - _s)
        m = round(x0h / TWOPI_H)
        if m:
            mf = float(m)
            _tph, _tpe = _two_prod(mf, TWOPI_H)
            _tth, _tte = _two_prod(mf, TWOPI_T)
            _tlh = mf * TWOPI_L
            x0h, x0l = _dd_add(x0h, x0l, -_tph, -_tpe)
            x0h, x0l = _dd_add(x0h, x0l, -_tth, -_tte)
            x0h, x0l = _dd_add(x0h, x0l, -_tlh, 0.0)
            e_nl = (e_nl + _abs(mf) * TWOPI_ERR + _udd * (_abs(_tph) + _abs(x0h) + 1.0)) * _up
        x1 += p1; x2 += p2; x3 += p3; x4 += p4; x5 += p5; x6 += p6; x7 += p7
        x8 += p8; x9 += p9; x10 += p10; x11 += p11; x12 += p12; x13 += p13; x14 += p14
        e_nl = (e_nl + _g12 * (_abs(p1) + _abs(x1) + _abs(p2) + _abs(x2) + _abs(p3) + _abs(x3) + _abs(p4) + _abs(x4)
                               + _abs(p5) + _abs(x5) + _abs(p6) + _abs(x6) + _abs(p7) + _abs(x7) + _abs(p8) + _abs(x8)
                               + _abs(p9) + _abs(x9) + _abs(p10) + _abs(x10) + _abs(p11) + _abs(x11)
                               + _abs(p12) + _abs(x12) + _abs(p13) + _abs(x13) + _abs(p14) + _abs(x14))
                + _udd * (_abs(x0h) + _abs(p0h) + 1.0) + 64.0 * _eta) * _up

        a00 = (1.0 + k0) * u0 + u1
        a10 = k0 * u0 + u1
        a01 = -(1.0 + k0) * u1 + u0
        a11 = -k0 * u1 + u0
        n0_app = _hypot(a00, a10)
        if not (n0_app > 0.0 and _isfinite(n0_app)):
            return False, n
        nu0, nu1 = a00 / n0_app, a10 / n0_app
        det_q = _na(_na(nu0 * nu0, NINF) + _na(nu1 * nu1, NINF), NINF)
        if not (0.5 <= det_q <= 2.0):
            return False, n
        inv_det_q = _na(1.0 / det_q, PINF)
        b00 = (_abs(nu0 * a00 + nu1 * a10) * inv_det_q) * _up
        b01 = (_abs(nu0 * a01 + nu1 * a11) * inv_det_q) * _up
        b10 = (_abs(-nu1 * a00 + nu0 * a10) * inv_det_q) * _up
        b11 = (_abs(-nu1 * a01 + nu0 * a11) * inv_det_q) * _up
        eu = (_abs(nu0 + nu1) * inv_det_q * e_nl) * _up
        ev = (_abs(-nu1 + nu0) * inv_det_q * e_nl) * _up
        qsum = (q0 + q1) * inv_det_q * U_SAFE * 8.0
        nq0 = (b00 * q0 + b01 * q1 + eu + qsum) * _up
        nq1 = (b10 * q0 + b11 * q1 + ev + qsum) * _up
        u0, u1, q0, q1 = nu0, nu1, nq0, nq1

    return False, max_n


def _subdivide(prover, pt_lo, pt_hi, k_lo, k_hi, k_ref, max_n, ratio, max_leaves=200000):
    stack = [(pt_lo, pt_hi, k_lo, k_hi)]
    leaves = 0
    max_n_used = 0
    while stack:
        pl, ph, kl, kh = stack.pop()
        ok, n = prover(pl, ph, kl, kh, k_ref, max_n)
        if ok:
            leaves += 1
            if n > max_n_used:
                max_n_used = n
            if leaves > max_leaves:
                return False, leaves, max_n_used
        else:
            if (ph - pl) >= ratio * (kh - kl) or (kh - kl) <= 1e-13:
                mid = 0.5 * (pl + ph)
                if mid <= pl or mid >= ph:
                    return False, leaves, max_n_used
                stack.append((pl, mid, kl, kh))
                stack.append((mid, ph, kl, kh))
            else:
                mid = 0.5 * (kl + kh)
                if mid <= kl or mid >= kh:
                    return False, leaves, max_n_used
                stack.append((pl, ph, kl, mid))
                stack.append((pl, ph, mid, kh))
    return True, leaves, max_n_used


def prove_band_tm2(k_lo_str, k_hi_str, max_n, ratio, tree_key=None):
    f_lo, f_hi = Fraction(k_lo_str), Fraction(k_hi_str)
    k_lo, k_hi = _exact_float_iv(f_lo)[0], _exact_float_iv(f_hi)[1]
    assert Fraction(k_lo) <= f_lo and f_hi <= Fraction(k_hi)
    k_ref = 0.5 * (k_lo + k_hi)
    pad_l = NA(ALPHA_HI * NA(k_hi - k_ref, PINF), PINF)
    pad_r = NA(ALPHA_HI * NA(k_ref - k_lo, PINF), PINF)
    pt_lo, pt_hi = NA(-pad_l, NINF), NA(PI_HI + pad_r, PINF)
    if tree_key and tree_key in _TREES:
        return _verify_tree(box_killed_tm2, _TREES[tree_key], pt_lo, pt_hi, k_lo, k_hi, k_ref, max_n, ratio)
    return _subdivide(box_killed_tm2, pt_lo, pt_hi, k_lo, k_hi, k_ref, max_n, ratio)


def _verify_tree(prover, tree_str, pt_lo, pt_hi, k_lo, k_hi, k_ref, max_n, ratio, max_leaves=200000):
    """Verify a preorder split-tree certificate ('0'=leaf, '1'=split p, '2'=split K).

    Zero trust in the tree: every split uses exact binary midpoints from the root box,
    and any failing leaf or unconsumed remainder falls back to exact adaptive _subdivide.
    """
    stack = [(pt_lo, pt_hi, k_lo, k_hi)]
    leaves = 0
    max_n_used = 0
    for ch in tree_str:
        if not stack:
            break
        pl, ph, kl, kh = stack.pop()
        if ch == "1":
            mid = 0.5 * (pl + ph)
            if not (pl < mid < ph):
                return False, leaves, max_n_used
            stack.append((mid, ph, kl, kh))
            stack.append((pl, mid, kl, kh))
        elif ch == "2":
            mid = 0.5 * (kl + kh)
            if not (kl < mid < kh):
                return False, leaves, max_n_used
            stack.append((pl, ph, mid, kh))
            stack.append((pl, ph, kl, mid))
        elif ch == "0":
            ok, n = prover(pl, ph, kl, kh, k_ref, max_n)
            if ok:
                leaves += 1
                if n > max_n_used:
                    max_n_used = n
                if leaves > max_leaves:
                    return False, leaves, max_n_used
            else:
                ok_s, l_s, m_s = _subdivide(prover, pl, ph, kl, kh, k_ref, max_n, ratio, max_leaves - leaves)
                leaves += l_s
                if m_s > max_n_used:
                    max_n_used = m_s
                if not ok_s:
                    return False, leaves, max_n_used
        else:
            stack.append((pl, ph, kl, kh))
            break
    while stack:
        pl, ph, kl, kh = stack.pop()
        ok_s, l_s, m_s = _subdivide(prover, pl, ph, kl, kh, k_ref, max_n, ratio, max_leaves - leaves)
        leaves += l_s
        if m_s > max_n_used:
            max_n_used = m_s
        if not ok_s:
            return False, leaves, max_n_used
    return True, leaves, max_n_used


_TREES = {'t2_9800_MP': '1110010100111010101001111001001101001100110010011110000100111100110110100110011001100100111111001001100010010011010101001111110010011010011001001111001001001001110010011010011102001210002100011210010021020010012120020010021200010011111121000200100110010011100102001120021000121000210001111200200000100111111100101010011111010011001001110010011001001111001001100100110001110001001111001000010010100111101010100111100100110101001110011000110010011110000100111010011101001110011001001112002001200200112002001001111100100100110001100011111000100001110010011001001111110000000', 't2_9760_9800': '11100101001110101010011110010011010011100100110010011111000001001111001110011100100110100110100110010011111101001100100111000010010011010101101001100100111111010011001200210001112100021000121000210001121020002100012100020011110000100111001010011110012002121000210200010011212120021000100212100020010012002100021212000100210010012100021000121210010020012002002120020010200111212100100210010012002100100212121001002121000210010010012002100100212121001002100100120020021210010021000120001210010021001001210010021200210001001212121200010021001001210010021001002121001002100100121001002100012121000210001002120001002121210010021001001210000212000012100001121001002001001111110010011020012100100212002100010011121212002001002120020010010200212120020010021000120001212100020010021200010011210010021000121000200111000010011111110011001100110102001120020012100021000111111210002100012002001120020012000111001001100102001111200210001210002102000112120000210001210002001110000111000100111110010011000001001010011110110011001001111001001110011010011200200120020011112002001200200112000100111001001100100111111000100100100100111100100111011001102001200200111120020012002001120020012002001112002001200200112002001200200111112002001200200112000100110010011001001111100100110010010010011100100110011001001111110000000', 't2_9740_9760': '11100101001110101010011110010011010011100011001001111100000100111100111001110010011010011010011001001111110100110010011100001001001101011001110010011001001111111001010011120020012002001120020012002001111200200120021000112100021000121000210001112000001100100111001010101021020001111121200210001020021210002100100120021000121210010021021000100121001002100100212121001002102001001200210002121200200100212000100121000210001210010021001001121212100100210010012100020021001001210010021000212000100121001002100100111200210010012100100212002102001001021000112121210210001002121020010021210002100010200121001002100100121001002120021001001020021212120020010021001001210010021001002121001002100100121001002100100121210010021001001210010021001002121001002100100121001002100100121021001001020021212002100100102002121001002100100121000210010012100100212002001002121212100100210210001020012100100210010021212100100210010012100100210010021212002100100102002121001002100100121001002100100121001002120021000102001212100100210010012002100100212100100210010012100100210010012121001002100100121001002100100212102100010021210010021001001200200121001002100100212121212100100210010012100100210010021210010021000121000200121210010021000120020021200010021212000100210010012100100210001212100100210010012100100210010021210010001200021210010021000121001000121212100100210001002100100121001002100100212100100012000121212100100210010012100100210010021210010021001001210010021001001212100100210010012002002121001002100012000212121001002100012100002100100121001002100100121212100100210010012100100210002120001200012121001002001210002002100100212102001020021200210010012002100100121001002120021000102001111212121001002120021001001020012100100210010021212100100210010012100021000212100100210010012100020012120020010021200200100121210010021001001210002100021210010021001001210002002121212100020012000210010012100100210010021210010001001212100001002001210010001100011000111111001010200111210200100212100100212002001001200210001212120020010021200010012100021001002121001002100100121001002100100112121001002100100121001002100100212100100210010012100021000121210010021000120002100100111120020012000110200120020011120001000110001001111111001100110101001110100110010011100102001120020012002001111111200010010011000110100110011001200200111112002001210002001120020012002001112002001001001100011001001111100100100001001010011110110100110010011110010011101001101001100100111100010011001010011111100010000100111010011110011001100101001111100100110001100100111001001101001100100111111001001001001001100011111001001100100100011100100110011001001111110000000', 't2_9730_9740': '11100101001110101010011110010011010011100011001001111100000100111100111001110010011010011010011100010011111101001100100111000010010011010110100111001001100100111111101001110010011001001111000100110010100111110010011100100110001110010010011000110001110011001101010100111100110010011100100100111100100110010011100110010011120020012002100011210002100012100021020001111111112120020010021200200100121200010021001001121001002100100121001002100100111210010021001001210010021020010011212002001002120020010012120020010021200200100111121200200100212002001001212002000212002000112100021000120020011120001001001110001001110001100100111110011001100102001111212002000212100021000100121210010021001001200200212102001002120020010012100021000112121200200100212002001001210002100021212002001200200212002001200200121001002100100121212002001200200212002001200012100100210010021212002001002120020010012100021000111212100100210010012100020021210002001200200121200200120020021200200100112100100210010012100100210010011111210010021020010012120020010200212002100012002001121210010021200210001020012100021001002121210010021200210001001200210002121210010021001001200210002121001002100100121000210010012100100210200100121020010021200210001001212121210010021001001210010021001002121001002100100121001002100100121210002100010021210002100100102002121210010021001001210010021001002121001002100100121001002100100121210010021001001200200212100021000120001212100021000120020021210010021001001200200212121210010021001001210010021001002121001002100100121000200121210002001002120001002121210002001200021001001210010021001001212100100210010012002002121001002100100120020011121212100100210010012100100210010021210010021001001210010021001001212100100210001200200212100020012002002121210010021001001210010021000212100100210010012100021000121200200120020021200200120020012121210010021001001210002100021210010021001001210010021001001212002001200200212002001200200212121001002100100121001002100100212100100212002001001210010021000121200200100212002001001121212120020010021200200100121000210002121200200100212002001001200200121200010021000212121000210001002120000120001212100020010021000111120020010011001001100100111110010011010011001001111200200120021000112100100212002001001212100021001001200200212102001002120020010012002001112121200200100212002001200200121000210002121200200120020021200200120020012100021000121212002001200200212002001200200121000210002121200200120020021200200120001210002001121212002001002120020010012002002121200200100210001200200121210002001002120020010011111212002001002100100121001002100100112100100210001210002100011121000210001210002100011210002001200200111120020010000111100010010100111111010011100101010100111110200120020011200200120020011120020012002001120020012002001111200200120020011200200120020011120020012002001120020012002001111111200200120001100100111001001100011100100110011001001111100100110200120020011120020012002001120020012002001111210002100012100021000112100021000121000200111200200120020011200200100111110001001001001111001001100100111000010010011111110011001101100100111001100100111010011010011001001111001001001001111110001001101001101001101001100100111111001001100011001001110000100110010011110010000100101001111011010011001001111001001110100111001001100011100100110010011111100010000100111010011110011001010011110001001101001100100111110010010010010011110100110010011000011100100110011001001111110000000', '9725_9730_L': '1100110101001111100100101001110100110010011101001100010011100011001110101001110010011010100111001001100100111111100100100100010011001101101001110010010100111110100111001100100111001001001111000110010011101001100100111001001100011111000001001100110011011010011200200121000200111120020012002100100112100100212100100210210001001200210010012121210010021001001210010021001002121001002100100121001002100100121200210001020021210010021001001210002100100212121001002100012100100200212000120001212100100200121000200212000120001112121200200120020021210010021001001210010021001001210200102002120021001001200210010021212100100210010012100100210010021212002001020021200010012100100210010012121001002100100121001002100100212100100210010012100100210010012121210010021000121001000210010012121001000120002100100210010011000', '9725_9730_R': '11111111111111000010011010011010100111210010021020010012120021001001200210010021210010021001001210010021001001121210010021001001210010021001002121001002100100121001002001212000100210010011111121001002001200210010011210010021020010200121210010021001001210010021001002121001002100100121001002100100111212100100210010012100100200212000100120001001110001010011110010011000011000100111010011101010011100100110011001100100111111001001100011000100110010011111001100110011001001111100010011000110010011100001100100111110010011000001001101010011111001100100111000110010100111111001001100100110010100111100100100100110001110011011001100100111100100110010011101001100011000111100100110010011100001111100010100111001001100010011000', '9725_9730': '11100110011011010011001001111010011100110012002001112002001200200112002001200200111112002001200011001001100010011000111111001101001110100112002001210002001112002001200200112002001001111110012002001120020012100021000111212002000212002000121200200021200200011212002000212000012100020011110001001001110010011010011010011001200200111111120020012002001120001001110010010011100001000110010011111001100110010011110010011000110100110010011110000100111001000', '9722_9725_L': '11001101010011111001001010011101001100100111010011000100111000110011101010011100100110101001110010011001001111111001001001000100110011011010011100100101001111101010011101001100100111000100111001100100111100100110010011100010011110000011001101001110100111010011001001110010010011111001001120021001001212100100210210001001200210010021212100100210010012002100021210010021000121000200121020010021200010011121212000100210010012100100210010021210010021001001210010021001001212002001200200212100021001001200210010011212100100210010012100100210010021212002100100102002121001002100100121001002100100121020010021200210010012002001212121001002100100121001002100100212100100210010012100100210010012121001002100100121000210010021210010021000121000200212120020012000210010012120001002100100111121001000100100100', '9722_9725_R': '11111111111110001001101001110011010011020012100100210010011112100100210010012100100210010011212002001002120001001210010021000111200010011000111111100100110200121001002100100111210010021200200100121200010021001001121001002100100120001110001001100101001111001001100001100010011101001111001100100111001001101001101001100100111111000100100100110010011111001101001101001100100111100100100110010011100001100100111110010011000001001101010011111001100100111000110010100111111001001100011001010011110010010010010011100110110011001001111000101001110011000110001111000110010011100001111100010100111001001100010011000', '9722_9725': '111001110011011001001110010011100110100110010011110010011001001110010011001001111111100100110001001001001010100111110011001110012002001120020012002001111120020012002001120020012002001112002001001100011100100110010011111100120020011210002120021000012121000210001002121001002100100100111212100100210010010021210002100010012120001002100100112100100210010012100021000111121001002100100121020002120020001121200200021200001200200111000011001001111001001110010101001111200200120020011200200120020011120020012002001120020012002001111110001001001100100111000011111100000110101001111100100110010011100010011100110010100111000011110010011001000', '9720_9722_L': '1100110101001111100100101001110100110010011101001100010011100011001110101001110010011100110010011100100110010011111110001000010011001101101010011100011001001111110100111001001100100111001001010011110010100111001001100100111001000110001100110101010101001111110010011000110011001001111010011210010021200210010010200121210010021001001210010021001002121001002100100121001002100100111212100100210010012100100210010021200012000121001002100100112100100200121000210010011112100100210010012120021001001020021210010021001001210010021001001121210010021001001210010021001002121001002100100121001002100100121210010021001001210010021001002121001002100012100100200111212000100210001001001111000100110011001010100', '9720_9722_R': '111111111111111100100110011001001111210010021021001001021001001212121001002100100121000210010021212002100010200212100100210010012100100210010012102001020021210010021001001210002100100121200210010010210010021210200100212002100100120021001001210010021200210001200200212121210010021001001210010021001002121001002100100121001002100100121210010021001001210010021001002121001002100100121001002100100212121001002100100121001002100100212100100210010012100100210010012121001002100100121001002100100212100100210010012100100210010012121210010021001001210010021001002121001002100100121001002100100121210010021001001210010021001002121001002100100121001002100100212121001002100100121001002100100212100100210010012100100210010012121001002100100121001002100100212100100200121000200112121212100100210010012100100200212000100121210010020012100020021001002121001002100100121001002100100121212000120002100100121001002100100212100100210010012100100210010021212100100210010012100100200212002001200200121210010020012100100200212002001200012121200200120020021210010021001001210010021001001212002001200200212100100210010012100100210010021212100100210010012100100210010021210200102002121001002100100121001002100100121020010200212100100210010012100100210010012121001002100100121001002100100212100100212100021001001200210010012100100212002001020011121212121001002100100121001002100100212100100210010012100100210010012121001002100100121001002100100212100100210010012100100210010021212100100210010012100100210010021210010001200012121001002100012100100200210010012121210010021001001210010021001002121001002100100121001002100012121000210001200200212002001200021212000100210010012100100210010021212100100200121001000210010012120001002100100121200010021001001121001002001200200111112002001210010021001001121001002100100121000200111000010011000110010100111110100111001010011100100110010011111020012002100100112100100210010012100100210001112000100100111001001010011111001010011100102001120021000121000210001111200200120020011001001110000111000100111001010011100100100111000010011101001110100111001001100100111101001101001100100111100010010011000111110010100111010011010011000111001001001111001001000110010011111001001100000100110101001111100110010011100010101001111101001100100110010011110010011000100110001110011010101001111001001001110010011100010011111000100110010011100001111100010100111001001100010011000', '9720_9722': '1111101001100100111001010011110010100111001001100100111001001101001100101001111111100100110010011100010011000100100101001111100111010011100100110010100111110010011001020011120020012002100011210200021200200012120020002120020001111212002000212002000121200200021200200011212002000210001210002001112000010011111001001100100111001010011110012002001121020002120021000012121000210001020021210002100012002001112121000210001200200212100020012002001212002001200200212100021000120020011212100100210010012002002121001002102001001200210001212121000210001002121000210010010012100021000212121001002100100100212100021000100121000200111111212121000200100210001200200212100020010012100100210001120020012002001110010011001200200111120020012002100011210002100100121020010021200200100111212002001002120020010012120001002100100112100021000121000200111112000000100111100010100111100110100110100110200120020011111200200120020011200200120020011120020012002001120020012002001111200200120020011200200120020011120020012002001120020012002001111112002001200011000100100110010011111100100100000', '9719_9720_L': '1100110101001111100100101001110100110010011101001100010011100011001110101001110010011100110010011100100110010011111110001000010011001101101010011100011001010011111101010011100100110001110001010011110010100111001001100011100001100011001101010110011001001111110010010011001100101001111110012002100100112100100210010012100100210010011121001002100100121001002001100100111100100110010011100100112002100100121001002100100111112100100210010012100100210010011210010021001001210010021001001112100020010010011000111100010011001100110011012002102001001121210010021001001200210002121001002100100121001002100100121210010020012100100200212002001200200', '9719_9720_R': '1111111111111111001001100101001111100102001121020010021210010021020010200121001002102001020012121210010021001001210010021001002121001002100100121001002100100121210010021001001200210010021210010021001001210010021001002121210010021001001210010021001002121001002100100121001002100100121210010021001001210010021001002121001002100100121001002100100111212121001002100100121001002100100212100100210010012100100210010012121001002100100121001002100100212100100210010012100100210010021212100100210010012100100210010021200012000121210010021001001210010021000212000100121210010021001001210010021001002121001002100100121001002100100112120020012002002120021001001200200121210010021001001210010021001002121001002100100121001002100100111121212002100100120021001002121001002100100121001002100100121200210010012002100100212100100210010012100100210010021212100100210010012100100210010021210010021001001210010021001001212100100210010012100100210010021210010021001001210010021001001212121001002100100121001002100100212100100210010012100100210001212100100210010012100100210010021210010020012100002121200010021000121001002001121001002001001110010010011111001100100111001001100100111000010011000110010100111110011100101001110010011001001111100101001110010011001001111000100100111000100111110010011100100111001001100100111110001001100100111000011100010011100101001110010010011100001001110100111010011100100110010011110100110100110010011100100100110001111100100111010011001001110010010011110010010001100100111110010011000001001101010011111001100100111000101010011111010011001001100100111100100110001001100011100110101010011110010010011100100110010011111000100110010011100001111100010100111001001100010011000', '9719_9720': '11111010011101001101001100100111100010010100111110011001001110010011001001110000100110011001100111010011100100110010011110010011001010011111001020011200200120020011120020012002001120020012002001111200200120020011200200120020011120020012002001120020012002001111111111120001001001001001001100101001111100110011001020011112102000212002000121200200100212002001200200112121000210001200200212100020012002001212002001200200212002001200011121200010021001001210010021001001121000200120020011111200210001210010021001001121001002120020010012121000210010012002002121200200100212002100010200121000210010011121212100021000120020021210002001200200121001002100100212120020012002002120020012000121001002100100121212000100210010012100100210010021210010021001001210010021001001121210010021001001210010021001002121001002100100121001002100012121001002100012000212000100111121000200120001100011001001111001010011100100110100110200120021000111112100021200200012120020002120020001121200200021000121000200111200200120020011200200120001111001001100100111000011111000010010011101001110100111001100100111010011001001110010011000111110010010011001001110010011010011001001111111001001001100010011000110100100111100000', '9718_9719_L': '11001101010011111001001010011101001100100111010011000100111000110011101010011100100111001100100111001001100100111111100010000100110011011010100111000110010100111111100101001110010011000111000101001111001100100111001001100011100001100011001101010110100110010011111100010011010011010011010011200210010012100100210010011111121001002100100121001002100100112100100210010012000111001001100011110010011001020011121001002100100121001002102001001121001002100100121001002100100111112100100210010012100100210010011200010011000100111001001100110100111001102100100121210002100100102100100212100100210010012100100210010011121210010021001001210010021001002121001002100100121001002100100121200200120020021200200120020011212100100210010012100100210010021210010021001001210010021001001212121000210010012002100100212120021001001021001002121001002121001002100100121001002100100121001002121001002100100120021001001210210010010210010021210010021021001001021001001210010021021001001020012102100100102100100212102100010200212100100210010012100100210010012100100212100100210010012100100210010021212121210010021001001210010021001002121001002100100121001002100100121210010021001001210010021001002121001002100100121001002100100212121001002100100121001002100100212100100210010012100100210010012121001002100100121001002100100212100100210010012100100210010012121210010021001001210010021001002121001002100100121001002100100121210010021001001210010021001002121001002100100121001002100100212121001002100100121001002100100212100100210010012100100210010012121001002100100121001002100100212100100210010012100100210010021212121001002100100121001002100100212100100210010012100100210010012121001002100100121001002100100212100100210010012100100210002121001002100100121001002100100121212100100210010012100100210010021210010020012100100200121210010021001001210010021001002121001002001210010020021210010021001001210010021001001212121210010021001001210010021001002121001002100100121001002100100121210002100100120021001002121001002100100121001002100100212121001002100100121001002100100212100100210010012100100210010012121001002100100121001002100100212100100210010012100100210010012121021001001021001002121001002100100121001002100100121020010021210010021001001210010021001002121210010021001001210010021001002121001002100100121001002100100121210010021001001210010021001002121001002100100121001002100100212121210010021001001210010021001002121001002001210010020012121001002100100121001002100100212100100200121001002002121001002100100121001002100100121212100100210010012100100210010021210010001210010001212100100210010012100100210010021210010001210010002121001002100100121001002100100', '9718_9719_R': '1111111111111111001001100100111100110010210010011121210010021001001210010021001002121200210010012002100100212100100210010012100100210010012120021001001200210002121001002100100121001002100100121212100100210010012100100210010021210010021001001210010021001001212100100210010012100100210010021210010021001001210010021001002121210010021001001210010021001002121001002100100121001002100100121210010021001001210010021001002121001002100100121001002100100112121212002001002120001001210010021001002121001002100100121001002100100121210010021001001210010021001002121001002100100121001002100100212121001002001210010020021001001212100100200121001000210010012121001002100100121001002100100212100100210001210010020011112120020012002002121001002100100121001002100100121210010021001001210010021001002121001002120021001001200210010012100100212002100100120021001001121212100100210010012100100210010021210010021001001210010021001001212100100210010012100100210010021210010021001001210010021001002121210010021001001210010021001002121001002100100121001002100100121210010021001001210010021001002121001002100100121001002100100121212100100210010012100100210010021210010021001001210010020012121001002100100121001002100100212100100012100002121001002001210010001112100100200100110010011111001001110010011001001111001001000100110001100101001111100110100111001001100100111110010011010011001200200111120020010011000110001110010010011111001001101001101001100100111110010011001001100100111001001001110001001110010100111001001100011100001001110100111010011100100110010011110100110100110010011100100100110001111100100111010011001100011100100100111100100100100110010011111001001100000100110101001111100110010011100010101001111101001100100110010011110010011000100110001110011010101001111001001001110010011100010011111000100110010011100001111100010100111001001100010011000', '9718_9719': '11111111000101001110011001001110010011001001111100010000100110011010011101100110010011110010011000110100110010100111111100102001120020012002001112100021000121000210001121000210001210002100011112002001200200112002001200200111200200120020011200200120020011111200210001210002100011212002000212002000121200200021200200011121200200021200200012120020002120000112100020012000111100010010011100010011111110010100111010011101001120021020001212002000212002001020011121200200120020021210002100012002001212100021001001200200212100100210010012002100011212100100210010012100021000212120020010021200200100121000210010012121210002100012002002121000210001200200121001002100100212121000210001200200212100021000120020012100100210010011111212120020010021200010012100021000212100100200120020012120020012002002120001001121001002100100121001002100011120020012002001120021000121001002100100111121020010021200210001020012121001002120021000102001200210002121210200100212002100010200120021000212121001002100100120021000212100100210010012100100210010012102001002120021000102001210200100212002100010011212121210010021001001210010021001002121001002100100121001002100100121210002100100120020021210010021001001210002100021212100100210010012100100210010021210010021001001210010021001001212100100210010012100100210010021210010021001001210010021001001212100021200200100120020021212002001020021210002100012002001210002100021212121001002100100121001002100100212100100210010012100100210010012121001002100100121001002100100212100100210010012100100210010021212102001002120020010012100100210010021212002001002120020010012100100210010012121001002100100121001002100100212100100210010012100100210010012121210002100012002002121001002100100120020012100100210200100212121000210001200200212100020012002001212000100210010012121212120020010021200010012100100210010021210010021001001210010021001001212100100210010012100100210002121001002001200200212121001002001200200212000100121200200120002100100121212002001200200212002001001210010021001002121001002100100121000200212121001002100100121001002002120020012002001212100020012002002120020012000111212120020012002002120001001212000100210010021210010021001001210010021001001212100100212002001001210010021001002121200200120020021200210001200200121001002102001001121212100100210010012002100021210010021001001210010021001001212002001002120020010021212100100210010012100100210010021210010021001001210010021001001212002001002120020010012121210010021001001210010021000212100100210010012000121001002100021212100001002100012000111111121200010020012002001100011001001100100111001100100111100102001120021000121000212002001001112120021000120020021210002100012002001212100100210010012002002121001002100100120020011212100100210010012002002121001002100100120020012121001002100100120020021210010021001001200200111111212100100210010012002002121000210001200200121210002001002120000112100020012002001112002001200200112002001001111001020011200200120020011120020012000110001110000111000100111001101001110011001100100111110010011001001110010011001001111020012002001120001001110010011001001111111001001001100100111001001100110010011111100102001120020012002001112002001200200112002001200200111120020012002001120020012000110001110000111000100111110010010000'}


def prove_band_hybrid(k_lo_str, k_hi_str, strip_lo, strip_hi, max_n_out, ratio_out, max_n_in, ratio_in, tree_key=None):
    f_lo, f_hi = Fraction(k_lo_str), Fraction(k_hi_str)
    k_lo, k_hi = _exact_float_iv(f_lo)[0], _exact_float_iv(f_hi)[1]
    assert Fraction(k_lo) <= f_lo and f_hi <= Fraction(k_hi)
    k_ref = 0.5 * (k_lo + k_hi)
    pad_l = NA(ALPHA_HI * NA(k_hi - k_ref, PINF), PINF)
    pad_r = NA(ALPHA_HI * NA(k_ref - k_lo, PINF), PINF)
    pt_lo, pt_hi = NA(-pad_l, NINF), NA(PI_HI + pad_r, PINF)
    assert pt_lo < strip_lo < strip_hi < pt_hi
    kl_s, kr_s = tree_key + "_L", tree_key + "_R"
    if tree_key and kl_s in _TREES:
        ok1, l1, m1 = _verify_tree(box_killed_tm2, _TREES[kl_s], pt_lo, strip_lo, k_lo, k_hi, k_ref, max_n_out, ratio_out)
    else:
        ok1, l1, m1 = _subdivide(box_killed_tm2, pt_lo, strip_lo, k_lo, k_hi, k_ref, max_n_out, ratio_out)
    if not ok1:
        return False, l1, m1
    if tree_key and kr_s in _TREES:
        ok2, l2, m2 = _verify_tree(box_killed_tm2, _TREES[kr_s], strip_hi, pt_hi, k_lo, k_hi, k_ref, max_n_out, ratio_out)
    else:
        ok2, l2, m2 = _subdivide(box_killed_tm2, strip_hi, pt_hi, k_lo, k_hi, k_ref, max_n_out, ratio_out)
    if not ok2:
        return False, l1 + l2, max(m1, m2)
    if tree_key and tree_key in _TREES:
        ok3, l3, m3 = _verify_tree(box_killed_tm4, _TREES[tree_key], strip_lo, strip_hi, k_lo, k_hi, k_ref, max_n_in, ratio_in)
    else:
        ok3, l3, m3 = _subdivide(box_killed_tm4, strip_lo, strip_hi, k_lo, k_hi, k_ref, max_n_in, ratio_in)
    return ok3, l1 + l2 + l3, max(m1, m2, m3)


def main():
    if not (NA(0.0, PINF) > 0.0 and NA(0.0, NINF) < 0.0 and NA(1.0, PINF) - 1.0 == U):
        print(json.dumps({"interval": [FALLBACK_LO, FALLBACK_HI]}))
        return 0
    for _x in (0.0, 0.5, PI2_H, PI_H, 5.0):
        _s, _c, _es, _ec = sincos_pt(_x)
        assert abs(_s * _s + _c * _c - 1.0) <= 4.0 * (_es + _ec)
        _sh, _st, _ch, _ct, _des, _dec = dd_sincos(_x, 0.0)
        _s2h, _s2t = _dd_mul(_sh, _st, _sh, _st)
        _c2h, _c2t = _dd_mul(_ch, _ct, _ch, _ct)
        _sumh, _sumt = _dd_add(_s2h, _s2t, _c2h, _c2t)
        assert abs((_sumh - 1.0) + _sumt) <= 8.0 * (_des + _dec + U_DD)
    assert abs(dd_sincos(0.0, 0.0)[0]) <= 1e-23 and abs(dd_sincos(0.0, 0.0)[2] - 1.0) <= 1e-23
    assert abs(dd_sincos(PI2_H, PI2_T)[0] - 1.0) <= 1e-23 and abs(dd_sincos(PI2_H, PI2_T)[2]) <= 1e-23

    schedule = [
        ("tm2",    "0.9800", "63/64",  220, 0.04,  "t2_9800_MP"),
        ("tm2",    "0.9760", "0.9800", 320, 0.04,  "t2_9760_9800"),
        ("tm2",    "0.9740", "0.9760", 500, 0.04,  "t2_9740_9760"),
        ("tm2",    "0.9730", "0.9740", 750, 0.005, "t2_9730_9740"),
        ("hybrid", "0.9725", "0.9730", 2.5450,  2.5456,  600, 0.04, 1100, 0.001,   "9725_9730"),
        ("hybrid", "0.9722", "0.9725", 2.5450,  2.5456,  600, 0.04, 1500, 0.0005,  "9722_9725"),
        ("hybrid", "0.9720", "0.9722", 2.54516, 2.54530, 600, 0.04, 2400, 0.0005,  "9720_9722"),
        ("hybrid", "0.9719", "0.9720", 2.54516, 2.54528, 600, 0.04, 3000, 0.0003,  "9719_9720"),
        ("hybrid", "0.9718", "0.9719", 2.54516, 2.54526, 900, 0.04, 4200, 0.00025, "9718_9719"),
    ]

    current_hi = FALLBACK_HI
    for item in schedule:
        kind, k_lo, k_hi = item[0], item[1], item[2]
        assert Fraction(k_hi) == Fraction(current_hi)
        if kind == "tm2":
            ok, leaves, mx = prove_band_tm2(k_lo, k_hi, item[3], item[4], item[5])
        else:
            ok, leaves, mx = prove_band_hybrid(k_lo, k_hi, *item[3:])
        print(f"band [{k_lo}, {k_hi}] ({kind}): ok={ok} leaves={leaves} max_n={mx}", file=sys.stderr, flush=True)
        if not ok:
            break
        current_hi = k_lo

    print(json.dumps({"interval": [FALLBACK_LO, current_hi]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
