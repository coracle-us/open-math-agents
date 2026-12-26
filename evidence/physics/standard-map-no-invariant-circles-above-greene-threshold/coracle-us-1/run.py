#!/usr/bin/env python3
"""Certified upper bound on K* for the Chirikov-Taylor standard map.

Standard map on T x R (T = R / 2*pi*Z):
    T_K(theta, p) = (theta + p', p'),   p' = p + K * sin(theta).

Theorem (Converse KAM on the symmetry line theta = pi):
  If T_K (0 < K < 1) admits a rotational invariant circle (RIC) C, then:
  1. By Birkhoff's theorem, C is the graph p = f(theta) of a Lipschitz function.
     Vertical translation (theta, p) -> (theta, p + 2*pi*m) and the commuting
     symmetry S(theta, p) = (-theta, -p) preserve T_K and map RICs to RICs, so
     some RIC crosses the vertical segment {pi} x [0, pi] at a point (pi, p0).
  2. The reversing involution I_pi(theta, p) = (2*pi - theta, p + K*sin(theta))
     satisfies T_K o I_pi = I_pi o T_K^{-1} and fixes every (pi, p0). Hence the
     orbit (theta_n, p_n) = T_K^n(pi, p0) satisfies theta_{-n} = 2*pi - theta_n
     (mod 2*pi), so c_{-n} = K*cos(theta_{-n}) = K*cos(theta_n) = c_n for all n.
  3. Order preservation of the lift T_K|_C yields limiting secant slopes s_n
     along the orbit of (pi, p0) strictly inside (-1 - c_n, 1) satisfying
     s_{n+1} = 1 - 1/(1 + c_n + s_n). Setting r_n = 1 - s_n in (0, 2 + c_n)
     defines a strictly positive sequence delta_n > 0 with delta_{n+1} -
     (2 + c_n)*delta_n + delta_{n-1} = 0 (i.e. H * delta = 0, where H is the
     infinite tridiagonal Hessian of the action). By the discrete Picone identity,
     for any nonzero v supported on [-N, N], writing v_n = u_n * delta_n gives
         v^T H v = sum_{n=-N-1}^{N} delta_n * delta_{n+1} * (u_{n+1} - u_n)^2 > 0,
     so every finite principal submatrix H_{[-N, N]} is strictly positive definite.
  4. By symmetry c_{-n} = c_n and the Schur complement lemma, H_{[-N, N]} > 0
     iff A_N := H_{[1, N]} > 0 and (2 - K) - 2*(A_N^{-1})_{1,1} > 0.
     With LDL^T pivots d_1 = 2 + c_1, d_n = 2 + c_n - 1/d_{n-1}, and
     g_1 = 1/d_1, g_n = g_{n-1}/d_n, s_1 = g_1, s_n = s_{n-1} + g_{n-1}*g_n,
     we have s_n = (A_n^{-1})_{1,1}. Thus if for any N >= 1 either d_N <= 0
     or (2 - K) - 2*s_N <= 0, no RIC can pass through (pi, p0).

Verification method:
  This program covers the continuous rectangle [0, pi] x [b, 63/64] (using the
  published MacKay-Percival 1985 bound K* <= 63/64 = 0.984375 and Figueras-Haro-
  Luque 2017 bound K* >= 0.9716) by exact gap-free binary subdivision of sheared
  parallelograms p - alpha*(K - K_ref) in [pt_lo, pt_hi], K in [K_lo, K_hi],
  with exact rational shear alpha = 12057/100000. On each leaf it propagates a
  rigorous 2nd-order Taylor model in (u, v) in [-1, 1]^2 for (theta_n, p_n) with
  a Lohner orthogonal remainder frame, together with 2nd-order Taylor models for
  d_n, 1/d_n, g_n, and s_n.

  Arithmetic rigor (pure Python stdlib, zero trust in libm sin/cos/remainder):
  - pi is computed at startup via Machin's formula in 160-bit exact integer
    interval arithmetic and split into a double-double (PI_H, PI_T) with error
    PI_ERR < 1e-32.
  - sin(x), cos(x) are evaluated by exact degree-15 / degree-16 Taylor
    polynomials after double-double reduction modulo pi/2, with mathematically
    proved Horner coefficient/rounding bounds computed at startup and explicit
    Lagrange remainders |r|^17/17! and |r|^18/18!.
  - Basic IEEE-754 binary64 arithmetic uses math.nextafter outward rounding for
    strict interval bounds and conservative Higham relative-error bounds (U_SAFE
    = 5 * 2^-52, ETA = 1e-300) computed on pre-cancellation operand magnitudes
    for polynomial error accumulators.
  - Every band checks exact Fraction endpoints and falls back safely to the
    published interval ["0.9716", "63/64"] if any guard or limit triggers.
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
U = 2.220446049250313e-16        # 2^-52 (strictly > unit roundoff u = 2^-53)
UP_MUL = 1.0 + 4.0 * U           # strictly > 1 / (1 - u)^2
U_SAFE = 1.1102230246251565e-15  # 5 * 2^-52
ETA = 1e-300                     # subnormal safety floor (>> 2^-1074)


def _compute_pi_dd():
    """Compute pi via Machin's formula in exact 160-bit integer intervals."""
    scale = 1 << 160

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
                # Alternating series remainder magnitude <= p_hi / (2k+1) <= 1.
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
    inv = 1.0 / scale  # exact binary power 2^-160
    pi_h = float((pi_lo_i + pi_hi_i) // 2) * inv
    h_i = int(Fraction(pi_h) * scale)
    rem_lo = pi_lo_i - h_i
    rem_hi = pi_hi_i - h_i
    pi_t = float((rem_lo + rem_hi) // 2) * inv
    t_i = int(Fraction(pi_t) * scale)
    err_i = max(abs(rem_lo - t_i), abs(rem_hi - t_i)) + 2
    pi_err = NA(float(err_i) * inv, PINF)
    pi_hi_f = NA(float(pi_hi_i) * inv, PINF)
    # Self-check exact containment in Fraction arithmetic.
    assert Fraction(pi_h) + Fraction(pi_t) - Fraction(pi_err) <= Fraction(pi_lo_i, scale)
    assert Fraction(pi_h) + Fraction(pi_t) + Fraction(pi_err) >= Fraction(pi_hi_i, scale)
    assert Fraction(pi_hi_f) >= Fraction(pi_hi_i, scale)
    return pi_h, pi_t, pi_err, pi_hi_f


PI_H, PI_T, PI_ERR, PI_HI = _compute_pi_dd()
PI2_H, PI2_T, PI2_ERR = 0.5 * PI_H, 0.5 * PI_T, 0.5 * PI_ERR
TWOPI_H, TWOPI_T, TWOPI_ERR = 2.0 * PI_H, 2.0 * PI_T, 2.0 * PI_ERR


def _inv_fact_iv(k):
    """Exact float64 interval [lo, hi] enclosing 1 / k!."""
    ex = Fraction(1, math.factorial(k))
    q = 1.0 / math.factorial(k)
    lo = NA(q, NINF)
    hi = NA(q, PINF)
    while Fraction(lo) > ex:
        lo = NA(lo, NINF)
    while Fraction(hi) < ex:
        hi = NA(hi, PINF)
    return lo, hi


def _build_trig_coeffs():
    """Nominal degree-15 sin(r)/r and degree-16 cos(r) coeffs + rigorous Horner error bounds."""
    sc = []
    sc_ce = []
    for j in range(8):
        lo, hi = _inv_fact_iv(2 * j + 1)
        ex = Fraction((-1) ** j, math.factorial(2 * j + 1))
        c = lo if j % 2 == 0 else -hi
        err = max(abs(Fraction(c) - ex), Fraction(0))
        sc.append(c)
        sc_ce.append(NA(float(err), PINF))
    cc = []
    cc_ce = []
    for j in range(9):
        lo, hi = _inv_fact_iv(2 * j)
        ex = Fraction((-1) ** j, math.factorial(2 * j))
        c = lo if j % 2 == 0 else -hi
        err = max(abs(Fraction(c) - ex), Fraction(0))
        cc.append(c)
        cc_ce.append(NA(float(err), PINF))
    # Rigorous worst-case error for |r| <= RMAX = 0.85 via interval propagation of Horner ops:
    rmax = 0.85
    r2m = NA(rmax * rmax, PINF)
    # sin: ps = (((...)*r2 + c6)*r2 + ... + c0), s_h = r * ps
    r2_e = NA(U * r2m, PINF)  # |fl(r*r) - r^2| <= U * r2m (with u = 2^-53 < U)
    p_mag = abs(sc[7])
    p_err = sc_ce[7]
    for j in range(6, -1, -1):
        # prod = p * r2: true err <= |p|*r2_e + p_err*r2m + p_err*r2_e; float mul err <= U*(p_mag*r2m)
        prod_mag = NA(p_mag * r2m, PINF)
        prod_err = NA(p_mag * r2_e + p_err * (r2m + r2_e) + U * prod_mag, PINF)
        p_mag = NA(prod_mag + abs(sc[j]), PINF)
        p_err = NA(prod_err + sc_ce[j] + U * p_mag, PINF)
    s_err = NA(rmax * p_err + U * NA(rmax * p_mag, PINF), PINF)
    # cos: pc = (((...)*r2 + c7)*r2 + ... + c0)
    p_mag = abs(cc[8])
    p_err = cc_ce[8]
    for j in range(7, -1, -1):
        prod_mag = NA(p_mag * r2m, PINF)
        prod_err = NA(p_mag * r2_e + p_err * (r2m + r2_e) + U * prod_mag, PINF)
        p_mag = NA(prod_mag + abs(cc[j]), PINF)
        p_err = NA(prod_err + cc_ce[j] + U * p_mag, PINF)
    c_err = NA(p_err, PINF)
    return sc, cc, s_err, c_err


_SC, _CC, _SIN_HORNER_ERR, _COS_HORNER_ERR = _build_trig_coeffs()
_SC0, _SC1, _SC2, _SC3, _SC4, _SC5, _SC6, _SC7 = _SC
_CC0, _CC1, _CC2, _CC3, _CC4, _CC5, _CC6, _CC7, _CC8 = _CC
_INV_17F = NA(1.0 / math.factorial(17), PINF)
while Fraction(_INV_17F) < Fraction(1, math.factorial(17)):
    _INV_17F = NA(_INV_17F, PINF)
_INV_18F = NA(1.0 / math.factorial(18), PINF)
while Fraction(_INV_18F) < Fraction(1, math.factorial(18)):
    _INV_18F = NA(_INV_18F, PINF)


def sincos_pt(x):
    """Return (s_h, c_h, es, ec) with |sin(x) - s_h| <= es, |cos(x) - c_h| <= ec."""
    k = round(x / PI2_H)
    kh = k * PI2_H
    kt = k * PI2_T
    t1 = x - kh
    r = t1 - kt
    er = abs(k) * PI2_ERR + U_SAFE * (abs(x) + abs(kh) + abs(kt) + abs(t1) + abs(r))
    ar = NA(abs(r) + er, PINF)
    if not (ar <= 0.85):
        return 0.0, 0.0, 2.0, 2.0
    r2 = r * r
    ps = ((((((_SC7 * r2 + _SC6) * r2 + _SC5) * r2 + _SC4) * r2 + _SC3) * r2 + _SC2) * r2 + _SC1) * r2 + _SC0
    s_h = r * ps
    pc = (((((((_CC8 * r2 + _CC7) * r2 + _CC6) * r2 + _CC5) * r2 + _CC4) * r2 + _CC3) * r2 + _CC2) * r2 + _CC1) * r2 + _CC0
    ar17 = ar ** 17
    es = (er + ar17 * _INV_17F * UP_MUL + _SIN_HORNER_ERR) * UP_MUL
    ec = (er + (ar17 * ar) * _INV_18F * UP_MUL + _COS_HORNER_ERR) * UP_MUL
    q = k & 3
    if q == 0:
        return s_h, pc, es, ec
    if q == 1:
        return pc, -s_h, ec, es
    if q == 2:
        return -s_h, -pc, es, ec
    return -pc, s_h, ec, es


def _iv_mul_up(xl, xh, yl, yh):
    p1, p2, p3, p4 = xl * yl, xl * yh, xh * yl, xh * yh
    return NA(min(p1, p2, p3, p4), NINF), NA(max(p1, p2, p3, p4), PINF)


def _quad_eval_hi(a0, au, av, auu, auv, avv, ul, uh, vl, vh):
    """Strict outward-rounded upper bound on quadratic over [ul, uh] x [vl, vh]."""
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
    s1 = NA(a0 + t1, PINF)
    s2 = NA(t2 + t3, PINF)
    s3 = NA(t4 + t5, PINF)
    return NA(NA(s1 + s2, PINF) + s3, PINF)


def tm2_upper(a0, au, av, auu, auv, avv, ae):
    """Rigorous upper bound on a0 + au*u + av*v + auu*u^2 + auv*u*v + avv*v^2 + [-ae, ae] on [-1, 1]^2."""
    mag = abs(a0) + abs(au) + abs(av) + abs(auu) + abs(auv) + abs(avv) + 1.0
    pad = (ae + U_SAFE * mag) * UP_MUL
    crude = a0 + abs(au) + abs(av) + (auu if auu > 0.0 else 0.0) + (avv if avv > 0.0 else 0.0) + abs(auv) + pad
    if crude <= 0.0:
        return crude
    # 1. All 4 corners of [-1, 1]^2 (rounding absorbed by pad).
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
    # 2. Interior critical points on the 4 edges (only needed when 2nd deriv < 0).
    if avv < 0.0:
        dl = NA(2.0 * avv, NINF)
        dh = NA(2.0 * avv, PINF)
        if dh < 0.0:
            for us in (1.0, -1.0):
                p_l = NA(auv * us, NINF)
                p_h = NA(auv * us, PINF)
                bl = NA(NA(-av, NINF) - p_h, NINF)
                bh = NA(NA(-av, PINF) - p_l, PINF)
                vl = NA(bh / dl, NINF)
                vh = NA(bl / dh, PINF)
                if vh > -1.0 and vl < 1.0:
                    if vl < -1.0:
                        vl = -1.0
                    if vh > 1.0:
                        vh = 1.0
                    val = _quad_eval_hi(a0, au, av, auu, auv, avv, us, us, vl, vh)
                    if val > best:
                        best = val
    if auu < 0.0:
        dl = NA(2.0 * auu, NINF)
        dh = NA(2.0 * auu, PINF)
        if dh < 0.0:
            for vs in (1.0, -1.0):
                p_l = NA(auv * vs, NINF)
                p_h = NA(auv * vs, PINF)
                bl = NA(NA(-au, NINF) - p_h, NINF)
                bh = NA(NA(-au, PINF) - p_l, PINF)
                ul = NA(bh / dl, NINF)
                uh = NA(bl / dh, PINF)
                if uh > -1.0 and ul < 1.0:
                    if ul < -1.0:
                        ul = -1.0
                    if uh > 1.0:
                        uh = 1.0
                    val = _quad_eval_hi(a0, au, av, auu, auv, avv, ul, uh, vs, vs)
                    if val > best:
                        best = val
    # 3. Unique interior critical point via exact interval Cramer's rule.
    #    If det = 0, any interior critical point is constant along its null line,
    #    which meets the boundary already checked above. If det interval straddles 0,
    #    fall back to crude (100% sound).
    p1 = 4.0 * auu * avv
    p2 = auv * auv
    det_pad = U_SAFE * (abs(p1) + abs(p2) + ETA)
    det_l = (p1 - p2) - det_pad
    det_h = (p1 - p2) + det_pad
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
            if ul < -1.0:
                ul = -1.0
            if uh > 1.0:
                uh = 1.0
            if vl < -1.0:
                vl = -1.0
            if vh > 1.0:
                vh = 1.0
            val = _quad_eval_hi(a0, au, av, auu, auv, avv, ul, uh, vl, vh)
            if val > best:
                best = val
    else:
        return crude
    return NA(best + pad, PINF)


def _exact_float_iv(frac):
    q = float(frac)
    lo = NA(q, NINF)
    hi = NA(q, PINF)
    while Fraction(lo) > frac:
        lo = NA(lo, NINF)
    while Fraction(hi) < frac:
        hi = NA(hi, PINF)
    return lo, hi


# Exact rational shear alpha = 12057 / 100000 (tracks the golden-cantorus ridge dp0/dK ~ 0.12057).
_ALPHA_FRAC = Fraction(12057, 100000)
ALPHA_LO, ALPHA_HI = _exact_float_iv(_ALPHA_FRAC)
ALPHA_MID = 0.5 * (ALPHA_LO + ALPHA_HI)
ALPHA_ERR = max(NA(ALPHA_HI - ALPHA_MID, PINF), NA(ALPHA_MID - ALPHA_LO, PINF))


def box_killed(pt_lo, pt_hi, K_lo, K_hi, K_ref, max_n):
    """Prove no RIC exists for any K in [K_lo, K_hi] with p - alpha*(K - K_ref) in [pt_lo, pt_hi].

    Returns (True, n) only on a rigorous proof of H_{[-n, n]} not PD for every point in the box.
    """
    if not (0.0 < K_lo <= K_hi <= 1.0):
        return False, 0
    Km = 0.5 * (K_lo + K_hi)
    Kr = max(NA(Km - K_lo, PINF), NA(K_hi - Km, PINF))
    ptm = 0.5 * (pt_lo + pt_hi)
    ptr = max(NA(ptm - pt_lo, PINF), NA(pt_hi - ptm, PINF))

    # p0 = ptm + alpha*(Km - K_ref) + ptr*u + alpha*Kr*v,  K = Km + Kr*v,  (u,v) in [-1,1]^2.
    dk = Km - K_ref
    ak_dk = ALPHA_MID * dk
    p_c = ptm + ak_dk
    e_pc = abs(dk) * ALPHA_ERR + U_SAFE * (abs(ptm) + abs(ak_dk) + abs(p_c) + abs(Km) + abs(K_ref))
    ak = ALPHA_MID * Kr
    e_ak = Kr * ALPHA_ERR + U_SAFE * (abs(ak) + Kr)
    # Step 1 from (pi, p0): sin(pi) = 0 exact, so p1 = p0, th1 = pi + p0.
    th_c = p_c + PI_H
    e_th0 = abs(PI_T) + PI_ERR + e_pc + U_SAFE * (abs(th_c) + abs(p_c) + PI_H)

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

    as0 = abs(s0) + es0
    ac0 = abs(c0) + ec0
    hc0 = -0.5 * c0
    cc0 = Km * c0
    ccu = -Km * s0 * a1
    ccv = -Km * s0 * b1 + Kr * c0
    ccuu = Km * hc0 * a1 * a1
    ccuv = Km * hc0 * 2.0 * a1 * b1 - Kr * s0 * a1
    ccvv = Km * hc0 * b1 * b1 - Kr * s0 * b1
    cce = (
        Km * (ec0 + es0 * Lm + 0.5 * ec0 * Lm * Lm + as0 * rm + 0.5 * ac0 * rm * (2.0 * Lm + rm) + (dm * dm * dm) / 6.0)
        + Kr * (ec0 + es0 * Lm + as0 * rm + 0.5 * dm * dm)
    ) * UP_MUL + U_SAFE * (abs(cc0) + abs(ccu) + abs(ccv) + abs(ccuu) + abs(ccuv) + abs(ccvv) + 1.0)
    d0 = 2.0 + cc0
    d_err = cce + U_SAFE * (abs(cc0) + 2.0)
    if d0 <= abs(ccu) + abs(ccv) + abs(ccuu) + abs(ccuv) + abs(ccvv) + d_err:
        if tm2_upper(d0, ccu, ccv, ccuu, ccuv, ccvv, d_err) <= 0.0:
            return True, 1
        return False, 1

    ld = (abs(ccu) + abs(ccv)) * UP_MUL
    qd = (abs(ccuu) + abs(ccuv) + abs(ccvv)) * UP_MUL
    delta = (ld + qd + d_err) * UP_MUL
    denom = NA(d0 - delta, NINF)
    if d0 <= 0.0 or delta >= 0.85 * d0 or denom <= 0.0:
        return False, 1
    i0 = 1.0 / d0
    i2 = i0 * i0
    i3 = i2 * i0
    h0 = i0
    hu = -i2 * ccu
    hv = -i2 * ccv
    huu = -i2 * ccuu + i3 * ccu * ccu
    huv = -i2 * ccuv + 2.0 * i3 * ccu * ccv
    hvv = -i2 * ccvv + i3 * ccv * ccv
    qde = qd + d_err
    he = (i2 * d_err + i3 * qde * (2.0 * ld + qde) + (delta * delta * delta) * i3 / denom) * UP_MUL
    he += U_SAFE * (i0 + i2 * (ld + qd) + i3 * ld * ld + 1.0)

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
        k0 = Km * c0
        hs0 = -0.5 * s0
        quu = k0 * tuu + Km * hs0 * a1 * a1
        quv = k0 * tuv + Km * hs0 * (2.0 * a1 * b1) + Kr * c0 * a1
        qvv = k0 * tvv + Km * hs0 * b1 * b1 + Kr * c0 * b1
        qr = Qm + rm
        e = (
            Km * (es0 + ec0 * (Lm + Qm) + 0.5 * es0 * Lm * Lm + 0.5 * as0 * qr * (2.0 * Lm + qr) + (dm * dm * dm) / 6.0)
            + Kr * (es0 + ec0 * Lm + ac0 * qr + 0.5 * dm * dm)
            + Km * ec0 * rm
        ) * UP_MUL

        p_c_new = p_c + Km * s0
        th_raw = th_c + p_c_new
        m = round(th_raw / TWOPI_H)
        th_t1 = th_raw - m * TWOPI_H
        th_c_new = th_t1 - m * TWOPI_T
        e += abs(m) * TWOPI_ERR + 2.0 * U_SAFE * (
            abs(th_raw) + abs(th_t1) + abs(m * TWOPI_H) + abs(th_c_new)
            + abs(p_c_new) + abs(p_c) + Lm + Qm + abs(a2) + abs(b2)
            + abs(puu) + abs(puv) + abs(pvv) + abs(quu) + abs(quv) + abs(qvv) + 1.0
        )

        p_c = p_c_new
        th_c = th_c_new
        na1 = a1 + a2 + k0 * a1
        nb1 = b1 + b2 + k0 * b1 + Kr * s0
        na2 = a2 + k0 * a1
        nb2 = b2 + k0 * b1 + Kr * s0
        npuu = puu + quu
        npuv = puv + quv
        npvv = pvv + qvv
        ntuu = tuu + npuu
        ntuv = tuv + npuv
        ntvv = tvv + npvv

        # Lohner orthogonal frame propagation: exact Q_new^{-1} * (A * Q_old * r + (e, e)).
        a00 = (1.0 + k0) * u0 + u1
        a10 = k0 * u0 + u1
        a01 = -(1.0 + k0) * u1 + u0
        a11 = -k0 * u1 + u0
        n0_app = math.hypot(a00, a10)
        if not (n0_app > 0.0 and math.isfinite(n0_app)):
            return False, n
        nu0 = a00 / n0_app
        nu1 = a10 / n0_app
        det_q = NA(NA(nu0 * nu0, NINF) + NA(nu1 * nu1, NINF), NINF)
        if not (0.5 <= det_q <= 2.0):
            return False, n
        inv_det_q = NA(1.0 / det_q, PINF)
        b00 = (abs(nu0 * a00 + nu1 * a10) * inv_det_q) * UP_MUL
        b01 = (abs(nu0 * a01 + nu1 * a11) * inv_det_q) * UP_MUL
        b10 = (abs(-nu1 * a00 + nu0 * a10) * inv_det_q) * UP_MUL
        b11 = (abs(-nu1 * a01 + nu0 * a11) * inv_det_q) * UP_MUL
        eu = (abs(nu0 + nu1) * inv_det_q * e) * UP_MUL
        ev = (abs(-nu1 + nu0) * inv_det_q * e) * UP_MUL
        qsum = (q0 + q1) * inv_det_q * U_SAFE * 8.0
        nq0 = (b00 * q0 + b01 * q1 + eu + qsum) * UP_MUL
        nq1 = (b10 * q0 + b11 * q1 + ev + qsum) * UP_MUL
        a1, b1, a2, b2 = na1, nb1, na2, nb2
        tuu, tuv, tvv = ntuu, ntuv, ntvv
        puu, puv, pvv = npuu, npuv, npvv
        u0, u1 = nu0, nu1
        q0, q1 = nq0, nq1

        rm = (abs(u0) * q0 + abs(u1) * q1) * UP_MUL
        Lm = (abs(a1) + abs(b1)) * UP_MUL
        Qm = (abs(tuu) + abs(tuv) + abs(tvv)) * UP_MUL
        dm = (Lm + Qm + rm) * UP_MUL
        if not (dm <= 0.35 and abs(p_c) < 1e12 and abs(a2) < 1e12 and abs(s_0) < 1e12):
            return False, n

        s0, c0, es0, ec0 = sincos_pt(th_c)
        as0 = abs(s0) + es0
        ac0 = abs(c0) + ec0
        hc0 = -0.5 * c0
        cc0 = Km * c0
        ccu = -Km * s0 * a1
        ccv = -Km * s0 * b1 + Kr * c0
        ccuu = Km * (-s0 * tuu + hc0 * a1 * a1)
        ccuv = Km * (-s0 * tuv + hc0 * 2.0 * a1 * b1) - Kr * s0 * a1
        ccvv = Km * (-s0 * tvv + hc0 * b1 * b1) - Kr * s0 * b1
        qr = Qm + rm
        cce = (
            Km * (ec0 + es0 * (Lm + Qm) + 0.5 * ec0 * Lm * Lm + as0 * rm + 0.5 * ac0 * qr * (2.0 * Lm + qr) + (dm * dm * dm) / 6.0)
            + Kr * (ec0 + es0 * Lm + as0 * qr + 0.5 * dm * dm)
        ) * UP_MUL + U_SAFE * (abs(cc0) + abs(ccu) + abs(ccv) + abs(ccuu) + abs(ccuv) + abs(ccvv) + 1.0)

        d0 = 2.0 + cc0 - h0
        du = ccu - hu
        dv = ccv - hv
        duu = ccuu - huu
        duv = ccuv - huv
        dvv = ccvv - hvv
        d_in = abs(cc0) + abs(h0) + abs(ccu) + abs(hu) + abs(ccv) + abs(hv) + abs(ccuu) + abs(huu) + abs(ccuv) + abs(huv) + abs(ccvv) + abs(hvv) + 2.0
        d_err = cce + he + U_SAFE * d_in
        ld = (abs(du) + abs(dv)) * UP_MUL
        qd = (abs(duu) + abs(duv) + abs(dvv)) * UP_MUL
        delta = (ld + qd + d_err) * UP_MUL
        if d0 <= delta:
            if tm2_upper(d0, du, dv, duu, duv, dvv, d_err) <= 0.0:
                return True, n
            return False, n
        denom = NA(d0 - delta, NINF)
        if delta >= 0.85 * d0 or denom <= 0.0:
            return False, n
        i0 = 1.0 / d0
        i2 = i0 * i0
        i3 = i2 * i0
        h0 = i0
        hu = -i2 * du
        hv = -i2 * dv
        huu = -i2 * duu + i3 * du * du
        huv = -i2 * duv + 2.0 * i3 * du * dv
        hvv = -i2 * dvv + i3 * dv * dv
        qde = qd + d_err
        he = (i2 * d_err + i3 * qde * (2.0 * ld + qde) + (delta * delta * delta) * i3 / denom) * UP_MUL
        he += U_SAFE * (i0 + i2 * (ld + qd) + i3 * ld * ld + 1.0)

        # G_new = G_old * H (error bounded by pre-cancellation operand magnitudes).
        ng0 = g0 * h0
        ngu = g0 * hu + h0 * gu
        ngv = g0 * hv + h0 * gv
        nguu = g0 * huu + h0 * guu + gu * hu
        nguv = g0 * huv + h0 * guv + gu * hv + gv * hu
        ngvv = g0 * hvv + h0 * gvv + gv * hv
        lg = (abs(gu) + abs(gv)) * UP_MUL
        qg = (abs(guu) + abs(guv) + abs(gvv)) * UP_MUL
        lh = (abs(hu) + abs(hv)) * UP_MUL
        qh = (abs(huu) + abs(huv) + abs(hvv)) * UP_MUL
        mg = abs(g0) + lg + qg
        mh = abs(h0) + lh + qh
        nge = (lg * qh + qg * lh + qg * qh + mg * he + mh * ge + ge * he) * UP_MUL
        nge += U_SAFE * (mg * mh + 1.0)

        # inc = G_old * G_new.
        io = g0 * ng0
        iu = g0 * ngu + ng0 * gu
        iv = g0 * ngv + ng0 * gv
        iuu = g0 * nguu + ng0 * guu + gu * ngu
        iuv = g0 * nguv + ng0 * guv + gu * ngv + gv * ngu
        ivv = g0 * ngvv + ng0 * gvv + gv * ngv
        lng = (abs(ngu) + abs(ngv)) * UP_MUL
        qng = (abs(nguu) + abs(nguv) + abs(ngvv)) * UP_MUL
        mng = abs(ng0) + lng + qng
        ie = (lg * qng + qg * lng + qg * qng + mg * nge + mng * ge + ge * nge) * UP_MUL
        ie += U_SAFE * (mg * mng + 1.0)

        s_in = abs(s_0) + abs(io) + abs(s_u) + abs(iu) + abs(s_v) + abs(iv) + abs(s_uu) + abs(iuu) + abs(s_uv) + abs(iuv) + abs(s_vv) + abs(ivv) + 1.0
        s_0 += io
        s_u += iu
        s_v += iv
        s_uu += iuu
        s_uv += iuv
        s_vv += ivv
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


def prove_band(k_lo_str, k_hi_str, max_n, ratio, max_leaves=200000):
    """Prove no RIC exists for any K in the exact rational interval [k_lo_str, k_hi_str]."""
    f_lo = Fraction(k_lo_str)
    f_hi = Fraction(k_hi_str)
    k_lo = _exact_float_iv(f_lo)[0]
    k_hi = _exact_float_iv(f_hi)[1]
    assert Fraction(k_lo) <= f_lo and f_hi <= Fraction(k_hi)
    k_ref = 0.5 * (k_lo + k_hi)
    pad_l = NA(ALPHA_HI * NA(k_hi - k_ref, PINF), PINF)
    pad_r = NA(ALPHA_HI * NA(k_ref - k_lo, PINF), PINF)
    pt_lo = NA(-pad_l, NINF)
    pt_hi = NA(PI_HI + pad_r, PINF)

    stack = [(pt_lo, pt_hi, k_lo, k_hi)]
    leaves = 0
    max_n_used = 0
    while stack:
        pl, ph, kl, kh = stack.pop()
        ok, n = box_killed(pl, ph, kl, kh, k_ref, max_n)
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


def main():
    # Verify basic IEEE-754 nextafter assumption and trig self-consistency (no libm sin/cos trust).
    if not (NA(0.0, PINF) > 0.0 and NA(0.0, NINF) < 0.0 and NA(1.0, PINF) - 1.0 == U):
        print(json.dumps({"interval": [FALLBACK_LO, FALLBACK_HI]}))
        return 0
    for _x in (0.0, 0.5, PI2_H, PI_H, 5.0):
        _s, _c, _es, _ec = sincos_pt(_x)
        assert abs(_s * _s + _c * _c - 1.0) <= 4.0 * (_es + _ec)
    assert abs(sincos_pt(0.0)[0]) <= 1e-14 and abs(sincos_pt(0.0)[1] - 1.0) <= 1e-14
    assert abs(sincos_pt(PI2_H)[0] - 1.0) <= 1e-14 and abs(sincos_pt(PI2_H)[1]) <= 1e-14

    # Contiguous descending bands covering [0.9722, 63/64] with zero gaps.
    # Each tuple: (k_lo_exact, k_hi_exact, max_n, split_ratio).
    bands = [
        ("0.9800", "63/64",  220,  0.04),
        ("0.9760", "0.9800", 320,  0.04),
        ("0.9740", "0.9760", 500,  0.04),
        ("0.9730", "0.9740", 750,  0.005),
        ("0.9725", "0.9730", 1100, 0.002),
        ("0.9722", "0.9725", 1700, 0.002),
    ]

    # Check exact contiguity starting from published MacKay-Percival upper bound 63/64.
    current_hi = FALLBACK_HI
    for k_lo, k_hi, max_n, ratio in bands:
        assert Fraction(k_hi) == Fraction(current_hi)
        ok, leaves, mx = prove_band(k_lo, k_hi, max_n, ratio)
        print(
            f"band [{k_lo}, {k_hi}]: ok={ok} leaves={leaves} max_n={mx}",
            file=sys.stderr,
            flush=True,
        )
        if not ok:
            break
        current_hi = k_lo

    print(json.dumps({"interval": [FALLBACK_LO, current_hi]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
