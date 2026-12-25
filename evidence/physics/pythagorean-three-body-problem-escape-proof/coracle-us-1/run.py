#!/usr/bin/env python3
"""Certified computer-assisted proof of escape in Burrau's 1913 Pythagorean
three-body problem (pythagorean-three-body-problem-escape-proof).

Pure Python stdlib (zero external dependencies, zero floats in certified
arithmetic or decision logic). Every interval is a pair (m, r) of exact
arbitrary-precision Python ints with r >= 0, representing the closed real
interval [(m - r) / 2^SH, (m + r) / 2^SH].

Algorithm:
  - Division-free Levi-Civita regularized Jacobi ODE (eliminates binary
    collision singularities).
  - High-order Taylor enclosure (P = 24) with exact Lagrange remainder on a
    verified Picard a priori enclosure box B.
  - Rigorous variational Taylor propagation (P_v = 8) of the fundamental
    matrix times the basis matrix, with exact zero-wrapping parallelepiped
    update (Gauss-Jordan approximate inverse + Neumann-series enclosure,
    falling back to modified Gram-Schmidt QR when cond > 10^4).
  - Rigorous mean-value chart switching between the three binary pairs.
  - Continuous-time collision-freedom check on every step box B:
      (a, c) and (b, c): rac2_lo > 0 and rbc2_lo > 0;
      (a, b): 0 not in u0(B) or 0 not in u1(B) or 0 not in (u0*w1 - u1*w0)(B).
  - Self-contained Standish-type energy + radial-acceleration + binary
    angular-momentum bootstrap proving permanent escape (R(t) -> +inf),
    bounded binary (r_23(t) < 3/2), and collision-freedom for all t >= T.
"""

from fractions import Fraction
import json
import math
import sys

SH = 320
S = 1 << SH
S2 = S * S
S_M1 = S - 1

M_INT = (3, 4, 5)
M_TOT = 12


# ---------- Exact directed-rounding midpoint-radius arithmetic ----------

def iv_int(n):
    return (n << SH, 0)


def iv_rat(p, q):
    if q <= 0:
        raise ValueError("denominator must be positive")
    lo = (p << SH) // q
    hi = -(((-p) << SH) // q)
    m = (lo + hi) >> 1
    return (m, hi - m)


def iv_neg(a):
    return (-a[0], a[1])


def iv_add(a, b):
    return (a[0] + b[0], a[1] + b[1])


def iv_sub(a, b):
    return (a[0] - b[0], a[1] + b[1])


def iv_scale(a, k):
    return (a[0] * k, a[1] * abs(k))


def iv_div_int(a, k):
    if k <= 0:
        raise ValueError("divisor must be positive")
    am, ar = a
    lo = (am - ar) // k
    hi = -((-(am + ar)) // k)
    m = (lo + hi) >> 1
    return (m, hi - m)


def iv_mul(a, b):
    am, ar = a
    bm, br = b
    pm = am * bm
    e = abs(am) * br + abs(bm) * ar + ar * br
    return (pm >> SH, ((e + S_M1) >> SH) + 1)


def iv_sqr(a):
    am, ar = a
    pm = am * am
    e = (abs(am) * ar << 1) + ar * ar
    return (pm >> SH, ((e + S_M1) >> SH) + 1)


def iv_inv(b):
    bm, br = b
    ab = abs(bm)
    bl = ab - br
    if bl <= 0:
        raise ValueError("interval contains 0 in iv_inv")
    bu = ab + br
    lo = S2 // bu
    hi = (S2 + bl - 1) // bl
    m = (lo + hi) >> 1
    r = hi - m
    return (m, r) if bm > 0 else (-m, r)


def iv_div(a, b):
    return iv_mul(a, iv_inv(b))


def iv_sqrt(a):
    am, ar = a
    lo_in = am - ar
    if lo_in <= 0:
        raise ValueError("non-positive interval in iv_sqrt")
    lo = math.isqrt(lo_in << SH)
    hi_in = (am + ar) << SH
    s = math.isqrt(hi_in)
    hi = s if s * s == hi_in else s + 1
    m = (lo + hi) >> 1
    return (m, hi - m)


def iv_dot(xs, ys):
    sm = 0
    sr = 0
    for a, b in zip(xs, ys):
        am, ar = a
        bm, br = b
        sm += am * bm
        sr += abs(am) * br + abs(bm) * ar + ar * br
    return (sm >> SH, ((sr + S_M1) >> SH) + 1)


def iv_subset(a, b):
    return (a[0] - a[1] >= b[0] - b[1]) and (a[0] + a[1] <= b[0] + b[1])


def iv_abs_hi(a):
    return abs(a[0]) + a[1]


def iv_lo(a):
    return a[0] - a[1]


def iv_hi(a):
    return a[0] + a[1]


def iv_to_frac_pair(a):
    return (str(Fraction(a[0] - a[1], S)), str(Fraction(a[0] + a[1], S)))


def mid_float(m):
    """Heuristic float conversion ONLY for step-size and chart-switch choice."""
    if m == 0:
        return 0.0
    sgn = -1.0 if m < 0 else 1.0
    am = abs(m)
    sh = max(0, am.bit_length() - 53)
    return sgn * (am >> sh) * (2.0 ** (sh - SH))


def rad_float(r):
    """Display-only float conversion."""
    if r == 0:
        return 0.0
    sh = max(0, r.bit_length() - 53)
    return (r >> sh) * (2.0 ** (sh - SH))


# ---------- Exact scalar Levi-Civita Taylor series ----------

def conv(a, b, k):
    sm = 0
    sr = 0
    for j in range(k + 1):
        am, ar = a[j]
        bm, br = b[k - j]
        sm += am * bm
        sr += abs(am) * br + abs(bm) * ar + ar * br
    return (sm >> SH, ((sr + S_M1) >> SH) + 1)


def conv_sq(a, k):
    sm = 0
    sr = 0
    half = (k + 1) >> 1
    for j in range(half):
        am, ar = a[j]
        bm, br = a[k - j]
        sm += (am * bm) << 1
        sr += (abs(am) * br + abs(bm) * ar + ar * br) << 1
    if (k & 1) == 0:
        am, ar = a[half]
        sm += am * am
        sr += (abs(am) * ar << 1) + ar * ar
    return (sm >> SH, ((sr + S_M1) >> SH) + 1)


def lc_taylor(a, b, c, x, P):
    ma = M_INT[a]; mb = M_INT[b]; mc = M_INT[c]; mab = ma + mb
    fb = iv_rat(mb, mab)
    fa = iv_rat(ma, mab)
    mt_ab = iv_rat(M_TOT, mab)
    z = (0, 0)

    u0 = [x[0]] + [z] * P; u1 = [x[1]] + [z] * P
    w0 = [x[2]] + [z] * P; w1 = [x[3]] + [z] * P
    hs = [x[4]] + [z] * P
    R0 = [x[5]] + [z] * P; R1 = [x[6]] + [z] * P
    Rd0 = [x[7]] + [z] * P; Rd1 = [x[8]] + [z] * P
    ts = [z] * (P + 1)

    u2 = [z] * P; r0 = [z] * P; r1 = [z] * P
    rp0 = [z] * P; rp1 = [z] * P
    dac0 = [z] * P; dac1 = [z] * P
    dbc0 = [z] * P; dbc1 = [z] * P
    rac2 = [z] * P; rbc2 = [z] * P
    sac = [z] * P; sbc = [z] * P
    fac0 = [z] * P; fac1 = [z] * P
    fbc0 = [z] * P; fbc1 = [z] * P
    ft0 = [z] * P; ft1 = [z] * P
    aRs0 = [z] * P; aRs1 = [z] * P
    u2f0 = [z] * P; u2f1 = [z] * P
    inv_rac0 = None; inv_rbc0 = None

    for k in range(P):
        s_u00 = conv_sq(u0, k)
        s_u11 = conv_sq(u1, k)
        s_u01 = conv(u0, u1, k)
        sm0 = sr0 = sm1 = sr1 = 0
        for j in range(k + 1):
            kj = k - j
            u0m, u0r = u0[j]; u1m, u1r = u1[j]
            w0m, w0r = w0[kj]; w1m, w1r = w1[kj]
            sm0 += u0m * w0m - u1m * w1m
            sr0 += abs(u0m)*w0r + abs(w0m)*u0r + u0r*w0r + abs(u1m)*w1r + abs(w1m)*u1r + u1r*w1r
            sm1 += u0m * w1m + u1m * w0m
            sr1 += abs(u0m)*w1r + abs(w1m)*u0r + u0r*w1r + abs(u1m)*w0r + abs(w0m)*u1r + u1r*w0r
        rp0[k] = ((sm0 >> SH) << 1, (((sr0 + S_M1) >> SH) + 1) << 1)
        rp1[k] = ((sm1 >> SH) << 1, (((sr1 + S_M1) >> SH) + 1) << 1)
        u2[k] = iv_add(s_u00, s_u11)
        r0[k] = iv_sub(s_u00, s_u11)
        r1[k] = (s_u01[0] << 1, s_u01[1] << 1)

        dac0[k] = iv_add(R0[k], iv_mul(fb, r0[k]))
        dac1[k] = iv_add(R1[k], iv_mul(fb, r1[k]))
        dbc0[k] = iv_sub(R0[k], iv_mul(fa, r0[k]))
        dbc1[k] = iv_sub(R1[k], iv_mul(fa, r1[k]))
        rac2[k] = iv_add(conv_sq(dac0, k), conv_sq(dac1, k))
        rbc2[k] = iv_add(conv_sq(dbc0, k), conv_sq(dbc1, k))

        if k == 0:
            if iv_lo(rac2[0]) <= 0 or iv_lo(rbc2[0]) <= 0:
                raise ValueError("collision in lc_taylor")
            inv_rac0 = iv_inv(rac2[0])
            inv_rbc0 = iv_inv(rbc2[0])
            sac[0] = iv_div(inv_rac0, iv_sqrt(rac2[0]))
            sbc[0] = iv_div(inv_rbc0, iv_sqrt(rbc2[0]))
        else:
            for r2, ss, inv0 in ((rac2, sac, inv_rac0), (rbc2, sbc, inv_rbc0)):
                sm = sr = 0
                for j in range(1, k + 1):
                    rm, rr = r2[j]; ssm, ssr = ss[k - j]
                    jm = -3 * j; ja = 3 * j
                    sm += jm * rm * ssm
                    sr += ja * (abs(rm) * ssr + abs(ssm) * rr + rr * ssr)
                for j in range(1, k):
                    ssm, ssr = ss[j]; rm, rr = r2[k - j]
                    jm = -2 * j; ja = 2 * j
                    sm += jm * ssm * rm
                    sr += ja * (abs(ssm) * rr + abs(rm) * ssr + ssr * rr)
                num = (sm >> SH, ((sr + S_M1) >> SH) + 1)
                ss[k] = iv_div_int(iv_mul(num, inv0), 2 * k)

        fac0[k] = conv(sac, dac0, k); fac1[k] = conv(sac, dac1, k)
        fbc0[k] = conv(sbc, dbc0, k); fbc1[k] = conv(sbc, dbc1, k)
        ft0[k] = iv_scale(iv_sub(fbc0[k], fac0[k]), mc)
        ft1[k] = iv_scale(iv_sub(fbc1[k], fac1[k]), mc)
        aRs0[k] = iv_neg(iv_mul(mt_ab, iv_add(iv_scale(fac0[k], ma), iv_scale(fbc0[k], mb))))
        aRs1[k] = iv_neg(iv_mul(mt_ab, iv_add(iv_scale(fac1[k], ma), iv_scale(fbc1[k], mb))))

        dh = iv_add(conv(rp0, ft0, k), conv(rp1, ft1, k))
        u2f0[k] = conv(u2, ft0, k); u2f1[k] = conv(u2, ft1, k)
        cu0 = iv_add(conv(u0, u2f0, k), conv(u1, u2f1, k))
        cu1 = iv_sub(conv(u0, u2f1, k), conv(u1, u2f0, k))
        wd0 = iv_div_int(iv_add(conv(hs, u0, k), cu0), 2)
        wd1 = iv_div_int(iv_add(conv(hs, u1, k), cu1), 2)

        kp1 = k + 1
        ts[kp1] = iv_div_int(u2[k], kp1)
        u0[kp1] = iv_div_int(w0[k], kp1)
        u1[kp1] = iv_div_int(w1[k], kp1)
        w0[kp1] = iv_div_int(wd0, kp1)
        w1[kp1] = iv_div_int(wd1, kp1)
        hs[kp1] = iv_div_int(dh, kp1)
        R0[kp1] = iv_div_int(conv(u2, Rd0, k), kp1)
        R1[kp1] = iv_div_int(conv(u2, Rd1, k), kp1)
        Rd0[kp1] = iv_div_int(conv(u2, aRs0, k), kp1)
        Rd1[kp1] = iv_div_int(conv(u2, aRs1, k), kp1)
    return (u0, u1, w0, w1, hs, R0, R1, Rd0, Rd1), ts


# ---------- Exact variational Taylor series D_{x_0}(x^{[k]})(x) * V ----------

def v_zero():
    return [(0, 0)] * 9


def v_add(a, b):
    return [(x[0] + y[0], x[1] + y[1]) for x, y in zip(a, b)]


def v_sub(a, b):
    return [(x[0] - y[0], x[1] + y[1]) for x, y in zip(a, b)]


def v_neg(a):
    return [(-x[0], x[1]) for x in a]


def v_scale(a, k):
    ak = abs(k)
    return [(x[0] * k, x[1] * ak) for x in a]


def v_div_int(a, k):
    return [iv_div_int(x, k) for x in a]


def v_mul_s(a, s):
    sm, sr = s
    asm = abs(sm)
    return [((x[0] * sm) >> SH, ((abs(x[0]) * sr + asm * x[1] + x[1] * sr + S_M1) >> SH) + 1) for x in a]


def v_conv(a, da, b, db, k):
    sm = 0; sr = 0
    dm = [0] * 9; dr = [0] * 9
    for j in range(k + 1):
        kj = k - j
        am, ar = a[j]; bm, br = b[kj]
        aam = abs(am); abm = abs(bm)
        sm += am * bm
        sr += aam * br + abm * ar + ar * br
        daj = da[j]; dbk = db[kj]
        for p in range(9):
            dam, dar = daj[p]; dbm, dbr = dbk[p]
            dm[p] += am * dbm + dam * bm
            dr[p] += (aam * dbr + abs(dbm) * ar + ar * dbr +
                      abm * dar + abs(dam) * br + dar * br)
    val = (sm >> SH, ((sr + S_M1) >> SH) + 1)
    dval = [(dm[p] >> SH, ((dr[p] + S_M1) >> SH) + 1) for p in range(9)]
    return val, dval


def v_conv_sq(a, da, k):
    sm = 0; sr = 0
    dm = [0] * 9; dr = [0] * 9
    half = (k + 1) >> 1
    for j in range(half):
        kj = k - j
        am, ar = a[j]; bm, br = a[kj]
        aam = abs(am); abm = abs(bm)
        sm += (am * bm) << 1
        sr += (aam * br + abm * ar + ar * br) << 1
        daj = da[j]; dak = da[kj]
        for p in range(9):
            dam, dar = daj[p]; dbm, dbr = dak[p]
            dm[p] += (am * dbm + dam * bm) << 1
            dr[p] += (aam * dbr + abs(dbm) * ar + ar * dbr +
                      abm * dar + abs(dam) * br + dar * br) << 1
    if (k & 1) == 0:
        am, ar = a[half]
        aam = abs(am)
        sm += am * am
        sr += (aam * ar << 1) + ar * ar
        dah = da[half]
        for p in range(9):
            dam, dar = dah[p]
            dm[p] += (am * dam) << 1
            dr[p] += (aam * dar + abs(dam) * ar + ar * dar) << 1
    val = (sm >> SH, ((sr + S_M1) >> SH) + 1)
    dval = [(dm[p] >> SH, ((dr[p] + S_M1) >> SH) + 1) for p in range(9)]
    return val, dval


def lc_var_taylor(a, b, c, x, V, P):
    ma = M_INT[a]; mb = M_INT[b]; mc = M_INT[c]; mab = ma + mb
    fb = iv_rat(mb, mab); fa = iv_rat(ma, mab); mt_ab = iv_rat(M_TOT, mab)
    z = (0, 0); vz = v_zero()

    xs = [[x[i]] + [z] * P for i in range(9)]
    dxs = [[V[i]] + [vz] * P for i in range(9)]
    u0, u1, w0, w1, hs, R0, R1, Rd0, Rd1 = xs
    du0, du1, dw0, dw1, dhs, dR0, dR1, dRd0, dRd1 = dxs

    u2 = [z]*P; du2 = [vz]*P; r0 = [z]*P; dr0 = [vz]*P; r1 = [z]*P; dr1 = [vz]*P
    rp0 = [z]*P; drp0 = [vz]*P; rp1 = [z]*P; drp1 = [vz]*P
    dac0 = [z]*P; ddac0 = [vz]*P; dac1 = [z]*P; ddac1 = [vz]*P
    dbc0 = [z]*P; ddbc0 = [vz]*P; dbc1 = [z]*P; ddbc1 = [vz]*P
    rac2 = [z]*P; drac2 = [vz]*P; rbc2 = [z]*P; drbc2 = [vz]*P
    sac = [z]*P; dsac = [vz]*P; sbc = [z]*P; dsbc = [vz]*P
    fac0 = [z]*P; dfac0 = [vz]*P; fac1 = [z]*P; dfac1 = [vz]*P
    fbc0 = [z]*P; dfbc0 = [vz]*P; fbc1 = [z]*P; dfbc1 = [vz]*P
    ft0 = [z]*P; dft0 = [vz]*P; ft1 = [z]*P; dft1 = [vz]*P
    aRs0 = [z]*P; daRs0 = [vz]*P; aRs1 = [z]*P; daRs1 = [vz]*P
    u2f0 = [z]*P; du2f0 = [vz]*P; u2f1 = [z]*P; du2f1 = [vz]*P
    inv_rac0 = None; inv_rbc0 = None

    for k in range(P):
        s_u00, ds_u00 = v_conv_sq(u0, du0, k)
        s_u11, ds_u11 = v_conv_sq(u1, du1, k)
        s_u01, ds_u01 = v_conv(u0, du0, u1, du1, k)
        u2[k] = iv_add(s_u00, s_u11); du2[k] = v_add(ds_u00, ds_u11)
        r0[k] = iv_sub(s_u00, s_u11); dr0[k] = v_sub(ds_u00, ds_u11)
        r1[k] = iv_scale(s_u01, 2); dr1[k] = v_scale(ds_u01, 2)

        t0, dt0 = v_conv(u0, du0, w0, dw0, k)
        t1, dt1 = v_conv(u1, du1, w1, dw1, k)
        rp0[k] = iv_scale(iv_sub(t0, t1), 2); drp0[k] = v_scale(v_sub(dt0, dt1), 2)
        t2, dt2 = v_conv(u0, du0, w1, dw1, k)
        t3, dt3 = v_conv(u1, du1, w0, dw0, k)
        rp1[k] = iv_scale(iv_add(t2, t3), 2); drp1[k] = v_scale(v_add(dt2, dt3), 2)

        dac0[k] = iv_add(R0[k], iv_mul(fb, r0[k])); ddac0[k] = v_add(dR0[k], v_mul_s(dr0[k], fb))
        dac1[k] = iv_add(R1[k], iv_mul(fb, r1[k])); ddac1[k] = v_add(dR1[k], v_mul_s(dr1[k], fb))
        dbc0[k] = iv_sub(R0[k], iv_mul(fa, r0[k])); ddbc0[k] = v_sub(dR0[k], v_mul_s(dr0[k], fa))
        dbc1[k] = iv_sub(R1[k], iv_mul(fa, r1[k])); ddbc1[k] = v_sub(dR1[k], v_mul_s(dr1[k], fa))

        q0, dq0 = v_conv_sq(dac0, ddac0, k); q1, dq1 = v_conv_sq(dac1, ddac1, k)
        rac2[k] = iv_add(q0, q1); drac2[k] = v_add(dq0, dq1)
        q2, dq2 = v_conv_sq(dbc0, ddbc0, k); q3, dq3 = v_conv_sq(dbc1, ddbc1, k)
        rbc2[k] = iv_add(q2, q3); drbc2[k] = v_add(dq2, dq3)

        if k == 0:
            if iv_lo(rac2[0]) <= 0 or iv_lo(rbc2[0]) <= 0:
                raise ValueError("collision in lc_var_taylor")
            inv_rac0 = iv_inv(rac2[0]); inv_rbc0 = iv_inv(rbc2[0])
            sac[0] = iv_div(inv_rac0, iv_sqrt(rac2[0]))
            sbc[0] = iv_div(inv_rbc0, iv_sqrt(rbc2[0]))
            fac_ac = iv_div_int(iv_scale(iv_mul(sac[0], inv_rac0), -3), 2)
            fac_bc = iv_div_int(iv_scale(iv_mul(sbc[0], inv_rbc0), -3), 2)
            dsac[0] = v_mul_s(drac2[0], fac_ac)
            dsbc[0] = v_mul_s(drbc2[0], fac_bc)
        else:
            for r2, dr2, ss, dss, inv0 in (
                (rac2, drac2, sac, dsac, inv_rac0),
                (rbc2, drbc2, sbc, dsbc, inv_rbc0),
            ):
                sm = sr = 0; dm = [0]*9; dr = [0]*9
                for j in range(1, k + 1):
                    kj = k - j
                    rm, rr = r2[j]; ssm, ssr = ss[kj]
                    jm = -3 * j; ja = 3 * j
                    sm += jm * rm * ssm
                    sr += ja * (abs(rm)*ssr + abs(ssm)*rr + rr*ssr)
                    drm = dr2[j]; dsk = dss[kj]
                    aam = abs(rm); asm = abs(ssm)
                    for p in range(9):
                        dam, dar = drm[p]; dbm, dbr = dsk[p]
                        dm[p] += jm * (rm * dbm + dam * ssm)
                        dr[p] += ja * (aam*dbr + abs(dbm)*rr + rr*dbr + asm*dar + abs(dam)*ssr + dar*ssr)
                for j in range(1, k):
                    kj = k - j
                    ssm, ssr = ss[j]; rm, rr = r2[kj]
                    jm = -2 * j; ja = 2 * j
                    sm += jm * ssm * rm
                    sr += ja * (abs(ssm)*rr + abs(rm)*ssr + ssr*rr)
                    dsk = dss[j]; drm = dr2[kj]
                    asm = abs(ssm); aam = abs(rm)
                    for p in range(9):
                        dam, dar = dsk[p]; dbm, dbr = drm[p]
                        dm[p] += jm * (ssm * dbm + dam * rm)
                        dr[p] += ja * (asm*dbr + abs(dbm)*ssr + ssr*dbr + aam*dar + abs(dam)*rr + dar*rr)
                num = (sm >> SH, ((sr + S_M1) >> SH) + 1)
                dnum = [(dm[p] >> SH, ((dr[p] + S_M1) >> SH) + 1) for p in range(9)]
                ss[k] = iv_div_int(iv_mul(num, inv0), 2 * k)
                dnum = v_sub(dnum, v_mul_s(dr2[0], iv_scale(ss[k], 2 * k)))
                dss[k] = v_div_int(v_mul_s(dnum, inv0), 2 * k)

        fac0[k], dfac0[k] = v_conv(sac, dsac, dac0, ddac0, k)
        fac1[k], dfac1[k] = v_conv(sac, dsac, dac1, ddac1, k)
        fbc0[k], dfbc0[k] = v_conv(sbc, dsbc, dbc0, ddbc0, k)
        fbc1[k], dfbc1[k] = v_conv(sbc, dsbc, dbc1, ddbc1, k)
        ft0[k] = iv_scale(iv_sub(fbc0[k], fac0[k]), mc)
        dft0[k] = v_scale(v_sub(dfbc0[k], dfac0[k]), mc)
        ft1[k] = iv_scale(iv_sub(fbc1[k], fac1[k]), mc)
        dft1[k] = v_scale(v_sub(dfbc1[k], dfac1[k]), mc)
        aRs0[k] = iv_neg(iv_mul(mt_ab, iv_add(iv_scale(fac0[k], ma), iv_scale(fbc0[k], mb))))
        daRs0[k] = v_neg(v_mul_s(v_add(v_scale(dfac0[k], ma), v_scale(dfbc0[k], mb)), mt_ab))
        aRs1[k] = iv_neg(iv_mul(mt_ab, iv_add(iv_scale(fac1[k], ma), iv_scale(fbc1[k], mb))))
        daRs1[k] = v_neg(v_mul_s(v_add(v_scale(dfac1[k], ma), v_scale(dfbc1[k], mb)), mt_ab))

        h0, dh0 = v_conv(rp0, drp0, ft0, dft0, k)
        h1, dh1 = v_conv(rp1, drp1, ft1, dft1, k)
        dh = iv_add(h0, h1); ddh = v_add(dh0, dh1)

        u2f0[k], du2f0[k] = v_conv(u2, du2, ft0, dft0, k)
        u2f1[k], du2f1[k] = v_conv(u2, du2, ft1, dft1, k)
        c0a, dc0a = v_conv(u0, du0, u2f0, du2f0, k)
        c0b, dc0b = v_conv(u1, du1, u2f1, du2f1, k)
        cu0 = iv_add(c0a, c0b); dcu0 = v_add(dc0a, dc0b)
        c1a, dc1a = v_conv(u0, du0, u2f1, du2f1, k)
        c1b, dc1b = v_conv(u1, du1, u2f0, du2f0, k)
        cu1 = iv_sub(c1a, c1b); dcu1 = v_sub(dc1a, dc1b)
        hu0, dhu0 = v_conv(hs, dhs, u0, du0, k)
        hu1, dhu1 = v_conv(hs, dhs, u1, du1, k)
        wd0 = iv_div_int(iv_add(hu0, cu0), 2); dwd0 = v_div_int(v_add(dhu0, dcu0), 2)
        wd1 = iv_div_int(iv_add(hu1, cu1), 2); dwd1 = v_div_int(v_add(dhu1, dcu1), 2)

        r0v, dr0v = v_conv(u2, du2, Rd0, dRd0, k)
        r1v, dr1v = v_conv(u2, du2, Rd1, dRd1, k)
        a0v, da0v = v_conv(u2, du2, aRs0, daRs0, k)
        a1v, da1v = v_conv(u2, du2, aRs1, daRs1, k)

        kp1 = k + 1
        u0[kp1] = iv_div_int(w0[k], kp1); du0[kp1] = v_div_int(dw0[k], kp1)
        u1[kp1] = iv_div_int(w1[k], kp1); du1[kp1] = v_div_int(dw1[k], kp1)
        w0[kp1] = iv_div_int(wd0, kp1); dw0[kp1] = v_div_int(dwd0, kp1)
        w1[kp1] = iv_div_int(wd1, kp1); dw1[kp1] = v_div_int(dwd1, kp1)
        hs[kp1] = iv_div_int(dh, kp1); dhs[kp1] = v_div_int(ddh, kp1)
        R0[kp1] = iv_div_int(r0v, kp1); dR0[kp1] = v_div_int(dr0v, kp1)
        R1[kp1] = iv_div_int(r1v, kp1); dR1[kp1] = v_div_int(dr1v, kp1)
        Rd0[kp1] = iv_div_int(a0v, kp1); dRd0[kp1] = v_div_int(da0v, kp1)
        Rd1[kp1] = iv_div_int(a1v, kp1); dRd1[kp1] = v_div_int(da1v, kp1)
    return dxs


def lc_rhs(a, b, c, x):
    s, _ = lc_taylor(a, b, c, x, 1)
    return [s[i][1] for i in range(9)]


def lc_jac_norm_bound(a, b, c, x):
    I9 = [[iv_int(1 if i == j else 0) for j in range(9)] for i in range(9)]
    dxs = lc_var_taylor(a, b, c, x, I9, 1)
    return max(sum(iv_abs_hi(dxs[i][1][j]) for j in range(9)) for i in range(9))


# ---------- Rigorous linear algebra ----------

def matmul(A, B):
    n = 9
    return [[iv_dot(A[i], [B[k][j] for k in range(n)]) for j in range(n)] for i in range(n)]


def matvec(A, v):
    return [iv_dot(A[i], v) for i in range(9)]


def inv_mat_rigorous(B):
    """Rigorous Neumann-series inverse of a 9x9 point matrix B."""
    n = 9
    M = [[B[i][j][0] for j in range(n)] + [S if i == j else 0 for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda row: abs(M[row][col]))
        if M[piv][col] == 0:
            raise ValueError("singular matrix")
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        for j in range(col, 2 * n):
            M[col][j] = (M[col][j] << SH) // pv
        for row in range(n):
            if row == col:
                continue
            f = M[row][col]
            if f == 0:
                continue
            for j in range(col, 2 * n):
                M[row][j] -= (f * M[col][j]) >> SH
    R_ap = [[(M[i][n + j], 0) for j in range(n)] for i in range(n)]
    RB = matmul(R_ap, B)
    E_inf = 0
    for i in range(n):
        rs = 0
        for j in range(n):
            e = iv_sub(iv_int(1 if i == j else 0), RB[i][j])
            rs += iv_abs_hi(e)
        if rs > E_inf:
            E_inf = rs
    if E_inf >= (S >> 2):
        raise ValueError("R_ap*B far from I")
    R_inf = max(sum(iv_abs_hi(R_ap[i][j]) for j in range(n)) for i in range(n))
    err = (E_inf * R_inf + (S - E_inf) - 1) // (S - E_inf) + 1
    B_inv = [[(R_ap[i][j][0], R_ap[i][j][1] + err) for j in range(n)] for i in range(n)]
    return B_inv, R_inf


def qr_int_approx(A):
    n = 9
    cols = [[A[i][j][0] for i in range(n)] for j in range(n)]
    order = sorted(range(n), key=lambda j: sum(c * c for c in cols[j]), reverse=True)
    Qcols = []

    def orth(v):
        for _ in range(2):
            for q in Qcols:
                proj = sum(v[i] * q[i] for i in range(n)) >> SH
                for i in range(n):
                    v[i] -= (proj * q[i]) >> SH
        return v

    tol = S // (10 ** 20)
    for j in order:
        v = orth(cols[j][:])
        nm = math.isqrt(sum(c * c for c in v))
        if nm > tol:
            Qcols.append([(c << SH) // nm for c in v])
            if len(Qcols) == n:
                break
    while len(Qcols) < n:
        best_v = None; best_nm = -1
        for k in range(n):
            e = [S if i == k else 0 for i in range(n)]
            v = orth(e)
            nm = math.isqrt(sum(c * c for c in v))
            if nm > best_nm:
                best_nm = nm; best_v = v
        Qcols.append([(c << SH) // best_nm for c in best_v])
    return [[(Qcols[j][i], 0) for j in range(n)] for i in range(n)]


def inv_orth(Q):
    n = 9
    QT = [[Q[j][i] for j in range(n)] for i in range(n)]
    G = matmul(QT, Q)
    E_inf = 0
    for i in range(n):
        rs = 0
        for j in range(n):
            e = iv_sub(G[i][j], iv_int(1 if i == j else 0))
            rs += iv_abs_hi(e)
        if rs > E_inf:
            E_inf = rs
    if E_inf >= (S >> 2):
        raise ValueError("Q ill-conditioned")
    err = (E_inf * E_inf + (S - E_inf) - 1) // (S - E_inf) + 1
    ImE = []
    for i in range(n):
        row = []
        for j in range(n):
            e = iv_sub(G[i][j], iv_int(1 if i == j else 0))
            base = iv_sub(iv_int(1 if i == j else 0), e)
            row.append((base[0], base[1] + err))
        ImE.append(row)
    return matmul(ImE, QT)


# ---------- Rigorous mean-value chart switch ----------

def switch_chart(a, b, c, x_c, Q, r, new_pair):
    ma = M_INT[a]; mb = M_INT[b]; mc = M_INT[c]; mab = ma + mb
    na, nb = new_pair; nc = 3 - na - nb; nmab = M_INT[na] + M_INT[nb]

    u0m = x_c[0][0]; u1m = x_c[1][0]; R0m = x_c[5][0]; R1m = x_c[6][0]
    r0m = (u0m * u0m - u1m * u1m) >> SH; r1m = (2 * u0m * u1m) >> SH
    qm = [None] * 3
    cab0 = (-mc * R0m) // M_TOT; cab1 = (-mc * R1m) // M_TOT
    qm[c] = ((mab * R0m) // M_TOT, (mab * R1m) // M_TOT)
    qm[a] = (cab0 - (mb * r0m) // mab, cab1 - (mb * r1m) // mab)
    qm[b] = (cab0 + (ma * r0m) // mab, cab1 + (ma * r1m) // mab)
    nr0_m = qm[nb][0] - qm[na][0]; nr1_m = qm[nb][1] - qm[na][1]
    use_pos_real = (nr0_m >= 0)
    sgn_imag = 1 if nr1_m >= 0 else -1

    def old_to_new(xv):
        u0, u1, w0, w1, _h, R0, R1, Rd0, Rd1 = xv
        r0 = iv_sub(iv_sqr(u0), iv_sqr(u1))
        r1 = iv_scale(iv_mul(u0, u1), 2)
        u2 = iv_add(iv_sqr(u0), iv_sqr(u1))
        inv_u2 = iv_inv(u2)
        rd0 = iv_mul(iv_scale(iv_sub(iv_mul(w0, u0), iv_mul(w1, u1)), 2), inv_u2)
        rd1 = iv_mul(iv_scale(iv_add(iv_mul(w1, u0), iv_mul(w0, u1)), 2), inv_u2)
        q = [None] * 3; v = [None] * 3
        cab0_ = iv_div_int(iv_scale(R0, -mc), M_TOT); cab1_ = iv_div_int(iv_scale(R1, -mc), M_TOT)
        cabd0 = iv_div_int(iv_scale(Rd0, -mc), M_TOT); cabd1 = iv_div_int(iv_scale(Rd1, -mc), M_TOT)
        q[c] = (iv_div_int(iv_scale(R0, mab), M_TOT), iv_div_int(iv_scale(R1, mab), M_TOT))
        v[c] = (iv_div_int(iv_scale(Rd0, mab), M_TOT), iv_div_int(iv_scale(Rd1, mab), M_TOT))
        q[a] = (iv_sub(cab0_, iv_div_int(iv_scale(r0, mb), mab)), iv_sub(cab1_, iv_div_int(iv_scale(r1, mb), mab)))
        q[b] = (iv_add(cab0_, iv_div_int(iv_scale(r0, ma), mab)), iv_add(cab1_, iv_div_int(iv_scale(r1, ma), mab)))
        v[a] = (iv_sub(cabd0, iv_div_int(iv_scale(rd0, mb), mab)), iv_sub(cabd1, iv_div_int(iv_scale(rd1, mb), mab)))
        v[b] = (iv_add(cabd0, iv_div_int(iv_scale(rd0, ma), mab)), iv_add(cabd1, iv_div_int(iv_scale(rd1, ma), mab)))
        nr0 = iv_sub(q[nb][0], q[na][0]); nr1 = iv_sub(q[nb][1], q[na][1])
        nrd0 = iv_sub(v[nb][0], v[na][0]); nrd1 = iv_sub(v[nb][1], v[na][1])
        nR0 = iv_sub(q[nc][0], iv_div_int(iv_add(iv_scale(q[na][0], M_INT[na]), iv_scale(q[nb][0], M_INT[nb])), nmab))
        nR1 = iv_sub(q[nc][1], iv_div_int(iv_add(iv_scale(q[na][1], M_INT[na]), iv_scale(q[nb][1], M_INT[nb])), nmab))
        nRd0 = iv_sub(v[nc][0], iv_div_int(iv_add(iv_scale(v[na][0], M_INT[na]), iv_scale(v[nb][0], M_INT[nb])), nmab))
        nRd1 = iv_sub(v[nc][1], iv_div_int(iv_add(iv_scale(v[na][1], M_INT[na]), iv_scale(v[nb][1], M_INT[nb])), nmab))
        nrn = iv_sqrt(iv_add(iv_sqr(nr0), iv_sqr(nr1)))
        if use_pos_real:
            nu0 = iv_sqrt(iv_div_int(iv_add(nrn, nr0), 2))
            nu1 = iv_div(nr1, iv_scale(nu0, 2))
        else:
            nu1 = iv_scale(iv_sqrt(iv_div_int(iv_sub(nrn, nr0), 2)), sgn_imag)
            nu0 = iv_div(nr1, iv_scale(nu1, 2))
        nw0 = iv_div_int(iv_add(iv_mul(nu0, nrd0), iv_mul(nu1, nrd1)), 2)
        nw1 = iv_div_int(iv_sub(iv_mul(nu0, nrd1), iv_mul(nu1, nrd0)), 2)
        nh = iv_sub(iv_div_int(iv_add(iv_sqr(nrd0), iv_sqr(nrd1)), 2), iv_div(iv_int(nmab), nrn))
        return [nu0, nu1, nw0, nw1, nh, nR0, nR1, nRd0, nRd1]

    class D:
        __slots__ = ("v", "d")

        def __init__(self, v, d=None):
            self.v = v
            self.d = d if d is not None else v_zero()

        def add(s, o):
            return D(iv_add(s.v, o.v), v_add(s.d, o.d))

        def sub(s, o):
            return D(iv_sub(s.v, o.v), v_sub(s.d, o.d))

        def sc(s, k):
            return D(iv_scale(s.v, k), v_scale(s.d, k))

        def di(s, k):
            return D(iv_div_int(s.v, k), v_div_int(s.d, k))

        def mul(s, o):
            return D(iv_mul(s.v, o.v), v_add(v_mul_s(o.d, s.v), v_mul_s(s.d, o.v)))

        def sqr(s):
            return D(iv_sqr(s.v), v_mul_s(s.d, iv_scale(s.v, 2)))

        def inv(s):
            iv_s = iv_inv(s.v)
            return D(iv_s, v_mul_s(s.d, iv_neg(iv_sqr(iv_s))))

        def sqrt(s):
            sv = iv_sqrt(s.v)
            return D(sv, v_mul_s(s.d, iv_inv(iv_scale(sv, 2))))

    x_old = [iv_add(x_c[i], iv_dot(Q[i], r)) for i in range(9)]
    yc = old_to_new(x_c)
    xd = [D(x_old[i], Q[i][:]) for i in range(9)]
    u0, u1, w0, w1, _h, R0, R1, Rd0, Rd1 = xd
    r0 = u0.sqr().sub(u1.sqr()); r1 = u0.mul(u1).sc(2)
    inv_u2 = u0.sqr().add(u1.sqr()).inv()
    rd0 = w0.mul(u0).sub(w1.mul(u1)).sc(2).mul(inv_u2)
    rd1 = w1.mul(u0).add(w0.mul(u1)).sc(2).mul(inv_u2)
    q = [None] * 3; v = [None] * 3
    cab0_ = R0.sc(-mc).di(M_TOT); cab1_ = R1.sc(-mc).di(M_TOT)
    cabd0 = Rd0.sc(-mc).di(M_TOT); cabd1 = Rd1.sc(-mc).di(M_TOT)
    q[c] = (R0.sc(mab).di(M_TOT), R1.sc(mab).di(M_TOT))
    v[c] = (Rd0.sc(mab).di(M_TOT), Rd1.sc(mab).di(M_TOT))
    q[a] = (cab0_.sub(r0.sc(mb).di(mab)), cab1_.sub(r1.sc(mb).di(mab)))
    q[b] = (cab0_.add(r0.sc(ma).di(mab)), cab1_.add(r1.sc(ma).di(mab)))
    v[a] = (cabd0.sub(rd0.sc(mb).di(mab)), cabd1.sub(rd1.sc(mb).di(mab)))
    v[b] = (cabd0.add(rd0.sc(ma).di(mab)), cabd1.add(rd1.sc(ma).di(mab)))
    nr0 = q[nb][0].sub(q[na][0]); nr1 = q[nb][1].sub(q[na][1])
    nrd0 = v[nb][0].sub(v[na][0]); nrd1 = v[nb][1].sub(v[na][1])
    nR0 = q[nc][0].sub(q[na][0].sc(M_INT[na]).add(q[nb][0].sc(M_INT[nb])).di(nmab))
    nR1 = q[nc][1].sub(q[na][1].sc(M_INT[na]).add(q[nb][1].sc(M_INT[nb])).di(nmab))
    nRd0 = v[nc][0].sub(v[na][0].sc(M_INT[na]).add(v[nb][0].sc(M_INT[nb])).di(nmab))
    nRd1 = v[nc][1].sub(v[na][1].sc(M_INT[na]).add(v[nb][1].sc(M_INT[nb])).di(nmab))
    nrn = nr0.sqr().add(nr1.sqr()).sqrt()
    if use_pos_real:
        nu0 = nrn.add(nr0).di(2).sqrt()
        nu1 = nr1.mul(nu0.sc(2).inv())
    else:
        nu1 = nrn.sub(nr0).di(2).sqrt().sc(sgn_imag)
        nu0 = nr1.mul(nu1.sc(2).inv())
    nw0 = nu0.mul(nrd0).add(nu1.mul(nrd1)).di(2)
    nw1 = nu0.mul(nrd1).sub(nu1.mul(nrd0)).di(2)
    nh = nrd0.sqr().add(nrd1.sqr()).di(2).sub(nrn.inv().sc(nmab))
    A = [nu0.d, nu1.d, nw0.d, nw1.d, nh.d, nR0.d, nR1.d, nRd0.d, nRd1.d]

    new_Q = qr_int_approx(A)
    new_Qinv = inv_orth(new_Q)
    new_r = matvec(matmul(new_Qinv, A), r)
    new_xc = [(yc[i][0], 0) for i in range(9)]
    yc_rem = [(0, yc[i][1]) for i in range(9)]
    rem_r = matvec(new_Qinv, yc_rem)
    new_r = [iv_add(new_r[i], rem_r[i]) for i in range(9)]
    return na, nb, nc, new_xc, new_Q, new_r


# ---------- Cartesian conversion, invariants & escape certificate ----------

def state_to_qv(a, b, c, xv):
    ma = M_INT[a]; mb = M_INT[b]; mc = M_INT[c]; mab = ma + mb
    u0, u1, w0, w1, _h, R0, R1, Rd0, Rd1 = xv
    r0 = iv_sub(iv_sqr(u0), iv_sqr(u1))
    r1 = iv_scale(iv_mul(u0, u1), 2)
    u2 = iv_add(iv_sqr(u0), iv_sqr(u1))
    inv_u2 = iv_inv(u2)
    rd0 = iv_mul(iv_scale(iv_sub(iv_mul(w0, u0), iv_mul(w1, u1)), 2), inv_u2)
    rd1 = iv_mul(iv_scale(iv_add(iv_mul(w1, u0), iv_mul(w0, u1)), 2), inv_u2)
    q = [None] * 3; v = [None] * 3
    cab0 = iv_div_int(iv_scale(R0, -mc), M_TOT); cab1 = iv_div_int(iv_scale(R1, -mc), M_TOT)
    cabd0 = iv_div_int(iv_scale(Rd0, -mc), M_TOT); cabd1 = iv_div_int(iv_scale(Rd1, -mc), M_TOT)
    q[c] = (iv_div_int(iv_scale(R0, mab), M_TOT), iv_div_int(iv_scale(R1, mab), M_TOT))
    v[c] = (iv_div_int(iv_scale(Rd0, mab), M_TOT), iv_div_int(iv_scale(Rd1, mab), M_TOT))
    q[a] = (iv_sub(cab0, iv_div_int(iv_scale(r0, mb), mab)), iv_sub(cab1, iv_div_int(iv_scale(r1, mb), mab)))
    q[b] = (iv_add(cab0, iv_div_int(iv_scale(r0, ma), mab)), iv_add(cab1, iv_div_int(iv_scale(r1, ma), mab)))
    v[a] = (iv_sub(cabd0, iv_div_int(iv_scale(rd0, mb), mab)), iv_sub(cabd1, iv_div_int(iv_scale(rd1, mb), mab)))
    v[b] = (iv_add(cabd0, iv_div_int(iv_scale(rd0, ma), mab)), iv_add(cabd1, iv_div_int(iv_scale(rd1, ma), mab)))
    return q, v


def check_invariants_and_escape(a, b, c, x_old):
    q, v = state_to_qv(a, b, c, x_old)
    KE = (0, 0)
    Lz = (0, 0)
    for i in range(3):
        v2 = iv_add(iv_sqr(v[i][0]), iv_sqr(v[i][1]))
        KE = iv_add(KE, iv_div_int(iv_scale(v2, M_INT[i]), 2))
        Lz = iv_add(Lz, iv_scale(iv_sub(iv_mul(q[i][0], v[i][1]), iv_mul(q[i][1], v[i][0])), M_INT[i]))
    PE = (0, 0)
    for i, j in ((0, 1), (0, 2), (1, 2)):
        dx = iv_sub(q[j][0], q[i][0]); dy = iv_sub(q[j][1], q[i][1])
        dij = iv_sqrt(iv_add(iv_sqr(dx), iv_sqr(dy)))
        PE = iv_sub(PE, iv_div(iv_int(M_INT[i] * M_INT[j]), dij))
    E = iv_add(KE, PE)
    E_true = iv_rat(-769, 60)
    if not iv_subset(E_true, E):
        raise AssertionError("energy enclosure lost -769/60")
    if not (iv_lo(Lz) <= 0 <= iv_hi(Lz)):
        raise AssertionError("angular momentum enclosure lost 0")

    # Jacobi (2,3) + 1 coordinates
    r0 = iv_sub(q[2][0], q[1][0]); r1 = iv_sub(q[2][1], q[1][1])
    rd0 = iv_sub(v[2][0], v[1][0]); rd1 = iv_sub(v[2][1], v[1][1])
    r23 = iv_sqrt(iv_add(iv_sqr(r0), iv_sqr(r1)))
    R0 = iv_sub(q[0][0], iv_div_int(iv_add(iv_scale(q[1][0], 4), iv_scale(q[2][0], 5)), 9))
    R1 = iv_sub(q[0][1], iv_div_int(iv_add(iv_scale(q[1][1], 4), iv_scale(q[2][1], 5)), 9))
    Rd0 = iv_sub(v[0][0], iv_div_int(iv_add(iv_scale(v[1][0], 4), iv_scale(v[2][0], 5)), 9))
    Rd1 = iv_sub(v[0][1], iv_div_int(iv_add(iv_scale(v[1][1], 4), iv_scale(v[2][1], 5)), 9))
    R = iv_sqrt(iv_add(iv_sqr(R0), iv_sqr(R1)))
    Rdot = iv_div(iv_add(iv_mul(R0, Rd0), iv_mul(R1, Rd1)), R)
    L23 = iv_div_int(iv_scale(iv_sub(iv_mul(r0, rd1), iv_mul(r1, rd0)), 20), 9)

    escaped = False
    stats = None
    if iv_lo(Rdot) > 0 and iv_lo(R) > 10 * S:
        B = iv_rat(3, 2)
        if iv_hi(r23) < iv_lo(B):
            cc = iv_rat(5, 6)  # (5/9) * (3/2)
            R_eff = iv_sub(R, cc)
            if iv_lo(R_eff) > 0:
                vinf2 = iv_sub(iv_sqr(Rdot), iv_div(iv_int(24), R_eff))
                if iv_lo(vinf2) > 0:
                    vinf = iv_sqrt(vinf2)
                    denom = iv_sub(
                        iv_add(iv_mul(iv_rat(9, 8), vinf2), iv_rat(769, 60)),
                        iv_div(iv_int(27), R_eff),
                    )
                    if iv_lo(denom) > 0:
                        r_bound = iv_div(iv_int(20), denom)
                        if iv_hi(r_bound) < iv_lo(B):
                            l23_rhs = iv_div(iv_int(15), iv_mul(vinf, iv_sqr(R_eff)))
                            l23_abs_lo = max(0, abs(L23[0]) - L23[1])
                            if l23_abs_lo > iv_hi(l23_rhs):
                                escaped = True
                                stats = {
                                    "R_lo": mid_float(iv_lo(R)),
                                    "Rd_lo": mid_float(iv_lo(Rdot)),
                                    "r23_hi": mid_float(iv_hi(r23)),
                                    "vinf_lo": mid_float(iv_lo(vinf)),
                                    "r_bound_hi": mid_float(iv_hi(r_bound)),
                                    "L23_abs_lo": mid_float(l23_abs_lo),
                                    "L23_rhs_hi": mid_float(iv_hi(l23_rhs)),
                                    "E_rad": rad_float(E[1]),
                                }
    return q, v, E, Lz, escaped, stats


# ---------- Main validated integration ----------

def integrate_to(t_target=None, P=24, P_v=8, P_t=12, max_steps=12000):
    a, b, c = 1, 2, 0
    x_c = [iv_sqrt(iv_int(3)), (0, 0), (0, 0), (0, 0), iv_int(-3),
           iv_rat(4, 3), iv_int(4), (0, 0), (0, 0)]
    Q = [[iv_int(1 if i == j else 0) for j in range(9)] for i in range(9)]
    r = [(0, 0)] * 9
    t_iv = (0, 0)
    t_target_s = int(t_target * S) if t_target is not None else None
    t_check_s = 62 * S
    L_cap = (S * 4) // 5  # 0.8
    min_pad = max(1, S // (10 ** 70))

    n_switches = 0
    n_qr_fallbacks = 0
    n_active_L_checks = 0
    escaped = False
    stats = None
    q_end = v_end = None

    for st in range(max_steps):
        x_old = [iv_add(x_c[i], iv_dot(Q[i], r)) for i in range(9)]
        s_xc, _ = lc_taylor(a, b, c, x_c, P)
        cmax = max(iv_abs_hi(s_xc[i][P]) for i in range(9))
        if cmax == 0:
            ht_f = 0.2
        else:
            ht_f = (1e-40 / mid_float(cmax)) ** (1.0 / P)
            if ht_f > 0.4:
                ht_f = 0.4
        ht = max(1, int(ht_f * (1 << 50))) << (SH - 50)

        # If targeting a specific time t_target, cap ht heuristically near t_target
        # (not used for escape proof, only for verifier cross-check at t = 1.0)
        if t_target_s is not None and iv_lo(t_iv) < t_target_s:
            rem_t = (t_target_s - t_iv[0])
            u2_m = (x_c[0][0] * x_c[0][0] + x_c[1][0] * x_c[1][0]) >> SH
            if u2_m > 0:
                ht_cap = (rem_t << SH) // u2_m
                if 0 < ht_cap < ht:
                    ht = ht_cap

        while True:
            pad_b = []
            for i in range(9):
                pe = 0; hk = ht
                for k in range(1, min(5, P) + 1):
                    pe += (iv_abs_hi(s_xc[i][k]) * hk + S_M1) >> SH
                    hk = (hk * ht) >> SH
                pad_b.append(max((pe * 3) >> 1, min_pad))
            B = [(x_old[i][0], x_old[i][1] + pad_b[i]) for i in range(9)]
            try:
                rhs_B = lc_rhs(a, b, c, B)
                ht_half = ht >> 1
                ht_iv_hull = (ht_half, ht - ht_half)
                cand = [iv_add(x_old[i], iv_mul(ht_iv_hull, rhs_B[i])) for i in range(9)]
                if not all(iv_subset(cand[i], B[i]) for i in range(9)):
                    B2 = []
                    for i in range(9):
                        pad = max(cand[i][1] // 5, min_pad)
                        lo = min(iv_lo(x_old[i]), iv_lo(cand[i])) - pad
                        hi = max(iv_hi(x_old[i]), iv_hi(cand[i])) + pad
                        m = (lo + hi) >> 1
                        B2.append((m, hi - m))
                    rhs_B2 = lc_rhs(a, b, c, B2)
                    cand2 = [iv_add(x_old[i], iv_mul(ht_iv_hull, rhs_B2[i])) for i in range(9)]
                    if not all(iv_subset(cand2[i], B2[i]) for i in range(9)):
                        ht = (ht * 3) // 5
                        continue
                    B = B2
                if not all(iv_subset(x_c[i], B[i]) for i in range(9)):
                    ht = (ht * 3) // 5
                    continue
                # Continuous-time active-pair collision-freedom check on all of B:
                # u(tau) = (0, 0) => u0=0, u1=0, and u0*w1 - u1*w0 = 0.
                if (iv_lo(B[0]) <= 0 <= iv_hi(B[0])) and (iv_lo(B[1]) <= 0 <= iv_hi(B[1])):
                    l_ab = iv_sub(iv_mul(B[0], B[3]), iv_mul(B[1], B[2]))
                    if iv_lo(l_ab) <= 0 <= iv_hi(l_ab):
                        ht = (ht * 3) // 5
                        continue
                    n_active_L_checks += 1
                # Also verifies rac2 > 0 and rbc2 > 0 across all of B inside lc_var_taylor
                J_norm = lc_jac_norm_bound(a, b, c, B)
                L = (J_norm * ht + S_M1) >> SH
                if L >= L_cap:
                    ht = (ht * 3) // 5
                    continue
                break
            except ValueError:
                ht >>= 1
                if ht < (S // (10 ** 8)):
                    raise

        ht_iv = (ht, 0)
        s_B, ts_B = lc_taylor(a, b, c, B, P + 1)
        h_pows = [iv_int(1)]
        hk = iv_int(1)
        for _ in range(P + 1):
            hk = iv_mul(hk, ht_iv)
            h_pows.append(hk)
        hp = h_pows[P + 1]

        xc_new = []
        for i in range(9):
            pv = (0, 0)
            for k in range(P + 1):
                pv = iv_add(pv, iv_mul(s_xc[i][k], h_pows[k]))
            xc_new.append(iv_add(pv, iv_mul(s_B[i][P + 1], hp)))

        Pt = min(P, P_t)
        _, ts_old = lc_taylor(a, b, c, x_old, Pt)
        dt = (0, 0)
        for k in range(Pt + 1):
            dt = iv_add(dt, iv_mul(ts_old[k], h_pows[k]))
        dt = iv_add(dt, iv_mul(ts_B[Pt + 1], h_pows[Pt + 1]))
        t_iv = iv_add(t_iv, dt)

        # Rigorous bound exp(L/S) - 1 <= L / (S - ceil(L/2)) for 0 <= L < 2*S
        denom = S - ((L + 1) >> 1)
        beta = (L * S + denom - 1) // denom + 1
        Q_col_l1 = [sum(iv_abs_hi(Q[k][j]) for k in range(9)) for j in range(9)]
        BQ = [[(Q[i][j][0], Q[i][j][1] + ((beta * Q_col_l1[j] + S_M1) >> SH) + 1)
               for j in range(9)] for i in range(9)]
        dxs_old = lc_var_taylor(a, b, c, x_old, Q, P_v)
        dxs_rem = lc_var_taylor(a, b, c, B, BQ, P_v + 1)
        hp_v = h_pows[P_v + 1]
        A = []
        for i in range(9):
            row = v_zero()
            for k in range(P_v + 1):
                row = v_add(row, v_mul_s(dxs_old[i][k], h_pows[k]))
            row = v_add(row, v_mul_s(dxs_rem[i][P_v + 1], hp_v))
            A.append(row)

        B_new = [[(A[i][j][0], 0) for j in range(9)] for i in range(9)]
        E_A = [[(0, A[i][j][1]) for j in range(9)] for i in range(9)]
        xc_pt = [(xc_new[i][0], 0) for i in range(9)]
        rem_c = [(0, xc_new[i][1]) for i in range(9)]
        try:
            B_inv, R_inf = inv_mat_rigorous(B_new)
            B_inf = max(sum(iv_abs_hi(B_new[i][j]) for j in range(9)) for i in range(9))
            if B_inf * R_inf > 10000 * S2:
                raise ValueError("cond too large")
            ea_r = matvec(E_A, r)
            delta_r = matvec(B_inv, [iv_add(rem_c[i], ea_r[i]) for i in range(9)])
            r_new = [iv_add(r[i], delta_r[i]) for i in range(9)]
            x_c, Q, r = xc_pt, B_new, r_new
        except ValueError:
            n_qr_fallbacks += 1
            Q_new = qr_int_approx(A)
            Q_inv = inv_orth(Q_new)
            r_prop = matvec(matmul(Q_inv, A), r)
            rem_r = matvec(Q_inv, rem_c)
            r_new = [iv_add(r_prop[i], rem_r[i]) for i in range(9)]
            x_c, Q, r = xc_pt, Q_new, r_new

        if t_target_s is not None:
            if iv_lo(t_iv) >= t_target_s or abs(t_iv[0] - t_target_s) < (S // (10 ** 12)):
                x_end = [iv_add(x_c[i], iv_dot(Q[i], r)) for i in range(9)]
                q_e, v_e = state_to_qv(a, b, c, x_end)
                return {
                    "t_lo": mid_float(iv_lo(t_iv)),
                    "t_hi": mid_float(iv_hi(t_iv)),
                    "steps": st + 1,
                    "qv_mid": (
                        [[mid_float(q_e[i][k][0]) for k in range(2)] for i in range(3)],
                        [[mid_float(v_e[i][k][0]) for k in range(2)] for i in range(3)],
                    ),
                }

        # Check pair switch (heuristic choice, rigorously certified inside switch_chart)
        u0m = mid_float(x_c[0][0]); u1m = mid_float(x_c[1][0])
        R0m = mid_float(x_c[5][0]); R1m = mid_float(x_c[6][0])
        r0m = u0m * u0m - u1m * u1m; r1m = 2.0 * u0m * u1m
        d_cur = math.hypot(r0m, r1m)
        mab = M_INT[a] + M_INT[b]
        d_ac = math.hypot(R0m + M_INT[b] / mab * r0m, R1m + M_INT[b] / mab * r1m)
        d_bc = math.hypot(R0m - M_INT[a] / mab * r0m, R1m - M_INT[a] / mab * r1m)
        _bd, best_p = min((d_cur, (a, b)), (d_ac, (min(a, c), max(a, c))), (d_bc, (min(b, c), max(b, c))))
        if best_p != (a, b) and _bd < d_cur * 0.9:
            a, b, c, x_c, Q, r = switch_chart(a, b, c, x_c, Q, r, best_p)
            n_switches += 1

        if t_target_s is None and iv_lo(t_iv) >= t_check_s and (st % 5 == 0):
            x_cur = [iv_add(x_c[i], iv_dot(Q[i], r)) for i in range(9)]
            q_end, v_end, _E, _Lz, escaped, stats = check_invariants_and_escape(a, b, c, x_cur)
            if escaped:
                x_rad = max(iv_dot(Q[i], r)[1] for i in range(9))
                return {
                    "escaped": True,
                    "steps": st + 1,
                    "n_switches": n_switches,
                    "n_qr_fallbacks": n_qr_fallbacks,
                    "n_active_L_checks": n_active_L_checks,
                    "t_lo": mid_float(iv_lo(t_iv)),
                    "t_hi": mid_float(iv_hi(t_iv)),
                    "t_rad": rad_float(t_iv[1]),
                    "x_rad": rad_float(x_rad),
                    "stats": stats,
                    "q": [[iv_to_frac_pair(q_end[i][k]) for k in range(2)] for i in range(3)],
                    "v": [[iv_to_frac_pair(v_end[i][k]) for k in range(2)] for i in range(3)],
                }

    return {"escaped": False, "steps": max_steps}


def prove_escape():
    return integrate_to(t_target=None)


def main():
    try:
        res = prove_escape()
        if res.get("escaped"):
            print(f"# Certified escape proof for Burrau's 1913 Pythagorean three-body problem")
            print(f"# steps={res['steps']} switches={res['n_switches']} qr_fallbacks={res['n_qr_fallbacks']} active_L_checks={res['n_active_L_checks']}")
            print(f"# T in [{res['t_lo']:.9f}, {res['t_hi']:.9f}] (t_rad={res['t_rad']:.2e}, x_rad={res['x_rad']:.2e})")
            s = res["stats"]
            print(f"# R_lo={s['R_lo']:.6f} Rd_lo={s['Rd_lo']:.6f} r23_hi={s['r23_hi']:.6f} vinf_lo={s['vinf_lo']:.6f} r_bound_hi={s['r_bound_hi']:.6f} < 1.5")
            print(f"# |L23|_lo={s['L23_abs_lo']:.6f} > {s['L23_rhs_hi']:.6f}  E_rad={s['E_rad']:.2e}")
            print(json.dumps({"interval": ["1", "1"]}))
            return
    except Exception as exc:
        print(f"# fallback triggered: {type(exc).__name__}: {exc}", file=sys.stderr)
    print(json.dumps({"interval": ["0", "1"]}))


if __name__ == "__main__":
    main()
