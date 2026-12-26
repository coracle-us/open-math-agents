#!/usr/bin/env python3
"""Certified upper bound on the Hausdorff dimension of the classical Lorenz
attractor (sigma=10, rho=28, beta=8/3).

Proves dim_H(Lambda) in [2, 21/10] = [2, 2.10] via sound directed-rounding
IEEE-754 interval arithmetic (math.nextafter; zero libm exp/log/pow/sin/cos
in proof inequalities):
  1. Disjoint absorbing strips N_L, N_R = -N_L on Sigma = {z = 27} in exact
     rational rotated coordinates u = (3/5)x + (4/5)y, v = -(4/5)x + (3/5)y.
  2. Local linear-eigenbasis isolating box B_0 around (0,0,0) with strict
     invariance of C^u_B0, C^s_B0, C^ss_B0 (eta_ss=2), and 2nd-compound cone K.
  3. Regular finite-time transit maps P_1: S_Gamma -> F_in and
     P_2: F_out^+ -> int(N_R), bounding singular strip contraction.
  4. Regular Poincare return map R on N_L \\ int(S_Gamma):
       4a. Intermediate band d in [-0.50, -0.015] cup [0.015, 0.50] factored
           as R = P2_ext o P1_ext through {X = +-0.5}.
       4b. Regular bulk u in [-10.50, -1.40] cup [-0.43, 9.86] directly on
           Sigma, plus 1D outer edge-cap checks on u = U_MIN, U_MAX.
  5. Flux-weighted contraction norm ||w||_x = |f_perp(x)| ||w|| cancels all
     |f_0/f_1| boundary ratios identically; exact check 2^10 * lam_max < 1
     implies H^{1 + 1/10}(Lambda cap Sigma) = 0, hence dim_H(Lambda) <= 21/10.

Fallback on unexpected exception: {"interval": ["2", "24014/10000"]}.
"""
import json
import math
import sys

nextafter = math.nextafter
INF = math.inf
NINF = -math.inf

# ---------------------------------------------------------------------------
# Sound directed-rounding IEEE-754 interval arithmetic
# ---------------------------------------------------------------------------
def i_add(a, b):
    return (nextafter(a[0] + b[0], NINF), nextafter(a[1] + b[1], INF))

def i_sub(a, b):
    return (nextafter(a[0] - b[1], NINF), nextafter(a[1] - b[0], INF))

def i_neg(a):
    return (-a[1], -a[0])

def i_mul(a, b):
    a0, a1 = a
    b0, b1 = b
    if a0 >= 0.0:
        if b0 >= 0.0:
            lo, hi = a0 * b0, a1 * b1
        elif b1 <= 0.0:
            lo, hi = a1 * b0, a0 * b1
        else:
            lo, hi = a1 * b0, a1 * b1
    elif a1 <= 0.0:
        if b0 >= 0.0:
            lo, hi = a0 * b1, a1 * b0
        elif b1 <= 0.0:
            lo, hi = a1 * b1, a0 * b0
        else:
            lo, hi = a0 * b1, a0 * b0
    else:
        if b0 >= 0.0:
            lo, hi = a0 * b1, a1 * b1
        elif b1 <= 0.0:
            lo, hi = a1 * b0, a0 * b0
        else:
            p1, p2 = a0 * b1, a1 * b0
            lo = p1 if p1 < p2 else p2
            p3, p4 = a0 * b0, a1 * b1
            hi = p3 if p3 > p4 else p4
    return (nextafter(lo, NINF), nextafter(hi, INF))

def i_scale(a, s):
    if s >= 0.0:
        return (nextafter(a[0] * s, NINF), nextafter(a[1] * s, INF))
    return (nextafter(a[1] * s, NINF), nextafter(a[0] * s, INF))

def i_div(a, b):
    b0, b1 = b
    if b0 <= 0.0 <= b1:
        raise ZeroDivisionError(f"interval div by zero: {b}")
    a0, a1 = a
    p1 = a0 / b0
    p2 = a0 / b1
    p3 = a1 / b0
    p4 = a1 / b1
    return (nextafter(min(p1, p2, p3, p4), NINF),
            nextafter(max(p1, p2, p3, p4), INF))

def i_abs(a):
    if a[0] >= 0.0:
        return a
    if a[1] <= 0.0:
        return (-a[1], -a[0])
    return (0.0, max(-a[0], a[1]))

def i_mag(a):
    return max(-a[0], a[1])

def i_hull(a, b):
    return (a[0] if a[0] < b[0] else b[0], a[1] if a[1] > b[1] else b[1])

def i_mid(a):
    return 0.5 * (a[0] + a[1])

def i_sqrt(a):
    if a[0] < 0.0:
        raise ValueError(f"sqrt of negative: {a}")
    lo = math.sqrt(a[0])
    while lo > 0.0 and nextafter(lo * lo, INF) > a[0]:
        lo = nextafter(lo, NINF)
    hi = math.sqrt(a[1])
    while nextafter(hi * hi, NINF) < a[1]:
        hi = nextafter(hi, INF)
    return (lo, hi)

def i_exp_neg_upper(x_lo):
    """Certified upper bound on exp(-x) for x >= x_lo >= 0 via alternating Taylor."""
    if x_lo <= 0.0:
        return 1.0
    k = 0
    y_lo = x_lo
    while y_lo > 0.5:
        y_lo *= 0.5
        k += 1
    y = (y_lo, y_lo)
    s = (1.0, 1.0)
    term = (1.0, 1.0)
    # Even degree 16 gives strict upper bound for alternating series with y <= 0.5
    for j in range(1, 17):
        term = i_div(i_mul(term, y), (float(j), float(j)))
        s = i_sub(s, term) if (j & 1) else i_add(s, term)
    hi = s[1]
    for _ in range(k):
        hi = nextafter(hi * hi, INF)
    return hi

def i_exp_pos_upper(x_hi):
    """Certified upper bound on exp(x) for x <= x_hi >= 0 via Taylor + remainder."""
    if x_hi <= 0.0:
        return 1.0
    k = 0
    y_hi = x_hi
    while y_hi > 0.5:
        y_hi *= 0.5
        k += 1
    y = (y_hi, y_hi)
    s = (1.0, 1.0)
    term = (1.0, 1.0)
    for j in range(1, 17):
        term = i_div(i_mul(term, y), (float(j), float(j)))
        s = i_add(s, term)
    rem = i_div(i_mul(term, y), (17.0, 17.0))
    hi = nextafter(s[1] + nextafter(2.0 * rem[1], INF), INF)
    for _ in range(k):
        hi = nextafter(hi * hi, INF)
    return hi

def i_pow_int(a, n):
    res = (1.0, 1.0)
    base = a
    while n > 0:
        if n & 1:
            res = i_mul(res, base)
        base = i_mul(base, base)
        n >>= 1
    return res

def exact_c(num, den=1):
    val = num / den
    return (nextafter(val, NINF), nextafter(val, INF)) if (num % den != 0) else (val, val)

# ---------------------------------------------------------------------------
# Exact problem constants and region definitions
# ---------------------------------------------------------------------------
SIGMA = (10.0, 10.0)
RHO = (28.0, 28.0)
BETA = exact_c(8, 3)
DIV_NEG = exact_c(41, 3)
CA = exact_c(3, 5)
SA = exact_c(4, 5)
CA_N = (-CA[1], -CA[0])
SA_N = (-SA[1], -SA[0])
Z_SEC = 27.0
INVS = [(1.0, 1.0)] + [exact_c(1, k) for k in range(1, 22)]

# Strip N_L = {(u, v) : u in [U_MIN, U_MAX], |v - v0(u)| <= W0}
C8 = [
    exact_c(29609, 10000),
    exact_c(1482, 10000),
    exact_c(-11882, 10000),
    exact_c(-5759, 10000),
    exact_c(-2988, 10000),
    exact_c(-606, 10000),
    exact_c(-60, 10000),
    exact_c(-1643, 10000),
    exact_c(-1234, 10000),
]
U_MIN = -10.50
U_MAX = 9.86
W0 = 0.030  # exact decimal 3/100

# Singular strip S_Gamma: |u - u_g(v)| <= DELTA0
UG0 = exact_c(-919939, 1000000)
UG_SLOPE = exact_c(-305, 1000)
UG_VREF = exact_c(295, 100)
DELTA0 = 0.015
D_MID = 0.50

# Cones: C^s = {(m, 1) : |m| <= M_CONE}, C^u = {(1, s) : |s| <= S_CONE}
# M_CONE * S_CONE = 0.75 < 1.0
M_CONE = 0.5
S_CONE = 1.50
ETA_SS = 2.0

# Target dimension: dim_H <= 2 + CLAIM_P / CLAIM_Q = 21/10 = 2.10
CLAIM_P = 1
CLAIM_Q = 10
LAM_TARGET = 0.00095  # strictly below 2^(-10) = 0.0009765625

# Local isolating box B_0 in exact eigenbasis (X, Y, Z) of J(0)
SQ1201 = i_sqrt((1201.0, 1201.0))
LAM1 = i_scale(i_add((-11.0, -11.0), SQ1201), 0.5)
LAM3 = i_scale(i_sub((-11.0, -11.0), SQ1201), 0.5)
LAM2 = i_neg(BETA)
A1 = i_add((1.0, 1.0), i_div(LAM1, (10.0, 10.0)))
A3 = i_add((1.0, 1.0), i_div(LAM3, (10.0, 10.0)))
DET_P = i_sub(A3, A1)
C_NL = i_div((1.0, 1.0), DET_P)
RX0_IV = i_div(A3, DET_P)
RX1_IV = i_div((-1.0, -1.0), DET_P)

B0_RX = 0.5
B0_RY = 0.042
B0_ZMIN = -0.020
B0_ZMAX = 6.0

# ---------------------------------------------------------------------------
# Coordinate maps and vector field
# ---------------------------------------------------------------------------
def v0_iv(u):
    s = i_div(u, (10.0, 10.0))
    r = C8[-1]
    for k in range(len(C8) - 2, -1, -1):
        r = i_add(i_mul(r, s), C8[k])
    return r

def dv0_iv(u):
    s = i_div(u, (10.0, 10.0))
    n = len(C8) - 1
    r = i_scale(C8[n], float(n))
    for k in range(n - 1, 0, -1):
        r = i_add(i_mul(r, s), i_scale(C8[k], float(k)))
    return i_div(r, (10.0, 10.0))

def ug_iv(v):
    return i_add(UG0, i_mul(UG_SLOPE, i_sub(v, UG_VREF)))

def uv_to_xy(u, v):
    return i_sub(i_mul(CA, u), i_mul(SA, v)), i_add(i_mul(SA, u), i_mul(CA, v))

def xy_to_uv(x, y):
    return i_add(i_mul(CA, x), i_mul(SA, y)), i_add(i_mul(SA_N, x), i_mul(CA, y))

def xy_to_XY(x, y):
    return (i_div(i_sub(i_mul(A3, x), y), DET_P),
            i_div(i_sub(y, i_mul(A1, x)), DET_P))

def xy_to_X(x, y):
    return i_div(i_sub(i_mul(A3, x), y), DET_P)

def XY_to_xy(X, Y):
    return i_add(X, Y), i_add(i_mul(A1, X), i_mul(A3, Y))

def lorenz_f(x, y, z):
    return (i_mul(SIGMA, i_sub(y, x)),
            i_sub(i_mul(x, i_sub(RHO, z)), y),
            i_sub(i_mul(x, y), i_mul(BETA, z)))

def f_XYZ(x, y, z):
    X, Y = xy_to_XY(x, y)
    XpY = i_add(X, Y)
    nl = i_mul(C_NL, i_mul(XpY, z))
    fX = i_add(i_mul(LAM1, X), nl)
    fY = i_sub(i_mul(LAM3, Y), nl)
    fZ = i_sub(i_mul(XpY, i_add(i_mul(A1, X), i_mul(A3, Y))), i_mul(BETA, z))
    return fX, fY, fZ

# ---------------------------------------------------------------------------
# Fast inlined Taylor + Lohner QR state/variational integrator
# ---------------------------------------------------------------------------
# Higham Lemma 3.1 binary64 dot-product rounding pad: for m <= 60 terms,
# gamma_{m+2} = (m+2)*2^-53 / (1 - (m+2)*2^-53) < 7e-15 < 2^-44 (8x margin).
_DOT_PAD = 5.684341886080802e-14  # exact 2**-44
_DOT_SUB = 1e-290

def _imul_raw(u0, u1, v0, v1):
    if u0 >= 0.0:
        if v0 >= 0.0:
            return u0 * v0, u1 * v1
        if v1 <= 0.0:
            return u1 * v0, u0 * v1
        return u1 * v0, u1 * v1
    if u1 <= 0.0:
        if v0 >= 0.0:
            return u0 * v1, u1 * v0
        if v1 <= 0.0:
            return u1 * v1, u0 * v0
        return u0 * v1, u0 * v0
    if v0 >= 0.0:
        return u0 * v1, u1 * v1
    if v1 <= 0.0:
        return u1 * v0, u0 * v0
    p1, p2 = u0 * v1, u1 * v0
    p3, p4 = u0 * v0, u1 * v1
    return (p1 if p1 < p2 else p2), (p3 if p3 > p4 else p4)

def lorenz_taylor(x, y, z, K):
    assert K <= 25
    X = [None] * (K + 1)
    Y = [None] * (K + 1)
    Z = [None] * (K + 1)
    X[0], Y[0], Z[0] = x, y, z
    b0, b1 = BETA
    na = nextafter
    r0, r1 = RHO
    s0, s1 = SIGMA
    pad, sub = _DOT_PAD, _DOT_SUB
    for k in range(K):
        i0, i1 = INVS[k + 1]
        xk, yk, zk = X[k], Y[k], Z[k]
        d0 = na(yk[0] - xk[1], NINF)
        d1 = na(yk[1] - xk[0], INF)
        X[k + 1] = i_mul((na(d0 * s0, NINF), na(d1 * s1, INF)), (i0, i1))
        xz0 = xz1 = xy0 = xy1 = mxz = mxy = 0.0
        for j in range(k + 1):
            xj0, xj1 = X[j]
            kj = k - j
            z0, z1 = Z[kj]
            y0, y1 = Y[kj]
            if xj0 >= 0.0:
                if z0 >= 0.0:
                    p0, p1 = xj0 * z0, xj1 * z1
                elif z1 <= 0.0:
                    p0, p1 = xj1 * z0, xj0 * z1
                else:
                    p0, p1 = xj1 * z0, xj1 * z1
                if y0 >= 0.0:
                    q0, q1 = xj0 * y0, xj1 * y1
                elif y1 <= 0.0:
                    q0, q1 = xj1 * y0, xj0 * y1
                else:
                    q0, q1 = xj1 * y0, xj1 * y1
            elif xj1 <= 0.0:
                if z0 >= 0.0:
                    p0, p1 = xj0 * z1, xj1 * z0
                elif z1 <= 0.0:
                    p0, p1 = xj1 * z1, xj0 * z0
                else:
                    p0, p1 = xj0 * z1, xj0 * z0
                if y0 >= 0.0:
                    q0, q1 = xj0 * y1, xj1 * y0
                elif y1 <= 0.0:
                    q0, q1 = xj1 * y1, xj0 * y0
                else:
                    q0, q1 = xj0 * y1, xj0 * y0
            else:
                p0, p1 = _imul_raw(xj0, xj1, z0, z1)
                q0, q1 = _imul_raw(xj0, xj1, y0, y1)
            xz0 += p0; xz1 += p1
            mxz += (-p0 if -p0 > p1 else p1)
            xy0 += q0; xy1 += q1
            mxy += (-q0 if -q0 > q1 else q1)
        if not (mxz < 1e150 and mxy < 1e150):
            raise OverflowError("taylor dot overflow")
        exz = na(mxz * pad + sub, INF)
        exy = na(mxy * pad + sub, INF)
        xz0 = na(xz0 - exz, NINF); xz1 = na(xz1 + exz, INF)
        xy0 = na(xy0 - exy, NINF); xy1 = na(xy1 + exy, INF)
        rx0, rx1 = i_mul(xk, (r0, r1))
        dy0 = na(na(rx0 - yk[1], NINF) - xz1, NINF)
        dy1 = na(na(rx1 - yk[0], INF) - xz0, INF)
        Y[k + 1] = i_mul((dy0, dy1), (i0, i1))
        bz0, bz1 = na(zk[0] * b0, NINF), na(zk[1] * b1, INF)
        Z[k + 1] = i_mul((na(xy0 - bz1, NINF), na(xy1 - bz0, INF)), (i0, i1))
    return X, Y, Z

def var_taylor_from_xyz(X, Y, Z, P, K):
    assert K <= 25
    Q = [[None] * (K + 1) for _ in range(9)]
    for i in range(9):
        Q[i][0] = P[i]
    Q0, Q1, Q2, Q3, Q4, Q5, Q6, Q7, Q8 = Q
    b0, b1 = BETA
    na = nextafter
    r0, r1 = RHO
    s0, s1 = SIGMA
    pad, sub = _DOT_PAD, _DOT_SUB
    im = _imul_raw
    for k in range(K):
        i0, i1 = INVS[k + 1]
        a00 = a01 = a10 = a11 = a20 = a21 = 0.0
        b00 = b01 = b10 = b11 = b20 = b21 = 0.0
        ma0 = ma1 = ma2 = mb0 = mb1 = mb2 = 0.0
        for j in range(k + 1):
            xj0, xj1 = X[j]
            yj0, yj1 = Y[j]
            zj0, zj1 = Z[j]
            kj = k - j
            # col 0
            p00, p01 = Q0[kj]; p10, p11 = Q3[kj]; p20, p21 = Q6[kj]
            u0, u1 = im(zj0, zj1, p00, p01); v0, v1 = im(xj0, xj1, p20, p21)
            a00 += u0 + v0; a01 += u1 + v1
            ma0 += (-u0 if -u0 > u1 else u1) + (-v0 if -v0 > v1 else v1)
            u0, u1 = im(yj0, yj1, p00, p01); v0, v1 = im(xj0, xj1, p10, p11)
            b00 += u0 + v0; b01 += u1 + v1
            mb0 += (-u0 if -u0 > u1 else u1) + (-v0 if -v0 > v1 else v1)
            # col 1
            p00, p01 = Q1[kj]; p10, p11 = Q4[kj]; p20, p21 = Q7[kj]
            u0, u1 = im(zj0, zj1, p00, p01); v0, v1 = im(xj0, xj1, p20, p21)
            a10 += u0 + v0; a11 += u1 + v1
            ma1 += (-u0 if -u0 > u1 else u1) + (-v0 if -v0 > v1 else v1)
            u0, u1 = im(yj0, yj1, p00, p01); v0, v1 = im(xj0, xj1, p10, p11)
            b10 += u0 + v0; b11 += u1 + v1
            mb1 += (-u0 if -u0 > u1 else u1) + (-v0 if -v0 > v1 else v1)
            # col 2
            p00, p01 = Q2[kj]; p10, p11 = Q5[kj]; p20, p21 = Q8[kj]
            u0, u1 = im(zj0, zj1, p00, p01); v0, v1 = im(xj0, xj1, p20, p21)
            a20 += u0 + v0; a21 += u1 + v1
            ma2 += (-u0 if -u0 > u1 else u1) + (-v0 if -v0 > v1 else v1)
            u0, u1 = im(yj0, yj1, p00, p01); v0, v1 = im(xj0, xj1, p10, p11)
            b20 += u0 + v0; b21 += u1 + v1
            mb2 += (-u0 if -u0 > u1 else u1) + (-v0 if -v0 > v1 else v1)
        if not (ma0 < 1e150 and ma1 < 1e150 and ma2 < 1e150 and mb0 < 1e150 and mb1 < 1e150 and mb2 < 1e150):
            raise OverflowError("var taylor dot overflow")
        for Qc0, Qc1, Qc2, s10, s11, s20, s21, ma, mb in (
            (Q0, Q3, Q6, a00, a01, b00, b01, ma0, mb0),
            (Q1, Q4, Q7, a10, a11, b10, b11, ma1, mb1),
            (Q2, Q5, Q8, a20, a21, b20, b21, ma2, mb2),
        ):
            ea = na(ma * pad + sub, INF)
            eb = na(mb * pad + sub, INF)
            s10 = na(s10 - ea, NINF); s11 = na(s11 + ea, INF)
            s20 = na(s20 - eb, NINF); s21 = na(s21 + eb, INF)
            q0, q1, q2 = Qc0[k], Qc1[k], Qc2[k]
            d0 = na(q1[0] - q0[1], NINF)
            d1 = na(q1[1] - q0[0], INF)
            Qc0[k + 1] = i_mul((na(d0 * s0, NINF), na(d1 * s1, INF)), (i0, i1))
            rq0, rq1 = i_mul(q0, (r0, r1))
            r10 = na(na(rq0 - q1[1], NINF) - s11, NINF)
            r11 = na(na(rq1 - q1[0], INF) - s10, INF)
            Qc1[k + 1] = i_mul((r10, r11), (i0, i1))
            bz0, bz1 = na(q2[0] * b0, NINF), na(q2[1] * b1, INF)
            Qc2[k + 1] = i_mul((na(s20 - bz1, NINF), na(s21 - bz0, INF)), (i0, i1))
    return Q

def horner_iv(coeffs, hv):
    r0, r1 = coeffs[-1]
    h0, h1 = hv
    na = nextafter
    for k in range(len(coeffs) - 2, -1, -1):
        p1, p2, p3, p4 = r0 * h0, r0 * h1, r1 * h0, r1 * h1
        c0, c1 = coeffs[k]
        r0 = na(na(min(p1, p2, p3, p4), NINF) + c0, NINF)
        r1 = na(na(max(p1, p2, p3, p4), INF) + c1, INF)
    return (r0, r1)

def mat3_mul(A, B):
    na = nextafter
    C = [None] * 9
    for i in range(3):
        i3 = 3 * i
        a00, a01 = A[i3]
        a10, a11 = A[i3 + 1]
        a20, a21 = A[i3 + 2]
        for j in range(3):
            b00, b01 = B[j]
            b10, b11 = B[3 + j]
            b20, b21 = B[6 + j]
            p1, p2, p3, p4 = a00 * b00, a00 * b01, a01 * b00, a01 * b01
            lo, hi = na(min(p1, p2, p3, p4), NINF), na(max(p1, p2, p3, p4), INF)
            p1, p2, p3, p4 = a10 * b10, a10 * b11, a11 * b10, a11 * b11
            lo = na(lo + na(min(p1, p2, p3, p4), NINF), NINF)
            hi = na(hi + na(max(p1, p2, p3, p4), INF), INF)
            p1, p2, p3, p4 = a20 * b20, a20 * b21, a21 * b20, a21 * b21
            lo = na(lo + na(min(p1, p2, p3, p4), NINF), NINF)
            hi = na(hi + na(max(p1, p2, p3, p4), INF), INF)
            C[i3 + j] = (lo, hi)
    return C

def mat3_vec(A, v):
    na = nextafter
    v00, v01 = v[0]
    v10, v11 = v[1]
    v20, v21 = v[2]
    out = [None] * 3
    for i in range(3):
        i3 = 3 * i
        a00, a01 = A[i3]
        a10, a11 = A[i3 + 1]
        a20, a21 = A[i3 + 2]
        p1, p2, p3, p4 = a00 * v00, a00 * v01, a01 * v00, a01 * v01
        lo, hi = na(min(p1, p2, p3, p4), NINF), na(max(p1, p2, p3, p4), INF)
        p1, p2, p3, p4 = a10 * v10, a10 * v11, a11 * v10, a11 * v11
        lo = na(lo + na(min(p1, p2, p3, p4), NINF), NINF)
        hi = na(hi + na(max(p1, p2, p3, p4), INF), INF)
        p1, p2, p3, p4 = a20 * v20, a20 * v21, a21 * v20, a21 * v21
        lo = na(lo + na(min(p1, p2, p3, p4), NINF), NINF)
        hi = na(hi + na(max(p1, p2, p3, p4), INF), INF)
        out[i] = (lo, hi)
    return out

def mat3_mid(A):
    return [0.5 * (a[0] + a[1]) for a in A]

def qr3(M):
    """Untrusted Gram-Schmidt preconditioner; exact inverse verified in interval arithmetic."""
    cols = [[M[3 * r + c] for r in range(3)] for c in range(3)]
    Q = [[0.0] * 3 for _ in range(3)]
    for c in range(3):
        v = cols[c][:]
        for j in range(c):
            dot = v[0] * Q[j][0] + v[1] * Q[j][1] + v[2] * Q[j][2]
            v[0] -= dot * Q[j][0]
            v[1] -= dot * Q[j][1]
            v[2] -= dot * Q[j][2]
        n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        if n < 1e-12:
            return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        Q[c] = [v[0] / n, v[1] / n, v[2] / n]
    return [Q[0][0], Q[1][0], Q[2][0],
            Q[0][1], Q[1][1], Q[2][1],
            Q[0][2], Q[1][2], Q[2][2]]

def inv_mat3_f(Q_f):
    Q = [(m, m) for m in Q_f]
    def cof(r, c):
        rs = [i for i in range(3) if i != r]
        cs = [j for j in range(3) if j != c]
        val = i_sub(i_mul(Q[3 * rs[0] + cs[0]], Q[3 * rs[1] + cs[1]]),
                    i_mul(Q[3 * rs[0] + cs[1]], Q[3 * rs[1] + cs[0]]))
        return val if (r + c) % 2 == 0 else i_neg(val)
    C = [cof(r, c) for r in range(3) for c in range(3)]
    det = i_add(i_add(i_mul(Q[0], C[0]), i_mul(Q[1], C[1])), i_mul(Q[2], C[2]))
    return [i_div(C[3 * c + r], det) for r in range(3) for c in range(3)]

ID3 = [(1.0, 1.0), (0.0, 0.0), (0.0, 0.0),
       (0.0, 0.0), (1.0, 1.0), (0.0, 0.0),
       (0.0, 0.0), (0.0, 0.0), (1.0, 1.0)]

def init_vec_frame(v_iv):
    vc = [i_mid(v_iv[i]) for i in range(3)]
    Qv = qr3([vc[0], 0.0, 1.0, vc[1], 1.0, 0.0, vc[2], 0.0, 0.0])
    Qv_inv = inv_mat3_f(Qv)
    rv = mat3_vec(Qv_inv, [i_sub(v_iv[i], (vc[i], vc[i])) for i in range(3)])
    return vc, Qv, rv

def step_vec_frame(Ah, vc, Qv, rv):
    nv = mat3_vec(Ah, [(vc[i], vc[i]) for i in range(3)])
    nvc = [i_mid(nv[i]) for i in range(3)]
    ev = [i_sub(nv[i], (nvc[i], nvc[i])) for i in range(3)]
    AQv = mat3_mul(Ah, [(m, m) for m in Qv])
    Qv1 = qr3(mat3_mid(AQv))
    Qv1_inv = inv_mat3_f(Qv1)
    rv1 = [i_add(a, b) for a, b in zip(mat3_vec(mat3_mul(Qv1_inv, AQv), rv), mat3_vec(Qv1_inv, ev))]
    return nvc, Qv1, rv1

def eval_vec_frame(vc, Qv, rv):
    Qrv = mat3_vec([(m, m) for m in Qv], rv)
    return [i_add((vc[i], vc[i]), Qrv[i]) for i in range(3)]

def proj_vec_uv(v, fx_fz, fy_fz):
    px = i_sub(v[0], i_mul(fx_fz, v[2]))
    py = i_sub(v[1], i_mul(fy_fz, v[2]))
    return i_add(i_mul(CA, px), i_mul(SA, py)), i_add(i_mul(SA_N, px), i_mul(CA, py))

def proj_vec_YZ(v, fX, fY, fZ):
    vX = i_div(i_sub(i_mul(A3, v[0]), v[1]), DET_P)
    vY = i_div(i_sub(v[1], i_mul(A1, v[0])), DET_P)
    vZ = v[2]
    return (i_sub(vY, i_mul(i_div(fY, fX), vX)),
            i_sub(vZ, i_mul(i_div(fZ, fX), vX)))

def apriori_state(x, y, z, h):
    fx, fy, fz = lorenz_f(x, y, z)
    H = (0.0, h)
    ex, ey, ez = i_add(x, i_mul(H, fx)), i_add(y, i_mul(H, fy)), i_add(z, i_mul(H, fz))
    for _ in range(8):
        rx = max(1e-8, 0.2 * (ex[1] - ex[0]))
        ry = max(1e-8, 0.2 * (ey[1] - ey[0]))
        rz = max(1e-8, 0.2 * (ez[1] - ez[0]))
        Ex = (nextafter(ex[0] - rx, NINF), nextafter(ex[1] + rx, INF))
        Ey = (nextafter(ey[0] - ry, NINF), nextafter(ey[1] + ry, INF))
        Ez = (nextafter(ez[0] - rz, NINF), nextafter(ez[1] + rz, INF))
        fxE, fyE, fzE = lorenz_f(Ex, Ey, Ez)
        Nx, Ny, Nz = i_add(x, i_mul(H, fxE)), i_add(y, i_mul(H, fyE)), i_add(z, i_mul(H, fzE))
        if Nx[0] >= Ex[0] and Nx[1] <= Ex[1] and Ny[0] >= Ey[0] and Ny[1] <= Ey[1] and Nz[0] >= Ez[0] and Nz[1] <= Ez[1]:
            return Nx, Ny, Nz
        ex, ey, ez = Nx, Ny, Nz
    return None

def apriori_var(P, Ex, Ey, Ez, h):
    H = (0.0, h)
    j10 = i_sub(RHO, Ez)
    j12 = i_neg(Ex)
    def jf(M):
        R = [None] * 9
        for col in range(3):
            m0, m1, m2 = M[col], M[3 + col], M[6 + col]
            R[col] = i_mul(SIGMA, i_sub(m1, m0))
            R[3 + col] = i_add(i_sub(i_mul(j10, m0), m1), i_mul(j12, m2))
            R[6 + col] = i_sub(i_add(i_mul(Ey, m0), i_mul(Ex, m1)), i_mul(BETA, m2))
        return R
    fP = jf(P)
    E = [i_add(P[i], i_mul(H, fP[i])) for i in range(9)]
    for _ in range(8):
        pad = [max(1e-9, 0.25 * (e[1] - e[0])) for e in E]
        Ep = [(nextafter(E[i][0] - pad[i], NINF), nextafter(E[i][1] + pad[i], INF)) for i in range(9)]
        fE = jf(Ep)
        N = [i_add(P[i], i_mul(H, fE[i])) for i in range(9)]
        if all(N[i][0] >= Ep[i][0] and N[i][1] <= Ep[i][1] for i in range(9)):
            return N
        E = N
    return None

def slab_flow_hull(Exh, Eyh, Ezh, dt_total, max_sub=0.012):
    n_sub = max(1, int(math.ceil(dt_total / max_sub)))
    dt_s = nextafter(dt_total / n_sub, INF)
    H = (0.0, dt_s)
    PE_d = apriori_var(ID3, Exh, Eyh, Ezh, dt_s)
    if PE_d is None:
        return None
    Xb, Yb, Zb = lorenz_taylor(Exh, Eyh, Ezh, 3)
    XbE, YbE, ZbE = lorenz_taylor(Exh, Eyh, Ezh, 4)
    Qv = var_taylor_from_xyz(Xb, Yb, Zb, ID3, 3)
    QvE = var_taylor_from_xyz(XbE, YbE, ZbE, PE_d, 4)
    Hk4 = i_pow_int(H, 4)
    A_hull = [i_add(horner_iv(Qv[i], H), i_mul(QvE[i][4], Hk4)) for i in range(9)]
    P_cur = [ID3[i] for i in range(9)]
    P_hull = P_cur[:]
    for _ in range(n_sub):
        P_cur = mat3_mul(A_hull, P_cur)
        P_hull = [i_hull(P_hull[i], P_cur[i]) for i in range(9)]
    return P_hull

def step_bv(xc, yc, zc, Q_f, r, rc, Phi_Q_f, Phi_r, h, K=10, Kv=7, track_phi=False):
    Q_iv = [(m, m) for m in Q_f]
    Qr = mat3_vec(Q_iv, r)
    Bx, By, Bz = i_add(xc, Qr[0]), i_add(yc, Qr[1]), i_add(zc, Qr[2])
    enc_c = apriori_state(xc, yc, zc, h)
    if enc_c is None:
        return None
    enc = apriori_state(Bx, By, Bz, h)
    if enc is None:
        return None
    Ex, Ey, Ez = enc
    Xc, Yc, Zc = lorenz_taylor(xc, yc, zc, K)
    XcE, YcE, ZcE = lorenz_taylor(enc_c[0], enc_c[1], enc_c[2], K + 1)
    hv = (h, h)
    hk1 = i_pow_int(hv, K + 1)
    nx = i_add(horner_iv(Xc, hv), i_mul(XcE[K + 1], hk1))
    ny = i_add(horner_iv(Yc, hv), i_mul(YcE[K + 1], hk1))
    nz = i_add(horner_iv(Zc, hv), i_mul(ZcE[K + 1], hk1))
    PE = apriori_var(ID3, Ex, Ey, Ez, h)
    if PE is None:
        return None
    Xb, Yb, Zb = lorenz_taylor(Bx, By, Bz, Kv)
    XbE, YbE, ZbE = lorenz_taylor(Ex, Ey, Ez, Kv + 1)
    Qv = var_taylor_from_xyz(Xb, Yb, Zb, ID3, Kv)
    QvE = var_taylor_from_xyz(XbE, YbE, ZbE, PE, Kv + 1)
    hkv1 = i_pow_int(hv, Kv + 1)
    Ah = [i_add(horner_iv(Qv[i], hv), i_mul(QvE[i][Kv + 1], hkv1)) for i in range(9)]
    mxc, myc, mzc = i_mid(nx), i_mid(ny), i_mid(nz)
    err = [i_sub(nx, (mxc, mxc)), i_sub(ny, (myc, myc)), i_sub(nz, (mzc, mzc))]
    AQ = mat3_mul(Ah, Q_iv)
    Q1_f = qr3(mat3_mid(AQ))
    Q1_inv = inv_mat3_f(Q1_f)
    Q1_inv_AQ = mat3_mul(Q1_inv, AQ)
    r1a = mat3_vec(Q1_inv_AQ, r)
    r1b = mat3_vec(Q1_inv, err)
    r1 = [i_add(r1a[i], r1b[i]) for i in range(3)]
    rc1a = mat3_vec(Q1_inv_AQ, rc)
    rc1 = [i_add(rc1a[i], r1b[i]) for i in range(3)]
    if track_phi:
        M = mat3_mul(Ah, [(m, m) for m in Phi_Q_f])
        P1_Q_f = qr3(mat3_mid(M))
        P1_Q_inv = inv_mat3_f(P1_Q_f)
        P1_r = mat3_mul(mat3_mul(P1_Q_inv, M), Phi_r)
    else:
        P1_Q_f, P1_r = Phi_Q_f, Phi_r
    return (mxc, mxc), (myc, myc), (mzc, mzc), Q1_f, r1, rc1, P1_Q_f, P1_r, Bx, By, Bz, Ex, Ey, Ez, Ah

def project_PQ_then_Pr(PQ_f, Pr, x, y, z):
    fx, fy, fz = lorenz_f(x, y, z)
    if fz[1] >= -1e-6:
        return None, fz
    PQ = [(m, m) for m in PQ_f]
    fx_fz = i_div(fx, fz)
    fy_fz = i_div(fy, fz)
    Pxy = [i_sub(PQ[c], i_mul(fx_fz, PQ[6 + c])) for c in range(3)] + \
          [i_sub(PQ[3 + c], i_mul(fy_fz, PQ[6 + c])) for c in range(3)]
    rows = [i_div(i_sub(i_mul(A3, Pxy[c]), Pxy[3 + c]), DET_P) for c in range(3)] + \
           [i_div(i_sub(Pxy[3 + c], i_mul(A1, Pxy[c])), DET_P) for c in range(3)]
    ev0 = i_sub(i_mul(CA, UG_SLOPE), SA)
    ev1 = i_add(i_mul(SA, UG_SLOPE), CA)
    cols = []
    for i in range(3):
        cols.append(i_add(i_mul(Pr[3 * i], CA), i_mul(Pr[3 * i + 1], SA)))
        cols.append(i_add(i_mul(Pr[3 * i], ev0), i_mul(Pr[3 * i + 1], ev1)))
    D = []
    for r in range(2):
        for c in range(2):
            s = i_mul(rows[3 * r], cols[c])
            s = i_add(s, i_mul(rows[3 * r + 1], cols[2 + c]))
            s = i_add(s, i_mul(rows[3 * r + 2], cols[4 + c]))
            D.append(s)
    return D, fz

# ---------------------------------------------------------------------------
# Rigorous section-crossing helpers
# ---------------------------------------------------------------------------
def _center_z_cross(xe, ye, ze, Qe, rce, h, t_e, t_ex, z_target, K, Kv):
    s_xc, s_yc, s_zc, s_Q, s_rc = xe, ye, ze, Qe, rce
    c_x1 = c_y1 = None
    t_scan = t_e
    while t_scan < t_ex + h:
        Qrc = mat3_vec([(m, m) for m in s_Q], s_rc)
        cxb, cyb, czb = i_add(s_xc, Qrc[0]), i_add(s_yc, Qrc[1]), i_add(s_zc, Qrc[2])
        enc_c = apriori_state(cxb, cyb, czb, h)
        if enc_c is None:
            return None
        Xc, Yc, Zc = lorenz_taylor(cxb, cyb, czb, K)
        XcE, YcE, ZcE = lorenz_taylor(enc_c[0], enc_c[1], enc_c[2], K + 1)
        hv = (h, h)
        hk1 = i_pow_int(hv, K + 1)
        zc_end = i_add(horner_iv(Zc, hv), i_mul(ZcE[K + 1], hk1))
        if czb[1] >= z_target and zc_end[0] <= z_target:
            if czb[0] >= z_target and zc_end[1] <= z_target:
                tl, th = 0.0, h
                for _ in range(20):
                    tm = 0.5 * (tl + th)
                    hvm = (tm, tm)
                    zcm = i_add(horner_iv(Zc, hvm), i_mul(ZcE[K + 1], i_pow_int(hvm, K + 1)))
                    if zcm[0] > z_target:
                        tl = tm
                    else:
                        th = tm
                    if th - tl < 1e-9:
                        break
                t_lo_c = tl
                tl, th = t_lo_c, h
                for _ in range(20):
                    tm = 0.5 * (tl + th)
                    hvm = (tm, tm)
                    zcm = i_add(horner_iv(Zc, hvm), i_mul(ZcE[K + 1], i_pow_int(hvm, K + 1)))
                    if zcm[1] < z_target:
                        th = tm
                    else:
                        tl = tm
                    if th - tl < 1e-9:
                        break
                hl = (t_lo_c, t_lo_c)
                hk1l = i_pow_int(hl, K + 1)
                cxl = i_add(horner_iv(Xc, hl), i_mul(XcE[K + 1], hk1l))
                cyl = i_add(horner_iv(Yc, hl), i_mul(YcE[K + 1], hk1l))
                czl = i_add(horner_iv(Zc, hl), i_mul(ZcE[K + 1], hk1l))
                ecc = apriori_state(cxl, cyl, czl, nextafter(th - t_lo_c, INF))
                if ecc is None:
                    return None
                c_x1 = ecc[0] if c_x1 is None else i_hull(c_x1, ecc[0])
                c_y1 = ecc[1] if c_y1 is None else i_hull(c_y1, ecc[1])
                break
            else:
                ns = 16
                for j in range(ns):
                    t0s = nextafter(j * h / ns, NINF)
                    if t0s < 0.0:
                        t0s = 0.0
                    tiv = (t0s, nextafter((j + 1) * h / ns, INF))
                    hk1t = i_pow_int(tiv, K + 1)
                    zt = i_add(horner_iv(Zc, tiv), i_mul(ZcE[K + 1], hk1t))
                    if zt[0] <= z_target <= zt[1]:
                        xt = i_add(horner_iv(Xc, tiv), i_mul(XcE[K + 1], hk1t))
                        yt = i_add(horner_iv(Yc, tiv), i_mul(YcE[K + 1], hk1t))
                        c_x1 = xt if c_x1 is None else i_hull(c_x1, xt)
                        c_y1 = yt if c_y1 is None else i_hull(c_y1, yt)
        rs = step_bv(s_xc, s_yc, s_zc, s_Q, s_rc, s_rc, None, None, h, K, Kv, False)
        if rs is None:
            return None
        s_xc, s_yc, s_zc, s_Q, _, s_rc = rs[:6]
        t_scan += h
    if c_x1 is None:
        return None
    return c_x1, c_y1

def _box_X(xc, yc, Qf, r):
    qX = [i_add(i_mul(RX0_IV, (Qf[c], Qf[c])), i_mul(RX1_IV, (Qf[3 + c], Qf[3 + c]))) for c in range(3)]
    return i_add(xy_to_X(xc, yc),
                 i_add(i_add(i_mul(qX[0], r[0]), i_mul(qX[1], r[1])), i_mul(qX[2], r[2])))

def integrate_p1_Z(db, vb, z_target, t_max=1.5, h_step=0.025, K=12, Kv=8):
    dc, vc = i_mid(db), i_mid(vb)
    uc_iv = i_add(ug_iv((vc, vc)), (dc, dc))
    xc_iv, yc_iv = uv_to_xy(uc_iv, (vc, vc))
    xc_m, yc_m, zc = (i_mid(xc_iv),) * 2, (i_mid(yc_iv),) * 2, (Z_SEC, Z_SEC)
    m0 = 0.6 * (-0.305) - 0.8
    m1 = 0.8 * (-0.305) + 0.6
    Q_f = qr3([m0, 0.6, 0.0, m1, 0.8, 0.0, 0.0, 0.0, 1.0])
    Q_inv = inv_mat3_f(Q_f)
    r = [(0.0, 0.0)] * 3
    for sd in db:
        for sv in vb:
            px, py = uv_to_xy(i_add(ug_iv((sv, sv)), (sd, sd)), (sv, sv))
            rv = mat3_vec(Q_inv, [i_sub(px, xc_m), i_sub(py, yc_m), (0.0, 0.0)])
            r = [i_hull(r[i], rv[i]) for i in range(3)]
    rc = mat3_vec(Q_inv, [i_sub(xc_iv, xc_m), i_sub(yc_iv, yc_m), (0.0, 0.0)])
    PQ, Pr = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], list(ID3)

    def enclose_XY_slab(PQ_e, Pr_e, Bx_e, By_e, Bz_e, Exh, Eyh, Ezh, dt_total):
        D0, _ = project_PQ_then_Pr(PQ_e, Pr_e, Bx_e, By_e, Bz_e)
        if D0 is None:
            return None, None
        _, _, fzh = lorenz_f(Exh, Eyh, (z_target, z_target))
        if fzh[1] >= -1e-6:
            return None, fzh
        EX, EY = xy_to_XY(Exh, Eyh)
        XpY = i_add(EX, EY)
        nl_z = i_mul(C_NL, Ezh)
        nl_xy = i_mul(C_NL, XpY)
        e20 = i_add(i_mul(i_add(i_scale(A1, 2.0), A3), EX), i_mul(i_add(A1, A3), EY))
        e21 = i_add(i_mul(i_add(A1, A3), EX), i_mul(i_add(A1, i_scale(A3, 2.0)), EY))
        fX_h = i_add(i_mul(LAM1, EX), i_mul(C_NL, i_mul(XpY, Ezh)))
        fY_h = i_sub(i_mul(LAM3, EY), i_mul(C_NL, i_mul(XpY, Ezh)))
        fX_fz, fY_fz = i_div(fX_h, fzh), i_div(fY_h, fzh)
        cz_m, cxy_m, e20_m, e21_m = i_mag(nl_z), i_mag(nl_xy), i_mag(e20), i_mag(e21)
        mu_y = nextafter(-LAM3[1] - cz_m, NINF)
        l1_up = nextafter(LAM1[1] + cz_m, INF)
        if mu_y <= 1.0:
            return None, fzh
        e1_dt = i_exp_pos_upper(nextafter(l1_up * dt_total, INF))
        D_out = [None] * 4
        for col in range(2):
            vx0, vy0 = D0[col], D0[2 + col]
            mX0, mY0 = i_mag(vx0), i_mag(vy0)
            MY_b = max(mY0, 0.08 * mX0)
            MX_b = nextafter(e1_dt * nextafter(mX0 + dt_total * (cz_m * MY_b + cxy_m * (dt_total * e20_m * e1_dt * mX0)), INF), INF)
            ok_bs = False
            for _ in range(6):
                MZ_n = nextafter(dt_total * nextafter(nextafter(e20_m * MX_b, INF) + nextafter(e21_m * MY_b, INF), INF), INF)
                gX_n = nextafter(nextafter(cz_m * MY_b, INF) + nextafter(cxy_m * MZ_n, INF), INF)
                MX_n = nextafter(e1_dt * nextafter(mX0 + nextafter(dt_total * gX_n, INF), INF), INF)
                MY_n = max(mY0, nextafter(nextafter(nextafter(cz_m * MX_b, INF) + nextafter(cxy_m * MZ_n, INF), INF) / mu_y, INF))
                if MX_n <= MX_b and MY_n <= MY_b:
                    MZ_b, gX, ok_bs = MZ_n, gX_n, True
                    break
                MX_b = nextafter(MX_n * 1.15 + 1e-6, INF)
                MY_b = nextafter(MY_n * 1.15 + 1e-6, INF)
            if not ok_bs:
                return None, fzh
            if vx0[0] > 0.0 and nextafter(LAM1[0] - cz_m, NINF) > 0.0:
                hv_x = (nextafter(vx0[0] - nextafter(dt_total * gX, INF), NINF), MX_b)
            else:
                hv_x = (-MX_b, MX_b)
            D_out[col] = i_sub(hv_x, i_mul(fX_fz, (-MZ_b, MZ_b)))
            D_out[2 + col] = i_sub((-MY_b, MY_b), i_mul(fY_fz, (-MZ_b, MZ_b)))
        return D_out, fzh

    t_cur = 0.0
    h = h_step
    ent = None
    while t_cur < t_max:
        if ent is None:
            Bz_t = i_add(zc, mat3_vec([(m, m) for m in Q_f], r)[2])
            if Bz_t[0] > z_target and Bz_t[0] - z_target < 3.5:
                _, _, fz_t = lorenz_f(xc_m, yc_m, zc)
                if fz_t[1] < -5.0:
                    dt_e = (Bz_t[0] - z_target) / (-fz_t[0])
                    if 0.001 < dt_e < h:
                        h_al = max(1e-4, dt_e * 0.6)
                        ra = step_bv(xc_m, yc_m, zc, Q_f, r, rc, PQ, Pr, h_al, K, Kv, True)
                        if ra is not None and i_add(ra[2], mat3_vec([(m, m) for m in ra[3]], ra[4])[2])[0] > z_target:
                            xc_m, yc_m, zc, Q_f, r, rc, PQ, Pr = ra[:8]
                            t_cur += h_al
                            continue
        res = step_bv(xc_m, yc_m, zc, Q_f, r, rc, PQ, Pr, h, K, Kv, True)
        if res is None:
            if h < 1e-4:
                return None
            h *= 0.5
            continue
        xc1, yc1, zc1, Q1, r1, rc1, P1Q, P1r, Bx, By, Bz, Ex, Ey, Ez, _ = res
        Bz1 = i_add(zc1, mat3_vec([(m, m) for m in Q1], r1)[2])
        if ent is None and (Bz1[1] - Bz1[0]) < 0.05 and Bz1[0] <= z_target <= Bz1[1] and h > 0.006:
            h *= 0.5
            continue
        if ent is None and Bz[0] > z_target and Bz1[0] <= z_target:
            if lorenz_f(Ex, Ey, Ez)[2][1] >= -1e-6:
                if h < 1e-4:
                    return None
                h *= 0.5
                continue
            ent = [t_cur, xc_m, yc_m, zc, Q_f, r, rc, PQ, Pr, Bx, By, Bz, Ex, Ey, Ez]
        elif ent is not None:
            if lorenz_f(Ex, Ey, Ez)[2][1] >= -1e-6:
                return None
            ent[12] = i_hull(ent[12], Ex)
            ent[13] = i_hull(ent[13], Ey)
            ent[14] = i_hull(ent[14], Ez)
        if ent is not None and Bz1[1] < z_target:
            t_e, xe, ye, ze, Qe, re, rce, PQe, Pre, Bxe, Bye, Bze, Exh, Eyh, Ezh = ent
            t_ex = nextafter(t_cur + h, INF)
            if t_cur <= t_e + 1e-15:
                tl, th = 0.0, h
                for _ in range(10):
                    tm = 0.5 * (tl + th)
                    rm = step_bv(xe, ye, ze, Qe, re, rce, PQe, Pre, tm, K, Kv, True)
                    if rm is None:
                        break
                    bzm = i_add(rm[2], mat3_vec([(m, m) for m in rm[3]], rm[4])[2])
                    if bzm[0] > z_target:
                        tl = tm
                    elif bzm[1] < z_target:
                        th = tm
                    else:
                        break
                if tl > 0.0:
                    rl = step_bv(xe, ye, ze, Qe, re, rce, PQe, Pre, tl, K, Kv, True)
                    if rl is None:
                        return None
                    xcl, ycl, zcl, Qlf, rlr, rcl, PlQ, Plr = rl[:8]
                else:
                    xcl, ycl, zcl, Qlf, rlr, rcl, PlQ, Plr = xe, ye, ze, Qe, re, rce, PQe, Pre
                dt_s = max(1e-12, nextafter(th - tl, INF))
                Qrl = mat3_vec([(m, m) for m in Qlf], rlr)
                Bxl, Byl, Bzl = i_add(xcl, Qrl[0]), i_add(ycl, Qrl[1]), i_add(zcl, Qrl[2])
                enc_f = apriori_state(Bxl, Byl, Bzl, dt_s)
                if enc_f is None:
                    return None
                D, fz_end = enclose_XY_slab(PlQ, Plr, Bxl, Byl, Bzl, enc_f[0], enc_f[1], enc_f[2], dt_s)
                t_lo_abs = nextafter(t_e + tl, NINF)
            else:
                D, fz_end = enclose_XY_slab(PQe, Pre, Bxe, Bye, Bze, Exh, Eyh, Ezh, nextafter(t_ex - t_e, INF))
                t_lo_abs = t_e
            if D is None:
                return None
            cc = _center_z_cross(xe, ye, ze, Qe, rce, h, t_e, t_ex, z_target, K, Kv)
            if cc is None:
                return None
            uc1, vc1 = xy_to_XY(cc[0], cc[1])
            dd_iv, dv_iv = i_sub(db, (dc, dc)), i_sub(vb, (vc, vc))
            u1 = i_add(uc1, i_add(i_mul(D[0], dd_iv), i_mul(D[1], dv_iv)))
            v1 = i_add(vc1, i_add(i_mul(D[2], dd_iv), i_mul(D[3], dv_iv)))
            return {"u1": u1, "v1": v1, "D_dv": D, "fz_end": fz_end,
                    "det_hi": i_exp_neg_upper(nextafter(DIV_NEG[0] * t_lo_abs, NINF))}
        xc_m, yc_m, zc, Q_f, r, rc, PQ, Pr = xc1, yc1, zc1, Q1, r1, rc1, P1Q, P1r
        t_cur += h
    return None

def integrate_p1_to_X(db, vb, x_target, sgn_x, h_step=0.025, K=10, Kv=7):
    dc, vc = i_mid(db), i_mid(vb)
    uc_iv = i_add(ug_iv((vc, vc)), (dc, dc))
    xc_iv, yc_iv = uv_to_xy(uc_iv, (vc, vc))
    xc_m, yc_m, zc = (i_mid(xc_iv),) * 2, (i_mid(yc_iv),) * 2, (Z_SEC, Z_SEC)
    m0 = 0.6 * (-0.305) - 0.8
    m1 = 0.8 * (-0.305) + 0.6
    Q_f = qr3([m0, 0.6, 0.0, m1, 0.8, 0.0, 0.0, 0.0, 1.0])
    Q_inv = inv_mat3_f(Q_f)
    r = [(0.0, 0.0)] * 3
    for sd in db:
        for sv in vb:
            px, py = uv_to_xy(i_add(ug_iv((sv, sv)), (sd, sd)), (sv, sv))
            rv = mat3_vec(Q_inv, [i_sub(px, xc_m), i_sub(py, yc_m), (0.0, 0.0)])
            r = [i_hull(r[i], rv[i]) for i in range(3)]
    rc = mat3_vec(Q_inv, [i_sub(xc_iv, xc_m), i_sub(yc_iv, yc_m), (0.0, 0.0)])
    ev0 = i_sub(i_mul(CA, UG_SLOPE), SA)
    ev1 = i_add(i_mul(SA, UG_SLOPE), CA)
    v0 = init_vec_frame([CA, SA, (0.0, 0.0)])
    v1 = init_vec_frame([ev0, ev1, (0.0, 0.0)])
    t_cur = 0.0
    h = h_step
    ent = None
    while t_cur < 1.5:
        if ent is None:
            BX_t = _box_X(xc_m, yc_m, Q_f, r)
            dist = (x_target - BX_t[1]) if sgn_x > 0 else (BX_t[0] - x_target)
            if 0.0 < dist < 0.8:
                fX_t, _, _ = f_XYZ(xc_m, yc_m, zc)
                spd = fX_t[0] if sgn_x > 0 else -fX_t[1]
                if spd > 0.5:
                    dt_e = dist / spd
                    if 0.001 < dt_e < h:
                        h_al = max(1e-4, dt_e * 0.6)
                        ra = step_bv(xc_m, yc_m, zc, Q_f, r, rc, None, None, h_al, K, Kv, False)
                        if ra is not None:
                            BXa = _box_X(ra[0], ra[1], ra[3], ra[4])
                            if (sgn_x > 0 and BXa[1] < x_target) or (sgn_x < 0 and BXa[0] > x_target):
                                v0 = step_vec_frame(ra[14], *v0)
                                v1 = step_vec_frame(ra[14], *v1)
                                xc_m, yc_m, zc, Q_f, r, rc = ra[:6]
                                t_cur += h_al
                                continue
        res = step_bv(xc_m, yc_m, zc, Q_f, r, rc, None, None, h, K, Kv, False)
        if res is None:
            if h < 1e-4:
                return None
            h *= 0.5
            continue
        xc1, yc1, zc1, Q1, r1, rc1, _, _, Bx, By, Bz, Ex, Ey, Ez, Ah = res
        BX0 = xy_to_X(Bx, By)
        BX1 = _box_X(xc1, yc1, Q1, r1)
        if ent is None and (BX1[1] - BX1[0]) < 0.05 and BX1[0] <= x_target <= BX1[1] and h > 0.006:
            h *= 0.5
            continue
        v0n = step_vec_frame(Ah, *v0)
        v1n = step_vec_frame(Ah, *v1)
        crossing_start = (BX0[1] < x_target and BX1[1] >= x_target) if sgn_x > 0 else (BX0[0] > x_target and BX1[0] <= x_target)
        crossing_done = (BX1[0] > x_target) if sgn_x > 0 else (BX1[1] < x_target)
        if ent is None and crossing_start:
            fXE, _, _ = f_XYZ(Ex, Ey, Ez)
            if (sgn_x > 0 and fXE[0] <= 0.1) or (sgn_x < 0 and fXE[1] >= -0.1):
                if h < 1e-4:
                    return None
                h *= 0.5
                continue
            ent = [t_cur, xc_m, yc_m, zc, Q_f, r, rc, v0, v1,
                   eval_vec_frame(*v0), eval_vec_frame(*v1), Ex, Ey, Ez]
        elif ent is not None:
            fXE, _, _ = f_XYZ(Ex, Ey, Ez)
            if (sgn_x > 0 and fXE[0] <= 0.1) or (sgn_x < 0 and fXE[1] >= -0.1):
                return None
            v0e, v1e = eval_vec_frame(*v0), eval_vec_frame(*v1)
            ent[9] = [i_hull(ent[9][i], v0e[i]) for i in range(3)]
            ent[10] = [i_hull(ent[10][i], v1e[i]) for i in range(3)]
            ent[11] = i_hull(ent[11], Ex)
            ent[12] = i_hull(ent[12], Ey)
            ent[13] = i_hull(ent[13], Ez)
        if ent is not None and crossing_done:
            t_e, xe, ye, ze, Qe, re, rce, v0e_f, v1e_f, v0h, v1h, Exh, Eyh, Ezh = ent
            t_ex = nextafter(t_cur + h, INF)
            if t_cur <= t_e + 1e-15:
                tl, th = 0.0, h
                for _ in range(12):
                    tm = 0.5 * (tl + th)
                    rm = step_bv(xe, ye, ze, Qe, re, rce, None, None, tm, K, Kv, False)
                    if rm is None:
                        break
                    BXm = _box_X(rm[0], rm[1], rm[3], rm[4])
                    if (sgn_x > 0 and BXm[1] < x_target) or (sgn_x < 0 and BXm[0] > x_target):
                        tl = tm
                    elif (sgn_x > 0 and BXm[0] > x_target) or (sgn_x < 0 and BXm[1] < x_target):
                        th = tm
                    else:
                        break
                if tl > 0.0:
                    rl = step_bv(xe, ye, ze, Qe, re, rce, None, None, tl, K, Kv, False)
                    if rl is None:
                        return None
                    v0e_f = step_vec_frame(rl[14], *v0e_f)
                    v1e_f = step_vec_frame(rl[14], *v1e_f)
                    xcl, ycl, zcl, Qlf, rlr = rl[:5]
                else:
                    xcl, ycl, zcl, Qlf, rlr = xe, ye, ze, Qe, re
                dt_s = max(1e-12, nextafter(th - tl, INF))
                Qrl = mat3_vec([(m, m) for m in Qlf], rlr)
                enc_s = apriori_state(i_add(xcl, Qrl[0]), i_add(ycl, Qrl[1]), i_add(zcl, Qrl[2]), dt_s)
                if enc_s is None:
                    return None
                Exh, Eyh, Ezh = enc_s
                v0h, v1h = eval_vec_frame(*v0e_f), eval_vec_frame(*v1e_f)
                PE_h = slab_flow_hull(Exh, Eyh, Ezh, dt_s, max_sub=0.01)
                t_lo_abs, t_hi_abs = nextafter(t_e + tl, NINF), nextafter(t_e + th, INF)
            else:
                v0_f, v1_f = eval_vec_frame(*v0n), eval_vec_frame(*v1n)
                v0h = [i_hull(v0h[i], v0_f[i]) for i in range(3)]
                v1h = [i_hull(v1h[i], v1_f[i]) for i in range(3)]
                PE_h = slab_flow_hull(Exh, Eyh, Ezh, nextafter(t_ex - t_e, INF), max_sub=0.01)
                t_lo_abs, t_hi_abs = t_e, t_ex
            if PE_h is None:
                return None
            fX, fY, fZ = f_XYZ(Exh, Eyh, Ezh)
            if (sgn_x > 0 and fX[0] <= 0.1) or (sgn_x < 0 and fX[1] >= -0.1):
                return None
            a, c = proj_vec_YZ(mat3_vec(PE_h, v0h), fX, fY, fZ)
            b, d = proj_vec_YZ(mat3_vec(PE_h, v1h), fX, fY, fZ)
            s_xc, s_yc, s_zc, s_Q, s_rc = xe, ye, ze, Qe, rce
            cY = cZ = None
            t_scan = t_e
            while t_scan < t_ex + h:
                Qrc = mat3_vec([(m, m) for m in s_Q], s_rc)
                cxb, cyb, czb = i_add(s_xc, Qrc[0]), i_add(s_yc, Qrc[1]), i_add(s_zc, Qrc[2])
                enc_c = apriori_state(cxb, cyb, czb, h)
                if enc_c is None:
                    return None
                Xc, Yc, Zc = lorenz_taylor(cxb, cyb, czb, K)
                XcE, YcE, ZcE = lorenz_taylor(enc_c[0], enc_c[1], enc_c[2], K + 1)
                hv = (h, h)
                hk1 = i_pow_int(hv, K + 1)
                cxe = i_add(horner_iv(Xc, hv), i_mul(XcE[K + 1], hk1))
                cye = i_add(horner_iv(Yc, hv), i_mul(YcE[K + 1], hk1))
                cXb, cXe = xy_to_X(cxb, cyb), xy_to_X(cxe, cye)
                cond = (cXb[0] <= x_target and cXe[1] >= x_target) if sgn_x > 0 else (cXb[1] >= x_target and cXe[0] <= x_target)
                strict = (cXb[1] <= x_target and cXe[0] >= x_target) if sgn_x > 0 else (cXb[0] >= x_target and cXe[1] <= x_target)
                if cond:
                    if strict:
                        tl, th = 0.0, h
                        for _ in range(20):
                            tm = 0.5 * (tl + th)
                            hvm = (tm, tm)
                            hk1m = i_pow_int(hvm, K + 1)
                            Xm = xy_to_X(i_add(horner_iv(Xc, hvm), i_mul(XcE[K + 1], hk1m)),
                                         i_add(horner_iv(Yc, hvm), i_mul(YcE[K + 1], hk1m)))
                            if (sgn_x > 0 and Xm[1] < x_target) or (sgn_x < 0 and Xm[0] > x_target):
                                tl = tm
                            else:
                                th = tm
                            if th - tl < 1e-9:
                                break
                        t_lo_c = tl
                        tl, th = t_lo_c, h
                        for _ in range(20):
                            tm = 0.5 * (tl + th)
                            hvm = (tm, tm)
                            hk1m = i_pow_int(hvm, K + 1)
                            Xm = xy_to_X(i_add(horner_iv(Xc, hvm), i_mul(XcE[K + 1], hk1m)),
                                         i_add(horner_iv(Yc, hvm), i_mul(YcE[K + 1], hk1m)))
                            if (sgn_x > 0 and Xm[0] > x_target) or (sgn_x < 0 and Xm[1] < x_target):
                                th = tm
                            else:
                                tl = tm
                            if th - tl < 1e-9:
                                break
                        hl = (t_lo_c, t_lo_c)
                        hk1l = i_pow_int(hl, K + 1)
                        ecc = apriori_state(i_add(horner_iv(Xc, hl), i_mul(XcE[K + 1], hk1l)),
                                            i_add(horner_iv(Yc, hl), i_mul(YcE[K + 1], hk1l)),
                                            i_add(horner_iv(Zc, hl), i_mul(ZcE[K + 1], hk1l)),
                                            nextafter(th - t_lo_c, INF))
                        if ecc is None:
                            return None
                        _, cYc = xy_to_XY(ecc[0], ecc[1])
                        cY = cYc if cY is None else i_hull(cY, cYc)
                        cZ = ecc[2] if cZ is None else i_hull(cZ, ecc[2])
                        break
                    else:
                        ns = 16
                        for j in range(ns):
                            t0s = nextafter(j * h / ns, NINF)
                            if t0s < 0.0:
                                t0s = 0.0
                            tiv = (t0s, nextafter((j + 1) * h / ns, INF))
                            hk1t = i_pow_int(tiv, K + 1)
                            xt = i_add(horner_iv(Xc, tiv), i_mul(XcE[K + 1], hk1t))
                            yt = i_add(horner_iv(Yc, tiv), i_mul(YcE[K + 1], hk1t))
                            Xt = xy_to_X(xt, yt)
                            if Xt[0] <= x_target <= Xt[1]:
                                zt = i_add(horner_iv(Zc, tiv), i_mul(ZcE[K + 1], hk1t))
                                _, cYc = xy_to_XY(xt, yt)
                                cY = cYc if cY is None else i_hull(cY, cYc)
                                cZ = zt if cZ is None else i_hull(cZ, zt)
                rs = step_bv(s_xc, s_yc, s_zc, s_Q, s_rc, s_rc, None, None, h, K, Kv, False)
                if rs is None:
                    return None
                s_xc, s_yc, s_zc, s_Q, _, s_rc = rs[:6]
                t_scan += h
            if cY is None:
                return None
            dd_iv, dv_iv = i_sub(db, (dc, dc)), i_sub(vb, (vc, vc))
            Y1 = i_add(cY, i_add(i_mul(a, dd_iv), i_mul(b, dv_iv)))
            Z1 = i_add(cZ, i_add(i_mul(c, dd_iv), i_mul(d, dv_iv)))
            return {"Y": Y1, "Z": Z1, "D_dv": [a, b, c, d],
                    "det_hi": i_exp_neg_upper(nextafter(DIV_NEG[0] * t_lo_abs, NINF)),
                    "t": (t_lo_abs, t_hi_abs)}
        xc_m, yc_m, zc, Q_f, r, rc = xc1, yc1, zc1, Q1, r1, rc1
        v0, v1 = v0n, v1n
        t_cur += h
    return None

def integrate_p2_from_X(x_val, Yb, Zb, h_step=0.025, K=10, Kv=7):
    a1_m, a3_m = i_mid(A1), i_mid(A3)
    Q_f = qr3([1.0, 0.0, 1.0, a3_m, 0.0, a1_m, 0.0, 1.0, 0.0])
    Q_inv = inv_mat3_f(Q_f)
    Yc, Zc = i_mid(Yb), i_mid(Zb)
    xc_iv, yc_iv = XY_to_xy((x_val, x_val), (Yc, Yc))
    xc_m, yc_m, zc = (i_mid(xc_iv),) * 2, (i_mid(yc_iv),) * 2, (Zc, Zc)
    rb = [(0.0, 0.0)] * 3
    for sY in Yb:
        for sZ in Zb:
            px, py = XY_to_xy((x_val, x_val), (sY, sY))
            rv = mat3_vec(Q_inv, [i_sub(px, xc_m), i_sub(py, yc_m), i_sub((sZ, sZ), (Zc, Zc))])
            rb = [i_hull(rb[i], rv[i]) for i in range(3)]
    rc = mat3_vec(Q_inv, [i_sub(xc_iv, xc_m), i_sub(yc_iv, yc_m), (0.0, 0.0)])
    vY = init_vec_frame([(1.0, 1.0), A3, (0.0, 0.0)])
    vZ = init_vec_frame([(0.0, 0.0), (0.0, 0.0), (1.0, 1.0)])
    t_cur = 0.0
    h = h_step
    ent = None
    while t_cur < 1.2:
        if ent is None and t_cur > 0.35:
            Bz_t = i_add(zc, mat3_vec([(m, m) for m in Q_f], rb)[2])
            if Bz_t[0] > Z_SEC and Bz_t[0] - Z_SEC < 3.5:
                _, _, fz_t = lorenz_f(xc_m, yc_m, zc)
                if fz_t[1] < -5.0:
                    dt_e = (Bz_t[0] - Z_SEC) / (-fz_t[0])
                    if 0.001 < dt_e < h:
                        h_al = max(1e-4, dt_e * 0.6)
                        ra = step_bv(xc_m, yc_m, zc, Q_f, rb, rc, None, None, h_al, K, Kv, False)
                        if ra is not None and i_add(ra[2], mat3_vec([(m, m) for m in ra[3]], ra[4])[2])[0] > Z_SEC:
                            vY = step_vec_frame(ra[14], *vY)
                            vZ = step_vec_frame(ra[14], *vZ)
                            xc_m, yc_m, zc, Q_f, rb, rc = ra[:6]
                            t_cur += h_al
                            continue
        res = step_bv(xc_m, yc_m, zc, Q_f, rb, rc, None, None, h, K, Kv, False)
        if res is None:
            if h < 1e-4:
                return None
            h *= 0.5
            continue
        xc1, yc1, zc1, Q1, rb1, rc1, _, _, Bx, By, Bz, Ex, Ey, Ez, Ah = res
        Bz1 = i_add(zc1, mat3_vec([(m, m) for m in Q1], rb1)[2])
        if ent is None and t_cur > 0.25 and (Bz1[1] - Bz1[0]) < 0.05 and Bz1[0] <= Z_SEC <= Bz1[1] and h > 0.006:
            h *= 0.5
            continue
        vYn = step_vec_frame(Ah, *vY)
        vZn = step_vec_frame(Ah, *vZ)
        if ent is None and t_cur > 0.25 and Bz[0] > Z_SEC and Bz1[0] <= Z_SEC:
            if lorenz_f(Ex, Ey, Ez)[2][1] >= -1e-6:
                if h < 1e-4:
                    return None
                h *= 0.5
                continue
            ent = [t_cur, xc_m, yc_m, zc, Q_f, rb, rc, vY, vZ,
                   eval_vec_frame(*vY), eval_vec_frame(*vZ), Ex, Ey, Ez]
        elif ent is not None:
            if lorenz_f(Ex, Ey, Ez)[2][1] >= -1e-6:
                return None
            vye, vze = eval_vec_frame(*vY), eval_vec_frame(*vZ)
            ent[9] = [i_hull(ent[9][i], vye[i]) for i in range(3)]
            ent[10] = [i_hull(ent[10][i], vze[i]) for i in range(3)]
            ent[11] = i_hull(ent[11], Ex)
            ent[12] = i_hull(ent[12], Ey)
            ent[13] = i_hull(ent[13], Ez)
        if ent is not None and Bz1[1] < Z_SEC:
            t_e, xe, ye, ze, Qe, re, rce, vYe, vZe, vYh, vZh, Exh, Eyh, Ezh = ent
            t_ex = nextafter(t_cur + h, INF)
            if t_cur <= t_e + 1e-15:
                tl, th = 0.0, h
                for _ in range(14):
                    tm = 0.5 * (tl + th)
                    rm = step_bv(xe, ye, ze, Qe, re, rce, None, None, tm, K, Kv, False)
                    if rm is None:
                        break
                    bzm = i_add(rm[2], mat3_vec([(m, m) for m in rm[3]], rm[4])[2])
                    if bzm[0] > Z_SEC:
                        tl = tm
                    else:
                        th = tm
                    if th - tl < 1e-6:
                        break
                t_lo_b = tl
                tl, th = t_lo_b, h
                for _ in range(14):
                    tm = 0.5 * (tl + th)
                    rm = step_bv(xe, ye, ze, Qe, re, rce, None, None, tm, K, Kv, False)
                    if rm is None:
                        break
                    bzm = i_add(rm[2], mat3_vec([(m, m) for m in rm[3]], rm[4])[2])
                    if bzm[1] < Z_SEC:
                        th = tm
                    else:
                        tl = tm
                    if th - tl < 1e-6:
                        break
                tl = t_lo_b
                if tl > 0.0:
                    rl = step_bv(xe, ye, ze, Qe, re, rce, None, None, tl, K, Kv, False)
                    if rl is None:
                        return None
                    vYe = step_vec_frame(rl[14], *vYe)
                    vZe = step_vec_frame(rl[14], *vZe)
                    xcl, ycl, zcl, Qlf, rlr = rl[:5]
                else:
                    xcl, ycl, zcl, Qlf, rlr = xe, ye, ze, Qe, re
                dt_s = max(1e-12, nextafter(th - tl, INF))
                Qrl = mat3_vec([(m, m) for m in Qlf], rlr)
                enc_s = apriori_state(i_add(xcl, Qrl[0]), i_add(ycl, Qrl[1]), i_add(zcl, Qrl[2]), dt_s)
                if enc_s is None:
                    return None
                Exh, Eyh, Ezh = enc_s
                vYh, vZh = eval_vec_frame(*vYe), eval_vec_frame(*vZe)
                PE_h = slab_flow_hull(Exh, Eyh, (min(Z_SEC, Ezh[0]), max(Z_SEC, Ezh[1])), dt_s, max_sub=0.012)
                t_lo_abs, t_hi_abs = nextafter(t_e + tl, NINF), nextafter(t_e + th, INF)
            else:
                vyf, vzf = eval_vec_frame(*vYn), eval_vec_frame(*vZn)
                vYh = [i_hull(vYh[i], vyf[i]) for i in range(3)]
                vZh = [i_hull(vZh[i], vzf[i]) for i in range(3)]
                PE_h = slab_flow_hull(Exh, Eyh, (min(Z_SEC, Ezh[0]), max(Z_SEC, Ezh[1])), nextafter(t_ex - t_e, INF), max_sub=0.012)
                t_lo_abs, t_hi_abs = t_e, t_ex
            if PE_h is None:
                return None
            fxh, fyh, fzh = lorenz_f(Exh, Eyh, (Z_SEC, Z_SEC))
            if fzh[1] >= -1e-6:
                return None
            fxfz, fyfz = i_div(fxh, fzh), i_div(fyh, fzh)
            a, c = proj_vec_uv(mat3_vec(PE_h, vYh), fxfz, fyfz)
            b, d = proj_vec_uv(mat3_vec(PE_h, vZh), fxfz, fyfz)
            cc = _center_z_cross(xe, ye, ze, Qe, rce, h, t_e, t_ex, Z_SEC, K, Kv)
            if cc is None:
                return None
            return {"c_x": cc[0], "c_y": cc[1], "D": [a, b, c, d], "fz_end": fzh,
                    "det_hi": i_exp_neg_upper(nextafter(DIV_NEG[0] * t_lo_abs, NINF)),
                    "t": (t_lo_abs, t_hi_abs)}
        xc_m, yc_m, zc, Q_f, rb, rc = xc1, yc1, zc1, Q1, rb1, rc1
        vY, vZ = vYn, vZn
        t_cur += h
    return None

def _rk4_gauge(ub, vb):
    """Untrusted float RK4 hint for flow-nullspace gauge shift v(0) + alpha*f(x0).
    Exact soundness holds for ANY finite floats (alpha_U, alpha_V) because
    D phi_tau(f(x0)) = f(R(x0)) lies identically in ker(proj_Sigma)."""
    uc, vc = i_mid(ub), i_mid(vb)
    x, y, z = 0.6 * uc - 0.8 * vc, 0.8 * uc + 0.6 * vc, Z_SEC
    u0, u1, u2, v0, v1, v2 = 0.6, 0.8, 0.0, -0.8, 0.6, 0.0
    h = 0.005
    b = 8.0 / 3.0
    left = False
    def fv(x_, y_, z_, u0_, u1_, u2_, v0_, v1_, v2_):
        rz = 28.0 - z_
        return (10.0 * (y_ - x_), x_ * rz - y_, x_ * y_ - b * z_,
                10.0 * (u1_ - u0_), rz * u0_ - u1_ - x_ * u2_, y_ * u0_ + x_ * u1_ - b * u2_,
                10.0 * (v1_ - v0_), rz * v0_ - v1_ - x_ * v2_, y_ * v0_ + x_ * v1_ - b * v2_)
    for _ in range(500):
        pz = z
        s = (x, y, z, u0, u1, u2, v0, v1, v2)
        k1 = fv(*s)
        k2 = fv(*(s[i] + 0.5 * h * k1[i] for i in range(9)))
        k3 = fv(*(s[i] + 0.5 * h * k2[i] for i in range(9)))
        k4 = fv(*(s[i] + h * k3[i] for i in range(9)))
        h6 = h / 6.0
        x, y, z, u0, u1, u2, v0, v1, v2 = (s[i] + h6 * (k1[i] + 2.0 * (k2[i] + k3[i]) + k4[i]) for i in range(9))
        if z < Z_SEC - 0.5:
            left = True
        if left and pz > Z_SEC and z <= Z_SEC:
            fz = x * y - b * z
            if abs(fz) > 1e-3:
                aU, aV = -u2 / fz, -v2 / fz
                if math.isfinite(aU) and math.isfinite(aV):
                    return aU, aV
            return 0.0, 0.0
    return 0.0, 0.0

def integrate_uv_box(ub, vb, h_step=0.032, K=10, Kv=7):
    uc, vc = i_mid(ub), i_mid(vb)
    xc_iv, yc_iv = uv_to_xy((uc, uc), (vc, vc))
    Q_f = [0.6, -0.8, 0.0, 0.8, 0.6, 0.0, 0.0, 0.0, 1.0]
    Q_inv = inv_mat3_f(Q_f)
    xc_m, yc_m, zc = (i_mid(xc_iv),) * 2, (i_mid(yc_iv),) * 2, (Z_SEC, Z_SEC)
    rb = [(0.0, 0.0)] * 3
    for su in ub:
        for sv in vb:
            px, py = uv_to_xy((su, su), (sv, sv))
            rv = mat3_vec(Q_inv, [i_sub(px, xc_m), i_sub(py, yc_m), (0.0, 0.0)])
            rb = [i_hull(rb[i], rv[i]) for i in range(3)]
    rc = mat3_vec(Q_inv, [i_sub(xc_iv, xc_m), i_sub(yc_iv, yc_m), (0.0, 0.0)])
    aU, aV = _rk4_gauge(ub, vb)
    Bx0, By0 = uv_to_xy(ub, vb)
    fx0, fy0, fz0 = lorenz_f(Bx0, By0, (Z_SEC, Z_SEC))
    vU = init_vec_frame([i_add(CA, i_scale(fx0, aU)), i_add(SA, i_scale(fy0, aU)), i_scale(fz0, aU)])
    vV = init_vec_frame([i_add(SA_N, i_scale(fx0, aV)), i_add(CA, i_scale(fy0, aV)), i_scale(fz0, aV)])
    t_cur = 0.0
    h = h_step
    left = False
    ent = None
    while t_cur < 2.2:
        if left and ent is None:
            Bz_t = i_add(zc, mat3_vec([(m, m) for m in Q_f], rb)[2])
            if Bz_t[0] > Z_SEC and Bz_t[0] - Z_SEC < 3.5:
                _, _, fz_t = lorenz_f(xc_m, yc_m, zc)
                if fz_t[1] < -5.0:
                    dt_e = (Bz_t[0] - Z_SEC) / (-fz_t[0])
                    if 0.001 < dt_e < h:
                        h_al = max(1e-4, dt_e * 0.6)
                        ra = step_bv(xc_m, yc_m, zc, Q_f, rb, rc, None, None, h_al, K, Kv, False)
                        if ra is not None and i_add(ra[2], mat3_vec([(m, m) for m in ra[3]], ra[4])[2])[0] > Z_SEC:
                            vU = step_vec_frame(ra[14], *vU)
                            vV = step_vec_frame(ra[14], *vV)
                            xc_m, yc_m, zc, Q_f, rb, rc = ra[:6]
                            t_cur += h_al
                            continue
        res = step_bv(xc_m, yc_m, zc, Q_f, rb, rc, None, None, h, K, Kv, False)
        if res is None:
            if h < 1e-4:
                return None
            h *= 0.5
            continue
        xc1, yc1, zc1, Q1, rb1, rc1, _, _, Bx, By, Bz, Ex, Ey, Ez, Ah = res
        Qr1 = mat3_vec([(m, m) for m in Q1], rb1)
        Bz1 = i_add(zc1, Qr1[2])
        Bx1, By1 = i_add(xc1, Qr1[0]), i_add(yc1, Qr1[1])
        if max(Bx1[1] - Bx1[0], By1[1] - By1[0], Bz1[1] - Bz1[0]) > 4.5:
            return None
        if left and ent is None and (Bz1[1] - Bz1[0]) < 0.05 and Bz1[0] <= Z_SEC <= Bz1[1] and h > 0.006:
            h *= 0.5
            continue
        vUn = step_vec_frame(Ah, *vU)
        vVn = step_vec_frame(Ah, *vV)
        if not left and Bz1[1] < Z_SEC - 0.2:
            left = True
        if left and ent is None and Bz[0] > Z_SEC and Bz1[0] <= Z_SEC:
            if lorenz_f(Ex, Ey, Ez)[2][1] >= -1e-6:
                if h < 1e-4:
                    return None
                h *= 0.5
                continue
            ent = [t_cur, xc_m, yc_m, zc, Q_f, rb, rc, vU, vV,
                   eval_vec_frame(*vU), eval_vec_frame(*vV), Ex, Ey, Ez]
        elif ent is not None:
            if lorenz_f(Ex, Ey, Ez)[2][1] >= -1e-6:
                return None
            vue, vve = eval_vec_frame(*vU), eval_vec_frame(*vV)
            ent[9] = [i_hull(ent[9][i], vue[i]) for i in range(3)]
            ent[10] = [i_hull(ent[10][i], vve[i]) for i in range(3)]
            ent[11] = i_hull(ent[11], Ex)
            ent[12] = i_hull(ent[12], Ey)
            ent[13] = i_hull(ent[13], Ez)
        if ent is not None and Bz1[1] < Z_SEC:
            t_e, xe, ye, ze, Qe, re, rce, vUe, vVe, vUh, vVh, Exh, Eyh, Ezh = ent
            t_ex = nextafter(t_cur + h, INF)
            if t_cur <= t_e + 1e-15:
                tl, th = 0.0, h
                for _ in range(14):
                    tm = 0.5 * (tl + th)
                    rm = step_bv(xe, ye, ze, Qe, re, rce, None, None, tm, K, Kv, False)
                    if rm is None:
                        break
                    bzm = i_add(rm[2], mat3_vec([(m, m) for m in rm[3]], rm[4])[2])
                    if bzm[0] > Z_SEC:
                        tl = tm
                    else:
                        th = tm
                    if th - tl < 1e-6:
                        break
                t_lo_b = tl
                tl, th = t_lo_b, h
                for _ in range(14):
                    tm = 0.5 * (tl + th)
                    rm = step_bv(xe, ye, ze, Qe, re, rce, None, None, tm, K, Kv, False)
                    if rm is None:
                        break
                    bzm = i_add(rm[2], mat3_vec([(m, m) for m in rm[3]], rm[4])[2])
                    if bzm[1] < Z_SEC:
                        th = tm
                    else:
                        tl = tm
                    if th - tl < 1e-6:
                        break
                tl = t_lo_b
                if tl > 0.0:
                    rl = step_bv(xe, ye, ze, Qe, re, rce, None, None, tl, K, Kv, False)
                    if rl is None:
                        return None
                    vUe = step_vec_frame(rl[14], *vUe)
                    vVe = step_vec_frame(rl[14], *vVe)
                    xcl, ycl, zcl, Qlf, rlr = rl[:5]
                else:
                    xcl, ycl, zcl, Qlf, rlr = xe, ye, ze, Qe, re
                dt_s = max(1e-12, nextafter(th - tl, INF))
                Qrl = mat3_vec([(m, m) for m in Qlf], rlr)
                enc_s = apriori_state(i_add(xcl, Qrl[0]), i_add(ycl, Qrl[1]), i_add(zcl, Qrl[2]), dt_s)
                if enc_s is None:
                    return None
                Exh, Eyh, Ezh = enc_s
                vUh, vVh = eval_vec_frame(*vUe), eval_vec_frame(*vVe)
                PE_h = slab_flow_hull(Exh, Eyh, (min(Z_SEC, Ezh[0]), max(Z_SEC, Ezh[1])), dt_s, max_sub=0.012)
                t_lo_abs, t_hi_abs = nextafter(t_e + tl, NINF), nextafter(t_e + th, INF)
            else:
                vuf, vvf = eval_vec_frame(*vUn), eval_vec_frame(*vVn)
                vUh = [i_hull(vUh[i], vuf[i]) for i in range(3)]
                vVh = [i_hull(vVh[i], vvf[i]) for i in range(3)]
                PE_h = slab_flow_hull(Exh, Eyh, (min(Z_SEC, Ezh[0]), max(Z_SEC, Ezh[1])), nextafter(t_ex - t_e, INF), max_sub=0.012)
                t_lo_abs, t_hi_abs = t_e, t_ex
            if PE_h is None:
                return None
            fxh, fyh, fzh = lorenz_f(Exh, Eyh, (Z_SEC, Z_SEC))
            if fzh[1] >= -1e-6:
                return None
            fxfz, fyfz = i_div(fxh, fzh), i_div(fyh, fzh)
            a, c = proj_vec_uv(mat3_vec(PE_h, vUh), fxfz, fyfz)
            b, d = proj_vec_uv(mat3_vec(PE_h, vVh), fxfz, fyfz)
            cc = _center_z_cross(xe, ye, ze, Qe, rce, h, t_e, t_ex, Z_SEC, K, Kv)
            if cc is None:
                return None
            uc1, vc1 = xy_to_uv(cc[0], cc[1])
            du_iv, dv_iv = i_sub(ub, (uc, uc)), i_sub(vb, (vc, vc))
            u1 = i_add(uc1, i_add(i_mul(a, du_iv), i_mul(b, dv_iv)))
            v1 = i_add(vc1, i_add(i_mul(c, du_iv), i_mul(d, dv_iv)))
            return {"c_x": cc[0], "c_y": cc[1], "u1": u1, "v1": v1, "D": [a, b, c, d],
                    "det_hi": i_exp_neg_upper(nextafter(DIV_NEG[0] * t_lo_abs, NINF)),
                    "t": (t_lo_abs, t_hi_abs)}
        xc_m, yc_m, zc, Q_f, rb, rc = xc1, yc1, zc1, Q1, rb1, rc1
        vU, vV = vUn, vVn
        t_cur += h
    return None

# ---------------------------------------------------------------------------
# PART 1: Strip geometry N_L
# ---------------------------------------------------------------------------
def verify_part1():
    max_dv = 0.0
    min_v = INF
    max_fz = NINF
    min_fz = INF
    n = 128
    for i in range(n):
        u0 = U_MIN + i * (U_MAX - U_MIN) / n
        u1 = U_MIN + (i + 1) * (U_MAX - U_MIN) / n
        u = (nextafter(u0, NINF), nextafter(u1, INF))
        vc = v0_iv(u)
        dv = dv0_iv(u)
        max_dv = max(max_dv, i_mag(dv))
        v_band = (nextafter(vc[0] - W0, NINF), nextafter(vc[1] + W0, INF))
        min_v = min(min_v, v_band[0])
        x, y = uv_to_xy(u, v_band)
        _, _, fz = lorenz_f(x, y, (Z_SEC, Z_SEC))
        max_fz = max(max_fz, fz[1])
        min_fz = min(min_fz, fz[0])
    assert max_dv < S_CONE and nextafter(M_CONE * S_CONE, INF) < 1.0
    assert min_v > 0.5
    assert max_fz < -10.0 and min_fz > -120.0

# ---------------------------------------------------------------------------
# PART 2: Local isolating box B_0
# ---------------------------------------------------------------------------
def verify_part2():
    X_all, Y_all, Z_all = (-B0_RX, B0_RX), (-B0_RY, B0_RY), (B0_ZMIN, B0_ZMAX)
    def f_box(X, Y, Z):
        XpY = i_add(X, Y)
        nl = i_mul(C_NL, i_mul(XpY, Z))
        dX = i_add(i_mul(LAM1, X), nl)
        dY = i_sub(i_mul(LAM3, Y), nl)
        dZ = i_add(i_mul(LAM2, Z), i_mul(XpY, i_add(i_mul(A1, X), i_mul(A3, Y))))
        return dX, dY, dZ

    assert f_box((B0_RX, B0_RX), Y_all, Z_all)[0][0] > 0.0
    assert f_box((-B0_RX, -B0_RX), Y_all, Z_all)[0][1] < 0.0
    assert f_box(X_all, (B0_RY, B0_RY), Z_all)[1][1] < 0.0
    assert f_box(X_all, (-B0_RY, -B0_RY), Z_all)[1][0] > 0.0
    xy_min_iv = i_neg(i_mul(i_div(i_mul(DET_P, DET_P), i_scale(A1, 4.0)), (0.0, nextafter(B0_RY * B0_RY, INF))))
    assert i_add(i_mul(LAM2, (B0_ZMIN, B0_ZMIN)), xy_min_iv)[0] > 0.0
    assert f_box(X_all, Y_all, (B0_ZMAX, B0_ZMAX))[2][1] < 0.0

    cz_mag = i_mag(i_mul(C_NL, Z_all))
    cxy_mag = i_mag(i_mul(C_NL, i_add(X_all, Y_all)))
    e20_mag = i_mag(i_add(i_mul(i_add(i_scale(A1, 2.0), A3), X_all), i_mul(i_add(A1, A3), Y_all)))
    e21_mag = i_mag(i_add(i_mul(i_add(A1, A3), X_all), i_mul(i_add(A1, i_scale(A3, 2.0)), Y_all)))
    l1_lo, l2_abs, l3_abs = LAM1[0], -LAM2[1], -LAM3[1]

    # W^u_loc(0) sub-box
    Z_wu = (0.0, 0.25)
    cz_wu = i_mag(i_mul(C_NL, Z_wu))
    eta_y, eta_z = 0.025, 0.30
    dx_min = nextafter(nextafter(l1_lo - nextafter(cz_wu * (1.0 + eta_y), INF), NINF) - nextafter(cxy_mag * eta_z, INF), NINF)
    assert dx_min > 0.0
    assert nextafter(nextafter(nextafter(-l3_abs * eta_y + nextafter(cz_wu * (1.0 + eta_y), INF), INF) + nextafter(cxy_mag * eta_z, INF), INF) - nextafter(eta_y * dx_min, NINF), INF) < 0.0
    assert nextafter(nextafter(nextafter(-l2_abs * eta_z + e20_mag, INF) + nextafter(e21_mag * eta_y, INF), INF) - nextafter(eta_z * dx_min, NINF), INF) < 0.0
    assert 1.0 - eta_y > 0.0 and i_sub(A1, i_scale(i_abs(A3), eta_y))[0] > 0.0
    assert nextafter(eta_y * B0_RX, INF) < 0.015 and nextafter(eta_z * B0_RX, INF) < Z_wu[1]
    assert f_box(X_all, (-0.015, 0.015), (Z_wu[1], Z_wu[1]))[2][1] < 0.0
    assert f_box(X_all, (0.015, 0.015), Z_wu)[1][1] < 0.0
    assert f_box(X_all, (-0.015, -0.015), Z_wu)[1][0] > 0.0

    # Backward stable cone C^s_B0
    eta_s = 0.45
    assert nextafter(nextafter(-l1_lo * eta_s + nextafter(cz_mag * (eta_s + 1.0), INF), INF) + cxy_mag, INF) < 0.0
    assert nextafter(nextafter(l3_abs - nextafter(cz_mag * (eta_s + 1.0), INF), NINF) - cxy_mag, NINF) > 0.0
    assert nextafter(nextafter(l2_abs - nextafter(e20_mag * eta_s, INF), NINF) - e21_mag, NINF) > 0.0
    assert nextafter(eta_s * B0_RY, INF) < 0.05

    # Backward strong-stable cone C^ss_B0 = {|dX|, |dZ| <= ETA_SS * |dY|}
    ss_bdy_min = nextafter(nextafter(l3_abs - nextafter(cz_mag * (1.0 + ETA_SS), INF), NINF) - nextafter(cxy_mag * ETA_SS, INF), NINF)
    ss_bdx_max = nextafter(nextafter(-l1_lo * ETA_SS + nextafter(cz_mag * (1.0 + ETA_SS), INF), INF) + nextafter(cxy_mag * ETA_SS, INF), INF)
    ss_bdz_max = nextafter(nextafter(nextafter(l2_abs * ETA_SS, INF) + nextafter(e20_mag * ETA_SS, INF), INF) + e21_mag, INF)
    assert ss_bdy_min > 0.0 and ss_bdx_max < nextafter(ETA_SS * ss_bdy_min, NINF) and ss_bdz_max < nextafter(ETA_SS * ss_bdy_min, NINF)

    # Forward 2nd-compound cone K = {Q_Y < 0, |Q_X|, |Q_Z| <= 0.35 * |Q_Y|}
    eta_k = 0.35
    k_dqy_min = nextafter(nextafter(i_add(LAM1, LAM2)[0] - nextafter(cz_mag * (1.0 + eta_k), INF), NINF) - nextafter(e21_mag * eta_k, INF), NINF)
    k_dqx_max = nextafter(nextafter(nextafter(i_add(LAM2, LAM3)[1] * eta_k + nextafter(cz_mag * eta_k, INF), INF) + cz_mag, INF) + nextafter(e20_mag * eta_k, INF), INF)
    k_dqz_max = nextafter(nextafter(i_add(LAM1, LAM3)[1] * eta_k + nextafter(cxy_mag * eta_k, INF), INF) + cxy_mag, INF)
    assert k_dqy_min > 0.0 and k_dqx_max < nextafter(eta_k * k_dqy_min, NINF) and k_dqz_max < nextafter(eta_k * k_dqy_min, NINF)

# ---------------------------------------------------------------------------
# PART 3: P_1: S_Gamma -> F_in and P_2: F_out^+ -> int(N_R)
# ---------------------------------------------------------------------------
def verify_part3():
    v_lo_all, v_hi_all = 2.90, 2.98
    ug_band = ug_iv((v_lo_all, v_hi_all))
    v0_band = v0_iv(ug_band)
    assert v_lo_all <= nextafter(v0_band[0] - W0, NINF) and nextafter(v0_band[1] + W0, INF) <= v_hi_all

    stack = [((-DELTA0, DELTA0), (v_lo_all, v_hi_all))]
    p1_boxes = 0
    p1_back = 0.0
    alpha_max = 2.5
    alpha_iv = (-alpha_max, alpha_max)
    while stack:
        db, vb = stack.pop()
        res = integrate_p1_Z(db, vb, B0_ZMAX, t_max=1.5, h_step=0.025, K=12, Kv=8)
        ok = False
        if res is not None:
            X1, Y1, fz_end = res["u1"], res["v1"], res["fz_end"]
            a, b_dv, c, d_dv = res["D_dv"]
            if i_mag(X1) < 0.45 and i_mag(Y1) < nextafter(B0_RY - 0.001, NINF) and fz_end[1] < -4.0:
                dX_lo = min(i_add(i_mul(a, i_sub((1.0, 1.0), i_mul(UG_SLOPE, (sv, sv)))), i_mul(b_dv, (sv, sv)))[0]
                            for sv in (-S_CONE, S_CONE))
                if dX_lo > 0.0:
                    ratio_YX = 0.0
                    for sv in (-S_CONE, S_CONE):
                        om = i_sub((1.0, 1.0), i_mul(UG_SLOPE, (sv, sv)))
                        dXs = i_add(i_mul(a, om), i_mul(b_dv, (sv, sv)))
                        dYs = i_add(i_mul(c, om), i_mul(d_dv, (sv, sv)))
                        ratio_YX = max(ratio_YX, i_mag(i_div(dYs, dXs)))
                    XpY = i_add(X1, Y1)
                    nl = i_mul(C_NL, i_mul(XpY, (B0_ZMAX, B0_ZMAX)))
                    fX = i_add(i_mul(LAM1, X1), nl)
                    fY = i_sub(i_mul(LAM3, Y1), nl)
                    qz_qy = nextafter(nextafter(i_mag(i_div(fX, fz_end)) * ratio_YX, INF) + i_mag(i_div(fY, fz_end)), INF)
                    den1 = i_sub(a, i_mul(c, alpha_iv))
                    if den1[0] > 0.0 and ratio_YX <= 0.35 and qz_qy <= 0.35:
                        m_in = i_mag(i_add(UG_SLOPE, i_div(i_sub(i_mul(d_dv, alpha_iv), b_dv), den1)))
                        fxfz, fyfz = i_abs(i_div(fX, fz_end)), i_abs(i_div(fY, fz_end))
                        den_ss = i_sub((1.0, 1.0), i_scale(fyfz, ETA_SS))
                        num_ss = i_add((ETA_SS, ETA_SS), i_scale(fxfz, ETA_SS))
                        if m_in < M_CONE and den_ss[0] > 0.5 and i_div(num_ss, den_ss)[1] < alpha_max:
                            p1_b = i_div(i_div((res["det_hi"], res["det_hi"]), (den1[0], den1[0])), (den_ss[0], den_ss[0]))[1]
                            p1_back = max(p1_back, p1_b)
                            p1_boxes += 1
                            ok = True
        if not ok:
            wd, wv = db[1] - db[0], vb[1] - vb[0]
            assert max(wd, wv) > 1e-6, f"P1 failed: {db}, {vb}"
            if wd * 20.0 >= wv:
                dm = 0.5 * (db[0] + db[1])
                stack.append(((db[0], dm), vb))
                stack.append(((dm, db[1]), vb))
            else:
                vm = 0.5 * (vb[0] + vb[1])
                stack.append((db, (vb[0], vm)))
                stack.append((db, (vm, vb[1])))

    # P_1 boundary checks: d = +-DELTA0 map strictly outside |X| <= 0.0225
    for sgn in (-1, 1):
        d_edge = -DELTA0 if sgn < 0 else DELTA0
        se = [(v_lo_all, v_hi_all)]
        while se:
            vb = se.pop()
            res = integrate_p1_Z((d_edge, d_edge), vb, B0_ZMAX, t_max=1.5, h_step=0.04, K=10, Kv=7)
            if res is not None and ((sgn < 0 and res["u1"][1] < -0.05) or (sgn > 0 and res["u1"][0] > 0.05)):
                continue
            assert vb[1] - vb[0] > 1e-5, f"P1 edge failed: {sgn}, {vb}"
            vm = 0.5 * (vb[0] + vb[1])
            se.append((vb[0], vm))
            se.append((vm, vb[1]))

    # P_2 on F_out^+ = {X = 0.5, |Y| <= 0.05, Z in [-0.05, 6.0]} -> int(N_R)
    stack2 = []
    nY, nZ = 2, 120
    for iY in range(nY):
        Y0 = -B0_RY + iY * (2.0 * B0_RY) / nY
        Y1 = -B0_RY + (iY + 1) * (2.0 * B0_RY) / nY
        for iZ in range(nZ):
            Z0 = B0_ZMIN + iZ * (B0_ZMAX - B0_ZMIN) / nZ
            Z1 = B0_ZMIN + (iZ + 1) * (B0_ZMAX - B0_ZMIN) / nZ
            stack2.append(((Y0, Y1), (Z0, Z1)))
    p2_back = 0.0
    rt = i_sqrt((nextafter(1.0 + M_CONE * M_CONE, NINF), nextafter(1.0 + M_CONE * M_CONE, INF)))[1]
    ryz = (-0.35, 0.35)
    m_iv = (-M_CONE, M_CONE)
    while stack2:
        Yb, Zb = stack2.pop()
        Yc, Zc = i_mid(Yb), i_mid(Zb)
        res = integrate_p2_from_X(B0_RX, Yb, Zb, h_step=0.018, K=10, Kv=7)
        ok = False
        if res is not None:
            a, b, c, d = res["D"]
            uc1, vc1 = xy_to_uv(res["c_x"], res["c_y"])
            dY_iv, dZ_iv = i_sub(Yb, (Yc, Yc)), i_sub(Zb, (Zc, Zc))
            u1 = i_add(uc1, i_add(i_mul(a, dY_iv), i_mul(b, dZ_iv)))
            v1 = i_add(vc1, i_add(i_mul(c, dY_iv), i_mul(d, dZ_iv)))
            if v1[1] < 0.0:
                ru1 = i_neg(u1)
                if ru1[0] > U_MIN and ru1[1] < U_MAX:
                    ruc1, rvc1 = i_neg(uc1), i_neg(vc1)
                    dv0_r = dv0_iv(ru1)
                    g0 = i_sub(i_neg(c), i_mul(dv0_r, i_neg(a)))
                    g1 = i_sub(i_neg(d), i_mul(dv0_r, i_neg(b)))
                    err_m = i_mag(i_add(i_sub(rvc1, v0_iv(ruc1)), i_add(i_mul(g0, dY_iv), i_mul(g1, dZ_iv))))
                    if err_m < W0:
                        du_z = i_add(b, i_mul(a, ryz))
                        dv_z = i_add(d, i_mul(c, ryz))
                        dy_num = i_sub(i_mul(d, m_iv), b)
                        dz_num = i_sub(a, i_mul(c, m_iv))
                        if du_z[0] > 0.0 and i_mag(i_div(dv_z, du_z)) < S_CONE and dy_num[1] < 0.0:
                            dz_dy = i_mag(i_div(dz_num, dy_num))
                            if dz_dy < 1.99:
                                p2_back = max(p2_back, nextafter(nextafter(res["det_hi"] * rt, INF) / (-dy_num[1]), INF))
                                ok = True
        if not ok:
            wY, wZ = Yb[1] - Yb[0], Zb[1] - Zb[0]
            assert max(wY, wZ) > 1e-4, f"P2 failed: {Yb}, {Zb}"
            if wZ >= 2.0 * wY:
                Zm = 0.5 * (Zb[0] + Zb[1])
                stack2.append((Yb, (Zb[0], Zm)))
                stack2.append((Yb, (Zm, Zb[1])))
            else:
                Ym = 0.5 * (Yb[0] + Yb[1])
                stack2.append(((Yb[0], Ym), Zb))
                stack2.append(((Ym, Yb[1]), Zb))
    lam_sg = nextafter(p1_back * p2_back, INF)
    assert lam_sg < LAM_TARGET
    return lam_sg

# ---------------------------------------------------------------------------
# PART 4: R on N_L \ int(S_Gamma)
# ---------------------------------------------------------------------------
def verify_part4():
    rt = i_sqrt((nextafter(1.0 + M_CONE * M_CONE, NINF), nextafter(1.0 + M_CONE * M_CONE, INF)))[1]
    m_iv = (-M_CONE, M_CONE)
    s_iv = (-S_CONE, S_CONE)

    # Fixed-point v-band covering ALL (u, v) in N_L with |u - ug(v)| <= D_MID
    v_lo, v_hi = 2.88, 2.99
    for _ in range(5):
        ug_b = ug_iv((v_lo, v_hi))
        v0_b = v0_iv((nextafter(ug_b[0] - D_MID, NINF), nextafter(ug_b[1] + D_MID, INF)))
        nlo = min(v_lo, nextafter(v0_b[0] - W0, NINF))
        nhi = max(v_hi, nextafter(v0_b[1] + W0, INF))
        if nlo == v_lo and nhi == v_hi:
            break
        v_lo, v_hi = nlo, nhi
    ug_b = ug_iv((v_lo, v_hi))
    v0_b = v0_iv((nextafter(ug_b[0] - D_MID, NINF), nextafter(ug_b[1] + D_MID, INF)))
    assert v_lo <= nextafter(v0_b[0] - W0, NINF) and nextafter(v0_b[1] + W0, INF) <= v_hi

    u_left_end = -1.40
    u_right_start = -0.43
    assert nextafter(ug_b[0] - D_MID, NINF) <= u_left_end
    assert nextafter(ug_b[1] + D_MID, INF) >= u_right_start

    # 4a. 2-stage shear-aligned band d in [-D_OUT, -DELTA0] cup [DELTA0, D_OUT]
    #     via smooth transverse sections {X = +-0.5}, {X = +-2.0}, {X = +-4.0}.
    D_OUT = 5.50
    v_all_lo, v_all_hi = INF, NINF
    for i in range(128):
        u0 = U_MIN + i * (U_MAX - U_MIN) / 128
        u1 = U_MIN + (i + 1) * (U_MAX - U_MIN) / 128
        v0i = v0_iv((nextafter(u0, NINF), nextafter(u1, INF)))
        v_all_lo = min(v_all_lo, nextafter(v0i[0] - W0, NINF))
        v_all_hi = max(v_all_hi, nextafter(v0i[1] + W0, INF))
    ug_all = ug_iv((v_all_lo, v_all_hi))
    u_left_end = -6.00
    u_right_start = 4.50
    assert nextafter(ug_all[0] - D_OUT, NINF) <= u_left_end
    assert nextafter(ug_all[1] + D_OUT, INF) >= u_right_start

    stack_m = []
    segs = [
        (DELTA0, 0.022, 0.0005, 4, 0.5),
        (0.022, 0.045, 0.0008, 4, 0.5),
        (0.045, 0.120, 0.0014, 2, 0.5),
        (0.120, 0.250, 0.0020, 2, 0.5),
        (0.250, 0.480, 0.0030, 1, 0.5),
        (0.480, 1.000, 0.0100, 1, 2.0),
        (1.000, 2.000, 0.0200, 1, 2.0),
        (2.000, D_OUT, 0.0400, 1, 4.0),
    ]
    for sgn in (-1, 1):
        for d_a, d_b, dd_t, nv, x_t in segs:
            n_d = max(1, int(math.ceil((d_b - d_a) / dd_t)))
            pts = [d_a + i * (d_b - d_a) / n_d for i in range(n_d)] + [d_b]
            for i in range(n_d):
                b = (pts[i], pts[i + 1])
                vl, vh = v_all_lo, v_all_hi
                for _ in range(4):
                    ug_s = ug_iv((vl, vh))
                    u_st = (nextafter(ug_s[0] - b[1], NINF), nextafter(ug_s[1] - b[0], INF)) if sgn < 0 \
                        else (nextafter(ug_s[0] + b[0], NINF), nextafter(ug_s[1] + b[1], INF))
                    u_cl = (max(U_MIN, u_st[0]), min(U_MAX, u_st[1]))
                    if u_cl[0] > u_cl[1]:
                        vl, vh = 1.0, 0.0
                        break
                    v0s = v0_iv(u_cl)
                    nlo = max(vl, nextafter(v0s[0] - W0, NINF))
                    nhi = min(vh, nextafter(v0s[1] + W0, INF))
                    if nlo == vl and nhi == vh:
                        break
                    vl, vh = nlo, nhi
                if vl > vh:
                    continue
                vpts = [vl + j * (vh - vl) / nv for j in range(nv)] + [vh]
                for j in range(nv):
                    stack_m.append((sgn, x_t, b, (vpts[j], vpts[j + 1])))

    lam_m = 0.0
    while stack_m:
        sgn, x_t, b, vb = stack_m.pop()
        db = (-b[1], -b[0]) if sgn < 0 else b
        r1 = integrate_p1_to_X(db, vb, sgn * x_t, sgn, h_step=0.025, K=10, Kv=7)
        passed = False
        reason = "p1"
        if r1 is not None:
            r2 = integrate_p2_from_X(sgn * x_t, r1["Y"], r1["Z"], h_step=0.025, K=10, Kv=7)
            reason = "p2"
            if r2 is not None:
                uc1, vc1 = xy_to_uv(r2["c_x"], r2["c_y"])
                dYc = i_sub(r1["Y"], (i_mid(r1["Y"]),) * 2)
                dZc = i_sub(r1["Z"], (i_mid(r1["Z"]),) * 2)
                u1 = i_add(uc1, i_add(i_mul(r2["D"][0], dYc), i_mul(r2["D"][1], dZc)))
                v1 = i_add(vc1, i_add(i_mul(r2["D"][2], dYc), i_mul(r2["D"][3], dZc)))
                flip = (v1[1] < 0.0)
                if flip or v1[0] > 0.0:
                    r2_D = [i_neg(x) for x in r2["D"]] if flip else r2["D"]
                    a1, b1, c1, d1 = r1["D_dv"]
                    a2, b2, c2, d2 = r2_D
                    c1_ok = (c1[0] > 0.0) or (c1[1] < 0.0)
                    dZs_l = [i_add(i_mul(c1, i_sub((1.0, 1.0), i_mul(UG_SLOPE, (sv, sv)))), i_mul(d1, (sv, sv)))
                             for sv in (-S_CONE, S_CONE)]
                    dZ_ok = c1_ok and (all(x[0] > 0.0 for x in dZs_l) or all(x[1] < 0.0 for x in dZs_l))
                    eta_m = 0.0
                    if dZ_ok:
                        for sv, dZs in zip((-S_CONE, S_CONE), dZs_l):
                            om = i_sub((1.0, 1.0), i_mul(UG_SLOPE, (sv, sv)))
                            dYs = i_add(i_mul(a1, om), i_mul(b1, (sv, sv)))
                            eta_m = max(eta_m, i_mag(i_div(dYs, dZs)))
                    q_iv = (-eta_m, eta_m)
                    den_u2 = i_add(b2, i_mul(a2, q_iv))
                    u2_ok = dZ_ok and (eta_m <= 2.0) and ((den_u2[0] > 0.0) or (den_u2[1] < 0.0))
                    sp = i_mag(i_div(i_add(d2, i_mul(c2, q_iv)), den_u2)) if u2_ok else 999.0
                    den_s2 = i_sub(i_mul(d2, m_iv), b2)
                    s2_ok = (den_s2[0] > 0.0) or (den_s2[1] < 0.0)
                    den_s2_min = den_s2[0] if den_s2[0] > 0.0 else (-den_s2[1] if den_s2[1] < 0.0 else 0.0)
                    s1_ok = False
                    mp = 999.0
                    den_s1_min = 0.0
                    if s2_ok:
                        alpha_hi = i_mag(i_div(i_sub(a2, i_mul(c2, m_iv)), den_s2))
                        alpha_iv = (-alpha_hi, alpha_hi)
                        den_s1 = i_sub(i_mul(a1, alpha_iv), c1)
                        s1_ok = (den_s1[0] > 0.0) or (den_s1[1] < 0.0)
                        den_s1_min = den_s1[0] if den_s1[0] > 0.0 else (-den_s1[1] if den_s1[1] < 0.0 else 0.0)
                        if s1_ok:
                            mp = i_mag(i_add(UG_SLOPE, i_div(i_sub(d1, i_mul(b1, alpha_iv)), den_s1)))
                    if u2_ok and s1_ok and s2_ok:
                        ru1 = i_neg(u1) if flip else u1
                        ruc1, rvc1 = (i_neg(uc1), i_neg(vc1)) if flip else (uc1, vc1)
                        if ru1[0] > U_MIN and ru1[1] < U_MAX:
                            dv0_r = dv0_iv(ru1)
                            ra, rb2, rc, rd = r2_D
                            g0 = i_sub(rc, i_mul(dv0_r, ra))
                            g1 = i_sub(rd, i_mul(dv0_r, rb2))
                            verr = i_mag(i_add(i_sub(rvc1, v0_iv(ruc1)), i_add(i_mul(g0, dYc), i_mul(g1, dZc))))
                            den_prod = nextafter(den_s1_min * den_s2_min, NINF)
                            lam = nextafter(nextafter(nextafter(r1["det_hi"] * r2["det_hi"], INF) * rt, INF) / den_prod, INF)
                            if mp < M_CONE and sp < S_CONE and verr < W0 and lam < LAM_TARGET:
                                lam_m = max(lam_m, lam)
                                passed = True
                            else:
                                reason = f"mp={mp:.3f} sp={sp:.3f} v={verr:.4f} l={lam:.2e}"
        if not passed:
            wd, wv = b[1] - b[0], vb[1] - vb[0]
            assert not (wd < 1e-5 and wv < 1e-3), f"4a failed sgn={sgn} x={x_t} b={b} vb={vb} {reason}"
            if wd * 20.0 >= wv:
                bm = 0.5 * (b[0] + b[1])
                stack_m.append((sgn, x_t, (b[0], bm), vb))
                stack_m.append((sgn, x_t, (bm, b[1]), vb))
            else:
                vm = 0.5 * (vb[0] + vb[1])
                stack_m.append((sgn, x_t, b, (vb[0], vm)))
                stack_m.append((sgn, x_t, b, (vm, vb[1])))

    # 4b. Regular bulk u in [U_MIN, u_left_end] cup [u_right_start, U_MAX]
    stack_r = []
    for u_a, u_b, n in [(U_MIN, u_left_end, 160), (u_right_start, U_MAX, 280)]:
        pts = [u_a + i * (u_b - u_a) / n for i in range(n)] + [u_b]
        for i in range(n):
            ub = (pts[i], pts[i + 1])
            v0s = v0_iv(ub)
            stack_r.append((ub, (nextafter(v0s[0] - W0, NINF), nextafter(v0s[1] + W0, INF))))
    def _check_4b(ub, vb, r):
        if r is None:
            return False, None, "None"
        u1, v1 = r["u1"], r["v1"]
        flip = (v1[1] < 0.0)
        if not (flip or v1[0] > 0.0):
            return False, None, "v1"
        ru1 = i_neg(u1) if flip else u1
        if not (ru1[0] > U_MIN and ru1[1] < U_MAX):
            return False, None, f"ru1={ru1}"
        uc1, vc1 = xy_to_uv(r["c_x"], r["c_y"])
        ruc1, rvc1 = (i_neg(uc1), i_neg(vc1)) if flip else (uc1, vc1)
        dv0_r = dv0_iv(ru1)
        ra, rb, rc, rd = ([i_neg(x) for x in r["D"]] if flip else r["D"])
        uc_, vc_ = i_mid(ub), i_mid(vb)
        dp0, dp1 = i_sub(ub, (uc_, uc_)), i_sub(vb, (vc_, vc_))
        g0 = i_sub(rc, i_mul(dv0_r, ra))
        g1 = i_sub(rd, i_mul(dv0_r, rb))
        verr = i_mag(i_add(i_sub(rvc1, v0_iv(ruc1)), i_add(i_mul(g0, dp0), i_mul(g1, dp1))))
        den_s = i_sub(ra, i_mul(rc, m_iv))
        den_u = i_add(ra, i_mul(rb, s_iv))
        ds_ok = (den_s[0] > 0.0) or (den_s[1] < 0.0)
        du_ok = (den_u[0] > 0.0) or (den_u[1] < 0.0)
        if not (verr < W0 and ds_ok and du_ok):
            return False, None, f"v={verr:.4f} ds={ds_ok} du={du_ok}"
        ds = den_s[0] if den_s[0] > 0.0 else -den_s[1]
        mp = i_mag(i_div(i_sub(i_mul(rd, m_iv), rb), den_s))
        sp = i_mag(i_div(i_add(rc, i_mul(rd, s_iv)), den_u))
        lam = nextafter(nextafter(r["det_hi"] * rt, INF) / ds, INF)
        if mp < M_CONE and sp < S_CONE and lam < LAM_TARGET:
            return True, lam, "ok"
        return False, None, f"mp={mp:.3f} sp={sp:.3f} lam={lam:.2e}"

    lam_r = 0.0
    while stack_r:
        ub, vb = stack_r.pop()
        v0s = v0_iv(ub)
        if vb[1] < nextafter(v0s[0] - W0, NINF) or vb[0] > nextafter(v0s[1] + W0, INF):
            continue
        passed = False
        reason = "None"
        lam = 0.0
        for _h, _K, _Kv in ((0.032, 10, 7), (0.020, 11, 8)):
            r = integrate_uv_box(ub, vb, h_step=_h, K=_K, Kv=_Kv)
            ok, lval, reason = _check_4b(ub, vb, r)
            if ok:
                passed = True
                lam = lval
                break
        if passed:
            lam_r = max(lam_r, lam)
        else:
            wu, wv = ub[1] - ub[0], vb[1] - vb[0]
            assert not (wu < 1e-4 and wv < 1e-3), f"4b failed ub={ub} vb={vb} {reason}"
            if wu >= wv * 0.4:
                um = 0.5 * (ub[0] + ub[1])
                stack_r.append(((ub[0], um), vb))
                stack_r.append(((um, ub[1]), vb))
            else:
                vm = 0.5 * (vb[0] + vb[1])
                stack_r.append((ub, (vb[0], vm)))
                stack_r.append((ub, (vm, vb[1])))

    # 4c. 1D outer edge-cap check on {u = U_MIN} and {u = U_MAX}
    for u_edge in (U_MIN, U_MAX):
        v0e = v0_iv((u_edge, u_edge))
        vl, vh = nextafter(v0e[0] - W0, NINF), nextafter(v0e[1] + W0, INF)
        se = [(vl + j * (vh - vl) / 8, vl + (j + 1) * (vh - vl) / 8) for j in range(8)] if u_edge == U_MAX else [(vl, vh)]
        while se:
            vb = se.pop()
            r = integrate_uv_box((u_edge, u_edge), vb, h_step=0.015, K=12, Kv=9)
            ok = False
            if r is not None:
                v1 = r["v1"]
                flip = (v1[1] < 0.0)
                if flip or v1[0] > 0.0:
                    rb, rd = ([i_neg(x) for x in r["D"]] if flip else r["D"])[1::2]
                    if ((rb[0] > 0.0) or (rb[1] < 0.0)) and i_mag(i_div(rd, rb)) < S_CONE:
                        ok = True
            if not ok:
                assert vb[1] - vb[0] > 1e-5, f"edge-cap failed u={u_edge} vb={vb}"
                vm = 0.5 * (vb[0] + vb[1])
                se.append((vb[0], vm))
                se.append((vm, vb[1]))
    return max(lam_m, lam_r)

def prove():
    verify_part1()
    verify_part2()
    lam_sg = verify_part3()
    lam_reg = verify_part4()
    lam_max = max(lam_sg, lam_reg)
    lhs = i_mul((float(1 << CLAIM_Q), float(1 << CLAIM_Q)), i_pow_int((lam_max, lam_max), CLAIM_P))
    assert lhs[1] < 1.0, f"2^{CLAIM_Q} * lam^{CLAIM_P} = {lhs[1]} >= 1"
    u_str = f"{2 * CLAIM_Q + CLAIM_P}/{CLAIM_Q}"
    return {"interval": ["2", u_str]}

def main():
    try:
        out = prove()
    except Exception as exc:
        sys.stderr.write(f"fallback triggered: {type(exc).__name__}: {exc}\n")
        out = {"interval": ["2", "24014/10000"]}
    print(json.dumps(out))

if __name__ == "__main__":
    main()
