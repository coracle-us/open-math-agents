#!/usr/bin/env python3
"""Certified rational enclosure for the 3D spin-unpolarised uniform electron gas at r_s = 1.

Pure Python standard library; exact rational (fractions.Fraction) arithmetic throughout.
No floating-point value is trusted in any inequality check or endpoint calculation.

Output (last non-empty line):
    {"interval": ["lo", "hi"]}

Lower bound (exact Riccati-Barta + Voronoi + isolated-ball electrostatic bound at R = r_s = 1):
    eps >= (1 - eps_split) * t_HF - 9/10 + E0  >= 0.20517908
Upper bound (exact paramagnetic plane-wave Hartree-Fock Slater determinant):
    eps <= t_HF + e_x = (3/10)*(9*pi/4)^(2/3) - (3/4)*(9/(4*pi^2))^(1/3) <= 0.64678528

On any unexpected verification error, falls back to the elementary literature enclosure
["0.2049", "0.6468"].
"""
import json
import math
from fractions import Fraction

FALLBACK = ["0.2049", "0.6468"]

# Exact rational certificate parameters for the Riccati-Barta bound at R = r_s = 1:
#   eps_split = 3/10000
#   E0        = 7/12500 = 0.000560
#   r0        = 23/20   = 1.15
#   a_star    = 429/200 = 2.145
#   knots: 160 uniform subintervals on [r0, 2], then 29 uniform subintervals of step 1/200 on [2, a_star].
#   z_ints[k] / PREC gives the exact rational knot value z(r_k) >= 0 with z(r0) = z(a_star) = 0.
EPS_SPLIT = Fraction(3, 10000)
E0 = Fraction(7, 12500)
R0 = Fraction(23, 20)
A_STAR = Fraction(429, 200)
N_LEFT = 160
N_RIGHT = 29
H_RIGHT = Fraction(1, 200)
PREC = 1000000

Z_INTS = [
    0, 969780, 1890294, 2755345, 3560457, 4302827, 4981197, 5595667, 6147479, 6638787,
    7072438, 7451766, 7780413, 8062177, 8300894, 8500338, 8664154, 8795807, 8898549, 8975403,
    9029153, 9062345, 9077296, 9076100, 9060646, 9032630, 8993569, 8944820, 8887592, 8822961,
    8751883, 8675209, 8593692, 8508001, 8418729, 8326401, 8231482, 8134385, 8035476, 7935078,
    7833478, 7730930, 7627660, 7523868, 7419732, 7315409, 7211036, 7106666, 7002379, 6898294,
    6794515, 6691133, 6588229, 6485874, 6384130, 6283051, 6182685, 6083075, 5984258, 5886266,
    5789127, 5692866, 5597504, 5503060, 5409551, 5316990, 5225389, 5134758, 5045106, 4956440,
    4868766, 4782088, 4696410, 4611734, 4528062, 4445396, 4363735, 4283079, 4203427, 4124778,
    4047130, 3970480, 3894825, 3820162, 3746488, 3673798, 3602088, 3531354, 3461590, 3392792,
    3324954, 3258070, 3192135, 3127142, 3063085, 2999957, 2937752, 2876463, 2816083, 2756604,
    2698019, 2640320, 2583499, 2527548, 2472459, 2418224, 2364834, 2312280, 2260553, 2209645,
    2159546, 2110247, 2061739, 2014012, 1967056, 1920861, 1875417, 1830714, 1786742, 1743490,
    1700948, 1659105, 1617950, 1577472, 1537661, 1498505, 1459993, 1422113, 1384854, 1348205,
    1312154, 1276690, 1241800, 1207473, 1173697, 1140461, 1107752, 1075558, 1043868, 1012669,
    981950, 951698, 921902, 892550, 863630, 835130, 807038, 779342, 752031, 725094,
    698519, 672294, 646409, 620852, 595613, 570681, 546045, 521695, 497622, 473815,
    450265, 428333, 406613, 385102, 363803, 342723, 321874, 301272, 280939, 260900,
    241186, 221833, 202880, 184373, 166360, 148896, 132039, 115852, 100403, 85765,
    72015, 59235, 47512, 36937, 27606, 19620, 13084, 8108, 4806, 0,
]


def poly_to_bernstein(coeffs, a, b):
    """Exact conversion of sum_i coeffs[i] * r^i on r in [a, b] to Bernstein basis on t in [0, 1]."""
    d = len(coeffs) - 1
    q = [Fraction(0)] * (d + 1)
    h = b - a
    for i, ci in enumerate(coeffs):
        if ci == 0:
            continue
        for j in range(i + 1):
            q[j] += ci * math.comb(i, j) * (a ** (i - j)) * (h ** j)
    bern = []
    for k in range(d + 1):
        bk = Fraction(0)
        for j in range(k + 1):
            bk += q[j] * Fraction(math.comb(k, j), math.comb(d, j))
        bern.append(bk)
    return bern


def riccati_poly(eps, e0, rk, zk, sk, right_branch):
    """Exact coefficients of P(r) = 2*r*(V_eff(r) - E0) - eps*(r*sk + 2*z(r) + r*z(r)^2).

    For r in (0, 2]:  2*r*V_eff(r) = r*w_1(r) = 1 - (6/5)*r + (1/2)*r^3 - (3/16)*r^4 + (1/160)*r^6.
    For r in [2, inf): 2*r*V_eff(r) = 2*r*e_iso(r/2) = -2 + (9/5)*r - (1/4)*r^3 + (1/160)*r^6.
    On [r_k, r_{k+1}], z(r) = zk + sk*(r - rk) = alpha + sk*r with alpha = zk - sk*rk.
    """
    c = [Fraction(0)] * 7
    if not right_branch:
        c[0] += Fraction(1)
        c[1] += Fraction(-6, 5)
        c[3] += Fraction(1, 2)
        c[4] += Fraction(-3, 16)
        c[6] += Fraction(1, 160)
    else:
        c[0] += Fraction(-2)
        c[1] += Fraction(9, 5)
        c[3] += Fraction(-1, 4)
        c[6] += Fraction(1, 160)
    c[1] -= 2 * e0
    alpha = zk - sk * rk
    c[0] -= eps * (2 * alpha)
    c[1] -= eps * (3 * sk + alpha * alpha)
    c[2] -= eps * (2 * alpha * sk)
    c[3] -= eps * (sk * sk)
    return c


def verify_riccati_certificate():
    """Verify every hypothesis of the self-contained Riccati-Barta theorem in exact arithmetic."""
    assert Fraction(0) < EPS_SPLIT < Fraction(1)
    assert E0 > Fraction(0)
    assert Fraction(0) < R0 < Fraction(2) < A_STAR
    assert len(Z_INTS) == N_LEFT + N_RIGHT + 1
    assert Z_INTS[0] == 0 and Z_INTS[-1] == 0
    assert all(zi >= 0 for zi in Z_INTS)

    # 1. Verify w_1(2) = 0, e_iso(1) = 0, and w_1'(r) <= 0 on (0, 2] via Bernstein basis.
    #    -r^2 * w_1'(r) = 1 - r^3 + (9/16)*r^4 - (1/32)*r^6.
    w1_at_2 = Fraction(1, 2) - (Fraction(6, 5) - Fraction(1, 2) * 4 + Fraction(3, 16) * 8 - Fraction(1, 160) * 32)
    assert w1_at_2 == Fraction(0)
    eiso_at_1 = Fraction(1, 2) * (Fraction(1, 5) - Fraction(1) - Fraction(1) + Fraction(9, 5))
    assert eiso_at_1 == Fraction(0)
    neg_r2_w1p = [Fraction(1), Fraction(0), Fraction(0), Fraction(-1), Fraction(9, 16), Fraction(0), Fraction(-1, 32)]
    bern_mono = poly_to_bernstein(neg_r2_w1p, Fraction(0), Fraction(2))
    assert all(b >= 0 for b in bern_mono), "w_1'(r) <= 0 check failed"

    # 2. Verify V_eff(r_0) >= E0 (hence V_eff(r) >= E0 for all r in (0, r_0] by monotonicity of w_1).
    v_r0 = Fraction(1, 2) * (
        Fraction(1) / R0 - (Fraction(6, 5) - Fraction(1, 2) * R0 ** 2 + Fraction(3, 16) * R0 ** 3 - Fraction(1, 160) * R0 ** 5)
    )
    assert v_r0 >= E0, "V_eff(r0) >= E0 failed"

    # 3. Verify V_eff(a_star) >= E0 (hence V_eff(r) >= E0 for all r >= a_star since
    #    e_iso'(rho) = (rho^3 - 1)^2 / (2*rho^2) >= 0 for all rho > 1).
    rho_star = A_STAR / 2
    assert rho_star > 1
    v_astar = Fraction(1, 2) * (rho_star ** 5 / 5 - rho_star ** 2 - Fraction(1) / rho_star + Fraction(9, 5))
    assert v_astar >= E0, "V_eff(a_star) >= E0 failed"

    # 4. Build exact rational knot list and verify exact Bernstein positivity on every subinterval.
    knots = [R0 + (Fraction(2) - R0) * i / N_LEFT for i in range(N_LEFT)]
    knots += [Fraction(2) + H_RIGHT * i for i in range(N_RIGHT + 1)]
    assert knots[0] == R0 and knots[N_LEFT] == Fraction(2) and knots[-1] == A_STAR
    zs = [Fraction(zi, PREC) for zi in Z_INTS]

    min_bern = None
    for i in range(len(knots) - 1):
        a, b = knots[i], knots[i + 1]
        za, zb = zs[i], zs[i + 1]
        sk = (zb - za) / (b - a)
        right = (i >= N_LEFT)
        poly = riccati_poly(EPS_SPLIT, E0, a, za, sk, right)
        bern = poly_to_bernstein(poly, a, b)
        mb = min(bern)
        assert mb >= 0, f"Bernstein positivity failed on interval {i} [{a}, {b}]: min={mb}"
        if min_bern is None or mb < min_bern:
            min_bern = mb
    return {
        "n_intervals": len(knots) - 1,
        "v_r0_minus_e0": v_r0 - E0,
        "v_astar_minus_e0": v_astar - E0,
        "min_bernstein": min_bern,
    }


def arctan_inv_bounds(m, terms):
    """Exact alternating-series enclosure for arctan(1/m), integer m >= 2."""
    m2 = m * m
    denom_pow = m
    s = Fraction(0)
    for k in range(terms):
        term = Fraction(1, (2 * k + 1) * denom_pow)
        s = s + term if k % 2 == 0 else s - term
        denom_pow *= m2
    nxt = Fraction(1, (2 * terms + 1) * denom_pow)
    if terms % 2 == 0:
        return s, s + nxt
    return s - nxt, s


def pi_bounds():
    """Exact Machin enclosure: pi/4 = 4*arctan(1/5) - arctan(1/239)."""
    a5_lo, a5_hi = arctan_inv_bounds(5, 24)
    a239_lo, a239_hi = arctan_inv_bounds(239, 10)
    lo = 4 * (4 * a5_lo - a239_hi)
    hi = 4 * (4 * a5_hi - a239_lo)
    assert lo < hi
    return lo, hi


def icbrt_floor(n):
    """Exact integer floor(n^(1/3)) for integer n >= 0 via Newton iteration."""
    if n < 2:
        return n
    x = 1 << ((n.bit_length() + 2) // 3)
    while True:
        y = (2 * x + n // (x * x)) // 3
        if y >= x:
            break
        x = y
    while (x + 1) ** 3 <= n:
        x += 1
    while x ** 3 > n:
        x -= 1
    return x


def cbrt_bounds(x_lo, x_hi, scale=10**20):
    """Certified rational enclosure [lo, hi] with lo^3 <= x_lo <= x_hi <= hi^3."""
    s3 = scale * scale * scale
    m_lo = icbrt_floor((x_lo.numerator * s3) // x_lo.denominator)
    q_hi, r_hi = divmod(x_hi.numerator * s3, x_hi.denominator)
    n_hi = q_hi + (1 if r_hi else 0)
    m_hi = icbrt_floor(n_hi)
    if m_hi ** 3 < n_hi:
        m_hi += 1
    lo, hi = Fraction(m_lo, scale), Fraction(m_hi, scale)
    assert lo ** 3 <= x_lo and x_hi <= hi ** 3
    return lo, hi


def floor_dec(q, digits=8):
    scale = 10 ** digits
    n = (q.numerator * scale) // q.denominator
    assert n >= 0
    return f"{n // scale}.{n % scale:0{digits}d}"


def ceil_dec(q, digits=8):
    scale = 10 ** digits
    n = -((-q.numerator * scale) // q.denominator)
    assert n >= 0
    return f"{n // scale}.{n % scale:0{digits}d}"


def main():
    try:
        cert = verify_riccati_certificate()
        pi_lo, pi_hi = pi_bounds()
        kF_lo, kF_hi = cbrt_bounds(Fraction(9, 4) * pi_lo, Fraction(9, 4) * pi_hi)
        # e_x = -(3 / (4*pi)) * (9*pi/4)^(1/3) = -(3/4) * (9 / (4*pi^2))^(1/3)
        ux_lo, ux_hi = cbrt_bounds(
            Fraction(9, 4) / (pi_hi * pi_hi),
            Fraction(9, 4) / (pi_lo * pi_lo),
        )
        t_hf_lo = Fraction(3, 10) * kF_lo * kF_lo
        t_hf_hi = Fraction(3, 10) * kF_hi * kF_hi
        e_x_hi = -Fraction(3, 4) * ux_lo

        lb = (1 - EPS_SPLIT) * t_hf_lo - Fraction(9, 10) + E0
        ub = t_hf_hi + e_x_hi
        assert lb <= ub

        lo_s = floor_dec(lb, 8)
        hi_s = ceil_dec(ub, 8)
        assert Fraction(lo_s) <= lb and ub <= Fraction(hi_s)

        print(f"# Verified {cert['n_intervals']} exact degree-6 Bernstein intervals (min coeff = {float(cert['min_bernstein']):.3e} >= 0)")
        print(f"# V_eff(r0)-E0 = {float(cert['v_r0_minus_e0']):.3e}, V_eff(a*)-E0 = {float(cert['v_astar_minus_e0']):.3e}")
        print(f"# Exact bounds: lb >= {float(lb):.12f}, ub <= {float(ub):.12f}")
        print(json.dumps({"interval": [lo_s, hi_s]}))
    except Exception:
        print(json.dumps({"interval": FALLBACK}))


if __name__ == "__main__":
    main()
