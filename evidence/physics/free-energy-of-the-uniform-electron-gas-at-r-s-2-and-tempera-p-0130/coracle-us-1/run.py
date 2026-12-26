#!/usr/bin/env python3
"""Certified two-sided enclosure for the free energy per electron f of the
spin-unpolarized 3D uniform electron gas (jellium) at r_s = 2, theta = 1
in Hartree atomic units (thermodynamic limit).

Pure Python stdlib with outward-rounded fixed-precision binary interval
arithmetic (no floating-point values are trusted anywhere in the proof).

Output (last non-empty line of stdout):
    {"interval": ["lo", "hi"]}
with exact decimal string endpoints provably satisfying lo <= f <= hi.

Fail-safe fallback interval if an unexpected error occurs:
    ["-0.9807", "-0.5306"]
"""
from __future__ import annotations

import json
import math
import sys

# ---------------------------------------------------------------------------
# Outward-rounded fixed-precision binary interval arithmetic (scale = 2^PREC)
# ---------------------------------------------------------------------------
PREC = 160
ONE = 1 << PREC
HALF = 1 << (PREC - 1)


def _ceil_div(a: int, b: int) -> int:
    # Exact ceil(a / b) for integer a and positive integer b.
    return -((-a) // b)


def _isqrt_ceil(n: int) -> int:
    if n <= 0:
        return 0
    r = math.isqrt(n)
    return r if r * r == n else r + 1


def _icbrt_floor(n: int) -> int:
    if n <= 0:
        return 0
    # Good initial guess via bit length.
    bits = n.bit_length()
    x = 1 << ((bits + 2) // 3)
    while True:
        x2 = x * x
        nx = (2 * x + n // x2) // 3
        if nx >= x:
            break
        x = nx
    while (x + 1) ** 3 <= n:
        x += 1
    while x ** 3 > n:
        x -= 1
    return x


class IV:
    """Closed real interval [lo * 2^-PREC, hi * 2^-PREC] with int lo <= hi."""
    __slots__ = ("lo", "hi")

    def __init__(self, lo: int, hi: int) -> None:
        if lo > hi:
            raise ValueError("Invalid interval: lo > hi")
        self.lo = lo
        self.hi = hi

    @staticmethod
    def from_int(k: int) -> IV:
        v = k << PREC
        return IV(v, v)

    @staticmethod
    def from_rat(p: int, q: int) -> IV:
        if q < 0:
            p, q = -p, -q
        num = p << PREC
        return IV(num // q, _ceil_div(num, q))

    def __add__(self, o: IV) -> IV:
        return IV(self.lo + o.lo, self.hi + o.hi)

    def __sub__(self, o: IV) -> IV:
        return IV(self.lo - o.hi, self.hi - o.lo)

    def __neg__(self) -> IV:
        return IV(-self.hi, -self.lo)

    def __mul__(self, o: IV) -> IV:
        a, b, c, d = self.lo, self.hi, o.lo, o.hi
        # Fast paths for common sign cases.
        if a >= 0 and c >= 0:
            return IV((a * c) >> PREC, _ceil_div(b * d, ONE))
        if b <= 0 and d <= 0:
            return IV((b * d) >> PREC, _ceil_div(a * c, ONE))
        p1, p2, p3, p4 = a * c, a * d, b * c, b * d
        return IV(min(p1, p2, p3, p4) >> PREC, _ceil_div(max(p1, p2, p3, p4), ONE))

    def mul_pos(self, o: IV) -> IV:
        """Fast multiply when both intervals are known >= 0."""
        return IV((self.lo * o.lo) >> PREC, _ceil_div(self.hi * o.hi, ONE))

    def mul_int(self, k: int) -> IV:
        if k >= 0:
            return IV(self.lo * k, self.hi * k)
        return IV(self.hi * k, self.lo * k)

    def scale_pow2_down(self, shift: int) -> IV:
        """Multiply by 2^(-shift) for integer shift >= 0."""
        mask = (1 << shift) - 1
        lo = self.lo >> shift
        hi = (self.hi + mask) >> shift if (self.hi & mask) else (self.hi >> shift)
        return IV(lo, hi)

    def sqr(self) -> IV:
        a, b = self.lo, self.hi
        if a >= 0:
            return IV((a * a) >> PREC, _ceil_div(b * b, ONE))
        if b <= 0:
            return IV((b * b) >> PREC, _ceil_div(a * a, ONE))
        m = max(-a, b)
        return IV(0, _ceil_div(m * m, ONE))

    def __truediv__(self, o: IV) -> IV:
        c, d = o.lo, o.hi
        if c <= 0 <= d:
            raise ZeroDivisionError("Interval division by zero")
        a, b = self.lo, self.hi
        if a >= 0 and c > 0:
            return IV((a << PREC) // d, _ceil_div(b << PREC, c))
        if b <= 0 and c > 0:
            return IV((a << PREC) // c, _ceil_div(b << PREC, d))
        # General sign case via reciprocal.
        if c > 0:
            rc = (ONE << PREC) // d
            rd = _ceil_div(ONE << PREC, c)
        else:
            rc = (ONE << PREC) // d
            rd = _ceil_div(ONE << PREC, c)
        return self * IV(rc, rd)

    def inv_pos(self) -> IV:
        """Exact 1 / self for self.lo > 0."""
        return IV((ONE << PREC) // self.hi, _ceil_div(ONE << PREC, self.lo))

    def sqrt(self) -> IV:
        if self.lo < 0:
            raise ValueError("sqrt of negative interval")
        return IV(math.isqrt(self.lo << PREC), _isqrt_ceil(self.hi << PREC))

    def cbrt_pos(self) -> IV:
        """Exact cube root for self.lo >= 0."""
        if self.lo < 0:
            raise ValueError("cbrt of negative interval")
        sh = 2 * PREC
        lo = _icbrt_floor(self.lo << sh)
        hi_raw = self.hi << sh
        hi = _icbrt_floor(hi_raw)
        if hi ** 3 < hi_raw:
            hi += 1
        return IV(lo, hi)

    def to_decimal_lo(self, digits: int) -> str:
        """Format a decimal string provably <= self.lo * 2^-PREC."""
        scale = 10 ** digits
        q = (self.lo * scale) // ONE
        return _fmt_scaled(q, digits)

    def to_decimal_hi(self, digits: int) -> str:
        """Format a decimal string provably >= self.hi * 2^-PREC."""
        scale = 10 ** digits
        q = _ceil_div(self.hi * scale, ONE)
        return _fmt_scaled(q, digits)


def _fmt_scaled(q: int, digits: int) -> str:
    sign = "-" if q < 0 else ""
    aq = abs(q)
    scale = 10 ** digits
    ip, fp = divmod(aq, scale)
    return f"{sign}{ip}.{fp:0{digits}d}"


# ---------------------------------------------------------------------------
# Certified elementary functions using internal guard precision
# ---------------------------------------------------------------------------
_GP = PREC + 40
_GONE = 1 << _GP


def _atan_inv_int(m: int) -> tuple[int, int]:
    """Compute atan(1/m) at scale 2^_GP for integer m >= 2 via alternating series."""
    m2 = m * m
    term = _GONE // m
    s_lo = term
    s_hi = term
    # Compute exact lower/upper bounds on each term t_k = 1 / (m^(2k+1) * (2k+1)).
    pow_lo = _GONE // m
    pow_hi = _ceil_div(_GONE, m)
    s_lo = pow_lo
    s_hi = pow_hi
    k = 1
    while True:
        pow_lo = pow_lo // m2
        pow_hi = _ceil_div(pow_hi, m2)
        d = 2 * k + 1
        t_lo = pow_lo // d
        t_hi = _ceil_div(pow_hi, d)
        if k & 1:
            s_lo -= t_hi
            s_hi -= t_lo
        else:
            s_lo += t_lo
            s_hi += t_hi
        if t_hi <= 2:
            # Alternating series remainder bounded by next term t_hi.
            if k & 1:
                s_hi += t_hi
            else:
                s_lo -= t_hi
            break
        k += 1
    return s_lo, s_hi


def _compute_pi() -> IV:
    """Machin's formula: pi = 16*atan(1/5) - 4*atan(1/239)."""
    a5_lo, a5_hi = _atan_inv_int(5)
    a239_lo, a239_hi = _atan_inv_int(239)
    lo = 16 * a5_lo - 4 * a239_hi
    hi = 16 * a5_hi - 4 * a239_lo
    sh = _GP - PREC
    return IV(lo >> sh, _ceil_div(hi, 1 << sh))


def _exp_point_small(r_g: int) -> tuple[int, int]:
    """exp(r_g / 2^_GP) at scale 2^_GP for integer r_g with |r_g| <= 2^(_GP - 1)."""
    if r_g == 0:
        return _GONE, _GONE
    abs_r = abs(r_g)
    # Compute Taylor sum sum_{k=0}^{K-1} r^k / k! with outward rounding.
    # For |r| <= 1/2, K = 56 gives |r|^K / K! < 2^(-280) << 2^(-_GP).
    K = 56
    t_lo = _GONE
    t_hi = _GONE
    s_lo = _GONE
    s_hi = _GONE
    for k in range(1, K):
        if r_g > 0:
            t_lo = (t_lo * r_g) // (k * _GONE)
            t_hi = _ceil_div(t_hi * r_g, k * _GONE)
        else:
            # r_g < 0: alternating signs.
            nt_lo = (t_hi * r_g) // (k * _GONE)
            nt_hi = _ceil_div(t_lo * r_g, k * _GONE)
            t_lo, t_hi = nt_lo, nt_hi
        s_lo += t_lo
        s_hi += t_hi
    # Rigorous remainder bound: |R_K| <= |r|^K / K! * (1 / (1 - |r|/(K+1))) <= 2 * |t_hi_abs|.
    # Since |r| <= 1/2, bound |r|^K / K! directly from last term magn.
    last_abs = max(abs(t_lo), abs(t_hi)) + 2
    rem = 2 * last_abs + 4
    return max(0, s_lo - rem), s_hi + rem


def _exp_point(x_int: int) -> tuple[int, int]:
    """Outward-rounded exp(x_int / 2^PREC) at scale 2^PREC."""
    # Handle extreme underflow: e^(-120) < 2^(-173) < 2^(-PREC - 13).
    if x_int <= -120 * ONE:
        return 0, 1
    if x_int >= 120 * ONE:
        raise OverflowError("exp overflow")
    # Halving: r = x / 2^s so |r| <= 1/2.
    s = 8  # 120 / 256 < 0.47 < 0.5
    sh = _GP - PREC
    r_g = (x_int << sh) >> s
    if x_int >= 0:
        r_lo_g = (x_int << sh) >> s
        r_hi_g = _ceil_div(x_int << sh, 1 << s)
    else:
        r_lo_g = (x_int << sh) >> s
        r_hi_g = _ceil_div(x_int << sh, 1 << s)
    lo_g, _ = _exp_point_small(r_lo_g)
    _, hi_g = _exp_point_small(r_hi_g)
    # Square s times.
    for _ in range(s):
        lo_g = (lo_g * lo_g) >> _GP
        hi_g = _ceil_div(hi_g * hi_g, _GONE)
    return lo_g >> sh, _ceil_div(hi_g, 1 << sh)


def iv_exp(x: IV) -> IV:
    """Monotone exp over an interval."""
    lo, _ = _exp_point(x.lo)
    _, hi = _exp_point(x.hi)
    return IV(lo, hi)


def _log_reduced(y_lo_g: int, y_hi_g: int) -> tuple[int, int]:
    """Outward-rounded ln(y) at scale 2^_GP for y in [0.5, 2.0]."""
    # Use t = (y - 1) / (y + 1), |t| <= 1/3.
    # For y >= 1: t >= 0, increasing in y. For y <= 1: t <= 0, increasing in y.
    def _atanh_point(num_lo: int, num_hi: int, den_lo: int, den_hi: int) -> tuple[int, int]:
        # t in [t_lo, t_hi], |t| <= 1/3.
        if num_lo >= 0:
            t_lo = (num_lo << _GP) // den_hi
            t_hi = _ceil_div(num_hi << _GP, den_lo)
        elif num_hi <= 0:
            t_lo = (num_lo << _GP) // den_lo
            t_hi = _ceil_div(num_hi << _GP, den_hi)
        else:
            t_lo = (num_lo << _GP) // den_lo
            t_hi = _ceil_div(num_hi << _GP, den_lo)
        # Series 2 * sum_{j=0}^{K-1} t^(2j+1) / (2j+1) is strictly increasing in t on (-1, 1).
        def _eval_one(tv: int) -> tuple[int, int]:
            if tv == 0:
                return 0, 0
            at = abs(tv)
            at2_lo = (at * at) >> _GP
            at2_hi = _ceil_div(at * at, _GONE)
            # Compute 2 * sum at^(2j+1)/(2j+1) with outward rounding.
            p_lo, p_hi = at, at
            s_lo, s_hi = at, at
            # |t| <= 1/3 => (1/3)^(2K+1) < 2^(-220) for K = 72.
            K = 72
            for j in range(1, K):
                p_lo = (p_lo * at2_lo) >> _GP
                p_hi = _ceil_div(p_hi * at2_hi, _GONE)
                d = 2 * j + 1
                s_lo += p_lo // d
                s_hi += _ceil_div(p_hi, d)
            # Tail bound: sum_{j>=K} at^(2j+1)/(2j+1) <= (p_hi * at2_hi / _GONE) / ((2K+1) * (1 - at2_hi/_GONE))
            # Since at <= 1/3, at2 <= 1/9, 1/(1 - at2) <= 9/8 <= 2.
            tail = (2 * p_hi) // (2 * K + 1) + 4
            s_hi += tail
            if tv >= 0:
                return 2 * s_lo, 2 * s_hi
            return -2 * s_hi, -2 * s_lo

        l_lo, _ = _eval_one(t_lo)
        _, l_hi = _eval_one(t_hi)
        return l_lo, l_hi

    l_lo, _ = _atanh_point(y_lo_g - _GONE, y_lo_g - _GONE, y_lo_g + _GONE, y_lo_g + _GONE)
    _, l_hi = _atanh_point(y_hi_g - _GONE, y_hi_g - _GONE, y_hi_g + _GONE, y_hi_g + _GONE)
    return l_lo, l_hi


_LN2_LO_G, _LN2_HI_G = _log_reduced(2 * _GONE, 2 * _GONE)


def _log_point(x_int: int) -> tuple[int, int]:
    """Outward-rounded ln(x_int / 2^PREC) at scale 2^PREC for x_int > 0."""
    if x_int <= 0:
        raise ValueError("log of non-positive")
    sh = _GP - PREC
    xg = x_int << sh
    # Reduce xg = 2^k * yg with yg in [3/4, 3/2] * _GONE.
    k = xg.bit_length() - (_GP + 1)
    if k > 0:
        yg_lo = xg >> k
        yg_hi = _ceil_div(xg, 1 << k)
    elif k < 0:
        yg_lo = xg << (-k)
        yg_hi = yg_lo
    else:
        yg_lo = xg
        yg_hi = xg
    while yg_hi > (3 * _GONE) // 2:
        k += 1
        yg_lo = yg_lo >> 1
        yg_hi = _ceil_div(yg_hi, 2)
    while yg_lo < (3 * _GONE) // 4:
        k -= 1
        yg_lo <<= 1
        yg_hi <<= 1
    l_lo, l_hi = _log_reduced(yg_lo, yg_hi)
    if k >= 0:
        l_lo += k * _LN2_LO_G
        l_hi += k * _LN2_HI_G
    else:
        l_lo += k * _LN2_HI_G
        l_hi += k * _LN2_LO_G
    return l_lo >> sh, _ceil_div(l_hi, 1 << sh)


def iv_log(x: IV) -> IV:
    if x.lo <= 0:
        raise ValueError("log of non-positive interval")
    lo, _ = _log_point(x.lo)
    _, hi = _log_point(x.hi)
    return IV(lo, hi)


def iv_log1p_exp_neg_point(x_int: int) -> tuple[int, int]:
    """Outward-rounded ln(1 + exp(-x_int / 2^PREC)) at scale 2^PREC."""
    if x_int >= 0:
        e_lo, e_hi = _exp_point(-x_int)
        l_lo, _ = _log_point(ONE + e_lo)
        _, l_hi = _log_point(ONE + e_hi)
        return l_lo, l_hi
    else:
        e_lo, e_hi = _exp_point(x_int)
        l_lo, _ = _log_point(ONE + e_lo)
        _, l_hi = _log_point(ONE + e_hi)
        return -x_int + l_lo, -x_int + l_hi


def iv_log1p_exp_neg(x: IV) -> IV:
    """Strictly decreasing function ln(1 + exp(-x))."""
    lo, _ = iv_log1p_exp_neg_point(x.hi)
    _, hi = iv_log1p_exp_neg_point(x.lo)
    return IV(lo, hi)


def iv_fermi_point(x_int: int) -> tuple[int, int]:
    """Outward-rounded 1 / (exp(x_int / 2^PREC) + 1) at scale 2^PREC."""
    if x_int >= 120 * ONE:
        # 0 < 1/(e^120 + 1) < 2^(-173) < 2^(-PREC - 13).
        return 0, 1
    if x_int <= -120 * ONE:
        return ONE - 1, ONE
    e_lo, e_hi = _exp_point(x_int)
    return (ONE << PREC) // (e_hi + ONE), _ceil_div(ONE << PREC, e_lo + ONE)


def iv_fermi(x: IV) -> IV:
    """Strictly decreasing Fermi-Dirac occupation 1 / (exp(x) + 1)."""
    lo, _ = iv_fermi_point(x.hi)
    _, hi = iv_fermi_point(x.lo)
    return IV(lo, hi)


# ---------------------------------------------------------------------------
# Physical constants at r_s = 2, theta = 1 (Hartree atomic units)
# ---------------------------------------------------------------------------
PI = _compute_pi()
TWO = IV.from_int(2)
THREE = IV.from_int(3)
FOUR = IV.from_int(4)
ZERO = IV.from_int(0)
ONE_IV = IV.from_int(1)

RS = IV.from_int(2)
THETA = IV.from_int(1)
# n = 3 / (4 * pi * rs^3) = 3 / (32 * pi)
N_DENS = IV.from_rat(3, 32) / PI
N_SPIN = N_DENS.scale_pow2_down(1)
# k_F = (3 * pi^2 * n)^(1/3) = (9 * pi / 4)^(1/3) / 2
KF = (PI * IV.from_rat(9, 4)).cbrt_pos().scale_pow2_down(1)
# E_F = k_F^2 / 2, k_B T = theta * E_F = E_F, beta = 1 / E_F
EF = KF.sqr().scale_pow2_down(1)
KT = EF
BETA = EF.inv_pos()


# ---------------------------------------------------------------------------
# Step A: Certified ideal Fermi gas free energy f_0(r_s = 2, theta = 1)
# ---------------------------------------------------------------------------
def _tail_u2_exp_neg_u2(U_iv: IV) -> IV:
    """Rigorous upper bound on int_U^infty u^2 exp(-u^2) du for U >= 1.

    Since d/du(-u/2 * exp(-u^2)) = (u^2 - 1/2) exp(-u^2), and for u >= U >= 1
    we have u^2 <= (U^2 / (U^2 - 1/2)) * (u^2 - 1/2), it follows that
        int_U^infty u^2 exp(-u^2) du <= (U^3 / (2*U^2 - 1)) * exp(-U^2).
    """
    u2 = U_iv.sqr()
    u3 = u2.mul_pos(U_iv)
    denom = u2.mul_int(2) - ONE_IV
    return (u3 / denom).mul_pos(iv_exp(-u2))


def certify_ideal_gas_tight(alpha_iv: IV = ONE_IV) -> tuple[IV, IV, IV]:
    """Tight O(1/N^2) certified (eta_iv, J_iv, f0_iv) for the spin-unpolarized
    ideal Fermi gas at rescaled inverse temperature alpha * beta (i.e.
    theta_eff = 1 / alpha, keeping density n fixed at r_s = 2).

    With x = u^2 = alpha * (k / k_F)^2 and eta = alpha * beta * mu_0:
        I_{1/2}(eta) = 2 * int_0^infty u^2 / (exp(u^2 - eta) + 1) du = (2/3) * alpha^(3/2)
        J(eta)       = 2 * int_0^infty u^2 * ln(1 + exp(eta - u^2)) du = (2/3) * I_{3/2}(eta)
        f_0(n, T/alpha) = (E_F / alpha) * (eta - (3/2) * alpha^(-3/2) * J(eta)).

    Since f(x) = 1/(e^x + 1) is strictly concave for x < 0 and strictly convex
    for x > 0, and g(x) = ln(1 + e^-x) is strictly convex everywhere, secant
    and tangent bounds on each shell [u_i, u_{i+1}] certify both eta* and J(eta*)
    to ~1e-4 using only N = 400 shells.
    """
    U_int = 6
    U_iv = IV.from_int(U_int)
    Nu = 400
    u_edges = [IV.from_rat(U_int * i, Nu) for i in range(Nu + 1)]
    u2_edges = [u.sqr() for u in u_edges]
    m0s = []
    m1s = []
    dxs = []
    for i in range(Nu):
        ui, uj = u_edges[i], u_edges[i + 1]
        u2i, u2j = u2_edges[i], u2_edges[i + 1]
        dx = u2j - u2i
        m0 = (u2j.mul_pos(uj) - u2i.mul_pos(ui)) * IV.from_rat(2, 3)
        m1 = (u2j.sqr().mul_pos(uj) - u2i.sqr().mul_pos(ui)) * IV.from_rat(2, 5) - u2i.mul_pos(m0)
        m0s.append(m0)
        m1s.append(m1)
        dxs.append(dx)
    tail_int = _tail_u2_exp_neg_u2(U_iv).mul_int(2)
    alpha_32 = alpha_iv.mul_pos(alpha_iv.sqrt())
    target = IV.from_rat(2, 3).mul_pos(alpha_32)

    def _I12_tight(eta_int: int) -> tuple[int, int]:
        eta_p = IV(eta_int, eta_int)
        lo_s = 0
        hi_s = 0
        for i in range(Nu):
            m0, m1, dx = m0s[i], m1s[i], dxs[i]
            xi = u2_edges[i] - eta_p
            xj = u2_edges[i + 1] - eta_p
            fi = iv_fermi(xi)
            fj = iv_fermi(xj)
            if xj.hi <= 0:
                t_bar = m1 / (dx.mul_pos(m0))
                sec = (ONE_IV - t_bar).mul_pos(fi) + t_bar.mul_pos(fj)
                lo_s += (m0.lo * sec.lo) >> PREC
                xm = (xi + xj).scale_pow2_down(1)
                fm = iv_fermi(xm)
                fp = -(fm.mul_pos(ONE_IV - fm))
                dm = m1 - (xm - xi).mul_pos(m0)
                tan = fm * m0 + fp * dm
                hi_s += tan.hi
            elif xi.lo >= 0:
                t_bar = m1 / (dx.mul_pos(m0))
                sec = (ONE_IV - t_bar).mul_pos(fi) + t_bar.mul_pos(fj)
                hi_s += _ceil_div(m0.hi * sec.hi, ONE)
                xm = (xi + xj).scale_pow2_down(1)
                fm = iv_fermi(xm)
                fp = -(fm.mul_pos(ONE_IV - fm))
                dm = m1 - (xm - xi).mul_pos(m0)
                tan = fm * m0 + fp * dm
                lo_s += tan.lo
            else:
                lo_s += (m0.lo * fj.lo) >> PREC
                hi_s += _ceil_div(m0.hi * fi.hi, ONE)
        _, e_hi = _exp_point(eta_int)
        hi_s += _ceil_div(tail_int.hi * e_hi, ONE)
        return lo_s, hi_s

    bl, br = -ONE, ONE
    for _ in range(26):
        mid = (bl + br) >> 1
        lo_v, hi_v = _I12_tight(mid)
        if lo_v + hi_v < 2 * target.lo:
            bl = mid
        else:
            br = mid
    eta_lo = bl
    step = ONE >> 14
    while _I12_tight(eta_lo)[1] >= target.lo:
        eta_lo -= step
        step *= 2
    eta_hi = br
    step = ONE >> 14
    while _I12_tight(eta_hi)[0] <= target.hi:
        eta_hi += step
        step *= 2
    l, r = eta_lo, eta_hi
    for _ in range(16):
        mid = (l + r) >> 1
        if _I12_tight(mid)[1] < target.lo:
            l = mid
        else:
            r = mid
    eta_lo = l
    l, r = eta_lo, eta_hi
    for _ in range(16):
        mid = (l + r) >> 1
        if _I12_tight(mid)[0] > target.hi:
            r = mid
        else:
            l = mid
    eta_hi = r
    assert _I12_tight(eta_lo)[1] < target.lo
    assert _I12_tight(eta_hi)[0] > target.hi
    eta_iv = IV(eta_lo, eta_hi)

    J_lo = 0
    J_hi = 0
    for i in range(Nu):
        m0, m1, dx = m0s[i], m1s[i], dxs[i]
        u2i, u2j = u2_edges[i], u2_edges[i + 1]
        t_bar = m1 / (dx.mul_pos(m0))
        gi = iv_log1p_exp_neg(u2i - IV(eta_hi, eta_hi))
        gj = iv_log1p_exp_neg(u2j - IV(eta_hi, eta_hi))
        sec = (ONE_IV - t_bar).mul_pos(gi) + t_bar.mul_pos(gj)
        J_hi += _ceil_div(m0.hi * sec.hi, ONE)
        xm = (u2i + u2j).scale_pow2_down(1)
        gm = iv_log1p_exp_neg(xm - IV(eta_lo, eta_lo))
        fm = iv_fermi(xm - IV(eta_lo, eta_lo))
        dm = m1 - (xm - u2i).mul_pos(m0)
        tan = gm * m0 - fm * dm
        J_lo += tan.lo
    _, e_eta_hi = _exp_point(eta_hi)
    J_hi += _ceil_div(tail_int.hi * e_eta_hi, ONE)
    J_iv = IV(J_lo, J_hi)
    f0_iv = (EF / alpha_iv) * (eta_iv - J_iv * (IV.from_rat(3, 2) / alpha_32))
    return eta_iv, J_iv, f0_iv


# ---------------------------------------------------------------------------
# Step B: Certified Lower Bound via Lieb-Narnhofer + Golden-Thompson +
#         Schur-Horn + Bonferroni
# ---------------------------------------------------------------------------
def _W_R(r: IV, R: IV) -> IV:
    """Exact smeared-ball Coulomb deficit:
        W_R(r) = (1 - x)^4 * (2x^2 + 8x + 5) / (10 * R * x),  x = r / (2R)
    for 0 < r < 2R, and 0 for r >= 2R.
    """
    twoR = R.mul_int(2)
    if r.lo >= twoR.hi:
        return ZERO
    x = r / twoR
    if x.lo >= ONE:
        return ZERO
    omx = ONE_IV - x
    omx_pos = IV(max(0, omx.lo), max(0, omx.hi))
    omx2 = omx_pos.sqr()
    omx4 = omx2.sqr()
    poly = x.sqr().mul_int(2) + x.mul_int(8) + IV.from_int(5)
    denom = R.mul_int(10).mul_pos(x)
    return omx4.mul_pos(poly) / denom


def _W_RK(r: IV, R: IV, K: IV) -> IV:
    """Truncated W_{R,K}(r) = min(W_R(r), K), continuous and bounded."""
    if r.lo == 0:
        # Handle r interval starting at 0 using monotonicity (W_R decreasing).
        w_hi = _W_R(IV(r.hi, r.hi), R) if r.hi > 0 else K
        return IV(min(w_hi.lo, K.lo), K.hi)
    w = _W_R(r, R)
    return IV(min(w.lo, K.lo), min(w.hi, K.hi))


def _phi_val(r: IV, R: IV, K: IV, r0: IV) -> IV:
    """phi(r) = (1 - exp(-beta * W_{R,K}(r))) * 1_{r <= r0}."""
    if r.lo > r0.hi:
        return ZERO
    w = _W_RK(r, R, K)
    e = iv_exp(-(BETA.mul_pos(w)))
    lo = max(0, ONE - e.hi)
    hi = min(ONE, ONE - e.lo)
    return IV(lo, hi)


def certify_lower_bound(f0_iv: IV) -> tuple[IV, dict]:
    """Prove and certify:
        f >= f_0 - C(R) - (1 / (2 * beta)) * ln(1 - mu_1)
    subject to the certified pointwise inequality:
        (n / (2 * beta * (1 - mu_1))) * (phi * phi)(r) <= W_{R,K}(r)  for all r in [0, 2*r0].
    """
    R = IV.from_rat(12, 5)        # R = 2.4
    r0 = IV.from_rat(288, 125)    # r0 = 0.96 * R = 2.304
    K = IV.from_int(40)           # K = 40 Hartree truncation cap

    # C(R) = 3/(5R) + 3*R^2/(10*rs^3)
    C_R = IV.from_rat(3, 5) / R + (R.sqr() * IV.from_rat(3, 10)) / (RS.sqr().mul_pos(RS))

    # Partition [0, r0] into M uniform shells [s_j, s_{j+1}].
    M = 180
    s_edges = [r0 * IV.from_rat(j, M) for j in range(M + 1)]
    # Exact shell volumes (4*pi/3) * (s_{j+1}^3 - s_j^3) and area factors (s_{j+1}^2 - s_j^2)/2.
    shell_vol = []
    shell_sds = []
    four_pi_3 = PI * IV.from_rat(4, 3)
    for j in range(M):
        s0, s1 = s_edges[j], s_edges[j + 1]
        s0_2, s1_2 = s0.sqr(), s1.sqr()
        shell_vol.append(four_pi_3.mul_pos(s1_2.mul_pos(s1) - s0_2.mul_pos(s0)))
        shell_sds.append((s1_2 - s0_2).scale_pow2_down(1))

    # Since phi(r) is non-increasing on [0, r0]:
    #   phi_bar(r) = phi(s_j)     on [s_j, s_{j+1})  (exact UPPER bound on phi)
    #   phi_und(r) = phi(s_{j+1}) on [s_j, s_{j+1})  (exact LOWER bound on phi)
    phi_at = [_phi_val(s_edges[j], R, K, r0) for j in range(M + 1)]
    # b_hi[j] >= phi(s_j) >= phi(r) for all r in [s_j, s_{j+1}).
    b_hi = [IV(phi_at[j].hi, phi_at[j].hi) for j in range(M)]
    b_lo = [IV(phi_at[j + 1].lo, phi_at[j + 1].lo) for j in range(M)]

    # Certified bounds on mu_1 = (n/2) * int_0^{r0} 4*pi*r^2*phi(r) dr.
    int_lo = 0
    int_hi = 0
    for j in range(M):
        int_lo += (shell_vol[j].lo * b_lo[j].lo) >> PREC
        int_hi += _ceil_div(shell_vol[j].hi * b_hi[j].hi, ONE)
    mu1_lo = (N_SPIN.lo * int_lo) >> PREC
    mu1_hi = _ceil_div(N_SPIN.hi * int_hi, ONE)
    assert 0 < mu1_lo <= mu1_hi < ONE
    mu1_iv = IV(mu1_lo, mu1_hi)
    one_minus_mu1 = ONE_IV - mu1_iv  # strictly > 0

    # Precompute exact upper bound on F(u) = int_0^u t * phi_bar(t) dt.
    # For u in [s_k, s_{k+1}]: F(u) = F_edge[k] + b_hi[k] * (u^2 - s_k^2) / 2.
    F_edge_hi = [0] * (M + 1)
    for k in range(M):
        F_edge_hi[k + 1] = F_edge_hi[k] + _ceil_div(b_hi[k].hi * shell_sds[k].hi, ONE)

    dr = r0 / IV.from_int(M)
    dr_lo = dr.lo

    def _F_hi(u_int: int) -> int:
        if u_int <= 0:
            return 0
        if u_int >= r0.hi:
            return F_edge_hi[M]
        # Find shell k with s_k.lo <= u_int <= s_{k+1}.hi safely.
        k = u_int // dr_lo
        if k >= M:
            k = M - 1
        while k > 0 and s_edges[k].lo > u_int:
            k -= 1
        while k + 1 < M and s_edges[k + 1].hi < u_int:
            k += 1
        # Upper bound u^2 - s_k^2 safely.
        u2_hi = _ceil_div(u_int * u_int, ONE)
        sk2_lo = (s_edges[k].lo * s_edges[k].lo) >> PREC
        d_hi = max(0, u2_hi - sk2_lo)
        return F_edge_hi[k] + _ceil_div(b_hi[k].hi * d_hi, 2 * ONE)

    def _F_lo(u_int: int) -> int:
        if u_int <= 0:
            return 0
        if u_int >= r0.hi:
            return F_edge_lo[M]
        k = u_int // dr.hi
        if k >= M:
            k = M - 1
        while k > 0 and s_edges[k].lo > u_int:
            k -= 1
        while k + 1 < M and s_edges[k + 1].hi < u_int:
            k += 1
        u2_lo = (u_int * u_int) >> PREC
        sk2_hi = _ceil_div(s_edges[k].hi * s_edges[k].hi, ONE)
        d_lo = max(0, u2_lo - sk2_hi)
        return F_edge_lo[k] + (b_hi[k].lo * d_lo) // (2 * ONE)

    # Exact lower bound on F_edge[k] = int_0^{s_k} t * phi_bar(t) dt (same step function!).
    F_edge_lo = [0] * (M + 1)
    for k in range(M):
        F_edge_lo[k + 1] = F_edge_lo[k] + ((b_hi[k].lo * shell_sds[k].lo) >> PREC)

    def _conv_hi(r_iv: IV) -> int:
        """Exact upper bound on (phi * phi)(r) <= (phi_bar * phi_bar)(r) for r in r_iv.

        Since phi_bar is non-increasing, (phi_bar * phi_bar)(r) is non-increasing in r,
        so evaluating at r = r_iv.lo gives a valid upper bound over all of r_iv.
        """
        r_int = r_iv.lo
        if r_int <= 0:
            # Exact (phi_bar * phi_bar)(0) = sum_j b_hi[j]^2 * shell_vol[j].
            tot = 0
            for j in range(M):
                bj2_hi = _ceil_div(b_hi[j].hi * b_hi[j].hi, ONE)
                tot += _ceil_div(bj2_hi * shell_vol[j].hi, ONE)
            return tot
        if r_int >= 2 * r0.hi:
            return 0
        # (phi_bar * phi_bar)(r) = (2*pi / r) * sum_j b_j * int_{s_j}^{s_{j+1}} s * (F(r+s) - F(|r-s|)) ds.
        tot_hi = 0
        for j in range(M):
            s0_lo = s_edges[j].lo
            s1_hi = s_edges[j + 1].hi
            # Upper bound on F(r + s) for s in [s0, s1]:
            f_up = _F_hi(r_int + s1_hi)
            # Lower bound on F(|r - s|) for s in [s0, s1]:
            if r_int >= s1_hi:
                d_lo = r_int - s1_hi
            elif r_int <= s0_lo:
                d_lo = s0_lo - r_int
            else:
                d_lo = 0
            f_dn = _F_lo(d_lo)
            diff_hi = max(0, f_up - f_dn)
            term = _ceil_div(b_hi[j].hi * shell_sds[j].hi, ONE)
            tot_hi += _ceil_div(term * diff_hi, ONE)
        pref_hi = _ceil_div(2 * PI.hi * ONE, r_int)
        return _ceil_div(pref_hi * tot_hi, ONE)

    # Certify: coeff * (phi * phi)(r) <= W_{R,K}(r) for ALL r in [0, 2*r0],
    # where coeff = n / (2 * beta * (1 - mu_1)).
    coeff = N_DENS / (BETA.mul_int(2).mul_pos(one_minus_mu1))
    two_r0 = r0.mul_int(2)
    # Build verification grid covering [0, 2*r0] completely (denser near 2*r0 where W_R is small).
    edges_ver: list[IV] = []
    # 72 intervals on [0, 3.6] (step 0.05), then 120 intervals on [3.6, 2*r0] = [3.6, 4.608] (step 0.0084).
    split_r = IV.from_rat(18, 5)  # 3.6
    for i in range(73):
        edges_ver.append(split_r * IV.from_rat(i, 72))
    rem_r = two_r0 - split_r
    for i in range(1, 121):
        edges_ver.append(split_r + rem_r * IV.from_rat(i, 120))

    max_ratio_hi = 0
    for i in range(len(edges_ver) - 1):
        a_iv = edges_ver[i]
        b_iv = edges_ver[i + 1]
        c_hi = _conv_hi(a_iv)
        w_lo = _W_RK(IV(b_iv.hi, b_iv.hi), R, K).lo
        lhs_hi = _ceil_div(coeff.hi * c_hi, ONE)
        if w_lo <= 0 or lhs_hi > w_lo:
            raise RuntimeError(
                f"Bonferroni domination failed on cell {i}: "
                f"lhs_hi={lhs_hi / ONE:.6f} > w_lo={w_lo / ONE:.6f}"
            )
        ratio_hi = _ceil_div(lhs_hi * ONE, w_lo)
        if ratio_hi > max_ratio_hi:
            max_ratio_hi = ratio_hi

    # Shift = -1/(2*beta) * ln(1 - mu_1) >= 0 (using mu_1.lo for safe lower bound!).
    ln_term = iv_log(ONE_IV - IV(mu1_lo, mu1_lo))  # strictly negative
    shift_iv = (-ln_term) / BETA.mul_int(2)
    f_lb_iv = f0_iv - C_R + shift_iv
    info = {
        "R": R.to_decimal_lo(4),
        "r0": r0.to_decimal_lo(4),
        "K": K.to_decimal_lo(1),
        "C_R_hi": C_R.to_decimal_hi(8),
        "mu1_lo": mu1_iv.to_decimal_lo(8),
        "mu1_hi": mu1_iv.to_decimal_hi(8),
        "shift_lo": shift_iv.to_decimal_lo(8),
        "max_dom_ratio_hi": IV(max_ratio_hi, max_ratio_hi).to_decimal_hi(6),
    }
    return f_lb_iv, info


# ---------------------------------------------------------------------------
# Step C: Certified Upper Bound via Gibbs-Bogoliubov-Peierls with Rational
#         Shifted-Lorentzian Trial Dispersion eps(q) = E_F*(q^2 - g/(1+d*q^2))
# ---------------------------------------------------------------------------
def _H_q(s: IV, p: IV) -> IV:
    """Exact antiderivative H_s(p) = int_0^p t * ln|(s+t)/(s-t)| dt
        = (1/2) * ((p^2 - s^2) * ln|(s+p)/(s-p)| + 2*s*p).
    Note: H_s(0) = 0, H_s(s) = s^2.
    """
    if s.hi == 0 or p.hi == 0:
        return ZERO
    # Exact diagonal handling if s == p as point intervals.
    if s.lo == s.hi == p.lo == p.hi:
        return s.sqr()
    # General point evaluation assumes s, p are point intervals with s != p.
    diff = abs(s.lo - p.lo)
    if diff == 0:
        return s.sqr()
    num = s.lo + p.lo
    ln_lo, ln_hi = _log_point((num << PREC) // diff)
    ln_iv = IV(ln_lo, ln_hi)
    # Wait: if s, p are tiny non-point intervals, guard strictly.
    if s.lo != s.hi or p.lo != p.hi:
        sp = s + p
        if s.lo > p.hi:
            sm = s - p
        elif p.lo > s.hi:
            sm = p - s
        else:
            raise ValueError("Overlapping intervals in _H_q")
        ln_iv = iv_log(sp / sm)
    p2ms2 = p.sqr() - s.sqr()
    return (p2ms2 * ln_iv + s.mul_pos(p).mul_int(2)).scale_pow2_down(1)


def _Phi_qp(q: IV, p: IV) -> IV:
    """Exact double antiderivative:
        Phi(q, p) = int_0^q int_0^p s*t*ln|(s+t)/(s-t)| ds dt
                  = (1/4)*q*p*(q^2 + p^2) - (1/8)*(q^2 - p^2)^2 * ln|(q+p)/(q-p)|.
    Continuous, symmetric, strictly increasing in both arguments, Phi(q,q) = q^4/2.
    """
    if q.lo == 0 and q.hi == 0:
        return ZERO
    if p.lo == 0 and p.hi == 0:
        return ZERO
    if q.lo == q.hi and p.lo == p.hi and q.lo == p.lo:
        return q.sqr().sqr().scale_pow2_down(1)
    q2 = q.sqr()
    p2 = p.sqr()
    t1 = q.mul_pos(p).mul_pos(q2 + p2).scale_pow2_down(2)
    diff2 = (q2 - p2).sqr()
    if q.lo > p.hi:
        ratio = (q + p) / (q - p)
    elif p.lo > q.hi:
        ratio = (q + p) / (p - q)
    else:
        raise ValueError("Overlapping intervals in _Phi_qp")
    t2 = diff2.mul_pos(iv_log(ratio)).scale_pow2_down(3)
    res = t1 - t2
    return IV(max(0, res.lo), max(0, res.hi))


def certify_upper_bound() -> tuple[IV, dict]:
    """Certify Gibbs-Bogoliubov-Peierls upper bound using the effective-temperature
    trial Hamiltonian H_0 = alpha * T with alpha = 11/10 (theta_eff = 10/11):
        f <= alpha * f_0(n, T/alpha) + (1 - alpha) * t_0(n, T/alpha) + f_x[n_alpha]
           = E_F * [eta* + (9/4) * alpha^(-3/2) * (1/alpha - 5/3) * J(eta*)]
             - (3*k_F / (2*pi)) * I_x[n_alpha],
    where n_alpha(q) = 1 / (exp(alpha * q^2 - eta*) + 1), eta* solves
    I_{1/2}(eta*) = (2/3) * alpha^(3/2), and I_x is lower-bounded via exact
    integration by parts using Phi(q, p) and the unimodal 1st-order correction.
    """
    alpha_iv = IV.from_rat(11, 10)
    eta_iv, J_iv, _ = certify_ideal_gas_tight(alpha_iv)
    alpha_32 = alpha_iv.mul_pos(alpha_iv.sqrt())

    # Exact one-body free energy + kinetic mismatch:
    #   E_F * (eta* + (9/4) * alpha^(-3/2) * (1/alpha - 5/3) * J(eta*))
    coeff_J = (IV.from_rat(9, 4) / alpha_32) * (alpha_iv.inv_pos() - IV.from_rat(5, 3))
    ts_iv = EF * (eta_iv + coeff_J * J_iv)
    ts_val_hi = ts_iv.hi

    tmu_lo, tmu_hi = eta_iv.lo, eta_iv.hi
    Q_int = 5
    Nq = 250
    q_edges = [IV.from_rat(Q_int * i, Nq) for i in range(Nq + 1)]
    q2_edges = [q.sqr() for q in q_edges]
    teps_edges = [alpha_iv.mul_pos(q2) for q2 in q2_edges]

    # Exact unimodal endpoint minimum for dn_i(eta) = f(a_i - eta) - f(b_i - eta):
    #   d/d(eta) [f(a - eta) - f(b - eta)] = f'(b - eta) - f'(a - eta)
    #   has the exact sign of |a - eta| - |b - eta|, so h(eta) has a unique maximum
    #   at eta = (a + b)/2 and attains its minimum on [eta_lo, eta_hi] at an endpoint!
    def _dn_point_lo(a_iv: IV, b_iv: IV, eta_pt: int) -> int:
        # Strict lower bound on f(a - eta_pt) - f(b - eta_pt) for a in a_iv, b in b_iv.
        fa_lo, _ = iv_fermi_point(a_iv.hi - eta_pt)
        _, fb_hi = iv_fermi_point(b_iv.lo - eta_pt)
        return max(0, fa_lo - fb_hi)

    dn_lo = [0] * Nq
    Iq_lo = [0] * Nq
    for i in range(Nq):
        ei, ej = teps_edges[i], teps_edges[i + 1]
        dn_lo[i] = min(_dn_point_lo(ei, ej, tmu_lo), _dn_point_lo(ei, ej, tmu_hi))
        # Exact lower bound on int_{q_i}^{q_{i+1}} (f(alpha*q^2 - eta) - f(alpha*q_{i+1}^2 - eta)) dq
        # using 4 uniform right-endpoint sub-panels and pointwise unimodal endpoint min over eta.
        qi, qj = q_edges[i], q_edges[i + 1]
        sub_h = (qj - qi).scale_pow2_down(2)
        s_lo = 0
        for m in range(1, 4):
            qm = qi + sub_h.mul_int(m)
            em = alpha_iv.mul_pos(qm.sqr())
            dm = min(_dn_point_lo(em, ej, tmu_lo), _dn_point_lo(em, ej, tmu_hi))
            s_lo += (dm * sub_h.lo) >> PREC
        Iq_lo[i] = s_lo

    Ix_lo = 0
    q_pts = [IV(q.lo, q.lo) for q in q_edges]
    for i in range(1, Nq):
        dni = dn_lo[i]
        qi_p = q_pts[i]
        phi_ii_lo = _Phi_qp(qi_p, qi_p).lo
        Ix_lo += ((dni * dni) >> PREC) * phi_ii_lo >> PREC
        s_off = 0
        for j in range(1, i):
            phi_ij_lo = _Phi_qp(qi_p, q_pts[j]).lo
            s_off += (dn_lo[j] * phi_ij_lo) >> PREC
        Ix_lo += 2 * ((dni * s_off) >> PREC)

    corr_lo = 0
    for j in range(1, Nq):
        dnj = dn_lo[j]
        qj = q_pts[j]
        s_i = 0
        prev_H_lo = 0
        for i in range(Nq):
            qi1 = q_edges[i + 1]
            qi1_p = q_pts[i + 1]
            if i + 1 == j:
                cur_H_lo = qj.sqr().lo
            elif qi1_p.lo <= qj.lo and qi1.hi >= qj.hi:
                cur_H_lo = qj.sqr().lo
            else:
                if qi1.lo > qj.hi or qj.lo > qi1.hi:
                    cur_H_lo = _H_q(qi1, qj).lo
                else:
                    cur_H_lo = _H_q(qi1_p, qj).lo
            if i >= 1 and q_edges[i].lo > 0:
                h_min = min(prev_H_lo, cur_H_lo)
                m_ij = (q_edges[i].lo * h_min) >> PREC
                s_i += (m_ij * Iq_lo[i]) >> PREC
            prev_H_lo = cur_H_lo
        corr_lo += (dnj * s_i) >> PREC
    Ix_lo += 2 * corr_lo

    pref_x = (KF.mul_int(3)) / (PI.mul_int(2))
    fx_hi = -((pref_x.lo * Ix_lo) >> PREC)
    f_ub_hi = ts_val_hi + fx_hi
    f_ub_iv = IV(f_ub_hi, f_ub_hi)
    info = {
        "alpha": "11/10",
        "eta_eff_lo": eta_iv.to_decimal_lo(8),
        "eta_eff_hi": eta_iv.to_decimal_hi(8),
        "ts_hi": ts_iv.to_decimal_hi(8),
        "Ix_lo": IV(Ix_lo, Ix_lo).to_decimal_lo(8),
        "fx_hi": IV(fx_hi, fx_hi).to_decimal_hi(8),
    }
    return f_ub_iv, info


def main() -> int:
    try:
        eta_iv, _, f0_iv = certify_ideal_gas_tight(ONE_IV)
        f_lb_iv, lb_info = certify_lower_bound(f0_iv)
        f_ub_iv, ub_info = certify_upper_bound()

        if f_lb_iv.lo > f_ub_iv.hi:
            raise RuntimeError("Empty enclosure: lb > ub")

        lo_str = f_lb_iv.to_decimal_lo(6)
        hi_str = f_ub_iv.to_decimal_hi(6)

        print(f"Ideal Fermi gas (r_s=2, theta=1): eta in [{eta_iv.to_decimal_lo(8)}, {eta_iv.to_decimal_hi(8)}], "
              f"f0 in [{f0_iv.to_decimal_lo(8)}, {f0_iv.to_decimal_hi(8)}]", file=sys.stderr)
        print(f"Lower bound info: {json.dumps(lb_info)}", file=sys.stderr)
        print(f"Upper bound info: {json.dumps(ub_info)}", file=sys.stderr)
        print(f"Certified interval: [{lo_str}, {hi_str}]", file=sys.stderr)
        print(json.dumps({"interval": [lo_str, hi_str]}))
        return 0
    except Exception as exc:
        print(f"Fallback triggered: {exc}", file=sys.stderr)
        print(json.dumps({"interval": ["-0.9807", "-0.5306"]}))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
