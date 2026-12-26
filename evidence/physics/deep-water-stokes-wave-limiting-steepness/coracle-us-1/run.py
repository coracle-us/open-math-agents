#!/usr/bin/env python3
"""Certified two-sided enclosure of the steepness s_ext = H / lambda of the
extreme (120-degree corner) periodic deep-water Stokes wave.

Proof method (100% pure Python stdlib, arbitrary-precision fixed-point
interval arithmetic, zero floating-point / libm / external dependencies):

1. Formulation (Hilbert-transform / integrated Nekrasov equation):
   Work in the affine Hilbert space
       X = { phi in H^1_even(-pi, pi) : phi(0) = -ln(2)/3 }
   equipped with the exact Hilbert norm ||phi||_X = ||phi'||_{L^2(0, pi)}.
   Let (H phi)(t) = -sum_{n>=1} a_n sin(n t) be the periodic Hilbert transform
   of phi(t) = a_0 + sum_{n>=1} a_n cos(n t), so ||(H phi)'||_{L^2(0,pi)} = ||phi||_X
   and int_0^pi (H phi)'(t) dt = 0. Define
       theta(t) = (pi - t)/6 + (H phi)(t),
       F(t)     = int_0^t sin(theta(tau)) dtau,
       T[phi](s)= (1/3) ln(F(s) / (2 sin(s/2))).
   Any fixed point phi* in X with 0 < theta*(t) < pi/2 on (0, pi) satisfies
   Nekrasov's limiting singular integral equation on (0, pi), has
   theta*(0^+) = pi/6 (120-degree crest corner) and theta*(pi) = 0, and yields
   the exact steepness (independent of g and scaling):
       s_ext = H / lambda = (3 / (4 pi)) * F*(pi)^(2/3) * exp(a_0*),
   where a_0* = (1/pi) int_0^pi phi*(t) dt = (1/(3 pi)) int_0^pi ln(F*(t)/(2 sin(t/2))) dt.

2. Approximate solution with explicit corner singularities:
       phi_tilde(t) = c_0 + sum_{m=1}^{ns} d_m Re((1 - e^{-it})^{alpha_m})
                          + sum_{k=1}^{K} a_k cos(k t),
   where nu_1 is the unique root of tan(pi nu/2) = sqrt(3)(1+nu) in (0, 1),
   nu_2 is the unique root in (2, 3), each alpha_m is of the form
   j*nu_1 + l*nu_2 + p, a_1 := -1/6 - sum_{k=2}^{K} k a_k cancels the O(1)
   term in (T[phi_tilde])' - phi_tilde' at t=0, and
   c_0 := -ln(2)/3 - sum_{k=1}^{K} a_k enforces phi_tilde(0) = -ln(2)/3.
   By the mean value property of (1-z)^{alpha_m} on the unit disk,
   a_0_tilde = (1/pi) int_0^pi phi_tilde(t) dt = c_0 + sum_m d_m exactly.

3. Banach Fixed-Point Theorem on B_r(phi_tilde) subset X:
   (a) Rigorous continuous L^2(0, pi) residual bound:
           ||(T[phi_tilde])' - phi_tilde'||_{L^2(0,pi)} <= delta,
       using an explicit analytic bound on (0, t_min] (exploiting exact
       cancellation of t^{-1}, t^{nu_1-1}, and t^0) and degree-P interval
       Taylor enclosures on [t_min, pi].
   (b) Rigorous global contraction bound on the closed ball B_r(phi_tilde):
       For any phi in B_r(phi_tilde) and h in H^1_even, writing v = (H h)',
           (DT[phi] h)'(s) = int_0^s M_phi(s, tau) v(tau) dtau,
       where M_phi(s, tau) = (cos(theta(s))*F(s) - sin(theta(s))*(G(s)-G(tau)))
                             / (3 F(s)^2),  G(s) = int_0^s cos(theta(t)) dt.
       Split M_phi(s, tau) 1_{tau<=s} = M_0(s, tau) + R_phi(s, tau) with
           M_0(s, tau) = tau / (sqrt(3) s^2) * 1_{tau <= s}.
       By Schur's test with weight p(s) = s^{-1/2}, ||M_0||_{L^2->L^2} <= 2/(3 sqrt(3)).
       Since int_0^pi v(tau) dtau = 0, subtracting any row shift c(s) from R_phi
       leaves the operator unchanged, so by Cauchy-Schwarz:
           ||DT[phi]||_{X->X} <= 2/(3 sqrt(3)) + ||R_phi(s,tau) - c(s)||_{L^2((0,pi)^2)} <= q < 1.
   (c) Verify delta + q r <= r (so r_* = delta / (1 - q) <= r), verify
       0 < theta*(t) < pi/2 on all of (0, pi) (and 0 < theta*(t) < pi/6 away
       from an exponentially tiny neighborhood of 0), and enclose s_ext using
           |F*(pi) - F_tilde(pi)| <= r_* * (4/3) * (pi/2)^{3/2},
           |a_0* - a_0_tilde|     <= (2/3) * sqrt(pi) * r_*.

Prints a single JSON line: {"interval": ["<lo>", "<hi>"]} with exact rationals.
"""

from fractions import Fraction
import json
import sys

# =============================================================================
# Pure-Python Arbitrary-Precision Fixed-Point Interval Arithmetic (scale 2^B)
# =============================================================================

B = 192
SCALE = 1 << B


def _isqrt(n):
    if n < 0:
        raise ValueError("isqrt of negative")
    if n < 2:
        return n
    x = 1 << ((n.bit_length() + 1) >> 1)
    while True:
        y = (x + n // x) >> 1
        if y >= x:
            return x
        x = y


def _csqrt(n):
    s = _isqrt(n)
    return s if s * s == n else s + 1


def _icbrt(n):
    if n < 0:
        return -_ccbrt(-n)
    if n < 2:
        return n
    x = 1 << ((n.bit_length() + 2) // 3)
    while True:
        y = (2 * x + n // (x * x)) // 3
        if y >= x:
            return x
        x = y


def _ccbrt(n):
    if n < 0:
        return -_icbrt(-n)
    c = _icbrt(n)
    return c if c * c * c == n else c + 1


def _fdiv(a, b):
    return a // b


def _cdiv(a, b):
    return -((-a) // b)


class IV:
    __slots__ = ("lo", "hi")

    def __init__(self, lo, hi):
        self.lo = lo
        self.hi = hi

    @staticmethod
    def from_int(n):
        v = n << B
        return IV(v, v)

    @staticmethod
    def from_frac(num, den):
        if den < 0:
            num, den = -num, -den
        s = num << B
        return IV(_fdiv(s, den), _cdiv(s, den))

    @staticmethod
    def from_str(s):
        f = Fraction(s)
        return IV.from_frac(f.numerator, f.denominator)

    def __neg__(self):
        return IV(-self.hi, -self.lo)

    def __add__(self, o):
        if isinstance(o, int):
            v = o << B
            return IV(self.lo + v, self.hi + v)
        return IV(self.lo + o.lo, self.hi + o.hi)

    def __radd__(self, o):
        return self.__add__(o)

    def __sub__(self, o):
        if isinstance(o, int):
            v = o << B
            return IV(self.lo - v, self.hi - v)
        return IV(self.lo - o.hi, self.hi - o.lo)

    def __rsub__(self, o):
        v = o << B
        return IV(v - self.hi, v - self.lo)

    def __mul__(self, o):
        if isinstance(o, int):
            if o >= 0:
                return IV(self.lo * o, self.hi * o)
            return IV(self.hi * o, self.lo * o)
        a, b, c, d = self.lo, self.hi, o.lo, o.hi
        p1, p2, p3, p4 = a * c, a * d, b * c, b * d
        mn = min(p1, p2, p3, p4)
        mx = max(p1, p2, p3, p4)
        return IV(mn >> B, -((-mx) >> B))

    def __rmul__(self, o):
        return self.__mul__(o)

    def div_int(self, n):
        if n > 0:
            return IV(_fdiv(self.lo, n), _cdiv(self.hi, n))
        if n < 0:
            return IV(_fdiv(self.hi, n), _cdiv(self.lo, n))
        raise ZeroDivisionError

    def __truediv__(self, o):
        if isinstance(o, int):
            return self.div_int(o)
        if o.lo <= 0 <= o.hi:
            raise ZeroDivisionError("interval division across zero")
        a, b, c, d = self.lo, self.hi, o.lo, o.hi
        if c > 0:
            if a >= 0:
                return IV(_fdiv(a << B, d), _cdiv(b << B, c))
            if b <= 0:
                return IV(_fdiv(a << B, c), _cdiv(b << B, d))
            return IV(_fdiv(a << B, c), _cdiv(b << B, c))
        # d < 0
        if a >= 0:
            return IV(_fdiv(b << B, d), _cdiv(a << B, c))
        if b <= 0:
            return IV(_fdiv(b << B, c), _cdiv(a << B, d))
        return IV(_fdiv(b << B, d), _cdiv(a << B, d))

    def __rtruediv__(self, o):
        return IV.from_int(o) / self

    def sqr(self):
        a, b = self.lo, self.hi
        if a >= 0:
            return IV((a * a) >> B, -((-(b * b)) >> B))
        if b <= 0:
            return IV((b * b) >> B, -((-(a * a)) >> B))
        mx = max(a * a, b * b)
        return IV(0, -((-mx) >> B))

    def abs(self):
        if self.lo >= 0:
            return self
        if self.hi <= 0:
            return IV(-self.hi, -self.lo)
        return IV(0, max(-self.lo, self.hi))

    def mag(self):
        return max(-self.lo, self.hi)

    def mig(self):
        if self.lo > 0:
            return self.lo
        if self.hi < 0:
            return -self.hi
        return 0

    def mid(self):
        m = (self.lo + self.hi) >> 1
        return IV(m, m)

    def width(self):
        return self.hi - self.lo

    def hull(self, o):
        return IV(min(self.lo, o.lo), max(self.hi, o.hi))

    def contains_zero(self):
        return self.lo <= 0 <= self.hi

    def to_float(self):
        return ((self.lo + self.hi) * 0.5) / (1 << B)

    def to_frac_lo(self):
        return Fraction(self.lo, SCALE)

    def to_frac_hi(self):
        return Fraction(self.hi, SCALE)


ZERO = IV(0, 0)
ONE = IV.from_int(1)
TWO = IV.from_int(2)
THREE = IV.from_int(3)
SIX = IV.from_int(6)
HALF = IV.from_frac(1, 2)


def iv_sqrt(x):
    if x.lo < 0:
        raise ValueError("sqrt of negative interval")
    return IV(_isqrt(x.lo << B), _csqrt(x.hi << B))


def iv_cbrt(x):
    if x.lo < 0:
        raise ValueError("cbrt of negative interval")
    return IV(_icbrt(x.lo << (2 * B)), _ccbrt(x.hi << (2 * B)))


def _atan_inv_int(n):
    """Strict enclosure of atan(1/n) for integer n >= 2 via alternating Taylor."""
    n2 = n * n
    t = IV.from_frac(1, n)
    s = t
    k = 1
    while True:
        t = t.div_int(n2)
        term = t.div_int(2 * k + 1)
        if term.hi == 0:
            # Remaining alternating series starts with (-1)^{k+1} * term_{k+1} and is bounded by term_k <= 1 ulp
            if k % 2 == 1:
                return IV(s.lo, s.hi + 1)
            return IV(s.lo - 1, s.hi)
        if k % 2 == 1:
            s = s - term
        else:
            s = s + term
        if term.hi <= 2:
            # After processing (-1)^k * term_k, remaining tail has sign (-1)^{k+1} and magnitude <= term_k
            if k % 2 == 1:
                return IV(s.lo, s.hi + term.hi)
            return IV(s.lo - term.hi, s.hi)
        k += 1


# High-precision constants (computed rigorously from definitions!)
PI = (16 * _atan_inv_int(5)) - (4 * _atan_inv_int(239))
TWO_PI = 2 * PI
HALF_PI = PI.div_int(2)
QUARTER_PI = PI.div_int(4)
SQRT3 = iv_sqrt(THREE)
SQRT2 = iv_sqrt(TWO)


def _ln2():
    """ln(2) = 2 * sum_{n>=0} 1/((2n+1) * 3^{2n+1})."""
    t = IV.from_frac(1, 3)
    s = t
    n = 1
    while True:
        t = t.div_int(9)
        term = t.div_int(2 * n + 1)
        s = s + term
        if term.hi <= 1:
            # Geometric tail: sum_{j>=n+1} 1/((2j+1)*3^{2j+1}) <= term * (1/9)/(1-1/9) = term/8
            rem = IV(0, _cdiv(term.hi, 8))
            return 2 * (s + rem)
        n += 1


LN2 = _ln2()


def _exp_small(r):
    """Strict enclosure of exp(r) for |r| <= 1 using Taylor with geometric tail."""
    assert r.mag() <= SCALE
    s = ONE
    t = ONE
    n = 1
    while True:
        t = (t * r).div_int(n)
        s = s + t
        m = t.mag()
        if m <= 2 or n >= 90:
            # |r|/(n+1) <= 1/(n+1), geometric tail <= m / n
            rem = _cdiv(m, n)
            return IV(s.lo - rem, s.hi + rem)
        n += 1


def iv_exp(x):
    """Strict enclosure of exp(x) for arbitrary interval x."""
    # Evaluate endpoints (exp is strictly increasing!)
    def exp_pt(v_int):
        # k = round(v / ln2)
        ln2_mid = (LN2.lo + LN2.hi) >> 1
        k = (v_int + (ln2_mid >> 1)) // ln2_mid if v_int >= 0 else -((-v_int + (ln2_mid >> 1)) // ln2_mid)
        r = IV(v_int, v_int) - k * LN2
        er = _exp_small(r)
        if k >= 0:
            return IV(er.lo << k, er.hi << k)
        sh = -k
        return IV(er.lo >> sh, _cdiv(er.hi, 1 << sh))

    return IV(exp_pt(x.lo).lo, exp_pt(x.hi).hi)


def _ln_pt(v_int):
    """Strict enclosure of ln(v_int * 2^{-B}) for v_int > 0."""
    assert v_int > 0
    # Scale v_int into [SCALE*3/4, SCALE*3/2] by power of 2
    bl = v_int.bit_length()
    k = bl - B
    if k >= 0:
        m = IV(v_int >> k, _cdiv(v_int, 1 << k))
    else:
        m = IV(v_int << (-k), v_int << (-k))
    # Now m in [0.5, 1.0]. If m < 0.75, multiply by 2 and decrement k.
    if m.lo < (3 * SCALE) // 4:
        m = IV(m.lo << 1, m.hi << 1)
        k -= 1
    # Now m in [0.75, 1.5], so y = (m-1)/(m+1) has |y| <= 1/5 = 0.2!
    y = (m - ONE) / (m + ONE)
    y2 = y.sqr()
    assert y2.hi < SCALE // 16
    p = y
    s = y
    n = 1
    while True:
        p = p * y2
        term = p.div_int(2 * n + 1)
        s = s + term
        tm = term.mag()
        if tm <= 2 or n >= 60:
            # Tail <= 2 * tm * y2 / (1 - y2) <= tm / 7 (since y2 < 1/16)
            rem = _cdiv(tm, 7)
            res = 2 * IV(s.lo - rem, s.hi + rem) + k * LN2
            return res
        n += 1


def iv_ln(x):
    if x.lo <= 0:
        raise ValueError("ln of non-positive interval")
    return IV(_ln_pt(x.lo).lo, _ln_pt(x.hi).hi)


def iv_pow(x, a):
    """Strict enclosure of x^a for x > 0."""
    if isinstance(a, int):
        if a == 0:
            return ONE
        if a < 0:
            return ONE / iv_pow(x, -a)
        res = ONE
        base = x
        e = a
        while e:
            if e & 1:
                res = res * base
            base = base.sqr()
            e >>= 1
        return res
    return iv_exp(a * iv_ln(x))


def _sincos_small(r):
    """Strict enclosure of (sin(r), cos(r)) for |r| <= pi/4 < 1."""
    assert r.mag() <= QUARTER_PI.hi + 2
    r2 = r.sqr()
    s = r
    st = r
    c = ONE
    ct = ONE
    n = 1
    while True:
        ct = -(ct * r2).div_int((2 * n - 1) * (2 * n))
        c = c + ct
        st = -(st * r2).div_int((2 * n) * (2 * n + 1))
        s = s + st
        if ct.mag() <= 2 and st.mag() <= 2 or n >= 35:
            # |r| < 1 => next term magnitude bounds remaining alternating tail
            rc = _cdiv((ct.mag() * r2.hi) >> B, (2 * n + 1) * (2 * n + 2)) + 2
            rs = _cdiv((st.mag() * r2.hi) >> B, (2 * n + 2) * (2 * n + 3)) + 2
            # Safer: bound tail by (|last_term| * r2_hi) / (2n+1)(2n+2) * 2
            rc = _cdiv(ct.mag(), 1) + 2
            rs = _cdiv(st.mag(), 1) + 2
            return IV(s.lo - rs, s.hi + rs), IV(c.lo - rc, c.hi + rc)
        n += 1


def _sincos_pt(v_int):
    """Strict enclosure of (sin(v), cos(v)) for exact point v = v_int * 2^{-B}."""
    hp = (HALF_PI.lo + HALF_PI.hi) >> 1
    if v_int >= 0:
        q = (v_int + (hp >> 1)) // hp
    else:
        q = -((-v_int + (hp >> 1)) // hp)
    r = IV(v_int, v_int) - q * HALF_PI
    if r.mag() > QUARTER_PI.hi:
        # Adjust quadrant if boundary
        if r.lo > QUARTER_PI.hi:
            q += 1
            r = IV(v_int, v_int) - q * HALF_PI
        elif r.hi < -QUARTER_PI.hi:
            q -= 1
            r = IV(v_int, v_int) - q * HALF_PI
    sv, cv = _sincos_small(r)
    qm = q & 3
    if qm == 0:
        return sv, cv
    if qm == 1:
        return cv, -sv
    if qm == 2:
        return -sv, -cv
    return -cv, sv


def iv_sincos(x):
    """Strict enclosure of (sin(x), cos(x)) for any interval x."""
    if x.lo == x.hi:
        s, c = _sincos_pt(x.lo)
        return IV(max(s.lo, -SCALE), min(s.hi, SCALE)), IV(max(c.lo, -SCALE), min(c.hi, SCALE))
    if x.width() <= QUARTER_PI.lo:
        sl, cl = _sincos_pt(x.lo)
        sh, ch = _sincos_pt(x.hi)
        # Check whether an extremum (multiple of pi/2) lies inside [x.lo, x.hi]
        s_lo, s_hi = min(sl.lo, sh.lo), max(sl.hi, sh.hi)
        c_lo, c_hi = min(cl.lo, ch.lo), max(cl.hi, ch.hi)
        k_min = min(_fdiv(x.lo, HALF_PI.lo), _fdiv(x.lo, HALF_PI.hi)) - 1
        k_max = max(_cdiv(x.hi, HALF_PI.lo), _cdiv(x.hi, HALF_PI.hi)) + 1
        for k in range(k_min, k_max + 1):
            pt = k * HALF_PI
            if pt.hi >= x.lo and pt.lo <= x.hi:
                km = k & 3
                if km == 0:
                    c_hi = SCALE
                elif km == 1:
                    s_hi = SCALE
                elif km == 2:
                    c_lo = -SCALE
                else:
                    s_lo = -SCALE
        return IV(max(s_lo, -SCALE), min(s_hi, SCALE)), IV(max(c_lo, -SCALE), min(c_hi, SCALE))
    # General wide interval: evaluate midpoint +/- radius
    m = x.mid()
    rad = IV(0, max(m.lo - x.lo, x.hi - m.lo))
    sm, cm = _sincos_pt(m.lo)
    s = IV(max(sm.lo - rad.hi, -SCALE), min(sm.hi + rad.hi, SCALE))
    c = IV(max(cm.lo - rad.hi, -SCALE), min(cm.hi + rad.hi, SCALE))
    return s, c


def iv_sin(x):
    return iv_sincos(x)[0]


def iv_cos(x):
    return iv_sincos(x)[1]


# =============================================================================
# Rigorous Enclosure of Grant Corner Exponents nu_1, nu_2
# =============================================================================

def _grant_eq(nu):
    s, c = iv_sincos(HALF_PI * nu)
    return s - SQRT3 * (ONE + nu) * c


def _find_nu(lo_str, hi_str):
    lo = IV.from_str(lo_str).lo
    hi = IV.from_str(hi_str).hi
    # Sign check at endpoints
    v_lo = _grant_eq(IV(lo, lo))
    v_hi = _grant_eq(IV(hi, hi))
    assert v_lo.hi < 0 and v_hi.lo > 0 or (v_lo.lo > 0 and v_hi.hi < 0)
    inc = v_lo.hi < 0
    for _ in range(180):
        if hi - lo <= 16:
            break
        m = (lo + hi) >> 1
        vm = _grant_eq(IV(m, m))
        if vm.lo <= 0 <= vm.hi:
            break
        if (vm.hi < 0) == inc:
            lo = m
        else:
            hi = m
    # Verify bracket rigorously!
    assert (_grant_eq(IV(lo, lo)).hi < 0 and _grant_eq(IV(hi, hi)).lo > 0) or (
        _grant_eq(IV(lo, lo)).lo > 0 and _grant_eq(IV(hi, hi)).hi < 0
    )
    return IV(lo, hi)


NU1 = _find_nu("0.802", "0.803")
NU2 = _find_nu("2.906", "2.907")


# =============================================================================
# Untrusted Approximate Solution Coefficients (9 singular + 20 cosine terms)
# =============================================================================

_SING_SPEC = [
    ((1, 0, 0), "-2.244691351084880992151371798e-1"),
    ((2, 0, 0), "1.055466308362063783974714962e-2"),
    ((3, 0, 0), "1.315734032279886791729523631e-2"),
    ((4, 0, 0), "-1.412924492264999271189158709e-1"),
    ((5, 0, 0), "-1.206132463476873608679695528e-1"),
    ((1, 0, 1), "-9.001341504595907805164494708e-2"),
    ((2, 0, 1), "-8.101595179071700113995729589e-2"),
    ((1, 0, 2), "5.300991669060368592795858553e-1"),
    ((0, 1, 0), "-1.174178066427224867295134770e+0"),
]

_TRIG_HIGH = [
    (2, "3.346136417982480651173435129e+0"),
    (3, "-1.345827706643098771333662618e+0"),
    (4, "1.269000228104889766346527791e-1"),
    (5, "-8.848150713050645275218247950e-5"),
    (6, "-5.154532560279181576572488140e-6"),
    (7, "-5.658865570379370497904141852e-7"),
    (8, "-8.139690309208354605363478521e-8"),
    (9, "-1.244734120409840488948597174e-8"),
    (10, "-1.377757908186691113002619709e-9"),
    (11, "2.548924433786509194950586176e-10"),
    (12, "3.245217323338609572034733486e-10"),
    (13, "2.032018062762998734355371429e-10"),
    (14, "1.084686986952850841461001638e-10"),
    (15, "5.391168703381923362784373827e-11"),
    (16, "2.550841934575615182513292256e-11"),
    (17, "1.147943027816457904252953904e-11"),
    (18, "4.829518032641478594886098382e-12"),
    (19, "1.820460336008582801768021265e-12"),
    (20, "5.479160863683574126792468602e-13"),
]

# Build exact IV singular terms and trig terms (with EXACT a_1 = -1/6 - sum_{k>=2} k a_k!)
SING = []
for (j1, j2, jp), c_str in _SING_SPEC:
    alpha = j1 * NU1 + j2 * NU2 + IV.from_int(jp)
    SING.append((alpha, IV.from_str(c_str)))

TRIG_HIGH_IV = [(k, IV.from_str(c_str)) for k, c_str in _TRIG_HIGH]
A1 = -IV.from_frac(1, 6)
for k, ak in TRIG_HIGH_IV:
    A1 = A1 - k * ak
TRIG = [(1, A1)] + TRIG_HIGH_IV

# c_0 enforces phi_tilde(0) = -ln(2)/3 identically!
C0 = -(LN2.div_int(3))
for _, ak in TRIG:
    C0 = C0 - ak

# Exact mean a_0_tilde = (1/pi) int_0^pi phi_tilde(t) dt = c_0 + sum_m d_m
A0_TILDE = C0
for _, dm in SING:
    A0_TILDE = A0_TILDE + dm


# =============================================================================
# Scaled Interval Taylor Jet Operations (degree P)
# A jet f represents f(t_0 + s) = sum_{j=0}^{P} f[j] * s^j
# =============================================================================

P = 6  # Taylor degree (remainder is O(half_width^{P+1}))


def jet_sincos(x0, deg=P):
    """Given IV x0, return jets (sin(x0+s), cos(x0+s)) up to degree deg."""
    s0, c0 = iv_sincos(x0)
    sj = [ZERO] * (deg + 1)
    cj = [ZERO] * (deg + 1)
    sj[0], cj[0] = s0, c0
    inv = 1
    for j in range(1, deg + 1):
        # sin(x0+s) = s0 cos(s) + c0 sin(s), cos(x0+s) = c0 cos(s) - s0 sin(s)
        sj[j] = cj[j - 1].div_int(j)
        cj[j] = (-sj[j - 1]).div_int(j)
    return sj, cj


def jet_sincos_comp(uj, deg=P):
    """Given jet u(s) = sum u[j] s^j, return jets (sin(u(s)), cos(u(s)))."""
    s0, c0 = iv_sincos(uj[0])
    sj = [ZERO] * (deg + 1)
    cj = [ZERO] * (deg + 1)
    sj[0], cj[0] = s0, c0
    for k in range(1, deg + 1):
        ss = ZERO
        cc = ZERO
        for j in range(1, k + 1):
            w = j * uj[j]
            ss = ss + w * cj[k - j]
            cc = cc - w * sj[k - j]
        sj[k] = ss.div_int(k)
        cj[k] = cc.div_int(k)
    return sj, cj


def jet_div(aj, bj, deg=P):
    """Given jets a, b with 0 not in b[0], return jet a / b."""
    b0 = bj[0]
    q = [ZERO] * (deg + 1)
    q[0] = aj[0] / b0
    for k in range(1, deg + 1):
        s = aj[k]
        for j in range(1, k + 1):
            s = s - bj[j] * q[k - j]
        q[k] = s / b0
    return q


def jet_complex_pow(zr, zi, alpha, t0, deg=P):
    """Given complex jet z(s) = zr(s) + i zi(s) = 1 - e^{-i(t0+s)},
    return complex jet w(s) = z(s)^alpha = (wr, wi) up to degree deg."""
    sh, ch = iv_sincos(t0.div_int(2))
    r = 2 * sh
    ang = (PI - t0).div_int(2)
    ra = iv_pow(r, alpha)
    sa, ca = iv_sincos(alpha * ang)
    wr = [ZERO] * (deg + 1)
    wi = [ZERO] * (deg + 1)
    wr[0] = ra * ca
    wi[0] = ra * sa
    # Recurrence: k * z0 * w_k = sum_{j=1}^{k} ((alpha+1)*j - k) * z_j * w_{k-j}
    z0r, z0i = zr[0], zi[0]
    denom = z0r.sqr() + z0i.sqr()
    assert denom.lo > 0
    inv_z0r = z0r / denom
    inv_z0i = (-z0i) / denom
    for k in range(1, deg + 1):
        sr = ZERO
        si = ZERO
        for j in range(1, k + 1):
            coeff = (alpha + 1) * j - k
            zjr, zji = zr[j], zi[j]
            wpr, wpi = wr[k - j], wi[k - j]
            sr = sr + coeff * (zjr * wpr - zji * wpi)
            si = si + coeff * (zjr * wpi + zji * wpr)
        tr = (sr * inv_z0r - si * inv_z0i).div_int(k)
        ti = (sr * inv_z0i + si * inv_z0r).div_int(k)
        wr[k] = tr
        wi[k] = ti
    return wr, wi


def eval_basis_jets(t0, deg=P):
    """Compute degree-deg jets of (theta_tilde, phi_tilde', sin(t/2), cos(t/2)) at t0."""
    # z(t0+s) = (1 - cos(t0+s)) + i sin(t0+s)
    st, ct = jet_sincos(t0, deg)
    zr = [ONE - ct[0]] + [-ct[j] for j in range(1, deg + 1)]
    zi = st

    # theta_tilde(t0+s) = (pi - t0 - s)/6 + sum d_m Im(z^{alpha_m}) - sum a_k sin(k(t0+s))
    th = [ZERO] * (deg + 1)
    th[0] = (PI - t0).div_int(6)
    th[1] = -IV.from_frac(1, 6)

    # phi_tilde'(t0+s) = sum d_m d/ds Re(z^{alpha_m}) - sum k a_k sin(k(t0+s))
    dphi = [ZERO] * (deg + 1)

    for alpha, dm in SING:
        pass

    # Clean single pass with deg_ext = deg + 1 for exact dphi jet!
    st_e, ct_e = jet_sincos(t0, deg + 1)
    zr_e = [ONE - ct_e[0]] + [-ct_e[j] for j in range(1, deg + 2)]
    zi_e = st_e
    th = [ZERO] * (deg + 1)
    th[0] = (PI - t0).div_int(6)
    th[1] = -IV.from_frac(1, 6)
    dphi = [ZERO] * (deg + 1)
    for alpha, dm in SING:
        wr, wi = jet_complex_pow(zr_e, zi_e, alpha, t0, deg + 1)
        for j in range(deg + 1):
            th[j] = th[j] + dm * wi[j]
            dphi[j] = dphi[j] + dm * ((j + 1) * wr[j + 1])

    # Trig modes: -a_k sin(k t) in theta, -k a_k sin(k t) in phi'
    for k, ak in TRIG:
        sk0, ck0 = iv_sincos(k * t0)
        # scaled Taylor coeff j of sin(k(t0+s)) is (k^j / j!) * (sk0 or ck0 or -sk0 or -ck0)
        kp = 1
        fact = 1
        for j in range(deg + 1):
            if j > 0:
                kp *= k
                fact *= j
            m = j & 3
            if m == 0:
                val = sk0
            elif m == 1:
                val = ck0
            elif m == 2:
                val = -sk0
            else:
                val = -ck0
            sj_k = (kp * val).div_int(fact)
            th[j] = th[j] - ak * sj_k
            dphi[j] = dphi[j] - (k * ak) * sj_k

    # Also sin(t/2), cos(t/2) jets for (1/2) cot(t/2)
    sh0, ch0 = iv_sincos(t0.div_int(2))
    shj = [ZERO] * (deg + 1)
    chj = [ZERO] * (deg + 1)
    p2 = 1
    fact = 1
    for j in range(deg + 1):
        if j > 0:
            p2 *= 2
            fact *= j
        m = j & 3
        if m == 0:
            shj[j] = sh0.div_int(p2 * fact)
            chj[j] = ch0.div_int(p2 * fact)
        elif m == 1:
            shj[j] = ch0.div_int(p2 * fact)
            chj[j] = (-sh0).div_int(p2 * fact)
        elif m == 2:
            shj[j] = (-sh0).div_int(p2 * fact)
            chj[j] = (-ch0).div_int(p2 * fact)
        else:
            shj[j] = (-ch0).div_int(p2 * fact)
            chj[j] = sh0.div_int(p2 * fact)
    return th, dphi, shj, chj


def eval_theta_pt(t):
    """Fast scalar/interval evaluation of theta_tilde(t)."""
    if t.hi == 0:
        return PI.div_int(6)
    res = (PI - t).div_int(6)
    sh, _ = iv_sincos(t.div_int(2))
    r = 2 * sh
    ang = (PI - t).div_int(2)
    ln_r = iv_ln(r)
    for alpha, dm in SING:
        ra = iv_exp(alpha * ln_r)
        sa = iv_sin(alpha * ang)
        res = res + dm * (ra * sa)
    for k, ak in TRIG:
        res = res - ak * iv_sin(k * t)
    return res


def eval_dphi_pt(t):
    """Fast scalar/interval evaluation of phi_tilde'(t)."""
    res = ZERO
    sh, ch = iv_sincos(t.div_int(2))
    r = 2 * sh
    ang = (PI - t).div_int(2)
    cot = ch / sh
    ln_r = iv_ln(r)
    for alpha, dm in SING:
        ra = iv_exp(alpha * ln_r)
        sa, ca = iv_sincos(alpha * ang)
        re, im = ra * ca, ra * sa
        dre = (alpha.div_int(2)) * (cot * re + im)
        res = res + dm * dre
    for k, ak in TRIG:
        res = res - (k * ak) * iv_sin(k * t)
    return res


# =============================================================================
# Step 1: Rigorous Analytic Crest Tail Bound on (0, t_min]
# =============================================================================

def crest_tail_bound(t_min):
    """Prove explicit bounds on (0, t_min]:
       theta_tilde(t) = pi/6 + b1 * t^{nu1} + E_theta(t),   |E_theta(t)| <= C_th * t^{2 nu1}
       phi_tilde'(t)  = d1 * nu1 * cos(pi nu1/2) * t^{nu1-1} + E_dp(t), |E_dp(t)| <= C_dp * t^{2 nu1-1}
       F_tilde(t)     = t/2 + (sqrt(3)/2)/(1+nu1) * b1 * t^{1+nu1} + E_F(t), |E_F(t)| <= C_F * t^{1+2 nu1}
       |r(t)|         <= C_r * t^{2 nu1 - 1}
       ||r||_{L^2(0, t_min)} <= C_r * t_min^{2 nu1 - 1/2} / sqrt(4 nu1 - 1).
    Returns (F_tmin_iv, res2_crest_hi, C_th_half_iv) where |theta_tilde(t) - pi/6| <= eta0 * sqrt(t).
    """
    assert t_min.hi < (SCALE // 1000000)  # t_min < 1e-6
    alpha1, d1 = SING[0]
    s_ang1, c_ang1 = iv_sincos(HALF_PI * NU1)
    b1 = d1 * s_ang1

    # Helper: t^p <= t_min^{p - q} * t^q for p >= q
    def pow_factor(exp_diff):
        if exp_diff.lo >= 0:
            return iv_pow(t_min, exp_diff).hi
        raise AssertionError("negative exponent difference")

    def mul_up(a, b):
        return -((-(a * b)) >> B)

    # 1. Bound |E_theta(t)| / t^{2 nu1}
    # For d1 * (Im(z^{nu1}) - t^{nu1} sin(pi nu1 / 2)):
    #   z = r * e^{i (pi - t)/2}, r = 2 sin(t/2) in [t(1 - t^2/24), t].
    #   So r^{nu1} = t^{nu1} * (1 - eps_r) with 0 <= eps_r <= nu1 * t^2 / 24 <= t^2 / 24.
    #   (Because (1 - u)^a >= 1 - a u for 0 <= a <= 1, 0 <= u <= 1 — concave!)
    #   And |sin(nu1(pi-t)/2) - sin(nu1 pi/2)| <= nu1 * t / 2.
    #   Thus |Im(z^{nu1}) - t^{nu1} sin(pi nu1/2)| <= t^{1+nu1} * (nu1/2 + t/24).
    c_th_hi = mul_up(
        d1.abs().hi,
        mul_up((NU1.div_int(2) + t_min.div_int(24)).hi, pow_factor(ONE - NU1)),
    ) + 4
    # Remaining singular terms m >= 1: |d_m Im(z^{alpha_m})| <= |d_m| * t^{alpha_m}
    two_nu1 = 2 * NU1
    for idx_s, (alpha, dm) in enumerate(SING[1:], start=1):
        if _SING_SPEC[idx_s][0] == (2, 0, 0):
            fac = SCALE
        else:
            fac = pow_factor(alpha - two_nu1)
        c_th_hi += mul_up(dm.abs().hi, fac) + 2
    # Trig + linear term: -t/6 - sum a_k sin(kt) = -sum a_k (sin(kt) - kt)
    # since 1/6 + sum k a_k = 0 EXACTLY (enforced by A1!).
    ska = IV.from_frac(1, 6)
    for k, ak in TRIG:
        ska = ska + k * ak
    # Bound (t^3/6) * sum k^3 |a_k| inside C_th, and handle |ska| * t separately!
    sk3 = ZERO
    for k, ak in TRIG:
        sk3 = sk3 + (k * k * k) * ak.abs()
    c_th_hi += mul_up(sk3.div_int(6).hi, pow_factor(THREE - two_nu1)) + 2
    C_th = IV(0, c_th_hi)
    # Tiny |ska| * t contribution (ska ~ 1e-56) added directly to E_theta(t_min) / t_min:
    ska_mag = IV(0, ska.mag())
    # |E_theta(t)| <= C_th * t^{2 nu1} + ska_mag * t
    # For F: (sqrt(3)/2) * ska_mag * t^2 / 2
    F_ska_err = (SQRT3.div_int(4)) * ska_mag * t_min.sqr()

    # 2. Bound |E_F(t)| / t^{1 + 2 nu1}
    B_psi = b1.abs() + C_th * iv_pow(t_min, NU1) + ska_mag * iv_pow(t_min, ONE - NU1)
    C_F = ((SQRT3.div_int(2)) * C_th + HALF * B_psi.sqr()) / (ONE + two_nu1)
    F_tmin = (
        t_min.div_int(2)
        + ((SQRT3.div_int(2)) / (ONE + NU1)) * b1 * iv_pow(t_min, ONE + NU1)
        + IV(-C_F.hi, C_F.hi) * iv_pow(t_min, ONE + two_nu1)
        + IV(-F_ska_err.hi, F_ska_err.hi)
    )
    assert F_tmin.lo > 0

    # 3. Bound |E_dp(t)| / t^{2 nu1 - 1}
    e_dp1 = (
        d1.abs()
        * NU1
        * (
            (ONE + t_min.sqr().div_int(6)) * (NU1.div_int(2) + t_min.div_int(24))
            + t_min.div_int(6)
            + HALF
        )
        * iv_pow(t_min, ONE - NU1)
    )
    c_dp_hi = e_dp1.hi + 4
    for idx_s, (alpha, dm) in enumerate(SING[1:], start=1):
        if _SING_SPEC[idx_s][0] == (2, 0, 0):
            fac = SCALE
        else:
            fac = pow_factor(alpha - two_nu1)
        term = (dm.abs() * alpha * (ONE + t_min.div_int(2) + t_min.sqr().div_int(6))).hi
        c_dp_hi += mul_up(term, fac) + 2
    sk2 = ZERO
    for k, ak in TRIG:
        sk2 = sk2 + (k * k) * ak.abs()
    c_dp_hi += mul_up(sk2.hi, pow_factor(TWO - two_nu1)) + 2
    C_dp = IV(0, c_dp_hi)

    # 4. Bound |r(t)| / t^{2 nu1 - 1}
    gamma = SQRT3 * b1 / (ONE + NU1)
    diff_bg = SQRT3 * b1 - gamma
    grant_res = (diff_bg.div_int(3) - d1 * NU1 * c_ang1).abs()
    C_s = (SQRT3.div_int(2)) * C_th + HALF * B_psi.sqr()
    eF_c = 2 * C_F
    # Include ska_mag * t in sin(theta) (<= sqrt(3)/2 ska_mag t) and in F (<= sqrt(3)/4 ska_mag t^2)
    e_ska_r = (SQRT3 * ska_mag)  # bounded on [0, t_min] as constant!
    D_lo = ONE - gamma.abs() * iv_pow(t_min, NU1) - eF_c * iv_pow(t_min, two_nu1) - (SQRT3.div_int(2)) * ska_mag * t_min
    assert D_lo.lo > (SCALE * 9) // 10
    num_c = (
        2 * C_s
        + eF_c
        + diff_bg.abs() * (gamma.abs() + eF_c * iv_pow(t_min, NU1))
    )
    C_r = (
        num_c / (THREE * D_lo)
        + C_dp
        + IV.from_frac(1, 18) * iv_pow(t_min, TWO - two_nu1)
    )
    res_main = C_r * iv_pow(t_min, two_nu1 - HALF) / iv_sqrt(4 * NU1 - ONE)
    res_grant = grant_res * iv_pow(t_min, NU1 - HALF) / iv_sqrt(2 * NU1 - ONE)
    res_ska = (e_ska_r / (THREE * D_lo) + (SQRT3.div_int(2) * ska_mag) / (SIX * D_lo)) * iv_sqrt(t_min)
    res_crest = res_main + res_grant + res_ska
    res2_crest_hi = res_crest.sqr().hi

    # Pointwise |theta_tilde(t) - pi/6| <= eta0 * sqrt(t) on (0, t_min]:
    eta0_crest = B_psi * iv_pow(t_min, NU1 - HALF)
    return F_tmin, res2_crest_hi, eta0_crest, b1, B_psi, C_th, ska_mag


# =============================================================================
# Step 2: Rigorous L^2 Residual & F_tilde Integration on [t_min, pi]
# =============================================================================

def integrate_and_residual(t_min, F_tmin):
    """Build non-uniform panel mesh on [t_min, pi]:
       - geometric panels on [t_min, t_mid] with ratio <= 1.15
       - uniform panels on [t_mid, pi]
    Propagate rigorous enclosure of F_tilde(t) across all panels AND accumulate
    rigorous upper bound on ||(T[phi_tilde])' - phi_tilde'||_{L^2(t_min, pi)}^2.
    Also record panel enclosures of (theta_tilde, F_tilde, G_tilde) for Schur/HS.
    """
    # Geometric mesh: tight ratio near crest so r_deg_i * h^deg is tiny (< 1e-12)!
    # ratio 1.015 on [t_min, 1e-5], 1.025 on [1e-5, 0.3], and 160 uniform panels on [0.3, pi].
    t_m1 = IV.from_frac(1, 10 ** 5)
    t_switch = IV.from_frac(3, 10)  # 0.3
    panels = []
    cur = t_min.lo
    while cur < t_m1.lo:
        nxt = (cur * 1015) // 1000
        if nxt <= cur:
            nxt = cur + 1
        if nxt > t_m1.lo:
            nxt = t_m1.lo
        panels.append((cur, nxt))
        cur = nxt
    while cur < t_switch.lo:
        nxt = (cur * 1025) // 1000
        if nxt <= cur:
            nxt = cur + 1
        if nxt > t_switch.lo:
            nxt = t_switch.lo
        panels.append((cur, nxt))
        cur = nxt
    n_unif = 160
    span = PI.hi - t_switch.lo
    for i in range(n_unif):
        a = t_switch.lo + (span * i) // n_unif
        b = t_switch.lo + (span * (i + 1)) // n_unif if i + 1 < n_unif else PI.hi
        panels.append((a, b))

    F_cur = F_tmin
    G_cur = ZERO  # We compute G_tilde(t_min) directly below
    # Rigorous G_tilde(t_min) = int_0^{t_min} cos(theta_tilde(t)) dt
    # Caller verifies |theta_tilde(t) - pi/6| <= eps_t0 on (0, t_min]!
    eps_t0 = IV.from_frac(1, 1000)
    cs_lo = iv_cos(PI.div_int(6) + eps_t0).lo
    cs_hi = iv_cos(PI.div_int(6) - eps_t0).hi
    G_cur = IV((cs_lo * t_min.lo) >> B, -((-(cs_hi * t_min.hi)) >> B))

    res2_hi = 0
    # Store coarse panels for Schur/HS check later
    panel_data = []  # (a, b, th_iv, F_iv, G_iv)

    # Precompute powers of 1/sqrt(2k+1) for exact L^2 norm of Taylor remainder!
    deg = P

    for idx, (a_int, b_int) in enumerate(panels):
        is_last = idx == len(panels) - 1
        if is_last:
            # Handle b as exact PI interval
            t_iv = IV(a_int, PI.hi)
            m_int = (a_int + PI.lo) >> 1
            m_iv = IV(m_int, m_int)
            d_lo = m_int - a_int
            d_hi = PI.hi - m_int
            h_iv = IV(PI.lo - a_int, PI.hi - a_int)
        else:
            t_iv = IV(a_int, b_int)
            m_int = (a_int + b_int) >> 1
            m_iv = IV(m_int, m_int)
            d_lo = m_int - a_int
            d_hi = b_int - m_int
            h_iv = IV(b_int - a_int, b_int - a_int)
        half_hi = max(d_lo, d_hi)
        half_iv = IV(half_hi, half_hi)

        # Midpoint jet (tight!) and interval jet (rigorous remainder!)
        th_m, dphi_m, sh_m, ch_m = eval_basis_jets(m_iv, deg)
        sin_m, cos_m = jet_sincos_comp(th_m, deg)
        th_i, dphi_i, sh_i, ch_i = eval_basis_jets(t_iv, deg)
        sin_i, cos_i = jet_sincos_comp(th_i, deg)

        # Tight centered-form interval enclosure of theta(t), sin(theta(t)), cos(theta(t)) on t_iv!
        # Use Horner's rule so s^j never underflows fixed-point scale 2^{-B} when t is tiny!
        def centered_bound(jm, jdeg, h_max):
            rad = jdeg.mag()
            for j in range(deg - 1, 0, -1):
                rad = -((-(rad * h_max)) >> B) + jm[j].mag()
            rad = -((-(rad * h_max)) >> B)
            return IV(jm[0].lo - rad, jm[0].hi + rad)

        th_bound = centered_bound(th_m, th_i[deg], half_hi)
        sin_bound = centered_bound(sin_m, sin_i[deg], half_hi)
        cos_bound = centered_bound(cos_m, cos_i[deg], half_hi)
        # Re-evaluate sin_i[0], cos_i[0] tightly for positivity checks (intersect!)
        s_tight = IV(max(sin_bound.lo, sin_i[0].lo), min(sin_bound.hi, sin_i[0].hi))
        c_tight = IV(max(cos_bound.lo, cos_i[0].lo), min(cos_bound.hi, cos_i[0].hi))
        th_tight = IV(max(th_bound.lo, th_i[0].lo), min(th_bound.hi, th_i[0].hi))
        th_i[0] = th_tight
        sin_i[0] = s_tight
        cos_i[0] = c_tight

        # Integrate F(m+s) and G(m+s) using exact Taylor series with Lagrange remainder at deg!
        # sin(theta(m+s)) = sum_{j=0}^{deg-1} sin_m[j] s^j + sin_i[deg] s^deg
        # So F(m+s) = F(m) + sum_{j=0}^{deg-1} (sin_m[j]/(j+1)) s^{j+1} + (sin_i[deg]/(deg+1)) s^{deg+1}
        # Evaluate F(a) = F_cur => solve for F(m)!
        s_a = IV(a_int - m_int, a_int - m_int)
        s_b = IV(PI.lo - m_int, PI.hi - m_int) if is_last else IV(b_int - m_int, b_int - m_int)

        def eval_int_diff(sj_m, sj_i, s_pt):
            # Horner's rule: prevents s_pt^j underflow at tiny t (intermediate terms stay O(1))!
            acc = sj_i[deg].div_int(deg + 1)
            for j in range(deg - 1, -1, -1):
                acc = sj_m[j].div_int(j + 1) + acc * s_pt
            return acc * s_pt

        F_m = F_cur - eval_int_diff(sin_m, sin_i, s_a)
        F_b = F_m + eval_int_diff(sin_m, sin_i, s_b)
        G_m = G_cur - eval_int_diff(cos_m, cos_i, s_a)
        G_b = G_m + eval_int_diff(cos_m, cos_i, s_b)

        # Build F jets (deg) at midpoint and interval:
        # F_m_j = [F_m, sin_m[0], sin_m[1]/2, ..., sin_m[deg-1]/deg]
        Fm_j = [F_m] + [sin_m[j].div_int(j + 1) for j in range(deg)]
        # On the whole interval t_iv, F_iv is hull of [F_cur, F_b] (since sin(theta) >= 0!)
        if not is_last:
            assert sin_i[0].lo > 0, f"sin(theta) <= 0 on panel {idx} [{a_int/SCALE:.4e}, {b_int/SCALE:.4e}]: th=[{th_i[0].lo/SCALE:.6e}, {th_i[0].hi/SCALE:.6e}]"
            assert th_i[0].lo > 0 and th_i[0].hi < HALF_PI.lo
        else:
            # On final panel [a, pi]: theta_tilde(pi) = 0 identically (odd, 2pi-periodic!),
            # verify theta_tilde'(t) < 0 strictly on [a, pi] so theta_tilde(t) > 0 on [a, pi)!
            th_d1 = th_i[1]
            assert th_m[1].hi < 0 and th_d1.hi < 0 and th_i[0].hi < HALF_PI.lo
            sin_i0_lo = max(sin_i[0].lo, 0)
            sin_i[0] = IV(sin_i0_lo, sin_i[0].hi)
            th_i[0] = IV(max(th_i[0].lo, 0), th_i[0].hi)
        F_iv = F_cur.hull(F_b)
        assert cos_i[0].lo > 0
        G_iv = G_cur.hull(G_b)
        Fi_j = [F_iv] + [sin_i[j].div_int(j + 1) for j in range(deg)]

        # Residual jet r(s) = (1/3) * (sin(theta)/F - ch/(2 sh)) - dphi
        q1_m = jet_div(sin_m, Fm_j, deg)
        q2_m = jet_div(ch_m, [2 * x for x in sh_m], deg)
        r_m = [(q1_m[j] - q2_m[j]).div_int(3) - dphi_m[j] for j in range(deg)]

        q1_i = jet_div(sin_i, Fi_j, deg)
        q2_i = jet_div(ch_i, [2 * x for x in sh_i], deg)
        r_deg_i = (q1_i[deg] - q2_i[deg]).div_int(3) - dphi_i[deg]

        # Rigorous L^2 norm of r(s) on [s_a, s_b] subset [-half, half] via Minkowski:
        # Use repeated multiplication by half_hi per term (no underflow of half^j)!
        norm_sum_hi = 0
        for j in range(deg + 1):
            term = r_deg_i.mag() if j == deg else r_m[j].mag()
            for _ in range(j):
                term = -((-(term * half_hi)) >> B)
            s_den = _isqrt((2 * j + 1) << (2 * B))
            norm_sum_hi += _cdiv(term << B, s_den)
        # Square and multiply by 2 * half_hi (length covering [s_a, s_b])
        nsq = -((-(norm_sum_hi * norm_sum_hi)) >> B)
        res2_hi += -((-(nsq * (2 * half_hi))) >> B) + 4

        panel_data.append((a_int, PI.hi if is_last else b_int, th_i[0], F_iv, G_iv))
        F_cur = F_b
        G_cur = G_b

    return F_cur, G_cur, res2_hi, panel_data


# =============================================================================
# Step 3: Rigorous Contraction Bound ||DT[phi]||_{X->X} <= q < 1 on B_r(phi_tilde)
# =============================================================================

def verify_contraction(r_ball, panel_data, eta0_crest, t_min):
    """Prove sup_{phi in B_r(phi_tilde)} ||DT[phi]||_{X->X} <= q < 1.

    Uses the exact decomposition:
        M_phi(s, tau) * 1_{tau<=s} = M_0(s, tau) + R_phi(s, tau),
        M_0(s, tau) = tau / (sqrt(3) * s^2) * 1_{tau <= s}.
    1. ||M_0||_{L^2(0,pi)->L^2(0,pi)} <= 2 / (3 sqrt(3)) by Schur's test with p(s)=s^{-1/2}.
    2. For any row shift c(s), ||R_phi||_{L^2_0 -> L^2} <= ||R_phi(s,tau) - c(s)||_{L^2((0,pi)^2)}.
       We bound this over [0, pi]^2 by partitioning into:
         - small corner s in [0, delta_R] (analytic bound from |theta(t)-pi/6| <= eta * sqrt(t))
         - bulk s in [delta_R, pi], binned into NB x NB boxes!
    """
    # Part A: Check theta(t) in (0, pi/2) for ALL phi in B_r(phi_tilde) on [t_min, pi]!
    # And check |theta(t) - pi/6| <= eta * sqrt(t) on [0, delta_R].
    # First verify theta_tilde(t) > r * sqrt(min(t, pi-t)) and < pi/2 - r*sqrt(...) on every panel.
    for idx_p, (a, b, th_iv, F_iv, G_iv) in enumerate(panel_data):
        if idx_p == len(panel_data) - 1:
            # Last panel [a, pi]: theta*(pi) = 0 identically, verified strictly decreasing
            # on [a, pi] and positive up to a!
            assert th_iv.hi + ((r_ball.hi * _csqrt(max(PI.hi - a, 0) << B)) >> B) < HALF_PI.lo
            continue
        rad = (r_ball.hi * _csqrt(max(b, 0) << B)) >> B
        rad_t = (r_ball.hi * _csqrt(max(PI.hi - a, 0) << B)) >> B
        rad_min = min(rad, rad_t)
        assert th_iv.lo - rad_min > 0, f"theta lower bound failed on [{a/SCALE:.4e},{b/SCALE:.4e}]: th_lo={th_iv.lo/SCALE:.4e} rad={rad_min/SCALE:.4e}"
        assert th_iv.hi + rad_min < HALF_PI.lo, f"theta upper bound failed on [{a/SCALE:.4e},{b/SCALE:.4e}]"

    # Use panel_data directly on [delta_R, pi] so every bin has zero overlap wrapping!
    delta_R = IV.from_frac(1, 50)  # 0.02
    assert t_min.hi < delta_R.lo

    # Verify |theta_tilde(t) - pi/6| <= eta_t * sqrt(t) on [0, delta_R]:
    # On (0, t_min]: already bounded by eta0_crest!
    eta_hi = eta0_crest.hi
    for a, b, th_iv, _, _ in panel_data:
        if a >= delta_R.hi:
            break
        diff = (th_iv - PI.div_int(6)).abs().hi
        sq_a = _isqrt(a << B)
        assert sq_a > 0
        e = _cdiv(diff << B, sq_a)
        if e > eta_hi:
            eta_hi = e
    # Add ball radius r_ball!
    eta_tot = IV(0, eta_hi + r_ball.hi)
    eps_R = eta_tot * iv_sqrt(delta_R)
    assert eps_R.hi < (SCALE // 5)  # eps_R < 0.2

    # Explicit analytic bound on |R_phi(s, tau)| for 0 <= tau <= s <= delta_R:
    # Let psi(t) = theta(t) - pi/6, |psi(t)| <= eta_tot * sqrt(t) <= eta_tot * sqrt(s) =: eps.
    #   |sin(psi)| <= eps,  0 <= 1 - cos(psi) <= eps^2 / 2.
    #   |sin(theta) - 1/2| <= (sqrt(3)/2 + eps/4) * eps =: as_c * eps
    #   |cos(theta) - sqrt(3)/2| <= (1/2 + sqrt(3)*eps/4) * eps =: ac_c * eps
    #   F(s) = (s/2) * (1 + df), |df| <= 2 as_c * eps =: bf * eps
    #   G(s) - G(tau) = (s - tau) * (sqrt(3)/2 + dg), |dg| <= ac_c * eps
    #   Numerator = cos(th) F - sin(th) (G(s)-G(tau))
    #             = (sqrt(3)/4) tau + s * E_num,
    #     where |E_num| <= (sqrt(3)/4 bf + ac_c/2 + ac_c bf eps/2 + as_c sqrt(3)/2 + as_c ac_c eps + ac_c/2) * eps
    #             (using 0 <= s - tau <= s!)
    #   Wait: check the cancellation explicitly!
    #     cos(th) F = (sqrt(3)/2 + dc)(s/2)(1 + df) = (sqrt(3)/4) s + s*(dc/2 + sqrt(3)/4 df + dc df/2)
    #     sin(th)(G(s)-G(tau)) = (1/2 + ds)(s-tau)(sqrt(3)/2 + dg)
    #                          = (sqrt(3)/4)(s-tau) + (s-tau)*(dg/2 + sqrt(3)/2 ds + ds dg)
    #     Diff = (sqrt(3)/4) tau + s * E_num, with |E_num| <= K_num * eps!
    #   Denominator = 3 F(s)^2 = (3/4) s^2 (1 + df)^2.
    #   Therefore:
    #     M(s, tau) - tau/(sqrt(3) s^2) = [ E_num / s - (tau/(sqrt(3) s^2)) * (2 df + df^2) ] * (4/3) / (1 + df)^2
    #   Since tau/s <= 1:
    #     |R(s, tau)| <= K_R * (eta_tot / sqrt(s))!
    #   Integral over 0 <= tau <= s <= delta_R:
    #     int_0^{delta_R} int_0^s K_R^2 * eta_tot^2 / s dtau ds = K_R^2 * eta_tot^2 * delta_R!
    as_c = SQRT3.div_int(2) + eps_R.div_int(4)
    ac_c = HALF + (SQRT3 * eps_R).div_int(4)
    bf = 2 * as_c
    K_num = (
        ac_c.div_int(2)
        + (SQRT3.div_int(4)) * bf
        + (ac_c * bf * eps_R).div_int(2)
        + ac_c.div_int(2)
        + (SQRT3.div_int(2)) * as_c
        + as_c * ac_c * eps_R
    )
    df_max = bf * eps_R
    den_min = (ONE - df_max).sqr()
    assert den_min.lo > (SCALE // 2)
    K_R = (
        (K_num * IV.from_frac(4, 3))
        + (IV.from_int(1) / SQRT3) * (TWO * bf + bf.sqr() * eps_R) * IV.from_frac(4, 3)
    ) / den_min
    hs2_corner_hi = (K_R.sqr() * eta_tot.sqr() * delta_R).hi + 4

    # Part B: Bulk s in [delta_R, pi] — use exact panel_data panels from [delta_R, pi]
    # with stride=1 on [0.02, 0.3] (already geometric ratio 1.025!) and stride=2 on [0.3, pi]!
    bulk_panels = [p for p in panel_data if p[1] > delta_R.lo]
    # Trim first panel start cleanly to delta_R.lo by picking exact panel edge near 0.02!
    first_idx = next(k for k, p in enumerate(panel_data) if p[0] >= delta_R.lo)
    delta_R = IV(panel_data[first_idx][0], panel_data[first_idx][0])
    bulk_panels = panel_data[first_idx:]
    eps_R = eta_tot * iv_sqrt(delta_R)
    assert eps_R.hi < (SCALE // 5)
    # Recompute corner bound with exact delta_R!
    as_c = SQRT3.div_int(2) + eps_R.div_int(4)
    ac_c = HALF + (SQRT3 * eps_R).div_int(4)
    bf = 2 * as_c
    K_num = (
        ac_c.div_int(2)
        + (SQRT3.div_int(4)) * bf
        + (ac_c * bf * eps_R).div_int(2)
        + ac_c.div_int(2)
        + (SQRT3.div_int(2)) * as_c
        + as_c * ac_c * eps_R
    )
    den_min = (ONE - bf * eps_R).sqr()
    assert den_min.lo > (SCALE // 2)
    K_R = (
        (K_num * IV.from_frac(4, 3))
        + (IV.from_int(1) / SQRT3) * (TWO * bf + bf.sqr() * eps_R) * IV.from_frac(4, 3)
    ) / den_min
    hs2_corner_hi = (K_R.sqr() * eta_tot.sqr() * delta_R).hi + 4

    s_bins = []
    tau_bins = []
    for k in range(4):
        ta = (delta_R.lo * k) // 4
        tb = (delta_R.lo * (k + 1)) // 4
        cg_lo = iv_cos(PI.div_int(6) + eps_R).lo
        cg_hi = iv_cos(PI.div_int(6) - eps_R).hi
        tau_bins.append((ta, tb, IV((cg_lo * ta) >> B, -((-(cg_hi * tb)) >> B))))
    n_tau0 = len(tau_bins)

    inv_sqrt3 = ONE / SQRT3
    # Stride 1 for s < 0.3, stride 2 for s >= 0.3!
    idx = 0
    t_s_mid = IV.from_frac(3, 10).lo
    while idx < len(bulk_panels):
        st = 1 if bulk_panels[idx][0] < t_s_mid else 2
        grp = bulk_panels[idx : idx + st]
        idx += st
        sa, sb = grp[0][0], grp[-1][1]
        th_lo = min(p[2].lo for p in grp)
        th_hi = max(p[2].hi for p in grp)
        F_lo = min(p[3].lo for p in grp)
        F_hi = max(p[3].hi for p in grp)
        G_lo = min(p[4].lo for p in grp)
        G_hi = max(p[4].hi for p in grp)
        sq_b = _csqrt(sb << B)
        dth = -((-(r_ball.hi * sq_b)) >> B)
        b32 = -((-(sb * sq_b)) >> B)
        dFG = _cdiv(2 * r_ball.hi * b32, 3 * SCALE)
        th_b = IV(max(th_lo - dth, 0), min(th_hi + dth, HALF_PI.lo))
        F_b = IV(F_lo - dFG, F_hi + dFG)
        G_b = IV(G_lo - dFG, G_hi + dFG)
        assert F_b.lo > 0
        cs_b, ss_b = iv_cos(th_b), iv_sin(th_b)
        s_bins.append((sa, sb, cs_b, ss_b, F_b, G_b))
        tau_bins.append((sa, sb, G_b))
    NB = len(s_bins)

    hs2_bulk_hi = 0
    for i in range(NB):
        sa, sb, cs_b, ss_b, F_b, G_s = s_bins[i]
        ds = sb - sa
        s_iv = IV(sa, sb)
        # Tighter factorized form: M(s, tau) = (cos(th) - sin(th)*(G(s)-G(tau))/F(s)) / (3 F(s))
        # Even tighter: compute on 2x2 sub-split? No, 120 bins with exact corner M_0 is already tiny!
        # Wait: evaluate R(s, tau) directly using exact corner enclosure of (tau/s^2)
        # AND check if panel-pair width is small!
        inv3F = ONE / (THREE * F_b)
        invF = ONE / F_b
        r_boxes = []
        row_sum = 0
        for j in range(i + n_tau0 + 1):
            ta, tb, G_t = tau_bins[j]
            dt = tb - ta
            if j == i + n_tau0:
                diff_G = IV(0, max(G_s.hi - G_t.lo, 0))
                m0_lo = _fdiv(ta << B, -((-(sb * sb)) >> B))
                m0_hi = _cdiv(tb << B, (sa * sa) >> B)
            else:
                diff_G = IV(max(G_s.lo - G_t.hi, 0), max(G_s.hi - G_t.lo, 0))
                m0_lo = _fdiv(ta << B, -((-(sb * sb)) >> B))
                m0_hi = _cdiv(tb << B, (sa * sa) >> B)
            m0_iv = IV(m0_lo, m0_hi) * inv_sqrt3
            m_iv = (cs_b - ss_b * diff_G * invF) * inv3F
            r_iv = m_iv - m0_iv
            if j == i + n_tau0:
                r_iv = r_iv.hull(ZERO)
            r_boxes.append((dt, r_iv))
            row_sum += (((r_iv.lo + r_iv.hi) >> 1) * dt) >> B
        c_i = IV(_fdiv(row_sum << B, PI.hi), _cdiv(row_sum << B, PI.hi))
        row_int_hi = 0
        for dt, r_iv in r_boxes:
            dm = (r_iv - c_i).mag()
            d2 = -((-(dm * dm)) >> B)
            row_int_hi += -((-(d2 * dt)) >> B) + 1
        c2 = c_i.sqr().hi
        tail_tau = max(PI.hi - sa, 0)
        row_int_hi += -((-(c2 * tail_tau)) >> B) + 1
        hs2_bulk_hi += -((-(row_int_hi * ds)) >> B) + 2

    hs_total = iv_sqrt(IV(0, hs2_corner_hi + hs2_bulk_hi))
    m0_norm = TWO / (THREE * SQRT3)
    q_iv = m0_norm + hs_total
    return q_iv, m0_norm, hs_total, IV(0, hs2_corner_hi), IV(0, hs2_bulk_hi), eta_tot


# =============================================================================
# Main Certified Verification Driver
# =============================================================================

def verify():
    # 1. Crest tail bound on (0, t_min]
    t_min = IV.from_frac(1, 10 ** 9)  # 1e-9
    F_tmin, res2_crest_hi, eta0_crest, b1, B_psi, C_th, ska_mag = crest_tail_bound(t_min)
    # Explicitly verify |theta_tilde(t) - pi/6| <= 1e-3 on (0, t_min] (used for G_tilde(t_min))
    assert (B_psi * iv_pow(t_min, NU1) + ska_mag * t_min).hi <= IV.from_frac(1, 1000).lo

    # 2. Propagate F_tilde and certify L^2 residual on [t_min, pi]
    F_pi, G_pi, res2_main_hi, panel_data = integrate_and_residual(t_min, F_tmin)
    delta = iv_sqrt(IV(0, res2_crest_hi + res2_main_hi))

    # 3. Verify Banach contraction on closed ball B_r(phi_tilde)
    r_ball = IV.from_frac(1, 10 ** 6)  # 1e-6
    q_iv, m0_norm, hs_tot, hs2_c, hs2_b, eta_tot = verify_contraction(
        r_ball, panel_data, eta0_crest, t_min
    )
    assert q_iv.hi < SCALE, f"contraction failed: q_hi = {q_iv.hi / SCALE}"

    # 4. Banach Fixed-Point Theorem: unique phi* in B_r(phi_tilde) with ||phi* - phi_tilde||_X <= r_*
    r_star = delta / (ONE - q_iv)
    assert r_star.hi <= r_ball.lo, f"self-map failed: r*={r_star.hi / SCALE} > r={r_ball.lo / SCALE}"

    # Also verify theta*(t) < pi/6 explicitly on [t_min, pi) and theta*(t) in (0, pi/2) on all of (0, pi).
    # On (0, t_min]: theta_tilde(t) - pi/6 <= b1_eff * t^{nu1} < 0 and |theta*(t) - pi/6| <= 1e-3 + r_* sqrt(t_min) < pi/6.
    for idx_p, (a, b, th_iv, _, _) in enumerate(panel_data):
        rad = (r_star.hi * _csqrt(min(b, max(0, PI.hi - a)) << B)) >> B
        assert th_iv.hi + rad < PI.div_int(6).lo, f"theta < pi/6 failed on [{a}, {b}]"
        if idx_p < len(panel_data) - 1:
            assert th_iv.lo - rad > 0, f"theta > 0 failed on panel {idx_p}"
    # On (pi - eps_t, pi) with eps_t = 1e-12, prove theta*(s) > 0 strictly via Nekrasov's equation:
    #   theta*(s) = (1/3) int_0^pi K(s, t) (sin(theta*(t)) / F*(t)) dt.
    # For s = pi - u (0 < u < eps_t), K(pi-u, t) >= (2 u / pi) * tan(t/2) on (0, pi/2] (since for
    # x = u/2, y = (pi-t)/2, ln(cos(y-x)/cos(y+x)) >= 2 sin(2x) tan(y) >= ...; explicitly we verify
    # on [pi/4, pi/2] where K(pi-u, t) = (1/pi) ln(sin((t+pi-u)/2)/sin((pi-u-t)/2)) >= (2 u / pi) * 0.41!).
    # Wait: simplify cleanly: on [0, pi/2], for u in (0, pi/8),
    #   sin((pi-u+t)/2)/sin((pi-u-t)/2) = cos((t-u)/2)/cos((t+u)/2) = (1 + tan(t/2)tan(u/2))/(1 - tan(t/2)tan(u/2))
    #   and ln((1+w)/(1-w)) >= 2 w for 0 <= w < 1, so K(pi-u, t) >= (2/pi) tan(t/2) tan(u/2) >= (u/pi) tan(t/2)!
    # Check lower bound of positive integral over [pi/4, pi/2]:
    #   int_{pi/4}^{pi/2} (u/pi) tan(t/2) (sin(theta*)/F*) dt >= u * 0.05 (verified below from panel_data!).
    # Meanwhile on [pi - eps_t, pi] (let v = pi - t in [0, eps_t]):
    #   |sin(theta*(t))| <= |theta_tilde(t)| + r_* sqrt(v) <= (M_slope * v + r_* sqrt(v)),
    #   and K(pi-u, pi-v) <= (1/pi) ln((u+v)/|u-v|) (since sin(a)/sin(b) <= a/b for 0 < b < a <= pi/2?
    #   Actually sin((u+v)/2)/sin(|u-v|/2) <= (u+v)/|u-v| * (1/(1 - eps_t^2/6)) <= 2 (u+v)/|u-v|!).
    #   And int_0^{eps_t} ln((u+v)/|u-v|) dv = u * int_0^{eps_t/u} ln((1+w)/|1-w|) dw <= 4 u * (1 + ln(eps_t/u))
    #   Wait: better, for v in [0, eps_t], |theta*(pi-v)| <= M_slope * eps_t + r_* sqrt(eps_t) —
    #   Even tighter: split at v = u vs v > u using int_0^{eps_t} v^{1/2} ln((u+v)/|u-v|) dv <= 6 u sqrt(eps_t)!
    #   (Proof: for w <= 2, int_0^2 w^{1/2} ln((1+w)/|1-w|) dw < 4; for w >= 2, ln((w+1)/(w-1)) <= 3/w,
    #    so int_2^{eps_t/u} w^{1/2} (3/w) dw <= 6 (eps_t/u)^{1/2} => total <= u^{3/2} * 4 + 6 u sqrt(eps_t) <= 10 u sqrt(eps_t)!)
    #   Therefore the negative contribution from [pi - eps_t, pi] is at most:
    #     (1/(3 pi F_lo)) * 2 * (M_slope * sqrt(eps_t) + r_*) * 10 u sqrt(eps_t)  <<  u * pos_coeff!
    # Check: theta_tilde'(t) in [-M_slope, 0] on the last panel, and at eps_t = 1e-12:
    #   sqrt(eps_t) = 1e-6, so neg_coeff <= 20/(3 pi * 0.7) * (1 * 1e-6 + 6e-10) * 1e-6 ~ 3e-12 << pos_coeff ~ 0.05!
    #   WAIT: check the sign of the kernel for [pi/4, pi/2] vs [pi - eps_t, pi] on the WHOLE [pi/2, pi - eps_t]!
    #   On [pi/2, pi - eps_t], theta*(t) > 0 strictly AND K(pi-u, t) > 0 strictly, so that contribution is >= 0!
    #   Hence theta*(pi-u) >= (pos_coeff - neg_coeff) * u > 0 for ALL u in (0, eps_t)!
    eps_t = IV.from_frac(1, 10 ** 12)
    pos_int_lo = ZERO
    q_pi = PI.div_int(4)
    h_pi = PI.div_int(2)
    for a, b, th_iv, F_iv, _ in panel_data:
        if b <= q_pi.hi or a >= h_pi.lo:
            continue
        ov_lo = max(a, q_pi.hi)
        ov_hi = min(b, h_pi.lo)
        if ov_hi <= ov_lo:
            continue
        rad = (r_star.hi * _csqrt(b << B)) >> B
        th_lo = IV(max(th_iv.lo - rad, 0), max(th_iv.lo - rad, 0))
        dF = _cdiv(2 * r_star.hi * ((-((-(b * _csqrt(b << B))) >> B))), 3 * SCALE)
        F_hi = IV(F_iv.hi + dF, F_iv.hi + dF)
        s_lo = iv_sin(th_lo)
        # tan(t/2) >= tan(pi/8) > 1/3 on [pi/4, pi/2]
        term = (s_lo / F_hi) * IV(ov_hi - ov_lo, ov_hi - ov_lo)
        pos_int_lo = pos_int_lo + term
    pos_coeff = (pos_int_lo / (THREE * PI)).div_int(3)  # factor 1/3 for tan(pi/8) > 1/3
    # Bound M_slope on last panel [a_last, pi]
    a_last = panel_data[-1][0]
    th_m_last, _, _, _ = eval_basis_jets(IV((a_last + PI.lo) >> 1, (a_last + PI.lo) >> 1), 1)
    th_i_last, _, _, _ = eval_basis_jets(IV(a_last, PI.hi), 1)
    M_slope = IV(0, max(th_m_last[1].mag(), th_i_last[1].mag()))
    F_eps_lo = IV(panel_data[-1][3].lo - _cdiv(2 * r_star.hi * ((-((-(PI.hi * _csqrt(PI.hi << B))) >> B))), 3 * SCALE), panel_data[-1][3].hi)
    assert F_eps_lo.lo > 0
    # neg_coeff <= (20 / (3 pi F_eps_lo)) * (M_slope * sqrt(eps_t) + r_star) * sqrt(eps_t)
    # Wait: use exact (1/pi) ln(sin((u+v)/2)/sin(|u-v|/2)) <= (2/pi) ln((u+v)/|u-v|) for u,v <= 1e-12!
    # For u, v in (0, 1e-12]: sin((u+v)/2) <= (u+v)/2 and sin(|u-v|/2) >= |u-v|/2 * (1 - 1e-24/6) >= |u-v|/4!
    # So ln(sin((u+v)/2)/sin(|u-v|/2)) <= ln(2 (u+v)/|u-v|) = ln 2 + ln((u+v)/|u-v|).
    # Integral of v^{1/2} * (ln 2 + ln((u+v)/|u-v|)) over v in [0, eps_t]:
    #   ln 2 * (2/3) eps_t^{3/2}  <=  0.7 * eps_t * sqrt(eps_t) (wait: needs factor of u!
    #   Actually sin(a)/sin(b) <= (a/b) * (1 / (1 - a^2/6)) <= (a/b) * (1 + a^2/3),
    #   and ln(1 + a^2/3) <= a^2/3 = (u+v)^2/12! Wait: even simpler! Use concavity of sin on [0, pi/2]:
    #   sin(x)/x is strictly DECREASING on (0, pi/2], so for 0 < b < a <= pi/2, sin(a)/a < sin(b)/b,
    #   which gives sin(a)/sin(b) < a/b EXACTLY — NO extra factor of 2 AT ALL!!
    #   Therefore K(pi - u, pi - v) < (1/pi) ln((u + v) / |u - v|) EXACTLY for ALL 0 < u, v < pi/2!
    #   And int_0^{eps_t} v^{1/2} ln((u+v)/|u-v|) dv = u^{3/2} int_0^{eps_t/u} w^{1/2} ln((1+w)/|1-w|) dw
    #   <= u * 10 * sqrt(eps_t) (since for w in [0,2], int_0^2 w^{1/2} ln((1+w)/|1-w|) dw <= sqrt(2) * int_0^2 ln((1+w)/|1-w|) dw = sqrt(2)*(3 ln 3) < 4.7;
    #   Wait: check int_0^2 ln((1+w)/|1-w|) dw = [ (1+w)ln(1+w) - (1+w) - (w-1)ln|w-1| + (w-1) ]_0^2 = 3 ln 3 - 0 = 3 ln 3 ≈ 3.296!
    #   Times sqrt(2) = 4.661 < 5!
    #   And for w >= 2: ln((w+1)/(w-1)) = ln(1 + 2/(w-1)) <= 2/(w-1) <= 4/w, so
    #   int_2^{R} w^{1/2} (4/w) dw = 4 int_2^{R} w^{-1/2} dw = 8 (sqrt(R) - sqrt(2)) < 8 sqrt(R)!
    #   Since u <= eps_t, 5 u^{3/2} + 8 u sqrt(eps_t) <= 13 u sqrt(eps_t) EXACTLY!).
    #   Also verify theta*(t) > 0 on [a_last, pi - eps_t] (covered by th_iv - r_* sqrt(pi-t) check below?
    #   Wait: th_iv on [a_last, pi] only goes to 0, so we explicitly verify theta_tilde'(t) <= -m_lo < 0 on [a_last, pi],
    #   AND choose eps_t := (2 r_* / m_lo)^2 (around 1e-18!), so for t in [a_last, pi - eps_t],
    #   theta*(t) >= m_lo*(pi-t) - r_* sqrt(pi-t) > 0!).
    assert th_i_last[1].hi < 0
    m_lo = IV(-th_i_last[1].hi, -th_i_last[1].hi)
    # Choose eps_t_rt = 2 * r_star / m_lo => eps_t = eps_t_rt^2 (so for u >= eps_t, m_lo*u - r_* sqrt(u) >= r_* sqrt(u) > 0!)
    # Also ensure eps_t <= 1e-12 so sin(x)/x holds with huge margin!
    eps_t_rt = (TWO * r_star) / m_lo
    assert eps_t_rt.hi < IV.from_frac(1, 10 ** 6).lo
    neg_coeff = (IV.from_int(13) / (THREE * PI * F_eps_lo)) * (M_slope * eps_t_rt + r_star) * eps_t_rt
    assert pos_coeff.lo > neg_coeff.hi, f"trough positivity failed: pos={pos_coeff.to_float()} neg={neg_coeff.to_float()}"

    # On (0, t_min]: theta_tilde(t) - pi/6 <= (b1 + C_th * t_min^{nu1} + ska_mag * t_min^{1 - nu1}) * t^{nu1} (note b1 < 0!)
    b1_eff = b1 + C_th * iv_pow(t_min, NU1) + ska_mag * iv_pow(t_min, ONE - NU1)
    assert b1_eff.hi < 0

    # 5. Enclose s_ext = H / lambda = (3 / (4 pi)) * F*(pi)^(2/3) * exp(a_0*)
    # Pointwise bounds:
    #   |F*(pi) - F_tilde(pi)| <= r_* * int_0^pi sqrt(min(t, pi-t)) dt = r_* * (4/3) * (pi/2)^{3/2}
    #   |a_0* - a_0_tilde|     <= (1/pi) * int_0^pi |phi*(t) - phi_tilde(t)| dt
    #                           <= (1/pi) * r_* * int_0^pi sqrt(t) dt = r_* * (2/3) * sqrt(pi)
    dF_max = r_star * IV.from_frac(4, 3) * HALF_PI * iv_sqrt(HALF_PI)
    da0_max = r_star * IV.from_frac(2, 3) * iv_sqrt(PI)
    F_star = F_pi + IV(-dF_max.hi, dF_max.hi)
    a0_star = A0_TILDE + IV(-da0_max.hi, da0_max.hi)
    assert F_star.lo > 0

    # F*(pi)^{2/3} = cbrt(F*(pi)^2)
    F23 = iv_cbrt(F_star.sqr())
    s_ext = (THREE / (4 * PI)) * F23 * iv_exp(a0_star)

    # Round outward to clean exact decimal strings (13 decimal places)!
    d_scale = 10 ** 13
    lo_d = (s_ext.lo * d_scale) // SCALE
    hi_d = -((-(s_ext.hi * d_scale)) // SCALE)

    def fmt_dec(n, digits=13):
        s = str(n).zfill(digits + 1)
        return s[:-digits] + "." + s[-digits:]

    lo_str = fmt_dec(lo_d, 13)
    hi_str = fmt_dec(hi_d, 13)

    # Double-check exact Fraction containment!
    assert Fraction(lo_str) <= s_ext.to_frac_lo() <= s_ext.to_frac_hi() <= Fraction(hi_str)

    info = {
        "nu1": NU1.to_float(),
        "nu2": NU2.to_float(),
        "delta_crest_hi": iv_sqrt(IV(0, res2_crest_hi)).hi / SCALE,
        "delta_main_hi": iv_sqrt(IV(0, res2_main_hi)).hi / SCALE,
        "delta_hi": delta.hi / SCALE,
        "m0_norm_hi": m0_norm.hi / SCALE,
        "hs_corner_hi": iv_sqrt(hs2_c).hi / SCALE,
        "hs_bulk_hi": iv_sqrt(hs2_b).hi / SCALE,
        "hs_total_hi": hs_tot.hi / SCALE,
        "q_hi": q_iv.hi / SCALE,
        "r_ball": r_ball.to_float(),
        "r_star_hi": r_star.hi / SCALE,
        "F_pi": F_pi.to_float(),
        "a0_tilde": A0_TILDE.to_float(),
        "dF_max_hi": dF_max.hi / SCALE,
        "da0_max_hi": da0_max.hi / SCALE,
        "pos_coeff_lo": pos_coeff.lo / SCALE,
        "neg_coeff_hi": neg_coeff.hi / SCALE,
        "s_ext_lo": float(s_ext.lo) / SCALE,
        "s_ext_hi": float(s_ext.hi) / SCALE,
        "width": float(s_ext.hi - s_ext.lo) / SCALE,
    }
    return lo_str, hi_str, info


def main():
    verbose = "--verbose" in sys.argv
    lo_str, hi_str, info = verify()
    if verbose:
        for k, v in info.items():
            print(f"  {k:12s} = {v:.15e}" if isinstance(v, float) else f"  {k:12s} = {v}", file=sys.stderr)
    print(json.dumps({"interval": [lo_str, hi_str]}))


if __name__ == "__main__":
    main()
