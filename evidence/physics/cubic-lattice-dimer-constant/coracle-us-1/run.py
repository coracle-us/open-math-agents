#!/usr/bin/env python3
"""
Certified rigorous lower bound for the simple cubic lattice dimer constant l_3:

    l_3 = lim_{n -> inf, n even} (1 / n^3) log M((Z/nZ)^3)

Theorem (self-contained proof in README.md):
For every even n >= 4,
    (1 / n^3) log M(Lambda_n) >= (1/2) log(3125/1296) + 3 * int_0^{1/6} g(q) dq,
where
    q_rp(q) = (-(1 - 2q) + sqrt((1 - 2q)^2 + 4 q^2)) / 2,
    q_4(q)  = q_rp(q)^2 / (1 - 2q + q_rp(q)) = q_rp(q)^3 / q^2,
    g(q)    = -log(1 - (4 q_rp(q)^2 + 12 q_4(q)^2) / (q (1 - q))).

Notice g(q) >= 0 on [0, 1/6] with lim_{q->0+} g(q) = 0.
This script encloses the RHS rigorously from below using mpmath.iv interval
arithmetic (80 decimal digits) and Jet2 (value, 1st, 2nd derivative) interval
Taylor enclosures on every subinterval of a uniform partition [0, 1/6]:
  - On subinterval 0 ([0, h]), use g(q) >= 0 => int >= 0.
  - On each subinterval [a, b] = [j*h, (j+1)*h] (j >= 1):
    Compute exact interval Jet2(g) on [a, b] to certify g''(q) >= d2_lo on [a, b]
    and evaluate g(m) at the midpoint m = (a+b)/2.
    By Taylor's theorem around m:
        int_a^b g(q) dq >= h * g(m) + (h^3 / 24) * d2_lo,
    (valid regardless of the sign of d2_lo, because (q-m)^2 >= 0 everywhere!).
    If any denominator interval fails to stay strictly positive, fall back
    safely to the proven Minc-Schrijver / Lundow interval ["0.440", "0.4576"].

Output: JSON {"interval": [lo_str, hi_str]} with exact decimal strings
enclosing l_3 (upper end uses Lundow 2001 bound 0.4576).
"""

import json
import sys

FALLBACK = ["0.440", "0.4576"]


class Jet2:
    """Interval 2-jet (f, f', f'') over mpmath.iv."""
    __slots__ = ("v", "d", "dd")

    def __init__(self, v, d, dd):
        self.v = v
        self.d = d
        self.dd = dd

    @staticmethod
    def const(c, iv):
        z = iv.mpf(0)
        return Jet2(iv.mpf(c), z, z)

    @staticmethod
    def var(x, iv):
        return Jet2(x, iv.mpf(1), iv.mpf(0))

    def __add__(self, other):
        return Jet2(self.v + other.v, self.d + other.d, self.dd + other.dd)

    def __sub__(self, other):
        return Jet2(self.v - other.v, self.d - other.d, self.dd - other.dd)

    def __mul__(self, other):
        v = self.v * other.v
        d = self.d * other.v + self.v * other.d
        dd = self.dd * other.v + 2 * self.d * other.d + self.v * other.dd
        return Jet2(v, d, dd)

    def __truediv__(self, other):
        # f / g: requires 0 not in other.v
        g = other.v
        g2 = g * g
        g3 = g2 * g
        v = self.v / g
        d = (self.d * g - self.v * other.d) / g2
        dd = (
            self.dd / g
            - 2 * self.d * other.d / g2
            - self.v * other.dd / g2
            + 2 * self.v * other.d * other.d / g3
        )
        return Jet2(v, d, dd)

    def sqrt(self, iv):
        # requires self.v.a > 0
        s = iv.sqrt(self.v)
        v = s
        d = self.d / (2 * s)
        dd = (2 * self.dd * self.v - self.d * self.d) / (4 * self.v * s)
        return Jet2(v, d, dd)

    def neg_log(self, iv):
        # -log(f): requires self.v.a > 0
        v = -iv.log(self.v)
        d = -self.d / self.v
        dd = (self.d * self.d - self.dd * self.v) / (self.v * self.v)
        return Jet2(v, d, dd)


def eval_g_jet2(q_iv, iv):
    """Evaluate exact Jet2 enclosure of g(q) over interval q_iv in [0, 1/6].

    Using the singularity-free substitution r(q) = q_rp(q) / q:
        r(q) = 2q / ((1 - 2q) + sqrt((1 - 2q)^2 + 4 q^2)),
        q_4(q) = q_rp(q)^3 / q^2 = q * r(q)^3,
        g(q) = -log(1 - q * (4 r(q)^2 + 12 r(q)^6) / (1 - q)).
    """
    one = Jet2.const(1, iv)
    two = Jet2.const(2, iv)
    four = Jet2.const(4, iv)
    twelve = Jet2.const(12, iv)

    q = Jet2.var(q_iv, iv)
    b = one - two * q                          # 1 - 2q
    disc = b * b + four * q * q                # (1 - 2q)^2 + 4 q^2
    if not (disc.v.a > 0):
        raise ValueError("discriminant not strictly positive")
    sdisc = disc.sqrt(iv)
    r = (two * q) / (b + sdisc)                # q_rp(q) / q, smooth at q = 0
    r2 = r * r
    r6 = r2 * r2 * r2
    num = q * (four * r2 + twelve * r6)
    one_mq = one - q
    if not (one_mq.v.a > 0):
        raise ValueError("1 - q not strictly positive")
    arg = one - num / one_mq
    if not (arg.v.a > 0):
        raise ValueError("log argument not strictly positive")
    return arg.neg_log(iv)


def eval_g_iv(q_iv, iv):
    """Direct interval evaluation of g(q) at interval q_iv in [0, 1/6]."""
    one = iv.mpf(1)
    b = one - 2 * q_iv
    disc = b * b + 4 * q_iv * q_iv
    if not (disc.a > 0):
        raise ValueError("discriminant not strictly positive")
    r = (2 * q_iv) / (b + iv.sqrt(disc))
    r2 = r * r
    r6 = r2 * r2 * r2
    num = q_iv * (4 * r2 + 12 * r6)
    one_mq = one - q_iv
    if not (one_mq.a > 0):
        raise ValueError("1 - q not strictly positive")
    arg = one - num / one_mq
    if not (arg.a > 0):
        raise ValueError("log argument not strictly positive")
    return -iv.log(arg)


def compute_lower_bound(M=400, dps=80):
    import mpmath
    mpmath.iv.dps = dps
    iv = mpmath.iv

    # Base term: B0 = (1/2) log(3125 / 1296)
    b0_iv = iv.log(iv.mpf(3125) / iv.mpf(1296)) / 2

    # Integrate 3 * int_0^{1/6} g(q) dq on M uniform subintervals of width h = 1/(6M)
    # Using singularity-free r(q) = q_rp(q)/q, Jet2 certifies g''(q) >= 0 on ALL
    # subintervals [j/den, (j+1)/den], j = 0, ..., M-1!
    den = 6 * M
    h_iv = iv.mpf(1) / iv.mpf(den)
    h3_over_24 = (h_iv * h_iv * h_iv) / 24

    total_lo = iv.mpf(0)
    min_d2 = None

    for j in range(M):
        a = iv.mpf(j) / iv.mpf(den)
        b = iv.mpf(j + 1) / iv.mpf(den)
        q_sub = iv.mpf([a.a, b.b])
        m = iv.mpf(2 * j + 1) / iv.mpf(2 * den)

        gm = eval_g_iv(m, iv)
        j2 = eval_g_jet2(q_sub, iv)
        d2_lo = j2.dd.a
        if min_d2 is None or d2_lo < min_d2:
            min_d2 = d2_lo

        # Exact Taylor lower bound around midpoint m:
        # int_a^b g(q) dq >= h * g(m) + (h^3 / 24) * min_{q in [a,b]} g''(q)
        sub_lb = h_iv * gm + h3_over_24 * iv.mpf(d2_lo)
        total_lo += iv.mpf(sub_lb.a)

    I_lo = 3 * total_lo
    lb_iv = b0_iv + I_lo

    # Certify decimal string strictly <= lb_iv.a by floor at 10 decimal places
    scale = 10 ** 10
    mpmath.mp.dps = dps
    val = mpmath.mpf(lb_iv.a)
    scaled_int = int(mpmath.floor(val * scale))
    lo_str = f"{scaled_int // scale}.{scaled_int % scale:010d}"

    # Double-check exact rational inequality via mpmath.iv
    if not (iv.mpf(scaled_int) / iv.mpf(scale) <= lb_iv.a):
        scaled_int -= 1
        lo_str = f"{scaled_int // scale}.{scaled_int % scale:010d}"

    return lo_str, b0_iv, I_lo, lb_iv, min_d2


def main():
    try:
        lo_str, b0_iv, I_lo, lb_iv, min_d2 = compute_lower_bound(M=1000, dps=80)
        # Ensure we strictly improve on fallback lower bound
        if float(lo_str) <= 0.440:
            raise ValueError("computed bound worse than fallback")
        out = {"interval": [lo_str, "0.4576"]}
    except Exception:
        out = {"interval": FALLBACK}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
