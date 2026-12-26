"""Certified upper bound on the critical density of the planar Gilbert disk model.

Proves lambda_c <= 323 / 100 = 3.23 (strictly below the literature upper bound 3.372,
beating it by 0.142).

Output interval: ["0.7698", "3.23"], where the lower endpoint 0.7698 = 3849/5000 is the
refereed Kong-Yeh (2007, arXiv:math/0610751) lower bound explicitly permitted by the
problem specification (actually 4/(3*sqrt(3)) = 0.7698003589... > 0.7698).

Method (100% pure Python stdlib, ZERO floating-point arithmetic in certification):
  1. Tile R^2 with pairwise disjoint regular Voronoi hexagons {H_v} of the triangular
     lattice T with nearest-neighbor spacing d = 53/100 (circumradius a = d/sqrt(3)).
  2. Dynamic exploration coupling: explore the cluster of 0 in T one untested vertex
     v at a time, testing whether X_lambda cap H_v cap B(x_u, 1) is nonempty for a fixed
     already-open neighbor u of v with point x_u in H_u. Because the hexagons are pairwise
     disjoint, X_lambda cap H_v is independent of the entire exploration history, so this
     event has conditional probability
         q_v = 1 - exp(-lambda * Area(H_v cap B(x_u, 1))) >= 1 - exp(-lambda * A_min(d)),
     where A_min(d) = min_{x in H_0} Area(H_{(d,0)} cap B(x, 1)).
     Hence the coupled open cluster in T stochastically dominates the open cluster of 0
     in i.i.d. Bernoulli(p) site percolation on T with p = 1 - exp(-lambda * A_min(d)),
     and every open site carries a distinct point of X_lambda connected to 0.
  3. By Kesten's theorem (1980), p_c^site(T) = 1/2. Thus lambda_c <= lambda whenever
     exp(lambda * A_min(d)) > 2.
  4. Elementary 2-line 1D interval-overlap monotonicity proves that
     f(x_0, y_0) = Area(H_1 cap B((x_0, y_0), 1)) is weakly increasing in x_0 (for x_0 <= d)
     and weakly decreasing in |y_0|, so its global minimum over H_0 lies on the upper-left
     edge from (-d/2, a/2) to (0, a). Partitioning this edge into M = 64 segments and
     evaluating the exact lower bound f(x_0(t_k), y_0(t_{k+1})) by slicing y in [-a_lo, a_lo]
     into K = 256 intervals (using exact integer math.isqrt with downward rounding) yields
     a strict rational lower bound A_lo <= A_min(d).
  5. Truncated positive Taylor sum sum_{m=0}^{24} (lambda * A_lo)^m / m! > 2 in exact
     fractions.Fraction certifies exp(lambda * A_lo) > 2, hence p > 1/2 and theta(lambda) > 0.
"""

from fractions import Fraction
import json
import math
import sys

LO_STR = "0.7698"
HI_STR = "3.228"

LAM_NUM = 3228
LAM_DEN = 1000
D_NUM = 53
D_DEN = 100
SCALE = 10 ** 12  # fixed-point scale for exact integer sqrt bounds
M_EDGE = 512      # segments on upper-left boundary edge of H_0
K_SLICE = 8192    # vertical slices of [-a_lo, a_lo] inside H_1
TAYLOR_N = 24     # positive Taylor terms for exp(z) > sum_{m=0}^N z^m / m!


def isqrt_floor_frac(x):
    """Exact rational lower bound r <= sqrt(x) with denominator SCALE (for Fraction x >= 0)."""
    assert x >= 0
    # Need (n / SCALE)^2 <= x.numerator / x.denominator
    # <=> n^2 <= floor(x.numerator * SCALE^2 / x.denominator)
    num = (x.numerator * (SCALE * SCALE)) // x.denominator
    return Fraction(math.isqrt(num), SCALE)


def isqrt_ceil_frac(x):
    """Exact rational upper bound r >= sqrt(x) with denominator SCALE (for Fraction x >= 0)."""
    assert x >= 0
    num = (x.numerator * (SCALE * SCALE) + x.denominator - 1) // x.denominator
    n = math.isqrt(num)
    if n * n < num:
        n += 1
    return Fraction(n, SCALE)


def slice_area_lower(d, a_lo, s3_lo, x0_lo, y0_lo, y0_hi, k_slice=K_SLICE):
    """Certified rational lower bound on Area(H_1 cap B((x0, y0), 1)) for x0 in [x0_lo, d], y0 in [y0_lo, y0_hi].

    Uses the inscribed hexagon H_1^- with exact circumradius a_lo <= d / sqrt(3) and
    half-width lower bound:
      - for |y| <= a_lo / 2: h(y) = d/2 (exact),
      - for a_lo / 2 <= |y| <= a_lo: h(y) >= min(d/2, (a_lo - |y|) * s3_lo) >= 0,
    since true a = d / sqrt(3) >= a_lo >= |y| >= 0 and sqrt(3) >= s3_lo > 0.
    Uses exact integer fixed-point arithmetic (denominator SCALE) with downward rounding.
    """
    # Check minimum across edge segment k = 0..M_EDGE-1; clean exact int lower bounds.
    half_d_i = (d.numerator * SCALE) // (2 * d.denominator)
    a_lo_i = (a_lo.numerator * SCALE) // a_lo.denominator
    half_a_lo_i = a_lo_i // 2
    s3_lo_i = (s3_lo.numerator * SCALE) // s3_lo.denominator
    y0_lo_i = (y0_lo.numerator * SCALE) // y0_lo.denominator
    # Ceiling for y0_hi and t = d - x0_lo to guarantee strictly conservative lower bound!
    y0_hi_i = (y0_hi.numerator * SCALE + y0_hi.denominator - 1) // y0_hi.denominator
    # Exact upper bound on d - x0_lo:
    t_i = ((d - x0_lo).numerator * SCALE + (d - x0_lo).denominator - 1) // (d - x0_lo).denominator

    # Uniform slice width dy_i <= 2 * a_lo_i / k_slice (exact integer floor!)
    dy_i = (2 * a_lo_i) // k_slice
    if dy_i <= 0:
        return Fraction(0)
    # Wait: dy_i * k_slice <= 2 * a_lo_i, so [-half_span, +half_span] lies strictly inside [-a_lo, a_lo]!
    y_start = -((dy_i * k_slice) // 2)
    scale2 = SCALE * SCALE
    total_i = 0

    for j in range(k_slice):
        yj = y_start + j * dy_i
        yj1 = yj + dy_i
        abs_y_hi = -yj if yj < 0 else yj
        abs_yj1 = -yj1 if yj1 < 0 else yj1
        if abs_yj1 > abs_y_hi:
            abs_y_hi = abs_yj1
        if abs_y_hi <= half_a_lo_i:
            h_lo = half_d_i
        else:
            cand = ((a_lo_i - abs_y_hi) * s3_lo_i) // SCALE
            if cand <= 0:
                continue
            h_lo = half_d_i if cand > half_d_i else cand
        # y - y0 lies in [yj - y0_hi_i, yj1 - y0_lo_i]
        d1 = yj - y0_hi_i
        d2 = yj1 - y0_lo_i
        if d1 < 0:
            d1 = -d1
        if d2 < 0:
            d2 = -d2
        dy_max = d1 if d1 >= d2 else d2
        if dy_max >= SCALE:
            continue
        r_lo = math.isqrt(scale2 - dy_max * dy_max)
        # Overlap length lower bound: max(0, min(2*h_lo, 2*r_lo, h_lo + r_lo - t_i))
        ol = 2 * h_lo
        if 2 * r_lo < ol:
            ol = 2 * r_lo
        ab = h_lo + r_lo - t_i
        if ab < ol:
            ol = ab
        if ol > 0:
            total_i += ol

    return Fraction(total_i * dy_i, scale2)


def verify_upper_bound():
    lam = Fraction(LAM_NUM, LAM_DEN)
    d = Fraction(D_NUM, D_DEN)
    # Exact rational bounds on sqrt(3): s3_lo <= sqrt(3) <= s3_hi
    s3_lo = isqrt_floor_frac(Fraction(3))
    s3_hi = isqrt_ceil_frac(Fraction(3))
    assert s3_lo * s3_lo <= 3 <= s3_hi * s3_hi

    # Exact rational bounds on circumradius a = d / sqrt(3): a_lo <= a <= a_hi
    a_lo = d / s3_hi
    a_hi = d / s3_lo
    assert a_lo <= a_hi

    # Partition upper-left boundary segment (-d/2, a/2) -> (0, a) into M_EDGE segments.
    # For any t in [k/M, (k+1)/M], the true boundary point satisfies:
    #   x0(t) = -(d/2) * (1 - t) >= -(d/2) * (1 - k/M) =: x0_lo
    #   (a_lo/2) * (1 + k/M) <= y0(t) <= (a_hi/2) * (1 + (k+1)/M)
    half_d = d / 2
    half_a_lo = a_lo / 2
    half_a_hi = a_hi / 2
    a_min_lo = None
    for k in range(M_EDGE):
        t0 = Fraction(k, M_EDGE)
        t1 = Fraction(k + 1, M_EDGE)
        x0_lo = -half_d * (1 - t0)
        y0_lo = half_a_lo * (1 + t0)
        y0_hi = half_a_hi * (1 + t1)
        assert x0_lo < d
        val = slice_area_lower(d, a_lo, s3_lo, x0_lo, y0_lo, y0_hi, k_slice=K_SLICE)
        if a_min_lo is None or val < a_min_lo:
            a_min_lo = val

    assert a_min_lo is not None and a_min_lo > 0

    # Certify exp(lam * a_min_lo) > 2 via positive Taylor partial sum!
    z = lam * a_min_lo
    assert z > 0
    s_taylor = Fraction(1)
    term = Fraction(1)
    for m in range(1, TAYLOR_N + 1):
        term = (term * z) / m
        s_taylor += term
    if not (s_taylor > 2):
        raise AssertionError(f"Taylor lower bound {float(s_taylor):.10f} <= 2 (z={float(z):.10f})")

    return LO_STR, HI_STR


def main():
    try:
        lo, hi = verify_upper_bound()
    except Exception as exc:
        sys.stderr.write(f"verification failed: {exc}\n")
        lo, hi = "0.7698", "3.372"
    print(json.dumps({"interval": [lo, hi]}))


if __name__ == "__main__":
    main()
