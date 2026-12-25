#!/usr/bin/env python3
"""Exact rational variational upper bound for the spin-1/2 pyrochlore Heisenberg AF.

Certifies e_0 in [-3/4, -0.4712161] by verifying in exact integer arithmetic:
  1. Four explicit 12-site clusters C_0..C_3 partition the infinite pyrochlore
     lattice P periodically modulo L = Z*(2,0,0) + Z*(0,3,0) + Z*(0,1,2) (det 12,
     48 sites per fundamental domain).
  2. Each cluster's induced nearest-neighbour subgraph in P (squared Euclidean
     distance 2) equals the canonical 12-vertex, 16-edge double-hexagon graph G_12.
  3. An explicit integer linear combination |v> of the C_6 = 132 non-crossing
     Rumer singlet matchings on {0..11} is nonzero, satisfies S_tot^+ |v> = 0
     (hence S_tot^2 |v> = 0 and <v|S_i|v> = 0 for every site i, so all
     inter-cluster bond expectations vanish identically), and satisfies
     <v|H_{G_12}|v> / (12 <v|v>) <= -4712161/10000000 = -0.4712161.

Pure Python standard library; zero floating-point arithmetic.
"""

from fractions import Fraction
import json
import sys

TRIVIAL_INTERVAL = ["-3/4", "-3/8"]
CLAIMED_LO = "-3/4"
CLAIMED_HI = "-0.4712161"

# Pyrochlore FCC primitive basis:
#   pos(n1, n2, n3, mu) = (2*(n2+n3)+b_mu[0], 2*(n1+n3)+b_mu[1], 2*(n1+n2)+b_mu[2])
# Nearest-neighbour squared Euclidean distance is 2.
BASIS = ((0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0))

# Canonical 12-vertex, 16-edge double-hexagon graph G_12:
#   two 6-cycles (0..5) and (6..11) joined by the 4 edges (0,10),(0,11),(1,10),(1,11).
G12_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0),
    (6, 7), (7, 8), (8, 9), (9, 10), (10, 11), (11, 6),
    (0, 10), (0, 11), (1, 10), (1, 11),
)

# Four 12-site clusters (n1, n2, n3, mu) tiling P modulo
# L = Z*(2,0,0) + Z*(0,3,0) + Z*(0,1,2) (HNF (2, 0, 3, 0, 1, 2), det = 12).
# Cluster 1 = Cluster 0 + (1,0,0); Cluster 3 = Cluster 2 + (0,1,-1).
CLUSTERS = (
    (
        (0, 0, 0, 1), (0, 0, 0, 2), (0, 1, -1, 3), (0, 1, -1, 1), (1, 0, -1, 2), (1, 0, -1, 3),
        (0, -1, 1, 2), (0, -1, 1, 0), (0, -1, 0, 3), (0, -1, 0, 2), (0, 0, 0, 0), (0, 0, 0, 3),
    ),
    (
        (1, 0, 0, 1), (1, 0, 0, 2), (1, 1, -1, 3), (1, 1, -1, 1), (2, 0, -1, 2), (2, 0, -1, 3),
        (1, -1, 1, 2), (1, -1, 1, 0), (1, -1, 0, 3), (1, -1, 0, 2), (1, 0, 0, 0), (1, 0, 0, 3),
    ),
    (
        (1, 0, 1, 3), (1, 0, 1, 1), (2, 0, 1, 0), (2, 0, 1, 3), (1, 0, 2, 1), (1, 0, 2, 0),
        (0, 0, 1, 1), (0, 0, 1, 2), (0, 1, 1, 0), (0, 1, 1, 1), (1, 0, 1, 2), (1, 0, 1, 0),
    ),
    (
        (1, 1, 0, 3), (1, 1, 0, 1), (2, 1, 0, 0), (2, 1, 0, 3), (1, 1, 1, 1), (1, 1, 1, 0),
        (0, 1, 0, 1), (0, 1, 0, 2), (0, 2, 0, 0), (0, 2, 0, 1), (1, 1, 0, 2), (1, 1, 0, 0),
    ),
)

# Integer coefficients on the 132 Catalan-ordered non-crossing perfect matchings
# of {0, 1, ..., 11} (105 nonzero entries, |c_k| <= 2000).
RUMER_COEFFS = (
    1117, -853, -165, 2000, -853, -41, 0, 111, -18, 316, -129, -129, -129, 158, -165, 538,
    -319, -1261, 538, 111, 0, -18, 0, -258, 70, 70, -6, 1, -671, 281, 281, 281,
    -335, 226, -88, -88, 0, -82, 109, 6, -8, 6, -853, 226, 538, -557, 226, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 2000, -557, -1261, 1386, -557, -853, 226, 538,
    -557, 226, 316, 0, -129, 0, -129, 0, -129, 0, 158, 0, -671, 226, 281, -88,
    0, 281, -88, 281, -335, -82, 6, 109, -8, 6, -1326, 550, 550, 550, -663, 550,
    -223, -223, 0, -223, 275, 0, 0, 0, 550, -223, -223, -223, 275, 550, -223, -663,
    275, -223, 0, 275, 0, 0, -108, 182, 57, -93, 57, 182, -251, -93, 57, 161,
    -93, -93, 57, 0,
)


def pos(site):
    n1, n2, n3, mu = site
    bx, by, bz = BASIS[mu]
    return (2 * (n2 + n3) + bx, 2 * (n1 + n3) + by, 2 * (n1 + n2) + bz)


def dist2(a, b):
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2


def reduce_mod_L(n1, n2, n3):
    """Unique representative in [0,2) x [0,3) x [0,2) mod L = <(2,0,0),(0,3,0),(0,1,2)>."""
    q3, r3 = divmod(n3, 2)
    n2 -= q3
    _, r2 = divmod(n2, 3)
    return (n1 % 2, r2, r3)


def verify_tiling():
    """Verify exact 48-site periodic partition and exact G_12 induced subgraphs."""
    canonical = {(min(a, b), max(a, b)) for a, b in G12_EDGES}
    if len(canonical) != 16:
        raise ValueError("canonical graph must have 16 distinct edges")

    seen = set()
    for ci, cluster in enumerate(CLUSTERS):
        if len(cluster) != 12:
            raise ValueError(f"cluster {ci} size != 12")
        pts = [pos(s) for s in cluster]
        if len(set(pts)) != 12:
            raise ValueError(f"cluster {ci} has duplicate sites")
        edges = {
            (a, b)
            for a in range(12)
            for b in range(a + 1, 12)
            if dist2(pts[a], pts[b]) == 2
        }
        if edges != canonical:
            raise ValueError(f"cluster {ci} induced subgraph != G_12")
        for n1, n2, n3, mu in cluster:
            if not (0 <= mu < 4):
                raise ValueError(f"invalid sublattice index {mu}")
            key = reduce_mod_L(n1, n2, n3) + (mu,)
            if key in seen:
                raise ValueError(f"tiling collision at {key}")
            seen.add(key)

    expected = {
        (r1, r2, r3, mu)
        for r1 in range(2)
        for r2 in range(3)
        for r3 in range(2)
        for mu in range(4)
    }
    if seen != expected:
        raise ValueError("clusters do not cover all 48 sites mod L")


def gen_nc_matchings(avail):
    """Generate all non-crossing perfect matchings of ordered tuple avail."""
    if not avail:
        return [()]
    a = avail[0]
    out = []
    for idx in range(1, len(avail), 2):
        b = avail[idx]
        left = gen_nc_matchings(avail[1:idx])
        right = gen_nc_matchings(avail[idx + 1:])
        head = ((a, b),)
        for l_part in left:
            for r_part in right:
                out.append(head + l_part + r_part)
    return out


def verify_state_and_energy(hi_frac):
    """Construct |v> exactly, verify S_tot^+ |v> = 0 and <v|H_12|v>/(12<v|v>) <= hi_frac."""
    matchings = gen_nc_matchings(tuple(range(12)))
    if len(matchings) != 132 or len(RUMER_COEFFS) != 132:
        raise ValueError("expected exactly 132 Catalan matchings and coefficients")

    sz0_basis = [m for m in range(4096) if m.bit_count() == 6]
    if len(sz0_basis) != 924:
        raise ValueError("expected C(12,6) = 924 basis states")
    idx_of = {m: i for i, m in enumerate(sz0_basis)}

    # Expand sum_k c_k * prod_{(a,b) in M_k} (|1_a 0_b> - |0_a 1_b>) in exact int.
    vec = [0] * 924
    for match, ck in zip(matchings, RUMER_COEFFS):
        if ck == 0:
            continue
        for bits in range(64):
            mask = 0
            amp = ck
            for p, (a, b) in enumerate(match):
                if (bits >> p) & 1:
                    mask |= 1 << a
                else:
                    mask |= 1 << b
                    amp = -amp
            vec[idx_of[mask]] += amp

    norm2 = sum(x * x for x in vec)
    if norm2 <= 0:
        raise ValueError("state vector is zero")

    # Verify S_tot^+ |v> = 0 on all C(12,7) = 792 basis states of S^z = +1.
    # Together with S_tot^z |v> = 0 this proves S_tot^2 |v> = 0 identically.
    for m_up in range(4096):
        if m_up.bit_count() != 7:
            continue
        acc = 0
        for a in range(12):
            if (m_up >> a) & 1:
                acc += vec[idx_of[m_up ^ (1 << a)]]
        if acc != 0:
            raise ValueError(f"S_tot^+ |v> nonzero at mask {m_up}: {acc}")

    # Compute num4 = 4 * <v | H_{G_12} | v> in exact int.
    # For bond (a,b): 4 S_a.S_b has diagonal +1 (parallel) or -1 (antiparallel)
    # and off-diagonal +2 swapping antiparallel spins.
    num4 = 0
    for i, m in enumerate(sz0_basis):
        vi = vec[i]
        if vi == 0:
            continue
        diag = 0
        for a, b in G12_EDGES:
            if ((m >> a) & 1) == ((m >> b) & 1):
                diag += 1
            else:
                diag -= 1
                num4 += 2 * vi * vec[idx_of[m ^ (1 << a) ^ (1 << b)]]
        num4 += diag * vi * vi

    # Energy per site is num4 / (48 * norm2).
    if num4 * hi_frac.denominator > 48 * norm2 * hi_frac.numerator:
        raise ValueError("energy per site exceeds claimed upper bound")
    return norm2, num4


def main():
    lo = Fraction(CLAIMED_LO)
    hi = Fraction(CLAIMED_HI)
    if not (Fraction(-3, 4) <= lo < hi <= Fraction(-3, 8)):
        raise ValueError("claimed interval outside elementary bounds")

    verify_tiling()
    norm2, num4 = verify_state_and_energy(hi)
    sys.stderr.write(
        f"verified: 48-site periodic tiling by 4x G_12; "
        f"S_tot^+ |v> = 0 on all 792 states; "
        f"norm2 = {norm2}; 4*<H> = {num4}; "
        f"e_0 <= {CLAIMED_HI}\n"
    )
    print(json.dumps({"interval": [CLAIMED_LO, CLAIMED_HI]}))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.stderr.write(f"fallback to trivial bound: {exc}\n")
        print(json.dumps({"interval": TRIVIAL_INTERVAL}))
