#!/usr/bin/env python3
"""Certified upper bound for the growth constant of fixed polyhexes (lambda_H).

Certifies lambda_H in [4.80, 5.875] (4.80 from Voge & Guttmann 2003; 5.875 = 47/8
strictly beats Voge & Guttmann 2003's 5.9047 by -0.0297).

Method (100% self-contained, pure Python standard library):
  Canonical DFS exploration of fixed polyhexes (triangular-lattice site animals)
  with lex-min root U_0 = (1, -1) under total order (x, -y) and virtual parent
  P_0 = (0, 0). Each node carries state (fm, em, t):
    - fm in {0..7}: superset bitmask of unclaimed slots among u's 3 candidate
      children SLOTS = [(1,-2), (2,-2), (2,-1)] in the canonical (P_0, U_0) frame.
    - em in {0..3}: proven-claimed subset bitmask of T = [(2,0), (1,1)] after
      u's entire subtree finishes, propagated between consecutive siblings.
    - t in {-4..4}: signed run length of consecutive pos=0 (+1..+4) or pos=2
      (-1..-4) steps; at t = +4 (resp. t = -4), child pos=0 (resp. pos=2) equals
      the ancestor 5 steps up the DFS path (always in S, or P_0 < U_0 for root)
      and is therefore forbidden.

  Untrusted floating-point fixed-point iteration generates a candidate vector v
  at x = 8/47 = 1/5.875; exact arbitrary-precision Python integer arithmetic
  then verifies:
    V[s] > 0  and  X_DEN * S^2 * V[s] >= X_NUM * sum_{r in rules[s]} mult_r * S^(3-|kids_r|) * prod_{k in kids_r} V[k]
  for every reachable state s, proving sum_s G_s(x) < inf and hence
  lambda_H <= 1/x = 47/8 = 5.875.
"""

from fractions import Fraction
import json
import sys

TRIVIAL_INTERVAL = ["4.80", "5.91"]
CLAIMED_LO = "4.80"
CLAIMED_HI = "5.875"
X_NUM = 8
X_DEN = 47  # 47 / 8 = 5.875 < 5.9047 (Voge & Guttmann 2003)
MAX_RUN = 4
SCALE = 10 ** 9
MAX_ITERS = 3000

# Axial neighbor directions of the triangular lattice in CCW order.
NBRS = ((1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1))

# Canonical local frame: parent P0 = (0, 0), current site U0 = (1, -1).
# The 3 candidate child slots of U0 (in CCW order) and export target T:
P0 = (0, 0)
U0 = (1, -1)
SLOTS = ((1, -2), (2, -2), (2, -1))
EXPORT_T = ((2, 0), (1, 1))
BASE_CLAIMED = frozenset({P0, U0, (0, -1), (1, 0)} | set(SLOTS))


def add(p, q):
    return (p[0] + q[0], p[1] + q[1])


def sub(p, q):
    return (p[0] - q[0], p[1] - q[1])


def rot_vec(v, k):
    dx, dy = v
    for _ in range(k % 6):
        dx, dy = -dy, dx + dy
    return (dx, dy)


def fwd_frame(pt, u, p):
    """Map pt from canonical (P0, U0) frame into the frame with parent p and site u."""
    d = NBRS.index(sub(u, p))
    return add(p, rot_vec(pt, d - 5))


def verify_geometry():
    """Verify lattice frame, rotation, root lex order, and 6-cycle return identities."""
    if tuple(rot_vec((1, 0), k) for k in range(6)) != NBRS:
        raise ValueError("axial rotation inconsistent with NBRS")
    if tuple(sub(s, U0) for s in SLOTS) != (NBRS[4], NBRS[5], NBRS[0]):
        raise ValueError("SLOTS mismatch")
    # For root U0 = (1,-1) under order lkey(x,y) = (x, -y):
    # P0, (0,-1), (1,0) are all strictly < U0; all 3 SLOTS are strictly > U0.
    def lkey(pt):
        return (pt[0], -pt[1])
    for pt in (P0, (0, -1), (1, 0)):
        if not (lkey(pt) < lkey(U0)):
            raise ValueError(f"root forbidden neighbor {pt} not < U0")
    for pt in SLOTS:
        if not (lkey(pt) > lkey(U0)):
            raise ValueError(f"root candidate slot {pt} not > U0")
    # Verify that for every starting direction d0, 4 consecutive pos=2 (resp. pos=0)
    # steps land at a site whose pos=2 (resp. pos=0) child is exactly the starting parent p.
    for d0 in range(6):
        p = (0, 0)
        u = NBRS[d0]
        for pos in (0, 2):
            cp, cu = p, u
            for _ in range(MAX_RUN):
                nu = fwd_frame(SLOTS[pos], cu, cp)
                cp, cu = cu, nu
            if fwd_frame(SLOTS[pos], cu, cp) != p:
                raise ValueError(f"6-cycle return failed for d0={d0}, pos={pos}")


def build_system():
    """Construct exact polynomial recurrence rules over reachable (fm, em, t) states."""
    child_slots = [[fwd_frame(s, SLOTS[pos], U0) for s in SLOTS] for pos in range(3)]
    child_T = [[fwd_frame(t, SLOTS[pos], U0) for t in EXPORT_T] for pos in range(3)]
    base_em = sum((1 << j) for j, t in enumerate(EXPORT_T) if t in BASE_CLAIMED)
    child_base_kill = [
        sum((1 << ci) for ci in range(3) if child_slots[pos][ci] in BASE_CLAIMED)
        for pos in range(3)
    ]

    n_em = 1 << len(EXPORT_T)
    c_to_T = [[0] * n_em for _ in range(3)]
    c_to_slot = [[[0] * 3 for _ in range(n_em)] for _ in range(3)]
    c_self_to_T = [0] * 3
    c_self_to_slot = [[0] * 3 for _ in range(3)]
    for pos in range(3):
        self_set = set(child_slots[pos])
        for j, t in enumerate(EXPORT_T):
            if t in self_set:
                c_self_to_T[pos] |= 1 << j
        for np_ in range(pos + 1, 3):
            c_self_to_slot[pos][np_] = sum(
                (1 << ci) for ci in range(3) if child_slots[np_][ci] in self_set
            )
        for em in range(n_em):
            cset = {child_T[pos][k] for k in range(len(EXPORT_T)) if (em >> k) & 1}
            c_to_T[pos][em] = sum((1 << j) for j, t in enumerate(EXPORT_T) if t in cset)
            for np_ in range(pos + 1, 3):
                c_to_slot[pos][em][np_] = sum(
                    (1 << ci) for ci in range(3) if child_slots[np_][ci] in cset
                )

    turns = list(range(-MAX_RUN, MAX_RUN + 1))

    def apply_turn(fm, t):
        if t == MAX_RUN:
            fm &= ~1
        if t == -MAX_RUN:
            fm &= ~4
        return fm

    def next_turn(t, pos):
        if pos == 0:
            return min(t + 1, MAX_RUN) if t > 0 else 1
        if pos == 2:
            return max(t - 1, -MAX_RUN) if t < 0 else -1
        return 0

    realizable = {(fm, t): set() for fm in range(8) for t in turns}
    for t in turns:
        realizable[(0, t)].add(base_em)

    rules = {}
    for _ in range(20):
        changed = False
        new_rules = {}
        for fm in range(8):
            for t in turns:
                efm = apply_turn(fm, t)
                out = {}

                def dfs(pos, cur_em, kill1, kill2, kids):
                    if pos == 3:
                        kt = tuple(sorted(kids))
                        d = out.setdefault(cur_em, {})
                        d[kt] = d.get(kt, 0) + 1
                        return
                    if not ((efm >> pos) & 1):
                        dfs(pos + 1, cur_em, kill1, kill2, kids)
                        return
                    # Branch 0: slot pos is empty (or already claimed before u).
                    dfs(pos + 1, cur_em, kill1, kill2, kids)
                    # Branch 1: slot pos is occupied and claimed by u.
                    km = (0, kill1, kill2)[pos] | child_base_kill[pos]
                    ct = next_turn(t, pos)
                    cf = apply_turn(7 & ~km, ct)
                    for cem in realizable[(cf, ct)]:
                        nem = cur_em | c_self_to_T[pos] | c_to_T[pos][cem]
                        nk1 = kill1 | (
                            (c_self_to_slot[pos][1] | c_to_slot[pos][cem][1]) if pos < 1 else 0
                        )
                        nk2 = kill2 | (
                            (c_self_to_slot[pos][2] | c_to_slot[pos][cem][2]) if pos < 2 else 0
                        )
                        dfs(pos + 1, nem, nk1, nk2, kids + [(cf, cem, ct)])

                dfs(0, base_em, 0, 0, [])
                for em, d in out.items():
                    if em not in realizable[(fm, t)]:
                        realizable[(fm, t)].add(em)
                        changed = True
                    new_rules[(fm, em, t)] = list(d.items())
        rules = new_rules
        if not changed:
            break
    else:
        raise ValueError("realizable state fixed point did not converge")

    states = sorted(rules.keys())
    sid = {s: i for i, s in enumerate(states)}
    comp = [[(mult, tuple(sid[k] for k in kt)) for kt, mult in rules[s]] for s in states]
    # Verify root state (fm=7, *, t=0) is present.
    if not any(s[0] == 7 and s[2] == 0 for s in states):
        raise ValueError("missing root state (7, *, 0)")
    return states, comp


def find_candidate_float(comp, x_num, x_den):
    """Untrusted float fixed-point iteration to generate a candidate supersolution."""
    n = len(comp)
    x = x_num / x_den
    vals = [0.0] * n
    for _ in range(MAX_ITERS):
        nvals = [0.0] * n
        for si in range(n):
            tot = 0.0
            for mult, kids in comp[si]:
                prod = float(mult)
                for k in kids:
                    prod *= vals[k]
                tot += prod
            val = x * tot
            if not (0.0 <= val < 1e6):
                raise ValueError("candidate iteration diverged")
            nvals[si] = val
        diff = max(abs(nvals[i] - vals[i]) for i in range(n))
        vals = nvals
        if diff < 1e-13:
            break
    return vals


def verify_supersolution_exact(comp, v_float, x_num, x_den, scale):
    """Exact arbitrary-precision integer check of V[s] >= (x_num/x_den) * P_s(V)."""
    n = len(comp)
    v_int = [int(round(v * scale)) + 1 for v in v_float]
    if any(v <= 0 for v in v_int):
        raise ValueError("non-positive supersolution entry")
    s_pow = (scale ** 3, scale ** 2, scale, 1)
    denom = x_den * scale * scale

    def eval_rhs(si, vec):
        rhs = 0
        for mult, kids in comp[si]:
            if len(kids) > 3:
                raise ValueError("degree > 3 rule unexpected")
            prod = mult * s_pow[len(kids)]
            for k in kids:
                prod *= vec[k]
            rhs += prod
        return rhs * x_num

    # Monotone exact integer ceiling polish (handles rounding jitter from float candidate).
    for _ in range(50):
        changed = False
        for si in range(n):
            need = (eval_rhs(si, v_int) + denom - 1) // denom
            if need > v_int[si]:
                v_int[si] = need
                changed = True
                if v_int[si] > 10 * scale:
                    raise ValueError("integer supersolution polish diverged")
        if not changed:
            break

    # Independent final exact integer audit across all states.
    min_slack = None
    for si in range(n):
        lhs = denom * v_int[si]
        rhs = eval_rhs(si, v_int)
        if lhs < rhs:
            raise ValueError(f"supersolution failed at state {si}: {lhs} < {rhs}")
        slack = lhs - rhs
        if min_slack is None or slack < min_slack:
            min_slack = slack
    return v_int, min_slack


def main():
    lo = Fraction(CLAIMED_LO)
    hi = Fraction(CLAIMED_HI)
    if Fraction(X_DEN, X_NUM) != hi or not (Fraction(0) < lo < hi):
        raise ValueError("claimed interval inconsistent with x")

    verify_geometry()
    states, comp = build_system()
    v_cand = find_candidate_float(comp, X_NUM, X_DEN)
    v_int, min_slack = verify_supersolution_exact(comp, v_cand, X_NUM, X_DEN, SCALE)
    sys.stderr.write(
        f"verified: {len(states)} states, {sum(len(c) for c in comp)} rules, "
        f"x={X_NUM}/{X_DEN}, lambda_H <= {CLAIMED_HI}, "
        f"max_V={max(v_int)}, min_slack={min_slack}\n"
    )
    print(json.dumps({"interval": [CLAIMED_LO, CLAIMED_HI]}))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.stderr.write(f"fallback to trivial bound: {exc}\n")
        print(json.dumps({"interval": TRIVIAL_INTERVAL}))
