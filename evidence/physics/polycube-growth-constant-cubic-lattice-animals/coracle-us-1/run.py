#!/usr/bin/env python3
"""Certified upper bound for the growth constant of fixed polycubes (lambda_3).

Certifies lambda_3 in [6.3795, 9.26] (6.3795 is the refereed Barequet-Shalah
lower bound from A_3(19) permitted by the problem statement; 9.26 = 463/50
strictly beats Barequet & Shalah 2022's 9.3835 by -0.1235).

Method (100% self-contained, pure Python standard library):
  Canonical DFS exploration of fixed polycubes (site animals on Z^3) rooted at
  the lex-min cell U_0 = (0,0,0) with virtual parent P_0 = (-1,0,0). Each node
  carries state (fm, st) in {0..31} x {0..5} (192 states):
    - fm: 5-bit superset mask of unclaimed slots among the 4 side neighbors and
      1 forward neighbor SL = ((0,1,0), (0,0,1), (0,-1,0), (0,0,-1), (1,0,0)) in
      the node's canonical right-handed frame.
    - st: 6-state DFA tracking the suffix of recent moves so that at st=4
      (last 3 moves (s,1,3), s in {0..3}) slot 1 hits a side neighbor of the
      parent 4 steps up the DFS tree (already claimed unconditionally), and at
      st=5 (last 3 moves (s,3,1)) slot 3 hits a side neighbor of that parent.

  Untrusted floating-point iteration generates a candidate vector at x = 50/463
  = 1/9.26; exact arbitrary-precision Python integer ceiling polish and an
  independent exact-integer audit verify V[s] > 0 and
    463 * S^4 * V[s] >= 50 * sum_{r in rules[s]} mult_r * S^(5-|kids_r|) * prod_{k in kids_r} V[k]
  for all 192 states, proving lambda_3 <= 1/x = 463/50 = 9.26.
"""

from fractions import Fraction
import json
import sys

TRIVIAL_INTERVAL = ["6.3795", "9.3835"]
CLAIMED_LO = "6.3795"
CLAIMED_HI = "9.26"
X_NUM = 50
X_DEN = 463  # 463 / 50 = 9.26 < 9.3835 (Barequet & Shalah 2022)
SCALE = 10 ** 9
MAX_ITERS = 3000

P0 = (-1, 0, 0)
U0 = (0, 0, 0)
SL = ((0, 1, 0), (0, 0, 1), (0, -1, 0), (0, 0, -1), (1, 0, 0))
UNIT = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))


def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def child_axes(pos):
    fwd = sub(SL[pos], U0)
    if pos < 4:
        # Map the direction toward parent's side neighbor (-1, 0, 0) to local slot 0.
        ey = (-1, 0, 0)
        ez = cross(fwd, ey)
    else:
        ey = (0, 1, 0)
        ez = (0, 0, 1)
    return (fwd, ey, ez)


AXES = tuple(child_axes(pos) for pos in range(5))


def fwd_3d(pt, pos):
    ex, ey, ez = AXES[pos]
    x, y, z = pt
    cu = SL[pos]
    return (
        cu[0] + x * ex[0] + y * ey[0] + z * ez[0],
        cu[1] + x * ex[1] + y * ey[1] + z * ez[1],
        cu[2] + x * ex[2] + y * ey[2] + z * ez[2],
    )


def tr_axes(axes, pos):
    ex, ey, ez = axes
    nex, ney, nez = AXES[pos]

    def tr(v):
        return (
            v[0] * ex[0] + v[1] * ey[0] + v[2] * ez[0],
            v[0] * ex[1] + v[1] * ey[1] + v[2] * ez[1],
            v[0] * ex[2] + v[1] * ey[2] + v[2] * ez[2],
        )

    return (tr(nex), tr(ney), tr(nez))


def step(cu, axes, pos):
    ex, ey, ez = axes
    sx, sy, sz = SL[pos]
    return (
        cu[0] + sx * ex[0] + sy * ey[0] + sz * ez[0],
        cu[1] + sx * ex[1] + sy * ey[1] + sz * ez[1],
        cu[2] + sx * ex[2] + sy * ey[2] + sz * ez[2],
    )


def verify_geometry():
    """Verify child frames, root lex inequalities, and all 8 len=4 collisions over SO(3, Z)."""
    for pos in range(5):
        ex, ey, ez = AXES[pos]
        if cross(ex, ey) != ez:
            raise ValueError(f"child frame {pos} not right-handed")
        cs = tuple(fwd_3d(s, pos) for s in SL)
        if len(set(cs)) != 5 or U0 in cs:
            raise ValueError(f"child_slots[{pos}] invalid")
        for w in cs:
            d = sub(w, SL[pos])
            if abs(d[0]) + abs(d[1]) + abs(d[2]) != 1:
                raise ValueError(f"child_slots[{pos}] not a neighbor")

    # Root U0 = (0,0,0) under lex order: P0, all 4 side neighbors of P0, (0,-1,0), (0,0,-1) are < U0.
    p_sides = [add(P0, d) for d in SL[:4]]
    for pt in [P0] + p_sides + [(0, -1, 0), (0, 0, -1)]:
        if not (pt < U0):
            raise ValueError(f"root forbidden cell {pt} not < U0")

    # Verify all 8 length-4 words (s,1,3,1) and (s,3,1,3) land on a side neighbor of the
    # starting parent for ALL 24 proper rotations of Z^3.
    rot24 = [
        (ex, ey, cross(ex, ey))
        for ex in UNIT
        for ey in UNIT
        if sum(ex[i] * ey[i] for i in range(3)) == 0
    ]
    if len(rot24) != 24:
        raise ValueError("expected 24 proper rotations")
    for ax0 in rot24:
        ex0, ey0, ez0 = ax0
        p0 = (-ex0[0], -ex0[1], -ex0[2])
        sides = {
            add(p0, v)
            for v in (ey0, ez0, (-ey0[0], -ey0[1], -ey0[2]), (-ez0[0], -ez0[1], -ez0[2]))
        }
        for s in range(4):
            for seq in ((s, 1, 3, 1), (s, 3, 1, 3)):
                cu, ax = U0, ax0
                for pos in seq:
                    cu, ax = step(cu, ax, pos), tr_axes(ax, pos)
                if cu not in sides:
                    raise ValueError(f"len=4 collision check failed for {ax0}, {seq}")


def dfa_next(st, pos):
    if pos == 4:
        return 0
    if st == 0:
        return 1
    if st == 1:
        return 2 if pos == 1 else (3 if pos == 3 else 1)
    if st == 2:
        return 4 if pos == 3 else (2 if pos == 1 else 1)
    if st == 3:
        return 5 if pos == 1 else (3 if pos == 3 else 1)
    if st == 4:
        return 3 if pos == 3 else 1
    if st == 5:
        return 2 if pos == 1 else 1
    raise ValueError(f"invalid DFA state {st}")


def apply_dfa(fm, st):
    if st == 4:
        fm &= ~2
    if st == 5:
        fm &= ~8
    return fm


def build_system():
    """Build exact 192-state (fm in 0..31, st in 0..5) polynomial recurrence."""
    child_slots = [tuple(fwd_3d(s, pos) for s in SL) for pos in range(5)]
    base = {P0, U0} | {add(P0, d) for d in SL[:4]} | set(SL)
    cbk = [sum((1 << ci) for ci in range(5) if child_slots[pos][ci] in base) for pos in range(5)]
    kmat = [
        [sum((1 << ci) for ci in range(5) if child_slots[j][ci] in set(child_slots[i])) for j in range(5)]
        for i in range(5)
    ]

    states = [(fm, st) for fm in range(32) for st in range(6)]
    sid = {s: i for i, s in enumerate(states)}
    comp = []
    for fm, st in states:
        efm = apply_dfa(fm, st)
        active = [p for p in range(5) if (efm >> p) & 1]
        d = {}
        for bits in range(1 << len(active)):
            chosen = [active[i] for i in range(len(active)) if (bits >> i) & 1]
            kids = []
            for idx, p in enumerate(chosen):
                km = cbk[p]
                for prev in chosen[:idx]:
                    km |= kmat[prev][p]
                nst = dfa_next(st, p)
                nfm = apply_dfa(31 & ~km, nst)
                kids.append(sid[(nfm, nst)])
            kt = tuple(sorted(kids))
            d[kt] = d.get(kt, 0) + 1
        comp.append(list(d.items()))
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
            for kids, mult in comp[si]:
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
    s_pow = tuple(scale ** (5 - k) for k in range(6))
    denom = x_den * (scale ** 4)

    def eval_rhs(si, vec):
        rhs = 0
        for kids, mult in comp[si]:
            if len(kids) > 5:
                raise ValueError("degree > 5 rule unexpected")
            prod = mult * s_pow[len(kids)]
            for k in kids:
                prod *= vec[k]
            rhs += prod
        return rhs * x_num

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
        f"x={X_NUM}/{X_DEN}, lambda_3 <= {CLAIMED_HI}, "
        f"max_V={max(v_int)}, min_slack={min_slack}\n"
    )
    print(json.dumps({"interval": [CLAIMED_LO, CLAIMED_HI]}))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.stderr.write(f"fallback to trivial bound: {exc}\n")
        print(json.dumps({"interval": TRIVIAL_INTERVAL}))
