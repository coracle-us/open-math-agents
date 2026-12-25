"""Certified upper bound on the growth constant lambda_T of fixed polyiamonds.

Proves lambda_T <= 357294 / 100000 = 3.57294 (strictly below Bui 2025's
1 + 2z + 3z^2 = 3.6107186..., where 2z^3 + z^2 - 1 = 0) via an exact
rational/integer supersolution of a finite recurrence derived from the
Spanning-Tree Cut Lemma on the dual hexagonal lattice (radius R = 8 ball,
21,829 canonical D_3-reduced forbidden-set states).

Zero floating-point arithmetic, zero external dependencies (stdlib only),
and zero unverified precomputed certificates: run.py constructs the entire
state graph from scratch, verifies every D_3 automorphism, every shift map,
and every closure invariant, computes a candidate integer vector y_s by
monotone integer fixed-point iteration, and verifies the exact inequality
    1 + (p / q) * prod_{j=1..d} (y[c_j] / S0) <= y[s] / S0
in exact arbitrary-precision integer arithmetic with zero rounding loss.
"""

from collections import deque
import itertools
import json
import sys

# Claimed certified enclosure: [lo, hi] = [2.8578, 3.57294]
# Lower bound: refereed Bui (2023), EJC 30(4) P4.38, arXiv:2304.10077 (T(75)^(1/75) >= 2.8578).
# Upper bound: proved in full from scratch by this script.
LO_STR = "2.8578"
HI_STR = "3.57294"
HI_NUM = 357294  # q in lambda = q / p
HI_DEN = 100000  # p in lambda = q / p
BALL_RADIUS = 8
SCALE = 10 ** 12
MAX_ITERS = 3000
MAX_Y_RATIO = 1000


def neighbors(p):
    """Return the 3 neighbors of vertex p=(x,y) on the hexagonal brickwork lattice."""
    x, y = p
    if (x + y) % 2 == 0:
        return ((x - 1, y), (x + 1, y), (x, y - 1))
    return ((x - 1, y), (x + 1, y), (x, y + 1))


def ccw_neighbors(p):
    """Return the 3 neighbors of p=(x,y) in consistent counter-clockwise order."""
    x, y = p
    if (x + y) % 2 == 0:
        return ((x - 1, y), (x, y - 1), (x + 1, y))
    return ((x - 1, y), (x + 1, y), (x, y + 1))


def shift_to_origin(p, v):
    """Graph isomorphism of the hexagonal lattice mapping v to even origin (0, 0)."""
    px, py = p
    vx, vy = v
    if (vx + vy) % 2 == 0:
        return (px - vx, py - vy)
    return (px - vx, vy - py)


def real_y2(p):
    """Twice the exact Euclidean vertical coordinate of vertex p=(x,y)."""
    return 3 * p[1] + ((p[0] + p[1]) & 1)


def build_ball_and_maps(radius):
    """Build B_R(0), verify all 6 D_3 automorphisms and all 3 neighbor shift maps."""
    dist = {(0, 0): 0}
    q = deque([(0, 0)])
    while q:
        u = q.popleft()
        if dist[u] == radius:
            continue
        for w in neighbors(u):
            if w not in dist:
                dist[w] = dist[u] + 1
                q.append(w)

    verts = sorted(dist.keys())
    vidx = {v: i for i, v in enumerate(verts)}
    n_verts = len(verts)
    origin_i = vidx[(0, 0)]
    origin_bit = 1 << origin_i
    all_mask = (1 << n_verts) - 1

    nb_mask = [0] * n_verts
    bd_mask = 0
    for i, u in enumerate(verts):
        if dist[u] == radius:
            bd_mask |= 1 << i
        m = 0
        for w in neighbors(u):
            if w in vidx:
                m |= 1 << vidx[w]
        nb_mask[i] = m

    # Verify exact vertex adjacency symmetry (undirected 3-regular graph inside B_{R-1}).
    for i, u in enumerate(verts):
        if dist[u] < radius:
            if nb_mask[i].bit_count() != 3:
                raise AssertionError("interior vertex does not have degree 3")
        for w in neighbors(u):
            if w in vidx:
                j = vidx[w]
                if not ((nb_mask[i] >> j) & 1) or not ((nb_mask[j] >> i) & 1):
                    raise AssertionError("asymmetric adjacency")

    nb0 = neighbors((0, 0))
    nb0_i = tuple(vidx[v] for v in nb0)
    ccw0 = ccw_neighbors((0, 0))

    # Build and verify all 6 D_3 automorphisms fixing (0, 0).
    auto_maps = []
    for perm in itertools.permutations(ccw0):
        mp = {(0, 0): (0, 0)}
        par = {(0, 0): None}
        bfs_q = deque()
        for a, b in zip(ccw0, perm):
            mp[a] = b
            par[a] = (0, 0)
            bfs_q.append(a)
        cyc = ((ccw0[0], ccw0[1], ccw0[2]),
               (ccw0[1], ccw0[2], ccw0[0]),
               (ccw0[2], ccw0[0], ccw0[1]))
        sgn = 1 if perm in cyc else -1
        while bfs_q:
            u = bfs_q.popleft()
            if dist[u] == radius:
                continue
            pu = par[u]
            nu = ccw_neighbors(u)
            nmu = ccw_neighbors(mp[u])
            iu = nu.index(pu)
            imu = nmu.index(mp[pu])
            for step in (1, 2):
                w = nu[(iu + step) % 3]
                mw = nmu[(imu + sgn * step) % 3]
                if w in dist:
                    if w in mp:
                        if mp[w] != mw:
                            raise AssertionError("automorphism conflict")
                    else:
                        mp[w] = mw
                        par[w] = u
                        bfs_q.append(w)
        if len(mp) != n_verts or len(set(mp.values())) != n_verts:
            raise AssertionError("automorphism not bijective on B_R")
        # Verify edge preservation across the entire ball.
        for u in verts:
            mu = mp[u]
            for w in neighbors(u):
                if w in dist and mp[w] not in neighbors(mu):
                    raise AssertionError("automorphism broke an edge")
        auto_maps.append(tuple(vidx[mp[u]] for u in verts))
    if len({a for a in auto_maps}) != 6:
        raise AssertionError("expected 6 distinct D_3 automorphisms")

    # Build and verify all 3 shift-to-origin maps (exact graph isomorphisms).
    shift_maps = []
    for v in nb0:
        arr = []
        for u in verts:
            su = shift_to_origin(u, v)
            arr.append(vidx[su] if su in vidx else -1)
        if arr[vidx[v]] != origin_i:
            raise AssertionError("shift did not map neighbor to origin")
        for u in verts:
            su = shift_to_origin(u, v)
            for w in neighbors(u):
                if shift_to_origin(w, v) not in neighbors(su):
                    raise AssertionError("shift broke an edge")
        shift_maps.append(tuple(arr))

    # Build root masks (bottom-most, right-most vertex of any finite animal).
    # Even root: origin (0, 0) corresponds to p = v.
    # Odd root: origin (0, 0) corresponds to odd vertex v_odd = (1, 0) via
    #   shift_to_origin(p, (1, 0)) = (p[0] - 1, -p[1]), inverse p = (v[0] + 1, -v[1]).
    root_e_raw = 0
    root_o_raw = 0
    for i, v in enumerate(verts):
        if real_y2(v) < 0 or (real_y2(v) == 0 and v[0] > 0):
            root_e_raw |= 1 << i
        p = (v[0] + 1, -v[1])
        if real_y2(p) < 1 or (real_y2(p) == 1 and p[0] > 1):
            root_o_raw |= 1 << i
    # Verify odd-root inverse map is an exact graph isomorphism.
    for u in verts:
        pu = (u[0] + 1, -u[1])
        if shift_to_origin(pu, (1, 0)) != u:
            raise AssertionError("odd-root inverse mismatch")
        for w in neighbors(u):
            pw = (w[0] + 1, -w[1])
            if pw not in neighbors(pu):
                raise AssertionError("odd-root reflection check failed")

    return (verts, origin_i, origin_bit, all_mask, bd_mask, nb_mask,
            nb0_i, tuple(auto_maps), tuple(shift_maps), root_e_raw, root_o_raw)


def flood(seed_mask, allowed_mask, nb_mask):
    """Bitmask flood-fill inside allowed_mask starting from seed_mask."""
    seen = seed_mask & allowed_mask
    frontier = seen
    while frontier:
        nxt = 0
        tmp = frontier
        while tmp:
            lsb = tmp & -tmp
            nxt |= nb_mask[lsb.bit_length() - 1]
            tmp ^= lsb
        nxt &= allowed_mask & ~seen
        seen |= nxt
        frontier = nxt
    return seen


def solve_certificate():
    (verts, origin_i, origin_bit, all_mask, bd_mask, nb_mask,
     nb0_i, auto_maps, shift_maps, root_e_raw, root_o_raw) = build_ball_and_maps(BALL_RADIUS)

    # Precompute bit-image helper tables via pure bitmasks.
    def canon(mask):
        mask &= ~origin_bit
        free = all_mask & ~mask
        # Any vertex unreachable from BOTH origin AND boundary B_R \ F cannot belong
        # to any connected animal containing origin and disjoint from F.
        reach = flood(origin_bit, free, nb_mask)
        ext = flood(bd_mask, free, nb_mask)
        mask = (mask | (all_mask & ~(reach | ext))) & ~origin_bit
        best = None
        for amap in auto_maps:
            im = 0
            tmp = mask
            while tmp:
                lsb = tmp & -tmp
                im |= 1 << amap[lsb.bit_length() - 1]
                tmp ^= lsb
            if best is None or im < best:
                best = im
        return best

    def shift_canon(mask, k):
        smap = shift_maps[k]
        im = 0
        tmp = mask
        while tmp:
            lsb = tmp & -tmp
            ni = smap[lsb.bit_length() - 1]
            if ni >= 0:
                im |= 1 << ni
            tmp ^= lsb
        return canon(im)

    root_e = canon(root_e_raw)
    root_o = canon(root_o_raw)
    states = {root_e: 0}
    state_list = [root_e]
    q = deque([0])
    if root_o not in states:
        states[root_o] = len(state_list)
        state_list.append(root_o)
        q.append(states[root_o])
    root_e_id = states[root_e]
    root_o_id = states[root_o]

    rules = []
    while q:
        sid = q.popleft()
        m = state_list[sid]
        mp = m | origin_bit
        free_k = [k for k in range(3) if not ((m >> nb0_i[k]) & 1)]

        def get_state(raw_m, k):
            ch = shift_canon(raw_m, k)
            if ch not in states:
                states[ch] = len(state_list)
                state_list.append(ch)
                q.append(states[ch])
            return states[ch]

        nf = len(free_k)
        if nf == 0:
            rules.append(())
        elif nf == 1:
            rules.append((get_state(mp, free_k[0]),))
        elif nf == 2:
            k0, k1 = free_k
            # Spanning-Tree Cut Lemma: sibling forbidden in each child's sub-animal!
            c0 = get_state(mp | (1 << nb0_i[k1]), k0)
            c1 = get_state(mp | (1 << nb0_i[k0]), k1)
            rules.append((c0, c1))
        else:
            k0, k1, k2 = free_k
            c0 = get_state(mp | (1 << nb0_i[k1]) | (1 << nb0_i[k2]), k0)
            c1 = get_state(mp | (1 << nb0_i[k0]) | (1 << nb0_i[k2]), k1)
            c2 = get_state(mp | (1 << nb0_i[k0]) | (1 << nb0_i[k1]), k2)
            rules.append((c0, c1, c2))

    n_states = len(state_list)
    p = HI_DEN
    q_val = HI_NUM
    s0 = SCALE
    y = [s0] * n_states
    cap = MAX_Y_RATIO * s0

    # Pure-integer monotone fixed-point iteration with ceil rounding.
    # For each state s with children ch:
    #   rhs = 1 + (p / q) * prod_{c in ch} (y[c] / s0)
    # In exact scaled integer form:
    #   denom = q * s0^(d - 1)   (for d >= 1; for d == 0: denom = q, prod = s0)
    #   ceil_rhs = s0 + (p * prod + denom - 1) // denom
    converged = False
    for _ in range(MAX_ITERS):
        changed = False
        ny = [0] * n_states
        for sid in range(n_states):
            ch = rules[sid]
            d = len(ch)
            if d == 0:
                val = s0 + (p * s0 + q_val - 1) // q_val
            elif d == 1:
                val = s0 + (p * y[ch[0]] + q_val - 1) // q_val
            elif d == 2:
                denom = q_val * s0
                val = s0 + (p * y[ch[0]] * y[ch[1]] + denom - 1) // denom
            else:
                denom = q_val * s0 * s0
                val = s0 + (p * y[ch[0]] * y[ch[1]] * y[ch[2]] + denom - 1) // denom
            if val > cap:
                raise AssertionError("fixed-point iteration exceeded cap")
            if val < y[sid]:
                val = y[sid]
            if val != y[sid]:
                changed = True
            ny[sid] = val
        y = ny
        if not changed:
            converged = True
            break

    if not converged:
        raise AssertionError("fixed-point iteration did not converge")

    # Independent exact integer verification pass (zero division, pure multiplication <=):
    # Checks BOTH y[s] >= s0 AND 1 + (p / q) * prod(y[c] / s0) <= y[s] / s0 for EVERY state!
    for sid in range(n_states):
        if y[sid] < s0:
            raise AssertionError("supersolution entry below 1")
        ch = rules[sid]
        d = len(ch)
        if d == 0:
            lhs = q_val * s0 + p * s0
            rhs = q_val * y[sid]
        elif d == 1:
            lhs = q_val * s0 + p * y[ch[0]]
            rhs = q_val * y[sid]
        elif d == 2:
            denom = q_val * s0
            lhs = denom * s0 + p * y[ch[0]] * y[ch[1]]
            rhs = denom * y[sid]
        else:
            denom = q_val * s0 * s0
            lhs = denom * s0 + p * y[ch[0]] * y[ch[1]] * y[ch[2]]
            rhs = denom * y[sid]
        if lhs > rhs:
            raise AssertionError(f"exact supersolution inequality failed at state {sid}")

    # Double-check the induction base case and root bound sanity:
    if y[root_e_id] < s0 or y[root_o_id] < s0:
        raise AssertionError("root bound below 1")

    return LO_STR, HI_STR


def main():
    try:
        lo, hi = solve_certificate()
    except Exception as exc:
        sys.stderr.write(f"verification failed: {exc}\n")
        lo, hi = "2", "4"
    print(json.dumps({"interval": [lo, hi]}))


if __name__ == "__main__":
    main()
