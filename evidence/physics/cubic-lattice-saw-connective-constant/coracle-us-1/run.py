#!/usr/bin/env python3
"""Rigorous upper bound on the connective constant mu_3 of Z^3 SAWs.

Constructs a finite automaton accepting every self-avoiding walk on Z^3:
  - exact finite memory L = 14 (forbids all cycles of length <= 14; since Z^3
    is bipartite, this forbids all cycles of length <= 15), plus
  - permanent spatial ball memory B = {p in Z^3 : 0 < ||p||_2^2 <= 2}
    (the 6 face-neighbors and 12 edge-neighbors around the current head),
    forbidding any revisit to a previously visited vertex that remains in B.

States are canonized up to the full 48-element octahedral group O_h by:
  1. rotating the most recent backward step v_0 = omega_{n-1} - omega_n to (-1, 0, 0),
  2. first-appearance D_4 canonization of the truncated backward path (d_1..d_{m-1}),
  3. taking the minimum bitmask over any residual D_4 stabilizer of that path.

The resulting automaton has N = 1,664,072 states. A floating-point power
iteration proposes a positive eigenvector v; we round v to positive int64
values V and verify the exact integer inequality
    NUM * V[u] >= DEN * sum_{d: trans[u,d] >= 0} V[trans[u,d]]
for every state u, with explicit overflow guards (no floats in certification).
By induction on walk length n, w_n(u) <= V[u] * (NUM/DEN)^n for all n >= 0,
hence c_n <= 6 * V[0] * (NUM/DEN)^{n-1} and mu_3 <= NUM / DEN = 4.73788.

Together with the trivial lower bound mu_3 >= 3 (walks taking only +x, +y, +z
steps never self-intersect), this certifies mu_3 in ["3", "4.73788"].
"""

import json
import sys
import numpy as np

# Fail-safe trivial enclosure (3 <= mu_3 <= 5) if any check fails.
FALLBACK = ["3", "5"]

# Target certified rational upper bound: NUM / DEN = 4.73788.
BOUND_STR = "4.73788"
BOUND_NUM = 473788
BOUND_DEN = 100000
L_MEM = 14
SCALE = 100_000_000

# 6 lattice directions: 0:+x, 1:-x, 2:+y, 3:-y, 4:+z, 5:-z
DX = np.array([1, -1, 0, 0, 0, 0], dtype=np.int8)
DY = np.array([0, 0, 1, -1, 0, 0], dtype=np.int8)
DZ = np.array([0, 0, 0, 0, 1, -1], dtype=np.int8)
OPP = np.array([1, 0, 3, 2, 5, 4], dtype=np.uint8)

# Fixed O_h element ROT_X[fd] sending opp(fd) -> 1 (-x).
ROT_X = np.array([
    [0, 1, 2, 3, 4, 5],  # fd=0 (+x), opp=1 -> 1
    [1, 0, 2, 3, 4, 5],  # fd=1 (-x), opp=0 -> 1
    [3, 2, 0, 1, 4, 5],  # fd=2 (+y), opp=3 -> 1
    [2, 3, 1, 0, 4, 5],  # fd=3 (-y), opp=2 -> 1
    [5, 4, 2, 3, 0, 1],  # fd=4 (+z), opp=5 -> 1
    [4, 5, 2, 3, 1, 0],  # fd=5 (-z), opp=4 -> 1
], dtype=np.uint8)

# D_4 generators on directions (fixing axis 0: 0:+x, 1:-x).
SWAP_MAP = np.array([0, 1, 4, 5, 2, 3], dtype=np.uint8)  # y <-> z
FY_MAP = np.array([0, 1, 3, 2, 4, 5], dtype=np.uint8)    # y <-> -y
FZ_MAP = np.array([0, 1, 2, 3, 5, 4], dtype=np.uint8)    # z <-> -z


def verify_direction_maps():
    """Verify orthogonality and group properties of ROT_X and D_4 maps."""
    for fd in range(6):
        rmap = ROT_X[fd]
        assert int(rmap[int(OPP[fd])]) == 1
        assert sorted(int(x) for x in rmap) == [0, 1, 2, 3, 4, 5]
        for d in range(6):
            assert int(rmap[int(OPP[d])]) == int(OPP[int(rmap[d])])
        # Check dot products of rotated basis vectors.
        vecs = [(int(DX[int(rmap[2 * a])]), int(DY[int(rmap[2 * a])]), int(DZ[int(rmap[2 * a])])) for a in range(3)]
        for a in range(3):
            for b in range(3):
                dot = sum(vecs[a][c] * vecs[b][c] for c in range(3))
                assert dot == (1 if a == b else 0)
    for mp in (SWAP_MAP, FY_MAP, FZ_MAP):
        assert int(mp[0]) == 0 and int(mp[1]) == 1
        assert sorted(int(x) for x in mp) == [0, 1, 2, 3, 4, 5]
        for d in range(6):
            assert int(mp[int(OPP[d])]) == int(OPP[int(mp[d])])
            assert int(mp[int(mp[d])]) == d


def build_ball_tables():
    """Precompute 18-bit mask tables for B = {p in Z^3 : 0 < ||p||_2^2 <= 2}."""
    ball_verts = []
    for x in (-1, 0, 1):
        for y in (-1, 0, 1):
            for z in (-1, 0, 1):
                l2 = x * x + y * y + z * z
                if 0 < l2 <= 2:
                    ball_verts.append((x, y, z))
    assert len(ball_verts) == 18
    vert_to_bit = {v: i for i, v in enumerate(ball_verts)}
    face_bits = [vert_to_bit[(int(DX[d]), int(DY[d]), int(DZ[d]))] for d in range(6)]

    xyz_to_bit = np.full((5, 5, 5), -1, dtype=np.int8)
    for b, (x, y, z) in enumerate(ball_verts):
        xyz_to_bit[x + 2, y + 2, z + 2] = b

    def rot_vec(rmap, x, y, z):
        ox = oy = oz = 0
        for ax, val in ((0, x), (1, y), (2, z)):
            dp = int(rmap[2 * ax])
            ox += val * int(DX[dp])
            oy += val * int(DY[dp])
            oz += val * int(DZ[dp])
        return (ox, oy, oz)

    def make_lut(perm):
        idx = np.arange(1 << 18, dtype=np.int32)
        out = np.zeros(1 << 18, dtype=np.int32)
        for b in range(18):
            nb = int(perm[b])
            if nb >= 0:
                out |= ((idx >> b) & 1) << nb
        return out

    shift_luts = []
    for fd in range(6):
        rmap = ROT_X[fd]
        dx, dy, dz = int(DX[fd]), int(DY[fd]), int(DZ[fd])
        perm = np.full(18, -1, dtype=np.int8)
        for b, (x, y, z) in enumerate(ball_verts):
            nx, ny, nz = x - dx, y - dy, z - dz
            if 0 < nx * nx + ny * ny + nz * nz <= 2:
                perm[b] = vert_to_bit[rot_vec(rmap, nx, ny, nz)]
        shift_luts.append(make_lut(perm))

    def make_d4_lut(fn):
        perm = np.array([vert_to_bit[fn(x, y, z)] for (x, y, z) in ball_verts], dtype=np.int8)
        return make_lut(perm)

    swap_lut = make_d4_lut(lambda x, y, z: (x, z, y))
    fy_lut = make_d4_lut(lambda x, y, z: (x, -y, z))
    fz_lut = make_d4_lut(lambda x, y, z: (x, y, -z))
    return face_bits, xyz_to_bit, shift_luts, swap_lut, fy_lut, fz_lut


def certify():
    verify_direction_maps()
    face_bits, xyz_to_bit, shift_luts, swap_lut, fy_lut, fz_lut = build_ball_tables()

    L = L_MEM
    K = L - 2  # 12 backward steps stored after d_0 = 1 (-x)
    shifts = 4 + 3 * np.arange(K, dtype=np.int64)
    mask_shift = 4 + 3 * K  # 40; mask occupies bits 40..57 (<< 63)
    assert mask_shift + 18 <= 62

    def expand_batch(codes):
        bsz = codes.shape[0]
        m = (codes & 0xF).astype(np.int8)  # 1..K+1
        d = ((codes[:, None] >> shifts[None, :]) & 7).astype(np.uint8)
        mask = (codes >> mask_shift).astype(np.int32)

        # Determine blocked forward directions from v_0..v_{m-1} and mask.
        blocked = np.zeros((bsz, 6), dtype=np.bool_)
        blocked[:, 1] = True  # v_0 = (-1, 0, 0)
        for fd in (0, 2, 3, 4, 5):
            blocked[:, fd] |= ((mask >> face_bits[fd]) & 1).astype(np.bool_)

        vx = np.full(bsz, -1, dtype=np.int8)
        vy = np.zeros(bsz, dtype=np.int8)
        vz = np.zeros(bsz, dtype=np.int8)
        last_x = np.zeros(bsz, dtype=np.int8)
        last_y = np.zeros(bsz, dtype=np.int8)
        last_z = np.zeros(bsz, dtype=np.int8)
        for k in range(K):
            active = (k + 1) < m
            dk = d[:, k]
            vx = np.where(active, vx + DX[dk], vx)
            vy = np.where(active, vy + DY[dk], vy)
            vz = np.where(active, vz + DZ[dk], vz)
            if (k + 1) % 2 == 0:
                d1 = active & ((np.abs(vx) + np.abs(vy) + np.abs(vz)) == 1)
                if np.any(d1):
                    idx = np.nonzero(d1)[0]
                    xx, yy, zz = vx[idx], vy[idx], vz[idx]
                    fd_hit = np.where(
                        xx == 1, 0,
                        np.where(
                            xx == -1, 1,
                            np.where(
                                yy == 1, 2,
                                np.where(yy == -1, 3, np.where(zz == 1, 4, 5)),
                            ),
                        ),
                    )
                    blocked[idx, fd_hit] = True
            if k == K - 1:
                last_x, last_y, last_z = vx, vy, vz

        out_codes = np.full((bsz, 5), -1, dtype=np.int64)
        for fi, fd in enumerate((0, 2, 3, 4, 5)):
            idx = np.nonzero(~blocked[:, fd])[0]
            if idx.size == 0:
                continue
            nb = idx.size
            rmap = ROT_X[fd]
            nmask = shift_luts[fd][mask[idx]].copy()

            # A vertex in B has ||v||_1 <= 2, so it can only leave the L=14 prefix
            # when it reaches age 14 (i.e. old_m == K+1 = 13, leaving v_{K}).
            old_m = m[idx]
            exp_ok = old_m == (K + 1)
            if np.any(exp_ok):
                ei = np.nonzero(exp_ok)[0]
                ex = last_x[idx[ei]] - DX[fd]
                ey = last_y[idx[ei]] - DY[fd]
                ez = last_z[idx[ei]] - DZ[fd]
                inb = (ex * ex + ey * ey + ez * ez) <= 2
                if np.any(inb):
                    e2 = ei[inb]
                    ex2, ey2, ez2 = ex[inb], ey[inb], ez[inb]
                    rx = np.zeros_like(ex2)
                    ry = np.zeros_like(ey2)
                    rz = np.zeros_like(ez2)
                    for ax, val in ((0, ex2), (1, ey2), (2, ez2)):
                        dp = rmap[2 * ax]
                        rx = rx + val * DX[dp]
                        ry = ry + val * DY[dp]
                        rz = rz + val * DZ[dp]
                    bits = xyz_to_bit[rx + 2, ry + 2, rz + 2]
                    nmask[e2] |= 1 << bits.astype(np.int32)

            # New backward steps rotated by ROT_X[fd].
            nd = np.empty((nb, K), dtype=np.uint8)
            nd[:, 0] = rmap[1]
            if K > 1:
                nd[:, 1:] = rmap[d[idx, :K - 1]]

            # Compute slack truncation: by triangle inequality slack(k) = (L-1-k) - ||v_k||_1
            # is non-increasing in k, so the kept vertices form a contiguous prefix of length new_m.
            nvx = np.full(nb, -1, dtype=np.int8)
            nvy = np.zeros(nb, dtype=np.int8)
            nvz = np.zeros(nb, dtype=np.int8)
            new_m = np.ones(nb, dtype=np.int8)
            alive = np.ones(nb, dtype=np.bool_)
            for k in range(K):
                dk = nd[:, k]
                alive &= k < old_m
                nvx = np.where(alive, nvx + DX[dk], nvx)
                nvy = np.where(alive, nvy + DY[dk], nvy)
                nvz = np.where(alive, nvz + DZ[dk], nvz)
                alive &= (np.abs(nvx) + np.abs(nvy) + np.abs(nvz)) <= (L - 2 - k)
                new_m += alive.astype(np.int8)

            # Exact first-appearance D_4 canonization on the prefix d_1..d_{new_m-1}.
            swap = np.zeros(nb, dtype=np.bool_)
            fy = np.zeros(nb, dtype=np.bool_)
            fz = np.zeros(nb, dtype=np.bool_)
            phase = np.zeros(nb, dtype=np.uint8)
            code = new_m.astype(np.int64)
            for k in range(K):
                active = (k + 1) < new_m
                dk = nd[:, k]
                dk = np.where(swap, SWAP_MAP[dk], dk)
                dk = np.where(fy, FY_MAP[dk], dk)
                dk = np.where(fz, FZ_MAP[dk], dk)
                p0 = active & (phase == 0) & (dk >= 2)
                if np.any(p0):
                    swap |= p0 & (dk >= 4)
                    fy |= p0 & ((dk & 1) == 1)
                    dk = np.where(p0, 2, dk)
                    phase = np.where(p0, 1, phase)
                p1 = active & (phase == 1) & (dk >= 4)
                if np.any(p1):
                    fz |= p1 & (dk == 5)
                    dk = np.where(p1, 4, dk)
                    phase = np.where(p1, 2, phase)
                code |= np.where(active, dk.astype(np.int64) << shifts[k], 0)

            # Apply the same D_4 transform to nmask.
            if np.any(swap):
                sidx = np.nonzero(swap)[0]
                nmask[sidx] = swap_lut[nmask[sidx]]
            if np.any(fy):
                fidx = np.nonzero(fy)[0]
                nmask[fidx] = fy_lut[nmask[fidx]]
            if np.any(fz):
                fidx = np.nonzero(fz)[0]
                nmask[fidx] = fz_lut[nmask[fidx]]

            # Minimize nmask over the residual D_4 stabilizer of the prefix (if any).
            p1r = np.nonzero(phase == 1)[0]
            if p1r.size:
                nm = nmask[p1r]
                nmask[p1r] = np.minimum(nm, fz_lut[nm])
            p0r = np.nonzero(phase == 0)[0]
            if p0r.size:
                nm = nmask[p0r]
                best = nm
                for sw in (False, True):
                    m1 = swap_lut[nm] if sw else nm
                    for f1 in (False, True):
                        m2 = fy_lut[m1] if f1 else m1
                        for f2 in (False, True):
                            m3 = fz_lut[m2] if f2 else m2
                            best = np.minimum(best, m3)
                nmask[p0r] = best

            code |= nmask.astype(np.int64) << mask_shift
            out_codes[idx, fi] = code
        return out_codes

    # BFS over all reachable canonical states starting from state code 1 (m=1, mask=0).
    all_codes = np.array([1], dtype=np.int64)
    frontier = np.array([1], dtype=np.int64)
    bfs_list = [frontier]
    edge_list = []
    chunk = 65536
    while frontier.size > 0:
        new_parts = []
        for s in range(0, frontier.size, chunk):
            out = expand_batch(frontier[s:s + chunk])
            edge_list.append(out)
            valid = out[out >= 0]
            if valid.size:
                new_parts.append(np.unique(valid))
        if not new_parts:
            break
        cand = np.unique(np.concatenate(new_parts))
        pos = np.searchsorted(all_codes, cand)
        in_all = (pos < all_codes.size) & (all_codes[np.minimum(pos, all_codes.size - 1)] == cand)
        frontier = cand[~in_all]
        if frontier.size:
            all_codes = np.sort(np.concatenate([all_codes, frontier]))
            bfs_list.append(frontier)

    n_states = int(all_codes.size)
    assert int(all_codes[0]) == 1

    # Remap transitions to sorted state indices [0..n_states-1].
    bfs_codes = np.concatenate(bfs_list)
    del bfs_list
    edges_raw = np.concatenate(edge_list, axis=0)
    del edge_list
    src_to_sorted = np.searchsorted(all_codes, bfs_codes)
    del bfs_codes
    trans = np.full((n_states, 5), -1, dtype=np.int32)
    valid = edges_raw >= 0
    dst_sorted = np.full(edges_raw.shape, -1, dtype=np.int32)
    dst_sorted[valid] = np.searchsorted(all_codes, edges_raw[valid]).astype(np.int32)
    del edges_raw, valid, all_codes
    trans[src_to_sorted] = dst_sorted
    del dst_sorted, src_to_sorted

    has = trans >= 0
    safe_t = np.where(has, trans, 0)
    del trans

    # Sanity check: exact SAW counts c_1..c_4 = [6, 30, 150, 726].
    dp = np.zeros(n_states, dtype=np.int64)
    dp[0] = 6
    counts = [6]
    for _ in range(3):
        ndp = np.zeros(n_states, dtype=np.int64)
        for fi in range(5):
            mf = has[:, fi]
            np.add.at(ndp, safe_t[mf, fi], dp[mf])
        dp = ndp
        counts.append(int(np.sum(dp)))
    assert counts == [6, 30, 150, 726], f"unexpected c_1..c_4: {counts}"

    # Float64 power iteration (untrusted hint to construct candidate vector V).
    v = np.ones(n_states, dtype=np.float64)
    for _ in range(300):
        nv = np.zeros(n_states, dtype=np.float64)
        for fi in range(5):
            mf = has[:, fi]
            nv[mf] += v[safe_t[mf, fi]]
        pos = v > 0
        r = nv[pos] / v[pos]
        lo, hi = float(np.min(r)), float(np.max(r))
        s = float(np.sum(nv))
        assert s > 0.0 and np.isfinite(s)
        v = nv * (n_states / s)
        if hi - lo < 1e-9:
            break

    # Exact overflow-guarded int64 certification:
    #   BOUND_NUM * V[u] >= BOUND_DEN * sum_{d: trans[u,d] >= 0} V[trans[u,d]]
    # with V[u] >= 1 for all u.
    V = np.maximum(1, np.rint(v * SCALE).astype(np.int64))
    assert bool(np.all(V >= 1))
    max_v = int(np.max(V))
    assert max_v * 5 * BOUND_DEN < (1 << 62), "int64 overflow risk in lhs"
    assert max_v * BOUND_NUM < (1 << 62), "int64 overflow risk in rhs"

    lhs = np.zeros(n_states, dtype=np.int64)
    for fi in range(5):
        mf = has[:, fi]
        lhs[mf] += V[safe_t[mf, fi]]
    assert bool(np.all(lhs >= 0))
    rhs = BOUND_NUM * V
    scaled_lhs = BOUND_DEN * lhs
    assert bool(np.all(rhs >= scaled_lhs)), (
        f"certificate failed: min_slack={int(np.min(rhs - scaled_lhs))}"
    )

    return ["3", BOUND_STR]


def main():
    try:
        interval = certify()
    except Exception:
        interval = FALLBACK
    print(json.dumps({"interval": interval}))


if __name__ == "__main__":
    main()
