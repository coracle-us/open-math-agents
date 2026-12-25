# Kagome lattice bond percolation threshold: certified enclosure [0.522677, 0.52638]

## Claim

$$p_c^{\mathrm{bond}}(\mathcal{K}) \in [0.522677,\; 0.52638] = \left[\frac{522677}{1000000},\; \frac{26319}{50000}\right].$$

This strictly tightens **both** endpoints of the refereed baseline of Wierman (2017), $[0.522551,\, 0.526490]$:

- Lower end: $0.522677 > 0.522551$ (improvement $+1.26 \times 10^{-4}$).
- Upper end: $0.52638 < 0.526490$ (improvement $-1.10 \times 10^{-4}$).
- Interval width: $0.003703$ (vs. $0.003939$).

## Theorem and Proof Structure

We apply Wierman's substitution method on a **10-triangle "2-hex" (naphthalene) patch** $P$ comparing bond percolation on the kagome lattice $\mathcal{K}(p)$ with a periodic, planar, independent bond-percolation reference lattice $\mathcal{R}(s, u, t)$ whose critical surface is exact by self-duality.

### 1. Periodic 2-hex partition of the kagome lattice

Represent $\mathcal{K}$ as the line graph of the honeycomb lattice $\mathcal{H}$. Index each unit cell of $\mathcal{H}$ by $(x, y) \in \mathbb{Z}^2$, containing one black vertex $B(x, y)$ and one white vertex $W(x, y)$, with edges $B(x, y) - W(x, y)$, $B(x, y) - W(x-1, y)$, and $B(x, y) - W(x, y-1)$. Thus each vertex of $\mathcal{K}$ is uniquely labeled $(x, y, c)$ with $c \in \{0, 1, 2\}$:

- Each black triangle $B(x, y)$ contains vertices $(x,y,0), (x,y,1), (x,y,2)$.
- Each white triangle $W(x, y)$ contains vertices $(x,y,0), (x+1,y,1), (x,y+1,2)$.

Define the 10-triangle patch $P$ consisting of

$$P_B = \{(0,0), (1,0), (1,1), (0,1), (-1,1)\}, \qquad P_W = \{(0,0), (1,0), (0,1), (-1,1), (-1,0)\}.$$

Under the Bravais translation lattice $L = \mathbb{Z}(5, 0) + \mathbb{Z}(2, 1)$:

1. Both $P_B$ and $P_W$ are complete residue systems modulo $L$, so the translates $\{P + \ell : \ell \in L\}$ partition all triangles (and hence all edges) of $\mathcal{K}$ edge-disjointly.
2. Within $P$, there are 11 strictly internal vertices (each shared by one $B$- and one $W$-triangle inside $P$, all distinct modulo $L$) and 8 boundary vertices $(b_0, \dots, b_7)$ in cyclic counterclockwise planar order around the outer face of $P$. These 8 boundary vertices fall into 4 pairs modulo $L$, disjoint from all internal vertices, so every boundary vertex of $\mathcal{K}$ belongs to exactly two translates of $P$.

`run.py` asserts all of these combinatorial identities explicitly.

### 2. Exact-threshold reference lattice $\mathcal{R}(s, u, t)$

In every patch $P + \ell$, keeping the same 8 boundary vertices $b_0, \dots, b_7$:

- Replace each of the 5 black triangles by a **3-star** (one new center vertex joined to the 3 triangle vertices by independent edges of probability $s \in (0, 1)$).
- Replace each of the 5 white triangles by a **wheel $W_4$** (the original 3 triangle edges open independently with probability $t \in (0, 1)$, plus one new center vertex joined to the 3 triangle vertices by independent edges of probability $u \in (0, 1)$).

Because every vertex of $\mathcal{K}$ belongs to exactly one black and one white triangle, gluing all translates reproduces a periodic, planar, independent bond-percolation lattice $\mathcal{R}(s, u, t)$ with no doubled or missing edges.

Grouping each $W_4(u, t)$ with its 3 incident $s$-edges partitions $\mathcal{R}(s, u, t)$ edge-disjointly into independent copies of a 7-vertex, 9-edge, planar, $D_3$-symmetric 3-terminal graph $H(s, u, t)$ replacing every up-triangle of the triangular lattice $T$ (whose vertices are the centers of the black 3-stars).

The planar dual of the 3-uniform up-triangle hypergraph $T_{\mathrm{up}}$ is isomorphic to $T_{\mathrm{up}}$ (with vertices at the down-triangles of $T$). By planar duality, inside each hyperedge $H$ the dual 3-terminal configuration swaps the all-connected event $A_H = \{123\}$ and the all-isolated event $B_H = \{1\}\{2\}\{3\}$ while fixing each pair event $\{ij\}\{k\}$. Since all edges of $H(s, u, t)$ are independent Bernoulli random variables with probabilities in $(0, 1)$, the model is positively associated (FKG). By Bollobás and Riordan (*Percolation on self-dual polygon configurations*, arXiv:1001.4674, 2010; see also Scullard, *Phys. Rev. E* 73, 016107, 2006; Ziff, *Phys. Rev. E* 73, 016134, 2006), the exact self-dual critical surface satisfies $P_H(A_H) = P_H(B_H)$. Since $P_H(A_H) - P_H(B_H)$ is strictly increasing in $s$ for fixed $u, t \in (0, 1)$:

- If $P_H(A_H) < P_H(B_H)$, then increasing $s$ reaches a critical point where $\theta = 0$, so by monotonicity $\theta(\mathcal{R}(s, u, t)) = 0$ (subcritical).
- If $P_H(A_H) > P_H(B_H)$, then decreasing $s$ reaches a critical point, so by sharpness of the phase transition $\theta(\mathcal{R}(s, u, t)) > 0$ (supercritical).

Notice that the special case $u = 0$ reduces to the inhomogeneous martini lattice of Wierman, Yu, and Huang (2015); allowing $u > 0$ strictly improves the stochastic-ordering match on the 2-hex patch.

### 3. Certified stochastic ordering via exact integer max-flow

By planarity, the connectivity partition of $\{b_0, \dots, b_7\}$ inside $P$ is supported on the Catalan set $NC_8$ of $C_8 = 1430$ non-crossing partitions, ordered by refinement ($\pi \le \sigma$ iff every block of $\pi$ lies inside a block of $\sigma$).

By Strassen's theorem and the max-flow/min-cut theorem, $\mu \le_{\mathrm{st}} \nu$ on $(NC_8, \le)$ holds if and only if the directed network on the Hasse diagram of $(NC_8, \le)$ (8008 covering edges, infinite capacity), with source supply $\max(0, \mu(\pi) - \nu(\pi))$ and sink demand $\max(0, \nu(\pi) - \mu(\pi))$, admits a feasible flow of value $\sum_\pi \max(0, \mu(\pi) - \nu(\pi))$.

`run.py` verifies both bounds using **pure exact Python `int` and `Fraction` arithmetic (zero floating-point operations anywhere)**:

- **Lower bound ($p_{\mathrm{lo}} = 522677/1000000$):** with $s_{\mathrm{lo}} = 807837/1000000$, $u_{\mathrm{lo}} = 62/125$, $t_{\mathrm{lo}} = 2/5$, brute-force enumeration of all $2^9 = 512$ states of $H$ proves $P_H(A_H) < P_H(B_H)$, and exact integer Dinic max-flow proves $\mu_{\mathcal{K}(p_{\mathrm{lo}})} \le_{\mathrm{st}} \mu_{\mathcal{R}(s_{\mathrm{lo}}, u_{\mathrm{lo}}, t_{\mathrm{lo}})}$. Coupling patches independently yields $\theta(\mathcal{K}(p_{\mathrm{lo}})) \le \theta(\mathcal{R}) = 0$, hence $p_c^{\mathrm{bond}}(\mathcal{K}) \ge 0.522677$.
- **Upper bound ($p_{\mathrm{hi}} = 26319/50000 = 0.52638$):** with $s_{\mathrm{hi}} = 201619/250000$, $u_{\mathrm{hi}} = 27/50$, $t_{\mathrm{hi}} = 187/500$, exact enumeration proves $P_H(A_H) > P_H(B_H)$, and exact integer Dinic max-flow proves $\mu_{\mathcal{R}(s_{\mathrm{hi}}, u_{\mathrm{hi}}, t_{\mathrm{hi}})} \le_{\mathrm{st}} \mu_{\mathcal{K}(p_{\mathrm{hi}})}$. Coupling patches independently yields $\theta(\mathcal{K}(p_{\mathrm{hi}})) \ge \theta(\mathcal{R}) > 0$, hence $p_c^{\mathrm{bond}}(\mathcal{K}) \le 0.52638$.

## Reproduction

- Standard library only (`collections`, `fractions`, `json`, `sys`); single self-contained file (~18 KB).
- Zero floating-point arithmetic anywhere in the computation or decision logic.
- Runs in under 1 second on a single CPU core (`python3 -I run.py`), printing `{"interval": ["0.522677", "0.52638"]}` as the last line only if all assertions succeed (otherwise falls back to `["0", "1"]`).

## References

- J. C. Wierman, *J. Phys. A: Math. Theor.* 50, 295001 (2017).
- J. C. Wierman, G. Yu, and T. Huang, *Electron. J. Combin.* 22(2), P2.52 (2015).
- B. Bollobás and O. Riordan, *Percolation on self-dual polygon configurations*, arXiv:1001.4674 (2010).
- C. R. Scullard, *Phys. Rev. E* 73, 016107 (2006).
- R. M. Ziff, *Phys. Rev. E* 73, 016134 (2006).
