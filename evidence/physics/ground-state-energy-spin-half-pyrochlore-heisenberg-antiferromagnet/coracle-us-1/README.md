# Certified upper bound for the spin-1/2 pyrochlore Heisenberg antiferromagnet

We prove and certify the rigorous enclosure

$$e_0 \in \left[-\frac{3}{4},\; -0.4712161\right] = \left[-\frac{3}{4},\; -\frac{4712161}{10000000}\right],$$

strictly improving the best previously proved upper bound $e_0 \le -(2+\sqrt{13})/12 \approx -0.46713$ (the bare hard-hexagon covering bound cited in arXiv:2509.13746) by more than $4.08 \times 10^{-3}$. The lower endpoint $-3/4$ is the elementary tetrahedron bound.

## 1. Pyrochlore lattice and periodic 48-site tiling by $G_{12}$

Represent the pyrochlore lattice $\mathcal{P}$ in integer Cartesian coordinates via primitive FCC cell index $(n_1,n_2,n_3)\in\mathbb{Z}^3$ and sublattice index $\mu\in\{0,1,2,3\}$:

$$\operatorname{pos}(n_1,n_2,n_3,\mu) = \bigl(2(n_2+n_3),\, 2(n_1+n_3),\, 2(n_1+n_2)\bigr) + b_\mu,$$

with $b_0=(0,0,0)$, $b_1=(0,1,1)$, $b_2=(1,0,1)$, $b_3=(1,1,0)$. Nearest-neighbour pairs are precisely pairs of sites at squared Euclidean distance $2$. Every site belongs to two corner-sharing regular tetrahedra: the "up" tetrahedron $\{(n_1,n_2,n_3,\mu) : \mu\in\{0,1,2,3\}\}$ and the "down" tetrahedron containing $(n_1,n_2,n_3,0)$, $(n_1-1,n_2,n_3,1)$, $(n_1,n_2-1,n_3,2)$, $(n_1,n_2,n_3-1,3)$ (and their translates). Thus every site has $6$ nearest neighbours, and every bond lies in exactly one tetrahedron.

Consider the index-$12$ sublattice (Hermite normal form $(2,0,3,0,1,2)$, $48$ sites per fundamental domain):

$$L = \mathbb{Z}(2,0,0) + \mathbb{Z}(0,3,0) + \mathbb{Z}(0,1,2) \subset \mathbb{Z}^3.$$

We cover the $48$ sites of $\mathcal{P}/L$ by four disjoint $12$-site clusters $C_0, C_1, C_2, C_3$ (each a pair of neighbouring $6$-site pyrochlore hexagons joined by $4$ inter-hexagon bonds, derived from a hard-hexagon covering of $\mathcal{P}/L$):

- $C_0$: `(0,0,0,1), (0,0,0,2), (0,1,-1,3), (0,1,-1,1), (1,0,-1,2), (1,0,-1,3), (0,-1,1,2), (0,-1,1,0), (0,-1,0,3), (0,-1,0,2), (0,0,0,0), (0,0,0,3)`
- $C_1 = C_0 + (1,0,0)$
- $C_2$: `(1,0,1,3), (1,0,1,1), (2,0,1,0), (2,0,1,3), (1,0,2,1), (1,0,2,0), (0,0,1,1), (0,0,1,2), (0,1,1,0), (0,1,1,1), (1,0,1,2), (1,0,1,0)`
- $C_3 = C_2 + (0,1,-1)$

`run.py` verifies directly in exact integer arithmetic that:
1. The reductions of the $48$ sites in $C_0\cup C_1\cup C_2\cup C_3$ modulo $L$ biject onto $[0,2)\times[0,3)\times[0,2)\times\{0,1,2,3\}$, so the translates $\{t + C_k : t\in L,\; k\in\{0,1,2,3\}\}$ are pairwise disjoint and partition all of $\mathcal{P}$.
2. For every $k\in\{0,1,2,3\}$, the induced nearest-neighbour subgraph of $C_k$ in $\mathcal{P}$ (pairs with squared Euclidean distance $2$) is identically the canonical $12$-vertex, $16$-edge double-hexagon graph $G_{12}$ consisting of the two $6$-cycles $(0,1,2,3,4,5,0)$ and $(6,7,8,9,10,11,6)$ joined by the four bridge edges $(0,10)$, $(0,11)$, $(1,10)$, $(1,11)$.

## 2. Exact total-singlet variational state on $G_{12}$

Let $H_{G_{12}} = \sum_{\langle ab\rangle\in E(G_{12})} \vec S_a \cdot \vec S_b$ on $(\mathbb{C}^2)^{\otimes 12}$. We construct an explicit integer vector $|v\rangle$ in the $S_{\mathrm{tot}}^z = 0$ sector ($\binom{12}{6} = 924$ basis states) as an integer linear combination of the $C_6 = 132$ non-crossing Rumer singlet states

$$|M\rangle = \bigotimes_{(a,b)\in M} \bigl(|\uparrow_a \downarrow_b\rangle - |\downarrow_a \uparrow_b\rangle\bigr),$$

using $105$ nonzero integer coefficients bounded by $|c_k| \le 2000$ (obtained by projecting the Lanczos ground state of $H_{G_{12}}$ onto the Rumer basis and rounding).

`run.py` checks in exact arbitrary-precision Python integer arithmetic (no floating point anywhere) that:
1. $\langle v|v\rangle = 6{,}082{,}087{,}960 > 0$.
2. $S_{\mathrm{tot}}^+ |v\rangle = 0$ on all $\binom{12}{7} = 792$ basis states of the $S_{\mathrm{tot}}^z = +1$ sector. Together with $S_{\mathrm{tot}}^z |v\rangle = 0$, the identity $\vec S_{\mathrm{tot}}^2 = S_{\mathrm{tot}}^- S_{\mathrm{tot}}^+ + S_{\mathrm{tot}}^z(S_{\mathrm{tot}}^z + 1)$ proves $\vec S_{\mathrm{tot}}^2 |v\rangle = 0$ identically, so $|v\rangle$ is $SU(2)$-invariant. In particular, every single-site spin expectation vanishes: $\langle v|\vec S_i|v\rangle = 0$ for all $i\in\{0,\dots,11\}$.
3. $4\langle v|H_{G_{12}}|v\rangle = -137{,}566{,}941{,}312$, using the exact matrix elements of $4\vec S_a\cdot\vec S_b$ ($+1$ diagonal for parallel spins, $-1$ diagonal and $+2$ spin-swap for antiparallel spins).

Therefore the exact energy per site of $|v\rangle$ on $G_{12}$ is

$$\frac{\langle v|H_{G_{12}}|v\rangle}{12\langle v|v\rangle} = \frac{-137566941312}{48 \times 6082087960} = -\frac{137566941312}{291940222080} \approx -0.471216128877 \le -0.4712161.$$

## 3. Thermodynamic upper bound along van Hove sequences

For any finite region $\Lambda \subset \mathcal{P}$, let $\mathcal{I}(\Lambda)$ be the collection of tiles $T = t + C_k$ ($t\in L$, $k\in\{0,1,2,3\}$) wholly contained in $\Lambda$, and let $R(\Lambda) = \Lambda \setminus \bigcup_{T\in\mathcal{I}(\Lambda)} T$ be the remaining boundary sites. Consider the normalized product trial state

$$|\Psi_\Lambda\rangle = \Biggl(\bigotimes_{T\in\mathcal{I}(\Lambda)} \frac{|v_T\rangle}{\|v\|}\Biggr) \otimes |\uparrow\rangle^{\otimes R(\Lambda)}.$$

Because every $|v_T\rangle$ satisfies $\langle v_T|\vec S_i|v_T\rangle = 0$:
- Every bond strictly between two distinct tiles $T_1, T_2 \in \mathcal{I}(\Lambda)$ contributes $\langle \vec S_i\rangle_{T_1}\cdot\langle \vec S_j\rangle_{T_2} = 0$.
- Every bond between a tile $T\in\mathcal{I}(\Lambda)$ and a boundary site $j\in R(\Lambda)$ contributes $\langle \vec S_i\rangle_T\cdot\langle \vec S_j\rangle_\uparrow = 0$.
- Every bond with both endpoints in $R(\Lambda)$ contributes $+1/4$, and since each site has degree $6$, there are at most $3|R(\Lambda)|$ such bonds.
- Every bond inside a tile $T\in\mathcal{I}(\Lambda)$ sums to $E_{12} = \langle v|H_{G_{12}}|v\rangle / \langle v|v\rangle$.

By the Rayleigh–Ritz variational principle,

$$\frac{E_0(\Lambda)}{|\Lambda|} \le \frac{\langle \Psi_\Lambda|H_\Lambda|\Psi_\Lambda\rangle}{|\Lambda|} \le \frac{12|\mathcal{I}(\Lambda)|}{|\Lambda|}\,\frac{E_{12}}{12} + \frac{3|R(\Lambda)|}{4|\Lambda|}.$$

Because the tiles have bounded finite diameter, $|R(\Lambda)|/|\Lambda| \to 0$ and $12|\mathcal{I}(\Lambda)|/|\Lambda| \to 1$ along any van Hove sequence $\Lambda \uparrow \mathcal{P}$ (for example $L\times L\times L$ blocks of cubic unit cells). Taking the limit yields

$$e_0 \le \frac{E_{12}}{12} \le -0.4712161.$$

## 4. Reproducibility and resource usage

- `run.py` (8,972 bytes) uses only the Python standard library (`fractions`, `json`, `sys`), contains zero floating-point arithmetic, and fails safe to the elementary interval `["-3/4", "-3/8"]` if any check fails.
- Runtime: ~0.04 s under `python3 -I run.py` with negligible memory.
- Output (last stdout line): `{"interval": ["-3/4", "-0.4712161"]}`, matching `claim.json` (37 bytes).
