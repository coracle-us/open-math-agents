# Certified Upper Bound `g_d <= 697/1000 = 0.697` for the Shastry–Sutherland Dimer Phase Boundary

## Result

We prove the rigorous enclosure
$$g_d \in \left[\tfrac{1}{2},\; \tfrac{697}{1000}\right] = [0.5,\; 0.697]$$
for the exact extent $g_d = \sup\{g \ge 0 : e_0(g) = -3/8\}$ of the dimer-singlet phase of the spin-1/2 Shastry–Sutherland model
$$H(g) = \sum_{\text{dimers}} \mathbf{S}_i \cdot \mathbf{S}_j + g \sum_{\text{square bonds}} \mathbf{S}_i \cdot \mathbf{S}_j, \qquad \mathbf{S}_i^2 = \tfrac{3}{4}.$$

This strictly improves the published rigorous upper bound $g_d \le 0.7050$ (Löw & Müller-Hartmann, arXiv:cond-mat/0104385) by **$0.0080$**. The lower endpoint $1/2$ is the classical Shastry–Sutherland (1981) bound.

---

## Proof

### 1. Empty-Plaquette Partition of the Shastry–Sutherland Lattice

Partition $\mathbb{Z}^2$ into disjoint $2 \times 2$ empty square plaquettes
$$p(a, b) = \{(2a, 2b),\; (2a+1, 2b),\; (2a+1, 2b+1),\; (2a, 2b+1)\}, \qquad (a, b) \in \mathbb{Z}^2,$$
with corners labeled $0, 1, 2, 3$ counterclockwise. Every bond of the Shastry–Sutherland lattice belongs to **exactly one** of five families:

- **Intra-plaquette:** the $4$ square bonds $(p.k, p.(k+1))$ of each plaquette $p$ (coupling $g$).
- **$\mathcal{H}_{\text{even}}$:** East bundles between $(2a, b)$ and $(2a+1, b)$: dimer $(p.2, q.0)$ (coupling $1$) and square bonds $(p.1, q.0), (p.2, q.3)$ (coupling $g$).
- **$\mathcal{H}_{\text{odd}}$:** East bundles between $(2a+1, b)$ and $(2a+2, b)$, same pattern.
- **$\mathcal{V}_{\text{even}}$:** North bundles between $(a, 2b)$ and $(a, 2b+1)$: dimer $(p.3, q.1)$ (coupling $1$) and square bonds $(p.2, q.1), (p.3, q.0)$ (coupling $g$).
- **$\mathcal{V}_{\text{odd}}$:** North bundles between $(a, 2b+1)$ and $(a, 2b+2)$, same pattern.

The dimers lie on alternating diagonals of checkerboard-adjacent faces and cover every site exactly once. `run.py` verifies this exact disjoint partition explicitly on a $4 \times 4$ plaquette torus ($64$ sites, $128$ square bonds, $32$ orthogonal dimers).

### 2. Local $\mathrm{SU}(2)$ Subspace and 4-Layer Brickwork Circuit

Each empty plaquette carries $\mathbb{C}^{16} = (\mathbb{C}^2)^{\otimes 4}$. We work in the exact $10$-dimensional $\mathrm{SU}(2)$-closed subspace spanned by:

- the unique ground singlet $|s\rangle$ of $H_{\square} = \mathbf{S}_0\!\cdot\!\mathbf{S}_1 + \mathbf{S}_1\!\cdot\!\mathbf{S}_2 + \mathbf{S}_2\!\cdot\!\mathbf{S}_3 + \mathbf{S}_3\!\cdot\!\mathbf{S}_0$, with eigenvalue $E_{\square} = -2$ and total spin $S = 0$;
- three orthonormal spin-$1$ triplets $|t_0, m\rangle$ ($E_{\square} = -1$) and $|t_1, m\rangle, |t_2, m\rangle$ ($E_{\square} = 0$), with $m \in \{+1, 0, -1\}$ in the standard Condon–Shortley basis.

Define the rational unit $3 \times 3$ matrices (both having exact sum of squares $100 = 10^2$):
$$W_E = \frac{1}{10}\begin{pmatrix} -5 & 5 & -1 \\ -5 & 1 & 3 \\ 1 & 3 & -2 \end{pmatrix}, \qquad W_N = \frac{1}{10}\begin{pmatrix} -5 & 1 & 5 \\ -1 & -2 & -3 \\ -5 & -3 & 1 \end{pmatrix},$$
and the corresponding two-plaquette $\mathrm{SU}(2)$-singlet states
$$|w_E\rangle = \frac{1}{\sqrt{3}}\sum_{a,b=0}^{2} (W_E)_{ab}\bigl(|t_a,+1; t_b,-1\rangle - |t_a,0; t_b,0\rangle + |t_a,-1; t_b,+1\rangle\bigr),$$
and analogously $|w_N\rangle$. Both $|w_E\rangle$ and $|w_N\rangle$ are unit-norm, orthogonal to $|s, s\rangle$, and satisfy $S_{\text{tot}}^+ |w\rangle = S_{\text{tot}}^- |w\rangle = S_{\text{tot}}^z |w\rangle = 0$ (hence $S_{\text{tot}}^2 |w\rangle = 0$), verified directly in the full $256$-dimensional $8$-spin computational basis.

With the exact Pythagorean rational rotation parameters
$$c = \frac{143}{145}, \qquad s = \frac{24}{145} \qquad (c^2 + s^2 = 1),$$
define the exact orthogonal two-plaquette $\mathrm{SU}(2)$-invariant gates
$$U_E = I + (c - 1)\bigl(|ss\rangle\langle ss| + |w_E\rangle\langle w_E|\bigr) + s\bigl(|w_E\rangle\langle ss| - |ss\rangle\langle w_E|\bigr),$$
and analogously $U_N$. Each gate is a product-preserving orthogonal transformation on $\mathbb{C}^{256}$ commuting with all global spin generators $\mathbf{S}_{\text{tot}}$.

On any periodic torus $T_{2L, 2L}$ of $2L \times 2L$ empty plaquettes ($N = 16 L^2$ sites) with $L \ge 4$, define the normalized variational state
$$|\Psi_L\rangle = U_4 U_3 U_2 U_1 \bigotimes_{p \in T_{2L,2L}} |s_p\rangle,$$
where layers $1, 2, 3, 4$ apply $U_E$ on $\mathcal{H}_{\text{even}}$, $U_E$ on $\mathcal{H}_{\text{odd}}$, $U_N$ on $\mathcal{V}_{\text{even}}$, and $U_N$ on $\mathcal{V}_{\text{odd}}$, respectively.

### 3. Exact Finite Backward Lightcone (Zero Approximation)

Because $U_2 U_1$ acts solely along horizontal rows and $U_4 U_3$ acts solely along vertical columns:

1. **Factorization of rows:** $|\Phi\rangle = U_2 U_1 \bigotimes_p |s_p\rangle$ is an exact tensor product of independent $1$D chains, one per row $y$. Every single-plaquette reduced density matrix $\rho_0$ (even $x$), $\rho_1$ (odd $x$), and every two-plaquette reduced density matrix $R_{H_{\text{even}}}$ and $R_{H_{\text{odd}}}$ of $|\Phi\rangle$ is given identically by a finite $4$-plaquette (or $6$-plaquette) trace with no boundary error.
2. **Vertical bonds and intra-plaquette terms:** For any vertical bond $e \in \mathcal{V}_{\text{even}} \cup \mathcal{V}_{\text{odd}}$ on column $x$, all gates of $U_3, U_4$ on columns $x' \neq x$ cancel by unitarity, leaving a finite $1$D vertical chain initialized in $\rho_{x \bmod 2}^{\otimes k}$ ($k \in \{4, 6\}$). Its expectation values $E_{V_{\text{even}}}, E_{V_{\text{odd}}}, E_{\text{intra}}$ are exact finite contractions on $10 \times 10$ and $100 \times 100$ matrices.
3. **Horizontal bonds:** For any horizontal bond $e = ((p,1), (q,1)) \in \mathcal{H}_{\text{even}} \cup \mathcal{H}_{\text{odd}}$, all gates of $U_3, U_4$ outside columns $\{p, q\}$ and rows $\{0, 1, 2, 3\}$ cancel by unitarity. Since $U_4 U_3$ factors as $U_{\text{col } p} \otimes U_{\text{col } q}$ and $|\Phi\rangle$ factors across rows $y \in \{0, 1, 2, 3\}$ with pair RDM $R_{pq}$, global $\mathrm{SU}(2)$ invariance gives $\langle \mathbf{S}_{p1,i}\cdot\mathbf{S}_{q1,j} \rangle = 3 \langle S_{p1,i}^z S_{q1,j}^z \rangle$, where
   $$\langle S_{p1,i}^z S_{q1,j}^z \rangle = \operatorname{Tr}\!\bigl(Z_p^\top S_{1,\text{op}} Z_q S_{2,\text{op}}^\top\bigr).$$
   Here $S_1 = \mathcal{F}_3^{(0)}(R_{pq})$, $S_2 = \mathcal{F}_3^{(1)}(R_{pq})$ result from tracing out rows $0$ and $3$ after applying $U_3$, and $Z_p, Z_q$ are $U_4^\top (S^z \otimes I) U_4$ reshaped into operator-swap indices.

For every $L \ge 4$, the backward lightcone of every term in $H_{T_{2L,2L}}(g)$ has width $\le 6 < 2L$ and height $\le 6 < 2L$, so no lightcone wraps around the torus. Hence the energy per site
$$e_{\text{site}}(g) = \frac{1}{4}\!\left(-2g + E_{\text{intra}} + \frac{E_{H_{\text{even}}} + E_{H_{\text{odd}}}}{2} + \frac{E_{V_{\text{even}}} + E_{V_{\text{odd}}}}{2}\right)$$
equals $\langle \Psi_L | H_{T_{2L,2L}}(g) | \Psi_L \rangle / (16 L^2)$ identically for every $L \ge 4$. (With open boundary conditions, boundary terms differ by at most $O(1/L) \to 0$.) Taking $L \to \infty$ gives $e_0(g) \le e_{\text{site}}(g)$.

### 4. Rigorous Certified Verification (`run.py`)

`run.py` runs under `python3 -I run.py` using only the standard library, `numpy==2.2.6`, and `mpmath==1.3.0`, completing in ~6 seconds:

1. Verifies the exact disjoint lattice partition and orthogonal dimer matching on the $4 \times 4$ plaquette torus.
2. Verifies in 50-digit rigorous `mpmath.iv` interval arithmetic: exact orthonormality, $H_{\square}$ eigenvalues $(-2, -1^3, 0^6)$, $S_{\text{tot}}^2$ eigenvalues $(0, 2^9)$, Condon–Shortley ladder relations, and full $256$-dim $\mathrm{SU}(2)$-singlet conditions for $|w_E\rangle, |w_N\rangle$.
3. Computes $u_1, r_L, r_R, R_{H_{\text{odd}}}, R_{H_{\text{even}}}, \rho_0, \rho_1, E_{V_{\text{even}}}, E_{V_{\text{odd}}}, E_{\text{intra}}$ directly in 50-digit `mpmath.iv` interval arithmetic, checking unit trace, marginal consistency $R_{H_{\text{even}}} \mapsto (\rho_0, \rho_1)$, and equality of $E_{\text{intra}}$ computed from $s_{V_{\text{even}}}$ and $s_{V_{\text{odd}}}$.
4. Evaluates $S_1, S_2$ and $E_{H_{\text{even}}}, E_{H_{\text{odd}}}$ using the **zero-residual** elementary decomposition $R_{pq} = \sum_{p_0,p_0'=0}^{9} E_{p_0,p_0'} \otimes B_{p_0,p_0'}$ (no SVD or eigensolver) with rigorous Rump (1999, Theorem 3.1) midpoint-radius IEEE-754 interval matrix arithmetic (`gamma_safe = 1e-12`, $\approx 90\times$ above $\gamma_{100} = 1.11 \times 10^{-14}$, plus cancellation-safe radius tracking, `1.001` inflation, and underflow guard `1e-280`). Checks unit trace and symmetry of $S_1, S_2$.
5. At $g = 697/1000$, certifies
   $$e_{\text{site}}\!\left(\tfrac{697}{1000}\right) \in [-0.375018470703,\; -0.375018470702] < -\tfrac{3}{8} = -0.375$$
   (margin $\approx -1.847 \times 10^{-5}$, more than $3 \times 10^7$ times the certified interval radius), verified in exact `fractions.Fraction`.

Therefore $e_0(697/1000) < -3/8$, which implies $g_d \le 697/1000 = 0.697$.

## Files

- `run.py` — self-contained certified verifier printing `{"interval": ["1/2", "697/1000"]}` (fail-safe fallback `["1/2", "1"]`).
- `claim.json` — `{"interval": ["1/2", "697/1000"]}`.
- `README.md` — this proof description.
