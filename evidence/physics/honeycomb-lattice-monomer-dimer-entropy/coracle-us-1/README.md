# Certified Enclosure for the Monomer-Dimer Entropy of the Honeycomb Lattice

This submission proves the rigorous two-sided rational enclosure

$$h_{\mathrm{hc}} \in [0.581700366378,\; 0.5817003663796] = \left[\frac{290850183189}{5 \cdot 10^{11}},\; \frac{1454250915949}{2.5 \cdot 10^{12}}\right]$$

for the monomer-dimer entropy $h_{\mathrm{hc}} = \lim_{m,n\to\infty} \frac{\ln M(m,n)}{mn}$ of the honeycomb brick-wall lattice $H(m, n)$ (monomer and dimer activities both $1$).

- **Interval width:** **`1.6 × 10⁻¹²`**, nearly **`2,000×` tighter** than the best proved literature enclosure $[0.58170036482,\; 0.58170036794]$ (width $3.12 \times 10^{-9}$) of Abért, Csikvári, and Hubai (*J. Stat. Phys.* 161, 2015, 16; [arXiv:1405.6740](https://arxiv.org/abs/1405.6740)), strictly beating **both** endpoints by more than **`1.55 × 10⁻⁹`**.
- **Agreement with VUMPS estimate:** contains the 2026 tensor-network estimate $0.581700366379569$ (Li, Liu, and Wang, [arXiv:2609.07899](https://arxiv.org/abs/2609.07899)).
- **Runtime:** ~`0.18 s` (pure arbitrary-precision Python `int` and `fractions.Fraction` in certification; `numpy==2.2.6` used solely to propose eigenvectors).

## Proof

Let $m \ge 4$ and $N \ge 4$ be even integers. Let $H_{\mathrm{per}}(m, N)$ be the periodic brick-wall honeycomb torus on $\{0, \dots, m-1\} \times \{0, \dots, N-1\}$ with:
- horizontal edges $(i, j) - (i, (j + 1) \bmod N)$ for all $i, j$, and
- vertical edges $(i, j) - ((i + 1) \bmod m, j)$ whenever $i + j$ is even.

$H_{\mathrm{per}}(m, N)$ is a simple bipartite 3-regular graph containing $H(m, N)$ as a spanning subgraph, obtained from $H_{\mathrm{per}}(m, N)$ by deleting exactly $m + N/2$ wrap-around edges. Since deleting one edge reduces the matching count by at most a factor of $2$,

$$M(m, N) \le M_{\mathrm{per}}(m, N) \le 2^{m + N/2}\, M(m, N). \tag{1}$$

### 1. Dual Transfer Matrices and PSD Factorization

**Along $j$ (period 2 columns).** For a column $j$ of height $m = 2k$, a state is a subset $x \in \{0, 1\}^m$ of vertices matched to column $j - 1$.
- For even $j = 0$, the vertical edges inside column $0$ are the $k$ disjoint pairs $(0, 1), (2, 3), \dots, (m-2, m-1)$. Thus the column transfer matrix from left-matched mask `in` to right-matched mask `out` is the exact tensor product $A_0 = B^{\otimes k}$, where
  $$B = \begin{pmatrix} 2 & 1 & 1 & 1 \\ 1 & 0 & 1 & 0 \\ 1 & 1 & 0 & 0 \\ 1 & 0 & 0 & 0 \end{pmatrix}$$
  (indexed by 2-bit masks `00, 01, 10, 11`: entry is `0` if `in & out != 0`, `2` if both are empty since the internal vertical edge may be absent or present, and `1` otherwise).
- For odd $j = 1$, the vertical edges are shifted by $+1 \pmod m$: $(1, 2), (3, 4), \dots, (m-1, 0)$. Hence $A_1 = S A_0 S^{-1}$, where $S$ is the 1-bit cyclic shift permutation.

Thus the 2-column transfer matrix is $T_m := A_1 A_0 = S A_0 S^{-1} A_0$, and

$$M_{\mathrm{per}}(m, N) = \mathrm{Tr}(T_m^{N/2}). \tag{2}$$

Let $\lambda_m := \rho(T_m)^{1/2}$. Because all eigenvalues of $T_m$ have modulus $\le \rho(T_m)$ and $T_m$ is nonnegative and primitive ($T_m^2 > 0$, as every state reaches `0` and `0` reaches every state in one step),

$$\lim_{\substack{N \to \infty \\ N \text{ even}}} \frac{\ln M_{\mathrm{per}}(m, N)}{N} = \frac{1}{2} \ln \rho(T_m) = \ln \lambda_m. \tag{3}$$

**Along $i$ (period 2 rows).** For row $i = 0$ (even), incoming vertical edges connect at **odd** $j$ ($N/2$ bits) and outgoing vertical edges connect at **even** $j$ ($N/2$ bits); internal horizontal edges form the cycle $C_N$. For row $i = 1$ (odd), incoming edges connect at **even** $j$ and outgoing edges connect at **odd** $j$ on the exact same cycle $C_N$. Since the number of matchings of free vertices of $C_N$ depends only on the union `in_mask | out_mask`, the two row transfer matrices satisfy the exact transpose identity $C_1 = C_0^T$! Therefore $U_N := C_0^T C_0$ is symmetric **positive semidefinite** with eigenvalues $\sigma_\alpha^2 \ge 0$ ($\sigma_\alpha$ the singular values of $C_0$), and

$$M_{\mathrm{per}}(m, N) = \mathrm{Tr}(U_N^{m/2}) = \sum_\alpha \sigma_\alpha^m. \tag{4}$$

### 2. Two-Sided Friedland–Peled Bounds from (4)

Define $p_N(r) := \ln \sum_\alpha \sigma_\alpha^r$ for $r > 0$. By (1) and Fekete's lemma, $\lim_{m \to \infty,\, m \text{ even}} \frac{\ln \lambda_m}{m} = h_{\mathrm{hc}}$.

- **Upper bound.** For any $m \ge 2k \ge 4$, monotonicity of $\ell_p$ norms gives $\big(\sum_\alpha \sigma_\alpha^m\big)^{1/m} \le \big(\sum_\alpha \sigma_\alpha^{2k}\big)^{1/(2k)}$, i.e., $\frac{p_N(m)}{mN} \le \frac{p_N(2k)}{2kN}$. Taking even $N \to \infty$ via (3), then even $m \to \infty$, yields
  $$h_{\mathrm{hc}} \le \frac{\ln \lambda_{2k}}{2k}.$$
- **Lower bound.** By Hölder's inequality, $p_N(r)$ is **convex** on $(0, \infty)$. Therefore, for all even $m > 2k \ge 6$,
  $$\frac{p_N(m) - p_N(2k)}{m - 2k} \ge \frac{p_N(2k) - p_N(2k - 2)}{2},$$
  i.e.,
  $$\frac{p_N(m)}{mN} \ge \frac{p_N(2k)}{mN} + \frac{m - 2k}{m} \cdot \frac{p_N(2k) - p_N(2k - 2)}{2N}.$$
  Taking even $N \to \infty$ via (3), then even $m \to \infty$, yields
  $$h_{\mathrm{hc}} \ge \frac{\ln \lambda_{2k} - \ln \lambda_{2k - 2}}{2}.$$

Setting $2k = 14$ ($2k - 2 = 12$) gives

$$\frac{\ln \lambda_{14} - \ln \lambda_{12}}{2} \le h_{\mathrm{hc}} \le \frac{\ln \lambda_{14}}{14}. \tag{5}$$

### 3. Exact $S^2$-Invariant Collatz–Wielandt Certificate

Define the 1-step matrix $M_m := S A_0$. Because $A_0 = B^{\otimes (m/2)}$ commutes with $S^2$, any strictly positive integer vector $V \in \mathbb{Z}_{>0}^{2^m}$ that is **exactly $S^2$-invariant** ($S^2 V = V$) satisfies $S^{-2} A_0 V = A_0 S^{-2} V = A_0 V$, and therefore

$$T_m V = S A_0 S^{-1} A_0 V = S A_0 S (S^{-2} A_0 V) = (S A_0)^2 V = M_m^2 V.$$

Hence, in pure arbitrary-precision Python integer arithmetic (no floats, no overflow):
- $(M_m V)_x \le \Lambda_{\mathrm{hi}} V_x$ for all $x \implies T_m V \le \Lambda_{\mathrm{hi}}^2 V \implies \lambda_m = \rho(T_m)^{1/2} \le \Lambda_{\mathrm{hi}}$,
- $(M_m V)_x \ge \Lambda_{\mathrm{lo}} V_x$ for all $x \implies T_m V \ge \Lambda_{\mathrm{lo}}^2 V \implies \lambda_m = \rho(T_m)^{1/2} \ge \Lambda_{\mathrm{lo}}$
  (since $T_m \ge 0$ and $V > 0$ give $\|T_m^n V\|_\infty \ge \Lambda_{\mathrm{lo}}^{2n}\|V\|_\infty$, so $\rho(T_m) \ge \Lambda_{\mathrm{lo}}^2$ by Gelfand's formula without needing irreducibility).

In `run.py`, `apply_Mm_exact_pyint` evaluates $M_m V$ directly via the $m/2$ exact integer `B`-contractions and 1-bit shift $S$, after constructing an exact $S^2$-invariant positive integer vector $V$ (with one exact power refinement step preserving exact $S^2$ symmetry) and verifying strict positivity and $S^2$-invariance entry-by-entry. Exact rational bounds `lam_lo = q_min / 10^12` and `lam_hi = r_max / 10^12` are computed directly via integer floor/ceil division.

### 4. Exact Rational Logarithm Certification

Every logarithm $\ln x$ ($x > 0$ a `Fraction`) is rigorously enclosed in pure `fractions.Fraction` arithmetic by reducing $x = 2^e y$ with $y \in [3/4, 3/2]$ (so $|t| = |(y-1)/(y+1)| \le 1/5$) and evaluating the 20-term `arctanh` series $\ln y = 2 \sum_{j=0}^{19} t^{2j+1}/(2j+1)$ with exact geometric tail bound $2|t|^{41}/(41(1 - t^2))$ (and 32 terms for $\ln 2$ with $t = 1/3$). Substituting into (5) certifies

$$0.581700366378 \le \frac{\ln \lambda_{14}^{\mathrm{lo}} - \ln \lambda_{12}^{\mathrm{hi}}}{2} \le h_{\mathrm{hc}} \le \frac{\ln \lambda_{14}^{\mathrm{hi}}}{14} \le 0.5817003663796.$$

## Reproduction

```bash
uv run --offline --no-project --with numpy==2.2.6 python3 -I run.py
```

Exits `0` in ~`0.18 s` (well within the 600 s limit) and prints:

```json
{"interval": ["0.581700366378", "0.5817003663796"]}
```

## References

1. M. Abért, P. Csikvári, and T. Hubai, *Matching measure, Benjamini–Schramm convergence and the monomer–dimer free energy*, J. Stat. Phys. 161 (2015) 16–34, [arXiv:1405.6740](https://arxiv.org/abs/1405.6740).
2. S. Friedland and U. N. Peled, *Theory of computation of multidimensional entropy with an application to the monomer–dimer problem*, Adv. Appl. Math. 34 (2005) 486–522.
3. Y. Li, J. Liu, and Z. Wang, *Tensor network investigation of the monomer–dimer model on the honeycomb lattice*, [arXiv:2609.07899](https://arxiv.org/abs/2609.07899) (2026).
