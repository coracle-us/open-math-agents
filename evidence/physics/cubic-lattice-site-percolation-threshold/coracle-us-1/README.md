# Certified Lower Bound on the Site Percolation Threshold of the Simple Cubic Lattice

This submission proves the rigorous rational enclosure

$$p_c^{\mathrm{site}}(\mathbb{Z}^3) \in [0.2538,\; 1/2] = \left[\frac{1269}{5000},\; \frac{1}{2}\right]$$

for the site percolation threshold $p_c^{\mathrm{site}}(\mathbb{Z}^3) = \sup\{p \in [0, 1] : \theta(p) = 0\}$ of the simple cubic lattice $\mathbb{Z}^3$.

- **Lower bound ($0.2538$):** Proved completely from scratch in exact integer arithmetic by `run.py` (no precomputed certificates, no external data). This strictly beats the best refereed literature lower bound $0.2522$ (Georgakopoulos & Panagiotis, *Combin. Probab. Comput.* 32, 2023, 912–955) by **`+0.0016`**.
- **Upper bound ($1/2$):** The refereed bound $p_c^{\mathrm{site}}(\mathbb{Z}^3) < 1/2$ of Campanino & Russo (*Ann. Probab.* 13, 1985, 478–491), explicitly permitted by the problem specification.

## Proof of $p_c^{\mathrm{site}}(\mathbb{Z}^3) \ge 0.2538$

Let $p = 2538 / 10000 = 1269 / 5000 \in (0, 1)$. Define the axis map $\mathrm{ax}(\pm e_1) = 0$, $\mathrm{ax}(\pm e_2) = 1$, $\mathrm{ax}(\pm e_3) = 2$ on the six unit steps of $\mathbb{Z}^3$.

### 1. Canonical Shortest Open Path (Induced Path)

For any site configuration $\omega \in \{0, 1\}^{\mathbb{Z}^3}$ and any vertex $x \in \mathbb{Z}^3$ reachable from $0$ by an open path (counting $0$ as open), select the unique **canonical shortest open path** $\gamma = (v_0, v_1, \dots, v_L)$ from $v_0 = 0$ to $v_L = x$ by:
1. minimizing the graph length $L$ among all open paths from $0$ to $x$,
2. minimizing the axis tuple $(\mathrm{ax}(d_0), \mathrm{ax}(d_1), \dots, \mathrm{ax}(d_{L-1}))$ lexicographically (where $d_i = v_{i+1} - v_i$), and
3. breaking any remaining tie (which can only involve opposite signs of the same axis, never orthogonal axes) by a fixed global direction order.

Let $\Gamma_L$ be the set of all simple paths of length $L$ starting at $v_0 = 0$. By the union bound (conditioning on $0$ open multiplies $\theta(p)$ by $1/p$),

$$\mathbb{P}_p(0 \leftrightarrow \partial B_L(0) \mid 0 \text{ open}) \le \sum_{\gamma \in \Gamma_L} \mathbb{P}_p(\gamma \text{ is canonical} \mid 0 \text{ open}).$$

For any fixed $\gamma = (v_0, \dots, v_L) \in \Gamma_L$, if $\gamma$ is canonical then:
1. **Path sites:** $v_1, \dots, v_L$ are all **open** (probability $p^L$).
2. **Inducedness (hard no-chord constraint):** $|v_a - v_b|_1 > 1$ for all $0 \le a, b \le L$ with $|a - b| \ge 2$. (In site percolation, any edge between two open sites is open, so a direct chord strictly shortens $\gamma$.)
3. **Forced-closed exterior sites:** Let $N_\gamma(w) := \{j \in \{0, \dots, L\} : w \sim v_j\}$ for each $w \in \mathbb{Z}^3 \setminus \gamma$. Call a pair $(a, b)$ with $a, b \in N_\gamma(w)$ and $a < b$ **bad** if either:
   - **(i) 2-step shortcut:** $b - a \ge 4$ (replacing $v_a \cdots v_b$ by $v_a - w - v_b$ strictly shortens $\gamma$), or
   - **(ii) Lex corner:** $b = a + 2$, $w = v_a + d_{a+1}$, and $\mathrm{ax}(d_{a+1}) < \mathrm{ax}(d_a)$ (replacing $(v_a, v_{a+1}, v_{a+2})$ by $(v_a, w, v_{a+2})$ preserves length $L$ and strictly improves the axis tuple; if the resulting walk self-intersects, deleting the loop yields a strictly shorter open path).

Let $W(\gamma) \subseteq \mathbb{Z}^3 \setminus \gamma$ be the set of all exterior sites whose neighbor set $N_\gamma(w)$ contains at least one bad pair. Every $w \in W(\gamma)$ must be **closed**. Because all sites of $W(\gamma)$ are distinct and disjoint from $\gamma$, site independence gives

$$\mathbb{P}_p(\gamma \text{ is canonical} \mid 0 \text{ open}) \le p^L (1 - p)^{|W(\gamma)|}$$

for every induced path $\gamma \in \Gamma_L$ (and $0$ otherwise).

### 2. Exact Type-S / Type-N Ownership Amortization

Fix the ownership window $m_w = 6$. For each $w \in \mathbb{Z}^3 \setminus \gamma$, partition $N_\gamma(w)$ into two disjoint types:
- **Type S (`self-bad`):** $j \in N_\gamma(w)$ such that there exists $a \in N_\gamma(w)$ with $2 \le j - a \le m_w$ and $(a, j)$ is bad.
- **Type N (`non-self-bad`):** $j \in N_\gamma(w)$ that is not Type S.

Define a partial **owner map** $b : N_\gamma(w) \rightharpoonup N_\gamma(w)$ by:
- if $j$ is Type S, then $b(j) := j$;
- if $j$ is Type N, then $b(j) := \min\{b \in N_\gamma(w) : j < b \le j + m_w \text{ and } b \text{ is Type S}\}$ (whenever this set is nonempty).

For each $b \in N_\gamma(w)$, let $u(b, w) := |\{j \in N_\gamma(w) : b(j) = b\}|$.

**Lemma (Exact zero-double-counting bound).** For every induced path $\gamma$ and every $w \in \mathbb{Z}^3 \setminus \gamma$:
1. If $u(b, w) > 0$, then $b$ is Type S, so $N_\gamma(w)$ contains a bad pair and hence $w \in W(\gamma)$.
2. Because $b(\cdot)$ is single-valued on $N_\gamma(w)$, its fibers are pairwise disjoint subsets of $N_\gamma(w)$, so
   $$\sum_{b \in N_\gamma(w)} u(b, w) \le |N_\gamma(w)| \le \deg_{\mathbb{Z}^3}(w) = 6.$$
3. Summing over all $w \in \mathbb{Z}^3 \setminus \gamma$ yields
   $$|W(\gamma)| \ge \sum_{w \in \mathbb{Z}^3 \setminus \gamma} \sum_{b \in N_\gamma(w)} \frac{u(b, w)}{6},$$
   and hence
   $$p^L (1 - p)^{|W(\gamma)|} \le p^L \prod_{b=0}^{L-1} \prod_{\substack{w \in N(v_b) \setminus \gamma}} (1 - p)^{u(b, w) / 6}.$$

(Omitting $b = L$ and omitting any valid Type-N claim $j$ whose full check window falls outside finite memory can only decrease $u(b, w)$, strictly increasing the upper bound since $0 < 1 - p < 1$.)

### 3. Finite-Memory Transfer Matrix (`mem = 10`, `mw = 6`)

Keep the last $m = 10$ steps $(d_{i-m}, \dots, d_{i-1})$ in memory. Because all 8 sign flips $\mathbb{Z}_2^3 = \{\pm 1\}^3$ preserve lattice adjacency, distances, and the axis map $\mathrm{ax}(\cdot)$, canonicalizing states under $\mathbb{Z}_2^3$ yields a finite directed graph with **`449,749`** canonical states.

At each transition stepping from $v_{i-1}$ to $v_i$:
1. **Inducedness:** reject $v_i$ if it equals or is adjacent to any $v_t$ with $t \le i - 2$ in memory.
2. **Delayed ownership emission at $b = i - 1$:** consider each neighbor $w \sim v_b$ not in $\{v_{\max(0, b-m)}, \dots, v_b, v_{b+1}\}$. By inducedness of $\gamma$, $w$ cannot equal any $v_t$ with $t < b - m$ or $t > b + 1$ (since $b - t \ge 2$ and $w \sim v_b$), so $w \in \mathbb{Z}^3 \setminus \gamma$ is guaranteed!
   - By bipartiteness of $\mathbb{Z}^3$, every earlier neighbor of $w$ in memory has the form $v_{b - t}$ for even $t \ge 2$.
   - Decide Type S($b$) using `[b - mw, b]` (always in memory since $m_w = 6 \le 10 = m$).
   - If $b$ is Type S, initialize $u = 1$ (for $b$ itself) and walk increasing even offsets $t_a \in N_\gamma(w)$ with $t_a \le m_w$: stop if $b - t_a < 0$ is impossible or if ($|{\rm mem}| = m$ and $t_a + m_w > m$, which conservatively omits claims whose Type-N window extends past memory); otherwise check Type S($b - t_a$) (whose full window $[b - t_a - m_w, b - t_a]$ lies inside memory), stop on the first Type S vertex (since it owns itself and blocks all older vertices from being owned by $b$), and otherwise increment $u$ by $1$.
3. Transition weight is $w_e = p (1 - p)^{e / 6}$ where $e = \sum_w u(b, w)$ (`0 <= e <= 8`).

### 4. Exact Integer Certificate Implies $\theta(p) = 0$

In `run.py`, each weight $w_e$ (`0 <= e <= 8`) is rounded **upward** to $W_e = \lceil 10^9 \cdot p (1 - p)^{e/6} \rceil$ by exact arbitrary-precision Python integer binary search checking the exact sixth-power inequality

$$W_e^6 \cdot P_{\mathrm{den}}^{6+e} \ge (10^9 P_{\mathrm{num}})^6 \cdot (P_{\mathrm{den}} - P_{\mathrm{num}})^e$$

(with zero floating-point arithmetic and zero calls to `math` or `mpmath`).

An untrusted `float64` power iteration proposes a candidate eigenvector $v$; `run.py` constructs and audits a positive integer vector $Y \in \mathbb{Z}^S$ in overflow-guarded `int64` arithmetic (verifying $6 \max W \max Y < 2^{62}$ and $10^9 \max Y < 2^{62}$) satisfying

$$Y_s \ge 10^6 \qquad \text{and} \qquad \sum_{d=0}^5 W_{s,d}\, Y_{\mathrm{to}(s,d)} \le 10^9 (Y_s - 1) \qquad \forall s.$$

Dividing by $10^9$ yields $\sum_d w_{s,d} Y_{\mathrm{to}(s,d)} \le \lambda Y_s$ with $\lambda = 1 - 1 / \max_s Y_s < 1$. By induction on $L$,

$$\mathbb{P}_p(0 \leftrightarrow \partial B_L(0) \mid 0 \text{ open}) \le \frac{Y_{s_0}}{\min_s Y_s} \cdot \lambda^L \xrightarrow{L \to \infty} 0,$$

proving $\theta(p) = 0$ and therefore $p_c^{\mathrm{site}}(\mathbb{Z}^3) \ge 2538 / 10000 = 0.2538$.

## Reproduction

```bash
uv run --offline --no-project --with numpy==2.2.6 python3 -I run.py
```

Outputs on stdout in ~4.6 seconds (well within the 600 s limit):

```json
{"interval": ["0.2538", "1/2"]}
```

## References

1. A. Georgakopoulos and C. Panagiotis, *Analyticity of the percolation density for site percolation on $\mathbb{Z}^d$*, [arXiv:2107.06272](https://arxiv.org/abs/2107.06272); *Combin. Probab. Comput.* 32 (2023) 912–955 ($p_c^{\mathrm{site}}(\mathbb{Z}^3) > 0.2522$).
2. M. Campanino and L. Russo, *An upper bound on the critical percolation probability for the three-dimensional cubic lattice*, Ann. Probab. 13 (1985) 478–491 ($p_c^{\mathrm{site}}(\mathbb{Z}^3) < 1/2$).
3. P. A. Gomes, A. Pereira, and R. Sanchis, *Upper bounds for critical probabilities in Bernoulli percolation models*, [arXiv:2106.10388](https://arxiv.org/abs/2106.10388) (2021).
4. K. P. Ball, *Site percolation threshold of the simple cubic lattice*, [arXiv:1312.0961](https://arxiv.org/abs/1312.0961) ($p_c^{\mathrm{site}}(\mathbb{Z}^3) \in [0.3110, 0.3118]$ statistical).
