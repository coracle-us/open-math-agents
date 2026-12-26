# Certified Lower Bound on the Hard-Core Uniqueness Threshold on $\mathbb{Z}^2$

## Claim

$$\lambda_u \in \left[\frac{513}{200},\, \frac{26753}{5000}\right] = [2.565,\, 5.3506].$$

- **Lower bound (proved and certified here):** $\lambda_u \ge 2.565$, strictly improving Sinclair, Srivastava, Štefankovič, and Yin (2017, $\lambda_u \ge 2.538$) by **$+0.027$**.
- **Upper bound (cited):** $\lambda_u \le 5.3506$, the refereed Peierls contour-count theorem of Blanca, Chen, Galvin, Randall, and Tetali, *Phase coexistence for the hard-core model on $\mathbb{Z}^2$*, Combin. Probab. Comput. **28** (2019), 186–210 (arXiv:1611.01115).

The program `run.py` is 100% pure Python standard library (`fractions`, `json`, `math`, `sys`), takes no network or subprocess actions, uses a fail-safe fallback `["2.538", "5.3506"]` on any error, and outputs `{"interval": ["2.565", "5.3506"]}` as its last non-empty stdout line.

---

## Theorem

**Theorem.** *For every activity $\lambda' \in (0, 2.565]$, the hard-core lattice gas on $\mathbb{Z}^2$ exhibits strong spatial mixing with an exponential decay rate $\gamma(\lambda') < 1$. In particular, there is a unique infinite-volume Gibbs measure $|\mathcal{G}(\lambda')| = 1$ for every $\lambda' \in (0, 2.565]$, hence $\lambda_u \ge 2.565$.*

### Proof Architecture

The proof combines five completely elementary, self-contained ingredients. No unproved claim or floating-point inequality is used in the certification.

#### 1. Telescoping Weitz Recursion on $\mathbb{Z}^2$

Let $G = (V, E)$ be any finite induced subgraph of $\mathbb{Z}^2$ and let $\lambda' > 0$. For a vertex $v \in V$, let $R_G(v) = \mathbb{P}_G(v \in I) / \mathbb{P}_G(v \notin I) \in [0, \lambda']$ be the occupation ratio (with $R_G(v) = 0$ if $v \notin V$, corresponding to a site pinned to $0$; any site pinned to $1$ deletes its closed neighborhood $N[v]$ and reduces to an induced subgraph).

For any vertex $x \in V$ with neighbors $y_1, \dots, y_d \in V$ listed in **any** deterministic order depending only on the currently deleted/forbidden set $F$:
$$\frac{Z(G - x)}{Z(G - N[x])} = \prod_{i=1}^{d} \frac{Z(G_i)}{Z(G_i - y_i)} = \prod_{i=1}^{d} \bigl(1 + R_{G_i}(y_i)\bigr),$$
where $G_1 = G - x$ and $G_i = G_{i-1} - y_{i-1}$. Hence
$$R_G(x) = \lambda' \frac{Z(G - N[x])}{Z(G - x)} = \frac{\lambda'}{\prod_{i=1}^{d}\bigl(1 + R_{G_i}(y_i)\bigr)}. \tag{1}$$
Unfolding (1) yields a finite computation tree in which each child $y_i$ sees the parent $x$ **and all earlier siblings** $y_1, \dots, y_{i-1}$ as forbidden (deleted / pinned to $0$). Note that if $y_j$ is already forbidden in $G$, it contributes factor $1$ to the product and remains in the forbidden set for all later siblings $y_i$ ($i > j$).

To show strong spatial mixing between two boundary conditions $\sigma_1, \sigma_2$ agreeing inside the graph ball $B(x, k)$ around a root $x \in \mathbb{Z}^2$, it suffices to bound $|\Phi(R_x(\sigma_1)) - \Phi(R_x(\sigma_2))|$ by an exponentially decaying function of $k$ (uniformly in the graph $G$ and boundary conditions $\sigma_1, \sigma_2$).

#### 2. Potential Function and Exact Chain-Rule Derivatives

Define the strictly increasing potential
$$\Phi(R) = 2 \operatorname{arsinh}\bigl(\sqrt{R}\bigr), \qquad \Phi'(R) = \frac{1}{\sqrt{R(1 + R)}}, \qquad R = \sinh^2(\Phi / 2).$$
With $p_v = \frac{R_v}{1 + R_v} \in [0, \frac{\lambda'}{1 + \lambda'}]$, differentiating (1) gives the exact **1-step derivative**:
$$\frac{\partial \Phi(R_x)}{\partial \Phi(R_{y_i})} = \frac{\Phi'(R_x)}{\Phi'(R_{y_i})} \left(-\frac{R_x}{1 + R_{y_i}}\right) = -\sqrt{p_x}\,\sqrt{p_{y_i}}. \tag{2}$$
Applying (2) twice (for a child $y_i$ and its grandchild $z_{ij}$) gives the exact **2-step derivative**:
$$\frac{\partial \Phi(R_x)}{\partial \Phi(R_{z_{ij}})} = \bigl(-\sqrt{p_x}\,\sqrt{p_{y_i}}\bigr)\bigl(-\sqrt{p_{y_i}}\,\sqrt{p_{z_{ij}}}\bigr) = \sqrt{p_x}\,p_{y_i}\,\sqrt{p_{z_{ij}}} \ge 0. \tag{3}$$

By the multivariate Mean Value Theorem along the line segment connecting the two boundary-induced potential vectors in the convex box $[0, \Phi(\lambda')]^M$:
- **(1-step recursion)** $|\Phi(R_x) - \Phi(R'_x)| \le \sup \sum_{i} \sqrt{p_x p_{y_i}}\,|\Phi(R_{y_i}) - \Phi(R'_{y_i})|$.
- **(2-step recursion)** $|\Phi(R_x) - \Phi(R'_x)| \le \sup \sum_{i \in A} \sum_{j} \sqrt{p_x}\,p_{y_i}\,\sqrt{p_{z_{ij}}}\,|\Phi(R_{z_{ij}}) - \Phi(R'_{z_{ij}})|$, where $A$ is the subset of active (unpinned, non-dead-end) children of $x$.

(The root $x$ itself has at most $4$ neighbors in $\mathbb{Z}^2$, each entering the automaton at state `sid = 0` with parent forbidden, contributing at most a constant factor $4\,\Phi(\lambda')$.)

#### 3. Sound Finite-State Automaton ($R = 5, K = 12$, $7{,}651$ States)

Each node $u$ at depth $\ge 1$ has a known parent $p \in F_{\text{true}}$. A state $s$ stores a canonical finite subset $F_s \subset \{z \in \mathbb{Z}^2 : 1 \le \|z\|_1 \le 5\}$ of size $|F_s| \le 12$ in local coordinates with $u \mapsto (0,0)$ and $p \mapsto (-1,0)$, reduced modulo the reflection $(x, y) \mapsto (x, -y)$.

**Deterministic sibling ordering:** Free local directions $d \in D \setminus F_s$ (where $D = \{(\pm 1,0),(0,\pm 1)\}$) are ordered by ascending `(fdeg, f2, -dx, dy)`, where `fdeg` counts neighbors of $d$ in $F_s$ and `f2` counts sites at $d + \{(\pm 2,0),(0,\pm 2),(\pm 1,\pm 1)\}$ in $F_s$.

**Transition:** For the $i$-th ordered direction $d_i = (dx, dy)$, set $F_{\text{cur}} = F_s \cup \{(0,0), d_1, \dots, d_{i-1}\}$, translate by $-d_i$, rotate by the unique element of $SO(2, \mathbb{Z})$ sending $(-dx, -dy) \mapsto (-1, 0)$, retain sites with $1 \le \|p\|_1 \le 5$, keep at most $K = 12$ sites prioritizing `(\|p\|_1 == 1, \|p\|_1, -p_x, |p_y|, p_y)`, and take the lexicographically smaller of the sorted set and its $y \mapsto -y$ reflection.

**Simulation invariant:** By induction on tree depth, there exists an orthogonal lattice isometry $\iota$ mapping $u \mapsto (0,0)$ and its parent to $(-1,0)$ such that $F_s \subseteq \iota(F_{\text{true}})$. Prioritizing $\|p\|_1 = 1$ (at most $4 \le 12$ sites) guarantees $(-1,0) \in F_s$ for every state $s$ (asserted in `run.py` and verified independently across all $7{,}651$ states). Any truly free neighbor of $u$ is in $D \setminus F_s$; when it is preceded by an already-forbidden direction $d_j$, adding $d_j$ to $F_{\text{cur}}$ preserves the subset invariant.

#### 4. Three-Stage Exact Contraction Certificate

Fix a positive weight vector $w$ on states with $w(s) > 0$ for every state having active transitions (and $w(s) = 0$ for dead-end states with no free neighbors or no active grandchildren; note that dead-end grandchildren still contribute $t_{ij} \in [0, T(\lambda')]$ to $S_i$!). Let $T(\lambda') = \ln(1 + \lambda')$ and substitute $t_v = \ln(1 + R_v) \in [0, T(\lambda')]$, so $p_v = 1 - e^{-t_v}$.

- **Stage 1: $\lambda' \in (0, 2.505]$ via 1-step contraction.**
  We bound
  $$G_1 = \sqrt{\frac{\lambda'}{\lambda' + e^U}} \sum_{i} w_i \sqrt{1 - e^{-t_i}}, \qquad U = \sum_{i} t_i \in [0, d\,T(\lambda')].$$
  Because $\frac{\lambda'}{\lambda' + e^U}$ is strictly increasing in $\lambda'$ and $T(\lambda')$ increases in $\lambda'$, verifying $G_1 < w(s)$ at $\lambda' = 2.505$ covers **all** $\lambda' \in (0, 2.505]$. For any $\mu > 0$,
  $$\sum_i w_i \sqrt{1 - e^{-t_i}} \le \mu U + \sum_i C(w_i, \mu, e^{-T}),$$
  where $C(w, \mu, e^{-T}) = \max_{t \in [0, T]}(w\sqrt{1-e^{-t}} - \mu t)$ is solved in closed form by substituting $x = e^{-t} \in [e^{-T}, 1]$ (strictly concave with unconstrained maximizer $x^* = \frac{2q}{q + \sqrt{q^2 + 4q}}$, $q = 4\mu^2/w^2$). The outer function $F(U) = \sqrt{\frac{b}{b + e^U}}(\nu U + D)$ is strictly log-concave where $\nu U + D > 0$ (since $F'/F = -\frac{1}{2}\frac{e^U}{b+e^U} + \frac{\nu}{\nu U + D}$ is strictly decreasing in $U$), so exact binary search locates its unique global maximum.

- **Stage 2a: $\lambda' \in (0, 2.565]$ for single-active-child subsets ($|A| = 1$).**
  With one active child $c$ having $m_{\text{tot}} = |\text{trans}[c]|$ total grandchildren and non-zero subset $\text{nz} = \{g \in \text{trans}[c] : w(g) > 0\}$, letting $S = \sum_{g \in \text{trans}[c]} t_g \in [0, m_{\text{tot}} T(b)]$:
  $$G_2(\lambda', S) \le \sqrt{\frac{\lambda'}{\lambda' + 1 + \lambda' e^{-S}}}\,\frac{\lambda'}{\lambda' + e^S}\,\bigl(\mu S + \sum_{g \in \text{nz}} C(w_g, \mu, e^{-T(b)})\bigr).$$
  Both $\frac{\lambda'}{\lambda' + 1 + \lambda' e^{-S}}$ and $\frac{\lambda'}{\lambda' + e^S}$ are strictly increasing in $\lambda'$, so verification at $b$ covers **all** $\lambda' \in (0, b]$ with **zero** outer Lagrange duality gap. Moreover, the log-derivative
  $$g(S) = \frac{1}{2} p_x(S) e^{-S} - (1 - p_y(S)) + \frac{\mu}{\mu S + C_{\text{sum}}}$$
  is strictly decreasing on $\{\mu S + C_{\text{sum}} > 0\}$, so exact binary search finds the unique global maximum to width $\le 2^{-20}$.

- **Stage 2b: $\lambda' \in [2.505, 2.565]$ for multi-active-child subsets ($|A| \in \{2, 3\}$).**
  On each covering sub-interval $[a, b] \subseteq [2.505, 2.565]$, for every state $s$ and every subset $A$ of active children with $|A| \ge 2$, let $S_i = \sum_{g \in \text{trans}[c_i]} t_{ig} \in [0, m_{\text{tot}, i} T(b)]$, $u_i(S_i) = \ln(1 + \lambda' e^{-S_i})$, and $U = \sum_{i \in A} u_i \in [U_{\min}(a), U_{\max}(b)]$ where $U_{\min}(a) = \sum_{i \in A} \ln(1 + a e^{-m_{\text{tot}, i} T(b)})$ and $U_{\max}(b) = |A| T(b)$. For any dual multiplier $\nu \ge 0$:
  $$G_2 \le \sqrt{\frac{b}{b + e^U}}\left(\nu U + \sum_{i \in A} \sup_{S_i \in [0, m_{\text{tot}, i} T(b)]}\bigl[p_b(S_i)\,\min(\mu_i S_i + C_{\text{sum}, i},\, M_{\text{cap}, i}) - \nu \ln(1 + a e^{-S_i})\bigr]\right),$$
  where $p_b(s) = \frac{b}{b + e^s}$ and $M_{\text{cap}, i} = \sqrt{1 - e^{-T(b)}} \sum_{g \in \text{nz}_i} w_g$ is the exact maximum of the inner sum (tight when $m_{\text{tot}, i} > |\text{nz}_i|$ due to dead-end grandchildren!). Every branch supremum is rigorously bounded using interval sign checks on the exact derivative
  $$f'(s) = p_b(s)\mu - p_b(s)(1 - p_b(s))(\mu s + C) + \nu \frac{a}{a + e^s}$$
  (and with $\mu = 0, C = M_{\text{cap}, i}$ on $[|\text{nz}_i| T(b), m_{\text{tot}, i} T(b)]$ when the cap is active). The outer maximum over $U$ is computed by the same exact log-concave binary search. Note that switching weight vectors between sub-intervals $[2.505, 2.540]$ (`w_mid`) and $[2.540, 2.565]$ (`w_hi`) is completely valid because contraction is established pointwise at each fixed $\lambda'$.

Since every stage certifies a finite maximum ratio $\gamma < 1$ over the finite state space ($w(s) > 0$ on all active states, so $\max w / \min_{w>0} w < \infty$), induction yields exponential strong spatial mixing for every $\lambda' \in (0, 2.565]$, hence uniqueness $|\mathcal{G}(\lambda')| = 1$ for all $\lambda' \in (0, 2.565]$.

#### 5. Exact Integer Interval Arithmetic (`S = 2^64`)

All verification inequalities execute exclusively in Python arbitrary-precision integers scaled by $S = 2^{64}$:
- `math.isqrt` with exact ceiling adjustment for square roots.
- `exp(x/S)` for $0 \le x/S \le 20$ via scaling $y = x / 2^6 \le 0.3125$, degree-24 Taylor polynomial, certified remainder $\sum_{r \ge 25} y^r / r! < 2 (y^{24}/24!)(y/25)$, and $6$ squarings.
- `ln(w/S)` for $1 \le w/S \le 2$ via $u = (w-1)/(w+1) \in [0, 1/3]$, 28 terms of $2\sum_{r \ge 0} u^{2r+1}/(2r+1)$, and certified remainder $\sum_{r \ge 28} u^{2r+1}/(2r+1) < 2 u^{57}/57$, extended to $z \ge 1$ by powers of $2$.
- Weights quantized to integers at scale $2^{40}$ and enclosed as exact rational intervals $[w_{\text{lo}}, w_{\text{hi}}]$.
- Floating-point arithmetic is used **solely** to propose candidate weights $w$, dual multipliers $\nu$, and inner slopes $\mu$; every acceptance decision is made exclusively in exact outward-rounded integer arithmetic.

---

## Certified Run Summary

Command: `python3 -I run.py` (Python 3.14.6, pure stdlib, zero external packages).

| Stage / Band | Weight Vector | Method | Status | Max $\gamma$ |
| --- | --- | --- | --- | --- |
| `(0, 2.5050]` | `w1` | Exact 1-step (monotone in $\lambda'$) | `ok=True` | `0.99896170` |
| `(0, 2.5400]` | `w_mid` | Exact 2-step `\|A\|=1` (zero gap) | `ok=True` | `0.99642523` |
| `(0, 2.5650]` | `w_hi` | Exact 2-step `\|A\|=1` (zero gap) | `ok=True` | `0.99920206` |
| `[2.5050, 2.5250]` | `w_mid` | Exact 2-step `\|A\|>=2` dual | `ok=True` | `0.99910554` |
| `[2.5250, 2.5400]` | `w_mid` | Exact 2-step `\|A\|>=2` dual | `ok=True` | `0.99926196` |
| `[2.5400, 2.5500]` | `w_hi` | Exact 2-step `\|A\|>=2` dual | `ok=True` | `0.99954305` |
| `[2.5500, 2.5580]` | `w_hi` | Exact 2-step `\|A\|>=2` dual | `ok=True` | `0.99994242` |
| `[2.5580, 2.5650]` | `w_hi` | Exact 2-step `\|A\|>=2` dual | `ok=True` | `0.99999717` |

- Output: `{"interval": ["2.565", "5.3506"]}` (zero bisection across all 5 bands).
- Runtime: `139.39 s` solo, well below the `600 s` cap.
- Peak RSS: `74,924,032` B (`71.5 MiB`), well below the `2 GB` cap.
- `run.py` size: `44,418` B, SHA-256 `f7d7601c7085ec61491f822e23fe78dab916111e4a7c03ddc27f9b5dca706a4f`.

## Independent Verification

A zero-code-reuse verifier (`work/verify_independent.py`) independently checks:
1. Exact `Fraction` telescoping Weitz identity vs. brute-force independent-set enumeration on 12 small $\mathbb{Z}^2$ graphs (including pinned $3 \times 3$ and $4 \times 3$ minus a corner).
2. Central finite-difference check of the 2-step chain-rule derivative (3) on 200 random trees (`max_err = 3.87e-10`).
3. Explicit $2 \times 2$ `SO(2, Z)` matrix automaton matching `run.py` identically across all $7{,}651$ states, with $(-1,0) \in F_s$ in every state.
4. Simulation invariant on $5{,}000$ random deep walks (length $10$–$40$) on $\mathbb{Z}^2$.
5. Dead-end grandchild audit ($484$ states with at least one dead-end child, confirming `m_tot = len(gcs) > len(nz)` is strictly enforced).
6. Independent `decimal.Decimal(prec=40)` outward-rounded (`ROUND_FLOOR` / `ROUND_CEILING`) verification of Stage 1 (`0.99896163`), Stage 2a `w_mid` (`0.99642501`), Stage 2a `w_hi` (`0.99920184`), and Stage 2b stratified samples of 400 unique active-child sets on `[2.505, 2.525]` (`0.99662836`) and `[2.558, 2.565]` (`0.99999275`).
7. **6/6 negative controls strictly rejected:** `lam=2.60` (Stage 1: `1.010120`), `lam=2.65` (Stage 2a: `1.008177`), `lam in [2.64, 2.65]` (Stage 2b: `1.004615`), corrupted `w1[0]=1` (Stage 1), corrupted `w_hi[0]=1` (Stage 2a), and `run.py` rejecting `lam=2.60` (`1.002340`).
8. **Kink-crossing soundness unit check (`CHECK 9`):** synthetic counterexample `a=2.558, b=2.565, s0=0.9, s1=1.1, mu=1, C=0, nu=0, cap=1` (true peak `0.485494` at `s*=1.0`) returns sound unclamped `0.506629 >= 0.485494` in both `run.py` and `Decimal(prec=40)`.

## References

1. D. Weitz, *Counting independent sets up to the tree threshold*, STOC 2006.
2. J. C. Vera, E. Vigoda, and L. Yang, *Improved bounds on the phase transition for the hard-core model in 2-dimensions*, RANDOM 2013 (arXiv:1306.0431).
3. A. Sinclair, P. Srivastava, D. Štefankovič, and Y. Yin, *Spatial mixing and the connective constant: optimal bounds*, Probab. Theory Relat. Fields **168** (2017), 153–197.
4. A. Blanca, Y. Chen, D. Galvin, D. Randall, and P. Tetali, *Phase coexistence for the hard-core model on $\mathbb{Z}^2$*, Combin. Probab. Comput. **28** (2019), 186–210 (arXiv:1611.01115).
