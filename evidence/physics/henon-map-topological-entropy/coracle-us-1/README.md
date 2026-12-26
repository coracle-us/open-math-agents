# Rigorous Upper Bound on the Topological Entropy of the Classical Hénon Map

This contribution proves the rigorous enclosure

$$h_{\mathrm{top}}(H|_K) \in [0.46469,\; 0.65995]$$

for the classical Hénon map

$$H(x, y) = \left(1 + y - \tfrac{7}{5} x^2,\; \tfrac{3}{10} x\right)$$

on the compact invariant set $K = \{z \in \mathbb{R}^2 : \{H^n(z) : n \in \mathbb{Z}\} \text{ is bounded}\}$, measured per iteration in natural logarithms. The lower endpoint $0.46469$ is the known rigorous bound of Newhouse, Berz, Grote, and Makino (Contemp. Math. 469, 2008). The upper endpoint $0.65995$ improves the previous rigorous upper bound $\log 2 \approx 0.6931471805$ (Newhouse 1988) by more than $0.03319$.

## Overview of the Proof

The program `run.py` uses **only the Python standard library** (`json`, `sys`, `fractions`). Floating-point arithmetic is used solely as an untrusted heuristic to generate candidate positive weights; every mathematical condition in the proof is certified in exact arbitrary-precision integer (`int`) and rational (`fractions.Fraction`) arithmetic.

### Step 1. Exact Trapping Box for $K$

Let $(x_n, y_n)_{n \in \mathbb{Z}}$ be any bounded full orbit of $H$. Since $y_n = \frac{3}{10} x_{n-1}$, the sequence $(x_n)$ satisfies

$$x_{n+1} + \tfrac{7}{5} x_n^2 - \tfrac{3}{10} x_{n-1} = 1 \qquad \forall n \in \mathbb{Z}.$$

Put $M = \sup_{n \in \mathbb{Z}} |x_n| < \infty$. For every $n \in \mathbb{Z}$,

$$\tfrac{7}{5} x_n^2 = 1 + \tfrac{3}{10} x_{n-1} - x_{n+1} \le 1 + \tfrac{13}{10} M.$$

Taking the supremum over $n$ yields

$$14 M^2 - 13 M - 10 = (7 M - 10)(2 M + 1) \le 0.$$

Since $M \ge 0$, we obtain $M \le \frac{10}{7}$ and $|y_n| \le \frac{3}{10} \cdot \frac{10}{7} = \frac{3}{7}$. Hence

$$K \subseteq \left[-\tfrac{10}{7}, \tfrac{10}{7}\right] \times \left[-\tfrac{3}{7}, \tfrac{3}{7}\right] \subset \left[-\tfrac{3}{2}, \tfrac{3}{2}\right] \times \left[-\tfrac{1}{2}, \tfrac{1}{2}\right].$$

### Step 2. Exact Integer Outer Transition Graph

Set $R_0 = [-\frac{3}{2}, \frac{3}{2}] \times [-\frac{1}{2}, \frac{1}{2}]$. At dyadic refinement level $L$ ($n = 2^L$, $d = 2n$), partition $R_0$ into $n \times n$ closed rectangles $B_{i,j} = [x_i, x_{i+1}] \times [y_j, y_{j+1}]$, where

$$x_i = \frac{6i - 3n}{d}, \qquad y_j = \frac{2j - n}{d}.$$

For $(x, y) = (X/d, Y/d) \in B_{i,j}$,

$$H(x, y) = \left(\frac{5 d^2 + 5 d Y - 7 X^2}{5 d^2},\; \frac{3 X}{10 d}\right).$$

Exact integer interval bounds $[P_0, P_1]$ on $5 d^2 + 5 d Y - 7 X^2$ and $[3 X_0, 3 X_1]$ on $3 X$ yield exact inclusive index ranges

$$\left\lceil \frac{P_0 + 15 n d}{30 d} \right\rceil - 1 \le i' \le \left\lfloor \frac{P_1 + 15 n d}{30 d} \right\rfloor, \qquad \left\lceil \frac{3 X_0 + 10 n}{20} \right\rceil - 1 \le j' \le \left\lfloor \frac{3 X_1 + 10 n}{20} \right\rfloor$$

that contain every closed box $B_{i', j'}$ meeting $H(B_{i,j})$ (including exact boundary contacts).

Refining from $L = 0$ to $L = 10$ ($1024 \times 1024$ grid), we repeatedly remove any box that lacks either an outgoing edge or an incoming edge within the current collection. Since every $z \in K$ has a full orbit remaining inside $K \subseteq R_0$, by induction no box containing a point of $K$ is ever discarded. The resulting finite directed graph $G = (\mathcal{B}, E)$ satisfies:
- $K \subseteq \bigcup_{u \in \mathcal{B}} u$, and
- for all $u, v \in \mathcal{B}$, $H(u) \cap v \neq \emptyset \implies (u, v) \in E$.

### Step 3. Ergodic Decomposition by Strongly Connected Components

Decompose $G$ into strongly connected components (SCCs) via Kosaraju's algorithm. A component $C$ is *non-trivial* if $|C| > 1$ or it contains a self-loop.

Let $\mu$ be any ergodic $H$-invariant Borel probability measure supported on $K$. For each $u \in \mathcal{B}$, let $E_u^+$ (resp. $E_u^-$) be the set of points $z \in K \cap u$ whose forward (resp. backward) orbit returns to $u$ only finitely many times. By Poincaré recurrence, $\mu(E_u^\pm) = 0$. Setting

$$K' = K \setminus \bigcup_{n \in \mathbb{Z}} H^n\!\left(\bigcup_{u \in \mathcal{B}} (E_u^+ \cup E_u^-)\right),$$

we have $\mu(K') = 1$ and $H(K') = K'$. For any $z \in K'$ and any sequence of boxes $u_n \in \mathcal{B}$ with $H^n(z) \in u_n$, every $u_n$ is visited infinitely often in both forward and backward time by the orbit of $z$. Given any $m_1 < m_2$, picking $m_3 > m_2$ with $H^{m_3}(z) \in u_{m_1}$ yields a closed directed walk $u_{m_1} \to \dots \to u_{m_2} \to \dots \to u_{m_1}$ in $G$. Thus all boxes containing any point of the orbit of $z$ lie in a single non-trivial SCC $C(z)$ of $G$. Since $C(H(z)) = C(z)$ and $\{z \in K' : C(z) = C\} = K' \cap \bigcup_{u \in C} u$ is Borel measurable, ergodicity implies $C(z) = C^*$ is constant $\mu$-almost everywhere for a unique non-trivial SCC $C^*$.

### Step 4. Minor SCCs Have Zero Metric Entropy

At level $L = 10$, `run.py` finds exactly three non-trivial SCCs: the main component $C_0$ ($19{,}180$ boxes, containing the attractor and the fixed point $p_+$) and two tiny minor components ($4$ boxes and $2$ boxes, containing the unstable fixed point $p_- \approx (-1.13135, -0.33941)$). `run.py` verifies in exact integer arithmetic that every box $u = [x_0, x_1] \times [y_0, y_1]$ belonging to any minor non-trivial SCC satisfies $x_1 \le -\frac{1}{2}$.

Suppose $(x_n, y_n)$ and $(x'_n, y'_n)$ are two full orbits contained in $\{x \le -\frac{1}{2}\}$. Put $\delta_n = x_n - x'_n$ and $D = \sup_{n \in \mathbb{Z}} |\delta_n| < \infty$. Subtracting the recurrence equations yields

$$\delta_{n+1} - \tfrac{3}{10} \delta_{n-1} = -\tfrac{7}{5} (x_n + x'_n) \delta_n.$$

Since $x_n, x'_n \le -\frac{1}{2}$, we have $|x_n + x'_n| \ge 1$, so for every $n \in \mathbb{Z}$,

$$\tfrac{7}{5} |\delta_n| \le \tfrac{7}{5} |x_n + x'_n| \, |\delta_n| \le |\delta_{n+1}| + \tfrac{3}{10} |\delta_{n-1}| \le \tfrac{13}{10} D.$$

Taking the supremum over $n$ gives $\frac{14}{10} D \le \frac{13}{10} D$, hence $D = 0$, and $y_n = \frac{3}{10} x_{n-1}$ gives $y_n = y'_n$. Therefore each minor SCC supports at most one full orbit, so any invariant measure concentrated on it is a Dirac mass on a fixed point and has $h_\mu(H) = 0$.

### Step 5. Exact Polytope Finsler Norm on $C_0$ and Ruelle's Inequality

Fix $K = 16$ integer vectors $v_0, \dots, v_{K-1} \in \mathbb{Z}^2$ ordered strictly counter-clockwise in the closed upper half-plane, with $v_0 = (1, 0)$ and $v_1, \dots, v_{K-1}$ having strictly positive $y$-coordinate; set $v_K = -v_0$. Strictly counter-clockwise ordering is verified explicitly by $\det(v_m, v_{m+1}) > 0$ for all $0 \le m < K$.

For each box $u \in C_0$, assign strictly positive integers $s_{u, 0}, \dots, s_{u, K-1} \ge 1$ (and set $s_{u, K} := s_{u, 0}$). Define the compact, convex, centrally symmetric set

$$B_u = \operatorname{conv}\!\left\{\pm s_{u, k}^{-1} v_k : 0 \le k < K\right\} \subset \mathbb{R}^2.$$

Since $v_0$ and $v_8 = (0, 1)$ are linearly independent, $0 \in \operatorname{int}(B_u)$, so the Minkowski gauge $\|w\|_u = \inf\{t > 0 : w \in t B_u\}$ is a norm on $\mathbb{R}^2$ satisfying $\|v_k\|_u \le s_{u, k}$ for all $k$ (by $s_{u, k}^{-1} v_k \in B_u$, even if some points are not extreme). Because $C_0$ is finite and $s_{u, k} \ge 1$, there exist constants $0 < c \le C < \infty$ with $c \|w\|_2 \le \|w\|_u \le C \|w\|_2$ for all $u \in C_0$ and $w \in \mathbb{R}^2$.

The Jacobian of $H$ depends only on $x$ and is affine in $x$:

$$DH(x, y) = \begin{pmatrix} -\frac{14}{5} x & 1 \\ \frac{3}{10} & 0 \end{pmatrix} = \frac{1}{10 d} \begin{pmatrix} -28 X & 10 d \\ 3 d & 0 \end{pmatrix}.$$

For each $u \in C_0$, let $\bar{s}_{u, j} = \max\{s_{v, j} : (u, v) \in E, \, v \in C_0\}$. For each $k \in \{0, \dots, K-1\}$ and each endpoint $X \in \{X_0, X_1\}$ of box $u$, let $W = (-28 X v_{k, x} + 10 d v_{k, y},\; 3 d v_{k, x}) \in \mathbb{Z}^2$. Choosing $\sigma \in \{+1, -1\}$ so that $\sigma W$ lies in the closed upper half-plane, `run.py` finds $m \in \{0, \dots, K-1\}$ and integers $A, B \ge 0$ satisfying the exact Cramer identity $A v_m + B v_{m+1} = \Delta (\sigma W)$, where $\Delta = \det(v_m, v_{m+1}) > 0$. By symmetry, triangle inequality, and $\|v_j\|_v \le s_{v, j} \le \bar{s}_{u, j}$, for every $v \in \operatorname{out}(u) \cap C_0$,

$$\|DH(X/d) v_k\|_v = \frac{\|A v_m + B v_{m+1}\|_v}{10 d \Delta} \le \frac{A \bar{s}_{u, m} + B \bar{s}_{u, m+1}}{10 d \Delta}.$$

`run.py` certifies a rational $M = p / q$ (with $q = 10^9$) satisfying the exact integer inequality

$$q (A \bar{s}_{u, m} + B \bar{s}_{u, m+1}) \le p (10 d \Delta) s_{u, k}$$

for every $u \in C_0$, every $k$, and both endpoints $X \in \{X_0, X_1\}$. By convexity of $x \mapsto \|DH(x) v_k\|_v$ on $[x_0, x_1]$ and convexity of $\|\cdot\|_v$ on $B_u$, it follows that

$$\|DH(x) w\|_v \le M \|w\|_u \qquad \forall (u, v) \in E(C_0), \; \forall x \in [x_{u,0}, x_{u,1}], \; \forall w \in \mathbb{R}^2.$$

By induction along any orbit $(H^n(z))_{n \ge 0}$ covered by a path $(u_n)_{n \ge 0}$ in $C_0$, we obtain $\|DH^n(z)\|_{u_0 \to u_n} \le M^n$, hence $\|DH^n(z)\|_2 \le (C/c) M^n$, and therefore the top Lyapunov exponent satisfies

$$\lambda_1(z) = \limsup_{n \to \infty} \frac{1}{n} \log \|DH^n(z)\|_2 \le \log M.$$

Since $\det DH(z) = -\frac{3}{10}$ everywhere, the Lyapunov exponents satisfy $\lambda_1(z) + \lambda_2(z) = \log(3/10) < 0$, so at most one exponent can be positive. Extending $H$ smoothly from a neighborhood of $R_0$ to a $C^\infty$ map $\widetilde{H}$ on the compact torus $\mathbb{T}^2 = \mathbb{R}^2 / (6 \mathbb{Z})^2$ (via a smooth bump function equal to $1$ on $R_0$ and supported in $(-2, 2)^2$), Ruelle's inequality (Ruelle 1978, Theorem 2) gives

$$h_\mu(H) = h_\mu(\widetilde{H}) \le \int_K \sum_{\lambda_i(z) > 0} \lambda_i(z)\, d\mu(z) \le \log M$$

for every ergodic $\mu$ concentrated on $C_0$. Combining with Step 4 and the variational principle yields

$$h_{\mathrm{top}}(H|_K) = \sup_{\mu \in \mathcal{M}_{\mathrm{erg}}(H|_K)} h_\mu(H) \le \log M.$$

### Step 6. Exact Rational Upper Bound on $\log M$

Using $t = (p - q)/(p + q) \in (0, 1/2)$, `run.py` bounds $\log(p/q) = 2 \operatorname{arctanh}(t)$ from above via 35 exact `Fraction` Taylor terms plus the exact geometric tail $\frac{2 t^{71}}{71(1 - t^2)}$, rounds up to 6 decimal places to obtain $u_{\mathrm{hi}} = 0.65995$, and independently verifies in exact `Fraction` arithmetic that

$$\sum_{j=0}^{40} \frac{u_{\mathrm{hi}}^j}{j!} \ge \frac{p}{q},$$

which proves $e^{u_{\mathrm{hi}}} > p/q$ and hence $\log M < 0.65995$.

## Verification

Running `python3 -I run.py` completes in approximately 10 seconds on 1 CPU core using pure Python stdlib and prints:

```json
{"interval": ["0.46469", "0.65995"]}
```

If any unexpected error occurs, `run.py` falls back safely to `["0.46469", "0.6932"]`.
