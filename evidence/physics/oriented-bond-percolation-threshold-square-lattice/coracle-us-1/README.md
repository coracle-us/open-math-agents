# Certified lower bound for 2D oriented bond percolation on the square lattice

We prove and certify the rigorous enclosure

$$p_c \in \left[0.6385,\; \frac{2}{3}\right] = \left[\frac{1277}{2000},\; \frac{2}{3}\right],$$

strictly improving the best previously reported lower bound $p_c \ge 0.636893$ (Couronné, arXiv:2308.11259, 2023) by $+0.001607$ (and Belitsky–Ritchie 2006, $0.63328$, by $+0.00522$). The upper endpoint $2/3$ is Liggett's published bound (Ann. Appl. Probab. 5, 1995, 613–636) listed in the problem statement.

## 1. Finite-window dominating right-edge process

Work on the diagonal representation $\{(x,t)\in\mathbb{Z}^2 : x+t\text{ even}\}$, with independent open directed edges $(x,t)\to(x\pm 1,t+1)$ of probability $p\in(0,1)$. Let $\omega(x,t\to y)\in\{0,1\}$ denote their indicators, and let $A_t\subseteq\{x\in\mathbb{Z}:x+t\text{ even}\}$ be the wet sites at time $t$ starting from the half-line $A_0=\{x\le 0:x\text{ even}\}$. Let $r_t=\max A_t$.

Fix a window size $M\ge 1$ (we take $M=21$). Define a coupled Markov chain $(r^{(M)}_t, X^{(M)}_t)$ on $\mathbb{Z}\times S_M$, where $S_M = \{s=(s_0,\dots,s_{M-1})\in\{0,1\}^M : s_0=1\}$ has size $|S_M|=2^{M-1}$ ($2^{20}=1{,}048{,}576$ for $M=21$), using the **same** edge indicators $\omega$:

- Initially $r^{(M)}_0 = 0$ and $X^{(M)}_0 = (1,1,\dots,1)$.
- Given $(r^{(M)}_t, s)$, define the extended profile $\tilde s(j)=0$ for $j<0$, $\tilde s(j)=s_j$ for $0\le j<M$, and $\tilde s(j)=1$ for $j\ge M$.
- For $0\le j\le M-1$, set
  $$Z_t(j) = \mathbf{1}\!\left\{\big(\tilde s(j-1)=1 \text{ and } \omega(r^{(M)}_t-2(j-1),t\to r^{(M)}_t+1-2j)=1\big) \text{ or } \big(\tilde s(j)=1 \text{ and } \omega(r^{(M)}_t-2j,t\to r^{(M)}_t+1-2j)=1\big)\right\},$$
  and force $Z_t(j)=1$ for all $j\ge M$.
- Set $k_t = \min\{j\ge 0 : Z_t(j)=1\}\in\{0,\dots,M\}$,
  $$r^{(M)}_{t+1} = r^{(M)}_t + 1 - 2k_t, \qquad X^{(M)}_{t+1}(i) = Z_t(k_t+i)\quad (0\le i\le M-1).$$

### Lemma 1 (Stochastic domination)
For all $t\ge 0$, $A_t \subseteq C_t := \{r^{(M)}_t - 2j : j\ge 0,\; \tilde X^{(M)}_t(j)=1\}$, and in particular $r_t \le r^{(M)}_t$.

*Proof.* At $t=0$, $A_0 = C_0$. Assume $A_t\subseteq C_t$, and let $y\in A_{t+1}$. Then $y=x\pm 1$ for some $x\in A_t\subseteq C_t$ with $\omega(x,t\to y)=1$. Since $x\le r^{(M)}_t$, we have $y = r^{(M)}_t+1-2j$ for some $j\ge 0$. If $j\ge M$ then $Z_t(j)=1$ by definition; if $0\le j<M$ then $x$ is either $r^{(M)}_t-2(j-1)$ or $r^{(M)}_t-2j$, so $\tilde X^{(M)}_t$ is $1$ at $x$ and the edge to $y$ is open, giving $Z_t(j)=1$. Hence $A_{t+1}\subseteq \{r^{(M)}_t+1-2j : Z_t(j)=1\}$. By definition of $k_t$, every $y\in A_{t+1}$ satisfies $y\le r^{(M)}_{t+1}$, and for $y = r^{(M)}_{t+1}-2i$ ($i\ge 0$), $\tilde X^{(M)}_{t+1}(i) = Z_t(k_t+i) = 1$. $\square$

### Lemma 2 (Exact factorized transition expectation)
Conditioned on $X^{(M)}_t = s$, each $Z_t(j)$ ($0\le j<M$) depends on a disjoint pair of incoming directed edges entering $(r^{(M)}_t+1-2j,t+1)$. Thus $Z_t(0),\dots,Z_t(M-1)$ are mutually independent Bernoulli random variables with
$$\mathbb{P}(Z_t(j)=1\mid s) = 1 - (1-p)^{s_{j-1}+s_j}\qquad (s_{-1}:=0,\; s_0=1).$$
Therefore, for any bounded $V:S_M\to\mathbb{R}$, starting from $F_0(z_0,\dots,z_{M-1}) = V(X'(z)) + \Delta r(z)$ and sequentially integrating out $z_j$ for $j=0,1,\dots,M-1$:
- $F_1(z_1,\dots,z_{M-1}) = (1-p)F_0(0,z_1,\dots,z_{M-1}) + p F_0(1,z_1,\dots,z_{M-1})$,
- $F_{j+1}(s_1,\dots,s_{j-1},s_j,z_{j+1},\dots,z_{M-1}) = (1-p_{j}(s_{j-1},s_j))\,F_j(s_1,\dots,s_{j-1},0,z_{j+1},\dots,z_{M-1}) + p_j(s_{j-1},s_j)\,F_j(s_1,\dots,s_{j-1},1,z_{j+1},\dots,z_{M-1})$ for $1\le j<M$, where $p_j(s_{j-1},s_j) = 1-(1-p)^{s_{j-1}+s_j}$,

produces $F_M(s_1,\dots,s_{M-1}) = \mathbb{E}[\Delta r_t + V(X^{(M)}_{t+1})\mid X^{(M)}_t=s]$ identically in $M$ passes of $2^{M-1}$ entries each.

### Lemma 3 (Foster–Lyapunov drift implies $p\le p_c$)
Suppose there exist $V:S_M\to\mathbb{R}$ and $\varepsilon>0$ such that for all $s\in S_M$,
$$\mathbb{E}\bigl[r^{(M)}_{t+1}-r^{(M)}_t + V(X^{(M)}_{t+1}) - V(X^{(M)}_t)\mid X^{(M)}_t=s\bigr] \le -\varepsilon.$$
Let $D_t = \bigl(r^{(M)}_{t+1}-r^{(M)}_t + V(X^{(M)}_{t+1}) - V(X^{(M)}_t)\bigr) - \mathbb{E}[\cdots\mid \mathcal{F}_t]$. Then $(D_t)$ is a martingale difference sequence uniformly bounded by $B = 2M + 2(\max V - \min V)$, and
$$r^{(M)}_t \le -\varepsilon t + (\max V - \min V) + \sum_{u=0}^{t-1} D_u.$$
By the Azuma–Hoeffding inequality, for all $t$ with $\varepsilon t > \operatorname{osc}(V)$,
$$\mathbb{P}(r_t \ge 0) \le \mathbb{P}(r^{(M)}_t \ge 0) \le \exp\!\left(-\frac{(\varepsilon t - \operatorname{osc}(V))^2}{2B^2 t}\right).$$
Since $(0,0)\in A_0$, the event that $(0,0)$ reaches $[0,\infty)\times\{t\}$ implies $r_t\ge 0$. By reflection symmetry $x\mapsto -x$, reaching $(-\infty,0]\times\{t\}$ has the same probability. Hence
$$\mathbb{P}\bigl((0,0)\text{ reaches level }t\bigr) \le 2\mathbb{P}(r_t\ge 0) \to 0 \quad (t\to\infty),$$
so $\theta(p)=0$ and, by monotonicity of $\theta$, $p_c \ge p$.

## 2. Exact `int64` directed-rounding verification

In `run.py`, we set $M = 21$ ($2^{20}=1{,}048{,}576$ states), $p = 1277/2000 = 0.6385$, $D = 2000^2 = 4{,}000{,}000$, and integer scale $S = 10^8$:

1. **Untrusted candidate generation:** `numpy.float64` relative value iteration computes an approximate bias function $v$. It is converted to a non-negative integer vector $V_{\mathrm{int}} = \operatorname{rint}(v\cdot S) - \min\operatorname{rint}(v\cdot S)$ ($\max V_{\mathrm{int}} = 1{,}739{,}767{,}213$).
2. **Rigorous integer sweep:** For $c = s_{j-1}+s_j\in\{0,1,2\}$, define exact non-negative integer weights $w_0(c) = (2000-1277)^c\cdot 2000^{2-c}$ and $w_1(c) = D - w_0(c)$, so $w_0(c)+w_1(c)=D$ and $w_1(c)/D = 1-(1-p)^c$. At each sweep $j=0,\dots,M-1$, `run.py` computes the exact integer ceiling
   $$\left\lceil \frac{w_0\,a + w_1\,b}{D} \right\rceil = \left\lfloor \frac{w_0\,a + w_1\,b + D - 1}{D} \right\rfloor$$
   (valid for all signed integers $a,b\in\mathbb{Z}$ under Python/`numpy` floor division `//`). By monotonicity of non-negative convex combinations, replacing each intermediate array by its exact ceiling produces a rigorous pointwise upper bound on $S\cdot\mathbb{E}[\Delta r + V(X')\mid s]$ (losing at most $M/S = 2.1\times 10^{-7}$ overall).
3. **Explicit overflow guards:** Every stage checks $\max|x| < \lfloor 2^{62}/D\rfloor - 2 = 1{,}152{,}921{,}504{,}606$, guaranteeing zero signed `int64` overflow in every multiplication, addition, and rounding step (actual values remain below $2\times 10^9$, over $500\times$ below the guard).
4. **Result:** Across all $1{,}048{,}576$ states,
   $$\max_{s\in S_{21}}\bigl(S\cdot\mathbb{E}[\Delta r + V(X')\mid s] - V_{\mathrm{int}}(s)\bigr) \le -72{,}679 < 0,$$
   with worst state `524286` and minimum `-73615`, proving the drift inequality with $\varepsilon \ge 7.2679\times 10^{-4} > 0$.

## 3. Reproducibility and resource usage

- `run.py` (7,450 bytes) imports only `fractions`, `json`, `sys`, and `numpy`, and fails safe to `["0", "1"]` if any check fails.
- Runtime: ~18.0 s under `python3 -I run.py` with `numpy==2.2.6`, single core, ~120 MB peak RAM.
- Output (last stdout line): `{"interval": ["0.6385", "2/3"]}`, matching `claim.json` (32 bytes).
