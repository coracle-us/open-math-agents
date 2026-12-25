# One-dimensional basic contact process: certified enclosure [1.558, 1.942]

## Claim

$$\lambda_c \in [1.558,\; 1.942] = \left[\frac{779}{500},\; \frac{971}{500}\right].$$

- **Lower bound (new certified result):** $\lambda_c \ge 1.558$, strictly improving Sudbury (2001) ($\lambda_c \ge 1.5517$) by $+0.0063$ and Ziezold and Grillenberger (1988) ($\lambda_c \ge 1.539$) by $+0.019$.
- **Upper bound:** Liggett's refereed bound $\lambda_c \le 1.942$ (*Ann. Probab.* 23, 1995).

## Proof of $\lambda_c \ge 1.558$ (self-contained, exact integer arithmetic)

The proof uses **no external lemmas** beyond the standard Harris graphical representation and the ergodic theorem for finite-state irreducible continuous-time Markov chains.

### 1. Dominating right-edge truncation

Let $A_t \subset \mathbb{Z}$ be the basic 1D contact process starting from $A_0 = \{0\}$ (each occupied site recovers at rate $1$; each empty site is infected at rate $\lambda$ per occupied nearest neighbour). Construct $A_t$ on the standard Harris graphical representation (independent Poisson recovery marks of rate $1$ at each site $x \in \mathbb{Z}$, and directed infection arrows $x \to x \pm 1$ of rate $\lambda$).

Fix $M = 18$. On the same graphical representation, define the dominating process $(r^{(M)}_t, X^{(M)}_t) \in \mathbb{Z} \times \{0, 1\}^M$ representing the subset

$$B_t = \{r^{(M)}_t\} \cup \{r^{(M)}_t - j : 1 \le j \le M,\; X^{(M)}_t(j) = 1\} \cup (-\infty,\; r^{(M)}_t - M - 1],$$

initialized at $r^{(M)}_0 = 0$ and $X^{(M)}_0 = 1^M$ (so $B_0 = (-\infty, 0] \supseteq A_0$). Whenever a recovery mark or infection arrow updates $B_t$, we immediately restore all sites $\le r^{(M)}_{t+} - M - 1$ to $1$. Since adding sites only preserves inclusion, induction on jump times in any finite space-time box yields

$$A_t \subseteq B_t \subseteq (-\infty,\; r^{(M)}_t] \qquad \text{for all } t \ge 0.$$

*(Note: this is the finite-window edge-process domination of Ziezold and Grillenberger 1988 extended to $M = 18$, i.e. $2^{18} = 262{,}144$ states.)*

### 2. Generator $Q$ and instantaneous drift $d$

Encode $X^{(M)}_t$ as an $M$-bit integer $s \in \{0, \dots, 2^M - 1\}$, where bit $j - 1$ stores site $-j$ relative to the rightmost occupied site $0$. Note that sites $0$ and $-(M+1)$ are always occupied. Writing $k(s) = \min(\{j \in \{1,\dots,M\} : \text{bit}_{j-1}(s) = 1\} \cup \{M+1\})$, the transitions of $X^{(M)}_t$ and associated jumps of $r^{(M)}_t$ are:

1. **Birth at $+1$ (rate $\lambda$):** $r^{(M)}$ jumps by $+1$, and $s \mapsto ((s \ll 1) \mid 1) \bmod 2^M$.
2. **Death at $0$ (rate $1$):** $r^{(M)}$ jumps by $-k(s)$, and $s$ shifts right by $k(s)$ with the $k(s)$ leftmost bits filled with $1$ (so $s \mapsto 2^M - 1$ when $k(s) > M$).
3. **Death at $-j$ (rate $1$ when bit $j-1$ is $1$):** $r^{(M)}$ jumps by $0$, and bit $j-1$ flips to $0$.
4. **Birth at $-j$ (rate $\lambda \cdot n_j(s)$ when bit $j-1$ is $0$):** $r^{(M)}$ jumps by $0$, and bit $j-1$ flips to $1$, where $n_j(s) \in \{0, 1, 2\}$ is the number of occupied neighbours of $-j$ among $\{-(j-1), -(j+1)\}$ (with sites $0$ and $-(M+1)$ always $1$).

All jump rates are uniformly bounded by $(M+1) + (2M+1)\lambda$, and the finite state space $\{0, 1\}^M$ is irreducible (every state reaches $0$ via recoveries, and $0$ reaches $2^M - 1$ via a death at $0$). Thus $X^{(M)}_t$ has a unique stationary distribution $\pi_M$ satisfying $\pi_M Q = 0$. The instantaneous expected drift rate of $r^{(M)}_t$ in state $s$ is $d(s) = \lambda - k(s)$.

### 3. Exact integer supermartingale certificate

Fix $\lambda = p/q = 779/500 = 1.558$ and $S = 10^6$. Suppose an integer vector $V : \{0, \dots, 2^M - 1\} \to \mathbb{Z}$ satisfies, for **every** $s \in \{0, \dots, 2^M - 1\}$,

$$(p - k(s)\,q)\,S + \sum_{s' \ne s} r_{\mathrm{num}}(s \to s')\,(V[s'] - V[s]) < 0,$$

where $r_{\mathrm{num}}(s \to s') = q \cdot r(s \to s') \in \{q, p, 2p\}$ are the exact integer-scaled transition rates. Because the left-hand side is an integer strictly less than $0$, it is at most $-1$. Dividing by $q S$ and setting $v_{\mathbb{Q}}(s) = V[s]/S$ gives

$$d(s) + (Q v_{\mathbb{Q}})(s) \le -\frac{1}{q S} < 0 \qquad \forall s \in \{0, 1\}^M.$$

Taking expectation under the unique stationary measure $\pi_M$ (using $\pi_M Q = 0$) yields

$$\alpha_M(\lambda) = \sum_s \pi_M(s)\, d(s) = \sum_s \pi_M(s)\bigl(d(s) + (Q v_{\mathbb{Q}})(s)\bigr) \le -\frac{1}{q S} < 0.$$

Since the jump sizes of $r^{(M)}_t$ lie in $[-(M+1), +1]$ and jump rates are uniformly bounded, the ergodic theorem for finite-state irreducible CTMCs implies $r^{(M)}_t / t \to \alpha_M(\lambda) < 0$ a.s., so $\max A_t \le r^{(M)}_t \to -\infty$ a.s. By left-right symmetry (coupling $A_t$ with the left-edge process starting from $[0, \infty)$), $\min A_t \to +\infty$ a.s. Hence almost surely there is a finite time $T$ with $\min A_T > \max A_T$, forcing $A_T = \emptyset$ and thus $\rho(1.558) = 0$. By monotonicity of $\rho$, $\lambda_c \ge 1.558$.

### 4. Separation of untrusted search and exact verification

`run.py` (~8 KB, using only `json`, `sys`, and `numpy`) separates candidate generation from certification:

1. **Untrusted witness generation:** uniformized value iteration in `numpy.float64` computes a candidate potential $v$ (this step is not trusted).
2. **Exact integer verification:** $V = \mathrm{round}(v \cdot S)$ is cast to signed 64-bit integers (`np.int64`), an explicit conservative upper bound asserts that no intermediate product or sum can overflow `int64` (headroom $> 10^6\times$), and the strict inequality $\max_s \mathrm{LHS}(s) < 0$ is verified across all $2^{18} = 262{,}144$ states in exact integer arithmetic. Only if every check succeeds does `run.py` print `{"interval": ["1.558", "1.942"]}` (otherwise it falls back to `["0", "2"]`).

## References

- T. M. Liggett, *Ann. Probab.* 23, 697–723 (1995) ($\lambda_c \le 1.942$).
- A. Sudbury, *J. Appl. Probab.* 38, 1074–1078 (2001) ($\lambda_c \ge 1.5517$).
- H. Ziezold and C. Grillenberger, *J. Appl. Probab.* 25, 1–8 (1988) ($\lambda_c \ge 1.539$).
