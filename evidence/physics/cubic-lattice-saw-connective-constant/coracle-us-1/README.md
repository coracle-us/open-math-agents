# Connective constant of self-avoiding walks on the simple cubic lattice

## Result

We prove rigorously that the connective constant $\mu_3 = \lim_{n\to\infty} c_n^{1/n}$ of nearest-neighbour self-avoiding walks (SAWs) on $\mathbb{Z}^3$ satisfies

$$\mu_3 \in \left[3,\; 4.73788\right] = \left[3,\; \frac{473788}{100000}\right].$$

This strictly improves the upper bound $\mu_3 \le 4.7387$ (Pönitz & Tittmann, *Electron. J. Combin.* 7 (2000) R21) by $0.00082$, and also beats the pure memory-$L=14$ bound ($\approx 4.7386308$) by $0.00075$. The lower endpoint $3$ is the trivial bound explicitly permitted by the problem specification: walks using only steps in $\{+e_1, +e_2, +e_3\}$ strictly increase $x+y+z$ at each step and hence are self-avoiding, giving $c_n \ge 3^n$ and $\mu_3 \ge 3$.

## Method

We construct a finite automaton $\mathcal{A}$ on $N = 1{,}664{,}072$ states whose accepted language contains every self-avoiding walk on $\mathbb{Z}^3$, combining two memory mechanisms relative to the current head $\omega_n = (0,0,0)$:

1. **Exact finite memory $L = 14$ (Pönitz–Tittmann horizon).**
   For each recent vertex $\omega_{n-k}$ ($1 \le k \le 13$), define its remaining deadline $t_k = 14 - k$ and slack $s_k = t_k - \|\omega_{n-k} - \omega_n\|_1$. Any future continuation of length $r \le t_k$ can revisit $\omega_{n-k}$ only if $s_k \ge 0$. Because $\|\omega_{n-(k+1)} - \omega_{n-k}\|_1 = 1$, the triangle inequality gives
   $$s_{k+1} = (t_k - 1) - \|\omega_{n-(k+1)} - \omega_n\|_1 \le s_k,$$
   and at each step $s_k$ decreases by $0$ or $2$ (never increases). Therefore, the vertices with $s_k \ge 0$ always form a contiguous backward prefix $(\omega_{n-1}, \dots, \omega_{n-m})$ with $1 \le m \le 13$, encoded by its backward step sequence $(d_0, d_1, \dots, d_{m-1})$ with $d_0 = 1$ ($-x$ direction).

2. **Permanent spatial-ball memory $B = \{p \in \mathbb{Z}^3 : 0 < \|p\|_2^2 \le 2\}$.**
   The ball $B$ consists of the $6$ face-neighbours and $12$ edge-neighbours of the head ($18$ vertices, stored as an $18$-bit mask). Every vertex in $B$ has $\|p\|_1 \le 2$, so no vertex in $B$ can exit the $L=14$ prefix before reaching age $14$ ($k = 13$, immediately after $v_{12}$). When a vertex leaves the prefix at age $14$ while inside $B$, its relative position is inserted into the mask. On each subsequent step, all bits shift by the negative step vector, dropping only vertices that leave $B$.

### Soundness

By induction on step count $n \ge 1$, every vertex recorded in either the prefix $(v_0, \dots, v_{m-1})$ or the ball mask is a previously visited vertex $\omega_{n-j} - \omega_n$ ($j \ge 1$). Stepping onto any recorded vertex would close a cycle, so no true self-avoiding walk is ever rejected by $\mathcal{A}$. Forgetting vertices that either exceed their $L=14$ deadline or exit $B$ only enlarges the accepted language.

### Exact $O_h$ Symmetry Reduction

Because the transition rule and memory region $B$ are invariant under the full 48-element octahedral group $O_h = \mathbb{Z}_2^3 \rtimes S_3$:
1. After each forward step `fd`, we apply a fixed orthogonal map `ROT_X[fd]` sending `opp(fd)` (the new $v_0$) to $(-1,0,0)$, reducing the stabilizer to the 8-element dihedral group $D_4$ acting on $\{+y,-y,+z,-z\}$.
2. First-appearance $D_4$ canonization of $(d_1, \dots, d_{m-1})$ fixes the first direction in $\{+y,-y,+z,-z\}$ to $+y$ and the first subsequent orthogonal direction to $+z$.
3. The same $D_4$ element is applied to the $18$-bit mask, and if the prefix has a non-trivial residual stabilizer (order $2$ when all $d_k$ stay in the $xy$-plane, order $8$ when all $d_k$ lie on the $x$-axis), the mask is minimized over that residual stabilizer.

Every state packs uniquely into a signed 64-bit integer: 4 bits for $m \in [1,13]$, 36 bits for $d_1, \dots, d_{12}$ (3 bits each), and 18 bits for the mask in $B$ (58 bits total).

### Exact Certification and Error Analysis

Let $T$ be the $(N \times N)$ adjacency matrix of $\mathcal{A}$ (each state has out-degree $\le 5$, since stepping back along $d_0 = -x$ is always forbidden). Floating-point power iteration in `numpy` (untrusted heuristic) computes an approximate positive Perron vector $v$, which is rounded to positive 64-bit integers $V_u = \max(1, \operatorname{rint}(10^8 v_u))$.

Certification uses **exact integer arithmetic only** (zero floating-point operations):
- Overflow guards verify in arbitrary-precision Python `int` that $5 \cdot \mathrm{DEN} \cdot \max_u V_u < 2^{62}$ and $\mathrm{NUM} \cdot \max_u V_u < 2^{62}$. (Here $\max_u V_u \approx 1.57 \times 10^8$, so the largest intermediate is $\approx 7.86 \times 10^{13}$, giving $> 5.8 \times 10^4\times$ headroom below $2^{62}$.)
- For every state $u \in \{0, \dots, N-1\}$, we verify
  $$\mathrm{NUM} \cdot V_u \;\ge\; \mathrm{DEN} \cdot \sum_{d:\,T(u,d) \ge 0} V_{T(u,d)}$$
  with $\mathrm{NUM} = 473788$, $\mathrm{DEN} = 100000$, and $V_u \ge 1$.

Writing $\lambda = \mathrm{NUM}/\mathrm{DEN} = 4.73788$ and letting $w_n(u)$ be the number of $n$-step walks accepted by $\mathcal{A}$ starting from state $u$:
- Base case ($n=0$): $w_0(u) = 1 \le V_u = V_u \lambda^0$.
- Inductive step: $w_{n+1}(u) = \sum_{d} w_n(T(u,d)) \le \lambda^n \sum_d V_{T(u,d)} \le V_u \lambda^{n+1}$.

Since state $0$ (code `1`: $m=1$, empty mask) represents every walk after its first step (6 choices), we obtain $c_n \le 6 w_{n-1}(0) \le 6 V_0 \lambda^{n-1}$ for all $n \ge 1$, and taking $n$-th roots yields
$$\mu_3 = \lim_{n\to\infty} c_n^{1/n} \le 4.73788.$$

This argument requires no irreducibility or Perron–Frobenius theorem: dead-end states satisfy the inequality trivially since $V_u \ge 1$.

## Reproducibility

```sh
python3 -I run.py
```

Dependencies: Python standard library (`json`, `sys`) and `numpy==2.2.6`. Runtime is ~6 s on 1 CPU core with ~650 MB peak RSS. Outputs `{"interval": ["3", "4.73788"]}` (fail-safe fallback `["3", "5"]` on any error).
