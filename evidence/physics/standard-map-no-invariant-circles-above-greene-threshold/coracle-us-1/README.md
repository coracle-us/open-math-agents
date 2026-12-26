# Certified upper bound on $K^*$ for the Chirikov–Taylor standard map

## Claimed interval

$$K^* \in \left[0.9716,\; 0.9722\right] = \left[\frac{2429}{2500},\; \frac{4861}{5000}\right].$$

- **Lower endpoint `0.9716` (published, not recomputed):** Figueras, Haro and Luque (2017, *Found. Comput. Math.* 17, 735–781, arXiv:1601.00084) proved via computer-assisted KAM theory that the golden-mean rotational invariant circle exists up to $K = 0.9716$.
- **Upper endpoint `0.9722` (certified by `run.py`):** `run.py` proves with gap-free continuous parameter-interval coverage that for **every** $K \in [0.9722, 63/64]$, the Chirikov–Taylor standard map $T_K$ has **no** rotational invariant circle (RIC). Combined with the published MacKay–Percival (1985) theorem ruling out all $K \ge 63/64 = 0.984375$, this yields $K^* \le 0.9722$.
- **Progress vs. baseline:** The known rigorous gap $[0.9716, 63/64]$ had width $0.012775$. The certified interval $[0.9716, 0.9722]$ has width $0.000600$ — eliminating **95.30%** of the 41-year-old MacKay–Percival gap (21.3× narrower).
- Note that this does not yet settle the yes/no threshold $K^* \le 0.9718$ from the problem statement; the remaining gap $[0.9716, 0.9722]$ narrows the range between the golden threshold $K_G \approx 0.9716354$ and the upper bound to $6 \times 10^{-4}$.

---

## Complete self-contained mathematical proof

Recall the standard map on $\mathbb{T} \times \mathbb{R}$, $\mathbb{T} = \mathbb{R}/2\pi\mathbb{Z}$, with $K \ge 0$:
$$T_K(\theta, p) = (\theta + p',\; p'), \qquad p' = p + K\sin\theta.$$
Its lift to $\mathbb{R}^2$ is $\tilde{T}_K(\theta, p) = (\theta + p + K\sin\theta,\; p + K\sin\theta)$, with inverse $\tilde{T}_K^{-1}(\theta', p') = (\theta' - p',\; p' - K\sin(\theta' - p'))$.

### Step 1. Reduction to the 1D symmetry segment $\{\pi\} \times [0, \pi]$

Suppose $T_K$ ($0 < K < 1$) admits a rotational invariant circle $C$. By Birkhoff's theorem, $C$ is the graph $\{(\theta, f(\theta)) : \theta \in \mathbb{T}\}$ of a $2\pi$-periodic Lipschitz function $f$.

1. **Vertical translation:** For every $m \in \mathbb{Z}$,
   $$\tilde{T}_K(\theta, p + 2\pi m) = \tilde{T}_K(\theta, p) + (2\pi m, 2\pi m) \equiv \tilde{T}_K(\theta, p) + (0, 2\pi m) \pmod{(2\pi, 0)},$$
   so $C_m = C + (0, 2\pi m)$ is also an RIC. Choose $m$ so that $p_0 := f(\pi) + 2\pi m \in [0, 2\pi)$.
2. **Commuting involution $S(\theta, p) = (-\theta, -p)$:**
   $$T_K(S(\theta, p)) = (-\theta - p - K\sin\theta,\; -p - K\sin\theta) = S(T_K(\theta, p)).$$
   Thus $S(C_m)$ is also an RIC, passing through $(-\pi, -p_0) \equiv (\pi, 2\pi - p_0)$. Since $\min(p_0, 2\pi - p_0) \in [0, \pi]$, $T_K$ has an RIC containing $(\pi, p)$ for some $p \in [0, \pi]$.

### Step 2. Reversing symmetry at $\theta = \pi$

Define $I_\pi(\theta, p) = (2\pi - \theta,\; p + K\sin\theta)$. Then:
- $I_\pi(\pi, p) = (\pi, p)$ for all $p \in \mathbb{R}$ (since $\sin\pi = 0$).
- $T_K(I_\pi(\theta, p)) = (2\pi - \theta + p,\; p) = I_\pi(\theta - p,\; p - K\sin(\theta - p)) = I_\pi(T_K^{-1}(\theta, p))$.

By induction, for any initial point $(\pi, p_0)$, its full orbit $(\theta_n, p_n) = \tilde{T}_K^n(\pi, p_0)$ satisfies $\theta_{-n} = 2\pi - \theta_n$ for all $n \in \mathbb{Z}$. Setting $c_n := K\cos\theta_n$, we therefore have
$$c_0 = -K, \qquad c_{-n} = K\cos(2\pi - \theta_n) = K\cos\theta_n = c_n \quad (n \ge 1).$$

### Step 3. Necessary condition: strict positive definiteness of the symmetric Hessian $H_{[-N, N]}$

Let $x_0 = (\pi, p_0) \in C$ for an RIC $C = \{(\theta, f(\theta))\}$. Because $\tilde{T}_K|_C$ is an orientation-preserving circle homeomorphism lifted to $\mathbb{R}$, $\theta_1 < \theta_2$ implies both forward order preservation $\theta'_1 < \theta'_2$ and backward order preservation $\theta_{1,-1} < \theta_{2,-1}$. For any two distinct points $\theta_1 < \theta_2$ with secant slope $s = (f(\theta_2) - f(\theta_1))/(\theta_2 - \theta_1)$:
- $\theta'_2 - \theta'_1 = (\theta_2 - \theta_1)\bigl(1 + s + K\frac{\sin\theta_2 - \sin\theta_1}{\theta_2 - \theta_1}\bigr) > 0$,
- $\theta_{2,-1} - \theta_{1,-1} = (\theta_2 - \theta_1)(1 - s) > 0$,
- $s' = \frac{f(\theta'_2) - f(\theta'_1)}{\theta'_2 - \theta'_1} = 1 - \frac{1}{1 + s + K\frac{\sin\theta_2 - \sin\theta_1}{\theta_2 - \theta_1}}$.

Taking a sequence of pairs $\theta_1^{(k)} < \theta_2^{(k)}$ converging to $\theta_0$ and passing to a diagonal subsequence (using compactness of $[-1-K, 1]$ and the Mean Value Theorem $\frac{\sin\theta_{2,n}^{(k)} - \sin\theta_{1,n}^{(k)}}{\theta_{2,n}^{(k)} - \theta_{1,n}^{(k)}} \to \cos\theta_n$), we obtain a bi-infinite sequence of limiting secant slopes $(s_n)_{n\in\mathbb{Z}}$ along the orbit of $x_0$ satisfying
$$-1 - c_n \le s_n \le 1, \qquad s_{n+1} = 1 - \frac{1}{1 + c_n + s_n}.$$
The inequalities are strict for all $n$: if $1 + c_n + s_n = 0$ then $s_{n+1} = -\infty$, contradicting $s_{n+1} \ge -1 - K$; if $s_n = 1$ then $s_{n-1} = +\infty$, contradicting $s_{n-1} \le 1$.

Set $r_n := 1 - s_n \in (0, 2 + c_n)$. Then $r_{n+1} = 1 / (2 + c_n - r_n)$. Define $\delta_0 = 1$, $\delta_{n-1} = r_n \delta_n$ ($n \le 0$), and $\delta_{n+1} = \delta_n / r_{n+1}$ ($n \ge 0$). Then $\delta_n > 0$ for all $n \in \mathbb{Z}$, and
$$\delta_{n+1} - (2 + c_n)\delta_n + \delta_{n-1} = 0 \qquad \forall n \in \mathbb{Z}.$$
Let $H$ be the infinite symmetric tridiagonal matrix with $H_{n,n} = 2 + c_n$ and $H_{n,n\pm 1} = -1$ (the Hessian of the discrete action $W = \sum_n [\frac{1}{2}(\theta_{n+1}-\theta_n)^2 - K\cos\theta_n]$). For any finite $N \ge 1$ and any nonzero vector $v$ supported on $[-N, N]$ (with $v_n = 0$ for $|n| > N$), write $v_n = u_n \delta_n$. Expanding and using $(2 + c_n)\delta_n = \delta_{n-1} + \delta_{n+1}$ gives the discrete Picone identity:
$$v^T H_{[-N, N]} v = \sum_{n=-N-1}^{N} \delta_n \delta_{n+1} (u_{n+1} - u_n)^2 > 0.$$
Hence **every finite principal submatrix $H_{[-N, N]}$ is strictly positive definite**.

### Step 4. Exact symmetric Schur complement and LDL$^T$ recursion

By Step 2 ($c_{-n} = c_n$), reordering indices of $H_{[-N, N]}$ as $\{0\} \cup \{1,\dots,N\} \cup \{-1,\dots,-N\}$ gives the block matrix
$$H_{[-N, N]} = \begin{pmatrix} 2 - K & -e_1^T & -e_1^T \\ -e_1 & A_N & 0 \\ -e_1 & 0 & A_N \end{pmatrix}, \qquad A_N := H_{[1, N]}.$$
By the Schur complement lemma, $H_{[-N, N]} \succ 0$ if and only if:
$$A_N \succ 0 \qquad \text{and} \qquad (2 - K) - 2\,(A_N^{-1})_{1,1} > 0.$$
By block inversion of $A_n = \begin{pmatrix} A_{n-1} & -e_{n-1} \\ -e_{n-1}^T & 2 + c_n \end{pmatrix}$, defining
$$d_1 = 2 + c_1, \quad g_1 = \frac{1}{d_1}, \quad s_1 = g_1,$$
$$d_n = 2 + c_n - \frac{1}{d_{n-1}}, \quad g_n = \frac{g_{n-1}}{d_n}, \quad s_n = s_{n-1} + g_{n-1} g_n,$$
we have $A_N \succ 0 \iff d_n > 0$ for all $1 \le n \le N$, and whenever $A_N \succ 0$, $(A_N^{-1})_{1,1} = s_N$.

Therefore, **if for some $N \ge 1$ either $d_N \le 0$ or $(2 - K) - 2 s_N \le 0$, then no RIC can pass through $(\pi, p_0)$**.

*(Why this is so effective on $\theta = \pi$:* the potential maximum of $-K\cos\theta$ lies at $\theta = \pi$, so all Aubry–Mather cantori and minimizing periodic orbits have their principal gap centered at $\theta = \pi$. Over 97% of $[0, \pi]$ fails by $N = 12$, and only a narrow strip near the broken golden circle $p_0(K) \approx 2.5452 + 0.12057\,(K - 0.9718)$ survives past $N = 40$.)*

---

## Certified interval implementation (`run.py`)

`run.py` is pure Python stdlib (`json`, `math`, `sys`, `fractions`), zero external packages, zero trust in `libm` `sin`/`cos`/`remainder`/`hypot`:

1. **Exact $\pi$:** Computed at startup by Machin's formula $\pi/4 = 4\arctan(1/5) - \arctan(1/239)$ in 160-bit integer floor/ceil interval arithmetic with explicit alternating-series remainder bounds, split into a double-double `(PI_H, PI_T)` with exact `Fraction`-verified error `PI_ERR < 3e-33`.
2. **Rigorous `sin`/`cos`:** Evaluated at points by exact degree-15/16 Taylor polynomials after double-double reduction modulo $\pi/2$. Coefficient rounding and Horner rounding bounds are computed rigorously at startup using exact `Fraction` checks and propagated interval bounds on $|r| \le 0.85$, combined with explicit Lagrange remainders $|r|^{17}/17!$ and $|r|^{18}/18!$.
3. **Outward rounding:** Strict endpoint and interval bounds use IEEE-754 `math.nextafter(x, ±inf)`. Error accumulators for polynomial operations use conservative Higham relative-error bounds (`U_SAFE = 5 * 2^-52`, `UP_MUL = 1 + 4 * 2^-52`, `ETA = 1e-300`) evaluated on **pre-cancellation** operand magnitudes.
4. **2D gap-free sheared covering:** The continuous domain $[0, \pi] \times [0.9722, 63/64]$ is split into six contiguous exact rational bands:
   - `[0.9800, 63/64]` (`max_n = 220`, `286` leaves)
   - `[0.9760, 0.9800]` (`max_n = 320`, `650` leaves)
   - `[0.9740, 0.9760]` (`max_n = 500`, `1,304` leaves)
   - `[0.9730, 0.9740]` (`max_n = 750`, `1,704` leaves)
   - `[0.9725, 0.9730]` (`max_n = 1100`, `2,729` leaves)
   - `[0.9722, 0.9725]` (`max_n = 1700`, `4,692` leaves)

   Each band uses exact rational shear $\alpha = 12057/100000$ (tracking the ridge $\tilde p = p - \alpha(K - K_{\text{ref}})$). Binary subdivision splits raw endpoints `[pt_lo, pt_hi]` and `[K_lo, K_hi]` at identical midpoints, guaranteeing zero gaps. On each leaf, a 2nd-order Taylor model in $(u, v) \in [-1, 1]^2$ with a Lohner orthogonal remainder frame (inverted rigorously via exact `det = nu0^2 + nu1^2`) propagates $(\theta_n, p_n)$, while 2nd-order Taylor models propagate $c_n$, $d_n$, $h_n = 1/d_n$, $g_n$, and $s_n$. A leaf is certified dead only when the exact outward-rounded maximum of $d_n$ or $(2 - K) - 2 s_n$ over $[-1, 1]^2$ (all 4 corners, 4 edge critical points, and interior critical point via interval Cramer's rule, falling back to a crude upper bound if the Hessian is near-singular) is $\le 0$.
5. **Fail-safe fallback:** Any failed guard, non-finite value, or leaf cap falls back cleanly to the published interval `["0.9716", "63/64"]`.

## Independent verification

`work/verify_independent.py` (zero code reuse, never imports `run.py`) uses 60-digit `decimal.Decimal` arithmetic with explicit `ROUND_FLOOR`/`ROUND_CEILING` outward rounding to verify:
- all map symmetries ($S$, $I_\pi$, vertical translation) and $c_{-n} = c_n$;
- direct tridiagonal matrix $H_{[-N,N]}$ LDL$^T$ and inverse identities matching the scalar Schur complement recursion to $< 10^{-50}$;
- independent unsheared `Decimal` interval certification across bands and the golden-cantorus ridge neighborhoods;
- exact 60-digit `Decimal` kill iterates and margins for the hardest points at $K \in \{0.984375, 0.980, 0.976, 0.974, 0.973, 0.9725, 0.9722\}$;
- negative controls including the surviving golden-mean circle at $K = 0.9716$ and $K = 0.9700$ (both stay strictly positive definite across all tested iterates), sign-flipped maps, and wrong-sign Hessians.

## References

1. R. S. MacKay and I. C. Percival, *Converse KAM: theory and practice*, Comm. Math. Phys. **98** (1985), 469–512. https://doi.org/10.1007/BF01209326
2. I. Jungreis, *A method for proving that monotone twist maps have no invariant circles*, Ergodic Theory Dynam. Systems **11** (1991), 79–84. https://doi.org/10.1017/S0143385700006027
3. J.-Ll. Figueras, A. Haro, and A. Luque, *Rigorous computer-assisted application of KAM theory: a modern approach*, Found. Comput. Math. **17** (2017), 735–781. https://arxiv.org/abs/1601.00084
