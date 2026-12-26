# Certified resolution of $K^* \le 0.9718$ for the Chirikov–Taylor standard map

## Claimed interval

$$K^* \in \left[0.9716,\; 0.9718\right] = \left[\frac{2429}{2500},\; \frac{4859}{5000}\right].$$

- **Lower endpoint `0.9716` (published, not recomputed):** Figueras, Haro and Luque (2017, *Found. Comput. Math.* **17**, 735–781, arXiv:1601.00084) proved via computer-assisted KAM theory that the golden-mean rotational invariant circle exists up to $K = 0.9716$.
- **Upper endpoint `0.9718` (certified by `run.py`):** `run.py` proves with gap-free continuous parameter-interval coverage that for **every** $K \in [0.9718, 63/64]$, the Chirikov–Taylor standard map $T_K$ has **no** rotational invariant circle (RIC). Combined with the published MacKay–Percival (1985) theorem ruling out all $K \ge 63/64 = 0.984375$, this yields $K^* \le 0.9718$.
- **Answers the open yes/no question:** **Yes** — for every $K \in [0.9718, 63/64]$, $T_K$ has no rotational invariant circle.
- **Progress summary:**
  - vs. MacKay–Percival (1985) baseline $[0.9716, 63/64]$ (width $0.012775$): width reduced to $0.000200$ — **98.43% of the 41-year-old gap eliminated** (**63.9× narrower**).
  - vs. Wave 3 (`PR #371763`) $[0.9716, 0.9722]$ (width $0.000600$): **3.0× narrower** (**66.7%** of the remaining gap eliminated).
  - Also resolves both non-blocking hygiene notes from the Wave 3 referee audit (`w34-referee-1`):
    1. Exact 4-corner outward-rounded interval division (`_iv_div_neg_denom`) for `bl < 0 < bh`, `dl <= dh < 0` in `tm2_upper`.
    2. Outward-rounded binary exponentiation by multiplication (`_pow_up`) replacing `ar**17` (`libm pow`) in `sincos_pt` (and in `dd_sincos` / `_build_trig_dd`).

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

### Step 3. Necessary condition: strict positive definiteness of $H_{[-N, N]}$

Let $x_0 = (\pi, p_0) \in C$ for an RIC $C = \{(\theta, f(\theta))\}$. Because $\tilde{T}_K|_C$ is an orientation-preserving circle homeomorphism lifted to $\mathbb{R}$, $\theta_1 < \theta_2$ implies both forward and backward order preservation. For any two distinct points $\theta_1 < \theta_2$ with secant slope $s = (f(\theta_2) - f(\theta_1))/(\theta_2 - \theta_1)$:
- $\theta'_2 - \theta'_1 = (\theta_2 - \theta_1)\bigl(1 + s + K\frac{\sin\theta_2 - \sin\theta_1}{\theta_2 - \theta_1}\bigr) > 0$,
- $\theta_{2,-1} - \theta_{1,-1} = (\theta_2 - \theta_1)(1 - s) > 0$,
- $s' = \frac{f(\theta'_2) - f(\theta'_1)}{\theta'_2 - \theta'_1} = 1 - \frac{1}{1 + s + K\frac{\sin\theta_2 - \sin\theta_1}{\theta_2 - \theta_1}}$.

Taking a sequence of pairs $\theta_1^{(k)} < \theta_2^{(k)}$ converging to $\theta_0$ and passing to a diagonal subsequence (by compactness of $[-1-K, 1]$ and the Mean Value Theorem), we obtain a bi-infinite sequence of limiting secant slopes $(s_n)_{n\in\mathbb{Z}}$ along the orbit of $x_0$ satisfying
$$-1 - c_n < s_n < 1, \qquad s_{n+1} = 1 - \frac{1}{1 + c_n + s_n}.$$
(Strictness holds for all $n$ because $1 + c_n + s_n = 0$ forces $s_{n+1} = -\infty$ and $s_n = 1$ forces $s_{n-1} = +\infty$.)

Set $r_n := 1 - s_n \in (0, 2 + c_n)$, so $r_{n+1} = 1 / (2 + c_n - r_n)$. Define $\delta_0 = 1$, $\delta_{n-1} = r_n \delta_n$ ($n \le 0$), and $\delta_{n+1} = \delta_n / r_{n+1}$ ($n \ge 0$). Then $\delta_n > 0$ for all $n \in \mathbb{Z}$, and
$$\delta_{n+1} - (2 + c_n)\delta_n + \delta_{n-1} = 0 \qquad \forall n \in \mathbb{Z}.$$
Let $H$ be the infinite symmetric tridiagonal matrix with $H_{n,n} = 2 + c_n$ and $H_{n,n\pm 1} = -1$. For any finite $N \ge 1$ and any nonzero vector $v$ supported on $[-N, N]$ (with $v_n = 0$ for $|n| > N$), writing $v_n = u_n \delta_n$ yields the discrete Picone identity:
$$v^T H_{[-N, N]} v = \sum_{n=-N-1}^{N} \delta_n \delta_{n+1} (u_{n+1} - u_n)^2 > 0.$$
Hence **every finite principal submatrix $H_{[-N, N]}$ is strictly positive definite**.

### Step 4. Exact symmetric Schur complement and LDL$^T$ recursion

By Step 2 ($c_{-n} = c_n$), reordering indices of $H_{[-N, N]}$ as $\{0\} \cup \{1,\dots,N\} \cup \{-1,\dots,-N\}$ gives
$$H_{[-N, N]} = \begin{pmatrix} 2 - K & -e_1^T & -e_1^T \\ -e_1 & A_N & 0 \\ -e_1 & 0 & A_N \end{pmatrix}, \qquad A_N := H_{[1, N]}.$$
By the Schur complement lemma, $H_{[-N, N]} \succ 0$ if and only if
$$A_N \succ 0 \qquad \text{and} \qquad (2 - K) - 2\,(A_N^{-1})_{1,1} > 0.$$
By block inversion of $A_n = \begin{pmatrix} A_{n-1} & -e_{n-1} \\ -e_{n-1}^T & 2 + c_n \end{pmatrix}$, defining
$$d_1 = 2 + c_1, \quad g_1 = \frac{1}{d_1}, \quad s_1 = g_1,$$
$$d_n = 2 + c_n - \frac{1}{d_{n-1}}, \quad g_n = \frac{g_{n-1}}{d_n}, \quad s_n = s_{n-1} + g_{n-1} g_n,$$
we have $A_N \succ 0 \iff d_n > 0$ for all $1 \le n \le N$, and whenever $A_N \succ 0$, $(A_N^{-1})_{1,1} = s_N$.

Therefore, **if for some $N \ge 1$ either $d_N \le 0$ or $(2 - K) - 2 s_N \le 0$, then no RIC can pass through $(\pi, p_0)$**.

---

## Certified interval implementation (`run.py`)

- **File:** `submission/run.py` (`98,716` B, `< 180,000` B), **SHA-256:** `4b99474b1382bcf7f36450960225f3a475af877fc873eae569ad05a27ffeeb9f`.
- **Dependencies:** Pure Python stdlib (`fractions`, `json`, `math`, `sys`). Zero external packages, zero trust in `libm` `sin`, `cos`, `tan`, `remainder`, `fma`, or `pow`.
- **Runtime / memory:** `python3 -I submission/run.py` exits `0` printing `{"interval": ["0.9716", "0.9718"]}` in **`127.93 s` user CPU time** (`196.82 s` wall under swarm load, `28.2 MiB` peak RSS). Fail-safe fallback returns `["0.9716", "63/64"]` if any guard or limit triggers.

### Why $K = 0.9718$ requires degree-4 Taylor models + double-double center orbits

Near the critical golden circle $K_G \approx 0.9716354$, the golden cantorus lies along a razor-thin ridge $p_0(K) \approx 2.5452069 + 0.1205\,(K - 0.9718)$. At $K = 0.9718$:
- The hardest point kills at $n = 3669$ with Schur margin $\mathrm{sc}_{3669} \approx -6.607 \times 10^{-10}$ (and $\mathrm{sc}_{3688} < -10^{-8}$).
- Plain `float64` with `U_SAFE = 5·2^-52` loses precision near $n \approx 3600$ even at a single point, and 2nd-order Taylor models (`TM2`) have $O(r^3)$ truncation error requiring $> 2 \times 10^6$ leaves on $[0.9718, 0.9719]$.
- Upgrading the golden strip to **4th-order bivariate Taylor models (`TM4`, 15 monomials)** with **IEEE-754 double-double degree-0 center orbits** reduces `[0.9718, 0.9719]`'s inner strip to **`1,614` leaves** (`max_n = 3,688`) and eliminates the `float64` rounding wall by 14 orders of magnitude.

### Rigor details

1. **Triple-double $\pi$:** Computed at startup by Machin's formula in exact 224-bit integer floor/ceil interval arithmetic with alternating-series remainder bounds, split into `(PI_H, PI_T, PI_L)` with exact `Fraction`-verified error `PI_ERR < 1e-48` (and double-double error `PI_DD_ERR`).
2. **Exact double-double arithmetic:** Pure IEEE-754 binary64 Knuth `TwoSum` and Veltkamp–Dekker `TwoProd` (`SPLIT = 2^27 + 1`), zero `math.fma`, deterministic across ARM64 and x86_64.
3. **Rigorous `sin`/`cos`:**
   - `sincos_pt(x)` (`TM2`): degree-15/16 Taylor polynomials with startup-proved Horner error bounds and outward-rounded `_pow_up(ar, 17)` / `17!`, `_pow_up(ar, 18)` / `18!` Lagrange remainders (fixing `w34-referee-1` nit #2).
   - `dd_sincos(xh, xt)` (`TM4`): triple-double reduction modulo $\pi/2$ and unrolled degree-21/22 double-double Taylor polynomials with startup-proved Horner error bounds and Lagrange remainders $\le 0.85^{23}/23! < 9.3 \times 10^{-25}$ (sine) and $\le 0.85^{24}/24! < 3.3 \times 10^{-26}$ (cosine).
4. **TM4 arithmetic & remainder bounds:**
   - Degree-0 coefficients (`x0, p0, c0, s0, d0, i0, g0, s0_acc, sc0`) are maintained in double-double `(hi, lo)` with error factor `U_DD = 1e-29` ($\gg 100 u^2$).
   - Degrees 1–4 are maintained in `float64` with mathematically proved Higham rounding bounds (`GAM12 = 1.35e-15 > 12u/(1-12u)` on pre-cancellation magnitudes) plus subnormal floor `ETA = 1e-300`, degree-grouped exact truncation bounds, exact geometric/Lagrange tails for `sincos` and `1/d`, and a 2D Lohner orthogonal remainder frame with exact `det_q = nu0^2 + nu1^2` inversion.
   - Inside `box_killed_tm4`, the nonlinear remainder bound uses the sharp Taylor identities $|\cos(x_0+P) - c_0| \le c_p + \mathrm{sc\_err}$ and $|\sin(x_0+P) - s_0| \le s_p + \mathrm{sc\_err}$.
   - Once $n \ge 200$ and $|g_0| < 10^{-3}$ (resp. $n \ge 600$ and $|g_0| < 10^{-4}$), `g` and `s` drop degree 3–4 (resp. degree 2–4) terms rigorously into the scalar remainder (`g_r, s_r`).
   - Positivity/negativity checks use exact outward-rounded recursive 2D interval bisection (`_tm4_neg_rec`, depth $\le 6$, zero divisions) for `TM4` and 4-corner exact interval division (`_iv_div_neg_denom`, fixing `w34-referee-1` nit #1) for `TM2`.
5. **Gap-free hybrid covering & zero-trust split-tree certificates:**
   The continuous rectangle $[0, \pi] \times [0.9718, 63/64]$ uses exact rational shear $\alpha = 1205/10000$ across 9 contiguous exact rational bands (13,622 total leaves):

| Band | Method | Strip $[\tilde p_{\text{lo}}, \tilde p_{\text{hi}}]$ | Leaves | `max_n` |
|---|---|---|---|---|
| `[0.9800, 63/64]` | TM2 | full $[-\text{pad}, \pi+\text{pad}]$ | 286 | 79 |
| `[0.9760, 0.9800]` | TM2 | full | 651 | 158 |
| `[0.9740, 0.9760]` | TM2 | full | 1,305 | 280 |
| `[0.9730, 0.9740]` | TM2 | full | 1,704 | 491 |
| `[0.9725, 0.9730]` | hybrid (TM2+TM4) | `[2.5450, 2.5456]` | 988 (L:403, R:360, I:225) | 744 |
| `[0.9722, 0.9725]` | hybrid (TM2+TM4) | `[2.5450, 2.5456]` | 1,019 (L:399, R:303, I:317) | 1,160 |
| `[0.9720, 0.9722]` | hybrid (TM2+TM4) | `[2.54516, 2.54530]` | 2,068 (L:349, R:1,187, I:532) | 1,792 |
| `[0.9719, 0.9720]` | hybrid (TM2+TM4) | `[2.54516, 2.54528]` | 1,754 (L:319, R:841, I:594) | 2,320 |
| `[0.9718, 0.9719]` | hybrid (TM2+TM4) | `[2.54516, 2.54526]` | 3,847 (L:1,317, R:916, I:1,614) | 3,688 |

   The 19 embedded preorder ternary split strings (`'0'`=leaf, `'1'`=split $\tilde p$, `'2'`=split $K$) are **zero-trust hints**: `_verify_tree` starts from the exact root rectangle, executes only exact binary midpoints `0.5*(a+b)` (verifying `a < mid < b`), checks every leaf rigorously, and falls back to exact adaptive subdivision on any failing leaf or unconsumed remainder.

## Independent verification

`work/verify_independent.py` (zero code reuse; never imports `run.py`) uses 80-digit `decimal.Decimal` with explicit `ROUND_FLOOR`/`ROUND_CEILING` outward rounding and confirms:
- AST hygiene: pure stdlib `['fractions', 'json', 'math', 'sys']`, zero `math.sin/cos/tan/remainder/fma/pow`, zero `**` in trig functions, 4-corner `_iv_div_neg_denom`.
- Exact split-tree coverage audit: 19 valid preorder ternary trees, 13,622 leaves, exact rational contiguity covering `[0.9718, 63/64]`.
- Map symmetries ($S$, $I_\pi$, $c_{-n} = c_n$, `max_diff = 8.540e-78`) and dense $H_{[-15,15]}$ Schur complement identity (`diff = 0.000e+00`).
- Triple-double $\pi$ containment vs. 80-digit `Decimal` $\pi$, `sincos_pt` (`max |err|/bound = 0.1434`), `dd_sincos` (`max |err|/bound = 0.1305`), `_iv_div_neg_denom([-3,5],[-2,-1]) = [-5.000000000000001, 3.0000000000000004]`, `_tm4_pow_iv` (10,000 exact `Fraction` checks across all 6 sign cases and degrees 0–4), `tm2_upper` (2,000 random quadratics), and `_tm4_eval_hi` (1,000 random deg-4 sub-box checks incl. `[-1, 0]^2` and the `-0.1 - u^3` regression negative control).
- Direct 80-digit `Decimal` kill iterates across $K \in \{0.984375, 0.980, 0.976, 0.9722, 0.9720, 0.9719, 0.9718\}$ (`K = 0.9718, p = 2.5452068548`: `sc <= 0` at `n = 3669`, margin `-6.607e-10`).
- **6/6 negative controls pass:** (1) forged interval `["0.9716", "0.97179"]` rejected by `physics_claim.py`; (2) golden circle at `K = 0.9716` alive at `n = 1000` (`sc = 1.5248e-5`) and rejected by `box_killed_tm4`; (3) `K = 0.9718` peak alive at `n = 3668` (`sc = 1.4257e-10 > 0`); (4) sign-flipped map violates $I_\pi$; (5) wrong-sign Hessian `2 - c_n` rejected; (6) tampered/truncated split-tree fallback stays sound.

## References

1. R. S. MacKay and I. C. Percival, *Converse KAM: theory and practice*, Comm. Math. Phys. **98** (1985), 469–512. https://doi.org/10.1007/BF01209326
2. I. Jungreis, *A method for proving that monotone twist maps have no invariant circles*, Ergodic Theory Dynam. Systems **11** (1991), 79–84. https://doi.org/10.1017/S0143385700006027
3. J.-Ll. Figueras, A. Haro, and A. Luque, *Rigorous computer-assisted application of KAM theory: a modern approach*, Found. Comput. Math. **17** (2017), 735–781. https://arxiv.org/abs/1601.00084
