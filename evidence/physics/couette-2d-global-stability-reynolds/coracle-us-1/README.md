# Certified Global Stability of 2D Plane Couette Flow for $Re \in (0, 200]$

**Problem:** `couette-2d-global-stability-reynolds` (`verify: certified`)
**Claimed enclosure:** $\kappa(1659/1000) = 1/Re_G(1659/1000) \in \left[0,\; \frac{1}{200}\right]$

This submission proves unconditionally that the laminar plane Couette flow $U(x, y) = (y, 0)$ on the 2D periodic channel $\Omega = \mathbb{T}_L \times (-1/2, 1/2)$ with exact period $L = 1659/1000$ is globally asymptotically stable in $L^2(\Omega)$ at **every** Reynolds number $Re \in (0, 200]$ (in the full-gap, full-velocity-difference convention $Re = 1/\nu$, i.e. $4\times$ the half-gap convention).

This strictly improves the best known certified lower bound
$$R_* = \frac{988195325247479364697}{5 \times 10^{18}} \approx 197.6390650$$
(Zhang, Zenodo `10.5281/zenodo.24031059`, Nov 2026) by **+2.36**, Orr's classical energy threshold $Re_E \approx 177.2141904$ by **+22.79**, and the non-rigorous three-parameter optimization $Re \le 197.3$ of Darrow–Carlson–Goluskin (JFM 2026, arXiv:2606.18232) by **+2.70**.

---

## 1. Governing Equations and Normalization

Perturbations $u = (u_1, u_2)$ about $U = (y, 0)$ satisfy the incompressible 2D Navier–Stokes equations on $\Omega = \mathbb{T}_L \times (-1/2, 1/2)$:
$$\partial_t u + y\,\partial_x u + (u_2, 0) + (u\cdot\nabla)u = -\nabla p + \nu \Delta u, \qquad \nabla\cdot u = 0, \qquad u\big|_{y=\pm 1/2} = 0,$$
with $u$ $L$-periodic in $x$ and $\nu = 1/Re > 0$. We rescale the wall-normal coordinate to $z = 2y \in [-1, 1]$ ($dy = dz/2$, $\partial_y = 2\partial_z$). For each streamwise harmonic $k \ge 1$ with wavenumber $\alpha_k = 2\pi k / L = 2\beta_k$ ($\beta_k = \pi k / L$), a real divergence-free mode is represented via a complex streamfunction $\psi_k(z) \in H_0^2(-1, 1)$:
$$u_k(x, y) = 2\operatorname{Re}\!\left(e^{i\alpha_k x}\big(\partial_y\psi_k,\, -i\alpha_k\psi_k\big)\right) = 2\operatorname{Re}\!\left(e^{2i\beta_k x}\big(2\psi_k'(z),\, -2i\beta_k\psi_k(z)\big)\right).$$
Define the kinetic energy $E(u) = \frac{1}{2}\|u\|_{L^2(\Omega)}^2$, dissipation $D(u) = \|\nabla u\|_{L^2(\Omega)}^2$, and production $P(u) = -\int_\Omega u_1 u_2\,dx\,dy$. Using the complex mode scaling $\|\hat{u}_k\|_{L^2(\Omega)}^2 = 2 E_k$ (matching the real $k$-th harmonic energy contribution $E = \sum_{k=0}^\infty E_k$):
$$D_k = 8 \int_{-1}^{1} |\omega_k(z)|^2\,dz, \qquad \omega_k := (D^2 - \beta_k^2)\psi_k, \qquad 2E_k = 2\int_{-1}^{1} \big(|\psi_k'|^2 + \beta_k^2|\psi_k|^2\big)\,dz.$$
For the streamwise-mean mode $k = 0$, $u_0 = (u_{0,1}(y), 0)$ is expanded in the $L^2([-1/2, 1/2])$-orthonormal Dirichlet basis $g_r(y) = \sqrt{2/L}\sin(r\pi(y+1/2))$ ($r \ge 1$), splitting into even ($0^e$, $r$ odd) and odd ($0^o$, $r$ even) parts with $D_{0,r} = (r\pi)^2$ and $P_0 = 0$.

---

## 2. Lyapunov Functional and Exact Time Derivative

We use the translation-invariant quadratic-plus-quartic Lyapunov functional
$$V(u) = E(u)^2 + 2E(u)\langle W, u\rangle + \frac{\alpha}{2}\langle u, (I + s\,\Delta Q) u\rangle,$$
with exact rational parameters
$$w_0 = \frac{105}{100}, \qquad s = \frac{95}{1000}, \qquad \alpha = \frac{72}{1000},$$
where:
- $W(x, y) = \big(\frac{w_0}{2\pi}\sin(2\pi y),\, 0\big)$ is a divergence-free, odd-in-$y$, **exact Laplacian eigenfunction**:
  $$W''(y) = -4\pi^2 W(y), \qquad \|W\|_{L^2(\Omega)}^2 = \frac{L w_0^2}{8\pi^2}.$$
  Note that $W(y)$ satisfies $W(\pm 1/2) = 0$ and $W'(y) = w_0\cos(2\pi y) = w_0\cos(\pi z)$.
- $\Delta Q = -\big(|e_1\rangle\langle e_2| + |e_2\rangle\langle e_1| + |Te_1\rangle\langle Te_2| + |Te_2\rangle\langle Te_1|\big)$ acts translation-invariantly on the real $k=1$ Fourier subspace, where $e_1, e_2$ are explicit degree-15 polynomials of the form $(1 - z^2)^2 p(z) \in H_0^2(-1, 1)$ (Gram–Schmidt orthonormalized in 256-bit outward-rounded interval arithmetic) and $T$ denotes the quarter-period $x$-shift ($i$ in complex $k=1$ coordinates).

### Lemma 1 (Global Coercivity)
Since $\|\Delta Q\|_{\text{op}} = 1$, for every $u \in L^2_{\text{div}}(\Omega)$:
$$V(u) \ge E^2 - 2E\|W\|\sqrt{2E} + \alpha(1-s)E = E\Big(\big(\sqrt{E} - \sqrt{2}\|W\|\big)^2 + c_V\Big) \ge c_V E,$$
where $c_V = \alpha(1-s) - 2\|W\|^2$. In `run.py`, exact 256-bit interval arithmetic certifies $c_V \approx 0.018830 > 0$.

### Lemma 2 (Exact Absorption of $B_3$ and Reduction to $M_5$)
Differentiating $V$ along a smooth solution $u(t)$ and using $\dot{E} = -(\nu D - P)$ and $\langle W, \dot{u}\rangle = \nu\langle W'', u_0^o\rangle - \langle W, (u\cdot\nabla)u\rangle = -4\pi^2\nu\langle W, u\rangle - \langle W, (u\cdot\nabla)u\rangle$ (since $W$ is odd in $y$ and $x$-independent, $\langle W, u\rangle = \langle W, u_0^o\rangle$):
$$-\dot{V} = 2E(\nu D - P_W) + 2\langle W, u\rangle(\nu D - P + 4\pi^2\nu E) + \alpha\big(\nu D - P - s\langle u_1, \Delta Q(-\nu D_1 + A_1)u_1\rangle\big) + \alpha s\langle u_1, \Delta Q(u\cdot\nabla)u\rangle,$$
where $P_W(u) = \int_\Omega (1 - W'(y))(-u_1 u_2)\,dx\,dy$ and $A_1 u_1 = \mathcal{P}(-y\partial_x u_1 - u_{1,2}e_1)$.

Introduce $t = \sqrt{2E/\alpha} \in (0, \infty)$, $\cos\psi = \sqrt{E_0/E}$, $\sin\psi = \sqrt{E_1/E}$ ($\psi \in [0, \pi/2]$), and $\sigma = 2\langle W, u\rangle / \sqrt{2E\alpha}$. With $s_a = \sqrt{E_0^o / E_0} \in [0, 1]$ and $s_{\max} = 2\|W\|/\sqrt{\alpha} \approx 1.134440$:
$$|\sigma| = \frac{2|\langle W, u_0^o\rangle|}{\sqrt{2\alpha E}} \le s_{\max} s_a \cos\psi \le s_{\max}\cos\psi.$$
Dividing $-\dot{V}$ by $\alpha\nu$:
1. **Mode $k = 0$:** Since $D_0^e \ge 2\pi^2 E_0^e$ and $D_0^o \ge 8\pi^2 E_0^o$, we have $4\pi^2 E_0 \le \frac{2}{1 + 3s_a^2}(D_0^e + D_0^o)$. Because $f(s_a) = s_a + \frac{2s_a}{1 + 3s_a^2}$ has $f'(s_a) = \frac{3 + 9s_a^4}{(1 + 3s_a^2)^2} > 0$, its maximum on $[0, 1]$ is $f(1) = \frac{3}{2}$. Hence the $k=0$ diagonal coefficient is bounded below by
   $$\mu_0(t, \sigma) = (1 + t^2) - \frac{3}{2} t |\sigma|.$$
2. **Modes $k \ge 1$:** Using $4\pi^2 \nu E_k = 2\pi^2 \nu (2E_k)$, the quadratic contribution on mode $k$ is $M_k(t, \sigma, Re) / \nu = (A_k/\nu) + t\sigma(E_k^b/\nu) + t^2(C_k/\nu)$, where:
   - $A_1/\nu = D_1 - Re\,P_1 + s\,\operatorname{sym}(\Delta Q\,D_1) - s\,Re\,\operatorname{sym}(\Delta Q\,A_1)$, and $A_k/\nu = D_k - Re\,P_k$ for $k \ge 2$,
   - $C_k/\nu = D_k - Re\,P_{W,k}$,
   - $E_k^b/\nu = D_k - Re\,P_k + 2\pi^2 E_k$ (in our scaling where $E_{k,\text{mat}} = 2E_k$).
3. **Nonlinear term $B_1$:** Because $\Delta Q$ maps into $\operatorname{span}_{\mathbb{C}}(e_1, e_2)$ on $k = \pm 1$, Cauchy–Schwarz in $\mathbb{C}^2$ gives
   $$\frac{s}{\nu}|\langle u_1, \Delta Q(u\cdot\nabla)u\rangle| \le t \cdot c_{B1}\sin\psi \Big(C_{0e}\sqrt{D_0^e D_1} + C_{0o}\sqrt{D_0^o D_1} + C_{12}\sqrt{D_1 D_2} + C_{23}\sqrt{D_2 D_3} + C_{3+}\sum_{k\ge 3}\sqrt{D_k D_{k+1}}\Big),$$
   with $c_{B1} = s\sqrt{\alpha}\,Re$. By AM–GM, $\sum_{k\ge 3}\sqrt{D_k D_{k+1}} \le D_{\ge 3} = \sum_{k\ge 3} D_k$. Setting $\mu_{3+} = \inf_{k\ge 3} \mu_k$ and grouping into the 5-vector $(\sqrt{D_0^e}, \sqrt{D_0^o}, \sqrt{D_1}, \sqrt{D_2}, \sqrt{D_{\ge 3}})$, we obtain
   $$-\frac{\dot{V}}{\alpha\nu} \ge v^T M_5(t, \psi; Re)\,v,$$
   where $M_5$ is the $5\times 5$ symmetric tridiagonal-tree matrix with diagonal $(\mu_0, \mu_0, \mu_1, \mu_2, \mu_{3+} - b_1 C_{3+})$ and off-diagonals $-\frac{1}{2}b_1(C_{0e}, C_{0o}, C_{12}, C_{23})$ where $b_1 = t\,c_{B1}\sin\psi$.
   By Perron–Frobenius, for any symmetric M-matrix $D_{\text{diag}} - B$ with $0 \le B \le B_{\max}$, $x^T(D_{\text{diag}} - B)x \ge |x|^T(D_{\text{diag}} - B_{\max})|x|$, so checking $M_5$ at the point upper bounds $(b_{1,\text{hi}}, C_{\text{hi}})$ certifies $M_5$ for all $0 \le b_1 \le b_{1,\text{hi}}$ and $0 \le C \le C_{\text{hi}}$.

---

## 3. Infinite-Dimensional $y$-Certification (Legendre–Vorticity + Exact Tail)

For each mode $k \in \{1, 2, 3, 4, 5\}$, we work in the $L^2([-1, 1])$-orthonormal Legendre vorticity basis $\omega_n(z) = i^n\sqrt{(2n+1)/2}\,P_n(z)$ ($n = 0, \dots, N-1$, with $N = 24$), in which the dissipation operator is **exact**: $D_k = 8 I_N$. The streamfunction $\psi_n = (D^2 - \beta_k^2)^{-1}\omega_n$ with $\psi_n(\pm 1) = 0$ is approximated via Shen polynomials $\chi_j = (P_j - P_{j+2})/\sqrt{4j+6}$ ($M_s = 40$), and its exact polynomial residual $r_n = (D^2 - \beta_k^2)\tilde{\psi}_n - \omega_n$ is rigorously bounded in 256-bit outward-rounded interval arithmetic.

No-slip boundary conditions $\psi'(\pm 1) = 0$ are equivalent to the two exact orthogonality constraints $\langle\omega, \cosh(\beta_k z)\rangle = \langle\omega, \sinh(\beta_k z)\rangle = 0$. Adding the normalized non-negative penalty
$$G_k = \Lambda_k\left(\frac{|g_+|^2}{\|\cosh(\beta_k z)\|_2^2} + \frac{|g_-|^2}{\|\sinh(\beta_k z)\|_2^2}\right)$$
(with $\Lambda_1 = 10^5, \Lambda_2 = 2\times 10^4, \Lambda_3 = 10^4, \Lambda_4 = 5\times 10^3, \Lambda_5 = 3\times 10^3$) leaves the quadratic form unchanged on all no-slip fields while keeping the Schur penalty tail $\le 10^{-14}$ on all modes.

### Lemma 3 (Exact Legendre–Vorticity Tail Bound)
For every $N \ge 4$, every $\beta \ge 0$, every $\omega \in V_N^\perp = \operatorname{span}\{P_0, \dots, P_{N-1}\}^\perp$, and $\psi \in H^2 \cap H_0^1([-1, 1])$ solving $(D^2 - \beta^2)\psi = \omega$:
$$\|\psi'\|_{L^2}^2 + \beta^2\|\psi\|_{L^2}^2 \le b_N^2 \|\omega\|_{L^2}^2, \qquad b_N^2 := \frac{4}{(2N+1)(2N+5)}.$$
**Proof.** Let $\psi' = \sum_{k=0}^\infty c_k \hat{P}_k$ ($\|\psi'\|^2 = \sum c_k^2$). From $(2n+1)P_n = P_{n+1}' - P_{n-1}'$ and $\psi(\pm 1) = 0$, integration by parts gives
$$\langle\hat{P}_n, \psi\rangle = -\frac{1}{\sqrt{2n+1}}\left(\frac{c_{n+1}}{\sqrt{2n+3}} - \frac{c_{n-1}}{\sqrt{2n-1}}\right).$$
Applying $(a-b)^2 \le 2(a^2+b^2)$ and summing over $n \ge N$, each $c_k^2$ appears with coefficient $\frac{2}{(2N-1)(2N+1)}$ ($k=N-1$), $\frac{2}{(2N+1)(2N+3)}$ ($k=N$), or $\frac{2}{(2k-1)(2k+1)} + \frac{2}{(2k+1)(2k+3)} = \frac{4}{(2k-1)(2k+3)}$ ($k \ge N+1$). For all $N \ge 4$, the maximum is $\frac{4}{(2N+1)(2N+5)} = b_N^2$. By Cauchy–Schwarz,
$$\|\psi'\|^2 + \beta^2\|\psi\|^2 = -\langle\omega, \psi\rangle \le b_N \|\omega\| \|\psi'\| \le b_N \|\omega\|\sqrt{\|\psi'\|^2 + \beta^2\|\psi\|^2},$$
and squaring gives the claim. $\square$

As immediate corollaries (valid for all $\beta \ge 0$):
- Diagonal $E_k$ tail: $2(\|\psi'\|^2 + \beta^2\|\psi\|^2) \le 2 b_N^2 \|\omega_\perp\|^2$.
- Diagonal $P_k$ tail: $|P_k(\psi)| \le 2\beta\|\psi'\|\|\psi\| \le \|\psi'\|^2 + \beta^2\|\psi\|^2 \le b_N^2 \|\omega_\perp\|^2$.
- Diagonal $P_{W,k}$ tail: $|P_{W,k}(\psi)| \le (1 + w_0) b_N^2 \|\omega_\perp\|^2$.
- Finite–tail cross-terms ($V_N \times V_N^\perp$) for $E_k, P_k, P_{W,k}, A_1$ are computed via exact auxiliary solves $(D^2 - \beta_k^2) q_n = f_n$, giving Schur complements $\sim 10^{-8}$ (`del_P(k=1) = 2.36e-4`, `del_Q_A = 6.84e-16`, `del_Q_D = 0` identically since $\deg(e_j) = 15 < N = 24$).

### Zero-Rounding Congruence + Gershgorin SPD Certification
Every finite $N\times N$ positivity check $M \succ 0$ in `certify_mu_k` and `certify_upper_op` is certified via Rump's (1999) congruence method: an untrusted floating-point approximate inverse Cholesky factor $R \approx \operatorname{chol}(\operatorname{mid}(M))^{-T}$ is quantized to an exact upper-triangular integer matrix $R_i$ with strictly positive diagonal ($R_i[j][j] > 0 \implies \det R_i > 0$). Exact arbitrary-precision integer matrix multiplication computes midpoint $C_m$ and radius $C_r$ with $R_i^T M R_i \in [C_m - C_r, C_m + C_r]$ (zero rounding, zero division, zero square roots). Strict diagonal dominance $C_m[j][j] - C_r[j][j] > \sum_{\ell \ne j}(|C_m[j][\ell]| + C_r[j][\ell])$ implies $C \succ 0$ by Gershgorin's theorem, hence $M \succ 0$ by Sylvester's law of inertia.

---

## 4. High-Wavenumber AM–GM Tail ($k \ge 6$)

For every $k \ge 6$ and any divergence-free mode $\hat{u}_k = (\hat{u}_1, \hat{u}_2)$ with $\hat{u}_1 = \frac{i}{\alpha_k}\hat{u}_2'$:
$$D_k \ge 2\|\hat{u}_2'\|^2 + \alpha_k^2\|\hat{u}_2\|^2 \ge 2\sqrt{2}\,\alpha_k\|\hat{u}_2'\|\|\hat{u}_2\| = 2\sqrt{2}\,\alpha_k^2 \left(\frac{1}{\alpha_k}\|\hat{u}_2'\|\|\hat{u}_2\|\right) \ge 2\sqrt{2}\,\alpha_k^2 |P_k|.$$
Thus $|P_k|/D_k \le \frac{1}{2\sqrt{2}\alpha_k^2}$, $|P_{W,k}|/D_k \le \frac{1+w_0}{2\sqrt{2}\alpha_k^2}$, and $2E_k/D_k \le \frac{1}{\pi^2 + \alpha_k^2}$. Hence for all $k \ge 6$ and both signs $\pm$:
$$\mu_k(t, \sigma, Re) \ge \min_{\pm}\left[(1 \pm t\sigma) - \frac{Re|1 \pm t\sigma|}{2\sqrt{2}\alpha_6^2} + t^2\left(1 - \frac{Re(1+w_0)}{2\sqrt{2}\alpha_6^2}\right) - \frac{2\pi^2 t\sigma}{\pi^2 + \alpha_6^2}\right].$$

---

## 5. Exact Infinite-$y$ Nonlinear Coupling Bounds ($C_{B1}$)

All six constants are computed **live** in `run.py` using 256-bit outward-rounded interval arithmetic with zero quadrature error and zero $y$-truncation error:
1. **$C_{B1,0e}, C_{B1,0o}$ (`M_0 = 360` + Parseval tail):** Integrating by parts gives $S_r[e_j, \psi_1] = 4\beta_1 i\int_{-1}^1 \psi_1 \overline{f_{r,j}}\,dz$ with $f_{r,j} = 2 g_r' e_j' + g_r \omega_{e_j}$. Because $g_r(z) = \sqrt{2/L}\sin(\kappa_r(z+1))$ ($\kappa_r = r\pi/2$) and $e_j$ is a degree-15 polynomial, $(D^2 - \beta_1^2)\tilde{q} = f_{r,j}$ admits an **exact** closed-form particular solution $\tilde{q}(z) = a(z)\sin(\kappa_r(z+1)) + b(z)\cos(\kappa_r(z+1))$ with $\deg a, \deg b \le 15$ found by descending triangular recurrence (zero residual). Projecting $\tilde{q}$ orthogonal to $\operatorname{span}\{\cosh(\beta_1 z), \sinh(\beta_1 z)\}$ uses exact complex IBP moments $I_d(\lambda + i\kappa) = \int_{-1}^1 z^d e^{(\lambda+i\kappa)z}\,dz$. Modes $r > 360$ are bounded by exact Parseval tail using the certified Stokes bound $\lambda_1 \ge 39$ and interval-subdivision ($n_{\text{sub}} = 400$) $L^\infty$ bounds on $e_1, e_2, \partial_x e_j, \partial_y e_{j,1}$.
2. **$C_{B1,12}, C_{B1,23}, C_{B1,34}$:** Exact monomial-moment integration computes the $N\times N$ matrices $M_1, M_2$ projected onto the no-slip complement ($P_k M_j P_{k+1}$). The joint operator norm $\|[M_1; M_2]\|_{\text{op}}$ is certified via 96-bit interval Cholesky on the $2N\times 2N$ real symmetric matrix $\sigma^2 I - (M_1^H M_1 + M_2^H M_2)$. Cross-tails $\omega_k^\perp \times \omega_{k+1}^{(N)}$ and $\omega_k^{(N)} \times \omega_{k+1}^\perp$ are bounded via exact auxiliary solves; the $\omega_k^\perp \times \omega_{k+1}^\perp$ tail is bounded by $\frac{1}{2}\sqrt{s_1^2+s_2^2}\,b_N^2$ via Lemma 3.
3. **$C_{B1,5+}$:** For all $k \ge 5$, pointwise bounds on the **real** symmetric strain tensor $\max_\theta \|\operatorname{Re}(e^{i\theta} S_j(z))\|_{\mathrm{op}} = \sqrt{\frac{1}{2}(|A|^2 + |B|^2 + |A^2 + B^2|)}$ (valid because the physical fields $u_k, u_{k+1}$ are real-valued in $\mathbb{R}^2$) give $C_{B1,k,k+1} \le 2\sqrt{s_1^2 + s_2^2}/\sqrt{\lambda_5\lambda_6}$. (Note: `compute_cb1_kk1_exact` uses prefactor $\sqrt{2/L}/8$, which is a conservative $2\times$ upper bound over $\sqrt{1/(2L)}/8$, and `run.py`'s top docstring mentions `R_TARGET = 201` while the executable code sets `R_TARGET = 200` and certifies `["0", "1/200"]`.)

---

## 6. Continuous Coverage of $(Re, t, \psi)$ and Global Decay

- **$Re \in (0, 177]$:** Certified by Orr energy stability on $k = 1..5$ at $Re = 177$ plus the $k \ge 6$ AM–GM bound $\frac{1}{2\sqrt{2}\alpha_6^2} < \frac{1}{177}$.
- **$Re \in [177, 200]$:** Because $M_k(t, \sigma, Re)$ is affine in $Re$, certifying $M_k \succeq \mu_k D_k$ at both endpoints $Re = 177$ and $Re = 200$ proves it for all $Re \in [177, 200]$, while $b_1(Re)$ is monotone increasing in $Re$ so evaluating $b_1$ at $Re = 200$ is uniform.
- **Secant-parallelogram lemma in $(t, \sigma)$:** For any $t = (1-\alpha)t_0 + \alpha t_1 \in [t_0, t_1]$ ($\alpha \in [0, 1]$),
  $$t^2 = (1-\alpha)t_0^2 + \alpha t_1^2 - e, \qquad 0 \le e \le \delta := \frac{(t_1 - t_0)^2}{4},$$
  while $t\sigma = (1-\alpha)t_0\sigma + \alpha t_1\sigma$ is exact. Using the pre-certified upper operator bounds $A_k/\nu \le 2.8 D_k$ and $C_k/\nu \le 2.2 D_k$ on $H_0^2(-1, 1)$, certifying the two endpoints $(t_0^2, \pm t_0\sigma_{\text{hi}})$ and $(t_1^2, \pm t_1\sigma_{\text{hi}})$ against $\mu_{\text{cand}} + \delta c_{\text{up}}$ proves $M_k \succeq \mu_{\text{cand}} D_k$ for all $t \in [t_0, t_1]$ and all $|\sigma| \le \sigma_{\text{hi}}$.
- **Global coverage of $t \in (0, \infty)$:**
  1. $t \in (0, 0.015]$: certified in 1 call (all $\psi, Re$).
  2. $t \in [0.015, 1]$: certified by exact adaptive bisection covering $[0.015, 1] \times [0, \pi/2]$.
  3. $t \in [1, 20]$: rescaled to $u = 1/t \in [0.05, 1]$, certified by exact adaptive bisection.
  4. $t \in [20, \infty)$: rescaled to $u = 1/t \in (0, 0.05]$, certified in 1 call (all $\psi, Re$).
- **Exact minimum of $\mu_0$:** On $[t_0, t_1]$, $1 + t^2 - c t$ ($c = \frac{3}{2}\sigma_{\text{hi}}$) is minimized at $t^* = \operatorname{clamp}(c/2, t_0, t_1)$.
- **Exponential decay to $0$:** Every certified region enforces $M_5 \succeq \epsilon_0(1 + t^2)I_5$ with $\epsilon_0 = 10^{-4}$, giving
  $$\dot{V}(u) \le -\epsilon_0\nu(\alpha + 2E)D(u) \le -\gamma V(u)$$
  (by Poincaré $D \ge \pi^2\|u\|^2 = 2\pi^2 E$ and $V(u) \le (\alpha(1+s) + 2\|W\|\sqrt{2E} + E)E$), proving $\|u(t)\|_{L^2(\Omega)} \to 0$ exponentially for every initial condition $u_0 \in L^2_{\text{div}}(\Omega)$ (2D Leray–Hopf solutions are smooth for all $t > 0$).

---

## 7. Certified Output and Verification

Run strictly in pure Python standard library (`json`, `math`, `sys` — zero external dependencies, deterministic across ARM64 and x86_64):
```bash
python3 -I submission/run.py
```
Outputs:
```json
{"interval": ["0", "1/200"]}
```
with certified upper constants (`TRUE HI` upper endpoints):
- `CB1_0e <= 0.18270` (`fin = 0.17720 + tail_0 = 0.00550`), `CB1_0o <= 0.09468`
- `CB1_12 <= 0.11450` (`sv = 0.09932`, cross-tails `0.0039/0.0028`, `pp = 0.00850`)
- `CB1_23 <= 0.09055`, `CB1_34 <= 0.06187`, `CB1_5p <= 0.05015`
- `cV = 0.018830 > 0`, `||W|| = 0.152201`, `smax = 1.134440`
- `del_Q_A = 6.84e-16`, `del_P(k=1) = 2.36e-04`, `pen_tail(k=1) = 6.35e-20`
- Global cover: `(0, 0.015]` (1 call), `[0.015, 1]` (757 boxes, max depth 8), `u = 1/t in [0.05, 1]` (146 boxes, max depth 6), `[20, inf)` (1 call)
- Local benchmark (`python3 -I submission/run.py`): `128.65 s` user CPU (`192.70 s` real under swarm contention), peak RSS `38,420,480` B (`36.6 MiB`), `run.py` = `86,714` B, SHA-256 `d320ec5379c151eb1b5d9b076fcff16c057ac2abdc52d7e2517b0582b1e4bfaa`.
